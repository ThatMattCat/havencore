"""On-demand movement summaries for one scoped visit. No writes or delivery."""

from bisect import bisect_left, bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import Field

from selene_agent.api import camera_visits as visits
from selene_agent.api import visit_models as wire
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.autonomy.camera_rules import (
    Context,
    Model,
    Policy,
    Presence,
    Window,
    presence_readings,
)


class Profile(Model):
    """Server-side meanings for geometry in one camera settings revision."""

    camera: wire.Camera
    config_revision: wire.Revision
    policy_revision: wire.Revision
    boundary: wire.Camera
    inward: wire.Direction
    approach_zone: wire.Camera | None = None
    parking_zone: wire.Camera | None = None
    repeat_s: int = Field(120, ge=5, le=3600)
    dwell_s: int = Field(10, ge=1, le=3600)
    after_hours: Window | None = None


@dataclass(frozen=True)
class Finding:
    kind: str
    at: datetime
    text: str
    observation_ids: tuple[UUID, ...]
    person_id: UUID | None = None
    route: wire.Link | None = None


@dataclass(frozen=True)
class Description:
    at: datetime
    observation_id: UUID
    evidence_id: UUID
    text: str


@dataclass(frozen=True)
class Summary:
    camera: str
    visit_id: UUID
    findings: tuple[Finding, ...]
    description: Description | None = None

    @property
    def text(self):
        # A repeat already describes the new entry. Retain both source
        # observations in findings without narrating the second entry twice.
        repeats = {
            f.observation_ids[-1]
            for f in self.findings
            if f.kind == "repeated_approach"
        }
        parts = [
            f.text
            for f in self.findings
            if f.kind != "approach" or f.observation_ids[0] not in repeats
        ] or ["No confirmed movement details are available."]
        if self.description:
            parts.append(self.description.text)
        return " ".join(parts)


def _interrupted(gaps, start, end):
    return bisect_left(gaps, start) != bisect_right(gaps, end)


def _presence(policy, context, previous, crossings, gaps):
    """Keep occupancy separate from subjects, even when a change fits a crossing."""
    after, _ = presence_readings(policy, context)
    if not crossings or not after:
        return
    before, _ = presence_readings(policy, Context(at=context.at, presence=previous))
    start = max((r.at.astimezone(UTC) for r in before), default=None)
    first = min(r.at.astimezone(UTC) for r in after)
    end = max(r.at.astimezone(UTC) for r in after)
    # A fresh estimate today says nothing about a crossing in old history.
    between = tuple(
        m.observation_id
        for m in crossings
        if (start is None or start < m.at)
        and m.at <= first
        and (end - m.at).total_seconds() <= policy.presence_max_age_s
        and not _interrupted(gaps, start or m.at, end)
    )
    if not between:
        return
    old = {r.state for r in before}
    new = {r.state for r in after}
    if len(new) > 1:
        yield Finding(
            "presence_conflict", end, "Household presence reports conflict.", between
        )
    elif len(old) > 1:
        yield Finding(
            "presence_conflict",
            start,
            "Earlier household presence reports conflict.",
            between,
        )
    elif before and old != new:
        yield Finding(
            "presence_change",
            end,
            f"Household presence changed from {before[0].state} to {after[0].state}.",
            between,
        )


def _identities(snapshot, rows, gaps):
    """Never carry a match across a member, unreliable segment or coverage break."""
    matches = defaultdict(set)
    keys = {}
    for row in rows.values():
        segment = snapshot.segments.get(row.id)
        if segment is None:
            continue
        key = (row.member_id, segment, bisect_right(gaps, row.observed_at))
        keys[row.id] = key
        if row.id in snapshot.decisions and row.face:
            if row.face.outcome == "identified":
                matches[key].add(row.face.person_id)
            elif row.face.outcome == "uncertain":
                matches[key].add(None)
    return {
        oid: next(iter(matches[key]))
        for oid, key in keys.items()
        if len(matches[key]) == 1
    }


def _approaches(entries, profile, gaps):
    # A group entering together is one approach episode. Count separated
    # entries, never people. No assertion about who returned.
    last = None
    for m in entries:
        if last and bisect_right(gaps, last.at) == bisect_right(gaps, m.at):
            elapsed = (m.at - last.at).total_seconds()
            if elapsed < 5:
                continue
            if elapsed <= profile.repeat_s:
                yield Finding(
                    "repeated_approach",
                    m.at,
                    f"The approach zone was entered again after {elapsed:g} seconds.",
                    (last.observation_id, m.observation_id),
                )
        last = m


def _duration(ms):
    return "1 second" if ms == 1000 else f"{ms / 1000:g} seconds"


def _parking(events, rows, profile, gaps):
    stops, dwells = [], []
    for m in events:
        if m.event not in ("stop", "dwell") or not m.zone or not m.duration_ms:
            continue
        if not 0 < m.duration_ms <= 3_600_000:
            continue
        start = m.at - m.duration_ms * scenes.MILLISECOND
        if _interrupted(gaps, start, m.at):
            continue
        parking = m.zone == profile.parking_zone
        if m.event == "stop" and m.label == "vehicle":
            location = " in the parking area" if parking else ""
            yield Finding(
                "vehicle_stop",
                m.at,
                f"A vehicle was stationary{location} for {_duration(m.duration_ms)}.",
                (m.observation_id,),
            )
            if parking:
                stops.append((start, m))
        elif (
            parking
            and m.event == "dwell"
            and m.label == "person"
            and m.duration_ms >= profile.dwell_s * 1000
        ):
            dwells.append((start, m))

    # Only compare measured intervals. Several thresholds can describe
    # the same stay. Keep the longest report for that member and stop.
    pairs = {}
    for since, dwell in dwells:
        for start, stop in stops:
            if start < dwell.at and since < stop.at:
                member = rows[dwell.observation_id].member_id
                key = (member, stop)
                if key not in pairs or pairs[key].duration_ms < dwell.duration_ms:
                    pairs[key] = dwell
                break
    for (_, stop), dwell in pairs.items():
        yield Finding(
            "parking_dwell",
            dwell.at,
            f"A person spent {_duration(dwell.duration_ms)} in the parking area "
            "around the time of a vehicle stop.",
            (dwell.observation_id, stop.observation_id),
        )


def _routes(snapshot, events):
    crossings = {
        (m.observation_id, m.line, m.direction): m.at
        for m in events
        if m.event == "crossing"
    }
    for link in snapshot.detail.links:
        local = (
            link.departure
            if link.departure.visit_id == snapshot.scene.visit_id
            else link.arrival
        )
        at = crossings.get((local.observation_id, local.line, local.direction))
        if at:
            yield Finding(
                "route",
                at,
                "A second camera recorded a possible connecting crossing.",
                (local.observation_id,),
                route=link,
            )


def _findings(snapshot, profile, policy, context, previous):
    scene = snapshot.scene
    now = context.at.astimezone(UTC)
    gaps = sorted(g for g in scene.gaps if g <= now)
    rows = {}
    contacts = defaultdict(list)
    for row in snapshot.detail.observations:
        if row.observed_at > now:
            continue
        if row.kind == "gap" or row.validity == "gap":
            yield Finding(
                "gap", row.observed_at, "Camera coverage was interrupted.", (row.id,)
            )
        elif row.validity == "current":
            rows[row.id] = row
            if (
                row.kind == "ha"
                and row.label == "contact"
                and row.ha_state in ("on", "off")
            ):
                contacts[row.observed_at].append(row)

    for at, edges in contacts.items():
        states = {r.ha_state for r in edges}
        text = (
            "Contact readings conflict."
            if len(states) > 1
            else f"A contact switched {edges[0].ha_state}."
        )
        yield Finding("contact", at, text, tuple(r.id for r in edges))

    # A delayed confirmation must not cross a gap. Collapse identical
    # facts from multiple dwell thresholds on one sighting.
    events = [
        m
        for m in dict.fromkeys(scene.moments)
        if m.observation_id in rows
        and m.label in ("person", "vehicle")
        and rows[m.observation_id].kind == "object"
        and not _interrupted(gaps, m.at, rows[m.observation_id].observed_at)
    ]
    people = _identities(snapshot, rows, gaps)
    zone = ZoneInfo(policy.timezone)
    crossings, entries = [], []
    for m in events:
        ids = (m.observation_id,)
        person = people.get(m.observation_id)
        subject = "A recognized person" if person else f"A {m.label}"
        if m.event == "crossing" and m.line == profile.boundary and m.direction:
            inward = m.direction == profile.inward
            kind = "arrival" if inward else "departure"
            direction = "inward" if inward else "outward"
            interpretation = "an arrival" if inward else "a departure"
            late = (
                inward
                and profile.after_hours
                and profile.after_hours.includes(m.at.astimezone(zone))
            )
            when = " after hours" if late else ""
            yield Finding(
                kind,
                m.at,
                f"{subject} crossed {direction}{when}, suggesting {interpretation}.",
                ids,
                person,
            )
            if m.label == "person":
                crossings.append(m)
        elif (
            m.event == "entry"
            and profile.approach_zone
            and m.zone == profile.approach_zone
            and m.label == "person"
        ):
            entries.append(m)
            yield Finding(
                "approach", m.at, f"{subject} entered the approach zone.", ids, person
            )

    yield from _approaches(entries, profile, gaps)
    yield from _parking(events, rows, profile, gaps)
    yield from _presence(policy, context, previous, crossings, gaps)
    yield from _routes(snapshot, events)


_APPEARANCES = {
    "visible": "A person may be visible in the selected view.",
    "obscured": "A person may be partly hidden in the selected view.",
    "moving": "A person appears to be moving in the selected view.",
    "stationary": "A person appears to be still in the selected view.",
    "carrying": "A person may be carrying something in the selected view.",
}


async def summarize(
    reader: visits.Reader,
    visit_id: UUID,
    profile: Profile,
    policy: Policy,
    context: Context,
    *,
    previous: tuple[Presence, ...] = (),
    queue: scenes.SceneQueue | None = None,
    expected: scenes.Scene | None = None,
) -> Summary:
    """Use an authorized household context and a reader pinned to the policy revision."""

    async def read():
        snapshot = await scenes.read_snapshot(reader, profile.camera, visit_id)
        if snapshot.config_revision != profile.config_revision or (
            expected is not None and snapshot.scene != expected
        ):
            visits.deny()
        findings = tuple(
            sorted(
                _findings(snapshot, profile, policy, context, previous),
                key=lambda f: f.at,
            )
        )
        return snapshot.scene, findings

    scene, findings = await read()
    description = None
    if queue is not None:
        # One selected person action at most. Never describe a gap, a
        # face crop, a contact, or an unconfirmed last sighting.
        targets = {
            (f.observation_ids[0], f.at)
            for f in findings
            if f.kind in ("arrival", "departure", "approach")
        }
        moment = next(
            (
                m
                for m in scene.moments
                if m.source
                and m.label == "person"
                and m.source.end <= context.at
                and (m.observation_id, m.at) in targets
                and (
                    (m.event == "crossing" and m.line == profile.boundary)
                    or (m.event == "entry" and m.zone == profile.approach_zone)
                )
            ),
            None,
        )
        if moment:
            result = await queue.describe(
                reader, scene, moment, policy_revision=profile.policy_revision
            )
            # Peer links and grants can change independently of the local revision.
            latest, findings = await read()
            if (
                latest.revision != scene.revision
                or moment not in latest.moments
                or moment.source.expires <= datetime.now(UTC)
            ):
                visits.deny()
            if result.hint:
                hint = result.hint
                description = Description(
                    moment.source.start + hint.at_ms * scenes.MILLISECOND,
                    moment.observation_id,
                    hint.evidence_id,
                    _APPEARANCES[hint.appearance],
                )
    return Summary(scene.camera, scene.visit_id, findings, description)
