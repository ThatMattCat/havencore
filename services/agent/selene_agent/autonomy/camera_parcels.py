"""Private, on-demand doorstep comparisons. No capture, storage or dispatch."""

import asyncio
import base64
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

import numpy as np
from pydantic import AwareDatetime, Field, model_validator

from selene_agent.api import camera_visits as visits
from selene_agent.api import visit_models as wire
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.autonomy.camera_rules import Model
from selene_agent.services.scene_media import GRID

FRESH = timedelta(seconds=30)
MAX_CLIPS = 8


class Profile(Model):
    """Server-selected geometry and a retained clip known to start clear."""

    camera: wire.Camera
    config_revision: wire.Revision
    policy_revision: wire.Revision
    approach_zone: wire.Camera
    region: tuple[float, float, float, float]
    clear_clip: UUID
    clear_visit: UUID | None = None

    @model_validator(mode="after")
    def bounds(self):
        left, top, right, bottom = self.region
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("expected a normalized doorstep rectangle")
        return self


class Weather(Model):
    at: AwareDatetime
    condition: Literal["dry", "rain", "snow", "hail", "storm", "unavailable"]


class FollowUp(Model):
    item_id: UUID
    policy_revision: wire.Revision
    removal: bool = False
    weather_after_s: int | None = Field(None, ge=60, le=86400)


class Key(Model):
    # One item per delivery approach. Revisions and later visits do not
    # create new slots. The caller scopes receipts to one recipient.
    item_id: UUID
    kind: Literal["delivery", "removal", "weather"]


class Review(Model):
    at: AwareDatetime
    visit_ids: tuple[UUID, ...] = Field(min_length=1, max_length=MAX_CLIPS)
    follow_up: FollowUp | None = None
    weather: Weather | None = None
    previous: tuple[Key, ...] = Field((), max_length=128)


@dataclass(frozen=True)
class View:
    evidence_id: UUID
    at: datetime


@dataclass(frozen=True)
class Finding:
    visit_id: UUID
    at: datetime
    kind: str
    item_id: UUID | None
    text: str
    before: View | None = None
    after: View | None = None
    observations: tuple[UUID, ...] = ()


@dataclass(frozen=True)
class Notice:
    key: Key
    source: Finding
    text: str


@dataclass(frozen=True)
class Report:
    findings: tuple[Finding, ...]
    notices: tuple[Notice, ...]
    expires_at: datetime | None


@dataclass(frozen=True)
class _Patch:
    x: float
    y: float
    width: int
    height: int
    color: tuple[float, ...]

    def resembles(self, other):
        return (
            isinstance(other, _Patch)
            and abs(self.width - other.width) <= 1
            and abs(self.height - other.height) <= 1
            and max(abs(a - b) for a, b in zip(self.color, other.color)) <= 20
        )

    def moved(self, other):
        return max(abs(self.x - other.x), abs(self.y - other.y)) >= 3


def _stable(samples):
    # Require three consistent views. A mask, darkness, clipping or
    # motion at either endpoint makes that endpoint unusable.
    frames = np.stack(
        [
            np.frombuffer(base64.b64decode(s, validate=True), dtype=np.uint8).reshape(
                GRID, GRID, 3
            )
            for s in samples
        ]
    ).astype(np.int16)
    if (
        (frames.max(axis=3) < 8).any()
        or (frames.min(axis=3) > 247).any()
        or (np.ptp(frames, axis=0).max(axis=2) > 20).any()
    ):
        return None
    return frames.mean(axis=0)


def _compare(clear, image):
    if clear is None or image is None:
        return None
    diff = np.abs(image - clear).max(axis=2)
    if diff.max() <= 12:
        return "clear"
    y, x = np.where(diff >= 36)
    # Reject broad lighting changes, edge obstructions, scattered
    # differences and multiple separate objects. Never infer absence
    # from a detector miss or from a change somewhere else.
    if not 16 <= x.size <= GRID * GRID // 5 or (diff > 12).sum() > x.size * 1.2:
        return None
    w, h = np.ptp(x) + 1, np.ptp(y) + 1
    if (
        min(x.min(), y.min()) == 0
        or max(x.max(), y.max()) == GRID - 1
        or min(w, h) < 3
        or max(w, h) > 3 * min(w, h)
        or x.size < w * h * 0.75
        or len(np.unique(x)) != w
        or len(np.unique(y)) != h
    ):
        return None
    return _Patch(x.mean(), y.mean(), w, h, tuple(image[y, x].mean(axis=0)))


def _approach(snapshot, clip, zone, times):
    """A single measured entry and exit must fit between the stable views."""
    rows = {o.id: o for o in snapshot.detail.observations}
    events = [
        m
        for m in snapshot.scene.moments
        if m.label == "person"
        and m.zone == zone
        and m.event in ("entry", "exit")
        and clip.start_at <= m.at < clip.end_at
    ]
    if not events:
        return ()
    if len(events) == 2:
        enter, leave = events
        first, last = rows[enter.observation_id], rows[leave.observation_id]
        if (
            enter.event == "entry"
            and leave.event == "exit"
            and first.member_id == last.member_id == clip.member_id
            and times[2] < enter.at <= first.observed_at < leave.at
            and leave.at <= last.observed_at < times[3]
        ):
            return (first.id, last.id)
    return None


@dataclass
class _Item:
    arrival: Finding
    original: _Patch
    last: _Patch


class _Tracker:
    def __init__(self, profile):
        self.profile = profile
        self.clear = None
        self.item: _Item | None = None
        self.findings = []

    @property
    def item_id(self):
        return self.item.arrival.item_id if self.item else None

    def uncertain(self, visit_id, at, text):
        self.findings.append(Finding(visit_id, at, "uncertain", self.item_id, text))
        # A lost interval has no usable endpoints. A later similar object
        # must not inherit an outstanding follow-up across that break.
        self.item = None

    def observe(self, snapshot, clip, samples):
        visit_id = snapshot.scene.visit_id
        times = [clip.start_at + t * scenes.MILLISECOND for t in samples.offsets]
        approach = _approach(snapshot, clip, self.profile.approach_zone, times)
        start = _stable(samples.media[:3])
        end = _stable(samples.media[3:])
        if clip.evidence_id == self.profile.clear_clip:
            self.clear = start
        before = _compare(self.clear, start)
        after = _compare(self.clear, end)
        item = self.item
        item_id = self.item_id
        kind = "uncertain"
        text = "The doorstep view is obstructed or inconclusive."
        if self.clear is None:
            text = "No usable clear reference is available."
        elif approach is None:
            text = "The approach could not be separated from the doorstep views."
        elif approach and before == "clear" and isinstance(after, _Patch):
            kind, item_id = "delivery", approach[0]
            text = "A new object remained after an approach. Possible delivery."
        elif not item and before == after == "clear":
            kind, text = "unchanged", "No lasting change was visible."
        elif item and item.original.resembles(before):
            if item.original.resembles(after):
                if item.last.moved(after):
                    kind, text = "moved", "The possible parcel appears to have moved."
                else:
                    kind, text = "present", "The possible parcel is still visible."
                item.last = after
            elif approach and after == "clear":
                kind, text = (
                    "removal",
                    "The possible parcel is no longer visible after an approach.",
                )
                self.item = None

        finding = Finding(
            visit_id,
            times[-1],
            kind,
            item_id,
            text,
            View(clip.evidence_id, times[2]),
            View(clip.evidence_id, times[-1]),
            approach or (),
        )
        self.findings.append(finding)
        if kind == "delivery":
            self.item = _Item(finding, after, after)
        elif (
            item
            and kind == "uncertain"
            and any(
                view is not None and not item.original.resembles(view)
                for view in (before, after)
            )
        ):
            # Contradictory evidence ends the association without claiming
            # removal. A blocked view alone leaves the question open.
            self.item = None

    def notices(self, review):
        now = review.at.astimezone(UTC)
        follow = review.follow_up
        if follow and follow.policy_revision != self.profile.policy_revision:
            follow = None
        sent = set(review.previous)
        for finding in self.findings:
            if not timedelta(0) <= now - finding.at < FRESH:
                continue
            if finding.kind == "delivery" and finding.item_id == self.item_id:
                if self.findings[-1].kind == "uncertain":
                    continue
            elif not (
                finding.kind == "removal"
                and follow
                and follow.removal
                and follow.item_id == finding.item_id
            ):
                continue
            key = Key(item_id=finding.item_id, kind=finding.kind)
            if key not in sent:
                sent.add(key)
                yield Notice(key, finding, finding.text)

        weather = review.weather
        if not (
            follow
            and follow.weather_after_s
            and follow.item_id == self.item_id
            and weather
            and weather.condition in ("rain", "snow", "hail", "storm")
            and timedelta(0) <= now - weather.at.astimezone(UTC) <= timedelta(minutes=5)
        ):
            return
        latest = self.findings[-1]
        key = Key(item_id=follow.item_id, kind="weather")
        if (
            key not in sent
            and latest.kind in ("present", "moved")
            and timedelta(0) <= now - latest.at < FRESH
            and latest.at - self.item.arrival.at
            >= timedelta(seconds=follow.weather_after_s)
        ):
            yield Notice(
                key,
                latest,
                f"The possible parcel is still outside. Current weather reports {weather.condition}.",
            )


@dataclass(frozen=True)
class _Event:
    at: datetime
    visit_id: UUID
    clip: wire.Evidence | None = None
    reason: str | None = None


def _timeline(snapshots, now):
    events, clips = [], []
    gaps = []
    for uid, snapshot in snapshots.items():
        for gap in snapshot.scene.gaps:
            if gap <= now:
                gaps.append(gap)
                events.append(
                    _Event(gap, uid, reason="Camera coverage was interrupted.")
                )
        current = [
            row
            for row in snapshot.detail.observations
            if row.kind == "object" and row.validity == "current"
        ]
        views = [
            c
            for c in snapshot.detail.evidence
            if c.kind == "clip"
            and c.end_at <= now
            and any(
                row.member_id == c.member_id
                and c.start_at <= row.observed_at < c.end_at
                for row in current
            )
        ]
        clips.extend(_Event(c.end_at, uid, c) for c in views)
        if not views and snapshot.detail.started_at <= now:
            events.append(
                _Event(
                    min(snapshot.detail.last_at, now),
                    uid,
                    reason="No complete doorstep clip is available.",
                )
            )
    if len(clips) > MAX_CLIPS:
        raise ValueError("too many doorstep clips")
    if len({event.clip.evidence_id for event in clips}) != len(clips):
        visits.deny()
    # Do not count overlapping views twice or compare across a lost interval.
    for event in clips:
        c = event.clip
        if any(c.start_at <= gap < c.end_at for gap in gaps):
            continue
        if c.end_at - c.start_at < timedelta(seconds=3):
            events.append(
                _Event(event.at, event.visit_id, reason="Doorstep clip is too short.")
            )
        elif any(
            other is not event
            and other.clip.start_at < c.end_at
            and c.start_at < other.clip.end_at
            for other in clips
        ):
            events.append(
                _Event(event.at, event.visit_id, reason="Doorstep clips overlap.")
            )
        else:
            events.append(event)
    return sorted(events, key=lambda e: (e.at, e.reason is not None, e.visit_id))


async def track(
    reader: visits.Reader,
    profile: Profile,
    review: Review,
    *,
    expected: tuple[scenes.Scene, ...] = (),
) -> Report:
    """Replay a bounded sequence for one reader pinned to the policy revision."""
    camera = profile.camera

    async def read():
        reader.require(camera)
        if camera not in reader.access.clip_cameras:
            visits.deny(403)
        snapshots = {}
        for uid in dict.fromkeys(review.visit_ids):
            snapshot = await scenes.read_snapshot(reader, camera, uid)
            if snapshot.config_revision != profile.config_revision:
                visits.deny()
            if profile.clear_visit is not None and not snapshot.scene.closed:
                visits.deny()
            snapshots[uid] = snapshot
        for scene in expected:
            if (
                scene.visit_id not in snapshots
                or snapshots[scene.visit_id].scene != scene
            ):
                visits.deny()
        return snapshots

    now = review.at.astimezone(UTC)
    snapshots = await read()
    events = _timeline(snapshots, now)
    if profile.clear_visit is not None:
        # The reference visit may own other clips from before the selected
        # interval. Do not load those or substitute another clear view.
        start = next(
            (
                i
                for i, e in enumerate(events)
                if e.visit_id == profile.clear_visit
                and e.clip
                and e.clip.evidence_id == profile.clear_clip
            ),
            None,
        )
        if start is None:
            visits.deny()
    else:
        start = 0
    tracker = _Tracker(profile)
    for event in events[start:]:
        if event.reason:
            tracker.uncertain(event.visit_id, event.at, event.reason)
            continue
        clip = event.clip
        snapshot = snapshots[event.visit_id]
        source = scenes.Source(
            clip.evidence_id, clip.start_at, clip.end_at, clip.expires_at
        )
        await reader.check()
        if source.expires <= datetime.now(UTC):
            visits.deny()
        try:
            async with asyncio.timeout(12):
                samples = await scenes.decode_clip(
                    snapshot.scene, source, region=profile.region
                )
            tracker.observe(snapshot, clip, samples)
        except (TimeoutError, ValueError, OSError):
            tracker.uncertain(
                event.visit_id, event.at, "Doorstep evidence was unavailable."
            )

    # A policy/grant change, edit, expiry or withdrawn reference invalidates
    # the entire comparison, including derivatives of the clear reference.
    latest = await read()
    if (
        any(latest[uid].scene != old.scene for uid, old in snapshots.items())
        or _timeline(latest, now) != events
        or any(e.clip and e.clip.expires_at <= datetime.now(UTC) for e in events)
    ):
        visits.deny()
    expires = min((e.clip.expires_at for e in events[start:] if e.clip), default=None)
    return Report(tuple(tracker.findings), tuple(tracker.notices(review)), expires)
