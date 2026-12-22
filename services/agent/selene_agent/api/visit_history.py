"""A private Selene tool. No network MCP mount, shared session or model transcript."""

import asyncio
import json
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from fastapi import Request
from mcp.server import MCPServer
from mcp.server.mcpserver import Context
from pydantic import AwareDatetime, Field

from selene_agent.autonomy import camera_scenes
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.utils import config

from . import camera_visits as visits
from . import visit_models as wire
from . import visit_recap
from .visit_question import Clarify, Question, Search, parse

tools = MCPServer("private_camera_history")
_MAX_VISITS = 24
_MAX_SOURCES = 8
_MAX_GAPS = 16


class PhoneContext(Context):
    """Injected per invocation. Tool arguments can never supply a principal."""

    _reader: visits.Reader

    def __init__(self, reader: visits.Reader):
        super().__init__(mcp_server=tools)
        self._reader = reader


class Reference(wire.Record):
    evidence_id: UUID
    kind: Literal["face", "thumbnail", "clip"]
    expires_at: AwareDatetime


class Source(visit_recap.Frame):
    kind: Literal["object", "ha", "sound"]
    label: wire.Label
    zone_event: Literal["entry", "exit", "dwell", "stop"] | None = None
    event_at: AwareDatetime | None = None
    possible_species: visit_recap.Animal | None = None
    evidence: list[Reference]


class Answer(wire.Record):
    schema_version: Literal[1] = 1
    status: Literal["answer", "clarify"]
    text: str
    camera: wire.Camera
    timezone: str
    since: AwareDatetime | None = None
    until: AwareDatetime | None = None
    zone: wire.Camera | None = None
    label: wire.Label | None = None
    partial: bool = False
    gaps: list[AwareDatetime] = Field(default_factory=list)
    sources: list[Source] = Field(default_factory=list)


def _references(snapshot, row, at):
    """Cite only this sighting. Never follow a peer link or load media."""
    if row.kind != "object":
        return []
    found = {}
    for item in snapshot.detail.evidence:
        if item.member_id != row.member_id:
            continue
        if item.kind == "clip":
            if not item.start_at <= at < item.end_at or any(
                item.start_at <= gap < item.end_at for gap in snapshot.scene.gaps
            ):
                continue
        elif item.observation_id != row.id:
            continue
        found[item.kind] = Reference(
            evidence_id=item.evidence_id, kind=item.kind, expires_at=item.expires_at
        )
    return list(found.values())


def _source(snapshot, samples, search: Search, person_id) -> Source | None:
    rows = {row.id: row for row in snapshot.detail.observations}
    events = {}
    if search.zone:
        for moment in snapshot.scene.moments:
            if (
                moment.zone == search.zone
                and moment.event in ("entry", "exit", "dwell", "stop")
                and search.since <= moment.at < search.until
            ):
                events[moment.observation_id] = moment

    matches = []
    for sample in samples:
        row = rows.get(sample.id)
        if (
            row is None
            or row.validity != "current"
            or row.ha_state == "off"
            or row.member_id != sample.member_id
            or row.observed_at != sample.observed_at
            or row.kind != sample.kind
            or row.label != sample.label
        ):
            visits.deny()  # stale window or regrouped visit
        if search.zone and row.id not in events:
            continue
        if person_id and not (
            row.id in snapshot.decisions
            and row.face
            and row.face.outcome == "identified"
            and row.face.person_id == person_id
        ):
            continue
        matches.append(sample)
    if not matches:
        return None

    # Confirmation order need not be the order of the actual zone events.
    if search.zone:
        matches.sort(key=lambda s: events[s.id].at, reverse=True)
    latest = matches[0]
    row = rows[latest.id]
    event = events.get(row.id)
    species = None
    if row.label == "animal" and row.kind == "object":
        # No guessing from a single frame or another track in the same visit.
        recent = [
            item
            for item in matches
            if item.member_id == row.member_id
            and item.label == "animal"
            and item.kind == "object"
            and (item.run_id, item.epoch, item.config_revision)
            == (latest.run_id, latest.epoch, latest.config_revision)
            and timedelta(0) <= latest.observed_at - item.observed_at <= timedelta(minutes=5)
            and not any(
                item.observed_at <= gap <= latest.observed_at for gap in snapshot.scene.gaps
            )
        ]
        _, species = visit_recap.assess_species(recent)
    return Source(
        visit_id=latest.visit_id,
        observation_id=row.id,
        observed_at=row.observed_at,
        label=row.label,
        kind=row.kind,
        zone_event=event.event if event else None,
        event_at=event.at if event else None,
        possible_species=species,
        evidence=_references(snapshot, row, event.at if event else row.observed_at),
    )


async def _window(reader, camera, search):
    # A local calendar day can exceed the private feed's 24 hour maximum.
    until = search.until
    samples = []
    while until > search.since:
        since = max(search.since, until - timedelta(days=1))
        feed = await visit_recap.read_feed(reader, camera, since, until)
        visit_recap.validate_samples(feed)
        await reader.check()
        samples.extend(feed.items)
        if feed.partial:
            return samples, True
        until = since
    return samples, False


def _report(source):
    label = source.label.replace("_", " ")
    if source.kind == "ha":
        return f"The {label} sensor was triggered"
    if source.kind == "sound":
        return f"The microphone reported a possible {label}"
    subject = f"An {label}" if label == "animal" else f"A {label}"
    action = {
        "entry": "entered the zone",
        "exit": "left the zone",
        "stop": "stopped in the zone",
        "dwell": "was still in the zone",
    }.get(source.zone_event, "was detected")
    return f"{subject} {action}"


def _text(answer, tz):
    if answer.sources:
        source = answer.sources[0]
        when = (source.event_at or source.observed_at).astimezone(tz)
        count = len(answer.sources)
        text = f"I found {count} matching visit{'s' if count != 1 else ''}. "
        text += f"{_report(source)} at {when:%H:%M %Z} on {when:%B %d}."
        if source.possible_species:
            article = "an" if source.possible_species == "elephant" else "a"
            text += f" It may have been {article} {source.possible_species}."
    else:
        text = "I found no matching reports. This does not rule out activity."
    if answer.label == "package":
        text += "A package sighting alone cannot confirm a delivery."
    if answer.gaps:
        text += "Camera coverage was interrupted."
    if answer.partial:
        text += "These results are incomplete. Try a shorter time range."
    return text


async def _answer(reader, query, search, tz):
    samples, partial = await _window(reader, query.camera, search)
    candidates = defaultdict(list)
    gaps = []
    for sample in sorted(samples, key=lambda s: (s.observed_at, s.id), reverse=True):
        if sample.kind == "gap":
            gaps.append(sample.observed_at)
        elif search.label is None or sample.label == search.label:
            candidates[sample.visit_id].append(sample)
    answer = Answer(
        status="answer",
        text="",
        camera=query.camera,
        timezone=tz.key,
        since=search.since,
        until=search.until,
        label=search.label,
        zone=search.zone,
        gaps=gaps[:_MAX_GAPS],
        partial=partial or len(gaps) > _MAX_GAPS,
    )

    async def lookup(visit_id):
        snapshot = await camera_scenes.read_snapshot(reader, query.camera, visit_id)
        return snapshot.scene.revision, _source(
            snapshot, candidates[visit_id], search, query.person_id
        )

    revisions = {}
    limit = _MAX_VISITS if search.zone or query.person_id else _MAX_SOURCES
    for index, visit_id in enumerate(candidates):
        if index >= limit:
            answer.partial = True
            break
        revision, source = await lookup(visit_id)
        if source:
            revisions[visit_id] = revision
            answer.sources.append(source)
    answer.sources.sort(key=lambda s: s.event_at or s.observed_at, reverse=True)
    if len(answer.sources) > _MAX_SOURCES:
        answer.partial = True
        del answer.sources[_MAX_SOURCES:]
    # A grouping edit, correction or erasure may have landed during the scan.
    for source in answer.sources:
        if await lookup(source.visit_id) != (revisions[source.visit_id], source):
            visits.deny()
    answer.text = _text(answer, tz)
    await reader.check()
    if any(item.expires_at <= datetime.now(UTC) for s in answer.sources for item in s.evidence):
        visits.deny()
    return answer


@tools.tool()
async def search_camera_history(query: Question, ctx: Context) -> Answer:
    """Search one authorized camera for a day or time range. Ask about activity, people, animals, packages, vehicles or sounds. Use an exact zone or selected person ID. Never guess who is speaking."""
    if not isinstance(ctx, PhoneContext) or ctx._reader.dashboard:
        visits.deny(403)
    reader = ctx._reader
    reader.require(query.camera)
    if query.person_id and not reader.access.people:
        visits.deny(403)
    try:
        async with asyncio.timeout(20):
            await reader.check()
            tz = ZoneInfo(config.CURRENT_TIMEZONE or "UTC")
            try:
                search = parse(query, datetime.now(UTC), tz)
            except Clarify as issue:
                return Answer(
                    status="clarify", text=str(issue), camera=query.camera, timezone=tz.key
                )
            if search.label in wire.SOUNDS and query.camera not in reader.access.sound_cameras:
                visits.deny(403)
            return await _answer(reader, query, search, tz)
    except (TimeoutError, ZoneInfoNotFoundError, ValueError, OverflowError):
        visits.deny(503)


async def ask(request: Request, reader: visits.Reader) -> Answer:
    # Validate before dispatch. No argument dumps, transcript, prompt, or access-log query string.
    if "x-havencore-dashboard" in request.headers:
        visits.deny(403)
    if (
        request.url.query
        or request.headers.get("content-type", "").split(";")[0] != "application/json"
    ):
        visits.deny(422)
    body = bytearray()
    async for chunk in request.stream():
        if len(body) + len(chunk) > 4096:
            visits.deny(413)
        body.extend(chunk)
    try:
        query = Question.model_validate(json.loads(body, object_pairs_hook=unique_fields))
    except (ValueError, RecursionError):
        visits.deny(422)
    return await search_camera_history(query, PhoneContext(reader))
