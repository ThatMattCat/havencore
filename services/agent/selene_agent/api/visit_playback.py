"""Project silent visit recordings independently of optional Clear measurements."""

import hmac
from bisect import bisect_right
from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal, get_args
from uuid import UUID

from pydantic import Field

from selene_agent.utils.conversation_db import conversation_db

from . import visit_models as wire
from .visit_recap import Animal

Vehicle = Literal["bicycle", "car", "motorcycle", "bus", "truck"]
Unit = Annotated[float, Field(ge=0, le=1)]
Milliseconds = Annotated[int, Field(ge=0, le=2**31 - 1)]
Interval = tuple[Milliseconds, Milliseconds]


class PlaybackQuery(wire.Target):
    version: str = Field(pattern="^[0-9a-f]{64}$")


class IndexQuery(PlaybackQuery):
    annotations: bool = False


class Sample(wire.Record):
    ms: Milliseconds
    end_ms: Milliseconds
    box: tuple[Unit, Unit, Unit, Unit]
    score: Unit
    detail: Animal | Vehicle | None = None


class Measurements(wire.Record):
    member_id: UUID
    anchor_id: UUID
    anchor_ms: Milliseconds
    label: Literal["person", "animal", "vehicle"]
    samples: list[Sample] = Field(min_length=1, max_length=8192)


class SourceStroke(Measurements):
    segment: int = Field(gt=0)


class Stroke(Measurements):
    identity_observation_id: UUID | None = None
    person_name: str | None = None


class Coverage(wire.Recording):
    schema_version: Literal[1]
    camera: wire.Camera
    visit_id: UUID
    parts: list[Interval] = Field(max_length=262144)
    gaps: list[Interval] = Field(max_length=262145)


class SourceIndex(Coverage):
    revision: wire.Revision
    strokes: list[SourceStroke] | None = Field(None, max_length=8192)


class Index(Coverage):
    path_version: str
    strokes: list[Stroke] | None = None


def _validate(index, visit, annotations):
    from .camera_visits import deny

    if (
        (index.camera, index.visit_id, index.revision) != (visit.camera, visit.visit_id, visit.revision)
        or any(getattr(index, key) != getattr(visit.recording, key) for key in wire.Recording.model_fields)
        or (index.strokes is not None) != annotations
        or index.parts != sorted(index.parts)
        or index.gaps != sorted(index.gaps)
    ):
        deny(502)
    cursor = 0
    for start, end in sorted(index.parts + index.gaps):
        if start != cursor or end <= start:
            deny(502)
        cursor = end
    if cursor != index.duration_ms:
        deny(502)

    anchors = {o.id: o for o in visit.observations if o.kind == "object" and o.source == "clear"}
    starts = [start for start, _ in index.parts]
    gap_ends = [end for _, end in index.gaps]
    previous = {}
    total = 0
    for stroke in index.strokes or ():
        anchor = anchors.get(stroke.anchor_id)
        if (
            not anchor
            or anchor.member_id != stroke.member_id
            or anchor.label != stroke.label
            or anchor.observed_at - index.review_at != timedelta(milliseconds=stroke.anchor_ms)
            or stroke.anchor_ms > stroke.samples[0].ms
            or bisect_right(gap_ends, stroke.samples[0].ms) != bisect_right(gap_ends, stroke.samples[-1].ms)
        ):
            deny(502)
        for sample in stroke.samples:
            total += 1
            left, top, right, bottom = sample.box
            part = bisect_right(starts, sample.ms) - 1
            if (
                total > 8192
                or part < 0
                or not previous.get(stroke.member_id, 0) <= sample.ms < sample.end_ms <= index.parts[part][1]
                or left >= right
                or top >= bottom
                or (sample.detail in get_args(Animal) and stroke.label != "animal")
                or (sample.detail in get_args(Vehicle) and stroke.label != "vehicle")
            ):
                deny(502)
            previous[stroke.member_id] = sample.end_ms


async def _strokes(index, visit, people):
    # A stroke never supplies its own identity. Join only one current Clear
    # decision on this very member and reliable segment. Omit missing profiles.
    decisions = {}
    if people:
        # Never trust a segment number without a measurement on the very
        # picture that produced the decision.
        measured = {
            (stroke.member_id, stroke.segment, timedelta(milliseconds=sample.ms))
            for stroke in index.strokes
            if stroke.label == "person"
            for sample in stroke.samples
        }
        for row in visit.observations:
            key = (row.member_id, row.segment)
            if (
                row.kind == "object"
                and row.source == "clear"
                and row.label == "person"
                and row.decision_id
                and row.decision
                and (*key, row.observed_at - index.review_at) in measured
            ):
                decisions[key] = None if key in decisions else row
    profiles = {
        row.id: row.decision.person_id
        for row in decisions.values()
        if row and row.decision.outcome == "identified" and row.decision.person_id
    }
    names = {}
    if profiles:
        rows = await conversation_db.pool.fetch(
            "SELECT id, name FROM people WHERE id=ANY($1::uuid[])", list(set(profiles.values()))
        )
        names = {row["id"]: row["name"] for row in rows}
    result = []
    for source in index.strokes:
        row = decisions.get((source.member_id, source.segment))
        name = names.get(profiles.get(row.id)) if row and source.label == "person" else None
        result.append(
            Stroke(
                member_id=source.member_id,
                anchor_id=source.anchor_id,
                anchor_ms=source.anchor_ms,
                label=source.label,
                samples=source.samples,
                identity_observation_id=row.id if name else None,
                person_name=name,
            )
        )
    return result


async def read(request, reader, visit_id, recording_id, query, *, part=None):
    from . import camera_visits as visits

    if not reader.dashboard and "x-havencore-dashboard" in request.headers:
        visits.deny(403)
    reader.require(query.camera)
    if query.camera not in reader.access.clip_cameras:
        visits.deny(403)
    detail, visit = await visits._visit(reader, query.camera, visit_id)
    if not hmac.compare_digest(query.version, visits._path_version(reader, detail, visit.revision)):
        visits.deny(409)
    if not detail.recording or detail.recording.recording_id != recording_id:
        visits.deny()
    await reader.check()
    path = f"/visits/{visit_id}/recordings/{recording_id}"
    params = {"camera": query.camera, "revision": visit.revision}
    if part is None:
        index = await visits._read(SourceIndex, path, annotations=str(query.annotations).lower(), **params)
        _validate(index, visit, query.annotations)
        strokes = None
        if query.annotations:
            await reader.check()
            strokes = await _strokes(index, visit, reader.access.people)
        result = Index(
            schema_version=1,
            camera=query.camera,
            visit_id=visit_id,
            path_version=query.version,
            **detail.recording.model_dump(),
            parts=index.parts,
            gaps=index.gaps,
            strokes=strokes,
        )
    else:
        if not 0 <= part < 262144:
            visits.deny()
        data = await visits._request(f"{path}/parts/{part}", params, media_type="video/mp4")
        ranges = [] if "if-range" in request.headers else request.headers.getlist("range")
        result = visits._media(data, "video/mp4", ranges)

    # Publication, corrections, grouping, erasure and permission changes can
    # race even a suffix range. No bytes or identity leave before this check.
    latest, revision = await visits._detail(reader, query.camera, visit_id)
    await reader.check()
    if revision != visit.revision:
        visits.deny(409)
    if latest.recording != detail.recording or detail.recording.expires_at <= datetime.now(UTC):
        visits.deny()
    return result
