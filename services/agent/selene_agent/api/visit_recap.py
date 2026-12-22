"""Per-reader activity totals and wildlife encounters. No stored derivatives."""

import asyncio
from collections import defaultdict
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID

from pydantic import AwareDatetime, Field, StrictBool

from . import visit_models as wire

Animal = Literal["bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"]


class Window(wire.Target):
    until: AwareDatetime | None = None


class Sample(wire.Record):
    camera: wire.Camera
    visit_id: UUID
    run_id: UUID
    config_revision: wire.Revision
    epoch: int
    id: UUID
    member_id: UUID
    observed_at: AwareDatetime
    kind: Literal["object", "ha", "gap", "sound"]
    label: wire.Label
    score: float | None = Field(None, ge=0, le=1)
    animal_type: Animal | None = None
    preview: StrictBool


class Feed(wire.Record):
    schema_version: Literal[1]
    camera: wire.Camera
    since: AwareDatetime
    until: AwareDatetime
    sound: StrictBool
    clips: StrictBool
    partial: StrictBool
    items: list[Sample] = Field(max_length=4096)


class Source(wire.Record):
    visit_id: UUID
    observed_at: AwareDatetime


class Frame(Source):
    observation_id: UUID


class Preview(Frame):
    schema_version: Literal[1] = 1
    camera: wire.Camera
    expires_at: AwareDatetime
    png: str


class Encounter(wire.Record):
    started_at: AwareDatetime
    last_at: AwareDatetime
    sightings: int
    assessment: Literal["possible", "conflicting", "insufficient", "sensor_only"]
    species: Animal | None
    sources: list[Source]
    preview: Frame | None


class Recap(wire.Record):
    schema_version: Literal[1] = 1
    camera: wire.Camera
    since: AwareDatetime
    until: AwareDatetime
    partial: bool
    visits: int
    by_label: dict[wire.Label, int]
    gaps: int
    encounters: list[Encounter]


def assess_species(rows: list[Sample]):
    types = set()
    strong = defaultdict(set)
    objects = False
    for row in rows:
        if row.kind != "object":
            continue
        objects = True
        if row.animal_type:
            types.add(row.animal_type)
            if (row.score or 0) >= 0.8:
                strong[row.member_id].add(row.observed_at)
    species = None
    if len(types) > 1:
        assessment = "conflicting"
    elif any(len(times) >= 2 for times in strong.values()):
        assessment = "possible"
        species = next(iter(types))
    else:
        assessment = "insufficient" if objects else "sensor_only"
    return assessment, species


def _encounter(rows: list[Sample]) -> Encounter:
    sources = {}
    best = None
    for row in rows:
        if row.visit_id not in sources:
            sources[row.visit_id] = Source(visit_id=row.visit_id, observed_at=row.observed_at)
        if row.preview and (best is None or (row.score or 0) > (best.score or 0)):
            best = row
    assessment, species = assess_species(rows)
    return Encounter(
        started_at=rows[0].observed_at,
        last_at=rows[-1].observed_at,
        sightings=len(rows),
        assessment=assessment,
        species=species,
        sources=list(sources.values()),
        preview=Frame(visit_id=best.visit_id, observation_id=best.id, observed_at=best.observed_at)
        if best
        else None,
    )


def validate_samples(feed: Feed):
    from .camera_visits import deny

    seen = set()
    for row in feed.items:
        if (
            row.camera != feed.camera
            or not feed.since <= row.observed_at < feed.until
            or row.id in seen
            or (row.kind == "sound") != (row.label in wire.SOUNDS)
            or (row.kind == "gap") != (row.label == "coverage")
            or (row.kind == "sound" and not feed.sound)
            or (row.preview and not feed.clips)
            or ((row.preview or row.animal_type) and (row.label != "animal" or row.kind != "object"))
        ):
            deny(502)
        seen.add(row.id)


def summarize(feed: Feed) -> Recap:
    validate_samples(feed)
    by_label = defaultdict(set)
    visits = set()
    encounters, group = [], []
    gaps = 0
    stream = None
    for row in sorted(feed.items, key=lambda r: (r.observed_at, r.kind != "gap", r.id)):
        if row.kind == "gap":
            gaps += 1
            stream = None
            continue
        visits.add(row.visit_id)
        by_label[row.label].add(row.visit_id)
        if row.label != "animal":
            continue
        key = row.run_id, row.epoch, row.config_revision
        if group and (
            key != stream
            or row.observed_at - group[-1].observed_at > timedelta(minutes=5)
            or row.observed_at - group[0].observed_at >= timedelta(minutes=30)
        ):
            encounters.append(_encounter(group))
            group = []
        stream = key
        group.append(row)
    if group:
        encounters.append(_encounter(group))
    return Recap(
        camera=feed.camera,
        since=min(r.observed_at for r in feed.items) if feed.partial and feed.items else feed.since,
        until=feed.until,
        partial=feed.partial,
        visits=len(visits),
        by_label={label: len(ids) for label, ids in sorted(by_label.items())},
        gaps=gaps,
        encounters=encounters[::-1],
    )


async def read_feed(reader, camera, since, until, *, previews=False) -> Feed:
    from . import camera_visits as visits

    reader.require(camera)
    sound = camera in reader.access.sound_cameras
    clips = previews and camera in reader.access.clip_cameras
    feed = await visits._read(
        Feed,
        "/recap",
        camera=camera,
        since=since.isoformat(),
        until=until.isoformat(),
        sound=str(sound).lower(),
        clips=str(clips).lower(),
    )
    if (feed.camera, feed.since, feed.until, feed.sound, feed.clips) != (
        camera,
        since,
        until,
        sound,
        clips,
    ):
        visits.deny(502)
    return feed


async def read(reader, window: Window) -> Recap:
    from . import camera_visits as visits

    try:
        until = (window.until or datetime.now(UTC)).astimezone(UTC)
        since = until - timedelta(days=1)
    except OverflowError:
        visits.deny(422)
    feed = await read_feed(reader, window.camera, since, until, previews=True)
    result = summarize(feed)
    await reader.check()
    return result


# Gallery reads never enqueue vision work. Bound the number of local decoders.
_decoders = asyncio.Semaphore(2)


async def preview(reader, camera, visit_id, observation_id) -> Preview:
    from selene_agent.autonomy.camera_scenes import MILLISECOND, Scene, decode_clip
    from selene_agent.autonomy.camera_scenes import Source as Clip

    from . import camera_visits as visits

    reader.require(camera)
    if camera not in reader.access.clip_cameras:
        visits.deny(403)
    detail, revision = await visits._detail(reader, camera, visit_id)
    row = next((r for r in detail.observations if r.id == observation_id), None)
    if not row or row.kind != "object" or row.label != "animal" or row.validity != "current":
        visits.deny()
    gaps = [r.observed_at for r in detail.observations if r.kind == "gap"]
    item = next(
        (
            c
            for c in detail.evidence
            if c.kind == "clip"
            and c.member_id == row.member_id
            and c.start_at <= row.observed_at < c.end_at
            and not any(c.start_at <= gap < c.end_at for gap in gaps)
        ),
        None,
    )
    if not item:
        visits.deny()
    await reader.check()
    scene = Scene(camera, visit_id, revision, (), tuple(gaps))
    clip = Clip(item.evidence_id, item.start_at, item.end_at, item.expires_at)
    if _decoders.locked():
        visits.deny(503)
    try:
        async with _decoders, asyncio.timeout(18):
            selected = await decode_clip(
                scene, clip, at_ms=(row.observed_at - clip.start) // MILLISECOND, mode="instant"
            )
            (png,) = selected.media
    except (ValueError, OSError, TimeoutError):
        visits.deny(503)
    latest, current = await visits._detail(reader, camera, visit_id)
    await reader.check()
    if (
        current != revision
        or row not in latest.observations
        or item not in latest.evidence
        or item.expires_at <= datetime.now(UTC)
    ):
        visits.deny()
    return Preview(
        camera=camera,
        visit_id=visit_id,
        observation_id=observation_id,
        observed_at=row.observed_at,
        expires_at=item.expires_at,
        png=png,
    )
