"""Private, on-demand analysis of closed visits. No background reads or delivery."""

import asyncio
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import AwareDatetime

from selene_agent.autonomy import camera_movement as movement
from selene_agent.autonomy import camera_parcels as parcels
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.autonomy.camera_policy import Settings
from selene_agent.autonomy.camera_rules import Context, Model
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.utils.device_registry import device_registry

from . import camera_visits as visits
from . import visit_models as wire
from . import visit_recap

_PROFILES = Path("/run/camera-scenes")
_INTERACTIVE = {
    "/api/chat",
    "/v1/chat/completions",
    "/api/stt/transcribe",
    "/api/tts/speak",
    "/api/tts/speak/stream",
    "/api/tts/announce",
}


class Runtime:
    def __init__(self, state):
        self.state = state
        self.interactive = 0
        self.queue = scenes.SceneQueue(busy=self.busy)
        self.doorstep = asyncio.Lock()

    def busy(self):
        pool = getattr(self.state, "session_pool", None)
        return self.interactive > 0 or (pool is not None and pool.busy())


class _Activity:
    """Count HTTP work through the final streamed chunk, including cancellation."""

    def __init__(self, app, runtime):
        self.app = app
        self.runtime = runtime

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope["path"] not in _INTERACTIVE:
            return await self.app(scope, receive, send)
        self.runtime.interactive += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.runtime.interactive -= 1


def install(app):
    app.state.visit_analysis = Runtime(app.state)
    app.add_middleware(_Activity, runtime=app.state.visit_analysis)


class Baseline(Model):
    clear_visit: UUID
    clear_clip: UUID
    region: tuple[float, float, float, float]


class Profile(movement.Profile):
    glimmer: bool = False
    doorstep: Baseline | None = None

    def comparison(self):
        if self.doorstep:
            return parcels.Profile(
                camera=self.camera,
                config_revision=self.config_revision,
                policy_revision=self.policy_revision,
                approach_zone=self.approach_zone,
                **self.doorstep.model_dump(),
            )


def _profile(camera):
    path = _PROFILES / f"{camera}.json"
    if path.is_symlink() or not path.is_file():
        visits.deny()
    with path.open("rb") as source:
        data = source.read(8193)
    if len(data) > 8192:
        visits.deny()
    fields = json.loads(data, object_pairs_hook=unique_fields)
    profile = Profile.model_validate_json(json.dumps(fields, allow_nan=False))
    if profile.camera != camera:
        visits.deny()
    return profile


async def _settings(camera):
    try:
        profile = await asyncio.to_thread(_profile, camera)
        row = await device_registry._pool.fetchrow(
            "SELECT revision,settings FROM camera_policies WHERE camera=$1", camera
        )
        if not row or row["revision"] != profile.policy_revision:
            visits.deny()
        return (
            profile,
            profile.comparison(),
            Settings.model_validate_json(row["settings"]),
        )
    except (OSError, ValueError, RecursionError, OverflowError):
        visits.deny()


class Fact(wire.Record):
    kind: str
    at: AwareDatetime
    observation_ids: tuple[UUID, ...]
    text: str


class Description(wire.Record):
    at: AwareDatetime
    observation_id: UUID
    evidence_id: UUID
    expires_at: AwareDatetime
    text: str


class Comparison(wire.Record):
    kind: str
    text: str
    evidence_id: UUID
    before: AwareDatetime
    after: AwareDatetime
    expires_at: AwareDatetime


class Analysis(wire.Record):
    schema_version: Literal[1] = 1
    camera: wire.Camera
    visit_id: UUID
    movement: list[Fact]
    description: Description | None = None
    doorstep: list[Comparison]


async def _compare(reader, target, profile, now):
    """Discover intervening visits on the server. Never accept a client-selected subset."""
    first = target
    if profile.clear_visit != target.scene.visit_id:
        first = await scenes.read_snapshot(reader, profile.camera, profile.clear_visit)
    clear = next(
        (c for c in first.detail.evidence if c.evidence_id == profile.clear_clip), None
    )
    until = max(
        (c.end_at for c in target.detail.evidence if c.end_at <= now), default=None
    )
    if (
        not clear
        or not until
        or not timedelta(0) < until - clear.start_at <= timedelta(days=1)
    ):
        return []

    async def window():
        feed = await visit_recap.read_feed(
            reader, profile.camera, clear.start_at, until
        )
        visit_recap.validate_samples(feed)
        await reader.check()
        return feed

    feed = await window()
    ids = {row.visit_id for row in feed.items}
    clocks = {(row.run_id, row.epoch) for row in feed.items if row.kind == "object"}
    if (
        feed.partial
        or len(ids) > parcels.MAX_CLIPS
        or len(clocks) != 1
        or any(row.config_revision != profile.config_revision for row in feed.items)
        or not {profile.clear_visit, target.scene.visit_id} <= ids
    ):
        return []
    report = await parcels.track(
        reader,
        profile,
        parcels.Review(at=until, visit_ids=tuple(sorted(ids))),
        expected=(first.scene, target.scene),
    )
    if await window() != feed:
        return []
    return [
        Comparison(
            kind=f.kind,
            text=f.text,
            evidence_id=f.after.evidence_id,
            before=f.before.at,
            after=f.after.at,
            expires_at=report.expires_at,
        )
        for f in report.findings
        if f.visit_id == target.scene.visit_id
        and f.before
        and f.after
        and f.before.at >= clear.start_at
    ]


async def read(runtime: Runtime, principal: visits.Reader, camera: str, visit_id: UUID):
    principal.require(camera)
    pins = await _settings(camera)
    profile, comparison, policy = pins

    async def check():
        if await _settings(camera) != pins:
            visits.deny()
        await principal.check()

    # Even a people reviewer gets an identity-free, camera-local interpretation.
    # Authorize against the original grant set on every check.
    clips = camera in principal.access.clip_cameras
    reader = visits.Reader(
        wire.Access(
            visit_cameras=[camera],
            clip_cameras=[camera] if clips else [],
            sound_cameras=[],
            people=False,
        ),
        check,
    )
    await reader.check()
    target = await scenes.read_snapshot(reader, camera, visit_id)
    if not target.scene.closed or target.config_revision != profile.config_revision:
        visits.deny()
    context = Context(at=datetime.now(UTC))

    summary = await movement.summarize(
        reader,
        visit_id,
        profile,
        policy,
        context,
        expected=target.scene,
        queue=runtime.queue if clips and profile.glimmer else None,
    )

    doorstep = []

    async def check_idle():
        await check()
        if runtime.busy():
            visits.deny(503)

    if (
        comparison
        and target.detail.evidence
        and not runtime.busy()
        and not runtime.doorstep.locked()
    ):
        try:
            async with runtime.doorstep, asyncio.timeout(15):
                doorstep = await _compare(
                    replace(reader, check=check_idle), target, comparison, context.at
                )
        except HTTPException as error:
            if error.status_code not in (404, 502, 503):
                raise
        except (TimeoutError, ValueError, OSError):
            pass

    latest = await scenes.read_snapshot(reader, camera, visit_id)
    if latest != target:
        visits.deny()
    now = datetime.now(UTC)
    result = Analysis(
        camera=camera,
        visit_id=visit_id,
        movement=[
            Fact(kind=f.kind, at=f.at, observation_ids=f.observation_ids, text=f.text)
            for f in summary.findings
        ],
        doorstep=[item for item in doorstep if item.expires_at > now],
    )
    hint = summary.description
    if hint:
        clip = next(
            c for c in latest.detail.evidence if c.evidence_id == hint.evidence_id
        )
        if clip.expires_at > now:
            result.description = Description(
                at=hint.at,
                observation_id=hint.observation_id,
                evidence_id=hint.evidence_id,
                text=hint.text,
                expires_at=clip.expires_at,
            )
    return result
