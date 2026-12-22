"""One shadow camera per paired operation. Never proxy the household catalog."""

import hashlib
import json
import re
import secrets
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import ConfigDict, Field

from selene_agent.api import camera_setup
from selene_agent.api.camera_visits import PrivateRoute, deny
from selene_agent.api.visit_models import Camera, Record, Revision, Target

_PRESETS = {"entry", "driveway", "panoramic_yard"}
Point = Annotated[list[float], Field(min_length=2, max_length=2)]
Polygon = Annotated[list[Point], Field(min_length=3, max_length=32)]
CaptureKey = Literal["detect_fps", "pre_roll_s", "post_roll_s", "ring_mib"]
RetentionKey = Literal["known", "unidentified", "thumbnail", "clip"]


class Input(Record):
    id: Camera
    label: Camera


class Region(Record):
    id: Camera
    polygon: Polygon


class Zone(Region):
    min_score: float | None = None


class Line(Record):
    id: Camera
    points: list[Point] = Field(min_length=2, max_length=2)


class Geometry(Record):
    zones: list[Zone]
    masks: list[Region]
    lines: list[Line]


class Draft(Record):
    profile: Camera
    capture: dict[CaptureKey, int]
    min_score: float | None
    ha_inputs: list[Input]
    reverse_streams: bool
    listen: bool
    sounds: list[Camera]
    max_bytes: int
    retention: dict[RetentionKey, int]
    geometry: Geometry | None = None


class Snapshot(Record):
    enabled: bool
    profile: Camera
    inputs: list[str]
    reverse_streams: bool
    listen: bool
    sounds: list[Camera]
    max_bytes: int
    known_seconds: int
    unidentified_seconds: int
    clip_seconds: int
    thumbnail_seconds: int
    detect_fps: int | None = None
    pre_roll_s: int | None = None
    post_roll_s: int | None = None
    ring_mib: int | None = None
    min_score: float | None = None
    origins: dict[CaptureKey | Literal["min_score"], Camera] | None = None
    spatial: bool | None = None


class CameraSetup(Record):
    id: Camera
    adapter: Camera
    video: bool
    main: bool
    max_fps: int
    microphone: bool
    sounds: list[Camera]
    inputs: list[Input]
    effective: Snapshot | None
    draft: Draft
    host_masks: list[Polygon]
    projected: bool


class Fact(Record):
    kind: Camera
    at_ms: int
    zone: Camera | None = None
    line: Camera | None = None
    direction: Camera | None = None
    duration_ms: int | None = None


class Walk(Record):
    samples: int
    masked: int
    outside: int
    facts: list[Fact]


class Replay(Record):
    before: Walk | None
    after: Walk | None


class Preview(Record):
    before: Snapshot | None
    after: Snapshot
    previous_examples: list[str]
    examples: list[str]
    keep_readers: bool
    mask_changed: bool
    may_uncover: bool
    replay: Replay | None


class Change(Record):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: Literal[1]
    action: Literal["test", "preview", "publish", "pause"]
    camera: Camera
    expected: Revision
    name: Camera | None = None
    role: Literal["main", "sub"] | None = None
    draft: dict | None = None
    restore: Revision | None = None
    replay: dict | None = None
    review: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")


@dataclass(frozen=True)
class Editor:
    pairing: UUID
    cameras: list[str]
    check: Callable[[], Awaitable[None]]

    def require(self, camera):
        if camera not in self.cameras:
            deny(403)


@dataclass(frozen=True)
class Review:
    expires: float
    token: str
    digest: bytes
    supervisor: str


# Single-use, short-lived and local to the agent. On a restart or a different
# worker the phone has to preview again. No draft or bearer is retained.
_reviews: dict[UUID, Review] = {}


def _digest(body):
    reviewed = {k: v for k, v in body.items() if k not in ("action", "review")}
    return hashlib.sha256(json.dumps(reviewed, sort_keys=True, allow_nan=False).encode()).digest()


async def _settings(camera):
    catalog = await camera_setup.setup_request()
    try:
        rows = [c for c in catalog["cameras"] if c["id"] == camera]
        if not rows:
            deny(404)
        if len(rows) != 1:
            deny(502)
        row = CameraSetup.model_validate(rows[0], strict=True)
        revision = catalog["revision"]
        if type(revision) is not int or revision <= 0:
            deny(502)
        # Only offer version numbers. Names can refer to another camera.
        history = [
            h["revision"]
            for h in catalog["history"][:50]
            if type(h["revision"]) is int and 0 < h["revision"] < revision
        ]
        return {
            "schema_version": 1,
            "revision": revision,
            "camera": row.model_dump(exclude_unset=True),
            "history": history,
            "profiles": sorted(_PRESETS | {row.draft.profile}),
        }
    except (ValueError, KeyError, TypeError):
        deny(502)


def _result(change, result, editor, digest, current):
    try:
        if result.get("camera", change.camera) != change.camera:
            deny(502)
        reply = {"schema_version": 1, "camera": change.camera}
        if change.action == "test":
            if result["role"] != change.role or any(
                type(result[k]) is not int or result[k] <= 0 for k in ("width", "height")
            ):
                deny(502)
            return dict(reply, role=change.role, width=result["width"], height=result["height"])
        if change.action != "preview":
            revision = result["revision"]
            if type(revision) is not int or revision <= change.expected:
                deny(502)
            return dict(reply, revision=revision)
        preview = Preview.model_validate(result | {"before": result["before"] or None}, strict=True)
        before = preview.before.model_dump(exclude_unset=True) if preview.before else None
        if before != current["effective"] or current["video"] != (preview.replay is not None):
            deny(502)
        blocked = bool(result["blocked"])
        token = None
        if not blocked:
            proof = result["review"]
            if not re.fullmatch("[0-9a-f]{64}", proof):
                deny(502)
            now = time.monotonic()
            for key, review in list(_reviews.items()):
                if review.expires <= now:
                    del _reviews[key]
            token = secrets.token_hex(32)
            _reviews[editor.pairing] = Review(now + 120, token, digest, proof)
        return dict(reply, **preview.model_dump(exclude_unset=True), blocked=blocked, review=token)
    except (ValueError, KeyError, TypeError):
        deny(502)


def routes(authorize):
    router = APIRouter(prefix="/camera-setup", route_class=PrivateRoute)
    Current = Annotated[Editor, Depends(authorize)]

    @router.get("/access")
    async def access(editor: Current):
        return {"schema_version": 1, "config_cameras": editor.cameras}

    @router.get("")
    async def settings(target: Annotated[Target, Query()], editor: Current):
        editor.require(target.camera)
        result = await _settings(target.camera)
        await editor.check()
        return result

    @router.post("")
    async def change(request: Request, editor: Current):
        body = await camera_setup.read_change(request)
        try:
            item = Change.model_validate(body)
            digest = _digest(body)
        except (ValueError, RecursionError):
            deny(422)
        editor.require(item.camera)
        if item.action == "pause" and body.keys() - {"schema_version", "camera", "expected", "action"}:
            deny(422)
        if item.action == "test" and not item.role:
            deny(422)
        if item.action in ("preview", "publish") and (
            not item.name or (item.draft is None) == (item.restore is None)
        ):
            deny(422)
        current = await _settings(item.camera)
        if current["revision"] != item.expected:
            deny(409)
        if item.draft is not None and item.draft.get("profile") not in current["profiles"]:
            deny(422)
        # The supervisor owns all geometry, input and budget validation. Check
        # the principal again after body upload and catalog I/O, before dispatch.
        await editor.check()
        if item.action == "publish":
            review = _reviews.pop(editor.pairing, None)
            if (
                not review
                or review.expires <= time.monotonic()
                or not item.review
                or not secrets.compare_digest(review.token, item.review)
                or review.digest != digest
            ):
                deny(409)
            body["review"] = review.supervisor
        elif item.action != "test":
            _reviews.pop(editor.pairing, None)
        try:
            result = await camera_setup.setup_request(body)
        except HTTPException as error:
            if error.status_code == 422:
                # Validation errors can include indices in household settings.
                deny(422)
            raise
        await editor.check()
        return _result(item, result, editor, digest, current["camera"])

    return router
