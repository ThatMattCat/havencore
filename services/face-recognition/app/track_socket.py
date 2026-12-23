"""Optional same-user Unix socket for the read-only track matcher. No HTTP routes."""

import asyncio
import hashlib
import json
import os
import re
import socket
import stat
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID

import camera_guard
import config
import gallery
from db import db
from pipeline import embedder
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator
from track_matcher import TrackMatcher


class _Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class _Geometry(_Model):
    width: int = Field(ge=1, le=16384)
    height: int = Field(ge=1, le=16384)
    owner: tuple[int, int, int, int]

    @model_validator(mode="after")
    def bounded(self):
        x, y, u, v = self.owner
        if not (
            0 <= x < u <= self.width
            and 0 <= y < v <= self.height
            and self.width * self.height <= 2 << 20
        ):
            raise ValueError("invalid head geometry")
        return self


class _Request(_Model):
    schema_version: int = Field(ge=1, le=1)
    request_id: UUID
    run_id: UUID | None = None
    camera: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    views: list[_Geometry] = Field(min_length=1, max_length=3)


class _Hold(_Model):
    """Pixel-free publication check. Only the locked producer can request it."""

    schema_version: int = Field(ge=2, le=2)
    request_id: UUID
    run_id: UUID
    camera: str = Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")
    model: str = Field(pattern=r"^[a-f0-9]{64}$")
    gallery: str = Field(pattern=r"^[a-f0-9]{64}$")


_HEADER = TypeAdapter(_Request | _Hold)


@dataclass(frozen=True)
class _Head:
    width: int
    height: int
    owner: tuple[int, int, int, int]
    rgb: bytes = field(repr=False)


async def gallery_revision():
    # Include row versions so an in-place vector rebuild invalidates old work.
    # Sample on both sides of inference without blocking gallery edits on GPU work.
    async with gallery.lock:
        return await _locked_revision()


async def _locked_revision():
    return await db.pool.fetchval("""
        SELECT encode(sha256(convert_to(coalesce(string_agg(
            id::text || person_id::text || qdrant_point_id::text || xmin::text,
            ',' ORDER BY id), ''), 'UTF8')), 'hex') FROM face_images
    """)


def _model_revision(weights, entity):
    params = [
        1,
        weights,
        config.MODEL_PACK,
        config.DET_SIZE,
        config.MATCH_THRESHOLD,
        config.MATCH_MARGIN,
        config.QUALITY_FLOOR,
        config.QUALITY_PROFILES[entity].model_dump(),
    ]
    return hashlib.sha256(
        json.dumps(params, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


class _Listener:
    def __init__(self, profiles, weights):
        self.matcher = TrackMatcher(profiles)
        self.models = {
            key: _model_revision(weights, entity) for key, entity in profiles.items()
        }
        self.active = None

    async def request(self, reader, writer):
        header = _HEADER.validate_json(await reader.readline())
        camera_guard.check_match(header.camera, header.run_id)
        model = self.models[header.camera]
        if isinstance(header, _Hold):
            # Deletion takes the gallery lock before calling the camera. Never
            # wait for it while the camera holds its publication transaction.
            if (
                gallery.lock.locked()
                or not self.matcher.healthy()
                or model != header.model
            ):
                return
            async with gallery.lock:
                if await _locked_revision() != header.gallery:
                    return
                camera_guard.check_match(header.camera, header.run_id)
                writer.write(header.request_id.hex.encode() + b"\n")
                await writer.drain()
                # EOF follows commit/rollback. The one-second request limit
                # also bounds a stalled or disconnected camera writer.
                await reader.read(1)
            return
        heads = []
        for view in header.views:
            rgb = await reader.readexactly(3 * view.width * view.height)
            heads.append(_Head(view.width, view.height, view.owner, rgb))
        if await reader.read(1):
            raise ValueError("extra data")
        revision = await gallery_revision()
        camera_guard.check_match(header.camera, header.run_id)
        result = await self.matcher.match(header.camera, tuple(heads))
        if await gallery_revision() != revision:
            raise ValueError("gallery changed during match")
        camera_guard.check_match(header.camera, header.run_id)
        if result.get("person_id"):
            result["person_id"] = str(result["person_id"])
        return (
            json.dumps(
                {
                    "schema_version": 1,
                    "request_id": str(header.request_id),
                    "revisions": {"model": model, "gallery": revision},
                    "result": result,
                },
                allow_nan=False,
            ).encode()
            + b"\n"
        )

    async def accept(self, reader, writer):
        task = asyncio.current_task()
        try:
            if self.active is not None:
                writer.write(b"busy\n")
                return
            self.active = task
            reply = await asyncio.wait_for(self.request(reader, writer), 1.0)
            if reply:
                writer.write(reply)
                await writer.drain()
        except BlockingIOError:
            writer.write(b"busy\n")
        except Exception:  # noqa: BLE001 - no validation, pixel or backend details
            return
        finally:
            if self.active is task:
                self.active = None
            writer.close()


def _profiles(pairs):
    profiles = dict(pairs)
    if not 1 <= len(profiles) == len(pairs) <= 32 or not all(
        re.fullmatch(r"[a-z][a-z0-9_]{0,47}", key) and isinstance(entity, str)
        for key, entity in profiles.items()
    ):
        raise ValueError("invalid profile map")
    return profiles


@asynccontextmanager
async def serve(directory=Path("/run/haven-face")):
    raw = os.getenv("FACE_REC_TRACK_PROFILES")
    if not raw:
        yield
        return
    info = directory.lstat()
    if (
        not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError("private matcher directory required")
    profiles = json.loads(raw, object_pairs_hook=_profiles)
    if not isinstance(profiles, dict):
        raise TypeError("expected profile map")
    camera_guard.check_profiles(profiles)
    listener = _Listener(profiles, await asyncio.to_thread(embedder.weights_revision))
    path = directory / "matcher.sock"
    # Pre-bind so a second worker cannot unlink a running listener.
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        try:
            path.chmod(0o600)
            server = await asyncio.start_unix_server(
                listener.accept, sock=sock, limit=1024, backlog=4
            )
            async with server:
                yield
        finally:
            path.unlink(missing_ok=True)
            if listener.active is not None:
                await asyncio.gather(listener.active, return_exceptions=True)
