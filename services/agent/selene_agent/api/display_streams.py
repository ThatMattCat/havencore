"""Transient, paired access to one published HA camera. No frame or key cache."""
import asyncio
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
import re
import time
from uuid import UUID, uuid4

import aiohttp
from fastapi import HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field
from yarl import URL

from selene_agent.api import displays, rooms
from selene_agent.utils import camera_hls as hls, config
from selene_agent.utils.device_registry import CAMERA_ENTITY, Device, device_registry

_LIFETIME = 300
_LIMIT = 128
_NO_STORE = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")
    entity_id: str = Field(pattern=CAMERA_ENTITY, max_length=255)
    revision: int = Field(strict=True, ge=0)


class Playback(Selection):
    assignment: UUID
    local_opt_in: bool = Field(strict=True)


def _unsupported(mode):
    raise HTTPException(422, mode, headers=_NO_STORE)


async def _camera(key, *, check_hls=False, before_start=None):
    """Revalidate the one source, optionally probing or starting HLS."""
    async with rooms._client() as client, rooms._authenticated_socket(client) as ws:
        async def command(i, name, **params):
            await ws.send_json(dict(id=i, type=name, **params))
            reply = await ws.receive_json()
            if reply.get("id") != i or reply.get("success") is not True:
                raise rooms._failure()
            return reply["result"]

        entries = await command(1, "config/entity_registry/get_entries", entity_ids=[key])
        raw = await rooms._rest(client, "states/" + key)
        # Unregistered HA sources have a null entry. Match the catalog's
        # exclusion rules and never substitute a different entity by name.
        entry = entries[key] or {}
        if (raw["entity_id"] != key or entry.get("entity_id", key) != key
                or displays._excluded(entry, raw)):
            displays._deny()
        mode = displays._project(key, raw, ())["camera_mode"]
        if mode == "unavailable":
            displays._deny(410)
        if mode != "stream":
            _unsupported(mode)
        if not check_hls and not before_start:
            return
        capabilities = await command(2, "camera/capabilities", entity_id=key)
        types = capabilities["frontend_stream_types"]
        if not isinstance(types, list):
            raise rooms._failure()
        if "hls" not in types:
            _unsupported("unsupported" if types else "snapshot_only")
        if before_start:
            await before_start()
            source = await command(3, "camera/stream", entity_id=key, format="hls")
            path = source["url"]
            if not re.fullmatch(r"/api/hls/[a-f0-9]{1,128}/master_playlist\.m3u8", path):
                raise rooms._failure()
            return str(URL(config.HAOS_URL).origin()) + path.removesuffix(hls.MASTER)


async def select(device: Device, editor: str, body: Selection):
    if not await device_registry.editor_active(device.pairing_id, editor):
        displays._deny()
    if body.revision != device.dashboard_revision:
        displays._deny(409)
    await _camera(body.entity_id, check_hls=True)
    if not await device_registry.select_camera(device, editor, body.entity_id):
        displays._deny(409)
    return body


@dataclass
class _Stream:
    pairing: UUID
    request: Playback
    root: str = field(repr=False)
    deadline: float
    paths: dict[str, hls.Resource] = field(
        default_factory=lambda: {"master.m3u8": hls.Resource(hls.MASTER)}, repr=False
    )

    def check(self, device):
        if device.pairing_id != self.pairing:
            displays._deny()
        if time.monotonic() >= self.deadline:
            displays._deny(410)
        if (device.assignment != self.request.assignment
                or device.dashboard_revision != self.request.revision):
            displays._deny(409)

    def playlist(self, resource: hls.Resource, data: bytes):
        # Commit references only after validating the entire document.
        # Reuse IDs across sliding windows so the player can track segments.
        by_path = {v: k for k, v in self.paths.items()}
        refs = {}

        def reference(target):
            if target not in by_path:
                by_path[target] = uuid4().hex + "." + target.path.rsplit(".", 1)[1]
            local = by_path[target]
            refs[local] = target
            return local

        result = hls.rewrite(resource.path, data, reference, aac=resource.aac)
        if len(refs) > 126:
            raise ValueError()
        for local, target in refs.items():
            self.paths.pop(local, None)
            self.paths[local] = target
        while len(self.paths) > 128:
            oldest = next(k for k, v in self.paths.items() if v.path not in (hls.MASTER, hls.MEDIA))
            del self.paths[oldest]
        return result


_streams: dict[UUID, _Stream] = {}


async def _published(device, body):
    displays._require(device)
    if device.assignment != body.assignment or device.dashboard_revision != body.revision:
        displays._deny(409)
    saved = await displays._saved(device)
    if not saved or "stream" not in displays._access(saved.dashboard).get(body.entity_id, ()):
        displays._deny()


def _expire(stream_id):
    _streams.pop(stream_id, None)


async def start(device: Device, credential: str, body: Playback):
    if not body.local_opt_in:
        displays._deny()
    await _published(device, body)
    root = await _camera(body.entity_id, before_start=lambda: displays._recheck(device, credential))
    await displays._recheck(device, credential)
    for stream_id, stream in list(_streams.items()):
        if (time.monotonic() >= stream.deadline or
                stream.pairing == device.pairing_id and stream.request.entity_id == body.entity_id):
            _expire(stream_id)
    if len(_streams) >= _LIMIT:
        displays._deny(503)
    stream_id = uuid4()
    _streams[stream_id] = _Stream(device.pairing_id, body, root, time.monotonic() + _LIFETIME)
    asyncio.get_running_loop().call_later(_LIFETIME, _expire, stream_id)
    return {"stream_id": stream_id, "expires_at": datetime.now(timezone.utc) + timedelta(seconds=_LIFETIME)}


def stop(device: Device, stream_id: UUID):
    displays._require(device)
    stream = _streams.get(stream_id)
    if stream:
        stream.check(device)
        _expire(stream_id)


async def _download(root, path):
    # Only HA's private HLS token path goes upstream. No device credentials,
    # inherited cookies, query strings, redirects or caller-supplied URLs.
    if path in (hls.MASTER, hls.MEDIA):
        mime, limit = hls.PLAYLIST_TYPE, 128 * 1024
    elif path.endswith(".key"):
        mime, limit = "application/octet-stream", 16
    elif path == "init.mp4":
        mime, limit = "video/mp4", 1024 * 1024
    else:
        mime, limit = "video/iso.segment", 8 * 1024 * 1024
    timeout = aiohttp.ClientTimeout(total=15)
    async with aiohttp.ClientSession(timeout=timeout) as client:
        async with client.get(root + path, allow_redirects=False) as response:
            if response.status != 200 or "Content-Type" not in response.headers or response.content_type != mime:
                raise rooms._failure()
            data = bytearray()
            async for chunk in response.content.iter_chunked(65536):
                if len(data) + len(chunk) > limit:
                    raise rooms._failure()
                data.extend(chunk)
    return bytes(data), mime


async def fetch(device: Device, credential: str, stream_id: UUID, resource: str):
    stream = _streams.get(stream_id)
    if not stream:
        displays._deny(410)
    stream.check(device)
    target = stream.paths.get(resource)
    if not target:
        displays._deny(404)
    await _published(device, stream.request)
    try:
        data, mime = await _download(stream.root, target.path)
        target.validate(data)
        await _camera(stream.request.entity_id)
        # A slow playlist, segment or key must not outlive a removal, a
        # changed revision, a replacement player or a revoked pairing.
        await displays._recheck(device, credential)
        stream.check(device)
        if _streams.get(stream_id) is not stream:
            displays._deny(410)
        if mime == hls.PLAYLIST_TYPE:
            data = stream.playlist(target, data)
        return Response(content=data, media_type=mime, headers=_NO_STORE)
    except (aiohttp.ClientError, TimeoutError, ValueError):
        raise rooms._failure() from None
