"""Direct HA speakers. Only the pinned player can fetch a short-lived clip."""
import asyncio
from dataclasses import dataclass, field
import re
import secrets
import time
from urllib.parse import urlsplit
from uuid import UUID, uuid4, uuid5

import aiohttp
from fastapi import HTTPException, Request, Response

from selene_agent.api import rooms
from selene_agent.utils import config
from selene_agent.utils.device_registry import Device, device_registry

# MediaPlayerEntityFeature.VOLUME_SET | PLAY_MEDIA | STOP
_STOP = 4096
_GROUPING = 524288
_REQUIRED = 4 | 512 | _STOP
_TURN_ON = 128
_CAST_RECEIVER = "CC1AD845"  # PyChromecast APP_MEDIA_RECEIVER, launched by HA turn_on for audio.
# HA also classifies Cast groups as speakers. Only offer wake for known
# individual audio hardware, never for a group, TV or arbitrary power switch.
_CAST_SPEAKERS = {"Google Home Mini", "Google Home", "Google Home Max", "Google Nest Mini",
                  "Nest Mini", "Google Nest Audio", "Nest Audio"}
_WAKE_DELAYS = (0, .2, .4, .6, .8, 1, 1, 1, 1)
_EPOCH = uuid4()
_IDLE = ("idle", "on")
_MAX_BYTES = 24 * 1024 * 1024
_EXTENSIONS = {"audio/wav": "wav", "audio/mpeg": "mp3", "audio/mp4": "m4a",
               "audio/flac": "flac", "audio/ogg": "ogg", "audio/aac": "aac"}
_PRIVATE = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}


def _error(code=409):
    return HTTPException(code, "Speaker request unavailable", headers=_PRIVATE)


def _origin():
    url = urlsplit(config.SPEAKER_AUDIO_ORIGIN)
    if (url.scheme != "https" or not url.hostname or url.username is not None
            or url.path not in ("", "/") or url.query or url.fragment):
        raise _error(503)
    return f"https://{url.netloc}"


@dataclass
class Playback:
    id: UUID
    owner: UUID
    entity: str
    address: str
    name: str
    volume: int
    before: str
    url: str
    mime: str
    data: bytes | None = field(repr=False)
    created: float = field(default_factory=time.monotonic)
    fetched: bool = False
    observed: str | None = None
    finished: str | None = None

    def expire(self):
        self.data = None

    def report(self, state, volume):
        return dict(play_id=self.id, entity_id=self.entity, state=state, volume=volume)


# Single agent process, like the announcement store. Discard bytes independently
# of status metadata, even when neither the phone nor the player comes back.
_plays: dict[UUID, Playback] = {}
_busy: set[str] = set()


def _volume(raw):
    v = raw["attributes"].get("volume_level")
    return round(v * 100) if type(v) in (int, float) and 0 <= v <= 1 else None


def _name(raw):
    return raw["attributes"].get("friendly_name") or raw["entity_id"]


def _single(raw):
    a = raw["attributes"]
    members = a.get("group_members")
    if members is None and (a.get("supported_features") or 0) & _GROUPING:
        return False
    return (members in (None, [], [raw["entity_id"]])
            and not a.get("entity_id") and not a.get("assumed_state")
            and a.get("device_class") in (None, "speaker")
            and rooms._timestamp(raw.get("last_updated")) is not None)


def _ready(raw):
    a = raw["attributes"]
    return (_single(raw) and raw["state"] in _IDLE and _volume(raw) is not None
            and not a.get("is_volume_muted")
            and (a.get("supported_features") or 0) & _REQUIRED == _REQUIRED)


def _standby(raw):
    a = raw["attributes"]
    features = a.get("supported_features") or 0
    return (raw["state"] == "off" and a.get("device_class") == "speaker" and _single(raw)
            and not a.get("is_volume_muted") and not a.get("media_content_id")
            and features & (_REQUIRED | _TURN_ON) == (_REQUIRED | _TURN_ON))


async def _cast_ids(client):
    registry = await rooms._registries(client, "device", "entity")
    speakers = {d["id"] for d in registry["device"] if d.get("model") in _CAST_SPEAKERS}
    return {e["entity_id"]: e["unique_id"] for e in registry["entity"]
            if e.get("platform") == "cast" and e.get("unique_id") and e.get("device_id") in speakers}


def _pending(entity):
    return any(p.entity == entity and p.data and not p.fetched and time.monotonic() - p.created < 20
               for p in _plays.values())


def _revision(raw, address):
    # Also invalidate a selection on an owner remap or an agent restart.
    return uuid5(_EPOCH, repr((raw["entity_id"], _name(raw), raw["last_updated"], address)))


def _wake_revision(raw, address, cast_id):
    return uuid5(_revision(raw, address), f"wake:{cast_id}")


def _output(raw, address):
    return dict(entity_id=raw["entity_id"], name=_name(raw), volume=_volume(raw),
                revision=_revision(raw, address))


async def inventory(device: Device):
    _origin()
    async with rooms._client() as client:
        outputs = device.outputs
        states = {r["entity_id"]: r for r in await rooms._rest(client, "states") if r["entity_id"] in outputs}
        cast = {}
        if any(_standby(r) for r in states.values()):
            try:
                cast = await _cast_ids(client)
            except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, AttributeError):
                pass  # No verified Cast hardware. Keep already awake players usable.
        result = []
        for entity, address in outputs.items():
            raw = states.get(entity)
            row = dict(entity_id=entity, name=_name(raw) if raw else entity,
                       volume=_volume(raw) if raw else None, revision=None)
            if raw and entity not in _busy and not _pending(entity):
                if _ready(raw):
                    row = _output(raw, address)
                elif entity in cast and _standby(raw):
                    row["wake_revision"] = _wake_revision(raw, address, cast[entity])
            result.append(row)
        return result


async def _read(client, entity):
    raw = await rooms._rest(client, f"states/{entity}")
    if raw["entity_id"] != entity:
        raise _error(502)
    return raw


async def _authorize(owner, entity, address):
    if not await device_registry.can_play(owner, entity, address):
        raise _error(403)


async def _service(client, owner, entity, address, action, **params):
    await _authorize(owner, entity, address)
    await rooms._rest(client, "services/media_player/" + action, dict(entity_id=entity, **params))


async def wake(device: Device, entity: str, revision: UUID):
    """Start the Cast receiver only. The phone still has to review volume and send."""
    address = device.outputs.get(entity)
    if not address:
        raise _error(403)
    _origin()
    if entity in _busy or _pending(entity):
        raise _error()
    _busy.add(entity)
    try:
        async with rooms._client() as client:
            cast_id = (await _cast_ids(client)).get(entity)
            raw = await _read(client, entity)
            if not cast_id or not _standby(raw) or revision != _wake_revision(raw, address, cast_id):
                raise _error()
            before = rooms._timestamp(raw["last_updated"])
            name = _name(raw)
            await _service(client, device.pairing_id, entity, address, "turn_on")
            for delay in _WAKE_DELAYS:
                await asyncio.sleep(delay)
                raw = await _read(client, entity)
                a = raw["attributes"]
                if (not _single(raw) or _name(raw) != name or a.get("device_class") != "speaker"
                        or a.get("is_volume_muted") or raw["state"] not in ("off", *_IDLE)
                        or a.get("media_content_id") or a.get("app_id") not in (None, _CAST_RECEIVER)):
                    raise _error()
                if (_ready(raw) and rooms._timestamp(raw["last_updated"]) > before
                        and a.get("is_volume_muted") is False and a.get("app_id") == _CAST_RECEIVER):
                    await _authorize(device.pairing_id, entity, address)
                    return _output(raw, address)
            raise _error()
    finally:
        _busy.remove(entity)


async def _upload(request):
    mime = request.headers.get("content-type")
    if mime not in _EXTENSIONS:
        raise _error(415)
    data = bytearray()
    async for chunk in request.stream():
        if len(data) + len(chunk) > _MAX_BYTES:
            raise _error(413)
        data.extend(chunk)
    # Avoid sending mislabeled documents, video containers or playlists.
    valid = len(data) >= 12 and {
        "audio/wav": data[:4] == b"RIFF" and data[8:12] == b"WAVE",
        "audio/mpeg": data[:3] == b"ID3" or data[0] == 255 and data[1] & 0xe0 == 0xe0,
        "audio/mp4": data[4:8] == b"ftyp" and b"soun" in data and b"vide" not in data,
        "audio/flac": data[:4] == b"fLaC",
        "audio/ogg": data[:4] == b"OggS" and (b"OpusHead" in data[:256] or b"vorbis" in data[:256]),
        "audio/aac": data[0] == 255 and data[1] & 0xf6 == 0xf0,
    }[mime]
    if not valid:
        raise _error(415)
    return mime, bytes(data)


async def play(device: Device, play_id: UUID, entity: str, revision: UUID, volume: int, request: Request):
    address = device.outputs.get(entity)
    if not address:
        raise _error(403)
    origin = _origin()
    if entity in _busy or play_id in _plays or _pending(entity):
        raise _error()
    if len(_busy) + sum(p.data is not None for p in _plays.values()) >= 4:
        raise _error(429)
    _busy.add(entity)
    try:
        async with asyncio.timeout(30):
            mime, data = await _upload(request)
        async with rooms._client() as client:
            raw = await _read(client, entity)
            if not _ready(raw) or _revision(raw, address) != revision or play_id in _plays:
                raise _error()
            owner = device.pairing_id
            name = _name(raw)
            if _volume(raw) != volume:
                before = rooms._timestamp(raw["last_updated"])
                await _service(client, owner, entity, address, "volume_set", volume_level=volume / 100)
                for delay in (0, .25, .5, 1):
                    await asyncio.sleep(delay)
                    raw = await _read(client, entity)
                    if not _ready(raw) or _name(raw) != name:
                        raise _error()
                    if _volume(raw) == volume and rooms._timestamp(raw["last_updated"]) > before:
                        break
                else:
                    raise _error()

            # A late or repeated command must not leave two fetchable clips.
            if play_id in _plays:
                raise _error()
            for previous in _plays.values():
                if previous.entity == entity and previous.data is not None:
                    previous.expire()
            key = f"{secrets.token_urlsafe(24)}.{_EXTENSIONS[mime]}"
            url = f"{origin}/api/companion/pairing/audio/{key}"
            playback = Playback(play_id, owner, entity, address, name, volume, raw["last_updated"], url, mime, data)
            _plays[play_id] = playback
            loop = asyncio.get_running_loop()
            loop.call_later(120, playback.expire)
            loop.call_later(1800, _plays.pop, play_id, None)
            try:
                await _service(client, owner, entity, address, "play_media",
                               media_content_type="music", media_content_id=url)
            except BaseException:
                playback.expire()
                raise
            return playback.report("queued", volume)
    except TimeoutError:
        raise _error(408) from None
    finally:
        _busy.remove(entity)


async def status(device: Device, play_id: UUID, stop=False):
    p = _plays.get(play_id)
    if p is None or p.owner != device.pairing_id:
        raise _error(404)
    if device.outputs.get(p.entity) != p.address:
        raise _error(403)
    if p.finished:
        return p.report(p.finished, None)
    if p.entity in _busy:
        raise _error()
    if not stop:
        async with rooms._client() as client:
            return _observe(p, await _read(client, p.entity))

    _busy.add(p.entity)
    try:
        # No new GET can succeed during or after a stop, including a late
        # player fetch after a lost command response.
        p.expire()
        async with rooms._client() as client:
            raw = await _read(client, p.entity)
            if not p.fetched and _single(raw) and _name(raw) == p.name and raw["state"] in _IDLE:
                p.finished = "cancelled"
                return p.report(p.finished, _volume(raw))
            if not _ours(p, raw) or not (raw["attributes"].get("supported_features") or 0) & _STOP:
                return _observe(p, raw)

            p.observed = raw["last_updated"]
            await _service(client, p.owner, p.entity, p.address, "media_stop")
            for delay in (0, .25, .5, 1):
                await asyncio.sleep(delay)
                raw = await _read(client, p.entity)
                if _observe(p, raw)["state"] == "stopped":
                    return p.report("stopped", _volume(raw))
            return p.report("unknown", _volume(raw))
    finally:
        _busy.remove(p.entity)


def _ours(p, raw):
    return (_single(raw) and _name(raw) == p.name
            and raw["state"] in ("playing", "paused", "buffering")
            and raw["attributes"].get("media_content_id") == p.url
            and rooms._timestamp(raw["last_updated"]) > rooms._timestamp(p.before)
            and (not p.observed or rooms._timestamp(raw["last_updated"]) >= rooms._timestamp(p.observed)))


def _observe(p, raw):
    level = _volume(raw)
    if p.finished:
        return p.report(p.finished, None)
    if not _single(raw) or _name(raw) != p.name:
        p.expire()
        return p.report("unknown", level)
    if _ours(p, raw):
        p.observed = raw["last_updated"]
        if (p.fetched and raw["state"] == "playing" and level == p.volume
                and not raw["attributes"].get("is_volume_muted")):
            return p.report("playing", level)
        if not p.fetched or raw["state"] == "buffering":
            return p.report("queued" if p.data else "unknown", level)
    elif raw["state"] in _IDLE:
        if p.observed and rooms._timestamp(raw["last_updated"]) > rooms._timestamp(p.observed):
            p.expire()
            p.finished = "stopped"
            return p.report(p.finished, level)
        if not p.observed and p.data and time.monotonic() - p.created < 20:
            return p.report("queued", level)
    return p.report("unknown", level)


async def audio(key: str, request: Request):
    p = next((item for item in _plays.values() if item.url.endswith("/" + key)), None)
    if (not p or not p.data or request.scope["scheme"] != "https"
            or not request.client or request.client.host != p.address):
        raise _error(404)
    async with rooms._client() as client:
        raw = await _read(client, p.entity)
        if (not _single(raw) or _name(raw) != p.name or _volume(raw) != p.volume
                or raw["attributes"].get("is_volume_muted")
                or not (_ours(p, raw) or raw["state"] in _IDLE and not p.observed)):
            raise _error(404)
    await _authorize(p.owner, p.entity, p.address)
    if not p.data:
        raise _error(404)

    data = p.data
    size = len(data)
    headers = {**_PRIVATE, "Accept-Ranges": "bytes"}
    code = 200
    if "range" in request.headers:
        match = re.fullmatch(r"bytes=(\d{1,12})-(\d{0,12})", request.headers["range"])
        if not match:
            raise _error(416)
        start = int(match[1])
        end = min(size - 1, int(match[2] or size - 1))
        if start > end:
            raise _error(416)
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        data = data[start:end+1]
        code = 206
    if request.method == "GET":
        p.fetched = True
    return Response(data, status_code=code, media_type=p.mime, headers=headers)
