"""Paired, read-only camera events for personal phones.

The camera worker (`camera` in compose) owns the events. The dashboard reaches
it through the open relay in `camera_events.py`. Phones never use that relay.
Each function here checks the per-camera `event_cameras` grant, asks the worker
for one of six fixed paths and answers with an allowlisted projection, so a
field the worker adds later stays private until it is listed here. The only
query a phone can pass on is which of an event's pictures it wants: `kind`
and `size`, each from a closed set. The worker's
address, camera logins, the recordings share, Home Assistant entity ids and the
worker's free-text error strings never reach a response. Nothing here writes.
"""
import asyncio
import json
import re
import time
from typing import Literal

import aiohttp
from fastapi import HTTPException, Response
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.api import camera_events
from selene_agent.api.private_routes import HEADERS
from selene_agent.utils.camera_ids import EVENT_CAMERA, EVENT_ID
from selene_agent.utils.device_registry import Device, device_registry

LEVELS = ("concern", "notable", "none")
SURE = ("low", "medium", "high")

_WORKER_ROWS = 500  # The worker lists at most this many events, newest first.
_MAX_JSON = 16 * 1024 * 1024
_MAX_THUMB = 4 * 1024 * 1024
_MAX_FACE = 1024 * 1024
_MAX_SUBJECTS = 200
_READ = aiohttp.ClientTimeout(total=15, connect=3)
_STREAM = aiohttp.ClientTimeout(total=None, connect=5, sock_read=60)
_RECHECK_S = 2.0
_WORD = re.compile(r"[a-z][a-z0-9_]{0,31}")
_FACE = re.compile(r"[a-z0-9]{1,16}")
_SUBJECT = re.compile(r"[A-Za-z0-9_-]{1,32}")
_VERSION = r"^[0-9a-f]{8,32}$"
_RANGE = re.compile(r"bytes=(?:(\d{1,15})-(\d{0,15})|-\d{1,15})")
_PART = re.compile(r"bytes \d{1,15}-\d{1,15}/\d{1,15}")
_PAST_END = re.compile(r"bytes \*/\d{1,15}")


class AccessWithdrawn(Exception):
    """Raised inside a running video stream. The server then drops the connection."""


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera: str | None = Field(None, pattern=EVENT_CAMERA)
    kind: Literal["person", "vehicle", "animal"] | None = None
    level: Literal["concern", "notable", "none", "unknown"] | None = None
    # False leaves out events in which nothing moved.
    quiet: bool = True
    before: str | None = Field(None, pattern=EVENT_ID)
    limit: int = Field(30, ge=1, le=100)


class Picture(BaseModel):
    """Which picture of an event. Without `kind`, the first one as it was saved."""
    model_config = ConfigDict(extra="forbid")
    # The 16:9 crop around the subject that matters, or the whole view.
    kind: Literal["subject", "wide"] | None = None
    # 1 is 320 pixels wide for `subject` and 480 for `wide`. 2 is twice that.
    size: int = Field(1, ge=1, le=2)
    # The row's `thumbs.v`, for the app's own cache key. It is not passed on:
    # the answer is always the current picture and is never stored by HTTP.
    v: str | None = Field(None, pattern=_VERSION)


def fail(status: int, detail: str):
    raise HTTPException(status, detail, headers=HEADERS)


def _require(device: Device, camera: str | None = None) -> None:
    if device.display or not device.event_cameras or (camera is not None and camera not in device.event_cameras):
        fail(403, "event_access_required")


def _camera(device: Device, event: str) -> str:
    """The camera named in an event id. Denied before the worker is asked,
    so an id on another camera never reveals whether the event exists."""
    if not re.fullmatch(EVENT_ID, event):
        fail(404, "not_found")
    camera = event[16:]
    _require(device, camera)
    return camera


async def _recheck(device: Device, cameras: list[str]) -> None:
    # The worker or the share can answer after the owner withdraws a camera or revokes the phone.
    if not await device_registry.can_view_events(device.pairing_id, cameras):
        fail(403, "event_access_required")


def _upstream(status: int) -> None:
    if status == 404:
        fail(404, "not_found")
    if status == 503:
        # On these paths the worker answers 503 only while its recordings share is away.
        fail(503, "storage_unavailable")
    if status not in (200, 206):
        fail(502, "camera_error")


async def _read(path: str, limit: int, mime: str, params: dict | None = None) -> bytes:
    try:
        async with aiohttp.ClientSession(timeout=_READ) as client:
            async with client.get(f"{camera_events.CAMERA_URL}/{path}", params=params,
                                  allow_redirects=False) as reply:
                _upstream(reply.status)
                if reply.status != 200 or reply.content_type != mime:
                    fail(502, "camera_error")
                data = bytearray()
                async for chunk in reply.content.iter_chunked(65536):
                    data.extend(chunk)
                    if len(data) > limit:
                        fail(502, "camera_error")
    except (aiohttp.ClientError, TimeoutError):
        fail(503, "camera_unavailable")
    return bytes(data)


async def _json(path: str, params: dict | None = None):
    try:
        return json.loads(await _read(path, _MAX_JSON, "application/json", params))
    except ValueError:
        fail(502, "camera_error")


def _text(value, limit: int) -> str | None:
    if not isinstance(value, str):
        return None
    value = " ".join(value.split())
    return value[:limit] or None


def _int(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _number(value) -> float | None:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _word(value) -> str | None:
    return value if isinstance(value, str) and _WORD.fullmatch(value) else None


def _words(values) -> list[str]:
    return [v for v in values if _word(v)][:16] if isinstance(values, list) else []


def _labels(row: dict) -> dict:
    # Confirmed subjects once the Clear analysis has run, the camera's own labels before that.
    found = row.get("clear_labels")
    if not isinstance(found, dict):
        found = row.get("labels")
    if not isinstance(found, dict):
        return {}
    return {key: count for key, count in found.items() if _word(key) and (_int(count) or 0) > 0}


def _verdict(found) -> dict | None:
    if not isinstance(found, dict):
        return None
    by = found.get("by")
    picture = found.get("picture") if isinstance(found.get("picture"), dict) else {}
    # The chat model checked its verdict against pictures. A list row flags it, a report says which stands.
    looked = found.get("pictures") is True or found.get("stands") == "picture"
    return {
        "level": found.get("level") if found.get("level") in LEVELS else None,
        "reason": _text(found.get("reason"), 400),
        "by": "rule" if isinstance(by, str) and by.startswith("rule") else "model" if isinstance(by, str) else None,
        "at": _text(found.get("at"), 40),
        "pictures": looked,
        "seen": _text(found.get("seen") or picture.get("seen"), 400) if looked else None,
    }


def _box(value) -> list[float] | None:
    """Left, top, right and bottom as shares of a picture."""
    if not isinstance(value, list) or len(value) != 4:
        return None
    found = [_number(v) for v in value]
    return found if all(v is not None and 0.0 <= v <= 1.0 for v in found) else None


def _thumbs(found) -> dict | None:
    """Which small pictures an event has, their version and what they show.

    Reads a list row's `thumbs` and a report's alike. `v` changes whenever
    a picture changes, so it keys the app's own cache.
    """
    if not isinstance(found, dict) or not isinstance(found.get("v"), str) or not re.fullmatch(_VERSION, found["v"]):
        return None
    shown = found.get("shows") == "subject"
    wide = found.get("wide")
    if wide is None and isinstance(found.get("sizes"), dict):
        first = (found["sizes"].get("wide") or {}).get("1") if isinstance(found["sizes"].get("wide"), dict) else None
        wide = first[:2] if isinstance(first, list) else None
    wide = [_int(v) for v in wide] if isinstance(wide, list) and len(wide) == 2 else [None, None]
    subject = found.get("subject")
    return {
        "v": found["v"],
        # "subject": `kind=subject` is a crop around one subject. "wide": nothing
        # moved, or no video is left, and `kind=subject` answers with the whole view.
        "shows": "subject" if shown else "wide",
        "subject": subject if shown and isinstance(subject, str) and _SUBJECT.fullmatch(subject) else None,
        "label": _word(found.get("label")) if shown else None,
        # "verdict": the subject the verdict rests on. "largest": the most significant moving one.
        "why": found.get("why") if shown and found.get("why") in ("verdict", "largest") else None,
        # Where the subject is in the subject picture and in the wide one.
        "box": _box(found.get("box")) if shown else None,
        "wide_box": _box(found.get("wide_box")) if shown else None,
        # Pixels of the wide picture at size 1. The subject picture is always 16:9.
        "wide": wide if all(v and v > 0 for v in wide) else None,
    }


def _names(values) -> list[str]:
    if not isinstance(values, list):
        return []
    return [name for name in (_text(v, 80) for v in values[:16]) if name]


def _quiet(row: dict) -> bool:
    # The dashboard's "nothing moving": no clip was kept, or the analysis confirmed nothing.
    # Never an event the owner corrected, as in the worker's own list: one the owner raised
    # to notable would otherwise be left out of a phone's list.
    if isinstance(row.get("corrected"), dict):
        return False
    return row.get("state") == "empty" or (
        row.get("state") == "analysed" and not row.get("tracks") and not row.get("faces") and not row.get("names"))


def _row(row: dict) -> dict:
    zones = row.get("zones") if isinstance(row.get("zones"), dict) else {}
    return {
        "id": row["id"],
        "camera": row["camera"],
        "started_at": _text(row.get("started_at"), 40),
        "duration_ms": max(_int(row.get("duration_ms")) or 0, 0),
        "state": _word(row.get("state")) or "unknown",
        "labels": _labels(row),
        "names": _names(row.get("names")),
        "tags": _words(zones.get("tags")),
        "verdict": _verdict(row.get("verdict")),
        # Null until the event has small pictures. `thumb.jpg` without `kind` always answers.
        "thumbs": _thumbs(row.get("thumbs")),
        "has_video": row.get("has_video") is True,
        # False while an archived event's share is away. Its report and media then answer 503.
        "available": row.get("available") is not False,
        "quiet": _quiet(row),
    }


def _matches(row: dict, filters: Filters, allowed: set[str]) -> bool:
    if (not isinstance(row, dict) or not isinstance(row.get("id"), str) or not re.fullmatch(EVENT_ID, row["id"])
            or row.get("camera") != row["id"][16:] or row["camera"] not in allowed):
        return False
    if filters.before and row["id"] >= filters.before:
        return False
    if filters.kind and filters.kind not in _labels(row):
        return False
    if filters.level:
        verdict = row.get("verdict") if isinstance(row.get("verdict"), dict) else {}
        level = verdict.get("level") if verdict.get("level") in LEVELS else "unknown"
        if level != filters.level:
            return False
    return filters.quiet or not _quiet(row)


async def _camera_names() -> dict:
    try:
        found = (await _json("cameras")).get("cameras")
        return {row["id"]: _text(row.get("name"), 80) for row in found
                if isinstance(row.get("id"), str) and re.fullmatch(EVENT_CAMERA, row["id"])}
    except (HTTPException, AttributeError, TypeError):
        return {}  # Names are a courtesy. The ids still identify the cameras.


async def listing(device: Device, filters: Filters) -> Response:
    _require(device, filters.camera)
    granted = sorted(device.event_cameras)
    allowed = {filters.camera} if filters.camera else set(granted)
    rows = await _json("events", {"limit": str(_WORKER_ROWS)})
    if not isinstance(rows, list):
        fail(502, "camera_error")
    names = await _camera_names()
    await _recheck(device, granted)
    found = sorted((r for r in rows if _matches(r, filters, allowed)), key=lambda r: r["id"], reverse=True)
    page = found[:filters.limit]
    more = len(found) > len(page)
    return JSONResponse({
        "events": [_row(row) for row in page],
        "cameras": [{"id": key, "name": names.get(key) or key} for key in granted],
        # Pass as `before` for the next older page.
        "next": page[-1]["id"] if more else None,
        # The worker lists its newest events only. Older ones stay on the dashboard.
        "truncated": len(rows) >= _WORKER_ROWS and not more,
    }, headers=HEADERS)


def _faces(subject: dict) -> list[str]:
    found = subject.get("faces")
    if not isinstance(found, list):
        # Events analysed before tracks were grouped keep one picture named after the track.
        found = [subject.get("id")] if subject.get("face") else []
    files = [f.get("file") if isinstance(f, dict) else f for f in found]
    return [f for f in files if isinstance(f, str) and _FACE.fullmatch(f)][:6]


def _link(found, camera: str) -> dict | None:
    """The neighbouring event a subject carries on from or into. Always on the same camera."""
    event = found.get("event") if isinstance(found, dict) else None
    if not isinstance(event, str) or not re.fullmatch(EVENT_ID, event) or event[16:] != camera:
        return None
    return {"event": event, "gap_ms": max(_int(found.get("gap_ms")) or 0, 0)}


def _subject(subject: dict, tracks: dict, offset: int, camera: str) -> dict | None:
    key = subject.get("id")
    if not isinstance(key, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", key):
        return None
    ids = subject.get("tracks") if isinstance(subject.get("tracks"), list) else [key]
    pieces = [tracks[t] for t in ids if isinstance(t, str) and t in tracks]
    spans = []
    for piece in pieces:
        times = [p["t"] for p in piece.get("points") or [] if isinstance(p, dict) and _int(p.get("t")) is not None]
        if times:
            spans.append((min(times), max(times)))
    start = _int(subject.get("start"))
    end = _int(subject.get("end"))
    if start is None or end is None:
        start, end = (min(s[0] for s in spans), max(s[1] for s in spans)) if spans else (0, 0)
    # Times are on the playback video's clock, which can start a little before the report's.
    start = max(start - offset, 0)
    zones = subject.get("zones") if isinstance(subject.get("zones"), dict) else {}
    person = subject.get("label") == "person"
    joins = subject.get("joins") if isinstance(subject.get("joins"), list) else []
    species = subject.get("species") if subject.get("label") == "animal" else None
    carried = subject.get("carried") if person and isinstance(subject.get("carried"), dict) else {}
    origin = _link(carried, camera)
    probable = _text(carried.get("name"), 80)
    return {
        "id": key,
        "label": _word(subject.get("label")) or "object",
        "type": _text(subject.get("type"), 32),
        # One species for the whole animal. A single track's type can be wrong, and "name" is null while unsettled.
        "species": {"name": _word(species.get("name")), "sure": species.get("sure") if species.get("sure") in SURE else None}
        if isinstance(species, dict) else None,
        "name": _text(subject.get("name"), 80),
        # Probably this person, by place, time and clothing from a neighbouring event. Not recognised here.
        "carried": {"name": probable, "event": origin["event"]} if probable and origin else None,
        "continues_from": _link(subject.get("continues_from"), camera),
        "continues_in": _link(subject.get("continues_in"), camera),
        "confidence": _number(subject.get("confidence")) if subject.get("name") else None,
        "face_result": _word(subject.get("face_result")) if person else None,
        "face_frames": _int(subject.get("face_frames")) if person else None,
        "faces": _faces(subject) if person else [],
        "static": subject.get("static") is True,
        "ignored": subject.get("ignored") is True,
        "start_ms": start,
        "end_ms": max(end - offset, start),
        "seen_ms": sum(b - a for a, b in spans),
        "pieces": max(len(pieces), 1),
        "summary": _text(zones.get("summary"), 400),
        "tags": _words(zones.get("tags")),
        "joins": [why for why in (_text(j.get("why"), 240) for j in joins[:8] if isinstance(j, dict)) if why],
    }


def _detail(data: dict, name: str | None) -> dict:
    analysis = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
    found = [t for t in analysis.get("tracks") or [] if isinstance(t, dict)]
    tracks = {t["id"]: t for t in found if isinstance(t.get("id"), str)}
    has_video = data.get("has_video") is True
    video = data.get("video") if has_video and isinstance(data.get("video"), dict) else {}
    size = video.get("size") if isinstance(video.get("size"), list) and len(video["size"]) == 2 else [None, None]
    width, height = _int(size[0]), _int(size[1])
    listed = analysis.get("subjects")
    if not isinstance(listed, list):
        listed = found  # One subject per track in older reports.
    subjects = [s for s in (_subject(row, tracks, _int(video.get("offset_ms")) or 0, data["camera"])
                            for row in listed[:_MAX_SUBJECTS] if isinstance(row, dict)) if s]
    subjects.sort(key=lambda s: (s["static"], s["ignored"], s["start_ms"]))
    return {
        "id": data["id"],
        "camera": data["camera"],
        "camera_name": name or data["camera"],
        "started_at": _text(data.get("started_at"), 40),
        "duration_ms": max(_int(data.get("duration_ms")) or 0, 0),
        "state": _word(data.get("state")) or "unknown",
        "labels": _labels(data),
        "names": sorted({s["name"] for s in subjects if s["name"]}),
        "verdict": _verdict(data.get("verdict")),
        "thumbs": _thumbs(data.get("thumbs")),
        "has_video": has_video,
        "stored": "share" if data.get("stored") == "share" else "local",
        "video": {"width": width, "height": height, "bytes": _int(video.get("bytes"))}
        if has_video and width and height and width > 0 and height > 0 else None,
        "subjects": subjects,
    }


async def detail(device: Device, event: str) -> Response:
    camera = _camera(device, event)
    data = await _json(f"events/{event}")
    if not isinstance(data, dict) or data.get("id") != event or data.get("camera") != camera:
        fail(502, "camera_error")
    names = await _camera_names()
    await _recheck(device, [camera])
    return JSONResponse(_detail(data, names.get(camera)), headers=HEADERS)


async def _jpeg(device: Device, event: str, path: str, limit: int, params: dict | None = None) -> Response:
    camera = _camera(device, event)
    data = await _read(f"events/{event}/{path}", limit, "image/jpeg", params)
    if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
        fail(502, "camera_error")
    await _recheck(device, [camera])
    return Response(data, media_type="image/jpeg", headers=HEADERS)


async def thumbnail(device: Device, event: str, picture: Picture | None = None) -> Response:
    """One picture of an event: the first one as saved, or a small one.

    The same grant, the same checks on the answer and the same headers as
    every picture here: private and never stored. The worker's ETag and its
    long cache lifetime stay behind, and no conditional request is passed on.
    """
    chosen = picture.kind if picture else None
    params = {"kind": chosen, "size": str(picture.size)} if chosen else None
    return await _jpeg(device, event, "thumb.jpg", _MAX_THUMB, params)


async def face(device: Device, event: str, name: str) -> Response:
    if not _FACE.fullmatch(name):
        fail(404, "not_found")
    return await _jpeg(device, event, f"faces/{name}.jpg", _MAX_FACE)


async def video(device: Device, event: str, ranges: list[str]) -> Response:
    """The playback video. One byte range passes through so a player can seek."""
    camera = _camera(device, event)
    byte_range = ranges[0] if ranges else None
    if byte_range is not None:
        # A player asks for one range. Several would come back as a multipart body.
        found = _RANGE.fullmatch(byte_range) if len(ranges) == 1 else None
        if not found or (found[2] and int(found[1]) > int(found[2])):
            fail(416, "range_not_satisfiable")
    session = aiohttp.ClientSession(timeout=_STREAM)
    upstream = None

    async def close():
        if upstream is not None:
            upstream.close()
        # The player often disconnects mid-stream. Finish closing even while cancelled.
        await asyncio.shield(session.close())

    try:
        upstream = await session.get(
            f"{camera_events.CAMERA_URL}/events/{event}/video.mp4",
            headers={"Range": byte_range} if byte_range else {}, allow_redirects=False)
        total = upstream.headers.get("Content-Range", "")
        if upstream.status == 416:
            size = {"Content-Range": total} if _PAST_END.fullmatch(total) else {}
            raise HTTPException(416, "range_not_satisfiable", headers=HEADERS | size)
        _upstream(upstream.status)
        length = upstream.headers.get("Content-Length", "")
        partial = upstream.status == 206
        # A worker that ignores the range answers 200 with the whole clip, which is still correct.
        if (upstream.content_type != "video/mp4" or not length.isdecimal()
                or partial != bool(_PART.fullmatch(total)) or (partial and byte_range is None)):
            fail(502, "camera_error")
        await _recheck(device, [camera])
    except (aiohttp.ClientError, TimeoutError):
        await close()
        fail(503, "camera_unavailable")
    except BaseException:
        await close()
        raise

    async def body():
        checked = time.monotonic()
        try:
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                if time.monotonic() - checked >= _RECHECK_S:
                    # A long clip must not outlive a withdrawn camera or a revoked phone.
                    if not await device_registry.can_view_events(device.pairing_id, [camera]):
                        raise AccessWithdrawn("Paired access to camera events ended during playback")
                    checked = time.monotonic()
                yield chunk
        finally:
            await close()

    headers = {**HEADERS, "Accept-Ranges": "bytes", "Content-Length": length}
    if upstream.status == 206:
        headers["Content-Range"] = total
    return StreamingResponse(body(), status_code=upstream.status, media_type="video/mp4", headers=headers)
