"""Camera notifications: the dashboard's settings and the phones' inbox.

**Dashboard** (`/api/camera-notify`, no login, same-origin browser requests
with the `X-HavenCore-Dashboard: camera-notify` header only): the settings,
the recent decisions, the shadow replay and the two test buttons.

**Phones** (functions the paired router calls): a phone that holds the
per-camera Camera events grant and the Camera notifications opt-in reads
its own notifications. A row in the inbox holds an event id and no words.
The sentence, the level as it stands now and the picture's address are
read from the camera worker for each request, after the grant is checked
and before it is checked again. An event that was deleted is not listed.
"""
import os
import re
from datetime import datetime
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from selene_agent.api import event_playback, room_audio
from selene_agent.api.private_routes import HEADERS
from selene_agent.camera_notify import channels, settings as chosen, store
from selene_agent.camera_notify.decide import Decision, event_of
from selene_agent.camera_notify.follower import FRESH, MAX_REPLAY_DAYS, WorkerAway, home_tz, last_replay
from selene_agent.utils import reminders
from selene_agent.utils import logger as custom_logger
from selene_agent.utils.camera_ids import EVENT_ID
from selene_agent.utils.device_registry import Device, device_registry
from selene_agent.utils.origins import is_same_host_origin

logger = custom_logger.get_logger('loki')

TEST_SENTENCE = "This is a test notification from HavenCore. No camera event happened."
MARKER = "camera-notify"


def _dashboard(request: Request, response: Response):
    # No login. Refuse cross-site pages, plain links and companion credentials.
    origin = request.headers.get("origin")
    if (request.headers.get("x-havencore-dashboard") != MARKER
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or "authorization" in request.headers
            or ((origin is not None or request.method != "GET")
                and not is_same_host_origin(origin, request.headers.get("host")))):
        raise HTTPException(403, "Open Cameras, Settings from the HavenCore dashboard.")
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(prefix="/camera-notify", dependencies=[Depends(_dashboard)])


def _follower(request: Request):
    found = getattr(request.app.state, "camera_notifier", None)
    if found is None:
        raise HTTPException(503, "The notifier is not running yet.")
    return found


async def _cameras(follower) -> list:
    try:
        return [{"id": key, "name": name} for key, name in sorted((await follower.worker.camera_names()).items())]
    except WorkerAway:
        return []


def _hints_ready() -> bool:
    """Whether the agent has an ntfy server it may post hints to at all."""
    return os.getenv("REMINDER_NTFY_ORIGIN", "").startswith(("https://", "http://"))


@router.get("")
async def overview(request: Request):
    follower = _follower(request)
    current = await chosen.load()
    phones = await store.recipients(None)
    devices = {d.pairing_id: d for d in await device_registry.list_devices()}
    return {
        "settings": current.model_dump(),
        "defaults": chosen.defaults().model_dump(),
        "mode": "live" if current.enabled else "shadow",
        "follower": follower.status,
        "home": {"zone": str(home_tz()), "time": datetime.now(home_tz()).strftime("%H:%M")},
        "fresh_minutes": int(FRESH.total_seconds() // 60),
        "cameras": await _cameras(follower),
        # Phones that hold the opt-in. `push` says a hint has somewhere to go.
        "phones": [{"label": p["label"], "cameras": sorted(devices[p["pairing_id"]].event_cameras),
                    "push": bool(p["endpoint"]) and reminders.allowed(p["endpoint"])} for p in phones],
        "hints_ready": _hints_ready(),
        # Paired displays that hold "Assistant announcements", by name. Music
        # Assistant speakers are read by the page from /api/tts/players.
        "displays": [{"name": d["name"], "state": d["state"]} for d in await room_audio.assistant_outputs()],
        "replay": await last_replay(),
        "max_replay_days": MAX_REPLAY_DAYS,
    }


def _problems(error: ValidationError) -> str:
    found = []
    for problem in error.errors()[:4]:
        where = ".".join(str(part) for part in problem["loc"])
        found.append(f"{where}: {problem['msg'].removeprefix('Value error, ')}")
    return "; ".join(found) or "The settings could not be read."


@router.put("/settings")
async def save_settings(request: Request):
    try:
        wanted = chosen.Settings.model_validate(await request.json())
    except ValidationError as error:
        raise HTTPException(422, _problems(error)) from None
    except ValueError:
        raise HTTPException(422, "Send the settings as JSON.") from None
    before = await chosen.load()
    try:
        stored = await chosen.save(wanted)
    except chosen.Conflict:
        raise HTTPException(409, "The settings were changed elsewhere. Load them again.") from None
    if stored.enabled != before.enabled:
        logger.info(f"[camera-notify] master switch {'on' if stored.enabled else 'off'}")
    return {"settings": stored.model_dump(), "mode": "live" if stored.enabled else "shadow"}


_CHANNEL = ("send", "reason", "note", "devices", "text", "previous_level", "more", "delivery")


def _grouped(rows: list) -> list:
    """One entry per event and decision, with both channels inside."""
    found = {}
    for row in rows:
        entry = found.setdefault(row["eval_id"], {
            "id": str(row["eval_id"]), "event": row["event_id"], "visit": row["visit_id"], "camera": row["camera"],
            "level": row["level"], "mode": row["mode"], "at": row["at"].isoformat(), "gone": row["gone"],
            "channels": {}})
        entry["channels"][row["channel"]] = {key: row[key] for key in _CHANNEL}
    return list(found.values())


@router.get("/decisions")
async def decisions(limit: int = 50, replay: bool = False, everything: bool = False, before: str | None = None):
    """The newest decisions and the counts per day. `replay=1` shows the last
    replay's instead. Without `everything`, events whose level simply does not
    notify are left out and only counted."""
    modes = ["replay"] if replay else ["shadow", "live", "test"]
    try:
        cut = datetime.fromisoformat(before) if before else None
    except ValueError:
        raise HTTPException(422, "before is a time") from None
    rows = await store.recent(modes=modes, limit=max(1, min(limit, 200)), before=cut, telling=not everything)
    days = await store.per_day(modes=modes, tz=str(home_tz()), days=400 if replay else 14)
    return {"decisions": _grouped(rows), "days": days}


@router.get("/events")
async def for_events(ids: str = ""):
    """What was decided for these events: the mark on an event's page."""
    wanted = [name for name in ids.split(",") if re.fullmatch(EVENT_ID, name)][:200]
    found = {}
    for row in await store.for_events(wanted) if wanted else []:
        found.setdefault(row["event_id"], {})[row["channel"]] = {
            **{key: row[key] for key in _CHANNEL}, "mode": row["mode"], "level": row["level"],
            "at": row["at"].isoformat()}
    return {"events": found}


class Replay(BaseModel):
    model_config = ConfigDict(extra="forbid")
    days: int = Field(ge=1, le=MAX_REPLAY_DAYS, strict=True)


@router.post("/replay")
async def replay(body: Replay, request: Request):
    """Go over the stored events of the last days in shadow. Sends nothing."""
    try:
        return await _follower(request).replay(body.days)
    except WorkerAway:
        raise HTTPException(503, "The camera worker did not answer.") from None


class Test(BaseModel):
    model_config = ConfigDict(extra="forbid")
    channel: str = Field(pattern="^(phone|speaker)$")


@router.post("/test")
async def test(body: Test, request: Request):
    """Deliver one clearly labelled test on one channel, now, also while the
    master switch is off. Only the owner pressing the button calls this."""
    follower = _follower(request)
    current = await chosen.load()
    now = follower.now()
    if body.channel == "phone":
        phones = await store.recipients(None)
        if not phones:
            return {"channel": "phone", "sent": 0, "results": [],
                    "problem": "No phone has Camera notifications turned on in Permissions."}
        decision = Decision("phone", True, "test", None, devices=tuple(p["label"] for p in phones))
        async with store._pool().acquire() as conn, conn.transaction():
            ids = await store.write(conn, event=None, visit=None, camera=None, mode="test", decisions=[decision],
                                    texts={"phone": TEST_SENTENCE}, at=now)
            made = await store.queue(conn, decision_id=ids["phone"], phones=[p["pairing_id"] for p in phones],
                                     event=None, visit=None, camera=None, level="test", kind="test",
                                     previous_level=None, more=0, now=now)
        results = []
        for phone, notification in zip(phones, made):
            error = await follower._hint(phone["endpoint"], notification)
            await store.hinted(notification, error, now)
            # A test is hinted once, here, and never by the follower.
            await store._pool().execute(
                "UPDATE camera_notifications SET hint_attempts=$2 WHERE id=$1", notification, store.HINT_ATTEMPTS)
            results.append({"target": phone["label"], "sent": error is None, "error": error})
        await store.delivered(ids["phone"], results)
        logger.info(f"[camera-notify] test phone {sum(r['sent'] for r in results)}/{len(results)}")
        return {"channel": "phone", "sent": sum(r["sent"] for r in results), "results": results, "problem": None}
    targets = list(current.speaker.targets)
    if not targets:
        return {"channel": "speaker", "sent": 0, "results": [], "problem": "No speaker or display is chosen."}
    text = None if current.speaker.mode == "chime" else channels.TEST_SPOKEN
    decision = Decision("speaker", True, "test", None, devices=tuple(targets))
    async with store._pool().acquire() as conn, conn.transaction():
        ids = await store.write(conn, event=None, visit=None, camera=None, mode="test", decisions=[decision],
                                texts={"speaker": text}, at=now)
    results = await follower._speak(ids["speaker"], text, targets, current)
    return {"channel": "speaker", "sent": sum(1 for r in results if r["played"]),
            "results": [{"target": r["target"], "sent": r["played"], "error": r["error"]} for r in results],
            "problem": None}


# ---- paired phones ---------------------------------------------------------------
class Pickup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    endpoint: str | None = Field(max_length=2048)


class Seen(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ids: list[UUID] = Field(min_length=1, max_length=100)


class Listing(BaseModel):
    model_config = ConfigDict(extra="forbid")
    limit: int = Field(50, ge=1, le=100)
    # Only what the phone has not marked seen and may still alert for.
    unseen: bool = False


def _fail(status: int, detail: str):
    raise HTTPException(status, detail, headers=HEADERS)


def _require(device: Device) -> None:
    if device.display or not device.event_notify or not device.event_cameras:
        _fail(403, "notify_access_required")


def _stamp(value) -> str | None:
    return value.astimezone(home_tz()).isoformat(timespec="seconds") if value else None


def _item(row: dict, event, names: dict) -> dict:
    """One notification as a phone gets it. `event` is the worker's row now."""
    test = row["kind"] == "test"
    return {
        "id": str(row["id"]),
        "kind": row["kind"],
        # Notifications of one visit share this. A later one replaces the earlier.
        "visit": row["visit_id"],
        "event": row["event_id"],
        "camera": row["camera"],
        "camera_name": None if test else names.get(row["camera"]) or row["camera"],
        # The event's start on the home's clock, with its offset.
        "started_at": None if test else _stamp(event.started_at),
        # The level it was told at, and the level it has now (the owner may have corrected it).
        "level": None if test else row["level"],
        "current_level": None if test else event.level,
        "previous_level": row["previous_level"],
        "sentence": TEST_SENTENCE if test else event.sentence or None,
        # Events the hourly limit held back since the notification before this one.
        "more": row["more"],
        "thumb": None if test or not event.thumbs_v else
        f"/api/companion/pairing/camera-events/{row['event_id']}/thumb.jpg?kind=subject&size=1&v={event.thumbs_v}",
        "created_at": _stamp(row["created_at"]),
        "expires_at": _stamp(row["expires_at"]),
        "seen_at": _stamp(row["seen_at"]),
    }


async def _items(device: Device, rows: list) -> list:
    """The rows with what the worker says of their events now. A row whose
    event is gone (deleted, or in Recently deleted) is left out."""
    events = sorted({row["event_id"] for row in rows if row["event_id"]})
    found, names = {}, {}
    if events:
        reply = await event_playback._json("events/page", {"ids": ",".join(events)})
        listed = reply.get("events") if isinstance(reply, dict) else None
        if not isinstance(listed, list):
            _fail(502, "camera_error")
        found = {event.id: event for event in map(event_of, listed) if event}
        names = await event_playback._camera_names()
        # The worker can answer after the owner withdrew the opt-in or a camera.
        cameras = sorted({row["camera"] for row in rows if row["camera"]})
        if not await device_registry.can_notify_events(device.pairing_id, cameras):
            _fail(403, "notify_access_required")
    elif not await device_registry.can_notify_events(device.pairing_id, []):
        _fail(403, "notify_access_required")
    items = []
    for row in rows:
        if row["kind"] == "test":
            items.append(_item(row, None, names))
        elif row["event_id"] in found:
            items.append(_item(row, found[row["event_id"]], names))
    return items


async def listing(device: Device, query: Listing) -> Response:
    _require(device)
    rows = await store.inbox(device.pairing_id, limit=query.limit, unseen=query.unseen)
    return JSONResponse({"notifications": await _items(device, rows)}, headers=HEADERS)


async def pickup(device: Device, body: Pickup) -> Response:
    """Say where this phone's hints go, and read what it has not seen yet."""
    _require(device)
    await store.register(device.pairing_id, body.endpoint if reminders.allowed(body.endpoint) else None)
    rows = await store.inbox(device.pairing_id, limit=100, unseen=True)
    return JSONResponse({"notifications": await _items(device, rows),
                         "push": reminders.allowed(body.endpoint)}, headers=HEADERS)


async def one(device: Device, notification: UUID) -> Response:
    _require(device)
    rows = await store.inbox(device.pairing_id, limit=1, one=notification)
    items = await _items(device, rows) if rows else []
    if not items:
        _fail(404, "not_found")
    return JSONResponse(items[0], headers=HEADERS)


async def seen(device: Device, body: Seen) -> Response:
    _require(device)
    return JSONResponse({"seen": await store.mark_seen(device.pairing_id, body.ids)}, headers=HEADERS)
