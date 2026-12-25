"""Ephemeral, outbound Android playback. One event loop, no offline queue.

A play belongs to the phone that sent it, or to the assistant (no owner) when
the receiving display holds the ``audio_assistant`` grant.
"""
import asyncio
from dataclasses import dataclass, field
from time import monotonic
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.api import speakers
from selene_agent.utils.device_registry import Device, device_registry

LEASE = 6
PICKUP = 12
MAX_PLAY = 600
_TERMINAL = {"stopped", "failed", "lost"}


def _deny(code=403):
    raise HTTPException(code, "Room audio unavailable", headers={"Cache-Control": "no-store"})


class Beat(BaseModel):
    model_config = ConfigDict(extra="forbid")
    session: UUID
    assignment: UUID | None = None
    limit: int = Field(ge=1, le=100, strict=True)
    quiet: bool = Field(strict=True)
    play_id: UUID | None = None
    state: Literal["idle", "ready", "playing", "failed", "stopped"] = "idle"
    volume: int | None = Field(default=None, ge=0, le=100, strict=True)


@dataclass
class Receiver:
    session: UUID
    grant: UUID
    assignment: UUID | None
    limit: int
    quiet: bool
    seen: float
    revision: UUID = field(default_factory=uuid4)
    active: UUID | None = None

    def matches(self, device):
        return (device and device.audio_receive and device.audio_revision == self.grant
                and device.assignment == self.assignment and monotonic() - self.seen < LEASE)


@dataclass
class Track:
    receiver: Receiver
    state: str = "queued"
    volume: int | None = None


@dataclass
class Play:
    owner: UUID | None
    grant: UUID | None
    tracks: dict[UUID, Track]
    volume: int
    mime: str
    data: bytes | None = field(repr=False)
    start: float = field(default_factory=monotonic)

    def allowed(self, devices, uid):
        if self.owner is None:
            # The receiver's own grant authorizes the assistant. Its revision is
            # checked separately on every heartbeat and fetch.
            target = devices.get(uid)
            return bool(target and target.display and target.audio_assistant)
        sender = devices.get(self.owner)
        return sender and sender.audio_revision == self.grant and uid in sender.audio_targets

    def people(self, uid):
        return [uid] + ([self.owner] if self.owner else [])

    def finish(self, track, state):
        track.state = state
        track.receiver.active = None
        track.receiver.revision = uuid4()
        self.discard()

    def discard(self):
        if all(t.state != "queued" for t in self.tracks.values()):
            self.data = None

    def expire(self):
        for track in self.tracks.values():
            if track.state in _TERMINAL:
                continue
            lifetime = PICKUP if track.state in ("queued", "loading") else MAX_PLAY
            if monotonic() - self.start >= lifetime or monotonic() - track.receiver.seen >= LEASE:
                self.finish(track, "lost")

    def report(self, play_id):
        return {"play_id": play_id, "outputs": [
            {"id": uid, "state": t.state, "volume": t.volume} for uid, t in self.tracks.items()
        ]}


_receivers: dict[UUID, Receiver] = {}
_plays: dict[UUID, Play] = {}


def _expire():
    for key, play in list(_plays.items()):
        play.expire()
        if monotonic() - play.start > MAX_PLAY + 60:
            del _plays[key]
    for uid, receiver in list(_receivers.items()):
        if monotonic() - receiver.seen >= LEASE:
            del _receivers[uid]


def _require_receiver(device: Device, assignment):
    if (not device.audio_receive or not device.audio_revision or device.assignment != assignment
            or device.display and not assignment):
        _deny()


async def heartbeat(device: Device, beat: Beat):
    uid = device.pairing_id
    _require_receiver(device, beat.assignment)
    if (beat.play_id is None) != (beat.state == "idle"):
        _deny(422)
    # Fetch both grants just before issuing any playback instruction. Never
    # use a client-supplied label, area, or play ID to select the recipient.
    current = _receivers.get(uid)
    pending = _plays.get(current.active) if current else None
    devices = await device_registry.audio_devices(pending.people(uid) if pending else [uid])
    if devices.get(uid) != device:
        _deny()
    _expire()
    receiver = _receivers.get(uid)
    if receiver is not current or (receiver and _plays.get(receiver.active) is not pending):
        # A sender may have reserved this receiver during the grant lookup.
        # Withhold the new instruction until a poll has checked its owner.
        return {"action": "idle"}
    if not receiver or (receiver.session, receiver.grant, receiver.assignment, receiver.limit, receiver.quiet) != (
        beat.session, device.audio_revision, beat.assignment, beat.limit, beat.quiet,
    ):
        if pending:
            pending.finish(pending.tracks[uid], "lost")
        receiver = _receivers[uid] = Receiver(beat.session, device.audio_revision, beat.assignment,
                                               beat.limit, beat.quiet, monotonic())
        pending = None
    receiver.seen = monotonic()
    idle = {"action": "idle"}
    if not pending:
        return idle
    track = pending.tracks[uid]
    if not pending.allowed(devices, uid):
        pending.finish(track, "lost")
        return idle
    action = {"play_id": receiver.active, "volume": pending.volume}
    if beat.play_id != receiver.active:
        if beat.state == "idle" and track.state == "queued":
            return {**action, "action": "fetch"}
        return idle
    if beat.state in ("stopped", "failed"):
        pending.finish(track, beat.state)
        return idle
    if track.state == "stopping":
        return idle
    if beat.state == "ready" and track.state == "loading":
        track.state = "starting"
    elif beat.state == "playing" and track.state in ("starting", "playing"):
        if beat.volume is None or beat.volume > min(receiver.limit, pending.volume):
            _deny(409)
        track.state = "playing"
        track.volume = beat.volume
    else:
        _deny(409)
    return {**action, "action": "play"}


async def fetch(device, session, play_id):
    uid = device.pairing_id
    play = _plays.get(play_id)
    if not play or uid not in play.tracks:
        _deny(404)
    devices = await device_registry.audio_devices(play.people(uid))
    _expire()
    receiver = _receivers.get(uid)
    track = play.tracks[uid]
    if (not receiver or receiver is not track.receiver or receiver.session != session
            or receiver.active != play_id or not receiver.matches(devices.get(uid))
            or not play.allowed(devices, uid) or receiver.quiet
            or track.state != "queued" or not play.data):
        _deny(409)
    data = play.data
    track.state = "loading"
    play.discard()
    return Response(data, media_type=play.mime, headers=speakers._PRIVATE)


async def _targets(device):
    if device.display or not device.audio_targets:
        _deny()
    devices = await device_registry.audio_devices([device.pairing_id, *device.audio_targets])
    if devices.get(device.pairing_id) != device:
        _deny()
    _expire()
    return devices


async def outputs(device):
    devices = await _targets(device)
    rows = []
    for uid in device.audio_targets:
        target = devices.get(uid)
        if not target or not target.audio_receive:
            continue
        receiver = _receivers.get(uid)
        state = "offline"
        if receiver and receiver.matches(target):
            state = "quiet" if receiver.quiet else "busy" if receiver.active else "available"
        ready = state == "available"
        rows.append(dict(id=uid, name=target.label, area=target.area_id, shared=target.display,
                         state=state, revision=receiver.revision if ready else None,
                         limit=receiver.limit if ready else None))
    return rows


async def send(device, play_id, ids, revisions, volume, request):
    if (not 1 <= len(ids) <= 8 or len(set(ids)) != len(ids) or len(ids) != len(revisions)
            or not set(ids) <= set(device.audio_targets) or device.display):
        _deny()
    mime, data = await speakers._upload(request)
    devices = await _targets(device)
    if play_id in _plays or len(_plays) >= 256 or sum(p.data is not None for p in _plays.values()) >= 4:
        _deny(409)
    tracks = {}
    for uid, revision in zip(ids, revisions):
        receiver = _receivers.get(uid)
        if (not receiver or not receiver.matches(devices.get(uid)) or receiver.revision != revision
                or receiver.quiet or receiver.active or volume > receiver.limit):
            _deny(409)
        tracks[uid] = Track(receiver)
    # No await between validating the entire selection and reserving every output.
    play = _plays[play_id] = Play(device.pairing_id, device.audio_revision, tracks, volume, mime, data)
    for track in tracks.values():
        track.receiver.active = play_id
    asyncio.get_running_loop().call_later(PICKUP + .1, play.expire)
    asyncio.get_running_loop().call_later(MAX_PLAY + 61, _expire)
    return play.report(play_id)


async def status(device, play_id, stop=False):
    play = _plays.get(play_id)
    if not play or play.owner != device.pairing_id:
        _deny(404)
    devices = await _targets(device)
    for uid, track in play.tracks.items():
        if track.state in _TERMINAL:
            continue
        if not play.allowed({device.pairing_id: device}, uid) or not track.receiver.matches(devices.get(uid)):
            play.finish(track, "lost")
        elif stop:
            if track.state == "queued":
                play.finish(track, "stopped")
            else:
                track.state = "stopping"
    return play.report(play_id)


# --- Assistant announcements -------------------------------------------------

ANNOUNCE_VOLUME = 50
# The display was told to play. A clip that ends first never reaches these.
_SPOKEN = ("starting", "playing")


def _state(receiver, device):
    if not receiver or not receiver.matches(device):
        return "offline"
    return "quiet" if receiver.quiet else "busy" if receiver.active else "available"


def _names(device):
    area = (device.area_id or "").replace("_", " ")
    return device.label.casefold(), area.casefold(), (device.area_id or "").casefold()


def _match(devices, name):
    """Exact label, then exact room, then a partial match. Never guess between two."""
    wanted = " ".join((name or "").casefold().split())
    if not wanted:
        return []
    for test in (lambda d: wanted == _names(d)[0], lambda d: wanted in _names(d)[1:],
                 lambda d: any(wanted in value for value in _names(d) if value)):
        found = [d for d in devices if test(d)]
        if found:
            return found
    return []


async def assistant_outputs():
    """Displays the assistant may speak on, with their live state. No pairing IDs."""
    devices = await device_registry.assistant_displays()
    _expire()
    return [dict(name=d.label, area=d.area_id, state=_state(_receivers.get(d.pairing_id), d))
            for d in devices]


async def announce(name: str, mime: str, data: bytes, volume: int | None = None, *, wait: float = PICKUP + 3):
    """Speak one clip on the display named by its label or room.

    Returns ``{"played": bool, ...}``. Nothing is queued for an offline, busy or
    quiet display: the caller reports the failure instead.
    """
    found = _match(await device_registry.assistant_displays(), name)
    if not found:
        return {"played": False, "error": f"no announcement display matches {name!r}"}
    if len(found) > 1:
        return {"played": False, "error": f"{name!r} matches more than one display",
                "displays": sorted(d.label for d in found)}
    device = found[0]
    uid = device.pairing_id
    _expire()
    receiver = _receivers.get(uid)
    state = _state(receiver, device)
    if state != "available":
        return {"played": False, "display": device.label, "error": f"display is {state}"}
    if (not data or len(data) > speakers._MAX_BYTES or mime not in speakers._EXTENSIONS
            or len(_plays) >= 256 or sum(p.data is not None for p in _plays.values()) >= 4):
        return {"played": False, "display": device.label, "error": "audio unavailable"}
    level = max(1, min(receiver.limit, ANNOUNCE_VOLUME if volume is None else volume))
    # No await between the checks above and reserving the output.
    play_id = uuid4()
    track = Track(receiver)
    play = _plays[play_id] = Play(None, None, {uid: track}, level, mime, data)
    receiver.active = play_id
    loop = asyncio.get_running_loop()
    loop.call_later(PICKUP + .1, play.expire)
    loop.call_later(MAX_PLAY + 61, _expire)
    deadline = monotonic() + wait
    while track.state not in _SPOKEN and track.state not in _TERMINAL and monotonic() < deadline:
        await asyncio.sleep(.25)
        play.expire()
    if track.state in _SPOKEN:
        return {"played": True, "display": device.label, "volume": level}
    if track.state not in _TERMINAL:
        play.finish(track, "lost")
    return {"played": False, "display": device.label, "error": "display did not start playback"}
