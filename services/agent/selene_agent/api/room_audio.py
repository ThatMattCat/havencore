"""Ephemeral, outbound Android playback. One event loop, no offline queue."""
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
    owner: UUID
    grant: UUID
    tracks: dict[UUID, Track]
    volume: int
    mime: str
    data: bytes | None = field(repr=False)
    start: float = field(default_factory=monotonic)

    def allowed(self, sender, uid):
        return sender and sender.audio_revision == self.grant and uid in sender.audio_targets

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
    devices = await device_registry.audio_devices([uid] + ([pending.owner] if pending else []))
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
    if not pending.allowed(devices.get(pending.owner), uid):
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
    devices = await device_registry.audio_devices([uid, play.owner])
    _expire()
    receiver = _receivers.get(uid)
    track = play.tracks[uid]
    if (not receiver or receiver is not track.receiver or receiver.session != session
            or receiver.active != play_id or not receiver.matches(devices.get(uid))
            or not play.allowed(devices.get(play.owner), uid) or receiver.quiet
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
        if not play.allowed(device, uid) or not track.receiver.matches(devices.get(uid)):
            play.finish(track, "lost")
        elif stop:
            if track.state == "queued":
                play.finish(track, "stopped")
            else:
                track.state = "stopping"
    return play.report(play_id)
