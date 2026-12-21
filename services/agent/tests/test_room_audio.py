"""Synthetic room routing, isolated pairing tables, no real media or devices."""
from argparse import Namespace
from uuid import UUID, uuid4

import pytest

from selene_agent.api import room_audio
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_pairing import client  # noqa: F401
from tests.test_rooms import COMMAND, HOME, LAMP, NEXT, grant, ha, pair  # noqa: F401
from tests.test_displays import assign, display

BASE = "/api/companion/pairing/receivers"
WAVE = b"RIFFxxxxWAVE" + bytes(64)


class Endpoint:
    def __init__(self, client, uid, auth):
        self.client, self.id, self.auth = client, uid, auth
        self.session = str(uuid4())
        self.assignment = None

    async def beat(self, **fields):
        body = dict(session=self.session, limit=40, quiet=False, assignment=self.assignment)
        return await self.client.post(BASE + "/receive", headers=self.auth, json=body | fields)

    async def fetch(self, pid):
        return await self.client.post(f"{BASE}/{pid}/fetch", headers=self.auth, params={"session": self.session})


@pytest.fixture
async def group(client):
    sender = Endpoint(client, *await pair(client))
    a, b = [Endpoint(client, *await display(client)) for _ in range(2)]
    phone = Endpoint(client, *await pair(client))
    for target, area in ((a, "den"), (b, "bedroom"), (phone, "den")):
        assert (await target.beat()).status_code == 403
        if target != phone:
            assert await assign(target.id, area) == 0
            target.assignment = str((await registry.audio_devices([target.id]))[target.id].assignment)
        assert await registry.set_audio(target.id, True, [], area if target == phone else None)
        assert (await target.beat()).json() == {"action": "idle"}
    assert await run(Namespace(command="audio", pairing_id=sender.id, send=[a.id, b.id, phone.id],
                               receive=False, area="den")) == 0
    return sender, a, b, phone


async def inventory(sender):
    result = await sender.client.get(BASE, headers=sender.auth)
    assert result.headers["cache-control"] == "no-store"
    return result.json()


async def send(sender, rows, pid, level=30, public=True):
    params = dict(target=[r["id"] for r in rows], revision=[r["revision"] for r in rows],
                  volume=level, household=public)
    return await sender.client.post(f"{BASE}/{pid}", params=params, content=WAVE,
                                    headers=sender.auth | {"Content-Type": "audio/wav"})


async def test_exact_routes_and_acknowledged_stop(client, group):
    sender, a, b, phone = group
    rows = await inventory(sender)
    assert rows[0]["name"] == rows[1]["name"] and rows[0]["area"] != rows[1]["area"]
    pid = str(uuid4())
    assert (await send(sender, [rows[0], rows[2]], pid)).status_code == 200
    assert (await send(sender, [rows[0]], pid)).status_code == 409
    assert (await b.beat()).json()["action"] == "idle"
    assert (await b.fetch(pid)).status_code == 404
    assert (await client.get(f"{BASE}/{pid}", headers=b.auth)).status_code == 404
    for target in (a, phone):
        assert (await target.beat()).json() == dict(action="fetch", play_id=pid, volume=30)
        assert (await target.fetch(pid)).content == WAVE
        assert (await target.fetch(pid)).status_code == 409
        assert (await target.beat(play_id=pid, state="ready")).json()["action"] == "play"
        assert (await target.beat(play_id=pid, state="playing", volume=20)).json()["volume"] == 30
    assert room_audio._plays[UUID(pid)].data is None
    url = f"{BASE}/{pid}"
    assert (await client.get(url, headers=sender.auth)).json()["outputs"][1]["volume"] == 20
    assert (await client.post(url + "/stop", headers=a.auth)).status_code == 404
    assert (await client.post(url + "/stop", headers=sender.auth)).json()["outputs"][0]["state"] == "stopping"
    for target in (phone, a):
        assert (await target.beat(play_id=pid, state="playing", volume=20)).json()["action"] == "idle"
        await target.beat(play_id=pid, state="stopped")
    assert {r["state"] for r in (await client.get(url, headers=sender.auth)).json()["outputs"]} == {"stopped"}
    assert (await send(sender, rows[:1], str(uuid4()))).status_code == 409


async def test_access_quiet_and_no_partial_dispatch(client, group):
    sender, a, b, phone = group
    assert not await registry.set_audio(a.id, True, [b.id], None)
    assert not await registry.set_audio(a.id, True, [], "other")
    assert (await client.get(BASE)).status_code == 401
    assert (await client.get("http://agent" + BASE, headers=sender.auth)).status_code == 403
    assert (await client.get(BASE, headers=a.auth)).status_code == 403
    assert (await a.beat(assignment=str(uuid4()))).status_code == 403
    rows = await inventory(sender)
    pid = str(uuid4())
    assert (await send(sender, rows, pid, public=False)).status_code == 422
    assert (await send(sender, rows, pid, level=41)).status_code == 409
    assert (await send(sender, rows + rows, pid)).status_code == 403
    assert (await send(phone, rows[:1], pid)).status_code == 403
    await b.beat(quiet=True)
    assert (await inventory(sender))[1]["state"] == "quiet"
    assert (await send(sender, rows, pid)).status_code == 409
    assert (await a.beat()).json()["action"] == (await phone.beat()).json()["action"] == "idle"


@pytest.mark.parametrize("event", ["receiver", "sender", "ungrant", "room", "restart", "offline", "quiet"])
async def test_interruption_after_fetch_never_redirects(client, group, event):
    sender, a, b, phone = group
    pid = str(uuid4())
    assert (await send(sender, (await inventory(sender))[:1], pid)).status_code == 200
    assert (await a.fetch(pid)).content == WAVE
    if event == "receiver":
        await registry.revoke(a.id)
    elif event == "sender":
        await registry.revoke(sender.id)
    elif event == "ungrant":
        await registry.set_audio(sender.id, False, [], None)
    elif event == "room":
        await assign(a.id, "new")
    elif event == "restart":
        a.session = str(uuid4())
    elif event == "offline":
        room_audio._receivers[a.id].seen -= 7
        assert (await inventory(sender))[0]["state"] == "offline"
    result = await a.beat(play_id=pid, state="ready", quiet=event == "quiet")
    assert result.status_code in (401, 403, 409) or result.json()["action"] == "idle"
    assert (await a.fetch(pid)).status_code != 200
    for target in (b, phone):
        assert (await target.beat()).json()["action"] == "idle"


async def test_authenticated_area_and_explicit_override(client, ha):
    uid, auth = await pair(client)
    assert await grant(uid, LAMP) == 0
    assert await registry.set_audio(uid, False, [], "k")
    assert (await client.get(HOME, headers=auth)).json()["source_area"] == "k"
    cmd = COMMAND | dict(expected_area="d", local_room=True)
    assert (await client.post(HOME, headers=auth, json=cmd)).json()["outcome"] == "changed"
    assert not ha.calls
    ha.update = lambda raw: raw.update(state="on", last_updated=NEXT, attributes=dict(brightness=128))
    cmd["local_room"] = False
    assert (await client.post(HOME, headers=auth, json=cmd)).json()["outcome"] == "confirmed"
    assert len(ha.calls) == 1


async def test_racing_commands_only_one_fetch_and_early_stop(client, group):
    import asyncio
    sender, a, b, phone = group
    rows = await inventory(sender)
    ids = [str(uuid4()), str(uuid4())]
    results = await asyncio.gather(*(send(sender, rows[:1], pid) for pid in ids))
    assert sorted(r.status_code for r in results) == [200, 409]
    pid = next(r.json()["play_id"] for r in results if r.status_code == 200)
    assert (await inventory(sender))[0]["state"] == "busy"
    for _ in range(2):
        result = await client.post(f"{BASE}/{pid}/stop", headers=sender.auth)
        assert result.json()["outputs"][0]["state"] == "stopped"
    assert room_audio._plays[UUID(pid)].data is None
    assert (await a.fetch(pid)).status_code == 409
    for target in (a, b, phone):
        assert (await target.beat()).json()["action"] == "idle"


async def test_expiry_and_local_interruption_do_not_replay(client, group):
    sender, a, b, phone = group
    pid = str(uuid4())
    rows = await inventory(sender)
    assert (await send(sender, rows[:1], pid)).status_code == 200
    room_audio._plays[UUID(pid)].start -= room_audio.PICKUP + 1
    assert (await a.fetch(pid)).status_code == 409
    assert room_audio._plays[UUID(pid)].data is None
    assert (await send(sender, rows[:1], str(uuid4()))).status_code == 409
    pid = str(uuid4())
    assert (await send(sender, (await inventory(sender))[1:2], pid)).status_code == 200
    assert (await b.fetch(pid)).status_code == 200
    await b.beat(play_id=pid, state="ready")
    await b.beat(play_id=pid, state="playing", volume=24)
    await b.beat(play_id=pid, state="failed")
    assert (await client.get(f"{BASE}/{pid}", headers=sender.auth)).json()["outputs"][0]["state"] == "failed"
    for target in (a, b, phone):
        assert (await target.beat()).json()["action"] == "idle"
