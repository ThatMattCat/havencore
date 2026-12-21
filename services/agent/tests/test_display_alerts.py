"""Household-only routing, real pairing and synthetic HA sources."""
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import pytest

from selene_agent.api import display_alerts, rooms
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import DISPLAY, display, add, assign
from tests.test_pairing import client, ME  # noqa: F401
from tests.test_rooms import ha, pair  # noqa: F401
from tests.test_visitors import house, JPEG, PORCH, FRAME, EVENTS  # noqa: F401

BELL = ("doorbell", "automation.ring", "Front door")
BIN = ("reminder", "automation.weekly", "Recycling tonight")
GATE = ("security", "automation.entry", "Gate open")
VIEW = (BELL[1], PORCH)


async def grant(uid, *rules, area="d", views=()):
    return await run(Namespace(command="display", pairing_id=uid, area=area, read=[], control=[],
                               alert=rules, view=views))


async def url(auth):
    device = await registry.authenticate(auth["Authorization"].split()[1])
    return f"{DISPLAY}/{device.assignment}/alerts"


def instant(seconds=0):
    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat()


async def test_exact_grants_and_role(client, ha):
    uid, auth = await display(client)
    phone, personal = await pair(client)
    assert await grant(phone, BELL) == 1
    assert await grant(uid, BELL, views=[VIEW]) == 0
    path = await url(auth)
    for rules, views in [
        ([BELL, BELL], []), ([("doorbell", "automation.*", "Door")], []),
        ([("personal", BELL[1], "Door")], []), ([("security", BELL[1], "Bad\ntext")], []),
        ([BIN], [(BIN[1], PORCH)]), ([BELL], [(BELL[1], "camera.*")]),
        ([BELL], [(GATE[1], PORCH)]), ([BELL], [VIEW, VIEW]),
    ]:
        assert await grant(uid, *rules, views=views) == 1
    assert await url(auth) == path
    assert (await client.get(ME, headers=auth)).json()["scopes"] == ["identity", "display"]
    for target in [path, path + f"/{uuid4()}/frame"]:
        assert (await client.get(target)).status_code == 401
        assert (await client.get("http://agent" + target, headers=auth)).status_code == 403
        assert (await client.get(target, headers=personal)).status_code == 403
    for target in [FRAME, EVENTS, "/api/companion/pairing/reminders"]:
        assert (await client.get(target, headers=auth)).status_code == 403
    assert await assign(uid) == 0
    assert (await client.get(path, headers=auth)).status_code == 409
    assert (await client.get(await url(auth), headers=auth)).status_code == 403


async def test_simultaneous_rooms_dismissal_and_replacement(client, ha):
    one, den = await display(client)
    two, kitchen = await display(client)
    assert await grant(one, BELL, BIN, views=[VIEW]) == 0
    assert await grant(two, GATE, BELL, area="k") == 0
    a, b = await url(den), await url(kitchen)
    for _, key, _ in (BELL, BIN, GATE):
        add(ha, key, "on", friendly_name="private", last_triggered=instant(), notes="private")
    room = (await client.get(DISPLAY, headers=den)).json()
    assert room["alerts"] and room["alert_camera"] and not room["entities"]
    assert (await client.get(a, headers=kitchen)).status_code == 409

    async def events(path=a, auth=den):
        response = await client.get(path, headers=auth)
        assert response.headers["cache-control"] == "no-store"
        for secret in ("private", "automation.", PORCH):
            assert secret not in response.text
        return {r["kind"]: r for r in response.json()["events"]}

    first, second = await events(), await events(b, kitchen)
    assert set(first) == {"reminder", "doorbell"} and set(second) == {"security", "doorbell"}
    assert first["doorbell"]["camera"] and not second["doorbell"]["camera"]
    bell = first["doorbell"]["id"]
    assert bell != second["doorbell"]["id"]
    for path, auth, event in [(b, kitchen, bell), (b, kitchen, second["doorbell"]["id"]),
                               (a, den, first["reminder"]["id"])]:
        assert (await client.get(f"{path}/{event}/frame", headers=auth)).status_code == 410
    for _ in range(2):
        assert (await client.post(f"{a}/{bell}/dismiss", headers=den)).status_code == 200
    assert (await client.get(f"{a}/{bell}/frame", headers=den)).status_code == 410
    assert set(await events()) == {"reminder"} and await events(b, kitchen) == second
    ha.states[BELL[1]]["attributes"]["last_triggered"] = instant()
    await client.post(f"{a}/{bell}/dismiss", headers=den)
    assert (await events())["doorbell"]["id"] != bell
    assert not ha.calls


async def test_only_mark_overlapping_reads(client, ha):
    uid, auth = await display(client)
    assert await registry.assign_display(uid, "d", [BELL[1], "automation.daily"], [], [BELL, GATE])
    add(ha, BELL[1], "on", last_triggered=instant())
    room = (await client.get(DISPLAY, headers=auth)).json()
    bell, daily = room["entities"]
    assert bell["alert_source"] and "alert_source" not in daily
    assert GATE[1] not in str(room) and not room["alert_camera"]


async def test_expired_future_disabled_and_preassignment(client, ha, pool):
    uid, auth = await display(client)
    add(ha, BELL[1], "on", last_triggered=instant())
    assert await grant(uid, BELL, GATE) == 0
    path = await url(auth)
    async def empty():
        assert (await client.get(path, headers=auth)).json()["events"] == []
    await empty()
    await pool.execute("UPDATE display_alert_rules SET since=now()-interval '1 hour'")
    for value in [instant(-46), instant(60), None, "yesterday"]:
        ha.states[BELL[1]]["attributes"]["last_triggered"] = value
        await empty()
    ha.states[BELL[1]].update(state="off", attributes={"last_triggered": instant()})
    await empty()
    ha.fail = True
    assert (await client.get(path, headers=auth)).status_code == 502


@pytest.mark.parametrize("change, status", [
    ("revoke", 401), ("reassign", 409), ("expire", 410), ("dismiss", 410), ("replace", 410),
])
async def test_late_camera_recheck(client, house, monkeypatch, change, status):
    uid, auth = await display(client)
    assert await grant(uid, BELL, views=[VIEW]) == 0
    path = await url(auth)
    trigger = {"last_triggered": instant()}
    original = rooms._rest

    async def read(connection, resource):
        if resource == "states/" + BELL[1]:
            return dict(entity_id=BELL[1], state="on", attributes=trigger)
        return await original(connection, resource)

    monkeypatch.setattr(rooms, "_rest", read)
    event, = (await client.get(path, headers=auth)).json()["events"]
    base = path + "/" + event["id"]
    frame = base + "/frame"
    response = await client.get(frame, headers=auth)
    assert response.content == JPEG and "no-store" in response.headers["cache-control"]
    assert house.calls == ["/api/states/" + PORCH, "/api/camera_proxy/" + PORCH]
    house.state = "off"
    assert (await client.get(frame, headers=auth)).status_code == 409
    house.state = "idle"

    async def interrupt():
        if change == "revoke":
            await registry.revoke(uid)
        elif change == "reassign":
            await assign(uid, area="k")
        elif change == "expire":
            monkeypatch.setattr(display_alerts, "_LIFETIME", timedelta(0))
        elif change == "dismiss":
            await client.post(base + "/dismiss", headers=auth)
        else:
            trigger.update(last_triggered=instant())

    house.slow = interrupt
    response = await client.get(frame, headers=auth)
    assert response.status_code == status and JPEG not in response.content
