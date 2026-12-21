"""Display isolation and readback against disposable tables and synthetic HA."""
from argparse import Namespace
from datetime import datetime, timedelta, timezone
from uuid import UUID

import pytest

from selene_agent.api import rooms
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_pairing import bearer, client, ENROLL, ME  # noqa: F401
from tests.test_rooms import ha, HOME, LAMP, pair  # noqa: F401

DISPLAY = "/api/companion/pairing/display"
HEAT = "climate.den"
NOW = datetime.now(timezone.utc) - timedelta(minutes=5)
FIRST = NOW.isoformat()
NEXT = (NOW + timedelta(seconds=1)).isoformat()


async def display(client):
    invite = bearer((await registry.invite()).token)
    body = {"label": "Tablet", "display": True}
    assert (await client.post(ENROLL, headers=invite, json=body | {"reminders": True})).status_code == 422
    data = (await client.post(ENROLL, headers=invite, json=body)).json()
    assert data["scopes"] == ["identity", "display"]
    return UUID(data["pairing_id"]), bearer(data["credential"])


async def assign(uid, area="d", reads=(LAMP, HEAT), controls=(LAMP, HEAT)):
    return await run(Namespace(command="display", pairing_id=uid, area=area, read=list(reads), control=list(controls)))


async def test_distinct_pairing_roles_and_owner_lists(client, ha):
    uid, auth = await display(client)
    phone, personal = await pair(client)
    assert (await client.get(DISPLAY)).status_code == 401
    assert (await client.get(DISPLAY, headers=auth)).status_code == 403
    assert await assign(phone) == 1
    assert await assign(uid, reads=["light.*"]) == 1
    assert await assign(uid, reads=[HEAT]) == 1
    assert await assign(uid, reads=["sensor.x"], controls=["sensor.x"]) == 1
    assert await assign(uid) == 0
    assert not await registry.set_home(uid, [LAMP])
    assert not await registry.set_memory(uid, "manage")
    assert not await registry.set_people(uid, "review")
    assert not await registry.set_operations(uid, True)
    assert not await registry.set_speakers(uid, ["media_player.x=192.0.2.1"])
    assert not await registry.set_cameras(uid, ["camera.a"])
    assert not await registry.set_automations(uid, "manage", decide=True, admin=True)
    assert (await client.get(ME, headers=auth)).json()["scopes"] == ["identity", "display"]
    assert (await client.get(HOME, headers=auth)).status_code == 403
    assert (await client.get(DISPLAY, headers=personal)).status_code == 403
    assert (await client.get("http://agent" + DISPLAY, headers=auth)).status_code == 403


def add(ha, key, state, area="d", **attrs):
    ha.registry["entity"].append({"entity_id": key, "area_id": area})
    ha.states[key] = dict(entity_id=key, state=state, last_updated=FIRST, attributes=attrs)


async def test_filtered_snapshots_and_missing_registry(client, ha):
    uid, auth = await display(client)
    other, kitchen = await display(client)
    ha.states["automation.daily"]["last_updated"] = FIRST
    ha.states[LAMP]["last_updated"] = FIRST
    add(ha, "binary_sensor.window", "off", device_class="window")
    ha.states["binary_sensor.window"]["last_changed"] = FIRST
    add(ha, "sensor.bed", "private")
    add(ha, "sensor.oven", "private", "k")
    add(ha, "weather.local", "sunny", temperature=16, forecast="private")
    add(ha, "media_player.room", "playing", media_title="Song", media_content_id="private")
    add(ha, "sensor.old", "22")
    ha.states["sensor.old"]["last_updated"] = (NOW - timedelta(hours=4)).isoformat()
    add(ha, "sensor.absent", "12")
    del ha.states["sensor.absent"]
    reads = [LAMP, "binary_sensor.window", "sensor.old", "sensor.absent", "sensor.oven", "weather.local",
             "automation.daily", "media_player.room"]
    assert await assign(uid, reads=reads, controls=[]) == 0
    assert await assign(other, area="k", reads=reads, controls=[]) == 0
    response = await client.get(DISPLAY, headers=auth)
    assert response.headers["cache-control"] == "no-store"
    assert "private" not in response.text and "sensor.bed" not in response.text and "oven" not in response.text
    assert response.json()["room"] == "Den"
    rows = {r["entity_id"]: r for r in response.json()["entities"]}
    assert rows["binary_sensor.window"]["kind"] == "window" and rows["binary_sensor.window"]["triggered"]
    assert rows["sensor.old"]["state"] == "stale" and rows["sensor.absent"]["state"] == "unavailable"
    assert rows["weather.local"]["current"] == 16 and rows["media_player.room"]["title"] == "Song"
    assert rows["automation.daily"]["triggered"] and not rows[LAMP]["controllable"]
    room = (await client.get(DISPLAY, headers=kitchen)).json()
    assert room["room"] == "Kitchen" and room["entities"][0]["entity_id"] == "sensor.oven"
    assert room["assignment"] != response.json()["assignment"]
    ha.registry.clear()
    assert (await client.get(DISPLAY, headers=auth)).status_code == 502


async def setup(client, ha, **options):
    uid, auth = await display(client)
    ha.states[LAMP]["last_updated"] = FIRST
    add(ha, HEAT, "heat", supported_features=1, temperature=21, target_temp_step=.5,
        current_temperature=20, min_temp=18, max_temp=22)
    assert await assign(uid, **options) == 0
    data = (await client.get(DISPLAY, headers=auth)).json()
    return uid, auth, dict(assignment=data["assignment"], entity_id=LAMP, expected_updated=FIRST, power=True)


@pytest.mark.parametrize("entity", [HEAT, LAMP])
async def test_exact_adjustment_and_delayed_report(client, ha, entity):
    uid, auth, cmd = await setup(client, ha)
    if entity == HEAT:
        cmd.pop("power")
        cmd.update(entity_id=HEAT, target=21.5)
    reads = []

    def update(raw):
        reads.append(raw["entity_id"])
        if len(reads) == 2:
            raw.update(last_updated=NEXT)
            if entity == HEAT:
                raw["attributes"]["temperature"] = 21.5
            else:
                raw["state"] = "on"

    ha.update = update
    data = (await client.post(DISPLAY, headers=auth, json=cmd)).json()
    assert data["outcome"] == "confirmed" and data["entity"]["updated"] == NEXT
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).json()["outcome"] == "changed"
    expected = ("/api/services/climate/set_temperature", {"entity_id": HEAT, "temperature": 21.5})
    assert ha.calls == [expected if entity == HEAT else ("/api/services/light/turn_on", {"entity_id": LAMP})]


async def test_read_only_unsupported_and_reassigned(client, ha):
    uid, auth, cmd = await setup(client, ha, controls=[HEAT])
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 403
    for edit in [dict(power=1), dict(entity_id="light.other", target=10), dict(service="stop"), dict(entity_id=HEAT)]:
        assert (await client.post(DISPLAY, headers=auth, json=cmd | edit)).status_code == 422
    cmd.pop("power")
    cmd.update(entity_id=HEAT, target=25)
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 422
    ha.states[HEAT]["attributes"]["supported_features"] = 2
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).json()["outcome"] == "changed"
    ha.registry["entity"][-1]["area_id"] = "k"
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 403
    await assign(uid)
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 409
    assert not ha.calls


async def test_revoked_preflight_and_late_snapshot(client, ha, monkeypatch):
    uid, auth, cmd = await setup(client, ha)

    async def revoke():
        await registry.revoke(uid)

    ha.preflight = revoke
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 401
    assert not ha.calls
    uid, auth, cmd = await setup(client, ha)
    original = rooms._rest

    async def replace(client, path):
        await assign(uid, area="k")
        return await original(client, path)

    monkeypatch.setattr(rooms, "_rest", replace)
    assert (await client.get(DISPLAY, headers=auth)).status_code == 409


async def test_no_confirmation_from_service_response(client, ha):
    uid, auth, cmd = await setup(client, ha)
    result = (await client.post(DISPLAY, headers=auth, json=cmd)).json()
    assert result["outcome"] == "unconfirmed" and result["entity"]["state"] == "off"
    assert len(ha.calls) == 1
