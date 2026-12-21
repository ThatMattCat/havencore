"""Synthetic HA, isolated PostgreSQL, real pairing and owner commands."""
from argparse import Namespace
from uuid import UUID

from aiohttp import web
import pytest

from selene_agent.api import rooms
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_pairing import bearer, client, ENROLL, ME  # noqa: F401

HOME = "/api/companion/pairing/home"
LAMP = "light.lamp"
FIRST = "2026-12-20T09:00:00+00:00"
NEXT = "2026-12-20T09:01:00+00:00"
COMMAND = {"entity_id": LAMP, "state": "on", "brightness_pct": 50, "expected_updated": FIRST}


async def pair(client):
    invite = await device_registry.invite()
    r = await client.post(ENROLL, headers=bearer(invite.token), json={"label": "Phone", "reminders": True})
    assert r.json()["scopes"] == ["identity", "reminders"]
    return UUID(r.json()["pairing_id"]), bearer(r.json()["credential"])


async def grant(uid, *entities, disable=False):
    return await run(Namespace(command="home", pairing_id=uid, entities=list(entities), disable=disable))


@pytest.fixture
async def ha(monkeypatch):
    states = {
        LAMP: dict(state="off", attributes={"friendly_name": "Lamp", "supported_color_modes": ["hs"]}),
        "switch.desk": dict(state="on"), "fan.desk": dict(state="off", attributes={"supported_features": 1}),
        "light.basic": dict(state="off", attributes={"supported_color_modes": ["onoff"]}),
        "sensor.temp": dict(state="unknown"), "scene.night": dict(state="unknown"),
        "automation.daily": dict(state="off", attributes={"last_triggered": "2026-12-20T00:00:00Z"}),
        "switch.plug": dict(state="unavailable"),
    }
    for key, item in states.items():
        item.update(entity_id=key, last_updated=FIRST, last_changed="v0")
    registry = {
        "area": [{"area_id": "k", "name": "Kitchen"}, {"area_id": "d", "name": "Den"}],
        "device": [{"id": "x", "area_id": "k"}],
        "entity": [{"entity_id": LAMP, "device_id": "x", "area_id": "d"},
                   {"entity_id": "switch.desk", "device_id": "x"}],
    }
    calls = []
    fake = Namespace(states=states, calls=calls, registry=registry, update=None, preflight=None, fail=False)

    async def ws(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"type": "auth_required"})
        assert await socket.receive_json() == {"type": "auth", "access_token": "synthetic"}
        await socket.send_json({"type": "auth_ok"})
        async for frame in socket:
            msg = frame.json()
            if msg["type"] == "config/entity_registry/get_entries":
                key, = msg["entity_ids"]
                entry = next((e for e in registry["entity"] if e["entity_id"] == key), None)
                await socket.send_json({"id": msg["id"], "success": True, "result": {key: entry}})
                continue
            if msg["type"] in ("camera/capabilities", "camera/stream"):
                await socket.send_json(fake.camera(msg))
                continue
            name = msg["type"].removeprefix("config/").removesuffix("_registry/list")
            assert name in ("area", "device", "entity") and msg["type"] == f"config/{name}_registry/list"
            await socket.send_json({"id": msg["id"], "success": bool(registry), "result": registry.get(name)})
            if not registry:
                break
        return socket

    async def rest(request):
        if request.path.startswith("/api/hls/"):
            return await fake.media(request)
        assert request.headers["Authorization"] == "Bearer synthetic"
        if fake.fail:
            return web.Response(status=500, text="private error")
        if request.method == "POST":
            body = await request.json()
            calls.append((request.path, body))
            # A misleading success body must never serve as verification.
            return web.json_response([{"entity_id": LAMP, "state": "on", "attributes": {"brightness": 128}}])
        if request.path == "/api/states":
            return web.json_response(list(states.values()))
        if fake.preflight:
            await fake.preflight()
        key = request.path.split("/")[-1]
        if key not in states:
            return web.Response(status=404)
        if calls and fake.update:
            fake.update(states[key])
        return web.json_response(states[key])

    app = web.Application()
    app.router.add_get("/api/websocket", ws)
    app.router.add_route("*", "/api/{path:.*}", rest)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    base = f"127.0.0.1:{runner.addresses[0][1]}/api"
    monkeypatch.setattr(rooms.config, "HAOS_URL", "http://" + base)
    monkeypatch.setattr(rooms.config, "HA_WS_URL", "ws://" + base + "/websocket")
    monkeypatch.setattr(rooms.config, "HAOS_TOKEN", "synthetic")
    try:
        yield fake
    finally:
        await runner.cleanup()


async def test_owner_grants_and_identity(client, ha):
    uid, phone = await pair(client)
    _, tablet = await pair(client)
    assert (await client.get(HOME)).status_code == 401
    assert (await client.get(HOME, headers=phone)).status_code == 403
    assert await grant(uid, "lock.entry") == 1
    assert await grant(uid, "light.*") == 1
    assert await grant(uid) == 0
    assert (await client.get(ME, headers=phone)).json()["scopes"][-1] == "home_read"
    assert (await client.post(HOME, headers=phone, json=COMMAND)).status_code == 403
    assert await grant(uid, LAMP) == 0
    assert (await client.get(ME, headers=phone)).json()["scopes"][-1] == "home_control"
    assert (await client.get("http://agent" + HOME, headers=phone)).status_code == 403
    assert (await client.get(HOME, headers=tablet)).status_code == 403
    assert (await client.post(HOME, headers=tablet, json=COMMAND)).status_code == 403
    assert await grant(uid, disable=True) == 0
    assert (await client.get(HOME, headers=phone)).status_code == 403
    assert await grant(uid, LAMP) == 0

    async def revoke():
        assert await device_registry.revoke(uid)

    ha.preflight = revoke
    assert (await client.post(HOME, headers=phone, json=COMMAND)).status_code == 403
    assert (await client.post(HOME, headers=phone, json=COMMAND)).status_code == 401
    assert await grant(uid, LAMP) == 1
    assert not ha.calls


async def test_rooms_and_partial_registry(client, ha, monkeypatch):
    uid, auth = await pair(client)
    await grant(uid, LAMP)
    result = await client.get(HOME, headers=auth)
    assert result.headers["cache-control"] == "no-store"
    assert result.json()["areas_available"]
    entities = {e["entity_id"]: e for e in result.json()["entities"]}
    assert entities[LAMP]["area"] == "Den" and entities[LAMP]["controllable"] and entities[LAMP]["dimmable"]
    assert entities["switch.desk"]["area"] == "Kitchen" and not entities["switch.desk"]["controllable"]
    assert entities["automation.daily"]["last_triggered"] and entities["scene.night"]["name"] == "scene.night"
    assert "attributes" not in entities[LAMP]
    ha.registry.clear()
    partial = (await client.get(HOME, headers=auth)).json()
    assert partial["areas_available"] is False and len(partial["entities"]) == len(entities)
    ha.fail = True
    error = await client.get(HOME, headers=auth)
    assert error.status_code == 502 and "private" not in error.text
    monkeypatch.setattr(rooms.config, "HAOS_URL", "")
    assert (await client.get(HOME, headers=auth)).status_code == 503


async def test_reject_unsupported_and_stale(client, ha):
    uid, auth = await pair(client)
    await grant(uid, LAMP, "switch.plug", "light.basic", "light.missing")
    for edit in (dict(entity_id="light.x/y"), dict(state="toggle"), dict(entity_id="lock.entry"),
                 dict(entity_id="scene.night"), dict(brightness_pct=0), dict(brightness_pct=101),
                 dict(brightness_pct=True), dict(state="off"), dict(percentage=5), dict(service="toggle")):
        assert (await client.post(HOME, headers=auth, json=COMMAND | edit)).status_code == 422
    basic = COMMAND | {"brightness_pct": None}
    assert (await client.post(HOME, headers=auth, json=basic | {"entity_id": "switch.desk"})).status_code == 403
    assert (await client.post(HOME, headers=auth, json=basic | {"entity_id": "light.missing"})).status_code == 404
    for cmd in (COMMAND | {"expected_updated": "old"}, COMMAND | {"entity_id": "light.basic"},
                basic | {"entity_id": "switch.plug"}):
        assert (await client.post(HOME, headers=auth, json=cmd)).json()["outcome"] == "changed"
    assert not ha.calls


async def test_delayed_readback_and_replay(client, ha):
    uid, auth = await pair(client)
    await grant(uid, LAMP)

    def update(entity):
        if entity["state"] == "on":
            entity["attributes"]["brightness"] = 128
        entity.update(state="on", last_updated=NEXT)

    ha.update = update
    result = (await client.post(HOME, headers=auth, json=COMMAND)).json()
    assert result["outcome"] == "confirmed" and result["entity"]["brightness_pct"] == 50
    assert (await client.post(HOME, headers=auth, json=COMMAND)).json()["outcome"] == "changed"
    assert ha.calls == [("/api/services/light/turn_on", {"entity_id": LAMP, "brightness_pct": 50})]


async def test_mismatch_and_lost_readback(client, ha):
    uid, auth = await pair(client)
    await grant(uid, LAMP)

    def partial(entity):
        entity.update(state="on", last_updated=NEXT)
        entity["attributes"]["brightness"] = 102

    ha.update = partial
    result = (await client.post(HOME, headers=auth, json=COMMAND)).json()
    assert result["outcome"] == "unconfirmed" and result["entity"]["brightness_pct"] == 40
    assert len(ha.calls) == 1
    ha.calls.clear()
    ha.update = lambda e: e.update(entity_id="light.wrong")
    assert (await client.post(HOME, headers=auth, json=COMMAND | {"expected_updated": NEXT})).status_code == 502
    assert len(ha.calls) == 1


async def test_fan_and_switch(client, ha):
    uid, auth = await pair(client)
    await grant(uid, "fan.desk", "switch.desk")
    for key, state, service, extra in (("fan.desk", "on", "fan/set_percentage", {"percentage": 50}),
                                       ("switch.desk", "off", "switch/turn_off", {})):
        def update(entity):
            entity.update(state=state, last_updated=NEXT)
            entity.setdefault("attributes", {}).update(extra)
        ha.calls.clear()
        ha.update = update
        cmd = dict(entity_id=key, expected_updated=FIRST, state=state, **extra)
        assert (await client.post(HOME, headers=auth, json=cmd)).json()["outcome"] == "confirmed"
        assert ha.calls[-1] == ("/api/services/" + service, {"entity_id": key, **extra})


async def test_feature_gates_and_assumed_state(client, ha):
    uid, auth = await pair(client)
    await grant(uid, "fan.desk", LAMP)
    fan = ha.states["fan.desk"]["attributes"]
    fan.update(supported_features=32, percentage_step=100 / 3)
    ha.states[LAMP]["attributes"]["assumed_state"] = True
    data = (await client.get(HOME, headers=auth)).json()
    entities = {e["entity_id"]: e for e in data["entities"]}
    assert not entities[LAMP]["controllable"]
    assert entities["fan.desk"]["power_control"]
    assert not entities["fan.desk"]["speed_control"]
    assert entities["fan.desk"]["speed_count"] == 3
    cmd = dict(entity_id="fan.desk", expected_updated=FIRST, state="on")
    for body in (cmd | {"percentage": 50}, COMMAND):
        assert (await client.post(HOME, headers=auth, json=body)).json()["outcome"] == "changed"
    fan.update(supported_features=1)
    assert (await client.post(HOME, headers=auth, json=cmd)).json()["outcome"] == "changed"
    assert not ha.calls


async def test_old_readback_cannot_confirm(client, ha):
    uid, auth = await pair(client)
    await grant(uid, LAMP)

    def old(entity):
        entity.update(state="on", last_updated="2026-12-19T17:00:00+00:00")
        entity["attributes"]["brightness"] = 128

    ha.update = old
    assert (await client.post(HOME, headers=auth, json=COMMAND)).json()["outcome"] == "unconfirmed"
    assert len(ha.calls) == 1
