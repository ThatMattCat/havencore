"""First run with synthetic HA and no camera worker, bindings or grants."""

# ruff: noqa: F811  # Shared pytest database fixture.

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from aiohttp import web
from fastapi import FastAPI

from selene_agent.api import camera_overview as api
from selene_agent.api import cameras
from tests.test_device_registry import pool  # noqa: F401

BASE = "/api/cameras"
OVERVIEW = BASE + "/overview"
PORCH = BASE + "/camera.porch"
MARKER = {"X-HavenCore-Dashboard": "cameras"}
DASH = MARKER | {"Origin": "https://agent"}
JPEG = b"\xff\xd8synthetic\xff\xd9"


@pytest.fixture
async def house(pool, monkeypatch):
    await api.agent_state.ensure_schema()
    await pool.execute(api.db.CAMERA_ZONES_SQL)
    state = SimpleNamespace(
        entries=[
            {"entity_id": "camera.porch", "id": "private_id", "device_id": "private_device"},
            {"entity_id": "camera.low", "id": "low", "device_id": "private_device"},
            {"entity_id": "camera.disabled", "id": "disabled", "disabled_by": "user"},
            {"entity_id": "camera.offline", "id": "offline"},
            {"entity_id": "switch.private", "id": "private"},
        ],
        states=[
            {
                "entity_id": "camera.porch",
                "state": "idle",
                "attributes": {
                    "friendly_name": "Front porch",
                    "access_token": "private",
                    "entity_picture": "private",
                },
            },
            {"entity_id": "camera.low", "state": "recording"},
            {"entity_id": "camera.standalone", "state": "streaming"},
            {"entity_id": "camera.off", "state": "off"},
            {"entity_id": "camera.offline", "state": "unavailable"},
            {"entity_id": "camera.restored", "state": "idle", "attributes": {"restored": True}},
            {"entity_id": "camera.invalid/path", "state": "idle"},
            {"entity_id": "sensor.private", "state": "private"},
        ],
        registry=True,
        online=True,
        face=False,
        media=[],
        data=JPEG,
        slow=False,
        start=asyncio.Event(),
        resume=asyncio.Event(),
    )

    async def handle(request):
        assert request.method == "GET"
        if request.path == "/api/websocket":
            ws = web.WebSocketResponse()
            await ws.prepare(request)
            await ws.send_json({"type": "auth_required"})
            assert (await ws.receive_json())["access_token"] == "synthetic"
            await ws.send_json({"type": "auth_ok"})
            cmd = await ws.receive_json()
            assert cmd["type"] == "config/entity_registry/list"
            await ws.send_json(
                {
                    "type": "result",
                    "id": cmd["id"],
                    "success": state.registry,
                    "result": state.entries,
                }
            )
            await ws.close()
            return ws
        if request.path == BASE:
            if not state.face:
                return web.Response(status=503, text="private")
            return web.json_response(
                [
                    {
                        "camera_entity": "camera.porch",
                        "sensor_entity": "binary_sensor.porch_person",
                    },
                    {
                        "camera_entity": "camera.guess_clear",
                        "sensor_entity": "binary_sensor.guess_person",
                    },
                ]
            )
        assert request.headers["Authorization"] == "Bearer synthetic"
        if not state.online:
            return web.Response(status=503, text="private")
        if request.path == "/api/states":
            return web.json_response(state.states)
        if request.path.startswith("/api/states/"):
            entity = request.path.split("/")[-1]
            return web.json_response(next(s for s in state.states if s["entity_id"] == entity))
        assert request.path.startswith("/api/camera_proxy/")
        state.media.append(request.path)
        if state.slow:
            state.start.set()
            await state.resume.wait()
        return web.Response(body=state.data, content_type="image/jpeg")

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host = f"127.0.0.1:{runner.addresses[0][1]}"
        monkeypatch.setattr(api.config, "HAOS_TOKEN", "synthetic")
        monkeypatch.setattr(api.config, "HAOS_URL", "http://" + host + "/api")
        monkeypatch.setattr(api.config, "HA_WS_URL", "ws://" + host + "/api/websocket")
        monkeypatch.setattr(cameras, "FACE_REC_API_BASE", "http://" + host)
        agent = FastAPI()
        agent.include_router(cameras.router, prefix="/api")
        agent.include_router(api.router, prefix="/api")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=agent), base_url="https://agent"
        ) as client:
            yield client, state
    finally:
        state.resume.set()
        await runner.cleanup()


async def catalog(client):
    response = await client.get(OVERVIEW, headers=MARKER)
    assert response.status_code == 200 and "no-store" in response.headers["cache-control"]
    assert "private" not in response.text
    rows = response.json()["cameras"]
    assert len(rows) == len({row["camera_entity"] for row in rows})
    return {row["camera_entity"]: row for row in rows}


async def toggle(client, enabled, path=PORCH):
    body = {"enabled": enabled}
    if enabled:
        row = (await catalog(client)).get(path.split("/")[-1])
        body["source_revision"] = row["source_revision"] if row else None
    return await client.put(path + "/preview", headers=DASH, json=body)


async def test_first_run_no_face_or_worker_and_no_truncation(house, pool):
    client, ha = house
    rows = await catalog(client)
    assert {key: c["status"] for key, c in rows.items()} == {
        "camera.porch": "available",
        "camera.low": "available",
        "camera.standalone": "available",
        "camera.disabled": "disabled",
        "camera.offline": "unavailable",
        "camera.off": "off",
        "camera.restored": "unavailable",
    }
    assert rows["camera.porch"]["name"] == "Front porch"
    assert not any(c["preview_enabled"] for c in rows.values())
    assert not await pool.fetchval("SELECT count(*) FROM agent_state")
    assert not await pool.fetchval("SELECT count(*) FROM camera_zones")
    ha.entries.extend({"entity_id": f"camera.sample_{i}", "id": str(i)} for i in range(150))
    ha.face = True
    await api.db.upsert_camera_zone("camera.old", zone="entry", zone_label="Old", notes=None)
    await api.db.upsert_camera_zone("camera.low", zone="side", zone_label=None, notes="private")
    rows = await catalog(client)
    assert len(rows) == 158
    assert rows["camera.old"]["status"] == "missing"
    assert rows["camera.low"]["zone"] == "side"
    assert rows["camera.porch"]["sensor_entity"] == "binary_sensor.porch_person"
    assert "camera.guess_clear" not in rows and not ha.media
    changed = await client.put(BASE + "/camera.low/zone", json={"zone": "back"})
    assert changed.is_success
    assert (await api.db.get_camera_zone("camera.low"))["notes"] == "private"
    await client.put(BASE + "/camera.low/zone", json={"zone": "back", "notes": None})
    assert (await api.db.get_camera_zone("camera.low"))["notes"] is None


async def test_partial_outage_and_disabled_preview(house):
    client, ha = house
    for key in ("disabled", "off", "offline", "restored", "missing"):
        assert (await toggle(client, True, BASE + "/camera." + key)).status_code == 409
    ha.registry = False
    assert "camera.standalone" in await catalog(client)
    assert (await toggle(client, True, BASE + "/camera.standalone")).is_success
    ha.online = False
    assert (await catalog(client))["camera.standalone"]["status"] == "unverified"
    assert (await toggle(client, False, BASE + "/camera.standalone")).is_success
    assert not await catalog(client)
    ha.registry = True
    assert (await catalog(client))["camera.porch"]["status"] == "unverified"
    assert not ha.media


async def test_preview_per_entity_and_identity_change(house):
    client, ha = house
    assert (await client.get(PORCH + "/snapshot", headers=MARKER)).status_code == 403
    assert (await toggle(client, True)).is_success
    rows = await catalog(client)
    assert rows["camera.porch"]["preview_enabled"] and not rows["camera.low"]["preview_enabled"]
    assert (await client.get(BASE + "/camera.low/snapshot", headers=MARKER)).status_code == 403
    assert not ha.media
    reply = await client.get(PORCH + "/snapshot", headers=MARKER)
    assert reply.content == JPEG and "no-store" in reply.headers["cache-control"]
    ha.data = b"private"
    bad = await client.get(PORCH + "/snapshot", headers=MARKER)
    assert bad.status_code == 502 and "private" not in bad.text
    ha.entries[0]["id"] = "replacement"
    assert (await catalog(client))["camera.porch"]["preview_changed"]
    assert (await client.get(PORCH + "/snapshot", headers=MARKER)).status_code == 403
    assert (await toggle(client, True)).status_code == 409
    ha.online = False
    assert (await toggle(client, False)).is_success
    assert ha.media == ["/api/camera_proxy/camera.porch"] * 2


async def test_disable_drops_inflight_still(house):
    client, ha = house
    assert (await toggle(client, True)).is_success
    ha.slow = True
    pending = asyncio.create_task(client.get(PORCH + "/snapshot", headers=MARKER))
    await asyncio.wait_for(ha.start.wait(), timeout=3)
    assert (await toggle(client, False)).is_success
    assert (await toggle(client, True)).is_success
    ha.resume.set()
    reply = await pending
    assert reply.status_code == 403 and JPEG not in reply.content


async def test_dashboard_only_and_no_arbitrary_target(house):
    client, ha = house
    for headers in (
        {},
        DASH | {"Authorization": "Bearer paired"},
        DASH | {"Origin": "https://other"},
        DASH | {"Sec-Fetch-Site": "same-site"},
        DASH | {"X-HavenCore-Dashboard": "camera-setup"},
    ):
        for path in (OVERVIEW, PORCH + "/snapshot"):
            assert (await client.get(path, headers=headers)).status_code == 403
        assert (
            await client.put(PORCH + "/preview", headers=headers, json={"enabled": True})
        ).status_code == 403
    assert (
        await client.put(PORCH + "/preview", headers=MARKER, json={"enabled": True})
    ).status_code == 403
    for invalid in ({"enabled": 1}, {"enabled": True, "url": "private"}):
        assert (await client.put(PORCH + "/preview", headers=DASH, json=invalid)).status_code == 422
    assert (await toggle(client, True, BASE + "/light.test")).status_code == 422
    assert not ha.media


async def test_stale_source_cannot_be_enabled(house):
    client, ha = house
    row = (await catalog(client))["camera.porch"]
    ha.entries[0]["device_id"] = "changed"
    body = {"enabled": True, "source_revision": row["source_revision"]}
    assert (await client.put(PORCH + "/preview", headers=DASH, json=body)).status_code == 409
    assert not (await catalog(client))["camera.porch"]["preview_enabled"]
    assert not ha.media
