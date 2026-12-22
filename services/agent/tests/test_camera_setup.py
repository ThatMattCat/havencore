"""Synthetic, loopback-only camera setup and discovery contracts."""

import json

import httpx
from aiohttp import web
from fastapi import FastAPI

from selene_agent.api import camera_setup as setup
from selene_agent.api import camera_visits

PATH = "/api/camera-setup"
MARKER = {"X-HavenCore-Dashboard": "camera-setup"}
DASH = MARKER | {"Origin": "https://agent"}
BODY = {"schema_version": 1, "action": "pause", "expected": 2, "camera": "entry"}


async def test_discovery_maps_only_explicit_device_and_registry_matches(tmp_path, monkeypatch):
    entries = [
        {"id": "one", "entity_id": "camera.renamed", "device_id": "private_device"},
        {"id": "two", "entity_id": "camera.low", "device_id": "other"},
        {"id": "three", "entity_id": "number.delay", "device_id": "private_device"},
        {"id": "four", "entity_id": "binary_sensor.test", "device_id": "unrelated"},
        {"id": "five", "entity_id": "camera.unbound", "device_id": "other", "disabled_by": "user"},
    ]
    states = [
        {"entity_id": "camera.renamed", "state": "idle", "attributes": {"access_token": "private"}}
    ]
    mapping = {
        "schema_version": 1,
        "cameras": [
            {
                "id": "entry",
                "device_id": "private_device",
                "inputs": [
                    {"id": "high", "registry_id": "one", "label": "main"},
                    {"id": "low", "registry_id": "two", "label": "sub"},
                ],
            }
        ],
    }
    (tmp_path / "bindings.json").write_text(json.dumps(mapping))
    monkeypatch.setattr(setup, "ROOT", tmp_path)
    commands = []

    async def ha(request):
        socket = web.WebSocketResponse()
        await socket.prepare(request)
        await socket.send_json({"type": "auth_required"})
        assert (await socket.receive_json())["access_token"] == "synthetic"
        await socket.send_json({"type": "auth_ok"})
        for rows in (entries, states):
            command = await socket.receive_json()
            commands.append(command["type"])
            await socket.send_json(
                {"type": "result", "id": command["id"], "success": True, "result": rows}
            )
        await socket.close()
        return socket

    app = web.Application()
    app.router.add_get("/ws", ha)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        monkeypatch.setattr(
            setup.config, "HA_WS_URL", f"ws://127.0.0.1:{runner.addresses[0][1]}/ws"
        )
        monkeypatch.setattr(setup.config, "HAOS_TOKEN", "synthetic")
        groups = await setup.discover()
        assert commands == ["config/entity_registry/list", "get_states"]
        assert len(groups) == 2
        assert groups[0][0] == {
            "camera": "entry",
            "input": "high",
            "entity": "camera.renamed",
            "status": "available",
        }
        assert groups[0][1]["entity"] == "number.delay"
        assert groups[1][0]["status"] == "mismatch"
        assert groups[1][1]["status"] == "disabled"
        assert "private" not in str(groups) and "binary_sensor" not in str(groups)
    finally:
        await runner.cleanup()


async def test_only_dashboard_can_use_separate_credential_and_fixed_destination(
    tmp_path, monkeypatch
):
    calls = []
    token = tmp_path / "setup"
    monkeypatch.setattr(setup, "_SETUP", token)
    monkeypatch.setattr(setup.config, "HAOS_TOKEN", "")

    async def private(request):
        assert request.headers["Authorization"] == "Bearer " + "A" * 48
        assert "x-havencore-dashboard" not in request.headers
        calls.append(request.method)
        if request.method == "POST":
            body = await request.json()
            if body == BODY:
                return web.json_response({"schema_version": 1, "revision": 3})
            if body["action"] == "preview":
                return web.json_response(
                    {"detail": "capture.detect_fps exceeds host budget"}, status=422
                )
            return web.json_response({"detail": "private"}, status=409)
        return web.json_response({"schema_version": 1, "cameras": []})

    app = web.Application()
    app.router.add_route("*", "/v1/setup", private)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        monkeypatch.setattr(camera_visits, "_ROOT", f"http://127.0.0.1:{runner.addresses[0][1]}/v1")
        agent = FastAPI()
        agent.include_router(setup.router, prefix="/api")
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=agent), base_url="https://agent"
        ) as client:
            assert (await client.get(PATH, headers=MARKER)).status_code == 503
            token.write_text("A" * 48)
            for headers in (
                {},
                MARKER,
                DASH | {"Authorization": "Bearer phone"},
                DASH | {"Sec-Fetch-Site": "same-site"},
                DASH | {"Origin": "https://other"},
                DASH | {"X-HavenCore-Dashboard": "camera-visits"},
            ):
                assert (await client.post(PATH, json=BODY, headers=headers)).status_code == 403
            assert (await client.post(PATH, headers=DASH, content=b"x" * 65537)).status_code == 413
            assert (
                await client.post(
                    PATH, headers=DASH, content=b'{"action":"pause","action":"pause"}'
                )
            ).status_code == 422
            assert not calls
            result = await client.get(PATH, headers=MARKER)
            assert (
                result.json()["devices"] is None and "no-store" in result.headers["cache-control"]
            )
            assert (await client.post(PATH, json=BODY, headers=DASH)).json()["revision"] == 3
            conflict = await client.post(PATH, json=BODY | {"expected": 1}, headers=DASH)
            assert conflict.status_code == 409 and "private" not in conflict.text
            invalid = await client.post(PATH, json=BODY | {"action": "preview"}, headers=DASH)
            assert invalid.status_code == 422 and "host budget" in invalid.text
            assert calls == ["GET", "POST", "POST", "POST"]
    finally:
        await runner.cleanup()
