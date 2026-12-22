"""Serve synthetic HA events to the agent in a disposable loopback namespace."""

import asyncio
import json

from aiohttp import web
from selene_agent.services import camera_bridge as bridge


async def fake_ha(request):
    ws = web.WebSocketResponse()
    await ws.prepare(request)
    await ws.send_json({"type": "auth_required"})
    assert await ws.receive_json() == {"type": "auth", "access_token": "synthetic"}
    await ws.send_json({"type": "auth_ok"})
    camera = json.loads((bridge.ROOT / "bindings.json").read_bytes())["cameras"][0]
    entries, states = [], []
    for i, item in enumerate(camera["inputs"]):
        stream = item["label"] in ("main", "sub")
        entity = f"camera.sample_{i}" if stream else f"binary_sensor.sample_{i}"
        entries.append(
            {
                "id": item["registry_id"],
                "device_id": item.get("device_id", camera["device_id"]),
                "entity_id": entity,
            }
        )
        states.append({"entity_id": entity, "state": "idle" if stream else "off"})
    replies = {
        "config/entity_registry/list": entries,
        "get_states": states,
        "subscribe_events": None,
    }
    async for message in ws:
        command = message.json()
        await ws.send_json(
            {
                "type": "result",
                "id": command["id"],
                "success": True,
                "result": replies[command["type"]],
            }
        )
        if command["type"] == "get_states":
            for old in states[2:] + [states[2]]:
                await ws.send_json(
                    {
                        "id": 2,
                        "type": "event",
                        "event": {
                            "event_type": "state_changed",
                            "data": {
                                "entity_id": old["entity_id"],
                                "old_state": old,
                                "new_state": old
                                | {
                                    "state": "on",
                                    "last_changed": bridge.utcnow().isoformat(),
                                },
                                "event_id": "001700000000.004500",
                            },
                        },
                    }
                )
            ready.set()
    return ws


async def main():
    app = web.Application()
    app.router.add_get("/api/websocket", fake_ha)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        bridge.config.HA_WS_URL = (
            f"ws://127.0.0.1:{runner.addresses[0][1]}/api/websocket"
        )
        bridge.config.HAOS_TOKEN = "synthetic"
        bridge.DESTINATION = "http://127.0.0.1:6070/v1/ha"
        async with bridge.camera_bridge():
            await asyncio.wait_for(ready.wait(), 4)
            await asyncio.sleep(1)
    finally:
        await runner.cleanup()


ready = asyncio.Event()
asyncio.run(main())
