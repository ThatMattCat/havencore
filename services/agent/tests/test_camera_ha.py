"""A synthetic HA registry, WebSocket and private shadow sink. No real services."""

import asyncio
import json
from datetime import timedelta

import pytest
from aiohttp import web
from selene_agent.services import camera_bridge as bridge
from selene_agent.services.camera_ha import Bindings, Inventory

SHADOW = "S" * 48
OPAQUE = "001700000000.000450"
CAMERA = "demo_entry"
DEVICE = "demo_device"
NAMES = {
    "main": "camera.synthetic_one",
    "sub": "camera.synthetic_two",
    "person": "binary_sensor.named_like_an_animal",
    "animal": "binary_sensor.b",
    "vehicle": "binary_sensor.c",
    "motion": "binary_sensor.d",
    "contact": "binary_sensor.e",
    "doorbell": "event.f",
}
MAPPING = {
    "schema_version": 1,
    "cameras": [
        {
            "id": CAMERA,
            "device_id": DEVICE,
            "inputs": [
                {
                    "id": f"input_{i}",
                    "registry_id": f"registry_{i}",
                    "label": label,
                    **({"device_id": "gate"} if label == "contact" else {}),
                }
                for i, label in enumerate(NAMES)
            ],
        }
    ],
}
BINDINGS = Bindings.model_validate(MAPPING)


def registry(names=NAMES):
    return [
        {
            "entity_id": entity,
            "id": f"registry_{i}",
            "device_id": "gate" if label == "contact" else DEVICE,
        }
        for i, (label, entity) in enumerate(names.items())
    ]


def state(entity, value, **attrs):
    return {
        "entity_id": entity,
        "state": value,
        "attributes": {"private": "omit", **attrs},
        "last_changed": bridge.utcnow().isoformat(),
    }


def states(names=NAMES):
    return [
        state(
            entity,
            {"camera": "idle", "event": "unknown"}.get(entity.split(".")[0], "off"),
        )
        for entity in names.values()
    ]


def change(entity, old="off", new="on", **attrs):
    return {
        "entity_id": entity,
        "old_state": state(entity, old),
        "new_state": state(entity, new, **attrs),
    }


@pytest.mark.parametrize(
    "bad",
    [
        {"registry_id": "registry_3"},
        {"id": "input_4"},
        {"label": "sub"},
        {"label": "human"},
        {"device_id": "different"},
        {"url": "untrusted"},
    ],
)
def test_ambiguous_or_unsafe_bindings_rejected(bad):
    draft = BINDINGS.model_dump()
    draft["cameras"][0]["inputs"][2].update(bad)
    with pytest.raises(ValueError):
        Bindings.model_validate(draft)


def test_missing_disabled_replacement_reused_name_and_wrong_domain():
    entries = registry()
    entries[0]["disabled_by"] = "user"
    entries[1]["id"] = "replacement"
    entries[2]["device_id"] = "different"
    entries[3]["entity_id"] = "sensor.no_binary_state"
    entries.append(entries[4] | {"id": "duplicate_name"})
    snapshot = states()
    snapshot[5]["state"] = "unknown"
    inventory = Inventory(BINDINGS, entries, snapshot)
    assert list(inventory.status[CAMERA].values()) == [
        "disabled",
        "missing",
        "mismatch",
        "mismatch",
        "mismatch",
        "unavailable",
        "available",
        "available",
    ]
    for entity in list(NAMES.values())[:5]:
        assert inventory.change(change(entity), bridge.utcnow()) is None
    assert (
        inventory.change(change("binary_sensor.some_person"), bridge.utcnow()) is None
    )


def test_concurrent_classes_and_contact_edges_no_states_or_entity_names_cross():
    inventory = Inventory(BINDINGS, registry(), states())
    assert set(inventory.status[CAMERA].values()) == {"available"}
    for index, label in enumerate(list(NAMES)[2:], 2):
        entity = NAMES[label]
        if label == "doorbell":
            item = change(
                entity, "unknown", bridge.utcnow().isoformat(), event_type="ring"
            )
        else:
            item = change(entity)
        camera, edge = inventory.change(item | {"event_id": OPAQUE}, bridge.utcnow())
        assert camera == CAMERA
        assert edge == {
            "source": f"input_{index}",
            "source_event_id": OPAQUE,
            "observed_at": item["new_state"][
                "state" if label == "doorbell" else "last_changed"
            ],
            "state": "ring" if label == "doorbell" else "on",
        }
    assert (
        inventory.change(change(NAMES["contact"], "on", "off"), bridge.utcnow())[1][
            "state"
        ]
        == "off"
    )
    assert (
        inventory.change(change(NAMES["person"], "on", "off"), bridge.utcnow()) is None
    )


def test_initial_levels_stale_future_disconnect_restoration_and_event_types():
    inventory = Inventory(BINDINGS, registry(), states())
    entity = NAMES["person"]
    for bad in ("", 10, "raw\nkey", "x" * 129):
        assert (
            inventory.change(change(entity) | {"event_id": bad}, bridge.utcnow())
            is None
        )
    for seconds in (-10, 5):
        data = change(entity)
        data["new_state"]["last_changed"] = (
            bridge.utcnow() + timedelta(seconds=seconds)
        ).isoformat()
        assert inventory.change(data, bridge.utcnow()) is None
    assert inventory.change(change(entity, "on"), bridge.utcnow()) is None
    assert (
        inventory.change(change(entity) | {"old_state": None}, bridge.utcnow()) is None
    )
    assert inventory.change(change(entity, new="unavailable"), bridge.utcnow()) == (
        CAMERA,
        None,
    )
    assert inventory.change(change(entity, "unavailable"), bridge.utcnow()) == (
        CAMERA,
        None,
    )
    assert inventory.change(change(entity, restored=True), bridge.utcnow()) == (
        CAMERA,
        None,
    )
    assert (
        inventory.change(change(entity) | {"new_state": None}, bridge.utcnow()) is None
    )
    assert (
        inventory.change(change(NAMES["main"], "idle", "streaming"), bridge.utcnow())
        is None
    )
    for value, event in (
        (bridge.utcnow().isoformat(), "tamper"),
        ((bridge.utcnow() - timedelta(hours=3)).isoformat(), "ring"),
    ):
        assert (
            inventory.change(
                change(NAMES["doorbell"], "unknown", value, event_type=event),
                bridge.utcnow(),
            )
            is None
        )
    entries = registry()
    entries[-1]["entity_id"] = "binary_sensor.visitor"
    inventory = Inventory(
        BINDINGS, entries, states() + [state("binary_sensor.visitor", "off")]
    )
    data = change("binary_sensor.visitor")
    _, edge = inventory.change(data, bridge.utcnow())
    assert (
        edge["state"] == "ring"
        and edge["source_event_id"] == data["new_state"]["last_changed"]
    )


async def test_invalid_config_does_not_start_or_log_contents(
    tmp_path, monkeypatch, caplog
):
    monkeypatch.setattr(bridge.config, "HA_WS_URL", "ws://example.invalid/")
    monkeypatch.setattr(bridge.config, "HAOS_TOKEN", "synthetic-ha")
    monkeypatch.setattr(
        bridge, "observe", lambda *_: pytest.fail("invalid config started")
    )
    (tmp_path / "ha").write_text(SHADOW)
    duplicate = json.dumps(MAPPING).replace(
        '"device_id": "demo_device"',
        '"device_id": "sensitive", "device_id": "demo_device"',
    )
    (tmp_path / "bindings.json").write_text(duplicate)
    async with bridge.camera_bridge(tmp_path):
        assert "disabled" in caplog.text
        assert "sensitive" not in caplog.text and SHADOW not in caplog.text


async def test_bridge_rename_loss_and_reconnect_without_replaying_state(
    tmp_path, monkeypatch
):
    names = NAMES.copy()
    socket_queue, reports = asyncio.Queue(), asyncio.Queue()
    commands = []
    snapshots = []

    async def websocket(request):
        ws = web.WebSocketResponse()
        await ws.prepare(request)
        await ws.send_json({"type": "auth_required"})
        assert await ws.receive_json() == {
            "type": "auth",
            "access_token": "synthetic-ha",
        }
        await ws.send_json({"type": "auth_ok"})
        socket_queue.put_nowait(ws)
        async for raw in ws:
            message = raw.json()
            commands.append(message["type"])
            result = None
            if message["type"] == "config/entity_registry/list":
                result = registry(names)
            if message["type"] == "get_states":
                result = states(names)
                result[2]["state"] = "on"  # active on boot and reconnect
                snapshots.append(names.copy())
            await ws.send_json(
                {
                    "id": message["id"],
                    "type": "result",
                    "success": True,
                    "result": result,
                }
            )
        return ws

    async def sink(request):
        assert request.headers["Authorization"] == "Bearer " + SHADOW
        report = await request.json()
        for secret in ("registry_", "binary_sensor", DEVICE, "synthetic-ha", "omit"):
            assert secret not in str(report)
        reports.put_nowait(report)
        return web.Response(status=202)

    async def wait_for(status, event=False):
        while True:
            body = await reports.get()
            if body["event"]:
                assert event
                return body["event"]
            if not event and body["inputs"][2]["status"] == status:
                return

    async def trigger(ws, entity):
        await ws.send_json(
            {
                "type": "event",
                "id": 2,
                "event": {
                    "event_type": "state_changed",
                    "data": change(entity) | {"event_id": OPAQUE},
                },
            }
        )

    app = web.Application()
    app.router.add_get("/api/websocket", websocket)
    app.router.add_post("/v1/ha/" + CAMERA, sink)
    runner = web.AppRunner(app)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        host = f"127.0.0.1:{runner.addresses[0][1]}"
        monkeypatch.setattr(bridge.config, "HA_WS_URL", f"ws://{host}/api/websocket")
        monkeypatch.setattr(bridge.config, "HAOS_TOKEN", "synthetic-ha")
        monkeypatch.setattr(bridge, "DESTINATION", f"http://{host}/v1/ha")
        async with bridge.camera_bridge(tmp_path / "absent"):
            assert socket_queue.empty()
        (tmp_path / "ha").write_text(SHADOW)
        (tmp_path / "bindings.json").write_text(json.dumps(MAPPING))
        async with asyncio.timeout(9), bridge.camera_bridge(tmp_path):
            ws = await socket_queue.get()
            await wait_for("available")
            names["person"] = "binary_sensor.new"
            await ws.send_json(
                {
                    "id": 1,
                    "type": "event",
                    "event": {"event_type": "entity_registry_updated"},
                }
            )
            while len(snapshots) < 2:
                await asyncio.sleep(0.01)
            await wait_for("available")
            await trigger(ws, NAMES["person"])
            await trigger(ws, names["person"])
            edge = await wait_for("available", True)
            assert edge["source_event_id"] == OPAQUE and edge["source"] == "input_2"
            await ws.close()
            await wait_for("disconnected")
            replacement = await socket_queue.get()
            await wait_for("available")
            await trigger(replacement, NAMES["animal"])
            assert (await wait_for("available", True))["source"] == "input_3"
        assert len(snapshots) == 3
        assert set(commands) == {
            "subscribe_events",
            "config/entity_registry/list",
            "get_states",
        }
    finally:
        await runner.cleanup()
