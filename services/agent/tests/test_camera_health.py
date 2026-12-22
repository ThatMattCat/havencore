"""Synthetic supervisor on loopback, isolated grants, no devices or captures."""

from datetime import UTC, datetime, timedelta

from selene_agent.utils.device_registry import device_registry as registry

from tests.test_camera_visits import DASH, PHONE, WEB, get, source  # noqa: F401
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import client  # noqa: F401
from tests.test_rooms import pair


def snapshot():
    at = datetime.now(UTC)
    return {
        "schema_version": 1,
        "observed_at": at.isoformat(),
        "expires_at": (at + timedelta(seconds=5)).isoformat(),
        "status": "degraded",
        "storage": "low_space",
        "broker": "offline",
        "pool_counts": {"secret": 429},
        "backend": "cpu",
        "reason": "worker_lost",
        "cameras": {
            "entry": {
                "producer": "legacy",
                "last_sample": at.isoformat(),
                "status": "running",
                "stream": {
                    "samples": 17,
                    "repeated": 0,
                    "gaps": 2,
                    "preferred": "coral_usb",
                    "rate_limited": 1,
                    "secret": 1,
                },
                "recognition": {
                    "identified": 2,
                    "unknown": 1,
                    "no_face": 1,
                    "rejections": {"blur": 1},
                    "person": "secret",
                },
                "ha": {"inputs": [{"id": "secret", "status": "disconnected"}], "dropped": 3},
                "audio": {"status": "running", "flag": "wind", "label": "secret"},
            },
            "drive": {"status": "secret", "stream": {"scans": -1}},
        },
    }


async def test_health_permissions_and_recheck(client, pool, source):  # noqa: F811
    uid, phone = await pair(client)
    _, kiosk = await display(client)
    path = PHONE + "/health"
    for headers in (phone, kiosk):
        await get(client, path, headers, 403)
    await registry.set_visits(uid, ["entry"], [], [])
    await get(client, path, phone, 403, camera="drive")
    await get(client, path, phone | DASH, 403)
    await get(client, WEB + "/health", phone | DASH, 403)
    await get(client, WEB + "/health", DASH | {"Sec-Fetch-Site": "cross-site"}, 403)
    assert not source.calls
    source.health = snapshot()
    result = (await get(client, path, phone)).json()
    assert result["status"] == "running" and result["reason"] == "worker_lost"
    assert result["stream"]["repeated"] == 0 and "mean_scan_ms" not in result["stream"]
    assert result["sensor_offline"] == 1 and result["sensor_dropped"] == 3
    assert not {"storage", "broker", "recognition", "audio", "pool_counts"}.intersection(result)
    assert "drive" not in str(result)
    await registry.set_people(uid, "read")
    result = (await get(client, path, phone)).json()
    assert result["recognition"]["rejections"] == {"blur": 1} and "audio" not in result
    await registry.set_visits(uid, ["entry"], [], ["entry"])
    assert (await get(client, path, phone)).json()["audio"]["flag"] == "wind"
    web = (await get(client, WEB + "/health", DASH)).json()
    assert web["storage"] == "low_space" and web["broker"] == "offline"

    async def revoke(_):
        await registry.set_people(uid, "off")

    source.hook = revoke
    await get(client, path, phone, 403)


async def test_health_stale_missing_paused_and_recovery(client, pool, source):  # noqa: F811
    uid, phone = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    path = PHONE + "/health"

    async def read(status):
        report = (await get(client, path, phone)).json()
        assert report["status"] == status
        return report

    for change, status in (
        ({"expires_at": datetime.now(UTC).isoformat()}, "stale"),
        ({"observed_at": "2099-01-01T00:00:00Z"}, "stale"),
        ({"expires_at": "2099-01-01T00:00:00Z"}, "stale"),
        ({"expires_at": None}, "missing"),
        ({"cameras": {}}, "missing"),
        ({"cameras": {"entry": []}}, "missing"),
        ({"paused": ["entry"], "cameras": {}}, "paused"),
        ({"status": "stopped"}, "stopped"),
    ):
        source.health = snapshot() | change
        report = await read(status)
        assert not {"stream", "backend", "recognition"}.intersection(report)
    source.health = snapshot()
    row = source.health["cameras"]["entry"]
    row["last_sample"] = "2020-01-01T00:00:00Z"
    await read("idle")
    row["producer"] = "fixture"
    await read("stalled")
    row["last_sample"] = None
    await read("missing")
    row["status"] = "sensor_only"
    assert "backend" not in await read("sensor_only")
    row["status"] = "waiting"
    row["stream"]["samples"] = -1
    await read("missing")
    del row["stream"]
    assert "stream" not in await read("waiting")
    source.health = snapshot()
    source.health["cameras"]["drive"] = "secret"
    await read("running")
