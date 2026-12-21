"""HC-05. Use the real engine, concurrent PostgreSQL sessions, and synthetic recipients."""
import asyncio
from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import FastAPI

from selene_agent.api import autonomy, pairing
from selene_agent.autonomy import db
from selene_agent.autonomy.engine import AutonomyEngine
from selene_agent.autonomy.handlers.reminder import handle
from selene_agent.utils import config, reminders
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401


PHONE = "/api/companion/pairing/reminders"
WEB = "/api/autonomy/reminders"
ORIGIN = {"Origin": "https://agent"}


async def pair(scoped=True):
    token = (await device_registry.invite()).token
    registration = await device_registry.claim(token, "Test", reminders=scoped)
    return registration.device.pairing_id, {"Authorization": "Bearer " + registration.credential}


@pytest.fixture
async def clients(pool, monkeypatch):
    await db.ensure_schema()
    monkeypatch.setattr(config, "AUTONOMY_ENABLED", True)
    monkeypatch.setattr(config, "AUTONOMY_DEFAULT_QUIET_START", "")
    monkeypatch.setattr(config, "AUTONOMY_MAX_RUNS_PER_HOUR", 100)
    monkeypatch.setattr(reminders, "_hint", AsyncMock())
    app = FastAPI()
    app.include_router(pairing.router, prefix="/api")
    app.include_router(autonomy.router, prefix="/api")
    engine = AutonomyEngine(client=None, mcp_manager=None, model_name="", base_tools=[])
    app.state.autonomy_engine = engine
    target, auth = await pair()
    item = await db.create_item(kind="reminder", schedule_cron="0 9 * * *",
                                next_fire_at=datetime.now(timezone.utc) - timedelta(minutes=1),
                                cfg={"title": "Synthetic", "pairing_id": str(target), "one_shot": True})
    assert (await engine._fire_item(item, manual=False))["status"] == "ok"
    assert await db.list_all_items() == []
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://agent") as c:
        yield c, auth, item, engine


async def snapshot(c, auth):
    result = await c.post(PHONE + "?snapshot=true", headers=auth, json={"endpoint": None})
    assert result.status_code == 200
    return result.json()


async def apply(c, task, action, auth=None):
    root = PHONE if auth else WEB
    return await c.post(root + "/" + task["task_id"], headers=auth or ORIGIN,
                        json={"delivery_id": task["id"], "action": action})


async def test_receipt_and_concurrent_snooze_across_restart(pool, clients):
    c, auth, item, engine = clients
    task, = await snapshot(c, auth)
    assert not task["posted"]
    for _ in range(2):
        assert (await c.delete(PHONE + "/" + task["id"], headers=auth)).status_code == 204
    assert (await snapshot(c, auth)) == [{**task, "posted": True}]
    results = await asyncio.gather(*(apply(c, task, "snooze", who) for who in [auth, None] * 4))
    assert all(r.status_code == 200 and r.json()["state"] == "snoozed" for r in results)
    assert len({r.json()["snoozed_until"] for r in results}) == 1
    assert await snapshot(c, auth) == []
    assert await pool.fetchval("""SELECT count(*) FROM device_reminders
        WHERE snoozed_until BETWEEN now()+interval '9 minutes' AND now()+interval '10 minutes'""") == 1
    # Simulate a replay of the original handler after the engine died before deletion.
    await device_registry.ensure_schema()
    await handle(item, client=None, mcp_manager=None, model_name="", base_tools=[])
    assert await pool.fetchval("SELECT count(*) FROM device_reminders") == 1
    await pool.execute("UPDATE device_reminders SET snoozed_until=now()")
    engine.pause()
    await engine._tick()
    assert await snapshot(c, auth) == []
    restarted = AutonomyEngine(client=None, mcp_manager=None, model_name="", base_tools=[])
    reminders._hint.reset_mock()
    await asyncio.gather(*(restarted._tick() for _ in range(4)))
    reminders._hint.assert_awaited_once()
    new, = await snapshot(c, auth)
    assert new["id"] != task["id"] and new["task_id"] == task["task_id"]
    await c.delete(PHONE + "/" + task["id"], headers=auth)
    assert (await apply(c, task, "snooze", auth)).json()["state"] == "queued"
    assert await snapshot(c, auth) == [new]
    assert await pool.fetchval("SELECT count(*) FROM device_reminders WHERE snoozed_until IS NOT NULL") == 0
    # A fresh tap on this new delivery can snooze again. A late Done wins.
    assert (await apply(c, new, "snooze")).json()["state"] == "snoozed"
    assert (await apply(c, task, "done", auth)).json()["state"] == "done"
    assert await snapshot(c, auth) == []


async def test_completion_wins_over_sweep_and_delayed_retries(pool, clients):
    c, auth, item, engine = clients
    task, = await snapshot(c, auth)
    await apply(c, task, "snooze", auth)
    await pool.execute("UPDATE device_reminders SET snoozed_until=now()")
    _, *done = await asyncio.gather(engine._tick(), *(apply(c, task, "done", who)
                                                       for who in [None, auth] * 4))
    assert all(r.json()["state"] == "done" for r in done)
    assert len({r.json()["completed_at"] for r in done}) == 1
    assert (await apply(c, task, "snooze", auth)).json()["state"] == "done"
    await handle(item, client=None, mcp_manager=None, model_name="", base_tools=[])
    await engine._tick()
    assert await snapshot(c, auth) == []
    tasks = (await c.get(WEB)).json()["tasks"]
    assert len(tasks) == 1 and tasks[0]["state"] == "done"
    assert tasks[0]["snoozed_until"] is None
    assert await pool.fetchval("SELECT count(*) FROM device_reminders WHERE completed_at IS NULL") == 0
    assert await pool.fetchval("SELECT title || body FROM device_reminders") == ""


async def test_private_access_expiry_and_revocation(pool, clients):
    c, auth, item, _ = clients
    task, = await snapshot(c, auth)
    web = await c.get(WEB)
    assert "Synthetic" not in web.text and item["config"]["pairing_id"] not in web.text
    _, tablet = await pair()
    _, legacy = await pair(False)
    assert (await apply(c, task, "done", tablet)).status_code == 404
    assert (await apply(c, task, "done", legacy)).status_code == 403
    body = {"delivery_id": task["id"], "action": "done"}
    for headers in ({}, {"Origin": "https://untrusted.invalid"}, {**ORIGIN, **tablet}):
        assert (await c.post(WEB + "/" + task["task_id"], headers=headers, json=body)).status_code == 403
    assert (await apply(c, task, "other", auth)).status_code == 422
    assert (await apply(c, task, "snooze")).status_code == 200
    await device_registry.revoke(UUID(item["config"]["pairing_id"]))
    await pool.execute("UPDATE device_reminders SET snoozed_until=now()")
    reminders._hint.reset_mock()
    await reminders.release_due()
    reminders._hint.assert_not_awaited()
    assert (await apply(c, task, "done", auth)).status_code == 401
    assert (await apply(c, task, "done")).status_code == 404
    assert (await c.get(WEB)).json()["tasks"] == []


async def test_recurring_delivery_identity_and_expiry(pool, clients):
    c, auth, item, _ = clients
    initial, = await snapshot(c, auth)
    await apply(c, initial, "done")
    item["id"] = str(uuid4())
    item["config"]["one_shot"] = False

    async def fire():
        return await handle(item, client=None, mcp_manager=None, model_name="", base_tools=[])

    await asyncio.gather(*(fire() for _ in range(4)))
    first, = await snapshot(c, auth)
    await apply(c, first, "done", auth)
    item["next_fire_at"] += timedelta(days=1)
    await fire()
    second, = await snapshot(c, auth)
    assert second["task_id"] != first["task_id"]
    await pool.execute("UPDATE device_reminders SET expires_at=now()")
    assert (await apply(c, second, "snooze", auth)).status_code == 404
    assert await snapshot(c, auth) == []


async def test_crash_before_engine_cleanup_and_expired_replay(pool, clients):
    c, auth, item, _ = clients
    due = await db.create_item(kind="reminder", schedule_cron="0 9 * * *",
                               next_fire_at=datetime.now(timezone.utc), cfg=item["config"])
    # Exit the dispatch path immediately after the handler, before the run
    # record and deletion. The original cron must no longer be eligible.
    await handle(due, client=None, mcp_manager=None, model_name="", base_tools=[])
    assert not (await db.get_item(due["id"]))["enabled"]
    assert await db.list_due_items(datetime.now(timezone.utc)) == []
    task, = [r for r in await snapshot(c, auth) if r["task_id"] == due["id"]]
    await asyncio.gather(apply(c, task, "snooze"), apply(c, task, "done", auth))
    assert await pool.fetchval(
        "SELECT completed_at IS NOT NULL AND snoozed_until IS NULL FROM device_reminders WHERE id=$1",
        UUID(due["id"]),
    )
    await pool.execute("UPDATE device_reminders SET expires_at=now()")
    assert await snapshot(c, auth) == []
    await handle(due, client=None, mcp_manager=None, model_name="", base_tools=[])
    assert await snapshot(c, auth) == []
