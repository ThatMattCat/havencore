"""Real atomic claims and mock HA. No production schedules, pushes or tools."""
import asyncio
from argparse import Namespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from selene_agent.api import pairing, autonomy
from selene_agent.autonomy import db, engine
from selene_agent.devices import run
from selene_agent.utils import config
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_rooms import ha, grant, pair, LAMP, FIRST, NEXT, ME  # noqa: F401

PATH = "/api/companion/pairing/automations"
TASKS = "/api/companion/pairing/reminders"
CHANGE = PATH + "/change"
GUARD = "binary_sensor.motion"


async def access(uid, mode="read", decide=False, admin=False):
    return await run(Namespace(command="automations", pairing_id=uid, access=mode, decide=decide, admin=admin))


@pytest.fixture
async def phone(pool, monkeypatch):
    await db.ensure_schema()
    for key in ("AUTONOMY_ENABLED", "AUTONOMY_ACT_ENABLED"):
        monkeypatch.setattr(config, key, True)
    monkeypatch.setattr(config, "AUTONOMY_DEFAULT_QUIET_START", "")
    monkeypatch.setattr(config, "AUTONOMY_MAX_RUNS_PER_HOUR", 200)
    app = FastAPI()
    app.include_router(pairing.router, prefix="/api")
    app.include_router(autonomy.router, prefix="/api")
    app.state.autonomy_engine = engine.AutonomyEngine(client=None, mcp_manager=None, base_tools=[], model_name="")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://agent") as c:
        uid, auth = await pair(c)
        c.headers.update(auth)
        yield Namespace(uid=uid, c=c, engine=app.state.autonomy_engine)


async def agenda(phone):
    resp = await phone.c.get(PATH)
    assert resp.status_code == 200, resp.text
    assert resp.headers["cache-control"] == "no-store"
    return resp.json()


async def test_grants_and_transport(phone):
    c = phone.c
    assert (await c.get(PATH)).status_code == 403
    assert (await c.get("http://agent" + PATH)).status_code == 403
    assert (await c.post("/api/autonomy/pause")).status_code == 403
    await access(phone.uid)
    assert not (await agenda(phone))["manage"]
    assert (await c.post(CHANGE, json={"action": "pause"})).status_code == 403
    assert (await c.post(CHANGE, json={"action": "edit"})).status_code == 403
    assert await access(phone.uid, "manage", admin=True) == 0
    snapshot = await agenda(phone)
    assert snapshot["admin"] and snapshot["manage"]
    assert "automation_decide" not in (await c.get(ME)).json()["scopes"]
    body = {"action": "pause", "revision": snapshot["revision"]}
    assert (await c.post(CHANGE, json=body)).json()["paused"]
    assert (await c.post(CHANGE, json=body)).status_code == 409
    body.update(action="resume", revision=(await agenda(phone))["revision"])
    assert not (await c.post(CHANGE, json=body)).json()["paused"]
    await device_registry.revoke(phone.uid)
    assert (await c.get(PATH)).status_code == 401


async def test_private_schedule_replay_and_recipient_history(phone, pool):
    c = phone.c
    await access(phone.uid, "manage")
    assert (await c.post(PATH + "/forecast", json={"cron": "invalid"})).status_code == 400
    cron = "30 8 * * *"
    due = (await c.post(PATH + "/forecast", json={"cron": cron})).json()
    body = dict(action="create", id=str(uuid4()), name="Synthetic reminder", cron=cron, one_shot=True, **due)
    assert (await c.post(CHANGE, json={**body, "next_fire_at": "2025-01-01T00:00:00Z"})).status_code == 409
    results = await asyncio.gather(*(c.post(CHANGE, json=body) for _ in range(3)))
    assert sorted(r.status_code for r in results) == [200, 409, 409]
    row, = (await agenda(phone))["items"]
    assert row["name"] == "Private reminder" and "Synthetic" not in str(row)
    assert row["config"]["one_shot"] and "edit" not in row["actions"]
    _, other = await pair(c)
    assert (await phone.engine.trigger(row["id"]))["status"] == "ok"
    assert not (await agenda(phone))["items"]
    assert (await c.post(CHANGE, json=body)).status_code == 409
    assert (await c.get(TASKS, headers=other)).json()["tasks"] == []
    task, = (await c.get(TASKS)).json()["tasks"]
    assert task["title"] == "Synthetic reminder"
    url = TASKS + "/" + task["task_id"]
    snooze = {"action": "snooze", "delivery_id": task["delivery_id"]}
    assert (await c.post(url, json=snooze)).json()["state"] == "snoozed"
    await c.post(url, json={**snooze, "action": "done"})
    done, = (await c.get(TASKS)).json()["tasks"]
    assert done["state"] == "done" and not done["title"] and not done["snoozed_until"]


async def test_schedule_competition_and_trigger(phone, monkeypatch):
    c = phone.c
    await access(phone.uid, "manage")
    cfg = {"other": "preserved", "prompt": "hidden"}
    item = await db.create_item(kind="routine", cfg=cfg, schedule_cron="0 7 * * *")
    async def command(action, **kwargs):
        row, = (await agenda(phone))["items"]
        assert "hidden" not in str(row)
        return dict(action=action, id=row["id"], revision=row["revision"], **kwargs)
    cron = "0 16 * * 1"
    due = (await c.post(PATH + "/forecast", json={"cron": cron})).json()
    edit = await command("edit", name="Evening", cron=cron, **due)
    assert (await c.post(CHANGE, json=edit)).json()["item"]["next_fire_at"] == due["next_fire_at"]
    assert (await db.get_item(item["id"]))["config"] == cfg
    toggle = await command("disable")
    await db.update_item(item["id"], {"name": "Dashboard edit"})
    assert (await c.post(CHANGE, json=toggle)).status_code == 409
    disable = await command("disable")
    assert not (await c.post(CHANGE, json=disable)).json()["item"]["enabled"]
    assert (await c.post(CHANGE, json=await command("enable"))).json()["item"]["enabled"]
    handler = AsyncMock(return_value={"status": "ok"})
    monkeypatch.setitem(engine._HANDLERS, "routine", handler)
    trigger = await command("run")
    res = await asyncio.gather(*(c.post(CHANGE, json=trigger) for _ in range(3)))
    assert sorted(r.status_code for r in res) == [200, 409, 409]
    handler.assert_awaited_once()
    assert (await c.post(CHANGE, json=await command("delete"))).status_code == 200
    assert not (await agenda(phone))["items"]
    result = await c.get(PATH + "/runs?kind=routine&source=manual&status=ok")
    assert len(result.json()["runs"]) == 1
    assert not (await c.get(PATH + "/runs?kind=warmup")).json()["runs"]


@pytest.fixture
async def plan(phone, ha, monkeypatch):
    await access(phone.uid, decide=True)
    await grant(phone.uid, LAMP)
    ha.states[GUARD] = dict(entity_id=GUARD, state="off", last_updated=FIRST)
    ha.update = lambda state: state.update(state="on", last_updated=NEXT)
    cfg = dict(action_allow_list=["ha_control_light"], confirmation_states={GUARD: "off"},
               confirmation_timeout_sec=300, prompt="do not return")
    item = await db.create_item(kind="act", autonomy_level="act", cfg=cfg, schedule_cron="0 7 * * *")
    audit = [dict(tool="ha_control_light", outcome="pending", args={"state": "on", "entity_id": LAMP})]
    monkeypatch.setitem(engine._HANDLERS, "act", AsyncMock(return_value=dict(
        status="awaiting_confirmation", action_audit=audit, confirmation_token="secret",
        messages=[{"hidden": True}],
    )))
    monkeypatch.setattr(phone.engine, "_notify_confirmation", AsyncMock(return_value=None))
    rid = (await phone.engine.trigger(item["id"]))["run_id"]
    url = PATH + "/runs/" + rid
    return Namespace(**vars(phone), ha=ha, item=item, rid=rid, url=url)


async def review(p):
    resp = await p.c.post(p.url + "/review")
    assert resp.status_code == 200
    assert all(x not in resp.text for x in ("secret", "hidden", "do not return"))
    return resp.json()


async def decide(p, body, approved=True, **kwargs):
    return await p.c.post(p.url + "/decide", json=dict(proof=body["proof"], approved=approved), **kwargs)


async def test_decision_concurrency_and_readback(plan):
    p = plan
    snapshot = await agenda(p)
    assert "proof" not in str(snapshot)
    assert snapshot["awaiting"][0]["decision_deadline"]
    a, b = await review(p), await review(p)
    assert a["evidence"][GUARD]["state"] == "off"
    res = await asyncio.gather(decide(p, a), decide(p, b), decide(p, a))
    assert sorted(r.status_code for r in res) == [200, 409, 409]
    assert p.ha.calls == [("/api/services/light/turn_on", {"entity_id": LAMP})]
    settled = await review(p)
    assert "proof" not in settled
    step, = settled["run"]["action_audit"]
    assert step["outcome"] == "executed" and NEXT in step["result"]


async def test_competing_dashboard_and_denial(plan):
    p = plan
    old = await review(p)
    result = await p.engine.resume_confirmed_run(p.rid, approved=False, token="secret")
    assert result["status"] == "confirmation_denied"
    assert (await decide(p, old)).status_code == 409
    assert not p.ha.calls


@pytest.mark.parametrize("change", ["disabled", "deadline", "ticket", "paused", "denied", "altered", "revoked"])
async def test_stale_and_denied(plan, pool, change):
    p = plan
    old = await review(p)
    if change == "disabled":
        await db.update_item(p.item["id"], {"enabled": False})
    if change == "deadline":
        await pool.execute("UPDATE autonomy_runs SET decision_deadline=now()")
        assert not await db.claim_confirmation(p.rid)
    if change == "ticket":
        await pool.execute("UPDATE automation_reviews SET expires_at=now()")
    if change == "paused":
        p.engine.pause()
    if change == "altered":
        await db.record_action_audit(p.rid, [])
    if change == "revoked":
        await device_registry.revoke(p.uid)
    if change == "denied":
        await access(p.uid, "manage")
        assert "proof" not in await review(p)
    result = await decide(p, old)
    assert result.status_code == {"denied": 403, "revoked": 401}.get(change, 409)
    assert not p.ha.calls


async def test_changed_sensor_stops_execution(plan):
    p = plan
    old = await review(p)
    p.ha.states[GUARD].update(state="on", last_updated=NEXT)
    result = (await decide(p, old)).json()["run"]
    assert result["status"] == "error" and not p.ha.calls


async def test_report_unverified_result(plan):
    p = plan
    p.ha.update = None
    result = (await decide(p, await review(p))).json()["run"]
    assert len(p.ha.calls) == 1
    assert result["status"] == "error" and result["action_audit"][0]["outcome"] == "error"
    assert result["confirmation_response"] == "approved"
    assert (await db.list_runs(limit=1))[0]["action_audit"][0]["outcome"] == "error"


async def test_decline_only_and_proof_binding(plan):
    p = plan
    await grant(p.uid)
    body = await review(p)
    assert body["blocked"] == "unsupported"
    uid, other = await pair(p.c)
    await access(uid, decide=True)
    assert (await decide(p, body, False, headers=other)).status_code == 409
    assert (await decide(p, body)).status_code == 409
    res = await decide(p, await review(p), False)
    assert res.json()["run"]["status"] == "confirmation_denied" and not p.ha.calls


async def test_changed_plan_before_review_cannot_acquire_approval(plan):
    p = plan
    await db.update_item(p.item["id"], {"config": {"action_allow_list": ["ha_control_light"]}})
    body = await review(p)
    assert body["blocked"] == "unsupported"
    assert (await decide(p, body)).status_code == 409
    result = await p.engine.resume_confirmed_run(p.rid, approved=True, token="secret")
    assert result["status"] == "act_disabled" and not p.ha.calls


async def test_guarded_plan_does_not_bypass_checks_via_legacy_route(plan):
    p = plan
    result = await p.engine.resume_confirmed_run(p.rid, approved=True, token="secret")
    assert result["status"] == "act_disabled"
    assert not p.ha.calls


async def test_changed_second_target_blocks_first(plan):
    p = plan
    second = "light.basic"
    await grant(p.uid, LAMP, second)
    audit = (await db.get_run(p.rid))["action_audit"]
    audit.append(dict(tool="ha_control_light", outcome="pending", args=dict(entity_id=second, state="on")))
    await db.record_action_audit(p.rid, audit)
    body = await review(p)
    p.ha.states[second]["last_updated"] = NEXT
    result = (await decide(p, body)).json()["run"]
    assert [a["outcome"] for a in result["action_audit"]] == ["error", "skipped"]
    assert not p.ha.calls


async def test_revoked_during_ha_read_never_actuates(plan):
    p = plan
    body = await review(p)

    async def revoke():
        await device_registry.revoke(p.uid)

    p.ha.preflight = revoke
    assert (await decide(p, body)).json()["run"]["status"] == "error"
    assert not p.ha.calls
