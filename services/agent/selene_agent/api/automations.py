"""Owner-granted schedules and traces. Mutations consume a reviewed revision."""
from datetime import datetime, timezone
import json
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.api.autonomy import _private
from selene_agent.autonomy import db, schedule
from selene_agent.utils import config
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import Device


def reject(code=409):
    raise HTTPException(code, "Automation unavailable or changed", headers={"Cache-Control": "no-store"})


def require(device, scope):
    if f"automation_{scope}" not in device.automation_scopes:
        reject(403)


async def check_grant(conn, device, scope):
    # Serialize the commit with grant removal, including after a slow preflight.
    current = await conn.fetchrow(
        """SELECT automation_scopes, home_entities, reminders FROM paired_devices
           WHERE pairing_id=$1 AND revoked_at IS NULL FOR SHARE""", device.pairing_id,
    )
    if (not current or f"automation_{scope}" not in current["automation_scopes"]
            or current["home_entities"] != device.home_entities or current["reminders"] != device.reminders):
        reject(403)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Forecast(Strict):
    cron: str = Field(min_length=1, max_length=96)


class Change(Strict):
    action: Literal["create", "edit", "enable", "disable", "delete", "run", "pause", "resume"]
    id: UUID | None = None
    revision: str | None = None
    name: str | None = Field(None, min_length=1, max_length=120, pattern=r"^[^\x00-\x1f]+$")
    cron: str | None = Field(None, min_length=1, max_length=96)
    next_fire_at: datetime | None = None
    one_shot: bool = Field(False, strict=True)


def forecast(cron):
    try:
        if not cron or len(cron.split()) != 5:
            reject(400)
        return schedule.next_fire_at(cron, after=datetime.now(timezone.utc))
    except (ValueError, OverflowError, KeyError):
        reject(400)


def allowed(item, device):
    if "automation_manage" not in device.automation_scopes or item["kind"] == "warmup":
        return []
    cfg = item["config"]
    if _private(cfg) and not (device.reminders and cfg.get("pairing_id") == str(device.pairing_id)):
        return []
    # Changing an act plan or forcing it to run is distinct from managing
    # schedules. Never allow a schedule grant to bypass a decision.
    if item["kind"] == "act" or item["autonomy_level"] == "act":
        return ["disable"] if item["enabled"] else []
    actions = ["disable" if item["enabled"] else "enable", "delete"]
    if item["schedule_cron"] and not item["trigger_spec"] and not _private(cfg):
        actions.append("edit")
    if item["enabled"] and not cfg.get("one_shot") and not _private(cfg) and not item["trigger_spec"]:
        actions.append("run")
    return actions


def project(row, device):
    item = db._row_to_agenda(row)
    cfg = item["config"]
    private = _private(cfg)
    return {
        **{k: item[k] for k in ("id", "kind", "enabled", "schedule_cron", "autonomy_level",
                                 "next_fire_at", "last_fired_at")},
        "name": "Private reminder" if private else item["name"],
        "trigger": (item["trigger_spec"] or {}).get("source"),
        "config": {"confirmation_timeout_sec": cfg.get("confirmation_timeout_sec"),
                   "one_shot": bool(cfg.get("one_shot"))},
        "revision": row["version"], "actions": allowed(item, device),
    }


def trace(run, *, detail=False):
    result = {k: run.get(k) for k in (
        "id", "agenda_item_id", "kind", "status", "summary", "triggered_at",
        "completed_at", "scheduled_for", "trigger_source", "confirmation_response", "notified_via",
        "decision_deadline",
    )}
    if detail:
        result["error"] = run.get("error")
        result["action_audit"] = [
            {k: step.get(k) for k in ("tool", "args", "rationale", "outcome", "result", "error")}
            for step in run.get("action_audit") or []
        ]
    return result


async def overview(engine, device: Device):
    status = await engine.status()
    revision = engine.control_revision
    rows = await conversation_db.pool.fetch(
        "SELECT *, xmin::text AS version FROM agenda_items ORDER BY next_fire_at NULLS LAST, created_at"
    )
    return {
        "status": {k: status[k] for k in ("running", "paused", "mqtt_connected", "runs_last_hour",
                                          "deferred_runs_pending", "timezone", "rate_limit_per_hour")},
        "revision": revision,
        "admin": "automation_admin" in device.automation_scopes and not status["kill_switch_env"],
        "manage": "automation_manage" in device.automation_scopes,
        "reminders": device.reminders,
        "items": [project(row, device) for row in rows],
        "awaiting": [trace(run) for run in await db.list_awaiting_confirmation_runs()],
        "recent": [trace(run) for run in await db.list_runs(limit=20, exclude_kinds=["warmup"])],
        "events": await db.count_runs_by_trigger_source_last(24),
    }


async def _create(conn, device, change, due):
    # Retain only opaque IDs so retry after a completed one-shot cannot recreate it.
    if not device.reminders or not change.name or change.revision is not None:
        reject(400)
    if not await conn.fetchval(
        """INSERT INTO automation_creations VALUES ($1,$2)
           ON CONFLICT DO NOTHING RETURNING item_id""", change.id, device.pairing_id,
    ):
        reject()
    cfg = {"title": change.name, "channel": "paired", "pairing_id": str(device.pairing_id),
           "personalize": False, "one_shot": change.one_shot}
    row = await conn.fetchrow(
        """INSERT INTO agenda_items(id,kind,name,schedule_cron,next_fire_at,config)
           VALUES ($1,'reminder','Private reminder',$2,$3,$4::jsonb)
           ON CONFLICT DO NOTHING RETURNING *, xmin::text AS version""",
        change.id, change.cron, due, json.dumps(cfg),
    )
    if not row:
        reject()
    return row


async def change_schedule(engine, device, change: Change):
    action = change.action
    admin = action in ("pause", "resume")
    scope = "admin" if admin else "manage"
    require(device, scope)
    result = {"action": action, "id": change.id}
    pool = conversation_db.pool
    async with pool.acquire() as conn, conn.transaction():
        await check_grant(conn, device, scope)
        if admin:
            if (str(engine.control_revision) != change.revision or not config.AUTONOMY_ENABLED
                    or engine.is_paused() == (action == "pause")):
                reject()
            (engine.pause if action == "pause" else engine.resume)()
            return {**result, "paused": engine.is_paused()}
        if not change.id:
            reject(400)
        if action in ("create", "edit"):
            due = forecast(change.cron)
            if due != change.next_fire_at:
                reject()
        if action == "create":
            row = await _create(conn, device, change, due)
        else:
            row = await conn.fetchrow(
                "SELECT *, xmin::text AS version FROM agenda_items WHERE id=$1 FOR UPDATE", change.id,
            )
            if not row or row["version"] != change.revision or str(change.id) in engine._running_items:
                reject()
            item = db._row_to_agenda(row)
            if action not in allowed(item, device):
                reject(403)
            if action == "delete":
                await conn.execute(
                    "DELETE FROM autonomy_runs WHERE agenda_item_id=$1 AND status='scheduled'", change.id,
                )
                await conn.execute("DELETE FROM agenda_items WHERE id=$1", change.id)
                row = None
            elif action == "edit":
                if not change.name:
                    reject(400)
                row = await conn.fetchrow(
                    """UPDATE agenda_items SET name=$2, schedule_cron=$3, next_fire_at=$4
                       WHERE id=$1 RETURNING *, xmin::text AS version""",
                    change.id, change.name, change.cron, due,
                )
            elif action == "run":
                if engine.is_paused():
                    reject()
                # Consume this revision before dispatch, even if there is no reply.
                await conn.execute("UPDATE agenda_items SET enabled=enabled WHERE id=$1", change.id)
            else:
                due = schedule.next_fire_at(item["schedule_cron"]) if action == "enable" and item["schedule_cron"] else None
                row = await conn.fetchrow(
                    """UPDATE agenda_items SET enabled=$2, next_fire_at=$3 WHERE id=$1
                       RETURNING *, xmin::text AS version""", change.id, action == "enable", due,
                )
    if action == "run":
        outcome = await engine.run_reviewed(item)
        if outcome["status"] in ("paused", "already_running", "changed"):
            reject()
        return {**result, "status": outcome["status"]}
    engine.notify_agenda_changed()
    return {**result, "item": project(row, device) if row else None}
