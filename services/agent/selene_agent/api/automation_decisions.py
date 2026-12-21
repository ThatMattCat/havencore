"""Short-lived paired reviews. No dashboard confirmation token crosses this API."""
import json
import re
from uuid import UUID, uuid4

from fastapi import HTTPException
from pydantic import Field

from selene_agent.api import rooms
from selene_agent.api.automations import Strict, check_grant, reject, require, trace
from selene_agent.autonomy import db
from selene_agent.utils.conversation_db import conversation_db


class Decision(Strict):
    proof: UUID
    approved: bool = Field(strict=True)


async def _snapshot(conn, run_id, lock=False):
    # Lock in agenda -> run order, matching schedule deletion. Never hold
    # either lock over an HA request.
    item = await conn.fetchrow(
        """SELECT *, xmin::text AS version FROM agenda_items WHERE id=(
            SELECT agenda_item_id FROM autonomy_runs WHERE id=$1)""" + (" FOR SHARE" if lock else ""),
        run_id,
    )
    row = await conn.fetchrow(
        """SELECT *, xmin::text AS version, clock_timestamp() AS server_time
           FROM autonomy_runs WHERE id=$1""" + (" FOR UPDATE" if lock else ""), run_id,
    )
    if not row:
        reject(404)
    revision = row["version"] + "/" + (item["version"] if item else "-")
    return row, db._row_to_agenda(item) if item else None, revision


def _targets(row, item, device):
    if (not item or not item["enabled"] or item["kind"] != "act" or item["autonomy_level"] != "act"
            or row["kind"] != "act" or row["plan_revision"] != db.plan_revision(item)):
        return None
    cfg = item["config"]
    if (cfg.get("require_confirmation", True) is not True
            or not isinstance(cfg.get("action_allow_list"), list)
            or "ha_control_light" not in cfg["action_allow_list"]):
        return None
    targets = []
    for step in db._maybe_json(row["action_audit"]) or []:
        if step["outcome"] != "pending":
            continue
        args = step.get("args") or {}
        entity = args.get("entity_id")
        if (step["tool"] != "ha_control_light" or not isinstance(entity, str)
                or not re.fullmatch(r"light\.[a-z0-9_]+", entity) or entity in targets
                or entity not in (device.home_entities or [])
                or not args.keys() <= {"entity_id", "state", "brightness_pct"}):
            return None
        try:
            rooms.Command(**args, expected_updated="review")
        except ValueError:
            return None
        targets.append(entity)
    return targets if 1 <= len(targets) <= 10 else None


async def _evidence(targets, item):
    guards = item["config"].get("confirmation_states", {})
    if (not isinstance(guards, dict) or len(guards) > 10 or
            any(not re.fullmatch(r"binary_sensor\.[a-z0-9_]+", key)
                or state not in ("on", "off") for key, state in guards.items())):
        reject()
    result = {}
    async with rooms._client() as client:
        for key in [*targets, *guards]:
            raw = await rooms._rest(client, f"states/{key}")
            state = raw.get("state")
            updated = raw.get("last_updated")
            if (raw.get("entity_id") != key or state not in ("on", "off")
                    or (raw.get("attributes") or {}).get("assumed_state")
                    or rooms._timestamp(updated) is None or guards.get(key, state) != state):
                reject()
            result[key] = {"state": state, "updated": updated}
    return result


async def review(engine, device, run_id):
    pool = conversation_db.pool
    async with pool.acquire() as conn:
        row, item, revision = await _snapshot(conn, run_id)
    result = {"run": trace(db._row_to_run(row), detail=True),
              "deadline": row["decision_deadline"], "server_time": row["server_time"]}
    if row["status"] != "awaiting_confirmation":
        return result
    if "automation_decide" not in device.automation_scopes:
        return {**result, "blocked": "grant"}
    if not row["decision_deadline"] or row["decision_deadline"] <= row["server_time"]:
        return {**result, "blocked": "expired" if row["decision_deadline"] else "legacy"}
    evidence = None
    targets = _targets(row, item, device)
    if engine.act_gate_reason():
        result["blocked"] = "paused"
    elif not targets:
        result["blocked"] = "unsupported"
    else:
        try:
            evidence = await _evidence(targets, item)
        except HTTPException:
            result["blocked"] = "conditions"
    proof = uuid4()
    async with pool.acquire() as conn, conn.transaction():
        await check_grant(conn, device, "decide")
        await conn.execute("DELETE FROM automation_reviews WHERE expires_at<=now()")
        ticket = await conn.fetchrow(
            """INSERT INTO automation_reviews(proof,pairing_id,run_id,revision,evidence,expires_at)
               VALUES ($1,$2,$3,$4,$5,LEAST($6::timestamptz,clock_timestamp()+interval '90 seconds'))
               RETURNING expires_at, clock_timestamp() AS server_time""",
            proof, device.pairing_id, run_id, revision, json.dumps(evidence) if evidence else None,
            row["decision_deadline"],
        )
    return {**result, **ticket, "proof": proof, "evidence": evidence or {}}


async def decide(engine, device, run_id, body):
    require(device, "decide")
    pool = conversation_db.pool
    # Spend the ticket even on a failed preflight. A retry starts with a new review.
    ticket = await pool.fetchrow(
        """DELETE FROM automation_reviews WHERE proof=$1 AND pairing_id=$2 AND run_id=$3
           AND expires_at>clock_timestamp() RETURNING *""", body.proof, device.pairing_id, run_id,
    )
    if not ticket:
        reject()
    evidence = db._maybe_json(ticket["evidence"])
    async with pool.acquire() as conn, conn.transaction():
        await check_grant(conn, device, "decide")
        row, item, revision = await _snapshot(conn, run_id, lock=True)
        if (revision != ticket["revision"] or ticket["expires_at"] <= row["server_time"]
                or row["status"] != "awaiting_confirmation"):
            reject()
        if body.approved and (not evidence or not _targets(row, item, device) or engine.act_gate_reason()):
            reject()
        if not await db.claim_confirmation(str(run_id), conn=conn):
            reject()
    run = db._row_to_run(row)

    async def execute(run, item, _manager):
        # Reuse the exact-target HA controller and its postcondition reads.
        # A partial failure stops later commands and remains visible in history.
        audit = run["action_audit"]
        failed = False

        async def preflight(targets=()):
            # Check the whole plan before the first command, including a
            # changed later target. Recheck guards again before each send.
            states = await _evidence(targets, item)
            if any(evidence[k] != v for k, v in states.items()):
                reject()
            async with pool.acquire() as conn:
                await check_grant(conn, device, "decide")
                current = await conn.fetchrow("SELECT * FROM agenda_items WHERE id=$1", row["agenda_item_id"])
                now = await conn.fetchval("SELECT clock_timestamp()")
            if (not current or db.plan_revision(db._row_to_agenda(current)) != row["plan_revision"]
                    or engine.act_gate_reason() or now >= row["decision_deadline"]):
                reject()

        remaining = _targets(row, item, device)
        for entry in audit:
            if entry["outcome"] != "pending":
                continue
            if failed:
                entry["outcome"] = "skipped"
                continue
            try:
                args = entry["args"]
                expected = evidence[args["entity_id"]]["updated"]
                command = rooms.Command(**args, expected_updated=expected)
                await preflight(remaining)
                remaining = []
                check = await rooms.change(device, command, before_send=preflight)
                actual = check["entity"]
                entry["result"] = json.dumps({k: actual[k] for k in ("entity_id", "state", "brightness_pct", "updated")})
                if check["outcome"] == "confirmed":
                    entry["outcome"] = "executed"
                    continue
            except Exception:
                pass  # Never persist transport details, credentials or raw HA errors.
            failed = True
            entry.update(outcome="error", error="Conditions changed or device state could not be verified")
        return {"status": "error" if failed else "ok", "action_audit": audit,
                "summary": "Plan stopped. Check each step." if failed else "Light states verified"}

    await engine.finish_confirmation(run, item, body.approved, execute=execute)
    return {"run": trace(await db.get_run(str(run_id), include_messages=False), detail=True)}
