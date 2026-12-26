"""Private reminder occurrences. Receipt, completion and next delivery are independent."""
import asyncio
import os
import re
from typing import Literal
from uuid import UUID, uuid4, uuid5

import httpx
from pydantic import BaseModel, ConfigDict

from selene_agent.utils.conversation_db import conversation_db


class Outcome(BaseModel):
    model_config = ConfigDict(extra="forbid")
    action: Literal["done", "snooze"]
    delivery_id: UUID


def allowed(endpoint: str | None) -> bool:
    # Only permit a single topic on the owner's configured ntfy server.
    # ntfy's UnifiedPush endpoints end in "?up=1"; nothing else may follow the topic.
    base = os.getenv("REMINDER_NTFY_ORIGIN", "").rstrip("/")
    return bool(base.startswith(("https://", "http://")) and endpoint
                and re.fullmatch(re.escape(base) + r"/[A-Za-z0-9_-]+(\?up=1)?", endpoint))


async def _hint(endpoint: str | None):
    if allowed(endpoint):
        try:
            async with httpx.AsyncClient(timeout=5, follow_redirects=False) as client:
                await client.post(endpoint, json={"type": "reminder_hint"})
        except httpx.HTTPError:
            pass  # All changes commit before sending. Resume reconciles a lost hint.


async def pickup(recipient: UUID, endpoint: str | None, *, snapshot: bool = False):
    pool = conversation_db.pool
    await pool.execute("DELETE FROM device_reminders WHERE expires_at <= now()")
    await pool.execute(
        """UPDATE paired_devices SET reminder_endpoint=$2
           WHERE pairing_id=$1 AND revoked_at IS NULL AND reminders""",
        recipient, endpoint if allowed(endpoint) else None,
    )
    rows = await pool.fetch(
        """SELECT id AS task_id, delivery_id AS id, title, body, expires_at,
                  posted_at IS NOT NULL AS posted
           FROM device_reminders JOIN paired_devices USING (pairing_id)
           WHERE pairing_id=$1 AND revoked_at IS NULL AND reminders
             AND completed_at IS NULL AND snoozed_until IS NULL
             AND expires_at > clock_timestamp() ORDER BY expires_at""", recipient,
    )
    if snapshot:
        # Include receipts so the phone can distinguish a posted notification
        # from one withdrawn on another client. Never re-alert a posted task.
        return [dict(row) for row in rows]
    return [{key: row[key] for key in ("id", "title", "body", "expires_at")}
            for row in rows if not row["posted"]]


async def acknowledge(recipient: UUID, delivery_id: UUID):
    await conversation_db.pool.execute(
        """UPDATE device_reminders SET posted_at=clock_timestamp()
           WHERE pairing_id=$1 AND delivery_id=$2 AND posted_at IS NULL
             AND completed_at IS NULL AND snoozed_until IS NULL AND expires_at > now()""",
        recipient, delivery_id,
    )


async def enqueue(target: str, title: str, body: str, *, item: dict) -> bool:
    try:
        recipient = UUID(str(target))
    except ValueError:
        return False
    # Replaying a cron dispatch after a crash must find the same occurrence,
    # even if its notification has since been posted, snoozed or completed.
    task_id = uuid4()
    if item.get("id"):
        if item["config"].get("one_shot"):
            task_id = UUID(item["id"])
        elif item.get("next_fire_at") and item.get("_scheduled", True):
            task_id = uuid5(UUID(item["id"]), item["next_fire_at"].isoformat())
    pool = conversation_db.pool
    await pool.execute("DELETE FROM device_reminders WHERE expires_at <= now()")
    async with pool.acquire() as conn, conn.transaction():
        # The engine normally deletes the one-shot after recording its run.
        # Disarm it in the enqueue transaction so even a crash between commit
        # and that cleanup cannot recreate the task after inbox expiry.
        if item.get("id") and item["config"].get("one_shot"):
            claimed = await conn.fetchval(
                """UPDATE agenda_items SET enabled=false, next_fire_at=NULL
                   WHERE id=$1 AND kind='reminder' AND enabled RETURNING id""", task_id,
            )
            if not claimed:
                return await conn.fetchval(
                    "SELECT EXISTS(SELECT FROM device_reminders WHERE id=$1 AND pairing_id=$2)",
                    task_id, recipient,
                )
        row = await conn.fetchrow(
            """WITH target AS (
                   SELECT pairing_id, reminder_endpoint FROM paired_devices
                   WHERE pairing_id=$1 AND revoked_at IS NULL AND reminders FOR UPDATE
               ), queued AS (
                   INSERT INTO device_reminders(id,delivery_id,pairing_id,title,body)
                   SELECT $2,$3,pairing_id,$4,$5 FROM target
                   ON CONFLICT (id) DO NOTHING RETURNING id
               )
               SELECT reminder_endpoint, EXISTS(SELECT FROM queued) AS inserted FROM target""",
            recipient, task_id, uuid4(), title, body,
        )
    if not row:
        return False
    if row["inserted"]:
        await _hint(row["reminder_endpoint"])
    return True


# The dashboard gets timing and opaque references only, never a title or target.
_SUMMARY = """
    id AS task_id, delivery_id, created_at, snoozed_until, completed_at,
    CASE WHEN completed_at IS NOT NULL THEN 'done'
         WHEN snoozed_until IS NOT NULL THEN 'snoozed'
         WHEN posted_at IS NOT NULL THEN 'posted'
         ELSE 'queued' END AS state
"""


async def history(recipient: UUID):
    """The recipient can inspect unexpired tasks without registering for push."""
    rows = await conversation_db.pool.fetch(
        f"""SELECT {_SUMMARY}, title, body, expires_at
            FROM device_reminders JOIN paired_devices USING (pairing_id)
            WHERE pairing_id=$1 AND revoked_at IS NULL AND reminders AND expires_at > now()
            ORDER BY completed_at NULLS FIRST, created_at DESC""", recipient,
    )
    return [dict(row) for row in rows]


async def dashboard():
    rows = await conversation_db.pool.fetch(
        f"""SELECT {_SUMMARY} FROM device_reminders JOIN paired_devices USING (pairing_id)
            WHERE revoked_at IS NULL AND reminders AND expires_at > now()
            ORDER BY completed_at NULLS FIRST, created_at DESC"""
    )
    return [dict(row) for row in rows]


async def apply_outcome(task_id: UUID, change: Outcome, *, recipient: UUID | None):
    """Serialize dashboard and phone writes on the task, including scheduler races.

    Done wins for this occurrence, even if its delivery has already changed.
    Snooze consumes exactly one current delivery. A lost response or late retry
    returns the current state without moving the deadline.
    """
    async with conversation_db.pool.acquire() as conn, conn.transaction():
        row = await conn.fetchrow(
            f"""SELECT {_SUMMARY}, reminder_endpoint
                FROM device_reminders JOIN paired_devices USING (pairing_id)
                WHERE id=$1 AND ($2::uuid IS NULL OR pairing_id=$2)
                  AND revoked_at IS NULL AND reminders AND expires_at > clock_timestamp()
                FOR UPDATE""", task_id, recipient,
        )
        if not row:
            return None
        current = dict(row)
        endpoint = current.pop("reminder_endpoint")
        if current["completed_at"] is not None:
            return current
        if change.action == "done":
            # Keep an idempotency record, discard private content immediately.
            result = await conn.fetchrow(
                f"""UPDATE device_reminders SET completed_at=now(), snoozed_until=NULL,
                           title='', body='' WHERE id=$1 RETURNING {_SUMMARY}""", task_id,
            )
        elif current["snoozed_until"] is None and current["delivery_id"] == change.delivery_id:
            result = await conn.fetchrow(
                f"""UPDATE device_reminders SET snoozed_until=now() + interval '10 minutes',
                           expires_at=now() + interval '24 hours 10 minutes'
                    WHERE id=$1 RETURNING {_SUMMARY}""", task_id,
            )
        else:
            return current
    if recipient is None:
        await _hint(endpoint)
    return dict(result)


async def release_due():
    """Atomically replace each due delivery. No agenda clone or in-memory timer."""
    rows = await conversation_db.pool.fetch(
        """WITH due AS (
               SELECT id, reminder_endpoint
               FROM device_reminders JOIN paired_devices USING (pairing_id)
               WHERE snoozed_until <= now() AND completed_at IS NULL AND expires_at > now()
                 AND revoked_at IS NULL AND reminders
               ORDER BY snoozed_until LIMIT 100 FOR UPDATE SKIP LOCKED
           )
           UPDATE device_reminders r
           SET delivery_id=gen_random_uuid(), snoozed_until=NULL, posted_at=NULL,
               expires_at=now() + interval '24 hours'
           FROM due WHERE r.id=due.id RETURNING due.reminder_endpoint"""
    )
    await asyncio.gather(*(_hint(url) for url in {row["reminder_endpoint"] for row in rows}))
