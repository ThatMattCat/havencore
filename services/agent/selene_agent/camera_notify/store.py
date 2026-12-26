"""Decisions, the phones' inbox and what the follower has already handled.

Three tables in the agent's database, all additive:

- `camera_notify_events`: one row per event the follower has looked at,
  with its visit and the level it was last decided on. This is what makes
  a restart of the agent or the worker send nothing twice.
- `camera_notify_decisions`: one row per event, channel and decision: sent
  or not, why, to whom and with which words. Shadow, live, replay and test
  rows are kept apart by `mode`.
- `camera_notifications`: one row per phone and notification. A phone reads
  its own rows over the paired routes. The row holds no sentence and no
  picture: those are read from the camera worker when the phone asks, after
  its grant is checked again.
"""
import json
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid4

from selene_agent.camera_notify.decide import RATE_LIMIT, Decision
from selene_agent.camera_notify.settings import RANK
from selene_agent.utils.conversation_db import conversation_db

SCHEMA = """
CREATE TABLE IF NOT EXISTS camera_notify_events (
    event_id TEXT PRIMARY KEY,
    visit_id TEXT NOT NULL,
    camera TEXT NOT NULL,
    level TEXT,
    decided BOOLEAN NOT NULL DEFAULT false,
    ended_at TIMESTAMPTZ,
    seen_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE INDEX IF NOT EXISTS camera_notify_waiting ON camera_notify_events(ended_at) WHERE NOT decided;
CREATE TABLE IF NOT EXISTS camera_notify_decisions (
    id UUID PRIMARY KEY,
    eval_id UUID NOT NULL,
    event_id TEXT,
    visit_id TEXT,
    camera TEXT,
    channel TEXT NOT NULL CHECK (channel IN ('phone','speaker')),
    mode TEXT NOT NULL CHECK (mode IN ('shadow','live','replay','test')),
    level TEXT,
    send BOOLEAN NOT NULL,
    reason TEXT NOT NULL,
    previous_level TEXT,
    more INTEGER NOT NULL DEFAULT 0,
    devices JSONB NOT NULL DEFAULT '[]',
    note TEXT,
    text TEXT,
    at TIMESTAMPTZ NOT NULL,
    decided_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    attempts INTEGER NOT NULL DEFAULT 0,
    delivery JSONB,
    gone BOOLEAN NOT NULL DEFAULT false
);
CREATE INDEX IF NOT EXISTS camera_notify_by_event ON camera_notify_decisions(event_id);
CREATE INDEX IF NOT EXISTS camera_notify_by_visit ON camera_notify_decisions(visit_id, channel) WHERE send;
CREATE INDEX IF NOT EXISTS camera_notify_by_time ON camera_notify_decisions(mode, at DESC);
CREATE TABLE IF NOT EXISTS camera_notifications (
    id UUID PRIMARY KEY,
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    decision_id UUID,
    event_id TEXT,
    visit_id TEXT,
    camera TEXT,
    level TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('first','escalation','test')),
    previous_level TEXT,
    more INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    expires_at TIMESTAMPTZ NOT NULL,
    seen_at TIMESTAMPTZ,
    hinted_at TIMESTAMPTZ,
    hint_attempts INTEGER NOT NULL DEFAULT 0,
    hint_error TEXT,
    next_hint_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS camera_notifications_inbox ON camera_notifications(pairing_id, created_at DESC);
"""

# A phone may post an alert for a notification this long. After that it is history.
ALERT_FOR = timedelta(hours=24)
# How long a phone's list goes back, and how long decisions are kept for the dashboard.
INBOX_DAYS = 7
DECISION_DAYS = 30
# A hint that failed is tried again this many times in all, and only while the event is news.
HINT_ATTEMPTS = 3
HINT_WINDOW = timedelta(minutes=10)
HINT_PAUSE = timedelta(seconds=20)


def now() -> datetime:
    """The clock for what expires. One place, so a test can set it."""
    return datetime.now(timezone.utc)


def _pool():
    pool = conversation_db.pool
    if pool is None:
        raise RuntimeError("Camera notification database unavailable")
    return pool


async def ensure_schema() -> None:
    async with _pool().acquire() as conn:
        await conn.execute(SCHEMA)


async def purge() -> None:
    pool, at = _pool(), now()
    await pool.execute("DELETE FROM camera_notifications WHERE created_at < $1", at - timedelta(days=INBOX_DAYS))
    await pool.execute("DELETE FROM camera_notify_decisions WHERE mode<>'replay' AND at < $1",
                       at - timedelta(days=DECISION_DAYS))
    await pool.execute("DELETE FROM camera_notify_events WHERE COALESCE(ended_at, seen_at) < $1",
                       at - timedelta(days=DECISION_DAYS))


# ---- what the follower has handled ---------------------------------------------
async def known(events: list[str]) -> dict:
    rows = await _pool().fetch(
        "SELECT event_id, visit_id, level, decided FROM camera_notify_events WHERE event_id = ANY($1)", events)
    return {row["event_id"]: dict(row) for row in rows}


async def remember(event: str, visit: str, camera: str, level: str | None, decided: bool,
                   ended_at: datetime | None, conn=None) -> None:
    await (conn or _pool()).execute(
        """INSERT INTO camera_notify_events(event_id, visit_id, camera, level, decided, ended_at)
           VALUES ($1,$2,$3,$4,$5,$6)
           ON CONFLICT (event_id) DO UPDATE SET level=EXCLUDED.level,
               visit_id=CASE WHEN camera_notify_events.decided THEN camera_notify_events.visit_id
                             ELSE EXCLUDED.visit_id END,
               decided=camera_notify_events.decided OR EXCLUDED.decided""",
        event, visit, camera, level, decided, ended_at)


async def waiting(before: datetime) -> list[dict]:
    """Finished events that still had no verdict when they stopped being news."""
    rows = await _pool().fetch(
        """SELECT event_id, visit_id, camera, ended_at FROM camera_notify_events
           WHERE NOT decided AND ended_at IS NOT NULL AND ended_at < $1 ORDER BY event_id LIMIT 200""", before)
    return [dict(row) for row in rows]


# ---- decisions -----------------------------------------------------------------
class DbLedger:
    """What was told, read from the stored decisions.

    Live decisions count only what was really sent. Shadow decisions count
    shadow and live ones, so a shadow day reads as that day would have gone.
    """

    def __init__(self, live: bool):
        self.modes = ["live"] if live else ["shadow", "live"]

    async def told(self, visit: str, channel: str) -> str | None:
        rows = await _pool().fetch(
            """SELECT DISTINCT level FROM camera_notify_decisions
               WHERE visit_id=$1 AND channel=$2 AND send AND mode = ANY($3)""", visit, channel, self.modes)
        levels = [row["level"] for row in rows if row["level"] in RANK]
        return max(levels, key=RANK.get) if levels else None

    async def sent_since(self, channel: str, since: datetime) -> int:
        return await _pool().fetchval(
            """SELECT count(*) FROM camera_notify_decisions
               WHERE channel=$1 AND send AND mode = ANY($2) AND at > $3""", channel, self.modes, since)

    async def held(self, channel: str) -> int:
        return await _pool().fetchval(
            """SELECT count(*) FROM camera_notify_decisions
               WHERE channel=$1 AND mode = ANY($2) AND reason=$3 AND at > COALESCE((
                   SELECT max(at) FROM camera_notify_decisions
                   WHERE channel=$1 AND send AND mode = ANY($2)), '-infinity')""",
            channel, self.modes, RATE_LIMIT)

    async def record(self, visit: str, decision: Decision, at: datetime) -> None:
        """The follower stores each decision itself, with the event's state."""


async def write(conn, *, event: str | None, visit: str | None, camera: str | None, mode: str,
                decisions: list[Decision], texts: dict, at: datetime, eval_id: UUID | None = None) -> dict:
    """Store one event's decisions. Returns the row id per channel."""
    eval_id = eval_id or uuid4()
    ids = {}
    for decision in decisions:
        ids[decision.channel] = uuid4()
        await conn.execute(
            """INSERT INTO camera_notify_decisions(id, eval_id, event_id, visit_id, camera, channel, mode, level,
                   send, reason, previous_level, more, devices, note, text, at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13::jsonb,$14,$15,$16)""",
            ids[decision.channel], eval_id, event, visit, camera, decision.channel, mode, decision.level,
            decision.send, decision.reason, decision.previous_level, decision.more,
            json.dumps(list(decision.devices)), decision.note, texts.get(decision.channel), at)
    return ids


async def delivered(decision_id: UUID, results: list[dict]) -> None:
    await _pool().execute(
        "UPDATE camera_notify_decisions SET delivery=$2::jsonb WHERE id=$1", decision_id, json.dumps(results))


async def claim(decision_id: UUID) -> bool:
    """Take a live decision for its one delivery. False when it was already taken,
    so a crash while a speaker was talking never makes it talk again."""
    return bool(await _pool().fetchval(
        "UPDATE camera_notify_decisions SET attempts=attempts+1 WHERE id=$1 AND attempts=0 RETURNING true",
        decision_id))


async def unspoken(since: datetime) -> list[dict]:
    """Live speaker decisions that were stored and never attempted."""
    rows = await _pool().fetch(
        """SELECT id, event_id, text, devices, decided_at FROM camera_notify_decisions
           WHERE mode='live' AND channel='speaker' AND send AND attempts=0 AND delivery IS NULL
             AND decided_at > $1 ORDER BY decided_at""", since)
    return [dict(row) | {"devices": json.loads(row["devices"])} for row in rows]


async def forget(events: list[str]) -> None:
    """Events that left the worker's list: deleted, or removed to make room.
    Their words go at once. The rows stay, so a count stays true."""
    if events:
        await _pool().execute(
            "UPDATE camera_notify_decisions SET gone=true, text=NULL WHERE event_id = ANY($1) AND NOT gone", events)


async def back(events: list[str]) -> None:
    if events:
        await _pool().execute(
            "UPDATE camera_notify_decisions SET gone=false WHERE event_id = ANY($1) AND gone", events)


def _decision(row) -> dict:
    found = dict(row)
    for key in ("devices", "delivery"):
        if isinstance(found.get(key), str):
            found[key] = json.loads(found[key])
    return found


_SHOWN = """id, eval_id, event_id, visit_id, camera, channel, mode, level, send, reason, previous_level,
            more, devices, note, text, at, decided_at, delivery, gone"""


async def recent(*, modes: list[str], limit: int = 200, before: datetime | None = None,
                 telling: bool = False) -> list[dict]:
    """The newest decisions. With `telling`, only events with something to say:
    one that notified, or one a setting held back."""
    quiet = "AND (send OR reason NOT IN ('below_level','channel_off','camera_off'))" if telling else ""
    rows = await _pool().fetch(
        f"""SELECT {_SHOWN} FROM camera_notify_decisions
            WHERE mode = ANY($1) AND ($2::timestamptz IS NULL OR at < $2) AND eval_id IN (
                SELECT eval_id FROM camera_notify_decisions
                WHERE mode = ANY($1) AND ($2::timestamptz IS NULL OR at < $2) {quiet}
                GROUP BY eval_id ORDER BY max(at) DESC LIMIT $3)
            ORDER BY at DESC, eval_id, channel""", modes, before, limit)
    return [_decision(row) for row in rows]


async def for_events(events: list[str]) -> list[dict]:
    """The latest live or shadow decision per event and channel. An event
    that has none (it is older than the notifier) gives the last replay's."""
    rows = await _pool().fetch(
        f"""SELECT DISTINCT ON (event_id, channel) {_SHOWN} FROM camera_notify_decisions
            WHERE event_id = ANY($1) AND mode IN ('shadow','live','replay')
            ORDER BY event_id, channel, (mode = 'replay'), decided_at DESC""", events)
    return [_decision(row) for row in rows]


async def per_day(*, modes: list[str], tz: str, days: int = 14) -> list[dict]:
    """Per day of the home's clock and channel: how many notified, and how many did not, by reason."""
    rows = await _pool().fetch(
        """SELECT to_char(at AT TIME ZONE $2, 'YYYY-MM-DD') AS day, channel, send, reason, count(*) AS n,
                  count(DISTINCT visit_id) AS visits
           FROM camera_notify_decisions
           WHERE mode = ANY($1) AND at > $3
           GROUP BY 1, channel, send, reason ORDER BY 1 DESC, channel""", modes, tz, now() - timedelta(days=days))
    return [dict(row) for row in rows]


async def clear_replay() -> None:
    await _pool().execute("DELETE FROM camera_notify_decisions WHERE mode='replay'")


# ---- the phones' inbox ---------------------------------------------------------
async def recipients(camera: str | None = None) -> list[dict]:
    """Phones that are told about a camera: the per-camera Camera events grant
    and the Camera notifications opt-in, both, read just before use. Without a
    camera, every phone with the opt-in (for a test)."""
    rows = await _pool().fetch(
        """SELECT pairing_id, label, event_notify_endpoint AS endpoint FROM paired_devices
           WHERE NOT display AND revoked_at IS NULL AND event_notify AND cardinality(event_cameras) > 0
             AND ($1::text IS NULL OR $1 = ANY(event_cameras)) ORDER BY paired_at, pairing_id""", camera)
    return [dict(row) for row in rows]


async def queue(conn, *, decision_id: UUID | None, phones: list[UUID], event: str | None, visit: str | None,
                camera: str | None, level: str, kind: str, previous_level: str | None, more: int,
                now: datetime) -> list[UUID]:
    ids = []
    for phone in phones:
        ids.append(uuid4())
        await conn.execute(
            """INSERT INTO camera_notifications(id, pairing_id, decision_id, event_id, visit_id, camera, level,
                   kind, previous_level, more, created_at, expires_at)
               VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12)""",
            ids[-1], phone, decision_id, event, visit, camera, level, kind, previous_level, more, now,
            now + ALERT_FOR)
    return ids


async def hints_due(now: datetime) -> list[dict]:
    """Notifications whose phone has not been nudged yet, while that is still
    worth doing and the phone still holds the grant and the opt-in."""
    rows = await _pool().fetch(
        """SELECT n.id, n.pairing_id, n.event_id, n.hint_attempts, d.event_notify_endpoint AS endpoint
           FROM camera_notifications n JOIN paired_devices d USING (pairing_id)
           WHERE n.hinted_at IS NULL AND n.seen_at IS NULL AND n.hint_attempts < $2 AND n.created_at > $3
             AND (n.next_hint_at IS NULL OR n.next_hint_at <= $1)
             AND NOT d.display AND d.revoked_at IS NULL AND d.event_notify
             AND (n.camera IS NULL OR n.camera = ANY(d.event_cameras))
           ORDER BY n.created_at LIMIT 50""", now, HINT_ATTEMPTS, now - HINT_WINDOW)
    return [dict(row) for row in rows]


async def hinted(notification: UUID, error: str | None, now: datetime) -> None:
    if error is None:
        await _pool().execute(
            "UPDATE camera_notifications SET hinted_at=$2, hint_attempts=hint_attempts+1, hint_error=NULL WHERE id=$1",
            notification, now)
    else:
        await _pool().execute(
            """UPDATE camera_notifications SET hint_attempts=hint_attempts+1, hint_error=$2,
                      next_hint_at=$3::timestamptz + (hint_attempts+1) * $4::interval WHERE id=$1""",
            notification, error, now, HINT_PAUSE)


async def hint_states(decision_id: UUID) -> list[dict]:
    rows = await _pool().fetch(
        """SELECT d.label, n.hinted_at IS NOT NULL AS hinted, n.hint_attempts AS attempts, n.hint_error AS error,
                  n.seen_at IS NOT NULL AS seen
           FROM camera_notifications n JOIN paired_devices d USING (pairing_id)
           WHERE n.decision_id=$1 ORDER BY d.label""", decision_id)
    return [dict(row) for row in rows]


async def register(phone: UUID, endpoint: str | None) -> None:
    await _pool().execute(
        """UPDATE paired_devices SET event_notify_endpoint=$2
           WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL AND event_notify""", phone, endpoint)


_INBOX = """n.id, n.event_id, n.visit_id, n.camera, n.level, n.kind, n.previous_level, n.more,
            n.created_at, n.expires_at, n.seen_at"""


async def inbox(phone: UUID, *, limit: int = 50, unseen: bool = False, one: UUID | None = None) -> list[dict]:
    """A phone's own notifications, newest first, while it holds the opt-in and
    the camera. A row on a camera that was withdrawn since is not listed."""
    at = now()
    rows = await _pool().fetch(
        f"""SELECT {_INBOX} FROM camera_notifications n JOIN paired_devices d USING (pairing_id)
            WHERE n.pairing_id=$1 AND NOT d.display AND d.revoked_at IS NULL AND d.event_notify
              AND (n.camera IS NULL OR n.camera = ANY(d.event_cameras))
              AND n.created_at > $2
              AND (NOT $3 OR (n.seen_at IS NULL AND n.expires_at > $6))
              AND ($4::uuid IS NULL OR n.id=$4)
            ORDER BY n.created_at DESC, n.id DESC LIMIT $5""",
        phone, at - timedelta(days=INBOX_DAYS), unseen, one, limit, at)
    return [dict(row) for row in rows]


async def mark_seen(phone: UUID, ids: list[UUID]) -> int:
    status = await _pool().execute(
        """UPDATE camera_notifications SET seen_at=$3
           WHERE pairing_id=$1 AND id = ANY($2) AND seen_at IS NULL""", phone, ids, now())
    return int(status.split()[-1])
