"""The background task that follows the camera worker's finished events.

Every few seconds it asks the worker what changed (`/events/changes`). On
its first poll, and whenever the worker says its token is too old (it
restarted), it reads the newest events instead and compares them with what
it has already handled (`camera_notify_events`). So neither a restart of
the agent nor one of the worker sends anything twice or skips an event.

An event notifies only while it is news: `FRESH` after it ended. One that
is older when it is first seen was judged while the notifier or the worker
was away. It is recorded as missed and nothing is sent. An event from
before the notifier first ran is not recorded at all.

With the master switch off every decision is stored with mode `shadow` and
this module sends nothing: no hint is posted and no speaker is asked.
`replay` goes over stored events the same way with their own times and has
no code path to a device at all.
"""
import asyncio
import json
from collections import Counter
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import aiohttp

from selene_agent.api import camera_events
from selene_agent.camera_notify import channels, settings as chosen, store
from selene_agent.camera_notify.decide import (
    FIRST, LATE, MISSED, NO_VERDICT, Decision, Event, Ledger, evaluate, event_of,
)
from selene_agent.utils import agent_state, config
from selene_agent.utils import logger as custom_logger

logger = custom_logger.get_logger('loki')

STATE = "camera_notify_follower"
REPLAY = "camera_notify_replay"
POLL_S = 5.0
# An event notifies this long after it ended. Analysis and the verdict take
# one to three minutes, more when several events queue.
FRESH = timedelta(minutes=15)
# In a replay the verdict is taken to arrive this long after the event ended.
REPLAY_VERDICT_AFTER = timedelta(seconds=90)
MAX_REPLAY_DAYS = 60
_PAGE = 500
_TIMEOUT = aiohttp.ClientTimeout(total=20, connect=3)


def home_tz() -> ZoneInfo:
    try:
        return ZoneInfo((config.CURRENT_TIMEZONE or "").strip() or "UTC")
    except Exception:  # noqa: BLE001 - an unknown zone name
        return ZoneInfo("UTC")


class WorkerAway(Exception):
    """The camera worker did not answer, or answered with something unexpected."""


class Worker:
    """The four read-only questions the follower asks the camera worker."""

    async def _get(self, path: str, params: dict | None = None):
        try:
            async with aiohttp.ClientSession(timeout=_TIMEOUT) as client:
                async with client.get(f"{camera_events.CAMERA_URL}/{path}", params=params,
                                      allow_redirects=False) as reply:
                    if reply.status != 200:
                        raise WorkerAway(f"status {reply.status}")
                    return await reply.json()
        except (aiohttp.ClientError, TimeoutError, ValueError) as error:
            raise WorkerAway(type(error).__name__) from None

    async def newest(self, before: str = "") -> dict:
        params = {"limit": str(_PAGE)}
        if before:
            params["before"] = before
        return await self._get("events/page", params)

    async def changes(self, token: str) -> dict:
        return await self._get("events/changes", {"since": token})

    async def rows(self, ids: list[str]) -> list[dict]:
        if not ids:
            return []
        found = await self._get("events/page", {"ids": ",".join(ids[:200])})
        return found.get("events") or []

    async def camera_names(self) -> dict:
        found = await self._get("cameras")
        return {row["id"]: str(row.get("name") or row["id"])[:80]
                for row in found.get("cameras") or [] if isinstance(row, dict) and isinstance(row.get("id"), str)}


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Follower:
    def __init__(self, *, worker=None, mcp_manager=None, now=_now, announce=channels.announce, hint=channels.hint):
        self.worker = worker or Worker()
        self.mcp_manager = mcp_manager
        self.now = now
        self._announce = announce
        self._hint = hint
        self.token: str | None = None
        self.started: datetime | None = None
        # When the worker last came back after not answering.
        self.back_at: datetime | None = None
        self.away = False
        self.status = {"running": False, "last_poll": None, "worker": "unknown", "error": None}
        self._task: asyncio.Task | None = None
        self._names: dict = {}
        self._lock = asyncio.Lock()

    # ---- life ----------------------------------------------------------------
    async def start(self) -> None:
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="camera-notify-follower")

    async def stop(self) -> None:
        task, self._task = self._task, None
        if task:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):  # noqa: BLE001
                pass
        self.status["running"] = False

    async def _run(self) -> None:
        self.status["running"] = True
        pause, purged = POLL_S, None
        while True:
            try:
                await self.step()
                pause = POLL_S
                if purged is None or self.now() - purged > timedelta(hours=6):
                    purged = self.now()
                    await store.purge()
            except asyncio.CancelledError:
                raise
            except WorkerAway:
                pause = min(pause * 2, 60.0)
            except Exception as error:  # noqa: BLE001 - the follower outlives one bad poll
                self.status["error"] = type(error).__name__
                logger.warning(f"[camera-notify] poll failed: {type(error).__name__}")
                pause = min(pause * 2, 60.0)
            await asyncio.sleep(pause)

    # ---- one poll ------------------------------------------------------------
    async def _baseline(self, now: datetime) -> datetime:
        """When the notifier first ran. Events that ended before are not its business."""
        found = await agent_state.get_state(STATE)
        try:
            return datetime.fromisoformat(json.loads(found[0])["baseline"])
        except (TypeError, KeyError, ValueError):
            await agent_state.set_state(STATE, json.dumps({"baseline": now.isoformat()}))
            return now

    async def step(self) -> dict:
        """Read what changed and decide. Returns what it did, for the tests."""
        async with self._lock:
            now = self.now()
            if self.started is None:
                self.started = now
            baseline = await self._baseline(now)
            current = await chosen.load()
            try:
                rows, gone = await self._read()
            except WorkerAway:
                self.away = True
                self.status.update(worker="unreachable", last_poll=now.isoformat())
                raise
            if self.away:
                self.away, self.back_at = False, now
            self.status.update(worker="ok", last_poll=now.isoformat(), error=None)
            done = await self._consider(rows, current, now, baseline)
            await store.forget(gone)
            await self._late(now)
            if current.enabled:
                await self._nudge(now)
                await self._speak_leftovers(now)
            return done

    async def _read(self) -> tuple[list, list]:
        if self.token is not None:
            found = await self.worker.changes(self.token)
            if not found.get("reset"):
                self.token = found.get("token") or self.token
                return found.get("changed") or [], found.get("gone") or []
        found = await self.worker.newest()
        self.token = found.get("token")
        return found.get("events") or [], []

    async def _visit(self, event: Event, batch: dict, known: dict) -> str:
        """The first event of the chain this one belongs to.

        A handled event keeps the visit it was given, so the key is the same
        after a restart. Else the chain is walked back over `linked.previous`
        to an event that was handled, or to its start.
        """
        name, hops = event.previous, 0
        root = event.id
        while name and hops < 64:
            was = known.get(name)
            if was is None:
                was = (await store.known([name])).get(name)
                if was is not None:
                    known[name] = was
            if was is not None and was["decided"]:
                return was["visit_id"]
            root = name
            earlier = batch.get(name)
            if earlier is None:
                try:
                    found = [e for e in map(event_of, await self.worker.rows([name])) if e]
                except WorkerAway:
                    found = []
                earlier = found[0] if found else None
                if earlier is not None:
                    batch[name] = earlier
            name, hops = (earlier.previous if earlier else None), hops + 1
        return root

    async def _camera_name(self, camera: str) -> str:
        if camera not in self._names:
            try:
                self._names = await self.worker.camera_names()
            except WorkerAway:
                pass
        return self._names.get(camera) or camera.replace("_", " ")

    async def _consider(self, rows: list, current, now: datetime, baseline: datetime) -> dict:
        events = sorted((e for e in map(event_of, rows) if e and e.finished), key=lambda e: e.id)
        batch = {e.id: e for e in events}
        known = await store.known(list(batch)) if batch else {}
        if batch:
            await store.back([name for name in batch if name in known])
        done = Counter()
        for event in events:
            was = known.get(event.id)
            if was and was["decided"] and was["level"] == event.level:
                continue
            old = event.ended_at is None or now - event.ended_at > FRESH
            before = event.ended_at is not None and event.ended_at < baseline
            if not event.judged:
                # Finished and not judged yet. The verdict follows in a moment.
                if not was and not before:
                    await store.remember(event.id, event.id, event.camera, None, False, event.ended_at)
                    known[event.id] = {"visit_id": event.id, "level": None, "decided": False}
                continue
            if was and was["decided"]:
                visit = was["visit_id"]
            else:
                visit = await self._visit(event, batch, known)
            if (not was and before) or (was and was["decided"] and old):
                # From before the notifier existed, or judged again long after:
                # noted, never told and not listed.
                await store.remember(event.id, visit, event.camera, event.level, True, event.ended_at)
                known[event.id] = {"visit_id": visit, "level": event.level, "decided": True}
                done["noted"] += 1
                continue
            mode = "live" if current.enabled else "shadow"
            deliver = {}
            if old:
                gap = event.ended_at is None or event.ended_at < self.started or (
                    self.back_at is not None and event.ended_at < self.back_at)
                decisions = [Decision(channel, False, MISSED if gap else LATE, event.level)
                             for channel in ("phone", "speaker")]
                texts, phones = {}, []
            else:
                phones = await store.recipients(event.camera)
                recipients = {"phone": [p["label"] for p in phones], "speaker": list(current.speaker.targets)}
                decisions = await evaluate(event, visit, current, now, store.DbLedger(current.enabled),
                                           recipients=recipients, live=current.enabled, tz=home_tz())
                texts = await self._texts(event, decisions, current)
            async with store._pool().acquire() as conn, conn.transaction():
                ids = await store.write(conn, event=event.id, visit=visit, camera=event.camera, mode=mode,
                                        decisions=decisions, texts=texts, at=now)
                await store.remember(event.id, visit, event.camera, event.level, True, event.ended_at, conn)
                for decision in decisions:
                    if mode == "live" and decision.send and decision.channel == "phone":
                        await store.queue(
                            conn, decision_id=ids["phone"], phones=[p["pairing_id"] for p in phones],
                            event=event.id, visit=visit, camera=event.camera, level=decision.level,
                            kind=decision.reason, previous_level=decision.previous_level, more=decision.more, now=now)
                    if mode == "live" and decision.send and decision.channel == "speaker":
                        deliver = {"id": ids["speaker"], "text": texts.get("speaker"), "targets": decision.devices}
            known[event.id] = {"visit_id": visit, "level": event.level, "decided": True}
            done["decided"] += 1
            # Event ids and codes only. Never a sentence, a name or an address.
            logger.info("[camera-notify] %s %s %s" % (event.id, mode, " ".join(
                f"{d.channel}={'send' if d.send else 'skip'}:{d.reason}" for d in decisions)))
            if deliver:
                await self._speak(deliver["id"], deliver["text"], deliver["targets"], current)
        return dict(done)

    async def _texts(self, event: Event, decisions: list, current) -> dict:
        texts = {}
        for decision in decisions:
            if not decision.send:
                continue
            if decision.channel == "phone":
                texts["phone"] = event.sentence or None
            elif current.speaker.mode == "speak":
                texts["speaker"] = channels.spoken(event, decision, await self._camera_name(event.camera),
                                                   say_names=current.speaker.say_names)
        return texts

    async def _late(self, now: datetime) -> None:
        """Finished events that never got a verdict while they were news."""
        for row in await store.waiting(now - FRESH):
            decisions = [Decision(channel, False, NO_VERDICT, None) for channel in ("phone", "speaker")]
            mode = "live" if (await chosen.load()).enabled else "shadow"
            async with store._pool().acquire() as conn, conn.transaction():
                await store.write(conn, event=row["event_id"], visit=row["visit_id"], camera=row["camera"],
                                  mode=mode, decisions=decisions, texts={}, at=now)
                await store.remember(row["event_id"], row["visit_id"], row["camera"], None, True,
                                     row["ended_at"], conn)
            logger.info(f"[camera-notify] {row['event_id']} {mode} no verdict in time")

    # ---- delivery, live only -------------------------------------------------
    async def _nudge(self, now: datetime) -> None:
        """Post the hints that are due. Each is tried a bounded number of times."""
        for row in await store.hints_due(now):
            error = await self._hint(row["endpoint"], row["id"])
            # A phone that never registered an endpoint finds it when it next opens the app.
            final = error in ("no_endpoint", "endpoint_not_allowed")
            await store.hinted(row["id"], error, now)
            if final:
                await store._pool().execute(
                    "UPDATE camera_notifications SET hint_attempts=$2 WHERE id=$1", row["id"], store.HINT_ATTEMPTS)
            logger.info(f"[camera-notify] {row['event_id'] or 'test'} hint {'sent' if error is None else error}")

    async def _speak(self, decision_id, text: str | None, targets, current) -> list:
        """One attempt per chosen target. A target that refuses is recorded, never retried."""
        if not await store.claim(decision_id):
            return []
        results = []
        for target in targets:
            try:
                results.append(await asyncio.wait_for(self._announce(
                    self.mcp_manager, target, mode=current.speaker.mode, text=text or "",
                    volume=current.speaker.volume), timeout=90))
            except asyncio.TimeoutError:
                results.append({"target": target, "played": False, "via": None, "error": "no answer in 90 s"})
        await store.delivered(decision_id, results)
        logger.info(f"[camera-notify] spoken {sum(1 for r in results if r['played'])}/{len(results)}")
        return results

    async def _speak_leftovers(self, now: datetime) -> None:
        """A live announcement stored just before a restart is given up, not spoken late."""
        for row in await store.unspoken(now - timedelta(hours=1)):
            if await store.claim(row["id"]):
                await store.delivered(row["id"], [
                    {"target": target, "played": False, "via": None, "error": "the notifier restarted before it spoke"}
                    for target in row["devices"]])

    # ---- shadow replay -------------------------------------------------------
    async def replay(self, days: int) -> dict:
        """Go over the stored events of the last `days` days as the notifier
        would have, with today's settings and grants. Read-only on the worker,
        and nothing is sent: this method has no path to a phone or a speaker.

        Each event is decided at the time its verdict would have arrived. The
        decisions replace the previous replay's (`mode` `replay`), and the
        counts are returned and kept for the dashboard.
        """
        days = max(1, min(int(days), MAX_REPLAY_DAYS))
        now, tz = self.now(), home_tz()
        current = await chosen.load()
        first_day = (now.astimezone(tz) - timedelta(days=days - 1)).strftime("%Y%m%d")
        rows, before = [], ""
        while True:
            page = await self.worker.newest(before)
            found = page.get("events") or []
            rows.extend(found)
            before = page.get("next") or ""
            if not before or not found or found[-1]["id"][:8] < first_day:
                break
        events = sorted((e for e in map(event_of, rows) if e and e.finished and e.id[:8] >= first_day
                         and e.ended_at is not None), key=lambda e: e.id)
        ledger, visits, phones = Ledger(), {}, {}
        per_day, reasons = {}, {"phone": Counter(), "speaker": Counter()}
        sent_visits = {"phone": set(), "speaker": set()}
        await store.clear_replay()
        for event in events:
            visit = visits[event.id] = visits.get(event.previous, event.previous) if event.previous else event.id
            if event.camera not in phones:
                phones[event.camera] = [p["label"] for p in await store.recipients(event.camera)]
            at = event.ended_at + REPLAY_VERDICT_AFTER
            decisions = await evaluate(
                event, visit, current, at, ledger, live=False, tz=tz,
                recipients={"phone": phones[event.camera], "speaker": list(current.speaker.targets)})
            texts = await self._texts(event, decisions, current)
            async with store._pool().acquire() as conn, conn.transaction():
                await store.write(conn, event=event.id, visit=visit, camera=event.camera, mode="replay",
                                  decisions=decisions, texts=texts, at=at)
            day = per_day.setdefault(at.astimezone(tz).strftime("%Y-%m-%d"), {
                "events": 0, "phone": {"send": 0, "escalations": 0}, "speaker": {"send": 0, "escalations": 0}})
            day["events"] += 1
            for decision in decisions:
                if decision.send:
                    day[decision.channel]["send"] += 1
                    day[decision.channel]["escalations"] += decision.reason != FIRST
                    sent_visits[decision.channel].add(visit)
                reasons[decision.channel]["sent" if decision.send else decision.reason] += 1
        summary = {
            "ran_at": now.isoformat(), "days": days, "events": len(events),
            "visits": len(set(visits.values())),
            "levels": dict(Counter(e.level or "unknown" for e in events)),
            "channels": {name: {"would_send": reasons[name]["sent"], "visits_told": len(sent_visits[name]),
                                "not_sent": {k: v for k, v in sorted(reasons[name].items()) if k != "sent"},
                                "recipients": sorted({label for labels in phones.values() for label in labels})
                                if name == "phone" else list(current.speaker.targets)}
                         for name in ("phone", "speaker")},
            "per_day": [{"day": day, **found} for day, found in sorted(per_day.items(), reverse=True)],
            "settings_revision": current.revision,
        }
        await agent_state.set_state(REPLAY, json.dumps(summary))
        logger.info(f"[camera-notify] replay of {len(events)} events over {days} days, nothing sent")
        return summary


async def last_replay() -> dict | None:
    found = await agent_state.get_state(REPLAY)
    try:
        return json.loads(found[0]) if found else None
    except ValueError:
        return None
