"""Durable subject-level decisions, digest batches and paired camera dispatch."""

import asyncio
import json
from datetime import timedelta
from uuid import uuid4

import aiohttp

from selene_agent.api import camera_visits
from selene_agent.api.visit_models import Access
from selene_agent.autonomy.camera_policy import Settings, is_quiet
from selene_agent.autonomy.camera_rules import URGENCY, Context, simulate
from selene_agent.autonomy.event_rate_limit import limiter
from selene_agent.utils import camera_alerts as inbox
from selene_agent.utils import config, reminders
from selene_agent.utils.device_registry import device_registry as registry

FRESH = timedelta(seconds=30)
HOUR = timedelta(hours=1)


def _matches(visit, at):
    return [
        row
        for row in visit.observations
        if row.kind == "object"
        and row.label == "person"
        and row.segment is not None
        and row.validity == "current"
        and row.decision_id
        and row.decision
        and row.decision.outcome == "identified"
        and row.decision.person_id
        and timedelta(0) <= at - row.observed_at < FRESH
    ]


def _winners(visit, policy, context, seen, since):
    """Evaluate new facts, including a new face decision on an existing sighting."""
    winners = {}
    rules = {r.id: r for r in policy.rules}
    # A new identification can qualify its own sighting or another
    # spatial event on that segment. Never retry an ordinary rule.
    matches = [r for r in _matches(visit, context.at) if r.observed_at >= since]
    identified = {(row.member_id, row.segment) for row in matches}
    new_matches = {
        (row.member_id, row.segment) for row in matches if row.decision_id not in seen
    }
    for row in visit.observations:
        revisit = row.id in seen
        segment = row.member_id, row.segment
        if revisit and (
            segment not in new_matches
            or not (row.spatial or (row.decision_id and row.decision_id not in seen))
        ):
            continue
        if (
            row.observed_at < since
            or not timedelta(0) <= context.at - row.observed_at < FRESH
        ):
            continue
        result = simulate(policy, context, visit, row.id)
        if result.outcome not in ("digest", "notify", "priority"):
            continue
        rule = rules[result.rule_id]
        if revisit and rule.when.identity != "known":
            continue
        if rule.when.identity == "known" and segment not in identified:
            continue
        previous = winners.get(row.member_id)
        if previous is None or URGENCY.index(result.outcome) > URGENCY.index(
            previous[1].action.outcome
        ):
            winners[row.member_id] = (row, rule)
    return winners.values()


async def _prior(conn, visit, allowed, at):
    peers = {
        endpoint.visit_id
        for link in visit.links
        if link.enabled
        for endpoint in (link.departure, link.arrival)
    }
    groups = [o.sound_group_id for o in visit.observations if o.sound_group_id]
    if not peers and not groups:
        return []
    return await conn.fetch(
        f"""SELECT a.pairing_id,a.camera,a.visit_id,a.member_id,a.sound_group,
                   a.id,a.outcome,a.label,a.crossings FROM ({inbox.INBOX}) a
            WHERE a.visit_id<>$5 AND (a.visit_id=ANY($6::uuid[]) OR a.sound_group=ANY($7::uuid[]))""",
        *allowed.params(at),
        visit.visit_id,
        list(peers),
        groups,
    )


def _same_subject(visit, row, target, previous):
    """A time window or a shared label alone must never collapse two arrivals."""
    if row.kind == "sound":
        return row.sound_group_id and row.sound_group_id == previous["sound_group"]
    if row.kind != "object" or previous["label"] != row.label:
        return False
    access = Access(
        visit_cameras=[visit.camera, previous["camera"]],
        clip_cameras=[],
        sound_cameras=[],
        people=target["people"],
    )
    observations = {o.id: o for o in visit.observations if o.validity == "current"}
    crossings = json.loads(previous["crossings"])
    for link in camera_visits._links(visit, access, observations):
        local, peer = link.departure, link.arrival
        if local.visit_id != visit.visit_id:
            local, peer = peer, local
        if (
            observations[local.observation_id].member_id == row.member_id
            and peer.visit_id == previous["visit_id"]
            and peer.camera == previous["camera"]
            and crossings.get(str(peer.observation_id)) == str(previous["member_id"])
        ):
            return True
    return False


async def _queue(conn, target, visit, row, rule, prior, at, control):
    outcome = rule.action.outcome
    room = target["assignment"] is not None
    people = rule.when.identity is not None
    sound = row.kind == "sound"
    if room and outcome == "digest":
        return
    if not room and (
        (people and not target["people"]) or (sound and not target["sound"])
    ):
        return
    uid = target["pairing_id"]
    linked = [
        old
        for old in prior
        if old["pairing_id"] == uid and _same_subject(visit, row, target, old)
    ]
    if any(URGENCY.index(old["outcome"]) >= URGENCY.index(outcome) for old in linked):
        return
    alert_id = next(
        (old["id"] for old in linked if old["outcome"] == "notify"), uuid4()
    )

    due = at
    expires = row.observed_at + timedelta(seconds=45 if room else 300)
    if outcome == "digest":
        due = at.replace(minute=0, second=0, microsecond=0) + HOUR
        expires = due + timedelta(minutes=15)
    elif rule.when.identity == "known":
        # A newer spatial event must not extend the matching view's
        # 30-second dispatch window. Keep the event time on the receipt.
        due = max(
            match.observed_at
            for match in _matches(visit, at)
            if (match.member_id, match.segment) == (row.member_id, row.segment)
        )
    # A visit member has one notification slot. Repeated matches (even
    # outside cooldown) do not reopen it. Only a stronger decision rotates
    # the receipt. Never overwrite the shared ID of a published digest.
    queued = await conn.fetchval(
        """INSERT INTO camera_alerts AS a
           (pairing_id,assignment,camera,policy_revision,visit_id,member_id,sound_group,rule_id,
            requires_people,requires_sound,label,outcome,id,delivery_id,observed_at,due_at,expires_at,
            control_revision)
           VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18)
           ON CONFLICT (pairing_id,visit_id,member_id) DO UPDATE SET
             policy_revision=excluded.policy_revision, rule_id=excluded.rule_id,
             requires_people=excluded.requires_people, requires_sound=excluded.requires_sound,
             outcome=excluded.outcome, observed_at=excluded.observed_at, due_at=excluded.due_at,
             expires_at=excluded.expires_at, submitted_at=NULL, posted_at=NULL,
             id=CASE WHEN a.outcome='digest' THEN excluded.id ELSE a.id END,
             delivery_id=excluded.delivery_id, control_revision=excluded.control_revision
           WHERE a.camera=excluded.camera AND a.assignment IS NOT DISTINCT FROM excluded.assignment
             AND ((a.outcome='digest' AND excluded.outcome<>'digest')
                  OR (a.outcome='notify' AND excluded.outcome='priority')) RETURNING true""",
        uid,
        target["assignment"],
        visit.camera,
        target["revision"],
        visit.visit_id,
        row.member_id,
        row.sound_group_id,
        rule.id,
        people,
        sound,
        row.label,
        outcome,
        alert_id,
        uuid4(),
        row.observed_at,
        due,
        expires,
        control,
    )

    if queued and linked:
        await conn.executemany(
            """UPDATE camera_alerts SET expires_at=$4 WHERE pairing_id=$1 AND visit_id=$2 AND member_id=$3""",
            [(uid, old["visit_id"], old["member_id"], at) for old in linked],
        )


async def record(visit, presence, allowed):
    """Commit the revision fence and its recipients together, before advancing the cursor."""
    source = visit.binding(visit.camera, visit.mode, visit.config_revision)
    worker = allowed.sources.get(visit.camera)
    if not worker or source != worker["source"] or not allowed.current():
        return
    async with registry.transaction() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock(7103)")
        previous = await conn.fetchrow(
            """SELECT revision,seen,event_id,source FROM camera_alert_visits
               WHERE visit_id=$1 OR event_id=$2 ORDER BY (event_id=$2) DESC LIMIT 1""",
            visit.visit_id,
            visit.notice.event_id,
        )
        if previous and (
            previous["event_id"] == visit.notice.event_id
            or previous["revision"] >= visit.revision
            or not previous["source"]
            or json.loads(previous["source"]) != source
        ):
            return
        pins = json.dumps(inbox.enabled())
        targets = await conn.fetch(
            inbox.TARGETS
            + " AND t.camera=$2 AND p.fact_key=$3 ORDER BY d.pairing_id FOR SHARE OF d,p",
            pins,
            visit.camera,
            worker["fact_key"],
        )
        at = inbox.now()
        if (
            not targets
            or not allowed.current()
            or not timedelta(0) <= at - visit.notice.observed_at < FRESH
        ):
            return
        policy = Settings.model_validate_json(targets[0]["settings"])
        seen = {o.id for o in visit.observations} | {
            o.decision_id for o in visit.observations if o.decision_id
        }
        crossings = {
            str(o.id): str(o.member_id)
            for o in visit.observations
            if o.validity == "current" and any(f.kind == "crossing" for f in o.spatial)
        }
        await conn.execute(
            """INSERT INTO camera_alert_visits(visit_id,event_id,revision,seen,crossings,checked_at,source)
               VALUES ($1,$2,$3,$4,$5,$6,$7) ON CONFLICT (visit_id) DO UPDATE SET
                 revision=$3,event_id=$2,seen=$4,crossings=$5,checked_at=$6""",
            visit.visit_id,
            visit.notice.event_id,
            visit.revision,
            list(seen),
            json.dumps(crossings),
            at,
            json.dumps(source),
        )
        if is_quiet(policy, at):
            return
        context = Context(at=at, presence=presence)
        winners = _winners(
            visit,
            policy,
            context,
            set(previous["seen"]) if previous else set(),
            allowed.engine.camera_resume_at,
        )
        prior = await _prior(conn, visit, allowed, at)
        for row, rule in winners:
            for target in targets:
                await _queue(conn, target, visit, row, rule, prior, at, allowed.control)


async def _submit(engine):
    """Publish a bounded batch once. A crash after commit can lose only a wake-up hint."""
    hints = {}
    allowed = await inbox.authority(engine)
    if not allowed or not allowed.sources:
        return hints
    async with registry.transaction() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock(7103)")
        at = inbox.now()
        groups = await conn.fetch(
            f"""SELECT pairing_id,camera,policy_revision,rule_id,outcome,due_at,
                       array_agg(delivery_id) AS deliveries
                FROM ({inbox.INBOX}) a WHERE submitted_at IS NULL AND due_at <= $2
                GROUP BY pairing_id,camera,policy_revision,rule_id,outcome,due_at,
                         CASE WHEN outcome<>'digest' THEN delivery_id END
                ORDER BY (outcome='priority') DESC, due_at LIMIT 64""",
            *allowed.params(at),
        )
        for group in groups:
            if not allowed.current():
                break
            uid, ids = group["pairing_id"], group["deliveries"]
            at = inbox.now()
            live = await conn.fetchrow(
                f"""SELECT * FROM ({inbox.INBOX}) a WHERE delivery_id=$5
                    AND submitted_at IS NULL FOR SHARE""",
                *allowed.params(at),
                ids[0],
            )
            if not live:
                continue
            count = await conn.fetchval(
                """SELECT count(*) FROM camera_alert_submissions
                   WHERE pairing_id=$1 AND submitted_at>$2""",
                uid,
                at - HOUR,
            )
            policy = Settings.model_validate_json(live["settings"])
            at = inbox.now()
            deadline = group["due_at"]
            if live["outcome"] != "digest":
                deadline = min(deadline, live["observed_at"])
            if (
                live["observed_at"] < engine.camera_resume_at
                or not timedelta(0) <= at - deadline < FRESH
                or is_quiet(policy, at)
                or count >= config.AUTONOMY_MAX_RUNS_PER_HOUR
                or not limiter.try_consume(
                    f"camera/{uid}", config.AUTONOMY_DEFAULT_EVENT_RATE_LIMIT
                )
            ):
                # Quiet or over budget is history, never a deferred burst.
                await conn.execute(
                    "UPDATE camera_alerts SET expires_at=$2 WHERE delivery_id=ANY($1::uuid[])",
                    ids,
                    at,
                )
                continue
            if not allowed.current():
                break
            await conn.execute(
                "INSERT INTO camera_alert_submissions(delivery_id,pairing_id,submitted_at) VALUES ($1,$2,$3)",
                ids[0],
                uid,
                at,
            )
            await conn.execute(
                """UPDATE camera_alerts SET submitted_at=$2, id=$3, delivery_id=$4
                   WHERE delivery_id=ANY($1::uuid[]) AND submitted_at IS NULL""",
                ids,
                at,
                live["id"],
                ids[0],
            )
            if live["assignment"] is None and live["camera_alert_endpoint"]:
                hints[uid] = ids[0]
    return hints


async def _hint(uid, delivery_id, engine):
    allowed = await inbox.authority(engine)
    if not allowed or not allowed.sources:
        return
    row = await registry._pool.fetchrow(
        f"""SELECT camera_alert_endpoint,expires_at FROM ({inbox.INBOX}) a
            WHERE pairing_id=$5 AND delivery_id=$6 AND assignment IS NULL
              AND submitted_at IS NOT NULL AND posted_at IS NULL""",
        *allowed.params(inbox.now()),
        uid,
        delivery_id,
    )
    if not allowed.current() or not row or row["expires_at"] <= inbox.now():
        return
    endpoint = row["camera_alert_endpoint"]
    if not reminders.allowed(endpoint):
        return
    try:
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3)) as client,
            client.post(endpoint, json={"type": "camera_hint"}, allow_redirects=False),
        ):
            pass
    except (TimeoutError, aiohttp.ClientError):
        pass  # No retry on an uncertain submission. HTTPS pickup reconciles.


async def dispatch(engine):
    hints = await _submit(engine)
    await asyncio.gather(
        *(_hint(uid, delivery_id, engine) for uid, delivery_id in hints.items())
    )
