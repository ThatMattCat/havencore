"""Synthetic visit feed, disposable pairing schema and loopback-only hint receiver."""

# ruff: noqa: F811
import asyncio
import json
import os
from argparse import Namespace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from aiohttp import web
from fastapi import HTTPException
from selene_agent.api import camera_visits
from selene_agent.autonomy import camera_delivery, camera_feed
from selene_agent.autonomy.engine import AutonomyEngine
from selene_agent.devices import run
from selene_agent.utils import camera_alerts as inbox
from selene_agent.utils import config
from selene_agent.utils.device_registry import device_registry as registry

from tests.test_camera_policies import (
    ADMIN,
    APP,
    BASE,
    RULE,
    SETTINGS,
    WEB,
    client,  # noqa: F401
    prepare,
    reviewed,
)
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_rooms import ha  # noqa: F401
from tests.test_visitors import JPEG, PORCH, house  # noqa: F401

PHONE = "/api/companion/pairing/camera-alerts"
START = datetime(2030, 1, 1, 12, 30, tzinfo=UTC)
ENTRY = dict(RULE, when={"class": "person", "modes": ["unknown"]}, cooldown_s=300)
URGENT = dict(
    ENTRY,
    id="wait",
    zone="porch",
    when=dict(ENTRY["when"], dwell_s=10),
    action={"kind": "notify", "priority": "high"},
)
DIGEST = dict(
    RULE,
    id="wild",
    when={"class": "animal", "modes": ["unknown"]},
    action={"kind": "digest"},
)
SOUND = dict(RULE, id="ring", when={"class": "knock", "modes": ["unknown"]})


def key():
    return str(uuid4())


def object_row(at, **extra):
    return {
        "id": key(),
        "member_id": key(),
        "camera": "entry",
        "kind": "object",
        "label": "person",
        "observed_at": at.isoformat(),
        "validity": "current",
        "source": "private-source",
        **extra,
    }


def change(f, *rows, revision=1, camera="entry", visit=None, **extra):
    event = {
        "schema_version": 1,
        "event_id": key(),
        "camera": camera,
        "revision": revision,
        "change": "opened" if revision == 1 else "updated",
        "visit_id": visit or key(),
        "observed_at": f.now.isoformat(),
    } | extra
    f.events.append(event)
    detail = {
        "schema_version": 1,
        "camera": camera,
        "revision": revision,
        "notice": event,
        "mode": f.mode,
        "producer": f.producer,
        "config_revision": f.revision,
        "run_id": f.runs[camera],
        "delivery_authorized": True,
        "visit_id": event["visit_id"],
        "observations": list(rows),
        "state": "active",
        "end_reason": None,
        "links": [],
        "clips": [],
        "face_evidence": [],
    }
    f.details[event["visit_id"]] = detail
    return detail


@pytest.fixture
async def fake(client, monkeypatch, tmp_path):
    engine = AutonomyEngine(client=None, mcp_manager=None, model_name="", base_tools=[])
    client._transport.app.state.autonomy_engine = engine
    uid, auth, guest, room, kiosk, edit = await prepare(client)
    edit["settings"] = dict(SETTINGS, rules=[ENTRY, URGENT, DIGEST, SOUND])
    assignment = next(t["assignment"] for t in edit["targets"] if t["kind"] == "room")
    f = SimpleNamespace(
        now=START,
        engine=engine,
        uid=uid,
        auth=auth,
        guest=guest,
        room=room,
        kiosk=kiosk,
        assignment=assignment,
        calls=[],
        events=[],
        details={},
        hints=[],
        # The optional generated pilot check replaces these loopback defaults.
        producer="rtsp",
        mode="production",
        revision=1,
        runs={camera: key() for camera in ("entry", "back", "demo_entry", "unknown")},
        health={},
        health_status=200,
        worker={
            "policy_facts": {
                "objects": ["person", "animal"],
                "zones": {"porch": {"person": [10]}, "path": {"person": [1, 2]}},
                "lines": ["gate"],
                "sounds": ["knock"],
                "ha": [],
                "recognition": True,
            }
        },
        status=200,
        lost=False,
        public=f"/api/companion/pairing/display/{assignment}/camera-alerts",
    )
    monkeypatch.setattr(inbox, "now", lambda: f.now)
    f.engine.camera_resume_at = START
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", '{"entry":2}')
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_PRESENCE", "")
    token = tmp_path / "read"
    token.write_text("x" * 48)
    monkeypatch.setattr(camera_visits, "_TOKEN", token)

    async def handle(req):
        f.calls.append(req.path)
        if req.path == "/topic":
            assert "authorization" not in req.headers and req.method == "POST"
            f.hints.append(await req.json())
            if f.lost:
                req.transport.close()
            return web.Response(status=200)
        assert req.headers.getall("authorization") == ["Bearer " + "x" * 48]
        if req.path == "/changes":
            ids = [e["event_id"] for e in f.events]
            cursor = req.query.get("after")
            if cursor and cursor not in ids:
                return web.Response(status=400)
            start = ids.index(cursor) + 1 if cursor else 0
            page = f.events[start : start + 100]
            return web.json_response(
                {
                    "schema_version": 1,
                    "items": page,
                    "next": page[-1]["event_id"] if start + 100 < len(ids) else None,
                }
            )
        if req.path == "/health":
            if f.health_status != 200:
                return web.Response(status=f.health_status)
            return web.json_response(
                {
                    "schema_version": 1,
                    "observed_at": f.now.isoformat(),
                    "expires_at": (f.now + timedelta(seconds=5)).isoformat(),
                    "status": "ok",
                    **({"mode": f.mode} if f.mode is not None else {}),
                    "revision": f.revision,
                    "paused": [],
                    "cameras": {
                        k: {
                            "producer": f.producer,
                            "run_id": f.runs[k],
                            "status": "running",
                            "delivery_authorized": True,
                            **f.worker,
                        }
                        for k in ("entry", "back", "demo_entry")
                    },
                    **f.health,
                }
            )
        return web.json_response(f.details[req.path.split("/")[-1]], status=f.status)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handle)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    try:
        origin = f"http://127.0.0.1:{runner.addresses[0][1]}"
        monkeypatch.setattr(camera_visits, "_ROOT", origin)
        monkeypatch.setenv("REMINDER_NTFY_ORIGIN", origin)
        saved = await reviewed(client, edit)
        assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 200
        consent = dict(BASE, expected=1, action="consent", opted_in=True)
        assert (await client.post(APP, headers=auth, json=consent)).status_code == 200
        f.calls.clear()
        f.endpoint = {"endpoint": origin + "/topic"}
        assert (
            await client.post(PHONE, headers=auth, json=f.endpoint)
        ).status_code == 204
        yield f
    finally:
        await runner.cleanup()


async def poll(f):
    return await camera_feed._poll(f.engine)


async def dispatch(f):
    await camera_feed.dispatch(f.engine)


async def items(c, f, public=False):
    r = await c.get(
        f.public if public else PHONE, headers=f.kiosk if public else f.auth
    )
    assert r.status_code == 200, r.text
    assert "no-store" in r.headers["cache-control"]
    assert "private-source" not in r.text
    return r.json()["items"]


async def test_concurrent_replay_lost_hint_and_priority_receipts(client, pool, fake):
    f = fake
    f.lost = True
    row = object_row(f.now)
    vid = change(f, row)["visit_id"]
    await asyncio.gather(poll(f), poll(f))
    await asyncio.gather(dispatch(f), dispatch(f))
    (alert,) = await items(client, f)
    assert (
        alert["visit_id"] == vid
        and alert["outcome"] == "notify"
        and not alert["posted"]
    )
    assert f.hints == [{"type": "camera_hint"}]
    # Lose the pickup response. The same receipt is returned until escalation.
    assert [alert] == await items(client, f)
    receipt = PHONE + "/" + alert["delivery_id"]
    assert (await client.delete(receipt, headers=f.guest)).status_code == 204
    assert [alert] == await items(client, f)
    for _ in range(2):
        assert (await client.delete(receipt, headers=f.auth)).status_code == 204
    assert (await items(client, f))[0]["posted"]
    await registry.ensure_schema()
    await pool.execute("UPDATE camera_alert_cursor SET event_id=NULL")
    f.now += timedelta(seconds=10)
    wait = object_row(
        f.now,
        member_id=row["member_id"],
        spatial=[
            {"kind": "dwell", "zone": "porch", "at_ms": 10000, "duration_ms": 10000}
        ],
    )
    change(f, row, wait, revision=2, visit=vid)
    await poll(f)
    await dispatch(f)
    assert (await client.delete(receipt, headers=f.auth)).status_code == 204
    (high,) = await items(client, f)
    assert high["id"] == alert["id"] and high["delivery_id"] != alert["delivery_id"]
    assert high["outcome"] == "priority" and not high["posted"]
    assert f.hints == [{"type": "camera_hint"}] * 2
    f.now += timedelta(seconds=1)
    heartbeat = object_row(f.now, member_id=row["member_id"])
    change(f, row, wait, heartbeat, revision=3, visit=vid)
    await poll(f)
    await dispatch(f)
    assert [high] == await items(client, f) and len(f.hints) == 2
    # A second arrival is a distinct member even during the long cooldown.
    change(f, row, wait, heartbeat, object_row(f.now), revision=4, visit=vid)
    await poll(f)
    await dispatch(f)
    assert len(await items(client, f)) == 2 and len(f.hints) == 3


async def test_assignment_and_phone_isolation(client, fake):
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (room,) = await items(client, f, True)
    assert set(room) == {"id", "delivery_id", "message", "observed_at", "expires_at"}
    assert room["message"] == "Camera activity"
    assert (await client.get(PHONE, headers=f.guest)).json()["items"] == []
    assert (await client.get(PHONE, headers=f.kiosk)).status_code == 403
    assert (await client.get(PHONE, headers=f.auth | ADMIN)).status_code == 403
    assert (await client.get(PHONE)).status_code == 401
    assert (await client.get("http://agent" + PHONE, headers=f.auth)).status_code == 403
    assert (await client.get(f.public, headers=f.auth)).status_code == 403
    uid, other = await display(client)
    await registry.assign_display(uid, "den", [], [])
    assert (await client.get(f.public, headers=other)).status_code == 409
    path = f.public + "/" + room["delivery_id"]
    assert (await client.delete(path, headers=f.auth)).status_code == 403
    assert [room] == await items(client, f, True)
    assert (await client.delete(path, headers=f.kiosk)).status_code == 204
    assert not await items(client, f, True)
    assert len(await items(client, f)) == 1
    await registry.assign_display(f.room, "den", [], [])
    assert (await client.get(f.public, headers=f.kiosk)).status_code == 409


async def test_digest_groups_subjects_and_expires(client, fake):
    f = fake
    for _ in range(3):
        change(f, object_row(f.now, label="animal"))
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    f.now += timedelta(minutes=30)
    await asyncio.gather(dispatch(f), dispatch(f))
    (digest,) = await items(client, f)
    assert digest["count"] == 3 and digest["outcome"] == "digest"
    assert not await items(client, f, True) and len(f.hints) == 1
    await client.delete(PHONE + "/" + digest["delivery_id"], headers=f.auth)
    assert (await items(client, f))[0]["posted"]
    f.now += timedelta(minutes=15)
    assert not await items(client, f)
    await dispatch(f)
    assert len(f.hints) == 1


@pytest.mark.parametrize("stage", ["before_dispatch", "before_hint", "before_pickup"])
@pytest.mark.parametrize("action", ["revoke", "grant", "opt_out"])
async def test_withdrawal_before_each_delivery_step(client, fake, stage, action):
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    if stage == "before_hint":
        claimed = await camera_delivery._submit(f.engine)
        assert set(claimed) == {f.uid}
    elif stage == "before_pickup":
        await dispatch(f)
        assert len(await items(client, f)) == 1
    if action == "revoke":
        await registry.revoke(f.uid)
    elif action == "grant":
        await registry.set_visits(f.uid, [], [], [])
        await registry.set_visits(f.uid, ["entry"], [], [])
    else:
        consent = dict(BASE, expected=2, action="consent", opted_in=False)
        assert (await client.post(APP, headers=f.auth, json=consent)).status_code == 200
    if stage == "before_hint":
        await camera_delivery._hint(f.uid, claimed[f.uid], f.engine)
    await dispatch(f)
    if action == "revoke":
        assert (await client.get(PHONE, headers=f.auth)).status_code == 401
    else:
        assert not await items(client, f)
    assert len(f.hints) == int(stage == "before_pickup")


async def test_sound_permission_and_expiry(client, fake):
    f = fake
    change(f, object_row(f.now, kind="sound", label="knock", sound_group_id=key()))
    await poll(f)
    await dispatch(f)
    assert not await items(client, f) and not f.hints
    await registry.set_visits(f.uid, ["entry"], [], ["entry"])
    change(f, object_row(f.now, kind="sound", label="knock", sound_group_id=key()))
    await poll(f)
    await dispatch(f)
    (sound,) = await items(client, f)
    assert sound["label"] == "knock" and "sound_group" not in str(sound)
    await registry.set_visits(f.uid, ["entry"], [], [])
    assert not await items(client, f)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    f.now += timedelta(seconds=45)
    assert not await items(client, f, True)
    assert len(await items(client, f)) == 1
    f.now += timedelta(seconds=255)
    assert not await items(client, f)


async def test_hint_origin_and_unrelated_recipient(client, fake):
    f = fake
    for endpoint in (
        "https://example.invalid/topic",
        f.endpoint["endpoint"] + "/extra",
        f.endpoint["endpoint"] + "?redirect=other",
    ):
        assert (
            await client.post(PHONE, headers=f.auth, json={"endpoint": endpoint})
        ).status_code == 403
    for denied in (f.guest, f.kiosk, f.auth | ADMIN):
        assert (
            await client.post(PHONE, headers=denied, json=f.endpoint)
        ).status_code == 403
    assert (
        await client.post(PHONE, headers=f.auth, json={"endpoint": None})
    ).status_code == 204
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not f.hints and len(await items(client, f)) == 1


@pytest.mark.parametrize(
    "setting",
    [
        "{}",
        '{"entry":1}',
        '{"entry":true}',
        '{"entry":2,"entry":2}',
        '{"entry":0}',
        '{"*":2}',
        "[]",
        "1",
        "",
    ],
)
async def test_off_by_default_invalid_and_unreviewed_revisions(
    client, fake, monkeypatch, setting
):
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", setting)
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert (
        not await items(client, f) and not f.hints and not await items(client, f, True)
    )


async def test_closed_stale_reordered_unknown_and_mixed_inputs(client, fake, pool):
    f = fake
    f.now += timedelta(seconds=35)
    old = object_row(START)
    change(f, old, observed_at=old["observed_at"])
    change(f, object_row(f.now), change="amended")
    change(f, object_row(f.now), change="merged")
    change(f, object_row(f.now), change="split")
    change(f, object_row(f.now), observed_at=(f.now + timedelta(seconds=1)).isoformat())
    change(f, object_row(f.now), camera="unknown")
    change(f, object_row(f.now))["notice"] = None
    change(f, object_row(f.now))["revision"] = 2
    change(f, object_row(f.now))["end_reason"] = "restart"
    change(f, object_row(f.now, validity="late"))
    change(f, object_row(f.now), object_row(f.now, camera="other"))
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    f.producer = "legacy"
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not f.hints
    f.producer = "rtsp"
    obj = object_row(f.now)
    d = change(f, obj, revision=2)
    f.events.append(dict(d["notice"], event_id=key(), revision=1))
    d.update(state="closed", end_reason="quiet")
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 1
    assert (
        str(await pool.fetchval("SELECT event_id FROM camera_alert_cursor"))
        == f.events[-1]["event_id"]
    )


async def test_quiet_hours_checked_on_ingress_and_digest_dispatch(client, fake):
    f = fake
    f.now = START.replace(hour=21, minute=59)
    change(f, object_row(f.now, label="animal"))
    await poll(f)
    f.now += timedelta(minutes=1)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    f.now += timedelta(hours=9)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 1 and (await items(client, f))[0]["label"] == "person"


async def test_two_cameras_corroborated_link_and_sound_group(
    client, fake, pool, monkeypatch
):
    f = fake
    await registry.set_visits(f.uid, ["entry", "back"], [], ["entry", "back"])
    policy = dict(SETTINGS, rules=[dict(r, camera="back") for r in [ENTRY, SOUND]])
    await pool.execute(
        """INSERT INTO camera_policies SELECT 'back',1,$1,fact_key
           FROM camera_policies WHERE camera='entry'""",
        json.dumps(policy),
    )
    await pool.execute(
        "INSERT INTO camera_policy_targets VALUES ('back',$1,'phone',null,true)", f.uid
    )
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", '{"entry":2,"back":1}')
    crossing = {
        "at_ms": 0,
        "line": "gate",
        "kind": "crossing",
        "direction": "negative_to_positive",
    }
    person = object_row(f.now, spatial=[crossing])
    group = key()
    sound = object_row(f.now, kind="sound", label="knock", sound_group_id=group)
    a = change(f, person, sound)
    await poll(f)
    await dispatch(f)
    assert len(await items(client, f)) == 2 and len(f.hints) == 1
    f.now += timedelta(seconds=2)
    arrival = object_row(f.now, camera="back", spatial=[crossing])
    second = object_row(f.now, camera="back")
    ring = object_row(
        f.now, camera="back", kind="sound", label="knock", sound_group_id=group
    )
    contact = object_row(
        f.now, camera="back", kind="ha", label="contact", ha_state="on"
    )
    b = change(f, arrival, second, ring, contact, camera="back")

    def endpoint(d, r):
        return {
            "camera": d["camera"],
            "visit_id": d["visit_id"],
            "observation_id": r["id"],
            "line": "gate",
            "direction": crossing["direction"],
        }

    b["links"] = [
        {
            "route_id": "path",
            "enabled": True,
            "departure": endpoint(a, person),
            "arrival": endpoint(b, arrival),
            "travel_ms": 2000,
            "uncertainty_ms": 100,
            "corroboration": {"kind": "arrival_input", "observation_id": contact["id"]},
        }
    ]
    await poll(f)
    await dispatch(f)
    (back,) = [r for r in await items(client, f) if r["camera"] == "back"]
    assert back["label"] == "person" and len(f.hints) == 2
    assert (
        str(
            await pool.fetchval(
                "SELECT member_id FROM camera_alerts WHERE camera='back'"
            )
        )
        == second["member_id"]
    )


async def test_replacement_never_alerts_but_new_arrival_does(client, fake, pool):
    """An authorized fake feed can contain a history amendment between live updates."""
    f = fake
    first = object_row(f.now, source="tracker")
    vid = change(f, first)["visit_id"]
    await poll(f)
    await dispatch(f)
    (alert,) = await items(client, f)
    assert len(f.hints) == 1

    f.now += timedelta(seconds=4)
    clear = object_row(
        START,
        source="clear",
        segment=1,
        decision_id=key(),
        decision={"outcome": "identified", "person_id": key()},
    )
    animal = object_row(START, source="clear", label="animal")
    change(f, clear, animal, visit=vid, revision=2, change="amended")["notice"] = None
    await poll(f)
    await dispatch(f)
    assert await items(client, f) == [alert]

    second = object_row(f.now, source="tracker")
    change(f, clear, animal, second, visit=vid, revision=3)
    await poll(f)
    await dispatch(f)
    change(f, clear, animal, second, visit=vid, revision=4, change="closed").update(
        state="closed", end_reason="quiet"
    )
    await pool.execute("UPDATE camera_alert_cursor SET event_id=NULL")
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 2 and len(await items(client, f)) == 2
    assert len(await items(client, f, True)) == 2
    slots = await pool.fetch("SELECT member_id FROM camera_alerts")
    assert len(slots) == 4  # No extra priority, ordinary or digest slots.
    assert {str(r["member_id"]) for r in slots} == {
        first["member_id"],
        second["member_id"],
    }
    f.now += timedelta(minutes=5)
    await dispatch(f)
    assert not await items(client, f) and not await items(client, f, True)
    assert len(f.hints) == 2


@pytest.mark.parametrize(
    "age,delay,revoke", [(29, 0, False), (29, 1, False), (30, 0, False), (2, 0, True)]
)
async def test_explicit_identity_requires_fresh_match_and_current_grant(
    client, fake, pool, age, delay, revoke
):
    f = fake
    await registry.set_people(f.uid, "read")
    known = dict(ENTRY, when=dict(ENTRY["when"], identity="known", line="gate"))
    await pool.execute(
        "UPDATE camera_policies SET settings=$1",
        json.dumps(dict(SETTINGS, rules=[known])),
    )
    row = object_row(f.now, segment=1)
    vid = change(f, row)["visit_id"]
    await poll(f)
    await dispatch(f)
    assert not f.hints
    f.now += timedelta(seconds=age)
    row.update(
        decision_id=key(), decision={"outcome": "identified", "person_id": key()}
    )
    # A current heartbeat does not renew a stale identity observation.
    heartbeat = object_row(
        f.now,
        member_id=row["member_id"],
        segment=1,
        spatial=[
            {
                "kind": "crossing",
                "line": "gate",
                "direction": "negative_to_positive",
                "at_ms": age * 1000,
            }
        ],
    )
    change(f, row, heartbeat, revision=2, visit=vid)
    await poll(f)
    if revoke:
        await registry.set_people(f.uid, "off")
    f.now += timedelta(seconds=delay)
    await dispatch(f)
    change(
        f, row, heartbeat, revision=3, visit=vid, observed_at=heartbeat["observed_at"]
    )
    await poll(f)
    await dispatch(f)
    expected = int(age + delay < 30 and not revoke)
    assert len(f.hints) == len(await items(client, f)) == expected


async def test_new_decision_cannot_retry_an_ordinary_rule_after_quiet(
    client, fake, pool
):
    f = fake
    f.now = START.replace(hour=6, minute=59, second=59) + timedelta(days=1)
    row = object_row(f.now, segment=1)
    vid = change(f, row)["visit_id"]
    await poll(f)
    f.now += timedelta(seconds=2)
    row.update(
        decision_id=key(), decision={"outcome": "identified", "person_id": key()}
    )
    change(f, row, revision=2, visit=vid, observed_at=row["observed_at"])
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await pool.fetchval("SELECT count(*) FROM camera_alerts")


async def test_identity_escalation_requires_people_and_never_includes_identity(
    client, pool, fake
):
    f = fake
    await registry.set_people(f.uid, "read")
    known = dict(URGENT, zone=None, when=dict(ENTRY["when"], identity="known"))
    await pool.execute(
        "UPDATE camera_policies SET settings=$1",
        json.dumps(dict(SETTINGS, rules=[ENTRY, known])),
    )
    row = object_row(f.now, segment=1)
    vid = change(f, row)["visit_id"]
    await poll(f)
    await dispatch(f)
    (first,) = await items(client, f)
    identity = key()
    row.update(
        decision_id=key(), decision={"outcome": "identified", "person_id": identity}
    )
    change(f, row, revision=2, visit=vid)
    await poll(f)
    await dispatch(f)
    (current,) = await items(client, f)
    assert current["id"] == first["id"] and current["outcome"] == "priority"
    assert identity not in str(current)
    await registry.set_people(f.uid, "off")
    assert not await items(client, f)
    change(f, dict(row, id=key(), member_id=key()))
    await poll(f)
    await dispatch(f)
    assert not await items(client, f) and len(f.hints) == 2


async def test_authenticated_whole_house_read_fresh_and_stale(
    client, pool, fake, ha, monkeypatch
):
    f = fake
    entity = "binary_sensor.occupied"
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_PRESENCE", entity)
    ha.states[entity] = {
        "entity_id": entity,
        "state": "off",
        "last_reported": f.now.isoformat(),
    }
    await pool.execute(
        "UPDATE camera_policies SET settings=$1",
        json.dumps(dict(SETTINGS, rules=[RULE])),
    )
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 1
    f.now += timedelta(minutes=6)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not await items(client, f)
    ha.fail = True
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not await items(client, f) and len(f.hints) == 1 and not ha.calls


async def test_rate_and_dispatch_age_limits(client, fake, monkeypatch):
    f = fake
    monkeypatch.setattr(config, "AUTONOMY_MAX_RUNS_PER_HOUR", 1)
    for _ in range(3):
        change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert len(await items(client, f)) == 1
    f.now += timedelta(hours=1)
    change(f, object_row(f.now))
    await poll(f)
    f.now += timedelta(seconds=31)
    await dispatch(f)
    assert len(f.hints) == 1 and not await items(client, f)


async def test_engine_owns_worker_pause_shutdown_and_default_off(
    client, fake, monkeypatch
):
    from unittest.mock import AsyncMock

    from selene_agent.autonomy import db
    from selene_agent.autonomy.seeds import camera_events

    f = fake
    for module, method in [
        (db, "ensure_schema"),
        (db, "ensure_default_agenda"),
        (camera_events, "ensure_seeds"),
        (f.engine, "_start_zone_listener"),
        (f.engine, "_start_mqtt_listener"),
        (f.engine, "_tick"),
    ]:
        monkeypatch.setattr(module, method, AsyncMock())
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", "{}")
    await f.engine.start()
    assert f.engine._camera_task is None and not f.calls
    await f.engine.stop()
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", '{"entry":2}')
    # Both notices are fresh. Only the second belongs to the new engine lifetime.
    change(f, object_row(f.now))
    f.now += timedelta(seconds=1)
    fresh = change(f, object_row(f.now))
    await f.engine.start()
    try:
        async with asyncio.timeout(5):
            while not f.hints:
                await asyncio.sleep(0.01)
        (current,) = await items(client, f)
        assert current["visit_id"] == fresh["visit_id"]
        await f.engine.stop()
        await f.engine.start()
        assert not await items(client, f) and not await items(client, f, True)
        assert len(f.hints) == 1
        f.engine.pause()
        assert (await client.get(PHONE, headers=f.auth)).status_code == 503
        assert (await client.get(f.public, headers=f.kiosk)).status_code == 503
    finally:
        await f.engine.stop()
    assert f.engine._camera_task is None


async def test_stalled_detail_retries_without_blocking_other_visits(
    client, pool, fake, monkeypatch
):
    f = fake
    stalled = change(f, object_row(f.now))
    healthy = change(f, object_row(f.now))
    read = camera_visits._read

    async def delayed(model, path, **params):
        if path.endswith(stalled["visit_id"]):
            await asyncio.sleep(60)
        return await read(model, path, **params)

    monkeypatch.setattr(camera_visits, "_read", delayed)
    async with asyncio.timeout(4):
        await poll(f)
        await dispatch(f)
    (one,) = await items(client, f)
    assert one["visit_id"] == healthy["visit_id"]
    assert not await pool.fetchval("SELECT event_id FROM camera_alert_cursor")
    monkeypatch.setattr(camera_visits, "_read", read)
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 2 and len(await items(client, f)) == 2
    assert (
        str(await pool.fetchval("SELECT event_id FROM camera_alert_cursor"))
        == healthy["notice"]["event_id"]
    )


async def test_expired_cursor_restarts_without_replaying_history(client, fake, pool):
    f = fake
    await pool.execute("UPDATE camera_alert_cursor SET event_id=$1", uuid4())
    change(f, object_row(f.now))
    f.now += timedelta(minutes=1)
    change(f, object_row(f.now))["notice"] = None
    with pytest.raises(HTTPException) as expired:
        await poll(f)
    assert expired.value.status_code == 400
    assert not await pool.fetchval("SELECT event_id FROM camera_alert_cursor")
    assert not await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    current = change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (alert,) = await items(client, f)
    assert alert["visit_id"] == current["visit_id"]
    assert f.hints == [{"type": "camera_hint"}]


async def test_stale_pages_and_disabled_source_at_dispatch(client, fake):
    f = fake
    for _ in range(100):
        change(f, object_row(f.now))
    f.now += timedelta(minutes=1)
    change(f, object_row(f.now))
    assert await poll(f)
    assert f.calls == ["/changes"]
    assert not await poll(f)
    f.producer = "legacy"
    await dispatch(f)
    assert not f.hints and not await items(client, f)


async def test_expired_or_withdrawn_digest_is_not_released(client, fake):
    f = fake
    change(f, object_row(f.now, label="animal"))
    await poll(f)
    f.now += timedelta(minutes=31)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    change(f, object_row(f.now, label="animal"))
    await poll(f)
    await registry.set_visits(f.uid, [], [], [])
    f.now = f.now.replace(hour=14, minute=0)
    await dispatch(f)
    assert not f.hints and not await items(client, f)


async def test_kiosk_role_loss_between_record_and_submit(client, fake, pool):
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    await pool.execute(
        """UPDATE paired_devices SET role_id=(SELECT id FROM permission_roles WHERE name='Custom')
           WHERE pairing_id=$1""",
        f.room,
    )
    await dispatch(f)
    assert len(await items(client, f)) == 1 and not await items(client, f, True)


async def test_pause_fences_inflight_and_skips_paused_activity_on_resume(client, fake):
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    f.engine.pause()
    f.now += timedelta(seconds=1)
    change(f, object_row(f.now))
    f.now += timedelta(seconds=1)
    f.engine.resume()
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert len(f.hints) == 1 and len(await items(client, f)) == 1


async def test_replacement_counts_toward_hourly_budget(client, fake, monkeypatch):
    f = fake
    monkeypatch.setattr(config, "AUTONOMY_MAX_RUNS_PER_HOUR", 2)
    person = object_row(f.now)
    vid = change(f, person)["visit_id"]
    await poll(f)
    await dispatch(f)
    f.now += timedelta(seconds=10)
    wait = object_row(
        f.now,
        member_id=person["member_id"],
        spatial=[
            {"kind": "dwell", "zone": "porch", "at_ms": 10000, "duration_ms": 10000}
        ],
    )
    change(f, person, wait, revision=2, visit=vid)
    await poll(f)
    await dispatch(f)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (alert,) = await items(client, f)
    assert alert["outcome"] == "priority" and len(f.hints) == 2


async def approve(f, **changes):
    args = {
        "command": "camera-preview",
        "pairing_id": f.room,
        "assignment": UUID(f.assignment),
        "camera": "entry",
        "revision": 2,
        "entity": PORCH,
    }
    return await run(Namespace(**(args | changes)))


async def test_separate_preview_and_local_setup(client, fake, ha):
    f = fake
    ha.registry["area"].append({"area_id": "den", "name": "Den"})
    assert (await client.get(PHONE, headers=f.auth)).json()["can_register"]
    assert not (await client.get(PHONE, headers=f.guest)).json()["can_register"]
    for bad in (
        {"pairing_id": f.uid},
        {"assignment": uuid4()},
        {"camera": "unknown"},
        {"revision": 1},
        {"entity": "camera.*"},
        {"entity": "camera.a/secret"},
    ):
        assert await approve(f, **bad) == 1
    for expected in [False, True, False]:
        result = await client.get("/api/companion/pairing/display", headers=f.kiosk)
        assert result.status_code == 200, result.text
        room = result.json()
        assert room["camera_alerts"] and room["camera_previews"] is expected
        assert not room["alerts"] and not room["alert_camera"]
        assert PORCH not in result.text and "entry" not in result.text
        assert await approve(f, entity=None if expected else PORCH) == 0


async def test_public_approval_does_not_upgrade_existing_alert_or_other_display(
    client, fake, house
):
    f = fake
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (first,) = await items(client, f, True)
    assert await approve(f) == 0
    path = f.public + "/" + first["delivery_id"] + "/frame"
    assert [first] == await items(client, f, True)
    assert (await client.get(path, headers=f.kiosk)).status_code == 410
    f.now += timedelta(seconds=1)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (new,) = [r for r in await items(client, f, True) if r.get("preview")]
    assert set(new) == set(first) | {"preview"}
    path = f.public + "/" + new["delivery_id"] + "/frame"
    uid, other = await display(client)
    await registry.assign_display(uid, "den", [], [])
    different = (
        await registry.authenticate(other["Authorization"].split()[1])
    ).assignment
    for headers, status in [
        (f.auth, 403),
        (other, 409),
        (f.kiosk | ADMIN, 403),
        ({}, 401),
    ]:
        assert (await client.get(path, headers=headers)).status_code == status
    assert (
        await client.get(path.replace(f.assignment, str(different)), headers=other)
    ).status_code == 410
    assert not house.calls
    r = await client.get(path, headers=f.kiosk)
    assert r.content == JPEG and "no-store" in r.headers["cache-control"]
    assert house.calls == ["/api/states/" + PORCH, "/api/camera_proxy/" + PORCH]


@pytest.mark.parametrize(
    "action",
    ["revoke", "role", "remove", "edit", "move", "expire", "dismiss", "pause", "swap"],
)
async def test_public_preview_rechecks_after_slow_jpeg(
    client, fake, house, pool, action
):
    f = fake
    assert await approve(f) == 0
    f.now += timedelta(seconds=1)
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    (event,) = await items(client, f, True)
    path = f.public + "/" + event["delivery_id"]

    async def interrupt():
        if action == "revoke":
            await registry.revoke(f.room)
        elif action == "role":
            await pool.execute(
                "UPDATE permission_roles SET grants=ARRAY['alerts'] WHERE name='Kiosk'"
            )
            await pool.execute(
                """UPDATE paired_devices SET role_id=(SELECT id FROM permission_roles WHERE name='Kiosk')
                                  WHERE pairing_id=$1""",
                f.room,
            )
            assert await approve(f) == 1
            assert "preview" not in (await items(client, f, True))[0]
        elif action == "remove":
            assert await approve(f, entity=None) == 0
        elif action == "edit":
            await pool.execute("UPDATE camera_policies SET revision=3")
        elif action == "move":
            await registry.assign_display(f.room, "den", [], [])
        elif action == "expire":
            f.now += timedelta(seconds=45)
        elif action == "dismiss":
            await client.delete(path, headers=f.kiosk)
        elif action == "swap":
            f.runs["entry"] = key()
        else:
            f.engine.pause()

    house.slow = interrupt
    result = await client.get(path + "/frame", headers=f.kiosk)
    assert result.status_code == (503 if action == "pause" else 410)
    assert JPEG not in result.content and "no-store" in result.headers["cache-control"]


async def assert_blocked(client, f, house, delivery_id):
    assert not f.hints
    assert not await items(client, f)
    assert not await items(client, f, public=True)
    frame = await client.get(f"{f.public}/{delivery_id}/frame", headers=f.kiosk)
    assert frame.status_code == 410 and JPEG not in frame.content
    assert not house.calls


@pytest.mark.parametrize("producer", ["fixture", "ha", "microphone", "legacy", "rtsp"])
@pytest.mark.parametrize("mode", ["shadow", "replay", None])
async def test_armed_nonproduction_feed_never_queues(
    client, pool, fake, house, producer, mode
):
    f = fake
    assert await approve(f) == 0
    f.now += timedelta(seconds=1)
    f.producer, f.mode = producer, mode
    # Same synthetic person for each of the audit's five health reports.
    change(f, object_row(f.now))
    change(f, object_row(f.now, label="animal"))
    await poll(f)
    await dispatch(f)
    assert not await pool.fetchval("SELECT count(*) FROM camera_alert_visits")
    assert not await pool.fetchval("SELECT count(*) FROM camera_alerts")
    assert "/health" in f.calls and not any(p.startswith("/visits/") for p in f.calls)
    await assert_blocked(client, f, house, key())
    f.now = START.replace(hour=13, minute=0)
    await dispatch(f)
    await assert_blocked(client, f, house, key())
    assert not await pool.fetchval("SELECT count(*) FROM camera_alert_submissions")


async def test_production_health_cannot_authorize_a_different_visit_source(
    client, fake, pool
):
    f = fake
    for field in (
        "mode",
        "run_id",
        "config_revision",
        "delivery_authorized",
        "producer",
    ):
        del change(f, object_row(f.now))[field]
    for overrides in (
        {"mode": "shadow"},
        {"mode": "replay"},
        {"mode": "live"},
        {"producer": "fixture"},
        {"producer": "legacy"},
        {"delivery_authorized": False},
        {"run_id": f.runs["back"]},
        {"config_revision": 2},
    ):
        change(f, object_row(f.now)).update(overrides)
    await poll(f)
    await dispatch(f)
    assert not await pool.fetchval("SELECT count(*) FROM camera_alert_visits")
    assert (
        not await items(client, f) and not await items(client, f, True) and not f.hints
    )


@pytest.mark.parametrize(
    "loss",
    [
        "shadow",
        "replay",
        "missing_mode",
        "unknown_mode",
        "facts",
        "old_worker",
        "microphone",
        "old_policy",
        "paused",
        "missing_pauses",
        "stalled",
        "restart",
        "revision",
        "legacy",
        "fixture",
        "withdrawn",
        "invalid",
        "stale",
        "future",
        "overlong",
        "offline",
        "resume",
        "new_agent",
        "upgrade",
    ],
)
async def test_authority_loss_blocks_claimed_pending_and_digest(
    client, pool, fake, house, loss
):
    f = fake
    assert await approve(f) == 0
    f.now += timedelta(seconds=1)
    change(f, object_row(f.now))
    change(f, object_row(f.now, label="animal"))
    await poll(f)
    claimed = await camera_delivery._submit(f.engine)
    assert set(claimed) == {f.uid}
    (room,) = await items(client, f, True)
    assert room["preview"] and len(await items(client, f)) == 1
    change(f, object_row(f.now))
    await poll(f)
    assert (
        await pool.fetchval(
            "SELECT count(*) FROM camera_alerts WHERE submitted_at IS NULL"
        )
        == 3
    )
    assert await pool.fetchval("SELECT count(*) FROM camera_alert_submissions") == 2

    if loss in ("shadow", "replay", "unknown_mode"):
        f.mode = loss
    elif loss == "facts":
        f.worker["policy_facts"]["zones"]["porch"]["person"] = [11]
    elif loss == "old_worker":
        del f.worker["policy_facts"]
    elif loss == "microphone":
        f.health["status"] = "degraded"
        f.worker["audio"] = {"status": "unavailable"}
    elif loss == "old_policy":
        await pool.execute("ALTER TABLE camera_policies DROP COLUMN fact_key")
        await registry.ensure_schema()
        await registry.ensure_schema()
    elif loss == "missing_mode":
        f.mode = None
    elif loss == "paused":
        f.health["paused"] = ["entry"]
    elif loss == "missing_pauses":
        f.health["paused"] = None
    elif loss == "stalled":
        f.worker["status"] = "stalled"
    elif loss == "restart":
        f.runs["entry"] = key()
    elif loss == "revision":
        f.revision += 1
    elif loss in ("legacy", "fixture"):
        f.producer = loss
    elif loss == "withdrawn":
        f.worker["delivery_authorized"] = False
    elif loss == "invalid":
        f.worker["delivery_authorized"] = "true"
    elif loss == "stale":
        f.health["expires_at"] = f.now.isoformat()
    elif loss == "future":
        f.health["observed_at"] = (f.now + timedelta(hours=1)).isoformat()
    elif loss == "overlong":
        f.health["expires_at"] = (f.now + timedelta(hours=1)).isoformat()
    elif loss == "offline":
        f.health_status = 503
    elif loss == "resume":
        f.engine.pause()
        f.engine.resume()
    elif loss == "new_agent":
        f.engine = AutonomyEngine(
            client=None, mcp_manager=None, model_name="", base_tools=[]
        )
        client._transport.app.state.autonomy_engine = f.engine
    elif loss == "upgrade":
        # Recreate the pre-upgrade schema with real submitted and pending rows.
        await pool.execute("ALTER TABLE camera_alert_visits DROP COLUMN source")
        await pool.execute("ALTER TABLE camera_alerts DROP COLUMN control_revision")
        await registry.ensure_schema()
        await registry.ensure_schema()

    await camera_delivery._hint(f.uid, claimed[f.uid], f.engine)
    await dispatch(f)
    await assert_blocked(client, f, house, room["delivery_id"])
    await client.delete(f.public + "/" + room["delivery_id"], headers=f.kiosk)
    assert not await pool.fetchval(
        "SELECT count(*) FROM camera_alerts WHERE posted_at IS NOT NULL"
    )
    f.now = START.replace(hour=13, minute=0)
    await dispatch(f)
    await assert_blocked(client, f, house, room["delivery_id"])
    assert await pool.fetchval("SELECT count(*) FROM camera_alert_submissions") == 2


async def test_replacement_cannot_adopt_old_visit_or_mix_digest_members(
    client, fake, pool
):
    f = fake
    old = change(f, object_row(f.now, label="animal"))
    await poll(f)
    f.runs["entry"] = key()
    # Even a new matching detail cannot rewrite the origin of a known visit.
    change(f, object_row(f.now), visit=old["visit_id"], revision=2)
    fresh = change(f, object_row(f.now, label="animal"))
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await items(client, f, True)
    f.now = START.replace(hour=13, minute=0)
    await dispatch(f)
    (digest,) = await items(client, f)
    assert digest["visit_id"] == fresh["visit_id"] and digest["count"] == 1
    assert len(f.hints) == 1
    assert (
        await pool.fetchval(
            "SELECT count(*) FROM camera_alerts WHERE submitted_at IS NOT NULL"
        )
        == 1
    )


def proposal(f, *rules, quiet=None):
    return dict(
        BASE,
        expected=2,
        action="preview",
        settings=dict(SETTINGS, rules=rules, quiet_hours=quiet),
        sample={"at": f.now.isoformat(), "rule": rules[0]["id"]},
    )


async def save_preview(client, f, edit):
    preview = await client.post(APP, headers=f.auth, json=edit)
    assert preview.status_code == 200, preview.text
    result = preview.json()
    save = dict(edit, action="save", review=result["review"])
    assert (await client.post(APP, headers=f.auth, json=save)).status_code == 200
    return result


@pytest.mark.parametrize(
    "missing",
    [
        "zone",
        "line",
        "dwell",
        "identity",
        "sensor",
        "sound",
        "object",
        "contact",
        "offline",
    ],
)
async def test_unavailable_fact_in_other_rule_blocks_entire_pin(
    client, fake, pool, monkeypatch, missing
):
    f = fake
    f.worker["policy_facts"]["recognition"] = False
    # A timer for a different class or zone cannot verify the requested one.
    f.worker["policy_facts"]["zones"]["path"]["animal"] = [3]
    f.worker["policy_facts"]["zones"]["porch"]["person"] = [3, 10]
    condition = {
        "zone": {"event": "entry"},
        "line": {"line": "walk"},
        "dwell": {"dwell_s": 3},
        "identity": {"identity": "known"},
        "sensor": {"class": "doorbell"},
        "sound": {"class": "bark"},
        "object": {"class": "package"},
        "contact": {"contact": "on"},
        "offline": {},
    }[missing]
    zone = {"zone": "unknown", "dwell": "path"}.get(missing)
    guard = dict(
        RULE,
        id="hold",
        rank=10,
        zone=zone,
        action={"kind": "ignore"},
        when=ENTRY["when"] | condition,
    )
    if missing == "offline":
        f.health_status = 503
    result = await save_preview(client, f, proposal(f, ENTRY, guard))
    assert result["unsupported"] == (
        None if missing == "offline" else {"hold": missing}
    )
    assert "policy_facts" not in str(result) and "porch" not in str(result)
    assert await pool.fetchval("SELECT fact_key IS NULL FROM camera_policies")
    f.health_status = 200
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", '{"entry":3}')
    change(f, object_row(f.now))
    await poll(f)
    await dispatch(f)
    assert not await pool.fetchval("SELECT count(*) FROM camera_alerts")
    assert (
        not f.hints and not await items(client, f) and not await items(client, f, True)
    )


async def test_exact_timer_preview_and_changed_worker_before_save(client, fake, pool):
    f = fake
    rule = dict(
        RULE, zone="path", when={"class": "person", "modes": ["home"], "dwell_s": 3}
    )
    edit = proposal(f, rule)
    before = (await client.post(APP, headers=f.auth, json=edit)).json()
    assert before["unsupported"] == {"door": "dwell"}
    home = before["cases"][0]["after"]
    assert (
        home["outcome"] == "notify"
        and home["effective"] == "history"
        and home["facts_blocked"]
    )
    f.worker["policy_facts"]["zones"]["path"]["person"] = [2, 3]
    stale = dict(edit, action="save", review=before["review"])
    assert (await client.post(APP, headers=f.auth, json=stale)).status_code == 409
    after = (await client.post(APP, headers=f.auth, json=edit)).json()
    assert after["unsupported"] == {}
    assert after["cases"][0]["after"]["effective"] == "notify"
    assert after["cases"][1]["after"]["effective"] == "history"
    f.health_status = 503
    stale["review"] = after["review"]
    assert (await client.post(APP, headers=f.auth, json=stale)).status_code == 409
    assert await pool.fetchval("SELECT revision FROM camera_policies") == 2


@pytest.mark.skipif(
    not os.getenv("HAVEN_CAMERA_TEST_FEED"), reason="requires generated pilot feed"
)
@pytest.mark.parametrize(
    "case",
    [
        "home",
        "away",
        "unresolved",
        "quiet",
        "default_quiet",
        "degraded",
        "revoke",
        "shadow",
        "replay",
        "late_identity",
    ],
)
async def test_generated_pilot_policy(client, fake, pool, ha, monkeypatch, case):
    """Replay private API responses from camera/tests/policy_feed.py at their original clock."""
    f = fake
    feeds = json.loads(Path(os.environ["HAVEN_CAMERA_TEST_FEED"]).read_text())
    run = feeds["degraded" if case == "degraded" else "healthy"]
    f.health = run["health"]
    f.now = datetime.fromisoformat(f.health["observed_at"])
    f.engine.camera_resume_at = f.now - timedelta(seconds=20)
    detail = run["detail"]
    vid = detail["visit_id"]
    f.details[vid] = detail
    f.events = [e for e in run["changes"]["items"] if e["visit_id"] == vid]
    assert f.events[-1] == detail["notice"]
    assert any(
        fact["kind"] == "dwell" and fact["zone"] == "path" and fact["threshold_s"] == 3
        for row in detail["observations"]
        for fact in row["spatial"]
    )
    assert f.health["cameras"]["entry"]["status"] == "running"
    if case in ("shadow", "replay"):
        f.health["mode"] = case
    if case == "degraded":
        assert f.health["status"] == "degraded"
        assert f.health["cameras"]["entry"]["audio"]["flag"] == "silence"
    entity = "binary_sensor.occupied"
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_PRESENCE", entity)
    ha.states[entity] = {
        "entity_id": entity,
        "state": "off" if case == "away" else "on",
        "last_reported": f.now.isoformat(),
    }
    await registry.set_people(f.uid, "read")
    when = {"class": "person", "modes": ["home"], "dwell_s": 3}
    if case != "degraded":
        when["identity"] = "unresolved" if case == "unresolved" else "known"
    window = {
        "start": f.now.strftime("%H:%M"),
        "end": (f.now + timedelta(hours=1)).strftime("%H:%M"),
    }
    if case == "default_quiet":
        monkeypatch.setattr(config, "AUTONOMY_DEFAULT_QUIET_START", window["start"])
        monkeypatch.setattr(config, "AUTONOMY_DEFAULT_QUIET_END", window["end"])
    edit = proposal(
        f, dict(RULE, zone="path", when=when), quiet=window if case == "quiet" else None
    )
    preview = await save_preview(client, f, edit)
    assert preview["unsupported"] == {}
    home, away = (row["after"] for row in preview["cases"][:2])
    assert away["effective"] == "history"
    assert home["effective"] == (
        "history" if case in ("quiet", "default_quiet") else "notify"
    )
    # Consent is retained but the old pin cannot activate this reviewed save.
    await poll(f)
    await dispatch(f)
    assert not f.hints and not await pool.fetchval("SELECT count(*) FROM camera_alerts")
    monkeypatch.setattr(config, "AUTONOMY_CAMERA_ALERTS", '{"entry":3}')
    if case == "late_identity":
        # Simulate one earlier poll before the scripted matcher returned.
        prior = f.events[-2]
        rows = [
            dict(row, decision_id=None, decision=None)
            for row in detail["observations"]
            if row["observed_at"] <= prior["observed_at"]
        ]
        assert any(row["spatial"] for row in rows)
        f.details[vid] = dict(
            detail, notice=prior, observations=rows, revision=prior["revision"]
        )
        last = f.events.pop()
        await pool.execute("UPDATE camera_alert_cursor SET event_id=NULL")
        await poll(f)
        assert (
            await pool.fetchval("SELECT revision FROM camera_alert_visits")
            == prior["revision"]
        )
        assert not await pool.fetchval("SELECT count(*) FROM camera_alerts")
        f.details[vid] = detail
        f.events.append(last)
    for _ in range(2):
        await pool.execute("UPDATE camera_alert_cursor SET event_id=NULL")
        await poll(f)
        await dispatch(f)
    if case not in ("home", "revoke", "late_identity"):
        assert (
            not f.hints
            and not await items(client, f)
            and not await items(client, f, True)
        )
        assert not await pool.fetchval("SELECT count(*) FROM camera_alerts")
        assert not await pool.fetchval("SELECT count(*) FROM camera_alert_submissions")
        return
    (phone,) = await items(client, f)
    (room,) = await items(client, f, True)
    assert phone["visit_id"] == vid and phone["outcome"] == home["effective"]
    assert "person_id" not in phone and "decision" not in phone
    assert room["message"] == "Camera activity"
    assert set(room) == {"message", "observed_at", "expires_at", "delivery_id", "id"}
    assert (
        await client.get(
            f.public + "/" + room["delivery_id"] + "/frame", headers=f.kiosk
        )
    ).status_code == 410
    assert f.hints == [{"type": "camera_hint"}]
    assert await pool.fetchval("SELECT count(*) FROM camera_alert_submissions") == 2
    if case == "revoke":
        await registry.revoke(f.uid)
        assert (await client.get(PHONE, headers=f.auth)).status_code == 401
        await registry.assign_display(f.room, "hall", [], [])
        assert (await client.get(f.public, headers=f.kiosk)).status_code == 409
    else:
        f.health = feeds["legacy"]
        f.now = datetime.fromisoformat(f.health["observed_at"])
        assert f.now < datetime.fromisoformat(room["expires_at"])
        assert not await items(client, f) and not await items(client, f, True)
    await dispatch(f)
    assert len(f.hints) == 1
