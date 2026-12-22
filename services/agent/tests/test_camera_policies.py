"""Real registry transactions with synthetic cameras, recipients and dry runs."""

# ruff: noqa: F811
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from fastapi import FastAPI
from selene_agent.api import camera_rules, camera_setup, pairing
from selene_agent.autonomy.camera_policy import PolicyFacts
from selene_agent.utils import camera_alerts
from selene_agent.utils.device_registry import device_registry as registry

from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_rooms import pair

WEB = "/api/camera-rules"
APP = "/api/companion/pairing/camera-rules"
ADMIN = {"Origin": "https://agent", "X-HavenCore-Dashboard": "camera-rules"}
RULE = {
    "id": "door",
    "camera": "entry",
    "when": {"class": "person"},
    "action": {"kind": "notify"},
}
SETTINGS = {
    "delivery": "dry_run",
    "schema_version": 1,
    "timezone": "UTC",
    "quiet_hours": {"start": "22:00", "end": "07:00"},
    "rules": [
        RULE,
        dict(RULE, id="urgent", action={"kind": "notify", "priority": "high"}),
    ],
}
BASE = {"schema_version": 1, "camera": "entry", "expected": 0}
EDIT = dict(
    BASE,
    action="preview",
    settings=SETTINGS,
    sample={"rule": "door", "at": "2030-01-02T22:00:00Z"},
)


@pytest.fixture
async def client(pool, monkeypatch):
    app = FastAPI()
    app.include_router(camera_rules.router, prefix="/api")
    app.include_router(pairing.router, prefix="/api")

    async def catalog():
        return {"cameras": [{"id": "entry"}, {"id": "other"}]}

    monkeypatch.setattr(camera_setup, "setup_request", catalog)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://agent"
    ) as c:
        yield c


async def load(c, headers=ADMIN):
    r = await c.get(
        (WEB if headers == ADMIN else APP) + "?camera=entry", headers=headers
    )
    assert r.status_code == 200
    assert "no-store" in r.headers["cache-control"]
    return r.json()


async def reviewed(c, change, headers=ADMIN):
    r = await c.post(WEB if headers == ADMIN else APP, headers=headers, json=change)
    assert r.status_code == 200, r.text
    return dict(change, action="save", review=r.json()["review"])


async def prepare(c):
    (uid, auth), (other, guest), (room, kiosk) = (
        await pair(c),
        await pair(c),
        await display(c),
    )
    await registry.set_visits(uid, ["entry"], [], [])
    await registry.set_visits(other, ["entry"], [], [])
    await registry.set_camera_config(uid, ["entry"])
    await registry.assign_display(room, "den", [], [])
    options = (await load(c))["options"]
    assert len(options) == 4 and not any(
        o["selected"] or o["opted_in"] for o in options
    )
    targets = [o["target"] for o in options if o["target"]["pairing_id"] != str(other)]
    return uid, auth, guest, room, kiosk, dict(EDIT, targets=targets)


@pytest.fixture(autouse=True)
def available(monkeypatch):
    facts = PolicyFacts(
        objects=("person", "animal", "vehicle"),
        zones={"yard": {"animal": (5,)}, "driveway": {"vehicle": (90,)}},
        lines=("door",),
        sounds=("knock",),
        ha=("contact",),
        recognition=True,
    )
    worker = SimpleNamespace(policy_facts=facts)
    health = SimpleNamespace(cameras={"entry": worker, "other": worker})
    monkeypatch.setattr(camera_alerts, "current_health", AsyncMock(return_value=health))
    return worker


async def test_compare_synthetic_conflicts_missing_and_quiet_boundary(client, pool):
    r = await client.post(WEB, headers=ADMIN, json=dict(EDIT, targets=[]))
    assert r.status_code == 200, r.text
    rows = {row["case"]: row for row in r.json()["cases"]}
    assert rows["home"]["before"]["effective"] == "history"
    for case in ("home", "sleeping", "away"):
        after = rows[case]["after"]
        assert after["quiet"] and after["effective"] == "history"
        assert after["outcome"] == "priority" and after["rule_id"] == "urgent"
        assert after["checks"][1]["reason"] == "lower_urgency"
    for case in ("missing", "conflict", "stale"):
        after = rows[case]["after"]
        assert after["household"]["presence"] == case
        assert after["household"]["mode"] == "unknown"
        assert after["reason"] == "default"
    edit = dict(EDIT, targets=[], sample={"at": "2030-01-02T07:00:00Z"})
    morning = await client.post(WEB, headers=ADMIN, json=edit)
    assert morning.json()["cases"][0]["after"]["effective"] == "priority"
    assert not await pool.fetchval("SELECT count(*) FROM camera_policies")
    assert not await pool.fetchval("SELECT count(*) FROM camera_policy_targets")


async def test_dashboard_and_phone_authority_consent_and_removal(client, pool):
    uid, auth, guest, room, kiosk, edit = await prepare(client)
    for headers in ({}, auth, ADMIN | auth, ADMIN | {"Origin": "https://other"}):
        assert (await client.post(WEB, headers=headers, json=edit)).status_code == 403
    assert (await client.get(APP + "/access", headers=kiosk)).status_code == 403
    assert (await client.get(APP + "/access", headers=ADMIN | auth)).status_code == 403
    assert (
        await client.get("http://agent" + APP + "/access", headers=auth)
    ).status_code == 403
    assert (await client.get(APP + "?camera=entry", headers=auth)).status_code == 403
    saved = await reviewed(client, edit)
    assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 200
    await registry.ensure_schema()
    assert (await client.get(APP + "/access", headers=auth)).json() == {
        "schema_version": 1,
        "edit": ["entry"],
        "receive": ["entry"],
    }
    data = await load(client, auth)
    assert (
        data["opted_in"] is False
        and "options" not in data
        and str(room) not in str(data)
    )
    assert (await client.get(APP + "?camera=other", headers=auth)).status_code == 403
    assert (await client.post(APP, headers=auth, json=saved)).status_code == 403
    yes = dict(BASE, expected=1, action="consent", opted_in=True)
    assert (await client.post(APP, headers=guest, json=yes)).status_code == 403
    assert (await client.post(APP, headers=auth, json=yes)).status_code == 200
    assert (await client.post(APP, headers=auth, json=yes)).status_code == 409
    assert (await load(client, auth))["opted_in"]
    update = await reviewed(
        client, dict(EDIT, expected=2, settings=dict(SETTINGS, rules=[RULE])), auth
    )
    assert (await client.post(APP, headers=auth, json=update)).status_code == 200
    data = await load(client)
    assert data["revision"] == 3 and len(data["settings"]["rules"]) == 1
    assert sum(o["opted_in"] for o in data["options"]) == 1
    await registry.set_camera_config(uid, [])
    consent_only = await load(client, auth)
    assert consent_only == {
        "schema_version": 1,
        "camera": "entry",
        "revision": 3,
        "opted_in": True,
    }
    assert (
        await client.post(APP, headers=auth, json=dict(EDIT, expected=3))
    ).status_code == 403
    assert (
        await client.post(APP, headers=auth, json=dict(yes, expected=3, opted_in=False))
    ).status_code == 200
    assert not (await load(client, auth))["opted_in"]
    await registry.set_visits(uid, [], [], [])
    await registry.set_visits(uid, ["entry"], [], [])
    await registry.set_camera_config(uid, ["entry"])
    assert (await client.get(APP + "?camera=entry", headers=auth)).status_code == 403


@pytest.mark.parametrize(
    "change", ["phone", "assignment", "visit", "tamper", "expired"]
)
async def test_stale_destinations_and_reviews(client, monkeypatch, change):
    uid, _auth, _guest, room, _kiosk, edit = await prepare(client)
    saved = await reviewed(client, edit)
    if change == "phone":
        await registry.revoke(uid)
    elif change == "assignment":
        await registry.assign_display(room, "den", [], [])
    elif change == "visit":
        await registry.set_visits(uid, [], [], [])
    elif change == "tamper":
        saved["targets"] = []
    else:
        monkeypatch.setattr(
            camera_rules.time, "time", lambda: int(saved["review"][:10]) + 300
        )
    assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 409
    assert (await load(client))["revision"] == 0


async def test_two_reviewed_saves_race_and_revoke(client):
    uid, auth, _guest, _room, _kiosk, edit = await prepare(client)
    save = await reviewed(client, edit)
    replies = await asyncio.gather(
        *(client.post(WEB, headers=ADMIN, json=save) for _ in range(2))
    )
    assert sorted(r.status_code for r in replies) == [200, 409]
    update = await reviewed(client, dict(EDIT, expected=1), auth)
    await registry.revoke(uid)
    assert (await client.post(APP, headers=auth, json=update)).status_code == 401
    assert all(
        o["target"]["pairing_id"] != str(uid) for o in (await load(client))["options"]
    )


async def test_invalid_and_cross_camera_inputs(client):
    for policy in (
        dict(SETTINGS, delivery="live"),
        dict(SETTINGS, rules=[RULE, RULE]),
        dict(SETTINGS, rules=[dict(RULE, camera="other")]),
        dict(SETTINGS, quiet_hours={"start": "12:00", "end": "12:00"}),
    ):
        r = await client.post(
            WEB, headers=ADMIN, json=dict(EDIT, targets=[], settings=policy)
        )
        assert r.status_code == 422 and "door" not in r.text
    assert (await client.post(WEB, headers=ADMIN, json=EDIT)).status_code == 422
    assert (
        await client.post(WEB, headers=ADMIN, content=b"x" * 262145)
    ).status_code == 413


async def test_explicit_invitation_removed_and_readded_does_not_reactivate(client):
    uid, auth, _, room, _, edit = await prepare(client)
    saved = await reviewed(client, edit)
    assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 200
    consent = dict(BASE, expected=1, action="consent", opted_in=True)
    assert (await client.post(APP, headers=auth, json=consent)).status_code == 200
    for rev, targets in ((2, edit["targets"]), (3, []), (4, edit["targets"])):
        saved = await reviewed(client, dict(edit, expected=rev, targets=targets))
        assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 200
        if rev == 2:
            assert (await load(client, auth))["opted_in"]
        if rev == 3:
            assert (
                await client.get(APP + "?camera=entry", headers=auth)
            ).status_code == 403
    assert not (await load(client, auth))["opted_in"]
    assert await registry.assign_display(room, "hall", [], [])
    assert not any(
        o["selected"]
        for o in (await load(client))["options"]
        if o["target"]["kind"] == "room"
    )
    await registry.revoke(uid)
    assert not any(o["selected"] for o in (await load(client))["options"])


@pytest.mark.parametrize(
    ("label", "conditions", "zone"),
    [
        ("knock", {}, None),
        (
            "person",
            {
                "identity": "known",
                "count": 1,
                "direction": "negative_to_positive",
                "line": "door",
            },
            None,
        ),
        ("animal", {"event": "entry"}, "yard"),
        ("vehicle", {"dwell_s": 90, "contact": "conflict"}, "driveway"),
    ],
)
async def test_probe_matches_supplied_conditions_and_saved_policy(
    client, label, conditions, zone
):
    rule = dict(RULE, when={"class": label, **conditions}, zone=zone)
    edit = dict(
        EDIT,
        targets=[],
        settings=dict(SETTINGS, rules=[rule], quiet_hours=None),
        sample={"at": "2030-01-10T23:00Z", "rule": "door"},
    )
    saved = await reviewed(client, edit)
    assert (await client.post(WEB, headers=ADMIN, json=saved)).status_code == 200
    edit.update(expected=1)
    edit.update(settings=dict(SETTINGS, rules=[dict(rule, action={"kind": "history"})]))
    result = (await client.post(WEB, headers=ADMIN, json=edit)).json()
    case = result["cases"][0]
    assert (
        case["before"]["effective"] == "notify"
        and case["after"]["effective"] == "history"
    )
    assert case["before"]["facts"] == case["after"]["facts"]
