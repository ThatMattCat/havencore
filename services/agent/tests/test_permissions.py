"""Dashboard edits, real paired reads, isolated PostgreSQL and simulated Home Assistant."""
import asyncio
from uuid import uuid4

from selene_agent.api import permissions
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_display_streams import cameras, GATE, STILL, TOKEN  # noqa: F401
from tests.test_displays import DISPLAY, display
from tests.test_pairing import client, ME  # noqa: F401
from tests.test_rooms import ha, LAMP, pair  # noqa: F401

BASE = "/api/permissions"
HEADERS = {"Origin": "https://agent", "X-HavenCore-Dashboard": "permissions"}


async def load(client):
    client._transport.app.app.include_router(permissions.router, prefix="/api")
    response = await client.get(BASE, headers=HEADERS)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def role(state, name):
    return next(r for r in state["roles"] if r["name"] == name)


def access(state, uid, name=None, **updates):
    config = next(r for r in state["devices"] if r["id"] == str(uid))["access"]
    if name:
        chosen = role(state, name)
        config = dict(config, role_id=chosen["id"], grants=chosen["grants"])
    return config | updates


async def write(client, state, path, method="PUT", status=200, **changes):
    result = await client.request(method, BASE + path, headers=HEADERS,
                                  json=dict(revision=state["revision"], **changes))
    assert result.status_code == status, result.text
    return result.json()


async def test_origin_no_credentials_and_roles_survive_restart(client, pool):
    uid, auth = await pair(client)
    await pool.execute("UPDATE paired_devices SET reminder_endpoint='private-topic'")
    state = await load(client)
    assert [r["name"] for r in state["roles"]] == [
        "Owner", "Administrator", "Adult", "Child", "Guest", "Read Only", "Kiosk", "Custom"]
    assert "private-topic" not in str(state) and auth["Authorization"].split()[1] not in str(state)
    for headers in ({}, HEADERS | auth, HEADERS | {"Origin": "https://other"},
                    HEADERS | {"Sec-Fetch-Site": "cross-site"}, {"X-HavenCore-Dashboard": "permissions"}):
        assert (await client.post(BASE + "/invite", headers=headers)).status_code == 403
    assert (await client.get(BASE)).status_code == 403
    code = (await client.post(BASE + "/invite", headers=HEADERS)).json()["code"]
    assert await registry.claim(code, "Phone")
    assert not await registry.claim(code, "Phone")
    state = (await client.get(BASE, headers=HEADERS)).json()
    basic = dict(name="Weekend", display=False, grants=["reminders"])
    state = await write(client, state, "/roles", "POST", 201, role=basic)
    await write(client, state, "/roles", "POST", 409, role=basic | {"name": " WEEKEND "})
    for grants in (["memory_manage"], ["automation_decide"], ["tiles"], ["unknown"]):
        await write(client, state, "/roles", "POST", 422, role=basic | dict(grants=grants))
    state = await write(client, state, "/roles/" + role(state, "Owner")["id"], "DELETE")
    await registry.ensure_schema()
    assert (await client.get(BASE, headers=HEADERS)).json() == state
    assert len(state["roles"]) == 8 and role(state, "Weekend")


async def test_phone_scope_enforcement_and_linked_changes(client, pool):
    uid, auth = await pair(client)
    other, auth2 = await pair(client)
    state = await load(client)
    for target in (uid, other):
        rights = access(state, target, "Owner", home_entities=[LAMP], cameras=[GATE], area_id="k",
                        audio_targets=[str(other if target == uid else uid)],
                        speakers=["media_player.study=192.0.2.1"])
        state = await write(client, state, f"/devices/{target}", access=rights)
    assert len((await client.get(ME, headers=auth)).json()["scopes"]) == 15
    assert await registry.can_control(uid, LAMP)
    assert await registry.can_play(uid, "media_player.study", "192.0.2.1")
    await pool.execute("UPDATE paired_devices SET reminder_endpoint='private-topic'")
    await pool.execute("INSERT INTO automation_reviews VALUES ($1,$2,$3,'v',NULL,now())",
                       uuid4(), uid, uuid4())
    key = "/roles/" + role(state, "Owner")["id"]
    prior = state
    state = await write(client, state, key, role=dict(name="Restricted", display=False, grants=["home_read"]))
    assert not await pool.fetchval("SELECT count(*) FROM automation_reviews")
    assert not await pool.fetchval("SELECT count(reminder_endpoint) FROM paired_devices")
    for headers in (auth, auth2):
        assert (await client.get(ME, headers=headers)).json()["scopes"] == ["identity", "home_read"]
        assert (await client.get(ME.replace("/me", "/reminders"), headers=headers)).status_code == 403
    assert not await registry.can_control(uid, LAMP)
    assert not await registry.can_play(uid, "media_player.study", "192.0.2.1")
    assert not access(state, uid)["audio_targets"]
    await write(client, prior, key, "DELETE", 409)
    state = await write(client, state, key, "DELETE")
    assert access(state, uid)["role_id"] is None and "home_read" in access(state, uid)["grants"]
    await registry.set_home(uid, [LAMP])
    await write(client, state, f"/devices/{uid}", status=409, access=access(state, uid, "Guest"))
    assert await registry.can_control(uid, LAMP)


async def test_atomic_edits_duplicate_labels_and_revoke(client, pool):
    uid, auth = await pair(client)
    other, auth2 = await pair(client)
    state = await load(client)
    path = f"/devices/{uid}"
    for changes in (dict(speakers=["media_player.test=127.0.0.1"]), dict(home_entities=["lock.test"]),
                    dict(audio_targets=[str(uid)]), dict(cameras=["camera.*"]), dict(grants=["home_read"])):
        await write(client, state, path, status=422, access=access(state, uid, "Owner", **changes))
    assert (await client.get(BASE, headers=HEADERS)).json() == state
    results = await asyncio.gather(*(client.put(BASE + path, headers=HEADERS, json={
        "revision": state["revision"], "access": access(state, uid, name)
    }) for name in ("Adult", "Guest")))
    assert sorted(r.status_code for r in results) == [200, 409]
    state = next(r.json() for r in results if r.status_code == 200)
    await registry.set_memory(uid, "manage")
    state = (await client.get(BASE, headers=HEADERS)).json()
    assert access(state, uid)["role_id"] is None
    await write(client, state, path + "/revoke", "POST")
    assert (await client.get(ME, headers=auth)).status_code == 401
    assert (await client.get(ME, headers=auth2)).status_code == 200


async def test_kiosk_exact_grants_and_offline_reductions(client, cameras):
    phone, _ = await pair(client)
    uid, auth = await display(client)
    path = f"/devices/{uid}"
    state = await load(client)
    catalog = await client.get(BASE + "/catalog", headers=HEADERS)
    assert catalog.status_code == 200 and TOKEN not in catalog.text
    editor = await registry.open_editor(uid)
    state = (await client.get(BASE, headers=HEADERS)).json()
    assert editor
    await write(client, state, path, status=422, access=access(state, phone, "Owner"))
    rules = [dict(kind="doorbell", source="automation.daily", message="Door", camera=GATE)]
    config = access(state, uid, "Kiosk", manager=str(phone), area_id="d", alerts=rules,
                    tiles={LAMP: ["power"], GATE: ["stream"]})
    await write(client, state, path, status=422, access=config)
    await write(client, state, path, status=422, access=config | {"tiles": {STILL: ["stream"]}},
                confirm_streams=[STILL])
    state = await write(client, state, path, access=config, confirm_streams=[GATE])
    assert not cameras.started and not cameras.calls
    assert not await registry.editor_active(uid, editor["editor"])
    assert (await registry.manager(uid))["owner_id"] == phone
    assert (await client.get(ME, headers=auth)).json()["scopes"] == ["identity", "display"]
    view = (await client.get(DISPLAY, headers=auth)).json()
    assert view["alert_camera"] and view["entities"][0]["actions"] == ["power"]
    assert view["entities"][1]["stream_since_revision"] == 1
    camera = view["dashboard"]["tiles"][1]
    state = await write(client, state, path, access=config | {"tiles": {GATE: ["stream"]}})
    view = (await client.get(DISPLAY, headers=auth)).json()
    assert view["dashboard"]["tiles"] == [camera] and view["entities"][0]["stream_since_revision"] == 1
    cameras.fail = True
    key = "/roles/" + role(state, "Kiosk")["id"]
    state = await write(client, state, key, role=dict(name="Hall", display=True, grants=["tiles", "alerts"]))
    assert not access(state, uid)["tiles"] and not access(state, uid)["alerts"][0]["camera"]
    assert not await registry.manager(uid)
    assert not await registry.set_manager(uid, phone)
    cameras.fail = False
    view = (await client.get(DISPLAY, headers=auth)).json()
    assert view["entities"] == [] and view["alerts"] and not view["alert_camera"]


async def test_legacy_display_does_not_migrate_on_unrelated_change(client, ha):
    uid, auth = await display(client)
    phone, _ = await pair(client)
    await registry.assign_display(uid, "d", [LAMP], [LAMP])
    await registry.set_manager(uid, phone)
    state = await load(client)
    grant = await registry.manager(uid)
    state = await write(client, state, f"/devices/{uid}", access=access(state, uid, "Kiosk"))
    assert await registry.manager(uid) == grant
    assert (await client.get(DISPLAY, headers=auth)).json()["revision"] == 0
    state = await write(client, state, f"/devices/{phone}", access=access(state, phone, "Guest"))
    assert not await registry.manager(uid)
    await write(client, state, f"/devices/{uid}", status=422, access=access(state, uid, manager=str(phone)))

async def test_kiosk_editor_cancel_and_room_reset(client, ha):
    uid, auth = await display(client)
    phone, _ = await pair(client)
    await registry.assign_display(uid, "d", [LAMP], [LAMP], [("security", "automation.daily", "Door")])
    await registry.set_manager(uid, phone)
    path = f"/devices/{uid}"
    state = await load(client)
    session = await registry.open_editor(uid)
    state = (await client.get(BASE, headers=HEADERS)).json()
    assert next(d["editing"] for d in state["devices"] if d["id"] == str(uid))
    state = await write(client, state, path + "/editor", "DELETE")
    assert not await registry.editor_active(uid, session["editor"])
    await write(client, state, path, status=422, access=access(state, uid, area_id=None))
    clean = access(state, uid, area_id=None, manager=None, alerts=[], tiles={})
    state = await write(client, state, path, access=clean)
    assert not await registry.manager(uid)
    assert (await client.get(DISPLAY, headers=auth)).status_code == 403
    state = await write(client, state, path, access=access(state, uid, area_id="k", tiles={LAMP: []}))
    view = (await client.get(DISPLAY, headers=auth)).json()
    assert not view["alerts"] and not view["management"] and view["area_id"] == "k"
    assert not view["entities"][0]["actions"]


async def test_kiosk_policy_blocks_tablet_regrant(client, ha):
    from tests.test_publication import owner, SAVE, tile
    uid, auth = await display(client)
    path = f"/devices/{uid}"
    state = await load(client)
    state = await write(client, state, "/roles", "POST", 201,
                        role=dict(name="View", display=True, grants=["tiles"]))
    config = access(state, uid, "View", area_id="d", tiles={LAMP: []})
    state = await write(client, state, path, access=config)
    view = (await client.get(DISPLAY, headers=auth)).json()
    request = dict(area_id="d", assignment=view["assignment"], revision=view["revision"],
                   dashboard=dict(tiles=[tile(LAMP, actions=["power"])]))
    assert (await client.post(SAVE, headers=await owner(uid, auth), json=request)).status_code == 409
    assert not (await client.get(DISPLAY, headers=auth)).json()["entities"][0]["actions"]


async def test_kiosk_assistant_announcements_are_opt_in(client, ha):
    uid, _ = await display(client)
    await registry.assign_display(uid, "d", [LAMP], [LAMP])
    state = await load(client)
    assert state["kiosk_optional"] == ["audio_receive", "audio_assistant"]
    assert "audio_assistant" not in role(state, "Kiosk")["grants"]
    grants = access(state, uid)["grants"]
    assert "audio_assistant" not in grants and "audio_receive" not in grants
    await write(client, state, f"/devices/{uid}", status=422,
                access=access(state, uid, grants=grants + ["audio_assistant"]))
    state = await write(client, state, f"/devices/{uid}",
                        access=access(state, uid, grants=grants + ["audio_receive", "audio_assistant"]))
    assert [d.pairing_id for d in await registry.assistant_displays()] == [uid]
    assert "audio_assistant" in access(state, uid)["grants"]
    # The saved Kiosk role does not include the grant, so choosing it withdraws it.
    state = await write(client, state, f"/devices/{uid}", access=access(state, uid, "Kiosk"))
    assert await registry.assistant_displays() == []

