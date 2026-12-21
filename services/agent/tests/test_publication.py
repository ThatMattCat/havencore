import pytest

from tests.test_dashboard import CELL
from tests.test_editor import OPEN, unlocked
from tests.test_displays import DISPLAY, HEAT, LAMP, NEXT, display, setup, add
from tests.test_pairing import client  # noqa: F401
from tests.test_rooms import ha  # noqa: F401
from tests.test_device_registry import pool  # noqa: F401
from selene_agent.utils.device_registry import device_registry as registry

SAVE = DISPLAY + "/dashboard"


async def owner(uid, auth):
    session = await registry.open_editor(uid)
    return auth | {"X-Display-Editor": session["editor"]}


def tile(key, y=0, actions=()):
    return dict(entity_id=key, grids={"1": dict(CELL, y=y)}, actions=list(actions))


async def test_first_publication(client, ha):
    _, auth = await display(client)
    proof = await unlocked(client, auth)
    add(ha, "sensor.a", "5", None)
    tiles = [tile(LAMP), tile("switch.desk", 1), tile("sensor.a", 2)]
    body = dict(area_id="d", assignment=None, revision=0, dashboard=dict(tiles=tiles))
    assert (await client.post(SAVE, headers=auth, json=body)).status_code == 403
    for invalid in ([tile(f"sensor.a{i}", i) for i in range(65)], [tile("light.missing")]):
        assert (await client.post(SAVE, headers=proof, json=body | dict(dashboard=dict(tiles=invalid)))).status_code == 422
    response = await client.post(SAVE, headers=proof, json=body)
    assert response.status_code == 200, response.text
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 409
    assert (await client.delete(OPEN, headers=proof)).status_code == 204
    del ha.states["sensor.a"]
    data = (await client.get(DISPLAY, headers=auth)).json()
    assert [e["entity_id"] for e in data["entities"]] == [t["entity_id"] for t in tiles]
    assert [r.get("area_id") for r in data["entities"]] == ["d", "k", None]
    assert data["entities"][-1]["state"] == "unavailable"
    body.update(assignment=data["assignment"], revision=1)
    tiles[0]["label"] = "Table"
    assert (await client.post(SAVE, headers=auth, json=body)).status_code == 200
    body.update(revision=2)
    tiles[0]["actions"] = ["power"]
    assert (await client.post(SAVE, headers=auth, json=body)).status_code == 403
    tiles.clear()
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 403
    fresh = await unlocked(client, auth)
    assert (await client.post(SAVE, headers=fresh, json=body)).status_code == 200
    assert (await client.get(DISPLAY, headers=auth)).json()["entities"] == []


@pytest.mark.parametrize("key", [LAMP, HEAT])
async def test_migration(client, ha, key):
    uid, auth, cmd = await setup(client, ha)
    proof = await owner(uid, auth)
    if key == HEAT:
        cmd.pop("power")
        cmd.update(entity_id=key, target=21.5)
    action = "target" if key == HEAT else "power"
    body = dict(area_id="d", assignment=cmd["assignment"], revision=0,
                dashboard=dict(tiles=[tile(key, actions=[action])]))
    attrs = ha.states[key]["attributes"]
    attrs["entity_id"] = ["light.other"]
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 422
    del attrs["entity_id"]
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 200
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 409
    cmd.update(revision=1)
    assert len((await client.get(DISPLAY, headers=auth)).json()["entities"]) == 1
    ha.registry["entity"][0 if key == LAMP else -1]["area_id"] = "k"

    def update(raw):
        raw.update(last_updated=NEXT, state="on" if key == LAMP else "heat")
        attrs["temperature"] = 21.5

    ha.update = update
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).json()["outcome"] == "confirmed"
    attrs["entity_id"] = ["light.other"]
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 403
    del attrs["entity_id"]

    async def revoke():
        await registry.revoke(uid)

    ha.preflight = revoke
    cmd.update(expected_updated=NEXT)
    cmd.update(dict(power=False) if key == LAMP else dict(target=21))
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 401
    assert len(ha.calls) == 1


@pytest.mark.parametrize("change", ["relock", "reopen", "legacy"])
async def test_editor_replaced_during_publication(client, ha, monkeypatch, change):
    from selene_agent.api import displays

    uid, auth = await display(client)
    proof = await owner(uid, auth)
    catalog = displays.catalog

    async def rotate(search):
        inventory = await catalog(search)
        if change == "relock":
            assert (await client.delete(OPEN, headers=proof)).status_code == 204
        elif change == "reopen":
            await unlocked(client, auth)
        else:
            await registry.setup_code(uid)
        return inventory

    monkeypatch.setattr(displays, "catalog", rotate)
    body = dict(area_id="d", assignment=None, revision=0, dashboard=dict(tiles=[]))
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 409
    assert (await client.get(DISPLAY, headers=auth)).status_code == 403


async def test_publication_retires_legacy_permissions(client, ha):
    uid, auth, command = await setup(client, ha)
    proof = await owner(uid, auth)
    body = dict(assignment=command["assignment"], area_id="d", revision=0, dashboard=dict(tiles=[]))
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 200
    # A reader that only understands HC-25 must see no grants after migration.
    tablet = await registry.authenticate(auth["Authorization"].split()[1])
    assert not tablet.display_reads and not tablet.display_controls
    assert (await client.get(DISPLAY, headers=auth)).json()["entities"] == []
    assert (await client.post(DISPLAY, headers=auth, json=command)).status_code == 409
    assert (await client.post(DISPLAY, headers=auth, json=command | {"revision": 1})).status_code == 403
    assert not ha.calls


async def test_single_foreign_group_member_is_never_a_direct_target(client, ha):
    uid, auth, command = await setup(client, ha)
    proof = await owner(uid, auth)
    body = dict(assignment=command["assignment"], area_id="d", revision=0,
                dashboard=dict(tiles=[tile(LAMP, actions=["power"])]))
    attrs = ha.states[LAMP]["attributes"]
    attrs["group_members"] = ["light.other"]
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 422
    # A standalone entity may report itself as the only member.
    attrs["group_members"] = [LAMP]
    assert (await client.post(SAVE, headers=proof, json=body)).status_code == 200
    attrs["group_members"] = ["light.other"]
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["state"] == "unavailable" and not row["controllable"]
    assert (await client.post(DISPLAY, headers=auth, json=command | {"revision": 1})).status_code == 403
    assert not ha.calls
