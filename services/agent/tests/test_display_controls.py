"""Published kiosk controls use exact grants and independently verified HA state."""
import pytest

from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import DISPLAY, FIRST, LAMP, NEXT, add, display, setup
from tests.test_editor import CAT
from tests.test_pairing import client  # noqa: F401
from tests.test_publication import SAVE, owner, tile
from tests.test_rooms import ha  # noqa: F401

FAN = "fan.bedroom"
SWITCH = "switch.porch"


async def publish(client, ha, key, *actions):
    uid, auth = await display(client)
    proof = await owner(uid, auth)
    add(ha, FAN, "on", "k", supported_features=49, percentage=33, percentage_step=100 / 3)
    add(ha, SWITCH, "off", None)
    ha.states[LAMP].update(state="on", last_updated=FIRST)
    ha.states[LAMP]["attributes"]["brightness"] = 128
    body = dict(assignment=None, area_id="d", revision=0, dashboard=dict(tiles=[tile(key, actions=actions)]))
    result = await client.post(SAVE, headers=proof, json=body)
    assert result.status_code == 200, result.text
    return uid, auth, dict(assignment=result.json()["assignment"], revision=1, entity_id=key, expected_updated=FIRST)


@pytest.mark.parametrize("key,action,value,service,extra", [
    (SWITCH, "power", True, "switch/turn_on", {}),
    (FAN, "power", False, "fan/turn_off", {}),
    (FAN, "speed", 66, "fan/set_percentage", {"percentage": 66}),
    (LAMP, "brightness", 80, "light/turn_on", {"brightness_pct": 80}),
])
async def test_independent_actions_and_delayed_readback(client, ha, key, action, value, service, extra):
    _, auth, cmd = await publish(client, ha, key, action)
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["actions"] == [action] and row["controllable"]
    if key == FAN:
        assert row["speed"] == 33 and row["area_id"] == "k"
    for other in ({"power": False}, {"speed": 100}, {"brightness": 1}):
        if action not in other:
            expected = 403 if ("power" in other or key == FAN and "speed" in other) else 422
            assert (await client.post(DISPLAY, headers=auth, json=cmd | other)).status_code == expected
    request = cmd | {action: value}
    assert (await client.post(DISPLAY, headers=auth, json=request | dict(revision=0))).status_code == 409
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(entity_id="switch.desk", power=False))).status_code == 403
    assert not ha.calls
    reads = []

    def update(raw):
        reads.append(raw["entity_id"])
        raw["state"] = "off" if value is False else "on"
        raw["attributes"].update(percentage=66, brightness=204)
        if len(reads) == 2:
            raw["last_updated"] = NEXT

    ha.update = update
    result = (await client.post(DISPLAY, headers=auth, json=request)).json()
    assert result["outcome"] == "confirmed" and result["entity"]["actions"] == [action]
    assert reads == [key, key]
    assert (await client.post(DISPLAY, headers=auth, json=request)).json()["outcome"] == "changed"
    assert ha.calls == [("/api/services/" + service, dict(entity_id=key, **extra))]


@pytest.mark.parametrize("key,level", [(LAMP, "brightness"), (FAN, "speed")])
async def test_assumed_state_follows_ha_for_lights_and_fans(client, ha, key, level):
    uid, auth = await display(client)
    proof = await owner(uid, auth)
    add(ha, FAN, "off", supported_features=49, percentage_step=100 / 3)
    raw = ha.states[key]
    raw.update(state="off", last_updated=FIRST)
    raw["attributes"]["assumed_state"] = True
    add(ha, SWITCH, "on", assumed_state=True)
    catalog = (await client.post(CAT, headers=proof, json={})).json()["entities"]
    rows = {r["entity_id"]: r for r in catalog}
    assert rows[key]["available"] and rows[key]["actions"] == ["power", level]
    assert not rows[SWITCH]["available"]

    body = dict(assignment=None, area_id="d", revision=0,
                dashboard=dict(tiles=[tile(key, actions=["power"])]))
    saved = await client.post(SAVE, headers=proof, json=body)
    assert saved.status_code == 200
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["state"] == "off" and row["actions"] == ["power"]
    cmd = dict(assignment=saved.json()["assignment"], revision=1, entity_id=key, expected_updated=FIRST)
    assert (await client.post(DISPLAY, headers=auth, json=cmd | {level: 100})).status_code == 403
    assert not ha.calls

    ha.update = lambda state: state.update(state="on", last_updated=NEXT)
    result = (await client.post(DISPLAY, headers=auth, json=cmd | {"power": True})).json()
    assert result["outcome"] == "confirmed" and result["entity"]["state"] == "on"
    assert result["entity"]["actions"] == ["power"]
    assert ha.calls == [("/api/services/" + key.split(".")[0] + "/turn_on", {"entity_id": key})]
    raw["state"] = "unavailable"
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["state"] == "unavailable" and not row["actions"]


async def test_capabilities_and_publication_subsets(client, ha):
    uid, auth, cmd = await publish(client, ha, FAN, "power", "speed")
    proof = await owner(uid, auth)
    attrs = ha.states[FAN]["attributes"]
    attrs["supported_features"] = 1
    items = (await client.post(CAT, headers=proof, json={})).json()["entities"]
    catalog = {r["entity_id"]: r["actions"] for r in items}
    assert catalog[FAN] == ["speed"] and catalog[SWITCH] == ["power"]
    assert catalog[LAMP] == ["power", "brightness"] and catalog["light.basic"] == ["power"]
    assert "speed" not in next(r for r in items if r["entity_id"] == FAN)
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["actions"] == ["speed"] and row["speed_count"] == 3
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(power=False))).json()["outcome"] == "changed"

    async def save(headers, key, actions):
        body = dict(assignment=cmd["assignment"], area_id="d", revision=1,
                    dashboard=dict(tiles=[tile(key, actions=actions)]))
        return (await client.post(SAVE, headers=headers, json=body)).status_code

    for key, actions in [(SWITCH, ["speed"]), (FAN, ["brightness"]), (LAMP, ["speed"]),
                         (FAN, ["power"]), ("light.basic", ["brightness"]), (LAMP, ["power", "power"])]:
        assert await save(proof, key, actions) == 422
    assert await save(auth, FAN, ["speed"]) == 403
    assert await save(proof, FAN, ["speed"]) == 200
    assert not ha.calls


@pytest.mark.parametrize("key,level", [(FAN, {"speed": 66}), (LAMP, {"brightness": 60})])
async def test_levels_cannot_power_on_or_bypass_changes(client, ha, key, level):
    _, auth, cmd = await publish(client, ha, key, *level)
    raw = ha.states[key]
    for patch in [{}, {"power": True, **level}, {"speed": 66, "brightness": 60},
                  *[{next(iter(level)): n} for n in (0, -1, 101, True, 5.5, "50")]]:
        assert (await client.post(DISPLAY, headers=auth, json=cmd | patch)).status_code == 422
    if key == FAN:
        assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(speed=50))).status_code == 422
    for state in ("off", "unknown", "unavailable"):
        raw["state"] = state
        assert (await client.post(DISPLAY, headers=auth, json=cmd | level)).json()["outcome"] == "changed"
    raw["state"] = "on"
    if key == FAN:
        unsupported = [dict(percentage=None)]
        unsupported.extend(dict(supported_features=f) for f in (48, -1, True, "49"))
        unsupported.extend(dict(percentage_step=s) for s in (None, 0, 100, 42))
    else:
        unsupported = [dict(supported_color_modes=["onoff"]), dict(brightness=None)]
    for patch in unsupported:
        original = raw["attributes"]
        raw["attributes"] = original | patch
        result = (await client.post(DISPLAY, headers=auth, json=cmd | level)).json()
        assert result["outcome"] == "changed" and not result["entity"]["actions"]
        raw["attributes"] = original
    assert not ha.calls


async def test_legacy_light_has_no_level_grant(client, ha):
    _, auth, cmd = await setup(client, ha)
    cmd.pop("power")
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(brightness=60))).status_code == 403
    assert not ha.calls


async def test_one_way_fan_cannot_reverse_and_level_grant_cannot_start(client, ha):
    _, auth, cmd = await publish(client, ha, FAN, "power", "speed")
    ha.states[FAN]["attributes"]["supported_features"] = 17

    def update(row):
        row.update(state="off", last_updated=NEXT)

    ha.update = update
    result = (await client.post(DISPLAY, headers=auth, json=cmd | dict(power=False))).json()
    assert result["outcome"] == "confirmed" and not result["entity"]["actions"]
    for patch in (dict(power=True), dict(speed=66)):
        response = await client.post(DISPLAY, headers=auth, json=cmd | patch | dict(expected_updated=NEXT))
        assert response.json()["outcome"] == "changed"
    assert ha.calls == [("/api/services/fan/turn_off", {"entity_id": FAN})]


@pytest.mark.parametrize("during_readback", [False, True])
async def test_speed_grant_removed_in_flight(client, ha, during_readback):
    uid, auth, cmd = await publish(client, ha, FAN, "speed", "power")
    proof = await owner(uid, auth)

    async def remove_speed():
        if bool(ha.calls) == during_readback:
            ha.preflight = None
            body = dict(assignment=cmd["assignment"], area_id="d", revision=1,
                        dashboard=dict(tiles=[tile(FAN, actions=["power"])]))
            assert (await client.post(SAVE, headers=proof, json=body)).status_code == 200

    def update(row):
        row.update(last_updated=NEXT)
        row["attributes"]["percentage"] = 66

    ha.preflight = remove_speed
    ha.update = update
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(speed=66))).status_code == 409
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(speed=66, revision=2))).status_code == 403
    assert len(ha.calls) == int(during_readback)


@pytest.mark.parametrize("key", [SWITCH, FAN])
async def test_group_or_revoked_during_preflight(client, ha, key):
    uid, auth, cmd = await publish(client, ha, key, "power")
    cmd["power"] = key == SWITCH
    entry = next(e for e in ha.registry["entity"] if e["entity_id"] == key)
    entry["platform"] = "group"
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 403
    del entry["platform"]
    ha.states[key]["attributes"]["group_members"] = ["switch.other"]
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 403
    del ha.states[key]["attributes"]["group_members"]

    async def revoke():
        await registry.revoke(uid)

    ha.preflight = revoke
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 401
    assert not ha.calls


async def test_wrong_speed_and_failed_readback_never_repeat_service(client, ha):
    _, auth, cmd = await publish(client, ha, FAN, "speed")

    def mismatch(row):
        row.update(last_updated=NEXT)
        row["attributes"]["percentage"] = 100

    ha.update = mismatch
    result = (await client.post(DISPLAY, headers=auth, json=cmd | dict(speed=66))).json()
    assert result["outcome"] == "unconfirmed" and result["entity"]["speed"] == 100
    assert len(ha.calls) == 1
    ha.calls.clear()
    ha.update = lambda row: row.update(entity_id="fan.other")
    assert (await client.post(DISPLAY, headers=auth, json=cmd | dict(speed=66, expected_updated=NEXT))).status_code == 502
    assert len(ha.calls) == 1
