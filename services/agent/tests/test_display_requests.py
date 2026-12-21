"""Local request resolution grants nothing. Exercise the paired boundary."""
import pytest

from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import DISPLAY, FIRST, NEXT, add, display
from tests.test_pairing import client  # noqa: F401
from tests.test_publication import SAVE, owner, tile
from tests.test_rooms import ha  # noqa: F401

DESK = "light.desk"
HALL = "light.hall"


async def tablet(client, *tiles):
    uid, auth = await display(client)
    proof = await owner(uid, auth)
    body = dict(assignment=None, area_id="d", revision=0, dashboard=dict(tiles=tiles))
    result = await client.post(SAVE, headers=proof, json=body)
    assert result.status_code == 200, result.text
    body.update(assignment=result.json()["assignment"], revision=1)
    return auth, proof, body


def turn_on(body, key, area):
    return dict(assignment=body["assignment"], revision=body["revision"], entity_id=key,
                expected_updated=FIRST, expected_area=area, power=True)


async def test_two_displays_and_removal_between_confirmed_targets(client, ha):
    for key, area in [(DESK, "k"), (HALL, None), ("light.other", "k")]:
        add(ha, key, "off", area, friendly_name="Lamp")
    first = tile(DESK, actions=["power"]) | {"label": "Reading"}
    second = tile(HALL, 1, ["power"]) | {"label": "Reading"}
    a, proof, board = await tablet(client, first, second)
    b, _, other = await tablet(client, tile(DESK))
    for headers, keys in [(a, [DESK, HALL]), (b, [DESK])]:
        feed = (await client.get(DISPLAY, headers=headers)).json()
        assert [row["entity_id"] for row in feed["entities"]] == keys
    cmd = turn_on(board, DESK, "k")
    assert (await client.post(DISPLAY, headers=b, json=cmd)).status_code == 409
    for key in (DESK, HALL, "light.other"):
        assert (await client.post(DISPLAY, headers=b, json=turn_on(other, key, "k"))).status_code == 403
    for key in ("all", "light.*", [DESK, HALL], "camera.desk"):
        assert (await client.post(DISPLAY, headers=a, json=cmd | dict(entity_id=key))).status_code == 422
    assert (await client.post(DISPLAY, headers=a, json=turn_on(board, "light.other", "k"))).status_code == 403
    assert not ha.calls

    ha.update = lambda row: row.update(state="on", last_updated=NEXT)
    assert (await client.post(DISPLAY, headers=a, json=cmd)).json()["outcome"] == "confirmed"
    pending = turn_on(board, HALL, "")
    board["dashboard"]["tiles"] = [first]

    async def remove():
        ha.preflight = None
        assert (await client.post(SAVE, headers=proof, json=board)).status_code == 200

    ha.preflight = remove
    assert (await client.post(DISPLAY, headers=a, json=pending)).status_code == 409
    assert (await client.post(DISPLAY, headers=a, json=pending | dict(revision=2))).status_code == 403
    assert ha.calls == [("/api/services/light/turn_on", dict(entity_id=DESK))]


@pytest.mark.parametrize("area", ["", "d", "k"])
async def test_reviewed_area_including_unassigned_and_device_fallback(client, ha, area):
    add(ha, DESK, "off", "d" if area == "d" else None)
    entry = ha.registry["entity"][-1]
    if area:
        entry["device_id"] = "x"  # Kitchen unless explicitly overridden.
    auth, _, board = await tablet(client, tile(DESK, actions=["power"]))
    cmd = turn_on(board, DESK, area)
    current = (await client.get(DISPLAY, headers=auth)).json()["entities"][0]
    assert (current["area_id"] or "") == area
    original = entry.copy()

    async def move():
        ha.preflight = None
        entry["area_id"] = "k" if area == "d" else "d"

    ha.preflight = move
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).status_code == 409
    assert not ha.calls
    entry.update(original)
    ha.update = lambda row: row.update(state="on", last_updated=NEXT)
    assert (await client.post(DISPLAY, headers=auth, json=cmd)).json()["outcome"] == "confirmed"
    assert len(ha.calls) == 1
