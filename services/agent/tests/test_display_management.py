"""Two identical display labels, explicit phone grants and foreground reports."""
import asyncio
from argparse import Namespace
from uuid import uuid4

from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import DISPLAY, display, assign
from tests.test_pairing import client  # noqa: F401
from tests.test_rooms import ha, pair  # noqa: F401


REPORT = DISPLAY + "/report"
LIST = DISPLAY + "s"
VISUAL = dict(hills=True, day_level=70, night_level=25, idle_minutes=5)
EDIT = {**VISUAL, "day_level": 55}


async def grant(uid, phone):
    return await run(Namespace(command="manage-display", pairing_id=uid, phone=phone))


async def setup(client, owner):
    uid, auth = await display(client)
    assert await grant(uid, owner) == 1
    assert await assign(uid) == 0
    assert await grant(uid, owner) == 0
    room = (await client.get(DISPLAY, headers=auth)).json()
    report = dict(assignment=room["assignment"], grant_id=room["management"],
                  reported=VISUAL, battery=81, charging=True)
    return uid, auth, report


async def inventory(client, auth):
    response = await client.get(LIST, headers=auth)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    return {row["pairing_id"]: row for row in response.json()}


def edit(row):
    return dict(assignment=row["assignment"], grant_id=row["grant_id"], revision=row["revision"], settings=EDIT)


async def test_grants_and_exact_delivery(client, ha):
    owner, phone = await pair(client)
    _, stranger = await pair(client)
    a, tablet, report = await setup(client, owner)
    b, other, second = await setup(client, owner)
    assert await grant(owner, a) == await grant(a, b) == 1
    assert (await client.get(LIST)).status_code == 401
    assert (await client.get("http://agent" + LIST, headers=phone)).status_code == 403
    assert (await client.get(LIST, headers=tablet)).status_code == 403
    assert not await inventory(client, stranger)
    for auth, status in [(other, 409), (phone, 403)]:
        assert (await client.post(REPORT, headers=auth, json=report)).status_code == status
    before = await inventory(client, phone)
    assert len(before) == 2
    path = f"{LIST}/{a}"
    assert (await client.post(path, headers=phone, json=edit(before[str(a)]))).status_code == 409
    assert (await client.post(REPORT, headers=tablet, json=report)).json()["pending"] is None
    row = (await inventory(client, phone))[str(a)]
    assert row["online"] and row["battery"] == 81 and row["charging"] and row["last_contact"]
    assert row["reported"] == VISUAL
    assert not set(row) & {"entities", "display_reads", "owner_id", "credential"}
    change = edit(row)
    for auth in [stranger, other, tablet]:
        assert (await client.post(path, headers=auth, json=change)).status_code in (403, 409)
    for key in ["grant_id", "assignment", "revision"]:
        assert (await client.post(path, headers=phone, json=change | {key: str(uuid4())})).status_code == 409
    results = await asyncio.gather(*(client.post(path, headers=phone, json=change) for _ in range(4)))
    assert sorted(r.status_code for r in results) == [202, 409, 409, 409]
    assert (await client.post(REPORT, headers=other, json=second)).json()["pending"] is None
    for _ in range(2):
        assert (await client.post(REPORT, headers=tablet, json=report)).json()["pending"] == EDIT
    pending = (await inventory(client, phone))[str(a)]
    assert pending["reported"] == VISUAL and pending["pending"] == EDIT
    assert (await client.post(REPORT, headers=tablet, json=report | dict(
        reported=EDIT, charging=False, battery=80))).json()["pending"] is None
    after = await inventory(client, phone)
    assert after[str(a)]["reported"] == EDIT and not after[str(a)]["charging"]
    assert after[str(b)]["reported"] == VISUAL
    assert (await client.post(path, headers=phone, json=change)).status_code == 409


async def test_local_edit_opt_out_expiry_and_stale_health(client, ha, pool):
    owner, phone = await pair(client)
    uid, auth, report = await setup(client, owner)
    path = f"{LIST}/{uid}"

    async def row():
        return (await inventory(client, phone))[str(uid)]

    for bad in [dict(battery=101), dict(charging=1), dict(reported=None), dict(label="spoof")]:
        assert (await client.post(REPORT, headers=auth, json=report | bad)).status_code == 422
    assert (await client.post(REPORT, headers=auth, json=report)).status_code == 200
    change = edit(await row())
    for bad in [dict(day_start=1), dict(voice=True), dict(alerts=True), dict(camera=True),
                dict(audio={}), dict(day_level=9), dict(night_level=101), dict(hills=0), dict(idle_minutes=2)]:
        assert (await client.post(path, headers=phone, json=change | dict(settings=EDIT | bad))).status_code == 422
    await pool.execute("UPDATE display_management SET last_contact=now()-interval '61 seconds'")
    assert not (await row())["online"]
    assert (await client.post(path, headers=phone, json=change)).status_code == 409
    for case in ["expiry", "local", "opt-out"]:
        await client.post(REPORT, headers=auth, json=report)
        assert (await client.post(path, headers=phone, json=edit(await row()))).status_code == 202
        body = report.copy()
        if case == "expiry":
            await pool.execute("UPDATE display_management SET expires=now()")
            assert (await row())["pending"] is None
        elif case == "local":
            body.update(reported=VISUAL | dict(hills=False))
        else:
            body.update(reported=None, battery=None, charging=None)
        assert (await client.post(REPORT, headers=auth, json=body)).json()["pending"] is None
        assert (await row())["reported"] == body["reported"]
    disabled = await row()
    assert not disabled["online"] and disabled["battery"] is None and disabled["last_contact"] is None


async def test_regrant_room_change_and_revocation_forget_pending_edits(client, ha):
    owner, phone = await pair(client)
    other, new_phone = await pair(client)
    uid, auth, report = await setup(client, owner)
    await client.post(REPORT, headers=auth, json=report)
    old = edit((await inventory(client, phone))[str(uid)])
    path = f"{LIST}/{uid}"
    assert (await client.post(path, headers=phone, json=old)).status_code == 202
    assert await grant(uid, other) == 0
    assert not await inventory(client, phone)
    assert (await inventory(client, new_phone))[str(uid)]["reported"] is None
    assert (await client.post(REPORT, headers=auth, json=report)).status_code == 409
    assert await grant(uid, None) == 0
    assert not await inventory(client, new_phone)
    assert await grant(uid, owner) == 0
    assert await assign(uid, area="k") == 0
    assert not await inventory(client, phone)
    assert await grant(uid, owner) == 0
    assert (await client.post(path, headers=phone, json=old)).status_code == 409
    assert await registry.revoke(owner)
    assert (await client.get(LIST, headers=phone)).status_code == 401
    assert not await registry.manager(uid)
    assert await grant(uid, other) == 0
    assert await registry.revoke(uid)
    assert not await inventory(client, new_phone)
    assert (await client.post(REPORT, headers=auth, json=report)).status_code == 401
