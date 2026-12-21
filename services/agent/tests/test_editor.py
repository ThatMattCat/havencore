import asyncio

from tests.test_displays import display, assign, DISPLAY, LAMP, add
from tests.test_pairing import client  # noqa: F401
from tests.test_device_registry import pool  # noqa: F401
from tests.test_rooms import ha, pair  # noqa: F401
from selene_agent.utils.device_registry import device_registry as registry

OPEN = DISPLAY + "/editor"
CAT = DISPLAY + "/catalog"


async def unlocked(client, auth):
    response = await client.post(OPEN, headers=auth)
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert set(response.json()) == {"editor", "expires_at"}
    return auth | {"X-Display-Editor": response.json()["editor"]}


async def test_paired_editor_relock_and_reopen(client, pool, ha):
    uid, auth = await display(client)
    _, second = await display(client)
    _, personal = await pair(client)
    assert (await client.post(OPEN)).status_code == 401
    assert (await client.post("http://agent" + OPEN, headers=auth)).status_code == 403
    assert (await client.post(OPEN, headers=personal)).status_code == 403
    legacy = await registry.setup_code(uid)
    first = await unlocked(client, auth)
    assert (await client.post(OPEN, headers=auth | {"X-Setup-Code": legacy})).status_code == 403
    assert (await client.post(OPEN, headers=auth | {"X-Setup-Code": ""})).status_code == 403
    for wrong in (auth, first | second, first | personal):
        assert (await client.post(CAT, headers=wrong, json={})).status_code == 403
    assert (await client.post(CAT, headers=first, json={})).status_code == 200
    current = await unlocked(client, auth)
    assert first != current
    assert (await client.post(CAT, headers=first, json={})).status_code == 403
    assert (await client.delete(OPEN, headers=first)).status_code == 204
    assert (await client.delete(OPEN, headers=current | second)).status_code == 204
    assert (await client.delete(OPEN, headers=current | personal)).status_code == 403
    assert (await client.delete(OPEN, headers=auth)).status_code == 403
    assert (await client.post(CAT, headers=current, json={})).status_code == 200
    assert (await client.delete(OPEN, headers=current)).status_code == 204
    assert (await client.post(CAT, headers=current, json={})).status_code == 403
    expired = await unlocked(client, auth)
    await pool.execute("UPDATE paired_devices SET editor_until=now() WHERE pairing_id=$1", uid)
    assert (await client.post(CAT, headers=expired, json={})).status_code == 403
    fresh = await unlocked(client, auth)
    assert await assign(uid) == 0
    assert (await client.post(CAT, headers=fresh, json={})).status_code == 403
    assert await registry.revoke(uid)
    assert (await client.post(OPEN, headers=auth)).status_code == 401


async def test_legacy_editor(client, pool, ha):
    uid, auth = await display(client)
    other, second = await display(client)
    phone, personal = await pair(client)
    assert not await registry.setup_code(phone)

    async def expire():
        await pool.execute("UPDATE paired_devices SET editor_until=now() WHERE pairing_id=$1", uid)

    code = {"X-Setup-Code": await registry.setup_code(uid)}
    await expire()
    assert (await client.post(OPEN, headers=auth | code)).status_code == 403
    code = {"X-Setup-Code": await registry.setup_code(uid)}
    for headers in (second, personal):
        assert (await client.post(OPEN, headers=headers | code)).status_code == 403
    results = await asyncio.gather(*(client.post(OPEN, headers=auth | code) for _ in range(2)))
    assert sorted(r.status_code for r in results) == [200, 403]
    proof = {"X-Display-Editor": next(r.json()["editor"] for r in results if r.status_code == 200)}

    async def browse(headers, search=""):
        return await client.post(CAT, headers=headers, json={"search": search})

    for headers in (auth, second | proof, personal | proof):
        assert (await browse(headers)).status_code == 403
    add(ha, "sensor.one", "12", None, friendly_name="Probe", device_class="temperature",
        unit_of_measurement="C", secret="private")
    add(ha, "sensor.two", "unavailable", "k", friendly_name="Probe")
    add(ha, "camera.private", "idle")
    ha.registry["entity"][-2].update(device_id="x", area_id=None)
    response = await browse(auth | proof)
    assert "private" not in response.text
    rows = {r["entity_id"]: r for r in response.json()["entities"]}
    assert rows[LAMP]["area_name"] == "Den" and rows[LAMP]["actions"] == ["power", "brightness"]
    a, b = (await browse(auth | proof, "PROBE")).json()["entities"]
    assert a["area_id"] is None and a["unit"] == "C" and a["device_class"] == "temperature"
    assert b["area_name"] == "Kitchen" and not b["available"]
    await expire()
    assert (await browse(auth | proof)).status_code == 403
    assert await assign(uid) == 0
    assert await registry.set_manager(uid, phone)
    code = {"X-Setup-Code": await registry.setup_code(uid)}
    token = (await client.post(OPEN, headers=auth | code)).json()["editor"]
    proof = {"X-Display-Editor": token}
    assert (await browse(personal | proof)).status_code == 403
    assert (await browse(auth | proof)).status_code == 200
    assert await registry.revoke(uid)
    assert (await browse(auth | proof)).status_code == 401


async def test_revoked_during_lookup(client, monkeypatch):
    from selene_agent.api import displays

    uid, auth = await display(client)
    session = await registry.open_editor(uid)

    async def delayed(search):
        await registry.revoke(uid)
        return {"entities": ["withheld"]}

    monkeypatch.setattr(displays, "catalog", delayed)
    response = await client.post(CAT, json={}, headers=auth | {"X-Display-Editor": session["editor"]})
    assert response.status_code == 403 and "withheld" not in response.text
