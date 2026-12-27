"""Synthetic HA and face service, real owner grants, isolated household tables."""
from argparse import Namespace
from uuid import uuid4

from aiohttp import web
import pytest

from selene_agent.api import visitors
from selene_agent.autonomy import db
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_rooms import client, pair, ME  # noqa: F401

BASE = "/api/companion/pairing"
CAM = BASE + "/cameras"
PORCH = "camera.porch"
FRAME = CAM + "/" + PORCH + "/snapshot"
PEOPLE = BASE + "/people"
JPEG = b"\xff\xd8synthetic\xff\xd9"


async def cameras(uid, *entities):
    return await run(Namespace(command="cameras", pairing_id=uid, entities=list(entities)))


async def people(uid, access):
    return await run(Namespace(command="people", pairing_id=uid, access=access))


@pytest.fixture
async def house(pool, monkeypatch):
    await db.ensure_schema()
    await db.upsert_camera_zone(PORCH, zone="entry", zone_label="Front door", notes="secret")
    person, image = uuid4(), uuid4()
    await pool.execute("""
        CREATE TABLE people (id UUID PRIMARY KEY, name TEXT UNIQUE, notes TEXT,
            access_level TEXT DEFAULT 'unknown', created_at TIMESTAMPTZ DEFAULT now());
        CREATE TABLE face_images (id UUID PRIMARY KEY, person_id UUID, path TEXT,
            is_primary BOOL, source TEXT, quality_score REAL, created_at TIMESTAMPTZ DEFAULT now());
    """)
    await pool.execute("INSERT INTO people VALUES ($1,'Taylor','Notes')", person)
    await pool.execute("INSERT INTO face_images VALUES ($1,$2,'private',true,'upload',0.9)", image, person)
    fake = Namespace(person=str(person), image=str(image), calls=[], fail=False,
                     state="idle", mime="image/jpeg", data=JPEG, slow=None)
    async def handler(request):
        path = request.path
        fake.calls.append(path)
        if path.startswith(("/api/states", "/api/camera_proxy")):
            assert request.headers["Authorization"] == "Bearer test-ha"
        else:
            assert "Authorization" not in request.headers
        if path == "/api/cameras":
            return web.json_response([dict(camera_entity=PORCH, sensor_entity="binary_sensor.porch")])
        state = dict(entity_id=PORCH, state=fake.state, attributes=dict(friendly_name="Porch", access_token="secret"))
        if path == "/api/states":
            return web.json_response([state, dict(entity_id="camera.private")])
        if path == "/api/states/" + PORCH:
            return web.json_response(state)
        if path not in ("/api/camera_proxy/" + PORCH, f"/api/face_images/{image}/bytes"):
            return web.Response(status=410, text="private")
        if fake.slow:
            await fake.slow()
        if fake.fail:
            raise web.HTTPFound("/leak")
        return web.Response(body=fake.data, content_type=fake.mime)
    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    monkeypatch.setattr(visitors.config, "HAOS_URL", base + "/api/")
    monkeypatch.setattr(visitors.config, "HAOS_TOKEN", "test-ha")
    for module in (visitors.face, visitors.cameras):
        monkeypatch.setattr(module, "FACE_REC_API_BASE", base)
    try:
        yield fake
    finally:
        await runner.cleanup()


async def test_grants_are_separate(client, house):
    uid, phone = await pair(client)
    tablet, wall = await display(client)
    assert await people(tablet, "review") == 1
    assert await cameras(uid, "camera.*") == 1
    assert await cameras(uid, "camera.porch/other") == 1
    assert await cameras(uid, PORCH, "camera.missing") == 0
    assert "camera_read" in (await client.get(ME, headers=phone)).json()["scopes"]
    for path in (CAM, FRAME, PEOPLE, f"{PEOPLE}/{house.person}", f"{PEOPLE}/{house.person}/images/{house.image}"):
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=wall)).status_code == 403
        assert (await client.get("http://agent" + path, headers=phone)).status_code == 403
    assert (await client.get(PEOPLE, headers=phone)).status_code == 403
    assert (await client.get(CAM + "/camera.private/snapshot", headers=phone)).status_code == 403
    assert not house.calls
    r = await client.get(CAM, headers=phone)
    assert "private" not in r.text and "secret" not in r.text
    missing, porch = r.json()["cameras"]
    assert not missing["available"]
    assert porch == dict(name="Porch", entity=PORCH, sensor="binary_sensor.porch", zone="Front door", available=True)
    frame = await client.get(FRAME, headers=phone)
    assert frame.content == JPEG and "no-store" in frame.headers["cache-control"]
    assert house.calls[-1] == "/api/camera_proxy/" + PORCH
    house.state = "unavailable"
    assert (await client.get(FRAME, headers=phone)).status_code == 409
    assert await cameras(uid) == 0
    assert (await client.get(FRAME, headers=phone)).status_code == 403


async def test_images_and_midflight_revocation(client, house, monkeypatch):
    uid, phone = await pair(client)
    await cameras(uid, PORCH)
    house.fail = True
    assert (await client.get(FRAME, headers=phone)).status_code == 502
    assert "/leak" not in house.calls
    house.fail = False
    house.mime = "text/html"
    assert (await client.get(FRAME, headers=phone)).status_code == 502
    house.mime = "image/jpeg"
    monkeypatch.setattr(visitors, "_MAX_IMAGE", len(JPEG) - 1)
    assert (await client.get(FRAME, headers=phone)).status_code == 502
    monkeypatch.setattr(visitors, "_MAX_IMAGE", len(JPEG))
    house.slow = lambda: device_registry.revoke(uid)
    assert (await client.get(FRAME, headers=phone)).status_code == 403
    assert (await client.get(CAM, headers=phone)).status_code == 401
    assert await cameras(uid, PORCH) == 1


async def test_profiles_and_photo_ownership(client, house):
    uid, phone = await pair(client)
    await people(uid, "read")
    client.headers.update(phone)
    assert (await client.get(FRAME)).status_code == 403
    profile = PEOPLE + "/" + house.person
    image = profile + "/images/" + house.image
    assert "people_read" in (await client.get(ME)).json()["scopes"]
    for path in (profile, PEOPLE, image):
        r = await client.get(path)
        assert r.status_code == 200 and "no-store" in r.headers["cache-control"]
        assert b"private" not in r.content
    listed, = (await client.get(PEOPLE)).json()["people"]
    assert set(listed) == {"id", "name", "access_level", "created_at", "image_count"}
    assert listed["id"] == house.person and listed["image_count"] == 1
    detail = (await client.get(profile)).json()
    assert set(detail) == set(listed) | {"notes", "images"}
    assert set(detail["images"][0]) == {"id", "is_primary", "source", "created_at", "quality_score"}
    assert detail["images"][0]["is_primary"] and detail["images"][0]["id"] == house.image
    assert (await client.get(PEOPLE + "/" + str(uuid4()))).status_code == 404
    assert (await client.get(image.replace(house.person, str(uuid4())))).status_code == 404
    assert (await client.get(image)).content == JPEG
    await people(uid, "off")
    assert (await client.get(image)).status_code == 403
    assert (await client.get(profile)).status_code == 403


async def test_no_face_discovery_or_revoked_during_discovery(client, house, monkeypatch):
    uid, phone = await pair(client)
    await cameras(uid, PORCH)

    async def unavailable():
        raise TimeoutError()

    monkeypatch.setattr(visitors.cameras, "list_cameras", unavailable)
    row, = (await client.get(CAM, headers=phone)).json()["cameras"]
    assert row["available"] and not row["sensor"]

    async def revoked():
        await cameras(uid)
        return {"cameras": []}

    monkeypatch.setattr(visitors.cameras, "list_cameras", revoked)
    assert (await client.get(CAM, headers=phone)).status_code == 403


async def test_revocation_during_gallery_fetch(client, house):
    uid, phone = await pair(client)
    await people(uid, "read")
    house.slow = lambda: people(uid, "off")
    response = await client.get(f"{PEOPLE}/{house.person}/images/{house.image}", headers=phone)
    assert response.status_code == 403 and JPEG not in response.content
