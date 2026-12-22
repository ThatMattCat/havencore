"""Synthetic HA and face service, real owner grants, isolated household tables."""
import asyncio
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
EVENTS = BASE + "/detections"
JPEG = b"\xff\xd8synthetic\xff\xd9"


async def cameras(uid, *entities):
    return await run(Namespace(command="cameras", pairing_id=uid, entities=list(entities)))


async def people(uid, access):
    return await run(Namespace(command="people", pairing_id=uid, access=access))


@pytest.fixture
async def house(pool, monkeypatch):
    await db.ensure_schema()
    await db.upsert_camera_zone(PORCH, zone="entry", zone_label="Front door", notes="secret")
    person, image, event, known = [uuid4() for _ in range(4)]
    await pool.execute("""
        CREATE TABLE people (id UUID PRIMARY KEY, name TEXT UNIQUE, notes TEXT,
            access_level TEXT DEFAULT 'unknown', created_at TIMESTAMPTZ DEFAULT now());
        CREATE TABLE face_images (id UUID PRIMARY KEY, person_id UUID, path TEXT,
            is_primary BOOL, source TEXT, quality_score REAL, created_at TIMESTAMPTZ DEFAULT now());
        CREATE TABLE face_detections (id UUID PRIMARY KEY, camera TEXT, person_id UUID,
            review_state TEXT DEFAULT 'auto', embedding_contributed BOOL DEFAULT false,
            captured_at TIMESTAMPTZ DEFAULT now(), confidence REAL, age SMALLINT,
            sex CHAR(1), quality_score REAL, snapshot_path TEXT DEFAULT 'private',
            outcome TEXT DEFAULT 'unknown', quality_reason TEXT DEFAULT 'passed_quality_floor',
            review_eligible BOOL GENERATED ALWAYS AS (
                outcome='unknown' AND person_id IS NULL AND review_state IN ('auto','pending')
                AND NOT embedding_contributed) STORED);
    """)
    await pool.execute("INSERT INTO people VALUES ($1,'Taylor','Notes')", person)
    await pool.execute("INSERT INTO face_images VALUES ($1,$2,'private',true,'upload',0.9)", image, person)
    await pool.execute("INSERT INTO face_detections VALUES ($1,'camera.hall',$2), ($3,'camera.porch',NULL)",
                       known, person, event)
    await pool.execute("UPDATE face_detections SET outcome='identified' WHERE id=$1", known)
    fake = Namespace(person=str(person), event=str(event), known=str(known), image=str(image),
                     review=f"{EVENTS}/{event}/review", calls=[], writes=[], fail=False,
                     unavailable=set(), checks=[], on_check=None, offline=False, conflict=False,
                     state="idle", mime="image/jpeg", data=JPEG, slow=None, contribute=False)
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
        if path == "/api/detections/availability":
            ids = await request.json()
            assert 1 <= len(ids) <= 200
            fake.checks.append(ids)
            if fake.offline:
                return web.Response(status=503, text="private")
            if fake.on_check:
                await fake.on_check()
            return web.json_response({key: True for key in ids if key not in fake.unavailable})
        if request.method == "POST":
            assert path.startswith(f"/api/detections/{event}/")
            fake.writes.append(path)
            if fake.conflict:
                return web.Response(status=410, text="private")
            if path.endswith("/reject"):
                await pool.execute("UPDATE face_detections SET review_state='rejected' WHERE id=$1", event)
                return web.json_response({"id": str(event)})
            body = await request.json()
            if "name" in body:
                assert len(body) == 1
                target = uuid4()
                await pool.execute("INSERT INTO people VALUES ($1,$2)", target, body["name"])
            else:
                assert body == {"person_id": str(person)}
                target = person
            await pool.execute("""UPDATE face_detections SET review_state='confirmed',
                person_id=$2, embedding_contributed=$3 WHERE id=$1""", event, target, fake.contribute)
            if fake.fail:
                return web.Response(status=500, text="private")
            return web.json_response(dict(detection_id=str(event), person_id=str(target),
                                          person_name=body.get("name", "Taylor"),
                                          embedding_contributed=fake.contribute))
        if path not in ("/api/camera_proxy/" + PORCH, f"/api/detections/{event}/snapshot",
                        f"/api/face_images/{image}/bytes"):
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
    assert (await client.post(house.review, headers=wall, json={"action": "reject"})).status_code == 403
    assert await cameras(uid, "camera.*") == 1
    assert await cameras(uid, "camera.porch/other") == 1
    assert await cameras(uid, PORCH, "camera.missing") == 0
    assert "camera_read" in (await client.get(ME, headers=phone)).json()["scopes"]
    for path in (CAM, FRAME, EVENTS, PEOPLE, f"{EVENTS}/{house.event}/snapshot",
                 f"{PEOPLE}/{house.person}/images/{house.image}"):
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=wall)).status_code == 403
        assert (await client.get("http://agent" + path, headers=phone)).status_code == 403
    assert (await client.get(PEOPLE, headers=phone)).status_code == 403
    assert (await client.get(EVENTS, headers=phone)).status_code == 403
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


async def test_people_history_and_photo_ownership(client, house):
    uid, phone = await pair(client)
    await people(uid, "read")
    client.headers.update(phone)
    assert (await client.get(FRAME)).status_code == 403
    profile = PEOPLE + "/" + house.person
    image = profile + "/images/" + house.image
    event = EVENTS + "/" + house.event + "/snapshot"
    assert "people_read" in (await client.get(ME)).json()["scopes"]
    assert (await client.get(PEOPLE)).json()["people"][0]["last_seen"]
    for path in (profile, PEOPLE, EVENTS, event, image):
        r = await client.get(path)
        assert r.status_code == 200 and "no-store" in r.headers["cache-control"]
        assert b"private" not in r.content
    assert (await client.get(profile)).json()["images"][0]["is_primary"]
    assert (await client.get(image.replace(house.person, str(uuid4())))).status_code == 404
    assert (await client.get(event.replace(house.event, house.known))).status_code == 410
    assert (await client.get(event)).content == (await client.get(image)).content == JPEG
    assert len((await client.get(EVENTS)).json()["events"]) == 2
    page = (await client.get(EVENTS + "?camera=camera.hall&limit=20&state=auto")).json()
    assert not page["can_review"] and [e["id"] for e in page["events"]] == [house.known]
    assert (await client.get(EVENTS + "?limit=201")).status_code == 422
    assert (await client.get(EVENTS + "?state=bad")).status_code == 422
    assert (await client.post(house.review, json={"action": "reject"})).status_code == 403
    await people(uid, "off")
    assert (await client.get(image)).status_code == 403
    assert (await client.get(event)).status_code == 403
    assert not house.writes


@pytest.mark.parametrize("new", [True, False])
async def test_confirm_unknown_once(client, house, new):
    uid, phone = await pair(client)
    other, tablet = await pair(client)
    await people(uid, "review")
    await people(other, "review")
    house.contribute = new
    action = dict(action="confirm", **({"name": "Robin"} if new else {"person_id": house.person}))
    queue = EVENTS + "?unknowns=true"
    page = (await client.get(queue, headers=phone)).json()
    assert page["can_review"] and [e["id"] for e in page["events"]] == [house.event]
    results = await asyncio.gather(*(client.post(house.review, headers=h, json=action) for h in (phone, tablet)))
    assert sorted(r.status_code for r in results) == [200, 409]
    receipt = next(r.json() for r in results if r.status_code == 200)
    assert receipt["person_name"] == ("Robin" if new else "Taylor")
    assert receipt["embedding_contributed"] == new
    assert (await client.get(queue, headers=phone)).json()["events"] == []
    assert (await client.post(house.review, headers=phone, json={"action": "reject"})).status_code == 409
    assert len(house.writes) == 1


async def test_cancel_stale_and_reject_without_deleting(client, house):
    uid, phone = await pair(client)
    await people(uid, "review")
    client.headers.update(phone)
    for body in ({}, {"person_id": house.person, "name": "Other"}, {"name": "  "}, {"admin": True}):
        assert (await client.post(house.review, json=dict(action="confirm", **body))).status_code == 422
    for body in ({"person_id": str(uuid4())}, {"name": "taylor"}):
        assert (await client.post(house.review, json=dict(action="confirm", **body))).status_code == 409
    body = {"action": "reject"}
    assert (await client.post(house.review.replace(house.event, house.known), json=body)).status_code == 409
    assert not house.writes
    assert (await client.post(house.review, json=body)).json()["review_state"] == "rejected"
    assert not (await client.get(EVENTS + "?unknowns=true")).json()["events"]
    assert (await client.get(EVENTS + "?state=rejected")).json()["events"][0]["id"] == house.event


async def test_lost_response_does_not_repeat_enrollment(client, house):
    uid, phone = await pair(client)
    await people(uid, "review")
    house.fail = True
    body = {"action": "confirm", "person_id": house.person}
    r = await client.post(house.review, headers=phone, json=body)
    assert r.status_code == 502 and "private" not in r.text
    assert (await client.post(house.review, headers=phone, json=body)).status_code == 409
    assert len(house.writes) == 1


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


async def test_review_queue_filters_before_limit_and_refills_past_missing_photos(client, house, pool):
    uid, phone = await pair(client)
    await people(uid, "review")
    client.headers.update(phone)
    # More than one batch at exactly the same time, all with missing evidence.
    missing = await pool.fetch("""
        INSERT INTO face_detections (id, camera, captured_at)
        SELECT gen_random_uuid(), 'camera.porch', now() FROM generate_series(1, 40)
        RETURNING id
    """)
    house.unavailable = {str(row["id"]) for row in missing}
    activity = await pool.fetch("""
        INSERT INTO face_detections (id, camera, outcome, quality_reason, captured_at)
        SELECT gen_random_uuid(), 'camera.porch', kind, 'unrecorded', now() + interval '1 minute'
        FROM unnest(ARRAY['no_face','uncertain','identified']) kind RETURNING id
    """)
    await pool.execute("UPDATE face_detections SET captured_at=now()-interval '1 hour' WHERE id=$1", house.event)
    queue = EVENTS + "?camera=camera.porch&state=auto&unknowns=true&limit=1"
    event, = (await client.get(queue)).json()["events"]
    assert event["id"] == house.event and event["review_eligible"] and event["snapshot_available"]
    assert event["confidence"] is None and event["outcome"] == "unknown"
    checked = [key for batch in house.checks for key in batch]
    assert len(house.checks) > 1 and len(checked) == len(set(checked)) == 41
    assert set(checked) == house.unavailable | {house.event}
    history = (await client.get(EVENTS)).json()["events"]
    assert len(history) == 45
    assert {r["outcome"] for r in history[:3]} == {"no_face", "uncertain", "identified"}
    assert all(not r["review_eligible"] for r in history if r["id"] != house.event)
    assert all(not r["snapshot_available"] for r in history if r["id"] in house.unavailable)
    assert all("snapshot_path" not in r and "source_event_id" not in r for r in history)
    for key in [str(r["id"]) for r in activity] + [house.known, next(iter(house.unavailable))]:
        for action in ({"action": "reject"}, {"action": "confirm", "name": "Sam"}):
            assert (await client.post(f"{EVENTS}/{key}/review", json=action)).status_code == 409
    assert not house.writes
    assert not await pool.fetchval("SELECT count(*) FROM companion_detection_claims")


async def test_last_seen_requires_a_named_sighting_in_directory_and_profile(client, house, pool):
    uid, phone = await pair(client)
    await people(uid, "read")
    client.headers.update(phone)
    await pool.execute("""
        INSERT INTO face_detections (id, camera, person_id, outcome, review_state, captured_at)
        VALUES (gen_random_uuid(), 'camera.hall', $1, 'unknown', 'confirmed', '2030-01-01'),
               (gen_random_uuid(), 'camera.hall', $1, 'identified', 'rejected', '2030-01-02'),
               (gen_random_uuid(), 'camera.hall', $1, 'uncertain', 'auto', '2030-01-03'),
               (gen_random_uuid(), 'camera.hall', $1, 'no_face', 'auto', '2030-01-04')
    """, house.person)
    directory = (await client.get(PEOPLE)).json()["people"][0]
    detail = (await client.get(f"{PEOPLE}/{house.person}")).json()
    assert detail["last_seen"] == directory["last_seen"]
    assert detail["last_seen"].startswith("2030-01-01")
    page = (await client.get(EVENTS + "?unknowns=true")).json()
    assert not page["can_review"] and page["events"][0]["review_eligible"]
    house.checks.clear()
    assert (await client.post(house.review, json={"action": "reject"})).status_code == 403
    assert not house.checks and not house.writes


async def test_availability_outage_preserves_history_and_blocks_review(client, house, pool):
    uid, phone = await pair(client)
    await people(uid, "review")
    client.headers.update(phone)
    house.offline = True
    history = await client.get(EVENTS)
    assert len(history.json()["events"]) == 2 and "private" not in history.text
    assert not any(row["review_eligible"] for row in history.json()["events"])
    assert (await client.get(EVENTS + "?unknowns=true")).status_code == 503
    assert (await client.post(house.review, json={"action": "reject"})).status_code == 503
    assert not house.writes and not await pool.fetchval("SELECT count(*) FROM companion_detection_claims")


async def test_grant_and_eligibility_rechecked_after_photo_lookup(client, house, pool):
    uid, phone = await pair(client)
    await people(uid, "review")
    client.headers.update(phone)
    house.on_check = lambda: people(uid, "off")
    assert (await client.get(EVENTS)).status_code == 403
    await people(uid, "review")
    house.on_check = lambda: people(uid, "read")
    body = {"action": "confirm", "name": "Robin"}
    assert (await client.post(house.review, json=body)).status_code == 403
    await people(uid, "review")
    house.on_check = lambda: pool.execute(
        "UPDATE face_detections SET outcome='uncertain' WHERE id=$1", house.event,
    )
    assert (await client.post(house.review, json=body)).status_code == 409
    assert not house.writes and not await pool.fetchval("SELECT count(*) FROM companion_detection_claims")


async def test_expiry_after_claim_reports_stale_without_retry(client, house):
    uid, phone = await pair(client)
    await people(uid, "review")
    house.conflict = True
    for _ in range(2):
        response = await client.post(house.review, headers=phone, json={"action": "reject"})
        assert response.status_code == 409 and "private" not in response.text
    assert len(house.writes) == 1
