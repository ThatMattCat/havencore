"""Offline face service with isolated permissions, cameras and references."""

import base64
from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web
import pytest

from selene_agent.api import face
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_permissions import access, load, write
from tests.test_rooms import client, pair, ME  # noqa: F401
from tests.test_visitors import PEOPLE, PORCH, JPEG


@pytest.fixture
async def gallery(client, pool, monkeypatch):
    client._transport.app.app.include_router(face.router, prefix="/api")
    await pool.execute("""CREATE TABLE face_images(id UUID, person_id UUID, source TEXT,
        subject JSONB, detection_id UUID)""")
    person = str(uuid4())
    path = f"/{person}/gallery/v1"
    f = SimpleNamespace(person=person, dashboard="/api/face/people"+path, paired=PEOPLE+path,
                        calls=[], change={}, revoke=None, reference=str(uuid4()))
    conditions = dict(angle="front", lighting="day", hat=False, outdoor=None)
    suggestion = dict(detection_id=str(uuid4()), revision=5, review_state="auto", camera=PORCH,
                      captured_at="2026-12-21T10:00:00Z", conditions=conditions, reason="weak_match",
                      quality_score=.9, similarity=.65, expires_at="2026-12-22T10:00:00Z")
    f.capture = dict(camera=PORCH, action="capture", hat=False, sample_id=str(uuid4()))

    async def handle(request):
        assert "Authorization" not in request.headers
        f.calls.append(request.headers.get("X-Haven-Review-Phone"))
        if f.revoke:
            await f.revoke()
        data = dict(person_id=person)
        if request.method == "GET":
            data.update(images=[], suggestions=[suggestion], coverage={"left": 0}, missing=["left"], cameras={})
        else:
            body = await request.json()
            data.update({k: body[k] for k in ("camera", "sample_id", "action")})
            if body["action"] == "capture":
                data.update(proof="a"*64, crop_jpeg=base64.b64encode(JPEG).decode(),
                            conditions=conditions, ttl_seconds=60)
            if body["action"] == "save_reference":
                data.update(reference_id=f.reference)
        return web.json_response(data | f.change)

    app = web.Application()
    app.router.add_route("*", "/api/people"+path, handle)
    runner = web.AppRunner(app)
    await runner.setup()
    await web.TCPSite(runner, "127.0.0.1", 0).start()
    monkeypatch.setattr(face, "FACE_REC_API_BASE", f"http://127.0.0.1:{runner.addresses[0][1]}")
    try:
        yield f
    finally:
        await runner.cleanup()


async def test_guided_grant_scope_and_revocation(client, pool, gallery):
    uid, auth = await pair(client)
    _, wall = await display(client)
    url = gallery.paired
    for headers in (wall, auth):
        assert (await client.get(url, headers=headers)).status_code == 403
        assert (await client.post(url, headers=headers, json=gallery.capture)).status_code == 403
    assert not gallery.calls
    await registry.set_people(uid, "read")
    result = (await client.get(url, headers=auth)).json()
    assert not result["suggestions"] and not result["capture_cameras"] and not result["can_review"]
    await registry.set_people(uid, "review")
    await registry.set_cameras(uid, [PORCH])
    result = (await client.get(url, headers=auth)).json()
    assert result["suggestions"] and not result["capture_cameras"] and result["can_review"]
    assert (await client.post(url, headers=auth, json=gallery.capture)).status_code == 403
    state = await load(client)
    assert all("people_enroll" not in r["grants"] for r in state["roles"])
    grant = access(state, uid)
    grant["grants"].append("people_enroll")
    await write(client, state, f"/devices/{uid}", access=grant)
    assert "people_enroll" not in (await client.get(ME, headers=auth)).json()["scopes"]
    assert (await client.get(url, headers=auth)).json()["capture_cameras"] == [PORCH]
    assert (await client.post(url, headers=auth, json=dict(gallery.capture, camera="camera.other"))).status_code == 403
    assert (await client.post(url, headers=auth, json=dict(gallery.capture, proof="a"*64))).status_code == 422
    reply = await client.post(url, headers=auth, json=gallery.capture)
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    save = dict(action="save_reference", sample_id=gallery.capture["sample_id"], camera=PORCH, proof=reply.json()["proof"])
    assert (await client.post(url, headers=auth, json=save)).status_code == 409
    await pool.execute("""INSERT INTO face_images VALUES ($1,$2,'guided',jsonb_build_object('camera',$3::text),NULL)""",
                       gallery.reference, gallery.person, PORCH)
    assert (await client.post(url, headers=auth, json=save)).json()["reference_id"] == gallery.reference
    gallery.revoke = lambda: registry.set_cameras(uid, [])
    denied = await client.post(url, headers=auth, json=gallery.capture)
    assert denied.status_code == 403 and "crop_jpeg" not in denied.text
    assert set(gallery.calls) == {str(uid)}


async def test_trusted_profile_and_bad_upstream(client, gallery):
    path = gallery.dashboard
    for headers in ({"Origin":"https://other"}, {"Authorization":"Bearer synthetic"}):
        assert (await client.get(path, headers=headers)).status_code == 403
        assert (await client.post(path, headers=headers, json=gallery.capture)).status_code == 403
    assert not gallery.calls
    assert (await client.get(path)).json()["suggestions"]
    assert (await client.post(path, json=gallery.capture)).status_code == 200
    gallery.change = dict(path="private")
    assert (await client.get(path)).status_code == 502
    for change in (dict(camera="camera.other"), dict(crop_jpeg="invalid"), dict(person_id=str(uuid4()))):
        gallery.change = change
        assert (await client.post(path, json=gallery.capture)).status_code == 502
    assert set(gallery.calls) == {None}
