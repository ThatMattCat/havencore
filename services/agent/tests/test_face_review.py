"""Synthetic face boundary with disposable grant, history and receipt tables."""

import base64
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from selene_agent.api import face, face_review
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_rooms import client, pair  # noqa: F401
from tests.test_visitors import people, EVENTS, JPEG


@pytest.fixture
async def reviews(pool, monkeypatch):
    event, person = uuid4(), uuid4()
    await pool.execute("""
        CREATE TABLE people (id UUID PRIMARY KEY, name TEXT);
        CREATE TABLE face_detections (id UUID PRIMARY KEY, revision BIGINT, person_id UUID,
            review_state TEXT, embedding_contributed BOOL);
        CREATE TABLE face_images (id UUID PRIMARY KEY, person_id UUID, detection_id UUID);
        CREATE TABLE face_reviews (request_id UUID PRIMARY KEY, detection_id UUID, revision BIGINT,
            phone_id UUID, request_hash BYTEA, action TEXT, review_state TEXT, person_id UUID,
            reference_id UUID, removed INTEGER, undo_request_id UUID)
    """)
    await pool.execute("INSERT INTO people VALUES ($1,'Example')", person)
    await pool.execute("INSERT INTO face_detections VALUES ($1,0,NULL,'auto',false)", event)
    path = f"/{event}/review/v2"
    action = dict(request_id=str(uuid4()), expected_revision=0, evidence_id="a"*64,
                  action="label", person_id=str(person))
    fake = SimpleNamespace(web="/api/face/detections"+path, phone=EVENTS+path, calls=[],
                           command=action, change={}, record=True, on_read=None, fail=False)

    async def handler(request):
        assert "Authorization" not in request.headers
        phone = request.headers.get("X-Haven-Review-Phone")
        fake.calls.append(phone)
        if fake.fail:
            return web.Response(status=404, text="private")
        if request.method == "GET":
            if fake.on_read:
                await fake.on_read()
            return web.json_response(dict(id=str(event), revision=0, person_id=None, person_name=None,
                review_state="auto", embedding_contributed=False, actions=["label","dismiss"],
                crop_jpeg=base64.b64encode(JPEG).decode(), evidence_id="a"*64, undo=None) | fake.change)
        body = await request.json()
        assert body == action
        if fake.record:
            await pool.execute("UPDATE face_detections SET revision=1, person_id=$1, review_state='confirmed'", person)
            await pool.execute("""
                INSERT INTO face_reviews VALUES ($1,$2,1,$3,$4,'label','confirmed',$5,NULL,0,NULL)
                ON CONFLICT DO NOTHING
            """, action["request_id"], event, phone,
                sha256(face_review.Action(**body).model_dump_json().encode()).digest(), person)
        return web.json_response(dict(id=str(event), revision=1, person_id=str(person),
            person_name="Example", review_state="confirmed", embedding_contributed=False,
            action="label", request_id=body["request_id"], reference_id=None, removed=0,
            undo_request_id=None) | fake.change)

    app = web.Application()
    app.router.add_route("*", "/api/detections"+path, handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    monkeypatch.setattr(face, "FACE_REC_API_BASE", f"http://127.0.0.1:{runner.addresses[0][1]}")
    try:
        yield fake
    finally:
        await runner.cleanup()


async def test_review_preview_and_receipt_require_current_grant(client, reviews):
    uid, phone = await pair(client)
    _, wall = await display(client)
    path = reviews.phone
    await people(uid, "read")
    for headers in (phone, wall):
        assert (await client.get(path, headers=headers)).status_code == 403
        assert (await client.post(path, json=reviews.command, headers=headers)).status_code == 403
    await people(uid, "review")
    assert (await client.get("http://agent" + path, headers=phone)).status_code == 403
    assert (await client.get(path)).status_code == 401
    assert not reviews.calls
    read = await client.get(path, headers=phone)
    assert read.status_code == 200 and "no-store" in read.headers["cache-control"]
    assert reviews.calls == [str(uid)]
    reviews.on_read = lambda: people(uid, "read")
    response = await client.get(path, headers=phone)
    assert response.status_code == 403 and "crop_jpeg" not in response.text
    await people(uid, "review")
    reviews.on_read = None
    client.headers.update(phone)
    for change in (dict(id=str(uuid4())), dict(snapshot_path="private"), dict(crop_jpeg="broken")):
        reviews.change = change
        assert (await client.get(path)).status_code == 502
    reviews.change = {}
    reviews.record = False
    assert (await client.post(path, json=reviews.command)).status_code == 409
    reviews.record = True
    for change in (dict(id=str(uuid4())), dict(person_name="Wrong"), dict(revision=2),
                   dict(request_id=str(uuid4())), dict(embedding_contributed=0), dict(reference_id=str(uuid4()))):
        reviews.change = change
        assert (await client.post(path, json=reviews.command)).status_code == 502
    reviews.change = {}
    reply = await client.post(path, json=reviews.command)
    assert reply.status_code == 200 and reply.json()["person_id"] == reviews.command["person_id"]
    assert "no-store" in reply.headers["cache-control"]


async def test_dashboard_reviews_reject_paired_headers_and_never_downgrade(reviews):
    app = FastAPI()
    app.include_router(face.router, prefix="/api")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://agent") as http:
        for headers in ({"Authorization":"Bearer test"}, {"Origin":"https://other"},
                        {"Sec-Fetch-Site":"cross-site"}):
            assert (await http.get(reviews.web, headers=headers)).status_code == 403
            assert (await http.post(reviews.web, headers=headers, json=reviews.command)).status_code == 403
            for route in ("confirm", "reject"):
                old = reviews.web.replace("review/v2", route)
                assert (await http.post(old, headers=headers, json={})).status_code == 403
        assert (await http.post(reviews.web, json=dict(reviews.command, enroll=True))).status_code == 422
        assert not reviews.calls
        reviews.fail = True
        failed = await http.post(reviews.web, json=reviews.command)
        assert failed.status_code == 404 and "private" not in failed.text
        assert reviews.calls == [None]
        reviews.fail = False
        assert (await http.get(reviews.web)).status_code == 200
        reply = await http.post(reviews.web, json=reviews.command)
        assert reply.status_code == 200 and reply.json()["person_id"] == reviews.command["person_id"]


async def test_dashboard_legacy_confirmation_requires_recorded_result(reviews, pool, monkeypatch):
    from fastapi.responses import JSONResponse
    from unittest.mock import AsyncMock
    event = reviews.web.split("/")[-3]
    path = reviews.web.replace("review/v2", "confirm")
    target = dict(person_id=reviews.command["person_id"])
    receipt = dict(target, detection_id=event, person_name="Example", embedding_contributed=False)
    monkeypatch.setattr(face, "_forward_json", AsyncMock(return_value=JSONResponse(receipt)))
    app = FastAPI()
    app.include_router(face.router, prefix="/api")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://agent") as http:
        assert (await http.post(path, json=target)).status_code == 502
        await pool.execute("UPDATE face_detections SET person_id=$1, review_state='confirmed'", target["person_id"])
        assert (await http.post(path, json=target)).json() == receipt
        await pool.execute("UPDATE face_detections SET embedding_contributed=true")
        assert (await http.post(path, json=target)).status_code == 502
