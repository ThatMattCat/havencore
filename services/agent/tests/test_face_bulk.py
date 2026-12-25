"""Bulk selection relay with a synthetic face service and disposable receipt tables."""

import base64
from hashlib import sha256
from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from selene_agent.api import face, face_bulk, face_review
from tests.test_device_registry import pool  # noqa: F401
from tests.test_visitors import JPEG

BASE = "/api/face"
DELETE, PREVIEW, REVIEW = (f"{BASE}/detections/bulk/v1/{name}" for name in ("delete", "preview", "review"))
ACCESS = BASE + "/people/bulk/v1/access"
OUTSIDE = ({"Authorization": "Bearer test"}, {"Origin": "https://other"}, {"Sec-Fetch-Site": "cross-site"})


@pytest.fixture
async def service(pool, monkeypatch):
    await pool.execute("""
        CREATE TABLE people (id UUID PRIMARY KEY, name TEXT, access_level TEXT DEFAULT 'unknown');
        CREATE TABLE face_detections (id UUID PRIMARY KEY, revision BIGINT DEFAULT 0, person_id UUID,
            review_state TEXT DEFAULT 'auto', embedding_contributed BOOL DEFAULT false);
        CREATE TABLE face_images (id UUID PRIMARY KEY, person_id UUID, detection_id UUID);
        CREATE TABLE face_reviews (request_id UUID PRIMARY KEY, detection_id UUID, revision BIGINT,
            phone_id UUID, request_hash BYTEA, action TEXT, review_state TEXT, person_id UUID,
            reference_id UUID, removed INTEGER, undo_request_id UUID)
    """)
    fake = SimpleNamespace(calls=[], status=200, reply={}, headers={})

    async def handler(request):
        assert "Authorization" not in request.headers and "X-Haven-Review-Phone" not in request.headers
        body = await request.json() if request.can_read_body else None
        fake.calls.append((request.method, request.path, dict(request.query), body))
        return web.json_response(fake.reply, status=fake.status, headers=fake.headers)

    app = web.Application()
    app.router.add_route("*", "/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    monkeypatch.setattr(face, "FACE_REC_API_BASE", f"http://127.0.0.1:{runner.addresses[0][1]}")
    try:
        yield fake
    finally:
        await runner.cleanup()


@pytest.fixture
async def http(service):
    app = FastAPI()
    app.include_router(face.router, prefix="/api")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="https://agent") as client:
        yield client


def dismiss(**change):
    return dict(request_id=str(uuid4()), expected_revision=0, evidence_id="a" * 64, action="dismiss") | change


def ids(count):
    return [str(uuid4()) for _ in range(count)]


async def test_selection_routes_are_dashboard_only_and_strict(service, http):
    key, other = ids(2)
    row = dict(id=key, revision=0)
    review = dict(id=key, command=dismiss())
    named = dict(id=other, command=dismiss(action="label", name="Robin"))
    images = f"{BASE}/people/{uuid4()}/images/bulk/v1/delete"
    valid = [
        ("GET", BASE + "/detections/matching/v1", None), ("GET", BASE + "/detections/facets/v1", None),
        ("POST", DELETE, dict(items=[row])), ("POST", PREVIEW, dict(ids=[key])),
        ("POST", REVIEW, dict(items=[review])), ("POST", images, dict(ids=[key])),
        ("POST", ACCESS, dict(ids=[key], access_level="guest")),
    ]
    for method, path, body in valid:
        for headers in OUTSIDE:
            assert (await http.request(method, path, headers=headers, json=body)).status_code == 403
    refused = [
        (DELETE, dict(items=[])), (DELETE, dict(items=[row, row])), (DELETE, dict(items=[dict(row, revision="0")])),
        (DELETE, dict(items=[row], scope="all_unknowns")), (DELETE, dict(items=[dict(id=key)])),
        (DELETE, dict(items=[dict(id=k, revision=0) for k in ids(face_bulk.MAX_EVENTS + 1)])),
        (PREVIEW, dict(ids=[])), (PREVIEW, dict(ids=[key, key])), (PREVIEW, dict(ids=[key], size=512)),
        (PREVIEW, dict(ids=ids(face_bulk.MAX_REVIEWS + 1))),
        (REVIEW, dict(items=[])), (REVIEW, dict(items=[review, review])),
        (REVIEW, dict(items=[review, dict(id=other, command=review["command"])])),
        (REVIEW, dict(items=[named, dict(id=key, command=dismiss(action="label", name="Sam"))])),
        (REVIEW, dict(items=[dict(id=key, command=dismiss(action="correct", person_id=other))])),
        (REVIEW, dict(items=[dict(id=key, command=dismiss(action="add_reference", person_id=other))])),
        (REVIEW, dict(items=[dict(review, enroll=True)])),
        (REVIEW, dict(items=[dict(id=k, command=dismiss()) for k in ids(face_bulk.MAX_REVIEWS + 1)])),
        (images, dict(ids=[])), (images, dict(ids=[key, key])), (images, dict(ids=[key], force=True)),
        (images, dict(ids=ids(face_bulk.MAX_IMAGES + 1))),
        (f"{BASE}/people/everyone/images/bulk/v1/delete", dict(ids=[key])),
        (ACCESS, dict(ids=[key])), (ACCESS, dict(ids=[key], access_level="owner")),
        (ACCESS, dict(ids=[key], access_level="guest", notes="x")),
        (ACCESS, dict(ids=ids(face_bulk.MAX_PEOPLE + 1), access_level="guest")),
    ]
    for path, body in refused:
        assert (await http.post(path, json=body)).status_code == 422, (path, body)
    for query in ("matching/v1?unknowns_only=true", "matching/v1?cursor=abc", "facets/v1?limit=5", "facets/v1?grouped=true"):
        assert (await http.get(f"{BASE}/detections/{query}")).status_code == 422
    assert not service.calls


async def test_selected_delete_relays_only_what_sql_confirms(service, http, pool):
    keys = ids(5)
    await pool.executemany("INSERT INTO face_detections (id) VALUES ($1)", [(key,) for key in keys[:3]])
    body = dict(items=[dict(id=key, revision=0) for key in keys])
    reported = ["deleted", "linked", "changed", "missing", "deleted"]
    good = dict(results=[dict(id=key, status=status) for key, status in zip(keys, reported)],
                deleted=2, files_unlinked=1)
    service.reply = good
    reply = await http.post(DELETE, json=body)
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    # The first row is still in SQL, so its reported removal is not relayed as one.
    assert reply.json() == dict(
        results=[dict(id=key, status=status) for key, status in
                 zip(keys, ["unconfirmed", "linked", "changed", "missing", "deleted"])],
        deleted=1, files_unlinked=1)
    assert service.calls == [("POST", "/api/detections/bulk/v1/delete", {}, body)]
    await pool.execute("DELETE FROM face_detections WHERE id=$1", keys[0])
    assert (await http.post(DELETE, json=body)).json() == good

    for bad in (dict(good, results=good["results"][::-1]), dict(good, results=good["results"][:-1]),
                dict(good, snapshot_path="private"), dict(good, deleted="2"), [],
                dict(good, results=[dict(item, snapshot_path="private") for item in good["results"]]),
                dict(good, results=[dict(item, status="purged") for item in good["results"]])):
        service.reply = bad
        refused = await http.post(DELETE, json=body)
        assert refused.status_code == 502 and "private" not in refused.text
    service.reply = dict(detail="private upstream text")
    for status, relayed in ((409, 409), (403, 403), (422, 422), (503, 503), (500, 502), (418, 502)):
        service.status = status
        failed = await http.post(DELETE, json=body)
        assert failed.status_code == relayed and "private" not in failed.text
        assert "no-store" in failed.headers["cache-control"]


async def test_selected_previews_pass_the_single_checks_one_by_one(service, http):
    crop = base64.b64encode(JPEG).decode()
    keys = ids(7)

    def preview(key, **change):
        return dict(id=key, revision=0, person_id=None, person_name=None, review_state="auto",
                    embedding_contributed=False, actions=["label", "dismiss"], crop_jpeg=crop,
                    evidence_id="a" * 64, undo=None) | change

    service.reply = dict(results=[
        dict(id=keys[0], status=200, preview=preview(keys[0])),
        dict(id=keys[1], status=409),
        dict(id=keys[2], status=200, preview=preview(keys[3])),
        dict(id=keys[3], status=200, preview=preview(keys[3], crop_jpeg="broken")),
        dict(id=keys[4], status=200, preview=preview(keys[4], snapshot_path="private")),
        dict(id=keys[5], status=500),
        dict(id=keys[6], status=200),
    ])
    reply = await http.post(PREVIEW, json=dict(ids=keys))
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    results = reply.json()["results"]
    assert [item["id"] for item in results] == keys
    assert [item["status"] for item in results] == [200, 409, 502, 502, 502, 502, 502]
    assert results[0]["preview"] == preview(keys[0])
    assert all("preview" not in item for item in results[1:]) and "private" not in reply.text
    assert service.calls == [("POST", "/api/detections/bulk/v1/preview", {}, dict(ids=keys))]
    service.reply = dict(results=service.reply["results"][1:])
    assert (await http.post(PREVIEW, json=dict(ids=keys))).status_code == 502


async def test_selected_reviews_relay_only_recorded_receipts(service, http, pool):
    person = uuid4()
    await pool.execute("INSERT INTO people (id, name) VALUES ($1, 'Example')", person)
    events = ids(5)
    await pool.executemany("INSERT INTO face_detections (id) VALUES ($1)", [(key,) for key in events])
    commands = [dismiss(action="label", person_id=str(person)) for _ in events]
    body = dict(items=[dict(id=key, command=command) for key, command in zip(events, commands)])

    def receipt(index, **change):
        return dict(id=events[index], revision=1, person_id=str(person), person_name="Example",
                    review_state="confirmed", embedding_contributed=False, action="label",
                    request_id=commands[index]["request_id"], reference_id=None, removed=0,
                    undo_request_id=None) | change

    for index in (0, 2):
        await pool.execute(
            "UPDATE face_detections SET revision=1, person_id=$1, review_state='confirmed' WHERE id=$2",
            person, events[index])
        await pool.execute(
            "INSERT INTO face_reviews VALUES ($1,$2,1,NULL,$3,'label','confirmed',$4,NULL,0,NULL)",
            commands[index]["request_id"], events[index],
            sha256(face_review.Action(**commands[index]).model_dump_json().encode()).digest(), person)
    service.reply = dict(results=[
        dict(id=events[0], status=200, receipt=receipt(0)),
        dict(id=events[1], status=200, receipt=receipt(1)),
        dict(id=events[2], status=200, receipt=receipt(2, person_name="Wrong")),
        dict(id=events[3], status=410),
        dict(id=events[4], status=500),
    ])
    reply = await http.post(REVIEW, json=body)
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    results = reply.json()["results"]
    # Recorded, claimed without a record, recorded under another name, expired photo, failed.
    assert [item["status"] for item in results] == [200, 409, 502, 410, 502]
    assert results[0]["receipt"] == receipt(0) and all("receipt" not in item for item in results[1:])
    assert service.calls == [("POST", "/api/detections/bulk/v1/review", {}, body)]
    service.reply = dict(results=service.reply["results"][::-1])
    assert (await http.post(REVIEW, json=body)).status_code == 502
    service.status, service.reply = 409, dict(detail="private upstream text")
    failed = await http.post(REVIEW, json=body)
    assert failed.status_code == 409 and "private" not in failed.text


async def test_selected_gallery_delete_and_access_are_confirmed_in_sql(service, http, pool):
    person, images = uuid4(), ids(4)
    await pool.executemany("INSERT INTO face_images (id, person_id) VALUES ($1, $2)",
                           [(images[0], person), (images[2], person)])
    path = f"{BASE}/people/{person}/images/bulk/v1/delete"
    reported = ["deleted", "deleted", "protected", "missing"]
    service.reply = dict(results=[dict(id=key, status=status) for key, status in zip(images, reported)],
                         deleted=2, removed=3)
    reply = await http.post(path, json=dict(ids=images))
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    assert reply.json() == dict(
        results=[dict(id=key, status=status) for key, status in
                 zip(images, ["unconfirmed", "deleted", "protected", "missing"])],
        deleted=1, removed=3)
    assert service.calls == [("POST", f"/api/people/{person}/images/bulk/v1/delete", {}, dict(ids=images))]
    service.reply = dict(service.reply, path="private")
    assert (await http.post(path, json=dict(ids=images))).status_code == 502
    service.status = 404
    assert (await http.post(path, json=dict(ids=images))).status_code == 404

    service.calls.clear()
    service.status = 200
    saved, stale, ghost = ids(3)
    await pool.executemany("INSERT INTO people (id, name, access_level) VALUES ($1, $2, $3)",
                           [(saved, "Saved", "blocked"), (stale, "Stale", "guest")])
    body = dict(ids=[saved, stale, ghost], access_level="blocked")
    service.reply = dict(results=[dict(id=saved, status="updated"), dict(id=stale, status="updated"),
                                  dict(id=ghost, status="missing")], updated=2)
    reply = await http.post(ACCESS, json=body)
    assert reply.json() == dict(results=[dict(id=saved, status="updated"), dict(id=stale, status="unconfirmed"),
                                         dict(id=ghost, status="missing")], updated=1)
    assert service.calls == [("POST", "/api/people/bulk/v1/access", {}, body)]
    service.reply = dict(service.reply, results=service.reply["results"][:2])
    assert (await http.post(ACCESS, json=body)).status_code == 502


async def test_history_relays_filters_and_only_the_paging_headers(service, http):
    service.reply = [dict(id=str(uuid4()), revision=2)]
    service.headers = {"X-Total-Count": "12", "X-Next-Cursor": "abc_-=", "X-Private": "secret"}
    query = dict(limit="50", linked="false", outcome="unknown", cursor="abc", captured_after="2026-12-01T00:00:00Z")
    reply = await http.get(BASE + "/detections", params=query)
    assert reply.status_code == 200 and reply.json() == service.reply
    assert (reply.headers["x-total-count"], reply.headers["x-next-cursor"]) == ("12", "abc_-=")
    assert "x-private" not in reply.headers
    assert service.calls == [("GET", "/api/detections", query, None)]
    service.headers = {"X-Total-Count": "many", "X-Next-Cursor": "a b"}
    reply = await http.get(BASE + "/detections", params=query)
    assert reply.status_code == 200 and not {"x-total-count", "x-next-cursor"} & set(reply.headers)
    service.status, service.headers = 400, {"X-Total-Count": "12"}
    reply = await http.get(BASE + "/detections", params=query)
    assert reply.status_code == 400 and "x-total-count" not in reply.headers


async def test_matching_keys_and_facets_are_checked_before_relay(service, http):
    key = dict(id=str(uuid4()), revision=3, linked=False, open=True, outcome="unknown", review_state="auto")
    good = dict(total=7, truncated=True, items=[key])
    service.reply = good
    path = BASE + "/detections/matching/v1"
    query = dict(linked="false", camera="camera.demo", min_quality="0.4", limit="1")
    reply = await http.get(path, params=query)
    assert reply.status_code == 200 and reply.json() == good and "no-store" in reply.headers["cache-control"]
    assert service.calls == [("GET", "/api/detections/matching/v1", query, None)]
    for bad in (dict(good, items=[dict(key, snapshot_path="private")]), dict(good, total="7"),
                dict(good, items=[dict(key, revision=None)]), dict(good, items=[dict(key, outcome="private")]), []):
        service.reply = bad
        refused = await http.get(path)
        assert refused.status_code == 502 and "private" not in refused.text

    person = str(uuid4())
    counts = dict(total=3, open=1, linked=1, unlinked=2, cameras={"camera.demo": 3},
                  outcomes=dict(identified=1, unknown=2), review_states=dict(auto=2, rejected=1),
                  people={person: 1})
    service.reply = counts
    service.calls.clear()
    reply = await http.get(BASE + "/detections/facets/v1", params=dict(outcome="unknown"))
    assert reply.status_code == 200 and reply.json() == counts and "no-store" in reply.headers["cache-control"]
    assert service.calls == [("GET", "/api/detections/facets/v1", dict(outcome="unknown"), None)]
    for bad in (dict(counts, people={"everyone": 1}), dict(counts, paths=["private"]), dict(counts, total=-1)):
        service.reply = bad
        assert (await http.get(BASE + "/detections/facets/v1")).status_code == 502
    service.status, service.reply = 400, dict(detail="private upstream text")
    refused = await http.get(path, params=dict(outcome="stranger"))
    assert refused.status_code == 400 and "private" not in refused.text
