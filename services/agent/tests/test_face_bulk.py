"""Bulk selection relay with a synthetic face service and disposable household tables."""

from types import SimpleNamespace
from uuid import uuid4

from aiohttp import web
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient
import pytest

from selene_agent.api import face, face_bulk
from tests.test_device_registry import pool  # noqa: F401

BASE = "/api/face"
ACCESS = BASE + "/people/bulk/v1/access"
OUTSIDE = ({"Authorization": "Bearer test"}, {"Origin": "https://other"}, {"Sec-Fetch-Site": "cross-site"})


@pytest.fixture
async def service(pool, monkeypatch):
    await pool.execute("""
        CREATE TABLE people (id UUID PRIMARY KEY, name TEXT, access_level TEXT DEFAULT 'unknown');
        CREATE TABLE face_images (id UUID PRIMARY KEY, person_id UUID)
    """)
    fake = SimpleNamespace(calls=[], status=200, reply={})

    async def handler(request):
        assert "Authorization" not in request.headers and "X-Haven-Review-Phone" not in request.headers
        body = await request.json() if request.can_read_body else None
        fake.calls.append((request.method, request.path, dict(request.query), body))
        return web.json_response(fake.reply, status=fake.status)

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


def ids(count):
    return [str(uuid4()) for _ in range(count)]


async def test_selection_routes_are_dashboard_only_and_strict(service, http):
    key, = ids(1)
    images = f"{BASE}/people/{uuid4()}/images/bulk/v1/delete"
    for path, body in ((images, dict(ids=[key])), (ACCESS, dict(ids=[key], access_level="guest"))):
        for headers in OUTSIDE:
            assert (await http.post(path, headers=headers, json=body)).status_code == 403
    refused = [
        (images, dict(ids=[])), (images, dict(ids=[key, key])), (images, dict(ids=[key], force=True)),
        (images, dict(ids=ids(face_bulk.MAX_IMAGES + 1))),
        (f"{BASE}/people/everyone/images/bulk/v1/delete", dict(ids=[key])),
        (ACCESS, dict(ids=[key])), (ACCESS, dict(ids=[key], access_level="owner")),
        (ACCESS, dict(ids=[key], access_level="guest", notes="x")),
        (ACCESS, dict(ids=ids(face_bulk.MAX_PEOPLE + 1), access_level="guest")),
    ]
    for path, body in refused:
        assert (await http.post(path, json=body)).status_code == 422, (path, body)
    assert not service.calls


async def test_selected_gallery_delete_and_access_are_confirmed_in_sql(service, http, pool):
    person, images = uuid4(), ids(4)
    await pool.executemany("INSERT INTO face_images (id, person_id) VALUES ($1, $2)",
                           [(images[0], person), (images[2], person)])
    path = f"{BASE}/people/{person}/images/bulk/v1/delete"
    reported = ["deleted", "deleted", "protected", "missing"]
    service.reply = dict(results=[dict(id=key, status=status) for key, status in zip(images, reported)],
                         deleted=2)
    reply = await http.post(path, json=dict(ids=images))
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    # The first photo is still in SQL, so its reported removal is not relayed as one.
    assert reply.json() == dict(
        results=[dict(id=key, status=status) for key, status in
                 zip(images, ["unconfirmed", "deleted", "protected", "missing"])],
        deleted=1)
    assert service.calls == [("POST", f"/api/people/{person}/images/bulk/v1/delete", {}, dict(ids=images))]
    good = service.reply
    for bad in (dict(good, path="private"), dict(good, removed=3), dict(good, deleted="2"), [],
                dict(good, results=good["results"][::-1]), dict(good, results=good["results"][:-1]),
                dict(good, results=[dict(item, status="purged") for item in good["results"]])):
        service.reply = bad
        refused = await http.post(path, json=dict(ids=images))
        assert refused.status_code == 502 and "private" not in refused.text
    service.reply = dict(detail="private upstream text")
    for status, relayed in ((404, 404), (409, 409), (403, 403), (422, 422), (503, 503), (500, 502), (418, 502)):
        service.status = status
        failed = await http.post(path, json=dict(ids=images))
        assert failed.status_code == relayed and "private" not in failed.text
        assert "no-store" in failed.headers["cache-control"]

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
