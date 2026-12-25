"""The dashboard's relay to the camera worker, against a hand-written worker.

What must survive the relay: cache headers and validators of pictures, the
browser's conditional request and the worker's 304, the list's query, and
the small JSON bodies of PUT and POST.
"""
import json

from aiohttp import web
from fastapi import FastAPI
import httpx
import pytest

from selene_agent.api import camera_events

JPEG = b"\xff\xd8synthetic\xff\xd9"
ETAG = '"0123abcd"'
FOREVER = "private, max-age=31536000, immutable"


@pytest.fixture
async def relay(monkeypatch):
    seen = []

    async def picture(request):
        seen.append(("GET", request.path_qs, dict(request.headers), None))
        headers = {"ETag": ETAG, "Cache-Control": FOREVER if request.query.get("v") else "private, no-cache"}
        if request.headers.get("If-None-Match") == ETAG:
            return web.Response(status=304, headers=headers)
        return web.Response(body=JPEG, content_type="image/jpeg", headers=headers)

    async def live(request):
        seen.append(("GET", request.path_qs, dict(request.headers), None))
        headers = {"ETag": '"frame-7"', "Cache-Control": "no-store", "X-Frame-Age-Ms": "240"}
        if request.headers.get("If-None-Match") == '"frame-7"':
            return web.Response(status=304, headers=headers)
        return web.Response(body=JPEG, content_type="image/jpeg", headers=headers)

    async def listing(request):
        seen.append(("GET", request.path_qs, dict(request.headers), None))
        return web.json_response({"events": [], "next": None, "total": 0}, headers={"ETag": '"never-passed"'})

    async def body(request):
        raw = await request.read()
        seen.append((request.method, request.path_qs, dict(request.headers), raw))
        return web.json_response({"got": json.loads(raw) if raw else None})

    app = web.Application()
    app.router.add_get("/events/{event}/thumb.jpg", picture)
    app.router.add_get("/live.jpg", live)
    app.router.add_get("/events/page", listing)
    for path in ("/events/selection", "/jobs", "/record", "/notes"):
        app.router.add_route("*", path, body)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    monkeypatch.setattr(camera_events, "CAMERA_URL", f"http://127.0.0.1:{port}")
    api = FastAPI()
    api.include_router(camera_events.router, prefix="/api")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=api), base_url="http://dashboard") as client:
        yield client, seen
    await runner.cleanup()


async def test_a_small_picture_is_fetched_once_and_then_answers_304(relay):
    client, seen = relay
    url = "/api/camera-events/events/20261220-101500-porch/thumb.jpg?kind=subject&size=1&v=0123456789abcdef"
    first = await client.get(url)
    assert (first.status_code, first.content, first.headers["content-type"]) == (200, JPEG, "image/jpeg")
    assert first.headers["etag"] == ETAG
    assert first.headers["cache-control"] == FOREVER
    again = await client.get(url, headers={"If-None-Match": ETAG})
    assert (again.status_code, again.content) == (304, b"")
    assert again.headers["etag"] == ETAG
    assert again.headers["cache-control"] == FOREVER
    assert "content-type" not in again.headers
    assert seen[-1][2]["If-None-Match"] == ETAG
    assert seen[-1][1].endswith("?kind=subject&size=1&v=0123456789abcdef")
    # Without the version in the address the browser is told to ask each time.
    plain = await client.get("/api/camera-events/events/20261220-101500-porch/thumb.jpg")
    assert plain.headers["cache-control"] == "private, no-cache"


async def test_an_unchanged_live_picture_costs_no_bytes(relay):
    client, _ = relay
    first = await client.get("/api/camera-events/live.jpg?camera=porch")
    assert (first.status_code, first.headers["etag"], first.headers["x-frame-age-ms"]) == (200, '"frame-7"', "240")
    assert first.headers["cache-control"] == "no-store"
    again = await client.get("/api/camera-events/live.jpg?camera=porch", headers={"If-None-Match": '"frame-7"'})
    assert (again.status_code, again.content, again.headers["x-frame-age-ms"]) == (304, b"", "240")


async def test_the_lists_filters_pass_and_json_carries_no_validators(relay):
    client, seen = relay
    found = await client.get("/api/camera-events/events/page?limit=50&days=1&level=notable,concern&who=is%3AAnn%20Lee&q=front+door")
    assert found.json() == {"events": [], "next": None, "total": 0}
    assert "etag" not in found.headers
    assert seen[-1][1] == "/events/page?limit=50&days=1&level=notable,concern&who=is:Ann+Lee&q=front+door" or (
        "level=notable%2Cconcern" in seen[-1][1] and "who=is%3AAnn" in seen[-1][1] and "q=front" in seen[-1][1]
    )


async def test_put_and_post_bodies_reach_the_worker(relay):
    client, seen = relay
    body = {"filter": {"level": ["notable"], "look": True}, "except": ["20261220-101500-porch"], "list": True}
    sent = await client.post("/api/camera-events/events/selection", json=body)
    assert sent.json() == {"got": body}
    assert seen[-1][2]["Content-Type"] == "application/json"
    job = await client.post("/api/camera-events/jobs", json={"action": "delete", "ids": ["20261220-101500-porch"]})
    assert job.json()["got"]["action"] == "delete"
    # A POST without a body stays one.
    bare = await client.post("/api/camera-events/record?seconds=15&camera=porch")
    assert bare.json() == {"got": None}
    assert seen[-1][1] == "/record?seconds=15&camera=porch"
    put = await client.put("/api/camera-events/notes", json={"household": "Deliveries before noon"})
    assert put.json() == {"got": {"household": "Deliveries before noon"}}


async def test_a_body_too_large_is_refused_before_the_worker(relay):
    client, seen = relay
    before = len(seen)
    big = await client.post("/api/camera-events/jobs", content=b"x" * (camera_events._MAX_BODY + 1),
                            headers={"Content-Type": "application/json"})
    assert big.status_code == 413
    assert len(seen) == before
    assert (await client.get("/api/camera-events/events/../secret")).status_code in (404, 400)
