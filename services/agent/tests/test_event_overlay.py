"""The paired overlay of a recorded event: boxes, paths and shapes for a phone.

Every event, name, shape and address here is hand-written. The worker is a
stand-in that answers the two paths the route reads.
"""
import gzip
import json
from argparse import Namespace

from aiohttp import web
import pytest

from selene_agent.api import camera_events, event_overlay
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_event_playback import BASE, CAR, CAT, PRIVATE, WALK, events, private, report
from tests.test_pairing import client  # noqa: F401
from tests.test_rooms import pair

PATH = f"{BASE}/{WALK}/overlay"
STILL = [0.6, 0.3, 0.7, 0.5]
# Nothing below may reach a phone.
HIDDEN = ("score", "evidence", "strength", "a1", "l1", "updated_at", "revision", "t1", "t2", "kinds", "Taylor",
          "aa11bb22", "look", "0.91")


def walk(start, end, step=250, dx=0.01):
    """A box moving right at a steady pace."""
    return [dict(t=t, box=[round(0.1 + dx * i, 4), 0.2, round(0.2 + dx * i, 4), 0.6], score=0.91)
            for i, t in enumerate(range(start, end + 1, step))]


def stand(start, end, box, step=250):
    return [dict(t=t, box=list(box), score=0.91) for t in range(start, end + 1, step)]


def moving_report(event=WALK):
    """The shared report with paths worth thinning: a steady walk, a joined piece with a lapse, a parked car."""
    data = report(event)
    tracks = {t["id"]: t for t in data["analysis"]["tracks"]}
    tracks["t1"]["points"] = walk(1500, 6500)
    tracks["t2"]["points"] = stand(9500, 10500, [0.5, 0.2, 0.6, 0.6]) + stand(12000, 12500, [0.52, 0.2, 0.62, 0.6])
    tracks["t3"]["points"] = stand(500, 41000, STILL, 500)
    tracks["t3"]["points"][7]["box"] = [0.1, 0.1, 0.9, 0.9]  # One stray reading of the parked car.
    return data


def shapes(revision=4):
    """A worker GET /cameras/<id>/zones answer."""
    return dict(
        camera="porch", revision=revision, updated_at="2026-12-19T08:00:00+00:00", events=12,
        kinds=["property", "street", "driveway", "door", "other", "ignore"],
        areas=[dict(id="a1", name="Front yard", kind="property", points=[[0.1, 0.5], [0.9, 0.5], [0.9, 1.0], [0.1, 1.0]]),
               dict(id="a2", name="Road", kind="ignore", points=[[0.0, 0.0], [1.0, 0.0], [1.0, 0.2]]),
               dict(id="a3", name="Odd", kind="moat", points=[[0.2, 0.2], [0.3, 0.2], [0.3, 0.33333]]),
               dict(id="a4", name="Too few", kind="door", points=[[0.2, 0.2], [0.3, 0.2]])],
        lines=[dict(id="l1", name="Kerb", inside="left", points=[[0.0, 0.45], [1.0, 0.5]]),
               dict(id="l2", name="Bent", inside="up", kind="tunnel", points=[[0.0, 0.1], [2, -1]]),
               dict(id="l4", name="Porch", inside="right", kind="doorway", points=[[0.2, 0.3], [0.3, 0.3]]),
               dict(id="l5", name="Side", inside="left", kind="passage", points=[[0.9, 0.0], [0.9, 1.0]]),
               dict(id="l3", name="Bad", inside="left", points=[[0.0, 0.1], "x"])],
    )


@pytest.fixture
async def worker(monkeypatch):
    fake = Namespace(calls=[], status={}, hook=None, reports={WALK: moving_report(), CAT: moving_report(CAT)},
                     zones=shapes())

    async def handler(request):
        fake.calls.append(request.path)
        if fake.hook:
            await fake.hook(request.path)
        if request.path in fake.status:
            if fake.status[request.path] == 302:
                raise web.HTTPFound("/leak")
            return web.json_response({"detail": "The recordings share is unavailable"}, status=fake.status[request.path])
        if request.path == "/cameras/porch/zones":
            return web.json_response(fake.zones)
        event = request.path.removeprefix("/events/")
        if event in fake.reports:
            return web.json_response(fake.reports[event])
        return web.json_response({"detail": "Not Found"}, status=404)

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    monkeypatch.setattr(camera_events, "CAMERA_URL", f"http://127.0.0.1:{runner.addresses[0][1]}")
    try:
        yield fake
    finally:
        await runner.cleanup()


def step(t, i):
    return [t, round(0.1 + 0.01 * i, 4), 0.2, round(0.2 + 0.01 * i, 4), 0.6]


async def test_overlay_is_what_the_phone_draws(client, worker):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    result = await client.get(PATH)
    assert result.status_code == 200
    private(result)
    assert not any(word in result.text for word in HIDDEN), result.text
    data = result.json()
    still = {"id": "s3", "order": 4, "static": True, "start_ms": 1000, "end_ms": 41500, "box": STILL, "pieces": []}
    flat = [0.1, 0.2, 0.2, 0.6]
    assert data == {
        "id": WALK, "camera": "porch", "state": "ready",
        "subjects": [
            {"id": "s1", "order": 0, "static": False, "start_ms": 2000, "end_ms": 13000, "box": None, "pieces": [
                # A steady walk of 21 boxes needs one point every two seconds. Times are on the video's clock.
                {"gap": None, "points": [step(2000, 0), step(4000, 8), step(6000, 16), step(7000, 20)]},
                # The second joined track, then the same track again after the detector lost it for 1.5 s.
                {"gap": "joined", "points": [[10000, 0.5, 0.2, 0.6, 0.6], [11000, 0.5, 0.2, 0.6, 0.6]]},
                {"gap": "lapse", "points": [[12500, 0.52, 0.2, 0.62, 0.6], [13000, 0.52, 0.2, 0.62, 0.6]]},
            ]},
            {"id": "s4", "order": 1, "static": False, "start_ms": 20500, "end_ms": 23500, "box": None, "pieces": [
                {"gap": None, "points": [[20500, *flat], [22500, *flat], [23500, *flat]]}]},
            {"id": "s6", "order": 2, "static": False, "start_ms": 33500, "end_ms": 36500, "box": None, "pieces": [
                {"gap": None, "points": [[33500, *flat], [35500, *flat], [36500, *flat]]}]},
            {"id": "s5", "order": 3, "static": False, "start_ms": 30500, "end_ms": 31500, "box": None, "pieces": [
                {"gap": None, "points": [[30500, *flat], [31500, *flat]]}]},
            # A parked car is one box for the time it was seen. Its stray reading is not the middle one.
            still,
        ],
        "zones": {"state": "current", "areas": [
            {"name": "Front yard", "kind": "property", "points": [[0.1, 0.5], [0.9, 0.5], [0.9, 1.0], [0.1, 1.0]]},
            {"name": "Road", "kind": "ignore", "points": [[0.0, 0.0], [1.0, 0.0], [1.0, 0.2]]},
            {"name": "Odd", "kind": "other", "points": [[0.2, 0.2], [0.3, 0.2], [0.3, 0.3333]]},
        ], "lines": [
            # A line stored before there were kinds, and one of a kind not known here, are boundaries.
            {"name": "Kerb", "inside": "left", "kind": "boundary", "points": [[0.0, 0.45], [1.0, 0.5]]},
            {"name": "Bent", "inside": "right", "kind": "boundary", "points": [[0.0, 0.1], [1.0, 0.0]]},
            {"name": "Porch", "inside": "right", "kind": "doorway", "points": [[0.2, 0.3], [0.3, 0.3]]},
            {"name": "Side", "inside": "left", "kind": "passage", "points": [[0.9, 0.0], [0.9, 1.0]]},
        ]},
    }
    assert worker.calls == [f"/events/{WALK}", "/cameras/porch/zones"]
    # `order` is the subject's place in the detail, where the cards and their colours come from.
    listed = (await client.get(f"{BASE}/{WALK}")).json()["subjects"]
    assert [s["id"] for s in listed] == [s["id"] for s in data["subjects"]]
    assert [s["order"] for s in data["subjects"]] == list(range(5))
    assert [(s["start_ms"], s["static"]) for s in listed] == [(s["start_ms"], s["static"]) for s in data["subjects"]]

    # Reports from before tracks were grouped: one subject per track, and no joined pieces.
    older = moving_report()
    del older["analysis"]["subjects"]
    older["video"]["offset_ms"] = 0
    worker.reports[WALK] = older
    data = (await client.get(PATH)).json()
    assert [(s["id"], s["order"], s["static"], len(s["pieces"])) for s in data["subjects"]] == [
        ("t1", 0, False, 1), ("t2", 1, False, 2), ("t4", 2, False, 1), ("t5", 3, False, 1), ("t6", 4, False, 1),
        ("t3", 5, True, 0)]
    assert [piece["gap"] for piece in data["subjects"][1]["pieces"]] == [None, "lapse"]
    assert data["subjects"][0]["pieces"][0]["points"][0] == step(1500, 0)

    # Nothing here can be written.
    for method in ("post", "put", "patch", "delete"):
        assert (await getattr(client, method)(PATH)).status_code == 405


async def test_shapes_only_while_they_are_the_tagged_ones(client, worker):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    blank = {"areas": [], "lines": []}

    # Redrawn since the event was tagged: today's shapes would contradict its tags.
    worker.zones = shapes(revision=5)
    data = (await client.get(PATH)).json()
    assert data["zones"] == {"state": "changed"} | blank and data["state"] == "ready" and len(data["subjects"]) == 5

    # The shapes could not be read. The boxes still draw.
    for status in (500, 503, 404, 302):
        worker.status = {"/cameras/porch/zones": status}
        result = await client.get(PATH)
        private(result)
        assert result.json()["zones"] == {"state": "unavailable"} | blank and result.json()["state"] == "ready"
    worker.status = {}
    worker.zones = ["not", "shapes"]
    assert (await client.get(PATH)).json()["zones"] == {"state": "unavailable"} | blank
    worker.zones = shapes()

    # An event that was never tagged asks for no shapes.
    del worker.reports[WALK]["analysis"]["zones"]
    worker.calls.clear()
    assert (await client.get(PATH)).json()["zones"] == {"state": "none"} | blank
    assert worker.calls == [f"/events/{WALK}"]


async def test_nothing_to_draw_and_too_much_to_draw(client, worker, monkeypatch):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    empty = {"id": WALK, "camera": "porch", "state": "none", "subjects": [],
             "zones": {"state": "none", "areas": [], "lines": []}}

    # No clip was kept, or nothing was analysed.
    kept = worker.reports[WALK]
    worker.reports[WALK] = kept | {"has_video": False}
    worker.calls.clear()
    assert (await client.get(PATH)).json() == empty
    assert worker.calls == [f"/events/{WALK}"]
    worker.reports[WALK] = {k: v for k, v in kept.items() if k != "analysis"} | {"state": "recorded"}
    assert (await client.get(PATH)).json() == empty

    # Unreadable points are left out. A subject with none is not listed.
    odd = moving_report()
    tracks = odd["analysis"]["tracks"]
    tracks[0]["points"] = [dict(t=1500, box=[0.3, 0.9, 0.1, 0.2]), dict(t="2000", box=[0, 0, 1, 1]), dict(t=2500, box=[0, 0, 1]),
                           dict(t=3000, box=[-1, 0.5, 2, 0.75]), "x", dict(t=True, box=[0, 0, 1, 1]),
                           dict(t=2750, box=[0, 0, None, 1]), dict(t=100, box=[0.2, 0.2, 0.4, 0.4])]
    tracks[1]["points"] = None
    tracks[3]["points"] = []
    worker.reports[WALK] = odd
    data = (await client.get(PATH)).json()
    assert [s["id"] for s in data["subjects"]] == ["s1", "s6", "s5", "s3"]
    # In time order, inside the picture, corners the right way round, never before the video starts.
    assert data["subjects"][0]["pieces"] == [
        {"gap": None, "points": [[600, 0.2, 0.2, 0.4, 0.4]]},
        {"gap": "lapse", "points": [[2000, 0.1, 0.2, 0.3, 0.9]]},
        {"gap": "lapse", "points": [[3500, 0.0, 0.5, 1.0, 0.75]]}]

    # A looser fit is tried before giving up.
    curved = moving_report()
    curved["analysis"]["tracks"][0]["points"] = [
        dict(t=1500 + 250 * i, box=[0.1 + 0.003 * (i % 2), 0.2, 0.2 + 0.003 * (i % 2), 0.6]) for i in range(21)]
    worker.reports[WALK] = curved
    first = (await client.get(PATH)).json()["subjects"][0]["pieces"][0]["points"]
    assert len(first) == 21
    monkeypatch.setattr(event_overlay, "MAX_POINTS", 30)
    data = (await client.get(PATH)).json()
    assert data["state"] == "ready" and len(data["subjects"][0]["pieces"][0]["points"]) == 4

    # More moved than a phone should draw: only the still boxes are sent, and the app says so.
    monkeypatch.setattr(event_overlay, "MAX_POINTS", 5)
    data = (await client.get(PATH)).json()
    assert data["state"] == "too_large" and [s["id"] for s in data["subjects"]] == ["s3"]
    assert data["zones"]["state"] == "current"


def test_thinning_keeps_the_line_within_tolerance():
    # A swaying walk that turns and slows: every point left out lies on the line between its kept neighbours.
    points = [(t, x, 0.2 + 0.0004 * (i % 3), x + 0.1, 0.6)
              for i, t in enumerate(range(0, 20000, 200))
              for x in [0.1 + (0.004 * i if i < 50 else 0.2 + 0.0005 * (i - 50)) + 0.003 * ((i % 5) - 2)]]
    for tolerance in event_overlay.TOLERANCES:
        kept = event_overlay._thin(points, tolerance)
        assert kept[0] == points[0] and kept[-1] == points[-1] and len(kept) < len(points)
        assert all(b[0] - a[0] <= event_overlay.MAX_STEP_MS for a, b in zip(kept, kept[1:]))
        for point in points:
            a = max((k for k in kept if k[0] <= point[0]), key=lambda k: k[0])
            b = min((k for k in kept if k[0] >= point[0]), key=lambda k: k[0])
            drawn = event_overlay._between(a, b, point[0])
            assert all(abs(u - v) <= tolerance + 1e-9 for u, v in zip(drawn, point[1:]))
    assert len(event_overlay._thin(points, 0.016)) < len(event_overlay._thin(points, 0.002))
    assert event_overlay._thin(points[:2], 0.002) == points[:2]

    # The bound holds for the whole answer: 200 subjects with 48 pieces each stay under the point limit or are dropped.
    busy = moving_report()
    busy["analysis"]["subjects"] = [
        dict(id=f"s{i}", label="person", type=None, tracks=["t1"], static=False, start=1500, end=6500) for i in range(400)]
    busy["analysis"]["tracks"][0]["points"] = [
        dict(t=1500 + 200 * i, box=[0.1 + 0.05 * (i % 2), 0.2, 0.3, 0.6]) for i in range(60)]
    shown = event_overlay.project(busy, None)
    assert shown["state"] == "too_large" and shown["subjects"] == []
    assert len(json.dumps(shown)) < 300


async def test_overlay_is_compressed_when_asked(client, worker):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    packed = await client.get(PATH, headers={"Accept-Encoding": "gzip"})
    assert packed.headers["content-encoding"] == "gzip" and packed.headers["vary"] == "Accept-Encoding"
    private(packed)
    plain = await client.get(PATH, headers={"Accept-Encoding": "identity"})
    assert "content-encoding" not in plain.headers and plain.json() == packed.json()
    assert int(packed.headers["content-length"]) < len(plain.content)
    refused = await client.get(PATH, headers={"Accept-Encoding": "gzip;q=0, identity"})
    assert "content-encoding" not in refused.headers
    # The module compresses what it sends. Nothing is stored.
    device = await device_registry.authenticate(phone["Authorization"].split()[1])
    reply = await event_overlay.overlay(device, WALK, "br, gzip")
    assert json.loads(gzip.decompress(reply.body)) == plain.json()
    # A short answer is sent as it is.
    worker.reports[WALK]["has_video"] = False
    assert "content-encoding" not in (await client.get(PATH, headers={"Accept-Encoding": "gzip"})).headers


async def test_overlay_needs_the_event_grant_for_that_camera(client, worker):
    uid, phone = await pair(client)
    other, phone2 = await pair(client)
    tablet, wall = await display(client)
    assert (await client.get(PATH)).status_code == 401
    assert (await client.get(PATH, headers=wall)).status_code == 403
    denied = await client.get(PATH, headers=phone)
    assert denied.status_code == 403 and denied.json() == {"detail": "event_access_required"}
    private(denied)
    # A Home Assistant snapshot grant is a different permission.
    assert await device_registry.set_cameras(uid, ["camera.porch"])
    assert (await client.get(PATH, headers=phone)).status_code == 403
    assert not worker.calls

    await events(uid, "porch")
    await events(other, "porch")
    assert (await client.get(PATH, headers=phone)).status_code == 200
    assert (await client.get(PATH, headers=wall)).status_code == 403
    worker.calls.clear()
    # Another camera, an unknown camera and a malformed id never reach the worker.
    for bad in (CAT, PRIVATE, "20200101-000000-garage", "bad", "20261220-101500-", "20261220-101500-Porch",
                "20261220-101500-porch%2F..%2F..%2Fcameras"):
        assert (await client.get(f"{BASE}/{bad}/overlay", headers=phone)).status_code in (403, 404)
    assert not worker.calls
    assert (await client.get(f"{BASE}/{CAR}/overlay", headers=phone)).json() == {"detail": "not_found"}

    # The worker can answer after the owner withdraws the camera, on either of its two reads.
    for slow in (f"/events/{WALK}", "/cameras/porch/zones"):
        async def withdraw(path, slow=slow):
            if path == slow:
                worker.hook = None
                await device_registry.set_event_cameras(uid, ["yard"])

        worker.hook = withdraw
        late = await client.get(PATH, headers=phone)
        assert late.status_code == 403 and late.json() == {"detail": "event_access_required"}
        private(late)
        assert (await client.get(PATH, headers=phone)).status_code == 403
        assert (await client.get(PATH, headers=phone2)).status_code == 200
        await events(uid, "porch")
    assert await device_registry.revoke(uid)
    assert (await client.get(PATH, headers=phone)).status_code == 401
    assert (await client.get(PATH, headers=phone2)).status_code == 200


async def test_overlay_when_the_worker_or_the_share_is_away(client, worker, monkeypatch):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    worker.status = {f"/events/{WALK}": 503}
    away = await client.get(PATH)
    assert away.status_code == 503 and away.json() == {"detail": "storage_unavailable"}
    private(away)
    # Worker faults and redirects are never followed or relayed.
    for status in (500, 302, 401, 403):
        worker.status = {f"/events/{WALK}": status}
        broken = await client.get(PATH)
        assert broken.status_code == 502 and broken.json() == {"detail": "camera_error"}
        private(broken)
    assert "/leak" not in worker.calls
    worker.status = {}
    # A report for another event or camera is refused.
    worker.reports[WALK] = moving_report(CAT)
    assert (await client.get(PATH)).status_code == 502
    worker.reports[WALK] = ["not", "a", "report"]
    assert (await client.get(PATH)).status_code == 502
    monkeypatch.setattr(camera_events, "CAMERA_URL", "http://127.0.0.1:9")
    down = await client.get(PATH)
    assert down.status_code == 503 and down.json() == {"detail": "camera_unavailable"}
    private(down)
