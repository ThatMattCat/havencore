"""Synthetic camera worker, real pairings and grants, isolated household tables.

Every event, name, picture and address here is hand-written. The shapes follow
the worker's `/events` rows and `event.json` reports.
"""
import asyncio
from argparse import Namespace

from aiohttp import web
from fastapi import FastAPI
import httpx
import pytest

from selene_agent.api import camera_events, event_playback
from selene_agent.devices import run
from selene_agent.utils.device_registry import MAX_EVENT_CAMERAS, device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import client, ME  # noqa: F401
from tests.test_permissions import HEADERS as DASHBOARD, access, load, role, write
from tests.test_rooms import pair

BASE = "/api/companion/pairing/camera-events"
WALK = "20261220-101500-porch"
BEFORE = "20261220-101330-porch"
CAR = "20261220-093000-porch"
QUIET = "20261219-220000-porch"
OLD = "20261218-070000-porch"
CAT = "20261220-111500-yard"
PRIVATE = "20261220-120000-garage"
JPEG = b"\xff\xd8synthetic\xff\xd9"
# The worker's small pictures of an event and the version its row carries.
VERSION = "0123456789abcdef"
SMALL = {(kind, size): b"\xff\xd8" + f"{kind}-{size}".encode() + b"\xff\xd9"
         for kind in ("subject", "wide") for size in ("1", "2")}
FOREVER = "private, max-age=31536000, immutable"
THUMBS = dict(v=VERSION, shows="subject", wide=[480, 135], subject="s1", label="person", why="verdict",
              box=[0.4, 0.25, 0.6, 0.75], wide_box=[0.2, 0.3, 0.3, 0.7])
SHOWN = THUMBS  # Every field of a row's `thumbs` reaches the phone as it is.
VIDEO = bytes(range(256)) * 1024  # Not a real clip. Only the bytes and their ranges matter.
# Nothing below may reach a phone.
SECRETS = ("rtsp://", "192.0.2.", "viewer:secret", "binary_sensor", "/srv/", "synthetic-model",
           "smb://", "127.0.0.1", "facts", "Traceback")


def summary(event, *, state="analysed", clear=None, labels=None, level="none", reason="Nothing notable.",
            by="rule:nothing_moving", names=(), tracks=0, faces=0, video=True, tags=None, seen=None, **extra):
    """One worker /events row, with the fields a phone must never receive."""
    row = dict(
        id=event, camera=event[16:], version=3, pre_roll_ms=30000, duration_ms=42000, closed="quiet",
        started_at=f"{event[:4]}-{event[4:6]}-{event[6:8]}T{event[9:11]}:{event[11:13]}:00.250000+00:00",
        state=state, labels=labels or {}, names=list(names), tracks=tracks, faces=faces,
        has_video=video, bytes=4096, stored="local",
        trigger=dict(source="sensors", sensors=[dict(kind="person", entity="binary_sensor.porch_person", on=0, off=9000)]),
        recording_error="OSError: rtsp://viewer:secret@192.0.2.9:554/main refused",
        analysis_error="FileNotFoundError: /srv/private/clear/0.mp4",
        context=dict(v=1, subjects=[dict(id="s1", label="person", who="recognised", name="Jordan")]),
        feedback=dict(right=False, note="Traceback is private", at="2026-12-20T11:00:00+00:00"),
    )
    if clear is not None:
        row["clear_labels"] = clear
    if level != "missing":
        row["verdict"] = dict(level=level, reason=reason, by=by, at="2026-12-20T10:16:10+00:00")
        if seen:
            row["verdict"].update(pictures=True, seen=seen)
    if tags is not None:
        row["zones"] = dict(revision=4, tags=tags, ignored=0)
    if video:
        row["video"] = dict(file="play.mp4", offset_ms=-500, size=[3840, 1080], bytes=len(VIDEO))
    else:
        row["freed_bytes"] = 123456
    return row | extra


def points(start, end):
    return [dict(t=t, box=[0.1, 0.2, 0.2, 0.6], score=0.9) for t in range(start, end + 1, 500)]


def report(event=WALK):
    """A worker event.json as GET /events/<id> returns it."""
    zones = dict(tags=["on_property"], crossings=[], summary="on the property in “Front yard” for 11 s",
                 stays=[dict(area="a1", name="Front yard", kind="property", **{"from": 1500, "to": 12500}, ms=11000)])
    join = dict(kind="hidden", gap_ms=3000, strength=0.8, distance=0.1, why="Same clothes and place after 3.0 s out of view",
                evidence=dict(position=0.9, time=0.8, appearance=0.7), **{"from": "t1", "to": "t2"})
    face = dict(file="aa11bb22", t=2000, box=[0.1, 0.2, 0.2, 0.3], score=0.8, width=90, sharpness=40, frontal=0.9)
    link = dict(subject="s9", gap_ms=41000, strength=0.8, distance=0.0, who="recognised", name="Taylor",
                evidence=dict(position=1.0, appearance=0.9), why="Same place and colours 41 s after the event before")
    return dict(
        id=event, camera=event[16:], version=3, started_at="2026-12-20T10:15:00.250000+00:00", state="analysed",
        pre_roll_ms=30000, duration_ms=42000, labels={"person": 2, "vehicle": 1}, closed="quiet",
        trigger=dict(source="sensors", sensors=[dict(kind="person", entity="binary_sensor.porch_person", on=0, off=9000)]),
        fluent=dict(samples=[dict(t=100, boxes=[[0.1, 0.1, 0.2, 0.2]])]),
        clear=dict(files=["/srv/private/clear/0.mp4"], source="rtsp://viewer:secret@192.0.2.9:554/main"),
        recording_error="OSError: rtsp://viewer:secret@192.0.2.9:554/main refused",
        analysis=dict(
            source="/srv/private/clear/0.mp4", size=[3840, 1080], sample_ms=250, frames=840, samples=168,
            detector_calls=200, detector=dict(device="gpu"), seconds=12.5, apart=[], faces=2,
            zones=dict(revision=4, updated_at="2026-12-19T08:00:00+00:00", lines=[],
                       areas=[dict(id="a1", name="Front yard", kind="property")]),
            tracks=[
                dict(id="t1", label="person", type=None, static=False, points=points(1500, 6500), faces=[face],
                     look=dict(colour=[10, 20, 30])),
                dict(id="t2", label="person", type=None, static=False, points=points(9500, 12500)),
                dict(id="t3", label="vehicle", type="car", static=True, points=points(500, 41000)),
                dict(id="t4", label="animal", type="cat", static=False, points=points(20000, 23000)),
                dict(id="t5", label="vehicle", type="truck", static=False, points=points(30000, 31000)),
                dict(id="t6", label="person", type=None, static=False, points=points(33000, 36000)),
            ],
            subjects=[
                dict(id="s3", label="vehicle", type="car", tracks=["t3"], static=True, start=500, end=41000),
                dict(id="s4", label="animal", type="bear", tracks=["t4"], static=False, start=20000, end=23000,
                     species=dict(name="cat", sure="medium", source="detector+model", votes={"bear": 4.1, "cat": 3.9},
                                  samples=12, detector="bear", share=0.51, model=dict(answer="cat", ms=700)),
                     zones=dict(stays=[], crossings=[], tags=["outside"], summary="outside every drawn area")),
                # Not recognised here. The name comes from the event before, and one link points at another camera.
                dict(id="s6", label="person", type=None, tracks=["t6"], static=False, start=33000, end=36000,
                     face_frames=4, face_detected=0, face_usable=0, face_result="no_usable_face",
                     continues_from=dict(event=BEFORE, **link), continues_in=dict(event=CAT, **link),
                     carried=dict(name="Taylor", event=BEFORE, subject="s9", direction="earlier", hops=1,
                                  strength=0.8, at="2026-12-20T10:13:35+00:00")),
                dict(id="s1", label="person", type=None, tracks=["t1", "t2"], static=False, start=1500, end=12500,
                     joins=[join], face_frames=12, face_detected=8, face_usable=5, faces=["aa11bb22", "aa11bb22b", "../x"],
                     name="Taylor", confidence=0.71, face_result="recognised", face_agreement=2, zones=zones),
                dict(id="s5", label="vehicle", type="truck", tracks=["t5"], static=False, start=30000, end=31000,
                     ignored=True, zones=dict(stays=[], crossings=[], tags=[], summary="inside the ignore area “Road” the whole time (ignored)")),
            ],
        ),
        video=dict(file="play.mp4", offset_ms=-500, size=[3840, 1080], bytes=len(VIDEO)),
        clear_labels={"person": 1, "animal": 1},
        verdict=dict(level="notable", reason="A known person walked onto the property.", by="model:synthetic-model",
                     at="2026-12-20T10:16:10+00:00", basis="model", notes_revision=2, ms=900, stands="picture",
                     text=dict(level="concern", reason="An unknown person walked onto the property.", ms=800),
                     picture=dict(subject="s1", t=4000, cut_ms=300, level="notable", ms=1200, **{"from": "/srv/private/play.mp4"},
                                  reason="A known person walked onto the property.",
                                  seen="A person in a dark coat walks up the path."),
                     facts=dict(camera="Front porch", subjects=[dict(id="s1", kind="person", who="Taylor")])),
        thumbs=THUMBS | dict(made=1, basis="fbc325b249339d45", moment="face", t=4000, crop=[0.1, 0.2, 0.5, 0.9],
                             ms=1500, at="2026-12-20T10:16:12+00:00", **{"from": "/srv/private/clear/0.mp4"},
                             sizes=dict(subject={"1": [320, 180, 14000], "2": [640, 360, 41000]},
                                        wide={"1": [480, 135, 13000], "2": [960, 270, 38000]})) | dict(wide=None),
        has_video=True, stored="local",
    )


async def events(uid, *cameras):
    return await run(Namespace(command="events", pairing_id=uid, cameras=list(cameras)))


@pytest.fixture
async def worker(monkeypatch):
    fake = Namespace(
        calls=[], headers=[], status={}, hook=None, mime={}, body={}, closed=asyncio.Event(), slow=False,
        clips={WALK, CAT}, ignore_range=False,
        rows=[
            summary(CAT, clear={"animal": 1}, labels={"animal": 2}, tracks=1, tags=["outside"], camera="yard"),
            summary(WALK, clear={"person": 1, "animal": 1}, labels={"person": 2, "vehicle": 1}, level="notable",
                    reason="A known person walked onto the property.", by="model:synthetic-model",
                    names=["Taylor"], tracks=2, faces=2, tags=["on_property", "outside"],
                    seen="A person in a dark coat walks up the path.", thumbs=dict(THUMBS)),
            summary(CAR, clear={"vehicle": 1}, labels={"vehicle": 3}, level="concern", tracks=1,
                    reason="An unknown vehicle stopped on the driveway.", by="model:synthetic-model",
                    stored="share", available=True,
                    thumbs=dict(v="../../cameras", shows="subject", subject="s1", label="vehicle")),
            summary(QUIET, state="empty", clear={}, labels={"vehicle": 1}, video=False,
                    thumbs=dict(v="fedcba9876543210", shows="wide", wide=[480, 135], subject="s9", box=[0, 0, 1, 1])),
            summary(OLD, state="recorded", labels={"person": 1}, level="missing", video=False),
            summary(PRIVATE, clear={"person": 1}, tracks=1, names=["Jordan"]),
        ],
        reports={WALK: report(), CAT: report(CAT)},
    )

    async def handler(request):
        fake.calls.append(request.path_qs)
        fake.headers.append(dict(request.headers))
        path = request.path
        if fake.hook:
            await fake.hook(path)
        if path in fake.status:
            if fake.status[path] == 302:
                raise web.HTTPFound("/leak")
            return web.json_response({"detail": "The recordings share is unavailable"}, status=fake.status[path])
        if path == "/events":
            return web.json_response(fake.rows)
        if path == "/cameras":
            return web.json_response(dict(home_assistant=dict(url="http://192.0.2.5:8123"), cameras=[
                dict(id="porch", name="Front porch", model="Synthetic", healthy=True,
                     sensors=dict(person=dict(entity="binary_sensor.porch_person", state="off")),
                     errors=[dict(at="2026-12-20T09:00:00", error="rtsp://viewer:secret@192.0.2.9:554/main refused")]),
                dict(id="garage", name="Garage", sensors={}, errors=[]),
            ]))
        event, _, tail = path.removeprefix("/events/").partition("/")
        if event not in fake.reports:
            return web.json_response({"detail": "Not Found"}, status=404)
        if not tail:
            return web.json_response(fake.reports[event])
        if tail == "video.mp4" and event in fake.clips:
            return await clip(request)
        if tail == "thumb.jpg" and "kind" in request.query:
            return small(request)
        if tail in ("thumb.jpg", "faces/aa11bb22.jpg"):
            return web.Response(body=fake.body.get(tail, JPEG), content_type=fake.mime.get(tail, "image/jpeg"),
                                headers={"ETag": '"first-picture"', "Cache-Control": "private, no-cache"}
                                if tail == "thumb.jpg" else {})
        return web.json_response({"detail": "Not Found"}, status=404)

    def small(request):
        """A small picture as the worker answers: an ETag, a 304, and for good under its version."""
        kind, size = request.query["kind"], request.query.get("size", "1")
        if (kind, size) not in SMALL:
            return web.json_response({"detail": "kind is subject or wide and size is 1 or 2"}, status=422)
        etag = f'"{VERSION}-{kind[0]}{size}"'
        headers = {"ETag": etag, "Set-Cookie": "worker=1", "Last-Modified": "Sun, 20 Dec 2026 10:16:12 GMT",
                   "Cache-Control": FOREVER if request.query.get("v") == VERSION else "private, no-cache"}
        if request.headers.get("If-None-Match") == etag:
            return web.Response(status=304, headers=headers)
        return web.Response(body=fake.body.get("thumb.jpg", SMALL[kind, size]),
                            content_type=fake.mime.get("thumb.jpg", "image/jpeg"), headers=headers)

    async def clip(request):
        """Byte ranges as the worker's FileResponse answers them."""
        size = len(VIDEO)
        chosen = None if fake.ignore_range else request.headers.get("Range")
        start, end = 0, size - 1
        if chosen:
            first, _, last = chosen.removeprefix("bytes=").partition("-")
            if not first:
                start = max(size - int(last), 0)
            else:
                start, end = int(first), min(int(last), size - 1) if last else size - 1
            if start >= size or start > end:
                return web.Response(status=416, headers={"Content-Range": f"bytes */{size}"})
        headers = {"Accept-Ranges": "bytes", "ETag": "private-etag", "Set-Cookie": "worker=1"}
        if chosen:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
        if not fake.slow:
            return web.Response(status=206 if chosen else 200, body=VIDEO[start:end + 1],
                                content_type="video/mp4", headers=headers)
        reply = web.StreamResponse(status=200, headers=headers | {"Content-Length": str(size)})
        reply.content_type = "video/mp4"
        await reply.prepare(request)
        try:
            for offset in range(0, size, 65536):
                await reply.write(VIDEO[offset:offset + 65536])
                await fake.slow(offset)
                if request.transport is None or request.transport.is_closing():
                    raise ConnectionResetError
        except (ConnectionError, asyncio.CancelledError):
            fake.closed.set()
            raise
        return reply

    app = web.Application()
    app.router.add_route("*", "/{path:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    fake.base = f"http://127.0.0.1:{runner.addresses[0][1]}"
    monkeypatch.setattr(camera_events, "CAMERA_URL", fake.base)
    try:
        yield fake
    finally:
        await runner.cleanup()


def private(response):
    assert not any(secret in response.text for secret in SECRETS), response.text
    assert response.headers["cache-control"] == "private, no-store"
    assert response.headers["x-content-type-options"] == "nosniff"


async def test_grant_is_separate_and_per_camera(client, worker):
    uid, phone = await pair(client)
    tablet, wall = await display(client)
    paths = [BASE, f"{BASE}/{WALK}", f"{BASE}/{WALK}/thumb.jpg", f"{BASE}/{WALK}/video.mp4",
             f"{BASE}/{WALK}/faces/aa11bb22.jpg"]
    for cameras in (["camera.porch"], ["Porch"], ["porch/x"], ["p" * 49], ["porch"] * (MAX_EVENT_CAMERAS + 1)):
        assert await events(uid, *cameras) == 1
    assert await events(tablet, "porch") == 1
    assert not await device_registry.set_event_cameras(tablet, ["porch"])
    for path in paths:
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=wall)).status_code == 403
        assert (await client.get("http://agent" + path, headers=phone)).status_code == 403
        denied = await client.get(path, headers=phone)
        assert denied.status_code == 403 and denied.json() == {"detail": "event_access_required"}
        private(denied)
    # A Home Assistant snapshot grant is a different permission.
    assert await device_registry.set_cameras(uid, ["camera.porch"])
    assert (await client.get(BASE, headers=phone)).status_code == 403
    assert not worker.calls

    assert await events(uid, "porch", "porch") == 0
    # Older Android clients require a closed set of /me scopes.
    assert (await client.get(ME, headers=phone)).json()["scopes"] == ["identity", "reminders", "camera_read"]
    for path in paths:
        assert (await client.get(path, headers=phone)).status_code == 200
        assert (await client.get(path, headers=wall)).status_code == 403
    page = (await client.get(BASE, headers=phone)).json()
    assert page["cameras"] == [{"id": "porch", "name": "Front porch"}]
    assert {row["camera"] for row in page["events"]} == {"porch"}
    worker.calls.clear()
    for path in (f"{BASE}?camera=yard", f"{BASE}/{CAT}", f"{BASE}/{CAT}/thumb.jpg", f"{BASE}/{CAT}/video.mp4",
                 f"{BASE}/{CAT}/faces/aa11bb22.jpg", f"{BASE}/{PRIVATE}", f"{BASE}/20200101-000000-garage"):
        assert (await client.get(path, headers=phone)).status_code == 403
    assert not worker.calls
    assert await events(uid) == 0
    assert (await client.get(BASE, headers=phone)).status_code == 403


async def test_list_pages_filters_and_hides_worker_fields(client, worker):
    uid, phone = await pair(client)
    await events(uid, "yard", "porch")
    client.headers.update(phone)
    first = await client.get(BASE)
    private(first)
    assert "Jordan" not in first.text  # Seen only on a camera this phone was not given.
    page = first.json()
    assert [row["id"] for row in page["events"]] == [CAT, WALK, CAR, QUIET, OLD]
    assert page["cameras"] == [{"id": "porch", "name": "Front porch"}, {"id": "yard", "name": "yard"}]
    assert page["next"] is None and page["truncated"] is False
    assert page["events"][1] == {
        "id": WALK, "camera": "porch", "started_at": "2026-12-20T10:15:00.250000+00:00", "duration_ms": 42000,
        "state": "analysed", "labels": {"person": 1, "animal": 1}, "names": ["Taylor"],
        "tags": ["on_property", "outside"], "has_video": True, "available": True, "quiet": False,
        "verdict": {"level": "notable", "reason": "A known person walked onto the property.", "by": "model",
                    "at": "2026-12-20T10:16:10+00:00", "pictures": True,
                    "seen": "A person in a dark coat walks up the path."},
        "thumbs": SHOWN,
    }
    # Which small pictures each event has. An event with nothing moving shows its whole view and
    # names no subject. A version that is not a version, or no pictures yet, is null.
    assert [row["thumbs"] and (row["thumbs"]["v"], row["thumbs"]["shows"]) for row in page["events"]] == [
        None, (VERSION, "subject"), None, ("fedcba9876543210", "wide"), None]
    assert page["events"][3]["thumbs"] == {"v": "fedcba9876543210", "shows": "wide", "wide": [480, 135], "subject": None,
                                           "label": None, "why": None, "box": None, "wide_box": None}
    assert page["events"][2]["verdict"] | {"pictures": False, "seen": None} == page["events"][2]["verdict"]
    quiet, old = page["events"][3:]
    assert quiet["quiet"] and not quiet["has_video"] and quiet["labels"] == {} and quiet["verdict"]["by"] == "rule"
    # Before the Clear analysis the camera's own labels stand in.
    assert old["labels"] == {"person": 1} and old["verdict"] is None and old["state"] == "recorded"
    assert worker.calls == ["/events?limit=500", "/cameras"]
    assert all("Authorization" not in sent and "Cookie" not in sent for sent in worker.headers)

    async def ids(query):
        result = await client.get(BASE + query)
        assert result.status_code == 200, result.text
        return [row["id"] for row in result.json()["events"]], result.json()["next"]

    assert await ids("?limit=2") == ([CAT, WALK], WALK)
    assert await ids(f"?limit=2&before={WALK}") == ([CAR, QUIET], QUIET)
    assert await ids(f"?limit=2&before={QUIET}") == ([OLD], None)
    assert await ids("?camera=yard") == ([CAT], None)
    assert await ids("?kind=person") == ([WALK, OLD], None)
    assert await ids("?kind=vehicle") == ([CAR], None)
    assert await ids("?kind=animal&camera=porch") == ([WALK], None)
    assert await ids("?level=concern") == ([CAR], None)
    assert await ids("?level=notable") == ([WALK], None)
    assert await ids("?level=none") == ([CAT, QUIET], None)
    assert await ids("?level=unknown") == ([OLD], None)
    assert await ids("?quiet=false") == ([CAT, WALK, CAR, OLD], None)
    assert await ids("?quiet=false&level=none&kind=animal&limit=1") == ([CAT], None)
    for query in ("?limit=0", "?limit=101", "?kind=bird", "?level=high", "?before=1", "?camera=Yard",
                  "?camera=camera.porch", "?path=cameras", "?quiet=maybe"):
        assert (await client.get(BASE + query)).status_code == 422

    # Rows that do not name their own camera never count, whatever the worker sends.
    worker.rows += [None, "x", {"id": WALK}, summary(WALK, camera="yard"), summary("20261221-000000-porch", camera="garage"),
                    {"id": "../cameras", "camera": "porch"}, summary(PRIVATE, camera="porch")]
    assert await ids("") == ([CAT, WALK, CAR, QUIET, OLD], None)
    worker.rows = [summary(f"202612{day:02d}-{hour:02d}0000-porch") for day in range(1, 21) for hour in range(24)] + \
        [summary(f"20261121-{hour:02d}0000-porch") for hour in range(20)]
    assert len(worker.rows) == 500
    listed, cursor = await ids("?limit=100")
    assert len(listed) == 100 and cursor == listed[-1] == "20261216-200000-porch"
    last = (await client.get(BASE + "?limit=100&before=20261121-200000-porch")).json()
    assert len(last["events"]) == 20 and last["next"] is None and last["truncated"] is True


async def test_detail_is_trimmed_to_what_the_phone_shows(client, worker):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    result = await client.get(f"{BASE}/{WALK}")
    private(result)
    person = {
        "id": "s1", "label": "person", "type": None, "name": "Taylor", "confidence": 0.71,
        "face_result": "recognised", "face_frames": 12, "faces": ["aa11bb22", "aa11bb22b"],
        "static": False, "ignored": False, "start_ms": 2000, "end_ms": 13000, "seen_ms": 8000, "pieces": 2,
        "summary": "on the property in “Front yard” for 11 s", "tags": ["on_property"],
        "joins": ["Same clothes and place after 3.0 s out of view"],
        "species": None, "carried": None, "continues_from": None, "continues_in": None,
    }
    blank = {"name": None, "confidence": None, "face_result": None, "face_frames": None, "faces": [], "joins": [],
             "species": None, "carried": None, "continues_from": None, "continues_in": None, "type": None,
             "static": False, "ignored": False, "pieces": 1, "summary": None, "tags": []}
    assert result.json() == {
        "id": WALK, "camera": "porch", "camera_name": "Front porch", "started_at": "2026-12-20T10:15:00.250000+00:00",
        "duration_ms": 42000, "state": "analysed", "labels": {"person": 1, "animal": 1}, "names": ["Taylor"],
        "verdict": {"level": "notable", "reason": "A known person walked onto the property.", "by": "model",
                    "at": "2026-12-20T10:16:10+00:00", "pictures": True,
                    "seen": "A person in a dark coat walks up the path."},
        # From the report, which keeps the wide picture's pixels under its sizes.
        "thumbs": SHOWN,
        "has_video": True, "stored": "local", "video": {"width": 3840, "height": 1080, "bytes": len(VIDEO)},
        "subjects": [
            person,
            # The detector's "bear" stays behind. The settled species is what the phone shows.
            blank | {"id": "s4", "label": "animal", "type": "bear", "species": {"name": "cat", "sure": "medium"},
                     "start_ms": 20500, "end_ms": 23500, "seen_ms": 3000,
                     "summary": "outside every drawn area", "tags": ["outside"]},
            blank | {"id": "s6", "label": "person", "face_result": "no_usable_face", "face_frames": 4,
                     "start_ms": 33500, "end_ms": 36500, "seen_ms": 3000,
                     "carried": {"name": "Taylor", "event": BEFORE},
                     "continues_from": {"event": BEFORE, "gap_ms": 41000}},
            blank | {"id": "s5", "label": "vehicle", "type": "truck", "ignored": True,
                     "start_ms": 30500, "end_ms": 31500, "seen_ms": 1000,
                     "summary": "inside the ignore area “Road” the whole time (ignored)"},
            blank | {"id": "s3", "label": "vehicle", "type": "car", "static": True,
                     "start_ms": 1000, "end_ms": 41500, "seen_ms": 40500},
        ],
    }
    assert worker.calls == [f"/events/{WALK}", "/cameras"]

    # Reports from before tracks were grouped list one subject per track. An empty event keeps no clip.
    older = report()
    del older["analysis"]["subjects"], older["video"]
    older.update(state="empty", has_video=False, stored="share", verdict=dict(error="rtsp://viewer:secret@192.0.2.9 timed out"))
    older["analysis"]["tracks"][1].update(face=True, face_frames=3, face_result="unknown_person")
    worker.reports[WALK] = older
    result = await client.get(f"{BASE}/{WALK}")
    private(result)
    data = result.json()
    assert data["video"] is None and not data["has_video"] and data["stored"] == "share" and data["names"] == []
    assert data["verdict"] == {"level": None, "reason": None, "by": None, "at": None, "pictures": False, "seen": None}
    assert [(s["id"], s["start_ms"], s["end_ms"], s["pieces"]) for s in data["subjects"]] == [
        ("t1", 1500, 6500, 1), ("t2", 9500, 12500, 1), ("t4", 20000, 23000, 1), ("t5", 30000, 31000, 1),
        ("t6", 33000, 36000, 1), ("t3", 500, 41000, 1)]
    # A track lists its own pictures. Older ones kept a single picture named after the track.
    assert data["subjects"][0]["faces"] == ["aa11bb22"]
    assert data["subjects"][1] | {"faces": ["t2"], "face_result": "unknown_person", "face_frames": 3} == data["subjects"][1]

    worker.calls.clear()
    for bad in ("bad", "20261220-101500-", "20261220-101500-porch%2F..%2F..%2Fcameras", "2026122-101500-porch",
                "20261220-101500-porch.json", "20261220-101500-Porch"):
        assert (await client.get(f"{BASE}/{bad}")).status_code in (403, 404)
    assert not worker.calls
    assert (await client.get(f"{BASE}/{CAR}")).json() == {"detail": "not_found"}
    worker.reports[CAR] = report(WALK)
    assert (await client.get(f"{BASE}/{CAR}")).status_code == 502
    worker.reports[CAR] = ["not", "a", "report"]
    assert (await client.get(f"{BASE}/{CAR}")).status_code == 502


async def test_an_event_the_owner_corrected_is_not_a_quiet_one(client, worker):
    """Nothing moved, and the owner said it should have been notable: a phone lists it, at the owner's level."""
    worker.rows[3] = summary(QUIET, state="empty", clear={}, labels={"vehicle": 1}, video=False, level="notable",
                             reason="Nothing moved in this event.", owner=None,
                             corrected=dict(what=["should"], lesson=dict(event=QUIET, should="notable", level="none")))
    worker.rows[3]["verdict"].update(owner=True, model="none")
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    page = await client.get(BASE, params={"quiet": "false"})
    private(page)
    row = next(e for e in page.json()["events"] if e["id"] == QUIET)
    assert row["quiet"] is False and row["verdict"]["level"] == "notable"
    assert set(row["verdict"]) == {"level", "reason", "by", "at", "pictures", "seen"}  # Not whose level it is.
    assert "lesson" not in page.text and "corrected" not in page.text
    assert QUIET in [e["id"] for e in (await client.get(BASE, params={"quiet": "false", "level": "notable"})).json()["events"]]
    # Without a correction the same event is left out, as before.
    worker.rows[3].pop("corrected")
    assert QUIET not in [e["id"] for e in (await client.get(BASE, params={"quiet": "false"})).json()["events"]]


async def test_what_the_owner_called_no_animal_is_under_no_kind(client, worker):
    """The worker turns such a subject into `label: "object"`. A phone gets it as it is, under no kind."""
    box = "20261220-113000-yard"
    row = summary(box, clear={"object": 1}, labels={"animal": 1}, tracks=1, by="rule:owner_not_an_animal",
                  reason="You said that what moved here is not an animal.", camera="yard",
                  thumbs=dict(v=VERSION, shows="subject", subject="s4", label="object"),
                  corrected=dict(what=["species"], unattached=0, lesson=False))
    found = report(box)
    found["clear_labels"] = {"object": 1}
    found["analysis"]["subjects"] = [dict(
        id="s4", label="object", tracks=["t4"], static=False, start=20000, end=23000,
        corrected=dict(species=dict(species="not_an_animal", at="2026-12-20T12:00:00+00:00",
                                    was=dict(label="animal", type="bear", species=dict(name="cat")))))]
    found["corrections"] = dict(subjects=[dict(species="not_an_animal", note="Traceback is private")])
    worker.rows.insert(0, row)
    worker.reports[box] = found
    uid, phone = await pair(client)
    await events(uid, "yard")
    client.headers.update(phone)

    page = await client.get(BASE)
    private(page)
    listed = page.json()["events"]
    assert [e["id"] for e in listed] == [box, CAT]
    assert listed[0]["labels"] == {"object": 1} and listed[0]["quiet"] is False
    assert listed[0]["thumbs"]["label"] == "object"
    for kind in ("animal", "person", "vehicle"):
        assert box not in [e["id"] for e in (await client.get(BASE, params={"kind": kind})).json()["events"]]
    assert (await client.get(BASE, params={"kind": "object"})).status_code == 422

    detail = await client.get(f"{BASE}/{box}")
    private(detail)
    body = detail.json()
    assert body["labels"] == {"object": 1}
    [subject] = body["subjects"]
    assert (subject["id"], subject["label"], subject["type"], subject["species"]) == ("s4", "object", None, None)
    assert subject["face_result"] is None and subject["faces"] == []
    # What the owner said, and what the subject was before, stay on the dashboard.
    assert "corrected" not in subject and "corrections" not in body and "bear" not in detail.text


async def test_pictures_and_video_ranges(client, worker):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    client.cookies.set("session", "phone")
    thumb, face = f"{BASE}/{WALK}/thumb.jpg", f"{BASE}/{WALK}/faces/aa11bb22.jpg"
    for path in (thumb, face):
        picture = await client.get(path)
        assert picture.content == JPEG and picture.headers["content-type"] == "image/jpeg"
        assert picture.headers["cache-control"] == "private, no-store"
        assert picture.headers["x-content-type-options"] == "nosniff"
    assert worker.calls == [f"/events/{WALK}/thumb.jpg", f"/events/{WALK}/faces/aa11bb22.jpg"]
    worker.calls.clear()
    for name in ("AA11BB22", "aa11bb22.png", "a" * 17, "..%2Fthumb", "aa11-bb22"):
        assert (await client.get(f"{BASE}/{WALK}/faces/{name}.jpg")).status_code == 404
    for tail in ("clear/0.mp4", "video.mp4/x", "faces/aa11bb22/enrol", "thumb.png", "analyse", "feedback"):
        assert (await client.get(f"{BASE}/{WALK}/{tail}")).status_code == 404
    assert not worker.calls
    assert (await client.get(f"{BASE}/{WALK}/faces/zz99.jpg")).status_code == 404
    for name, status in (("thumb.jpg", 200), ("faces/aa11bb22.jpg", 200)):
        worker.mime[name] = "text/html"
        assert (await client.get(f"{BASE}/{WALK}/{name}")).status_code == 502
        worker.mime.clear()
        worker.body[name] = b"<html>not a picture</html>"
        assert (await client.get(f"{BASE}/{WALK}/{name}")).status_code == 502
        worker.body[name] = b"\xff\xd8" + bytes(event_playback._MAX_THUMB) + b"\xff\xd9"
        assert (await client.get(f"{BASE}/{WALK}/{name}")).status_code == 502
        worker.body.clear()
        assert (await client.get(f"{BASE}/{WALK}/{name}")).status_code == status

    clip = f"{BASE}/{WALK}/video.mp4"
    size = len(VIDEO)
    whole = await client.get(clip)
    assert whole.status_code == 200 and whole.content == VIDEO
    assert whole.headers["content-type"] == "video/mp4" and whole.headers["content-length"] == str(size)
    assert whole.headers["accept-ranges"] == "bytes" and "content-range" not in whole.headers
    assert whole.headers["cache-control"] == "private, no-store"
    assert "etag" not in whole.headers and "set-cookie" not in whole.headers
    for chosen, start, end in (("bytes=1000-1999", 1000, 1999), ("bytes=0-0", 0, 0), (f"bytes={size - 10}-", size - 10, size - 1),
                               ("bytes=-500", size - 500, size - 1), (f"bytes=5-{size + 99}", 5, size - 1)):
        part = await client.get(clip, headers={"Range": chosen})
        assert part.status_code == 206 and part.content == VIDEO[start:end + 1]
        assert part.headers["content-range"] == f"bytes {start}-{end}/{size}"
        assert part.headers["content-length"] == str(end - start + 1)
        assert part.headers["cache-control"] == "private, no-store"
        sent = worker.headers[-1]
        assert sent["Range"] == chosen and not {"Authorization", "Cookie", "X-Forwarded-For"} & set(sent)
    past = await client.get(clip, headers={"Range": f"bytes={size}-"})
    assert past.status_code == 416 and past.headers["content-range"] == f"bytes */{size}"
    worker.calls.clear()
    for chosen in ("bytes=0-1,5-9", "items=0-5", "bytes=a-b", "bytes=-", "0-5", "bytes=5-1", "bytes=0-9;x"):
        refused = await client.get(clip, headers={"Range": chosen})
        assert refused.status_code == 416 and refused.json() == {"detail": "range_not_satisfiable"}
    assert (await client.get(clip, headers=[("Range", "bytes=0-9"), ("Range", "bytes=20-29")])).status_code == 416
    assert not worker.calls
    # A worker that ignores the range still answers with the whole clip.
    worker.ignore_range = True
    ignored = await client.get(clip, headers={"Range": "bytes=10-19"})
    assert ignored.status_code == 200 and ignored.content == VIDEO and "content-range" not in ignored.headers
    worker.ignore_range = False
    # An event in which nothing moved keeps its report and thumbnail but no clip.
    worker.clips.clear()
    assert (await client.get(f"{BASE}/{WALK}")).status_code == 200
    assert (await client.get(thumb)).status_code == 200
    missing = await client.get(clip)
    assert missing.status_code == 404 and missing.json() == {"detail": "not_found"}
    assert missing.headers["cache-control"] == "private, no-store"


async def test_small_pictures_keep_the_grant_the_checks_and_the_private_headers(client, worker):
    uid, phone = await pair(client)
    tablet, wall = await display(client)
    small = [f"{BASE}/{WALK}/thumb.jpg?kind={kind}&size={size}" for kind, size in SMALL]
    # No credential, a display, a phone without the grant and a phone with another camera's grant.
    for path in small:
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=wall)).status_code == 403
        denied = await client.get(path, headers=phone)
        assert denied.status_code == 403 and denied.json() == {"detail": "event_access_required"}
        private(denied)
    await events(uid, "yard")
    for path in small:
        other = await client.get(path, headers=phone)
        assert other.status_code == 403 and other.json() == {"detail": "event_access_required"}
    assert not worker.calls

    await events(uid, "porch")
    client.headers.update(phone)
    client.cookies.set("session", "phone")
    for (kind, size), path in zip(SMALL, small):
        # The app adds the row's version for its own cache key. The worker is not told.
        for asked in (path, f"{path}&v={VERSION}"):
            picture = await client.get(asked, headers={"If-None-Match": f'"{VERSION}-{kind[0]}{size}"'})
            assert picture.status_code == 200 and picture.content == SMALL[kind, size]
            assert picture.headers["content-type"] == "image/jpeg"
            # The worker caches these for good on the dashboard. A phone's answer is never stored.
            private(picture)
            assert not {"etag", "last-modified", "set-cookie"} & set(picture.headers)
            assert worker.calls[-1] == f"/events/{WALK}/thumb.jpg?kind={kind}&size={size}"
            sent = worker.headers[-1]
            assert not {"Authorization", "Cookie", "If-None-Match", "X-Forwarded-For"} & set(sent)
    # `size` defaults to 1, and without `kind` the first picture is served as before.
    assert (await client.get(f"{BASE}/{WALK}/thumb.jpg?kind=wide")).content == SMALL["wide", "1"]
    assert worker.calls[-1] == f"/events/{WALK}/thumb.jpg?kind=wide&size=1"
    for query in ("", "?size=2", f"?v={VERSION}"):
        assert (await client.get(f"{BASE}/{WALK}/thumb.jpg{query}")).content == JPEG
        assert worker.calls[-1] == f"/events/{WALK}/thumb.jpg"
    worker.calls.clear()
    # Only the closed set of pictures. Nothing else reaches the worker.
    for query in ("kind=face", "kind=SUBJECT", "kind=subject&size=3", "kind=subject&size=0", "kind=wide&size=1x",
                  "kind=subject&v=../../cameras", "kind=subject&v=" + "a" * 33, "kind=subject&path=video.mp4",
                  "kind=subject&kind=wide&size=9", "w=320"):
        assert (await client.get(f"{BASE}/{WALK}/thumb.jpg?{query}")).status_code == 422, query
    assert not worker.calls
    # The answer is checked like every picture: its type, its bytes and its size.
    worker.mime["thumb.jpg"] = "text/html"
    assert (await client.get(small[0])).status_code == 502
    worker.mime.clear()
    for body in (b"<html>not a picture</html>", b"\xff\xd8" + bytes(event_playback._MAX_THUMB) + b"\xff\xd9"):
        worker.body["thumb.jpg"] = body
        broken = await client.get(small[0])
        assert broken.status_code == 502 and broken.json() == {"detail": "camera_error"}
        private(broken)
    worker.body.clear()
    # The share is away, the worker is down, the event is unknown.
    worker.status = {f"/events/{WALK}/thumb.jpg": 503}
    away = await client.get(small[1])
    assert away.status_code == 503 and away.json() == {"detail": "storage_unavailable"}
    private(away)
    worker.status = {}
    assert (await client.get(f"{BASE}/{BEFORE}/thumb.jpg?kind=subject")).json() == {"detail": "not_found"}
    assert (await client.get(f"{BASE}/{CAT}/thumb.jpg?kind=subject")).status_code == 403

    # The owner withdraws the camera while the worker answers: the picture is not sent.
    async def withdraw(path):
        worker.hook = None
        await device_registry.set_event_cameras(uid, ["yard"])

    worker.hook = withdraw
    late = await client.get(small[0])
    assert late.status_code == 403 and late.json() == {"detail": "event_access_required"}
    private(late)
    await events(uid, "porch")
    assert (await client.get(small[0])).status_code == 200
    assert await run(Namespace(command="revoke", pairing_id=uid)) == 0
    assert (await client.get(small[0])).status_code == 401


async def test_dashboard_relay_keeps_the_caching_headers(worker):
    app = FastAPI()
    app.include_router(camera_events.router, prefix="/api")
    base = "/api/camera-events/events"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://dashboard") as page:
        url = f"{base}/{WALK}/thumb.jpg?kind=subject&size=2&v={VERSION}"
        first = await page.get(url)
        assert first.status_code == 200 and first.content == SMALL["subject", "2"]
        assert first.headers["content-type"] == "image/jpeg"
        # Cached for good under the address that carries the version.
        assert first.headers["cache-control"] == FOREVER
        assert first.headers["etag"] == f'"{VERSION}-s2"'
        assert first.headers["last-modified"] == "Sun, 20 Dec 2026 10:16:12 GMT"
        assert "set-cookie" not in first.headers
        assert worker.calls == [f"/events/{WALK}/thumb.jpg?kind=subject&size=2&v={VERSION}"]
        # The browser asks whether it changed. The worker's 304 comes back with no body.
        again = await page.get(url, headers={"If-None-Match": first.headers["etag"]})
        assert again.status_code == 304 and again.content == b""
        assert again.headers["etag"] == first.headers["etag"] and again.headers["cache-control"] == FOREVER
        assert "content-type" not in again.headers and "set-cookie" not in again.headers
        assert worker.headers[-1]["If-None-Match"] == first.headers["etag"]
        # Another version's ETag gets the picture.
        stale = await page.get(url, headers={"If-None-Match": '"0000000000000000-s2"'})
        assert stale.status_code == 200 and stale.content == SMALL["subject", "2"]
        # Without the version in the address the browser must ask each time.
        loose = await page.get(f"{base}/{WALK}/thumb.jpg?kind=wide")
        assert loose.content == SMALL["wide", "1"] and loose.headers["cache-control"] == "private, no-cache"
        assert loose.headers["etag"] == f'"{VERSION}-w1"'
        # The first picture answers as before, now with its validator.
        old = await page.get(f"{base}/{WALK}/thumb.jpg")
        assert old.content == JPEG and old.headers["etag"] == '"first-picture"'
        assert old.headers["cache-control"] == "private, no-cache"
        assert (await page.get(f"{base}/{WALK}/thumb.jpg?kind=subject&size=9")).status_code == 422
        # Video and reports pass as they did: ranges, and no validator of the worker's.
        clip = await page.get(f"{base}/{WALK}/video.mp4", headers={"Range": "bytes=10-19"})
        assert clip.status_code == 206 and clip.content == VIDEO[10:20]
        assert clip.headers["content-range"] == f"bytes 10-19/{len(VIDEO)}" and worker.headers[-1]["Range"] == "bytes=10-19"
        assert "etag" not in clip.headers and "set-cookie" not in clip.headers
        report_ = await page.get(f"{base}/{WALK}")
        assert report_.status_code == 200 and report_.json()["id"] == WALK and "etag" not in report_.headers
        assert (await page.get(f"{base}/{BEFORE}/thumb.jpg?kind=subject")).status_code == 404


async def test_revocation_and_withdrawal_stop_reads_and_playback(client, worker, monkeypatch):
    uid, phone = await pair(client)
    other, phone2 = await pair(client)
    await events(uid, "porch", "yard")
    await events(other, "porch")
    paths = [BASE, f"{BASE}/{WALK}", f"{BASE}/{WALK}/thumb.jpg", f"{BASE}/{WALK}/video.mp4",
             f"{BASE}/{WALK}/faces/aa11bb22.jpg"]

    async def withdraw(path):
        worker.hook = None
        await device_registry.set_event_cameras(uid, ["yard"])

    # The worker can answer after the owner removes one camera.
    for path in paths:
        worker.hook = withdraw
        late = await client.get(path, headers=phone)
        assert late.status_code == 403 and late.json() == {"detail": "event_access_required"}, path
        again = await client.get(path, headers=phone)
        if path == BASE:  # The other camera is still granted.
            assert {row["camera"] for row in again.json()["events"]} == {"yard"}
        else:
            assert again.status_code == 403
        assert (await client.get(path, headers=phone2)).status_code == 200
        assert (await client.get(f"{BASE}/{CAT}", headers=phone)).status_code == 200
        await events(uid, "porch", "yard")

    # A clip that is already playing ends when the camera is withdrawn or the phone is revoked.
    monkeypatch.setattr(event_playback, "_RECHECK_S", 0)
    check = device_registry.can_view_events
    playing = asyncio.Event()

    async def counted(*args):
        allowed = await check(*args)
        counted.calls += 1
        if counted.calls == 2:  # Once before the first byte, then before each chunk.
            playing.set()
        return allowed

    def change_while_playing(change):
        async def slow(offset):
            if offset == 65536:
                await playing.wait()
                assert await change()

        counted.calls = 0
        playing.clear()
        worker.slow = slow

    monkeypatch.setattr(device_registry, "can_view_events", counted)
    for change in (lambda: device_registry.set_event_cameras(uid, ["yard"]), lambda: device_registry.revoke(uid)):
        await events(uid, "porch", "yard")
        change_while_playing(change)
        device = await device_registry.authenticate(phone["Authorization"].split()[1])
        reply = await event_playback.video(device, WALK, [])
        got = bytearray()
        with pytest.raises(event_playback.AccessWithdrawn):
            async for chunk in reply.body_iterator:
                got.extend(chunk)
        # The worker sends the second half only after the change, so none of it is delivered.
        assert got and len(got) <= len(VIDEO) // 2 and VIDEO.startswith(got)
        worker.slow = False
        assert (await client.get(paths[3], headers=phone2)).content == VIDEO
    for path in paths:
        assert (await client.get(path, headers=phone)).status_code == 401

    # Over HTTP the response is cut short. It never ends as a complete clip.
    change_while_playing(lambda: device_registry.set_event_cameras(other, []))
    with pytest.raises(event_playback.AccessWithdrawn):
        await client.get(paths[3], headers=phone2)
    await events(other, "porch")

    # A player that stops reading releases the worker's connection.
    worker.closed.clear()
    worker.slow = lambda offset: asyncio.sleep(0.05)
    device = await device_registry.authenticate(phone2["Authorization"].split()[1])
    reply = await event_playback.video(device, WALK, [])
    first = await anext(reply.body_iterator)
    assert first and VIDEO.startswith(first)
    await reply.body_iterator.aclose()
    await asyncio.wait_for(worker.closed.wait(), 5)


async def test_worker_down_and_share_unavailable(client, worker, monkeypatch):
    uid, phone = await pair(client)
    await events(uid, "porch")
    client.headers.update(phone)
    paths = [f"{BASE}/{WALK}", f"{BASE}/{WALK}/thumb.jpg", f"{BASE}/{WALK}/video.mp4",
             f"{BASE}/{WALK}/faces/aa11bb22.jpg"]
    upstream = [f"/events/{WALK}", f"/events/{WALK}/thumb.jpg", f"/events/{WALK}/video.mp4",
                f"/events/{WALK}/faces/aa11bb22.jpg"]

    # The share holding an archived event is away. The list still answers from the worker's index.
    worker.rows[1].update(stored="share", available=False)
    worker.status = dict.fromkeys(upstream, 503)
    listed = (await client.get(BASE)).json()["events"]
    assert [row["available"] for row in listed] == [False, True, True, True]
    for path in paths:
        away = await client.get(path)
        assert away.status_code == 503 and away.json() == {"detail": "storage_unavailable"}
        private(away)
    assert (await client.get(paths[2], headers={"Range": "bytes=0-9"})).json() == {"detail": "storage_unavailable"}

    # Worker faults and redirects are never followed or relayed.
    for status in (500, 302, 401, 403):
        worker.status = dict.fromkeys([*upstream, "/events"], status)
        for path in (BASE, *paths):
            broken = await client.get(path)
            assert broken.status_code == 502 and broken.json() == {"detail": "camera_error"}
            private(broken)
    assert "/leak" not in worker.calls
    # Camera names are a courtesy.
    worker.status = {"/cameras": 500}
    assert (await client.get(BASE)).json()["cameras"] == [{"id": "porch", "name": "porch"}]
    assert (await client.get(paths[0])).json()["camera_name"] == "porch"

    worker.status = {}
    monkeypatch.setattr(camera_events, "CAMERA_URL", "http://127.0.0.1:9")
    for path in (BASE, *paths):
        down = await client.get(path)
        assert down.status_code == 503 and down.json() == {"detail": "camera_unavailable"}
        private(down)
    for path in (BASE, paths[2]):
        assert (await client.get(path, headers={"Authorization": "Bearer wrong"})).status_code == 401


async def test_dashboard_grants_event_cameras(client, worker):
    uid, phone = await pair(client)
    tablet, wall = await display(client)
    state = await load(client)
    path = f"/devices/{uid}"
    # Existing pairings start without the grant, and no starter role carries it.
    assert access(state, uid)["event_cameras"] == [] and "event_read" not in access(state, uid)["grants"]
    assert all("event_read" not in r["grants"] for r in state["roles"])
    assert "event_cameras" not in access(state, tablet)
    grants = access(state, uid)["grants"]
    for cameras in (["camera.porch"], ["Porch"], [""], ["porch"] * (MAX_EVENT_CAMERAS + 1)):
        await write(client, state, path, status=422,
                    access=access(state, uid, grants=grants + ["event_read"], event_cameras=cameras))
    await write(client, state, path, status=422, access=access(state, uid, event_cameras=["porch"]))
    await write(client, state, f"/devices/{tablet}", status=422,
                access=access(state, tablet, grants=access(state, tablet)["grants"] + ["event_read"]))
    assert (await client.get(BASE, headers=phone)).status_code == 403

    state = await write(client, state, path,
                        access=access(state, uid, grants=grants + ["event_read"], event_cameras=["yard", "porch"]))
    assert access(state, uid)["event_cameras"] == ["porch", "yard"] and "event_read" in access(state, uid)["grants"]
    assert (await client.get(ME, headers=phone)).json()["scopes"] == ["identity", "reminders"]
    assert len((await client.get(BASE, headers=phone)).json()["events"]) == 5
    # Selecting the permission without a camera leaves it off.
    state = await write(client, state, path, access=access(state, uid, event_cameras=[]))
    assert "event_read" not in access(state, uid)["grants"]
    assert (await client.get(BASE, headers=phone)).status_code == 403

    # A role carries the permission. Each phone keeps its own cameras, and a role edit removes them.
    await write(client, state, "/roles", "POST", 422, role=dict(name="Wall", display=True, grants=["tiles", "event_read"]))
    state = await write(client, state, "/roles", "POST", 201,
                        role=dict(name="Viewer", display=False, grants=["reminders", "event_read"]))
    state = await write(client, state, path, access=access(state, uid, "Viewer", event_cameras=["porch"]))
    assert (await client.get(f"{BASE}/{WALK}/thumb.jpg", headers=phone)).content == JPEG
    assert (await client.get(f"{BASE}/{CAT}", headers=phone)).status_code == 403
    key = "/roles/" + role(state, "Viewer")["id"]
    state = await write(client, state, key, role=dict(name="Viewer", display=False, grants=["reminders"]))
    assert access(state, uid)["event_cameras"] == []
    assert (await client.get(BASE, headers=phone)).status_code == 403
    # The owner command replaces the list and leaves the role.
    assert await events(uid, "porch") == 0
    state = (await client.get("/api/permissions", headers=DASHBOARD)).json()
    assert access(state, uid)["role_id"] is None and access(state, uid)["event_cameras"] == ["porch"]
    await write(client, state, path + "/revoke", "POST")
    assert (await client.get(BASE, headers=phone)).status_code == 401
