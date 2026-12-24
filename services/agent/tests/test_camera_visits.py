"""Synthetic camera service on loopback, real pairing grants in disposable PostgreSQL."""

# ruff: noqa: F811  # Shared pytest fixtures.
import json
import os
from argparse import Namespace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import pytest
from aiohttp import web
from selene_agent.api import camera_visits, visit_history
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry

from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import ME, client  # noqa: F401
from tests.test_permissions import access, load, role, write
from tests.test_rooms import pair

PHONE = "/api/companion/pairing/visits"
WEB = "/api/camera-visits"
DASH = {"X-HavenCore-Dashboard": "camera-visits", "Origin": "https://agent"}
TIME = "2030-01-01T01:00:00Z"
LATER = "2030-01-01T01:00:05Z"
EXPIRES = "2099-01-01T00:00:00Z"
DIRECTION = "negative_to_positive"


def key():
    return str(uuid4())


@pytest.fixture
async def source(monkeypatch, tmp_path, client):
    client._transport.app.app.include_router(camera_visits.dashboard, prefix="/api")
    token = tmp_path / "read"
    token.write_text("x" * 48)
    monkeypatch.setattr(camera_visits, "_TOKEN", token)
    monkeypatch.setattr(camera_visits, "_EDIT", tmp_path / "edit")
    ids = SimpleNamespace(
        visit=key(),
        person=key(),
        decision=key(),
        face=key(),
        thumb=key(),
        clip=key(),
        group=key(),
        sound=key(),
        member=key(),
        peer=key(),
        match=key(),
        calls=[],
        edits=[],
        edit_fail=None,
        hook=None,
        fail=None,
    )
    s = ids
    s.path = f"{PHONE}/{s.visit}"
    s.media = s.path + "/evidence/"
    crossing = {"kind": "crossing", "line": "gate", "direction": DIRECTION, "at_ms": 123}
    person = {
        "camera": "entry",
        "id": key(),
        "member_id": s.member,
        "kind": "object",
        "validity": "current",
        "label": "person",
        "observed_at": TIME,
        "segment": 7,
        "spatial": [crossing],
        "decision_id": s.decision,
        "decision": {"outcome": "identified", "person_id": s.person, "private": "secret"},
    }
    sound = {
        "camera": "entry",
        "id": s.sound,
        "member_id": key(),
        "kind": "sound",
        "label": "knock",
        "score": 0.8,
        "validity": "current",
        "observed_at": LATER,
        "spatial": [],
        "sound_group_id": s.group,
        "source": "secret",
    }

    def link(peer, route, kind, enabled=True):
        return {
            "enabled": enabled,
            "route_id": route,
            "uncertainty_ms": 50,
            "travel_ms": 5000,
            "departure": {
                "camera": "entry",
                "visit_id": s.visit,
                "observation_id": person["id"],
                "line": "gate",
                "direction": DIRECTION,
            },
            "arrival": {
                "camera": "drive",
                "visit_id": peer,
                "observation_id": key(),
                "line": "path",
                "direction": DIRECTION,
            },
            "corroboration": {"kind": kind, "observation_id": key() if kind == "arrival_input" else None},
        }

    s.detail = {
        "schema_version": 1,
        "camera": "entry",
        "visit_id": s.visit,
        "revision": 3,
        "moves": [{"member_id": s.member, "from_id": s.peer, "to_id": s.visit, "moved_at": TIME}],
        "state": "closed",
        "end_reason": "quiet",
        "observations": [person, sound],
        "previous_id": "secret",
        "summary": "secret",
        "sound_context": [{"sound_id": s.sound, "status": "nearby"}],
        "face_evidence": [
            {"evidence_id": k, "kind": kind, "decision_id": s.decision, "expires_at": EXPIRES}
            for k, kind in ((s.face, "known"), (s.thumb, "thumbnail"))
        ],
        "clips": [
            {
                "evidence_id": s.clip,
                "kind": "clip",
                "member_id": s.member,
                "expires_at": EXPIRES,
                "start_at": TIME,
                "end_at": LATER,
            }
        ],
        "links": [
            link(s.peer, "door", "arrival_input"),
            link(s.match, "faces", "independent_matches"),
            link(key(), "dismissed", "arrival_input", False),
        ],
    }
    s.summary = {
        "visit_id": s.visit,
        "camera": "entry",
        "started_at": TIME,
        "last_at": TIME,
        "labels": ["person"],
        "revision": 3,
        "state": "closed",
        "end_reason": "quiet",
        "private": "secret",
        "links": s.detail["links"],
    }

    async def handle(request):
        s.calls.append(request.path)
        assert request.headers.getall("Authorization") == ["Bearer " + "x" * 48]
        assert "range" not in request.headers and "x-havencore-dashboard" not in request.headers
        if s.hook:
            await s.hook(request.path)
        if s.fail:
            return s.fail()
        if request.path == "/recap" and hasattr(s, "feed"):
            s.query = dict(request.query)
            return web.json_response(s.feed)
        if request.path == "/health":
            return web.json_response(s.health)
        if request.path == "/cameras":
            return web.json_response(
                {"schema_version": 1, "cameras": ["entry", "drive"], "edit_cameras": ["entry"]}
            )
        if request.path == "/activity":
            assert request.query["camera"] == "entry"
            s.query = dict(request.query)
            if "person_id" in request.query and hasattr(s, "matches"):
                assert s.query["person_id"] == s.person and s.query["outcome"] == "identified"
                return web.json_response(s.matches)
            return web.json_response(
                {
                    "schema_version": 1,
                    "sound": request.query["sound"] == "true",
                    "filtered": "zone" in request.query,
                    "items": [s.summary],
                    "next": None,
                }
            )
        if request.path == "/visits/" + s.visit:
            return web.json_response(s.detail)
        if request.path == "/visits/" + s.visit + "/paths" and hasattr(s, "paths"):
            s.query = dict(request.query)
            return web.json_response(s.paths)
        if "/recordings/" in request.path and hasattr(s, "index"):
            s.query = dict(request.query)
            if request.path.endswith("/parts/0"):
                return web.Response(body=s.part, content_type="video/mp4")
            if request.path.endswith("/parts/18") and hasattr(s, "late"):
                return web.Response(body=s.late, content_type="video/mp4")
            if request.path.endswith(s.detail["recording"]["recording_id"]):
                result = dict(s.index)
                if request.query["annotations"] == "false":
                    result.pop("strokes", None)
                return web.json_response(result)
            raise web.HTTPNotFound()
        if "/evidence/" in request.path:
            assert dict(request.query) == {"camera": "entry", "revision": "3"}
            if request.path.endswith(s.clip):
                return web.Response(body=getattr(s, "video", b"0123456789"), content_type="video/mp4")
            return web.Response(body=b"png", content_type="image/png")
        raise web.HTTPNotFound()

    async def move(request):
        assert request.headers.getall("Authorization") == ["Bearer " + "e" * 48]
        assert "x-havencore-dashboard" not in request.headers
        body = await request.json()
        s.edits.append(body)
        if s.edit_fail:
            return s.edit_fail()
        return web.json_response(
            {"schema_version": 1, "visit_id": body.get("target", s.peer), "secret": True}
        )

    app = web.Application()

    async def review(request):
        assert request.headers.getall("Authorization") == ["Bearer " + "r" * 48]
        if request.method == "GET":
            assert dict(request.query) == {"camera": "entry", "revision": "3"}
            if s.hook:
                await s.hook(request.path)
            return web.json_response([{"evidence_id": s.face, "revision": 0, "proof": "f" * 64}])
        body = await request.json()
        s.edits.append(body)
        if s.edit_fail:
            return s.edit_fail()
        return web.json_response(
            {
                "id": s.face,
                "revision": 1,
                "action": body["action"],
                "request_id": body["request_id"],
                "person_id": body.get("person_id"),
            }
        )

    reviews = "/visits/" + s.visit + "/reviews"
    app.router.add_get(reviews, review)
    app.router.add_post(reviews + "/" + s.face, review)
    monkeypatch.setattr(camera_visits, "_REVIEW", tmp_path / "review")
    app.router.add_get("/{path:.*}", handle)
    app.router.add_post("/visits/" + s.visit + "/move", move)
    # Match the private camera service, which suppresses access logs.
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        monkeypatch.setattr(camera_visits, "_ROOT", f"http://127.0.0.1:{runner.addresses[0][1]}")
        yield s
    finally:
        await runner.cleanup()


async def get(client, path, headers, status=200, **params):
    result = await client.get(path, params=params or {"camera": "entry"}, headers=headers)
    assert result.status_code == status, result.text
    assert "no-store" in result.headers["cache-control"]
    assert "secret" not in result.text and "x" * 48 not in result.text
    assert '"segment"' not in result.text
    return result


async def test_grants_old_roles_and_kiosk_isolation(client, pool, source):
    uid, auth = await pair(client)
    kiosk, screen = await display(client)
    state = await load(client)
    assert all(
        not {"visit_read", "sound_read", "clip_read"}.intersection(r["grants"]) for r in state["roles"]
    )
    path = "/devices/" + str(uid)
    old = access(state, uid, "Owner", cameras=["camera.entry"])
    for name in ("visit_cameras", "clip_cameras", "sound_cameras"):
        del old[name]
    state = await write(client, state, path, access=old)
    await registry.ensure_schema()
    for headers in (auth, screen):
        for url in (PHONE, PHONE + "/access", source.path, source.path + "/paths", source.media + source.face):
            await get(client, url, headers, 403)
        await get(client, WEB, DASH | headers, 403)
    assert not source.calls
    assert not await registry.set_visits(kiosk, ["entry"], [], [])
    for grants in (["clip_read"], ["sound_read"]):
        await write(
            client, state, "/roles", "POST", 422, role={"name": "Visits", "display": False, "grants": grants}
        )
    await write(
        client,
        state,
        "/roles",
        "POST",
        422,
        role={"name": "Visits", "display": True, "grants": ["visit_read"]},
    )
    grants = ["visit_read", "clip_read", "sound_read"]
    state = await write(
        client, state, "/roles", "POST", 201, role={"name": "Visits", "display": False, "grants": grants}
    )
    new = access(
        state,
        uid,
        "Visits",
        cameras=[],
        visit_cameras=["entry"],
        clip_cameras=["entry"],
        sound_cameras=["entry"],
    )
    for invalid in (
        {"visit_cameras": ["camera.entry"]},
        {"visit_cameras": ["*"]},
        {"clip_cameras": ["drive"]},
        {"sound_cameras": ["drive"]},
    ):
        await write(client, state, path, status=422, access=new | invalid)
    state = await write(client, state, path, access=new)
    assert (await client.get(ME, headers=auth)).json()["scopes"] == ["identity"]
    assert (await get(client, PHONE + "/access", auth)).json() == {
        "schema_version": 1,
        "visit_cameras": ["entry"],
        "clip_cameras": ["entry"],
        "sound_cameras": ["entry"],
        "people": False,
    }
    key_path = "/roles/" + role(state, "Visits")["id"]
    for values in ([], grants):
        state = await write(
            client, state, key_path, role={"name": "Visits", "display": False, "grants": values}
        )
        await get(client, PHONE, auth, 403)
        assert not access(state, uid)["clip_cameras"] and not access(state, uid)["sound_cameras"]
    assert await run(Namespace(command="visits", pairing_id=uid, cameras=["entry"], clips=[], sounds=[])) == 0
    assert (await get(client, PHONE + "/access", auth)).json()["visit_cameras"] == ["entry"]


async def test_dashboard_is_separate_and_transport_fails_closed(client, source):
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    await get(client, "http://agent" + PHONE, auth, 403)
    await get(client, PHONE, DASH, 401)
    await get(client, PHONE, auth, 422, camera="entry", sound=True)
    await get(client, PHONE, auth, 403, camera="drive")
    for headers in (
        {},
        auth,
        DASH | auth,
        DASH | {"Origin": "https://elsewhere"},
        DASH | {"Sec-Fetch-Site": "cross-site"},
    ):
        await get(client, WEB, headers, 403)
    assert not source.calls
    path = source.path.replace(PHONE, WEB)
    result = await get(client, path, DASH)
    assert result.json()["revision"] == 3 and len(result.json()["links"]) == 2
    for hidden in (source.group, "nearby", "sound_context", "dismissed", "corroboration"):
        assert hidden not in result.text
    assert (await get(client, path + "/evidence/" + source.clip, DASH)).content == b"0123456789"
    source.fail = lambda: web.Response(status=302, headers={"Location": "/secret"})
    await get(client, PHONE, auth, 502)
    assert source.calls[-1] == "/activity"
    source.fail = lambda: web.json_response({"schema_version": 2, "message": "secret"})
    await get(client, PHONE, auth, 502)
    camera_visits._TOKEN.unlink()
    await get(client, PHONE, auth, 503)


async def test_dashboard_filters_and_edits_never_reach_the_phone_router(client, source):
    s = source
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], ["entry"], ["entry"])
    query = {"camera": "entry", "zone": "gate", "direction": DIRECTION, "person_id": s.person, "since": TIME}
    await get(client, PHONE, auth, 422, **query)
    await get(client, WEB, DASH, **query)
    assert {k: s.query[k] for k in query} == query
    await get(client, WEB, DASH, 502, camera="entry", label="person")  # old service ignores filters
    assert "moves" not in (await get(client, s.path, auth)).json()
    assert (await get(client, WEB + "/" + s.visit, DASH)).json()["moves"][0]["from_id"] == s.peer
    common = {"schema_version": 1, "camera": "entry", "expected": 3}
    split = dict(common, action="split", member_id=s.member)
    merge = dict(common, action="merge", target=s.peer, target_revision=5)
    url = WEB + "/" + s.visit + "/move"

    async def post(body, status, headers=DASH):
        reply = await client.post(url, headers=headers, json=body)
        assert reply.status_code == status, reply.text
        assert "no-store" in reply.headers["cache-control"]
        assert "secret" not in reply.text
        return reply.json()

    assert (await get(client, WEB + "/access", DASH)).json()["edit_cameras"] == []
    await post(split, 403)
    camera_visits._EDIT.write_text("e" * 48)
    assert (await get(client, WEB + "/access", DASH)).json()["edit_cameras"] == ["entry"]
    assert "edit_cameras" not in (await get(client, PHONE + "/access", auth)).json()
    assert (await client.post(s.path + "/move", headers=auth, json=split)).status_code == 404
    for headers in (
        DASH | auth,
        {"X-HavenCore-Dashboard": "camera-visits"},
        DASH | {"Origin": "https://other"},
    ):
        await post(split, 403, headers)
    await post(split | {"camera": "drive"}, 403)
    await post(split | {"expected": True}, 422)
    await post(merge | {"member_id": s.member}, 422)
    assert not s.edits
    assert (await post(split, 200))["visit_id"] == s.peer
    await post(merge, 200)
    for status in (409, 422):
        s.edit_fail = lambda status=status: web.json_response({"detail": "secret"}, status=status)
        await post(merge, status)
    assert s.edits == [split, merge, merge, merge]


async def test_redact_links_sound_and_derivatives_before_disclosure(client, source):
    uid, auth = await pair(client)
    s = source
    await registry.set_visits(uid, ["entry"], [], [])
    page = await get(client, PHONE, auth, limit=1, camera="entry")
    assert page.json()["items"][0]["revision"] is None and s.peer not in page.text
    result = await get(client, s.path, auth)
    detail = result.json()
    assert not detail["links"] and not detail["evidence"]
    assert len(detail["observations"]) == 1 and detail["last_at"] == detail["started_at"]
    for hidden in (
        s.peer,
        s.match,
        "drive",
        s.person,
        s.decision,
        s.face,
        s.thumb,
        s.clip,
        s.group,
        s.sound,
        "sound",
        "knock",
        "nearby",
        "revision",
        "summary",
        "previous_id",
    ):
        assert hidden not in result.text
    for evidence in (s.face, s.thumb, s.clip, key()):
        await get(client, s.media + evidence, auth, 404)
    assert not any("/evidence/" in url for url in s.calls)
    await registry.set_visits(uid, ["entry", "drive"], [], ["entry"])
    result = await get(client, s.path, auth)
    assert "knock" in result.text and s.sound in result.text and s.peer in result.text
    assert all(value not in result.text for value in (s.match, s.person, s.group, "nearby", "dismissed"))
    await registry.set_people(uid, "read")
    result = await get(client, s.path, auth)
    assert s.match in result.text and s.person in result.text and s.clip not in result.text
    assert (await get(client, s.media + s.thumb, auth)).content == b"png"
    s.detail["links"][0]["enabled"] = False
    assert s.peer not in (await get(client, s.path, auth)).text  # same local revision
    await registry.set_visits(uid, ["entry"], [], [])
    assert not (await get(client, s.path, auth)).json()["links"]
    s.summary["camera"] = "drive"
    await get(client, PHONE, auth, 502)
    s.detail["observations"][0]["camera"] = "drive"
    await get(client, s.path, auth, 404)
    s.detail["observations"].pop(0)
    await get(client, s.path, auth, 404)


async def test_ranges_and_revocation_after_slow_reads(client, source):
    uid, auth = await pair(client)
    s = source
    await registry.set_visits(uid, ["entry", "drive"], ["entry"], [])
    path = s.media + s.clip
    for spec, expected, span in (
        ("1-2", b"12", "1-2"),
        ("7-", b"789", "7-9"),
        ("-4", b"6789", "6-9"),
        ("0-99", b"0123456789", "0-9"),
    ):
        data = await get(client, path, auth | {"Range": "bytes=" + spec}, 206)
        assert data.content == expected and data.headers["content-range"] == "bytes " + span + "/10"
        assert data.headers["content-type"] == "video/mp4" and "etag" not in data.headers
    for spec in ("1-0", "10-", "-", "-0", "0-0,2-2", "1" * 100 + "-"):
        data = await get(client, path, auth | {"Range": "bytes=" + spec}, 416)
        assert data.headers["content-range"] == "bytes */10" and not data.content
    await get(client, path, list(auth.items()) + [("Range", "bytes=0-2")] * 2, 416)
    await get(client, s.media + s.face, auth, 404)

    async def drop_peer(url):
        await registry.set_visits(uid, ["entry"], ["entry"], [])

    async def drop_people(url):
        await registry.set_people(uid, "off")

    async def drop_clip(url):
        if "/evidence/" in url:
            await registry.set_visits(uid, ["entry"], [], [])

    async def revoke(url):
        if "/evidence/" in url:
            await registry.revoke(uid)

    s.hook = drop_peer
    await get(client, s.path, auth, 403)
    await registry.set_people(uid, "read")
    s.hook = drop_people
    await get(client, s.path, auth, 403)
    s.hook = drop_clip
    await get(client, path, auth | {"Range": "bytes=0-1"}, 403)
    await get(client, path, auth, 404)
    await registry.set_visits(uid, ["entry"], ["entry"], [])
    s.hook = revoke
    await get(client, path, auth | {"Range": "bytes=0-2"}, 401)


async def test_removed_media_cannot_finish_even_with_an_unchanged_revision(client, source):
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], ["entry"], [])

    async def erase(url):
        if "/evidence/" in url:
            source.detail["clips"] = []

    source.hook = erase
    await get(client, source.media + source.clip, auth | {"Range": "bytes=0-1"}, 404)


async def test_recap_scoped_before_counting_and_after_read(client, source):
    uid, auth = await pair(client)
    _, screen = await display(client)
    await registry.set_visits(uid, ["entry"], [], [])
    path = PHONE + "/recap"
    await get(client, path, screen, 403)
    await get(client, WEB + "/recap", DASH | auth, 403)
    await get(client, path, auth, 403, camera="drive")
    await get(client, path, auth, 422, camera="entry", sound=True)
    assert not source.calls
    row = {
        "camera": "entry",
        "visit_id": source.visit,
        "member_id": source.member,
        "run_id": key(),
        "epoch": 1,
        "config_revision": 7,
        "id": key(),
        "observed_at": TIME,
        "kind": "ha",
        "label": "animal",
        "preview": False,
        "private": "secret",
    }
    data = {
        "schema_version": 1,
        "camera": "entry",
        "sound": False,
        "clips": False,
        "partial": False,
        "since": "2029-12-31T01:00:05Z",
        "until": LATER,
        "items": [row],
    }
    source.fail = lambda: web.json_response(data)
    query = {"camera": "entry", "until": LATER}
    result = await get(client, path, auth, **query)
    assert source.calls == ["/recap"] and source.member not in result.text
    assert result.json()["encounters"][0]["assessment"] == "sensor_only"
    for change in (
        {"camera": "drive"},
        {"preview": True},
        {"observed_at": LATER},
        {"kind": "sound", "label": "knock"},
        {"animal_type": "cat"},
    ):
        data["items"] = [row | change]
        await get(client, path, auth, 502, **query)
    data["items"] = [row, row]
    await get(client, path, auth, 502, **query)
    data["items"] = [row]

    async def revoke(_):
        await registry.set_visits(uid, [], [], [])

    source.hook = revoke
    await get(client, path, auth, 403, **query)


async def test_wildlife_preview_needs_same_current_animal_clip_and_grant(client, source):
    from selene_agent.services.scene_media import select

    from tests.test_camera_scenes import numbered

    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    row = source.detail["observations"][0]
    path = source.path + "/wildlife/" + row["id"]
    await get(client, path, auth, 403)
    assert not source.calls
    await registry.set_visits(uid, ["entry"], ["entry"], [])
    await get(client, path, auth, 404)
    row.update(label="animal", observed_at="2030-01-01T01:00:02.320Z")
    row["validity"] = "late"
    await get(client, path, auth, 404)
    row["validity"] = "current"
    assert not any("/evidence/" in p for p in source.calls)
    source.video = numbered(50)
    reply = (await get(client, path, auth)).json()
    assert reply["png"] == select(source.video, 5000, 2320, "instant")["media"][0]
    assert reply["expires_at"] == EXPIRES and reply["observation_id"] == row["id"]

    async def erase(url):
        if "/evidence/" in url:
            source.detail["clips"] = []

    source.hook = erase
    clips = source.detail["clips"]
    await get(client, path, auth, 404)
    source.detail["clips"] = clips

    async def revoke(url):
        if "/evidence/" in url:
            await registry.set_visits(uid, ["entry"], [], [])

    source.hook = revoke
    await get(client, path, auth, 403)


async def test_visit_owner_review_authority_and_receipts(client, pool, source):
    uid, auth = await pair(client)
    _, screen = await display(client)
    await registry.set_visits(uid, ["entry"], [], [])
    await registry.set_people(uid, "review")
    s = source
    target = uuid4()
    await pool.execute("CREATE TABLE people (id uuid PRIMARY KEY,name text)")
    await pool.execute("INSERT INTO people VALUES ($1,'Example')", target)
    command = {
        "request_id": key(),
        "expected_revision": 0,
        "action": "correct",
        "person_id": str(target),
        "evidence_id": "f" * 64,
    }

    async def submit(headers, status, body=command, camera="entry", root=PHONE):
        response = await client.post(
            f"{root}/{s.visit}/reviews/{s.face}",
            params={"camera": camera},
            headers=headers,
            json=body,
        )
        assert response.status_code == status, response.text
        assert "no-store" in response.headers["cache-control"]
        return response

    assert "review" not in (await get(client, s.path, auth)).text
    await submit(auth, 503)
    camera_visits._REVIEW.write_text("r" * 48)
    await submit(screen, 403)
    await submit(auth, 403, camera="drive")
    await submit(auth | DASH, 403)
    await submit(DASH | auth, 403, root=WEB)
    await submit({"X-HavenCore-Dashboard": "camera-visits"}, 403, root=WEB)
    await submit(auth, 422, command | {"action": "add_reference"})
    await submit(auth, 422, command | {"person_id": None, "name": "Example"})
    await submit(auth, 409, command | {"person_id": key()})
    assert not s.edits
    for path, headers in ((s.path, auth), (WEB + "/" + s.visit, DASH)):
        detail = (await get(client, path, headers)).json()
        assert [(e["kind"], e["review"]) for e in detail["evidence"] if "review" in e] == [
            ("face", {"revision": 0, "proof": "f" * 64})
        ]
    receipt = (await submit(auth, 200)).json()
    assert receipt["person_name"] == "Example" and not receipt["embedding_contributed"]
    assert s.edits[-1] == command | {"camera": "entry", "phone": str(uid)}
    dismiss = dict(command, action="dismiss", request_id=key(), person_id=None)
    assert (await submit(DASH, 200, dismiss, root=WEB)).json()["review_state"] == "rejected"
    assert "phone" not in s.edits[-1]
    s.edit_fail = lambda: web.json_response(
        {
            "id": s.face,
            "revision": 1,
            "action": "correct",
            "request_id": key(),
            "person_id": str(target),
        }
    )
    await submit(auth, 502)
    s.edit_fail = lambda: web.Response(status=409)
    await submit(auth, 409)

    async def revoke(path):
        if path.endswith("/reviews"):
            await registry.set_people(uid, "read")

    s.hook = revoke
    await get(client, s.path, auth, 403)
    assert "review" not in (await get(client, s.path, auth)).text
    await submit(auth, 403)
    await registry.set_people(uid, "review")
    await registry.set_visits(uid, [], [], [])
    await submit(auth, 403)
    assert len(s.edits) == 4


async def test_measured_paths_require_the_same_reader_and_current_visible_anchor(client, source):
    s = source
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    url = s.path + "/paths"
    web_url = url.replace(PHONE, WEB)
    detail = (await get(client, s.path, auth)).json()
    assert "paths" not in detail and not detail["evidence"]
    query = {"camera": "entry", "version": detail["path_version"]}
    # Old private service. Normal detail still works and has no path dependency.
    assert s.calls == ["/visits/" + s.visit]
    assert not (await get(client, url, auth, **query)).json()["items"]
    await get(client, url, DASH | auth, 403, **query)
    await get(client, web_url, DASH | auth, 403, **query)
    await get(client, web_url, DASH, 409, **query)
    await get(client, url, auth, 403, **(query | {"camera": "drive"}))
    await get(client, url, auth, 422, revision=3, **query)

    point = {"x": 0.25, "y": 1, "ms": 25, "start": True}
    path = {
        "member_id": s.member,
        "anchor_id": detail["observations"][0]["id"],
        "simplified": True,
        "points": [point, dict(point, x=0.5, ms=1000, start=False), dict(point, ms=5000)],
    }
    s.paths = {
        "schema_version": 1,
        "visit_id": s.visit,
        "camera": "entry",
        "revision": 3,
        "items": [dict(path, person_id=s.person, secret=True)],
        "next": None,
        "secret": True,
    }
    result = await get(client, url, auth, **query)
    assert s.query == {"camera": "entry", "revision": "3"}
    assert result.json()["items"] == [path]
    assert all(field not in result.text for field in (s.sound, s.person, s.clip, "revision"))
    dashboard = (await get(client, s.path.replace(PHONE, WEB), DASH)).json()
    assert (await get(client, web_url, DASH, camera="entry", version=dashboard["path_version"])).json()[
        "items"
    ] == [path]
    original = s.paths
    for bad in (
        {"camera": "drive"},
        {"visit_id": key()},
        {"revision": 4},
        {"next": key()},
        {"items": [path, path]},
        {"items": [dict(path, anchor_id=s.sound)]},
        {"items": [dict(path, member_id=key())]},
        {"items": [dict(path, points=[point, point])]},
        {"items": [dict(path, points=[dict(point, start=False)])]},
        {"items": [dict(path, points=[dict(point, x=1.1)])]},
        {"items": [dict(path, points=[point] * 129)]},
    ):
        s.paths = original | bad
        await get(client, url, auth, 502, **query)
    # A mask change need not change the visit counter.
    s.paths = original | {"items": []}
    assert not (await get(client, url, auth, **query)).json()["items"]
    s.detail["revision"] += 1
    await get(client, url, auth, 409, **query)
    s.detail["revision"] = 3
    s.paths = original

    async def withdraw(route):
        if route.endswith("/paths"):
            await registry.set_visits(uid, [], [], [])

    s.hook = withdraw
    await get(client, url, auth, 403, **query)
    await registry.set_visits(uid, ["entry"], [], [])

    async def revoke(route):
        if route.endswith("/paths"):
            await registry.revoke(uid)

    s.hook = revoke
    await get(client, url, auth, 401, **query)


async def test_paths_page_keeps_the_exact_cursor_and_version(client, source):
    s = source
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    rows = [
        dict(s.detail["observations"][0], id=key(), member_id=m) for m in sorted(key() for _ in range(17))
    ]
    s.detail["observations"] = rows
    query = {"camera": "entry", "version": (await get(client, s.path, auth)).json()["path_version"]}
    items = [
        {
            "member_id": r["member_id"],
            "anchor_id": r["id"],
            "simplified": False,
            "points": [{"ms": 0, "start": True, "x": 0, "y": 0}],
        }
        for r in rows
    ]
    after = rows[15]["member_id"]
    s.paths = {
        "schema_version": 1,
        "camera": "entry",
        "visit_id": s.visit,
        "revision": 3,
        "next": after,
        "items": items[:16],
    }
    url = s.path + "/paths"
    assert (await get(client, url, auth, **query)).json()["next"] == after
    s.paths.update(items=items[16:], next=None)
    assert (await get(client, url, auth, **query, after=after)).json()["items"] == items[16:]
    assert s.query["after"] == after
    await get(client, url, auth, 404, after=key(), **query)
    await get(client, url, auth, 502, after=rows[16]["member_id"], **query)

    # A replacement can commit between the detail and private cursor reads.
    del s.paths
    await get(client, url, auth, 404, after=after, **query)

    async def replace(route):
        if route.endswith("/paths"):
            s.detail["revision"] += 1

    s.hook = replace
    await get(client, url, auth, 409, after=after, **query)


async def test_clear_replaces_anchors_without_extending_the_visible_clock(client, source):
    s = source
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry", "drive"], ["entry"], [])
    await registry.set_people(uid, "review")
    camera_visits._REVIEW.write_text("r" * 48)
    before = (await get(client, s.path, auth)).json()
    assert len(before["links"]) == 2 and "report_stage" not in before
    (offer,) = [item["review"] for item in before["evidence"] if "review" in item]
    old, sound = s.detail["observations"]
    clear = dict(
        old,
        id=key(),
        member_id=key(),
        decision_id=None,
        decision=None,
        source="clear",
        observed_at="2030-01-01T00:59:59Z",
    )
    # Include obsolete link and evidence references in the upstream fixture.
    s.detail.update(
        revision=4,
        moves=[],
        observations=[clear, sound],
        report_stage="complete",
        object_bounds={"first": TIME, "last": TIME},
        last_at=LATER,
    )
    current = (await get(client, s.path, auth)).json()
    assert current["report_stage"] == "complete" and current["started_at"] == current["last_at"] == TIME
    assert current["observations"][0]["observed_at"] == clear["observed_at"]
    assert not current["links"] and not current["evidence"]
    assert all(value not in str(current) for value in (s.member, s.person, s.sound, s.face, s.peer))
    await get(client, s.media + s.face, auth, 404)
    await get(client, s.path + "/paths", auth, 409, camera="entry", version=before["path_version"])
    s.edit_fail = lambda: web.Response(status=409)
    result = await client.post(
        s.path + "/reviews/" + s.face,
        params={"camera": "entry"},
        headers=auth,
        json={
            "action": "dismiss",
            "evidence_id": offer["proof"],
            "expected_revision": offer["revision"],
            "request_id": key(),
        },
    )
    assert result.status_code == 409
    # A new, independently supported crossing can link the new member.
    s.detail["links"][0]["departure"]["observation_id"] = clear["id"]
    await registry.set_visits(uid, ["entry", "drive"], [], ["entry"])
    current = (await get(client, s.path, auth)).json()
    assert current["last_at"] == LATER and len(current["links"]) == 1
    await registry.set_visits(uid, ["entry"], [], [])
    assert not (await get(client, s.path, auth)).json()["links"]
    s.detail["object_bounds"]["first"] = LATER
    await get(client, s.path, auth, 502)
    s.fail = lambda: web.Response(status=400)
    for root, headers in ((PHONE, auth), (WEB, DASH)):
        await get(client, root, headers, 400, camera="entry", after=key())


@pytest.mark.skipif(not os.getenv("HAVEN_CAMERA_TEST_REPORTS"), reason="requires guarded two-pass reports")
async def test_guarded_visit_through_both_readers(client, source, monkeypatch):
    """Replay the private H.264 snapshots from camera/tests/two_pass_smoke.py."""
    reports = json.loads(Path(os.environ["HAVEN_CAMERA_TEST_REPORTS"]).read_text())
    s = source
    s.visit = reports[0]["detail"]["visit_id"]
    (decision,) = [o["decision"] for o in reports[-1]["detail"]["observations"] if o["decision"]]
    s.person = decision["person_id"]
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], [], [])
    versions = {}
    original = None
    question = {"schema_version": 1, "camera": "entry", "question": "People in the last 24 hours"}

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime.fromisoformat(s.feed["until"]).astimezone(tz)

    monkeypatch.setattr(visit_history, "datetime", Clock)
    for report, stage in zip(reports, ("preliminary", "improved", "complete"), strict=True):
        s.detail, s.paths, s.feed = report["detail"], report["paths"], report["recap"]
        (s.summary,) = report["page"]["items"]
        s.matches = report["matches"]
        assert s.detail["notice"] is None and not s.detail["delivery_authorized"]
        for root, headers in ((PHONE, auth), (WEB, DASH)):
            path = root + "/" + s.visit
            (row,) = (await get(client, root, headers)).json()["items"]
            detail = (await get(client, path, headers)).json()
            for field in ("visit_id", "started_at", "last_at", "labels", "report_stage"):
                assert row[field] == detail[field]
            assert row["report_stage"] == stage and row["visit_id"] == s.visit
            assert row["labels"] == ["person"] and detail["evidence"] == []
            assert "object_bounds" not in detail and "run_id" not in detail
            if root == PHONE:
                assert row["revision"] is None and "revision" not in detail
                assert s.person not in str(detail)
            else:
                assert (s.person in str(detail)) == (stage != "preliminary")
                filtered = await get(
                    client, WEB, DASH, camera="entry", person_id=s.person, outcome="identified"
                )
                assert len(filtered.json()["items"]) == int(stage != "preliminary")
            if root in versions:
                await get(client, path + "/paths", headers, 409, camera="entry", version=versions[root])
            versions[root] = detail["path_version"]
            page = await get(client, path + "/paths", headers, camera="entry", version=versions[root])
            (trail,) = page.json()["items"]
            assert trail == s.paths["items"][0]
            assert {o["member_id"] for o in detail["observations"]} == {trail["member_id"]}
            if stage == "preliminary":
                original = trail["member_id"]
            else:
                assert original not in str(detail)
        recap = (await get(client, PHONE + "/recap", auth, camera="entry", until=s.feed["until"])).json()
        assert recap["visits"] == 1 and recap["by_label"] == {"person": 1}
        answer = await client.post(PHONE + "/ask", headers=auth, json=question)
        assert [r["visit_id"] for r in answer.json()["sources"]] == [s.visit]
    question["person_id"] = s.person
    assert (await client.post(PHONE + "/ask", headers=auth, json=question)).status_code == 403
    await registry.set_people(uid, "review")
    detail = (await get(client, PHONE + "/" + s.visit, auth)).json()
    assert s.person in str(detail) and not detail["evidence"]
    answer = await client.post(PHONE + "/ask", headers=auth, json=question)
    assert [r["visit_id"] for r in answer.json()["sources"]] == [s.visit]
    await registry.set_people(uid, "off")
    await get(
        client, PHONE + "/" + s.visit + "/paths", auth, 409, camera="entry", version=detail["path_version"]
    )
    assert s.person not in (await get(client, PHONE + "/" + s.visit, auth)).text


@pytest.fixture
async def recording(client, source):
    s = source
    s.uid, s.auth = await pair(client)
    await registry.set_visits(s.uid, ["entry", "drive"], ["entry"], [])
    s.part = b"0123456789"
    ref = {"recording_id": key(), "review_at": TIME, "duration_ms": 3000, "expires_at": EXPIRES}
    s.detail.update(recording=ref, moves=[], clips=[], face_evidence=[])
    person = s.detail["observations"][0]
    person["source"] = "clear"
    sample = {"ms": 0, "end_ms": 100, "box": [0, 0.2, 1, 0.8], "score": 0.88, "detail": None, "secret": True}
    stroke = {
        "member_id": s.member,
        "anchor_id": person["id"],
        "anchor_ms": 0,
        "segment": 7,
        "label": "person",
        "samples": [sample],
        "person_name": "secret",
        "identity_observation_id": s.sound,
    }
    s.index = dict(
        schema_version=1,
        revision=3,
        visit_id=s.visit,
        camera="entry",
        **ref,
        parts=[[0, 100], [150, 3000]],
        gaps=[[100, 150]],
        secret=True,
        strokes=[stroke, dict(stroke, segment=8, samples=[dict(sample, ms=200, end_ms=300)])],
    )
    s.url = s.path + "/recordings/" + ref["recording_id"]
    s.video_url = s.url + "/parts/0"
    s.query_params = {
        "camera": "entry",
        "version": (await get(client, s.path, s.auth)).json()["path_version"],
    }
    return s


async def test_recording_grants_and_old_evidence(client, recording):
    s = recording
    query = s.query_params
    index = (await get(client, s.url, s.auth, **query)).json()
    assert "strokes" not in index and index["path_version"] == query["version"]
    assert s.query == {"camera": "entry", "revision": "3", "annotations": "false"}
    detail = (await get(client, s.path, s.auth)).json()
    assert detail["evidence"] == [] and detail["recording"]["recording_id"] == s.index["recording_id"]
    await get(client, s.media + s.index["recording_id"], s.auth, 404)
    result = await get(client, s.url, s.auth, annotations=True, **query)
    assert all(
        key not in result.text
        for key in (s.person, s.sound, "person_name", "identity_observation_id", "revision")
    )
    assert len(result.json()["strokes"]) == 2
    peer, other = await pair(client)
    await registry.set_visits(peer, ["entry", "drive"], ["entry"], [])
    _, kiosk = await display(client)
    for path in (s.url, s.video_url):
        await get(client, path, {}, 401, **query)
        await get(client, path, kiosk, 403, **query)
        await get(client, path, other, 409, **query)
        await get(client, path, s.auth | DASH, 403, **query)
        await get(client, path.replace(PHONE, WEB), DASH | s.auth, 403, **query)
        await get(client, path.replace(PHONE, WEB), DASH, 409, **query)
        await get(client, path, s.auth, 403, **(query | {"camera": "drive"}))
        await get(client, path, s.auth, 422, revision=3, **query)
        await get(client, path.replace(s.index["recording_id"], key()), s.auth, 404, **query)
    await registry.set_visits(s.uid, ["entry"], [], [])
    assert "recording" not in (await get(client, s.path, s.auth)).json()
    await get(client, s.url, s.auth, 403, **query)
    await get(client, s.video_url, s.auth, 403, **query)
    del s.detail["recording"]
    await registry.set_visits(s.uid, ["entry", "drive"], ["entry"], [])
    assert "recording" not in (await get(client, s.path, s.auth)).json()
    await get(client, s.url, s.auth, 404, **query)


async def test_recording_only_current_segment_can_show_a_name(client, pool, recording):
    s = recording
    await registry.set_people(s.uid, "read")
    await get(client, s.url, s.auth, 409, **s.query_params)
    await pool.execute("CREATE TABLE people (id uuid PRIMARY KEY,name text)")
    corrected = key()
    await pool.execute("INSERT INTO people VALUES ($1,'First'),($2,'Second')", s.person, corrected)
    person = s.detail["observations"][0]
    for expected in ("First", "Second", None):
        for path, auth in ((s.path, s.auth), (s.path.replace(PHONE, WEB), DASH)):
            version = (await get(client, path, auth)).json()["path_version"]
            query = {"camera": "entry", "version": version, "annotations": True}
            url = path + "/recordings/" + s.index["recording_id"]
            result = await get(client, url, auth, **query)
            first, later = result.json()["strokes"]
            assert first.get("person_name") == expected
            assert first.get("identity_observation_id") == (person["id"] if expected else None)
            assert "person_name" not in later and "identity_observation_id" not in later
            assert s.person not in result.text and corrected not in result.text
        if expected == "First":
            sample = s.index["strokes"][0]["samples"][0]
            sample["ms"] = 1  # No longer measured on the picture with the decision.
            assert "person_name" not in (await get(client, url, auth, **query)).text
            sample["ms"] = 0
            await pool.execute("DELETE FROM people WHERE id=$1", s.person)
            assert "person_name" not in (await get(client, url, auth, **query)).text
        s.detail["revision"] += 1
        s.index["revision"] += 1
        person["decision"] = (
            {"outcome": "identified", "person_id": corrected, "reason": "owner_label"}
            if expected == "First"
            else {"outcome": "uncertain", "reason": "dismissed"}
        )
        await get(client, url, auth, 409, **query)


@pytest.mark.parametrize(
    "action,status",
    [("clip", 403), ("people", 403), ("revoke", 401), ("edit", 409), ("erase", 404), ("expire", 404)],
)
async def test_recording_rechecked_before_releasing_range_or_overlay(client, recording, action, status):
    s = recording
    if action == "people":
        await registry.set_people(s.uid, "read")
        s.query_params["version"] = (await get(client, s.path, s.auth)).json()["path_version"]

    async def change(path):
        if "/recordings/" not in path:
            return
        if action == "clip":
            await registry.set_visits(s.uid, ["entry"], [], [])
        elif action == "people":
            await registry.set_people(s.uid, "off")
        elif action == "revoke":
            await registry.revoke(s.uid)
        elif action == "edit":
            s.detail["revision"] += 1
        elif action == "erase":
            del s.detail["recording"]
        else:
            s.detail["recording"]["expires_at"] = "2000-01-01T00:00:00Z"

    s.hook = change
    if action in ("edit", "people"):
        await get(client, s.url, s.auth, status, annotations=True, **s.query_params)
    else:
        await get(client, s.video_url, s.auth | {"Range": "bytes=-4"}, status, **s.query_params)


async def test_recording_malformed_or_unsupported_measurements(client, recording):
    s = recording
    original = s.index
    stroke = original["strokes"][0]
    sample = stroke["samples"][0]
    for bad in (
        {"revision": 4},
        {"visit_id": key()},
        {"recording_id": key()},
        {"camera": "drive"},
        {"schema_version": 2},
        {"gaps": []},
        {"parts": [[0, 120], [150, 3000]]},
        {"strokes": [dict(stroke, anchor_id=s.sound)]},
        {"strokes": [dict(stroke, anchor_ms=1)]},
        {"strokes": [dict(stroke, member_id=key())]},
        {"strokes": [stroke, stroke]},
        {"strokes": [dict(stroke, samples=[sample, dict(sample, ms=200, end_ms=300)])]},
        *(
            {"strokes": [dict(stroke, samples=[dict(sample, **change)])]}
            for change in (
                {"box": [0, 0, 2, 1]},
                {"box": [0, 1, 1, 0]},
                {"score": 1.01},
                {"detail": "dog"},
                {"end_ms": 110},
            )
        ),
    ):
        s.index = original | bad
        await get(client, s.url, s.auth, 502, annotations=True, **s.query_params)
    s.index = original
    s.detail["observations"][0]["source"] = "tracker"
    await get(client, s.url, s.auth, 502, annotations=True, **s.query_params)
    await get(client, s.url, s.auth, **s.query_params)
    for spec, status in (("0-2", 206), ("1-2,4-5", 416), ("10-", 416)):
        await get(client, s.video_url, s.auth | {"Range": "bytes=" + spec}, status, **s.query_params)
    await get(client, s.video_url, s.auth | {"Range": "bytes=1-2", "If-Range": "stale"}, **s.query_params)


@pytest.mark.skipif(not os.getenv("HAVEN_CAMERA_TEST_PLAYBACK"), reason="needs generated playback set")
async def test_generated_recording_through_both_readers(client, source):
    folder = Path(os.environ["HAVEN_CAMERA_TEST_PLAYBACK"])
    before, waiting, current, annotated = json.loads((folder / "playback.json").read_text())
    s = source
    s.part = (folder / "part.mp4").read_bytes()
    assert s.part[4:8] == b"ftyp"
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], ["entry"], [])
    s.visit = before["visit_id"]
    for root, headers in ((PHONE, auth), (WEB, DASH)):
        path = root + "/" + s.visit
        url = path + "/recordings/" + before["recording"]["recording_id"]
        previous = None
        for s.detail, s.index in ((before, waiting), (current, annotated)):
            detail = (await get(client, path, headers)).json()
            assert detail["evidence"] == []
            if previous:
                await get(client, url + "/parts/0", headers, 409, **previous)
            previous = {"camera": "entry", "version": detail["path_version"]}
            result = (await get(client, url, headers, annotations=True, **previous)).json()
            assert bool(result["strokes"]) == (s.detail == current)
            data = await get(client, url + "/parts/0", headers | {"Range": "bytes=4-7"}, 206, **previous)
            assert data.content == b"ftyp" and data.headers["content-range"] == f"bytes 4-7/{len(s.part)}"
            assert (await get(client, url + "/parts/0", headers, **previous)).content == s.part


@pytest.mark.skipif(not os.getenv("HAVEN_CAMERA_TEST_REVIEW"), reason="needs generated recovery set")
@pytest.mark.parametrize("name", ["failed", "late"])
async def test_recording_after_recovery(client, source, name):
    folder = Path(os.environ["HAVEN_CAMERA_TEST_REVIEW"])
    s = source
    s.detail, s.index = json.loads((folder / f"{name}.json").read_text())
    s.part = (folder / f"{name}-0.mp4").read_bytes()
    if name == "late":
        s.late = (folder / "late-18.mp4").read_bytes()
    s.visit = s.detail["visit_id"]
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["entry"], ["entry"], [])
    for root, headers, viewer in ((PHONE, auth, "phone"), (WEB, DASH, "dashboard")):
        path = root + "/" + s.visit
        detail = (await get(client, path, headers)).json()
        url = path + "/recordings/" + detail["recording"]["recording_id"]
        query = {"camera": "entry", "version": detail["path_version"]}
        clean = (await get(client, url, headers, **query)).json()
        index = (await get(client, url, headers, annotations=True, **query)).json()
        assert "strokes" not in clean and clean["parts"] == index["parts"] == s.index["parts"]
        assert all("person_name" not in stroke for stroke in index["strokes"])
        if name == "late":
            assert detail["report_stage"] == "complete"
            (dog,) = (stroke for stroke in index["strokes"] if stroke["label"] == "animal")
            assert dog["samples"][0]["ms"] == 92600 and dog["samples"][0]["detail"] == "dog"
        else:
            assert detail["report_stage"] == "first_pass_only" and index["strokes"] == []
        output = os.getenv("HAVEN_CAMERA_TEST_CLIENTS")
        if output:
            target = Path(output) / f"{viewer}-{name}"
            target.with_suffix(".json").write_text(json.dumps([detail, index]))
        parts = (0, 18) if name == "late" else (0,)
        for part in parts:
            response = await get(client, url + f"/parts/{part}", headers, **query)
            assert response.content == (s.late if part else s.part)
            if output:
                (Path(output) / f"{viewer}-{name}-{part}.mp4").write_bytes(response.content)
