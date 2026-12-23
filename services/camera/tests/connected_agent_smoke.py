"""Read the running synthetic pilot from a network-disabled agent container."""

import asyncio
import base64
import io
import json
import logging
import sys
from contextlib import nullcontext
from datetime import timedelta
from itertools import pairwise
from unittest.mock import AsyncMock, patch
from uuid import UUID, uuid4

import aiohttp
import asyncpg
import av
import httpx
from fastapi import FastAPI
from selene_agent.api import camera_visits as visits
from selene_agent.api import pairing, rooms
from selene_agent.autonomy import camera_delivery, camera_feed, camera_movement
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.autonomy.camera_policy import Settings
from selene_agent.autonomy.camera_rules import Context, simulate
from selene_agent.utils import camera_alerts as inbox
from selene_agent.utils import config
from selene_agent.utils.device_registry import device_registry as registry

CAMERA = "entry"
ROOT = "/companion/pairing/visits/"


async def recipients(conn):
    phone = None
    for label in ("phone", "silent", "declined", "room"):
        room = label == "room"
        invite = await registry.invite()
        pair = await registry.claim(invite.token, label, display=room)
        uid = pair.device.pairing_id
        if room:
            assert await registry.assign_display(uid, "hall", [], [])
        else:
            grants = [CAMERA] if label == "phone" else []
            assert await registry.set_visits(uid, [CAMERA], grants, grants)
        if label == "phone":
            assert await registry.set_people(uid, "read")
            phone = pair
        await conn.execute(
            """INSERT INTO camera_policy_targets(camera,pairing_id,kind,assignment,opted_in)
               SELECT $1,pairing_id,$2,assignment,$3 FROM paired_devices WHERE pairing_id=$4""",
            CAMERA,
            "room" if room else "phone",
            label in ("phone", "silent"),
            uid,
        )
    return phone


def policy(off):
    rules = []
    if off != "zones":
        rules.extend(
            [
                {
                    "id": "walk",
                    "zone": "path",
                    "when": {"class": "person", "dwell_s": 2},
                    "action": {"kind": "notify"},
                },
                {
                    "id": "park",
                    "zone": "drive",
                    "when": {"class": "vehicle", "event": "stop"},
                    "action": {"kind": "digest"},
                },
            ]
        )
    if off != "sound":
        rules.append(
            {"id": "knock", "when": {"class": "knock"}, "action": {"kind": "notify"}}
        )
    for rule in rules:
        rule["camera"] = CAMERA
        rule["when"]["presence"] = "away"
    return Settings.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "delivery": "dry_run",
                "timezone": "UTC",
                "rules": rules,
            }
        )
    )


async def dry_run(conn, visit, settings, off):
    """Exercise the real recipient filters and member slots in a rolled-back transaction."""
    health = await inbox.current_health()
    assert (
        not inbox.enabled() and not health.sources() and not visit.delivery_authorized
    )
    worker = health.cameras[CAMERA]
    facts = worker.policy_facts
    assert worker.run_id == visit.run_id and health.revision == visit.config_revision
    assert (
        not worker.delivery_authorized
        and not facts.unsupported(settings)
        and not facts.ha
    )
    assert facts.recognition == (off != "recognition")
    assert bool(facts.sounds) == (off != "sound")
    assert bool(facts.zones) == (off != "zones")
    await conn.execute(
        "UPDATE camera_policies SET settings=$1,fact_key=$2",
        settings.model_dump_json(by_alias=True),
        facts.key(),
    )
    # Supply a synthetic pin to the eligibility query alone. No engine or dispatch.
    targets = await conn.fetch(inbox.TARGETS, json.dumps({CAMERA: 1}))
    assert len(targets) == 3
    first = min(row.observed_at for row in visit.observations)
    entity = "binary_sensor.synthetic"
    state = {"entity_id": entity, "state": "off", "last_updated": first.isoformat()}
    with (
        patch.object(config, "AUTONOMY_CAMERA_PRESENCE", entity),
        patch.object(rooms, "_client", return_value=nullcontext()),
        patch.object(rooms, "_rest", AsyncMock(return_value=state)),
    ):
        away = await camera_feed.presence()
    assert away[0].state == "away"
    with patch.object(config, "AUTONOMY_CAMERA_PRESENCE", ""):
        assert not await camera_feed.presence()
    control = uuid4()

    # Use only the rows available at each simulated evaluation, within freshness.
    def winners(snapshot, at, policy, presence):
        return list(
            camera_delivery._winners(
                snapshot, policy, Context(at=at, presence=presence), set(), first
            )
        )

    for elapsed in (18, 105):
        at = first + timedelta(seconds=elapsed)
        snapshot = visit.model_copy(
            update={
                "observations": [o for o in visit.observations if o.observed_at <= at]
            }
        )

        assert not winners(snapshot, at, settings, ())
        assert not winners(
            snapshot, at, settings.model_copy(update={"rules": ()}), away
        )
        for row, rule in winners(snapshot, at, settings, away):
            if rule.id == "walk":
                decision = simulate(
                    settings, Context(at=at, presence=away), snapshot, row.id
                )
                known = elapsed == 18 and off != "recognition"
                assert decision.facts.identity == ("known" if known else "unresolved")
            for target in targets:
                for _ in range(2):
                    await camera_delivery._queue(
                        conn, target, visit, row, rule, [], at, control
                    )
    rows = await conn.fetch(
        """SELECT d.label,rule_id,member_id FROM camera_alerts a JOIN paired_devices d USING(pairing_id)
           WHERE submitted_at IS NULL AND posted_at IS NULL"""
    )
    expected = set()
    if off != "zones":
        for o in visit.observations:
            if o.label == "person":
                expected.update(
                    (label, "walk", o.member_id)
                    for label in ("phone", "silent", "room")
                )
            elif o.label == "vehicle":
                expected.update(
                    (label, "park", o.member_id) for label in ("phone", "silent")
                )
    if off != "sound":
        (sound,) = [o for o in visit.observations if o.kind == "sound"]
        expected.update(
            (label, "knock", sound.member_id) for label in ("phone", "room")
        )
    assert {tuple(row) for row in rows} == expected
    assert await conn.fetchval("SELECT count(*) FROM camera_alerts") == len(expected)
    assert not await conn.fetchval("SELECT count(*) FROM camera_alert_submissions")
    return len(expected), Context(at=first + timedelta(seconds=110), presence=away)


async def analysis(reader, visit, settings, context, off):
    scene = await scenes.read_scene(reader, CAMERA, visit.visit_id)
    assert scene.closed and not scene.gaps
    assert all(m.source is None for m in scene.moments if m.event == "sound")
    profile = camera_movement.Profile(
        camera=CAMERA,
        boundary="gate",
        inward="positive_to_negative",
        approach_zone="path",
        parking_zone="drive",
        config_revision=visit.config_revision,
        policy_revision=1,
    )
    args = reader, visit.visit_id, profile, settings, context
    queue = scenes.SceneQueue(busy=lambda: False)

    async def model(moment, selection):
        assert moment.label == "person" and moment.mode == "action"
        # The normal action request is four seconds at two samples/sec.
        assert len(selection.offsets) == 2 * seconds and len(selection.media) == 1, len(
            selection.offsets
        )
        assert all(y - x == 500 for x, y in pairwise(selection.offsets))
        # Decode the actual model input. The yellow marker is visible for one
        # frame at entry, before the worker confirms the zone transition.
        hits = []
        with av.open(io.BytesIO(base64.b64decode(selection.media[0]))) as video:
            (stream,) = video.streams
            assert stream.type == "video"
            for ms, frame in zip(selection.offsets, video.decode(stream), strict=True):
                rgb = frame.reformat(format="rgb24").planes[0]
                pos = 240 * rgb.line_size + 310 * 3
                if memoryview(rgb)[pos : pos + 3] == b"\xff\xff\x00":
                    hits.append(ms)
        assert hits == [(moment.at - moment.source.start) // scenes.MILLISECOND]
        return scenes.Hint(
            evidence_id=moment.source.evidence_id,
            at_ms=hits[0],
            appearance="carrying",
        )

    seconds = 4
    with patch.object(scenes, "_glimmer", side_effect=model) as requests:
        plain = await camera_movement.summarize(*args)
        assert not plain.description and not requests.await_count
        kinds = [f.kind for f in plain.findings]
        assert kinds.count("arrival") == (0 if off == "zones" else 2)
        assert kinds.count("vehicle_stop") == (0 if off == "zones" else 1)
        result = await camera_movement.summarize(*args, queue=queue)
        assert result == await camera_movement.summarize(*args, queue=queue)
        assert result.findings == plain.findings
        assert requests.await_count == int(off not in ("media", "clips", "zones"))
        assert bool(result.description) == bool(requests.await_count)
        if off == "all_on":
            # One selected action above, three more distinct windows, then refusal.
            moment = requests.await_args.args[0]
            for seconds in (2, 3, 5, 6):
                extra = await queue.describe(
                    reader, scene, moment, policy_revision=1, seconds=seconds
                )
                assert extra.status == ("budget" if seconds == 6 else "annotated"), (
                    extra.status
                )
            assert requests.await_count == 4
        return requests.await_count


async def playback(client, path):
    detail = await client.get(path, params={"camera": CAMERA})
    assert detail.status_code == 200, detail.status_code
    data = detail.json()
    params = {"camera": CAMERA, "version": data["path_version"]}
    paths = await client.get(path + "/paths", params=params)
    assert paths.status_code == 200, paths.status_code
    visible = {
        o["id"]: o["member_id"] for o in data["observations"] if o["kind"] == "object"
    }
    members = set()
    for item in paths.json()["items"]:
        assert visible[item["anchor_id"]] == item["member_id"]
        assert item["points"][0]["start"]
        members.add(item["member_id"])
    return data, params, members


async def two_pass(client, conn, phone, request):
    """Keep the same reader and visit across replacement, switchback and erasure."""
    key = request["visit"]
    previous = {}
    for stage in ("preliminary", "improved", "mixed", "erased", "expired"):
        if previous:
            request = json.loads(sys.stdin.readline())
        assert request["stage"] == stage and request["visit"] == key
        if stage != "expired":
            visit = await visits._read(camera_feed.Snapshot, "/visits/" + key)
            assert visit.visit_id == UUID(key) and visit.camera == CAMERA
            assert (
                not visit.delivery_authorized
                and not visit.notice
                and not inbox.enabled()
            )
            assert any(o.kind == "gap" for o in visit.observations)
        assert not await conn.fetchval("SELECT count(*) FROM camera_alerts")
        for root, headers in (
            (ROOT, {"Authorization": "Bearer " + phone.credential}),
            ("/camera-visits/", {"X-HavenCore-Dashboard": "camera-visits"}),
        ):
            client.headers = headers
            path = root + key
            page = await client.get(root.rstrip("/"), params={"camera": CAMERA})
            assert page.status_code == 200, page.status_code
            if root in previous:
                stale = await client.get(path + "/paths", params=previous[root])
                assert stale.status_code == (404 if stage == "expired" else 409)
            if stage == "expired":
                assert not page.json()["items"]
                gone = await client.get(path, params={"camera": CAMERA})
                assert gone.status_code == 404
                continue
            (row,) = page.json()["items"]
            data, previous[root], members = await playback(client, path)
            assert row["visit_id"] == data["visit_id"] == key
            assert row["report_stage"] == data["report_stage"] == visit.report_stage
            if stage != "erased":
                assert visit.report_stage == stage
            assert members == set(request["paths"])
            named = {
                o["member_id"]
                for o in data["observations"]
                if o.get("face", {}).get("person_id")
            }
            assert named == set(request["named"])
            assert not data["evidence"]
            if root == ROOT:
                assert "revision" not in data
        if stage == "mixed":
            assert await registry.set_people(phone.device.pairing_id, "off")
            client.headers = {"Authorization": "Bearer " + phone.credential}
            hidden, _, paths = await playback(client, ROOT + key)
            assert "person_id" not in str(hidden) and paths == members
        print(json.dumps({"checked": stage}), flush=True)


async def exercise(client, conn, request):
    await conn.execute("BEGIN")
    try:
        await conn.execute(
            "INSERT INTO camera_policies VALUES ($1, 1, '{}', NULL)", CAMERA
        )
        phone = await recipients(conn)
        if "stage" in request:
            await two_pass(client, conn, phone, request)
            return
        client.headers = {"Authorization": "Bearer " + phone.credential}
        reader = await pairing.visit_reader(
            await registry.authenticate(phone.credential), phone.credential
        )
        key, off = request["visit"], request["off"]
        path = ROOT + key
        visit = await visits._read(camera_feed.Snapshot, "/visits/" + key)
        assert (
            visit.visit_id == UUID(key)
            and visit.camera == CAMERA
            and visit.state == "closed"
        )
        data, query, members = await playback(client, path)
        assert members == {
            str(o.member_id) for o in visit.observations if o.kind == "object"
        }
        assert len(members) == 4
        settings = policy(off)
        slots, context = await dry_run(conn, visit, settings, off)
        calls = await analysis(reader, visit, settings, context, off)
        report = {"slots": slots, "scene_requests": calls}
        if off == "all_on":
            (owner,) = {
                o["member_id"]
                for o in data["observations"]
                if o.get("face", {}).get("person_id")
            }
            assert any(
                e["member_id"] == owner and e["kind"] == "clip"
                for e in data["evidence"]
            )
            face = next(e for e in data["evidence"] if e["kind"] == "face")
            assert face["member_id"] == owner
            evidence = path + "/evidence/" + face["evidence_id"]
            image = await client.get(evidence, params={"camera": CAMERA})
            assert image.status_code == 200 and image.content.startswith(b"\x89PNG")
            # The driver may erase as soon as it receives this acknowledgement.
            print(json.dumps(report), flush=True)
            assert json.loads(sys.stdin.readline()) == {"erased": True}
            stale = await client.get(path + "/paths", params=query)
            assert stale.status_code == 409
            assert (
                await client.get(evidence, params={"camera": CAMERA})
            ).status_code == 404
            fresh, new, remaining = await playback(client, path)
            assert new != query and remaining == members - {owner}
            assert all(e["member_id"] != owner for e in fresh["evidence"])
            assert all(
                "person_id" not in o.get("face", {}) for o in fresh["observations"]
            )
            report = {"erased": True}
    finally:
        await conn.execute("ROLLBACK")
    print(json.dumps(report), flush=True)


async def main():
    if not __debug__:
        raise RuntimeError("checks require Python assertions")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    session = aiohttp.ClientSession

    def local(**kwargs):
        return session(
            connector=aiohttp.UnixConnector(path="/run/camera-visits/camera.sock"),
            **kwargs,
        )

    app = FastAPI()
    app.include_router(pairing.router)
    app.include_router(visits.dashboard)
    conn = await asyncpg.connect(
        host="/var/run/postgresql", database="cam_test", user="postgres"
    )
    try:
        registry._connection = conn
        await registry.ensure_schema()
        with patch.object(aiohttp, "ClientSession", local):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="https://agent"
            ) as client:
                for line in sys.stdin:
                    request = json.loads(line)
                    if request == {"ready": True}:
                        print(json.dumps({"ready": True}), flush=True)
                        continue
                    await exercise(client, conn, request)
        assert not await conn.fetchval("SELECT count(*) FROM camera_alerts")
    finally:
        await conn.close()


asyncio.run(main())
