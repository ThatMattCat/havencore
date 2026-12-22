"""Real PostgreSQL revisions and transactions, synthetic scene and embeddings."""

import base64
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import cv2
import numpy as np
import pytest

from db import db
from evidence import Evidence
import review_groups
import pipeline
from tests.test_detection_review import add, client, BASE  # noqa: F401
from tests.test_review_v2 import scene  # noqa: F401

pytestmark = pytest.mark.asyncio
CLEAN = BASE + "/cleanup/v1"


async def tracked(scene, tmp_path, key, quality=.85, age=0, camera="camera.demo", path="valid.jpg"):
    frame = cv2.imread(str(tmp_path / "valid.jpg"))
    photo = (tmp_path / "valid.jpg").read_bytes()
    evidence = Evidence.capture(frame, scene.detector.return_value[0], camera, "standard", 0, photo=photo)
    row = await db.insert_face_detection(
        uuid4(), camera, datetime.now(timezone.utc) - timedelta(seconds=age), None, None,
        quality, path, outcome="unknown", quality_reason="passed_quality_floor",
        subject=evidence.subject.model_dump_json(), source_event_id="private", identity_key=key,
    )
    return str(row["id"])


async def test_best_available_per_segment_before_limit(client, scene, pool, tmp_path):
    track = uuid4()
    key = (track, 1)
    await tracked(scene, tmp_path, key, .90, age=20)
    best = await tracked(scene, tmp_path, key, .91, age=30)
    other = await tracked(scene, tmp_path, (track, 2))
    camera = await tracked(scene, tmp_path, key, camera="camera.side")
    await tracked(scene, tmp_path, key, .99, path="missing.jpg")
    await tracked(scene, tmp_path, key, .7)
    await add(pool, "no_face")
    await add(pool, state="rejected")
    await add(pool, "uncertain")
    response = await client.get(BASE + "/groups/v1?limit=1")
    assert response.status_code == 200, response.text
    row, = response.json()
    assert row["id"] == best and row["appearances"] == 3
    assert cv2.imdecode(np.frombuffer(base64.b64decode(row["thumb_jpeg"]), np.uint8), 1).shape[:2] == (26,20)
    assert not {"subject","snapshot_path","review_track","source_event_id"}.intersection(row)
    rows = (await client.get(BASE + "/groups/v1")).json()
    assert {r["id"] for r in rows} == {best, scene.event, other, camera}
    assert not scene.detector.called


async def suggestions(client, scene, pool):
    others = [await add(pool, age=age) for age in (10,20)]
    anchor = (await client.get(BASE + "/groups/v1")).json()[0]
    path = f"{BASE}/{scene.event}/related/v1"
    result = await client.get(path, params=dict(group_revision=anchor["group_revision"]), headers=scene.headers)
    assert result.status_code == 200, result.text
    data = result.json()
    assert [i["id"] for i in data["items"]] == [scene.event, *others]
    items = [dict(id=i["id"], command=dict(action="label", request_id=str(uuid4()),
             person_id=scene.person, expected_revision=i["revision"], evidence_id=i["evidence_id"]))
             for i in data["items"][::2]]
    return path, dict(token=data["token"], items=items), others[0]


async def test_atomic_exclusions_undo_and_no_training(client, scene, pool):
    path, batch, excluded = await suggestions(client, scene, pool)
    assert (await client.post(path, json=batch)).status_code == 409  # phone ticket
    for patch in (dict(action="add_reference"), dict(name="New", person_id=None)):
        bad = [dict(id=i["id"], command=i["command"] | patch) for i in batch["items"]]
        assert (await client.post(path, headers=scene.headers, json=dict(batch,items=bad))).status_code == 422
    for _ in range(2):
        result = await client.post(path, json=batch, headers=scene.headers)
        assert result.status_code == 200, result.text
        assert all(r["person_id"] == scene.person for r in result.json())
    assert (await db.get_detection(excluded))["review_eligible"]
    assert await pool.fetchval("SELECT count(*) FROM face_reviews") == 2
    undo = [dict(id=r["id"], command=dict(action="undo",request_id=str(uuid4()),
            expected_revision=r["revision"],undo_request_id=r["request_id"])) for r in result.json()]
    for _ in range(2):
        reply = await client.post(path, json=dict(batch,items=undo), headers=scene.headers)
        assert reply.status_code == 200, reply.text
        assert all(r["review_state"] == "auto" for r in reply.json())
    scene.upsert.assert_not_called()
    assert await pool.fetchval("SELECT count(*) FROM face_detections WHERE review_eligible") == 3


@pytest.mark.parametrize("case", ["excluded","member","revoke","expire","photo","target","duplicate","foreign"])
async def test_stale_suggestion_changes_nothing(client, scene, pool, tmp_path, case, monkeypatch):
    path, batch, excluded = await suggestions(client, scene, pool)
    if case == "revoke":
        original = pipeline.select_saved_face
        async def revoke(*args):
            await pool.execute("UPDATE paired_devices SET people_access='read'")
            return await original(*args)
        monkeypatch.setattr(pipeline, "select_saved_face", revoke)
    elif case == "expire":
        review_groups._tickets[next(reversed(review_groups._tickets))].expires = 0
    elif case == "photo":
        cv2.imwrite(str(tmp_path / "valid.jpg"), np.ones((48,48,3), np.uint8))
    elif case == "target":
        await pool.execute("DELETE FROM people")
    elif case == "duplicate":
        batch["items"].append(batch["items"][0])
    elif case == "foreign":
        batch["items"][1]["id"] = await add(pool)
    else:
        key = excluded if case == "excluded" else batch["items"][1]["id"]
        await pool.execute("UPDATE face_detections SET quality_score=.7 WHERE id=$1", key)
    result = await client.post(path, json=batch, headers=scene.headers)
    assert result.status_code == {"revoke":403, "duplicate":422}.get(case,409), result.text
    assert not await pool.fetchval("SELECT count(*) FROM face_reviews")
    assert not await pool.fetchval("SELECT count(*) FROM face_detections WHERE person_id IS NOT NULL")


async def test_changed_group_and_nonmatching_face(client, scene, pool, tmp_path, monkeypatch):
    key = (uuid4(), 0)
    best = await tracked(scene, tmp_path, key)
    first = (await client.get(BASE + "/groups/v1")).json()[0]
    path = f"{BASE}/{best}/related/v1"
    await tracked(scene, tmp_path, key, quality=.7)
    assert (await client.get(path, params={"group_revision":first["group_revision"]})).status_code == 409
    current = (await client.get(BASE + "/groups/v1")).json()[0]
    monkeypatch.setattr(review_groups.matching, "consistent", lambda *_: False)
    result = await client.get(path, params={"group_revision":current["group_revision"]})
    assert [i["id"] for i in result.json()["items"]] == [best]


async def test_scoped_cleanup_preview_stale_apply_and_shared_photo(client, scene, pool, tmp_path):
    await add(pool, state="rejected")
    await add(pool, "no_face")
    await add(pool, person=scene.person, state="confirmed")
    other = await add(pool)
    await pool.execute("UPDATE face_detections SET camera='camera.side' WHERE id=$1", other)
    scope = dict(scope="all_unknowns", camera="camera.demo")
    phone = (await client.post(CLEAN, json=scope, headers=scene.headers)).json()
    assert phone == dict(scope, events=3, ignored=1, no_face=1, snapshots=1)
    command = dict(scope, token=(await client.post(CLEAN, json=scope)).json()["token"])
    for change in (dict(camera=None), dict(scope="rejected")):
        assert (await client.post(CLEAN+"/apply",json=command | change)).status_code == 409
    assert (await client.post(CLEAN+"/apply",json=command, headers=scene.headers)).status_code == 403
    await add(pool)
    assert (await client.post(CLEAN+"/apply",json=command)).status_code == 409
    assert await pool.fetchval("SELECT count(*) FROM face_detections") == 6
    command["token"] = (await client.post(CLEAN, json=scope)).json()["token"]
    assert (await client.post(CLEAN+"/apply",json=command)).json() == dict(scope, rows_deleted=4, files_unlinked=0)
    assert (tmp_path/"valid.jpg").exists()
    assert await pool.fetchval("SELECT count(*) FROM face_detections") == 2
    assert (await client.post(CLEAN+"/apply",json=command)).status_code == 409


async def test_named_track_does_not_hide_visitor_and_bursts_require_same_region(client, scene, pool, tmp_path):
    key = (uuid4(), 1)
    await tracked(scene, tmp_path, key)
    resolved = await tracked(scene, tmp_path, key)
    await pool.execute("UPDATE face_detections SET person_id=$1, outcome='identified' WHERE id=$2",
                       scene.person, resolved)
    visitor = await tracked(scene, tmp_path, (uuid4(), 1))
    await tracked(scene, tmp_path, None)
    duplicate = await tracked(scene, tmp_path, None, quality=.9)
    rows = (await client.get(BASE + "/groups/v1")).json()
    assert {r["id"]: r["appearances"] for r in rows} == {visitor: 1, duplicate: 2, scene.event: 1}


async def test_concurrent_review_rolls_back_the_whole_selection(client, scene, pool):
    import asyncio
    path, batch, _ = await suggestions(client, scene, pool)
    other = dict(batch, items=[dict(id=i["id"],command=dict(i["command"],request_id=str(uuid4()),
                       action="dismiss",person_id=None)) for i in batch["items"]])
    replies = await asyncio.gather(*(client.post(path, json=b, headers=scene.headers) for b in (batch, other)))
    assert sorted(r.status_code for r in replies) == [200,409]
    states = await pool.fetch("SELECT DISTINCT review_state FROM face_reviews")
    assert len(states) == 1
    assert await pool.fetchval("SELECT count(*) FROM face_reviews") == 2
