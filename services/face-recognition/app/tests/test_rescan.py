"""Durable rescan controls with disposable SQL, synthetic JPEGs and fake matches."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import cv2
from fastapi import FastAPI
import httpx
import numpy as np
import pytest
import pytest_asyncio

from api import admin
import config
from db import db
from mqtt_bridge import bridge
import pipeline
import rescan

pytestmark = pytest.mark.asyncio
START = "/api/admin/rescan-unknowns"
PREVIEW = START + "/preview"
JOBS = "/api/admin/jobs/"


@pytest_asyncio.fixture
async def scan(pool, tmp_path, monkeypatch):
    await db.migrate()
    monkeypatch.setattr(admin, "_jobs", {})
    monkeypatch.setattr(admin, "_rescan_lock", asyncio.Lock())
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RETENTION_UNKNOWN_DAYS", 30)
    assert cv2.imwrite(str(tmp_path / "demo.jpg"), np.zeros((64, 64, 3), np.uint8))
    person = (await db.create_person("Example", "guest", None))["id"]
    hit = SimpleNamespace(id=uuid4(), score=.97, payload={"person_id": str(person)})
    await db.insert_face_image(uuid4(), person, "legacy.jpg", hit.id, "upload", .9, False, None)
    query = Mock(return_value=[hit])
    learn, publish = AsyncMock(return_value=True), Mock()
    monkeypatch.setattr(bridge, "_publish", publish)
    monkeypatch.setattr(pipeline, "contribute_embedding_for_detection", learn)
    monkeypatch.setattr(pipeline.vector_store, "query", query)
    face = SimpleNamespace(bbox=[4, 4, 44, 44], normed_embedding=np.array([1., 0.]))
    monkeypatch.setattr(pipeline, "select_best_face", lambda *_, **kw: pipeline.BestFace(face, .9, 0, 1, 1))
    app = FastAPI()
    app.include_router(admin.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as client:
        try:
            yield SimpleNamespace(client=client, learn=learn, hit=hit, query=query, person=person)
        finally:
            await admin.stop_rescan()
            publish.assert_not_called()


async def seed(pool, count):
    # Identical capture times force a stable tie break even across pages.
    return sorted([r["id"] for r in await pool.fetch("""
        INSERT INTO face_detections
            (event_id, camera, captured_at, outcome, quality_reason, quality_score, snapshot_path)
        SELECT gen_random_uuid(), 'camera.demo', now(), 'unknown', 'passed_quality_floor', .9, 'demo.jpg'
        FROM generate_series(1, $1::int) RETURNING id
    """, count)], reverse=True)


async def start(scan, route=PREVIEW):
    response = await scan.client.post(route)
    assert response.status_code == 200, response.text
    return JOBS + response.json()["job_id"]


async def finish(scan, route, expected="done"):
    async with asyncio.timeout(10):
        while True:
            job = (await scan.client.get(route)).json()
            if job["status"] != "running":
                assert job["status"] == expected, job
                return job
            await asyncio.sleep(.01)


@pytest.mark.parametrize("dry_run", [False, True])
async def test_older_match_once_after_full_page_of_misses(scan, pool, dry_run):
    ids = await seed(pool, 202)
    scan.query.side_effect = [[]] * 201 + [[scan.hit]]
    route = await start(scan, PREVIEW if dry_run else START)
    # Even a later insert with an older timestamp is outside the original set.
    await pool.execute("""
        INSERT INTO face_detections
            (event_id, camera, captured_at, outcome, quality_reason, quality_score, snapshot_path)
        VALUES (gen_random_uuid(), 'camera.late', now()-interval '1 day',
                'unknown', 'passed_quality_floor', .9, 'demo.jpg')
    """)
    job = await finish(scan, route)
    assert job["dry_run"] == dry_run
    assert job["cursor"] == job["high_water"] == job["total"] == scan.query.call_count == 202
    assert job["totals"] == dict(processed=202, examined=202, matched=1, no_match=201,
                                 skipped_missing_snapshot=0, contributed=int(not dry_run), conflicts=0, errors=0)
    assert await pool.fetchval("SELECT count(*) FROM face_detections WHERE review_eligible") == 202 + dry_run
    if dry_run:
        scan.learn.assert_not_called()
        scan.query.side_effect = None
        applied = await finish(scan, await start(scan, route + "/apply"))
        assert applied["total"] == applied["totals"]["matched"] == 1
        assert scan.query.call_count == 203
        scan.learn.assert_not_called()
        assert (await scan.client.post(route + "/apply")).status_code == 409
    else:
        scan.learn.assert_awaited_once()
        assert scan.learn.await_args.kwargs["detection_id"] == ids[-1]
    assert await pool.fetchval("SELECT id FROM face_detections WHERE person_id=$1", scan.person) == ids[-1]
    assert (await scan.client.post(route + "/resume")).status_code == 409


async def test_cancel_restart_resume_and_concurrent_review(scan, pool, monkeypatch):
    ids = await seed(pool, 4)
    paused, release = asyncio.Event(), asyncio.Event()
    original = rescan.match

    async def pause_second(row):
        result = await original(row)
        if row["position"] == 2:
            paused.set()
            await release.wait()
        return result

    monkeypatch.setattr(rescan, "match", pause_second)
    route = await start(scan, START)
    try:
        await asyncio.wait_for(paused.wait(), 4)
        for path in (START, PREVIEW, "/api/admin/rebuild-embeddings", route + "/resume"):
            response = await scan.client.post(path)
            assert response.status_code == 409
            assert JOBS + response.json()["detail"]["job_id"] == route
        assert (await scan.client.post(route + "/cancel")).json()["phase"] == "cancelling"
    finally:
        release.set()
    job = await finish(scan, route, "cancelled")
    assert job["cursor"] == job["totals"]["matched"] == 1
    assert job["high_water"] == 4
    assert (await scan.client.post(route + "/apply")).status_code == 409
    await pool.execute("UPDATE face_detections SET review_state='rejected' WHERE id=$1", ids[1])
    await pool.execute("DELETE FROM face_detections WHERE id=$1", ids[2])
    admin._jobs.clear()
    await admin.restore_rescan()
    assert (await scan.client.get(START)).json()["job"] == job
    assert await start(scan, route + "/resume") == route
    done = await finish(scan, route)
    assert done["cursor"] == done["totals"]["processed"] == 4
    assert done["totals"]["conflicts"] == done["totals"]["matched"] == 2
    assert [call.kwargs["detection_id"] for call in scan.learn.await_args_list] == [ids[0], ids[-1]]
    assert (await db.get_detection(ids[1]))["review_state"] == "rejected"


async def test_apply_revalidates_proposals_and_versions(scan, pool, tmp_path):
    ids = await seed(pool, 5)
    (tmp_path / "replace.jpg").write_bytes((tmp_path / "demo.jpg").read_bytes())
    await pool.execute("UPDATE face_detections SET snapshot_path='replace.jpg' WHERE id=$1", ids[0])
    route = await start(scan)
    assert (await finish(scan, route))["totals"]["matched"] == 5
    assert not await pool.fetchval("SELECT count(*) FROM face_detections WHERE person_id IS NOT NULL")
    assert cv2.imwrite(str(tmp_path / "replace.jpg"), np.full((64, 64, 3), 225, np.uint8))
    # Even another eligible revision must not inherit an old proposal.
    await pool.execute("UPDATE face_detections SET review_state='pending' WHERE id=$1", ids[1])
    await pool.execute("UPDATE face_detections SET review_state='rejected' WHERE id=$1", ids[2])
    other = (await db.create_person("Other", "guest", None))["id"]
    scan.query.side_effect = [[scan.hit], [SimpleNamespace(id=uuid4(), score=.98, payload={"person_id": str(other)})], [scan.hit]]
    applied = await finish(scan, await start(scan, route + "/apply"))
    assert applied["totals"]["conflicts"] == 4
    assert applied["totals"]["matched"] == 1
    assert await pool.fetchval("SELECT id FROM face_detections WHERE review_state='confirmed'") == ids[-1]
    scan.learn.assert_not_called()


async def test_row_errors_are_bounded_and_preview_can_restart(scan, pool):
    ids = await seed(pool, 25)
    await pool.execute("UPDATE face_detections SET snapshot_path='missing.jpg' WHERE id=$1", ids[0])
    scan.query.side_effect = [RuntimeError("private")] * 22 + [[SimpleNamespace(score=.9, payload={})], [scan.hit]]
    job = await rescan.prepare(dry_run=True)
    await admin.restore_rescan()
    route = JOBS + job["job_id"]
    assert (await scan.client.get(route)).json()["phase"] == "interrupted"
    done = await finish(scan, await start(scan, route + "/resume"))
    assert done["dry_run"] and done["totals"]["errors"] == 23
    assert done["totals"]["matched"] == done["totals"]["skipped_missing_snapshot"] == 1
    assert done["error_counts"] == {"qdrant_query_failed": 22, "invalid_person_id_in_payload": 1}
    assert len(done["errors"]) == rescan.MAX_ERROR_SAMPLES
    assert "private" not in str(done)
    scan.learn.assert_not_called()
    assert await pool.fetchval("SELECT count(*) FROM face_detections WHERE review_eligible") == 25


async def test_failure_between_claim_and_checkpoint_rolls_back(scan, pool, monkeypatch):
    key, = await seed(pool, 1)
    original = rescan.save

    async def fail_checkpoint(conn, job):
        if job["cursor"]:
            raise RuntimeError("synthetic interruption")
        await original(conn, job)

    monkeypatch.setattr(rescan, "save", fail_checkpoint)
    route = await start(scan, START)
    assert (await finish(scan, route, "error"))["cursor"] == 0
    assert (await db.get_detection(key))["review_eligible"]
    scan.learn.assert_not_called()
    monkeypatch.setattr(rescan, "save", original)
    done = await finish(scan, await start(scan, route + "/resume"))
    assert done["totals"]["matched"] == 1
    scan.learn.assert_awaited_once()


async def test_empty_run_supersedes_previous_preview(scan, pool):
    await seed(pool, 1)
    old = await start(scan)
    await finish(scan, old)
    await pool.execute("DELETE FROM face_detections")
    empty = await start(scan)
    job = await finish(scan, empty)
    assert job["cursor"] == job["high_water"] == job["total"] == 0
    for route in (old + "/apply", empty + "/apply", empty + "/cancel"):
        assert (await scan.client.post(route)).status_code == 409
    assert (await scan.client.post(JOBS + str(uuid4()) + "/resume")).status_code == 404


async def test_deleted_profile_invalidates_proposal_even_with_stale_vector(scan, pool):
    key, = await seed(pool, 1)
    route = await start(scan)
    assert (await finish(scan, route))["totals"]["matched"] == 1
    await db.delete_person(scan.person)
    done = await finish(scan, await start(scan, route + "/apply"))
    assert done["totals"]["conflicts"] == 1
    assert (await db.get_detection(key))["review_eligible"]
    scan.learn.assert_not_called()
    assert not await pool.fetchval("SELECT count(*) FROM face_rescan_items")


@pytest.mark.parametrize("suffix, body", [("?dry_run=true", None), ("", {"dry_run": True})])
async def test_preview_flags_never_train_or_claim(scan, pool, suffix, body):
    key, = await seed(pool, 1)
    assert (await scan.client.post(START, json={"dryrun": True})).status_code == 422
    ticket = (await scan.client.post(START + suffix, json=body)).json()
    done = await finish(scan, JOBS + ticket["job_id"])
    assert done["dry_run"] and done["totals"]["matched"] == 1
    scan.learn.assert_not_called()
    assert (await db.get_detection(key))["review_eligible"]


async def test_simultaneous_starts_share_one_worker(scan, pool, monkeypatch):
    await seed(pool, 1)
    barrier = asyncio.Event()
    original = rescan.match

    async def hold(row):
        await barrier.wait()
        return await original(row)

    monkeypatch.setattr(rescan, "match", hold)
    try:
        responses = await asyncio.gather(*(scan.client.post(PREVIEW) for _ in range(6)))
        ticket, = [r.json() for r in responses if r.status_code == 200]
        assert [r.json()["detail"]["job_id"] for r in responses if r.status_code == 409] == [
            ticket["job_id"]
        ] * 5
    finally:
        barrier.set()
    await finish(scan, JOBS + ticket["job_id"])
    assert scan.query.call_count == 1
