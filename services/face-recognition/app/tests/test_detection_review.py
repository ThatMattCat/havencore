"""Review, visitor and history contracts, using local JPEGs and disposable SQL."""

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

import config
import pipeline
from api import admin, detections, people
from db import db


pytestmark = pytest.mark.asyncio
BASE = "/api/detections"


@pytest_asyncio.fixture
async def client(pool, monkeypatch, tmp_path):
    await db.migrate()
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "RETENTION_UNKNOWN_DAYS", 30)
    monkeypatch.setattr(config, "RETENTION_KNOWN_DAYS", 7)
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "gallery")
    monkeypatch.setattr(admin, "SNAPSHOT_DIR", tmp_path)
    assert cv2.imwrite(str(tmp_path / "valid.jpg"), np.zeros((48, 48, 3), dtype=np.uint8))
    (tmp_path / "broken.jpg").write_bytes(b"broken")
    app = FastAPI()
    app.include_router(detections.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        yield http


async def add(pool, outcome="unknown", *, path="valid.jpg", person=None, state="auto", age=0):
    return str(await pool.fetchval("""
        INSERT INTO face_detections
            (event_id, camera, captured_at, person_id, outcome, quality_reason,
             quality_score, review_state, snapshot_path, source_event_id)
        VALUES (gen_random_uuid(), 'camera.demo', now() - make_interval(secs => $1),
                $2, $3, CASE WHEN $3='no_face' THEN 'not_detected' ELSE 'passed_quality_floor' END,
                CASE WHEN $3='no_face' THEN 0 ELSE .8 END, $4, $5, 'private')
        RETURNING id
    """, age, person, outcome, state, path))


async def test_mixed_history_queue_and_visitor_limits(client, pool, monkeypatch):
    person = (await db.create_person("Ari", "guest", None))["id"]
    clear = await add(pool, age=25, state="pending")
    confirmed = await add(pool, age=30, state="confirmed", person=person)
    known = await add(pool, "identified", age=35, person=person)
    invalid = [
        await add(pool, "no_face"), await add(pool, "uncertain"),
        await add(pool, "identified"), await add(pool, state="confirmed"),
        await add(pool, "identified", state="rejected", person=person),
        await add(pool, "uncertain", person=person), await add(pool, state="rejected"),
    ]
    # Fill several pages with unavailable files in front of one open review.
    missing = [await add(pool, path="missing.jpg") for _ in range(5)]
    broken = await add(pool, path="broken.jpg")
    expired = await add(pool, age=31 * 86400)
    old_match = await add(pool, "identified", person=person, age=8 * 86400)
    history = {row["id"]: row for row in (await client.get(BASE)).json()}
    assert len(history) == 18
    assert all("source_event_id" not in row for row in history.values())
    assert [key for key, row in history.items() if row["review_eligible"]] == [clear]
    assert history[clear]["confidence"] is None
    assert {key for key, row in history.items() if not row["snapshot_available"]} == {
        *missing, broken, expired, old_match,
    }
    queue = await client.get(BASE, params={"unknowns_only": True, "limit": 1, "camera": "camera.demo"})
    assert queue.json() == [history[clear]]
    assert (await client.get(BASE + "?unknowns_only=true&review_state=auto")).json() == []
    visitors = BASE + "?visitors_only=true&since_seconds_ago=60"
    assert (await client.get(visitors + "&limit=1")).json() == [history[clear]]
    assert [r["id"] for r in (await client.get(visitors)).json()] == [clear, confirmed, known]
    last = await client.get(visitors + f"&person_id={person}&limit=1")
    assert last.json() == [history[confirmed]]
    status = await client.post(BASE + "/availability", json=list(history))
    assert status.json() == {k: r["review_eligible"] for k, r in history.items() if r["snapshot_available"]}
    assert (await client.post(BASE + "/availability", json=[clear] * 201)).status_code == 422
    for key in invalid + [known, confirmed, *missing, broken, expired, old_match]:
        for action, body in (("confirm", {"name": "Must not exist"}), ("reject", None)):
            response = await client.post(f"{BASE}/{key}/{action}", json=body)
            assert response.status_code == (409 if history[key]["snapshot_available"] else 410)
    for key in [expired, old_match, broken, *missing]:
        assert (await client.get(f"{BASE}/{key}/snapshot")).status_code == 410
    assert await pool.fetchval("SELECT count(*) FROM people") == 1
    assert (await client.get(BASE)).json() == list(history.values())
    monkeypatch.setattr(config, "RETENTION_UNKNOWN_DAYS", 0)
    assert (await client.get(f"{BASE}/{expired}/snapshot")).status_code == 200
    assert (await client.get(f"{BASE}/{old_match}/snapshot")).status_code == 410
    assert (await client.post(f"{BASE}/{expired}/reject")).json()["review_state"] == "rejected"


@pytest.mark.parametrize("contribute", [False, True])
async def test_confirm_preserves_capture_and_receipt_and_cannot_repeat(client, pool, monkeypatch, contribute):
    key = await add(pool)
    face = SimpleNamespace(bbox=[4, 4, 44, 44], normed_embedding=np.array([1., 0.])) if contribute else None
    monkeypatch.setattr(pipeline, "select_best_face", lambda *_, **kw: pipeline.BestFace(face, .8, 0, 1, 1))
    upsert = Mock()
    monkeypatch.setattr(people.vector_store, "upsert_point", upsert)
    request = f"{BASE}/{key}/confirm"
    receipt = (await client.post(request, json={"name": "Robin"})).json()
    assert receipt["person_name"] == "Robin" and receipt["detection_id"] == key
    assert receipt["embedding_contributed"] is contribute
    assert (await client.post(request, json={"name": "Again"})).status_code == 409
    assert (await client.post(f"{BASE}/{key}/reject")).status_code == 409
    assert upsert.call_count == int(contribute)
    assert await pool.fetchval("SELECT count(*) FROM face_images") == int(contribute)
    assert await pool.fetchval("SELECT count(*) FROM people") == 1
    event, = (await client.get(BASE + "?visitors_only=true")).json()
    assert event["person_id"] == receipt["person_id"] and event["review_state"] == "confirmed"
    assert event["outcome"] == "unknown" and not event["review_eligible"]
    await db.delete_person(receipt["person_id"])
    assert not (await client.get(BASE + "?visitors_only=true")).json()
    assert not (await client.get(BASE + "?unknowns_only=true")).json()


@pytest.mark.parametrize("change", ["reject", "expire", "unlink"])
async def test_change_during_confirm_cannot_create_profile_or_reference(
    client, pool, tmp_path, monkeypatch, change,
):
    key = await add(pool)

    async def during_inference(camera):
        if change == "unlink":
            (tmp_path / "valid.jpg").unlink()
        elif change == "expire":
            await pool.execute("UPDATE face_detections SET captured_at=now()-interval '31 days'")
        else:
            assert (await client.post(f"{BASE}/{key}/reject")).status_code == 200
        return "standard"

    persist = AsyncMock()
    monkeypatch.setattr(detections, "_persist_enrollment", persist)
    monkeypatch.setattr(pipeline, "resolve_fov_type", during_inference)
    monkeypatch.setattr(pipeline, "select_best_face", lambda *_, **kw: pipeline.BestFace(SimpleNamespace(bbox=[4, 4, 44, 44]), .8, 0, 1, 1))
    response = await client.post(f"{BASE}/{key}/confirm", json={"name": "Stale"})
    assert response.status_code == (410 if change == "unlink" else 409)
    assert not await pool.fetchval("SELECT count(*) FROM people")
    persist.assert_not_called()


async def test_rescan_skips_closed_evidence_and_loses_to_concurrent_review(client, pool, monkeypatch):
    person = (await db.create_person("Ari", "guest", None))["id"]
    key = await add(pool)
    await add(pool, "no_face")
    await add(pool, "uncertain")
    await add(pool, path="missing.jpg")
    await add(pool, age=31 * 86400)

    async def reject_before_match(camera):
        assert camera == "camera.demo"
        assert (await client.post(f"{BASE}/{key}/reject")).status_code == 200
        return "standard"

    face = SimpleNamespace(bbox=[4, 4, 44, 44], normed_embedding=np.array([1., 0.]))
    hit = SimpleNamespace(id=uuid4(), score=.95, payload={"person_id": str(person)})
    contribute = AsyncMock()
    monkeypatch.setattr(pipeline, "select_best_face", lambda *_, **kw: pipeline.BestFace(face, .8, 0, 1, 1))
    monkeypatch.setattr(admin.vector_store, "query", lambda *_: [hit])
    monkeypatch.setattr(pipeline, "resolve_fov_type", reject_before_match)
    monkeypatch.setattr(pipeline, "contribute_embedding_for_detection", contribute)
    # Run the real job with a bounded wait and a fresh registry.
    monkeypatch.setattr(admin, "_jobs", {})
    task = (await admin.start_rescan_unknowns())["job_id"]
    async with asyncio.timeout(5):
        while admin._jobs[task]["status"] == "running":
            await asyncio.sleep(.01)
    job = admin._jobs[task]
    assert job["status"] == "done" and not job["errors"]
    assert job["totals"]["examined"] == 1 and job["totals"]["matched"] == 0
    assert job["totals"]["conflicts"] == job["totals"]["skipped_missing_snapshot"] == 1
    assert (await db.get_detection(key))["review_state"] == "rejected"
    contribute.assert_not_called()
