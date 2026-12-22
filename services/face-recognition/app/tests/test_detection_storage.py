"""Run with services/face-recognition/test.sh against disposable PostgreSQL."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import UUID, uuid4

import cv2
import numpy as np
import pytest
from fastapi import HTTPException
from qdrant_client import QdrantClient

import config
import gallery
import matching
import mqtt_bridge
import pipeline
from api import detections
from db import db
from face_qdrant import vector_store
from models import DetectionOut

pytestmark = pytest.mark.asyncio
INIT_SQL = (Path(__file__).parent / "../../../postgres/init.sql").resolve()


async def _schema(pool):
    columns = await pool.fetch("""
        SELECT column_name, data_type, column_default, is_nullable,
               is_generated, generation_expression
        FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = 'face_detections'
        ORDER BY ordinal_position
    """)
    constraints = await pool.fetch("""
        SELECT pg_get_constraintdef(oid) FROM pg_constraint
        WHERE conrelid = 'face_detections'::regclass ORDER BY 1
    """)
    return columns, constraints


async def _legacy_schema(pool, has_estimates):
    await pool.execute(INIT_SQL.read_text())
    fresh = await _schema(pool)
    # Exercise both versions of the legacy detection table.
    await pool.execute("""
        DROP TRIGGER face_revision ON face_detections;
        DROP TRIGGER invalidate_face_suggestion ON face_detections;
        DROP TABLE face_suggestions;
        ALTER TABLE face_detections DROP COLUMN revision, DROP COLUMN matched_images, DROP COLUMN review_track,
            DROP COLUMN review_eligible,
            DROP COLUMN outcome, DROP COLUMN quality_reason,
            DROP COLUMN source_event_id, DROP COLUMN subject;
        ALTER TABLE face_images DROP COLUMN subject, DROP COLUMN detection_id,
            DROP COLUMN conditions, DROP COLUMN basis_images
    """)
    if not has_estimates:
        await pool.execute("ALTER TABLE face_detections DROP COLUMN age, DROP COLUMN sex")
    return fresh


@pytest.mark.parametrize("has_estimates", [True, False])
async def test_upgrade_preserves_history_and_cleanup_scopes(pool, has_estimates, tmp_path, monkeypatch):
    fresh = await _legacy_schema(pool, has_estimates)
    known = (await db.create_person("Example", "guest", None))["id"]
    removed = (await db.create_person("Removed", "guest", None))["id"]
    legacy_image = await pool.fetchrow("""
        INSERT INTO face_images (person_id, path, qdrant_point_id, source)
        VALUES ($1, 'reference.jpg', gen_random_uuid(), 'agent_enroll') RETURNING *
    """, known)
    # camera, quality, similarity, person, state, contribution, expected outcome
    cases = [
        ("none", 0, None, None, "auto", False, "no_face"),
        ("empty", .7, None, None, "auto", False, "unknown"),
        ("pending", .7, None, None, "pending", False, "unknown"),
        ("unscored", None, None, None, "auto", False, "uncertain"),
        ("contradiction", 0, .3, None, "auto", False, "uncertain"),
        ("contributed", .9, None, None, "auto", True, "uncertain"),
        ("scored", .7, .2, None, "auto", False, "uncertain"),
        ("deleted", .7, .9, removed, "auto", False, "uncertain"),
        ("deleted_confirmed", .7, None, removed, "confirmed", False, "uncertain"),
        ("rejected", .7, None, None, "rejected", False, "unknown"),
        ("dismissed", 0, None, None, "rejected", False, "no_face"),
        ("confirmed", .7, None, known, "confirmed", True, "identified"),
        ("labeled", .7, .8, known, "auto", False, "identified"),
        ("conflicting_label", 0, None, known, "auto", False, "uncertain"),
        ("missing_path", .7, None, None, "auto", False, "unknown"),
    ]
    await pool.executemany("""
        INSERT INTO face_detections
          (camera, quality_score, confidence, person_id, review_state,
           embedding_contributed, event_id, snapshot_path, captured_at)
        VALUES ($1, $2, $3, $4, $5, $6, gen_random_uuid(),
                CASE WHEN $1 = 'missing_path' THEN ' ' ELSE $1 || '.jpg' END,
                now() - interval '40 days')
    """, [row[:-1] for row in cases])
    await db.delete_person(removed)

    if has_estimates:
        await pool.execute("UPDATE face_detections SET age=35, sex='F' WHERE camera='labeled'")
    history = """SELECT id, event_id, camera, captured_at, person_id, confidence,
                        quality_score, snapshot_path, review_state, embedding_contributed"""
    if has_estimates:
        history += ", age, sex"
    history += " FROM face_detections ORDER BY camera"
    before = await pool.fetch(history)
    await db.migrate()
    assert await _schema(pool) == fresh
    assert await pool.fetch(history) == before
    rows = await pool.fetch("SELECT * FROM face_detections ORDER BY camera")
    assert {r["camera"]: r["outcome"] for r in rows} == {c[0]: c[-1] for c in cases}
    assert all(r["source_event_id"] is None for r in rows)
    assert {r["camera"] for r in rows if r["review_eligible"]} == {"empty", "pending"}
    assert {r["camera"] for r in rows if r["quality_reason"] == "legacy_no_usable_face"} == {
        "none", "dismissed",
    }
    await db.migrate()
    assert await pool.fetch("SELECT * FROM face_detections ORDER BY camera") == rows
    image = await pool.fetchrow("SELECT * FROM face_images")
    assert dict(image) == dict(legacy_image, subject=None, detection_id=None, conditions=None, basis_images=None)
    assert not await pool.fetchval("SELECT count(*) FROM face_suggestions")

    # Replay upgraded records with a photo for each nonblank path. Only the
    # two legacy empty-gallery cases can be reviewed, and only before expiry.
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    for row in rows:
        if row["snapshot_path"].strip():
            assert cv2.imwrite(str(tmp_path / row["snapshot_path"]), np.zeros((8, 8, 3), dtype=np.uint8))
    monkeypatch.setattr(config, "RETENTION_UNKNOWN_DAYS", 30)
    assert not await db.list_detections(None, None, None, 20, unknowns_only=True)
    monkeypatch.setattr(config, "RETENTION_UNKNOWN_DAYS", 50)
    queue = await db.list_detections(None, None, None, 20, unknowns_only=True)
    assert {r["camera"] for r in queue} == {"empty", "pending"}
    sightings = await db.list_detections(None, None, known, 20, visitors_only=True)
    assert {r["camera"] for r in sightings} == {"confirmed", "labeled"}

    # Eligibility must never narrow or expand either deletion bucket.
    unlinked = {r["id"] for r in before if r["person_id"] is None}
    linked = {r["id"] for r in before} - unlinked
    assert {r["id"] for r in await db.list_aged_detections(30, 0)} == unlinked
    assert {r["id"] for r in await db.list_aged_detections(0, 7)} == linked
    assert {r["id"] for r in await db.list_unknown_detection_paths(only_rejected=False)} == unlinked
    assert {r["id"] for r in await db.list_unknown_detection_paths(only_rejected=True)} == {
        r["id"] for r in before if r["review_state"] == "rejected"
    }


async def test_restart_with_pre_deletion_index_and_gallery(pool, tmp_path, monkeypatch):
    """The SQL deletion committed just before the file and vector workers stopped."""
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    image, point = uuid4(), uuid4()
    path = tmp_path / "reference.jpg"
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    await db.insert_face_image(image, person, path.name, point, "agent_enroll", .9, True, None)
    detection = await pool.fetchval("""
        INSERT INTO face_detections (event_id, camera, person_id, snapshot_path, outcome, confidence)
        VALUES (gen_random_uuid(), 'entry', $1, 'seen.jpg', 'identified', .9) RETURNING id
    """, person)
    face = SimpleNamespace(normed_embedding=np.full(vector_store.dim, 1 / np.sqrt(vector_store.dim)))
    index = str(tmp_path / "index")
    with closing(QdrantClient(path=index)) as client:
        monkeypatch.setattr(vector_store, "client", client)
        vector_store.ensure_collection()
        vector_store.upsert_point(str(point), face.normed_embedding.tolist(), {
            "person_id": str(person), "face_image_id": str(image),
        })
        assert await db.resolve_match(matching.match_views([face])) == (image,)
    await db.delete_person(person)
    await db.migrate()

    # Reopen stale on-disk data with the current database. Cleanup runs in a thread.
    with closing(QdrantClient(path=index, force_disable_check_same_thread=True)) as client:
        monkeypatch.setattr(vector_store, "client", client)
        stale = matching.match_views([face])
        assert stale.person == person and path.exists()
        assert await db.resolve_match(stale) is None
        row = await db.get_detection(detection)
        assert row["person_id"] is None and not row["review_eligible"]
        assert await gallery.cleanup() == 1
        assert await gallery.cleanup() == 0
        assert not path.exists() and not vector_store.scroll_all_payload()
        assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
        assert not await db.get_person_name(person)


async def test_fresh_schema_and_review_transitions(pool):
    await pool.execute(INIT_SQL.read_text())
    fresh = await _schema(pool)
    person = (await db.create_person("Sample", "guest", None))["id"]
    # An old writer during rollback cannot accidentally create a review.
    old = await pool.fetchrow("""
        INSERT INTO face_detections (camera, event_id, quality_score, snapshot_path)
        VALUES ('old', gen_random_uuid(), .8, 'old.jpg') RETURNING *
    """)
    assert old["outcome"] == "uncertain" and not old["review_eligible"]
    await db.migrate()
    assert await _schema(pool) == fresh

    async def add(outcome, person_id=None):
        return await db.insert_face_detection(
            event_id=uuid4(), camera="sample", captured_at=old["captured_at"],
            person_id=person_id, confidence=.8 if person_id else .2,
            quality_score=.7, snapshot_path="sample.jpg", source_event_id="opaque",
            outcome=outcome, quality_reason="passed_quality_floor",
        )

    match = await add("identified", person)
    reject = await add("unknown")
    confirm = await add("unknown")
    assert not match["review_eligible"]
    assert reject["review_eligible"] and confirm["review_eligible"]
    await db.reject_detection(reject["id"], snapshot_path="sample.jpg")
    await db.confirm_detection(confirm["id"], person, embedding_contributed=False, snapshot_path="sample.jpg")
    await db.delete_person(person)
    await db.migrate()
    assert not await pool.fetchval("SELECT count(*) FROM face_detections WHERE review_eligible")
    rows = await pool.fetch("SELECT * FROM face_detections")
    assert {r["id"]: r["outcome"] for r in rows} == {
        old["id"]: "uncertain", match["id"]: "identified",
        reject["id"]: "unknown", confirm["id"]: "unknown",
    }
    assert all(r["person_id"] is None for r in rows)
    assert {r["source_event_id"] for r in rows} == {None, "opaque"}


@pytest.mark.parametrize("raw, expected", [
    (b'{"event_id":"ABCDEF00-1111-2222-3333-444444444444"}', "ABCDEF00-1111-2222-3333-444444444444"),
    (b'{"event_id":1893456000.1234567890}', "1893456000.1234567890"),
    (b'{"event_id":"demo/camera:0001"}', "demo/camera:0001"),
    (b'{"event_id":{}}', None),
    (br'{"event_id":"bad\u0000id"}', None),
    (br'{"event_id":"bad\ud800id"}', None),
    (b'{}', None),
])
async def test_mqtt_source_id_is_separate_from_event_uuid(monkeypatch, raw, expected):
    process = AsyncMock()
    bridge = mqtt_bridge.FaceMqttBridge()
    monkeypatch.setattr(pipeline, "process_event", process)
    monkeypatch.setattr(bridge, "_publish_result", AsyncMock())
    await bridge._dispatch("haven/face/trigger/camera.demo", raw)
    kwargs = process.await_args.kwargs
    assert kwargs["source_event_id"] == expected
    assert isinstance(kwargs["event_id"], UUID)
    if expected and expected.startswith("ABCDEF00"):
        assert kwargs["event_id"] == UUID(expected)


@pytest.mark.parametrize("quality, hit, outcome, reason, eligible", [
    (None, None, "no_face", "not_detected", False),
    (.1, None, "no_face", "below_quality_floor", False),
    (.8, None, "unknown", "passed_quality_floor", True),
    (.8, "below", "unknown", "passed_quality_floor", True),
    (.8, "stale", "uncertain", "passed_quality_floor", False),
    (.8, "matched", "identified", "passed_quality_floor", False),
])
async def test_trigger_storage_and_wire_contract(
    pool, tmp_path, monkeypatch, quality, hit, outcome, reason, eligible,
):
    await db.migrate()
    monkeypatch.setattr(pipeline, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(config, "QUALITY_FLOOR", .4)
    monkeypatch.setattr(config, "MATCH_THRESHOLD", .5)
    monkeypatch.setattr(config, "IMPROVEMENT_THRESHOLD", .9)
    image = np.zeros((48, 48, 3), dtype=np.uint8)
    monkeypatch.setattr(pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=[image]))
    face = SimpleNamespace(bbox=[4, 4, 44, 44], normed_embedding=np.array([1., 0.]))
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda f: [] if quality is None else [face])
    monkeypatch.setattr(pipeline, "score_face", lambda f, candidate: quality)
    person_id = (await db.create_person("Synthetic", "guest", None))["id"]
    top = SimpleNamespace(
        id=uuid4(), score=.3 if hit == "below" else .7,
        payload={"person_id": str(uuid4() if hit == "stale" else person_id)},
    )
    reference = uuid4()
    if hit == "matched":
        await db.insert_face_image(reference, person_id, "legacy.jpg", top.id, "upload", .9, False, None)
    monkeypatch.setattr(pipeline.vector_store, "query", lambda v, limit: [top] if hit else [])
    bridge = mqtt_bridge.FaceMqttBridge()
    sent = []
    monkeypatch.setattr(bridge, "_publish", lambda topic, body: sent.append((topic, body)))
    await bridge._dispatch(
        "haven/face/trigger/camera.demo",
        b'{"event_id":"1893456000.123400","captured_at":"2030-01-01T00:00:00Z"}',
    )
    row, = await pool.fetch("SELECT * FROM face_detections")
    assert (row["outcome"], row["quality_reason"], row["review_eligible"]) == (
        outcome, reason, eligible,
    )
    assert row["source_event_id"] == "1893456000.123400"
    assert row["quality_score"] == pytest.approx(0 if outcome == "no_face" else quality)
    assert row["person_id"] == (person_id if hit == "matched" else None)
    assert row["matched_images"] == ([reference] if hit == "matched" else None)
    assert row["snapshot_path"] == f"2030/01/01/{row['event_id']}.jpg"
    assert (tmp_path / row["snapshot_path"]).is_file()

    (topic, payload), = [(t, p) for t, p in sent if t != mqtt_bridge.TOPIC_STATUS]
    wire_outcome = "unknown" if hit == "stale" else outcome
    assert topic == f"haven/face/{wire_outcome}"
    assert UUID(payload["event_id"]) == row["event_id"]
    assert UUID(payload["detection_id"]) == row["id"]
    keys = {"event_id", "detection_id", "camera", "snapshot_path", "captured_at"}
    keys.add("frames_processed" if outcome == "no_face" else "quality_score")
    if hit == "matched":
        keys.update({"person_id", "person_name", "confidence"})
    assert payload.keys() == keys
    # History exposes the decision but not the original trigger ID.
    event, = await detections.list_detections(None, None, None, None, False, 20)
    assert isinstance(event, DetectionOut) and event.id == row["id"]
    assert {"source_event_id", "subject", "detection_version"}.isdisjoint(event.model_dump())
    assert (event.outcome, event.quality_reason, event.review_eligible) == (outcome, reason, eligible)
    assert event.snapshot_available

    # A stored path cannot guarantee that a snapshot still exists.
    (tmp_path / row["snapshot_path"]).unlink()
    with pytest.raises(HTTPException) as missing:
        await detections.stream_detection_snapshot(row["id"])
    assert missing.value.status_code == 410
    assert await db.get_detection(row["id"]) is not None


async def test_no_frames_is_not_a_detection(pool, tmp_path, monkeypatch):
    await db.migrate()
    monkeypatch.setattr(pipeline, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=[]))
    result = await detections.trigger("camera.demo")
    assert result.outcome == "no_frames" and result.detection_id is None
    assert not list(tmp_path.iterdir())
    assert not await pool.fetchval("SELECT count(*) FROM face_detections")
    bridge = mqtt_bridge.FaceMqttBridge()
    monkeypatch.setattr(bridge, "_publish", lambda *args: pytest.fail("unexpected result"))
    await bridge._publish_result(result)


async def test_visit_erasure_required_before_profile_delete(pool, tmp_path, monkeypatch):
    from aiohttp import web
    import visit_erasure

    await pool.execute(INIT_SQL.read_text())
    person = (await db.create_person("Example", "guest", None))["id"]
    token = tmp_path / "erase"
    monkeypatch.setattr(visit_erasure, "_TOKEN", str(token))
    with pytest.raises(HTTPException) as unavailable:
        await db.delete_person(person)
    assert unavailable.value.status_code == 503
    token.write_text("z" * 48)
    replies = [str(uuid4()), str(person)]

    async def erase(request):
        assert await request.json() == {"person_id": str(person)}
        assert request.headers["Authorization"] == "Bearer " + "z" * 48
        return web.json_response({"erased": replies.pop(0)})

    app = web.Application()
    app.router.add_post("/erase", erase)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        monkeypatch.setattr(visit_erasure, "_URL", f"http://127.0.0.1:{runner.addresses[0][1]}/erase")
        with pytest.raises(HTTPException) as mismatch:
            await db.delete_person(person)
        assert mismatch.value.status_code == 503
        assert await db.get_person_name(person) == "Example"
        assert await db.delete_person(person) == []
        assert not await db.get_person_name(person)
        assert not replies
    finally:
        await runner.cleanup()
