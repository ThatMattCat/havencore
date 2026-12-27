"""Schema parity for new databases and startup beside leftover detection tables."""

from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import cv2
from fastapi import FastAPI
import httpx
import numpy as np
import pytest
from qdrant_client import QdrantClient

import config
import gallery
import matching
from api import people
from db import db
from evidence import Evidence
from face_qdrant import vector_store
from tests.compare_quality import sample


pytestmark = pytest.mark.asyncio
INIT_SQL = (Path(__file__).parent / "../../../postgres/init.sql").resolve()
LEGACY_SQL = Path(__file__).parent / "legacy_schema.sql"
TABLES = ["people", "face_images", "face_cleanup", "cameras"]
# Left in place on a deployed database. Nothing in the service uses them.
LEGACY_TABLES = ["face_detections", "face_suggestions", "face_reviews", "face_rechecks",
                 "face_rescan", "face_rescan_items"]


async def _schema(pool):
    tables = [row["table_name"] for row in await pool.fetch("""
        SELECT table_name FROM information_schema.tables
        WHERE table_schema = current_schema() AND (table_name LIKE 'face%'
            OR table_name IN ('people', 'cameras')) ORDER BY 1
    """)]
    columns = await pool.fetch("""
        SELECT table_name, column_name, data_type, column_default, is_nullable
        FROM information_schema.columns
        WHERE table_schema = current_schema() AND table_name = ANY($1::text[])
        ORDER BY table_name, column_name
    """, TABLES)
    constraints = await pool.fetch("""
        SELECT conrelid::regclass::text, pg_get_constraintdef(oid) FROM pg_constraint
        WHERE conrelid = ANY($1::regclass[]) ORDER BY 1, 2
    """, TABLES)
    indexes = await pool.fetch("""
        SELECT indexdef FROM pg_indexes
        WHERE schemaname = current_schema() AND tablename = ANY($1::text[]) ORDER BY 1
    """, TABLES)
    triggers = await pool.fetch("""
        SELECT pg_get_triggerdef(oid) FROM pg_trigger
        WHERE NOT tgisinternal AND tgrelid = ANY($1::regclass[]) ORDER BY 1
    """, TABLES)
    return tables, columns, constraints, indexes, triggers


async def test_new_database_and_startup_migration_agree(pool):
    await db.migrate()
    migrated = await _schema(pool)
    assert migrated[0] == sorted(TABLES)
    await pool.execute("""
        DROP TABLE people, face_images, face_cleanup, cameras CASCADE;
        DROP FUNCTION queue_face_cleanup;
    """)
    await pool.execute(INIT_SQL.read_text())
    assert await _schema(pool) == migrated
    await db.migrate()
    assert await _schema(pool) == migrated


async def _rows(pool, table):
    return [dict(row) for row in await pool.fetch(f"SELECT * FROM {table} ORDER BY 1")]


async def test_startup_and_gallery_changes_beside_leftover_detection_tables(pool, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "enrollments")
    for name in ("upsert_point", "delete_point", "delete_by_person"):
        monkeypatch.setattr(vector_store, name, Mock())
    await pool.execute(LEGACY_SQL.read_text())
    person = (await db.create_person("Example", "resident", None))["id"]
    other = (await db.create_person("Other", "guest", None))["id"]

    async def detection(owner, outcome, state, path):
        (tmp_path / path).write_bytes(b"\xff\xd8\xff\xd9")
        return await pool.fetchval("""
            INSERT INTO face_detections (event_id, camera, person_id, snapshot_path, outcome,
                quality_reason, quality_score, review_state)
            VALUES (gen_random_uuid(), 'camera.demo', $1, $2, $3, 'passed_quality_floor', .8, $4)
            RETURNING id
        """, owner, path, outcome, state)

    confirmed = await detection(person, "unknown", "confirmed", "confirmed.jpg")
    matched = await detection(person, "identified", "auto", "matched.jpg")
    unknown = await detection(None, "unknown", "auto", "unknown.jpg")

    async def image(owner, source, primary=False, event=None, basis=None):
        key = uuid4()
        path = f"enrollments/{owner}/{key}.jpg"
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_bytes(b"\xff\xd8\xff\xd9")
        await pool.execute("""
            INSERT INTO face_images (id, person_id, path, qdrant_point_id, is_primary, source,
                quality_score, detection_id, basis_images)
            VALUES ($1, $2, $3, gen_random_uuid(), $4, $5, .8, $6, $7)
        """, key, owner, path, primary, source, event, basis)
        return key

    primary = await image(person, "upload", primary=True)
    reviewed = await image(person, "detection_confirmed", event=confirmed)
    learned = await image(person, "detection_auto", event=matched, basis=[reviewed])
    await pool.execute("""
        UPDATE face_detections SET embedding_contributed=true, matched_images=ARRAY[$2::uuid] WHERE id=$1
    """, matched, reviewed)
    await pool.execute("""
        INSERT INTO face_reviews (request_id, detection_id, revision, action, request_hash,
            previous_state, review_state, person_id, reference_id, removed)
        VALUES (gen_random_uuid(), $1, 1, 'label', '\\x00', 'auto', 'confirmed', $2, $3, 0)
    """, confirmed, person, reviewed)
    await pool.execute("""
        INSERT INTO face_suggestions (detection_id, person_id, revision, conditions,
            quality_score, similarity, reason)
        VALUES ($1, $2, 0, '{}', .8, .7, 'review_only')
    """, unknown, other)
    await pool.execute("INSERT INTO face_rechecks (detection_id, revision) VALUES ($1, 0)", unknown)
    await pool.execute("INSERT INTO face_rescan (job) VALUES ('{}')")
    await pool.execute("""
        INSERT INTO face_rescan_items (position, detection_id, detection_version) VALUES (1, $1, '1')
    """, unknown)
    leftover = {table: await _rows(pool, table) for table in LEGACY_TABLES}

    await db.migrate()
    await db.migrate()
    app = FastAPI()
    app.include_router(people.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        path = f"/api/people/{person}"
        listed = (await http.get(path)).json()
        assert {item["id"] for item in listed["images"]} == {str(primary), str(reviewed), str(learned)}
        coverage = (await http.get(path + "/gallery/v1")).json()
        assert [item["available"] for item in coverage["images"]] == [True] * 3

        # A photo that came from a detection is deleted on its own, like any other.
        assert (await http.delete(f"{path}/images/{reviewed}")).status_code == 200
        frame, face = sample()
        added = await people._persist_enrollment(
            person_id=person, evidence=Evidence.capture(frame, face, None, "standard", 0),
            embedding=face.normed_embedding, quality_score=.9, is_primary=False, source="upload",
        )
        assert (await http.post(f"{path}/images/{learned}/set-primary")).status_code == 200
        left = await pool.fetch("SELECT id, detection_id, basis_images FROM face_images WHERE person_id=$1", person)
        assert {row["id"] for row in left} == {primary, learned, added["row"]["id"]}
        assert {row["id"]: row["detection_id"] for row in left}[added["row"]["id"]] is None
        assert {table: await _rows(pool, table) for table in LEGACY_TABLES} == leftover

        # The leftover foreign keys still act when a profile goes: its detections
        # stay and lose the link, and its review records go with it.
        gone = await http.delete(path)
        assert gone.status_code == 200 and gone.json()["images_removed"] == 3
    async with gallery.lock:
        await gallery.cleanup()
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
    after = await _rows(pool, "face_detections")
    assert [row["id"] for row in after] == [row["id"] for row in leftover["face_detections"]]
    assert all(row["person_id"] is None for row in after)
    assert {row["snapshot_path"] for row in after} == {"confirmed.jpg", "matched.jpg", "unknown.jpg"}
    assert all((tmp_path / row["snapshot_path"]).is_file() for row in after)
    assert not await pool.fetchval("SELECT count(*) FROM face_reviews")
    for table in ("face_suggestions", "face_rechecks", "face_rescan", "face_rescan_items"):
        assert await _rows(pool, table) == leftover[table]


async def test_restart_with_pre_deletion_index_and_gallery(pool, tmp_path, monkeypatch):
    """The SQL deletion committed just before the file and vector workers stopped."""
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    image, point = uuid4(), uuid4()
    path = tmp_path / "reference.jpg"
    assert cv2.imwrite(str(path), np.zeros((8, 8, 3), dtype=np.uint8))
    await db.insert_face_image(image, person, path.name, point, "agent_enroll", .9, True, None)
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
        assert await gallery.cleanup() == 1
        assert await gallery.cleanup() == 0
        assert not path.exists() and not vector_store.scroll_all_payload()
        assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
        assert not await db.get_person_name(person)
