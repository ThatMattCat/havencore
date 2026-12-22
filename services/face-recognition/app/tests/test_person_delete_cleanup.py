"""Tests for on-disk face-image cleanup when a person (or an embedding) is removed.

Person deletion uses a fake database and eviction uses disposable PostgreSQL.
Vector store calls are
no-op'd, and SNAPSHOT_DIR is redirected at `tmp_path`, so the only thing
under test is the path resolution + unlink accounting.

Regression cover for issue #40: face_images.path rows are stored RELATIVE to
SNAPSHOT_DIR, so unlinking the raw value resolves against the container CWD
(/app) and silently removes nothing.
"""

import asyncio
import uuid
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import config
import pipeline
from api import people
from evidence import Evidence
from tests.test_quality_gates import approved_hit, profiles


# ---- helpers -------------------------------------------------------------


def _use_snapshot_dir(monkeypatch, tmp_path: Path) -> None:
    """Point every SNAPSHOT_DIR reader at tmp_path."""
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "SNAPSHOT_DIR", tmp_path)


def _write_face_image(tmp_path: Path, rel: str) -> Path:
    """Create a fake enrollment JPEG at `rel` under the snapshot dir."""
    abs_path = tmp_path / rel
    abs_path.parent.mkdir(parents=True, exist_ok=True)
    abs_path.write_bytes(b"\xff\xd8\xff\xd9")
    return abs_path


def _fake_delete_person(monkeypatch, rows: list[dict]):
    async def _delete_person(person_id):
        return rows

    monkeypatch.setattr(people.db, "delete_person", _delete_person)
    monkeypatch.setattr(
        people.vector_store, "delete_by_person", lambda person_id: None
    )


def _row(path: str) -> dict:
    return {"path": path, "qdrant_point_id": uuid.uuid4()}


# ---- delete_person: relative paths ---------------------------------------


def test_delete_person_unlinks_relative_paths_under_snapshot_dir(monkeypatch, tmp_path):
    """The stored path is relative to SNAPSHOT_DIR, not to the process CWD."""
    _use_snapshot_dir(monkeypatch, tmp_path)
    person_id = uuid.uuid4()

    rel_enroll = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    rel_auto = f"auto/{person_id}/{uuid.uuid4()}.jpg"
    f_enroll = _write_face_image(tmp_path, rel_enroll)
    f_auto = _write_face_image(tmp_path, rel_auto)

    _fake_delete_person(monkeypatch, [_row(rel_enroll), _row(rel_auto)])

    result = asyncio.run(people.delete_person(person_id=person_id))

    assert not f_enroll.exists(), "enrollment JPEG survived the person delete"
    assert not f_auto.exists(), "auto-improvement JPEG survived the person delete"
    assert result.images_removed == 2


def test_delete_person_images_removed_counts_only_real_unlinks(monkeypatch, tmp_path):
    """A row whose file is already gone must not inflate images_removed."""
    _use_snapshot_dir(monkeypatch, tmp_path)
    person_id = uuid.uuid4()

    rel_present = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    rel_missing = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    f_present = _write_face_image(tmp_path, rel_present)
    # rel_missing is deliberately never written to disk.

    _fake_delete_person(monkeypatch, [_row(rel_present), _row(rel_missing)])

    result = asyncio.run(people.delete_person(person_id=person_id))

    assert not f_present.exists()
    assert result.images_removed == 1, "already-missing row counted as removed"


def test_delete_person_resolves_legacy_absolute_rows(monkeypatch, tmp_path):
    """Pre-normalization rows stored an absolute path; both forms must work.

    `_resolve_face_image_path` returns absolute inputs as-is, so a legacy row
    and a normalized relative row have to be cleaned up in the same pass.
    """
    _use_snapshot_dir(monkeypatch, tmp_path)
    person_id = uuid.uuid4()

    rel_new = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    rel_legacy = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    f_new = _write_face_image(tmp_path, rel_new)
    f_legacy = _write_face_image(tmp_path, rel_legacy)

    _fake_delete_person(
        monkeypatch, [_row(rel_new), _row(str(f_legacy.resolve()))]
    )

    result = asyncio.run(people.delete_person(person_id=person_id))

    assert not f_new.exists(), "relative row survived the person delete"
    assert not f_legacy.exists(), "legacy absolute row survived the person delete"
    assert result.images_removed == 2


def test_delete_person_logs_and_skips_undeletable_path(monkeypatch, tmp_path, caplog):
    """A path that resolves but can't be unlinked is logged, not counted, not fatal."""
    _use_snapshot_dir(monkeypatch, tmp_path)
    person_id = uuid.uuid4()

    # A directory where a JPEG was expected: unlink() raises instead of
    # quietly no-op'ing, which is exactly the case that must not be counted.
    rel_dir = f"enrollments/{person_id}/{uuid.uuid4()}.jpg"
    (tmp_path / rel_dir).mkdir(parents=True)

    _fake_delete_person(monkeypatch, [_row(rel_dir)])

    with caplog.at_level("WARNING", logger="face-recognition.api.people"):
        result = asyncio.run(people.delete_person(person_id=person_id))

    assert result.images_removed == 0, "failed unlink counted as removed"
    assert (tmp_path / rel_dir).exists()
    assert any("Failed to unlink" in r.message for r in caplog.records), (
        "unlink failure was swallowed without a log line"
    )


# ---- pipeline diversity and eviction --------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("source,primary,fail,evicts", [
    ("detection_auto", False, False, True), ("detection_auto", False, True, False),
    ("detection_auto", True, False, False), ("detection_confirmed", False, False, False),
    ("upload", False, False, False),
])
async def test_evicted_auto_improvement_file_is_unlinked(
    pool, monkeypatch, tmp_path, source, primary, fail, evicts,
):
    await pipeline.db.migrate()
    _use_snapshot_dir(monkeypatch, tmp_path)
    monkeypatch.setattr(pipeline, "AUTO_IMPROVE_DIR", tmp_path / "auto")
    monkeypatch.setattr(config, "MAX_EMBEDDINGS_PER_PERSON", 2)
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(automatic_learning=True))
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "gallery")
    person_id = (await pipeline.db.create_person("Demo", "guest", None))["id"]
    old = uuid.uuid4()
    path = f"auto/{person_id}/{old}.jpg"
    file = _write_face_image(tmp_path, path)
    face = SimpleNamespace(bbox=[1, 1, 7, 7], pose=[0, 20, 0], normed_embedding=np.array([1., 0.]))
    evidence = Evidence.capture(np.zeros((8, 8, 3), np.uint8), face, "camera.demo", "standard", 0)
    previous = Evidence.capture(np.ones((8, 8, 3), np.uint8), face, "camera.demo", "standard", 0)
    monkeypatch.setattr(pipeline.vector_store, "upsert_point", lambda **kw: None)
    hit = await approved_hit(person_id)
    monkeypatch.setattr(pipeline.vector_store, "query", lambda *_: [hit])
    (tmp_path / "new.jpg").write_bytes(evidence.photo)
    await pipeline.db.insert_face_image(old, person_id, path, old, source, .9, primary,
                                        previous.subject.model_dump_json())
    event = await pool.fetchval("""
        INSERT INTO face_detections(event_id,camera,snapshot_path,person_id,subject,outcome,quality_score,matched_images)
        VALUES (gen_random_uuid(),'camera.demo','new.jpg',$1,$2,'identified',.9,ARRAY[$3::uuid]) RETURNING id
    """, person_id, evidence.subject.model_dump_json(), hit.payload["face_image_id"])
    deleted = []
    monkeypatch.setattr(pipeline.vector_store, "delete_point", deleted.append)

    def upsert(**kwargs):
        if fail:
            raise RuntimeError("synthetic interruption")

    monkeypatch.setattr(pipeline.vector_store, "upsert_point", upsert)
    assert await pipeline.contribute_embedding_for_detection(
        person_id=person_id, detection_id=event, expected_revision=0,
        face=face, evidence=evidence, limits=config.QUALITY_PROFILES["camera.demo"].ir,
        quality=.9, confidence=.9,
    ) is evicts
    assert file.exists() != evicts
    assert (str(old) in deleted) == evicts
    assert await pool.fetchval("SELECT count(*) FROM face_images") == 2
    assert bool(deleted) == (evicts or fail)
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
