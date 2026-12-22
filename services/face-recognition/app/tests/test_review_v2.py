"""Exercise real lock, revision, receipt and repair boundaries with synthetic JPEGs."""

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

import cv2
import numpy as np
import pytest
import pytest_asyncio

import gallery
import pipeline
import rescan
import review
from db import db
from mqtt_bridge import bridge
from tests.test_detection_review import add, client, BASE  # noqa: F401

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def scene(client, pool, monkeypatch):
    event = await add(pool)
    person = (await db.create_person("Example", "guest", None))["id"]
    phone = uuid4()
    await pool.execute("""
        CREATE TABLE paired_devices(pairing_id UUID, display BOOL DEFAULT false,
            people_access TEXT DEFAULT 'review', revoked_at TIMESTAMPTZ)
    """)
    await pool.execute("INSERT INTO paired_devices VALUES ($1)", phone)
    face = SimpleNamespace(bbox=[10, 12, 30, 38], normed_embedding=np.array([1., 0.]))
    detector = Mock(return_value=[face])
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", detector)
    monkeypatch.setattr(pipeline, "score_face", lambda *_: .9)
    upsert, delete, publish = Mock(), Mock(), Mock()
    monkeypatch.setattr(gallery.vector_store, "upsert_point", upsert)
    monkeypatch.setattr(gallery.vector_store, "delete_point", delete)
    monkeypatch.setattr(bridge, "_publish", publish)
    yield SimpleNamespace(event=event, person=str(person), upsert=upsert, delete=delete,
                          headers={"X-Haven-Review-Phone": str(phone)}, detector=detector,
                          path=f"{BASE}/{event}/review/v2")
    publish.assert_not_called()


async def command(client, scene, action, **kwargs):
    result = await client.get(scene.path)
    assert result.status_code == 200, result.text
    assert "no-store" in result.headers["cache-control"]
    data = result.json()
    assert action in data["actions"]
    body = dict(action=action, request_id=str(uuid4()), expected_revision=data["revision"], **kwargs)
    if action == "undo":
        return dict(body, undo_request_id=data["undo"]["request_id"])
    image = cv2.imdecode(np.frombuffer(base64.b64decode(data["crop_jpeg"]), np.uint8), 1)
    assert image.shape[:2] == (26, 20)
    assert not set(data).intersection({"snapshot_path", "subject", "sha256", "phone_id"})
    return dict(body, evidence_id=data["evidence_id"])


async def apply(client, scene, action, **kwargs):
    body = await command(client, scene, action, **kwargs)
    result = await client.post(scene.path, json=body)
    assert result.status_code == 200, result.text
    receipt = result.json()
    assert receipt["request_id"] == body["request_id"] and receipt["id"] == scene.event
    assert receipt["revision"] == body["expected_revision"] + 1
    assert receipt["action"] == action
    assert receipt["embedding_contributed"] == (action == "add_reference")
    return receipt


async def test_explicit_label_reference_replay_correct_and_undo(client, scene, pool, tmp_path):
    first = await apply(client, scene, "label", name="Robin")
    assert first["person_name"] == "Robin" and first["review_state"] == "confirmed"
    scene.upsert.assert_not_called()
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    learn = await command(client, scene, "add_reference", person_id=first["person_id"])
    bad = dict(learn, person_id=scene.person)
    assert (await client.post(scene.path, json=bad)).status_code == 409
    results = await asyncio.gather(*(client.post(scene.path, json=learn) for _ in range(2)))
    assert [r.status_code for r in results] == [200, 200]
    receipt = results[0].json()
    assert results[1].json() == receipt and receipt["reference_id"]
    scene.upsert.assert_called_once()
    assert (await client.post(scene.path, json=bad)).status_code == 409
    assert (await client.post(scene.path, json=learn, headers=scene.headers)).status_code == 409
    image, = await db.list_all_face_images()
    assert str(image["id"]) == receipt["reference_id"]
    path = tmp_path / image["path"]
    assert path.is_file()
    corrected = await apply(client, scene, "correct", person_id=scene.person)
    assert corrected["removed"] == 1 and corrected["person_name"] == "Example"
    assert not path.exists() and not await pool.fetchval("SELECT count(*) FROM face_images")
    scene.delete.assert_called_once_with(str(image["qdrant_point_id"]))
    assert (await client.post(scene.path, json=learn)).status_code == 409
    undone = await apply(client, scene, "undo")
    assert undone["person_name"] == "Robin" and undone["undo_request_id"] == corrected["request_id"]
    assert "undo" not in (await client.get(scene.path)).json()["actions"]
    assert await pool.fetchval("SELECT count(*) FROM face_reviews") == 4
    await db.delete_person(first["person_id"])
    assert not await pool.fetchval("SELECT count(*) FROM face_reviews")
    assert (await client.get(scene.path)).status_code == 409
    scene.upsert.assert_called_once()


@pytest.mark.parametrize("action", ["dismiss", "label"])
async def test_undo_restores_open_state_and_invalidates_old_versions(client, scene, pool, action):
    old = await command(client, scene, "label", name="Stale")
    await apply(client, scene, action, **({"person_id": scene.person} if action == "label" else {}))
    undo = await command(client, scene, "undo")
    assert (await client.post(scene.path, json=dict(undo, undo_request_id=str(uuid4())))).status_code == 409
    assert (await client.post(scene.path, json=undo)).json()["review_state"] == "auto"
    assert (await db.get_detection(scene.event))["review_eligible"]
    assert (await client.post(scene.path, json=old)).status_code == 409
    assert not await pool.fetchval("SELECT 1 FROM people WHERE name='Stale'")
    scene.upsert.assert_not_called()


async def test_unlock_after_lost_reply_missing_photo_and_failed_cleanup(client, scene, pool, tmp_path):
    await apply(client, scene, "label", person_id=scene.person)
    learn = await command(client, scene, "add_reference", person_id=scene.person)
    receipt = (await client.post(scene.path, json=learn)).json()
    (tmp_path / "valid.jpg").unlink()
    assert (await client.post(scene.path, json=learn)).json() == receipt
    scene.delete.side_effect = RuntimeError("offline")
    undo = await apply(client, scene, "undo")
    assert undo["removed"] == 1 and undo["person_id"] == scene.person
    assert not await db.references_current(scene.person, [receipt["reference_id"]])
    assert await pool.fetchval("SELECT count(*) FROM face_cleanup") == 1
    scene.delete.side_effect = None
    await gallery.cleanup()
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
    assert not list((tmp_path / "gallery").rglob("*.jpg"))
    scene.upsert.assert_called_once()


@pytest.mark.parametrize("failure", ["vector", "sql", "changed", "disk"])
async def test_rollback_after_partial_reference_write(client, scene, pool, tmp_path, monkeypatch, failure):
    await apply(client, scene, "label", person_id=scene.person)
    body = await command(client, scene, "add_reference", person_id=scene.person)
    if failure == "vector":
        scene.upsert.side_effect = RuntimeError("lost reply")
    elif failure == "changed":
        scene.upsert.side_effect = lambda **kw: (tmp_path / "valid.jpg").unlink()
    elif failure == "disk":
        (tmp_path / "gallery").write_text("blocked")
    else:
        original = review._change

        async def crash(*args):
            await original(*args)
            raise RuntimeError("before commit")

        monkeypatch.setattr(review, "_change", crash)
    if failure == "sql":
        with pytest.raises(RuntimeError, match="before commit"):
            await client.post(scene.path, json=body)
    else:
        assert (await client.post(scene.path, json=body)).status_code == (410 if failure == "changed" else 503)
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    assert await pool.fetchval("SELECT count(*) FROM face_reviews") == 1
    assert (await db.get_detection(scene.event))["revision"] == 1
    assert not list((tmp_path / "gallery").rglob("*.jpg"))
    scene.delete.assert_called_once()


async def test_replaced_legacy_photo_or_wrong_crop_cannot_create_profile(client, scene, pool, tmp_path):
    body = await command(client, scene, "label", name="Never")
    for invalid in (dict(extra=True), dict(expected_revision=True), dict(person_id=scene.person),
                    dict(action="confirm"), dict(action="add_reference"), dict(evidence_id=None)):
        assert (await client.post(scene.path, json=body | invalid)).status_code == 422
    scene.detector.return_value[0].bbox[0] += 1
    assert (await client.post(scene.path, json=body)).status_code == 409
    scene.detector.return_value[0].bbox[0] -= 1
    assert cv2.imwrite(str(tmp_path / "valid.jpg"), np.full((48, 48, 3), 100, np.uint8))
    assert (await client.post(scene.path, json=body)).status_code == 409
    assert await pool.fetchval("SELECT count(*) FROM people") == 1


async def test_phone_revocation_during_inference_and_later_dashboard_write(client, scene, pool, monkeypatch):
    body = await command(client, scene, "label", name="Demo")
    original = pipeline.select_saved_face

    async def revoke(*args):
        await pool.execute("UPDATE paired_devices SET people_access='read'")
        return await original(*args)

    monkeypatch.setattr(pipeline, "select_saved_face", revoke)
    assert (await client.post(scene.path, json=body, headers=scene.headers)).status_code == 403
    assert await pool.fetchval("SELECT count(*) FROM people") == 1
    assert (await client.post(scene.path, json=body)).status_code == 200
    assert (await client.get(scene.path, headers=scene.headers)).status_code == 403


async def test_phone_dashboard_rescan_and_bulk_delete_share_revision(client, scene, pool, monkeypatch):
    candidates = await db.list_unknown_detection_paths(only_rejected=False)
    job = await rescan.prepare()
    row, = await rescan.page(job)
    monkeypatch.setattr(pipeline.vector_store, "query", Mock(return_value=[
        SimpleNamespace(id=uuid4(), payload={"person_id": scene.person}, score=.97)]))
    match = await rescan.match(row)
    label = await command(client, scene, "label", name="First")
    other = dict(label, name="Second", request_id=str(uuid4()))
    replies = await asyncio.gather(client.post(scene.path, json=label, headers=scene.headers),
                                    client.post(scene.path, json=other))
    assert sorted(r.status_code for r in replies) == [200, 409]
    await rescan.checkpoint(job, row, match)
    assert job["totals"]["conflicts"] == 1
    assert await gallery.remove_detections(candidates) == (0, 0)
    assert await pool.fetchval("SELECT count(*) FROM people") == 2
    scene.upsert.assert_not_called()
    assert (await client.post(f"{BASE}/{scene.event}/reject")).status_code == 409


async def test_repair_dependents_silently_and_preserve_reviewed_labels(client, scene, pool, monkeypatch):
    wrong = (await db.create_person("Wrong", "guest", None))["id"]
    await pool.execute("UPDATE face_detections SET person_id=$1,outcome='identified'", wrong)
    root = await apply(client, scene, "add_reference", person_id=str(wrong))
    child = await add(pool, "identified", person=wrong)
    await pool.execute("UPDATE face_detections SET matched_images=ARRAY[$1::uuid] WHERE id=$2",
                       root["reference_id"], child)
    keep = await add(pool, "identified", person=wrong, state="confirmed")
    result = await apply(client, scene, "correct", person_id=scene.person)
    assert result["removed"] == 1
    assert not (await db.get_detection(child))["person_id"]
    assert (await db.get_detection(keep))["person_id"] == wrong
    point = uuid4()
    await db.insert_face_image(uuid4(), scene.person, "legacy.jpg", point, "upload", .9, False, None)
    query = Mock(return_value=[SimpleNamespace(id=point, score=.96, payload={"person_id": scene.person})])
    monkeypatch.setattr(pipeline.vector_store, "query", query)
    await rescan.recheck_dependents()
    assert str((await db.get_detection(child))["person_id"]) == scene.person
    assert not await pool.fetchval("SELECT 1 FROM face_rechecks")
    scene.upsert.assert_called_once()
    query.assert_called_once()


async def test_primary_and_unattributed_gallery_rows_block_retraction(client, scene, pool):
    await apply(client, scene, "label", person_id=scene.person)
    saved = await apply(client, scene, "add_reference", person_id=scene.person)
    await db.set_primary_face_image(scene.person, saved["reference_id"])
    body = await command(client, scene, "correct", name="Never")
    for _ in range(2):
        assert (await client.post(scene.path, json=body)).status_code == 409
        await pool.execute("UPDATE face_images SET is_primary=false,detection_id=NULL")
    assert await pool.fetchval("SELECT count(*) FROM people") == 1
    assert await pool.fetchval("SELECT count(*) FROM face_images") == 1
    scene.delete.assert_not_called()


async def test_withdrawn_image_cannot_be_restored_by_rebuild(client, scene, pool, monkeypatch):
    from api import admin
    await apply(client, scene, "label", person_id=scene.person)
    await apply(client, scene, "add_reference", person_id=scene.person)
    monkeypatch.setattr(admin, "_jobs", {})
    monkeypatch.setattr(gallery.vector_store, "scroll_all_payload", lambda: [])
    original = pipeline.select_saved_face
    ready, release = asyncio.Event(), asyncio.Event()

    async def pause(*args, **kwargs):
        result = await original(*args, **kwargs)
        if kwargs.get("for_learning"):
            ready.set()
            await release.wait()
        return result

    monkeypatch.setattr(pipeline, "select_saved_face", pause)
    job = admin._jobs[(await admin.start_rebuild_embeddings())["job_id"]]
    async with asyncio.timeout(5):
        await ready.wait()
        # A failed external delete keeps the original file readable by
        # the interrupted rebuild. SQL must still fence the upsert.
        monkeypatch.setattr(gallery, "cleanup", AsyncMock())
        await apply(client, scene, "undo")
        release.set()
        while job["status"] == "running":
            await asyncio.sleep(.01)
    assert job["status"] == "done" and job["totals"]["re_embedded"] == 0
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    scene.upsert.assert_called_once()


async def test_shared_snapshot_and_cleanup_retry(client, scene, pool, tmp_path, monkeypatch):
    from pathlib import Path
    async def cleanup(scope):
        path = f"{BASE}/cleanup/v1"
        preview = (await client.post(path, json={"scope": scope})).json()
        reply = await client.post(path + "/apply", json={"scope": scope, "token": preview["token"]})
        return SimpleNamespace(**reply.json())

    await add(pool, state="rejected")
    snapshot = tmp_path / "valid.jpg"
    result = await cleanup("rejected")
    assert (result.rows_deleted, result.files_unlinked) == (1, 0)
    assert snapshot.is_file()
    original = Path.unlink

    def fail(path, **kwargs):
        raise OSError("blocked")

    monkeypatch.setattr(Path, "unlink", fail)
    result = await cleanup("all_unknowns")
    assert (result.rows_deleted, result.files_unlinked) == (1, 0)
    assert snapshot.is_file()
    monkeypatch.setattr(Path, "unlink", original)
    await gallery.cleanup()
    assert not snapshot.exists()
    assert not await pool.fetchval("SELECT 1 FROM face_cleanup")


async def test_rescan_learns_only_from_unchanged_claim_and_uses_current_reference(client, scene, pool, monkeypatch):
    await apply(client, scene, "label", person_id=scene.person)
    root = await apply(client, scene, "add_reference", person_id=scene.person)
    child = await add(pool)
    point = await pool.fetchval("SELECT qdrant_point_id FROM face_images WHERE id=$1", root["reference_id"])
    hit = SimpleNamespace(id=point, score=.95, payload={"person_id": scene.person, "face_image_id": root["reference_id"]})
    monkeypatch.setattr(pipeline.vector_store, "query", Mock(return_value=[hit]))
    original = pipeline.contribute_embedding_for_detection

    async def change_before_contribution(**kwargs):
        await apply(client, scene, "undo")
        return await original(**kwargs)

    monkeypatch.setattr(pipeline, "contribute_embedding_for_detection", change_before_contribution)
    job = await rescan.prepare()
    await rescan.run(job)
    assert job["totals"]["matched"] == 1 and not job["totals"]["contributed"]
    assert not (await db.get_detection(child))["person_id"]
    assert await pool.fetchval("SELECT count(*) FROM face_rechecks") == 1
    await rescan.recheck_dependents()
    assert not (await db.get_detection(child))["person_id"]
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    scene.upsert.assert_called_once()


async def test_legacy_claim_and_explicit_label_have_different_learning_effects(client, scene, pool):
    body = await command(client, scene, "label", name="Late")
    legacy = f"{BASE}/{scene.event}/confirm"
    assert (await client.post(legacy, json=body)).status_code == 422
    receipt = (await client.post(legacy, headers=scene.headers, json=dict(person_id=scene.person))).json()
    assert receipt["embedding_contributed"]
    assert (await client.post(scene.path, json=body)).status_code == 409
    assert (await apply(client, scene, "correct", name="Correct"))["removed"] == 1
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    scene.upsert.assert_called_once()


async def test_gallery_removal_invalidates_receipt_and_allows_fresh_correction(client, scene, pool):
    await apply(client, scene, "label", person_id=scene.person)
    learn = await command(client, scene, "add_reference", person_id=scene.person)
    receipt = (await client.post(scene.path, json=learn)).json()
    from api import people
    await people.delete_face_image(UUID(scene.person), UUID(receipt["reference_id"]))
    assert (await client.post(scene.path, json=learn)).status_code == 409
    corrected = await apply(client, scene, "correct", name="Robin")
    assert corrected["person_name"] == "Robin" and corrected["removed"] == 0
