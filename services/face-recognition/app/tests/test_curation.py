"""Disposable SQL, in-memory cosine index, synthetic frames and injected faces."""

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import UUID, uuid4

from fastapi import FastAPI
import httpx
import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

import config
import curation
import gallery
import matching
import pipeline
import rescan
import review
from api import admin, people
from db import db
from evidence import encode
from mqtt_bridge import bridge
from tests.compare_quality import sample
from tests.test_quality_gates import CAMERA, approved_hit, profiles
from tests.test_subjects import rebuild


pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def scene(pool, monkeypatch, tmp_path):
    await db.migrate()
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(automatic_learning=True))
    config.QUALITY_PROFILES[CAMERA] = config.QUALITY_PROFILES[CAMERA].model_copy(update={"outdoor": True})
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(admin, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(admin, "_jobs", {})
    monkeypatch.setattr(pipeline, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "AUTO_IMPROVE_DIR", tmp_path / "auto")
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "gallery")
    monkeypatch.setattr(gallery, "lock", asyncio.Lock())
    store = gallery.vector_store
    monkeypatch.setattr(store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(store, "dim", 2)
    store.ensure_collection()
    person = (await db.create_person("Example", "guest", None))["id"]
    publish = Mock()
    monkeypatch.setattr(bridge, "_publish", publish)

    def frame(yaw=0, score=.8, day=False, shade=0):
        image, face = sample()
        image[:20] = (30, 85, 120) if day else shade
        image[-6:] = shade
        face.pose[1] = yaw
        face.normed_embedding = np.array([score, (1 - score**2)**.5])
        monkeypatch.setattr(pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=[image]))
        monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [face])
        return image, face

    async def trigger(*args, **kwargs):
        frame(*args, **kwargs)
        return await pipeline.process_event(CAMERA, uuid4(), datetime.now(timezone.utc))

    app = FastAPI()
    app.include_router(people.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        yield SimpleNamespace(person=person, http=http, frame=frame, trigger=trigger, store=store,
                              path=f"/api/people/{person}")
    publish.assert_not_called()
    store.client.close()


async def summary(scene):
    result = await scene.http.get(scene.path + "/gallery/v1")
    assert result.status_code == 200 and "no-store" in result.headers["cache-control"]
    for key in ("sha256", "subject", "box", "path", "point_id", "embedding", "basis_images"):
        assert f'"{key}"' not in result.text
    return result.json()


async def change(event, action, person):
    preview = await review.preview(event)
    return await review.apply(event, review.Action(
        action=action, person_id=person, request_id=uuid4(),
        evidence_id=preview["evidence_id"], expected_revision=preview["revision"],
    ), None)


async def test_coverage_unknowns_duplicates_and_availability(scene, pool, tmp_path):
    assert (await summary(scene))["missing"] == list(curation.TARGETS)
    image, _ = scene.frame(-20, 1)
    files = {"file": ("generated.jpg", encode(image), "image/jpeg")}
    upload = await scene.http.post(scene.path + "/images", data={"hat": "true"}, files=files)
    assert upload.status_code == 201
    repeat = await scene.http.post(scene.path + "/images", data={"is_primary": "true"}, files=files)
    assert repeat.status_code == 409
    scene.frame(0, .8, day=True)
    camera = await scene.http.post(scene.path + "/enroll-from-camera",
                                   json={"camera": CAMERA, "is_primary": True})
    assert camera.status_code == 201
    result = await summary(scene)
    assert result["coverage"] == dict(front=1, left=1, right=0, day=1, ir=0, outdoor=1, hat=1)
    assert result["missing"] == ["right", "ir"]
    assert result["cameras"] == {CAMERA: 1}
    primary, manual = result["images"]
    assert primary["is_primary"] and primary["conditions"]["hat"] is None
    assert manual["conditions"]["lighting"] is None and not manual["automatic"]
    path = await pool.fetchval("SELECT path FROM face_images WHERE is_primary")
    (tmp_path / path).write_bytes(b"changed")
    report = await summary(scene)
    assert report["images"][0]["available"] is False
    assert report["coverage"]["outdoor"] == 0 and report["cameras"] == {}
    assert len(scene.store.scroll_all_payload()) == 2
    assert (await scene.http.get(f"/api/people/{uuid4()}/gallery/v1")).status_code == 404


async def test_near_duplicate_recheck_and_no_automatic_feedback(scene, pool):
    await approved_hit(scene.person)
    # The best view is redundant despite a weaker score in another view.
    image, best = scene.frame(20, .99)
    other, weaker = scene.frame(20, .75)
    detector = Mock(side_effect=[[best], [weaker]])
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=[image, other]))
        patch.setattr(pipeline.embedder, "detect_and_embed", detector)
        duplicate = await pipeline.process_event(CAMERA, uuid4(), datetime.now(timezone.utc))
    assert duplicate.person_id == scene.person and duplicate.confidence == pytest.approx(.75)
    assert not duplicate.embedding_contributed
    assert not (await summary(scene))["suggestions"]
    accepted = await scene.trigger(20, .8)
    assert accepted.embedding_contributed
    assert not (await scene.trigger(20, .81, shade=5)).embedding_contributed
    assert not (await scene.trigger(-20, .55, day=True)).embedding_contributed
    result = await summary(scene)
    assert result["coverage"]["right"] == 1 and result["coverage"]["left"] == 0
    assert result["suggestions"][0]["reason"] == "unverified_basis"
    assert len(scene.store.scroll_all_payload()) == len(result["images"]) == 2
    assert await pool.fetchval("SELECT count(*) FROM face_images WHERE source='detection_auto'") == 1


async def test_quarantine_is_bounded_ranked_unindexed_and_requires_explicit_review(
    scene, pool, tmp_path, monkeypatch,
):
    await approved_hit(scene.person)
    # A borderline named face may be reviewed but must not train the matcher.
    weak = await scene.trigger(-20, .55)
    assert weak.person_id == scene.person and not weak.embedding_contributed
    assert (await summary(scene))["suggestions"][0]["reason"] == "weak_match"
    settings = profiles(suggest_references=True)
    settings[CAMERA] = settings[CAMERA].model_copy(update={"outdoor": True})
    monkeypatch.setattr(config, "QUALITY_PROFILES", settings)
    for day in (False, True):
        for yaw in (0, 20, -20):
            await scene.trigger(yaw, .8, day, shade=yaw + 25)
    result = await summary(scene)
    suggestions = result["suggestions"]
    assert len(suggestions) == await pool.fetchval("SELECT count(*) FROM face_suggestions") == 5
    assert len({(s["conditions"]["angle"], s["conditions"]["lighting"]) for s in suggestions}) == 5
    assert suggestions[0]["conditions"]["angle"] != "front"
    assert {s["reason"] for s in suggestions} == {"review_only"}
    assert not (tmp_path / "auto").exists()
    assert len(scene.store.scroll_all_payload()) == 1
    assert result["coverage"]["outdoor"] == 0 and result["cameras"] == {}

    event = UUID(suggestions[0]["detection_id"])
    receipt = await change(event, "add_reference", scene.person)
    assert receipt["embedding_contributed"] and receipt["reference_id"]
    assert len(scene.store.scroll_all_payload()) == 2
    assert not await pool.fetchval("SELECT 1 FROM face_suggestions WHERE detection_id=$1", event)
    expired, changed, missing, erased = [s["detection_id"] for s in suggestions[1:]]
    await pool.execute("UPDATE face_suggestions SET expires_at=now() WHERE detection_id=$1", expired)
    await pool.execute("UPDATE face_detections SET review_state='rejected' WHERE id=$1", changed)
    (tmp_path / (await db.get_detection(missing))["snapshot_path"]).unlink()
    await pool.execute("DELETE FROM face_detections WHERE id=$1", erased)
    assert not (await summary(scene))["suggestions"]
    assert await pool.fetchval("SELECT count(*) FROM face_suggestions") == 2
    await db.delete_person(scene.person)
    assert not await pool.fetchval("SELECT count(*) FROM face_suggestions")


async def test_cap_protects_unique_views_and_preserves_manual_reference(scene, pool, monkeypatch):
    await approved_hit(scene.person)
    monkeypatch.setattr(config, "MAX_EMBEDDINGS_PER_PERSON", 2)
    assert (await scene.trigger(20, .8)).embedding_contributed
    next_view = await scene.trigger(-20, .965, day=True)
    assert not next_view.embedding_contributed
    result = await summary(scene)
    assert result["coverage"]["right"] == result["coverage"]["front"] == 1
    assert result["suggestions"][0]["reason"] == "gallery_full"
    assert len(scene.store.scroll_all_payload()) == 2


async def test_correction_after_source_expiry_failed_index_delete_and_silent_repair(
    scene, pool, tmp_path, monkeypatch,
):
    root = (await scene.trigger(0, 1)).detection_id
    await change(root, "label", scene.person)
    original = await change(root, "add_reference", scene.person)
    auto = await scene.trigger(-20, .8, day=True)
    assert auto.embedding_contributed
    derived = await pool.fetchrow("SELECT * FROM face_images WHERE source='detection_auto'")
    assert derived["basis_images"] == [original["reference_id"]]
    # Exercise the migration from a pre-curation contribution twice.
    await pool.execute("UPDATE face_images SET basis_images=NULL")
    await db.migrate()
    await db.migrate()
    await pool.execute("DELETE FROM face_detections WHERE id=$1", auto.detection_id)
    child = await scene.trigger(-20, .8, day=True, shade=10)
    assert child.person_id == scene.person
    assert (await db.get_detection(child.detection_id))["matched_images"] == [derived["id"]]
    other = (await db.create_person("Second", "guest", None))["id"]
    scene.frame(0, 1)
    original_delete = scene.store.delete_point
    monkeypatch.setattr(scene.store, "delete_point", Mock(side_effect=OSError("offline")))
    receipt = await change(root, "correct", other)
    assert receipt["removed"] == 2
    assert not (tmp_path / derived["path"]).exists()
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    assert await pool.fetchval("SELECT count(*) FROM face_cleanup") == 2
    assert len(scene.store.scroll_all_payload()) == 2
    # Stale points may still win in Qdrant. SQL must fence them immediately.
    scene.frame(-20, .8)
    await rescan.recheck_dependents()
    assert not (await db.get_detection(child.detection_id))["person_id"]
    assert await pool.fetchval("SELECT count(*) FROM face_rechecks") == 1
    monkeypatch.setattr(scene.store, "delete_point", original_delete)
    await gallery.cleanup()
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")
    assert not scene.store.scroll_all_payload()
    await approved_hit(other)
    await rescan.recheck_dependents()
    assert (await db.get_detection(child.detection_id))["person_id"] == other
    assert not await pool.fetchval("SELECT count(*) FROM face_rechecks")
    assert len(scene.store.scroll_all_payload()) == 1


async def test_index_reconciliation_rejects_second_point_claiming_active_image(scene):
    saved = await approved_hit(scene.person)
    rogue = str(uuid4())
    scene.store.upsert_point(rogue, [.8, .6], saved.payload)
    _, face = scene.frame(0, .8)
    stale = matching.match_views([face])
    assert stale.person == scene.person and await db.resolve_match(stale) is None
    scene.frame(0, 1)
    result = await rebuild()
    assert result["totals"]["orphan_points_removed"] == result["totals"]["re_embedded"] == 1
    assert scene.store.scroll_all_payload() == [(saved.id, saved.payload | {"source": "upload"})]


async def test_blocked_unlink_does_not_delay_vector_withdrawal(scene, pool, monkeypatch, tmp_path):
    saved = await approved_hit(scene.person)
    source = tmp_path / (await pool.fetchval("SELECT path FROM face_images"))
    with monkeypatch.context() as patch:
        patch.setattr(type(source), "unlink", Mock(side_effect=OSError("busy")))
        result = await scene.http.delete(scene.path + "/images/" + saved.payload["face_image_id"])
        assert result.status_code == 200
    assert source.exists() and not scene.store.scroll_all_payload()
    assert await pool.fetchval("SELECT point_id IS NULL FROM face_cleanup")
    await gallery.cleanup()
    assert not source.exists() and not await pool.fetchval("SELECT count(*) FROM face_cleanup")


async def test_missing_approved_photo_and_later_opt_out_cannot_train(scene, pool, tmp_path, monkeypatch):
    await approved_hit(scene.person)
    (tmp_path / (await pool.fetchval("SELECT path FROM face_images"))).unlink()
    candidate = await scene.trigger(20)
    assert candidate.person_id == scene.person and not candidate.embedding_contributed
    assert (await summary(scene))["suggestions"][0]["reason"] == "unverified_basis"
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    assert not (await summary(scene))["suggestions"]
    assert not (await scene.trigger(-20, .9, True)).embedding_contributed
    assert await pool.fetchval("SELECT count(*) FROM face_suggestions") == 1
    assert len(scene.store.scroll_all_payload()) == 1


async def test_same_jpeg_under_two_camera_ids_suggested_only_once(scene, pool, monkeypatch):
    await approved_hit(scene.person)
    settings = profiles(suggest_references=True)
    settings["camera.other"] = settings[CAMERA]
    monkeypatch.setattr(config, "QUALITY_PROFILES", settings)
    await scene.trigger(-20)
    await pipeline.process_event("camera.other", uuid4(), datetime.now(timezone.utc))
    assert await pool.fetchval("SELECT count(*) FROM face_detections") == 2
    assert await pool.fetchval("SELECT count(*) FROM face_suggestions") == 1
    assert len((await summary(scene))["suggestions"]) == 1
    assert len(scene.store.scroll_all_payload()) == 1


async def test_guided_capture_approval_and_discard(scene, pool, tmp_path, monkeypatch):
    import guided
    url = scene.path + "/gallery/v1"
    sample = dict(sample_id=str(uuid4()), camera=CAMERA)
    capture = dict(sample, action="capture", hat=True)
    image, face = scene.frame(-20, .8, True)
    assert (await scene.http.post(url, json=dict(capture, consent=True))).status_code == 422
    pipeline.ha_snapshot.capture_burst.assert_not_called()
    read = await scene.http.post(url, json=capture)
    assert read.status_code == 200 and "no-store" in read.headers["cache-control"]
    pipeline.ha_snapshot.capture_burst.assert_awaited_once_with(camera=CAMERA, n=1, interval_ms=0)
    data = read.json()
    assert data["conditions"] == dict(angle="left", hat=True, outdoor=True, lighting="day")
    assert data["crop_jpeg"] and not ({"path", "embedding", "subject"} & data.keys())
    save = dict(sample, action="save_reference", proof=data["proof"])
    assert (await scene.http.post(url, json=dict(sample, action="discard"))).status_code == 200
    assert (await scene.http.post(url, json=save)).status_code == 409
    monkeypatch.setattr(guided, "TTL", .01)
    data = (await scene.http.post(url, json=capture)).json()
    await asyncio.sleep(.03)
    assert (await scene.http.post(url, json=dict(save, proof=data["proof"]))).status_code == 409
    monkeypatch.setattr(guided, "TTL", 60)
    data = (await scene.http.post(url, json=capture)).json()
    assert (await scene.http.post(url, json=save)).status_code == 409
    assert not list(tmp_path.rglob("*.jpg")) and not scene.store.scroll_all_payload()
    assert not await pool.fetchval("SELECT count(*) FROM face_detections")
    assert not (await summary(scene))["images"]
    save["proof"] = data["proof"]
    result = await scene.http.post(url, json=save)
    assert result.status_code == 200
    assert (await scene.http.post(url, json=save)).status_code == 409
    photo, = (await summary(scene))["images"]
    assert photo["id"] == result.json()["reference_id"]
    assert photo["conditions"] == data["conditions"] and photo["camera"] == CAMERA
    assert photo["source"] == "guided" and not photo["is_primary"]
    assert len(scene.store.scroll_all_payload()) == 1
    assert (await scene.http.post(url, json=capture)).status_code == 409
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [face, face])
    assert (await scene.http.post(url, json=capture)).status_code == 422
    assert not guided._pending


async def test_cancel_during_capture_and_revoke_while_saving(scene, pool, monkeypatch, tmp_path):
    import guided
    url = scene.path + "/gallery/v1"
    sample = dict(sample_id=str(uuid4()), camera=CAMERA)
    capture = dict(sample, action="capture", hat=False)
    frame, _ = scene.frame()
    started, finish = asyncio.Event(), asyncio.Event()

    async def slow(**kwargs):
        started.set()
        await finish.wait()
        return [frame]

    with monkeypatch.context() as patch:
        patch.setattr(pipeline.ha_snapshot, "capture_burst", slow)
        request = asyncio.create_task(scene.http.post(url, json=capture))
        await asyncio.wait_for(started.wait(), 2)
        await scene.http.post(url, json=dict(sample, action="discard"))
        finish.set()
        assert (await request).status_code == 409
    assert not guided._pending
    phone = uuid4()
    headers = {"X-Haven-Review-Phone": str(phone)}
    await pool.execute("""CREATE TABLE paired_devices(pairing_id UUID, cameras TEXT[],
        people_enroll BOOL, people_access TEXT, display BOOL, revoked_at TIMESTAMPTZ)""")
    await pool.execute("INSERT INTO paired_devices VALUES ($1,$2,false,'review',false,NULL)", phone, [CAMERA])
    assert (await scene.http.post(url, json=capture, headers=headers)).status_code == 403
    await pool.execute("UPDATE paired_devices SET people_enroll=true")
    other = dict(capture, camera="camera.other")
    assert (await scene.http.post(url, json=other, headers=headers)).status_code == 403
    preview = (await scene.http.post(url, json=capture, headers=headers)).json()
    save = dict(sample, action="save_reference", proof=preview["proof"])
    assert (await scene.http.post(url, json=save)).status_code == 409
    select = pipeline.select_saved_face

    async def revoke(*args, **kwargs):
        await pool.execute("UPDATE paired_devices SET people_enroll=false")
        return await select(*args, **kwargs)

    monkeypatch.setattr(pipeline, "select_saved_face", revoke)
    assert (await scene.http.post(url, json=save, headers=headers)).status_code == 403
    assert not list(tmp_path.rglob("*.jpg")) and not scene.store.scroll_all_payload()
    assert not guided._pending
    await scene.http.delete(scene.path)


async def test_skip_only_proposal_and_accept_only_fresh_suggestion(scene, pool):
    await approved_hit(scene.person)
    url = scene.path + "/gallery/v1"
    for skip in (True, False):
        row = await scene.trigger(-20 if skip else 20, .55, shade=int(skip))
        event = row.detection_id
        proposal, = (await summary(scene))["suggestions"]
        before = await db.get_detection(event)
        preview = await review.preview(event)
        assert proposal["review_state"] == preview["review_state"]
        target = dict(detection_id=str(event))
        command = dict(action="add_reference", person_id=str(scene.person), request_id=str(uuid4()),
                       evidence_id=preview["evidence_id"], expected_revision=preview["revision"])
        accept = dict(target, action="approve", command=command)
        if skip:
            reject = dict(target, action="skip", expected_revision=preview["revision"])
            assert (await scene.http.post(url, json=reject)).status_code == 200
            assert (await scene.http.post(url, json=accept)).status_code == 409
            assert await db.get_detection(event) == before
        else:
            result = await scene.http.post(url, json=accept)
            assert result.status_code == 200 and result.json()["embedding_contributed"]
            assert (await scene.http.post(url, json=accept)).json() == result.json()
        assert not (await summary(scene))["suggestions"]


async def test_failed_recheck_consumes_sample_and_profile_erasure_clears_preview(scene, monkeypatch, tmp_path):
    import guided
    url = scene.path + "/gallery/v1"
    sample = dict(sample_id=str(uuid4()), camera=CAMERA)
    capture = dict(sample, action="capture", hat=False)
    scene.frame(0, .8)
    preview = (await scene.http.post(url, json=capture)).json()
    save = dict(sample, action="save_reference", proof=preview["proof"])
    with monkeypatch.context() as patch:
        patch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [])
        assert (await scene.http.post(url, json=save)).status_code == 409
    assert (await scene.http.post(url, json=save)).status_code == 409
    assert not guided._pending
    assert (await scene.http.post(url, json=capture)).status_code == 200
    assert (await scene.http.delete(scene.path)).status_code == 200
    assert not guided._pending
    assert not list(tmp_path.rglob("*.jpg")) and not scene.store.scroll_all_payload()
