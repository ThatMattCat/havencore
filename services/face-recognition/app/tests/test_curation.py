"""Disposable SQL, in-memory cosine index, synthetic frames and injected faces."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from fastapi import FastAPI
import httpx
import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

import config
import curation
import gallery
import ha_snapshot
import matching
import pipeline
from api import admin, people
from db import db
from evidence import encode
from tests.compare_quality import sample
from tests.test_quality_gates import CAMERA, approved_hit, profiles
from tests.test_subjects import rebuild


pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def scene(pool, monkeypatch, tmp_path):
    await db.migrate()
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    config.QUALITY_PROFILES[CAMERA] = config.QUALITY_PROFILES[CAMERA].model_copy(update={"outdoor": True})
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(admin, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(admin, "_jobs", {})
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "gallery")
    monkeypatch.setattr(gallery, "lock", asyncio.Lock())
    store = gallery.vector_store
    monkeypatch.setattr(store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(store, "dim", 2)
    store.ensure_collection()
    person = (await db.create_person("Example", "guest", None))["id"]

    def frame(yaw=0, score=.8, day=False, shade=0):
        image, face = sample()
        image[:20] = (30, 85, 120) if day else shade
        image[-6:] = shade
        face.pose[1] = yaw
        face.normed_embedding = np.array([score, (1 - score**2)**.5])
        monkeypatch.setattr(ha_snapshot, "capture_burst", AsyncMock(return_value=[image]))
        monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [face])
        return image, face

    app = FastAPI()
    app.include_router(people.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        yield SimpleNamespace(person=person, http=http, frame=frame, store=store,
                              path=f"/api/people/{person}")
    store.client.close()


async def summary(scene):
    result = await scene.http.get(scene.path + "/gallery/v1")
    assert result.status_code == 200 and "no-store" in result.headers["cache-control"]
    for key in ("sha256", "subject", "box", "path", "point_id", "embedding"):
        assert f'"{key}"' not in result.text
    data = result.json()
    assert set(data) == {"person_id", "images", "coverage", "cameras", "missing"}
    assert all(set(image) == {"id", "source", "is_primary", "available", "camera", "conditions"}
               for image in data["images"])
    return data


async def test_coverage_duplicates_and_availability(scene, pool, tmp_path):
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
    assert manual["conditions"]["lighting"] is None and manual["source"] == "upload"
    path = await pool.fetchval("SELECT path FROM face_images WHERE is_primary")
    (tmp_path / path).write_bytes(b"changed")
    report = await summary(scene)
    assert report["images"][0]["available"] is False
    assert report["coverage"]["outdoor"] == 0 and report["cameras"] == {}
    assert len(scene.store.scroll_all_payload()) == 2
    assert (await scene.http.get(f"/api/people/{uuid4()}/gallery/v1")).status_code == 404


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


async def test_deleted_image_cannot_be_restored_by_rebuild(scene, pool, monkeypatch):
    saved = await approved_hit(scene.person)
    scene.frame(0, 1)
    original = pipeline.select_saved_face
    ready, release = asyncio.Event(), asyncio.Event()

    async def pause(*args, **kwargs):
        result = await original(*args, **kwargs)
        ready.set()
        await release.wait()
        return result

    monkeypatch.setattr(pipeline, "select_saved_face", pause)
    job = admin._jobs[(await admin.start_rebuild_embeddings())["job_id"]]
    async with asyncio.timeout(5):
        await ready.wait()
        # A failed external delete keeps the original file readable by
        # the interrupted rebuild. SQL must still fence the upsert.
        with monkeypatch.context() as patch:
            patch.setattr(gallery, "cleanup", AsyncMock())
            deleted = await scene.http.delete(scene.path + "/images/" + saved.payload["face_image_id"])
            assert deleted.status_code == 200
        release.set()
        while job["status"] == "running":
            await asyncio.sleep(.01)
    assert job["status"] == "done" and job["totals"]["re_embedded"] == 0
    assert job["errors"][0]["reason"] == "qdrant_or_db_write_failed"
    assert not await pool.fetchval("SELECT count(*) FROM face_images")
    async with gallery.lock:
        await gallery.cleanup()
    assert not scene.store.scroll_all_payload()


async def test_guided_capture_approval_and_discard(scene, pool, tmp_path, monkeypatch):
    import guided
    url = scene.path + "/gallery/v1"
    sample = dict(sample_id=str(uuid4()), camera=CAMERA)
    capture = dict(sample, action="capture", hat=True)
    image, face = scene.frame(-20, .8, True)
    assert (await scene.http.post(url, json=dict(capture, consent=True))).status_code == 422
    ha_snapshot.capture_burst.assert_not_called()
    read = await scene.http.post(url, json=capture)
    assert read.status_code == 200 and "no-store" in read.headers["cache-control"]
    ha_snapshot.capture_burst.assert_awaited_once_with(camera=CAMERA, n=1, interval_ms=0)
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
        patch.setattr(ha_snapshot, "capture_burst", slow)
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
