"""Synthetic subjects, injected detections and a disposable gallery."""

import asyncio
import hashlib
import io
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from fastapi import HTTPException, UploadFile
import numpy as np
import pytest
import pytest_asyncio
from qdrant_client import QdrantClient

from api import admin, face_images, identify, people
import config
from db import db
from evidence import encode
from face_qdrant import vector_store
import ha_snapshot
import matching
from models import EnrollFromCameraRequest
import pipeline


CAMERA = "camera.demo"
FRAME = np.full((160, 320, 3), 120, np.uint8)
PANO = np.full((160, 4000, 3), 128, np.uint8)


def face(x=20, vector=(1., 0.), quality=.85):
    return SimpleNamespace(
        bbox=np.array([x, 20, x + 100, 120], dtype=np.float32),
        det_score=quality, kps=None, normed_embedding=np.array(vector),
    )


def hit(person, score):
    return SimpleNamespace(id=person, score=score, payload={"person_id": str(person)})


async def legacy_reference(scene):
    await db.insert_face_image(uuid4(), scene.person, "legacy.jpg", scene.person, "upload", .9, False, None)


def test_exact_search_reaches_another_person_after_many_duplicate_references(monkeypatch):
    store = matching.vector_store
    monkeypatch.setattr(store, "client", QdrantClient(":memory:"))
    monkeypatch.setattr(store, "dim", 2)
    store.ensure_collection()
    a, b = uuid4(), uuid4()
    for _ in range(18):
        store.upsert_point(str(uuid4()), [1., 0.], {"person_id": str(a)})
    assert matching.match_views([face()]).person == a
    point = str(uuid4())
    store.upsert_point(point, [.99, .1], {"person_id": str(b)})
    result = matching.match_views([face()])
    assert result.person is None and result.reason == "ambiguous_identity"
    store.upsert_point(point, [.8, .6], {"person_id": str(b)})
    assert matching.match_views([face()]).person == a


@pytest.mark.parametrize("score", [None, float("nan"), float("inf"), 1.1, -1.1])
def test_bad_runner_up_never_becomes_a_single_person_match(monkeypatch, score):
    query = Mock(return_value=[hit(uuid4(), .95), hit(uuid4(), score)])
    monkeypatch.setattr(matching.vector_store, "query", query)
    result = matching.match_views([face()])
    assert result.reason == "invalid_score" and result.person is None


@pytest.mark.parametrize("case", ["same_tile", "different_vectors", "duplicate"])
def test_seam_requires_one_consistent_cross_tile_pair(monkeypatch, case):
    left = face(2010)
    right = face(210, (0., 1.) if case == "different_vectors" else (1., 0.), .95)
    tiles = iter([[left, face(2012)], []] if case == "same_tile" else [[left], [right]])
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: next(tiles))
    monkeypatch.setattr(pipeline, "score_face", lambda _, f: f.det_score)
    best = pipeline.select_best_face([PANO], pipeline.FOV_PANORAMIC)
    if case == "duplicate":
        assert best.face is right and best.faces_detected == 1
        assert right.bbox.tolist() == [2010, 20, 2110, 120]
    else:
        assert best.face is None and best.rejection == "ambiguous_subject"


@pytest_asyncio.fixture
async def scene(pool, tmp_path, monkeypatch):
    await db.migrate()
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "enrollments")
    monkeypatch.setattr(admin, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(admin, "_jobs", {})
    monkeypatch.setattr(pipeline, "score_face", lambda _, f: f.det_score)
    person = (await db.create_person("Example", "guest", None))["id"]
    query = Mock(return_value=[])
    put = Mock()
    monkeypatch.setattr(vector_store, "query", query)
    monkeypatch.setattr(vector_store, "upsert_point", put)
    monkeypatch.setattr(vector_store, "scroll_all_payload", Mock(return_value=[]))
    return SimpleNamespace(person=person, query=query, put=put)


def capture(monkeypatch, *groups, frames=None):
    frames = [FRAME] * len(groups) if frames is None else frames
    # StopIteration cannot be propagated to an asyncio Future by to_thread.
    detector = Mock(side_effect=[*groups, AssertionError("unexpected detector call")])
    monkeypatch.setattr(ha_snapshot, "capture_burst", AsyncMock(return_value=frames))
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", detector)
    return detector


async def rebuild():
    key = (await admin.start_rebuild_embeddings())["job_id"]
    job = admin._jobs[key]
    async with asyncio.timeout(5):
        while job["status"] == "running":
            await asyncio.sleep(.01)
    assert job["status"] == "done"
    return job


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["together", "weak_bystander", "switch", "crossing"])
async def test_mixed_burst_abstains_before_enrollment(scene, pool, monkeypatch, mode):
    a, b = face(), face(190, (0., 1.), .2 if mode == "weak_bystander" else .75)
    groups = {
        "together": [[a, b]],
        "weak_bystander": [[a, b]],
        "switch": [[a], [a], [a], [b]],
        # Each endpoint resembles the middle view, but not the other endpoint.
        "crossing": [[face(100, (.8, .6), .95)], [a], [b]],
    }[mode]
    capture(monkeypatch, *groups)
    with pytest.raises(HTTPException) as exc:
        await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), scene.person)
    assert exc.value.status_code == 422
    scene.query.assert_not_called()
    scene.put.assert_not_called()
    assert not await pool.fetchval("SELECT count(*) FROM face_images")


@pytest.mark.asyncio
async def test_original_panorama_subject_survives_rebuild(scene, pool, monkeypatch, tmp_path):
    await pool.execute("INSERT INTO cameras(entity_id,sensor_entity,fov_type) VALUES ($1,'demo',$2)",
                       CAMERA, pipeline.FOV_PANORAMIC)
    capture(monkeypatch, [], [], [], [face(800)], frames=[PANO, PANO])
    await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), scene.person)
    image, = await db.list_all_face_images()
    photo = (tmp_path / image["path"]).read_bytes()
    assert json.loads(image["subject"]) == {
        "camera": CAMERA, "fov": pipeline.FOV_PANORAMIC, "frame_index": 1,
        "box": [2600, 20, 2700, 120], "height": 160, "width": 4000,
        "sha256": hashlib.sha256(photo).hexdigest(),
    }
    assert scene.put.call_args.kwargs["vector"] == [1., 0.]
    await pool.execute("DELETE FROM cameras WHERE entity_id=$1", CAMERA)
    # A new, better detection on the left must never replace the original.
    detector = capture(monkeypatch, [face(100, (0., 1.), .99)], [face(800)])
    scene.put.reset_mock()
    job = await rebuild()
    assert job["totals"]["re_embedded"] == 1 and not job["errors"]
    assert [call.args[0].shape[1] for call in detector.call_args_list] == [2200, 2200]
    assert scene.put.call_args.kwargs["point_id"] == str(image["qdrant_point_id"])
    assert scene.put.call_args.kwargs["vector"] == [1., 0.]


def upload():
    return UploadFile(io.BytesIO(encode(FRAME)), filename="synthetic.jpg")


@pytest.mark.asyncio
async def test_group_upload_and_ephemeral_phone_identify(scene, pool, tmp_path, monkeypatch):
    await legacy_reference(scene)
    group = [face(), face(180)]
    capture(monkeypatch, group, group, [face()], [face()])
    with pytest.raises(HTTPException) as exc:
        await people.enroll_image(scene.person, upload(), False, "upload")
    assert exc.value.status_code == 422
    assert await identify.identify(upload()) == {"found": False, "face_count": 2}
    scene.query.assert_not_called()
    scene.query.return_value = [hit(scene.person, .87), hit(uuid4(), .85)]
    assert not (await identify.identify(upload()))["found"]
    scene.query.return_value = [hit(scene.person, .87)]
    result = await identify.identify(upload())
    assert result["person_id"] == str(scene.person) and result["face_count"] == 1
    scene.put.assert_not_called()
    assert not list(tmp_path.iterdir())
    assert await pool.fetchval("SELECT count(*) FROM face_images") == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["missing_subject", "legacy_group", "replaced", "overlap"])
async def test_rebuild_never_overwrites_a_point_from_ambiguous_or_replaced_photos(
    scene, pool, tmp_path, monkeypatch, change,
):
    capture(monkeypatch, [face()])
    await people.enroll_image(scene.person, upload(), True, "upload")
    image, = await db.list_all_face_images()
    assert json.loads(image["subject"])["box"] == [20, 20, 120, 120]
    scene.put.reset_mock()
    if change == "replaced":
        (tmp_path / image["path"]).write_bytes(encode(FRAME + 1))
        with pytest.raises(HTTPException) as exc:
            await face_images.stream_face_image_bytes(image["id"])
        assert exc.value.status_code == 410
    if change == "legacy_group":
        await pool.execute("UPDATE face_images SET subject=NULL")
    capture(monkeypatch, [face(180)] if change == "missing_subject" else [face(), face(22)])
    job = await rebuild()
    assert job["totals"]["re_embedded"] == 0 and len(job["errors"]) == 1
    assert job["errors"][0]["reason"] == {
        "replaced": "evidence_or_inference_failed", "missing_subject": "subject_changed",
    }.get(change, "ambiguous_subject")
    assert await pool.fetchval("SELECT quality_score FROM face_images") == image["quality_score"]
    scene.put.assert_not_called()


@pytest.mark.parametrize("vector", [(0., 0.), (float("nan"), 1.), (1., float("inf"))])
def test_invalid_embeddings_cannot_supply_a_query_or_reference(monkeypatch, vector):
    capture(monkeypatch, [face(vector=vector)], [face(vector=vector)])
    monkeypatch.setattr(pipeline, "score_face", lambda *_: .95)
    for learning in (False, True):
        best = pipeline.select_best_face([FRAME], None, for_learning=learning)
        assert best.face is None and best.rejection == "invalid_embedding"


def test_seam_duplicate_does_not_hide_a_second_subject(monkeypatch):
    capture(monkeypatch, [face(50), face(2010)], [face(210, quality=.95)])
    found = pipeline.detect_faces_for_fov(PANO, pipeline.FOV_PANORAMIC)
    assert [(f.bbox[0], f.det_score) for f in found] == [(50, .85), (2010, .95)]


@pytest.mark.asyncio
async def test_rebuild_only_pins_an_unambiguous_legacy_upload(scene, pool, monkeypatch):
    capture(monkeypatch, [face()], [face()], [face()])
    for i, source in enumerate(("agent_enroll", "upload")):
        photo = UploadFile(io.BytesIO(encode(FRAME + i * 20)), filename="demo.jpg")
        await people.enroll_image(scene.person, photo, False, source)
    await pool.execute("UPDATE face_images SET subject=NULL")
    scene.put.reset_mock()
    job = await rebuild()
    assert job["totals"]["re_embedded"] == job["totals"]["embed_failed"] == 1
    assert job["errors"][0]["reason"] == "missing_provenance"
    assert not await pool.fetchval("SELECT subject FROM face_images WHERE source='agent_enroll'")
    assert await pool.fetchval("SELECT subject FROM face_images WHERE source='upload'")
    scene.put.assert_called_once()
    # Subsequent rebuilds cannot switch an upload to a different box.
    capture(monkeypatch, [face(170)])
    job = await rebuild()
    assert job["totals"]["re_embedded"] == 0
    scene.put.assert_called_once()


def test_bounded_search_abstains_if_duplicates_hide_gallery_size(monkeypatch):
    reference = hit(uuid4(), .9)
    query = Mock(side_effect=lambda _, limit: [reference] * limit)
    monkeypatch.setattr(matching.vector_store, "query", query)
    result = matching.match_views([face()])
    assert result.reason == "incomplete_gallery_search" and result.person is None
    assert query.call_args.args[1] == 1024
