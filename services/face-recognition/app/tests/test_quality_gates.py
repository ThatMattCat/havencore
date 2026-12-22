"""Opt-in checks use generated views, injected detections and a fake gallery."""

import asyncio
import json
import runpy
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import numpy as np
import pytest
import pytest_asyncio
from fastapi import HTTPException

import config
import pipeline
from api import admin, detections, people
from camera_shadow import Burst
from db import db
from evidence import Evidence
from models import ConfirmDetectionRequest, EnrollFromCameraRequest
from quality import measure_face
from quality_gates import QualityLimits, lighting_condition, parse_profiles, rejection_reason
from tests.compare_gates import compare
from tests.compare_quality import sample, scenarios


CAMERA = "camera.demo"


def profiles(day=70, ir=100, **settings):
    return parse_profiles(json.dumps({
        CAMERA: {
            "day": {"min_width_px": day, **settings},
            "ir": {"min_width_px": ir, **settings},
        },
        "camera.other": {"day": {"min_width_px": 100}, "ir": {"min_width_px": 85}},
    }))


def test_environment_opt_in_and_rollback(monkeypatch):
    monkeypatch.setenv("FACE_REC_QUALITY_PROFILES", json.dumps({
        CAMERA: {"day": {"min_width_px": 85}, "ir": {"min_width_px": 100}},
    }))
    enabled = runpy.run_path(config.__file__)["QUALITY_PROFILES"]
    assert enabled[CAMERA].day.min_width_px == 85
    assert enabled[CAMERA].ir.min_width_px == 100
    monkeypatch.delenv("FACE_REC_QUALITY_PROFILES")
    assert runpy.run_path(config.__file__)["QUALITY_PROFILES"] == {}


@pytest.mark.parametrize("invalid", [
    "not-json", "null", "[]", '{"camera.demo": {}}', '{"camera.demo": {}, "camera.demo": {}}',
    '{"camera.demo": {"day": {"min_width_px": 70}}}',
    '{"*": {"day": {"min_width_px": 70}, "ir": {"min_width_px": 85}}}',
])
def test_invalid_profiles_fail_closed(invalid):
    with pytest.raises(ValueError, match="FACE_REC_QUALITY_PROFILES") as exc:
        parse_profiles(invalid)
    assert "camera.demo" not in str(exc.value)


@pytest.mark.parametrize("bad", [
    {"min_width_px": 0}, {"min_width_px": "85"}, {"min_width_px": True},
    {"match_floor": 1.01}, {"review_floor": -1}, {"learning_floor": float("nan")},
    {"min_luma": 100, "max_luma": 100}, {"min_sharpness": float("inf")},
    {"automatic_learning": "true"}, {"typo": .6},
])
def test_profile_settings_are_strict_and_finite(bad):
    with pytest.raises(ValueError, match="FACE_REC_QUALITY_PROFILES"):
        profiles(**bad)


def test_replay_is_repeatable_and_independent_of_service_settings(monkeypatch):
    monkeypatch.setattr(config, "QUALITY_FLOOR", .99)
    report = compare()
    assert json.dumps(report, allow_nan=False) == json.dumps(compare(), allow_nan=False)
    assert report["as_expected"] == report["total"] == report["baseline"] == 44
    assert report["passes"] == {
        "70": {"match": 14, "review": 13, "learn": 4},
        "85": {"match": 10, "review": 10, "learn": 4},
        "100": {"match": 6, "review": 6, "learn": 3},
    }
    assert {r["condition"] for r in report["cases"]} == {"day", "ir"}
    assert all(r["probes"]["70"]["reason"] == "low_feature_contrast"
               for r in report["cases"] if r["case"] == "flat_eyes")


@pytest.mark.parametrize("case, reason", [
    ("miss", "not_detected"), ("tiny", "small_crop"), ("turned", "large_pose_angle"),
    ("blurred", "low_sharpness"), ("covered_eyes", "missing_landmarks"),
    ("weak_detector", "low_detector_confidence"), ("dark", "underexposed"),
    ("bright", "overexposed"), ("split_exposure", "clipped_shadows"),
    ("ir_like", None), ("clear", None),
])
def test_individual_gates(case, reason):
    frame, face = next((f, d) for name, f, d, *_ in scenarios() if name == case)
    q = measure_face(frame, face)
    assert rejection_reason(frame, face, q, QualityLimits(min_width_px=85), .4) == reason


@pytest.mark.parametrize("field, value, reason", [
    ("pose", None, "pose_unavailable"),
    ("det_score", np.nan, "invalid_detector_score"),
    ("det_score", None, "missing_detector_score"),
    ("bbox", [-1, 20, 150, 140], "clipped_crop"),
    ("kps", [[60, 60], [75, 60], [68, 80], [70, 100], [120, 100]], "small_eye_distance"),
    ("kps", [[60, 60], [120, 60], [60, 68], [70, 100], [120, 100]], "asymmetric_pose"),
    ("kps", [[60, 60], [120, 60], [90, 80], [70, 100], [180, 100]], "landmarks_outside_crop"),
])
def test_unreliable_geometry_or_detector(field, value, reason):
    frame, face = sample()
    setattr(face, field, value)
    q = measure_face(frame, face)
    assert rejection_reason(frame, face, q, QualityLimits(min_width_px=70), .4) == reason


def test_camera_condition_and_inclusive_thresholds(monkeypatch):
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    frame, face = sample(85)
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [face])
    assert lighting_condition(frame) == "ir"
    assert pipeline.select_best_face([frame], None, CAMERA).face is None
    assert pipeline.select_best_face([frame], None, "camera.other").face is face
    frame[:20] = (50, 100, 150)
    assert lighting_condition(frame) == "day"
    assert pipeline.select_best_face([frame], None, CAMERA).face is face
    assert pipeline.select_best_face([frame], None, "camera.other").face is None
    q = measure_face(frame, face)
    limits = QualityLimits(min_width_px=85, match_floor=q.score, review_floor=q.score,
                           learning_floor=q.score, min_eye_distance_px=q.eye_distance_px)
    assert rejection_reason(frame, face, q, limits, .4) is None
    assert limits.allows_review(q.score) and limits.allows_learning(q.score)
    assert rejection_reason(frame, face, q, limits, .9) == "below_quality_floor"
    strict = QualityLimits(min_width_px=70, match_floor=.9)
    assert rejection_reason(frame, face, q, strict, .4) == "below_quality_floor"


def test_profiled_panorama_checks_original_pixels(monkeypatch):
    frame = np.zeros((160, 4000, 3), dtype=np.uint8)
    frame[:, 1800:1992] = sample()[0]
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    tiles = iter([[], [sample()[1]]])
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: next(tiles))
    best = pipeline.select_best_face([frame], pipeline.FOV_PANORAMIC, CAMERA)
    assert best.quality == pytest.approx(.808)
    assert best.limits.min_width_px == 100


@pytest_asyncio.fixture
async def gallery(pool, tmp_path, monkeypatch):
    await db.migrate()
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(pipeline, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "AUTO_IMPROVE_DIR", tmp_path / "auto")
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "enrollments")
    monkeypatch.setattr(admin, "SNAPSHOT_DIR", tmp_path)
    monkeypatch.setattr(admin, "_jobs", {})
    person = (await db.create_person("Example", "guest", None))["id"]
    hit = SimpleNamespace(id=uuid4(), score=.90, payload={"person_id": str(person)})
    await db.insert_face_image(uuid4(), person, "legacy.jpg", hit.id, "upload", .9, False, None)
    query, upsert = Mock(return_value=[]), Mock()
    monkeypatch.setattr(pipeline.vector_store, "query", query)
    monkeypatch.setattr(pipeline.vector_store, "upsert_point", upsert)
    return SimpleNamespace(person=person, hit=hit, query=query, upsert=upsert)


def capture(monkeypatch, *views):
    frames, faces = zip(*views)
    for face in faces:
        face.normed_embedding = np.array([1., 0.])
    monkeypatch.setattr(pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=frames))
    # Repeat the last detection for re-reading a saved JPEG.
    detector = iter(faces)
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [next(detector, faces[-1])])


async def trigger(camera=CAMERA, mirror=None):
    return await pipeline.process_event(camera, uuid4(), datetime.now(timezone.utc), mirror=mirror)


async def approved_hit(person, score=.90):
    frame, face = sample()
    frame[:20] = 80
    evidence = Evidence.capture(frame, face, None, "standard", 0)
    saved = await people._persist_enrollment(
        person_id=person, evidence=evidence, embedding=face.normed_embedding,
        quality_score=.9, is_primary=False, source="upload",
    )
    return SimpleNamespace(id=str(saved["qdrant_point_id"]), score=score,
                           payload={"person_id": str(person), "face_image_id": str(saved["row"]["id"])})


@pytest.mark.asyncio
async def test_rejected_burst_stays_activity_only_and_rollback_keeps_history(gallery, monkeypatch):
    capture(monkeypatch, sample(20, 20))
    mirror = Burst()
    result = await trigger(mirror=mirror)
    assert mirror.rejection == "too_small"
    assert result.outcome == "no_face" and result.faces_kept == 0
    gallery.query.assert_not_called()
    gallery.upsert.assert_not_called()
    row = await db.get_detection(result.detection_id)
    assert row["quality_reason"] == "small_crop" and not row["review_eligible"]
    assert row["snapshot_available"]
    assert (await trigger("camera.demo_other")).outcome == "unknown"
    monkeypatch.setattr(config, "QUALITY_PROFILES", parse_profiles("{}"))
    assert parse_profiles("") == {}
    assert (await trigger()).outcome == "unknown"
    assert gallery.query.call_count == 2
    assert await db.get_detection(result.detection_id) == row


@pytest.mark.asyncio
async def test_later_view_can_win_without_weak_embeddings(gallery, monkeypatch):
    bad = [(f, d) for case, f, d, *_ in scenarios()
           if case in {"tiny", "turned", "blurred", "covered_eyes"}]
    day, clear = sample(85)
    day[:20] = (50, 100, 150)
    capture(monkeypatch, *bad, sample(85), (day, clear))
    clear.normed_embedding = np.array([0., 1.])
    gallery.query.return_value = [gallery.hit]
    result = await trigger()
    assert result.frames_processed == 6 and result.faces_kept == 1
    assert result.outcome == "identified" and result.person_id == gallery.person
    gallery.query.assert_called_once()
    np.testing.assert_array_equal(gallery.query.call_args.args[0], [0., 1.])
    gallery.upsert.assert_not_called()


@pytest.mark.asyncio
async def test_review_floor_only_controls_review(gallery, monkeypatch):
    capture(monkeypatch, sample())
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(
        review_floor=.9, learning_floor=.7, automatic_learning=True,
    ))
    mirror = Burst()
    result = await trigger(mirror=mirror)
    assert mirror.rejection == "below_review"
    row = await db.get_detection(result.detection_id)
    assert result.outcome == "unknown" and row["quality_reason"] == "below_review_floor"
    assert not row["review_eligible"]
    with pytest.raises(HTTPException) as exc:
        await detections.confirm_detection(ConfirmDetectionRequest(name="Closed"), result.detection_id)
    assert exc.value.status_code == 409
    gallery.query.return_value = [await approved_hit(gallery.person)]
    gallery.upsert.reset_mock()
    matched = await trigger()
    assert matched.outcome == "identified" and matched.embedding_contributed
    gallery.upsert.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("settings, confidence", [
    ({}, .9),
    ({"automatic_learning": True, "learning_floor": .85}, .9),
    ({"automatic_learning": True}, .6),
])
async def test_no_automatic_write_or_eviction(gallery, monkeypatch, settings, confidence):
    capture(monkeypatch, sample())
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(**settings))
    evict = AsyncMock()
    monkeypatch.setattr(db, "evict_automatic", evict)
    monkeypatch.setattr(config, "MAX_EMBEDDINGS_PER_PERSON", 0)
    gallery.hit.score = confidence
    gallery.query.return_value = [gallery.hit]
    result = await trigger()
    assert result.outcome == "identified" and not result.embedding_contributed
    gallery.upsert.assert_not_called()
    evict.assert_not_called()


@pytest.mark.asyncio
async def test_review_without_learning_and_camera_enrollment(gallery, monkeypatch):
    capture(monkeypatch, sample())
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(learning_floor=.9))
    result = await trigger()
    assert (await db.get_detection(result.detection_id))["review_eligible"]
    receipt = await detections.confirm_detection(
        ConfirmDetectionRequest(person_id=gallery.person), result.detection_id,
    )
    assert not receipt.embedding_contributed and receipt.faces_detected == 1
    assert (await db.get_detection(result.detection_id))["review_state"] == "confirmed"
    with pytest.raises(HTTPException) as exc:
        await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), gallery.person)
    assert exc.value.status_code == 422
    gallery.upsert.assert_not_called()
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(learning_floor=.7))
    await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), gallery.person)
    gallery.upsert.assert_called_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("width, expected", [(85, False), (120, True)])
async def test_confirmation_checks_original_and_remeasured_quality(gallery, monkeypatch, width, expected):
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(ir=85, learning_floor=.79))
    capture(monkeypatch, (sample()[0], sample(width)[1]))
    result = await trigger()
    # A different box on the saved frame may score higher than at capture.
    capture(monkeypatch, sample(120))
    receipt = await detections.confirm_detection(
        ConfirmDetectionRequest(person_id=gallery.person), result.detection_id,
    )
    assert receipt.embedding_contributed is expected
    assert gallery.upsert.call_count == int(expected)


@pytest.mark.asyncio
@pytest.mark.parametrize("width, matched", [(130, 0), (85, 1)])
async def test_rescan_rechecks_limits_and_learning(gallery, monkeypatch, width, matched):
    capture(monkeypatch, sample())
    result = await trigger()
    gallery.query.reset_mock()
    gallery.query.return_value = [gallery.hit]
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(ir=width))
    job = admin._jobs[(await admin.start_rescan_unknowns())["job_id"]]
    async with asyncio.timeout(5):
        while job["status"] == "running":
            await asyncio.sleep(.01)
    assert job["status"] == "done" and not job["errors"]
    assert job["totals"]["matched"] == gallery.query.call_count == matched
    assert (await db.get_detection(result.detection_id))["review_eligible"] == (not matched)
    gallery.upsert.assert_not_called()
