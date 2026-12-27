"""Opt-in checks use generated views, injected detections and a fake gallery."""

import json
import runpy
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest
import pytest_asyncio
from fastapi import HTTPException

import config
import ha_snapshot
import pipeline
from api import people
from db import db
from evidence import Evidence
from face_qdrant import vector_store
from models import EnrollFromCameraRequest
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
    {"match_floor": 1.01}, {"learning_floor": float("nan")},
    {"min_luma": 100, "max_luma": 100}, {"min_sharpness": float("inf")},
    {"typo": .6},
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
        "70": {"match": 14, "learn": 4},
        "85": {"match": 10, "learn": 4},
        "100": {"match": 6, "learn": 3},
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
    limits = QualityLimits(min_width_px=85, match_floor=q.score,
                           learning_floor=q.score, min_eye_distance_px=q.eye_distance_px)
    assert rejection_reason(frame, face, q, limits, .4) is None
    assert limits.allows_learning(q.score)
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
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "enrollments")
    person = (await db.create_person("Example", "guest", None))["id"]
    upsert = Mock()
    monkeypatch.setattr(vector_store, "upsert_point", upsert)
    return SimpleNamespace(person=person, upsert=upsert)


def capture(monkeypatch, *views):
    frames, faces = zip(*views)
    for face in faces:
        face.normed_embedding = np.array([1., 0.])
    monkeypatch.setattr(ha_snapshot, "capture_burst", AsyncMock(return_value=frames))
    detector = iter(faces)
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda _: [next(detector, faces[-1])])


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
async def test_camera_enrollment_needs_the_learning_floor(gallery, monkeypatch):
    capture(monkeypatch, sample())
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(learning_floor=.9))
    with pytest.raises(HTTPException) as exc:
        await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), gallery.person)
    assert exc.value.status_code == 422
    gallery.upsert.assert_not_called()
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(learning_floor=.7))
    await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), gallery.person)
    gallery.upsert.assert_called_once()


@pytest.mark.asyncio
async def test_later_view_can_win_without_weak_views(gallery, monkeypatch):
    bad = [(f, d) for case, f, d, *_ in scenarios()
           if case in {"tiny", "turned", "blurred", "covered_eyes"}]
    day, clear = sample(85)
    day[:20] = (50, 100, 150)
    capture(monkeypatch, *bad, sample(85), (day, clear))
    result = await people.enroll_from_camera(EnrollFromCameraRequest(camera=CAMERA), gallery.person)
    assert result.frames_processed == 6 and result.faces_kept == 1
    gallery.upsert.assert_called_once()
