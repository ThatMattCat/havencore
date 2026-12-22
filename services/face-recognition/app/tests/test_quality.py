"""Source-pixel diagnostics use synthetic BGR frames and injected detections."""

import json
import logging
from dataclasses import asdict

import cv2
import numpy as np
import pytest

import config
import pipeline
from quality import measure_face, score_face
from tests.compare_quality import comparison, sample


def test_legacy_score_and_observations():
    frame, face = sample()
    face.pose[:] = [2, -18, 9]
    q = measure_face(frame, face)
    assert (q.frame_width_px, q.frame_height_px) == (192, 160)
    assert (q.crop_width_px, q.crop_height_px) == (120, 120)
    assert q.landmarks_valid and q.landmark_count == 5
    assert q.eye_distance_px == pytest.approx(48)
    assert q.pose_symmetry == pytest.approx(1)
    assert (q.pitch_deg, q.yaw_deg, q.roll_deg) == (2, -18, 9)
    assert q.mean_luma == 127 and q.bright_fraction == q.dark_fraction == 0
    assert q.laplacian_variance > 300 and q.sharpness_score == 1
    assert q.reasons == ()
    assert score_face(frame, face) == q.score == pytest.approx(.808)


def test_fractional_box_unsaturated_scores_and_no_mutation():
    frame, face = sample()
    face.bbox[:] = [30.2, 20.7, 149.6, 140.1]
    face.kps = face.kps.astype(np.float32)
    face.kps[2] += [17, 3]
    frame //= 16
    original = frame.copy(), face.bbox.copy(), face.kps.copy()
    q = measure_face(frame, face)
    gray = cv2.cvtColor(frame[21:140, 30:150], cv2.COLOR_BGR2GRAY)
    assert (q.crop_width_px, q.crop_height_px) == (120, 119)
    assert 0 < q.laplacian_variance < 300
    left, right, nose = face.kps[:3]
    dl, dr = float(np.linalg.norm(left - nose)), float(np.linalg.norm(right - nose))
    expected = (
        .30 * (float(face.bbox[2] - face.bbox[0]) * float(face.bbox[3] - face.bbox[1]) / 40000)
        + .30 * (cv2.Laplacian(gray, cv2.CV_64F).var() / 300)
        + .25 * (1 - abs(dl - dr) / (dl + dr))
        + .15 * (1 - abs(gray.mean() - 127) / 127)
    )
    assert score_face(frame, face) == pytest.approx(expected, abs=1e-12)
    for value, old in zip((frame, face.bbox, face.kps), original):
        np.testing.assert_array_equal(value, old)


def test_visible_crop_and_detector_area_are_distinct():
    frame, face = sample()
    face.bbox[:] = [-80, -10, 40, 150]
    q = measure_face(frame, face)
    assert (q.crop_width_px, q.crop_height_px) == (40, 150)
    assert q.area_score == pytest.approx(120 * 160 / 40000)
    assert q.mean_luma == pytest.approx(frame[:150, :40].mean())
    assert not q.landmarks_valid
    assert {"clipped_crop", "small_crop", "landmarks_outside_crop"} <= set(q.reasons)


@pytest.mark.parametrize("bbox,reason", [
    (None, "invalid_bbox"),
    ([None, 10, 80, 90], "invalid_bbox"),
    ([20, 30, 40], "invalid_bbox"),
    ([20, 30, np.nan, 80], "invalid_bbox"),
    ([20, 30, 80, np.inf], "invalid_bbox"),
    ([10, 10, 10, 70], "empty_crop"),
    ([70, 80, 10, 20], "empty_crop"),
    ([-120, 10, -20, 150], "empty_crop"),
    ([250, 0, 350, 200], "empty_crop"),
])
def test_bad_box_does_not_sample_an_edge_pixel(bbox, reason):
    frame, face = sample()
    face.bbox = bbox
    q = measure_face(frame, face)
    assert reason in q.reasons
    assert q.score == 0 and q.mean_luma is None and q.laplacian_variance is None
    assert q.crop_width_px == q.crop_height_px == 0


@pytest.mark.parametrize("kps,reason", [
    (None, "missing_landmarks"),
    (np.empty((0, 2)), "invalid_landmarks"),
    (np.zeros(5), "invalid_landmarks"),
    ([[40, 50], [80]], "invalid_landmarks"),
    (np.full((5, 2), np.nan), "invalid_landmarks"),
    (np.full((5, 2), 50), "degenerate_landmarks"),
])
def test_unreliable_landmarks_and_missing_pose(kps, reason):
    frame, face = sample()
    face.kps, face.pose = kps, [0, np.inf, 0]
    q = measure_face(frame, face)
    assert reason in q.reasons and not q.landmarks_valid
    assert q.pose_symmetry is None and "pose_unavailable" in q.reasons
    assert q.pitch_deg is q.yaw_deg is q.roll_deg is None
    assert q.score == pytest.approx(.558)
    json.dumps(asdict(q), allow_nan=False)


def test_three_points_preserve_symmetry_but_cannot_validate_mouth():
    frame, face = sample()
    face.kps = face.kps[:3]
    q = measure_face(frame, face)
    assert q.landmark_count == 3 and not q.landmarks_valid
    assert q.pose_symmetry == pytest.approx(1)
    assert q.reasons == ("invalid_landmarks",)


@pytest.mark.parametrize("confidence,reason", [
    (None, "missing_detector_score"),
    (np.nan, "invalid_detector_score"),
    ("unavailable", "invalid_detector_score"),
    (1.1, "invalid_detector_score"),
    (-.2, "invalid_detector_score"),
    (.59, "low_detector_confidence"),
])
def test_detector_diagnostics_do_not_change_score(confidence, reason):
    frame, face = sample()
    original = score_face(frame, face)
    face.det_score = confidence
    q = measure_face(frame, face)
    assert q.reasons == (reason,)
    assert q.detector_confidence == (.59 if confidence == .59 else None)
    assert q.score == original


def test_panorama_uses_original_pixels_for_both_selection_paths(monkeypatch):
    frame, _ = sample()
    panorama = np.zeros((160, 4000, 3), dtype=np.uint8)
    panorama[:, 1800:1992] = frame
    # Right tile begins at x=1800. A tile-relative measurement on the full
    # frame would see pure black and fail the existing floor.
    detections = iter([[], [sample()[1]], [], [sample()[1]]])
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", lambda tile: next(detections))
    monkeypatch.setattr(config, "QUALITY_FLOOR", .4)
    burst = pipeline._detect_and_score_sync([panorama], pipeline.FOV_PANORAMIC)
    best = pipeline.select_best_face([panorama], pipeline.FOV_PANORAMIC)
    assert burst.detected == best.faces_kept == len(burst.candidates) == 1
    assert best.quality == burst.candidates[0].quality == pytest.approx(.808)
    q = measure_face(panorama, best.face)
    assert (q.frame_width_px, q.crop_width_px) == (4000, 120)
    assert q.landmarks_valid and q.reasons == ()


def test_comparison_and_score_log_redacted(monkeypatch, caplog):
    frame, face = sample(20, 20)
    face.name = face.path = face.embedding = face.camera = "PRIVATE_SENTINEL"
    with caplog.at_level(logging.INFO):
        assert score_face(frame, face) == pytest.approx(.703)
    assert "small_crop" in caplog.text
    assert "PRIVATE_SENTINEL" not in caplog.text

    # Extra detector attributes must never flow through the comparison.
    monkeypatch.setattr("tests.compare_quality.scenarios", lambda: [
        ("tiny", frame, face, ("small_crop", "small_eye_distance"), True),
    ])
    report = comparison()
    assert "PRIVATE_SENTINEL" not in json.dumps(report, allow_nan=False)
    measurements = report["cases"][0]["measurements"]
    assert set(measurements) == {
        "frame_width_px", "frame_height_px", "crop_width_px", "crop_height_px",
        "detector_confidence", "landmark_count", "landmarks_valid", "eye_distance_px",
        "pose_symmetry", "pitch_deg", "yaw_deg", "roll_deg", "laplacian_variance",
        "mean_luma", "dark_fraction", "bright_fraction", "area_score", "reasons",
    }


def test_comparison_against_fixture_expectations(monkeypatch):
    monkeypatch.setattr(config, "QUALITY_FLOOR", .99)
    report = comparison()
    assert json.dumps(report, allow_nan=False) == json.dumps(comparison(), allow_nan=False)
    cases = {row["case"]: row for row in report["cases"]}
    assert len(cases) == report["as_expected"] == report["total"] == 14
    assert report["baseline_passes"] == 11
    assert report["baseline_plus_width_passes"] == {"70": 10, "85": 9, "100": 8}
    assert cases["tiny"]["score"] == .703
    assert not any(cases["tiny"]["baseline_plus_width_pass"].values())
    assert cases["width_85"]["baseline_plus_width_pass"] == {"70": True, "85": True, "100": False}
    split = cases["split_exposure"]["measurements"]
    assert split["mean_luma"] == 127.5
    assert split["dark_fraction"] == split["bright_fraction"] == .5
    assert cases["blurred"]["measurements"]["laplacian_variance"] < 1
    assert cases["miss"]["measurements"]["detector_confidence"] is None
