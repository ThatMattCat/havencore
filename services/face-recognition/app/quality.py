"""Source-pixel measurements for a detection, before any quality filtering.

The historical four-factor score ranks candidates. Configured cameras
also check individual measurements before ranking (see quality_gates).
"""

import logging
import math
from dataclasses import dataclass

import cv2
import numpy as np


logger = logging.getLogger("face-recognition.quality")

W_AREA = 0.30
W_SHARPNESS = 0.30
W_POSE = 0.25
W_BRIGHTNESS = 0.15

# Absolute area keeps the same crop comparable across standard and panoramic
# frames. Preserve the detector box for ranking, even for a clipped crop.
AREA_SATURATION_PX = 40000.0
SHARPNESS_SATURATION = 300.0


@dataclass(frozen=True)
class FaceQuality:
    """Scalar observations only. No source pixels, coordinates or identity."""

    frame_width_px: int
    frame_height_px: int
    crop_width_px: int = 0
    crop_height_px: int = 0
    detector_confidence: float | None = None
    landmark_count: int = 0
    landmarks_valid: bool = False
    eye_distance_px: float | None = None
    pose_symmetry: float | None = None
    pitch_deg: float | None = None
    yaw_deg: float | None = None
    roll_deg: float | None = None
    laplacian_variance: float | None = None
    mean_luma: float | None = None
    dark_fraction: float | None = None
    bright_fraction: float | None = None
    area_score: float = 0.0
    reasons: tuple[str, ...] = ()

    @property
    def sharpness_score(self) -> float:
        return min((self.laplacian_variance or 0.0) / SHARPNESS_SATURATION, 1.0)

    @property
    def brightness_score(self) -> float:
        if self.mean_luma is None:
            return 0.0
        return max(0.0, 1.0 - abs(self.mean_luma - 127.0) / 127.0)

    @property
    def score(self) -> float:
        return (
            W_AREA * self.area_score
            + W_SHARPNESS * self.sharpness_score
            + W_POSE * (self.pose_symmetry or 0.0)
            + W_BRIGHTNESS * self.brightness_score
        )


def _numeric_array(value) -> np.ndarray:
    """Keep model float precision. Treat ragged or nonnumeric data as invalid."""
    try:
        array = np.asarray(value)
    except (ValueError, TypeError):
        return np.empty(0)
    if array.dtype.kind in "iu":
        return array.astype(float)
    return array if array.dtype.kind == "f" else np.empty(0)


def _landmarks(
    kps, bounds: tuple[int, int, int, int], reasons: list[str],
) -> tuple[int, bool, float | None, float | None]:
    """Summarize InsightFace's two eyes, nose and two mouth corners.

    The legacy pose score uses only the first three points. Keep that signal
    separate from the reliability of the full five-point set.
    """
    if kps is None:
        reasons.append("missing_landmarks")
        return 0, False, None, None
    points = _numeric_array(kps)
    if points.ndim != 2 or points.shape[1] != 2:
        reasons.append("invalid_landmarks")
        return 0, False, None, None

    count = len(points)
    valid = True
    if count != 5 or not np.isfinite(points).all():
        reasons.append("invalid_landmarks")
        valid = False
    else:
        x1, y1, x2, y2 = bounds
        if not ((points >= (x1, y1)) & (points < (x2, y2))).all():
            reasons.append("landmarks_outside_crop")
            valid = False
        if len({tuple(p) for p in points}) < 5:
            reasons.append("degenerate_landmarks")
            valid = False

    if count < 2 or not np.isfinite(points[:2]).all():
        return count, valid, None, None
    left, right = points[:2]
    distance = math.dist(left, right)
    if not math.isfinite(distance):
        return count, False, None, None
    if distance < 20:
        reasons.append("small_eye_distance")

    symmetry = None
    if count >= 3 and np.isfinite(points[2]).all():
        nose = points[2]
        d_left = float(np.linalg.norm(left - nose))
        d_right = float(np.linalg.norm(right - nose))
        total = d_left + d_right
        if total > 1e-6 and math.isfinite(total):
            symmetry = max(0.0, 1.0 - abs(d_left - d_right) / total)
            if symmetry < 0.7:
                reasons.append("asymmetric_pose")
    return count, valid, distance, symmetry


def source_box(bbox, width: int, height: int, reasons: list[str] | None = None):
    """Use the same half-open pixel bounds for scoring, storage and re-detection."""
    x1, y1, x2, y2 = (int(round(v)) for v in bbox[:4])
    if reasons is not None and (x1 < 0 or y1 < 0 or x2 > width or y2 > height):
        reasons.append("clipped_crop")
    return max(0, x1), max(0, y1), min(width, x2), min(height, y2)


def measure_face(frame: np.ndarray, face) -> FaceQuality:
    """Measure one detection in the original BGR frame, after tile translation.

    Pass None for a detector miss. Diagnostic cutoffs here are fixed even
    when the camera uses different thresholds.
    """
    h, w = frame.shape[:2]
    if face is None:
        return FaceQuality(w, h, reasons=("not_detected",))

    reasons = []
    confidence = getattr(face, "det_score", None)
    if confidence is None:
        reasons.append("missing_detector_score")
    elif (
        not isinstance(confidence, (float, int, np.floating, np.integer))
        or not 0 <= confidence <= 1
    ):
        reasons.append("invalid_detector_score")
        confidence = None
    else:
        confidence = float(confidence)
        if confidence < 0.6:
            reasons.append("low_detector_confidence")

    bbox = _numeric_array(getattr(face, "bbox", None))
    if bbox.ndim != 1 or bbox.size < 4 or not np.isfinite(bbox[:4]).all():
        return FaceQuality(
            w, h, detector_confidence=confidence, reasons=(*reasons, "invalid_bbox"),
        )
    x1, y1, x2, y2 = source_box(bbox, w, h, reasons)
    if x2 <= x1 or y2 <= y1:
        return FaceQuality(
            w, h, detector_confidence=confidence, reasons=(*reasons, "empty_crop"),
        )
    if x2 - x1 < 70:
        reasons.append("small_crop")
    area = float(bbox[2] - bbox[0]) * float(bbox[3] - bbox[1])

    count, valid, distance, symmetry = _landmarks(
        getattr(face, "kps", None), (x1, y1, x2, y2), reasons,
    )
    # Optional InsightFace 3D landmark model output, in degrees.
    angles = _numeric_array(getattr(face, "pose", None))
    pitch = yaw = roll = None
    if angles.shape == (3,) and np.isfinite(angles).all():
        pitch, yaw, roll = map(float, angles)
        if max(abs(pitch), abs(yaw), abs(roll)) > 30:
            reasons.append("large_pose_angle")
    else:
        reasons.append("pose_unavailable")

    gray = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    mean = float(gray.mean())
    dark = float((gray < 8).mean())
    bright = float((gray >= 248).mean())
    if variance < 75:
        reasons.append("low_sharpness")
    if mean < 40:
        reasons.append("underexposed")
    if mean > 215:
        reasons.append("overexposed")
    if dark >= 0.2:
        reasons.append("clipped_shadows")
    if bright >= 0.2:
        reasons.append("clipped_highlights")

    return FaceQuality(
        frame_width_px=w, frame_height_px=h,
        crop_width_px=x2 - x1, crop_height_px=y2 - y1,
        detector_confidence=confidence,
        landmark_count=count, landmarks_valid=valid, eye_distance_px=distance,
        pose_symmetry=symmetry, pitch_deg=pitch, yaw_deg=yaw, roll_deg=roll,
        laplacian_variance=variance, mean_luma=mean,
        dark_fraction=dark, bright_fraction=bright,
        area_score=min(area / AREA_SATURATION_PX, 1.0),
        reasons=tuple(reasons),
    )


def score_face(frame: np.ndarray, face) -> float:
    """Compatibility entry point for live, re-embedding and identify callers."""
    quality = measure_face(frame, face)
    logger.info(
        "quality score=%.3f (area=%.2f sharp=%.2f pose=%.2f bright=%.2f) "
        "face=%dx%d det=%s reasons=%s",
        quality.score, quality.area_score, quality.sharpness_score,
        quality.pose_symmetry or 0.0, quality.brightness_score,
        quality.crop_width_px, quality.crop_height_px,
        "n/a" if quality.detector_confidence is None else f"{quality.detector_confidence:.2f}",
        ",".join(quality.reasons) or "none",
    )
    return quality.score
