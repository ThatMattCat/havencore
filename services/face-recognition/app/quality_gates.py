"""Opt-in camera quality checks shared by offline replay and face selection."""

import json
import re

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from quality import FaceQuality


class QualityLimits(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True, allow_inf_nan=False)

    min_width_px: int = Field(gt=0)
    min_eye_distance_px: float = Field(default=20, gt=0)
    min_detector: float = Field(default=.60, gt=0, le=1)
    min_symmetry: float = Field(default=.70, gt=0, le=1)
    max_pose_deg: float = Field(default=30, ge=0, le=90)
    min_sharpness: float = Field(default=75, gt=0)
    min_feature_contrast: float = Field(default=5, gt=0)
    min_luma: float = Field(default=40, ge=0, le=255)
    max_luma: float = Field(default=215, ge=0, le=255)
    max_clipped_fraction: float = Field(default=.20, gt=0, le=1)
    match_floor: float = Field(default=.40, ge=0, le=1)
    review_floor: float = Field(default=.40, ge=0, le=1)
    learning_floor: float = Field(default=.65, ge=0, le=1)
    automatic_learning: bool = False
    suggest_references: bool = False

    @model_validator(mode="after")
    def check_exposure(self):
        if self.min_luma >= self.max_luma:
            raise ValueError("min_luma must be below max_luma")
        return self

    def allows_review(self, score: float) -> bool:
        return score >= self.review_floor

    def allows_learning(self, score: float) -> bool:
        return score >= self.learning_floor


class CameraProfile(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)

    day: QualityLimits
    ir: QualityLimits
    outdoor: bool | None = None

    def for_frame(self, frame: np.ndarray) -> QualityLimits:
        return self.ir if lighting_condition(frame) == "ir" else self.day


def _unique_keys(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate profile setting")
    return obj


def parse_profiles(raw: str) -> dict[str, CameraProfile]:
    """Reject the entire configuration on error, without logging its contents."""
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw, object_pairs_hook=_unique_keys)
        if not isinstance(data, dict) or any(
            not re.fullmatch(r"camera\.[a-z0-9_]+", key) for key in data
        ):
            raise ValueError("invalid camera key")
        return {key: CameraProfile.model_validate(profile) for key, profile in data.items()}
    except ValueError:
        raise ValueError(
            "Invalid FACE_REC_QUALITY_PROFILES. Check camera IDs and day and ir settings."
        ) from None


def lighting_condition(frame: np.ndarray) -> str:
    """HA supplies BGR only. Use near-monochrome as a proxy for IR mode."""
    h, w = frame.shape[:2]
    grid = frame[::max(1, h // 64), ::max(1, w // 64)]
    return "ir" if np.mean(np.ptp(grid, axis=2) <= 6) >= .95 else "day"


def _feature_contrast(frame: np.ndarray, face, eye_distance: float) -> float:
    """Lowest local luma deviation around an eye, nose or mouth corner.

    A flat patch can indicate obstruction even with plausible landmarks.
    This proxy cannot detect every occluder.
    """
    radius = max(2, round(eye_distance / 8))
    x1, y1, x2, y2 = (round(v) for v in face.bbox[:4])
    contrasts = []
    for x, y in np.asarray(face.kps).astype(int):
        patch = frame[
            max(y1, y - radius):min(y2, y + radius + 1),
            max(x1, x - radius):min(x2, x + radius + 1),
        ]
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        contrasts.append(float(gray.std()))
    return min(contrasts)


def rejection_reason(
    frame: np.ndarray, face, q: FaceQuality, limits: QualityLimits, floor: float,
) -> str | None:
    """First failed check, before ranking or any gallery lookup."""
    if not q.crop_width_px:
        return q.reasons[-1]
    if "clipped_crop" in q.reasons:
        return "clipped_crop"
    if q.crop_width_px < limits.min_width_px:
        return "small_crop"
    if q.detector_confidence is None:
        if "missing_detector_score" in q.reasons:
            return "missing_detector_score"
        return "invalid_detector_score"
    if q.detector_confidence < limits.min_detector:
        return "low_detector_confidence"
    if not q.landmarks_valid:
        return next((r for r in q.reasons if "landmarks" in r), "invalid_landmarks")
    if q.eye_distance_px is None or q.eye_distance_px < limits.min_eye_distance_px:
        return "small_eye_distance"
    angles = (q.pitch_deg, q.yaw_deg, q.roll_deg)
    if None in angles:
        return "pose_unavailable"
    if max(map(abs, angles)) > limits.max_pose_deg:
        return "large_pose_angle"
    if q.pose_symmetry is None or q.pose_symmetry < limits.min_symmetry:
        return "asymmetric_pose"
    if q.mean_luma < limits.min_luma:
        return "underexposed"
    if q.mean_luma > limits.max_luma:
        return "overexposed"
    if q.dark_fraction >= limits.max_clipped_fraction:
        return "clipped_shadows"
    if q.bright_fraction >= limits.max_clipped_fraction:
        return "clipped_highlights"
    if q.laplacian_variance < limits.min_sharpness:
        return "low_sharpness"
    if _feature_contrast(frame, face, q.eye_distance_px) < limits.min_feature_contrast:
        return "low_feature_contrast"
    if q.score < max(floor, limits.match_floor):
        return "below_quality_floor"
    return None
