"""Single-subject face selection for uploads, camera bursts and saved gallery photos.

A mixed burst yields no face. Never blend embeddings or use quality to
choose between people.
"""

import asyncio
import logging
from collections import Counter
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

import config
import matching
from evidence import Evidence, Subject
from db import db
from embedder import embedder
from quality import measure_face, score_face, source_box
from quality_gates import QualityLimits, rejection_reason


logger = logging.getLogger("face-recognition.pipeline")


# Allow small detector shifts after JPEG encoding, but require a unique
# detection covering the saved region. Never search for a better face outside.
_SAVED_MIN_IOU = .70

# Panoramic-tiling params. Each tile extends 5% past the midpoint, so the
# seam zone [0.45W, 0.55W] (10% of the frame width) appears in BOTH tiles.
# Faces straddling the stitch line get caught in at least one tile fully;
# Consistent cross-tile duplicates keep the higher detector score.
# Tuned for Reolink dual-lens stitched panoramas; tuneable if a future
# camera has a different geometry.
_PANO_TILE_OVERLAP = 0.05
_PANO_DEDUP_IOU = 0.5


@dataclass
class _Candidate:
    """One scored face surviving the quality floor, with its source frame index."""
    frame_idx: int
    face: object  # insightface Face: .bbox, .kps, .det_score, .normed_embedding
    quality: float
    limits: QualityLimits | None


def _iou(a, b) -> float:
    """IoU of two [x1, y1, x2, y2] bboxes. 0.0 when they don't overlap."""
    ax1, ay1, ax2, ay2 = float(a[0]), float(a[1]), float(a[2]), float(a[3])
    bx1, by1, bx2, by2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter = (ix2 - ix1) * (iy2 - iy1)
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _translate_face(face, offset_x: int) -> None:
    """Shift bbox + kps x-coords by `offset_x` so a tile-relative detection
    expresses bounds in the original full-frame coordinate system. Mutates
    the insightface Face's underlying numpy arrays in-place — Face is a dict
    subclass so attribute assignment also works, but in-place keeps the same
    array object embedder.detect_and_embed returned.
    """
    if offset_x == 0:
        return
    face.bbox[0] += offset_x
    face.bbox[2] += offset_x
    if face.kps is not None:
        face.kps[:, 0] += offset_x


def _detect_panoramic(frame: np.ndarray) -> list:
    """Tile a wide stitched frame and run InsightFace per tile.

    Returns a list of insightface Face objects with bboxes and kps already
    in the full-frame coordinate system, deduped across the seam overlap by
    IoU. Single-frame fallback if the frame is too narrow to tile usefully.
    """
    h, w = frame.shape[:2]
    # If the frame isn't wide enough for tiling to win, just run once.
    # 1024 is generous — anything below this and the per-tile resize loses
    # to the simpler single-pass approach.
    if w < 1024:
        return list(embedder.detect_and_embed(frame))

    half = w // 2
    overlap = int(round(w * _PANO_TILE_OVERLAP))
    left_x2 = half + overlap
    right_x1 = half - overlap

    left_tile = frame[:, :left_x2]
    right_tile = frame[:, right_x1:]

    left_faces = list(embedder.detect_and_embed(left_tile))
    right_faces = list(embedder.detect_and_embed(right_tile))

    for f in right_faces:
        _translate_face(f, right_x1)

    # Only a one-to-one cross-tile duplicate may disappear. Same-tile
    # overlaps, competing partners or conflicting vectors are ambiguous.
    pairs = [(i, j) for i, left in enumerate(left_faces)
             for j, right in enumerate(right_faces)
             if _iou(left.bbox, right.bbox) > _PANO_DEDUP_IOU]
    left_count = Counter(i for i, _ in pairs)
    right_count = Counter(j for _, j in pairs)
    used = set()
    for i, j in pairs:
        if left_count[i] != 1 or right_count[j] != 1:
            continue
        left, right = left_faces[i], right_faces[j]
        if matching.consistent(left, right):
            left_faces[i] = max((left, right), key=lambda f: float(f.det_score))
            used.add(j)
    return left_faces + [f for j, f in enumerate(right_faces) if j not in used]


FOV_STANDARD = "standard"
FOV_PANORAMIC = "panoramic_dual_lens"


async def resolve_fov_type(camera: Optional[str]) -> str:
    """Look up FOV for camera enrollment and legacy gallery photos only."""
    if not camera:
        return FOV_STANDARD
    try:
        row = await db.get_camera(camera)
    except Exception as e:
        logger.warning(
            "fov lookup failed for camera=%s (%s); assuming %s",
            camera, e, FOV_STANDARD,
        )
        return FOV_STANDARD
    return (row or {}).get("fov_type") or FOV_STANDARD


def detect_faces_for_fov(frame: np.ndarray, fov_type: Optional[str]) -> list:
    """FOV-aware single-frame detection.

    Panoramic frames are tiled (`_detect_panoramic`, bboxes translated back
    to full-frame coords and seam-deduped); everything else takes the plain
    single pass. The one place the tile-or-not branch lives.
    """
    if fov_type == FOV_PANORAMIC:
        return _detect_panoramic(frame)
    return list(embedder.detect_and_embed(frame))


@dataclass
class BestFace:
    """A failed search has face=None, quality=-1 and frame_idx=-1."""
    face: Optional[object]
    quality: float
    frame_idx: int
    faces_detected: int
    faces_kept: int
    limits: QualityLimits | None = None
    rejection: str | None = None
    other_views: tuple = ()

    @property
    def views(self):
        return (self.face, *self.other_views) if self.face is not None else ()

    def can_learn_from_snapshot(self, capture_quality: float | None) -> bool:
        # A JPEG round trip can move the score across a threshold. Require
        # both scores on profiled cameras before adding a reference.
        return self.face is not None and (
            self.limits is None or (
                capture_quality is not None
                and self.limits.allows_learning(capture_quality)
                and self.limits.allows_learning(self.quality)
            )
        )


@dataclass
class _Burst:
    candidates: list[_Candidate]
    detected: int
    rejection: str


def _detect_and_score_sync(
    frames: list[np.ndarray], fov_type: Optional[str], camera: Optional[str] = None,
    *, subject: Subject | None = None, head_regions: list[tuple[int, int, int, int]] | None = None,
) -> _Burst:
    """Measure original pixels after panoramic translation, before ranking.

    When the entire burst fails, explain the highest-scoring rejected view.
    Continue past quality failures. Subject ambiguity stops the burst.
    """
    profile = config.QUALITY_PROFILES.get(camera)
    candidates = []
    detected = 0
    rejection = "not_detected"
    highest_rejected = -1.0
    for idx, frame in enumerate(frames):
        faces = detect_faces_for_fov(frame, fov_type)
        detected += len(faces)
        if subject is not None:
            # Check before discarding low-quality faces. An adjacent
            # high-quality face cannot stand in for a lost subject.
            overlaps = [(_iou(source_box(f.bbox, subject.width, subject.height), subject.box), f)
                        for f in faces]
            faces = [f for overlap, f in overlaps if overlap > 0]
            if not any(overlap >= _SAVED_MIN_IOU for overlap, _ in overlaps):
                return _Burst([], detected, "subject_changed")
        if len(faces) > 1:
            return _Burst([], detected, "ambiguous_subject")
        if head_regions is not None and faces:
            # Padding supplies context, never a substitute subject. Check
            # every view before ranking or querying the gallery.
            a, b, c, d = head_regions[idx]
            x, y, u, v = source_box(faces[0].bbox, frame.shape[1], frame.shape[0])
            if not (a <= (x + u) / 2 < c and b <= (y + v) / 2 < d):
                return _Burst([], detected, "ambiguous_subject")
        limits = profile.for_frame(frame) if profile and faces else None
        for face in faces:
            if limits is None:
                score = score_face(frame, face)
                reason = None if score >= config.QUALITY_FLOOR else "below_quality_floor"
            else:
                q = measure_face(frame, face)
                score = q.score
                reason = rejection_reason(frame, face, q, limits, config.QUALITY_FLOOR)
                logger.info("camera quality score=%.3f result=%s", score, reason or "accepted")
            if reason is None and not matching.valid_embedding(face):
                reason = "invalid_embedding"
            if reason is None:
                candidates.append(_Candidate(idx, face, score, limits))
            elif score > highest_rejected:
                highest_rejected, rejection = score, reason
    return _Burst(candidates, detected, rejection)


def select_best_face(
    frames: list[np.ndarray], fov_type: Optional[str], camera: Optional[str] = None,
    *, for_learning: bool = False, subject: Subject | None = None,
    head_regions: list[tuple[int, int, int, int]] | None = None,
) -> BestFace:
    """Check the entire burst for disagreement before ranking usable views."""
    burst = _detect_and_score_sync(
        frames, fov_type, camera, subject=subject, head_regions=head_regions,
    )
    if not burst.candidates:
        return BestFace(None, -1., -1, burst.detected, 0, rejection=burst.rejection)
    ranked = sorted(burst.candidates, key=lambda c: c.quality, reverse=True)
    # A weaker view can still expose a subject switch, even when the
    # learning floor excludes that view from the gallery.
    views = []
    for candidate in ranked:
        if not all(matching.consistent(candidate.face, view) for view in views):
            return BestFace(None, -1., -1, burst.detected, 0, rejection="ambiguous_subject")
        if not any(np.array_equal(candidate.face.normed_embedding, v.normed_embedding) for v in views):
            views.append(candidate.face)
    if for_learning:
        ranked = [c for c in ranked if c.limits is None or c.limits.allows_learning(c.quality)]
        if not ranked:
            return BestFace(None, -1., -1, burst.detected, 0, rejection="below_learning_floor")
    best = ranked[0]
    return BestFace(
        best.face, best.quality, best.frame_idx, burst.detected, len(ranked), best.limits,
        other_views=tuple(views[1:]) if not for_learning else (),
    )


async def select_saved_face(row, photo: bytes, *, for_learning=False) -> tuple[BestFace, Evidence | None]:
    """Reproduce the saved tiling and locate just the original subject.

    Legacy photos lack a region. Accept a single detection only and
    pin its region when the reference is rebuilt.
    """
    subject = Subject.verify(row, photo)
    camera = subject.camera if subject else row.get("camera")
    fov = subject.fov if subject else await resolve_fov_type(camera)
    frame = await asyncio.to_thread(cv2.imdecode, np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("undecodable photo")
    if subject and frame.shape[:2] != (subject.height, subject.width):
        raise ValueError("subject dimensions changed")
    best = await asyncio.to_thread(
        select_best_face, [frame], fov, camera, subject=subject, for_learning=for_learning,
    )
    if best.face is None:
        return best, None
    evidence = Evidence.capture(
        frame, best.face, camera, fov, subject.frame_index if subject else None, photo=photo,
    )
    return best, evidence
