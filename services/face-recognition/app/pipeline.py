"""Single-subject recognition for HTTP, MQTT and saved evidence.

Until tracking is available, a mixed burst can only produce activity.
Never blend embeddings or use quality to choose between people.
"""

import asyncio
import logging
import uuid
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Awaitable, Callable, Optional


# (camera, mode) → coroutine. Pipeline calls this at lifecycle transitions;
# the MQTT bridge supplies one that publishes to haven/face/status. The HTTP
# trigger endpoint passes None (status is only meaningful for async/event-
# driven callers). Never raises into the pipeline — emit failures are logged.
StatusEmitter = Callable[[str, str], Awaitable[None]]

import cv2
import numpy as np

import config
import ha_snapshot
import matching
from evidence import Evidence, Subject, encode
from db import db
from embedder import embedder
from face_qdrant import vector_store
from models import PipelineResult
from quality import measure_face, score_face, source_box
from quality_gates import QualityLimits, rejection_reason


logger = logging.getLogger("face-recognition.pipeline")


SNAPSHOT_DIR = Path(config.SNAPSHOT_DIR)
AUTO_IMPROVE_DIR = SNAPSHOT_DIR / "auto"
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


def _save_snapshot(photo: bytes, captured_at: datetime, event_id: uuid.UUID) -> str:
    """Write the best frame to disk; return path RELATIVE to SNAPSHOT_DIR.

    Date components are taken from the UTC representation of `captured_at`
    so triggers from different timezones (e.g. HA's local TZ) all file into
    the same date dir as same-instant UTC-side detections. The DB row's
    captured_at is unaffected — TIMESTAMPTZ normalizes internally.
    """
    captured_at_utc = (
        captured_at.astimezone(timezone.utc) if captured_at.tzinfo
        else captured_at.replace(tzinfo=timezone.utc)
    )
    rel_dir = Path(captured_at_utc.strftime("%Y/%m/%d"))
    abs_dir = SNAPSHOT_DIR / rel_dir
    abs_dir.mkdir(parents=True, exist_ok=True)
    rel_path = rel_dir / f"{event_id}.jpg"
    # A repeated trigger UUID must never overwrite an earlier decision.
    try:
        with (SNAPSHOT_DIR / rel_path).open("xb") as target:
            target.write(photo)
    except FileExistsError:
        rel_path = rel_dir / f"{event_id}-{uuid.uuid4()}.jpg"
        (SNAPSHOT_DIR / rel_path).write_bytes(photo)
    return str(rel_path)


def _save_auto_improvement_image(
    photo: bytes, person_id: uuid.UUID, face_image_id: uuid.UUID
) -> Path:
    """Save the source frame as an auto-improvement face_image.

    Returns the path RELATIVE to SNAPSHOT_DIR so it can be stored in
    face_images.path and stays mount-agnostic. Stored as full frame
    (matches enrollment convention) so the rebuild-embeddings admin
    endpoint can re-run detection without depending on pre-cropped data.
    """
    person_dir = AUTO_IMPROVE_DIR / str(person_id)
    person_dir.mkdir(parents=True, exist_ok=True)
    abs_path = person_dir / f"{face_image_id}.jpg"
    abs_path.write_bytes(photo)
    return abs_path.relative_to(SNAPSHOT_DIR)


async def contribute_embedding_for_detection(
    *,
    person_id: uuid.UUID,
    detection_id: uuid.UUID,
    face,
    evidence: Evidence,
    quality: float,
    confidence: float,
    limits: QualityLimits | None,
) -> bool:
    """Check automatic learning before any gallery changes, live or on rescan.

    File → Qdrant → DB ordering, same as enrollment. FIFO cap eviction
    happens BEFORE the new write so we don't briefly exceed the cap.
    """
    if limits is not None and (not limits.automatic_learning or not limits.allows_learning(quality)):
        return False
    if quality < config.IMPROVEMENT_QUALITY_FLOOR:
        return False
    if confidence < config.IMPROVEMENT_THRESHOLD:
        return False

    current = await db.count_face_images_for_person(person_id)
    if current >= config.MAX_EMBEDDINGS_PER_PERSON:
        evicted = await db.evict_oldest_non_primary_face_image(person_id)
        if evicted is None:
            logger.warning(
                "person %s at embedding cap with no non-primary images to evict; "
                "skipping continuous improvement",
                person_id,
            )
            return False
        # Best-effort cleanup; orphans get caught by step-8 reconcile pass.
        # face_images.path is relative to SNAPSHOT_DIR (pre-normalization rows
        # may still be absolute), so resolve before unlinking — otherwise the
        # unlink hits the process CWD and silently keeps the evicted JPEG.
        evicted_path = Path(evicted["path"])
        if not evicted_path.is_absolute():
            evicted_path = SNAPSHOT_DIR / evicted_path
        try:
            evicted_path.unlink(missing_ok=True)
        except Exception as e:
            logger.warning("Failed to unlink evicted file %s: %s", evicted_path, e)
        try:
            vector_store.delete_point(str(evicted["qdrant_point_id"]))
        except Exception as e:
            logger.warning(
                "Failed to delete evicted Qdrant point %s: %s",
                evicted["qdrant_point_id"], e,
            )

    face_image_id = uuid.uuid4()
    qdrant_point_id = uuid.uuid4()

    rel_path = _save_auto_improvement_image(evidence.photo, person_id, face_image_id)
    abs_path = SNAPSHOT_DIR / rel_path

    try:
        vector_store.upsert_point(
            point_id=str(qdrant_point_id),
            vector=face.normed_embedding.tolist(),
            payload={
                "person_id": str(person_id),
                "face_image_id": str(face_image_id),
                "source": "detection_auto",
            },
        )
    except Exception as e:
        abs_path.unlink(missing_ok=True)
        logger.exception("Qdrant upsert failed during continuous improvement: %s", e)
        return False

    try:
        await db.insert_face_image_for_detection(
            face_image_id=face_image_id,
            person_id=person_id,
            path=str(rel_path),
            qdrant_point_id=qdrant_point_id,
            source="detection_auto",
            quality_score=quality,
            detection_id=detection_id,
            subject=evidence.subject.model_dump_json(),
        )
    except Exception as e:
        abs_path.unlink(missing_ok=True)
        logger.exception(
            "DB insert failed after Qdrant upsert during continuous improvement "
            "(orphan point %s): %s", qdrant_point_id, e,
        )
        return False

    logger.info(
        "Contributed new embedding for person %s (quality=%.2f, confidence=%.2f)",
        person_id, quality, confidence,
    )
    return True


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
    """Look up FOV for camera enrollment and legacy snapshots only."""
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
    *, subject: Subject | None = None,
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
) -> BestFace:
    """Check the entire burst for disagreement before ranking usable views."""
    burst = _detect_and_score_sync(frames, fov_type, camera, subject=subject)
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

    Legacy snapshots lack a region. Accept a single detection only and
    pin its region if a new reference or rescan proposal is created.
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


async def process_event(
    camera: str,
    event_id: uuid.UUID,
    captured_at: datetime,
    *,
    source_event_id: Optional[str] = None,
    status_emitter: Optional[StatusEmitter] = None,
) -> PipelineResult:
    """Run one trigger end-to-end. Capture failures raise; expected outcomes
    (no_frames, no_face, unknown, identified) all return a PipelineResult.

    `status_emitter`, if supplied, is called at lifecycle transitions:
    capturing → matching → idle. The terminal `idle` is fired in a
    `try/finally` so it always runs, even if HA capture or downstream IO
    raises. Emit failures never propagate.
    """

    async def _emit(mode: str) -> None:
        if status_emitter is None:
            return
        try:
            await status_emitter(camera, mode)
        except Exception as e:
            logger.warning("status emit (%s) failed: %s", mode, e)

    await _emit("capturing")
    try:
        # Camera metadata drives FOV-aware detection. An unregistered camera
        # falls back to 'standard' so the pipeline still works for cameras
        # the operator hasn't seeded into the cameras table yet.
        camera_meta = await db.get_camera(camera)
        fov_type = (camera_meta or {}).get("fov_type") or "standard"

        frames = await ha_snapshot.capture_burst(
            camera=camera,
            n=config.BURST_FRAMES,
            interval_ms=config.BURST_INTERVAL_MS,
        )

        if not frames:
            logger.info("event %s: no frames captured for camera %s", event_id, camera)
            return PipelineResult(
                outcome="no_frames",
                event_id=event_id,
                captured_at=captured_at,
                camera=camera,
                frames_processed=0,
                faces_kept=0,
            )

        await _emit("matching")
        # insightface inference is CPU-blocking from asyncio's perspective;
        # offload so the FastAPI event loop stays responsive.
        best = await asyncio.to_thread(select_best_face, frames, fov_type, camera)

        if best.face is None:
            logger.info(
                "event %s: %d frames, no usable subject (%s)",
                event_id, len(frames), best.rejection,
            )
            # Save the middle frame so downstream consumers (autonomy
            # watch_llm + future vision-AI gather) can attach an image to
            # any "person tripped sensor but no face matched" notification.
            # The DB row gets person_id=NULL/confidence=NULL/quality=0.0 so
            # the existing /detections endpoint can serve the snapshot.
            mid_frame = frames[len(frames) // 2]
            no_face_snapshot = _save_snapshot(encode(mid_frame), captured_at, event_id)
            no_face_detection = await db.insert_face_detection(
                event_id=event_id,
                source_event_id=source_event_id,
                outcome="uncertain" if best.rejection == "ambiguous_subject" else "no_face",
                quality_reason=best.rejection,
                camera=camera,
                captured_at=captured_at,
                person_id=None,
                confidence=None,
                quality_score=0.0,
                snapshot_path=no_face_snapshot,
            )
            return PipelineResult(
                outcome="no_face",
                event_id=event_id,
                captured_at=captured_at,
                camera=camera,
                frames_processed=len(frames),
                faces_kept=0,
                detection_id=no_face_detection["id"],
                snapshot_path=no_face_snapshot,
            )

        best_quality = best.quality
        evidence = Evidence.capture(frames[best.frame_idx], best.face, camera, fov_type, best.frame_idx)
        match = await asyncio.to_thread(matching.match_views, best.views)
        confidence = match.score
        person_id = match.person
        person_name = await db.get_person_name(person_id) if person_id else None
        if person_name is None:
            person_id = None

        snapshot_rel_path = _save_snapshot(evidence.photo, captured_at, event_id)

        # genderage submodel ships in buffalo_l and runs on every face by
        # default — these come back as estimates, not ground truth, and exist
        # only for dashboard display. Coerce age to int (insightface returns
        # numpy.int64 on some installs) so asyncpg's SMALLINT bind doesn't
        # complain.
        best_age = getattr(best.face, "age", None)
        best_sex = getattr(best.face, "sex", None)
        if best_age is not None:
            best_age = int(best_age)

        outcome = "identified" if person_id is not None else "unknown"
        # An ambiguous search is activity only. Use the existing no_face
        # topic for scene consumers without announcing a new stranger.
        unresolved = match.reason is not None or (match.person is not None and person_id is None)
        reason = match.reason or "passed_quality_floor"
        if match.reason:
            outcome = "no_face"
        elif person_id is None and best.limits and not best.limits.allows_review(best_quality):
            reason = "below_review_floor"
        detection = await db.insert_face_detection(
            event_id=event_id,
            source_event_id=source_event_id,
            outcome="uncertain" if unresolved else outcome,
            quality_reason=reason,
            camera=camera,
            captured_at=captured_at,
            person_id=person_id,
            confidence=confidence,
            quality_score=best_quality,
            snapshot_path=snapshot_rel_path,
            subject=evidence.subject.model_dump_json(),
            age=best_age,
            sex=best_sex,
        )
        detection_id: uuid.UUID = detection["id"]

        embedding_contributed = False
        if person_id is not None and confidence is not None:
            embedding_contributed = await contribute_embedding_for_detection(
                person_id=person_id,
                detection_id=detection_id,
                face=best.face,
                evidence=evidence,
                quality=best_quality,
                limits=best.limits,
                confidence=confidence,
            )

        logger.info(
            "event %s on %s: outcome=%s person=%s conf=%s quality=%.2f frames=%d kept=%d contributed=%s",
            event_id, camera, outcome, person_name,
            f"{confidence:.3f}" if confidence is not None else None,
            best_quality, len(frames), len(best.views), embedding_contributed,
        )

        return PipelineResult(
            outcome=outcome,
            event_id=event_id,
            captured_at=captured_at,
            camera=camera,
            detection_id=detection_id,
            person_id=person_id,
            person_name=person_name,
            confidence=confidence,
            quality_score=best_quality,
            snapshot_path=snapshot_rel_path,
            frames_processed=len(frames),
            faces_kept=len(best.views),
            embedding_contributed=embedding_contributed,
        )
    finally:
        await _emit("idle")
