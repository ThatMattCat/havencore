"""Per-event detection pipeline.

  burst capture → detect+embed each frame → quality-score each face
  → drop anything below QUALITY_FLOOR → keep top-K by quality across all
  frames → mean of L2-normalized embeddings (re-normalized) → Qdrant knn
  → identified vs unknown decision → persist (snapshot + face_detections row)
  → continuous-improvement (3 gates + FIFO eviction) when identified.

Decoupled from FastAPI and MQTT so the same `process_event` is used by both
the manual /api/trigger endpoint (step 4) and the MQTT bridge (step 5).

v1 limitation (carried over from the design doc): if multiple distinct
people appear in a single event, mean-embedding the top-K faces produces a
nonsense identity. Disambiguating is explicitly v2 — see
"Out of scope for v1" in the plan.
"""

import asyncio
import logging
import uuid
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
from db import db
from embedder import embedder
from face_qdrant import vector_store
from models import PipelineResult
from quality import score_face


logger = logging.getLogger("face-recognition.pipeline")


SNAPSHOT_DIR = Path(config.SNAPSHOT_DIR)
AUTO_IMPROVE_DIR = SNAPSHOT_DIR / "auto"
TOP_K_FACES = 3

# Panoramic-tiling params. Each tile extends 5% past the midpoint, so the
# seam zone [0.45W, 0.55W] (10% of the frame width) appears in BOTH tiles.
# Faces straddling the stitch line get caught in at least one tile fully;
# duplicates in the overlap dedupe by IoU > 0.5 (higher det_score wins).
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


def _select_top_k(candidates: list[_Candidate], k: int) -> list[_Candidate]:
    return sorted(candidates, key=lambda c: c.quality, reverse=True)[:k]


def _mean_normalized_embedding(candidates: list[_Candidate]) -> np.ndarray:
    stacked = np.stack([c.face.normed_embedding for c in candidates], axis=0)
    mean = np.mean(stacked, axis=0)
    norm = float(np.linalg.norm(mean))
    if norm <= 1e-8:
        # Degenerate (vectors canceled) — fall back to the single best face's embedding.
        return candidates[0].face.normed_embedding
    return mean / norm


def _save_snapshot(frame: np.ndarray, captured_at: datetime, event_id: uuid.UUID) -> str:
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
    abs_path = SNAPSHOT_DIR / rel_path
    if not cv2.imwrite(str(abs_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"failed to write snapshot to {abs_path}")
    return str(rel_path)


def _save_auto_improvement_image(
    frame: np.ndarray, person_id: uuid.UUID, face_image_id: uuid.UUID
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
    if not cv2.imwrite(str(abs_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
        raise RuntimeError(f"failed to write auto-improvement image to {abs_path}")
    return abs_path.relative_to(SNAPSHOT_DIR)


async def _maybe_contribute_embedding(
    *,
    person_id: uuid.UUID,
    detection_id: uuid.UUID,
    best_candidate: _Candidate,
    best_frame: np.ndarray,
    best_quality: float,
    confidence: float,
) -> bool:
    """Run the three continuous-improvement gates; return True if a new
    embedding was added for this person.

    File → Qdrant → DB ordering, same as enrollment. FIFO cap eviction
    happens BEFORE the new write so we don't briefly exceed the cap.
    """
    if best_quality < config.IMPROVEMENT_QUALITY_FLOOR:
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

    rel_path = _save_auto_improvement_image(best_frame, person_id, face_image_id)
    abs_path = SNAPSHOT_DIR / rel_path

    try:
        vector_store.upsert_point(
            point_id=str(qdrant_point_id),
            vector=best_candidate.face.normed_embedding.tolist(),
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
            quality_score=best_quality,
            detection_id=detection_id,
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
        person_id, best_quality, confidence,
    )
    return True


async def contribute_embedding_for_detection(
    *,
    person_id: uuid.UUID,
    detection_id: uuid.UUID,
    face,
    frame: np.ndarray,
    quality: float,
    confidence: float,
) -> bool:
    """Public wrapper for backfill jobs (rescan-unknowns) — applies the same
    IMPROVEMENT_QUALITY_FLOOR / IMPROVEMENT_THRESHOLD gates the live pipeline
    uses, with FIFO eviction and file/Qdrant/DB ordering identical to the
    live path. Keeps `_Candidate` private to this module.
    """
    candidate = _Candidate(frame_idx=0, face=face, quality=quality)
    return await _maybe_contribute_embedding(
        person_id=person_id,
        detection_id=detection_id,
        best_candidate=candidate,
        best_frame=frame,
        best_quality=quality,
        confidence=confidence,
    )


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

    combined = left_faces + right_faces
    if len(combined) <= 1:
        return combined

    # Higher det_score wins on overlap conflicts. Iteration order (sorted
    # desc) means the first instance kept is always the best.
    keep: list = []
    for f in sorted(combined, key=lambda x: float(x.det_score), reverse=True):
        if any(_iou(f.bbox, k.bbox) > _PANO_DEDUP_IOU for k in keep):
            continue
        keep.append(f)
    return keep


FOV_STANDARD = "standard"
FOV_PANORAMIC = "panoramic_dual_lens"


async def resolve_fov_type(camera: Optional[str]) -> str:
    """Resolve a camera entity_id to its `cameras.fov_type`.

    Every re-embed path (confirm, rescan, enroll-from-camera) has to make the
    same tile-or-not decision the live pipeline made, and they all only have
    the camera entity_id to go on.

    Falls back to `'standard'` whenever the camera can't be resolved —
    unregistered entity, a detection whose camera row was deleted, a NULL
    camera, or a transient DB failure. That mirrors `process_event`'s own
    fallback, so a re-embed reproduces the detection mode that produced the
    row in the first place instead of silently switching strategies. DB
    errors are swallowed rather than raised: a failed camera lookup must not
    turn an operator's confirm into a 500.
    """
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
    """Result of a FOV-aware best-face search over one or more frames.

    `face is None` means nothing cleared QUALITY_FLOOR; `quality` stays -1.0
    and `frame_idx` -1 in that case (the sentinels every existing call site
    already expects).
    """
    face: Optional[object]
    quality: float
    frame_idx: int
    faces_detected: int
    faces_kept: int


def select_best_face(
    frames: list[np.ndarray], fov_type: Optional[str]
) -> BestFace:
    """Highest-quality face across `frames`, using FOV-aware detection.

    Shared by the confirm, rescan/rebuild and enroll-from-camera re-embed
    paths — a burst is just `frames` with more than one entry, and a single
    saved snapshot is a one-element list. Quality scoring runs against the
    full frame regardless of tiling, exactly as `_detect_and_score_sync`
    does, so `quality.score_face`'s area weighting keeps the same
    denominator the live pipeline used.

    Synchronous so callers can offload it with `asyncio.to_thread`
    (insightface inference is CPU/CUDA-blocking).
    """
    best_face = None
    best_quality = -1.0
    best_frame_idx = -1
    faces_detected = 0
    faces_kept = 0
    for idx, frame in enumerate(frames):
        faces = detect_faces_for_fov(frame, fov_type)
        faces_detected += len(faces)
        for face in faces:
            q = score_face(frame, face)
            if q < config.QUALITY_FLOOR:
                continue
            faces_kept += 1
            if q > best_quality:
                best_quality = q
                best_face = face
                best_frame_idx = idx
    return BestFace(
        face=best_face,
        quality=best_quality,
        frame_idx=best_frame_idx,
        faces_detected=faces_detected,
        faces_kept=faces_kept,
    )


def _detect_and_score_sync(
    frames: list[np.ndarray], fov_type: str
) -> tuple[list[_Candidate], int]:
    """Return candidates above the floor and the count before filtering.

    For ``fov_type='panoramic_dual_lens'``, each frame is split into two
    horizontally overlapping halves and detection runs per tile, with
    bboxes translated back to full-frame coords and overlap-dedup'd. Quality
    scoring runs on the full frame regardless, so quality.score_face's area
    weighting reflects "face vs full panoramic frame" — same denominator as
    the snapshot the operator sees in the dashboard.

    Wrapped sync so the caller can offload it to a thread (insightface
    inference is blocking C/CUDA work).
    """
    candidates: list[_Candidate] = []
    detected = 0
    for idx, frame in enumerate(frames):
        faces = detect_faces_for_fov(frame, fov_type)
        detected += len(faces)
        for face in faces:
            q = score_face(frame, face)
            if q >= config.QUALITY_FLOOR:
                candidates.append(_Candidate(frame_idx=idx, face=face, quality=q))
    return candidates, detected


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
        candidates, detected = await asyncio.to_thread(
            _detect_and_score_sync, frames, fov_type
        )

        if not candidates:
            logger.info(
                "event %s: %d frames, no face cleared quality floor",
                event_id, len(frames),
            )
            # Save the middle frame so downstream consumers (autonomy
            # watch_llm + future vision-AI gather) can attach an image to
            # any "person tripped sensor but no face matched" notification.
            # The DB row gets person_id=NULL/confidence=NULL/quality=0.0 so
            # the existing /detections endpoint can serve the snapshot.
            mid_frame = frames[len(frames) // 2]
            no_face_snapshot = _save_snapshot(mid_frame, captured_at, event_id)
            no_face_detection = await db.insert_face_detection(
                event_id=event_id,
                source_event_id=source_event_id,
                outcome="no_face",
                quality_reason="below_quality_floor" if detected else "not_detected",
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

        top = _select_top_k(candidates, TOP_K_FACES)
        best = top[0]
        best_frame = frames[best.frame_idx]
        best_quality = best.quality
        mean_emb = _mean_normalized_embedding(top)

        # Qdrant cosine score == cosine similarity for unit vectors.
        # Plan threshold "cosine distance < MATCH_THRESHOLD" is equivalent at the
        # 0.5 boundary; we treat MATCH_THRESHOLD as a similarity floor to keep
        # the comparison direction obvious.
        hits = vector_store.query(mean_emb, limit=3)
        person_id: Optional[uuid.UUID] = None
        person_name: Optional[str] = None
        confidence: Optional[float] = None

        if hits:
            top_hit = hits[0]
            confidence = float(top_hit.score)
            if confidence > config.MATCH_THRESHOLD:
                payload = top_hit.payload or {}
                raw_pid = payload.get("person_id")
                if raw_pid:
                    try:
                        person_id = uuid.UUID(raw_pid)
                    except (ValueError, TypeError, AttributeError):
                        logger.warning(
                            "Qdrant payload has invalid person_id=%r on point %s",
                            raw_pid, top_hit.id,
                        )
                        person_id = None
                if person_id is not None:
                    person_name = await db.get_person_name(person_id)
                    if person_name is None:
                        # Qdrant has the point but Postgres lost the person —
                        # treat as unknown rather than returning a stale id.
                        logger.warning(
                            "Qdrant point %s references unknown person_id %s; "
                            "treating event as unknown",
                            top_hit.id, person_id,
                        )
                        person_id = None

        snapshot_rel_path = _save_snapshot(best_frame, captured_at, event_id)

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
        # Keep the legacy result on HTTP and MQTT. A strong hit without a
        # resolvable profile is unsafe to treat as a new face for review.
        unresolved = (
            person_id is None and confidence is not None
            and confidence > config.MATCH_THRESHOLD
        )
        detection = await db.insert_face_detection(
            event_id=event_id,
            source_event_id=source_event_id,
            outcome="uncertain" if unresolved else outcome,
            quality_reason="passed_quality_floor",
            camera=camera,
            captured_at=captured_at,
            person_id=person_id,
            confidence=confidence,
            quality_score=best_quality,
            snapshot_path=snapshot_rel_path,
            age=best_age,
            sex=best_sex,
        )
        detection_id: uuid.UUID = detection["id"]

        embedding_contributed = False
        if person_id is not None and confidence is not None:
            embedding_contributed = await _maybe_contribute_embedding(
                person_id=person_id,
                detection_id=detection_id,
                best_candidate=best,
                best_frame=best_frame,
                best_quality=best_quality,
                confidence=confidence,
            )

        logger.info(
            "event %s on %s: outcome=%s person=%s conf=%s quality=%.2f frames=%d kept=%d contributed=%s",
            event_id, camera, outcome, person_name,
            f"{confidence:.3f}" if confidence is not None else None,
            best_quality, len(frames), len(top), embedding_contributed,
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
            faces_kept=len(top),
            embedding_contributed=embedding_contributed,
        )
    finally:
        await _emit("idle")
