"""Face selection for one tracked person in a recorded clip.

The camera worker follows a person through a saved clip and sends the head
region of every frame. `POST /api/track-faces/measure` finds the face in
each region and scores it on size, sharpness and how frontal it is, using
the same measurements and gates as the live pipeline. The worker keeps the
best few and sends only those to `POST /api/track-faces/identify`.

Neither route stores a picture, writes a detection row or publishes MQTT.
A region with no detectable face (the back of a head, a torso) yields no
candidate, so the worker has nothing to save for it.

`POST /api/track-faces/enrol` is the one writer. After a person names a
saved view on the dashboard, it adds that view to the named gallery.
"""

import asyncio
import json
import uuid
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import config
import gallery
import matching
import pipeline
from db import db
from evidence import Evidence
from embedder import embedder
from quality import FaceQuality, measure_face
from quality_gates import QualityLimits, rejection_reason


router = APIRouter(prefix="/api/track-faces", tags=["track-faces"])

MAX_FILES = 64
MAX_VIEWS = 5
# The detector loses large faces when a small head region is enlarged to fill
# its input, so use the smallest input that holds the region.
DET_SIZES = (192, 256, 320, 480, 640)
# A face that is small, turned away, cut by the region edge or without sound
# landmarks is never a candidate.
LIMITS = QualityLimits(min_width_px=48, max_pose_deg=35, match_floor=0.0, review_floor=0.0)
# A person confirmed these by eye. Soft or shadowed camera views still match
# (real views at sharpness 20 to 33 did), so only size and pose stay strict.
ENROL_LIMITS = LIMITS.model_copy(update={"min_sharpness": 15.0, "max_clipped_fraction": 0.5})
# Blur and exposure failures are still faces. The worker may fall back to
# them, flagged, when a track has nothing better.
SOFT = frozenset({
    "low_sharpness", "underexposed", "overexposed", "clipped_shadows",
    "clipped_highlights", "low_feature_contrast",
})
W_SIZE, W_SHARPNESS, W_FRONTAL, W_BRIGHTNESS = 0.30, 0.30, 0.30, 0.10
FRONTAL_SPAN_DEG = 45.0


def frontal_score(q: FaceQuality) -> float:
    """1 facing the camera, 0 in profile or beyond. The weaker cue wins."""
    angles = [a for a in (q.yaw_deg, q.pitch_deg) if a is not None]
    turned = 1.0 - min(max(map(abs, angles)) / FRONTAL_SPAN_DEG, 1.0) if angles else 0.0
    return min(turned, q.pose_symmetry or 0.0)


def rank_score(q: FaceQuality) -> float:
    return (
        W_SIZE * q.area_score
        + W_SHARPNESS * q.sharpness_score
        + W_FRONTAL * frontal_score(q)
        + W_BRIGHTNESS * q.brightness_score
    )


def _decode(raw: bytes) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR) if raw else None
    if image is None:
        raise HTTPException(status_code=400, detail="could not decode image")
    return image


def det_size(image: np.ndarray) -> int:
    longest = max(image.shape[:2])
    return next((size for size in DET_SIZES if size >= longest), DET_SIZES[-1])


def _subject(faces, width: int, height: int):
    """The face nearest the top centre, where the worker places the head."""
    def distance(face):
        x1, y1, x2, y2 = face.bbox[:4]
        return abs((x1 + x2) / 2 - width / 2) / width + abs((y1 + y2) / 2 - height * 0.35) / height
    return min(faces, key=distance)


def _measure(image: np.ndarray) -> dict:
    faces = embedder.analyse(image, det_size(image))
    if not faces:
        return {"faces": 0}
    height, width = image.shape[:2]
    face = _subject(faces, width, height)
    q = measure_face(image, face)
    reason = rejection_reason(image, face, q, LIMITS, 0.0)
    row = {
        "faces": len(faces),
        "box": [round(float(v), 1) for v in face.bbox[:4]],
        "reason": reason,
        "usable": reason is None or reason in SOFT,
        "score": round(rank_score(q), 4),
        "width": q.crop_width_px,
        "detector": q.detector_confidence,
        "sharpness": None if q.laplacian_variance is None else round(q.laplacian_variance, 1),
        "frontal": round(frontal_score(q), 3),
    }
    for key, value in (("yaw", q.yaw_deg), ("pitch", q.pitch_deg), ("roll", q.roll_deg)):
        if value is not None:
            row[key] = round(value, 1)
    return row


@router.post("/measure")
async def measure(files: list[UploadFile] = File(...)) -> dict:
    if len(files) > MAX_FILES:
        raise HTTPException(status_code=413, detail=f"at most {MAX_FILES} regions")
    images = [_decode(await f.read()) for f in files]
    return {"results": await asyncio.to_thread(lambda: [_measure(i) for i in images])}


def _embed(image: np.ndarray, box) -> object | None:
    """Embed the measured face again. Never substitute a neighbour."""
    found = [f for f in embedder.analyse(image, det_size(image), embed=True)
             if pipeline._iou(f.bbox, box) >= 0.5 and matching.valid_embedding(f)]
    return found[0] if len(found) == 1 else None


@router.post("/identify")
async def identify(files: list[UploadFile] = File(...), boxes: str = Form(...)) -> dict:
    try:
        regions = json.loads(boxes)
        assert len(regions) == len(files) and all(len(b) == 4 for b in regions)
        regions = [[float(v) for v in b] for b in regions]
    except (ValueError, TypeError, AssertionError):
        raise HTTPException(status_code=400, detail="boxes must match files") from None
    if len(files) > MAX_VIEWS:
        raise HTTPException(status_code=413, detail=f"at most {MAX_VIEWS} views")
    images = [_decode(await f.read()) for f in files]

    views = await asyncio.to_thread(
        lambda: [_embed(image, box) for image, box in zip(images, regions)]
    )
    used = [i for i, view in enumerate(views) if view is not None]
    result = {"found": False, "views": used}
    faces = [views[i] for i in used]
    if not faces:
        result["reason"] = "not_detected"
        return result
    # How each view scores alone and how alike the views are, for review.
    alone = await asyncio.to_thread(lambda: [matching.match_views([f]) for f in faces])
    scores = iter(None if m.score is None else round(m.score, 3) for m in alone)
    result["view_scores"] = [next(scores) if view is not None else None for view in views]
    if len(faces) > 1:
        result["agreement"] = round(min(
            float(np.dot(a.normed_embedding, b.normed_embedding))
            for i, a in enumerate(faces) for b in faces[i + 1:]
        ), 3)
    # Each view votes on its own. A view that matches nobody (a turned head,
    # a soft frame) does not veto the others, but two different names do.
    named = [m for m in alone if m.person is not None and m.score is not None]
    if len({m.person for m in named}) > 1:
        result["reason"] = "conflicting_views"
        return result
    if not named:
        best = max((m.score for m in alone if m.score is not None), default=None)
        if best is not None:
            result["confidence"] = best
        return result
    named.sort(key=lambda m: m.score, reverse=True)
    result["votes"] = len(named)
    # Two agreeing views need only pass the usual threshold each. One view
    # alone has to be a clearly stronger match.
    if len(named) == 1:
        result["confidence"] = named[0].score
        if named[0].score < SINGLE_VIEW_MIN:
            result["reason"] = "single_weak_view"
            return result
    else:
        result["confidence"] = named[1].score
    match = named[0]
    if await db.resolve_match(match) is not None:
        name = await db.get_person_name(match.person)
        if name is not None:
            result.update(found=True, name=name, person_id=str(match.person))
    return result


# A lone matching view must beat the match threshold by this margin.
SINGLE_VIEW_MIN = config.MATCH_THRESHOLD + 0.10

ENROL_SOURCE = "camera_event"
# Gallery pictures are found again later at the standard detector size.
# Small head regions are placed on a plain canvas, never enlarged.
ENROL_CANVAS = 640
ENROL_REASONS = {
    "not_detected": "the standard detector cannot find it again (too small or soft)",
    "more_than_one_face": "more than one face in the picture",
}


def _canvas(image: np.ndarray, box: list[float]) -> tuple[np.ndarray, list[float]]:
    height, width = image.shape[:2]
    side_w, side_h = max(width, ENROL_CANVAS), max(height, ENROL_CANVAS)
    if (side_w, side_h) == (width, height):
        return image, box
    x, y = (side_w - width) // 2, (side_h - height) // 2
    frame = np.zeros((side_h, side_w, 3), np.uint8)
    frame[y:y + height, x:x + width] = image
    return frame, [box[0] + x, box[1] + y, box[2] + x, box[3] + y]


def _reference(image: np.ndarray, box: list[float]):
    """The named face as the gallery will find it again, or why not."""
    frame, box = _canvas(image, box)
    faces = pipeline.detect_faces_for_fov(frame, pipeline.FOV_STANDARD)
    if len(faces) > 1:
        return frame, None, None, "more_than_one_face"
    faces = [f for f in faces if pipeline._iou(f.bbox, box) >= 0.5]
    if not faces:
        return frame, None, None, "not_detected"
    face = faces[0]
    q = measure_face(frame, face)
    reason = rejection_reason(frame, face, q, ENROL_LIMITS, 0.0)
    if reason is None and not matching.valid_embedding(face):
        reason = "invalid_embedding"
    return frame, face, q, reason


@router.post("/enrol")
async def enrol(
    file: UploadFile = File(...),
    box: str = Form(...),
    person_id: uuid.UUID | None = Form(None),
    check_only: bool = Form(False),
) -> dict:
    """Add one reviewed track view to a person's gallery.

    `check_only` runs the same detection and quality checks and stores nothing.
    """
    try:
        region = [float(v) for v in json.loads(box)]
        assert len(region) == 4
    except (ValueError, TypeError, AssertionError):
        raise HTTPException(status_code=400, detail="box must be four numbers") from None
    if person_id is None and not check_only:
        raise HTTPException(status_code=400, detail="person_id is required")
    person = None
    if person_id is not None:
        person = await db.get_person(person_id)
        if person is None:
            raise HTTPException(status_code=404, detail="person not found")
    image = _decode(await file.read())
    frame, face, q, reason = await asyncio.to_thread(_reference, image, region)
    if reason is not None:
        told = ENROL_REASONS.get(reason, reason.replace("_", " "))
        if q is not None and reason == "low_sharpness":
            told += f" ({q.laplacian_variance:.0f}, needs {ENROL_LIMITS.min_sharpness:.0f})"
        elif q is not None and reason.startswith("clipped"):
            worst = max(q.dark_fraction, q.bright_fraction)
            told += f" ({worst:.0%} of the face, limit {ENROL_LIMITS.max_clipped_fraction:.0%})"
        raise HTTPException(status_code=422, detail=f"Face not accepted for the gallery: {told}")
    result = {
        "accepted": True,
        "stored": False,
        "quality_score": round(float(q.score), 4),
        "width": q.crop_width_px,
    }
    if check_only:
        return result
    first = not await db.list_face_images(person_id)
    async with gallery.write() as conn:
        saved = await gallery.persist(
            conn=conn,
            directory=Path(config.SNAPSHOT_DIR) / "enrollments",
            person_id=person_id,
            evidence=Evidence.capture(frame, face, None, pipeline.FOV_STANDARD, 0),
            embedding=face.normed_embedding,
            quality_score=float(q.score),
            is_primary=first,
            source=ENROL_SOURCE,
        )
    result.update(stored=True, id=str(saved["row"]["id"]), name=person["name"])
    return result
