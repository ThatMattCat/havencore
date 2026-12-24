"""Face selection for one tracked person in a recorded clip.

The camera worker follows a person through a saved clip and sends the head
region of every frame. `POST /api/track-faces/measure` finds the face in
each region and scores it on size, sharpness and how frontal it is, using
the same measurements and gates as the live pipeline. The worker keeps the
best few and sends only those to `POST /api/track-faces/identify`.

Neither route stores a picture, writes a detection row or publishes MQTT.
A region with no detectable face (the back of a head, a torso) yields no
candidate, so the worker has nothing to save for it.
"""

import asyncio
import json

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

import matching
import pipeline
from db import db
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
    # Views of one track must agree before any of them can name a person.
    if not all(matching.consistent(faces[0], other) for other in faces[1:]):
        result["reason"] = "ambiguous_subject"
        return result
    match = await asyncio.to_thread(matching.match_views, faces)
    if match.score is not None:
        result["confidence"] = match.score
    if match.reason:
        result["reason"] = match.reason
    if match.person is not None and await db.resolve_match(match) is not None:
        name = await db.get_person_name(match.person)
        if name is not None:
            result.update(found=True, name=name, person_id=str(match.person))
    return result
