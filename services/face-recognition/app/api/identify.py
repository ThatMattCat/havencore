"""On-demand face identification.

`POST /api/identify` accepts a single image (multipart `file`), runs detect+
embed, and queries the existing Qdrant gallery for the nearest enrolled
face. Unlike the `/api/trigger` pipeline, this does not store the snapshot,
write a `face_detections` row, or publish MQTT — it is the agent's
companion-camera side-channel asking "who is this?" for one frame.

Returns 200 even when no enrolled face matches (face-not-recognized is a
normal result, not an error). The HTTP error path is reserved for upstream
problems the caller can fix (bad image, embedder not ready).
"""

import asyncio

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

import matching
import pipeline
from db import db


router = APIRouter(prefix="/api", tags=["identify"])


@router.post("/identify")
async def identify(file: UploadFile = File(...)) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")

    best = await asyncio.to_thread(pipeline.select_best_face, [img], pipeline.FOV_STANDARD)
    result = {"found": False, "face_count": best.faces_detected}
    if best.face is None:
        return result

    match = await asyncio.to_thread(matching.match_views, best.views)
    if match.score is not None:
        result["confidence"] = match.score
    if match.person is not None and await db.references_current(match.person, match.images):
        name = await db.get_person_name(match.person)
        if name is not None:
            result.update(found=True, name=name, person_id=str(match.person))
    return result
