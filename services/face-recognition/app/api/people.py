"""People and enrollment endpoints."""

import asyncio
import logging
import uuid
from pathlib import Path
from typing import Annotated

import asyncpg
import cv2
import numpy as np
from fastapi import APIRouter, File, Form, Header, HTTPException, Path as PathParam, Response, UploadFile

import bulk
import config
import curation
import gallery
import guided
import ha_snapshot
import pipeline
from db import db
from evidence import Evidence
from face_qdrant import vector_store
from models import (
    CameraEnrollmentResult,
    EnrollFromCameraRequest,
    EnrollmentResult,
    FaceImageDeleteResult,
    FaceImageOut,
    PersonCreate,
    PersonDeleteResult,
    PersonDetailOut,
    PersonOut,
    PersonUpdate,
)


logger = logging.getLogger("face-recognition.api.people")

router = APIRouter(prefix="/api/people", tags=["people"])

Phone = Annotated[uuid.UUID | None, Header(alias="X-Haven-Review-Phone")]

ENROLLMENT_DIR = Path(config.SNAPSHOT_DIR) / "enrollments"


async def _persist_enrollment(*, conn=None, **kwargs):
    if conn is not None:
        return await gallery.persist(conn=conn, directory=ENROLLMENT_DIR, **kwargs)
    async with gallery.write() as conn:
        return await gallery.persist(conn=conn, directory=ENROLLMENT_DIR, **kwargs)


@router.post("", response_model=PersonOut, status_code=201)
async def create_person(payload: PersonCreate) -> PersonOut:
    try:
        row = await db.create_person(
            name=payload.name,
            access_level=payload.access_level,
            notes=payload.notes,
        )
    except asyncpg.UniqueViolationError:
        raise HTTPException(status_code=409, detail=f"person '{payload.name}' already exists")
    return PersonOut(**row)


@router.get("", response_model=list[PersonOut])
async def list_people() -> list[PersonOut]:
    rows = await db.list_people()
    return [PersonOut(**r) for r in rows]


@router.get("/{person_id}", response_model=PersonDetailOut)
async def get_person(person_id: uuid.UUID = PathParam(...)) -> PersonDetailOut:
    person = await db.get_person(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="person not found")
    images = await db.list_face_images(person_id)
    return PersonDetailOut(
        **person,
        images=[FaceImageOut(**img) for img in images],
    )


@router.patch("/{person_id}", response_model=PersonOut)
async def update_person(
    payload: PersonUpdate,
    person_id: uuid.UUID = PathParam(...),
) -> PersonOut:
    if payload.access_level is None and payload.notes is None:
        raise HTTPException(status_code=400, detail="no fields to update")
    row = await db.update_person(
        person_id=person_id,
        access_level=payload.access_level,
        notes=payload.notes,
    )
    if row is None:
        raise HTTPException(status_code=404, detail="person not found")
    return PersonOut(**row)


@router.post("/bulk/v1/access")
async def set_access_levels(body: bulk.Access, response: Response, phone: Phone = None):
    """The access level change of the single update, for several profiles at once."""
    bulk.dashboard_only(phone)
    response.headers["Cache-Control"] = "private, no-store"
    found = await db.set_access_levels(body.ids, body.access_level)
    return dict(
        results=[dict(id=key, status="updated" if key in found else "missing") for key in body.ids],
        updated=len(found),
    )


@router.get("/{person_id}/gallery/v1")
async def gallery_summary(person_id: uuid.UUID, response: Response):
    """Private coverage and review candidates. No files, paths or embeddings."""
    response.headers["Cache-Control"] = "private, no-store"
    return await curation.summary(person_id)


@router.post("/{person_id}/gallery/v1")
async def gallery_change(person_id: uuid.UUID, payload: guided.Change, response: Response,
                         phone: uuid.UUID | None = Header(None, alias="X-Haven-Review-Phone")):
    response.headers["Cache-Control"] = "private, no-store"
    return await guided.apply(person_id, phone, payload, ENROLLMENT_DIR)


@router.post(
    "/{person_id}/images",
    response_model=EnrollmentResult,
    status_code=201,
)
async def enroll_image(
    person_id: uuid.UUID = PathParam(...),
    file: UploadFile = File(...),
    is_primary: bool = Form(False),
    source: str = Form("upload"),
    hat: Annotated[bool | None, Form()] = None,
) -> EnrollmentResult:
    person = await db.get_person(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="person not found")

    if source.startswith("detection_") or source == "guided":
        raise HTTPException(422, "Reserved detection source")
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")

    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="could not decode image")

    best = await asyncio.to_thread(
        pipeline.select_best_face, [img], pipeline.FOV_STANDARD, for_learning=True,
    )
    if best.face is None:
        raise HTTPException(status_code=422, detail="provide a clear image of just one face")

    persisted = await _persist_enrollment(
        person_id=person_id,
        evidence=Evidence.capture(img, best.face, None, pipeline.FOV_STANDARD, 0, hat=hat),
        embedding=best.face.normed_embedding,
        quality_score=best.quality,
        is_primary=is_primary,
        source=source,
    )

    return EnrollmentResult(
        id=persisted["row"]["id"],
        qdrant_point_id=persisted["qdrant_point_id"],
        quality_score=best.quality,
        faces_detected=best.faces_detected,
    )


@router.post(
    "/{person_id}/enroll-from-camera",
    response_model=CameraEnrollmentResult,
    status_code=201,
)
async def enroll_from_camera(
    payload: EnrollFromCameraRequest,
    person_id: uuid.UUID = PathParam(...),
) -> CameraEnrollmentResult:
    """Burst-capture from an HA camera and enroll the best face.

    Reuses the same burst settings as the detection pipeline (FACE_REC_BURST_*).
    Does NOT persist a face_detections row and does NOT publish MQTT — this
    is enrollment, not detection. The agent's `face_enroll_person` tool calls
    this when its `source` arg is `camera:<entity_id>`.
    """
    person = await db.get_person(person_id)
    if person is None:
        raise HTTPException(status_code=404, detail="person not found")

    try:
        frames = await ha_snapshot.capture_burst(
            camera=payload.camera,
            n=config.BURST_FRAMES,
            interval_ms=config.BURST_INTERVAL_MS,
        )
    except ha_snapshot.HASnapshotError as e:
        logger.warning("HA capture failed for camera=%s: %s", payload.camera, e)
        raise HTTPException(status_code=502, detail=f"home assistant capture failed: {e}")

    if not frames:
        raise HTTPException(status_code=502, detail="no frames captured from camera")

    # Burst frames come straight off the camera, so a panoramic camera's
    # frames need the same tiling the live pipeline applies — a single
    # full-frame pass downscales a 7680x2160 panorama ~6x at DET_SIZE and
    # finds nothing (issue #55).
    fov_type = await pipeline.resolve_fov_type(payload.camera)
    best = await asyncio.to_thread(
        pipeline.select_best_face, frames, fov_type, payload.camera, for_learning=True,
    )

    if best.face is None:
        raise HTTPException(
            status_code=422,
            detail="camera enrollment requires one clear, consistent subject",
        )

    persisted = await _persist_enrollment(
        person_id=person_id,
        evidence=Evidence.capture(
            frames[best.frame_idx], best.face, payload.camera, fov_type, best.frame_idx, hat=payload.hat,
        ),
        embedding=best.face.normed_embedding,
        quality_score=best.quality,
        is_primary=payload.is_primary,
        source="agent_enroll",
    )

    return CameraEnrollmentResult(
        id=persisted["row"]["id"],
        qdrant_point_id=persisted["qdrant_point_id"],
        quality_score=best.quality,
        frames_processed=len(frames),
        faces_kept=best.faces_kept,
    )


@router.delete("/{person_id}", response_model=PersonDeleteResult)
async def delete_person(
    person_id: uuid.UUID = PathParam(...),
) -> PersonDeleteResult:
    """Delete a person, their enrollment images, and their Qdrant points.

    Cascade order: collect file paths from face_images BEFORE deleting the
    person row (so we still have them after the FK cascade fires), then
    delete the person row, then unlink files, then drop Qdrant points by
    payload filter. Detection rows survive with person_id NULL'd
    (ON DELETE SET NULL on face_detections.person_id).

    face_images.path is stored relative to SNAPSHOT_DIR, so every path has to
    go through _resolve_face_image_path before it is unlinked — resolving
    against the process CWD silently removes nothing and leaves the person's
    biometric JPEGs on disk. images_removed counts real unlinks, not rows.
    """
    async with gallery.lock:
        images = await db.delete_person(person_id)
        guided.forget(person_id)
    if images is None:
        raise HTTPException(status_code=404, detail="person not found")

    images_removed = 0
    for img in images:
        abs_path = _resolve_face_image_path(img["path"])
        try:
            if abs_path.exists():
                abs_path.unlink()
                images_removed += 1
        except Exception as e:
            logger.warning("Failed to unlink %s during person delete: %s", abs_path, e)

    if images_removed != len(images):
        logger.warning(
            "Person %s delete: %d/%d face image files removed from disk",
            person_id, images_removed, len(images),
        )

    try:
        vector_store.delete_by_person(str(person_id))
    except Exception as e:
        # Person + files are gone; orphan points get caught by the step-8
        # rebuild-embeddings reconcile pass. Log loudly so it's noticed.
        logger.exception("Qdrant cascade-delete failed for person %s: %s", person_id, e)

    return PersonDeleteResult(
        id=person_id,
        images_removed=images_removed,
        qdrant_points_removed=len(images),
    )


@router.delete(
    "/{person_id}/images/{face_image_id}",
    response_model=FaceImageDeleteResult,
)
async def delete_face_image(
    person_id: uuid.UUID = PathParam(...),
    face_image_id: uuid.UUID = PathParam(...),
) -> FaceImageDeleteResult:
    """Delete one face_image row, its file, and its Qdrant point.

    Refuses to delete a row marked is_primary — caller should set-primary
    on a different image first so the gallery always has a primary.
    """
    await _withdraw_image(person_id, face_image_id)
    return FaceImageDeleteResult(id=face_image_id)


async def _withdraw_image(person_id: uuid.UUID, face_image_id: uuid.UUID) -> int:
    """One reference and its automatic descendants, in one transaction. Returns the photos removed."""
    async with gallery.write() as conn:
        image = await conn.fetchrow("""
            SELECT * FROM face_images WHERE id=$1 AND person_id=$2 FOR UPDATE
        """, face_image_id, person_id)
        if not image:
            raise HTTPException(404, "face image not found")
        removed = await gallery.withdraw(conn, [image], person_id, image["detection_id"])
        if image["detection_id"]:
            await conn.execute("UPDATE face_detections SET embedding_contributed=false WHERE id=$1",
                               image["detection_id"])
    return removed


@router.post("/{person_id}/images/bulk/v1/delete")
async def delete_face_images(person_id: uuid.UUID, body: bulk.Images, response: Response, phone: Phone = None):
    """Delete several references with the single delete's checks, one result each.

    `protected` is the single route's 409: the photo or one of its automatic
    descendants is the primary. `missing` covers a photo that an earlier
    item of the same request already withdrew as a descendant. `removed`
    counts those descendants too.
    """
    bulk.dashboard_only(phone)
    response.headers["Cache-Control"] = "private, no-store"
    if await db.get_person(person_id) is None:
        raise HTTPException(status_code=404, detail="person not found")
    results, removed = [], 0
    for key in body.ids:
        try:
            removed += await _withdraw_image(person_id, key)
            status = "deleted"
        except HTTPException as error:
            status = {404: "missing", 409: "protected"}.get(error.status_code, "failed")
        except Exception:
            # Earlier photos are already withdrawn. Never lose their results.
            logger.exception("Bulk gallery delete failed for one photo")
            status = "failed"
        results.append(dict(id=key, status=status))
    return dict(results=results, deleted=sum(r["status"] == "deleted" for r in results), removed=removed)


@router.post(
    "/{person_id}/images/{face_image_id}/set-primary",
    response_model=FaceImageOut,
)
async def set_primary_face_image(
    person_id: uuid.UUID = PathParam(...),
    face_image_id: uuid.UUID = PathParam(...),
) -> FaceImageOut:
    """Atomically swap the primary marker to `face_image_id`."""
    async with gallery.lock:
        row = await db.set_primary_face_image(
            person_id=person_id, face_image_id=face_image_id,
        )
    if row is None:
        raise HTTPException(status_code=404, detail="face image not found")
    return FaceImageOut(**row)


def _resolve_face_image_path(path: str) -> Path:
    """Resolve a face_images.path to an absolute filesystem path.

    Absolute paths (existing enrollment + auto-improvement rows) are returned
    as-is. Relative paths resolve under SNAPSHOT_DIR (forward-compatible with
    the step-8 path normalization that will move enrollment paths to relative).
    """
    p = Path(path)
    if p.is_absolute():
        return p
    return Path(config.SNAPSHOT_DIR) / p
