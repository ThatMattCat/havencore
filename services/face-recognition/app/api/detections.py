"""Detection-side endpoints.

`POST /api/trigger` runs the full pipeline once on demand for a given HA
camera entity. `GET /api/detections` surfaces the persisted history with
filters used by the agent's `face_who_is_at` / `face_recent_visitors` tools
and the SvelteKit `/people/detections` + `/people/unknowns` routes.
"""

import asyncio
import logging
import uuid
from datetime import datetime, timezone
from typing import Optional

from fastapi import APIRouter, Body, HTTPException, Path as PathParam, Query
from fastapi.responses import Response

import pipeline
import snapshots
from api.people import _persist_enrollment
from db import db
from ha_snapshot import HASnapshotError
from models import (
    BulkDeleteResult,
    BulkDeleteUnknownsRequest,
    ConfirmDetectionRequest,
    ConfirmDetectionResult,
    DetectionOut,
    PipelineResult,
)


logger = logging.getLogger("face-recognition.api.detections")

router = APIRouter(prefix="/api", tags=["detections"])


REVIEW_STATES = ("auto", "confirmed", "rejected", "pending")


@router.post("/trigger", response_model=PipelineResult)
async def trigger(
    camera: str = Query(..., description="HA camera entity_id (e.g. front_door)"),
) -> PipelineResult:
    event_id = uuid.uuid4()
    captured_at = datetime.now(timezone.utc)
    try:
        return await pipeline.process_event(camera, event_id, captured_at)
    except HASnapshotError as e:
        # Auth / wrong entity / network — caller can fix and retry.
        logger.warning("HA capture failed for camera=%s: %s", camera, e)
        raise HTTPException(status_code=502, detail=f"home assistant capture failed: {e}")


@router.get("/detections", response_model=list[DetectionOut])
async def list_detections(
    camera: Optional[str] = Query(None, description="Filter by HA camera entity_id"),
    since_seconds_ago: Optional[int] = Query(
        None, ge=1, description="Only detections within the last N seconds"
    ),
    person_id: Optional[uuid.UUID] = Query(None, description="Filter to one person"),
    review_state: Optional[str] = Query(
        None, description="Filter by review_state: auto|confirmed|rejected|pending"
    ),
    unknowns_only: bool = Query(
        False,
        description="Only open reviews with available evidence",
    ),
    limit: int = Query(20, ge=1, le=200),
    visitors_only: bool = False,
) -> list[DetectionOut]:
    if review_state is not None and review_state not in REVIEW_STATES:
        raise HTTPException(
            status_code=400,
            detail=f"review_state must be one of {REVIEW_STATES}",
        )
    rows = await db.list_detections(
        camera=camera,
        since_seconds_ago=since_seconds_ago,
        person_id=person_id,
        limit=limit,
        review_state=review_state,
        unknowns_only=unknowns_only,
        visitors_only=visitors_only,
    )
    return [DetectionOut(**r) for r in rows]


@router.post("/detections/availability")
async def availability(ids: list[uuid.UUID] = Body(..., min_length=1, max_length=200)) -> dict[uuid.UUID, bool]:
    """Private batch lookup for the agent. Only available IDs are returned."""
    return await db.available_detections(ids)


async def _with_photo(detection_id: uuid.UUID, *, review: bool) -> dict:
    detection = await db.get_detection(detection_id)
    if detection is None:
        raise HTTPException(status_code=404, detail="detection not found")
    if not detection["snapshot_available"]:
        raise HTTPException(status_code=410, detail="snapshot unavailable")
    if review and not detection["review_eligible"]:
        raise HTTPException(status_code=409, detail="detection is not open for review")
    return detection


@router.get("/detections/{detection_id}/snapshot")
async def stream_detection_snapshot(detection_id: uuid.UUID = PathParam(...)):
    detection = await _with_photo(detection_id, review=False)
    return Response(await _read_photo(detection), media_type="image/jpeg")


async def _read_photo(detection):
    photo = await asyncio.to_thread(snapshots.read, detection)
    if photo is None:
        raise HTTPException(status_code=410, detail="snapshot unavailable")
    return photo


@router.post(
    "/detections/{detection_id}/confirm",
    response_model=ConfirmDetectionResult,
)
async def confirm_detection(
    payload: ConfirmDetectionRequest,
    detection_id: uuid.UUID = PathParam(...),
) -> ConfirmDetectionResult:
    """Confirm a reviewable face, contributing a reference if re-detection succeeds."""
    if (payload.person_id is None) == (payload.name is None):
        raise HTTPException(
            status_code=400,
            detail="exactly one of person_id or name is required",
        )

    detection = await _with_photo(detection_id, review=True)
    path = detection["snapshot_path"]
    photo = await _read_photo(detection)
    try:
        best, evidence = await pipeline.select_saved_face(detection, photo)
    except ValueError:
        raise HTTPException(status_code=422, detail="snapshot could not be verified")
    if best.rejection in {"subject_changed", "ambiguous_subject", "not_detected"}:
        raise HTTPException(status_code=409, detail="cannot verify a single subject")
    contribute = best.can_learn_from_snapshot(detection.get("quality_score"))

    # Inference can take long enough for the photo or review to disappear.
    # Claim before enrollment. Roll back any new profile on a stale claim.
    if await _read_photo(detection) != photo:
        raise HTTPException(status_code=409, detail="snapshot changed")
    async with db.pool.acquire() as conn, conn.transaction():
        person = await db.review_person(conn, payload.person_id, payload.name)
        if person is None:
            raise HTTPException(status_code=404, detail="person not found")
        updated = await db.confirm_detection(
            detection_id=detection_id, person_id=person["id"],
            embedding_contributed=contribute, snapshot_path=path, conn=conn,
            expected_version=detection.get("detection_version"),
            subject=evidence.subject.model_dump_json() if evidence else None,
        )
        if updated is None:
            raise HTTPException(status_code=409, detail="detection is no longer reviewable")
        if contribute:
            await _persist_enrollment(
                person_id=person["id"],
                detection_id=detection_id,
                evidence=evidence,
                embedding=best.face.normed_embedding,
                quality_score=best.quality,
                is_primary=False,
                source="detection_confirmed",
                conn=conn,
            )

    return ConfirmDetectionResult(
        detection_id=detection_id,
        person_id=person["id"],
        person_name=person["name"],
        embedding_contributed=contribute,
        quality_score=best.quality if contribute else None,
        faces_detected=best.faces_detected,
    )


@router.post("/detections/bulk-delete", response_model=BulkDeleteResult)
async def bulk_delete_unknowns(payload: BulkDeleteUnknownsRequest) -> BulkDeleteResult:
    """Mass-delete unknown detections (file + DB row) by scope.

    Mirrors the retention sweeper's list → unlink → batch-delete pattern
    (`app/retention.py`): file unlinks are best-effort and counted; the DB
    DELETE is the source of truth. Caller surfaces the totals.
    """
    rows = await db.list_unknown_detection_paths(
        only_rejected=(payload.scope == "rejected"),
    )
    if not rows:
        return BulkDeleteResult(rows_deleted=0, files_unlinked=0, scope=payload.scope)

    files_unlinked = 0
    ids: list[uuid.UUID] = []
    for row in rows:
        ids.append(row["id"])
        abs_path = snapshots.resolve(row["snapshot_path"])
        try:
            if abs_path.exists():
                abs_path.unlink()
                files_unlinked += 1
        except Exception as e:
            logger.warning(
                "bulk-delete: failed to unlink %s for detection %s: %s",
                abs_path, row["id"], e,
            )

    rows_deleted = await db.delete_detections_by_ids(ids)
    logger.info(
        "bulk-delete scope=%s: %d rows deleted, %d files unlinked",
        payload.scope, rows_deleted, files_unlinked,
    )
    return BulkDeleteResult(
        rows_deleted=rows_deleted,
        files_unlinked=files_unlinked,
        scope=payload.scope,
    )


@router.post("/detections/{detection_id}/reject", response_model=DetectionOut)
async def reject_detection(
    detection_id: uuid.UUID = PathParam(...),
) -> DetectionOut:
    """Mark an unknown detection rejected so it stops appearing in the queue.

    Doesn't touch person_id or the snapshot file — retention sweeps still
    age it out per RETENTION_UNKNOWN_DAYS.
    """
    detection = await _with_photo(detection_id, review=True)
    if not await db.reject_detection(detection_id, snapshot_path=detection["snapshot_path"]):
        raise HTTPException(status_code=409, detail="detection is no longer reviewable")
    return DetectionOut(**dict(detection, review_state="rejected", review_eligible=False))
