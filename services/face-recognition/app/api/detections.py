"""Detection-side endpoints.

`POST /api/trigger` runs the full pipeline once on demand for a given HA
camera entity. `GET /api/detections` surfaces the persisted history with
filters used by the agent's `face_who_is_at` / `face_recent_visitors` tools
and the SvelteKit `/people/detections` + `/people/unknowns` routes.
"""

import asyncio
import base64
import logging
import uuid
from datetime import datetime, timezone
from typing import Annotated, Optional

from fastapi import APIRouter, Body, Depends, Header, HTTPException, Path as PathParam, Query
from fastapi.responses import Response

import bulk
import gallery
import pipeline
import review
import review_groups
import snapshots
from api.people import _persist_enrollment
from db import History, db
from ha_snapshot import HASnapshotError
from models import (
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


OUTCOMES = ("identified", "unknown", "no_face", "uncertain")
# Keys and row versions only. A selection past this size is narrowed first.
MAX_MATCHING = 5000


def _history(camera, since_seconds_ago, person_id, review_state, linked=None, outcome=None,
             captured_after=None, captured_before=None, min_quality=None, below_quality=None) -> History:
    """Refuse a filter that cannot be honored before any row is read."""
    if review_state is not None and review_state not in REVIEW_STATES:
        raise HTTPException(
            status_code=400,
            detail=f"review_state must be one of {REVIEW_STATES}",
        )
    if outcome is not None and outcome not in OUTCOMES:
        raise HTTPException(status_code=400, detail=f"outcome must be one of {OUTCOMES}")
    if any(moment is not None and moment.tzinfo is None for moment in (captured_after, captured_before)):
        raise HTTPException(status_code=400, detail="capture times need a UTC offset")
    if captured_after is not None and captured_before is not None and captured_after >= captured_before:
        raise HTTPException(status_code=400, detail="captured_after must be before captured_before")
    if min_quality is not None and below_quality is not None and min_quality >= below_quality:
        raise HTTPException(status_code=400, detail="min_quality must be less than below_quality")
    return History(camera, since_seconds_ago, person_id, review_state, linked, outcome,
                   captured_after, captured_before, min_quality, below_quality)


Linked = Annotated[Optional[bool], Query(description="true for events with a profile, false for those without")]
Outcome = Annotated[Optional[str], Query(description="identified|unknown|no_face|uncertain")]
Moment = Annotated[Optional[datetime], Query(description="ISO 8601 capture time with a UTC offset")]
Quality = Annotated[Optional[float], Query(ge=0, le=1)]


def history_filter(
    camera: Optional[str] = Query(None),
    since_seconds_ago: Optional[int] = Query(None, ge=1),
    person_id: Optional[uuid.UUID] = Query(None),
    review_state: Optional[str] = Query(None),
    linked: Linked = None,
    outcome: Outcome = None,
    captured_after: Moment = None,
    captured_before: Moment = None,
    min_quality: Quality = None,
    below_quality: Quality = None,
) -> History:
    return _history(camera, since_seconds_ago, person_id, review_state, linked, outcome,
                    captured_after, captured_before, min_quality, below_quality)


def _after(cursor: str) -> tuple[datetime, uuid.UUID]:
    """The opaque cursor is the capture time and ID of the last row already sent."""
    try:
        moment, key = base64.urlsafe_b64decode(cursor.encode()).decode().split("|")
        moment = datetime.fromisoformat(moment)
        if moment.tzinfo is None:
            raise ValueError
        return moment, uuid.UUID(key)
    except ValueError:
        raise HTTPException(status_code=400, detail="invalid cursor")


def _cursor(row) -> str:
    return base64.urlsafe_b64encode(f"{row['captured_at'].isoformat()}|{row['id']}".encode()).decode()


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
    linked: Linked = None,
    outcome: Outcome = None,
    captured_after: Moment = None,
    captured_before: Moment = None,
    min_quality: Quality = None,
    below_quality: Quality = None,
    cursor: Annotated[Optional[str], Query(max_length=200, description="X-Next-Cursor of the previous page")] = None,
    response: Response = None,
) -> list[DetectionOut]:
    """The body stays a plain list for older readers.

    The full history also reports `X-Total-Count` for the filters and
    `X-Next-Cursor` while older rows remain. The review and visitor
    filters skip rows by photo availability, so they have neither.
    """
    history = _history(camera, since_seconds_ago, person_id, review_state, linked, outcome,
                       captured_after, captured_before, min_quality, below_quality)
    if unknowns_only or visitors_only:
        if cursor is not None:
            raise HTTPException(status_code=400, detail="cursor applies to the full history only")
        rows = await db.list_detections(
            None, None, None, limit,
            unknowns_only=unknowns_only, visitors_only=visitors_only, history=history,
        )
    else:
        rows, total, more = await db.page_detections(history, limit, _after(cursor) if cursor else None)
        if response is not None:
            response.headers["X-Total-Count"] = str(total)
            if more:
                response.headers["X-Next-Cursor"] = _cursor(rows[-1])
    return [DetectionOut(**r) for r in rows]


@router.get("/detections/matching/v1")
async def matching_detections(
    response: Response,
    history: History = Depends(history_filter),
    limit: int = Query(MAX_MATCHING, ge=1, le=MAX_MATCHING),
):
    """Every row the history filters match, as keys and row versions for a selection."""
    response.headers["Cache-Control"] = "private, no-store"
    rows, total = await db.matching_detections(history, limit)
    return dict(total=total, truncated=total > len(rows), items=rows)


@router.get("/detections/facets/v1")
async def detection_facets(response: Response, history: History = Depends(history_filter)):
    """Counts for filter choices. Without filters they cover all stored history."""
    response.headers["Cache-Control"] = "private, no-store"
    return await db.detection_facets(history)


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


Phone = Annotated[uuid.UUID | None, Header(alias="X-Haven-Review-Phone")]


@router.get("/detections/{detection_id}/review/v2")
async def preview_review(detection_id: uuid.UUID, response: Response, phone: Phone = None):
    response.headers["Cache-Control"] = "private, no-store"
    await review.check_phone(db.pool, phone)
    return await review.preview(detection_id)


@router.post("/detections/{detection_id}/review/v2")
async def apply_review(detection_id: uuid.UUID, payload: review.Action, response: Response,
                       phone: Phone = None):
    response.headers["Cache-Control"] = "private, no-store"
    return await review.apply(detection_id, payload, phone)


@router.post(
    "/detections/{detection_id}/confirm",
    response_model=ConfirmDetectionResult,
)
async def confirm_detection(
    payload: ConfirmDetectionRequest,
    detection_id: uuid.UUID = PathParam(...),
    phone: Phone = None,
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
    async with gallery.write() as conn:
        current = await db.lock_detection(conn, detection_id)
        if not current or current["detection_version"] != detection["detection_version"]:
            review.conflict()
        await review.check_phone(conn, phone)
        if await _read_photo(current) != photo:
            review.conflict()
        person = await db.review_person(conn, payload.person_id, payload.name, create_only=bool(phone))
        if person is None:
            raise HTTPException(status_code=404, detail="person not found")
        if contribute and await gallery.duplicate(conn, person["id"], evidence):
            contribute = False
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

        if await _read_photo(current) != photo:
            review.conflict()

    return ConfirmDetectionResult(
        detection_id=detection_id,
        person_id=person["id"],
        person_name=person["name"],
        embedding_contributed=contribute,
        quality_score=best.quality if contribute else None,
        faces_detected=best.faces_detected,
    )


@router.get("/detections/groups/v1")
async def grouped_reviews(response: Response, limit: int = Query(100, ge=1, le=100)):
    response.headers["Cache-Control"] = "private, no-store"
    return await review_groups.inbox(limit)


@router.get("/detections/{event}/related/v1")
async def related(event: uuid.UUID, response: Response, group_revision: str = Query(pattern="^[a-f0-9]{64}$"),
                  phone: Phone = None):
    response.headers["Cache-Control"] = "private, no-store"
    return await review_groups.related(event, group_revision, phone)


@router.post("/detections/{event}/related/v1")
async def apply_related(event: uuid.UUID, body: review_groups.Batch, response: Response, phone: Phone = None):
    response.headers["Cache-Control"] = "private, no-store"
    return await review_groups.apply(event, body, phone)


@router.post("/detections/cleanup/v1")
async def preview_cleanup(body: review_groups.Scope, response: Response, phone: Phone = None):
    response.headers["Cache-Control"] = "private, no-store"
    return await review_groups.cleanup_preview(body, phone)


@router.post("/detections/cleanup/v1/apply")
async def apply_cleanup(body: review_groups.Delete, response: Response, phone: Phone = None):
    if phone:
        raise HTTPException(403, "Dashboard only")
    response.headers["Cache-Control"] = "private, no-store"
    return await review_groups.purge(body)


@router.post("/detections/bulk/v1/delete")
async def delete_selected(body: bulk.Events, response: Response, phone: Phone = None):
    bulk.dashboard_only(phone)
    response.headers["Cache-Control"] = "private, no-store"
    return await bulk.delete_events(body)


@router.post("/detections/bulk/v1/preview")
async def preview_selected(body: bulk.Ids, response: Response, phone: Phone = None):
    bulk.dashboard_only(phone)
    response.headers["Cache-Control"] = "private, no-store"
    return await bulk.previews(body)


@router.post("/detections/bulk/v1/review")
async def review_selected(body: bulk.Reviews, response: Response, phone: Phone = None):
    bulk.dashboard_only(phone)
    response.headers["Cache-Control"] = "private, no-store"
    return await bulk.reviews(body)


@router.post("/detections/{detection_id}/reject", response_model=DetectionOut)
async def reject_detection(detection_id: uuid.UUID = PathParam(...), phone: Phone = None) -> DetectionOut:
    detection = await _with_photo(detection_id, review=True)
    photo = await _read_photo(detection)
    async with db.pool.acquire() as conn, conn.transaction():
        await review.check_phone(conn, phone)
        if not await db.reject_detection(
            detection_id, snapshot_path=detection["snapshot_path"],
            expected_version=detection["detection_version"], conn=conn,
        ) or await _read_photo(detection) != photo:
            review.conflict()
    # The one conditional update above advanced the row version by one.
    return DetectionOut(**dict(detection, review_state="rejected", review_eligible=False,
                               revision=detection["revision"] + 1))
