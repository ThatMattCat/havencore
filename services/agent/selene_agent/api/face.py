"""Thin pass-through proxy for the face-recognition service.

Lives in the agent so the SvelteKit dashboard stays single-port (6002) and
nginx config doesn't need to change. All endpoints below mirror the
face-recognition HTTP surface 1:1; only the path prefix changes:

  agent /api/face/*   →   face-recognition /api/*

The proxy reads FACE_REC_API_BASE (same env mcp_face_tools uses) and falls
back to the compose-internal hostname. The dashboard has no login.
Review and maintenance routes reject cross-site browser calls and paired credentials.
Dry runs always use the dedicated preview route upstream.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, Optional
from uuid import UUID

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from selene_agent.api import face_bulk, face_gallery, face_review, review_groups
from selene_agent.utils import logger as custom_logger
from selene_agent.utils.origins import is_same_host_origin


logger = custom_logger.get_logger('loki')

router = APIRouter(prefix="/face", tags=["face"])


FACE_REC_API_BASE = os.getenv("FACE_REC_API_BASE", "http://face-recognition:6006").rstrip("/")
JSON_TIMEOUT = aiohttp.ClientTimeout(total=30)
# Confirm re-runs detect+embed on the saved snapshot (~100ms on warm GPU).
# Bumped slightly for cold-cache safety.
CONFIRM_TIMEOUT = aiohttp.ClientTimeout(total=15)
# Image enrollment uploads run insightface on the upload too.
UPLOAD_TIMEOUT = aiohttp.ClientTimeout(total=60)
# Streaming: detection snapshots and face_images are small (<2MB) but the
# total covers connect + first byte + drain.
STREAM_TIMEOUT = aiohttp.ClientTimeout(total=30)
# History paging facts the dashboard may read. No other upstream header is relayed.
PAGING = {
    "X-Total-Count": re.compile(r"\d{1,9}"),
    "X-Next-Cursor": re.compile(r"[A-Za-z0-9_=-]{1,200}"),
}


async def _forward_json(
    method: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    params: Optional[Dict[str, Any]] = None,
    timeout: aiohttp.ClientTimeout = JSON_TIMEOUT,
    expose: Optional[Dict[str, re.Pattern]] = None,
) -> Any:
    """Forward a JSON-in / JSON-out request and bubble up the upstream status.

    Upstream JSON errors (FastAPI validation / our HTTPException detail)
    pass through unchanged so the dashboard sees the real message instead
    of a generic 502. `expose` names the upstream headers of a successful
    reply to copy, each with the only form it may take.
    """
    url = f"{FACE_REC_API_BASE}{path}"
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.request(
                method, url, json=json_body, params=params,
            ) as resp:
                # 204 has no body; everything else we expect JSON.
                if resp.status == 204:
                    return Response(status_code=204)
                payload = await resp.json(content_type=None)
                if resp.status >= 400:
                    return JSONResponse(status_code=resp.status, content=payload)
                response = JSONResponse(status_code=resp.status, content=payload)
                for name, form in (expose or {}).items():
                    value = resp.headers.get(name)
                    if value is not None and form.fullmatch(value):
                        response.headers[name] = value
                return response
    except aiohttp.ClientError as e:
        logger.error("face-rec proxy %s %s failed: %s", method, path, e)
        raise HTTPException(status_code=502, detail=f"face-recognition unreachable: {e}")


async def _stream_bytes(path: str) -> StreamingResponse:
    """Stream an upstream binary response (JPEG) chunk-by-chunk.

    Opens the aiohttp session inside an async generator so the connection
    survives until the StreamingResponse is fully drained. Closing the
    session prematurely would truncate the response.
    """
    url = f"{FACE_REC_API_BASE}{path}"
    session = aiohttp.ClientSession(timeout=STREAM_TIMEOUT)
    try:
        resp = await session.get(url)
    except aiohttp.ClientError as e:
        await session.close()
        logger.error("face-rec stream GET %s failed: %s", path, e)
        raise HTTPException(status_code=502, detail=f"face-recognition unreachable: {e}")

    if resp.status >= 400:
        try:
            body = await resp.text()
        finally:
            resp.release()
            await session.close()
        # Forward the upstream JSON error if the caller can use it; else raw text.
        try:
            import json as _json
            return JSONResponse(status_code=resp.status, content=_json.loads(body))
        except Exception:
            raise HTTPException(status_code=resp.status, detail=body[:500])

    media_type = resp.headers.get("content-type", "application/octet-stream")

    async def _iter():
        try:
            async for chunk in resp.content.iter_chunked(64 * 1024):
                yield chunk
        finally:
            resp.release()
            await session.close()

    return StreamingResponse(_iter(), media_type=media_type)


# ---------- People ----------

@router.get("/people")
async def list_people():
    return await _forward_json("GET", "/api/people")


@router.post("/people")
async def create_person(body: Dict[str, Any]):
    return await _forward_json("POST", "/api/people", json_body=body)


@router.get("/people/{person_id}")
async def get_person(person_id: str):
    return await _forward_json("GET", f"/api/people/{person_id}")


@router.patch("/people/{person_id}")
async def update_person(person_id: str, body: Dict[str, Any]):
    return await _forward_json("PATCH", f"/api/people/{person_id}", json_body=body)


@router.delete("/people/{person_id}")
async def delete_person(person_id: str):
    return await _forward_json("DELETE", f"/api/people/{person_id}")


# ---------- Person images ----------

@router.post("/people/{person_id}/images")
async def enroll_image(person_id: str, request: Request):
    """Forward a multipart upload as multipart.

    aiohttp accepts the raw body + the original Content-Type (which carries
    the boundary), so we re-stream the request body unmodified rather than
    re-parsing + re-encoding the form. Cheaper and avoids a multipart
    round-trip that could lose field ordering.
    """
    content_type = request.headers.get("content-type")
    if not content_type or not content_type.startswith("multipart/"):
        raise HTTPException(
            status_code=400, detail="multipart/form-data required",
        )
    body = await request.body()
    url = f"{FACE_REC_API_BASE}/api/people/{person_id}/images"
    try:
        async with aiohttp.ClientSession(timeout=UPLOAD_TIMEOUT) as session:
            async with session.post(
                url, data=body, headers={"content-type": content_type},
            ) as resp:
                payload = await resp.json(content_type=None)
                return JSONResponse(status_code=resp.status, content=payload)
    except aiohttp.ClientError as e:
        logger.error("face-rec proxy upload failed: %s", e)
        raise HTTPException(status_code=502, detail=f"face-recognition unreachable: {e}")


@router.delete("/people/{person_id}/images/{face_image_id}")
async def delete_face_image(person_id: str, face_image_id: str):
    return await _forward_json(
        "DELETE", f"/api/people/{person_id}/images/{face_image_id}",
    )


@router.post("/people/{person_id}/images/{face_image_id}/set-primary")
async def set_primary(person_id: str, face_image_id: str):
    return await _forward_json(
        "POST", f"/api/people/{person_id}/images/{face_image_id}/set-primary",
    )


@router.post("/people/{person_id}/enroll-from-camera")
async def enroll_from_camera(person_id: str, body: Dict[str, Any]):
    return await _forward_json(
        "POST", f"/api/people/{person_id}/enroll-from-camera",
        json_body=body, timeout=UPLOAD_TIMEOUT,
    )


# ---------- Face images (flat) ----------

@router.get("/face_images/{face_image_id}/bytes")
async def stream_face_image(face_image_id: str):
    return await _stream_bytes(f"/api/face_images/{face_image_id}/bytes")


# ---------- Detections ----------

@router.get("/detections")
async def list_detections(request: Request, grouped: bool = False, limit: int = Query(100, ge=1, le=200)):
    if grouped:
        _dashboard_job(request)
        if (request.query_params.get("unknowns_only") != "true" or limit > 100
                or set(request.query_params) - {"grouped", "unknowns_only", "limit"}):
            raise HTTPException(422, "Expected an open review query")
        return await review_groups.inbox(FACE_REC_API_BASE, limit)
    # Forward query string verbatim — keeps unknowns_only / review_state /
    # since_seconds_ago filters in sync without enumerating them here.
    return await _forward_json(
        "GET", "/api/detections",
        params=dict(request.query_params), expose=PAGING,
    )


@router.get("/detections/{detection_id}/snapshot")
async def stream_detection_snapshot(detection_id: str):
    response = await _stream_bytes(f"/api/detections/{detection_id}/snapshot")
    response.headers["Cache-Control"] = "private, no-store"
    return response


def _dashboard_job(request: Request):
    # The admin proxy is LAN-only. Keep paired credentials and cross-site
    # browser requests out, while preserving existing local API callers.
    origin = request.headers.get("origin")
    if ("authorization" in request.headers
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or (origin is not None and not is_same_host_origin(origin, request.headers.get("host")))):
        raise HTTPException(403, "Open Needs review from the HavenCore dashboard.")


_ADMIN = [Depends(_dashboard_job)]


@router.get("/people/{person_id}/gallery/v1", dependencies=_ADMIN)
async def read_gallery(person_id: UUID):
    return await face_gallery.forward(FACE_REC_API_BASE, person_id)


@router.post("/people/{person_id}/gallery/v1", dependencies=_ADMIN)
async def change_gallery(person_id: UUID, body: face_gallery.Change):
    return await face_gallery.forward(FACE_REC_API_BASE, person_id, body)


@router.get("/detections/{detection_id}/review/v2", dependencies=_ADMIN)
async def preview_review(detection_id: UUID):
    return await face_review.forward(FACE_REC_API_BASE, detection_id)


@router.post("/detections/{detection_id}/review/v2", dependencies=_ADMIN)
async def apply_review(detection_id: UUID, body: face_review.Action):
    return await face_review.forward(FACE_REC_API_BASE, detection_id, body)


async def _legacy_review(detection_id, action, body=None):
    result = await _forward_json(
        "POST", f"/api/detections/{detection_id}/{action}", json_body=body, timeout=CONFIRM_TIMEOUT,
    )
    if result.status_code == 200:
        await face_review.verify_legacy(detection_id, json.loads(result.body), body)
    result.headers["Cache-Control"] = "private, no-store"
    return result


@router.post("/detections/{detection_id}/confirm", dependencies=_ADMIN)
async def confirm_detection(detection_id: UUID, body: Dict[str, Any]):
    return await _legacy_review(detection_id, "confirm", body)


@router.post("/detections/{detection_id}/reject", dependencies=_ADMIN)
async def reject_detection(detection_id: UUID):
    return await _legacy_review(detection_id, "reject")


@router.get("/detections/{event}/related/v1", dependencies=_ADMIN)
async def related_appearances(event: UUID, group_revision: str = Query(pattern="^[a-f0-9]{64}$")):
    return await review_groups.related(FACE_REC_API_BASE, event, group_revision=group_revision)


@router.post("/detections/{event}/related/v1", dependencies=_ADMIN)
async def review_appearances(event: UUID, body: review_groups.Batch):
    return await review_groups.related(FACE_REC_API_BASE, event, body=body)


@router.post("/detections/cleanup/v1", dependencies=_ADMIN)
async def preview_cleanup(body: review_groups.Scope):
    return await review_groups.cleanup(FACE_REC_API_BASE, body)


@router.post("/detections/cleanup/v1/apply", dependencies=_ADMIN)
async def delete_previewed(body: review_groups.Delete):
    return await review_groups.cleanup(FACE_REC_API_BASE, body)


# ---------- Explicit selections ----------

@router.get("/detections/matching/v1", dependencies=_ADMIN)
async def matching_detections(request: Request):
    return await face_bulk.matching(FACE_REC_API_BASE, dict(request.query_params))


@router.get("/detections/facets/v1", dependencies=_ADMIN)
async def detection_facets(request: Request):
    return await face_bulk.facets(FACE_REC_API_BASE, dict(request.query_params))


@router.post("/detections/bulk/v1/delete", dependencies=_ADMIN)
async def delete_selected(body: face_bulk.Events):
    return await face_bulk.delete_events(FACE_REC_API_BASE, body)


@router.post("/detections/bulk/v1/preview", dependencies=_ADMIN)
async def preview_selected(body: face_bulk.Ids):
    return await face_bulk.previews(FACE_REC_API_BASE, body)


@router.post("/detections/bulk/v1/review", dependencies=_ADMIN)
async def review_selected(body: face_bulk.Reviews):
    return await face_bulk.reviews(FACE_REC_API_BASE, body)


@router.post("/people/{person_id}/images/bulk/v1/delete", dependencies=_ADMIN)
async def delete_selected_images(person_id: UUID, body: face_bulk.Images):
    return await face_bulk.delete_images(FACE_REC_API_BASE, person_id, body)


@router.post("/people/bulk/v1/access", dependencies=_ADMIN)
async def set_access_levels(body: face_bulk.Access):
    return await face_bulk.set_access(FACE_REC_API_BASE, body)


# ---------- Admin (rescan / job polling) ----------

async def _forward_job(method: str, path: str):
    response = await _forward_json(method, path)
    response.headers["Cache-Control"] = "no-store"
    return response


@router.post("/admin/rescan-unknowns", dependencies=_ADMIN)
async def rescan_unknowns(dry_run: bool = False, body: Optional[Dict[str, Any]] = None):
    if body is not None and (set(body) != {"dry_run"} or type(body["dry_run"]) is not bool):
        raise HTTPException(422, "Expected a boolean dry_run")
    if dry_run or (body and body["dry_run"]):
        return await preview_rescan()
    return await _forward_job("POST", "/api/admin/rescan-unknowns")


@router.post("/admin/rescan-unknowns/preview", dependencies=_ADMIN)
async def preview_rescan():
    # A separate path also fails safely against an older face service.
    return await _forward_job("POST", "/api/admin/rescan-unknowns/preview")


@router.get("/admin/rescan-unknowns", dependencies=_ADMIN)
async def latest_rescan():
    return await _forward_job("GET", "/api/admin/rescan-unknowns")


@router.post("/admin/jobs/{job_id}/cancel", dependencies=_ADMIN)
async def cancel_rescan(job_id: UUID):
    return await _forward_job("POST", f"/api/admin/jobs/{job_id}/cancel")


@router.post("/admin/jobs/{job_id}/resume", dependencies=_ADMIN)
async def resume_rescan(job_id: UUID):
    return await _forward_job("POST", f"/api/admin/jobs/{job_id}/resume")


@router.post("/admin/jobs/{job_id}/apply", dependencies=_ADMIN)
async def apply_rescan(job_id: UUID):
    return await _forward_job("POST", f"/api/admin/jobs/{job_id}/apply")


@router.get("/admin/jobs/{job_id}", dependencies=_ADMIN)
async def get_admin_job(job_id: UUID):
    return await _forward_job("GET", f"/api/admin/jobs/{job_id}")


# ---------- Cameras (for the review-queue dropdown) ----------

@router.get("/cameras")
async def list_cameras():
    return await _forward_json("GET", "/api/cameras")


# ---------- Health ----------

@router.get("/health")
async def health():
    return await _forward_json("GET", "/health")
