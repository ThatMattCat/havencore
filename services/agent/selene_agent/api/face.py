"""Thin pass-through proxy for the face-recognition service.

Lives in the agent so the SvelteKit dashboard stays single-port (6002) and
nginx config doesn't need to change. All endpoints below mirror the
face-recognition HTTP surface 1:1; only the path prefix changes:

  agent /api/face/*   →   face-recognition /api/*

The proxy reads FACE_REC_API_BASE (same env mcp_face_tools uses) and falls
back to the compose-internal hostname. The dashboard has no login.
The gallery and selection routes reject cross-site browser calls and paired credentials.
"""
from __future__ import annotations

import os
from typing import Any, Dict, Optional
from uuid import UUID

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from selene_agent.api import face_bulk, face_gallery
from selene_agent.utils import logger as custom_logger
from selene_agent.utils.origins import is_same_host_origin


logger = custom_logger.get_logger('loki')

router = APIRouter(prefix="/face", tags=["face"])


FACE_REC_API_BASE = os.getenv("FACE_REC_API_BASE", "http://face-recognition:6006").rstrip("/")
JSON_TIMEOUT = aiohttp.ClientTimeout(total=30)
# Image enrollment uploads run insightface on the upload too.
UPLOAD_TIMEOUT = aiohttp.ClientTimeout(total=60)
# Streaming: face_images are small (<2MB) but the total covers connect +
# first byte + drain.
STREAM_TIMEOUT = aiohttp.ClientTimeout(total=30)


async def _forward_json(
    method: str,
    path: str,
    *,
    json_body: Optional[Dict[str, Any]] = None,
    timeout: aiohttp.ClientTimeout = JSON_TIMEOUT,
) -> Any:
    """Forward a JSON-in / JSON-out request and bubble up the upstream status.

    Upstream JSON errors (FastAPI validation / our HTTPException detail)
    pass through unchanged so the dashboard sees the real message instead
    of a generic 502.
    """
    url = f"{FACE_REC_API_BASE}{path}"
    try:
        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.request(method, url, json=json_body) as resp:
                # 204 has no body; everything else we expect JSON.
                if resp.status == 204:
                    return Response(status_code=204)
                payload = await resp.json(content_type=None)
                return JSONResponse(status_code=resp.status, content=payload)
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


# ---------- Gallery coverage, guided capture and selections ----------

def _dashboard_only(request: Request):
    # The admin proxy is LAN-only. Keep paired credentials and cross-site
    # browser requests out, while preserving existing local API callers.
    origin = request.headers.get("origin")
    if ("authorization" in request.headers
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or (origin is not None and not is_same_host_origin(origin, request.headers.get("host")))):
        raise HTTPException(403, "Open People from the HavenCore dashboard.")


_ADMIN = [Depends(_dashboard_only)]


@router.get("/people/{person_id}/gallery/v1", dependencies=_ADMIN)
async def read_gallery(person_id: UUID):
    return await face_gallery.forward(FACE_REC_API_BASE, person_id)


@router.post("/people/{person_id}/gallery/v1", dependencies=_ADMIN)
async def change_gallery(person_id: UUID, body: face_gallery.Change):
    return await face_gallery.forward(FACE_REC_API_BASE, person_id, body)


@router.post("/people/{person_id}/images/bulk/v1/delete", dependencies=_ADMIN)
async def delete_selected_images(person_id: UUID, body: face_bulk.Images):
    return await face_bulk.delete_images(FACE_REC_API_BASE, person_id, body)


@router.post("/people/bulk/v1/access", dependencies=_ADMIN)
async def set_access_levels(body: face_bulk.Access):
    return await face_bulk.set_access(FACE_REC_API_BASE, body)


# ---------- Cameras (for the enrollment camera pickers) ----------

@router.get("/cameras")
async def list_cameras():
    return await _forward_json("GET", "/api/cameras")


# ---------- Health ----------

@router.get("/health")
async def health():
    return await _forward_json("GET", "/health")
