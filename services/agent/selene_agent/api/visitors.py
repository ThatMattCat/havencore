"""Paired snapshots and household profiles. Never expose HA URLs or face storage paths.

Metadata comes from the shared Postgres schema (face-recognition/app/db.py).
The face service owns files, quality checks and enrollment.
"""
import re

import aiohttp
import asyncpg
from fastapi import HTTPException, Response

from selene_agent.api import cameras, face, rooms
from selene_agent.utils import config
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import CAMERA_ENTITY, Device

_NO_STORE = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
_MAX_IMAGE = 8 * 1024 * 1024


def fail(status=502):
    raise HTTPException(status, "Camera or profile unavailable", headers=_NO_STORE)


async def inventory(device: Device):
    if not device.cameras:
        fail(403)
    async with rooms._client() as client:
        states = {s["entity_id"]: s for s in await rooms._rest(client, "states")}
    # HA cameras without a person sensor can still supply a current view.
    try:
        mappings = {row["camera_entity"]: row for row in (await cameras.list_cameras())["cameras"]}
    except (TimeoutError, ValueError, KeyError, TypeError):
        mappings = {}
    if not await conversation_db.pool.fetchval(
        """SELECT cameras=$2 FROM paired_devices WHERE pairing_id=$1 AND revoked_at IS NULL""",
        device.pairing_id, device.cameras,
    ):
        fail(403)
    rows = []
    for entity in device.cameras:
        state = states.get(entity) or {}
        mapping = mappings.get(entity) or {}
        rows.append({
            "entity": entity, "name": (state.get("attributes") or {}).get("friendly_name") or entity,
            "available": state.get("state") not in (None, "unavailable", "unknown", "off"),
            "sensor": mapping.get("sensor_entity"),
            "zone": mapping.get("zone_label") or mapping.get("zone"),
        })
    return {"cameras": rows}


async def _download(url, camera=False):
    headers = {"Cache-Control": "no-cache"}
    if camera:
        headers["Authorization"] = f"Bearer {config.HAOS_TOKEN}"
    try:
        async with aiohttp.ClientSession(timeout=face.STREAM_TIMEOUT) as client:
            async with client.get(url, headers=headers, allow_redirects=False) as response:
                if response.status in (404, 410):
                    fail(response.status)
                if response.status != 200 or response.content_type != "image/jpeg":
                    fail()
                data = bytearray()
                async for chunk in response.content.iter_chunked(65536):
                    data.extend(chunk)
                    if len(data) > _MAX_IMAGE:
                        fail()
                if not data.startswith(b"\xff\xd8") or not data.endswith(b"\xff\xd9"):
                    fail()
    except (aiohttp.ClientError, TimeoutError):
        fail()
    return Response(bytes(data), media_type="image/jpeg", headers=_NO_STORE)


async def _image(device, url, camera=None):
    response = await _download(url, camera is not None)
    # A slow camera may finish after the owner removes a grant.
    if not await conversation_db.pool.fetchval(
        """SELECT CASE WHEN $2::text IS NULL THEN people_access IN ('read','review')
                       ELSE $2 = ANY(cameras) END
           FROM paired_devices WHERE pairing_id=$1 AND revoked_at IS NULL""",
        device.pairing_id, camera,
    ):
        fail(403)
    return response


async def snapshot(device, entity):
    if not re.fullmatch(CAMERA_ENTITY, entity) or entity not in device.cameras:
        fail(403)
    return await _image(device, await _camera_url(entity), entity)


async def _camera_url(entity):
    async with rooms._client() as client:
        state = await rooms._rest(client, f"states/{entity}")
        if state["entity_id"] != entity or state.get("state") in (None, "unavailable", "unknown", "off"):
            fail(409)
    base = config.HAOS_URL.rstrip("/").removesuffix("/api")
    return f"{base}/api/camera_proxy/{entity}"


async def _rows(query, *args):
    try:
        return [dict(row) for row in await conversation_db.pool.fetch(query, *args)]
    except (asyncpg.UndefinedTableError, asyncpg.UndefinedColumnError):
        fail(503)


async def directory():
    return {"people": await _rows(
        """SELECT p.id, p.name, p.access_level, p.created_at,
                  coalesce(i.image_count, 0) AS image_count
           FROM people p
           LEFT JOIN (SELECT person_id, count(*) AS image_count FROM face_images
                      GROUP BY person_id) i ON i.person_id=p.id
           ORDER BY lower(p.name), p.id"""
    )}


async def profile(person_id):
    rows = await _rows(
        "SELECT id, name, access_level, created_at, notes FROM people WHERE id=$1", person_id,
    )
    if not rows:
        fail(404)
    images = await _rows(
        """SELECT id, is_primary, source, created_at, quality_score FROM face_images
           WHERE person_id=$1 ORDER BY is_primary DESC, created_at DESC, id""", person_id,
    )
    return {**rows[0], "images": images, "image_count": len(images)}


async def photo(device, person_id, image_id):
    if not await _rows("SELECT id FROM face_images WHERE person_id=$1 AND id=$2", person_id, image_id):
        fail(404)
    return await _image(device, f"{face.FACE_REC_API_BASE}/api/face_images/{image_id}/bytes")
