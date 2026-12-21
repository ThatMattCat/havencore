"""Paired snapshots and household history. Never expose HA URLs or face storage paths.

Metadata comes from the shared Postgres schema (face-recognition/app/db.py).
The face service owns files, quality checks, enrollment and review writes.
"""
import re
from typing import Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi import HTTPException, Response
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.api import cameras, face, rooms
from selene_agent.utils import config
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import CAMERA_ENTITY, Device

_NO_STORE = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
_MAX_IMAGE = 8 * 1024 * 1024


def fail(status=502):
    raise HTTPException(status, "Camera or history unavailable", headers=_NO_STORE)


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
                  coalesce(i.image_count, 0) AS image_count, d.last_seen
           FROM people p
           LEFT JOIN (SELECT person_id, count(*) AS image_count FROM face_images
                      GROUP BY person_id) i ON i.person_id=p.id
           LEFT JOIN (SELECT person_id, max(captured_at) AS last_seen FROM face_detections
                      WHERE person_id IS NOT NULL GROUP BY person_id) d ON d.person_id=p.id
           ORDER BY lower(p.name), p.id"""
    )}


async def profile(person_id):
    rows = await _rows(
        """SELECT p.id, p.name, p.access_level, p.created_at, p.notes,
                  (SELECT max(captured_at) FROM face_detections WHERE person_id=p.id) AS last_seen
           FROM people p WHERE p.id=$1""", person_id,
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


class Filters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    camera: str | None = Field(None, min_length=1, max_length=255)
    state: Literal["auto", "confirmed", "rejected", "pending"] | None = None
    limit: int = Field(50, ge=1, le=200)
    unknowns: bool = False


async def timeline(device, filters):
    events = await _rows(
        """SELECT d.id, d.camera, d.person_id, p.name AS person_name, d.captured_at,
                  d.review_state, d.confidence, d.quality_score, d.age, d.sex
           FROM face_detections d LEFT JOIN people p ON d.person_id=p.id
           WHERE ($1::text IS NULL OR d.camera=$1) AND ($2::text IS NULL OR d.review_state=$2)
             AND (NOT $3::bool OR (d.person_id IS NULL AND d.review_state IN ('pending','auto')))
           ORDER BY d.captured_at DESC, d.id LIMIT $4""",
        filters.camera, filters.state, filters.unknowns, filters.limit,
    )
    sources = await _rows("SELECT DISTINCT camera FROM face_detections ORDER BY camera")
    return {"events": events, "cameras": [s["camera"] for s in sources],
            "can_review": device.people_access == "review"}


async def history_image(device, event):
    return await _image(device, f"{face.FACE_REC_API_BASE}/api/detections/{event}/snapshot")


class Review(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    action: Literal["confirm", "reject"]
    person_id: UUID | None = None
    name: str | None = Field(None, min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")

    @model_validator(mode="after")
    def one_target(self):
        if sum(v is not None for v in (self.person_id, self.name)) != int(self.action == "confirm"):
            raise ValueError("Choose one identity for confirmation only")
        return self


async def review_unknown(device, event, review):
    if device.people_access != "review":
        fail(403)
    # Claim before dispatch. Keep the claim through a lost response so a
    # second phone cannot repeat enrollment while inference is still running.
    async with conversation_db.pool.acquire() as conn, conn.transaction():
        if not await conn.fetchval(
            """SELECT people_access='review' FROM paired_devices
               WHERE pairing_id=$1 AND revoked_at IS NULL FOR SHARE""", device.pairing_id,
        ):
            fail(403)
        await conn.execute("DELETE FROM companion_detection_claims WHERE expires_at <= now()")
        if not await conn.fetchval(
            """INSERT INTO companion_detection_claims
               SELECT id, now() + interval '2 minutes' FROM face_detections
               WHERE id=$1 AND person_id IS NULL AND review_state IN ('auto','pending')
               ON CONFLICT DO NOTHING RETURNING detection_id""", event,
        ):
            fail(409)
        if review.person_id and not await conn.fetchval("SELECT id FROM people WHERE id=$1", review.person_id):
            fail(409)
        if review.name and await conn.fetchval("SELECT id FROM people WHERE lower(name)=lower($1)", review.name):
            fail(409)

    url = f"{face.FACE_REC_API_BASE}/api/detections/{event}/{review.action}"
    body = review.model_dump(mode="json", exclude={"action"}, exclude_none=True)
    try:
        async with aiohttp.ClientSession(timeout=face.CONFIRM_TIMEOUT) as client:
            async with client.post(url, json=body or None, allow_redirects=False) as response:
                if response.status != 200:
                    fail()
                receipt = await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        fail()
    # Check the recorded outcome, including low quality confirmations with no enrollment.
    rows = await _rows(
        """SELECT d.id, d.review_state, d.person_id, p.name AS person_name, d.embedding_contributed
           FROM face_detections d LEFT JOIN people p ON p.id=d.person_id WHERE d.id=$1""", event,
    )
    if not rows or not isinstance(receipt, dict):
        fail()
    if not await conversation_db.pool.fetchval(
        """SELECT people_access IN ('read','review') FROM paired_devices
           WHERE pairing_id=$1 AND revoked_at IS NULL""", device.pairing_id,
    ):
        fail(403)
    row = rows[0]
    if review.action == "reject":
        if receipt.get("id") != str(event) or row["review_state"] != "rejected" or row["person_id"]:
            fail()
    elif (receipt.get("detection_id") != str(event) or row["review_state"] != "confirmed"
          or not row["person_id"] or receipt.get("person_id") != str(row["person_id"])
          or receipt.get("person_name") != row["person_name"]
          or (review.person_id and row["person_id"] != review.person_id)
          or (review.name and row["person_name"] != review.name)
          or receipt.get("embedding_contributed") is not row["embedding_contributed"]):
        fail()
    return row
