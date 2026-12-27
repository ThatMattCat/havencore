"""Private gallery reads and one-shot enrollment. Pairing credentials stop here."""

import base64
from typing import Annotated, Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt

from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import CAMERA_ENTITY

NO_STORE = {"Cache-Control": "private, no-store"}


def fail(status=502):
    raise HTTPException(status, "Face service unavailable. Refresh and check the saved result.",
                        headers=NO_STORE)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sample(Strict):
    sample_id: UUID
    camera: str = Field(pattern=CAMERA_ENTITY, max_length=255)


class Capture(Sample):
    action: Literal["capture"]
    hat: StrictBool


class Discard(Sample):
    action: Literal["discard"]


class Save(Sample):
    action: Literal["save_reference"]
    proof: str = Field(pattern="^[a-f0-9]{64}$")


Change = Annotated[Capture | Discard | Save, Field(discriminator="action")]


class Conditions(Strict):
    angle: Literal["front", "left", "right"] | None
    lighting: Literal["day", "ir"] | None
    outdoor: StrictBool | None
    hat: StrictBool | None


class Image(Strict):
    id: UUID
    source: str
    is_primary: StrictBool
    available: StrictBool
    camera: str | None
    conditions: Conditions


Tag = Literal["front", "left", "right", "day", "ir", "outdoor", "hat"]


class Summary(Strict):
    person_id: UUID
    images: list[Image]
    coverage: dict[Tag, StrictInt]
    missing: list[Tag]
    cameras: dict[str, StrictInt]


class Preview(Sample):
    person_id: UUID
    action: Literal["capture"]
    proof: str = Field(pattern="^[a-f0-9]{64}$")
    crop_jpeg: str = Field(max_length=2_000_000)
    conditions: Conditions
    ttl_seconds: int = Field(strict=True, gt=0, le=60)


async def _access(device, change):
    if not device:
        return
    if device.display or device.people_access not in ("read", "review"):
        fail(403)
    if change and (device.people_access != "review" or not device.people_enroll
                   or change.camera not in device.cameras):
        fail(403)
    if not await conversation_db.pool.fetchval("""
        SELECT people_access=$2 AND people_enroll=$3 AND cameras=$4
        FROM paired_devices WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL
    """, device.pairing_id, device.people_access, device.people_enroll, device.cameras):
        fail(403)


async def _checked(person, device, change, data):
    if change is None:
        gallery = Summary.model_validate(data)
        if gallery.person_id != person:
            fail()
        result = gallery.model_dump(mode="json", exclude={"cameras"})
        if device:
            # The phone requires this field. No reference is added automatically.
            for image in result["images"]:
                image["automatic"] = False
        guided = device and device.people_enroll and device.people_access == "review"
        return dict(result, capture_cameras=device.cameras if guided else [])
    expected = dict(person_id=str(person), action=change.action,
                    sample_id=str(change.sample_id), camera=change.camera)
    if isinstance(change, Capture):
        preview = Preview.model_validate(data)
        if preview.conditions.hat != change.hat or any(data[k] != v for k, v in expected.items()):
            fail()
        photo = base64.b64decode(preview.crop_jpeg, validate=True)
        if not photo.startswith(b"\xff\xd8") or not photo.endswith(b"\xff\xd9"):
            fail()
        return preview.model_dump(mode="json")
    if isinstance(change, Save):
        reference = UUID(data["reference_id"])
        if not await conversation_db.pool.fetchval("""
            SELECT 1 FROM face_images WHERE id=$1 AND person_id=$2 AND source='guided'
            AND subject->>'camera'=$3
        """, reference, person, change.camera):
            fail(409)
        expected.update(reference_id=str(reference))
    if data != expected:
        fail()
    return expected


async def forward(base, person, change=None, device=None):
    headers = {"X-Haven-Review-Phone": str(device.pairing_id)} if device else {}
    try:
        await _access(device, change)
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=22)) as client:
            async with client.request(
                "POST" if change else "GET", f"{base}/api/people/{person}/gallery/v1",
                headers=headers, allow_redirects=False,
                json=change.model_dump(mode="json", exclude_none=True) if change else None,
            ) as response:
                if response.status != 200:
                    fail(response.status if response.status in (403, 404, 409, 410, 422, 503) else 502)
                data = await response.json()
        result = await _checked(person, device, change, data)
        await _access(device, change)
        return JSONResponse(result, headers=NO_STORE)
    except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, asyncpg.PostgresError):
        fail()
