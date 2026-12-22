"""Private gallery reads and one-shot enrollment. Pairing credentials stop here."""

from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi.responses import JSONResponse
from pydantic import Field, StrictBool, StrictInt

from selene_agent.api import face_review, review_groups
from selene_agent.api.face_review import fail
from selene_agent.api.review_groups import Strict
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import CAMERA_ENTITY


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


class Skip(Strict):
    action: Literal["skip"]
    detection_id: UUID
    expected_revision: int = Field(strict=True, ge=0)


class Approve(Strict):
    action: Literal["approve"]
    detection_id: UUID
    command: face_review.Action


Change = Annotated[Capture | Discard | Save | Skip | Approve, Field(discriminator="action")]


class Conditions(Strict):
    angle: Literal["front", "left", "right"] | None
    lighting: Literal["day", "ir"] | None
    outdoor: StrictBool | None
    hat: StrictBool | None


class Image(Strict):
    id: UUID
    source: str
    detection_id: UUID | None
    is_primary: StrictBool
    automatic: StrictBool
    available: StrictBool
    camera: str | None
    conditions: Conditions


class Suggestion(Strict):
    detection_id: UUID
    revision: int = Field(strict=True, ge=0)
    review_state: Literal["auto", "confirmed"]
    camera: str
    captured_at: datetime
    conditions: Conditions
    reason: Literal["weak_match", "review_only", "gallery_full", "unverified_basis"]
    quality_score: float
    similarity: float
    expires_at: datetime


Tag = Literal["front", "left", "right", "day", "ir", "outdoor", "hat"]


class Summary(Strict):
    person_id: UUID
    images: list[Image]
    coverage: dict[Tag, StrictInt]
    missing: list[Tag]
    cameras: dict[str, StrictInt]
    suggestions: list[Suggestion] = Field(max_length=5)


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
    if change and device.people_access != "review":
        fail(403)
    if isinstance(change, Sample) and (not device.people_enroll or change.camera not in device.cameras):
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
        can_review = not device or device.people_access == "review"
        if not can_review:
            gallery.suggestions = []
        return dict(gallery.model_dump(mode="json"), can_review=can_review,
                    capture_cameras=device.cameras if device and device.people_enroll and can_review else [])
    if isinstance(change, Approve):
        return await face_review._verify(change.detection_id, change.command,
                                         device.pairing_id if device else None, data)
    expected = dict(person_id=str(person), action=change.action)
    if isinstance(change, Skip):
        expected.update(detection_id=str(change.detection_id))
        if await conversation_db.pool.fetchval("SELECT 1 FROM face_suggestions WHERE detection_id=$1",
                                                change.detection_id):
            fail(409)
    else:
        expected.update(sample_id=str(change.sample_id), camera=change.camera)
        if isinstance(change, Capture):
            preview = Preview.model_validate(data)
            if preview.conditions.hat != change.hat or any(data[k] != v for k, v in expected.items()):
                fail()
            review_groups._jpeg(preview.crop_jpeg)
            return preview.model_dump(mode="json")
        if isinstance(change, Save):
            reference = UUID(data["reference_id"])
            if not await conversation_db.pool.fetchval("""
                SELECT 1 FROM face_images WHERE id=$1 AND person_id=$2 AND source='guided'
                AND subject->>'camera'=$3 AND detection_id IS NULL
            """, reference, person, change.camera):
                fail(409)
            expected.update(reference_id=str(reference))
    if data != expected:
        fail()
    return expected


async def forward(base, person, change=None, device=None):
    if isinstance(change, Approve) and (
        change.command.action != "add_reference" or change.command.person_id != person
    ):
        fail(422)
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
        return JSONResponse(result, headers={"Cache-Control": "private, no-store"})
    except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, AttributeError, asyncpg.PostgresError):
        fail()
