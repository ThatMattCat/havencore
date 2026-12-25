"""Agent boundary for the versioned face-service review contract."""

import base64
import hashlib
from typing import Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.utils.conversation_db import conversation_db


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    action: Literal["label", "correct", "dismiss", "add_reference", "undo"]
    evidence_id: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    person_id: UUID | None = None
    name: str | None = Field(None, min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
    undo_request_id: UUID | None = None

    @model_validator(mode="after")
    def check_action(self):
        if self.action == "undo":
            if self.undo_request_id is None or self.evidence_id is not None:
                raise ValueError("Identify the review to undo")
        elif not self.evidence_id or self.undo_request_id is not None:
            raise ValueError("Review the current evidence first")
        target = self.action in ("label", "correct", "add_reference")
        if ((self.person_id is not None) + (self.name is not None) != int(target)
                or (self.action == "add_reference" and not self.person_id)):
            raise ValueError("Invalid review target")
        return self


class Previous(BaseModel):
    model_config = ConfigDict(extra="forbid")
    request_id: UUID
    action: Literal["label", "correct", "dismiss", "add_reference"]
    person_id: UUID | None
    person_name: str | None
    review_state: Literal["auto", "pending", "confirmed", "rejected"]


class Preview(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    revision: int = Field(strict=True, ge=0)
    review_state: Literal["auto", "pending", "confirmed", "rejected"]
    person_id: UUID | None
    person_name: str | None
    embedding_contributed: bool = Field(strict=True)
    actions: list[Literal["label", "correct", "dismiss", "add_reference", "undo"]]
    evidence_id: str | None = Field(pattern=r"^[0-9a-f]{64}$")
    crop_jpeg: str | None = Field(max_length=2_000_000)
    undo: Previous | None


_HEADERS = {"Cache-Control": "private, no-store"}


def fail(status=502):
    raise HTTPException(status, "Face review unavailable. Refresh and check the saved result.",
                        headers=_HEADERS)


async def _authorized(device):
    if device is not None and (device.display or device.people_access != "review"
            or not await conversation_db.pool.fetchval("""
                SELECT people_access='review' FROM paired_devices
                WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL
            """, device.pairing_id)):
        fail(403)


async def _verify(event, command, phone, body, *, conn=None):
    # Compare the service reply against both the current decision and
    # durable request. Never relay a stale success, even for the right name.
    row = await (conn or conversation_db.pool).fetchrow("""
        SELECT d.id, d.revision, d.person_id, p.name AS person_name,
               d.review_state, d.embedding_contributed,
               r.request_id, r.action, r.reference_id, r.removed, r.undo_request_id
        FROM face_reviews r JOIN face_detections d ON d.id=r.detection_id
        LEFT JOIN people p ON p.id=d.person_id
        LEFT JOIN face_images i ON i.detection_id=d.id
        WHERE d.id=$1 AND r.request_id=$2 AND r.phone_id IS NOT DISTINCT FROM $3
          AND r.request_hash=$4 AND d.revision=r.revision
          AND r.review_state=d.review_state AND r.person_id IS NOT DISTINCT FROM d.person_id
          AND i.id IS NOT DISTINCT FROM r.reference_id AND d.embedding_contributed=(i.id IS NOT NULL)
          AND (i.id IS NULL OR i.person_id=d.person_id)
    """, event, command.request_id, phone, hashlib.sha256(command.model_dump_json().encode()).digest())
    if not row:
        fail(409)
    expected = {k: str(v) if isinstance(v, UUID) else v for k, v in row.items()}
    if (body != expected or type(body["embedding_contributed"]) is not bool
            or type(body["revision"]) is not int or type(body["removed"]) is not int
            or row["revision"] != command.expected_revision + 1 or row["action"] != command.action
            or row["undo_request_id"] != command.undo_request_id
            or (command.person_id and command.person_id != row["person_id"])
            or (command.name and command.name != row["person_name"])
            or (command.action == "add_reference") != row["embedding_contributed"]
            or (command.action == "dismiss" and (row["person_id"] or row["review_state"] != "rejected"))
            or (command.action in ("correct", "label") and row["review_state"] != "confirmed")):
        fail()
    return expected


def checked_preview(data, event):
    """One preview as the dashboard may show it. Raises on anything else."""
    preview = Preview.model_validate(data)
    if preview.id != event or not preview.actions or ("undo" in preview.actions) != bool(preview.undo):
        fail()
    if set(preview.actions) - {"undo"}:
        photo = base64.b64decode(preview.crop_jpeg or "", validate=True)
        if not preview.evidence_id or not photo.startswith(b"\xff\xd8") or not photo.endswith(b"\xff\xd9"):
            fail()
    return preview.model_dump(mode="json")


async def forward(base, event, command=None, *, device=None):
    await _authorized(device)
    phone = device.pairing_id if device else None
    headers = {"X-Haven-Review-Phone": str(phone)} if phone else {}
    url = f"{base}/api/detections/{event}/review/v2"
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=15)) as client:
            async with client.request(
                "POST" if command else "GET", url, headers=headers, allow_redirects=False,
                json=command.model_dump(mode="json", exclude_none=True) if command else None,
            ) as response:
                if response.status != 200:
                    fail(response.status if response.status in (403, 404, 409, 410, 422, 503) else 502)
                data = await response.json()
        if command:
            result = await _verify(event, command, phone, data)
        else:
            result = checked_preview(data, event)
        await _authorized(device)
        return JSONResponse(result, headers=_HEADERS)
    except (aiohttp.ClientError, TimeoutError, ValueError, asyncpg.PostgresError):
        fail()


async def verify_legacy(event, receipt, target=None, *, device=None):
    """Check confirm-and-possibly-enroll and reject on both legacy routes."""
    row = await conversation_db.pool.fetchrow("""
        SELECT d.id, d.review_state, d.person_id, p.name AS person_name, d.embedding_contributed
          FROM face_detections d LEFT JOIN people p ON p.id=d.person_id WHERE d.id=$1
    """, event)
    await _authorized(device)
    if not row or not isinstance(receipt, dict):
        fail()
    if target is None:
        if (receipt.get("id") != str(event) or row["review_state"] != "rejected"
                or row["person_id"] or row["embedding_contributed"]
                or receipt.get("review_state", "rejected") != "rejected"
                or receipt.get("person_id") or receipt.get("embedding_contributed")):
            fail()
    elif (receipt.get("detection_id") != str(event) or row["review_state"] != "confirmed"
          or not row["person_id"] or receipt.get("person_id") != str(row["person_id"])
          or receipt.get("person_name") != row["person_name"]
          or (target.get("person_id") and str(row["person_id"]) != target["person_id"])
          or (target.get("name") and row["person_name"] != target["name"].strip())
          or receipt.get("embedding_contributed") is not row["embedding_contributed"]):
        fail()
    return dict(row)
