"""Narrow grouped-review proxy shared by the dashboard and paired phones."""

import base64
from datetime import datetime
from typing import Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from selene_agent.api import face_review
from selene_agent.utils.conversation_db import conversation_db


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Row(Strict):
    id: UUID
    camera: str
    captured_at: datetime
    review_state: Literal["auto", "pending"]
    revision: int = Field(strict=True, ge=0)


class Group(Row):
    confidence: float | None = Field(ge=-1, le=1)
    quality_score: float = Field(gt=0, le=1)
    outcome: Literal["unknown"]
    quality_reason: Literal["passed_quality_floor", "legacy_usable_face"]
    review_eligible: Literal[True]
    snapshot_available: Literal[True]
    thumb_jpeg: str | None = Field(max_length=100_000)
    group_revision: str = Field(pattern="^[a-f0-9]{64}$")
    appearances: int = Field(strict=True, ge=1)


class Appearance(Row):
    evidence_id: str = Field(pattern="^[a-f0-9]{64}$")
    crop_jpeg: str = Field(max_length=500_000)


class Related(Strict):
    token: UUID
    items: list[Appearance] = Field(min_length=1, max_length=8)


class Item(Strict):
    id: UUID
    command: face_review.Action


class Batch(Strict):
    token: UUID
    items: list[Item] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def validate_items(self):
        first = self.items[0].command
        if (first.action not in ("label", "dismiss", "undo")
                or len({i.id for i in self.items}) != len(self.items)
                or len({i.command.request_id for i in self.items}) != len(self.items)
                or any(i.command.name or i.command.action != first.action
                       or i.command.person_id != first.person_id for i in self.items)):
            raise ValueError("Choose one existing profile, dismissal or undo")
        return self


class Scope(Strict):
    scope: Literal["rejected", "all_unknowns"]
    camera: str | None = Field(None, min_length=1, max_length=255)


class Cleanup(Scope):
    events: int = Field(strict=True, ge=0)
    snapshots: int = Field(strict=True, ge=0)
    ignored: int = Field(strict=True, ge=0)
    no_face: int = Field(strict=True, ge=0)
    token: UUID | None = None


class Delete(Scope):
    token: UUID


class Deleted(Scope):
    rows_deleted: int = Field(strict=True, ge=0)
    files_unlinked: int = Field(strict=True, ge=0)


def _jpeg(value):
    raw = base64.b64decode(value, validate=True)
    if not raw.startswith(b"\xff\xd8") or not raw.endswith(b"\xff\xd9"):
        face_review.fail()


async def _request(base, path, *, body=None, params=None, device=None):
    await face_review._authorized(device)
    headers = {"X-Haven-Review-Phone": str(device.pairing_id)} if device else {}
    try:
        async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=22)) as client:
            async with client.request(
                "POST" if body else "GET", f"{base}/api/detections/{path}",
                params=params, headers=headers, allow_redirects=False,
                json=body.model_dump(mode="json", exclude_none=True) if body else None,
            ) as response:
                if response.status != 200:
                    face_review.fail(response.status if response.status in (403,404,409,410,422,503) else 502)
                return await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        face_review.fail()


async def inbox(base, limit, device=None):
    # Grouped history has the same read permission as ungrouped history.
    data = await _request(base, "groups/v1", params={"limit": limit})
    try:
        rows = TypeAdapter(list[Group]).validate_python(data)
        if len(rows) > limit or len({r.id for r in rows}) != len(rows):
            face_review.fail()
        for row in rows:
            if row.thumb_jpeg is not None:
                _jpeg(row.thumb_jpeg)
        result = [row.model_dump(mode="json") for row in rows]
    except ValueError:
        face_review.fail()
    if device:
        cameras = await conversation_db.pool.fetch("SELECT DISTINCT camera FROM face_detections ORDER BY camera")
        access = await conversation_db.pool.fetchval("""
            SELECT people_access FROM paired_devices
            WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL
        """, device.pairing_id)
        if access not in ("read", "review"):
            face_review.fail(403)
        result = dict(events=result, cameras=[r["camera"] for r in cameras], can_review=access == "review")
    return JSONResponse(result, headers=face_review._HEADERS)


async def related(base, event, *, group_revision=None, body=None, device=None):
    data = await _request(base, f"{event}/related/v1", device=device, body=body,
                          params=None if body else dict(group_revision=group_revision))
    try:
        if body:
            if not isinstance(data, list) or len(data) != len(body.items):
                face_review.fail()
            phone = device.pairing_id if device else None
            # Check the whole receipt against one consistent SQL snapshot.
            async with conversation_db.pool.acquire() as conn, conn.transaction(isolation="repeatable_read"):
                result = [await face_review._verify(i.id, i.command, phone, row, conn=conn)
                          for i, row in zip(body.items, data)]
        else:
            preview = Related.model_validate(data)
            if (preview.items[0].id != event or len({i.id for i in preview.items}) != len(preview.items)
                    or len({i.camera for i in preview.items}) != 1):
                face_review.fail()
            for item in preview.items:
                _jpeg(item.crop_jpeg)
            result = preview.model_dump(mode="json")
        await face_review._authorized(device)
        return JSONResponse(result, headers=face_review._HEADERS)
    except (ValueError, asyncpg.PostgresError):
        face_review.fail()


async def cleanup(base, body, device=None):
    apply = isinstance(body, Delete)
    if apply and device:
        face_review.fail(403)
    data = await _request(base, "cleanup/v1/apply" if apply else "cleanup/v1", body=body, device=device)
    try:
        result = (Deleted if apply else Cleanup).model_validate(data)
        if (result.camera, result.scope) != (body.camera, body.scope):
            face_review.fail()
        if not apply and (bool(result.token) != bool(result.events and not device)
                          or max(result.ignored, result.no_face, result.snapshots) > result.events):
            face_review.fail()
        await face_review._authorized(device)
        return JSONResponse(result.model_dump(mode="json", exclude_none=True), headers=face_review._HEADERS)
    except ValueError:
        face_review.fail()
