"""Explicit selections from the trusted dashboard.

One request carries the chosen items and the service does the loop. Every
item passes the same checks as its single action and gets its own result,
so one refusal never hides or undoes the others. Nothing here selects rows
by a query: a caller names each row, and each detection's revision too.
"""

import logging
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import gallery
import review
from db import db
from models import ACCESS_LEVEL_PATTERN

logger = logging.getLogger("face-recognition.bulk")

# Deleting is one SQL statement. A review reads and searches one photo for
# its preview and again for its write.
MAX_EVENTS = 200
MAX_REVIEWS = 25
MAX_IMAGES = 100
MAX_PEOPLE = 100


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _distinct(values):
    if len(set(values)) != len(values):
        raise ValueError("Name each item once")


def dashboard_only(phone):
    # Paired phones keep the single, previewed actions and their grants.
    if phone:
        raise HTTPException(403, "Dashboard only")


class Row(Strict):
    id: UUID
    revision: int = Field(strict=True, ge=0)


class Events(Strict):
    items: list[Row] = Field(min_length=1, max_length=MAX_EVENTS)

    @model_validator(mode="after")
    def check(self):
        _distinct([item.id for item in self.items])
        return self


class Ids(Strict):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_REVIEWS)

    @model_validator(mode="after")
    def check(self):
        _distinct(self.ids)
        return self


class Images(Ids):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_IMAGES)


class Access(Ids):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_PEOPLE)
    access_level: str = Field(pattern=ACCESS_LEVEL_PATTERN)


class Review(Strict):
    id: UUID
    command: review.Action


class Reviews(Strict):
    items: list[Review] = Field(min_length=1, max_length=MAX_REVIEWS)

    @model_validator(mode="after")
    def check(self):
        _distinct([item.id for item in self.items])
        _distinct([item.command.request_id for item in self.items])
        if any(item.command.action not in ("label", "dismiss", "undo") for item in self.items):
            # A correction or a new reference stays a single, inspected decision.
            raise ValueError("Label, dismiss or undo")
        if sum(item.command.name is not None for item in self.items) > 1:
            # The name must be unused. Label the rest with the new profile's ID.
            raise ValueError("Create one profile per request")
        return self


Deleted = Literal["deleted", "missing", "changed", "linked"]


async def delete_events(body: Events) -> dict:
    """Delete unlinked detections that are unchanged since the caller read them.

    The rule of the scoped cleanup applies to each row: a detection with a
    profile is never deleted here, and a row reviewed or relabeled after it
    was listed keeps its place. Snapshots shared with another row stay.
    """
    wanted = {item.id: item.revision for item in body.items}
    async with gallery.lock:
        async with db.pool.acquire() as conn, conn.transaction():
            rows = {row["id"]: row for row in await conn.fetch("""
                SELECT id, revision, person_id FROM face_detections
                WHERE id=ANY($1::uuid[]) ORDER BY id FOR UPDATE
            """, list(wanted))}
            status: dict[UUID, Deleted] = {}
            for key, revision in wanted.items():
                row = rows.get(key)
                status[key] = ("missing" if row is None
                               else "linked" if row["person_id"] is not None
                               else "changed" if row["revision"] != revision else "deleted")
            doomed = [rows[key] for key, state in status.items() if state == "deleted"]
            queued = await gallery.queue_removal(conn, doomed) if doomed else []
            if len(queued) != len(doomed):
                review.conflict()
        files = await gallery.cleanup([row["id"] for row in queued]) if queued else 0
    return dict(results=[dict(id=item.id, status=status[item.id]) for item in body.items],
                deleted=len(doomed), files_unlinked=files)


async def _each(keys, action, field):
    """Run one single-item action per key. Report its HTTP status in place of raising."""
    results = []
    for key, argument in keys:
        try:
            results.append({"id": key, "status": 200, field: await action(key, argument)})
        except HTTPException as error:
            results.append(dict(id=key, status=error.status_code))
        except Exception:
            # Earlier items may be committed. Never lose their results.
            logger.exception("Bulk %s failed for one detection", field)
            results.append(dict(id=key, status=500))
    return dict(results=results)


async def previews(body: Ids) -> dict:
    """The single v2 preview for each detection, with a smaller crop."""
    return await _each([(key, 256) for key in body.ids], review.preview, "preview")


async def reviews(body: Reviews) -> dict:
    """Each command is one independent v2 review with its own transaction and receipt.

    A label or dismissal applies to an open review only. A row that
    already has a name keeps its single, inspected review.
    """
    async def apply(key, command):
        return await review.apply(key, command, None, open_only=True)

    return await _each([(item.id, item.command) for item in body.items], apply, "receipt")
