"""Dashboard-only relay for explicit selections on the face service.

One request names the chosen items. The face service does the loop and
reports each item. A reported change is relayed only after it shows in
SQL, and an item that fails that check is marked while the others keep
their results. Paired phones have no route here.
"""

from typing import Annotated, Literal
from uuid import UUID

import aiohttp
import asyncpg
from fastapi import HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.api import face_review
from selene_agent.utils.conversation_db import conversation_db

# The face service repeats these limits. Deleting is one SQL statement.
# A review reads and searches one photo for its preview and again for its write.
MAX_EVENTS = 200
MAX_REVIEWS = 25
MAX_IMAGES = 100
MAX_PEOPLE = 100
MAX_MATCHING = 5000
QUICK = aiohttp.ClientTimeout(total=30)
SLOW = aiohttp.ClientTimeout(total=120)
FILTERS = frozenset((
    "camera", "since_seconds_ago", "person_id", "review_state", "linked", "outcome",
    "captured_after", "captured_before", "min_quality", "below_quality",
))
# A per-item status the dashboard can explain. Anything else is a failed relay.
_ITEM_STATUS = (404, 409, 410, 422, 503)

Count = Annotated[int, Field(strict=True, ge=0)]
State = Literal["auto", "pending", "confirmed", "rejected"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _distinct(values):
    if len(set(values)) != len(values):
        raise ValueError("Name each item once")


class Row(Strict):
    id: UUID
    revision: Count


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
    access_level: Literal["unknown", "resident", "guest", "blocked"]


class Review(Strict):
    id: UUID
    command: face_review.Action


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


class Key(Row):
    linked: bool = Field(strict=True)
    open: bool = Field(strict=True)
    outcome: Literal["identified", "unknown", "no_face", "uncertain"]
    review_state: State


class Matching(Strict):
    total: Count
    truncated: bool = Field(strict=True)
    items: list[Key] = Field(max_length=MAX_MATCHING)


class Facets(Strict):
    total: Count
    open: Count
    linked: Count
    unlinked: Count
    cameras: dict[str, int]
    outcomes: dict[Literal["identified", "unknown", "no_face", "uncertain"], int]
    review_states: dict[State, int]
    people: dict[UUID, int]


class Removal(Strict):
    id: UUID
    status: Literal["deleted", "missing", "changed", "linked"]


class Removed(Strict):
    results: list[Removal]
    deleted: Count
    files_unlinked: Count


class Withdrawal(Strict):
    id: UUID
    status: Literal["deleted", "missing", "protected", "failed"]


class Withdrawn(Strict):
    results: list[Withdrawal]
    deleted: Count
    removed: Count


class Level(Strict):
    id: UUID
    status: Literal["updated", "missing"]


class Levels(Strict):
    results: list[Level]
    updated: Count


class Outcome(Strict):
    id: UUID
    status: int = Field(strict=True, ge=200, le=599)
    preview: dict | None = None
    receipt: dict | None = None


class Outcomes(Strict):
    results: list[Outcome]


def _reply(result):
    return JSONResponse(result, headers=face_review._HEADERS)


async def _send(base, method, path, *, body=None, params=None, timeout=QUICK):
    try:
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.request(
                method, f"{base}/api/{path}", params=params, allow_redirects=False,
                json=body.model_dump(mode="json", exclude_none=True) if body else None,
            ) as response:
                if response.status != 200:
                    face_review.fail(response.status if response.status in (400, 403, *_ITEM_STATUS) else 502)
                return await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        face_review.fail()


def _ordered(model, data, ids):
    """Accept only a reply that names exactly the requested items, in order."""
    result = model.model_validate(data)
    if [item.id for item in result.results] != list(ids):
        face_review.fail()
    return result


async def _present(table, ids, extra="", *args):
    rows = await conversation_db.pool.fetch(
        f"SELECT id FROM {table} WHERE id=ANY($1::uuid[]){extra}", ids, *args,
    )
    return {row["id"] for row in rows}


def _statuses(result, unconfirmed):
    return [dict(id=str(item.id), status="unconfirmed" if item.id in unconfirmed else item.status)
            for item in result.results]


async def _selection(base, path, model, params):
    if set(params) - FILTERS - {"limit"}:
        raise HTTPException(422, "Unsupported filter")
    data = await _send(base, "GET", path, params=params)
    try:
        return _reply(model.model_validate(data).model_dump(mode="json"))
    except ValueError:
        face_review.fail()


async def matching(base, params):
    """IDs and row versions of every detection the history filters match."""
    return await _selection(base, "detections/matching/v1", Matching, params)


async def facets(base, params):
    if "limit" in params:
        raise HTTPException(422, "Unsupported filter")
    return await _selection(base, "detections/facets/v1", Facets, params)


async def delete_events(base, body: Events):
    data = await _send(base, "POST", "detections/bulk/v1/delete", body=body)
    try:
        result = _ordered(Removed, data, [item.id for item in body.items])
        gone = [item.id for item in result.results if item.status in ("deleted", "missing")]
        # A row reported as removed must be absent from SQL.
        left = await _present("face_detections", gone) if gone else set()
        results = _statuses(result, left)
        return _reply(dict(results=results, deleted=sum(r["status"] == "deleted" for r in results),
                           files_unlinked=result.files_unlinked))
    except (ValueError, asyncpg.PostgresError):
        face_review.fail()


async def previews(base, body: Ids):
    data = await _send(base, "POST", "detections/bulk/v1/preview", body=body, timeout=SLOW)
    try:
        result = _ordered(Outcomes, data, body.ids)
    except ValueError:
        face_review.fail()
    results = []
    for item in result.results:
        entry = dict(id=str(item.id), status=item.status if item.status in _ITEM_STATUS else 502)
        if item.status == 200:
            try:
                entry.update(status=200, preview=face_review.checked_preview(item.preview, item.id))
            except (ValueError, HTTPException):
                # Never relay a crop or token that fails the single preview's checks.
                pass
        results.append(entry)
    return _reply(dict(results=results))


async def reviews(base, body: Reviews):
    data = await _send(base, "POST", "detections/bulk/v1/review", body=body, timeout=SLOW)
    try:
        result = _ordered(Outcomes, data, [item.id for item in body.items])
        results = []
        # Check every receipt against one consistent SQL snapshot.
        async with conversation_db.pool.acquire() as conn, conn.transaction(isolation="repeatable_read"):
            for item, reply in zip(body.items, result.results):
                entry = dict(id=str(item.id), status=reply.status if reply.status in _ITEM_STATUS else 502)
                if reply.status == 200:
                    try:
                        receipt = await face_review._verify(item.id, item.command, None, reply.receipt, conn=conn)
                        entry.update(status=200, receipt=receipt)
                    except HTTPException as error:
                        entry["status"] = error.status_code
                results.append(entry)
        return _reply(dict(results=results))
    except (ValueError, asyncpg.PostgresError):
        face_review.fail()


async def delete_images(base, person: UUID, body: Images):
    data = await _send(base, "POST", f"people/{person}/images/bulk/v1/delete", body=body, timeout=SLOW)
    try:
        result = _ordered(Withdrawn, data, body.ids)
        gone = [item.id for item in result.results if item.status == "deleted"]
        left = await _present("face_images", gone) if gone else set()
        results = _statuses(result, left)
        return _reply(dict(results=results, deleted=sum(r["status"] == "deleted" for r in results),
                           removed=result.removed))
    except (ValueError, asyncpg.PostgresError):
        face_review.fail()


async def set_access(base, body: Access):
    data = await _send(base, "POST", "people/bulk/v1/access", body=body)
    try:
        result = _ordered(Levels, data, body.ids)
        changed = [item.id for item in result.results if item.status == "updated"]
        saved = await _present("people", changed, " AND access_level=$2", body.access_level) if changed else set()
        results = _statuses(result, set(changed) - saved)
        return _reply(dict(results=results, updated=sum(r["status"] == "updated" for r in results)))
    except (ValueError, asyncpg.PostgresError):
        face_review.fail()
