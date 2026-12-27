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
from fastapi.responses import JSONResponse
from pydantic import Field, model_validator

from selene_agent.api.face_gallery import NO_STORE, Strict, fail
from selene_agent.utils.conversation_db import conversation_db

# The face service repeats these limits.
MAX_IMAGES = 100
MAX_PEOPLE = 100
QUICK = aiohttp.ClientTimeout(total=30)
SLOW = aiohttp.ClientTimeout(total=120)

Count = Annotated[int, Field(strict=True, ge=0)]


class Ids(Strict):
    ids: list[UUID] = Field(min_length=1)

    @model_validator(mode="after")
    def check(self):
        if len(set(self.ids)) != len(self.ids):
            raise ValueError("Name each item once")
        return self


class Images(Ids):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_IMAGES)


class Access(Ids):
    ids: list[UUID] = Field(min_length=1, max_length=MAX_PEOPLE)
    access_level: Literal["unknown", "resident", "guest", "blocked"]


class Withdrawal(Strict):
    id: UUID
    status: Literal["deleted", "missing", "protected", "failed"]


class Withdrawn(Strict):
    results: list[Withdrawal]
    deleted: Count


class Level(Strict):
    id: UUID
    status: Literal["updated", "missing"]


class Levels(Strict):
    results: list[Level]
    updated: Count


async def _send(base, path, body, timeout=QUICK):
    try:
        async with aiohttp.ClientSession(timeout=timeout) as client:
            async with client.post(f"{base}/api/{path}", allow_redirects=False,
                                   json=body.model_dump(mode="json")) as response:
                if response.status != 200:
                    fail(response.status if response.status in (400, 403, 404, 409, 410, 422, 503) else 502)
                return await response.json()
    except (aiohttp.ClientError, TimeoutError, ValueError):
        fail()


def _ordered(model, data, ids):
    """Accept only a reply that names exactly the requested items, in order."""
    result = model.model_validate(data)
    if [item.id for item in result.results] != list(ids):
        fail()
    return result


async def _present(table, ids, extra="", *args):
    rows = await conversation_db.pool.fetch(
        f"SELECT id FROM {table} WHERE id=ANY($1::uuid[]){extra}", ids, *args,
    )
    return {row["id"] for row in rows}


def _statuses(result, unconfirmed):
    return [dict(id=str(item.id), status="unconfirmed" if item.id in unconfirmed else item.status)
            for item in result.results]


async def delete_images(base, person: UUID, body: Images):
    data = await _send(base, f"people/{person}/images/bulk/v1/delete", body, SLOW)
    try:
        result = _ordered(Withdrawn, data, body.ids)
        gone = [item.id for item in result.results if item.status == "deleted"]
        # A photo reported as removed must be absent from SQL.
        left = await _present("face_images", gone) if gone else set()
        results = _statuses(result, left)
        return JSONResponse(dict(results=results, deleted=sum(r["status"] == "deleted" for r in results)),
                            headers=NO_STORE)
    except (ValueError, asyncpg.PostgresError):
        fail()


async def set_access(base, body: Access):
    data = await _send(base, "people/bulk/v1/access", body)
    try:
        result = _ordered(Levels, data, body.ids)
        changed = [item.id for item in result.results if item.status == "updated"]
        saved = await _present("people", changed, " AND access_level=$2", body.access_level) if changed else set()
        results = _statuses(result, set(changed) - saved)
        return JSONResponse(dict(results=results, updated=sum(r["status"] == "updated" for r in results)),
                            headers=NO_STORE)
    except (ValueError, asyncpg.PostgresError):
        fail()
