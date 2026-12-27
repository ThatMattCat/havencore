"""Explicit selections from the trusted dashboard.

One request carries the chosen items and the service does the loop. Every
item passes the same checks as its single action and gets its own result,
so one refusal never hides or undoes the others. Nothing here selects rows
by a query: a caller names each row.
"""

from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from models import ACCESS_LEVEL_PATTERN

MAX_IMAGES = 100
MAX_PEOPLE = 100


def dashboard_only(phone):
    # Paired phones keep the single actions and their grants.
    if phone:
        raise HTTPException(403, "Dashboard only")


class Ids(BaseModel):
    model_config = ConfigDict(extra="forbid")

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
    access_level: str = Field(pattern=ACCESS_LEVEL_PATTERN)
