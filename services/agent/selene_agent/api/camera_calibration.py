"""Dashboard-only rehearsal. Every run owns an independent fake HA device."""

import json
import secrets
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Annotated, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from selene_agent.api.camera_visits import PrivateRoute, deny, require_dashboard
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.services.camera_calibration import (
    EXAMPLES,
    Conflict,
    Mode,
    Preview,
    Simulation,
)

router = APIRouter(prefix="/camera-calibration", route_class=PrivateRoute)
Token = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{32}$")]


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    schema_version: int = Field(ge=1, le=1)


class Start(Command):
    action: Literal["start"]
    example: str


class Read(Command):
    action: Literal["read"]
    run: Token


class Review(Command):
    action: Literal["review"]
    run: Token
    expected: int
    operation: Literal["apply", "restore"]
    mode: Mode


class Confirm(Command):
    action: Literal["confirm"]
    run: Token
    review: Token
    approved: bool


_COMMAND = TypeAdapter(Annotated[Start | Read | Review | Confirm, Field(discriminator="action")])


@dataclass
class Approval:
    token: str
    expires: float
    preview: Preview
    mode: Mode


@dataclass
class Run:
    simulation: Simulation
    expires: float
    approval: Approval | None = None


# Ephemeral fixtures only. A process restart or eviction discards the fake
# device and its proof together. Never use this store for physical changes.
_runs: OrderedDict[str, Run] = OrderedDict()


def dispatch(command, now):
    if isinstance(command, Start):
        if command.example not in EXAMPLES:
            deny(422)
        key = secrets.token_urlsafe(24)
        if len(_runs) >= 128:
            _runs.popitem(last=False)
        run = _runs[key] = Run(Simulation(EXAMPLES[command.example]), now + 900)
    else:
        key = command.run
        run = _runs.get(key)
        if not run or now >= run.expires:
            _runs.pop(key, None)
            deny(410)

    sim = run.simulation
    approval, run.approval = run.approval, None
    result = {"schema_version": 1, "simulation": True, "run": key}
    if isinstance(command, Confirm):
        if (
            not command.approved
            or not approval
            or approval.token != command.review
            or now >= approval.expires
        ):
            deny(409)
        try:
            preview = sim.confirm(approval.preview, approval.mode)
        except Conflict:
            deny(409)
    else:
        preview = sim.read()
        if isinstance(command, Review):
            if (
                not preview
                or preview.current.revision != command.expected
                or not preview.change
                or preview.change.operation != command.operation
            ):
                deny(409)
            run.approval = Approval(
                secrets.token_urlsafe(24),
                min(now + 90, run.expires),
                preview,
                command.mode,
            )
            result.update(review=run.approval.token, mode=command.mode)
    return {
        **result,
        "preview": preview,
        "status": sim.status if preview else "unavailable",
        "timed_out": sim.timed_out,
    }


@router.post("")
async def simulate(request: Request):
    require_dashboard(request, "camera-calibration")
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 2048:
            deny(413)
        raw.extend(chunk)
    try:
        command = _COMMAND.validate_python(json.loads(raw, object_pairs_hook=unique_fields))
    except (ValueError, RecursionError, OverflowError):
        deny(422)
    # No suspension between consuming the proof and checking the write.
    return dispatch(command, time.monotonic())
