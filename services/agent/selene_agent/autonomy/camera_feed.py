"""Opt-in autonomy consumer for the authenticated camera change cursor."""

import asyncio
import logging
import re
from datetime import timedelta
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import AwareDatetime, Field

from selene_agent.api import camera_visits, rooms
from selene_agent.api.visit_models import (
    Camera,
    Record,
    Revision,
    SourceObservation,
    Visit,
)
from selene_agent.autonomy import camera_delivery
from selene_agent.autonomy.camera_rules import Model, Presence
from selene_agent.utils import camera_alerts as inbox
from selene_agent.utils import config
from selene_agent.utils.device_registry import device_registry as registry

logger = logging.getLogger(__name__)


class Notice(Model):
    schema_version: int = Field(ge=1, le=1)
    event_id: UUID
    visit_id: UUID
    revision: Revision
    camera: Camera
    change: Literal[
        "opened", "updated", "settling", "closed", "amended", "split", "merged"
    ]
    observed_at: AwareDatetime


class Changes(Model):
    schema_version: int = Field(ge=1, le=1)
    items: tuple[Notice, ...] = Field(max_length=100)
    next: UUID | None


class Observation(SourceObservation):
    sound_group_id: UUID | None = None


class Snapshot(Visit):
    notice: Notice | None
    observations: list[Observation] = Field(max_length=512)


class Producer(Record):
    producer: str


class Health(Record):
    schema_version: Literal[1]
    observed_at: AwareDatetime
    expires_at: AwareDatetime
    status: Literal["ok", "degraded"]
    cameras: dict[Camera, Producer]

    def available(self, camera):
        # Mirrored legacy bursts must stay on their existing alert path.
        source = self.cameras.get(camera)
        return (
            self.observed_at <= inbox.now() < self.expires_at
            and source is not None
            and source.producer in ("ha", "microphone", "fixture")
        )


async def presence():
    """Only an explicitly mapped whole-house estimate. Never infer presence from a face."""
    entity = config.AUTONOMY_CAMERA_PRESENCE
    if not entity:
        return ()
    if re.fullmatch(r"binary_sensor\.[a-z0-9_]{1,200}", entity):
        try:
            async with asyncio.timeout(2), rooms._client() as client:
                state = await rooms._rest(client, "states/" + entity)
                stamp = rooms._timestamp(
                    state.get("last_reported") or state.get("last_updated")
                )
                if (
                    state["entity_id"] == entity
                    and stamp
                    and not state.get("attributes", {}).get("assumed_state")
                ):
                    return (
                        Presence(
                            state={"on": "home", "off": "away"}[state["state"]],
                            at=stamp,
                        ),
                    )
        except (HTTPException, TimeoutError, KeyError, TypeError, AttributeError):
            pass
    return (Presence(state="unavailable", at=inbox.now()),)


async def _resolve(notice):
    try:
        async with asyncio.timeout(2):
            visit = await camera_visits._read(Snapshot, f"/visits/{notice.visit_id}")
    except HTTPException as error:
        if error.status_code == 404:
            return
        raise
    if (
        visit.notice == notice
        and visit.revision == notice.revision
        and visit.visit_id == notice.visit_id
        and visit.camera == notice.camera
        and visit.end_reason in (None, "quiet", "limit")
        and max(
            (o.observed_at for o in visit.observations if o.validity == "current"),
            default=None,
        )
        == notice.observed_at
    ):
        return visit


async def _poll(since, active):
    pool = registry._pool
    cursor = await pool.fetchval("SELECT event_id FROM camera_alert_cursor")
    params = {"limit": 100}
    if cursor:
        params["after"] = str(cursor)
    try:
        page = await camera_visits._read(Changes, "/changes", **params)
    except HTTPException as error:
        if error.status_code == 400 and cursor:
            # A replaced camera database has a new cursor namespace.
            await pool.execute(
                "UPDATE camera_alert_cursor SET event_id=NULL WHERE event_id=$1", cursor
            )
        raise
    at, pins = inbox.now(), inbox.enabled()
    latest = {}
    for item in page.items:
        if (
            item.camera in pins
            and item.observed_at >= since
            and timedelta(0) <= at - item.observed_at < camera_delivery.FRESH
            and item.change in ("opened", "updated", "settling", "closed")
        ) and (
            item.visit_id not in latest
            or latest[item.visit_id].revision < item.revision
        ):
            latest[item.visit_id] = item

    if latest:
        occupants = await presence()
        health = await camera_visits._read(Health, "/health")
        pending = [item for item in latest.values() if health.available(item.camera)]
        retry = False
        # Resolve small batches concurrently. Commit in feed order so that
        # cross-camera decisions are independent of network completion order.
        for start in range(0, len(pending), 4):
            if not active():
                return False
            visits = await asyncio.gather(
                *(_resolve(item) for item in pending[start : start + 4]),
                return_exceptions=True,
            )
            for visit in visits:
                if isinstance(visit, (HTTPException, TimeoutError)):
                    retry = True
                elif isinstance(visit, BaseException):
                    raise visit
                elif visit:
                    if not health.available(visit.camera):
                        retry = True
                        continue
                    try:
                        await camera_delivery.record(visit, occupants, since, active)
                    except ValueError:
                        logger.warning("Rejected inconsistent camera visit or policy")
        if retry or not health.observed_at <= inbox.now() < health.expires_at:
            logger.warning("Camera visit read unavailable, retrying fresh notices")
            return False
    if page.items and active():
        await pool.execute(
            "UPDATE camera_alert_cursor SET event_id=$1 WHERE event_id IS NOT DISTINCT FROM $2",
            page.items[-1].event_id,
            cursor,
        )
    return page.next is not None


async def dispatch(active, since=None):
    if await registry._pool.fetchval(
        """SELECT EXISTS (SELECT FROM camera_alerts WHERE submitted_at IS NULL
            AND due_at <= $1 AND expires_at > $1)""",
        inbox.now(),
    ):
        health = await camera_visits._read(Health, "/health")
        await camera_delivery.dispatch(active, health, since)


async def run(engine):
    """A slow camera or lost hint cannot stall agenda dispatch or trigger a general notifier."""
    cleanup = inbox.now()
    while not engine._shutdown.is_set():
        revision = engine.control_revision

        def active(revision=revision):
            return (
                not engine.is_paused()
                and revision == engine.control_revision
                and not engine._shutdown.is_set()
            )

        delay = 2
        try:
            if cleanup <= inbox.now():
                await registry.expire_camera_alerts(registry._pool)
                cleanup = inbox.now() + timedelta(minutes=5)
            if active():
                since = engine.camera_resume_at
                if await _poll(since, active):
                    delay = 0.1
                if active():
                    await dispatch(active, since)
        except Exception:  # noqa: BLE001 - isolate failures from the agenda loop
            # No request paths, camera names, device identifiers or upstream error text.
            logger.warning("Camera alert processing unavailable, will retry")
        try:
            await asyncio.wait_for(engine._shutdown.wait(), delay)
        except TimeoutError:
            pass
