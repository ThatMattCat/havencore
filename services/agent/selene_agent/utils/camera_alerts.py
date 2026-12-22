"""Camera inbox permissions shared by dispatch, authenticated pickup and receipts."""

import asyncio
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import UUID4, AwareDatetime, TypeAdapter

from selene_agent.api import camera_visits
from selene_agent.api.visit_models import Camera, Record, Revision
from selene_agent.autonomy.camera_policy import PolicyFacts
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.utils import config, reminders
from selene_agent.utils.camera_ids import CAMERA_ENTITY
from selene_agent.utils.device_registry import device_registry

if TYPE_CHECKING:
    from selene_agent.autonomy.engine import AutonomyEngine

_PINS = TypeAdapter(dict[Camera, Revision])


def enabled():
    """Only independently armed, exact policy revisions can deliver."""
    try:
        data = json.loads(
            config.AUTONOMY_CAMERA_ALERTS, object_pairs_hook=unique_fields
        )
        pins = _PINS.validate_python(data, strict=True)
        return pins if len(pins) <= 64 else {}
    except (ValueError, RecursionError):
        return {}


def now():
    return datetime.now(UTC)


class Source(Record):
    """Private writer fields. No shipped shadow or replay writer grants delivery."""

    producer: str | None = None
    run_id: UUID4 | None = None
    delivery_authorized: bool = False

    def binding(self, camera, mode, revision):
        if (
            mode == "production"
            and self.delivery_authorized
            and self.producer == "rtsp"
            and self.run_id
            and revision
        ):
            return {
                "camera": camera,
                "mode": mode,
                "producer": self.producer,
                "run_id": str(self.run_id),
                "config_revision": revision,
            }


class Worker(Source):
    status: str | None = None
    policy_facts: PolicyFacts | None = None


class Health(Record):
    schema_version: Literal[1]
    observed_at: AwareDatetime
    expires_at: AwareDatetime
    status: str
    mode: str | None = None
    revision: Revision | None = None
    paused: list[Camera] | None = None
    cameras: dict[Camera, Worker]

    def sources(self):
        if self.status != "ok" or self.paused is None:
            return {}
        return {
            camera: {"source": binding, "fact_key": worker.policy_facts.key()}
            for camera, worker in self.cameras.items()
            if camera not in self.paused
            and worker.status == "running"
            and worker.policy_facts
            and (binding := worker.binding(camera, self.mode, self.revision))
        }


@dataclass(frozen=True)
class Authority:
    """One short-lived private health read, fenced by the local engine lifetime."""

    engine: "AutonomyEngine"
    control: UUID
    observed_at: datetime
    expires_at: datetime
    sources: dict

    def current(self):
        return (
            self.observed_at <= now() < self.expires_at
            and self.control == self.engine.control_revision
            and not self.engine.is_paused()
            and not self.engine._shutdown.is_set()
        )

    def params(self, at):
        return json.dumps(enabled()), at, json.dumps(self.sources), self.control


async def current_health():
    try:
        async with asyncio.timeout(2):
            health = await camera_visits._read(Health, "/health")
    except (HTTPException, TimeoutError):
        return
    if (
        health.observed_at <= now() < health.expires_at
        and health.expires_at - health.observed_at <= timedelta(seconds=5)
    ):
        return health


async def authority(engine):
    if not engine or engine.is_paused() or engine._shutdown.is_set() or not enabled():
        return
    control = engine.control_revision
    health = await current_health()
    if not health:
        return
    result = Authority(
        engine, control, health.observed_at, health.expires_at, health.sources()
    )
    if result.current():
        return result


# Bind the decision to the current invitation, grant and assignment. The
# revision advances on policy edits, recipient edits and phone consent.
TARGETS = """
    SELECT t.camera, t.pairing_id, t.assignment, p.revision, p.settings, p.fact_key,
           d.camera_alert_endpoint, d.people_access IN ('read','review') AS people,
           t.camera=ANY(d.sound_cameras) AS sound,
           t.preview_since,
           CASE WHEN t.kind='room' AND t.preview_revision=p.revision
             AND (d.role_id IS NULL OR EXISTS (SELECT FROM permission_roles r
                  WHERE r.id=d.role_id AND 'alert_camera'=ANY(r.grants)))
             THEN t.preview_entity END AS preview_entity
    FROM camera_policy_targets t
    JOIN paired_devices d USING(pairing_id)
    JOIN camera_policies p USING(camera)
    WHERE d.revoked_at IS NULL AND p.fact_key IS NOT NULL
      AND p.revision=($1::jsonb->>t.camera)::bigint
      AND ((t.kind='phone' AND NOT d.display AND t.opted_in AND t.camera=ANY(d.visit_cameras))
        OR (t.kind='room' AND d.display AND t.assignment=d.assignment AND d.area_id IS NOT NULL
            AND (d.role_id IS NULL OR EXISTS (SELECT FROM permission_roles r
                 WHERE r.id=d.role_id AND 'alerts'=ANY(r.grants)))))
"""

# Check each member before grouping a digest or selecting its latest visit.
# An old visit with a missing binding can never match today's writer.
INBOX = f"""
    SELECT a.*, t.camera_alert_endpoint, t.settings, t.preview_entity, t.preview_since,
           v.crossings
    FROM camera_alerts a JOIN ({TARGETS}) t
      ON t.pairing_id=a.pairing_id AND t.camera=a.camera AND t.revision=a.policy_revision
      AND t.assignment IS NOT DISTINCT FROM a.assignment
    JOIN camera_alert_visits v ON v.visit_id=a.visit_id AND v.source=($3::jsonb->a.camera->'source')
      AND t.fact_key=($3::jsonb->a.camera->>'fact_key')
    WHERE a.control_revision=$4 AND a.expires_at>$2 AND (a.assignment IS NOT NULL OR
        ((NOT a.requires_people OR t.people) AND (NOT a.requires_sound OR t.sound)))
"""


async def approve_preview(uid, assignment, camera, revision, entity):
    """Local owner only. Never transfer a preview to an edited rule or an older event."""
    if entity is not None and (
        len(entity) > 255 or not re.fullmatch(CAMERA_ENTITY, entity)
    ):
        return False
    if not 1 <= revision < 2**63:
        return False
    return await device_registry._pool.fetchval(
        """UPDATE camera_policy_targets t
           SET preview_entity=$5, preview_revision=$4, preview_since=$6
           FROM paired_devices active LEFT JOIN permission_roles r ON r.id=active.role_id
           WHERE t.kind='room' AND t.pairing_id=$1 AND t.assignment=$2 AND t.camera=$3
             AND active.pairing_id=t.pairing_id AND active.display AND active.revoked_at IS NULL
             AND active.assignment=t.assignment AND active.area_id IS NOT NULL
             AND (active.role_id IS NULL OR ('alerts'=ANY(r.grants) AND 'alert_camera'=ANY(r.grants)))
             AND EXISTS (SELECT FROM camera_policies p WHERE p.camera=t.camera AND p.revision=$4)
           RETURNING true""",
        uid,
        assignment,
        camera,
        revision,
        entity,
        now(),
    )


async def room_targets(uid, assignment):
    pins = enabled()
    if not pins or not assignment:
        return []
    return await device_registry._pool.fetch(
        f"""SELECT camera, revision, preview_entity FROM ({TARGETS}) t
            WHERE pairing_id=$2 AND assignment=$3 ORDER BY camera""",
        json.dumps(pins),
        uid,
        assignment,
    )


_CAN_REGISTER = """EXISTS (
    SELECT FROM camera_policy_targets t WHERE t.pairing_id=d.pairing_id
      AND t.kind='phone' AND t.opted_in AND t.camera=ANY(d.visit_cameras)
)"""


async def set_endpoint(uid, endpoint):
    if endpoint is not None and not reminders.allowed(endpoint):
        return False
    # Registration never opts the phone in. Keep reminder and camera endpoints separate.
    return await device_registry._pool.fetchval(
        f"""UPDATE paired_devices d SET camera_alert_endpoint=$2
           WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL AND
             ($2::text IS NULL OR {_CAN_REGISTER})
           RETURNING true""",
        uid,
        endpoint,
    )


# A text grant cannot authorize media. Require the separate owner mapping
# for this exact delivery, including after any upstream wait.
_PREVIEW = """assignment IS NOT NULL AND preview_entity IS NOT NULL
    AND observed_at > preview_since AND observed_at <= $2"""


async def preview_entity(engine, uid, assignment, delivery_id):
    allowed = await authority(engine)
    if not allowed or not allowed.sources:
        return
    row = await device_registry._pool.fetchrow(
        f"""SELECT preview_entity, expires_at FROM ({INBOX}) a
            WHERE pairing_id=$5 AND assignment=$6 AND delivery_id=$7
              AND submitted_at IS NOT NULL AND posted_at IS NULL AND {_PREVIEW}""",
        *allowed.params(now()),
        uid,
        assignment,
        delivery_id,
    )
    if (
        row
        and allowed.current()
        and row["expires_at"] > now()
        and re.fullmatch(CAMERA_ENTITY, row["preview_entity"])
    ):
        return row["preview_entity"]


async def pickup(engine, uid, assignment=None, receipt=None):
    items = []
    result = {"schema_version": 1, "pairing_id": uid, "items": items}
    if assignment:
        result["assignment"] = assignment
    elif not receipt:
        result["can_register"] = bool(
            await device_registry._pool.fetchval(
                f"""SELECT {_CAN_REGISTER} FROM paired_devices d
                WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
                uid,
            )
        )

    allowed = await authority(engine)
    if not allowed or not allowed.sources:
        return result
    args = (*allowed.params(now()), uid, assignment)
    active = f"""SELECT * FROM ({INBOX}) a
        WHERE pairing_id=$5 AND assignment IS NOT DISTINCT FROM $6::uuid
          AND submitted_at IS NOT NULL AND (assignment IS NULL OR posted_at IS NULL)"""
    if receipt:
        await device_registry._pool.execute(
            f"""UPDATE camera_alerts a SET posted_at=$2 FROM ({active}) live
                WHERE live.delivery_id=$7 AND a.delivery_id=live.delivery_id
                  AND a.pairing_id=live.pairing_id AND a.posted_at IS NULL""",
            *args,
            receipt,
        )
        return

    rows = await device_registry._pool.fetch(
        f"""SELECT DISTINCT ON (delivery_id) id, delivery_id, camera, visit_id,
                   label, outcome, observed_at, expires_at, posted_at IS NOT NULL AS posted,
                   ({_PREVIEW}) AS preview, count(*) OVER (PARTITION BY delivery_id) AS count
            FROM ({active}) live ORDER BY delivery_id, observed_at DESC, visit_id""",
        *args,
    )
    if not allowed.current():
        return result
    at = now()
    for row in rows:
        if row["expires_at"] <= at:
            continue
        item = {
            key: row[key] for key in ("id", "delivery_id", "observed_at", "expires_at")
        }
        if assignment:
            item["message"] = "Camera activity"
            if row["preview"]:
                item["preview"] = True
        else:
            for key in ("camera", "visit_id", "label", "outcome", "posted", "count"):
                item[key] = row[key]
        items.append(item)
    return result
