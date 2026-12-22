"""Camera inbox permissions shared by dispatch, authenticated pickup and receipts."""

import json
from datetime import UTC, datetime

from pydantic import TypeAdapter

from selene_agent.api.visit_models import Camera, Revision
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.utils import config, reminders
from selene_agent.utils.device_registry import device_registry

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


# Bind the decision to the current invitation, grant and assignment. The
# revision advances on policy edits, recipient edits and phone consent.
TARGETS = """
    SELECT t.camera, t.pairing_id, t.assignment, p.revision, p.settings,
           d.camera_alert_endpoint, d.people_access IN ('read','review') AS people,
           t.camera=ANY(d.sound_cameras) AS sound
    FROM camera_policy_targets t
    JOIN paired_devices d USING(pairing_id)
    JOIN camera_policies p USING(camera)
    WHERE d.revoked_at IS NULL AND p.revision=($1::jsonb->>t.camera)::bigint
      AND ((t.kind='phone' AND NOT d.display AND t.opted_in AND t.camera=ANY(d.visit_cameras))
        OR (t.kind='room' AND d.display AND t.assignment=d.assignment AND d.area_id IS NOT NULL
            AND (d.role_id IS NULL OR EXISTS (SELECT FROM permission_roles r
                 WHERE r.id=d.role_id AND 'alerts'=ANY(r.grants)))))
"""

# Shared displays can only receive an owner-approved generic announcement.
# Never reuse this relation for media or visit access.
INBOX = f"""
    SELECT a.*, t.camera_alert_endpoint, t.settings
    FROM camera_alerts a JOIN ({TARGETS}) t
      ON t.pairing_id=a.pairing_id AND t.camera=a.camera AND t.revision=a.policy_revision
      AND t.assignment IS NOT DISTINCT FROM a.assignment
    WHERE a.expires_at>$2 AND (a.assignment IS NOT NULL OR
        ((NOT a.requires_people OR t.people) AND (NOT a.requires_sound OR t.sound)))
"""


async def set_endpoint(uid, endpoint):
    if endpoint is not None and not reminders.allowed(endpoint):
        return False
    # Registration never opts the phone in. Keep reminder and camera endpoints separate.
    return await device_registry._pool.fetchval(
        """UPDATE paired_devices d SET camera_alert_endpoint=$2
           WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL AND
             ($2::text IS NULL OR EXISTS (
                SELECT FROM camera_policy_targets t WHERE t.pairing_id=d.pairing_id
                  AND t.kind='phone' AND t.opted_in AND t.camera=ANY(d.visit_cameras)))
           RETURNING true""",
        uid,
        endpoint,
    )


async def pickup(uid, assignment=None, receipt=None):
    args = (json.dumps(enabled()), now(), uid, assignment)
    active = f"""SELECT * FROM ({INBOX}) a
        WHERE pairing_id=$3 AND assignment IS NOT DISTINCT FROM $4::uuid
          AND submitted_at IS NOT NULL AND (assignment IS NULL OR posted_at IS NULL)"""
    if receipt:
        await device_registry._pool.execute(
            f"""UPDATE camera_alerts a SET posted_at=$2 FROM ({active}) live
                WHERE live.delivery_id=$5 AND a.delivery_id=live.delivery_id
                  AND a.pairing_id=live.pairing_id AND a.posted_at IS NULL""",
            *args,
            receipt,
        )
        return

    rows = await device_registry._pool.fetch(
        f"""SELECT DISTINCT ON (delivery_id) id, delivery_id, camera, visit_id,
                   label, outcome, observed_at, expires_at, posted_at IS NOT NULL AS posted,
                   count(*) OVER (PARTITION BY delivery_id) AS count
            FROM ({active}) live ORDER BY delivery_id, observed_at DESC, visit_id""",
        *args,
    )
    at = now()
    items = []
    for row in rows:
        if row["expires_at"] <= at:
            continue
        item = {
            key: row[key] for key in ("id", "delivery_id", "observed_at", "expires_at")
        }
        if assignment:
            item["message"] = "Camera activity"
        else:
            item.update(row)
        items.append(item)
    result = {"schema_version": 1, "pairing_id": uid, "items": items}
    if assignment:
        result["assignment"] = assignment
    return result
