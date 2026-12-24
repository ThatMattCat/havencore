"""Per-camera policy review and opt-ins. This module has no delivery path."""

import hashlib
import hmac
import json
import secrets
import time
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import Field

from selene_agent.api import camera_setup
from selene_agent.api.camera_visits import PrivateRoute, deny, require_dashboard
from selene_agent.api.visit_models import Camera, Target
from selene_agent.autonomy.camera_policy import Sample, Settings, compare
from selene_agent.autonomy.camera_rules import Model
from selene_agent.services.camera_bridge import unique_fields
from selene_agent.utils import camera_alerts
from selene_agent.utils.device_registry import device_registry

# Stateless review bound to one agent process. The checked revision makes a save single use.
_KEY = secrets.token_bytes(32)
_EMPTY = Settings(schema_version=1, delivery="dry_run", timezone="UTC", rules=())


class Recipient(Model):
    pairing_id: UUID
    kind: Literal["phone", "room", "editor"]
    assignment: UUID | None = None


class Change(Model):
    schema_version: int = Field(ge=1, le=1)
    camera: Camera
    expected: int = Field(ge=0, le=2**53 - 1)
    action: Literal["preview", "save", "consent"]
    settings: Settings | None = None
    sample: Sample | None = None
    targets: tuple[Recipient, ...] | None = Field(None, max_length=128)
    review: str | None = Field(None, pattern=r"^[0-9]{10}\.[a-f0-9]{64}$")
    opted_in: bool | None = None


async def read_change(request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > 262144:
            deny(413)
        raw.extend(chunk)
    try:
        data = json.loads(raw, object_pairs_hook=unique_fields)
        item = Change.model_validate_json(json.dumps(data, allow_nan=False))
        if item.action == "consent":
            if item.opted_in is None or any(
                v is not None
                for v in (item.settings, item.targets, item.review, item.sample)
            ):
                deny(422)
        elif (
            item.opted_in is not None
            or item.settings is None
            or item.sample is None
            or (item.action == "save") != bool(item.review)
            or any(rule.camera != item.camera for rule in item.settings.rules)
            or not 1971 <= item.sample.at.year <= 9998
        ):
            deny(422)
        return item
    except (ValueError, RecursionError, OverflowError):
        deny(422)


def _dashboard(request: Request):
    require_dashboard(request, "camera-rules")


# Not mounted by the agent since the shadow service was removed (2026-12-24).
# The policy and alert tests save through it, so this goes with them.
router = APIRouter(
    prefix="/camera-rules", route_class=PrivateRoute, dependencies=[Depends(_dashboard)]
)


async def access(uid):
    rows = await device_registry._pool.fetch(
        """SELECT t.camera,t.kind FROM camera_policy_targets t JOIN paired_devices d USING(pairing_id)
           WHERE pairing_id=$1 AND NOT d.display AND d.revoked_at IS NULL AND
             ((t.kind='editor' AND t.camera=ANY(d.config_cameras)) OR
              (t.kind='phone' AND t.camera=ANY(d.visit_cameras)))
           ORDER BY t.camera""",
        uid,
    )
    return {
        "schema_version": 1,
        "edit": [r["camera"] for r in rows if r["kind"] == "editor"],
        "receive": [r["camera"] for r in rows if r["kind"] == "phone"],
    }


async def _options(conn, camera, uid):
    # Lock the involved devices in a consistent order. Grant removal and revocation
    # take the same device locks before deleting their target rows.
    rows = await conn.fetch(
        """SELECT d.pairing_id,d.label,d.display,d.assignment,d.area_id,
                  $1=ANY(d.visit_cameras) AS history,$1=ANY(d.config_cameras) AS setup
           FROM paired_devices d
           WHERE d.revoked_at IS NULL AND ($2::uuid IS NULL OR d.pairing_id=$2)
             AND (NOT d.display AND ($1=ANY(d.visit_cameras) OR $1=ANY(d.config_cameras))
                  OR d.display AND d.assignment IS NOT NULL AND d.area_id IS NOT NULL
                  AND (d.role_id IS NULL OR EXISTS (SELECT FROM permission_roles r
                       WHERE r.id=d.role_id AND 'alerts'=ANY(r.grants))))
           ORDER BY d.pairing_id FOR SHARE OF d""",
        camera,
        uid,
    )
    saved = await conn.fetch(
        """SELECT pairing_id,kind,assignment,opted_in FROM camera_policy_targets
           WHERE camera=$1 AND ($2::uuid IS NULL OR pairing_id=$2)""",
        camera,
        uid,
    )
    chosen = {
        Recipient(**{k: row[k] for k in Recipient.model_fields}): row["opted_in"]
        for row in saved
    }
    result = {}
    for row in rows:
        kinds = (
            ["room"]
            if row["display"]
            else [
                kind
                for kind, key in (("editor", "setup"), ("phone", "history"))
                if row[key]
            ]
        )
        for kind in kinds:
            target = Recipient(
                pairing_id=row["pairing_id"], kind=kind, assignment=row["assignment"]
            )
            result[target] = {
                "target": target.model_dump(mode="json"),
                "label": row["label"],
                "area": row["area_id"],
                "selected": target in chosen,
                "opted_in": chosen.get(target, False),
            }
    return result


def _proof(item, uid, options, stamp, fact_key):
    payload = [
        stamp,
        str(uid),
        item.model_dump(mode="json", by_alias=True, exclude={"review", "action"}),
        list(options.values()),
        fact_key,
    ]
    data = json.dumps(payload, sort_keys=True).encode()
    return stamp + "." + hmac.new(_KEY, data, hashlib.sha256).hexdigest()


async def _replace(conn, camera, targets, options):
    await conn.execute("DELETE FROM camera_policy_targets WHERE camera=$1", camera)
    await conn.executemany(
        """INSERT INTO camera_policy_targets(camera,pairing_id,kind,assignment,opted_in)
           VALUES ($1,$2,$3,$4,$5)""",
        [
            (camera, t.pairing_id, t.kind, t.assignment, options[t]["opted_in"])
            for t in targets
        ],
    )


async def policy(camera, uid=None, item=None):
    """None is trusted dashboard administration. Paired requests never see other devices."""
    if uid is None:
        if item and (item.targets is None or item.action == "consent"):
            deny(422)
        # Validate against approved camera service IDs. Never issue a setup operation.
        catalog = await camera_setup.setup_request()
        if not any(row.get("id") == camera for row in catalog.get("cameras", [])):
            deny(404)
    elif item and item.targets is not None:
        deny(403)

    # Never hold device locks across an upstream read. Recheck the editor
    # grant in the transaction before returning any comparison or saving.
    if item and item.settings:
        if uid and camera not in (await access(uid))["edit"]:
            deny(403)
        health = await camera_alerts.current_health()
        worker = health.cameras.get(camera) if health else None
        facts = worker.policy_facts if worker else None
        fact_key = facts.key() if facts else None
        unsupported = facts.unsupported(item.settings) if facts else None

    async with device_registry.transaction() as conn:
        # Serialize the initial revision too, without creating rows on reads or previews.
        await conn.execute("SELECT pg_advisory_xact_lock(7102,hashtext($1))", camera)
        options = await _options(conn, camera, uid)
        own = {t.kind: v for t, v in options.items() if v["selected"]}
        if uid and not own:
            deny(403)
        row = await conn.fetchrow(
            "SELECT * FROM camera_policies WHERE camera=$1", camera
        )
        revision = row["revision"] if row else 0
        result = {"schema_version": 1, "camera": camera, "revision": revision}
        settings = Settings.model_validate_json(row["settings"]) if row else _EMPTY
        if not item:
            if uid is None:
                result["options"] = list(options.values())
            elif "phone" in own:
                result["opted_in"] = own["phone"]["opted_in"]
            if uid is None or "editor" in own:
                result["settings"] = settings.model_dump(mode="json", by_alias=True)
            return result
        if item.action == "consent":
            if "phone" not in own:
                deny(403)
            if revision != item.expected:
                deny(409)
            await conn.execute(
                """UPDATE camera_policy_targets SET opted_in=$3
                   WHERE camera=$1 AND pairing_id=$2 AND kind='phone'""",
                camera,
                uid,
                item.opted_in,
            )
            await conn.execute(
                "UPDATE camera_policies SET revision=revision+1 WHERE camera=$1", camera
            )
            return dict(result, revision=revision + 1)
        if uid and "editor" not in own:
            deny(403)
        if revision != item.expected:
            deny(409)
        if item.targets is not None:
            if len(set(item.targets)) != len(item.targets):
                deny(422)
            if set(item.targets) - options.keys():
                deny(409)
        now = int(time.time())
        if item.action == "preview":
            try:
                cases = compare(camera, settings, item.settings, item.sample, facts)
            except (ValueError, OverflowError):
                deny(422)
            return dict(
                result,
                cases=cases,
                unsupported=unsupported,
                review=_proof(item, uid, options, str(now), fact_key),
            )
        stamp = item.review.split(".")[0]
        if not 0 <= now - int(stamp) < 300 or not secrets.compare_digest(
            item.review, _proof(item, uid, options, stamp, fact_key)
        ):
            deny(409)
        await conn.execute(
            """INSERT INTO camera_policies(camera,revision,settings,fact_key) VALUES ($1,$2,$3,$4)
               ON CONFLICT (camera) DO UPDATE SET revision=excluded.revision,
               settings=excluded.settings,fact_key=excluded.fact_key""",
            camera,
            revision + 1,
            item.settings.model_dump_json(by_alias=True),
            fact_key if unsupported == {} else None,
        )
        if item.targets is not None:
            await _replace(conn, camera, item.targets, options)
        return dict(result, revision=revision + 1)


@router.get("")
async def get_policy(target: Annotated[Target, Query()]):
    return await policy(target.camera)


@router.post("")
async def edit_policy(request: Request):
    item = await read_change(request)
    return await policy(item.camera, item=item)
