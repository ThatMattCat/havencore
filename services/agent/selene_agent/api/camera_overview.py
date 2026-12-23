"""Dashboard camera discovery and explicitly requested HA stills.

A shadow source, a person sensor and a phone grant are independent of this list.
"""

import asyncio
import re
from hashlib import sha256

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.api import cameras, rooms, visitors
from selene_agent.api.camera_visits import PrivateRoute, deny, require_dashboard
from selene_agent.autonomy import db
from selene_agent.utils import agent_state, config
from selene_agent.utils.camera_ids import CAMERA_ENTITY
from selene_agent.utils.conversation_db import conversation_db

_PREFIX = "dashboard.still."


def _dashboard(request: Request):
    require_dashboard(request, "cameras")


router = APIRouter(prefix="/cameras", dependencies=[Depends(_dashboard)], route_class=PrivateRoute)


def _camera(entity):
    return isinstance(entity, str) and len(entity) <= 255 and re.fullmatch(CAMERA_ENTITY, entity)


async def _read_ha(registry=False):
    """A missing registry permission must not hide state-only cameras, or vice versa."""
    try:
        async with rooms._client() as client:
            if registry:
                if not config.HA_WS_URL:
                    return None
                rows = (await rooms._registries(client, "entity"))["entity"]
            else:
                rows = await rooms._rest(client, "states")
            if not isinstance(rows, list):
                return None
            return {
                row["entity_id"]: row
                for row in rows
                if isinstance(row, dict) and _camera(row.get("entity_id"))
            }
    except HTTPException:
        return None


def _status(entry, state):
    if entry.get("disabled_by") is not None:
        return "disabled"
    if (state.get("attributes") or {}).get("restored"):
        return "unavailable"
    if state.get("state") == "off":
        return "off"
    return (
        "available"
        if state.get("state") in ("idle", "streaming", "recording", "on")
        else "unavailable"
    )


def _identity(entity, entry):
    # Keep registry IDs server-side. A replacement under the same name needs fresh consent.
    parts = [entity, entry.get("id") or "", entry.get("device_id") or ""]
    return sha256("\0".join(parts).encode()).hexdigest()


def _name(entity, entry, state):
    for value in (
        (state.get("attributes") or {}).get("friendly_name"),
        entry.get("name"),
        entry.get("original_name"),
    ):
        if isinstance(value, str) and value.isprintable() and value.strip():
            return value.strip()[:128]
    return entity.removeprefix("camera.").replace("_", " ").capitalize()


async def _sensors():
    # Optional legacy hints. Never add inferred *_clear entities to the HA catalog.
    try:
        async with asyncio.timeout(2):
            rows = await cameras._list_face_cameras()
    except TimeoutError:
        return {}
    return {
        row["camera_entity"]: row["sensor_entity"]
        for row in rows
        if isinstance(row, dict)
        and _camera(row.get("camera_entity"))
        and isinstance(row.get("sensor_entity"), str)
        and re.fullmatch(r"binary_sensor\.[a-z0-9_]+", row["sensor_entity"])
    }


@router.get("/overview")
async def overview():
    states, entries, sensors, zones = await asyncio.gather(
        _read_ha(), _read_ha(registry=True), _sensors(), db.list_camera_zones()
    )
    saved = {}
    if conversation_db.pool:
        rows = await conversation_db.pool.fetch(
            "SELECT key, value FROM agent_state WHERE starts_with(key, $1)", _PREFIX
        )
        saved = {r["key"][len(_PREFIX) :]: r["value"] for r in rows}
    by_entity = {row["camera_entity"]: row for row in zones}
    discovered = set(states or {}) | set(entries or {})
    result = []
    for entity in sorted(discovered | set(by_entity) | set(saved)):
        if not _camera(entity):
            continue
        state = (states or {}).get(entity, {})
        entry = (entries or {}).get(entity, {})
        zone = by_entity.get(entity, {})
        status = _status(entry, state)
        if entity not in discovered:
            status = "missing" if states is not None and entries is not None else "unverified"
        elif states is None and status != "disabled":
            status = "unverified"
        identity = _identity(entity, entry)
        result.append(
            {
                "camera_entity": entity,
                "name": _name(entity, entry, state),
                "status": status,
                "sensor_entity": sensors.get(entity),
                "zone": zone.get("zone"),
                "zone_label": zone.get("zone_label"),
                "source_revision": identity,
                "preview_enabled": entity in saved,
                "preview_changed": entity in saved and saved[entity] != identity,
            }
        )
    return {
        "cameras": result,
        "zones": sorted({row["zone"] for row in zones if row.get("zone")}),
        "states_available": states is not None,
        "registry_available": entries is not None,
        "settings_available": bool(conversation_db.pool),
    }


class Preview(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    enabled: bool
    source_revision: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")


async def _available(entity):
    states, entries = await asyncio.gather(_read_ha(), _read_ha(registry=True))
    if states is None:
        deny(503)
    entry = (entries or {}).get(entity, {})
    if _status(entry, states.get(entity, {})) != "available":
        deny(409)
    return _identity(entity, entry)


@router.put("/{entity}/preview")
async def preview(entity: str, body: Preview):
    if not _camera(entity):
        deny(422)
    if not conversation_db.pool:
        deny(503)
    key = _PREFIX + entity
    if body.enabled:
        identity = await _available(entity)
        if identity != body.source_revision:
            deny(409)
        # Do not overwrite a stale binding. The owner can always turn it off first.
        await conversation_db.pool.execute(
            "INSERT INTO agent_state (key, value) VALUES ($1, $2) ON CONFLICT DO NOTHING",
            key,
            identity,
        )
        saved = await agent_state.get_state(key)
        if not saved or saved[0] != identity:
            deny(409)
    else:
        await conversation_db.pool.execute("DELETE FROM agent_state WHERE key=$1", key)
    return {"camera_entity": entity, "preview_enabled": body.enabled}


@router.get("/{entity}/snapshot")
async def snapshot(entity: str):
    if not _camera(entity):
        deny(422)
    key = _PREFIX + entity
    saved = await agent_state.get_state(key)
    if not saved or saved[0] != await _available(entity):
        deny(403)
    result = await visitors._download(await visitors._camera_url(entity), camera=True)
    # Disable or disable/re-enable during a slow fetch invalidates the pending response.
    if saved != await agent_state.get_state(key):
        deny(403)
    return result
