"""Trusted dashboard setup and private supervisor transport. No HA device writes."""

import asyncio
import json
import re
from pathlib import Path

import aiohttp
from fastapi import APIRouter, Depends, Request

from selene_agent.api.camera_visits import (
    PrivateRoute,
    _request,
    deny,
    require_dashboard,
)
from selene_agent.services.camera_bridge import ROOT, unique_fields
from selene_agent.services.camera_ha import Bindings, Inventory
from selene_agent.utils import config
from selene_agent.utils.ha_socket import authenticated_socket

_SETUP = Path("/run/camera-setup/setup")
_ENTITY = re.compile(r"(camera|binary_sensor|event|number|select|switch)\.[a-z0-9_]{1,200}")


def _dashboard(request: Request):
    require_dashboard(request, "camera-setup")


router = APIRouter(prefix="/camera-setup", dependencies=[Depends(_dashboard)], route_class=PrivateRoute)


def _bindings():
    path = ROOT / "bindings.json"
    if path.is_file():
        with path.open("rb") as file:
            data = file.read(262145)
        if len(data) > 262144:
            raise ValueError
        return Bindings.model_validate(json.loads(data, object_pairs_hook=unique_fields))
    return None


def devices(entries, states, bindings):
    """Group by HA device. Names never confer a role. Omit registry IDs and raw attributes."""
    current = {s["entity_id"]: s for s in states}
    ids = {e.get("device_id") for e in entries if e["entity_id"].startswith("camera.")}
    groups = {}
    mapped = {}
    if bindings:
        inventory = Inventory(bindings, entries, states)
        for camera in bindings.cameras:
            for item in camera.inputs:
                mapped[item.registry_id] = {
                    "camera": camera.id,
                    "input": item.id,
                    "status": inventory.status[camera.id][item.id],
                }
    for entry in entries:
        entity = entry["entity_id"]
        device = entry.get("device_id")
        binding = mapped.get(entry["id"])
        if not _ENTITY.fullmatch(entity) or not (binding or device and device in ids):
            continue
        state = current.get(entity, {})
        status = (
            "disabled"
            if entry.get("disabled_by") is not None
            else (
                "unavailable"
                if state.get("state") in (None, "unknown", "unavailable")
                else "available"
            )
        )
        row = {"entity": entity, "status": status}
        if binding:
            row.update(binding)
        group = groups.setdefault(device, [])
        if len(group) < 128:
            group.append(row)
    return list(groups.values())[:64]


async def discover():
    if not config.HA_WS_URL or not config.HAOS_TOKEN:
        return None
    try:
        async with (
            asyncio.timeout(5),
            aiohttp.ClientSession() as client,
            authenticated_socket(client, auth_timeout=3, max_msg_size=8 << 20) as ws,
        ):

            async def snapshot(seq, command):
                await ws.send_json({"id": seq, "type": command})
                frame = await ws.receive_json()
                if frame["type"] != "result" or frame["id"] != seq or not frame["success"]:
                    raise ValueError
                return frame["result"]

            entries = await snapshot(1, "config/entity_registry/list")
            states = await snapshot(2, "get_states")
            return devices(entries, states, await asyncio.to_thread(_bindings))
    except (
        ValueError,
        KeyError,
        AttributeError,
        TypeError,
        OSError,
        TimeoutError,
        aiohttp.ClientError,
    ):
        return None


async def setup_request(body=None):
    data = await _request("/setup", {}, credential=_SETUP, edit=body)
    try:
        response = json.loads(data)
        if isinstance(response, dict) and response.get("schema_version") == 1:
            return response
    except (ValueError, RecursionError):
        pass
    deny(502)


@router.get("")
async def catalog():
    result = await setup_request()
    result["devices"] = await discover()
    return result


async def read_change(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(chunk) + len(raw) > 65536:
            deny(413)
        raw.extend(chunk)
    try:
        body = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        deny(422)
    if not isinstance(body, dict) or body.get("action") not in (
        "pause",
        "test",
        "preview",
        "publish",
    ):
        deny(422)
    return body


@router.post("")
async def change(request: Request):
    return await setup_request(await read_change(request))
