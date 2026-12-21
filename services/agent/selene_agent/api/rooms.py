"""Paired phone inventory and a deliberately narrow set of HA controls."""
import asyncio
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Literal

import aiohttp
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.utils import config
from selene_agent.utils.device_registry import CONTROL_ENTITY, Device, device_registry


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    entity_id: str = Field(pattern=CONTROL_ENTITY)
    expected_updated: str = Field(min_length=1, max_length=64)
    state: Literal["on", "off"]
    brightness_pct: int | None = Field(None, ge=1, le=100)
    percentage: int | None = Field(None, ge=1, le=100)
    expected_area: str | None = Field(None, min_length=1, max_length=128)
    local_room: bool = False

    @model_validator(mode="after")
    def check_level(self):
        if self.brightness_pct is not None and (self.state != "on" or not self.entity_id.startswith("light.")):
            raise ValueError("Brightness requires a light turned on")
        if self.percentage is not None and (self.state != "on" or not self.entity_id.startswith("fan.")):
            raise ValueError("Speed requires a fan turned on")
        return self

    def matches(self, entity):
        return (entity["state"] == self.state
                and (self.brightness_pct is None or self.brightness_pct == entity["brightness_pct"])
                and (self.percentage is None or self.percentage == entity["percentage"]))


def _failure(status=502):
    return HTTPException(status, "Home Assistant unavailable", headers={"Cache-Control": "no-store"})


@asynccontextmanager
async def _client():
    if not config.HAOS_URL or not config.HAOS_TOKEN:
        raise _failure(503)
    try:
        async with asyncio.timeout(12), aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client:
            yield client
    except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, AttributeError):
        raise _failure() from None


async def _rest(client, path, payload=None):
    base = config.HAOS_URL.rstrip("/")
    if not base.endswith("/api"):
        base += "/api"
    async with client.request(
        "GET" if payload is None else "POST", f"{base}/{path}",
        headers={"Authorization": f"Bearer {config.HAOS_TOKEN}"},
        json=payload, allow_redirects=False,
    ) as response:
        if response.status == 404 and path.startswith("states/"):
            raise _failure(404)
        if response.status != 200:
            raise _failure()
        if payload is None:
            return await response.json()


@asynccontextmanager
async def _authenticated_socket(client):
    async with client.ws_connect(config.HA_WS_URL) as ws:
        if (await ws.receive_json()).get("type") != "auth_required":
            raise ValueError()
        await ws.send_json({"type": "auth", "access_token": config.HAOS_TOKEN})
        if (await ws.receive_json()).get("type") != "auth_ok":
            raise ValueError()

        yield ws


async def _registries(client, *names):
    async with asyncio.timeout(4), _authenticated_socket(client) as ws:
        registries = {}
        for i, name in enumerate(names, 1):
            await ws.send_json({"id": i, "type": f"config/{name}_registry/list"})
            frame = await ws.receive_json()
            if frame.get("id") != i or not frame.get("success") or not isinstance(frame.get("result"), list):
                raise ValueError()
            registries[name] = frame["result"]
        return registries


async def _areas(client, *, include_names=False):
    """An entity's explicit area takes precedence over its parent device."""
    registry = await _registries(client, "area", "device", "entity")
    areas = {a["area_id"]: a["name"] for a in registry["area"]}
    devices = {d["id"]: d.get("area_id") for d in registry["device"]}
    result = {}
    for entity in registry["entity"]:
        area = entity.get("area_id") or devices.get(entity.get("device_id"))
        if area in areas:
            result[entity["entity_id"]] = (area, areas[area])
    return (areas, result) if include_names else result


# Home Assistant FanEntityFeature flags. Check power separately from speed.
_FAN_SPEED, _FAN_OFF, _FAN_ON = 1, 16, 32


def _timestamp(value):
    try:
        instant = datetime.fromisoformat(value)
        return instant if instant.tzinfo else None
    except (ValueError, TypeError):
        return None


def _project(raw, allowed):
    entity_id = raw["entity_id"]
    domain = entity_id.split(".")[0]
    attrs = raw.get("attributes") or {}
    state = raw.get("state") or "unknown"
    modes = attrs.get("supported_color_modes") or []
    brightness = attrs.get("brightness") if domain == "light" and state == "on" else None
    speed = attrs.get("percentage") if domain == "fan" else None
    features = attrs.get("supported_features") or 0
    step = attrs.get("percentage_step") if domain == "fan" else None
    count = round(100 / step) if type(step) in (float, int) and 1 <= step <= 100 else None
    power = domain in ("light", "switch") or (
        domain == "fan" and bool(features & (_FAN_OFF if state == "on" else _FAN_ON))
    )
    return {
        "entity_id": entity_id, "name": attrs.get("friendly_name") or entity_id,
        "state": state, "last_changed": raw.get("last_changed"), "updated": raw.get("last_updated"),
        "unit": attrs.get("unit_of_measurement"),
        "last_triggered": attrs.get("last_triggered") if domain == "automation" else None,
        "controllable": (entity_id in allowed and state in ("on", "off")
                         and not attrs.get("assumed_state") and _timestamp(raw.get("last_updated")) is not None),
        "power_control": power,
        "dimmable": domain == "light" and bool(set(modes) & {
            "brightness", "color_temp", "hs", "xy", "rgb", "rgbw", "rgbww", "white",
        }),
        "brightness_pct": max(1, round(brightness * 100 / 255))
        if type(brightness) is int and 0 < brightness <= 255 else None,
        "speed_control": domain == "fan" and bool(features & _FAN_SPEED) and count != 1,
        "speed_count": count,
        "percentage": speed if type(speed) is int and 0 <= speed <= 100 else None,
    }


async def inventory(device: Device):
    async with _client() as client:
        states = await _rest(client, "states")
        if not isinstance(states, list):
            raise _failure()
        try:
            areas = await _areas(client)
        except (aiohttp.ClientError, TimeoutError, ValueError, TypeError, KeyError, AttributeError):
            areas = None  # Keep search and state usable without inventing an assignment.
        entities = []
        allowed = set(device.home_entities)
        for raw in states:
            entity = _project(raw, allowed)
            room = (areas or {}).get(entity["entity_id"])
            if room:
                entity.update(area_id=room[0], area=room[1])
            entities.append(entity)
        result = {"areas_available": areas is not None, "entities": entities}
        if device.area_id and areas:
            result["source_area"] = device.area_id
        return result


async def change(device: Device, command: Command, *, before_send=None):
    entity_id = command.entity_id
    if entity_id not in device.home_entities:
        raise HTTPException(403, "Control not granted", headers={"Cache-Control": "no-store"})
    domain = entity_id.split(".")[0]
    async with _client() as client:
        async def read():
            raw = await _rest(client, f"states/{entity_id}")
            if raw["entity_id"] != entity_id:
                raise _failure()
            return _project(raw, device.home_entities)

        current = await read()
        if (not current["controllable"] or current["updated"] != command.expected_updated
                or (command.percentage is None and not current["power_control"])
                or (command.brightness_pct is not None and not current["dimmable"])
                or (command.percentage is not None and not current["speed_control"])):
            return {"outcome": "changed", "entity": current}
        if command.matches(current):
            return {"outcome": "confirmed", "entity": current}

        if command.local_room or command.expected_area is not None:
            actual_area = (await _areas(client)).get(entity_id, (None,))[0]
            if not actual_area or actual_area != command.expected_area:
                return {"outcome": "changed", "entity": current}
            if command.local_room:
                latest = (await device_registry.audio_devices([device.pairing_id])).get(device.pairing_id)
                if not latest or latest.area_id != actual_area:
                    return {"outcome": "changed", "entity": current}

        # Recheck the owner grant after the potentially slow preflight.
        if not await device_registry.can_control(device.pairing_id, entity_id):
            raise HTTPException(403, "Control not granted", headers={"Cache-Control": "no-store"})
        payload = {"entity_id": entity_id}
        service = f"turn_{command.state}"
        if command.brightness_pct is not None:
            payload["brightness_pct"] = command.brightness_pct
        if command.percentage is not None:
            service = "set_percentage"
            payload["percentage"] = command.percentage
        # A successful service call can return unrelated changes or no changes.
        # Issue it once. Only fresh reads of this exact entity can confirm it.
        if before_send is not None:
            await before_send()
        await _rest(client, f"services/{domain}/{service}", payload)
        for delay in (0, .25, .5, 1):
            await asyncio.sleep(delay)
            actual = await read()
            if (actual["controllable"] and command.matches(actual)
                    and _timestamp(actual["updated"]) > _timestamp(current["updated"])):
                return {"outcome": "confirmed", "entity": actual}
        return {"outcome": "unconfirmed", "entity": actual}
