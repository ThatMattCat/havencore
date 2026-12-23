"""Shared displays have no phone grants. Every assignment replaces all previous rights."""
import asyncio
import re
from datetime import datetime, timedelta, timezone
import json
import math
from typing import Literal
from uuid import UUID

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.api import rooms
from selene_agent.utils import camera_alerts
from selene_agent.utils.dashboard import TILE_ACTIONS, Dashboard, DashboardConflict
from selene_agent.utils.device_registry import CAMERA_ENTITY, Device, device_registry


def _deny(status=403):
    raise HTTPException(status, "Display access unavailable", headers={"Cache-Control": "no-store"})


def _require(device: Device):
    if not device.display or not device.assignment:
        _deny()


async def _recheck(device, credential):
    current = await device_registry.authenticate(credential)
    if current is None:
        _deny(401)
    if current != device:
        _deny(409)


def _number(value):
    return value if type(value) in (int, float) and -1000 < value < 1000 else None


def _label(value):
    return value[:120] if isinstance(value, str) and value.strip() else None


def _legacy_actions(device, key):
    if key not in device.display_controls or key not in device.display_reads:
        return ()
    return {"light": ("power",), "climate": ("target",)}.get(key.split(".")[0], ())


def _project(key, raw, grants, *, browsing=False):
    domain = key.split(".")[0]
    attrs = raw.get("attributes") or {}
    state = _label(raw.get("state")) or "unknown"
    row = {"entity_id": key, "name": _label(attrs.get("friendly_name")) or key,
           "state": state, "controllable": False, "actions": []}
    if domain == "camera":
        # Camera attributes also contain access tokens and proxy paths.
        row["camera_mode"] = "unavailable"
        if state not in ("idle", "streaming", "recording"):
            row["state"] = "unavailable"
            return row
    if state in ("unknown", "unavailable"):
        return row
    updated = rooms._timestamp(raw.get("last_updated"))
    reported = rooms._timestamp(raw.get("last_reported")) or updated
    now = datetime.now(timezone.utc)
    # An unchanged switch can be on for weeks. Age out measurements, not
    # stable settings. HA's last_reported also advances on identical reports.
    # For lights and fans, use HA's last estimate even without hardware feedback.
    if (not updated or updated > now + timedelta(minutes=5)
            or (attrs.get("assumed_state") and domain not in ("light", "fan"))
            or domain in ("sensor", "weather") and now - reported > timedelta(hours=2)):
        return {**row, "state": "stale"}
    row["updated"] = raw["last_updated"]
    if domain == "camera":
        # HA CameraEntityFeature.STREAM. Confirm HLS over WS before opening.
        features = attrs.get("supported_features")
        if type(features) is int and features >= 0 and features & 2:
            row["camera_mode"] = "stream"
        else:
            row["camera_mode"] = "snapshot_only"
    elif domain in ("light", "fan", "switch") and state in ("on", "off"):
        features = attrs.get("supported_features")
        if domain == "fan" and (type(features) is not int or features < 0):
            # A malformed feature mask must not grant power or speed.
            raw = {**raw, "attributes": {**attrs, "supported_features": 0}}
        capabilities = rooms._project(raw, {key})
        if "power" in grants and capabilities["power_control"]:
            row["actions"].append("power")
        # An HA level service can implicitly turn a device on. Offer the
        # grant during setup, but only adjust an already running device.
        if domain == "light":
            row["brightness"] = capabilities["brightness_pct"]
            if ("brightness" in grants and capabilities["dimmable"]
                    and (browsing or state == "on" and row["brightness"] is not None)):
                row["actions"].append("brightness")
        if domain == "fan":
            row["speed"] = capabilities["percentage"]
            count = capabilities["speed_count"]
            if (capabilities["speed_control"] and count
                    and math.isclose(attrs["percentage_step"], 100 / count, abs_tol=.01)):
                # Preview can use the step count even on a view-only tile.
                row["speed_count"] = count
                if "speed" in grants and (browsing or state == "on" and row["speed"]):
                    row["actions"].append("speed")
    elif domain == "climate":
        target, low, high, step = (_number(attrs.get(field)) for field in
                                   ("temperature", "min_temp", "max_temp", "target_temp_step"))
        row.update(current=_number(attrs.get("current_temperature")), target=target,
                   unit=_label(attrs.get("temperature_unit")) or "°")
        # Single target only. Never switch modes or invent a thermostat range.
        if ("target" in grants and state in ("heat", "cool", "auto")
                and int(attrs.get("supported_features") or 0) & 1
                and None not in (low, high, step, target) and low <= target <= high and step > 0):
            row.update(actions=["target"], minimum=low, maximum=high, step=step)
    elif domain == "weather":
        row.update(current=_number(attrs.get("temperature")), unit=_label(attrs.get("temperature_unit")))
    elif domain == "sensor":
        row["unit"] = _label(attrs.get("unit_of_measurement"))
    elif domain == "media_player" and state in ("playing", "paused"):
        row["title"] = _label(attrs.get("media_title"))
    elif domain == "binary_sensor":
        kind = attrs.get("device_class")
        if kind in ("door", "garage_door", "window", "opening", "motion", "occupancy"):
            row["kind"] = kind
        changed = rooms._timestamp(raw.get("last_changed"))
        if changed:
            row["triggered"] = changed
    elif domain == "automation":
        triggered = rooms._timestamp(attrs.get("last_triggered"))
        if triggered:
            row["triggered"] = triggered
    row["controllable"] = bool(row["actions"])
    return row


class Publication(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assignment: UUID | None
    area_id: str = Field(min_length=1, max_length=128)
    revision: int = Field(strict=True, ge=0)
    dashboard: Dashboard


async def _saved(device):
    if not device.dashboard_revision:
        return None
    try:
        saved = await device_registry.read_dashboard(device.pairing_id, device.assignment)
    except DashboardConflict:
        _deny(409)
    if not saved or saved.revision != device.dashboard_revision:
        _deny(409)
    return saved


def _access(document):
    return {tile.entity_id: set(tile.actions) for tile in document.tiles}


async def publish(device, body: Publication, token: str):
    if not device.display:
        _deny()
    if body.assignment != device.assignment or body.revision != device.dashboard_revision:
        _deny(409)
    if device.assignment and body.area_id != device.area_id:
        _deny(409)
    saved = await _saved(device)
    access = _access(body.dashboard)
    previous = _access(saved.dashboard) if saved else {}
    cameras = {key for key in access if key.startswith("camera.")}
    if any(access[key] != {"stream"} for key in cameras):
        _deny(422)
    new_cameras = {key for key in cameras if "stream" not in previous.get(key, ())}
    editor = None
    if not saved or access != previous:
        if not await device_registry.editor_active(device.pairing_id, token):
            _deny()
        editor = token
        # Allow the owner to withdraw cameras even during a HA outage.
        removed = previous.keys() - access.keys()
        removing_only = (removed and all(key.startswith("camera.") for key in removed)
                         and all(previous.get(key) == actions for key, actions in access.items()))
        if not removing_only:
            inventory = await catalog("", kind="all") if new_cameras else await catalog("")
            available = {r["entity_id"]: r for r in inventory["entities"] if r["available"]}
            if body.area_id not in inventory["areas"]:
                _deny(422)
            for key in (access.keys() - cameras) | new_cameras:
                if key not in available or not access[key].issubset(available[key]["actions"]):
                    _deny(422)
    # A tablet can miss a removal and re-addition between reads. Retain only
    # the current grants, starting at the earliest revision we can prove.
    previous_since = saved.stream_since if saved else {}
    since = {key: device.dashboard_revision + 1 if key in new_cameras
             else previous_since.get(key, device.dashboard_revision) for key in cameras}
    try:
        return await device_registry.publish_dashboard(
            device, body.area_id, body.dashboard, editor, sorted(new_cameras), since)
    except DashboardConflict:
        _deny(409)


def _excluded(entry, raw):
    attrs = raw.get("attributes") or {}
    members = attrs.get("group_members") or []
    return (entry.get("disabled_by") or entry.get("hidden_by") or entry.get("entity_category")
            or entry.get("platform") == "group" or "entity_id" in attrs
            or (members and members != [raw.get("entity_id")]))


async def dashboard(device: Device, credential: str):
    _require(device)
    saved = await _saved(device)
    async with rooms._client() as client:
        entries = {}
        if saved:
            registry = await rooms._registries(client, "area", "device", "entity")
            names = {a["area_id"]: a["name"] for a in registry["area"]}
            devices = {d["id"]: d for d in registry["device"]}
            entries = {e["entity_id"]: e for e in registry["entity"]}
            access = _access(saved.dashboard)
            keys = list(access)
        else:
            names, areas = await rooms._areas(client, include_names=True)
            keys = [key for key in device.display_reads
                    if key.startswith(("weather.", "automation."))
                    or areas.get(key, (None,))[0] == device.area_id]
            access = {key: _legacy_actions(device, key) for key in keys}
        if device.area_id not in names:
            _deny()
        states = {r["entity_id"]: r for r in await rooms._rest(client, "states")
                  if r["entity_id"] in keys and
                  (not saved or not _excluded(entries.get(r["entity_id"], {}), r))}
        rows = [_project(key, states.get(key, {"state": "unavailable"}), access[key])
                for key in keys]
        if saved:
            for row in rows:
                key = row["entity_id"]
                if key in saved.stream_since:
                    row["stream_since_revision"] = saved.stream_since[key]
                if key not in states:
                    continue
                entry = entries.get(key, {})
                source = devices.get(entry.get("device_id"), {})
                area = entry.get("area_id") or source.get("area_id")
                attrs = states[key].get("attributes") or {}
                row.update(area_id=area if area in names else None, area_name=names.get(area),
                           device_class=_label(attrs.get("device_class")) or _label(entry.get("original_device_class")),
                           device_name=_label(source.get("name_by_user")) or _label(source.get("name")))
        rules = await device_registry.alert_rules(device)
        # Mark only overlapping reads, so a second, slower wake poll cannot
        # wake the clock again after dismissal or during quiet hours.
        sources = {rule["source"] for rule in rules}
        for row in rows:
            if row["entity_id"] in sources:
                row["alert_source"] = True
        targets = await camera_alerts.room_targets(device.pairing_id, device.assignment)
        manager = await device_registry.manager(device.pairing_id)
        await _recheck(device, credential)
        return {"voice_chat": True, "revision": device.dashboard_revision,
                "dashboard": saved.dashboard if saved else None,
                "management": manager["grant_id"] if manager else None,
                "camera_alerts": bool(targets), "camera_previews": any(t["preview_entity"] for t in targets),
                "alerts": bool(rules), "alert_camera": any(rule["camera"] for rule in rules),
                "pairing_id": device.pairing_id, "assignment": device.assignment,
                "area_id": device.area_id, "room": names[device.area_id], "entities": rows}


class Adjustment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    assignment: str = Field(min_length=36, max_length=36)
    entity_id: str = Field(max_length=255, pattern=r"^(light|fan|switch|climate)\.[a-z0-9_]+$")
    revision: int = Field(default=0, ge=0)
    expected_updated: str = Field(min_length=1, max_length=64)
    # A local request may have used the HA location to choose this exact
    # device. Empty means unassigned. Omission keeps the touch contract.
    expected_area: str | None = Field(None, max_length=128)
    power: bool | None = None
    target: float | None = None
    brightness: int | None = Field(None, ge=1, le=100)
    speed: int | None = Field(None, ge=1, le=100)

    @property
    def action(self):
        selected = [name for name in ("power", "target", "brightness", "speed") if getattr(self, name) is not None]
        if len(selected) != 1:
            raise ValueError("Specify one display action")
        return selected[0]

    @model_validator(mode="after")
    def check_action(self):
        if self.action not in TILE_ACTIONS[self.entity_id.split(".")[0]]:
            raise ValueError("Unsupported display action")
        return self

    def matches(self, row):
        if self.power is not None:
            return row["state"] == ("on" if self.power else "off")
        if self.speed is not None or self.brightness is not None:
            return row["state"] == "on" and row.get(self.action) == getattr(self, self.action)
        return row.get("target") is not None and math.isclose(row["target"], self.target, abs_tol=1e-5)


async def adjust(device: Device, credential: str, command: Adjustment):
    _require(device)
    key = command.entity_id
    if command.assignment != str(device.assignment):
        _deny(409)
    if command.revision != device.dashboard_revision:
        _deny(409)
    saved = await _saved(device)
    grants = _access(saved.dashboard).get(key, ()) if saved else _legacy_actions(device, key)
    if command.action not in grants:
        _deny()
    async with rooms._client() as client:
        async def read():
            if saved:
                entries = (await rooms._registries(client, "entity"))["entity"]
                entry = next((e for e in entries if e["entity_id"] == key), {})
            raw = await rooms._rest(client, "states/" + key)
            if raw["entity_id"] != key:
                raise rooms._failure()
            if saved and _excluded(entry, raw):
                _deny()
            return _project(key, raw, grants)

        async def check_area():
            if not saved or command.expected_area is not None:
                actual = (await rooms._areas(client)).get(key, (None,))[0]
                if not saved and actual != device.area_id:
                    _deny()
                if command.expected_area is not None and command.expected_area != (actual or ""):
                    _deny(409)
            # Authentication includes the assignment and dashboard revision.
            # A concurrent publication invalidates even an unchanged HA row.
            await _recheck(device, credential)

        current = await read()
        await check_area()
        if command.action not in current["actions"] or command.expected_updated != current["updated"]:
            return {"outcome": "changed", "entity": current}
        if command.speed is not None:
            count = current["speed_count"]
            if command.speed not in {i * 100 // count for i in range(1, count + 1)}:
                _deny(422)
        if command.matches(current):
            return {"outcome": "confirmed", "entity": current}
        payload = {"entity_id": key}
        if command.power is not None:
            domain = key.split(".")[0]
            service = domain + ("/turn_on" if command.power else "/turn_off")
        elif command.speed is not None:
            payload["percentage"] = command.speed
            service = "fan/set_percentage"
        elif command.brightness is not None:
            payload["brightness_pct"] = command.brightness
            service = "light/turn_on"
        else:
            if (not current["minimum"] <= command.target <= current["maximum"]
                    or not math.isclose(abs(command.target - current["target"]), current["step"], abs_tol=1e-5)):
                _deny(422)
            payload["temperature"] = command.target
            service = "climate/set_temperature"

        await rooms._rest(client, "services/" + service, payload)
        outcome = "unconfirmed"
        for delay in (0, .25, .5, 1):
            await asyncio.sleep(delay)
            actual = await read()
            # A fan need not support the reverse power direction.
            if (command.matches(actual) and "updated" in actual
                    and (command.power is not None or command.action in actual["actions"])
                    and rooms._timestamp(actual["updated"]) > rooms._timestamp(current["updated"])):
                outcome = "confirmed"
                break
        await check_area()
        return {"outcome": outcome, "entity": actual}


class Appearance(BaseModel):
    """Only visual settings. Day/night times also control quiet hours and stay local."""
    model_config = ConfigDict(extra="forbid", strict=True)
    idle_minutes: int = Field(ge=0, le=30)
    hills: bool
    day_level: int = Field(ge=10, le=100)
    night_level: int = Field(ge=10, le=100)

    @model_validator(mode="after")
    def valid_timeout(self):
        if self.idle_minutes not in (0, 1, 5, 15, 30):
            raise ValueError("Unsupported idle interval")
        return self


class DisplayReport(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assignment: UUID
    grant_id: UUID
    battery: int | None = Field(default=None, strict=True, ge=0, le=100)
    charging: bool | None = Field(default=None, strict=True)
    reported: Appearance | None = None


class DisplayEdit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    assignment: UUID
    grant_id: UUID
    revision: UUID
    settings: Appearance


async def report(device: Device, body: DisplayReport):
    _require(device)
    if not body.reported and (body.battery is not None or body.charging is not None):
        _deny(422)
    row = await device_registry.report_display(
        device.pairing_id, body.assignment, body.grant_id, body.battery, body.charging,
        body.reported.model_dump_json() if body.reported else None,
    )
    if not row:
        _deny(409)
    return {**row, "pending": json.loads(row["pending"]) if row["pending"] else None}


async def managed(device: Device):
    if device.display:
        _deny()
    rows = await device_registry.managed_displays(device.pairing_id)
    return [{**row, "online": bool(row["online"]),
             "reported": json.loads(row["reported"]) if row["reported"] else None,
             "pending": json.loads(row["pending"]) if row["pending"] else None} for row in rows]


async def configure(device: Device, target: UUID, body: DisplayEdit):
    if device.display:
        _deny()
    if not await device_registry.configure_display(
        device.pairing_id, target, body.assignment, body.grant_id, body.revision, body.settings.model_dump_json(),
    ):
        _deny(409)


async def catalog(search: str, *, kind: Literal["devices", "cameras", "all"] = "devices"):
    """Metadata only. Missing registry entries stay unassigned."""
    async with rooms._client() as client:
        registry = await rooms._registries(client, "area", "device", "entity")
        states = await rooms._rest(client, "states")
        areas = {a["area_id"]: a["name"] for a in registry["area"]}
        devices = {d["id"]: d for d in registry["device"]}
        entities = {e["entity_id"]: e for e in registry["entity"]}
        live = {s["entity_id"]: s for s in states}
        rows = []
        query = search.strip().casefold()
        for key in sorted(entities.keys() | live.keys()):
            camera = bool(re.fullmatch(CAMERA_ENTITY, key))
            if camera and kind == "devices":
                continue
            if not camera and (kind == "cameras" or not re.fullmatch(
                r"(light|climate|sensor|binary_sensor|media_player|weather|automation|fan|switch)\.[a-z0-9_]+", key
            )):
                continue
            if len(key) > 255:
                continue
            entry = entities.get(key, {})
            if _excluded(entry, live.get(key, {})):
                continue
            device = devices.get(entry.get("device_id"), {})
            area = entry.get("area_id") or device.get("area_id")
            raw = live.get(key, {})
            attrs = raw.get("attributes") or {}
            view = _project(key, raw, TILE_ACTIONS.get(key.split(".")[0], ()), browsing=True)
            available = view["state"] not in ("unknown", "unavailable", "stale")
            row = dict(entity_id=key, device_id=device.get("id"),
                       device_name=_label(device.get("name_by_user")) or _label(device.get("name")),
                       area_id=area if area in areas else None, area_name=areas.get(area),
                       name=_label(entry.get("name")) or _label(entry.get("original_name")) or view["name"],
                       device_class=_label(attrs.get("device_class")) or _label(entry.get("original_device_class")),
                       unit=_label(attrs.get("unit_of_measurement")) or view.get("unit"),
                       available=available, actions=view["actions"])
            if camera:
                row["camera_mode"] = view["camera_mode"]
                row["actions"] = ["stream"] if view["camera_mode"] == "stream" else []
            if query in " ".join(v for v in row.values() if isinstance(v, str)).casefold():
                rows.append(row)
        return {"areas": areas, "entities": rows}
