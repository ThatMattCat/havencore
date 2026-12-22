"""Project explicitly bound HA registry entries and live changes into shadow facts."""

from collections import Counter
from datetime import datetime, timedelta
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

LogicalId = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
RegistryId = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
STREAMS = ("main", "sub")
MAX_AGE = timedelta(seconds=2)


class Model(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", hide_input_in_errors=True)


class Input(Model):
    id: LogicalId
    label: Literal[
        "main", "sub", "person", "animal", "vehicle", "motion", "contact", "doorbell"
    ]
    registry_id: RegistryId
    # A separate door contact or bell may live on a different device.
    device_id: RegistryId | None = None

    def supports(self, entity: str) -> bool:
        domain, _, name = entity.partition(".")
        if not name:
            return False
        if self.label in STREAMS:
            return domain == "camera"
        return domain == "binary_sensor" or (
            self.label == "doorbell" and domain == "event"
        )


class Camera(Model):
    id: LogicalId
    device_id: RegistryId
    inputs: list[Input] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def bindings(self):
        roles = [i.label for i in self.inputs if i.label in STREAMS]
        if len(set(roles)) != len(roles) or len({i.id for i in self.inputs}) != len(
            self.inputs
        ):
            raise ValueError("duplicate input or stream role")
        if any(
            i.device_id and i.label not in ("doorbell", "contact") for i in self.inputs
        ):
            raise ValueError("unexpected device override")
        return self


class Bindings(Model):
    schema_version: int = Field(ge=1, le=1)
    cameras: list[Camera] = Field(min_length=1, max_length=32)

    @model_validator(mode="after")
    def unique(self):
        entries = [i.registry_id for c in self.cameras for i in c.inputs]
        if len({c.id for c in self.cameras}) != len(self.cameras) or len(
            set(entries)
        ) != len(entries):
            raise ValueError("ambiguous camera mapping")
        return self


def instant(value):
    if isinstance(value, str) and len(value) <= 64:
        try:
            result = datetime.fromisoformat(value)
            if result.tzinfo:
                return result
        except ValueError:
            pass
    return None


def availability(item, entity, state):
    if (
        not state
        or state.get("entity_id") != entity
        or (state.get("attributes") or {}).get("restored")
    ):
        return "unavailable"
    value = state.get("state")
    if item.label in STREAMS:
        ready = value in ("idle", "streaming", "recording")
    elif entity.startswith("event."):
        # An event entity can have no previous ring.
        ready = value == "unknown" or instant(value) is not None
    else:
        ready = value in ("on", "off")
    return "available" if ready else "unavailable"


def transition(item, entity, old, new, data, now):
    """Never turn startup, restoration, a level or an attribute change into an edge."""
    if item.label in STREAMS or availability(item, entity, old) != "available":
        return None
    state = new["state"]
    if old["state"] == state:
        return None
    if entity.startswith("event."):
        if (new.get("attributes") or {}).get("event_type") != "ring":
            return None
        stamp = state
    else:
        if state != "on" and item.label != "contact":
            return None
        stamp = new.get("last_changed")
    observed = instant(stamp)
    if not observed or observed > now or now - observed > MAX_AGE:
        return None
    # Preserve the supplied event key verbatim. Contexts can span many changes.
    key = data.get("event_id", stamp)
    if not isinstance(key, str) or not 1 <= len(key) <= 128 or not key.isprintable():
        return None
    return {
        "source": item.id,
        "observed_at": observed.isoformat(),
        "source_event_id": key,
        "state": "ring" if item.label == "doorbell" else state,
    }


class Inventory:
    """Resolve by registry ID AND device. Retain no unrelated HA states or attributes."""

    def __init__(self, bindings: Bindings, entries, states):
        by_id = {e["id"]: e for e in entries}
        counts = Counter(e["entity_id"] for e in entries)
        if len(by_id) != len(entries):
            raise ValueError("ambiguous registry")
        current = {s["entity_id"]: s for s in states}
        self.routes = {}
        self.status = {}
        for camera in bindings.cameras:
            status = self.status[camera.id] = {}
            for item in camera.inputs:
                entry = by_id.get(item.registry_id)
                if not entry:
                    status[item.id] = "missing"
                    continue
                entity = entry["entity_id"]
                if entry.get("device_id") != (item.device_id or camera.device_id) or (
                    counts[entity] != 1 or not item.supports(entity)
                ):
                    status[item.id] = "mismatch"
                elif entry.get("disabled_by") is not None:
                    status[item.id] = "disabled"
                else:
                    status[item.id] = availability(item, entity, current.get(entity))
                    self.routes[entity] = (camera.id, item)

    def change(self, data, now):
        entity = data.get("entity_id")
        if entity not in self.routes:
            return None
        camera, item = self.routes[entity]
        new = data.get("new_state")
        status = availability(item, entity, new)
        previous = self.status[camera][item.id]
        self.status[camera][item.id] = status
        edge = None
        if status == previous == "available":
            edge = transition(item, entity, data.get("old_state"), new, data, now)
        if edge or previous != status:
            return camera, edge
        return None
