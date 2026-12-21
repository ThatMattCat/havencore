"""Short-lived public announcements from exact owner-selected HA automations."""
import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from uuid import UUID, uuid5

from fastapi import HTTPException

from selene_agent.api import displays, rooms, visitors
from selene_agent.utils.device_registry import Device, device_registry

_LIFETIME = timedelta(seconds=45)


@dataclass(frozen=True)
class Occurrence:
    id: UUID
    source: str
    kind: str
    message: str
    camera: str | None
    triggered: datetime

    @property
    def expiry(self):
        return self.triggered + _LIFETIME


async def _read(client, source):
    try:
        raw = await rooms._rest(client, "states/" + source)
    except HTTPException as exc:
        if exc.status_code == 404:
            return None
        raise
    if raw["entity_id"] != source or raw.get("state") != "on":
        return None
    attrs = raw.get("attributes") or {}
    if not attrs.get("assumed_state"):
        return rooms._timestamp(attrs.get("last_triggered"))


async def _active(device: Device, credential: str, assignment: UUID):
    displays._require(device)
    if assignment != device.assignment:
        displays._deny(409)
    rules = await device_registry.alert_rules(device)
    if not rules:
        await displays._recheck(device, credential)
        displays._deny()
    # Query just the selected sources. An alert grant never implies dashboard
    # access to the automation, its attributes, its name or its history.
    async with rooms._client() as client:
        times = await asyncio.gather(*(_read(client, rule["source"]) for rule in rules))
    await displays._recheck(device, credential)
    current = {rule["source"]: rule for rule in await device_registry.alert_rules(device)}
    now = datetime.now(timezone.utc)
    events = []
    for rule, triggered in zip(rules, times):
        source = rule["source"]
        if (source not in current or not triggered or triggered <= current[source]["since"]
                or not now - _LIFETIME < triggered <= now):
            continue
        triggered = triggered.astimezone(timezone.utc)
        key = uuid5(assignment, source + "/" + triggered.isoformat())
        events.append(Occurrence(key, source, rule["kind"], rule["message"], rule["camera"], triggered))
    return events


async def feed(device, credential, assignment):
    events = await _active(device, credential, assignment)
    return {"pairing_id": device.pairing_id, "assignment": assignment, "events": [
        {"id": event.id, "kind": event.kind, "message": event.message, "camera": bool(event.camera),
         "triggered_at": event.triggered, "expires_at": event.expiry} for event in events
    ]}


async def dismiss(device, credential, assignment, event_id):
    for event in await _active(device, credential, assignment):
        if event.id == event_id:
            await device_registry.dismiss_alert(device, event.source, event.triggered)
            break
    return {"dismissed": event_id}


async def frame(device, credential, assignment, event_id):
    async def authorized_camera():
        for event in await _active(device, credential, assignment):
            if event.id == event_id and event.camera:
                return event.camera
        displays._deny(410)

    camera = await authorized_camera()
    response = await visitors._download(await visitors._camera_url(camera), camera=True)
    # Revalidate the exact occurrence after a slow upstream image, including
    # dismissal, expiry, a new ring, disabled automation and room reassignment.
    if await authorized_camera() != camera:
        displays._deny(410)
    return response
