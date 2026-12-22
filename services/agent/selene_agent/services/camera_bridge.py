"""Opt-in passive HA observer. No snapshot, control, MQTT or notification client."""

import asyncio
import json
import logging
import random
import re
from collections import deque
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

import aiohttp

from selene_agent.services.camera_ha import MAX_AGE, Bindings, Inventory, instant
from selene_agent.utils import config
from selene_agent.utils.ha_socket import authenticated_socket

ROOT = Path("/run/camera-ha")
DESTINATION = "http://camera-shadow:6070/v1/ha"
logger = logging.getLogger(__name__)


def utcnow():
    return datetime.now(UTC)


class Channel:
    """One bounded, best-effort sender per camera. Never backpressure HA or replay."""

    def __init__(self, camera):
        self.camera = camera
        self.pending = deque(maxlen=32)
        self.wake = asyncio.Event()
        self.disconnect()

    def disconnect(self):
        self.pending.clear()
        self.update({i.id: "disconnected" for i in self.camera.inputs})

    def update(self, status, edge=None):
        self.status = status.copy()
        if edge:
            self.pending.append(edge)
        self.wake.set()

    async def send(self, client, token):
        url = f"{DESTINATION}/{self.camera.id}"
        headers = {"Authorization": "Bearer " + token}
        while True:
            if not self.pending:
                try:
                    await asyncio.wait_for(self.wake.wait(), 3)
                except TimeoutError:
                    pass
            self.wake.clear()
            now = utcnow()
            edge = self.pending.popleft() if self.pending else None
            if edge and (
                self.status[edge["source"]] != "available"
                or now - instant(edge["observed_at"]) > MAX_AGE
            ):
                continue
            report = {
                "schema_version": 1,
                "sent_at": now.isoformat(),
                "inputs": [
                    {"id": i.id, "label": i.label, "status": self.status[i.id]}
                    for i in self.camera.inputs
                ],
                "event": edge,
            }
            try:
                async with client.post(
                    url, headers=headers, json=report, allow_redirects=False, timeout=1
                ) as reply:
                    if reply.status == 202:
                        continue
            except (aiohttp.ClientError, TimeoutError):
                pass
            # A failed comparison has no effect on the existing capture path.
            self.pending.clear()
            await asyncio.sleep(1)


async def listen(ws, bindings, channels):
    # Subscribe before taking the snapshot. A registry change invalidates the
    # translation immediately, including while the snapshot is in flight.
    sequence = 0
    dirty = False

    async def request(command, **fields):
        nonlocal sequence, dirty
        sequence += 1
        await ws.send_json({"id": sequence, "type": command, **fields})
        while True:
            frame = await ws.receive_json()
            if frame["type"] == "event":
                if frame["id"] == 1:
                    dirty = True
                # Snapshot state is availability only, never catch-up activity.
                continue
            if (
                frame["type"] != "result"
                or frame["id"] != sequence
                or not frame["success"]
            ):
                raise ValueError("HA request failed")
            return frame.get("result")

    async with asyncio.timeout(5):
        await request("subscribe_events", event_type="entity_registry_updated")
        await request("subscribe_events", event_type="state_changed")
    while True:
        async with asyncio.timeout(10):
            while True:
                dirty = False
                entries = await request("config/entity_registry/list")
                states = await request("get_states")
                if not dirty:
                    break
        inventory = Inventory(bindings, entries, states)
        del entries, states
        for camera, channel in channels.items():
            channel.update(inventory.status[camera])
        while True:
            frame = await ws.receive_json()
            if frame["type"] != "event":
                continue
            event = frame["event"]
            if frame["id"] == 1:
                for channel in channels.values():
                    channel.disconnect()
                break
            if frame["id"] == 2 and event["event_type"] == "state_changed":
                change = inventory.change(event["data"], utcnow())
                if change:
                    camera, edge = change
                    channels[camera].update(inventory.status[camera], edge)


async def observe(bindings, token):
    channels = {c.id: Channel(c) for c in bindings.cameras}
    async with (
        aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=5)) as client,
        asyncio.TaskGroup() as group,
    ):
        for channel in channels.values():
            group.create_task(channel.send(client, token))
        delay = 1
        while True:
            started = asyncio.get_running_loop().time()
            try:
                async with authenticated_socket(
                    client, auth_timeout=5, heartbeat=4, max_msg_size=8 << 20
                ) as ws:
                    await listen(ws, bindings, channels)
            except (
                aiohttp.ClientError,
                OSError,
                ValueError,
                TypeError,
                AttributeError,
                KeyError,
            ):
                for channel in channels.values():
                    channel.disconnect()
                if asyncio.get_running_loop().time() - started > 30:
                    delay = 1
                await asyncio.sleep(delay + random.random())
                delay = min(30, delay * 2)


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate binding field")
    return result


@asynccontextmanager
async def camera_bridge(root=ROOT):
    """Only the extra agent mount opts in. Fail closed without delaying startup."""
    task = None
    if root.exists():
        try:
            with (root / "bindings.json").open("rb") as file:
                data = file.read(256 * 1024 + 1)
            with (root / "ha").open("r", encoding="ascii") as file:
                token = file.read(130).strip()
            if (
                len(data) > 256 * 1024
                or not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", token)
                or not config.HA_WS_URL
                or not config.HAOS_TOKEN
            ):
                raise ValueError
            bindings = Bindings.model_validate(
                json.loads(data, object_pairs_hook=unique_fields)
            )
            task = asyncio.create_task(observe(bindings, token))
        except (OSError, ValueError, RecursionError):
            logger.warning("Camera HA observer disabled. Check private configuration.")
    try:
        yield
    finally:
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
