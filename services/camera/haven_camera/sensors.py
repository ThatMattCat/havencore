"""Home Assistant as the source of each camera's own detection sensors.

Read-only. The worker lists the registries and subscribes to the binary
sensors of its cameras. It never calls a service or changes an entity.
"""

import asyncio
import json
import re
import time
from ipaddress import IPv4Address
from urllib.parse import urlsplit

# The sensors that may open an event. Home Assistant's Reolink integration
# names the animal sensor "animal" or "pet" depending on the model.
KINDS = ("person", "vehicle", "animal")
TRIGGER_KEYS = {"person": "person", "vehicle": "vehicle", "animal": "animal", "pet": "animal"}
# Line, area and linger rules drawn in the camera's own app.
EXTRA = re.compile(r"^(crossline|intrusion|linger)_")
REGISTRY_S = 15


def websocket_url(base: str) -> str:
    """ws(s)://host/api/websocket for a Home Assistant address, or ""."""
    url = urlsplit(base.strip())
    if url.scheme not in ("http", "https") or not url.netloc:
        return ""
    return f"{'wss' if url.scheme == 'https' else 'ws'}://{url.netloc}/api/websocket"


def slug(name: str) -> str:
    """A camera id from a Home Assistant device name."""
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")[:48] or "camera"


def address(url: str | None) -> str | None:
    """The camera's IPv4 address from its device page link, if it has one."""
    try:
        return str(IPv4Address(urlsplit(url or "").hostname))
    except ValueError:
        return None


def candidates(devices: list, entities: list) -> list[dict]:
    """Camera devices in Home Assistant and the sensors each one offers."""
    rows = {}
    for entity in entities:
        domain = entity["entity_id"].split(".", 1)[0]
        if entity.get("disabled_by") or not entity.get("device_id"):
            continue
        row = rows.setdefault(
            entity["device_id"], {"streams": {}, "sensors": {}, "extra": []}
        )
        key = entity.get("translation_key")
        if domain == "camera":
            row["streams"][key or entity["entity_id"]] = entity["entity_id"]
        elif domain == "binary_sensor" and entity.get("platform") == "reolink":
            if key in TRIGGER_KEYS:
                row["sensors"][TRIGGER_KEYS[key]] = entity["entity_id"]
            elif key is None and str(entity.get("unique_id", "")).endswith("_motion"):
                row["sensors"]["motion"] = entity["entity_id"]
            elif key and EXTRA.match(key):
                row["extra"].append(entity["entity_id"])
    found = []
    for device in devices:
        row = rows.get(device["id"])
        if not row or not row["streams"]:
            continue
        row["extra"].sort()
        host = address(device.get("configuration_url"))
        reason = None
        if not {"main", "sub"} <= set(row["streams"]):
            reason = "No Clear and Fluent streams from the Reolink integration"
        elif not any(kind in row["sensors"] for kind in KINDS):
            reason = "No person, vehicle or animal sensor"
        elif host is None:
            reason = "Home Assistant has no address for this camera"
        found.append(
            {
                "device": device["id"],
                "name": device.get("name_by_user") or device.get("name") or "Camera",
                "model": device.get("model"),
                "address": host,
                "sensors": row["sensors"],
                "extra": row["extra"],
                "usable": reason is None,
                "reason": reason,
            }
        )
    return sorted(found, key=lambda r: r["name"].lower())


def apply(states: dict, event: dict) -> list[tuple[str, str | None]]:
    """Fold one `subscribe_entities` message into the states. Returns changes."""
    changed = []
    for entity, row in (event.get("a") or {}).items():
        if "s" in row and states.get(entity) != row["s"]:
            states[entity] = row["s"]
            changed.append((entity, row["s"]))
    for entity, row in (event.get("c") or {}).items():
        new = (row.get("+") or {}).get("s")
        if new is not None and states.get(entity) != new:
            states[entity] = new
            changed.append((entity, new))
    for entity in event.get("r") or ():
        if states.pop(entity, None) is not None:
            changed.append((entity, None))
    return changed


class Feed:
    """One Home Assistant connection that follows the wanted sensors."""

    def __init__(self, url: str, token: str, log=print):
        self.url = url
        self._token = token
        self._log = log
        self.states: dict[str, str] = {}
        self.wanted: frozenset[str] = frozenset()
        self.connected = False
        self.down_since: float | None = time.monotonic()
        self.connects = 0
        self.changes = 0
        self.last_change_at: float | None = None
        self.last_error: str | None = None
        self.up = asyncio.Event()
        self._socket = None
        self._next = 10
        self._replies: dict[int, asyncio.Future] = {}
        self._subscription = None
        self._resubscribe = asyncio.Event()

    def on(self, entity: str | None) -> bool:
        return bool(entity) and self.states.get(entity) == "on"

    def down_for(self) -> float:
        """Seconds since Home Assistant was last reachable. 0 while connected."""
        return 0.0 if self.down_since is None else time.monotonic() - self.down_since

    def want(self, entities) -> None:
        entities = frozenset(e for e in entities if e)
        if entities != self.wanted:
            self.wanted = entities
            self._resubscribe.set()

    async def call(self, kind: str, **fields):
        """One read-only request on the open connection."""
        socket = self._socket
        if socket is None or not self.connected:
            raise ConnectionError("Home Assistant is not connected")
        self._next += 1
        number = self._next
        reply = self._replies[number] = asyncio.get_running_loop().create_future()
        try:
            await socket.send(json.dumps({"id": number, "type": kind, **fields}))
            return await asyncio.wait_for(reply, REGISTRY_S)
        finally:
            self._replies.pop(number, None)

    async def registry(self) -> list[dict]:
        devices = await self.call("config/device_registry/list")
        entities = await self.call("config/entity_registry/list")
        return candidates(devices, entities)

    async def _subscribe(self, socket):
        self._resubscribe.clear()
        if self._subscription is not None:
            self._next += 1
            await socket.send(
                json.dumps(
                    {"id": self._next, "type": "unsubscribe_events", "subscription": self._subscription}
                )
            )
            self._subscription = None
        for entity in [e for e in self.states if e not in self.wanted]:
            del self.states[entity]
        if self.wanted:
            self._next += 1
            self._subscription = self._next
            await socket.send(
                json.dumps(
                    {
                        "id": self._subscription,
                        "type": "subscribe_entities",
                        "entity_ids": sorted(self.wanted),
                    }
                )
            )

    async def _session(self):
        from websockets.asyncio.client import connect

        async with connect(
            self.url, max_size=32 << 20, open_timeout=10, ping_interval=20, ping_timeout=20
        ) as socket:
            first = json.loads(await asyncio.wait_for(socket.recv(), 10))
            if first.get("type") != "auth_required":
                raise ValueError("unexpected greeting")
            await socket.send(json.dumps({"type": "auth", "access_token": self._token}))
            if json.loads(await asyncio.wait_for(socket.recv(), 10)).get("type") != "auth_ok":
                raise PermissionError("Home Assistant refused the token")
            self._socket = socket
            self._subscription = None
            await self._subscribe(socket)
            self.connected = True
            self.down_since = None
            self.connects += 1
            self.last_error = None
            self.up.set()
            self._log("Home Assistant connected,", len(self.wanted), "sensors")
            renew = asyncio.create_task(self._resubscribe.wait())
            receive = asyncio.create_task(socket.recv())
            try:
                while True:
                    await asyncio.wait({renew, receive}, return_when=asyncio.FIRST_COMPLETED)
                    if renew.done():
                        await self._subscribe(socket)
                        renew = asyncio.create_task(self._resubscribe.wait())
                    if not receive.done():
                        continue
                    message = json.loads(receive.result())
                    receive = asyncio.create_task(socket.recv())
                    number = message.get("id")
                    if message.get("type") == "result" and number in self._replies:
                        reply = self._replies[number]
                        if not reply.done():
                            if message.get("success"):
                                reply.set_result(message.get("result"))
                            else:
                                reply.set_exception(RuntimeError("Home Assistant refused the request"))
                    elif message.get("type") == "event" and number == self._subscription:
                        if apply(self.states, message.get("event") or {}):
                            self.changes += 1
                            self.last_change_at = time.time()
            finally:
                renew.cancel()
                receive.cancel()

    async def run(self):
        failures = 0
        while True:
            try:
                await self._session()
            except asyncio.CancelledError:
                raise
            except Exception as error:  # noqa: BLE001 - the address stays out of the log
                note = type(error).__name__
                if note != self.last_error or self.connected:
                    self._log("Home Assistant unavailable:", note)
                self.last_error = note
            if self.connected:
                failures = 0
            self.connected = False
            self._socket = None
            self.up.clear()
            # A sensor that was on when the link dropped must not hold an event open.
            self.states.clear()
            if self.down_since is None:
                self.down_since = time.monotonic()
            for reply in self._replies.values():
                if not reply.done():
                    reply.set_exception(ConnectionError("Home Assistant disconnected"))
            await asyncio.sleep(min(30, 2 * 2**failures))
            failures = min(failures + 1, 4)
