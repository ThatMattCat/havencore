"""Private shadow entry point. A read-only API replica needs only reads()."""

import asyncio
import re
import secrets
import signal
import sys
import urllib.request
from pathlib import Path
from uuid import UUID

import psycopg
from fastapi import HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api import create_app
from .ha import Report
from .legacy import MAX_RGB
from .settings import Inventory, Settings
from .settings_io import load
from .shadow import Shadow, connect
from .visit_feed import VisitFeed

CONFIG = Path("/config")
DSN = "host=/run/shadow-db dbname=camera_shadow user=camera_shadow"
SOCKET = "/run/shadow-mqtt/broker.sock"


def credential(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", value):
        raise ValueError("invalid camera service credential")
    return "Bearer " + value


def authorize(request, expected):
    headers = request.headers.getlist("authorization")
    if len(headers) != 1 or not secrets.compare_digest(
        headers[0].encode(), expected.encode()
    ):
        raise HTTPException(401, "service authentication required")


async def sample_bytes(request, size):
    data = bytearray()
    async for part in request.stream():
        if len(data) + len(part) > size:
            raise ValueError
        data.extend(part)
    return bytes(data)


def reads(dsn, token, *, media_root=None):
    expected = credential(token)

    def authorized_feed(request: Request):
        authorize(request, expected)
        with connect(dsn, readonly=True) as db:
            yield VisitFeed(db)

    app = create_app(authorized_feed=authorized_feed, media_root=media_root)

    @app.exception_handler(psycopg.Error)
    async def unavailable(request, error):
        return JSONResponse({"detail": "history unavailable"}, 503)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse({"detail": "invalid request"}, 422)

    return app


def application(shadow: Shadow, read_token, mirror_token, ha_token=None):
    read, mirror = credential(read_token), credential(mirror_token)
    ha = credential(ha_token) if ha_token is not None else None
    if read == mirror or ha in (read, mirror):
        raise ValueError("separate credentials required")
    app = reads(shadow.dsn, read_token, media_root=shadow.root)

    @app.get("/v1/health")
    async def health(request: Request, response: Response):
        authorize(request, read)
        if shadow.stopping.is_set():
            response.status_code = 503
        return shadow.health()

    @app.post("/v1/legacy/{ref}/{action}")
    async def legacy(request: Request, ref: str, action: str):
        authorize(request, mirror)
        source = shadow.sources.get(ref)
        if not source or shadow.stopping.is_set():
            raise HTTPException(404, "inactive binding")
        headers = request.headers
        try:
            if action == "begin":
                ticket = source.begin()
                if ticket is None:
                    raise HTTPException(409, "busy")
                return {"ticket": ticket}
            ticket = UUID(headers["x-burst"])
            if not source.accepts(ticket):
                raise HTTPException(409, "inactive burst")
            if action == "finish":
                if not source.finish(ticket, headers["x-outcome"]):
                    raise ValueError
            elif action == "frame":
                width, height = int(headers["x-width"]), int(headers["x-height"])
                size = int(headers["content-length"])
                if not 0 < size == width * height * 3 <= MAX_RGB:
                    raise ValueError
                rgb = await asyncio.wait_for(sample_bytes(request, size), 0.5)
                if not source.offer(
                    ticket, int(headers["x-sample-ms"]), width, height, rgb
                ):
                    raise ValueError
            else:
                raise ValueError
        except (ValueError, KeyError, asyncio.TimeoutError):
            raise HTTPException(400, "invalid sample") from None
        return Response(status_code=204)

    if ha:

        @app.post("/v1/ha/{camera}")
        async def report(request: Request, camera: str):
            authorize(request, ha)
            worker = shadow.cameras.get(camera)
            if not worker or not worker.ha.labels or shadow.stopping.is_set():
                raise HTTPException(404, "inactive binding")
            try:
                data = await asyncio.wait_for(sample_bytes(request, 8192), 0.5)
                message = Report.model_validate_json(data)
                if shadow.stopping.is_set():
                    raise HTTPException(503, "stopped")
                if not worker.ha.accept(message, worker.epoch):
                    raise HTTPException(429, "busy")
            except (ValueError, asyncio.TimeoutError):
                raise HTTPException(400, "invalid report") from None
            return Response(status_code=202)

    return app


async def serve():
    import paho.mqtt.client as mqtt
    import uvicorn

    shadow = Shadow(
        DSN,
        load(Settings, CONFIG / "settings.yaml"),
        load(Inventory, CONFIG / "inventory.yaml"),
        Path("/media"),
    )
    app = application(
        shadow,
        (CONFIG / "read").read_text().strip(),
        (CONFIG / "mirror").read_text().strip(),
        (CONFIG / "ha").read_text().strip()
        if any(c.enabled and c.ha_inputs for c in shadow.settings.cameras)
        else None,
    )
    server = uvicorn.Server(
        uvicorn.Config(
            app,
            host="0.0.0.0",
            port=6070,
            access_log=False,
            proxy_headers=False,
            limit_concurrency=48,
            timeout_graceful_shutdown=3,
            log_level="warning",
        )
    )
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="unix")
    client.max_queued_messages_set(1)
    # Uvicorn re-raises captured signals after its own graceful shutdown.
    # Let the supervisor finish draining before the interpreter exits.
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        loop.add_signal_handler(sig, shadow.stopping.set)
    client.connect_async(SOCKET)
    client.loop_start()
    try:
        async with shadow.supervise(Path("/models"), Path("/fixtures"), client):
            listener = asyncio.create_task(server.serve())
            stopped = asyncio.create_task(shadow.stopping.wait())
            await asyncio.wait([listener, stopped], return_when=asyncio.FIRST_COMPLETED)
            server.should_exit = True
            stopped.cancel()
            await listener
            return int(bool(shadow.failure or not server.started))
    finally:
        client.disconnect()
        client.loop_stop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


def main():
    try:
        if sys.argv[1:] == ["health"]:
            request = urllib.request.Request("http://127.0.0.1:6070/v1/health")
            request.add_header(
                "Authorization", credential((CONFIG / "read").read_text().strip())
            )
            with urllib.request.urlopen(request, timeout=2) as response:
                return int(response.status != 200)
        return asyncio.run(serve())
    except Exception:  # noqa: BLE001 - protect service diagnostics
        print(
            "camera shadow unavailable, check private configuration and dependencies",
            file=sys.stderr,
        )
        return 1
