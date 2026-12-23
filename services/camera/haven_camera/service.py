"""Separate private shadow and pilot entry points. A read-only API replica needs only reads()."""

import asyncio
import re
import secrets
import signal
import sys
import urllib.request
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

import psycopg
from fastapi import HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import visit_review
from .api import create_app
from .evidence import EvidenceStore
from .ha import Report
from .legacy import MAX_RGB
from .pilot import Approval, Pilot
from .settings import Id, Inventory, Settings
from .settings_io import SettingsError, load
from .settings_store import RevisionConflict, SettingsStore
from .setup import Request as SetupRequest
from .setup import Setup
from .shadow import Shadow, connect
from .visit_feed import VisitFeed

CONFIG = Path("/config")
DSN = "host=/run/shadow-db dbname=camera_shadow user=camera_shadow"
SOCKET = "/run/shadow-mqtt/broker.sock"

Revision = Annotated[int, Field(strict=True, ge=1, le=2**63 - 1)]


class Edit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    schema_version: Literal[1]
    camera: Id
    expected: Revision


class Split(Edit):
    action: Literal["split"]
    member_id: UUID


class Merge(Edit):
    action: Literal["merge"]
    target: UUID
    target_revision: Revision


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


def reads(dsn, token, *, media_root=None, editable=None):
    expected = credential(token)

    def authorized_feed(request: Request):
        authorize(request, expected)
        with connect(dsn, readonly=True) as db:
            yield VisitFeed(db)

    app = create_app(
        authorized_feed=authorized_feed, media_root=media_root, editable=editable
    )

    @app.exception_handler(psycopg.Error)
    async def unavailable(request, error):
        return JSONResponse({"detail": "history unavailable"}, 503)

    @app.exception_handler(RequestValidationError)
    async def invalid(request, error):
        return JSONResponse({"detail": "invalid request"}, 422)

    return app


def review_application(
    dsn, read_token, *, review_token, erase_token, media_root, inventory
):
    """Explicit review host. Never enabled on a read replica or shadow."""
    review = credential(review_token) if review_token is not None else None
    erase = credential(erase_token)
    if len({credential(read_token), review, erase}) != 3:
        raise ValueError("separate credentials required")
    app = reads(dsn, read_token, media_root=media_root)

    @app.post("/v1/erase-profile")
    def forget(body: EraseProfile, request: Request):
        authorize(request, erase)
        with connect(dsn) as db:
            revision = SettingsStore(db).status().active
            EvidenceStore(db, media_root, inventory, revision).erase_profile(
                body.person_id
            )
        return {"erased": body.person_id}

    if review is None:
        return app

    @app.get("/v1/visits/{visit_id}/reviews")
    def offers(visit_id: UUID, camera: Id, revision: int, request: Request):
        authorize(request, review)
        with connect(dsn, readonly=True) as db:
            return visit_review.offers(
                VisitFeed(db), media_root, camera, visit_id, revision
            )

    @app.post("/v1/visits/{visit_id}/reviews/{evidence_id}")
    def apply(
        visit_id: UUID, evidence_id: UUID, body: visit_review.Command, request: Request
    ):
        authorize(request, review)
        try:
            with connect(dsn) as db:
                return visit_review.apply(
                    VisitFeed(db), media_root, visit_id, evidence_id, body
                )
        except RevisionConflict:
            raise HTTPException(409, "review changed") from None

    return app


class EraseProfile(BaseModel):
    model_config = ConfigDict(extra="forbid")
    person_id: UUID


def _health(app, supervisor, read_token):
    read = credential(read_token)

    @app.get("/v1/health")
    async def health(request: Request, response: Response):
        authorize(request, read)
        result = await supervisor.checked_health()
        if request.query_params.get("load") == "1":
            pool = supervisor.pool
            result["load"] = (
                pool.load.read(result["cameras"]) if pool and pool.load else None
            )
        if supervisor.stopping.is_set():
            response.status_code = 503
        return result


def pilot_application(supervisor, read_token, review_token):
    if not supervisor.pilot:
        raise ValueError("pilot required")
    app = review_application(
        supervisor.dsn,
        read_token,
        review_token=review_token,
        erase_token=supervisor.pilot.erase_token,
        media_root=supervisor.root,
        inventory=supervisor.inventory,
    )
    _health(app, supervisor, read_token)
    return app


def application(
    shadow: Shadow,
    read_token,
    mirror_token,
    ha_token=None,
    *,
    edit_token=None,
    setup_token=None,
):
    if shadow.pilot:
        raise ValueError("shadow required")
    read, mirror = credential(read_token), credential(mirror_token)
    ha = credential(ha_token) if ha_token is not None else None
    edit = credential(edit_token) if edit_token is not None else None
    setup = credential(setup_token) if setup_token is not None else None
    tokens = [t for t in (read, mirror, ha, edit, setup) if t]
    if len(tokens) != len(set(tokens)):
        raise ValueError("separate credentials required")

    def editable():
        return sorted(shadow.cameras) if edit and not shadow.stopping.is_set() else []

    app = reads(shadow.dsn, read_token, media_root=shadow.root, editable=editable)

    if setup:
        manager = Setup(shadow)

        async def run_setup(body):
            async with shadow.changes:
                if shadow.stopping.is_set():
                    raise HTTPException(503, "stopped")
                try:
                    if body is None:
                        return await manager.catalog()
                    return await manager.handle(body)
                except RevisionConflict:
                    raise HTTPException(409, "refresh and preview again") from None
                except SettingsError as error:
                    raise HTTPException(422, str(error)) from None
                except (
                    ValueError,
                    OSError,
                    RuntimeError,
                    EOFError,
                    asyncio.TimeoutError,
                ):
                    raise HTTPException(
                        422, "check the approved streams and pinned models"
                    ) from None

        @app.get("/v1/setup")
        async def catalog(request: Request):
            authorize(request, setup)
            return await run_setup(None)

        @app.post("/v1/setup")
        async def change(request: Request):
            authorize(request, setup)
            try:
                data = await asyncio.wait_for(sample_bytes(request, 65536), 1)
                body = SetupRequest.model_validate_json(data)
            except ValidationError as exc:
                loc = exc.errors(include_input=False, include_context=False)[0]["loc"]
                detail = "check the fields and their limits"
                if loc[:2] == ("draft", "geometry") and len(loc) >= 4:
                    kind, index = loc[2:4]
                    if kind in ("zones", "lines", "masks") and isinstance(index, int):
                        hint = (
                            "choose two distinct endpoints"
                            if kind == "lines"
                            else "use 3 to 32 vertices without crossings, repeats or straight corners"
                        )
                        detail = f"{kind} item {index + 1}, check the name and coordinates and {hint}"
                raise HTTPException(422, detail) from None
            except (ValueError, asyncio.TimeoutError):
                raise HTTPException(422, "check the fields and their limits") from None
            # A lost HTTP reply must not interrupt a transaction and worker swap.
            return await asyncio.shield(run_setup(body))

    if edit:

        @app.post("/v1/visits/{visit_id}/move")
        def move(request: Request, visit_id: UUID, body: Split | Merge):
            authorize(request, edit)
            if body.camera not in editable():
                raise HTTPException(409, "inactive camera")
            writer = shadow.cameras[body.camera].store
            try:
                with connect(shadow.dsn) as db:
                    destination = writer.move(
                        body.member_id if isinstance(body, Split) else None,
                        source=visit_id,
                        expected=body.expected,
                        target=body.target if isinstance(body, Merge) else None,
                        target_revision=body.target_revision
                        if isinstance(body, Merge)
                        else None,
                        db=db,
                    )
            except RevisionConflict:
                raise HTTPException(409, "stale visit") from None
            except ValueError:
                raise HTTPException(422, "incompatible visits") from None
            return {"schema_version": 1, "visit_id": destination}

    _health(app, shadow, read_token)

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
                if not source.finish(
                    ticket, headers["x-outcome"], headers.get("x-rejection")
                ):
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
                if shadow.stopping.is_set() or worker.retired:
                    raise HTTPException(503, "stopped")
                if not worker.ha.accept(message, worker.epoch):
                    raise HTTPException(429, "busy")
            except (ValueError, asyncio.TimeoutError):
                raise HTTPException(400, "invalid report") from None
            return Response(status_code=202)

    return app


async def serve(*, pilot=False):
    import paho.mqtt.client as mqtt
    import uvicorn

    approval = None
    if pilot:
        approval = Pilot(
            load(Approval, CONFIG / "pilot.yaml"),
            Path("/run/haven-face"),
            (CONFIG / "erase").read_text().strip(),
        )
    shadow = Shadow(
        DSN,
        load(Settings, CONFIG / "settings.yaml"),
        load(Inventory, CONFIG / "inventory.yaml"),
        Path("/media"),
        managed=(CONFIG / "setup").is_file(),
        endpoints=Path("/run/camera-streams"),
        pilot=approval,
    )
    if pilot:
        app = pilot_application(
            shadow,
            (CONFIG / "read").read_text().strip(),
            (CONFIG / "review").read_text().strip()
            if (CONFIG / "review").is_file()
            else None,
        )
    else:
        app = application(
            shadow,
            (CONFIG / "read").read_text().strip(),
            (CONFIG / "mirror").read_text().strip(),
            (CONFIG / "ha").read_text().strip()
            if any(c.enabled and c.ha_inputs for c in shadow.settings.cameras)
            or (shadow.managed and (CONFIG / "ha").is_file())
            else None,
            setup_token=(CONFIG / "setup").read_text().strip()
            if shadow.managed
            else None,
            edit_token=(CONFIG / "edit").read_text().strip()
            if (CONFIG / "edit").is_file()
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
    if not shadow.history_only:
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
        if not shadow.history_only:
            client.disconnect()
            client.loop_stop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)


def pilot_main():
    return main(pilot=True)


def main(*, pilot=False):
    try:
        if sys.argv[1:] == ["health"]:
            request = urllib.request.Request("http://127.0.0.1:6070/v1/health")
            request.add_header(
                "Authorization", credential((CONFIG / "read").read_text().strip())
            )
            with urllib.request.urlopen(request, timeout=2) as response:
                return int(response.status != 200)
        return asyncio.run(serve(pilot=pilot))
    except Exception:  # noqa: BLE001 - protect service diagnostics
        print(
            "camera service unavailable, check private configuration and dependencies",
            file=sys.stderr,
        )
        return 1
