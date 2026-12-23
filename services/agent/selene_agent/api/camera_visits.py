"""Project private camera history at the agent boundary. No shared response cache."""

import asyncio
import hmac
import re
import secrets
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated
from uuid import UUID

import aiohttp
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.routing import APIRoute
from pydantic import TypeAdapter

from selene_agent.api import camera_health, face_review, visit_playback, visit_recap
from selene_agent.api import visit_models as wire
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import Device
from selene_agent.utils.origins import is_same_host_origin

_ROOT = "http://camera-shadow:6070/v1"
_TOKEN = Path("/run/camera-visits/read")
_REVIEW = Path("/run/camera-visits/review")
_EDIT = Path("/run/camera-visits/edit")
_HEADERS = {"Cache-Control": "private, no-store", "X-Content-Type-Options": "nosniff"}
_PATH_KEY = secrets.token_bytes(32)


def deny(status=404):
    raise HTTPException(status, "Camera activity unavailable", headers=_HEADERS)


class PrivateRoute(APIRoute):
    def get_route_handler(self):
        handle = super().get_route_handler()

        async def private(request):
            try:
                response = await handle(request)
            except RequestValidationError:
                deny(422)
            response.headers.update(_HEADERS)
            return response

        return private


def _read_token(path):
    with path.open() as source:
        data = source.read(130)
    if len(data) == 130 or not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", data.strip()):
        deny(503)
    return data.strip()


async def _request(path, params, *, media_type="application/json", edit=None, credential=None):
    """Only fixed private destinations, service credentials and bounded responses."""
    try:
        token = await asyncio.to_thread(_read_token, credential or (_EDIT if edit else _TOKEN))
        maximum = (4 if media_type == "application/json" else 64) << 20
        async with (
            aiohttp.ClientSession(
                timeout=aiohttp.ClientTimeout(total=12, connect=2), auto_decompress=False
            ) as client,
            client.request(
                "POST" if edit else "GET",
                _ROOT + path,
                params=params,
                json=edit,
                headers={"Authorization": "Bearer " + token},
                allow_redirects=False,
            ) as reply,
        ):
            if credential and credential != _REVIEW and reply.status == 422 and 0 < (reply.content_length or 0) <= 512:
                # Only the setup validator emits field-level, non-echoing errors.
                issue = (await reply.json()).get("detail")
                if isinstance(issue, str) and re.fullmatch(r"[a-zA-Z0-9 .,_()-]{1,160}", issue):
                    raise HTTPException(422, issue, headers=_HEADERS)
            if edit and reply.status in (409, 422):
                deny(reply.status)
            if reply.status == 400:
                deny(400)
            if reply.status == 404:
                deny()
            if (
                reply.status != 200
                or reply.content_type != media_type
                or reply.headers.get("Content-Encoding")
            ):
                deny(502)
            size = reply.content_length
            if size is None or not 0 < size <= maximum:
                deny(502)
            return await reply.content.readexactly(size)
    except (aiohttp.ClientError, TimeoutError, OSError, ValueError, asyncio.IncompleteReadError):
        deny(503)


async def _read(model, path, *, edit=None, **params):
    data = await _request(path, params, edit=edit)
    try:
        return model.model_validate_json(data, strict=True)
    except ValueError:
        deny(502)


def phone_access(device: Device) -> wire.Access:
    if device.display or not device.visit_cameras:
        deny(403)
    history = set(device.visit_cameras)
    return wire.Access(
        visit_cameras=device.visit_cameras,
        clip_cameras=sorted(history.intersection(device.clip_cameras)),
        sound_cameras=sorted(history.intersection(device.sound_cameras)),
        people=device.people_access in ("read", "review"),
        review=True if device.people_access == "review" else None,
    )


@dataclass(frozen=True)
class Reader:
    access: wire.Access
    check: Callable[[], Awaitable[None]]
    dashboard: bool = False
    device: Device | None = None

    def require(self, camera):
        if camera not in self.access.visit_cameras:
            deny(403)


def require_dashboard(request: Request, marker: str):
    headers = request.headers
    if (
        headers.getlist("x-havencore-dashboard") != [marker]
        or "authorization" in headers
        or headers.getlist("sec-fetch-site") not in ([], ["same-origin"])
        or len(headers.getlist("origin")) > 1
        or (
            ("origin" in headers or request.method != "GET")
            and not is_same_host_origin(headers.get("origin"), headers.get("host"))
        )
    ):
        deny(403)


async def _dashboard(request: Request):
    require_dashboard(request, "camera-visits")
    catalog = await _read(wire.Catalog, "/cameras")

    async def trusted():
        pass

    editable = []
    if catalog.edit_cameras and await asyncio.to_thread(_EDIT.is_file):
        editable = sorted(set(catalog.cameras).intersection(catalog.edit_cameras))
    return Reader(
        wire.Access(
            visit_cameras=catalog.cameras,
            clip_cameras=catalog.cameras,
            sound_cameras=catalog.cameras,
            people=True,
            review=True,
            edit_cameras=editable,
        ),
        trusted,
        dashboard=True,
    )


def _links(visit, access, observations):
    # The service resolves both endpoints and supporting evidence in one fresh
    # snapshot. Do not treat the local revision as a validator for the peer.
    for link in visit.links:
        a, b = link.departure, link.arrival
        if (
            not link.enabled
            or a.camera == b.camera
            or a.visit_id == b.visit_id
            or a.camera not in access.visit_cameras
            or b.camera not in access.visit_cameras
        ):
            continue
        local = a if a.visit_id == visit.visit_id else b
        sighting = observations.get(local.observation_id)
        if (
            local.visit_id != visit.visit_id
            or local.camera != visit.camera
            or not sighting
            or sighting.kind != "object"
            or not any(
                fact.kind == "crossing" and fact.line == local.line and fact.direction == local.direction
                for fact in sighting.spatial
            )
        ):
            continue
        support = link.corroboration
        if support.kind == "independent_matches":
            if not access.people:
                continue
        elif not support.observation_id or (
            local == b
            and (
                support.observation_id not in observations
                or observations[support.observation_id].kind != "ha"
            )
        ):
            continue
        yield wire.Link(
            route_id=link.route_id,
            departure=a,
            arrival=b,
            travel_ms=link.travel_ms,
            uncertainty_ms=link.uncertainty_ms,
        )


def _evidence(visit, access, observations):
    now = datetime.now(UTC)
    if access.people:
        owners = {
            o.decision_id: o
            for o in visit.observations
            if o.kind == "object" and o.label == "person" and o.decision_id and o.decision
        }
        for item in visit.face_evidence:
            owner = owners.get(item.decision_id)
            if owner and item.expires_at > now:
                yield wire.Evidence(
                    evidence_id=item.evidence_id,
                    member_id=owner.member_id,
                    observation_id=owner.id,
                    expires_at=item.expires_at,
                    kind="thumbnail" if item.kind == "thumbnail" else "face",
                )
    if visit.camera in access.clip_cameras:
        for clip in visit.clips:
            if clip.expires_at > now and any(
                o.kind == "object"
                and o.member_id == clip.member_id
                and clip.start_at <= o.observed_at < clip.end_at
                for o in observations.values()
            ):
                yield wire.Evidence(**clip.model_dump())


def _project(visit, reader):
    access = reader.access
    observations = {}
    for row in visit.observations:
        # A visit is camera-local. Refuse inseparable or ambiguous source data.
        if (
            row.camera != visit.camera
            or row.id in observations
            or (row.kind == "sound") != (row.label in wire.SOUNDS)
        ):
            deny()
        if row.kind == "sound" and row.camera not in access.sound_cameras:
            continue
        observations[row.id] = wire.Observation(
            id=row.id,
            member_id=row.member_id,
            observed_at=row.observed_at,
            kind=row.kind,
            label=row.label,
            validity=row.validity,
            ha_state=row.ha_state if row.kind == "ha" else None,
            score=row.score,
            spatial=row.spatial if row.kind == "object" else [],
            face=row.decision if access.people and row.kind == "object" and row.label == "person" else None,
        )
    if not any(o.kind != "gap" for o in observations.values()):
        deny()
    # Clear may include extra frames on either side of the original walk.
    # Never use the private visit clock, which can include hidden sound.
    bounds = visit.object_bounds
    if bounds:
        if (
            bounds.first > bounds.last
            or visit.moves
            or not any(o.kind == "object" and o.source == "clear" for o in visit.observations)
        ):
            deny(502)
        times = [bounds.first, bounds.last]
        times.extend(o.observed_at for o in observations.values() if o.kind != "object")
    else:
        times = [o.observed_at for o in observations.values()]
    return wire.Detail(
        schema_version=1,
        camera=visit.camera,
        visit_id=visit.visit_id,
        started_at=min(times),
        last_at=max(times),
        labels=sorted({o.label for o in observations.values()}),
        observations=list(observations.values()),
        report_stage=visit.report_stage,
        revision=visit.revision if reader.dashboard else None,
        state=visit.state if reader.dashboard else None,
        end_reason=visit.end_reason if reader.dashboard else None,
        evidence=list(_evidence(visit, access, observations)),
        recording=visit.recording
        if (
            visit.recording
            and visit.camera in access.clip_cameras
            and visit.state == "closed"
            and not visit.moves
            and visit.recording.expires_at > datetime.now(UTC)
            and any(o.kind == "object" and o.source in ("tracker", "clear") for o in visit.observations)
        )
        else None,
        links=list(_links(visit, access, observations)),
        moves=visit.moves if reader.dashboard else None,
    )


async def _visit(reader, camera, visit_id):
    reader.require(camera)
    visit = await _read(wire.Visit, f"/visits/{visit_id}")
    if visit.camera != camera or visit.visit_id != visit_id:
        deny()
    return _project(visit, reader), visit


async def _detail(reader, camera, visit_id):
    detail, visit = await _visit(reader, camera, visit_id)
    return detail, visit.revision


def _path_version(reader, detail, revision):
    # Equality only. The private counter includes changes the phone cannot see.
    # A restart, change of principal or change of scope requires fresh detail.
    principal = reader.device.pairing_id if reader.device else "dashboard"
    key = f"{principal}/{reader.access.model_dump_json()}/{detail.camera}/{detail.visit_id}/{revision}"
    return hmac.digest(_PATH_KEY, key.encode(), "sha256").hex()


async def _paths(reader, visit_id, query):
    detail, revision = await _detail(reader, query.camera, visit_id)
    version = _path_version(reader, detail, revision)
    if not hmac.compare_digest(version, query.version):
        deny(409)
    anchors = {row.id: row.member_id for row in detail.observations if row.kind == "object"}
    params = {"camera": query.camera, "revision": revision}
    if query.after:
        if query.after not in anchors.values():
            deny()
        params["after"] = str(query.after)
    await reader.check()
    try:
        page = await _read(wire.SourcePaths, f"/visits/{visit_id}/paths", **params)
    except HTTPException as exc:
        # Old workers have no paths route. Distinguish that from a withdrawn
        # visit or an edit during the read before keeping the text sequence.
        if exc.status_code != 404:
            raise
        _, latest = await _detail(reader, query.camera, visit_id)
        if latest != revision:
            deny(409)
        if query.after:
            raise
        page = wire.SourcePaths(
            schema_version=1, camera=query.camera, visit_id=visit_id, revision=revision, items=[], next=None
        )
    if (page.camera, page.visit_id, page.revision) != (query.camera, visit_id, revision):
        deny(502)
    previous = query.after
    for item in page.items:
        if (
            anchors.get(item.anchor_id) != item.member_id
            or (previous and previous >= item.member_id)
            or not item.points[0].start
            or any(b.ms <= a.ms for a, b in zip(item.points, item.points[1:]))
        ):
            deny(502)
        previous = item.member_id
    if page.next and (page.next != previous or len(page.items) != 16):
        deny(502)
    await reader.check()
    return wire.PathPage(
        schema_version=1,
        camera=query.camera,
        visit_id=visit_id,
        path_version=version,
        items=page.items,
        next=page.next,
    )


def _media(data, media_type, ranges):
    size = len(data)
    headers = {"Accept-Ranges": "bytes"}
    if not ranges:
        return Response(data, media_type=media_type, headers=headers)
    match = re.fullmatch(r"bytes=([0-9]{0,19})-([0-9]{0,19})", ranges[0], re.IGNORECASE)
    if len(ranges) == 1 and match:
        left, right = match.groups()
        start = int(left) if left else max(0, size - int(right or 0))
        end = min(size - 1, int(right)) if left and right else size - 1
        if start <= end:
            headers["Content-Range"] = f"bytes {start}-{end}/{size}"
            return Response(data[start : end + 1], 206, media_type=media_type, headers=headers)
    headers["Content-Range"] = f"bytes */{size}"
    return Response(status_code=416, headers=headers)


async def _offers(reader, result, revision):
    if not reader.access.review or not await asyncio.to_thread(_REVIEW.is_file):
        return
    crops = {e.evidence_id: e for e in result.evidence if e.kind == "face"}
    if not crops:
        return
    await reader.check()
    raw = await _request(
        f"/visits/{result.visit_id}/reviews",
        {"camera": result.camera, "revision": revision},
        credential=_REVIEW,
    )
    try:
        offers = TypeAdapter(list[wire.Offer]).validate_json(raw, strict=True)
    except ValueError:
        deny(502)
    for offer in offers:
        item = crops.get(offer.evidence_id)
        if item is None or item.review:
            deny(502)
        if item.expires_at > datetime.now(UTC):
            item.review = wire.Review(revision=offer.revision, proof=offer.proof)


async def _review(reader, camera, visit_id, evidence_id, command):
    reader.require(camera)
    if not reader.access.review or (not reader.dashboard and not reader.device):
        deny(403)
    if command.name or command.action not in ("label", "correct", "dismiss"):
        deny(422)
    await face_review._authorized(reader.device)
    await reader.check()
    phone = reader.device.pairing_id if reader.device else None
    # Serialize the authorization point with revocation and profile deletion.
    # The camera checks membership, proof, current decision and bytes under
    # its own locks. No phone credential or profile name crosses that boundary.
    async with conversation_db.pool.acquire() as conn, conn.transaction():
        if phone and not await conn.fetchval(
            """
            SELECT true FROM paired_devices WHERE pairing_id=$1 AND NOT display
            AND revoked_at IS NULL AND people_access='review' AND $2=ANY(visit_cameras)
            FOR SHARE
        """,
            phone,
            camera,
        ):
            deny(403)
        name = None
        if command.person_id:
            name = await conn.fetchval("SELECT name FROM people WHERE id=$1 FOR SHARE", command.person_id)
            if not name:
                deny(409)
        body = command.model_dump(mode="json", exclude_none=True)
        body["camera"] = camera
        if phone:
            body["phone"] = str(phone)
        raw = await _request(
            f"/visits/{visit_id}/reviews/{evidence_id}",
            {},
            edit=body,
            credential=_REVIEW,
        )
        try:
            saved = wire.SavedReview.model_validate_json(raw, strict=True)
        except ValueError:
            deny(502)
        if (
            saved.id != evidence_id
            or saved.action != command.action
            or saved.request_id != command.request_id
            or saved.person_id != command.person_id
            or saved.revision != command.expected_revision + 1
        ):
            deny(502)
    await reader.check()
    return dict(
        schema_version=1,
        **saved.model_dump(),
        person_name=name,
        review_state="confirmed" if name else "rejected",
        embedding_contributed=False,
        reference_id=None,
        removed=0,
        undo_request_id=None,
    )


def routes(prefix, authorize, filters=wire.Filters):
    router = APIRouter(prefix=prefix, route_class=PrivateRoute)
    Current = Annotated[Reader, Depends(authorize)]

    @router.get("/access", response_model_exclude_none=True)
    async def access(reader: Current) -> wire.Access:
        return reader.access

    @router.get("")
    async def visits(filters: Annotated[filters, Query()], reader: Current) -> wire.Page:
        reader.require(filters.camera)
        sound = filters.camera in reader.access.sound_cameras
        page = await _read(
            wire.Activity,
            "/activity",
            sound=str(sound).lower(),
            **filters.model_dump(mode="json", exclude_none=True),
        )
        filtered = isinstance(filters, wire.Timeline) and filters.filtered()
        if page.sound != sound or page.filtered != filtered or len(page.items) > filters.limit:
            deny(502)
        for row in page.items:
            if row.camera != filters.camera or (not sound and wire.SOUNDS.intersection(row.labels)):
                deny(502)
            if not reader.dashboard:
                row.revision = row.state = row.end_reason = None
        await reader.check()
        return wire.Page(schema_version=1, items=page.items, next=page.next)

    @router.get("/health", response_model_exclude_none=True)
    async def health(
        request: Request, target: Annotated[wire.Target, Query()], reader: Current
    ) -> camera_health.Report:
        if not reader.dashboard and "x-havencore-dashboard" in request.headers:
            deny(403)
        return await camera_health.read(reader, target.camera)

    @router.get("/recap")
    async def recap(window: Annotated[visit_recap.Window, Query()], reader: Current) -> visit_recap.Recap:
        return await visit_recap.read(reader, window)

    @router.get("/{visit_id}/wildlife/{observation_id}")
    async def wildlife(
        visit_id: UUID, observation_id: UUID, target: Annotated[wire.Target, Query()], reader: Current
    ) -> visit_recap.Preview:
        return await visit_recap.preview(reader, target.camera, visit_id, observation_id)

    @router.get("/{visit_id}", response_model_exclude_none=True)
    async def detail(visit_id: UUID, target: Annotated[wire.Target, Query()], reader: Current) -> wire.Detail:
        result, revision = await _detail(reader, target.camera, visit_id)
        await _offers(reader, result, revision)
        if any(row.kind == "object" for row in result.observations):
            result.path_version = _path_version(reader, result, revision)
        await reader.check()
        return result

    @router.get("/{visit_id}/paths")
    async def paths(
        request: Request, visit_id: UUID, query: Annotated[wire.PathQuery, Query()], reader: Current
    ) -> wire.PathPage:
        if not reader.dashboard and "x-havencore-dashboard" in request.headers:
            deny(403)
        return await _paths(reader, visit_id, query)

    @router.get("/{visit_id}/recordings/{recording_id}", response_model_exclude_none=True)
    async def recording(
        request: Request,
        visit_id: UUID,
        recording_id: UUID,
        query: Annotated[visit_playback.IndexQuery, Query()],
        reader: Current,
    ) -> visit_playback.Index:
        return await visit_playback.read(request, reader, visit_id, recording_id, query)

    @router.get(
        "/{visit_id}/recordings/{recording_id}/parts/{part}",
        response_class=Response,
        responses={
            200: {"content": {"video/mp4": {}}},
            206: {"description": "Single byte range"},
            416: {"description": "Invalid range"},
        },
    )
    async def recording_part(
        request: Request,
        visit_id: UUID,
        recording_id: UUID,
        part: int,
        query: Annotated[visit_playback.PlaybackQuery, Query()],
        reader: Current,
    ):
        return await visit_playback.read(request, reader, visit_id, recording_id, query, part=part)

    @router.post("/{visit_id}/reviews/{evidence_id}")
    async def review(
        request: Request,
        visit_id: UUID,
        evidence_id: UUID,
        target: Annotated[wire.Target, Query()],
        body: face_review.Action,
        reader: Current,
    ):
        if not reader.dashboard and "x-havencore-dashboard" in request.headers:
            deny(403)
        return await _review(reader, target.camera, visit_id, evidence_id, body)

    @router.get(
        "/{visit_id}/evidence/{evidence_id}",
        response_class=Response,
        responses={
            200: {"content": {"image/png": {}, "video/mp4": {}}},
            206: {"description": "Single byte range"},
            416: {"description": "Invalid range"},
        },
    )
    async def evidence(
        request: Request,
        visit_id: UUID,
        evidence_id: UUID,
        target: Annotated[wire.Target, Query()],
        reader: Current,
    ):
        result, revision = await _detail(reader, target.camera, visit_id)
        item = next((e for e in result.evidence if e.evidence_id == evidence_id), None)
        if not item:
            deny()
        await reader.check()
        media_type = "video/mp4" if item.kind == "clip" else "image/png"
        data = await _request(
            f"/visits/{visit_id}/evidence/{evidence_id}",
            {"camera": target.camera, "revision": revision},
            media_type=media_type,
        )
        # Files can be erased or blocked by a mask change without a visit edit.
        # Re-resolve the reference after the transfer, then check the principal.
        latest, _ = await _detail(reader, target.camera, visit_id)
        await reader.check()
        if item not in latest.evidence or item.expires_at <= datetime.now(UTC):
            deny()
        ranges = [] if "if-range" in request.headers else request.headers.getlist("range")
        return _media(data, media_type, ranges)

    return router


dashboard = routes("/camera-visits", _dashboard, wire.Timeline)


@dashboard.post("/{visit_id}/move")
async def move(
    visit_id: UUID, body: wire.Split | wire.Merge, reader: Annotated[Reader, Depends(_dashboard)]
) -> wire.Destination:
    reader.require(body.camera)
    if body.camera not in (reader.access.edit_cameras or []):
        deny(403)
    result = await _read(wire.Destination, f"/visits/{visit_id}/move", edit=body.model_dump(mode="json"))
    if result.visit_id == visit_id or isinstance(body, wire.Merge) and result.visit_id != body.target:
        deny(502)
    return result
