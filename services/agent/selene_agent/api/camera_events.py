"""Dashboard pass-through to the camera worker's events, clips and live frame.

The worker (`camera` in compose, `haven_camera.live`) owns the data. This
only relays requests so the dashboard can reach it on the agent's port,
including Range requests for video seeking and the small JSON bodies sent
with PUT and POST: a camera's shapes (`cameras/<id>/zones`), the household
notes (`notes`), the owner's answer to a verdict (`events/<id>/feedback`),
a selection of events (`events/selection`) and a job over one (`jobs`).
The verdict routes (`events/<id>/verdict`, `cameras/<id>/verdict`,
`verdict`) pass through like every other path, and so do the list's
(`events/page`, `events/counts`, `events/changes`) with their filters.

Pictures keep what the worker says about caching: `Cache-Control`, and for
an image also `ETag` and `Last-Modified`. The browser's `If-None-Match` and
`If-Modified-Since` go to the worker, and its 304 comes back with no body.
An event's small picture (`events/<id>/thumb.jpg?kind=subject&v=<version>`)
is then fetched once and kept, and an unchanged live picture costs no bytes.
"""

import os
import re

import aiohttp
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse

CAMERA_URL = os.environ.get("CAMERA_WORKER_URL", "http://camera:6020")
_PATH = re.compile(r"^[A-Za-z0-9_./-]{1,200}$")
_PASS = ("content-type", "content-length", "content-range", "accept-ranges", "cache-control", "x-frame-age-ms")
# What a browser needs to ask "has it changed?". Only pictures carry them on:
# video and JSON answer as before.
_VALIDATORS = ("etag", "last-modified")
_ASK = ("Range", "If-None-Match", "If-Modified-Since")
_MAX_BODY = 1024 * 1024
_TIMEOUT = aiohttp.ClientTimeout(total=None, connect=5, sock_read=60)

router = APIRouter(prefix="/camera-events")


@router.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE"])
async def relay(path: str, request: Request):
    if not _PATH.match(path) or ".." in path:
        raise HTTPException(404)
    headers = {name: request.headers[name] for name in _ASK if name in request.headers}
    data = None
    try:
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        raise HTTPException(400) from None
    # A POST without a body stays one: most of the worker's are.
    if request.method == "PUT" or (request.method == "POST" and declared > 0):
        if declared > _MAX_BODY:
            raise HTTPException(413)
        data = await request.body()
        if len(data) > _MAX_BODY:
            raise HTTPException(413)
        headers["Content-Type"] = request.headers.get("content-type", "application/json")
    session = aiohttp.ClientSession(timeout=_TIMEOUT)
    try:
        upstream = await session.request(
            request.method,
            f"{CAMERA_URL}/{path}",
            params=dict(request.query_params),
            headers=headers,
            data=data,
        )
    except aiohttp.ClientError:
        await session.close()
        raise HTTPException(503, "Camera worker unavailable") from None

    picture = upstream.status == 304 or upstream.content_type.startswith("image/")
    passed = _PASS + _VALIDATORS if picture else _PASS
    found = {k: v for k, v in upstream.headers.items() if k.lower() in passed}
    if upstream.status == 304:
        # Not modified: the browser already has it. There is no body to relay.
        upstream.release()
        await session.close()
        for name in [k for k in found if k.lower() in ("content-length", "content-type", "content-range")]:
            del found[name]
        return Response(status_code=304, headers=found)

    async def body():
        try:
            async for chunk in upstream.content.iter_chunked(64 * 1024):
                yield chunk
        finally:
            upstream.release()
            await session.close()

    return StreamingResponse(body(), status_code=upstream.status, headers=found)
