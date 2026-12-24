"""Private supervisor transport for paired phone camera setup. No HA device writes."""

import json
from pathlib import Path

from fastapi import Request

from selene_agent.api.camera_visits import _request, deny
from selene_agent.services.camera_bridge import unique_fields

_SETUP = Path("/run/camera-setup/setup")


async def setup_request(body=None):
    data = await _request("/setup", {}, credential=_SETUP, edit=body)
    try:
        response = json.loads(data)
        if isinstance(response, dict) and response.get("schema_version") == 1:
            return response
    except (ValueError, RecursionError):
        pass
    deny(502)


async def read_change(request: Request):
    raw = bytearray()
    async for chunk in request.stream():
        if len(chunk) + len(raw) > 65536:
            deny(413)
        raw.extend(chunk)
    try:
        body = json.loads(raw, object_pairs_hook=unique_fields)
    except (ValueError, RecursionError):
        deny(422)
    if not isinstance(body, dict) or body.get("action") not in (
        "pause",
        "test",
        "preview",
        "publish",
    ):
        deny(422)
    return body
