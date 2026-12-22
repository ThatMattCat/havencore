"""Authenticated Home Assistant WebSocket shared by read-only consumers."""

import asyncio
from contextlib import asynccontextmanager

from selene_agent.utils import config


@asynccontextmanager
async def authenticated_socket(client, *, auth_timeout=None, **options):
    async with client.ws_connect(config.HA_WS_URL, **options) as ws:
        async with asyncio.timeout(auth_timeout):
            if (await ws.receive_json()).get("type") != "auth_required":
                raise ValueError()
            await ws.send_json({"type": "auth", "access_token": config.HAOS_TOKEN})
            if (await ws.receive_json()).get("type") != "auth_ok":
                raise ValueError()
        yield ws
