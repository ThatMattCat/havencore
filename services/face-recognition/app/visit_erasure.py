"""Optional private camera erasure before a profile deletion commits."""

import os
import re
from pathlib import Path

import aiohttp
from fastapi import HTTPException

_TOKEN = os.getenv("HAVEN_VISIT_ERASURE_TOKEN_FILE")
_URL = "http://camera-shadow:6070/v1/erase-profile"


async def forget(person_id):
    if _TOKEN is None:
        return
    try:
        token = Path(_TOKEN).read_text().strip()
        if not re.fullmatch(r"[A-Za-z0-9_-]{43,128}", token):
            raise ValueError
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=12)) as client,
            client.post(
                _URL,
                json={"person_id": str(person_id)},
                allow_redirects=False,
                headers={"Authorization": "Bearer " + token},
            ) as response,
        ):
            if (
                response.status != 200
                or not 0 < (response.content_length or 0) <= 128
                or await response.json() != {"erased": str(person_id)}
            ):
                raise ValueError
    except (OSError, ValueError, aiohttp.ClientError):
        raise HTTPException(503, "Visit erasure unconfirmed. Retry deletion.") from None
