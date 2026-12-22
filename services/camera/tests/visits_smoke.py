"""Check the agent projections against the disposable camera supervisor."""

import asyncio
from datetime import datetime, timezone
from uuid import uuid4

import httpx
from fastapi import FastAPI
from selene_agent.api import camera_visits, pairing
from selene_agent.utils.device_registry import Device


async def main():
    camera_visits._ROOT = "http://127.0.0.1:6070/v1"
    app = FastAPI()
    app.include_router(camera_visits.dashboard)
    app.include_router(pairing.router)
    phone = Device(
        uuid4(),
        "Sample",
        datetime.now(timezone.utc),
        None,
        False,
        visit_cameras=["demo_entry"],
    )

    async def authenticate(secret):
        return phone if secret == "fixture" else None

    pairing.device_registry.authenticate = authenticate
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://agent"
    ) as client:
        for path, headers in (
            ("/camera-visits", {"X-HavenCore-Dashboard": "camera-visits"}),
            ("/companion/pairing/visits", {"Authorization": "Bearer fixture"}),
        ):
            client.headers = headers
            access = (await client.get(path + "/access")).json()
            assert access["visit_cameras"] == ["demo_entry"]
            query = {"camera": "demo_entry"}
            page = (await client.get(path, params=query)).json()
            (item,) = page["items"]
            result = await client.get(path + "/" + item["visit_id"], params=query)
            detail = result.json()
            assert "person" in item["labels"] and item["labels"] == detail["labels"]
            assert all(
                k not in result.text
                for k in (
                    "source_event_id",
                    "sound_context",
                    "sound_group_id",
                    "main_timing",
                )
            )
            if "Authorization" in headers:
                assert "alarm" not in result.text and "revision" not in detail
            else:
                assert detail["revision"] > 0
    print("Dashboard and paired visit projections verified.")


asyncio.run(main())
