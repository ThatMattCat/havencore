"""Exercise owner commands and the Android wire contract against isolated tables."""
import json
import logging
from argparse import Namespace
from uuid import UUID

import httpx
import pytest
from fastapi import FastAPI
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from selene_agent.api import pairing, push
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401

ENROLL = "/api/companion/pairing/enroll"
ME = "/api/companion/pairing/me"
PHONE = {"label": " Phone "}


def bearer(secret):
    return {"Authorization": f"Bearer {secret}"}


@pytest.fixture
async def client(pool):
    app = FastAPI()
    app.include_router(pairing.router, prefix="/api")
    app.include_router(push.router, prefix="/api")
    transport = httpx.ASGITransport(
        app=ProxyHeadersMiddleware(app, trusted_hosts="192.0.2.1"),
        client=("192.0.2.2", 1234),
    )
    async with httpx.AsyncClient(transport=transport, base_url="https://agent") as c:
        yield c


async def test_owner_lifecycle(client, capsys, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    assert await run(Namespace(command="invite")) == 0
    token = json.loads(capsys.readouterr().out)["invitation"]
    headers = bearer(token)
    assert (await client.get(ME, headers=headers)).status_code == 401
    for label in ("  ", "a\x00b", "a" * 121):
        assert (await client.post(ENROLL, headers=headers, json={"label": label})).status_code == 422

    result = await client.post(ENROLL, headers=headers, json=PHONE)
    assert result.status_code == 201
    assert result.headers["cache-control"] == "no-store"
    identity = result.json()
    secret = identity.pop("credential")
    assert identity["label"] == "Phone"
    assert identity["scopes"] == ["identity"]
    assert (await client.post(ENROLL, headers=headers, json=PHONE)).status_code == 401
    assert (await client.post(ENROLL, headers=bearer(secret), json=PHONE)).status_code == 401
    me = await client.get(ME, headers=bearer(secret))
    assert me.json() == identity
    assert me.headers["cache-control"] == "no-store"
    assert (await client.get(ME, headers=bearer(identity["pairing_id"]))).status_code == 401

    async def empty():
        return []

    monkeypatch.setattr(push.push_db, "list_devices", empty)
    assert (await client.get("/api/push/register")).json() == {"devices": []}
    assert await run(Namespace(command="list")) == 0
    listing = capsys.readouterr().out
    assert json.loads(listing)[0]["pairing_id"] == identity["pairing_id"]
    revoke = Namespace(command="revoke", pairing_id=UUID(identity["pairing_id"]))
    assert await run(revoke) == 0
    assert await run(revoke) == 1
    denied = await client.get(ME, headers=bearer(secret))
    assert denied.status_code == 401
    for value in (token, secret):
        assert value not in listing + capsys.readouterr().out + caplog.text + denied.text


async def test_reject_untrusted_transport_and_expired_invite(client, pool):
    token = (await device_registry.invite()).token
    for path, method, body in [(ENROLL, "POST", PHONE), (ME, "GET", None)]:
        forged = {**bearer(token), "X-Forwarded-Proto": "https"}
        r = await client.request(method, "http://agent" + path, headers=forged, json=body)
        assert r.status_code == 403
        for headers in ({}, bearer("unknown"), {"Authorization": "Basic abc"},
                        [("Authorization", "Bearer " + token)] * 2):
            r = await client.request(method, path, headers=headers, json=body)
            assert r.status_code == 401
            assert r.headers["www-authenticate"] == "Bearer"
    assert await pool.execute("UPDATE pairing_invitations SET expires_at = now()") == "UPDATE 1"
    expired = await client.post(ENROLL, json=PHONE, headers=bearer(token))
    assert expired.status_code == 401
    assert await device_registry.list_devices() == []


async def test_private_delivery(client, pool, monkeypatch):
    from unittest.mock import AsyncMock
    from selene_agent.autonomy.handlers.reminder import handle
    from selene_agent.api.autonomy import _serialize_item

    async def pair(label, reminders=True):
        invite = await device_registry.invite()
        result = await client.post(ENROLL, headers=bearer(invite.token),
                                   json={"label": label, "reminders": reminders})
        data = result.json()
        return data["pairing_id"], bearer(data["credential"])

    url = "/api/companion/pairing/reminders"
    origin = "https://ntfy.example"
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", origin)
    phone, auth = await pair("Phone")
    _, tablet = await pair("Tablet")
    _, legacy = await pair("Legacy", False)

    async def pickup(headers, topic):
        return await client.post(url, headers=headers, json={"endpoint": origin + "/" + topic})

    assert (await pickup(legacy, "legacy")).status_code == 403
    assert (await pickup(auth, "phone")).json() == []
    assert (await pickup(tablet, "tablet")).json() == []
    post = AsyncMock(side_effect=httpx.ConnectError("offline"))

    async def fire():
        item = {"kind": "reminder", "config": {"title": "Synthetic", "body": "Details",
                "pairing_id": phone, "one_shot": True, "channel": "signal"}}
        assert "Synthetic" not in str(_serialize_item(item))
        with monkeypatch.context() as m:
            m.setattr(httpx.AsyncClient, "post", post)
            result = await handle(item, client=None, mcp_manager=None, model_name="", base_tools=[])
        assert "Details" not in str(result)
        return result["status"]

    assert await fire() == "ok"
    post.assert_awaited_once_with(origin + "/phone", json={"type": "reminder_hint"})
    assert (await pickup(tablet, "tablet")).json() == []
    delivery, = (await pickup(auth, "phone")).json()
    assert delivery["body"] == "Details"
    ack = url + "/" + delivery["id"]
    await client.delete(ack, headers=tablet)
    assert (await pickup(auth, "phone")).json() == [delivery]
    assert (await client.delete(ack, headers=auth)).status_code == 204
    assert (await pickup(auth, "phone")).json() == []
    post.side_effect = None
    post.return_value = httpx.Response(200)
    assert await fire() == "ok"
    await pool.execute("UPDATE device_reminders SET expires_at=now()")
    assert (await pickup(auth, "phone")).json() == []
    assert await fire() == "ok"
    await device_registry.revoke(UUID(phone))
    assert (await pickup(auth, "phone")).status_code == 401
    assert await fire() == "error"
    assert post.await_count == 3


async def test_agenda_protects_target_and_content(pool, monkeypatch):
    from unittest.mock import AsyncMock, Mock
    from selene_agent.api import autonomy

    app = FastAPI()
    app.include_router(autonomy.router)
    app.state.autonomy_engine = Mock()
    invite = await device_registry.invite()
    pairing = await device_registry.claim(invite.token, "Phone", reminders=True)
    target = pairing.device.pairing_id
    item = {"kind": "reminder", "name": "Synthetic", "schedule_cron": "0 9 * * *",
            "config": {"title": "Synthetic", "pairing_id": str(target)}}
    create = AsyncMock(return_value=item)
    monkeypatch.setattr(autonomy.autonomy_db, "create_item", create)
    monkeypatch.setattr(autonomy.autonomy_db, "get_item", AsyncMock(return_value=item))
    monkeypatch.setattr(autonomy.autonomy_db, "list_all_items", AsyncMock(return_value=[item]))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://agent") as c:
        url = "/autonomy/items"
        response = await c.post(url, json=item)
        assert response.status_code == 200
        assert create.await_args.kwargs["cfg"]["channel"] == "paired"
        for result in (response, await c.get(url)):
            assert "Synthetic" not in result.text and str(target) not in result.text
        assert (await c.patch(url + "/1", json={"config": {"channel": "signal"}})).status_code == 400
        await device_registry.revoke(target)
        assert (await c.post(url, json=item)).status_code == 400
