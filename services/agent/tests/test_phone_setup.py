"""Synthetic supervisor, actual grant storage and paired HTTPS routes."""

# ruff: noqa: F811
from argparse import Namespace
from dataclasses import replace

import pytest

from selene_agent.api import camera_setup, phone_setup
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import ME, client  # noqa: F401
from tests.test_permissions import access, load, role, write
from tests.test_rooms import pair

ROOT = "/api/companion/pairing/camera-setup"
ACCESS = ROOT + "/access"
ENTRY = ROOT + "?camera=entry"
DRAFT = {
    "profile": "entry",
    "capture": {},
    "min_score": None,
    "ha_inputs": [],
    "reverse_streams": False,
    "listen": False,
    "sounds": [],
    "max_bytes": 4096,
    "retention": {"known": 60, "unidentified": 60, "clip": 60, "thumbnail": 60},
    "geometry": {"zones": [], "lines": [], "masks": []},
}
SNAPSHOT = {
    "enabled": True,
    "profile": "entry",
    "inputs": [],
    "reverse_streams": False,
    "listen": False,
    "sounds": [],
    "max_bytes": 4096,
    "known_seconds": 60,
    "unidentified_seconds": 60,
    "thumbnail_seconds": 60,
    "clip_seconds": 60,
}
CAMERA = {
    "id": "entry",
    "adapter": "fixture",
    "video": True,
    "main": True,
    "max_fps": 15,
    "microphone": False,
    "sounds": [],
    "inputs": [],
    "effective": None,
    "projected": False,
    "host_masks": [],
    "draft": DRAFT | {"private": "hidden"},
    "health": "hidden",
}
BASE = {"schema_version": 1, "camera": "entry", "expected": 3}
PREVIEW = dict(BASE, action="preview", name="example", draft=DRAFT)


@pytest.fixture
def supervisor(monkeypatch):
    calls = []

    async def setup(body=None):
        calls.append(body)
        if body is None:
            return {
                "schema_version": 1,
                "revision": 3,
                "cameras": [CAMERA, {"id": "hidden"}],
                "profiles": [{"id": "hidden"}],
                "history": [{"name": "hidden", "revision": 2}],
            }
        if body["action"] == "preview":
            return {
                "schema_version": 1,
                "before": {},
                "after": SNAPSHOT | {"private": "hidden"},
                "blocked": None,
                "review": "b" * 64,
                "replay": {
                    "before": None,
                    "after": {"samples": 61, "outside": 0, "masked": 0, "facts": []},
                },
                "previous_examples": [],
                "examples": [],
                "mask_changed": False,
                "may_uncover": False,
                "keep_readers": False,
                "usage": "hidden",
                "fps": 55,
            }
        if body["action"] == "test":
            return {"schema_version": 1, "role": "sub", "width": 24, "height": 18, "source": "hidden"}
        if body["action"] == "publish":
            assert body["review"] == "b" * 64
        return {"schema_version": 1, "revision": 4, "private": "hidden"}

    monkeypatch.setattr(camera_setup, "setup_request", setup)
    return calls


async def test_explicit_targets_only_and_revoked_role(client, pool, supervisor):
    uid, auth = await pair(client)
    kiosk, screen = await display(client)
    assert not await registry.set_camera_config(kiosk, ["entry"])
    await registry.set_visits(uid, ["entry"], ["entry"], ["entry"])
    await registry.set_cameras(uid, ["camera.entry"])
    state = await load(client)
    assert all("camera_configure" not in r["grants"] for r in state["roles"])
    for headers in (auth, screen):
        assert (await client.get(ACCESS, headers=headers)).status_code == 403
        assert (await client.post(ROOT, headers=headers, json=PREVIEW)).status_code == 403
    policy = {"display": False, "name": "Setup", "grants": ["camera_configure"]}
    await write(client, state, "/roles", "POST", 422, role=policy | {"display": True})
    state = await write(client, state, "/roles", "POST", 201, role=policy)
    setup = access(state, uid, "Setup", cameras=[], visit_cameras=[], clip_cameras=[], sound_cameras=[])
    for invalid in (["*"], ["camera.entry"], ["entry", "entry"], ["UPPER"]):
        await write(
            client,
            state,
            f"/devices/{uid}",
            status=422,
            access=setup | {"config_cameras": invalid},
        )
    state = await write(client, state, f"/devices/{uid}", access=setup | {"config_cameras": ["entry"]})
    await registry.ensure_schema()
    assert (await client.get(ME, headers=auth)).json()["scopes"] == ["identity"]
    assert (await client.get(ACCESS, headers=auth)).json()["config_cameras"] == ["entry"]
    assert (await client.get("/api/companion/pairing/visits/access", headers=auth)).status_code == 403
    path = "/roles/" + role(state, "Setup")["id"]
    for grants in ([], policy["grants"]):
        state = await write(client, state, path, role=policy | {"grants": grants})
        assert (await client.get(ENTRY, headers=auth)).status_code == 403
    assert not supervisor


@pytest.mark.parametrize("adapter", ["fixture", "rtsp"])
async def test_scope_and_one_use_review(client, supervisor, monkeypatch, adapter):
    monkeypatch.setitem(CAMERA, "adapter", adapter)
    monkeypatch.setitem(CAMERA, "rtsp", {"sub": {"endpoint_ref": "hidden"}})
    uid, auth = await pair(client)
    other, second = await pair(client)
    for pairing in (uid, other):
        assert await run(Namespace(command="camera-setup", pairing_id=pairing, cameras=["entry"])) == 0
    assert (await client.get("http://agent" + ENTRY, headers=auth)).status_code == 403
    assert (
        await client.get(ENTRY, headers=auth | {"X-HavenCore-Dashboard": "camera-setup"})
    ).status_code == 403
    assert (await client.get(ROOT + "?camera=hidden", headers=auth)).status_code == 403
    assert (
        await client.post(ROOT, headers=auth, json=PREVIEW | {"camera": "hidden"})
    ).status_code == 403
    assert (
        await client.post(
            ROOT, headers=auth, content=b'{"camera":"x","camera":"entry","action":"pause"}'
        )
    ).status_code == 422
    assert (await client.post(ROOT, headers=auth, content=b"x" * 65537)).status_code == 413
    assert not supervisor
    result = await client.get(ENTRY, headers=auth)
    assert result.status_code == 200 and "hidden" not in result.text
    assert result.json()["history"] == [2] and result.json()["camera"]["draft"] == DRAFT

    async def post(body, status=200, headers=auth):
        response = await client.post(ROOT, headers=headers, json=body)
        assert "no-store" in response.headers["cache-control"]
        assert "hidden" not in response.text and "b" * 64 not in response.text
        assert response.status_code == status, response.text
        return response.json()

    assert result.json()["camera"]["adapter"] == adapter
    probe = await post(dict(BASE, action="test", role="sub", draft=DRAFT))
    assert probe == {
        "schema_version": 1,
        "camera": "entry",
        "role": "sub",
        "width": 24,
        "height": 18,
    }
    await post(dict(PREVIEW, expected=2), 409)
    await post(dict(PREVIEW, draft=DRAFT | {"profile": "hidden"}), 422)

    async def reviewed():
        preview = await post(PREVIEW)
        assert "usage" not in preview and "fps" not in preview
        return dict(PREVIEW, action="publish", review=preview["review"])

    save = await reviewed()
    await post(save, 409, second)
    await post(dict(save, replay={"reverse": True}), 409)
    save = await reviewed()
    phone_setup._reviews[uid] = replace(phone_setup._reviews[uid], expires=0)
    await post(save, 409)
    save = await reviewed()
    assert (await post(save))["revision"] == 4
    await post(save, 409)
    assert sum(bool(x and x["action"] == "publish") for x in supervisor) == 1


async def test_revocation_during_catalog_blocks_dispatch_and_disclosure(
    client, supervisor, monkeypatch
):
    uid, auth = await pair(client)
    setup = camera_setup.setup_request

    async def revoke(body=None):
        result = await setup(body)
        await registry.set_camera_config(uid, [])
        return result

    monkeypatch.setattr(camera_setup, "setup_request", revoke)
    await registry.set_camera_config(uid, ["entry"])
    assert (await client.get(ENTRY, headers=auth)).status_code == 403
    await registry.set_camera_config(uid, ["entry"])
    assert (await client.post(ROOT, headers=auth, json=dict(BASE, action="pause"))).status_code == 403
    assert supervisor == [None, None]


async def test_inconsistent_and_blocked_previews_never_authorize_publication(
    client, supervisor, monkeypatch
):
    uid, auth = await pair(client)
    await registry.set_camera_config(uid, ["entry"])
    setup = camera_setup.setup_request
    changes = {}

    async def altered(body=None):
        result = await setup(body)
        return result | changes if body else result

    monkeypatch.setattr(camera_setup, "setup_request", altered)
    for mismatch in ({"camera": "hidden"}, {"before": SNAPSHOT}, {"replay": None}):
        changes = mismatch
        reply = await client.post(ROOT, headers=auth, json=PREVIEW)
        assert reply.status_code == 502 and "hidden" not in reply.text
        assert uid not in phone_setup._reviews
    changes = {"blocked": "hidden"}
    restore = dict(BASE, action="preview", restore=2, name="previous")
    reply = await client.post(ROOT, headers=auth, json=restore)
    assert reply.status_code == 200 and reply.json()["blocked"] and "hidden" not in reply.text
    assert reply.json()["review"] is None and uid not in phone_setup._reviews
