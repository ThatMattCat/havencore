"""Paired HTTPS, isolated registry, synthetic private clips and a local model stub."""

# ruff: noqa: F811  # Shared fixtures.
import asyncio
import json
from datetime import datetime
from uuid import UUID

import pytest
from fastapi.responses import StreamingResponse
from selene_agent.api import camera_visits, visit_analysis
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.utils.device_registry import device_registry as registry

from tests.test_camera_parcels import Replay, at
from tests.test_camera_policies import SETTINGS
from tests.test_camera_scenes import numbered
from tests.test_camera_visits import DASH, PHONE, WEB, get, key, source  # noqa: F401
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import client as paired_client  # noqa: F401
from tests.test_rooms import pair
from tests.test_session_pool_timeout import _build_pool

PROFILE = {
    "camera": "entry",
    "config_revision": 7,
    "policy_revision": 2,
    "boundary": "gate",
    "inward": "negative_to_positive",
    "approach_zone": "door",
    "after_hours": {"start": "22:00", "end": "07:00"},
}


class Clock(datetime):
    @classmethod
    def now(cls, tz):
        return at(7200)


@pytest.fixture
async def client(pool, monkeypatch, tmp_path, paired_client):
    app = paired_client._transport.app.app
    visit_analysis.install(app)
    app.state.session_pool = _build_pool()
    monkeypatch.setattr(visit_analysis, "_PROFILES", tmp_path)
    monkeypatch.setattr(visit_analysis, "datetime", Clock)
    await pool.execute(
        "INSERT INTO camera_policies VALUES ('entry',2,$1)", json.dumps(SETTINGS)
    )
    return paired_client


@pytest.fixture
async def active(client, source, tmp_path, monkeypatch):
    s = source
    s.uid, s.auth = await pair(client)
    await registry.set_visits(s.uid, ["entry", "drive"], ["entry"], ["entry"])
    await registry.set_people(s.uid, "review")
    s.url = s.path + "/analysis"
    s.profile = tmp_path / "entry.json"
    s.enable = lambda **extra: s.profile.write_text(json.dumps(PROFILE | extra))
    s.runtime = client._transport.app.app.state.visit_analysis
    s.detail["config_revision"] = 7
    s.video = numbered(50)
    s.jobs = []

    async def model(moment, selection):
        assert moment.label == "person" and moment.event == "crossing"
        s.jobs.append((moment, selection.offsets))
        return scenes.Hint(
            at_ms=selection.offsets[0],
            evidence_id=moment.source.evidence_id,
            appearance="carrying",
        )

    monkeypatch.setattr(scenes, "_glimmer", model)
    return s


async def test_off_until_profile_and_explicit_read_with_grants(client, active):
    s = active
    await get(client, s.url, s.auth, 404)
    s.profile.write_text('{"glimmer":true,"glimmer":false}')
    await get(client, s.url, s.auth, 404)
    for bad in ({"camera": "drive"}, {"policy_revision": 1}, {"glimmer": 1}):
        s.enable(**bad)
        await get(client, s.url, s.auth, 404)
    s.enable()
    _, screen = await display(client)
    response = await client.get(
        s.url, headers=s.auth, params={"camera": "entry", "glimmer": True}
    )
    assert response.status_code == 422
    await get(client, s.url, screen, 403)
    await get(client, s.url, DASH | s.auth, 403)
    await get(client, "http://agent" + s.url, s.auth, 403)
    assert (
        await client.get(WEB + f"/{s.visit}/analysis", headers=DASH)
    ).status_code == 404
    assert not s.calls
    facts = (await get(client, s.url, s.auth)).json()
    assert [f["kind"] for f in facts["movement"]] == ["arrival"]
    assert "after hours" in facts["movement"][0]["text"]
    assert "description" not in facts and not facts["doorstep"]
    for private in (
        s.person,
        s.peer,
        s.sound,
        s.face,
        s.clip,
        "recognized",
        "revision",
    ):
        assert private not in json.dumps(facts)
    s.enable(glimmer=True)
    await get(client, s.path, s.auth)
    await registry.set_visits(s.uid, ["entry"], [], [])
    assert (await get(client, s.url, s.auth)).json() == facts
    await registry.set_visits(s.uid, [], [], [])
    await get(client, s.url, s.auth, 403)
    assert not s.jobs and not any("/evidence/" in p for p in s.calls)


async def test_one_short_fragment_only_and_revalidated_cache_hit(client, active):
    s = active
    s.enable(glimmer=True)
    person = s.detail["observations"][0]
    original = s.detail["clips"][0]
    # The first event falls between fragments. Only the next crossing is covered.
    person["timing"] = {"observed_ms": 3123}
    person["observed_at"] = at(3603).isoformat()
    person["spatial"][0]["at_ms"] = 2123
    person["spatial"].append(person["spatial"][0] | {"at_ms": 3123})
    fragments = ((3600, 1.7), (3603, 0.3), (3605, 0.3))
    for start, _ in fragments:
        s.detail["observations"].append(
            person | {"id": key(), "observed_at": at(start).isoformat(), "spatial": []}
        )
    s.detail["clips"] = [
        original
        | {
            "evidence_id": s.clip if start == 3603 else key(),
            "start_at": at(start).isoformat(),
            "end_at": at(start + length).isoformat(),
        }
        for start, length in fragments
    ]
    s.video = numbered(3)
    result = (await get(client, s.url, s.auth)).json()
    assert len(result["movement"]) == 2
    assert result["description"] == {
        "observation_id": person["id"],
        "evidence_id": s.clip,
        "at": "2030-01-01T01:00:03Z",
        "expires_at": "2099-01-01T00:00:00Z",
        "text": "A person may be carrying something in the selected view.",
    }
    assert (await get(client, s.url, s.auth)).json() == result
    assert len(s.jobs) == 1 and s.jobs[0][1] == (0,)
    assert sum("/evidence/" in p for p in s.calls) == 1
    s.detail["clips"][1]["expires_at"] = "2001-01-01T00:00:00Z"
    del result["description"]
    assert (await get(client, s.url, s.auth)).json() == result
    assert len(s.jobs) == 1


@pytest.mark.parametrize("field,value", [("state", "active"), ("config_revision", 8)])
async def test_only_closed_visits_at_the_pinned_revision(client, active, field, value):
    active.enable(glimmer=True)
    active.detail[field] = value
    await get(client, active.url, active.auth, 404)
    assert not active.jobs and not any("/evidence/" in p for p in active.calls)


@pytest.mark.parametrize(
    "problem", ["timeout", "busy", "full", "absent", "missing", "broken"]
)
async def test_factual_fallback(client, active, monkeypatch, problem):
    s = active
    s.enable()
    baseline = (await get(client, s.url, s.auth)).json()
    s.enable(glimmer=True)
    if problem == "timeout":

        async def slow(*args):
            await asyncio.sleep(10)

        s.runtime.queue.timeout = 0.5
        monkeypatch.setattr(scenes, "_glimmer", slow)
    if problem == "busy":
        async with s.runtime.state.session_pool.lock_for("websocket"):
            assert (await get(client, s.url, s.auth)).json() == baseline
    if problem == "full":
        s.runtime.queue._pending = s.runtime.queue.capacity
    if problem == "absent":
        s.detail["clips"].clear()
    if problem == "missing":
        original = camera_visits._request

        async def missing(path, *args, **kwargs):
            if "/evidence/" in path:
                camera_visits.deny()
            return await original(path, *args, **kwargs)

        monkeypatch.setattr(camera_visits, "_request", missing)
    if problem == "broken":
        s.video = b"truncated"
    if problem != "busy":
        assert (await get(client, s.url, s.auth)).json() == baseline
    if problem in ("busy", "full", "absent"):
        assert not any("/evidence/" in p for p in s.calls)
    assert not s.jobs


@pytest.mark.parametrize(
    "change", ["profile", "policy", "grant", "visit", "config", "erase"]
)
async def test_fences_before_dispatch(client, active, pool, change):
    s = active
    s.enable(glimmer=True)

    async def withdraw(path):
        if "/evidence/" not in path:
            return
        if change == "grant":
            await registry.set_visits(s.uid, ["entry"], [], [])
        if change == "policy":
            await pool.execute("UPDATE camera_policies SET revision=3")
        if change == "profile":
            s.enable(glimmer=False)
        if change == "visit":
            s.detail["revision"] += 1
        if change == "config":
            s.detail["config_revision"] += 1
        if change == "erase":
            s.detail["clips"].clear()

    s.hook = withdraw
    await get(client, s.url, s.auth, 403 if change == "grant" else 404)
    assert not s.jobs


async def test_withdraw_during_model(client, active, monkeypatch):
    s = active
    s.enable(glimmer=True)
    model = scenes._glimmer

    async def withdraw(*args):
        await registry.revoke(s.uid)
        return await model(*args)

    monkeypatch.setattr(scenes, "_glimmer", withdraw)
    await get(client, s.url, s.auth, 401)
    assert len(s.jobs) == 1


@pytest.mark.parametrize(
    "path",
    [
        "/api/chat",
        "/api/stt/transcribe",
        "/api/tts/speak/stream",
        "/v1/chat/completions",
    ],
)
async def test_interactive_stream_priority_and_cancellation(client, path):
    app = client._transport.app.app
    waiting = asyncio.Event()

    @app.post(path)
    async def speak():
        async def stream():
            yield b"synthetic"
            waiting.set()
            await asyncio.Event().wait()

        return StreamingResponse(stream())

    task = asyncio.create_task(client.post(path))
    await asyncio.wait_for(waiting.wait(), 2)
    assert app.state.visit_analysis.queue.busy()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert not app.state.visit_analysis.queue.busy()


@pytest.fixture
async def doorstep(client, tmp_path, monkeypatch):
    uid, auth = await pair(client)
    await registry.set_visits(uid, ["demo"], ["demo"], [])
    await registry._pool.execute("UPDATE camera_policies SET camera='demo'")
    replay = Replay()
    baseline = replay.add(1, 0, "clear", "clear")
    baseline["clips"][0]["expires_at"] = at(8000)
    replay.add(2, 60, "clear", "box")
    replay.add(3, 90, "box", "clear")
    path = tmp_path / "demo.json"
    path.write_text(
        json.dumps(
            PROFILE
            | {
                "camera": "demo",
                "doorstep": {
                    "clear_visit": str(UUID(int=1)),
                    "clear_clip": str(UUID(int=201)),
                    "region": [0.25, 0.25, 0.75, 0.75],
                },
            }
        )
    )
    replay.partial = False
    replay.reset = False
    replay.windows = 0

    async def request(path, params, **kwargs):
        if path != "/recap":
            return await replay.request(path, params, **kwargs)
        assert params["sound"] == params["clips"] == "false"
        replay.windows += 1
        since, until = (datetime.fromisoformat(params[k]) for k in ("since", "until"))
        items = [
            row
            | {
                "visit_id": visit_id,
                "run_id": UUID(int=50),
                "epoch": visit_id.int if replay.reset else 1,
                "config_revision": 7,
                "preview": False,
            }
            for visit_id, visit in replay.data.items()
            for row in visit["observations"]
            if since <= row["observed_at"] < until
        ]
        return json.dumps(
            dict(
                params,
                schema_version=1,
                sound=False,
                clips=False,
                partial=replay.partial,
                items=items,
            ),
            default=str,
        ).encode()

    async def analyze(n):
        response = await get(
            client, f"{PHONE}/{UUID(int=n)}/analysis", auth, camera="demo"
        )
        assert "description" not in response.text and "notice" not in response.text
        return response.json()

    monkeypatch.setattr(camera_visits, "_request", request)
    replay.analyze = analyze
    return replay


async def test_comparison_uses_intervening_visit_and_first_expiry(doorstep):
    delivery = await doorstep.analyze(2)
    assert [f["kind"] for f in delivery["movement"]] == ["approach"]
    assert [f["kind"] for f in delivery["doorstep"]] == ["delivery"]
    removal = await doorstep.analyze(3)
    assert removal["doorstep"] == [
        {
            "kind": "removal",
            "text": "The possible parcel is no longer visible after an approach.",
            "evidence_id": str(UUID(int=203)),
            "before": "2030-01-01T00:01:31Z",
            "after": "2030-01-01T00:01:35.500000Z",
            "expires_at": "2030-01-01T02:13:20Z",
        }
    ]
    assert doorstep.reads == [UUID(int=n) for n in (201, 202, 201, 202, 203)]
    assert doorstep.windows == 4


@pytest.mark.parametrize(
    "problem", ["short", "partial", "reset", "erased", "changed", "expired", "busy"]
)
async def test_comparison_cannot_replace_facts(client, doorstep, monkeypatch, problem):
    baseline = doorstep.data[UUID(int=1)]
    if problem == "short":
        baseline["clips"][0]["end_at"] = at(2.5)
    if problem == "partial":
        doorstep.partial = True
    if problem == "reset":
        doorstep.reset = True
    if problem == "erased":
        baseline["clips"].clear()
    if problem == "busy":
        client._transport.app.app.state.visit_analysis.interactive = 1
    if problem == "expired":
        baseline["clips"][0]["expires_at"] = at(7100)
    if problem == "changed":
        request = doorstep.request

        async def change(*args, **kwargs):
            data = await request(*args, **kwargs)
            if len(doorstep.reads) == 2:
                baseline["revision"] += 1
            return data

        monkeypatch.setattr(doorstep, "request", change)
    result = await doorstep.analyze(2)
    assert not result["doorstep"]
    assert [f["kind"] for f in result["movement"]] == ["approach"]
    if problem not in ("changed", "expired"):
        assert not doorstep.reads
