"""Isolated fake HA state. No agent lifespan, camera credentials or real HA client."""

import asyncio
from dataclasses import replace
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from selene_agent.api import camera_calibration as api
from selene_agent.services.camera_calibration import (
    EXAMPLES,
    Conflict,
    FakeHA,
    Simulation,
)

PATH = "/api/camera-calibration"
DASH = {"X-HavenCore-Dashboard": "camera-calibration", "Origin": "https://dashboard"}


@pytest.mark.parametrize(
    "case,value,detected,false_triggers",
    [
        ("entry", 65, (4, 6), (0, 0)),
        ("garden", 65, (4, 4), (3, 0)),
        ("path", 500, (3, 5), (0, 0)),
        ("drive", 750, (4, 4), (3, 0)),
    ],
)
def test_replay_both_directions_and_exact_restore(case, value, detected, false_triggers):
    sim = Simulation(EXAMPLES[case])
    before = sim.read()
    change = before.change
    assert change.target == value
    assert (before.baseline.detected, change.projected.detected) == detected
    assert (before.baseline.false_triggers, change.projected.false_triggers) == false_triggers
    saved = sim.confirm(before, "normal")
    assert saved.baseline == change.projected
    assert saved.current == replace(before.current, value=value, revision=2)
    assert saved.change.operation == "restore"
    assert saved.change.target == before.current.value
    assert saved.change.projected == before.baseline
    restored = sim.confirm(saved, "normal")
    assert restored.current == replace(before.current, revision=3)
    assert restored.change == change


def test_no_tradeoff_and_no_clamping():
    # The only gain requires an additional false trigger.
    assert Simulation(replace(EXAMPLES["entry"], distractions=(62,))).read().change is None
    assert Simulation(EXAMPLES["gate"]).read().change is None
    number = EXAMPLES["path"].setting
    for state, target in (
        (replace(number, value=0), -250),
        (replace(number, value=3000), 3250),
        (replace(number, writable=False), 500),
        (replace(number, step=0), 750),
        (replace(number, step=-250), 500),
        (replace(number, value=730), 480),
        (replace(number, minimum=1000), 1000),
        (number, 501),
        (number, 250),
    ):
        ha = FakeHA(state)
        with pytest.raises(Conflict):
            ha.write(state, target, "normal")
        assert ha.read() == state


@pytest.mark.parametrize("restore", [False, True])
@pytest.mark.parametrize(
    "drift",
    [
        {"camera": "replaced"},
        {"entity": "number.renamed"},
        {"revision": 8},
        {"value": 55},
        {"writable": False},
        {"maximum": 80},
        {"minimum": 15},
        {"step": 10},
        {"automations": ("Other rule",)},
    ],
)
def test_even_same_value_conflicts_abort_before_write(drift, restore, monkeypatch):
    sim = Simulation(EXAMPLES["entry"])
    preview = sim.read()
    if restore:
        preview = sim.confirm(preview, "normal")
    sim.ha.state = replace(preview.current, **drift)
    monkeypatch.setattr(sim.ha, "write", lambda *_: pytest.fail("unexpected write"))
    with pytest.raises(Conflict):
        sim.confirm(preview, "normal")
    assert sim.read().change is None and sim.status == "conflict"


@pytest.fixture
async def client(monkeypatch):
    monkeypatch.setattr(api, "_runs", api.OrderedDict())
    app = FastAPI()
    app.include_router(api.router, prefix="/api")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://dashboard"
    ) as http:
        yield http


async def call(client, action, code=200, **fields):
    body = {"schema_version": 1, "action": action, **fields}
    response = await client.post(PATH, headers=DASH, json=body)
    assert response.status_code == code
    assert "no-store" in response.headers["cache-control"]
    data = response.json()
    if code == 200:
        assert data["simulation"] and data["schema_version"] == 1
        assert ("review" in data) == (action == "review")
        if "run" in fields:
            assert data["run"] == fields["run"]
    return data


async def start(client, example="entry"):
    return (await call(client, "start", example=example))["run"]


async def review(client, run, mode="normal", operation="apply", expected=1, code=200):
    return await call(
        client, "review", code, run=run, mode=mode, expected=expected, operation=operation
    )


async def approve(client, data, code=200):
    return await call(
        client, "confirm", code, run=data["run"], review=data["review"], approved=True
    )


async def test_dashboard_scope_body_limits_and_fixtures_only(client):
    for headers in (
        {},
        {"X-HavenCore-Dashboard": "camera-calibration"},
        DASH | {"Authorization": "Bearer synthetic"},
        DASH | {"Sec-Fetch-Site": "same-site"},
        DASH | {"Origin": "https://other"},
        DASH | {"X-HavenCore-Dashboard": "camera-setup"},
    ):
        assert (await client.post(PATH, headers=headers)).status_code == 403
    assert (await client.post("/api/companion/pairing/camera-calibration")).status_code == 404
    assert (await client.post(PATH, headers=DASH, content=b"x" * 2049)).status_code == 413
    duplicate = b'{"action":"read","action":"start","schema_version":1,"example":"entry"}'
    assert (await client.post(PATH, headers=DASH, content=duplicate)).status_code == 422
    for invented in ({"example": "other"}, {"entity": "number.other"}, {"schema_version": True}):
        await call(client, "start", 422, **({"example": "entry"} | invented))
    assert not api._runs
    run = await start(client, "gate")
    await review(client, run, code=409)
    await call(client, "confirm", 422, run=run, approved=True)
    await call(client, "confirm", 422, run=run, approved="true", review="x" * 32)
    await call(client, "confirm", 422, run=run, approved=True, review="x" * 32, target=15)


async def test_separate_review_expiry_cancel_and_concurrent_replay(client, monkeypatch):
    clock = SimpleNamespace(now=0)
    monkeypatch.setattr(api, "time", SimpleNamespace(monotonic=lambda: clock.now))
    a, b = await start(client), await start(client)
    await review(client, a, expected=2, code=409)
    await review(client, a, operation="restore", code=409)
    first = await review(client, a)
    assert first["preview"]["current"]["automations"] == ["Entry light", "Arrival alert"]
    assert first["preview"]["current"]["value"] == 60
    await approve(client, first | {"run": b}, 409)
    await call(client, "confirm", 409, run=a, approved=False, review=first["review"])
    await approve(client, first, 409)
    stale = await review(client, a)
    clock.now = 90
    await approve(client, stale, 409)
    cancelled = await review(client, a)
    await call(client, "read", run=a)
    await approve(client, cancelled, 409)
    current = await review(client, a)
    confirm = {
        "schema_version": 1,
        "action": "confirm",
        "run": a,
        "approved": True,
        "review": current["review"],
    }
    replies = await asyncio.gather(
        *(client.post(PATH, headers=DASH, json=confirm) for _ in range(5))
    )
    assert sorted(r.status_code for r in replies) == [200, 409, 409, 409, 409]
    # Ignore the first reply and reconcile without repeating the write.
    check = await call(client, "read", run=a)
    assert check["status"] == "applied" and check["preview"]["current"]["revision"] == 2
    assert (await call(client, "read", run=b))["status"] == "ready"
    await review(client, a, expected=2, code=409)
    undo = await review(client, a, operation="restore", expected=2)
    assert (await approve(client, undo))["status"] == "restored"
    await approve(client, undo, 409)
    clock.now = 900
    await call(client, "read", 410, run=a)


@pytest.mark.parametrize("mode", ["conflict", "timeout", "offline", "mismatch"])
@pytest.mark.parametrize("restore", [True, False])
async def test_reconcile_or_stop_without_retry(client, monkeypatch, mode, restore):
    run = await start(client, "path")
    if restore:
        await approve(client, await review(client, run))
    rev = 2 if restore else 1
    ha = api._runs[run].simulation.ha
    writes = []
    write = ha.write

    def record(*args):
        writes.append(args)
        return write(*args)

    monkeypatch.setattr(ha, "write", record)
    data = await review(client, run, mode, "restore" if restore else "apply", rev)
    result = await approve(client, data, 409 if mode == "conflict" else 200)
    if mode == "offline":
        assert result["status"] == "unavailable" and result["preview"] is None
    if mode == "timeout":
        assert result["timed_out"]
    await approve(client, data, 409)
    latest = await call(client, "read", run=run)
    if mode in ("conflict", "mismatch"):
        assert latest["status"] == mode and latest["preview"]["change"] is None
    else:
        assert latest["status"] == ("restored" if restore else "applied")
        assert latest["preview"]["current"]["value"] == (750 if restore else 500)
        assert latest["preview"]["current"]["revision"] == rev + 1
    assert len(writes) == 1
