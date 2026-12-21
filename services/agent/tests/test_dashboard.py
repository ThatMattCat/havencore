"""Dashboard persistence in a disposable PostgreSQL schema."""
import asyncio

import pytest

from selene_agent.utils.dashboard import DashboardConflict
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401

CELL = dict(x=0, y=0, width=1, height=1)
LIGHT = dict(entity_id="light.a", actions=["power"], label="Desk", grids={"2": CELL})
READ = dict(entity_id="sensor.a", precision=2, grids={"2": dict(CELL, x=1)})
FULL = dict(tiles=[LIGHT, READ], header="thin")
EMPTY = dict(tiles=[])


async def tablet():
    device = await registry.claim((await registry.invite()).token, "Tablet", display=True)
    uid = device.device.pairing_id
    assert await registry.assign_display(uid, "room", ["light.a"], ["light.a"],
                                         [("security", "automation.test", "Check door")])
    return uid, (await registry.authenticate(device.credential)).assignment


async def test_isolation_and_grants(pool):
    uid, assignment = await tablet()
    other, second = await tablet()
    phone = (await registry.claim((await registry.invite()).token, "Phone")).device.pairing_id
    assert await registry.set_manager(uid, phone)
    assert await registry.set_audio(uid, True, [], None)
    assert await registry.set_audio(phone, False, [uid], None)

    async def grants():
        return [await pool.fetch(query) for query in (
            "SELECT * FROM display_management",
            "SELECT * FROM display_alert_rules ORDER BY pairing_id",
            """SELECT pairing_id, assignment, area_id, display_reads, display_controls,
                      audio_receive, audio_targets, audio_revision FROM paired_devices ORDER BY pairing_id""",
        )]

    before = await grants()
    assert await registry.read_dashboard(uid, assignment) is None
    first = await registry.save_dashboard(uid, assignment, 0, EMPTY)
    assert first.revision == 1 and not first.dashboard.tiles
    await registry.ensure_schema()
    assert await registry.read_dashboard(uid, assignment) == first
    assert await registry.read_dashboard(other, second) is None
    for target in (other, phone):
        with pytest.raises(DashboardConflict):
            await registry.save_dashboard(target, assignment, 0, FULL)
    saved = await registry.save_dashboard(uid, assignment, 1, FULL)
    assert saved.revision == 2 and await registry.read_dashboard(uid, assignment) == saved
    assert await grants() == before
    assert await registry.assign_display(uid, "room", [], [])
    current = await pool.fetchval("SELECT assignment FROM paired_devices WHERE pairing_id=$1", uid)
    assert await registry.read_dashboard(uid, current) is None
    await registry.save_dashboard(other, second, 0, FULL)
    assert await registry.revoke(other)
    for key in ((uid, assignment), (other, second)):
        with pytest.raises(DashboardConflict):
            await registry.read_dashboard(*key)
        with pytest.raises(DashboardConflict):
            await registry.save_dashboard(*key, 0, EMPTY)


async def test_concurrent_saves(pool):
    key = await tablet()
    for revision in (0, 1):
        results = await asyncio.gather(*(registry.save_dashboard(*key, revision, data)
                                         for data in (FULL, EMPTY)), return_exceptions=True)
        assert sum(isinstance(result, DashboardConflict) for result in results) == 1
        winner = await registry.read_dashboard(*key)
        assert winner in results and winner.revision == revision + 1


async def test_invalid_replacement(pool):
    key = await tablet()
    saved = await registry.save_dashboard(*key, 0, FULL)
    for patch in (dict(entity_id="sensor.*"), dict(actions=["power"]), dict(precision=True),
                  dict(label=" "), dict(grids={"2": CELL}), dict(grids={"5": CELL}),
                  dict(grids={"2": dict(CELL, x=2)}), dict(grids={"2": dict(CELL, height=0)}),
                  dict(grids={"2": dict(CELL, y=-1)}), dict(entity_id="light.a"),
                  dict(entity_id="camera.test"), dict(grids={"1": CELL})):
        with pytest.raises(ValueError):
            await registry.save_dashboard(*key, 1, dict(tiles=[LIGHT, READ | patch]))
    for patch in (dict(version=2), dict(header="large"), dict(unknown=1)):
        with pytest.raises(ValueError):
            await registry.save_dashboard(*key, 1, FULL | patch)
    assert await registry.read_dashboard(*key) == saved
