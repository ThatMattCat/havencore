"""Camera seeding against a disposable agenda table."""
import json
from uuid import uuid4

from selene_agent.autonomy import db
from selene_agent.autonomy.seeds import camera_events
from tests.test_device_registry import pool  # noqa: F401


async def test_seeding_adds_only_listed_routines_and_leaves_other_rows(pool):
    await db.ensure_schema()
    await pool.execute("DELETE FROM agenda_items")
    kept = dict(source="mqtt", match=dict(topic="haven/other/kept"))
    await pool.execute(
        """INSERT INTO agenda_items (id, kind, name, trigger_spec, config, autonomy_level, enabled, created_by)
           VALUES ($1, 'watch_llm', 'unlisted_triage', $2::jsonb, $3::jsonb, 'notify', false, 'system_camera')""",
        uuid4(), json.dumps(kept), json.dumps(dict(gather=dict(unknown_gather=6))))
    before = await pool.fetch("SELECT * FROM agenda_items")
    for _ in range(2):
        await camera_events.ensure_seeds()
    rows = await pool.fetch("SELECT * FROM agenda_items ORDER BY name")
    assert [row["name"] for row in rows] == ["unlisted_triage", "vehicle_event_triage"]
    assert rows[0] == before[0]
    assert [seed["name"] for seed in camera_events.SEEDS] == ["vehicle_event_triage"]
