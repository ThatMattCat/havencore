"""Default agenda items that wire camera/sensor events into watch_llm.

These items subscribe to the ``haven/<domain>/<kind>`` MQTT topic schema
(vehicle, motion, doorbell and presence sources). They are idempotent —
re-running ``ensure_seeds()`` only inserts rows that don't already exist
with the matching ``created_by`` marker. Existing rows are never updated
or deleted: once the operator has tuned an item via the dashboard, our
defaults shouldn't clobber that, and a row whose name is no longer listed
here stays as the operator left it.
"""
from __future__ import annotations

import json
import uuid
from typing import Any, Dict

from selene_agent.utils import logger as custom_logger
from selene_agent.utils.conversation_db import conversation_db

logger = custom_logger.get_logger("loki")


_CREATED_BY = "system_camera"


SEEDS = [
    {
        "name": "vehicle_event_triage",
        "kind": "watch_llm",
        "autonomy_level": "notify",
        # Off by default — only useful once an LPR / vehicle source publishes
        # on haven/vehicle/+ (singular 'vehicle' — the normalizer's ALLOWED_DOMAINS
        # and the haven/<domain>/<kind> contract are singular). Flip on when ready.
        "enabled": False,
        "trigger_spec": {
            "source": "mqtt",
            "match": {"topic": "haven/vehicle/+"},
        },
        "config": {
            "subject": (
                "Vehicle events. Generalize across deployments — reason about "
                "zone, plate (when present), and time, not specific cameras."
            ),
            "gather": {
                "memories_k": 3,
                "presence": True,
            },
            "notify": {"channel": "signal"},
            "severity_floor": "low",
            "cooldown_min": 15,
            "attach_snapshot": True,
            "event_rate_limit": "10/min",
        },
    },
]


async def ensure_seeds() -> None:
    pool = conversation_db.pool
    if not pool:
        logger.warning("[seeds.camera_events] db pool not initialized; skipping")
        return
    async with pool.acquire() as conn:
        for seed in SEEDS:
            existing = await conn.fetchval(
                "SELECT 1 FROM agenda_items "
                "WHERE name = $1 AND created_by = $2 LIMIT 1",
                seed["name"], _CREATED_BY,
            )
            if existing:
                continue
            await _insert_seed(conn, seed)
            logger.info(f"[seeds.camera_events] inserted {seed['name']}")


async def _insert_seed(conn, seed: Dict[str, Any]) -> None:
    new_id = str(uuid.uuid4())
    await conn.execute(
        """
        INSERT INTO agenda_items
            (id, kind, name, schedule_cron, trigger_spec, next_fire_at,
             config, autonomy_level, enabled, created_by)
        VALUES ($1, $2, $3, NULL, $4::jsonb, NULL, $5::jsonb, $6, $7, $8)
        """,
        uuid.UUID(new_id),
        seed["kind"],
        seed["name"],
        json.dumps(seed["trigger_spec"]),
        json.dumps(seed["config"]),
        seed["autonomy_level"],
        seed["enabled"],
        _CREATED_BY,
    )
