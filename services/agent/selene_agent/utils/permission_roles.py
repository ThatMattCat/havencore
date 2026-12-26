"""Reusable companion policies. Exact destinations always belong to a pairing."""
from uuid import uuid4

_STARTER_PHONE = (
    "reminders", "home_read", "home_control", "speakers", "camera_read",
    "memory_read", "memory_manage", "people_read", "people_review",
    "automation_read", "automation_manage", "automation_decide", "automation_admin",
    "operations_read", "audio_receive", "audio_send", "display_manager",
)
# Opt-in grants. No starter role includes them.
PHONE = _STARTER_PHONE + ("people_enroll", "event_read", "event_notify")
KIOSK = (
    "tiles", "light.power", "light.brightness", "fan.power", "fan.speed", "switch.power",
    "climate.target", "camera.stream", "alerts", "alert_camera", "audio_receive", "remote_management",
    "audio_assistant",
)
# Per-device switches. A kiosk without a saved role holds every other grant.
KIOSK_OPTIONAL = ("audio_receive", "audio_assistant")
REQUIRES = {
    "people_enroll": "people_review",
    # Being told about camera events is its own opt-in on top of viewing them.
    "event_notify": "event_read",
    "home_control": "home_read", "memory_manage": "memory_read", "people_review": "people_read",
    "automation_manage": "automation_read", "automation_decide": "automation_read",
    "automation_admin": "automation_read", "alert_camera": "alerts",
    "audio_assistant": "audio_receive",
    **{key: "tiles" for key in KIOSK if "." in key},
}
STARTERS = {
    "Owner": _STARTER_PHONE,
    "Administrator": tuple(key for key in _STARTER_PHONE if key not in ("memory_manage", "people_review")),
    "Adult": ("reminders", "home_read", "home_control", "speakers", "audio_receive", "audio_send"),
    "Child": ("reminders", "audio_receive"),
    "Guest": ("speakers",),
    "Read Only": ("home_read",),
    "Kiosk": tuple(key for key in KIOSK if key != "audio_assistant"),
    "Custom": (),
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS permission_roles (
    id UUID PRIMARY KEY,
    name TEXT NOT NULL,
    display BOOLEAN NOT NULL,
    grants TEXT[] NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp()
);
CREATE UNIQUE INDEX IF NOT EXISTS permission_role_names ON permission_roles (lower(name));
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS role_id UUID
    REFERENCES permission_roles(id) ON DELETE SET NULL;
CREATE TABLE IF NOT EXISTS permission_seeds (version INTEGER PRIMARY KEY);
"""


async def initialize(conn):
    await conn.execute(SCHEMA)
    # The marker and starter rows commit together, including on simultaneous startup.
    if await conn.fetchval("INSERT INTO permission_seeds VALUES (1) ON CONFLICT DO NOTHING RETURNING true"):
        await conn.executemany(
            "INSERT INTO permission_roles(id,name,display,grants) VALUES ($1,$2,$3,$4)",
            [(uuid4(), name, name == "Kiosk", grants) for name, grants in STARTERS.items()],
        )


def tile_grants(tiles):
    return ({"tiles"} if tiles else set()) | {
        tile.entity_id.split(".")[0] + "." + action for tile in tiles for action in tile.actions
    }
