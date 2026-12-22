"""Internal pairing identities, independent of chat names and push registrations."""
import json
import re
import secrets
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from hashlib import sha256
from ipaddress import ip_address
from uuid import UUID, uuid4

from selene_agent.utils import permission_roles
from selene_agent.utils.camera_ids import CAMERA_ENTITY, VISIT_CAMERA
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.dashboard import Dashboard, DashboardConflict, SavedDashboard

SPEAKER_ENTITY = r"^media_player\.[a-z0-9_]+$"
CONTROL_ENTITY = r"^(light|switch|fan)\.[a-z0-9_]+$"

DISPLAY_ENTITY = r"^(light|climate|sensor|binary_sensor|media_player|weather|automation)\.[a-z0-9_]+$"
DISPLAY_CONTROL = r"^(light|climate)\.[a-z0-9_]+$"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS pairing_invitations (
    token_hash BYTEA PRIMARY KEY,
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS paired_devices (
    pairing_id UUID PRIMARY KEY,
    label TEXT NOT NULL,
    credential_hash BYTEA UNIQUE,
    paired_at TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    revoked_at TIMESTAMPTZ,
    CHECK ((revoked_at IS NULL) = (credential_hash IS NOT NULL))
);
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS setup_hash BYTEA;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS editor_hash BYTEA;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS editor_until TIMESTAMPTZ;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS editor_cameras TEXT[] NOT NULL DEFAULT '{}';
-- NULL disables room access. An empty list grants only the inventory.
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS home_entities TEXT[];
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS operations_read BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS cameras TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS visit_cameras TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS clip_cameras TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS sound_cameras TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS config_cameras TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS people_enroll BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS people_access TEXT NOT NULL DEFAULT 'off'
    CHECK (people_access IN ('off', 'read', 'review'));
CREATE TABLE IF NOT EXISTS camera_policies (
    camera TEXT PRIMARY KEY,
    revision BIGINT NOT NULL,
    settings JSONB NOT NULL
);
-- No old or unverified dry run can authorize an alert.
ALTER TABLE camera_policies ADD COLUMN IF NOT EXISTS fact_key TEXT;
CREATE TABLE IF NOT EXISTS camera_policy_targets (
    camera TEXT NOT NULL REFERENCES camera_policies,
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    kind TEXT NOT NULL CHECK (kind IN ('phone','editor','room')),
    assignment UUID,
    opted_in BOOLEAN NOT NULL DEFAULT false,
    CHECK ((kind='room') = (assignment IS NOT NULL)),
    CHECK (kind='phone' OR NOT opted_in),
    PRIMARY KEY (camera, pairing_id, kind)
);
ALTER TABLE camera_policy_targets ADD COLUMN IF NOT EXISTS preview_entity TEXT;
ALTER TABLE camera_policy_targets ADD COLUMN IF NOT EXISTS preview_revision BIGINT;
ALTER TABLE camera_policy_targets ADD COLUMN IF NOT EXISTS preview_since TIMESTAMPTZ;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS camera_alert_endpoint TEXT;
CREATE TABLE IF NOT EXISTS camera_alert_cursor (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    event_id UUID
);
INSERT INTO camera_alert_cursor DEFAULT VALUES ON CONFLICT DO NOTHING;
CREATE TABLE IF NOT EXISTS camera_alert_visits (
    visit_id UUID PRIMARY KEY,
    event_id UUID UNIQUE NOT NULL,
    revision BIGINT NOT NULL,
    seen UUID[] NOT NULL,
    crossings JSONB NOT NULL,
    checked_at TIMESTAMPTZ NOT NULL
);
-- Deliberately leave old visits and deliveries unbound. Current health
-- cannot tell us which writer or agent originally authorized them.
ALTER TABLE camera_alert_visits ADD COLUMN IF NOT EXISTS source JSONB;
-- One high-water mark per recipient and subject. Digest members share
-- a delivery ID only when the batch is published to the private inbox.
CREATE TABLE IF NOT EXISTS camera_alerts (
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    assignment UUID,
    camera TEXT NOT NULL REFERENCES camera_policies,
    policy_revision BIGINT NOT NULL,
    visit_id UUID NOT NULL,
    member_id UUID NOT NULL,
    sound_group UUID,
    rule_id TEXT NOT NULL,
    requires_people BOOLEAN NOT NULL,
    requires_sound BOOLEAN NOT NULL,
    label TEXT NOT NULL,
    outcome TEXT NOT NULL CHECK (outcome IN ('digest','notify','priority')),
    id UUID NOT NULL,
    delivery_id UUID NOT NULL,
    observed_at TIMESTAMPTZ NOT NULL,
    due_at TIMESTAMPTZ NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL,
    submitted_at TIMESTAMPTZ,
    posted_at TIMESTAMPTZ,
    PRIMARY KEY (pairing_id, visit_id, member_id)
);
ALTER TABLE camera_alerts ADD COLUMN IF NOT EXISTS control_revision UUID;
CREATE INDEX IF NOT EXISTS camera_alert_due ON camera_alerts(due_at) WHERE submitted_at IS NULL;
CREATE INDEX IF NOT EXISTS camera_alert_delivery ON camera_alerts(delivery_id);
CREATE INDEX IF NOT EXISTS camera_alert_expiry ON camera_alerts(expires_at);
CREATE INDEX IF NOT EXISTS camera_alert_sound ON camera_alerts(pairing_id, sound_group) WHERE sound_group IS NOT NULL;
-- Replacing a notification must not refund its hourly budget.
CREATE TABLE IF NOT EXISTS camera_alert_submissions (
    delivery_id UUID PRIMARY KEY,
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    submitted_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS camera_alert_budget ON camera_alert_submissions(pairing_id, submitted_at);
CREATE TABLE IF NOT EXISTS companion_detection_claims (
    detection_id UUID PRIMARY KEY,
    expires_at TIMESTAMPTZ NOT NULL
);
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS automation_scopes TEXT[] NOT NULL DEFAULT '{}';
CREATE TABLE IF NOT EXISTS automation_reviews (
    proof UUID PRIMARY KEY,
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    run_id UUID NOT NULL,
    revision TEXT NOT NULL,
    evidence JSONB,
    expires_at TIMESTAMPTZ NOT NULL
);
CREATE INDEX IF NOT EXISTS automation_reviews_expiry ON automation_reviews(expires_at);
CREATE TABLE IF NOT EXISTS automation_creations (
    item_id UUID PRIMARY KEY,
    pairing_id UUID NOT NULL REFERENCES paired_devices
);
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS memory_access TEXT NOT NULL DEFAULT 'off'
    CHECK (memory_access IN ('off', 'read', 'manage'));
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS speakers TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS reminders BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS reminder_endpoint TEXT;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS display BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS assignment UUID;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS area_id TEXT;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS display_reads TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS display_controls TEXT[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS audio_receive BOOLEAN NOT NULL DEFAULT false;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS audio_targets UUID[] NOT NULL DEFAULT '{}';
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS audio_revision UUID;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS dashboard JSONB;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS dashboard_streams JSONB;
ALTER TABLE paired_devices ADD COLUMN IF NOT EXISTS dashboard_revision BIGINT NOT NULL DEFAULT 0;
CREATE TABLE IF NOT EXISTS display_management (
    pairing_id UUID PRIMARY KEY REFERENCES paired_devices,
    owner_id UUID NOT NULL REFERENCES paired_devices,
    grant_id UUID NOT NULL UNIQUE,
    revision UUID NOT NULL,
    last_contact TIMESTAMPTZ,
    battery SMALLINT,
    charging BOOLEAN,
    reported JSONB,
    pending JSONB,
    expires TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS display_owner ON display_management(owner_id);
CREATE TABLE IF NOT EXISTS display_alert_rules (
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    assignment UUID NOT NULL,
    source TEXT NOT NULL,
    kind TEXT NOT NULL CHECK (kind IN ('reminder','doorbell','security')),
    message TEXT NOT NULL,
    camera TEXT,
    since TIMESTAMPTZ NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (pairing_id, source)
);
CREATE TABLE IF NOT EXISTS device_reminders (
    id UUID PRIMARY KEY,
    pairing_id UUID NOT NULL REFERENCES paired_devices,
    title TEXT NOT NULL,
    body TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL DEFAULT (now() + interval '24 hours')
);
-- id identifies one task occurrence for its entire lifetime. Old inbox IDs
-- are also valid delivery IDs until the first snooze fires.
ALTER TABLE device_reminders ADD COLUMN IF NOT EXISTS delivery_id UUID;
UPDATE device_reminders SET delivery_id=id WHERE delivery_id IS NULL;
ALTER TABLE device_reminders ALTER COLUMN delivery_id SET NOT NULL;
ALTER TABLE device_reminders ADD COLUMN IF NOT EXISTS created_at TIMESTAMPTZ NOT NULL DEFAULT now();
ALTER TABLE device_reminders ADD COLUMN IF NOT EXISTS posted_at TIMESTAMPTZ;
ALTER TABLE device_reminders ADD COLUMN IF NOT EXISTS snoozed_until TIMESTAMPTZ;
ALTER TABLE device_reminders ADD COLUMN IF NOT EXISTS completed_at TIMESTAMPTZ;
CREATE UNIQUE INDEX IF NOT EXISTS reminder_delivery ON device_reminders(delivery_id);
CREATE INDEX IF NOT EXISTS reminder_due ON device_reminders(snoozed_until)
    WHERE snoozed_until IS NOT NULL;
CREATE INDEX IF NOT EXISTS reminder_expiry ON device_reminders(expires_at);
"""


@dataclass(frozen=True)
class Invitation:
    token: str = field(repr=False)
    expires_at: datetime


@dataclass(frozen=True)
class Device:
    pairing_id: UUID
    label: str
    paired_at: datetime
    revoked_at: datetime | None
    reminders: bool
    home_entities: list[str] | None = None
    speakers: list[str] = field(default_factory=list)
    memory_access: str = "off"
    automation_scopes: list[str] = field(default_factory=list)
    cameras: list[str] = field(default_factory=list)
    people_access: str = "off"
    operations_read: bool = False
    display: bool = False
    assignment: UUID | None = None
    area_id: str | None = None
    display_reads: list[str] = field(default_factory=list)
    display_controls: list[str] = field(default_factory=list)

    audio_receive: bool = False
    audio_targets: list[UUID] = field(default_factory=list)
    audio_revision: UUID | None = None
    dashboard_revision: int = 0
    visit_cameras: list[str] = field(default_factory=list)
    clip_cameras: list[str] = field(default_factory=list)
    sound_cameras: list[str] = field(default_factory=list)
    config_cameras: list[str] = field(default_factory=list)
    people_enroll: bool = False

    @property
    def outputs(self) -> dict[str, str]:
        return dict(entry.split("=", 1) for entry in self.speakers)


@dataclass(frozen=True)
class Pairing:
    device: Device
    credential: str = field(repr=False)


def _digest(secret: str) -> bytes:
    return sha256(secret.encode()).digest()


_DEVICE_FIELDS = """pairing_id, label, paired_at, revoked_at, reminders, home_entities, speakers,
                    memory_access, automation_scopes, cameras, people_access, operations_read,
                    display, assignment, area_id, display_reads, display_controls,
                    audio_receive, audio_targets, audio_revision, dashboard_revision,
                    visit_cameras, clip_cameras, sound_cameras, config_cameras, people_enroll"""


class DeviceRegistry:
    def __init__(self, connection=None):
        self._connection = connection

    @asynccontextmanager
    async def transaction(self):
        """Share one transaction across a dashboard permission change."""
        if self._connection is not None:
            yield self._connection
        else:
            async with self._pool.acquire() as conn, conn.transaction():
                yield conn

    @property
    def _pool(self):
        pool = self._connection or conversation_db.pool
        if pool is None:
            raise RuntimeError("Device registry database unavailable")
        return pool

    async def ensure_schema(self) -> None:
        async with self.transaction() as conn:
            await conn.execute(_SCHEMA)
            await permission_roles.initialize(conn)
            await self.expire_camera_alerts(conn)

    @staticmethod
    async def expire_camera_alerts(conn):
        # Retain deduplication state beyond the maximum one-hour visit.
        await conn.execute("DELETE FROM camera_alert_submissions WHERE submitted_at <= now() - interval '1 hour'")
        await conn.execute("DELETE FROM camera_alerts WHERE expires_at <= now() - interval '2 hours'")
        await conn.execute("DELETE FROM camera_alert_visits WHERE checked_at <= now() - interval '2 hours'")

    async def invite(self, ttl: timedelta = timedelta(minutes=10)) -> Invitation:
        if ttl <= timedelta(0):
            raise ValueError("Invitation lifetime must be positive")
        token = secrets.token_urlsafe(32)
        async with self.transaction() as conn:
            await conn.execute("DELETE FROM pairing_invitations WHERE expires_at <= now()")
            expiry = await conn.fetchval(
                """INSERT INTO pairing_invitations (token_hash, expires_at)
                   VALUES ($1, clock_timestamp() + $2::interval)
                   RETURNING expires_at""",
                _digest(token), ttl,
            )
        return Invitation(token, expiry)

    async def claim(self, token: str, label: str, *, reminders: bool = False,
                    display: bool = False) -> Pairing | None:
        if reminders and display:
            raise ValueError("Displays cannot receive personal reminders")
        label = label.strip()
        if not 1 <= len(label) <= 120:
            raise ValueError("Device label must contain 1 to 120 characters")
        credential = secrets.token_urlsafe(32)
        # The delete and insert commit together. Only the winning delete
        # supplies a row, and a failed insert leaves the invitation usable.
        row = await self._pool.fetchrow(
            f"""WITH claimed AS (
                   DELETE FROM pairing_invitations
                   WHERE token_hash = $1 AND expires_at > clock_timestamp()
                   RETURNING 1
               )
               INSERT INTO paired_devices (pairing_id, label, credential_hash, reminders, display)
               SELECT $2, $3, $4, $5, $6 FROM claimed
               RETURNING {_DEVICE_FIELDS}""",
            _digest(token), uuid4(), label, _digest(credential), reminders, display,
        )
        return Pairing(Device(**row), credential) if row else None

    async def setup_code(self, pairing_id: UUID):
        code = secrets.token_hex(10)
        ok = await self._pool.fetchval(
            """UPDATE paired_devices SET setup_hash=$2, editor_hash=NULL, editor_cameras='{}',
                      editor_until=clock_timestamp()+interval '5 minutes'
               WHERE pairing_id=$1 AND display AND revoked_at IS NULL RETURNING true""",
            pairing_id, _digest(code))
        return code if ok else None

    async def open_editor(self, pairing_id: UUID, code: str | None = None):
        """Rotate the paired display's session after local owner unlock.

        A supplied code is an older client's one-use exchange. Never let
        that exchange fall through to the new flow on expiry or mismatch.
        """
        token = secrets.token_urlsafe(32)
        expiry = await self._pool.fetchval(
            """UPDATE paired_devices SET setup_hash=NULL, editor_hash=$3, editor_cameras='{}',
                      editor_until=clock_timestamp()+interval '15 minutes'
               WHERE pairing_id=$1 AND display AND revoked_at IS NULL
                 AND ($2::bytea IS NULL OR (setup_hash=$2 AND editor_until>clock_timestamp()))
               RETURNING editor_until""",
            pairing_id, _digest(code) if code is not None else None, _digest(token))
        return {"editor": token, "expires_at": expiry} if expiry else None

    async def close_editor(self, pairing_id: UUID, token: str):
        # A delayed lock must not cancel a subsequent unlock, even on the same tablet.
        await self._pool.execute(
            """UPDATE paired_devices SET editor_hash=NULL, editor_until=NULL, editor_cameras='{}'
               WHERE pairing_id=$1 AND display AND revoked_at IS NULL AND editor_hash=$2""",
            pairing_id, _digest(token))

    async def editor_active(self, pairing_id: UUID, token: str):
        return await self._pool.fetchval(
            """SELECT true FROM paired_devices WHERE pairing_id=$1 AND display
               AND revoked_at IS NULL AND editor_hash=$2 AND editor_until>clock_timestamp()""",
            pairing_id, _digest(token))

    async def select_camera(self, device: Device, editor: str, entity: str) -> bool:
        """Stage one explicit choice. It grants no playback until publication."""
        if not re.fullmatch(CAMERA_ENTITY, entity):
            raise ValueError("Choose one exact camera")
        return bool(await self._pool.fetchval(
            """UPDATE paired_devices
               SET editor_cameras=array_append(array_remove(editor_cameras, $3), $3)
               WHERE pairing_id=$1 AND display AND revoked_at IS NULL
                 AND editor_hash=$2 AND editor_until>clock_timestamp()
                 AND dashboard_revision=$4
                 AND ($3=ANY(editor_cameras) OR cardinality(editor_cameras)<64)
               RETURNING true""",
            device.pairing_id, _digest(editor), entity, device.dashboard_revision))

    async def authenticate(self, credential: str) -> Device | None:
        row = await self._pool.fetchrow(
            f"""SELECT {_DEVICE_FIELDS} FROM paired_devices
               WHERE credential_hash = $1 AND revoked_at IS NULL""",
            _digest(credential),
        )
        return Device(**row) if row else None

    async def list_devices(self) -> list[Device]:
        """Include revoked identities so owners can distinguish old pairings."""
        rows = await self._pool.fetch(
            f"""SELECT {_DEVICE_FIELDS} FROM paired_devices
               ORDER BY paired_at, pairing_id"""
        )
        return [Device(**row) for row in rows]

    async def can_control(self, pairing_id: UUID, entity_id: str) -> bool:
        return bool(await self._pool.fetchval(
            """SELECT $2 = ANY(home_entities) FROM paired_devices
               WHERE pairing_id = $1 AND revoked_at IS NULL""",
            pairing_id, entity_id,
        ))

    async def read_dashboard(self, pairing_id: UUID, assignment: UUID) -> SavedDashboard | None:
        row = await self._pool.fetchrow(
            """SELECT dashboard_revision, dashboard, dashboard_streams FROM paired_devices
               WHERE pairing_id=$1 AND assignment=$2 AND display AND revoked_at IS NULL""",
            pairing_id, assignment,
        )
        if row is None:
            raise DashboardConflict
        if row["dashboard"] is None:
            return None
        # An older writer may have replaced the selection without maintaining history.
        history = json.loads(row["dashboard_streams"] or "{}")
        current = (history.get("assignment") == str(assignment)
                   and history.get("revision") == row["dashboard_revision"])
        since = history["since"] if current else {}
        return SavedDashboard(pairing_id=pairing_id, assignment=assignment, stream_since=since,
                              revision=row["dashboard_revision"],
                              dashboard=Dashboard.model_validate_json(row["dashboard"]))

    async def save_dashboard(self, pairing_id: UUID, assignment: UUID, expected_revision: int,
                             document: dict) -> SavedDashboard:
        if type(expected_revision) is not int or not 0 <= expected_revision < 2**63 - 1:
            raise ValueError("Invalid dashboard revision")
        dashboard = Dashboard.model_validate(document)
        revision = await self._pool.fetchval(
            """UPDATE paired_devices SET dashboard=$4, dashboard_streams=NULL, dashboard_revision=dashboard_revision+1
               WHERE pairing_id=$1 AND assignment=$2 AND dashboard_revision=$3
                 AND display AND revoked_at IS NULL RETURNING dashboard_revision""",
            pairing_id, assignment, expected_revision, dashboard.model_dump_json(),
        )
        if revision is None:
            raise DashboardConflict
        return SavedDashboard(pairing_id=pairing_id, assignment=assignment,
                              revision=revision, dashboard=dashboard)

    async def publish_dashboard(self, device: Device, area: str, dashboard: Dashboard,
                                editor: str | None, new_cameras: list[str], stream_since: dict[str, int]):
        # The revision binds presentation-only edits to the document compared
        # by the handler. For grants, verify the editor in the same row update.
        # Retire legacy grants in the same update. A pre-dashboard reader
        # must not expose the previous selection after a rollback.
        assignment = device.assignment or uuid4()
        revision = await self._pool.fetchval(
            """UPDATE paired_devices SET assignment=$3, area_id=$4, dashboard=$5,
                      display_reads='{}', display_controls='{}', editor_cameras='{}',
                      dashboard_streams=$9, dashboard_revision=dashboard_revision+1
               WHERE pairing_id=$1 AND assignment IS NOT DISTINCT FROM $2
                 AND display AND revoked_at IS NULL AND dashboard_revision=$6
                 AND (role_id IS NULL OR $10::text[] <@ (
                      SELECT grants FROM permission_roles WHERE id=paired_devices.role_id))
                 AND $8::text[] <@ editor_cameras
                 AND ($7::bytea IS NULL OR
                      (editor_hash=$7 AND editor_until>clock_timestamp()))
               RETURNING dashboard_revision""",
            device.pairing_id, device.assignment, assignment, area, dashboard.model_dump_json(),
            device.dashboard_revision, _digest(editor) if editor is not None else None, new_cameras,
            json.dumps({"assignment": str(assignment), "revision": device.dashboard_revision + 1,
                        "since": stream_since}), sorted(permission_roles.tile_grants(dashboard.tiles)))
        if revision is None:
            raise DashboardConflict()
        return SavedDashboard(pairing_id=device.pairing_id, assignment=assignment,
                              revision=revision, dashboard=dashboard, stream_since=stream_since)

    async def assign_display(self, pairing_id: UUID, area: str, reads: list[str], controls: list[str],
                             alerts=(), views=()) -> bool:
        if not re.fullmatch(r"[a-z0-9_]{1,128}", area):
            raise ValueError("Specify the HA area ID")
        if len(reads) > 64 or any(not re.fullmatch(DISPLAY_ENTITY, key) for key in reads):
            raise ValueError("Specify at most 64 exact dashboard entities")
        if not set(controls) <= set(reads) or any(not re.fullmatch(DISPLAY_CONTROL, key) for key in controls):
            raise ValueError("Controls must be lights or thermostats on the read list")
        if len(alerts) > 8 or len({source for _, source, _ in alerts}) != len(alerts):
            raise ValueError("Choose at most eight distinct automation sources")
        cameras = dict(views)
        if len(cameras) != len(views) or any(not re.fullmatch(CAMERA_ENTITY, key) for key in cameras.values()):
            raise ValueError("Choose one exact camera per source")
        assignment = uuid4()
        rules = []
        for kind, source, message in alerts:
            if kind not in ("security", "doorbell", "reminder") or not re.fullmatch(r"automation\.[a-z0-9_]+", source):
                raise ValueError("Use security, doorbell or reminder with an exact automation ID")
            if not message.isprintable() or not 1 <= len(message.strip()) <= 100:
                raise ValueError("Specify a short public household message (1 to 100 characters)")
            camera = cameras.pop(source, None) if kind != "reminder" else None
            rules.append((pairing_id, assignment, source, kind, message.strip(), camera))
        if cameras:
            raise ValueError("Views require a matching doorbell or security alert")
        async with self.transaction() as conn:
            status = await conn.execute(
                """UPDATE paired_devices SET setup_hash=NULL, editor_hash=NULL, editor_cameras='{}',
                          dashboard=NULL, dashboard_streams=NULL, dashboard_revision=0,
                          role_id=NULL, assignment=$2, area_id=$3, display_reads=$4, display_controls=$5
                   WHERE pairing_id=$1 AND display AND revoked_at IS NULL""",
                pairing_id, assignment, area, list(dict.fromkeys(reads)), sorted(set(controls)),
            )
            if status != "UPDATE 1":
                return False
            await conn.execute("DELETE FROM display_management WHERE pairing_id=$1", pairing_id)
            await conn.execute("DELETE FROM display_alert_rules WHERE pairing_id=$1", pairing_id)
            await conn.execute("DELETE FROM camera_policy_targets WHERE pairing_id=$1", pairing_id)
            await conn.executemany(
                """INSERT INTO display_alert_rules (pairing_id, assignment, source, kind, message, camera)
                   VALUES ($1, $2, $3, $4, $5, $6)""", rules,
            )
        return True

    async def set_manager(self, pairing_id: UUID, owner_id: UUID | None) -> bool:
        # Serialize with room changes and revocation. Even regranting the same
        # phone needs new consent and cannot inherit telemetry or queued edits.
        async with self.transaction() as conn:
            if not await conn.fetchval(
                """SELECT TRUE FROM paired_devices WHERE pairing_id=$1 AND display
                   AND assignment IS NOT NULL AND revoked_at IS NULL
                   AND ($2::uuid IS NULL OR role_id IS NULL OR EXISTS (
                       SELECT FROM permission_roles WHERE id=paired_devices.role_id
                       AND 'remote_management'=ANY(grants))) FOR UPDATE""", pairing_id, owner_id,
            ):
                return False
            if owner_id and not await conn.fetchval(
                """SELECT TRUE FROM paired_devices WHERE pairing_id=$1 AND NOT display
                   AND revoked_at IS NULL AND (role_id IS NULL OR EXISTS (
                       SELECT FROM permission_roles WHERE id=paired_devices.role_id
                       AND 'display_manager'=ANY(grants))) FOR SHARE""", owner_id,
            ):
                return False
            await conn.execute("DELETE FROM display_management WHERE pairing_id=$1", pairing_id)
            if owner_id:
                await conn.execute(
                    """INSERT INTO display_management (pairing_id, owner_id, grant_id, revision)
                       VALUES ($1,$2,$3,$4)""", pairing_id, owner_id, uuid4(), uuid4(),
                )
            return True

    async def manager(self, pairing_id: UUID):
        return await self._pool.fetchrow(
            "SELECT grant_id, owner_id FROM display_management WHERE pairing_id=$1", pairing_id,
        )

    async def managed_displays(self, owner: UUID):
        return await self._pool.fetch(
            """SELECT d.pairing_id, d.label, d.area_id, d.assignment, m.grant_id, m.revision,
                      m.last_contact, m.battery, m.charging, m.reported,
                      m.last_contact > now() - interval '60 seconds' AS online,
                      CASE WHEN m.expires > now() THEN m.pending END AS pending
               FROM display_management m JOIN paired_devices d USING (pairing_id)
               WHERE m.owner_id=$1 ORDER BY d.area_id, d.label, d.pairing_id""", owner,
        )

    async def configure_display(self, owner, target, assignment, grant_id, revision, settings):
        return await self._pool.fetchval(
            """UPDATE display_management m SET pending=$6::jsonb,
                      expires=clock_timestamp() + interval '2 minutes', revision=$7
               FROM paired_devices d
               WHERE m.owner_id=$1 AND m.pairing_id=$2 AND d.pairing_id=m.pairing_id
                 AND d.assignment=$3 AND m.grant_id=$4 AND m.revision=$5
                 AND m.last_contact > now() - interval '60 seconds'
                 AND (m.pending IS NULL OR m.expires <= now())
               RETURNING TRUE""", owner, target, assignment, grant_id, revision, settings, uuid4(),
        )

    async def report_display(self, target, assignment, grant_id, battery, charging, settings):
        # A changed report is authoritative, whether the device applied our
        # request or the local owner chose something different. A lost response
        # can be picked up again only against the same baseline before expiry.
        return await self._pool.fetchrow(
            """UPDATE display_management m SET
                   battery=$4, charging=$5,
                   last_contact=CASE WHEN $6::jsonb IS NULL THEN NULL ELSE clock_timestamp() END,
                   revision=CASE WHEN m.reported IS DISTINCT FROM $6 THEN $7 ELSE m.revision END,
                   pending=CASE WHEN m.reported=$6 AND m.expires > now() THEN m.pending END,
                   reported=$6
               FROM paired_devices d
               WHERE m.pairing_id=$1 AND d.pairing_id=m.pairing_id
                 AND d.assignment=$2 AND m.grant_id=$3
               RETURNING m.pairing_id, d.assignment, m.grant_id, m.pending""",
            target, assignment, grant_id, battery, charging, settings, uuid4(),
        )

    async def alert_rules(self, device: Device):
        return await self._pool.fetch(
            """SELECT source, kind, message, camera, since FROM display_alert_rules
               WHERE pairing_id=$1 AND assignment=$2 ORDER BY source""", device.pairing_id, device.assignment,
        )

    async def dismiss_alert(self, device: Device, source: str, triggered: datetime):
        # The per-rule watermark survives restarts and cannot dismiss a newer occurrence.
        await self._pool.execute(
            """UPDATE display_alert_rules SET since=greatest(since, $4)
               WHERE pairing_id=$1 AND assignment=$2 AND source=$3""",
            device.pairing_id, device.assignment, source, triggered,
        )

    async def set_audio(self, pairing_id: UUID, receive: bool, targets: list[UUID], area: str | None) -> bool:
        if area is not None and not re.fullmatch(r"[a-z0-9_]{1,128}", area):
            raise ValueError("Specify the HA area ID")
        if len(set(targets)) != len(targets) or pairing_id in targets or len(targets) > 64:
            raise ValueError("Choose up to 64 distinct other pairing IDs")
        # A display inherits its room from the existing assignment. Only personal
        # devices can send. Replacing either grant invalidates pending playback.
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, audio_receive=$2, audio_targets=$3,
                      area_id=CASE WHEN display THEN area_id ELSE $4 END, audio_revision=$5
               WHERE pairing_id=$1 AND revoked_at IS NULL
                 AND (NOT display OR ($4::text IS NULL AND cardinality($3::uuid[])=0))
                 AND cardinality($3)=(SELECT count(*) FROM paired_devices
                     WHERE pairing_id=ANY($3) AND revoked_at IS NULL)""",
            pairing_id, receive, targets, area, uuid4(),
        )
        return status == "UPDATE 1"

    async def audio_devices(self, ids: list[UUID]) -> dict[UUID, Device]:
        rows = await self._pool.fetch(
            f"SELECT {_DEVICE_FIELDS} FROM paired_devices WHERE pairing_id=ANY($1::uuid[]) AND revoked_at IS NULL",
            ids,
        )
        return {row["pairing_id"]: Device(**row) for row in rows}

    async def set_home(self, pairing_id: UUID, entities: list[str] | None) -> bool:
        if entities is not None:
            if any(not re.fullmatch(CONTROL_ENTITY, value) for value in entities):
                raise ValueError("Specify individual light, switch or fan entity IDs")
            entities = sorted(set(entities))
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, home_entities = $2
               WHERE pairing_id = $1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, entities,
        )
        return status == "UPDATE 1"

    async def memory_access(self, pairing_id: UUID) -> str | None:
        return await self._pool.fetchval(
            "SELECT memory_access FROM paired_devices WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL",
            pairing_id,
        )

    async def set_cameras(self, pairing_id: UUID, cameras: list[str]) -> bool:
        if any(not re.fullmatch(CAMERA_ENTITY, entity) for entity in cameras):
            raise ValueError("Specify exact camera entity IDs")
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, cameras=$2
               WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, sorted(set(cameras)),
        )
        return status == "UPDATE 1"

    async def set_camera_config(self, pairing_id: UUID, cameras: list[str]) -> bool:
        if (len(cameras) > 64 or len(cameras) != len(set(cameras))
                or any(not re.fullmatch(VISIT_CAMERA, key) for key in cameras)):
            raise ValueError("Choose up to 64 distinct camera service IDs.")
        async with self.transaction() as conn:
            status = await conn.execute(
                """UPDATE paired_devices SET role_id=NULL, config_cameras=$2
                   WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
                pairing_id, sorted(cameras),
            )
            # A later grant must never revive an old invitation or acceptance.
            if status == "UPDATE 1":
                await conn.execute(
                    """DELETE FROM camera_policy_targets WHERE pairing_id=$1
                       AND kind='editor' AND NOT camera=ANY($2::text[])""", pairing_id, cameras)
        return status == "UPDATE 1"

    async def set_visits(self, pairing_id: UUID, cameras: list[str], clips: list[str], sounds: list[str]) -> bool:
        if (len(cameras) > 64 or any(not re.fullmatch(VISIT_CAMERA, key) for key in cameras)
                or any(len(values) != len(set(values)) for values in (cameras, clips, sounds))):
            raise ValueError("Choose up to 64 distinct camera service IDs.")
        if (set(clips) | set(sounds)) - set(cameras):
            raise ValueError("Clip and sound cameras also require visit history.")
        async with self.transaction() as conn:
            status = await conn.execute(
                """UPDATE paired_devices SET role_id=NULL, visit_cameras=$2, clip_cameras=$3, sound_cameras=$4
                   WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
                pairing_id, sorted(cameras), sorted(clips), sorted(sounds),
            )
            # A later grant must never revive an old invitation or acceptance.
            if status == "UPDATE 1":
                await conn.execute(
                    """DELETE FROM camera_policy_targets WHERE pairing_id=$1
                       AND kind='phone' AND NOT camera=ANY($2::text[])""", pairing_id, cameras)
        return status == "UPDATE 1"

    async def set_operations(self, pairing_id: UUID, enabled: bool) -> bool:
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, operations_read=$2
               WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, enabled,
        )
        return status == "UPDATE 1"

    async def set_people(self, pairing_id: UUID, access: str, *, enroll: bool = False) -> bool:
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, people_access=$2, people_enroll=$3
               WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, access, enroll and access == "review",
        )
        return status == "UPDATE 1"

    async def set_automations(self, pairing_id: UUID, access: str, *, decide: bool, admin: bool) -> bool:
        scopes = [] if access == "off" else ["automation_read"]
        if access == "manage":
            scopes.append("automation_manage")
        if decide:
            scopes.append("automation_decide")
        if admin:
            scopes.append("automation_admin")
        async with self.transaction() as conn:
            status = await conn.execute(
                """UPDATE paired_devices SET role_id=NULL, automation_scopes=$2
                   WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL""",
                pairing_id, scopes,
            )
            await conn.execute("DELETE FROM automation_reviews WHERE pairing_id=$1", pairing_id)
        return status == "UPDATE 1"

    async def set_memory(self, pairing_id: UUID, access: str) -> bool:
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, memory_access = $2
               WHERE pairing_id = $1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, access,
        )
        return status == "UPDATE 1"

    async def set_speakers(self, pairing_id: UUID, targets: list[str]) -> bool:
        outputs = {}
        for target in targets:
            entity, _, address = target.partition("=")
            if not re.fullmatch(SPEAKER_ENTITY, entity) or entity in outputs:
                raise ValueError("Specify each media_player ID once with its fixed IP address")
            ip = ip_address(address)
            if ip.is_multicast or ip.is_unspecified or ip.is_loopback or str(ip) in outputs.values():
                raise ValueError("Each speaker needs a distinct unicast address")
            outputs[entity] = str(ip)
        status = await self._pool.execute(
            """UPDATE paired_devices SET role_id=NULL, speakers = $2
               WHERE pairing_id = $1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, sorted(f"{key}={ip}" for key, ip in outputs.items()),
        )
        return status == "UPDATE 1"

    async def can_play(self, pairing_id: UUID, entity: str, address: str) -> bool:
        return bool(await self._pool.fetchval(
            """SELECT $2 = ANY(speakers) FROM paired_devices
               WHERE pairing_id = $1 AND NOT display AND revoked_at IS NULL""",
            pairing_id, f"{entity}={address}",
        ))

    async def revoke(self, pairing_id: UUID) -> bool:
        async with self.transaction() as conn:
            status = await conn.execute(
                """UPDATE paired_devices SET setup_hash=NULL, editor_hash=NULL, editor_cameras='{}',
                          dashboard=NULL, dashboard_streams=NULL, dashboard_revision=0,
                          role_id=NULL, revoked_at = clock_timestamp(), credential_hash = NULL,
                          reminder_endpoint = NULL, camera_alert_endpoint = NULL
                   WHERE pairing_id = $1 AND revoked_at IS NULL""", pairing_id,
            )
            await conn.execute("DELETE FROM camera_policy_targets WHERE pairing_id=$1", pairing_id)
            await conn.execute("DELETE FROM display_management WHERE pairing_id=$1 OR owner_id=$1", pairing_id)
            if status == "UPDATE 1":
                await conn.execute(
                    """UPDATE paired_devices SET audio_targets=array_remove(audio_targets,$1), audio_revision=$2
                       WHERE $1=ANY(audio_targets) AND revoked_at IS NULL""", pairing_id, uuid4())
            return status == "UPDATE 1"


device_registry = DeviceRegistry()
