"""PostgreSQL publication of immutable camera settings. Never store the inventory."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files
from typing import get_args

from psycopg import Connection
from psycopg.types.json import Jsonb

from .settings import Inventory, Media, MediaKind, Settings, resolve
from .settings_io import SettingsError, validate_document


class RevisionConflict(SettingsError):
    """The editor must reread status before retrying."""


@dataclass(frozen=True)
class State:
    active: int
    known_good: int | None


def _widens_recording(now: Media, target: Media) -> bool:
    for kind in get_args(MediaKind):
        if target.permits(kind):
            before, after = getattr(now, kind), getattr(target, kind)
            if (
                not now.permits(kind)
                or target.max_bytes > now.max_bytes
                or after.seconds > before.seconds
                or after.max_bytes > before.max_bytes
            ):
                return True
    return False


def _check_restore(current: Settings, target: Settings) -> None:
    """A rollback must not restart stopped inputs or weaken existing exclusions."""
    if "production" in (current.mode, target.mode):
        raise SettingsError("production requires explicit review and import")
    active = {c.id: c for c in current.cameras}
    if any(route not in current.routes for route in target.routes):
        raise SettingsError("routes restore requires explicit review and import")
    for i, camera in enumerate(target.cameras):
        now = active.get(camera.id)
        if (
            not now
            or now.source != camera.source
            or now.reverse_streams != camera.reverse_streams
            or (camera.enabled and not now.enabled)
            or any(item not in now.ha_inputs for item in camera.ha_inputs)
            or (camera.spatial and not now.spatial)
            or (camera.recognition.enabled and camera.recognition != now.recognition)
            or _widens_recording(now.media, camera.media)
            or (
                camera.audio.enabled
                and (
                    not now.audio.enabled
                    or now.audio.microphone != camera.audio.microphone
                    or now.audio.area != camera.audio.area
                    or now.audio.zone != camera.audio.zone
                    or not set(camera.audio.classes) <= set(now.audio.classes)
                    or (
                        "loud_change" in camera.audio.classes
                        and now.audio.loud_hours_utc
                        and not set(camera.audio.loud_hours_utc or range(24))
                        <= set(now.audio.loud_hours_utc)
                    )
                )
            )
            or any(mask not in camera.masks for mask in now.masks)
        ):
            raise SettingsError(
                f"cameras.{i} restore requires explicit review and import"
            )


class SettingsStore:
    def __init__(self, connection: Connection):
        self.db = connection

    def initialize(self) -> None:
        with self.db.transaction():
            for name in ("settings.sql", "evidence.sql", "visits.sql"):
                self.db.execute(
                    files("haven_camera").joinpath(name).read_text(encoding="utf-8")
                )

    def status(self, *, for_update: bool = False) -> State:
        query = "SELECT active, known_good FROM camera_settings_state WHERE singleton"
        row = self.db.execute(query + (" FOR UPDATE" if for_update else "")).fetchone()
        if row is None:
            raise SettingsError("missing settings state")
        return State(row[0] or 0, row[1])

    def _claim(self, expected: int) -> State:
        state = self.status(for_update=True)
        if type(expected) is not int or expected != state.active:
            raise RevisionConflict("stale revision, check status")
        return state

    def read(self, revision: int) -> Settings:
        row = self.db.execute(
            "SELECT document FROM camera_settings_revisions WHERE revision = %s",
            (revision,),
        ).fetchone()
        if not row:
            raise SettingsError("no such settings revision")
        return validate_document(Settings, row[0])

    def mark_good(self, expected: int) -> State:
        """Explicit operator checkpoint of the active revision after verification."""
        with self.db.transaction():
            state = self._claim(expected)
            if not state.active:
                raise SettingsError("no active revision")
            self.db.execute(
                "UPDATE camera_settings_state SET known_good = active WHERE singleton"
            )
            return State(state.active, state.active)

    def publish(
        self,
        expected: int,
        name: str,
        settings: Settings,
        inventory: Inventory,
        environment: Mapping[str, str],
    ) -> State:
        if not re.fullmatch(r"[a-z][a-z0-9_]{0,47}", name):
            raise SettingsError("invalid revision name")
        with self.db.transaction():
            state = self._claim(expected)
            return self._activate(state, name, settings, inventory, environment)

    def restore(
        self,
        expected: int,
        inventory: Inventory,
        environment: Mapping[str, str],
    ) -> State:
        with self.db.transaction():
            state = self._claim(expected)
            if not state.known_good or state.known_good == state.active:
                raise SettingsError("no earlier known-good revision")
            target = self.read(state.known_good)
            _check_restore(self.read(state.active), target)
            return self._activate(
                state, "restore", target, inventory, environment, state.known_good
            )

    def _activate(
        self,
        state: State,
        name: str,
        settings: Settings,
        inventory: Inventory,
        environment: Mapping[str, str],
        restored_from: int | None = None,
    ) -> State:
        # Persist only explicit fields. Defaults and presets belong to their
        # schema version, so an inherited setting stays inherited on restore.
        document = settings.model_dump(exclude_unset=True, by_alias=True)
        candidate = validate_document(Settings, document)
        if candidate != settings:
            raise SettingsError("draft contains unsaved changes to inherited settings")
        cameras = resolve(candidate, inventory)
        if candidate.owner == "legacy" and candidate.cameras[0].enabled:
            # A handoff is not an unpause or permission to remove exclusions.
            before = self.read(state.active) if state.active else None
            if (
                not before
                or before.mode != "production"
                or not before.cameras[0].enabled
                or before.cameras[0].id != candidate.cameras[0].id
                or before.cameras[0].source != candidate.cameras[0].source
                or before.cameras[0].masks
                or self.db.execute(
                    "SELECT media_inventory FROM camera_settings_state"
                ).fetchone()
                != (inventory.media_revision,)
            ):
                raise SettingsError(
                    "switchback requires the same enabled, unmasked camera and inventory"
                )
        for effective in cameras.values():
            if effective.camera.enabled:
                effective.binding.secret(environment)
        revision = state.active + 1
        self.db.execute(
            """INSERT INTO camera_settings_revisions (revision, name, document, restored_from)
               VALUES (%s, %s, %s, %s)""",
            (revision, name, Jsonb(document), restored_from),
        )
        self.db.execute(
            """UPDATE camera_settings_state SET active = %s, media_inventory = %s, setup_base = NULL
               WHERE singleton""",
            (revision, inventory.media_revision),
        )
        # Never revive a revoked derivative or lengthen an existing deadline,
        # even if two revisions are published between maintenance runs.
        self.db.execute(
            "UPDATE camera_recording_replays SET status='cancelled' WHERE status='pending'"
        )
        visible = {
            key: c.mask_revision
            for key, c in cameras.items()
            if c.camera.enabled and c.binding.video
        }
        self.db.execute(
            """DELETE FROM camera_member_paths p USING camera_visit_members m,camera_visits v
               WHERE p.member_id=m.id AND m.visit_id=v.id
                 AND p.mask_revision IS DISTINCT FROM (%s::jsonb ->> v.camera)""",
            (Jsonb(visible),),
        )
        self.db.execute(
            "UPDATE camera_evidence SET blocked = true WHERE camera <> ALL(%s)",
            (list(cameras),),
        )
        for effective in cameras.values():
            camera = effective.camera
            for kind in get_args(MediaKind):
                seconds = getattr(camera.media, kind).seconds
                self.db.execute(
                    """UPDATE camera_evidence
                       SET blocked = blocked OR mask_revision <> %s OR NOT %s,
                           expires_at = least(expires_at, start_at + %s * interval '1 second')
                       WHERE camera = %s AND kind = %s""",
                    (
                        effective.mask_revision,
                        camera.enabled and camera.media.permits(kind),
                        seconds,
                        camera.id,
                        kind,
                    ),
                )
        self.db.execute(
            """UPDATE camera_evidence t SET expires_at = p.expires_at
               FROM camera_evidence p
               WHERE t.parent_id = p.id AND t.expires_at > p.expires_at"""
        )
        return State(revision, state.known_good)
