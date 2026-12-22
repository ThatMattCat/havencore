"""PostgreSQL publication of immutable camera settings. Never store the inventory."""

import re
from collections.abc import Mapping
from dataclasses import dataclass
from importlib.resources import files

from psycopg import Connection
from psycopg.types.json import Jsonb

from .settings import Inventory, Settings, resolve
from .settings_io import SettingsError, validate_document


class RevisionConflict(SettingsError):
    """The editor must reread status before retrying."""


@dataclass(frozen=True)
class State:
    active: int
    known_good: int | None


def _check_restore(current: Settings, target: Settings) -> None:
    """A rollback must not restart stopped inputs or weaken existing exclusions."""
    active = {c.id: c for c in current.cameras}
    for i, camera in enumerate(target.cameras):
        now = active.get(camera.id)
        if (
            not now
            or now.source != camera.source
            or (camera.enabled and not now.enabled)
            or (
                camera.audio.enabled
                and (
                    not now.audio.enabled
                    or not set(camera.audio.classes) <= set(now.audio.classes)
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
        ddl = files("haven_camera").joinpath("settings.sql").read_text(encoding="utf-8")
        with self.db.transaction():
            self.db.execute(ddl)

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
        for effective in resolve(candidate, inventory).values():
            if effective.camera.enabled:
                effective.binding.secret(environment)
        revision = state.active + 1
        self.db.execute(
            """INSERT INTO camera_settings_revisions (revision, name, document, restored_from)
               VALUES (%s, %s, %s, %s)""",
            (revision, name, Jsonb(document), restored_from),
        )
        self.db.execute(
            "UPDATE camera_settings_state SET active = %s WHERE singleton", (revision,)
        )
        return State(revision, state.known_good)
