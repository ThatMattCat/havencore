"""Real transactions in a new, disposable PostgreSQL schema per test."""

import json
import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from uuid import uuid4

import psycopg
import yaml
from psycopg import sql
from psycopg.conninfo import make_conninfo
from test_settings import DRAFT, HOST, SECRET, VALUE, cli

from haven_camera.settings import Inventory, Settings, resolve
from haven_camera.settings_io import SettingsError, load
from haven_camera.settings_store import RevisionConflict, SettingsStore, State

TEST_DSN = os.environ.get("HAVEN_CAMERA_TEST_DSN")


@unittest.skipUnless(TEST_DSN, "requires HAVEN_CAMERA_TEST_DSN (disposable PostgreSQL)")
class PostgresCase(unittest.TestCase):
    def setUp(self):
        schema = "test_camera_" + uuid4().hex
        self.dsn = make_conninfo(TEST_DSN, options=f"-c search_path={schema}")
        self.db = psycopg.connect(self.dsn, autocommit=True)
        self.addCleanup(self.db.close)
        identifier = sql.Identifier(schema)
        self.db.execute(sql.SQL("CREATE SCHEMA {}").format(identifier))
        self.addCleanup(
            self.db.execute, sql.SQL("DROP SCHEMA {} CASCADE").format(identifier)
        )
        self.store = SettingsStore(self.db)
        self.store.initialize()
        self.draft = load(Settings, DRAFT)
        self.inventory = load(Inventory, HOST)

    def publish(self, expected):
        return self.store.publish(expected, "trial", self.draft, self.inventory, {})


class SettingsStoreTests(PostgresCase):
    def test_checkpoint_restore_revalidates_today_and_never_rewinds(self):
        with self.assertRaises(SettingsError):
            self.store.mark_good(0)
        self.assertEqual(self.publish(0), State(1, None))
        self.store.initialize()
        self.assertEqual(self.store.mark_good(1), State(1, 1))
        self.draft.cameras[0].capture.detect_fps = 2
        self.assertEqual(self.publish(1), State(2, 1))
        with self.assertRaises(RevisionConflict):
            self.store.mark_good(1)
        with self.assertRaises(RevisionConflict):
            self.store.restore(1, self.inventory, {})
        self.inventory.sources[0].max_detect_fps = 3
        with self.assertRaisesRegex(SettingsError, "detect_fps"):
            self.store.restore(2, self.inventory, {})
        self.inventory.sources[0].max_detect_fps = 5
        self.inventory.sources[0].secret_ref = SECRET
        with self.assertRaisesRegex(SettingsError, "secret_ref"):
            self.store.restore(2, self.inventory, {})
        self.assertEqual(self.store.status(), State(2, 1))
        self.assertEqual(
            self.store.restore(2, self.inventory, {SECRET: VALUE}), State(3, 1)
        )
        self.assertEqual(self.store.read(3), self.store.read(1))
        self.assertEqual(self.store.read(2).cameras[0].capture.detect_fps, 2)
        effective = resolve(self.store.read(3), self.inventory)
        self.assertEqual(effective["demo_entry"].origins["ring_mib"], "profile")
        rows = self.db.execute(
            "SELECT revision, restored_from, document FROM camera_settings_revisions ORDER BY revision"
        ).fetchall()
        self.assertEqual(
            [(r, source) for r, source, _ in rows], [(1, None), (2, None), (3, 1)]
        )
        self.assertNotIn(SECRET, repr(rows))
        self.assertNotIn(VALUE, repr(rows))

    def test_restore_cannot_revive_stopped_input_audio_or_remove_new_masks(self):
        self.draft.cameras[0].audio.enabled = True
        self.publish(0)
        self.store.mark_good(1)
        for revision, edit in enumerate(("audio", "capture", "mask", "removed"), 1):
            self.draft = self.store.read(1)
            camera = self.draft.cameras[0]
            if edit == "audio":
                camera.audio.enabled = False
            elif edit == "capture":
                camera.enabled = False
            elif edit == "mask":
                camera.masks.append(self.inventory.sources[0].masks[0])
            else:
                self.draft.cameras.pop(0)
                self.draft.rules.clear()
            self.publish(revision)
            with self.assertRaisesRegex(SettingsError, "explicit review"):
                self.store.restore(revision + 1, self.inventory, {})
            self.assertEqual(self.store.status(), State(revision + 1, 1))

    def test_profile_restore_keeps_explicit_overrides(self):
        second = self.draft.cameras[1]
        second.profile = self.draft.profiles[0].id
        self.publish(0)
        self.store.mark_good(1)
        self.draft.profiles[0].capture = self.draft.cameras[0].capture.model_copy(
            update={"detect_fps": 8}
        )
        self.publish(1)
        trial = resolve(self.store.read(2), self.inventory)
        self.assertEqual(trial["demo_entry"].capture.detect_fps, 5)
        self.assertEqual(trial["demo_drive"].capture.detect_fps, 8)
        self.assertEqual(trial["demo_drive"].origins["detect_fps"], "profile")
        self.store.restore(2, self.inventory, {})
        restored = resolve(self.store.read(3), self.inventory)
        self.assertEqual(restored["demo_drive"].capture.detect_fps, 5)
        self.assertEqual(restored["demo_drive"].origins["detect_fps"], "default")

    def test_same_expected_revision_has_one_winner(self):
        start = Barrier(4)

        def writer(index):
            with psycopg.connect(self.dsn, autocommit=True) as db:
                start.wait(timeout=5)
                try:
                    return SettingsStore(db).publish(
                        0, f"writer_{index}", self.draft, self.inventory, {}
                    )
                except RevisionConflict:
                    return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            results = list(pool.map(writer, range(4)))
        self.assertCountEqual(results, [State(1, None), None, None, None])
        self.assertEqual(self.store.status(), State(1, None))

    def test_never_silently_lose_an_edit_to_an_implicit_default(self):
        self.draft.cameras[1].masks.append(self.inventory.sources[0].masks[0])
        with self.assertRaisesRegex(SettingsError, "inherited"):
            self.publish(0)
        self.assertEqual(self.store.status(), State(0, None))

    def test_immutable_and_interrupted_publish_rolls_back(self):
        self.publish(0)
        self.store.mark_good(1)
        for change in [
            "UPDATE camera_settings_revisions SET name = 'changed'",
            "DELETE FROM camera_settings_revisions",
            "TRUNCATE camera_settings_revisions CASCADE",
        ]:
            with self.assertRaisesRegex(psycopg.Error, "immutable"):
                self.db.execute(change)
        self.db.execute("ALTER TABLE camera_settings_state ADD CHECK (active <= 1)")
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.publish(1)
        self.assertEqual(self.store.status(), State(1, 1))
        with self.assertRaises(SettingsError):
            self.store.read(2)

    def test_cli_failed_readiness_lost_reply_export_and_restore(self):
        env = {"HAVEN_CAMERA_SETTINGS_DSN": self.dsn}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "inventory.yaml"
            self.inventory.sources[0].secret_ref = SECRET
            path.write_text(yaml.safe_dump(self.inventory.model_dump()))
            args = [
                "import",
                DRAFT,
                "--inventory",
                path,
                "--name",
                "private_trial",
                "--expected-revision",
            ]
            result = cli(*args, "0", env=env)
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertNotIn(SECRET, result.stderr)
            self.assertEqual(self.store.status(), State(0, None))
            env[SECRET] = VALUE
            result = cli(*args, "0", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(cli(*args, "0", env=env).returncode, 3)
            for command in [
                ["mark-good", "--expected-revision", "1"],
                [*args, "1"],
                ["restore", "--inventory", path, "--expected-revision", "2"],
            ]:
                result = cli(*command, env=env)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn(VALUE, result.stdout + result.stderr)
            self.assertEqual(json.loads(result.stdout), {"active": 3, "known_good": 1})
            result = cli("export", env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            for private in (
                SECRET,
                VALUE,
                "private_trial",
                "demo_entry",
                "two_arrivals",
                "path_dwell",
                "0.42",
            ):
                self.assertNotIn(private, result.stdout + result.stderr)
            self.assertIsNone(
                yaml.safe_load(result.stdout)["cameras"][0]["source"]["ref"]
            )
