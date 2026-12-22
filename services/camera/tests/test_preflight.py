"""Synthetic camera inventory, ownership conflicts and restore coverage."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import get_args
from unittest.mock import patch

import yaml

import preflight
from haven_camera.settings import Inventory, Settings
from haven_camera.settings_io import MAX_BYTES, SettingsError, load

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures"
SHEET = FIXTURES / "preflight.yaml"
SETTINGS = FIXTURES / "shadow-ha.yaml"
HOST = FIXTURES / "shadow-inventory.yaml"
WORKER = ("--settings", SETTINGS, "--inventory", HOST)


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "preflight.py", *args],
        check=False,
        env={"HAVEN_CAMERA_SETTINGS_DSN": "private_canary"},
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=10,
    )


class PreflightTests(unittest.TestCase):
    def setUp(self):
        self.sheet = load(preflight.Worksheet, SHEET)
        self.source = self.sheet.sources[0]
        self.settings = load(Settings, SETTINGS)
        self.inventory = load(Inventory, HOST)
        # Repair the deliberately blocked example for each independent check.
        self.source.mqtt["status"] = []
        self.source.owners["manual"] = ["burst_service"]
        self.sheet.policy_pins = {}
        self.sheet.backups["vectors"] = self.sheet.backup_set
        self.sheet.recovery.update(evidence_erasures=True, isolated_restore=True)

    def report(self):
        return preflight.report(self.sheet, self.settings, self.inventory)

    def problems(self):
        result = self.report()
        self.assertTrue(result["blocked"])
        return result["sources"][0]["issues"]

    def test_pilot_counts_the_reader_even_if_legacy_is_still_listed(self):
        self.sheet.worker = "production"
        self.settings = load(Settings, FIXTURES / "shadow-rtsp.yaml")
        self.inventory = load(Inventory, FIXTURES / "rtsp-inventory.yaml")
        self.settings.mode, self.settings.owner = "production", "pilot"
        self.source.camera = self.settings.cameras[0].id
        self.source.worker_ref = self.inventory.sources[0].ref
        self.source.ha_inputs.clear()
        self.source.expected_worker_masks = 2
        self.assertIn("source.production_mismatch", self.problems())
        self.settings.cameras[0].enabled = True
        self.assertIn("duplicate_owner.capture", self.problems())
        self.source.owners["manual"].clear()
        self.source.mqtt["trigger"].clear()
        self.source.ha_events.clear()
        self.assertFalse(self.report()["blocked"])

    def test_golden_report_and_alias_redaction(self):
        result = cli(SHEET, *WORKER)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stderr, "")
        self.assertEqual(
            result.stdout, (FIXTURES / "preflight-report.json").read_text()
        )
        row = json.loads(result.stdout)["sources"][0]
        self.assertIsNone(row["mqtt"]["status"])
        self.assertEqual(row["mqtt"]["no_face"], 0)
        self.assertEqual(
            set(row["issues"]),
            {
                "duplicate_owner.alerts",
                "duplicate_owner.capture",
                "policy.pinned",
                "missing.mqtt.status",
            },
        )
        for value in (
            "demo_entry",
            "entry_burst",
            "example_unit",
            "demo_phone",
            "demo_display",
            "competing_service",
            "audit_reader",
            "routine_engine",
            "sample_cut",
            "older_cut",
            "0.15",
            "polygon",
            "42",
            str(ROOT),
        ):
            self.assertNotIn(value, result.stdout)

    def test_complete_offline_no_collectors_or_publication(self):
        with (
            patch("socket.socket", side_effect=AssertionError),
            patch("psycopg.connect", side_effect=AssertionError),
            patch("haven_camera.settings.Binding.secret", side_effect=AssertionError),
        ):
            result = self.report()
        self.assertFalse(result["blocked"])
        row = result["sources"][0]
        # Same face instance handles manual and MQTT, two routines share one engine.
        self.assertEqual(
            row["physical_owners"],
            {"capture": 1, "review": 1, "learning": 0, "alerts": 1},
        )
        self.assertEqual(row["routines"]["disabled"], 1)
        self.assertEqual(row["worker"]["host_masks"], 1)
        self.assertEqual(row["worker"]["ha_inputs"]["doorbell"], 1)
        self.assertEqual(row["displays"]["hls_opt_in"], 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private_canary"
            path.write_text(yaml.safe_dump(self.sheet.model_dump()))
            checked = cli(path, *WORKER)
            self.assertEqual(checked.returncode, 0)
            self.assertEqual(checked.stderr, "")
            self.assertEqual(json.loads(checked.stdout), result)

    def test_owners_across_aliases_and_independent_cameras(self):
        second = self.source.model_copy(deep=True)
        second.camera = "another"
        second.worker_ref = None
        second.expected_worker_masks = 0
        second.ha_inputs = []
        second.owners["review"] = ["second_reviewer"]
        second.owners["other_alerts"] = ["second_sender"]
        second.owners["learning"] = ["second_learner"]
        self.source.owners["learning"] = ["learner"]
        second.mqtt["trigger"] = second.owners["manual"] = ["second_face"]
        self.sheet.sources.append(second)
        for row in self.report()["sources"]:
            self.assertEqual(
                set(row["issues"]),
                {
                    "duplicate_owner.capture",
                    "duplicate_owner.review",
                    "duplicate_owner.learning",
                    "duplicate_owner.alerts",
                },
            )
        second.physical = "another_unit"
        second.owners["other_alerts"] = []
        self.assertFalse(self.report()["blocked"])
        second.camera = self.source.camera
        self.assertIn("duplicate.camera", self.report()["issues"])

    def test_missing_inputs_and_active_consumers(self):
        self.source.mqtt["trigger"] = []
        self.source.mqtt["unknown"] = []
        self.source.mqtt["snapshots"] = []
        self.source.owners.pop("manual")
        self.source.phones.pop("camera_read")
        self.source.displays.pop("stream")
        self.assertEqual(
            set(self.problems()),
            {
                "missing.trigger_consumer",
                "missing.capture",
                "missing.owners.manual",
                "missing.consumer.unknown",
                "missing.consumer.snapshots",
                "missing.phones.camera_read",
                "missing.displays.stream",
                "grant_gap.hls_opt_in.stream",
            },
        )
        self.source.capture_expected = False
        self.source.owners["manual"] = ["active"]
        self.assertIn("unexpected.capture", self.problems())

    def test_active_settings_and_unused_bindings(self):
        self.settings.cameras[0].enabled = False
        self.assertFalse(self.report()["sources"][0]["worker"]["enabled"])
        self.assertFalse(self.report()["blocked"])
        self.source.worker_ref = "replaced"
        self.source.ha_inputs[0].id = "changed"
        self.source.paths_mask_checked = False
        self.source.expected_worker_masks = 0
        self.assertEqual(
            set(self.problems()),
            {
                "source.binding_mismatch",
                "source.ha_mismatch",
                "source.mask_mismatch",
                "missing.mask_review",
            },
        )
        self.inventory.sources.append(
            load(Inventory, FIXTURES / "inventory.yaml").sources[1]
        )
        self.assertIn("missing.source_review", self.report()["issues"])
        self.assertEqual(self.report()["unreviewed_bindings"], [2])
        self.inventory.sources[0].ref = "unbound"
        with self.assertRaises(SettingsError):
            self.report()

    def test_replay_rules_masks_and_secret_references_stay_local(self):
        self.sheet.worker = "replay"
        self.settings = load(Settings, FIXTURES / "settings.yaml")
        self.inventory = load(Inventory, FIXTURES / "inventory.yaml")
        self.inventory.sources[0].secret_ref = "HAVEN_CAMERA_SOURCE_CANARY"
        self.source.ha_inputs = []
        self.source.worker_ref = "two_arrivals"
        self.source.expected_worker_masks = 2
        second = self.source.model_copy(deep=True)
        second.camera = second.physical = "demo_drive"
        second.worker_ref = "vehicle"
        second.expected_worker_masks = 0
        self.sheet.sources.append(second)
        with patch("haven_camera.settings.Binding.secret", side_effect=AssertionError):
            result = self.report()
        self.assertFalse(result["blocked"])
        first, second = result["sources"]
        self.assertEqual((first["worker_rules"], second["worker_rules"]), (1, 0))
        self.assertEqual(first["worker"]["camera_masks"], 1)
        for value in ("CANARY", "two_arrivals", "path_dwell", "demo_drive"):
            self.assertNotIn(value, json.dumps(result))

    def test_grants_are_scoped_and_separate(self):
        self.source.snapshots = []
        self.source.phones["clip_read"] = ["other_phone"]
        self.source.phones["editor"] = ["demo_phone"]
        self.source.phones["people_enroll"] = ["other_phone"]
        self.source.phones["visit_read"] = ["demo_display"]
        self.source.displays["room_target"] = []
        self.assertEqual(
            set(self.problems()),
            {
                "missing.snapshot.phone",
                "missing.snapshot.guided",
                "missing.snapshot.room",
                "grant_gap.clip_read.visit_read",
                "grant_gap.target.visit_read",
                "grant_gap.editor.camera_configure",
                "grant_gap.people_enroll.camera_read",
                "grant_gap.people_enroll.people_review",
                "grant_gap.public_preview.room_target",
            },
        )
        self.assertIn("grant_gap.shared_identity", self.report()["issues"])

    def test_pins_missing_orphan_stale_and_absent_policy(self):
        self.sheet.policy_pins = None
        self.assertIn("missing.policy_pins", self.report()["issues"])
        self.assertIsNone(self.report()["sources"][0]["pinned"])
        self.sheet.policy_pins = {"unexpected_cam": 1, self.source.camera: 41}
        self.assertIn("policy.orphan_pin", self.report()["issues"])
        self.assertEqual(set(self.problems()), {"policy.pinned", "policy.stale_pin"})
        self.source.policy = None
        self.assertIn("missing.policy", self.problems())

    def test_each_backup_and_later_restriction_is_required(self):
        for key in get_args(preflight.Backup):
            with self.subTest(backup=key):
                self.sheet.backups.pop(key)
                self.assertEqual(
                    self.report()["issues"], [f"restore_gap.backups.{key}"]
                )
                self.sheet.backups[key] = self.sheet.backup_set
        for key in get_args(preflight.Recovery):
            with self.subTest(recovery=key):
                self.sheet.recovery[key] = False
                self.assertEqual(
                    self.report()["issues"], [f"restore_gap.recovery.{key}"]
                )
                self.sheet.recovery[key] = True

    def test_legacy_only_still_accounts_for_old_worker_state(self):
        self.sheet.worker = "absent"
        self.source.ha_inputs = []
        self.source.worker_ref = None
        self.source.expected_worker_masks = 0
        self.sheet.recovery.pop("evidence_erasures")
        self.assertIn(
            "restore_gap.recovery.evidence_erasures",
            preflight.report(self.sheet)["issues"],
        )
        self.sheet.backups.pop("camera_sql")
        self.sheet.backups.pop("media")
        self.assertFalse(preflight.report(self.sheet)["blocked"])
        with self.assertRaises(SettingsError):
            self.report()

    def test_untrusted_paths_keys_and_values_never_reach_diagnostics(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "private_canary"
            for args in (
                (path,),
                (SHEET,),
                (SHEET, "--inventory", HOST),
                ("--private_canary",),
            ):
                self.assert_invalid(*args)
            for data in (
                b"\xffprivate_canary",
                b"x" * (MAX_BYTES + 1),
                b"worker: shadow\nworker: private_canary",
                b"!!private_canary {}",
                SHEET.read_bytes()
                + b"private_canary: rtsp://user:private_canary@invalid",
                SHEET.read_bytes().replace(b"demo_entry: 42", b"private_canary: bad"),
            ):
                path.write_bytes(data)
                self.assert_invalid(path, *WORKER)

    def assert_invalid(self, *args):
        result = cli(*args)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertNotIn("private_canary", result.stderr)
        self.assertNotIn(str(ROOT), result.stderr)
        self.assertNotIn("Traceback", result.stderr)
