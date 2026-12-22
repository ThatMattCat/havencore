"""Offline v1 settings, host policy and safe portable templates."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from haven_camera.settings import Inventory, Settings, redacted_template, resolve
from haven_camera.settings_io import MAX_BYTES, SettingsError, load, validate_document

ROOT = Path(__file__).resolve().parents[1]
DRAFT = ROOT / "fixtures/settings.yaml"
HOST = ROOT / "fixtures/inventory.yaml"
SECRET = "HAVEN_CAMERA_SOURCE_SYNTHETIC"
VALUE = "rtsp://test:never_print@fixture.invalid"


def cli(*args, env=None):
    return subprocess.run(
        [sys.executable, "-B", "-m", "haven_camera.settings_cli", *args],
        check=False,
        cwd=ROOT,
        env=env or {},
        capture_output=True,
        timeout=10,
        text=True,
    )


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.draft = yaml.safe_load(DRAFT.read_text())
        self.inventory = yaml.safe_load(HOST.read_text())
        self.first = self.draft["cameras"][0]
        self.source = self.inventory["sources"][0]

    def resolve(self):
        return resolve(
            validate_document(Settings, self.draft),
            validate_document(Inventory, self.inventory),
        )

    def test_profiles_precedence_masks_and_safe_defaults(self):
        with patch("socket.socket", side_effect=AssertionError):
            effective = self.resolve()
        entry = effective["demo_entry"]
        self.assertEqual(entry.capture.ring_mib, 64)
        self.assertEqual(
            entry.origins,
            {
                "detect_fps": "camera",
                "pre_roll_s": "camera",
                "post_roll_s": "default",
                "ring_mib": "profile",
            },
        )
        self.assertEqual(len(entry.masks), 2)
        self.assertEqual(effective["demo_drive"].capture.post_roll_s, 12)
        camera = entry.camera
        zone = camera.zones[0]
        self.assertEqual(entry.score_threshold(zone, "away"), (0.7, "mode"))
        self.assertEqual(entry.score_threshold(zone, "home"), (0.6, "zone"))
        self.assertEqual(entry.score_threshold(None, "home"), (0.55, "profile"))
        self.assertFalse(camera.audio.enabled)
        self.assertFalse(camera.media.save_stills)
        self.assertFalse(camera.media.save_clips)
        self.assertFalse(camera.media.save_audio)
        self.assertFalse(camera.recognition.automatic_enrollment)
        self.first["capture"]["ring_mib"] = 24
        self.assertEqual(self.resolve()["demo_entry"].capture.ring_mib, 24)

    def test_fail_closed_on_unavailable_features_unbound_targets_and_cost(self):
        zone = self.first["zones"][0]
        rule = self.draft["rules"][0]
        for obj, key, value in [
            (self.draft, "schema_version", 2),
            (self.draft, "schema_version", True),
            (self.draft, "mode", "live"),
            (self.draft, "delivery", "send"),
            (self.draft, "grants", []),
            (self.draft, "profiles", self.draft["profiles"] * 2),
            (self.draft["profiles"][0], "id", "entry"),
            (self.draft, "cameras", [self.first] * 2),
            (self.first, "profile", "script"),
            (self.first, "enabled", 1),
            (self.first, "masks", [zone]),
            (self.first, "zones", [zone, zone]),
            (self.first, "detector", {"preferred": "unreviewed"}),
            (self.first, "detector", {"preferred": "coral_usb", "device": "usb:1"}),
            (self.first, "recognition", {"automatic_enrollment": True}),
            (self.first, "media", {"save_audio": True}),
            (self.first, "media", {"save_stills": True}),
            (self.first, "media", {"save_clips": True}),
            (self.first, "media", {"save_clips": 0}),
            (self.first, "media", {"clip": {"seconds": 0}}),
            (self.first, "media", {"known": {"max_bytes": -1}}),
            (self.first, "audio", {"enabled": True}),
            (self.first["audio"], "classes", ["bark"]),
            (self.first["source"], "ref", "vehicle"),
            (self.first["source"], "ref", VALUE),
            (self.first["source"], "adapter", "unknown"),
            (self.first["source"], "secret_ref", SECRET),
            (self.first["capture"], "detect_fps", 11),
            (self.first["capture"], "detect_fps", True),
            (self.first["capture"], "ring_mib", 0),
            (self.first["capture"], "pre_roll_s", 61),
            (self.source, "main_stream", False),
            (self.source, "objects", ["vehicle"]),
            (self.source, "sounds", ["unavailable"]),
            (self.source, "secret_ref", "PATH"),
            (self.source, "secret_ref", VALUE),
            (self.source, "url", VALUE),
            (self.inventory, "sources", [self.source] * 2),
            (self.inventory, "max_total_fps", 9),
            (self.inventory, "max_total_ring_mib", 95),
            (self.inventory, "reserve_bytes", 0),
            (self.inventory, "media_bytes", True),
            (self.draft, "rules", [rule, rule]),
            (rule, "camera", "demo_drive"),
            (rule, "zone", "missing"),
            (rule["when"], "class", "knock"),
            (rule["when"], "dwell_s", 0),
            (rule["when"], "modes", ["home", "home"]),
            (rule["action"], "recipient", "unbound"),
        ]:
            with (
                self.subTest(field=key),
                patch.dict(obj, {key: value}),
                self.assertRaises(SettingsError),
            ):
                self.resolve()

    def test_ssd_class_coverage_and_bounded_motion_options(self):
        config = {"preferred": "cpu", "layout": "tiles", "periodic_ms": 800}
        self.first["detector"] = config
        entry = self.resolve()["demo_entry"]
        self.assertEqual(entry.objects, ("person", "animal", "vehicle"))
        self.assertEqual(entry.camera.detector.periodic_ms, 800)
        self.assertEqual(
            redacted_template(Settings(**self.draft))["cameras"][0]["detector"], config
        )
        for key, invalid in [
            ("motion", 1),
            ("layout", "unknown"),
            ("periodic_ms", 0),
            ("periodic_ms", 30001),
            ("fraction", 0),
            ("fraction", 1.1),
            ("delta", 256),
            ("model", "unreviewed.onnx"),
        ]:
            with (
                self.subTest(key=key),
                patch.dict(config, {key: invalid}),
                self.assertRaises(SettingsError),
            ):
                self.resolve()
        self.draft["rules"][0]["when"]["class"] = "package"
        for preferred in ("cpu", "coral_usb"):
            config["preferred"] = preferred
            with self.assertRaisesRegex(SettingsError, "class unavailable"):
                self.resolve()
        config["preferred"] = "fixture"
        self.assertIn("package", self.resolve()["demo_entry"].objects)

    def test_recording_needs_main_buffer_and_kind_specific_host_permission(self):
        self.source["allow_stills"] = True
        self.first["media"] = {"save_stills": True, "save_clips": True}
        with self.assertRaisesRegex(SettingsError, "media.save_clips"):
            self.resolve()
        self.source["allow_clips"] = True
        self.assertTrue(self.resolve()["demo_entry"].camera.media.save_clips)
        self.first["capture"]["pre_roll_s"] = 0
        with self.assertRaisesRegex(SettingsError, "buffered"):
            self.resolve()

    def test_reject_malformed_polygons_including_self_intersections(self):
        for polygon in [
            [[0, 0], [1, 0]],
            [[0, 0], [0.2, 0.2], [1, 1]],
            [[0, 0], [1, 1], [1, 0], [0, 1]],
            [[0, 0], [1, 0], [1, 1], [1, 0], [0, 1]],
            [[0, 0], [1, 0], [1, 1.01]],
            [[0, 0], [True, 0], [1, 1]],
            [[0, 0], [1, 0], [1, float("nan")]],
        ]:
            with (
                patch.dict(self.first["zones"][0], {"polygon": polygon}),
                self.assertRaisesRegex(SettingsError, "cameras.0.zones.0.polygon"),
            ):
                self.resolve()

    def test_secret_uses_only_local_binding_and_rotates_without_editing_draft(self):
        self.source["secret_ref"] = SECRET
        binding = self.resolve()["demo_entry"].binding
        self.assertNotIn(SECRET, repr(binding))
        with self.assertRaises(SettingsError):
            binding.secret({})
        secret = binding.secret({SECRET: VALUE})
        self.assertNotIn(VALUE, str(secret))
        self.assertEqual(secret.get_secret_value(), VALUE)
        self.assertEqual(
            binding.secret({SECRET: "rotated"}).get_secret_value(), "rotated"
        )

    def test_rebind_template_without_losing_rule_targets_or_enabling_inputs(self):
        self.first["audio"]["enabled"] = True
        draft = validate_document(Settings, self.draft)
        template = redacted_template(draft)
        for private in (
            "path",
            "wide_view",
            "demo_entry",
            "two_arrivals",
            "0.42",
            "demo_drive",
        ):
            self.assertNotIn(private, yaml.safe_dump(template))
        with self.assertRaises(SettingsError):
            validate_document(Settings, template)
        for camera, binding in zip(template["cameras"], self.inventory["sources"]):
            self.assertFalse(camera["enabled"])
            self.assertFalse(camera["audio"]["enabled"])
            camera["source"]["ref"] = binding["ref"]
            binding["camera"] = camera["id"]
            for region in camera["zones"] + camera["masks"]:
                self.assertIsNone(region["polygon"])
                region["polygon"] = [[0, 0], [1, 0], [1, 1]]
        self.draft = template
        self.assertEqual(len(self.resolve()["camera_1"].masks), 2)


class InputTests(unittest.TestCase):
    def test_bounded_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft"
            for data in (
                b"\xff",
                b"x" * (MAX_BYTES + 1),
                b"[",
                b"a: 1\n---\na: 2",
                b"a: 1\na: 2",
                b"a: &value 1\nb: *value",
                b"!!python/object:invalid {}",
                b"[" * 25 + b"]" * 25,
                b"- x\n" * 16400,
                b"1: 1",
                b"enabled: yes",
                b"a: 1:00",
                b"a: " + b"9" * 150,
            ):
                path.write_bytes(data)
                with self.assertRaises(SettingsError):
                    load(Settings, path)

    def test_offline_cli_and_schema(self):
        output = cli("validate", DRAFT, "--inventory", HOST)
        self.assertEqual(output.returncode, 0, output.stderr)
        self.assertEqual(json.loads(output.stdout)["cameras"][0]["mask_count"], 2)
        reference = json.loads(cli("schema").stdout)
        self.assertEqual(reference["profiles"]["entry"], {"pre_roll_s": 10})
        self.assertEqual(
            reference["settings"]["$defs"]["Capture"]["properties"]["detect_fps"][
                "maximum"
            ],
            30,
        )

    def test_errors_never_echo_input_or_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "draft"
            for text in (
                f"{VALUE}: [",
                DRAFT.read_text() + f"{VALUE}: 1\n",
                DRAFT.read_text().replace("two_arrivals", VALUE),
            ):
                path.write_text(text)
                result = cli("validate", path, "--inventory", HOST)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
                self.assertNotIn(VALUE, result.stderr)
                self.assertNotIn("Traceback", result.stderr)
        result = cli("status", env={"HAVEN_CAMERA_SETTINGS_DSN": VALUE})
        self.assertEqual(result.returncode, 4)
        self.assertNotIn(VALUE, result.stderr)
