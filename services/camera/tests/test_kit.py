"""Offline release contracts and synthetic benchmark invariants."""

import asyncio
import json
import re
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

from haven_camera import __version__, kit, manifests

ROOT = Path(__file__).resolve().parents[1]
AGENT = ROOT.parent / "agent"
DETECTION = all(find_spec(name) for name in ("PIL", "onnxruntime", "numpy", "lap"))
VIDEO = DETECTION and find_spec("av")


def cli(*args):
    return subprocess.run(
        [sys.executable, "-B", "-m", "haven_camera.kit", *args],
        check=False,
        env={
            "PYTHONPATH": str(AGENT),
            "OPENBLAS_NUM_THREADS": "1",
            "HAVEN_CAMERA_SETTINGS_DSN": "private-canary",
        },
        capture_output=True,
        text=True,
        timeout=30,
    )


@unittest.skipUnless(DETECTION, "requires detection extra")
class KitTests(unittest.TestCase):
    def test_inventory_matches_project_and_adapter_pins(self):
        from haven_camera import cpu, edgetpu, sound

        with (
            patch("onnxruntime.InferenceSession", side_effect=AssertionError),
            patch("socket.socket", side_effect=AssertionError),
        ):
            inventory = manifests.inventory()
        deps = inventory["dependencies"]
        self.assertIn("FROM " + deps["image_base"], (ROOT / "Dockerfile").read_text())
        worker = edgetpu.runtime(True)
        self.assertIn(
            "cpython-" + worker["python"] + "%2B", (ROOT / "Dockerfile").read_text()
        )
        requirements = (ROOT / "coral-requirements.txt").read_text()
        for name in ("numpy", "tflite-runtime"):
            self.assertIn(f"{name}=={worker[name]} --hash=sha256:", requirements)
        pins = deps["linux_x86_64_python310"]
        project = (ROOT / "pyproject.toml").read_text()
        for name, pin in re.findall(r'"([\w-]+)(?:\[binary\])?==([^"]+)"', project):
            self.assertEqual(pins[name.lower()], pin)
        self.assertEqual(pins["psycopg-binary"], pins["psycopg"])
        self.assertEqual(inventory["camera"], __version__)
        models = inventory["models"]
        self.assertEqual(
            {row["adapter"]["model_checksum"] for row in models.values()},
            {
                cpu.MODEL_SHA256,
                edgetpu.CONTROL_SHA,
                edgetpu.EDGE_SHA,
                sound.MODEL_SHA256,
            },
        )
        for row in models.values():
            self.assertGreater(row["bytes"], 0)
            self.assertTrue(row["source"].startswith("https://"))
            self.assertEqual(row["license"], "Apache-2.0")
            self.assertEqual(row["adapter"]["interface_version"], 1)
            self.assertTrue(row["runtime"])
        self.assertIsNone(inventory["adapters"]["PaintedParcel"]["model_checksum"])
        self.assertEqual(
            json.loads(cli("manifest").stdout), json.loads(json.dumps(inventory))
        )

    @unittest.skipUnless(
        VIDEO and find_spec("fastapi"), "requires video and api extras"
    )
    def test_reference_never_opens_a_connection_or_a_worker(self):
        with (
            patch("socket.socket", side_effect=AssertionError),
            patch("haven_camera.service.Shadow", side_effect=AssertionError),
        ):
            result = kit.reference()
        self.assertIn("/v1/setup", result["private_api"]["paths"])
        self.assertIn("/v1/ha/{camera}", result["private_api"]["paths"])
        self.assertIn("/v1/erase-profile", result["review_api"]["paths"])
        self.assertNotIn("/v1/erase-profile", result["private_api"]["paths"])
        self.assertEqual(
            set(result["pilot_api"]["paths"]),
            set(result["review_api"]["paths"]) | {"/v1/health"},
        )
        self.assertIn("revision", result["notice"]["required"])
        self.assertNotIn("r" * 43, json.dumps(result))
        self.assertEqual(json.loads(cli("reference").stdout), result)

    def test_rejects_arbitrary_adapter_input_and_bad_weights_without_echo(self):
        for args in (
            ("resources", "--adapter", "private-canary"),
            ("resources", "--model", str(ROOT / "private-canary")),
            ("resources", "--model", __file__),
            ("video", "private-canary"),
        ):
            with self.subTest(operation=args[0]):
                result = cli(*args)
                self.assertEqual(result.returncode, 2)
                self.assertEqual(result.stdout, "")
                self.assertNotIn("private-canary", result.stderr)
                self.assertNotIn(str(ROOT), result.stderr)

    def test_timeout_emits_no_partial_report_or_diagnostics(self):
        errors, output = StringIO(), StringIO()
        with (
            patch.object(sys, "argv", ["haven-camera-kit", "resources"]),
            patch.object(
                kit, "benchmark", side_effect=asyncio.TimeoutError("private-canary")
            ),
            redirect_stderr(errors),
            redirect_stdout(output),
        ):
            self.assertEqual(kit.main(), 2)
        self.assertEqual(output.getvalue(), "")
        self.assertNotIn("private-canary", errors.getvalue())

    def repeated(self, command):
        results = []
        for _ in range(2):
            run = cli(command)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertNotIn("private-canary", run.stdout + run.stderr)
            report = json.loads(run.stdout)
            self.assertTrue(report["synthetic"])
            self.assertEqual(report["environment"]["camera"], __version__)
            self.assertGreater(report["measurements"]["process"]["peak_rss_bytes"], 0)
            results.append(report["results"])
        self.assertEqual(*results)
        return report

    def test_resources_separate_deterministic_counts_from_cost(self):
        report = self.repeated("resources")
        rings = report["results"]["rings"]
        self.assertEqual(
            rings["bytes_at_second"],
            dict.fromkeys(("20", "60", "120"), [20_000_000] * 3),
        )
        self.assertEqual(rings["bytes_after_clear"], [0] * 3)
        self.assertEqual(rings["evictions_per_camera"], [{"expired": 1000}] * 3)
        runs = report["results"]["scanner"]["runs"]
        self.assertEqual([row["calls"] for row in runs], [24, 10, 13, 48, 20, 26])
        self.assertEqual(
            [row["classes"]["package"]["hits"] for row in runs], [4, 1, 2] * 2
        )
        for row, costs in zip(
            runs, report["measurements"]["scanner_runs"], strict=True
        ):
            parcel = row["classes"]["package"]
            self.assertEqual(parcel["hits"] + parcel["skipped"], 4)
            self.assertEqual(parcel["false_positives"], 0)
            self.assertEqual(row["classes"]["person"]["unsupported"], 21)
            self.assertLessEqual(
                costs["p50_scanned_frame_ms"], costs["p95_scanned_frame_ms"]
            )

    @unittest.skipUnless(
        VIDEO and (AGENT / "selene_agent/services/scene_media.py").is_file(),
        "requires video and agent checkout",
    )
    def test_video_scores_decoded_pixels_preserving_disjoint_requests(self):
        report = self.repeated("video")
        runs = report["results"]["runs"]
        self.assertIsNone(report["results"]["model_inference"])
        self.assertEqual(runs["uniform"]["samples"], 32)
        self.assertEqual(runs["uniform"]["missed"], ["place"])
        self.assertEqual(runs["still_pair"]["frames_by_request"], [[356, 386]])
        self.assertEqual(runs["window"]["recovered_sequence"], ["place"])
        clips = runs["multiple_clips"]
        self.assertEqual(clips["requests"], 3)
        self.assertEqual([len(r) for r in clips["frames_by_request"]], [8, 8, 8])
        self.assertTrue(clips["complete_sequence"])
        self.assertEqual(clips["recovered_sequence"], ["approach", "place", "leave"])

    @unittest.skipUnless(VIDEO, "requires video extra")
    def test_corrupt_mask_timing_marker_or_sequence_fails_closed(self):
        from haven_camera import video_benchmark as video

        for samples in ([(356, 0)], [(15, 0), (12, 0)], [(1, 0)] * 33):
            with self.assertRaises(ValueError):
                video._score([samples], {356: 2})
        with patch("haven_camera.masking.Mask.apply", lambda self, data, w, h: data):
            media, _ = video.numbered(1, {})
            with self.assertRaisesRegex(ValueError, "unmasked"):
                video._decode(media)

        def bad_offsets(*args):
            return {"offsets": [1, 2], "media": ["", ""]}

        with (
            patch.object(video, "_decode", return_value=[(10, 0)]),
            self.assertRaisesRegex(ValueError, "source time"),
        ):
            video.run(bad_offsets)
