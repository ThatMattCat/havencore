"""Logic and CLI regression tests. All fixtures, including failures, are synthetic."""

import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from haven_camera.domain import CameraService, Signal
from haven_camera.replay import FakeClock, FixtureAdapter, compare, replay
from haven_camera.scenario import MAX_BYTES, load_scenario

ROOT = Path(__file__).resolve().parents[1]
SMOKE = ROOT / "fixtures" / "smoke.json"


def _cli(path: Path, hash_seed: int = 1) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-BS", "-m", "haven_camera.replay", str(path)],
        cwd=ROOT,
        check=False,
        env={"PYTHONHASHSEED": str(hash_seed)},
        capture_output=True,
        timeout=10,
    )


class ReplayTests(unittest.TestCase):
    def test_smoke_cli_is_byte_stable_without_site_packages(self):
        first = _cli(SMOKE)
        second = _cli(SMOKE, hash_seed=7)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertEqual(first.stdout, second.stdout)
        report = json.loads(first.stdout)
        self.assertTrue(report["comparison"]["passed"])
        self.assertEqual(report["config_revision"], 3)
        self.assertEqual(
            report["resources"],
            {
                "elapsed_ms": 1200,
                "packets": 7,
                "frames": 4,
                "resets": 1,
                "observations": 6,
                "fixture_visits": 4,
            },
        )
        trace = report["visit_trace"]
        self.assertEqual(
            [row["label"] for row in trace],
            ["person", "animal", "knock", "vehicle", "motion", "person"],
        )
        self.assertEqual(trace[0]["box"], [0.25, 0.1, 0.42, 0.9])
        self.assertEqual(trace[2]["score"], 0.85)
        self.assertEqual(trace[0]["visit_id"], trace[1]["visit_id"])
        self.assertNotEqual(trace[0]["visit_id"], trace[-1]["visit_id"])
        self.assertEqual(trace[4]["observed_at"], "2030-01-01T12:00:00.200000+00:00")
        self.assertEqual(trace[4]["received_at"], "2030-01-01T12:00:00.500000+00:00")

    def test_runs_are_isolated_and_do_not_open_sockets_or_sleep(self):
        with (
            patch("socket.socket", side_effect=AssertionError),
            patch("time.sleep", side_effect=AssertionError),
        ):
            scenario = load_scenario(SMOKE)
            first = replay(scenario)
            self.assertEqual(first, replay(scenario))
            other = replay(replace(scenario, seed=123))
        ids = {row["observation_id"] for row in first["visit_trace"]}
        self.assertEqual(len(ids), 6)
        self.assertTrue(
            ids.isdisjoint(row["observation_id"] for row in other["visit_trace"])
        )

    def test_clock_and_fixture_source(self):
        scenario = load_scenario(SMOKE)
        clock = FakeClock(scenario.start)
        fixture = FixtureAdapter(scenario, clock)
        self.assertTrue(fixture.healthy())
        self.assertEqual(fixture.manifest.interface_version, 1)
        self.assertFalse(fixture.manifest.required_devices)
        service = CameraService(clock, lambda: "injected-id", fixture)
        times = []
        for packet in fixture.packets():
            times.append(clock.monotonic_ms())
            if isinstance(packet.payload, Signal) and packet.payload.kind == "ha":
                (observation,) = service.observe(packet)
                self.assertEqual(observation.observation_id, "injected-id")
                self.assertEqual(
                    observation.finding.source_event_id, "2030-01-01T12:00:00.200Z"
                )
        self.assertEqual(times, [0, 0, 0, 300, 500, 500, 1200])
        self.assertEqual(clock.now(), scenario.start + timedelta(milliseconds=1200))
        with self.assertRaises(ValueError):
            clock.advance_to(1199)

    def test_comparison_detects_missing_and_surplus_observations(self):
        scenario = load_scenario(SMOKE)
        trace = replay(scenario)["visit_trace"]
        self.assertEqual(
            compare(trace[:-1], scenario.expected)["mismatch_indices"], [5]
        )
        self.assertEqual(
            compare(trace, scenario.expected[:-1])["mismatch_indices"], [5]
        )

    def test_inference_delay_does_not_change_arrival_time(self):
        scenario = load_scenario(SMOKE)
        clock = FakeClock(scenario.start)
        fixture = FixtureAdapter(scenario, clock)
        packet = next(fixture.packets())
        service = CameraService(clock, iter(["a", "b"]).__next__, fixture)
        detect = fixture.detect

        def delayed(frame):
            clock.advance_to(250)
            return detect(frame)

        with patch.object(fixture, "detect", side_effect=delayed):
            observations = service.observe(packet)
        self.assertEqual([o.observation_id for o in observations], ["a", "b"])
        self.assertTrue(all(o.received_at == scenario.start for o in observations))
        self.assertEqual(clock.monotonic_ms(), 250)


class ScenarioTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "test.json"
        self.doc = json.loads(SMOKE.read_text())

    def test_failed_expectation_does_not_disclose_opaque_ids(self):
        self.doc["streams"][1]["events"][-1]["source_event_id"] = "private-test-id"
        self.doc["expected"][0]["label"] = "vehicle"
        self.path.write_text(json.dumps(self.doc))
        result = _cli(self.path)
        self.assertEqual(result.returncode, 1, result.stderr)
        self.assertNotIn(b"private-test-id", result.stdout + result.stderr)
        self.assertEqual(
            json.loads(result.stdout)["comparison"],
            {
                "passed": False,
                "actual_rows": 6,
                "expected_rows": 6,
                "mismatch_indices": [0],
            },
        )

    def test_unrecognized_backend_fails_closed(self):
        self.doc["backend"] = "forbidden-test-adapter"
        self.path.write_text(json.dumps(self.doc))
        result = _cli(self.path)
        self.assertEqual(result.returncode, 2)
        self.assertFalse(result.stdout)
        self.assertNotIn(b"forbidden-test-adapter", result.stderr)
        self.assertNotIn(b"Traceback", result.stderr)

    def test_empty_frame_does_not_invent_an_observation(self):
        self.doc["streams"] = [
            {
                "camera": "demo",
                "events": [{"kind": "frame", "at_ms": 86400000, "detections": []}],
            }
        ]
        self.doc["expected"] = []
        self.path.write_text(json.dumps(self.doc))
        result = _cli(self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["visit_trace"], [])

    def test_malformed_or_unbounded_inputs(self):
        duplicate = SMOKE.read_bytes().replace(b'"seed":', b'"seed": 20, "seed":')
        oversized = SMOKE.read_bytes().ljust(MAX_BYTES + 1)
        for data in (b"{", b"\xff", duplicate, oversized):
            with self.subTest(length=len(data)):
                self.path.write_bytes(data)
                with self.assertRaises(ValueError):
                    load_scenario(self.path)

    def test_invalid_scenario_fields(self):
        streams = self.doc["streams"]
        events = streams[0]["events"]
        detection = events[0]["detections"][0]
        for obj, field, value in [
            (self.doc, "schema_version", 2),
            (self.doc, "schema_version", True),
            (self.doc, "start_utc", "2030-01-01T12:00:00"),
            (self.doc, "config_revision", 0),
            (self.doc, "streams", streams * 11),
            (self.doc, "delivery", "enabled"),
            (streams[1], "camera", "demo_entry"),
            (streams[1], "camera", "../demo"),
            (events[2], "at_ms", 299),
            (events[2], "observed_ms", 1201),
            (events[2], "observed_ms", 299),
            (events[0], "kind", "script"),
            (events[0], "url", "file:///fake"),
            (events[0], "at_ms", -1),
            (events[0], "detections", [detection] * 129),
            (detection, "label", "other"),
            (detection, "score", float("nan")),
            (detection, "score", True),
            (detection, "box", [0, 1, 1, 0]),
            (detection, "box", [0, 0, 1.1, 1]),
            (self.doc["expected"][0], "revision", 0),
        ]:
            with self.subTest(field=field), patch.dict(obj, {field: value}):
                self.path.write_text(json.dumps(self.doc))
                with self.assertRaises(ValueError):
                    load_scenario(self.path)
