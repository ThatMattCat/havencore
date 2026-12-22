"""Synthetic, normalized detections and disposable private visit history."""

import unittest
from datetime import timedelta
from uuid import uuid4

import psycopg
from test_settings import DRAFT, HOST
from test_settings_store import PostgresCase
from test_visits import ENTRY, EXTRAS, START

from haven_camera.domain import Detection, Signal
from haven_camera.replay import FakeClock
from haven_camera.settings import (
    Inventory,
    Line,
    Region,
    Settings,
    Spatial,
    Zone,
    redacted_template,
    resolve,
)
from haven_camera.settings_io import SettingsError, load
from haven_camera.settings_store import RevisionConflict
from haven_camera.sound_context import SoundStamp
from haven_camera.video import Timestamp
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    from haven_camera.association import Overlap
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.spatial import SpatialRules
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, box
    from haven_camera.visit_tracks import TrackRecorder


def gate():
    return Line(id="gate", points=[[0.5, 0.65], [0.5, 0.95]])


def configure(draft):
    camera = draft.cameras[0]
    camera.zones = [
        Zone(id="path", polygon=[[0.5, 0.65], [0.84, 0.65], [0.84, 0.95], [0.5, 0.95]])
    ]
    camera.spatial = Spatial(lines=[gate()], dwell_s=2, stop_s=1)
    draft.rules[0].when.dwell_s = 1
    return camera


class SettingsTests(unittest.TestCase):
    def test_invalid_geometry_or_tuning(self):
        for extra in (
            {"projection": [1.0] * 8},
            {"projection": [1, 0, 0, 0, 1, 0, -0.6, -0.6]},
            {"projection": [1, 0, 0, 0, 1, 0, float("nan"), 0]},
            {"projection": [1, 0]},
            {"persistence": 1},
            {"stop_radius": 0},
            {"entry_margin": -0.1},
            {"max_gap_ms": 0},
            {"lines": [{"id": "path", "points": [[0, 0], [0, 0]]}]},
            {"lines": [gate()] * 17},
        ):
            with self.subTest(extra=extra), self.assertRaises(ValueError):
                Spatial(**extra)

    def test_targets_required_unique_and_private(self):
        draft, host = load(Settings, DRAFT), load(Inventory, HOST)
        camera = configure(draft)
        camera.spatial.projection = [1, 0, 0.013, 0, 1, 0, 0, 0]
        self.assertNotIn("spatial", redacted_template(draft)["cameras"][0])
        camera.spatial.lines.append(gate())
        with self.assertRaisesRegex(SettingsError, "duplicate id"):
            resolve(draft, host)
        draft.rules.clear()
        camera.zones.clear()
        camera.spatial.lines.pop()
        self.assertTrue(resolve(draft, host)[ENTRY].camera.spatial)
        camera.spatial.lines.clear()
        with self.assertRaisesRegex(SettingsError, "zone or line"):
            resolve(draft, host)


def scan(tracker, ms, *detections, epoch=1, coverage="observed"):
    at = START + timedelta(milliseconds=ms)
    stamp = Timestamp((ENTRY, "sub"), epoch, ms + 1, ms, at, at, 1, tracker)
    if coverage == "gap":
        return tracker.gap(stamp)
    quiet = coverage == "quiet"
    return tracker.update(
        Scan(
            stamp,
            PRODUCER,
            "quiet" if quiet else "motion",
            0 if quiet else 1,
            detections,
        )
    )


@unittest.skipUnless(EXTRAS, "requires detection extra")
class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.draft, self.host = load(Settings, DRAFT), load(Inventory, HOST)
        self.camera = configure(self.draft)

    def route(self, samples, *, label="person", bottom=0.8, step=200):
        config = resolve(self.draft, self.host)[ENTRY]
        rules = SpatialRules(config, self.draft.rules)
        tracker = Tracker(ENTRY, Overlap())
        events, paths = [], {}
        for i, x in enumerate(samples):
            if isinstance(x, str):
                update = scan(tracker, i * step, coverage=x)
            else:
                row = Detection(label, 0.9, (x - 0.1, 0.2, x + 0.1, bottom))
                update = scan(tracker, i * step, row)
            _, paths, facts = rules.advance(update, list(update.associations), paths)
            for rows in facts.values():
                events.extend(rows)
        return events

    def test_street_pass_line_extension_endpoint_and_boundary(self):
        route = [0.42, 0.43, 0.46, 0.5, 0.53, 0.56, 0.6]
        for y in (0.55, 0.65, 0.95, 0.98):
            with self.subTest(bottom=y):
                self.assertFalse(self.route(route, bottom=y))
        self.assertFalse(self.route([0.5] * 20))

    def test_policy_timers_are_the_emitted_timers_per_class(self):
        for seconds in (1, 3):
            self.draft.rules[0].when.dwell_s = seconds
            config = resolve(self.draft, self.host)[ENTRY]
            timers = SpatialRules(config, self.draft.rules).thresholds["path"]
            for label in ("person", "vehicle"):
                facts = self.route([0.61] * 22, label=label)
                dwell = [f for f in facts if f["kind"] == "dwell"]
                expected = sorted([seconds, 2]) if label == "person" else [2]
                self.assertEqual([f["threshold_s"] for f in dwell], expected)
                self.assertEqual(timers[label], tuple(expected))
                self.assertEqual(
                    [f["at_ms"] for f in dwell], [200 + 1000 * s for s in expected]
                )

    def test_jitter_aborted_transitions_and_confirmed_return(self):
        facts = self.route(
            [
                0.43,
                0.44,
                0.46,
                0.503,
                0.495,
                0.53,
                0.497,
                0.5,
                0.53,
                0.55,
                0.495,
                0.51,
                0.53,
                0.48,
                0.46,
            ]
        )
        self.assertEqual(
            [f["kind"] for f in facts], ["crossing", "entry", "crossing", "exit"]
        )
        self.assertEqual(
            [f["direction"] for f in facts if "line" in f],
            ["positive_to_negative", "negative_to_positive"],
        )
        self.assertEqual([f["at_ms"] for f in facts], [1400, 1600, 2520, 2600])
        self.assertEqual(facts[-1]["duration_ms"], 200)

    def test_crossings_sorted_by_measured_step_even_if_lines_defined_backwards(self):
        self.camera.spatial.lines.insert(
            0, Line(id="second", points=[[0.52, 0.95], [0.52, 0.65]])
        )
        facts = self.route([0.44, 0.45, 0.47, 0.55, 0.56])
        self.assertEqual(
            [(f["line"], f["direction"], f["at_ms"]) for f in facts if "line" in f],
            [
                ("gate", "positive_to_negative", 475),
                ("second", "negative_to_positive", 525),
            ],
        )

    def test_mirrored_calibration_maps_feet_and_reverses_direction(self):
        # x' = 1 - x. The box center is above the zone, only its foot enters.
        self.camera.spatial.projection = [-1, 0, 1, 0, 1, 0, 0, 0]
        facts = self.route([0.57, 0.55, 0.53, 0.47, 0.45])
        self.assertEqual(
            facts,
            [
                {
                    "kind": "crossing",
                    "line": "gate",
                    "direction": "positive_to_negative",
                    "at_ms": 500,
                    "uncertainty_ms": 101,
                },
                {"kind": "entry", "zone": "path", "at_ms": 600},
            ],
        )
        self.camera.spatial.projection = [1, 0, 0, 0, 1, 0, 0.5, 0]
        self.assertEqual(self.camera.spatial.project(0.5, 0.75), (0.4, 0.6))
        self.camera.spatial.projection = [1, 0, 0.5, 0, 1, 0, 0, 0]
        self.assertFalse(self.route([0.6] * 20))

    def test_stationary_vehicle_slow_drift_and_second_stop(self):
        # Small steps accumulate relative to a fixed anchor. Keep moving
        # through the dwell threshold, stop twice at different positions.
        route = [0.53 + i * 0.007 for i in range(13)] + [0.64] * 9 + [0.7] * 8
        facts = self.route(route, label="vehicle")
        self.assertEqual(
            [(f["kind"], f["at_ms"]) for f in facts],
            [("dwell", 2200), ("stop", 3600), ("stop", 5400)],
        )
        self.assertEqual([f["duration_ms"] for f in facts], [2000, 1000, 1000])
        self.assertFalse(any("speed" in f for f in facts))

    def test_dwell_thresholds_once_per_class_and_quiet_cannot_confirm_alone(self):
        self.draft.rules.append(self.draft.rules[0].model_copy(update={"id": "other"}))
        self.assertFalse(self.route([0.61] * 3 + ["quiet"] * 7))
        facts = self.route(
            [0.61, 0.61, "quiet", "quiet", "quiet", "quiet"] + [0.612] * 9
        )
        self.assertEqual(
            [(f["kind"], f["threshold_s"]) for f in facts],
            [("dwell", 1), ("stop", 1), ("dwell", 2)],
        )
        self.assertEqual(facts[0]["at_ms"], 1200)

    def test_masks_block_interpolated_steps_before_projection(self):
        self.camera.spatial.projection = [1, 0, 0.1, 0, 1, 0, 0, 0]
        route = [0.34, 0.36, 0.37, 0.43, 0.45]
        self.assertEqual(len(self.route(route)), 2)
        self.host.sources[0].masks.append(
            Region(polygon=[[0.39, 0.7], [0.41, 0.7], [0.4, 0.8]])
        )
        self.assertFalse(self.route(route))

    def test_misses_gap_and_unreported_hole_break_occupancy(self):
        for hole in (["gap"], ["empty"], ["quiet"] * 6):
            self.assertFalse(self.route([0.6] * 5 + hole + [0.6] * 5))
            self.assertFalse(self.route([0.46] * 4 + hole + [0.54] * 3))

    def test_concave_cutout_and_movement_within_boundary_band(self):
        self.camera.zones[0].polygon = [
            [0.4, 0.6],
            [0.8, 0.6],
            [0.8, 0.95],
            [0.61, 0.95],
            [0.61, 0.7],
            [0.59, 0.7],
            [0.59, 0.95],
            [0.4, 0.95],
        ]
        self.assertFalse(self.route([0.56] * 5 + [0.64] * 5))
        facts = self.route([0.56] * 5 + [0.59] + [0.56] * 4)
        self.assertEqual([f["kind"] for f in facts], ["dwell"])

    def test_longer_persistence_requires_consecutive_clear_samples(self):
        self.camera.spatial.persistence = 3
        route = [0.45] * 4 + [0.53, 0.55, 0.5, 0.52, 0.55]
        self.assertFalse(self.route(route))
        self.assertEqual(
            [f["kind"] for f in self.route(route + [0.55])], ["crossing", "entry"]
        )


@unittest.skipUnless(EXTRAS, "requires detection extra")
class SpatialVisitTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.camera = configure(self.draft)
        self.clock = FakeClock(START)
        self.feed = VisitFeed(self.db, clock=self.clock.now)
        self.tracker = Tracker(ENTRY)

    def start(self):
        self.publish(0)
        self.writer = VisitStore(
            self.db, ENTRY, 1, clock=self.clock.now, inventory=self.inventory
        )
        self.writer.recover()
        self.record = TrackRecorder(self.writer)

    def observe(self, ms, *rows, **kwargs):
        self.clock.advance_to(ms)
        self.update = scan(self.tracker, ms, *rows, **kwargs)
        return self.record.observe(self.update)

    def test_transition_saved_between_heartbeats_and_atomic_retry(self):
        self.start()
        for i, x in enumerate([0.44, 0.45, 0.47, 0.51, 0.54]):
            visit = self.observe(i * 100, box(x))
        previous = self.update
        self.db.execute(
            "ALTER TABLE camera_visit_outbox ADD CONSTRAINT fail CHECK (revision < 2)"
        )
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.observe(500, box(0.56))
        self.db.execute("ALTER TABLE camera_visit_outbox DROP CONSTRAINT fail")
        self.assertEqual(self.feed.detail(visit)["revision"], 1)
        self.assertEqual(self.record.observe(self.update), visit)
        self.assertEqual(self.record.observe(self.update), visit)
        with self.assertRaises(StaleFrame):
            self.record.observe(previous)
        detail = self.feed.detail(visit)
        self.assertEqual(detail["revision"], 2)
        start, confirm = detail["observations"]
        self.assertFalse(start["spatial"])
        self.assertEqual(confirm["timing"]["observed_ms"], 500)
        self.assertEqual([f["kind"] for f in confirm["spatial"]], ["crossing", "entry"])
        direction = confirm["spatial"][0]["direction"]
        self.assertTrue(
            self.feed.activity(ENTRY, True, zone="path", direction=direction)["items"]
        )
        self.assertFalse(self.feed.activity(ENTRY, True, zone="elsewhere")["items"])
        reverse = "_to_".join(reversed(direction.split("_to_")))
        self.assertFalse(self.feed.activity(ENTRY, True, direction=reverse)["items"])
        self.assertNotIn("spatial", detail["notice"])
        self.assertNotIn("gate", str(detail["notice"]))
        self.writer.signal(
            1,
            Signal("ha", "motion"),
            self.clock.now(),
            source="edge",
            producer="fixture",
        )
        self.clock.advance_to(9000)
        self.writer.tick()
        split = self.writer.move(confirm["member_id"], source=visit, expected=4)
        self.store.initialize()
        self.assertEqual(self.feed.detail(split)["observations"], [start, confirm])
        self.assertFalse(self.feed.detail(visit)["observations"][0]["spatial"])

    def test_combined_masks_exclude_edge_and_interior_and_cannot_be_dropped(self):
        self.inventory.sources[0].masks.append(
            Region(polygon=[[0.51, 0.7], [0.55, 0.7], [0.55, 1], [0.51, 1]])
        )
        self.camera.masks.append(
            Region(polygon=[[0.6, 0.7], [0.7, 0.7], [0.7, 1], [0.6, 1]])
        )
        self.start()
        for i, x in enumerate([0.55, 0.55, 0.53, 0.55, 0.6, 0.63, 0.65, 0.65]):
            self.assertIsNone(self.observe(i * 200, box(x)))
        self.assertFalse(self.feed.visits(ENTRY)["items"])
        with self.assertRaises(ValueError):
            VisitStore(self.db, ENTRY, 1)
        self.inventory.sources[0].masks.clear()
        with self.assertRaises(RevisionConflict):
            VisitStore(self.db, ENTRY, 1, inventory=self.inventory)

    def test_weak_match_gap_epoch_and_stop(self):
        self.start()
        for i in range(5):
            first = self.observe(i * 200, box(0.64))
        self.observe(1000, box(0.64, score=0.55))
        self.assertEqual(self.update.associations[0].reason, "weak")
        for i in range(6, 10):
            self.observe(i * 200, box(0.64))
        self.observe(2000, coverage="gap")
        for i in range(11, 15):
            self.observe(i * 200, box(0.64))
        self.observe(3000, box(0.64), epoch=2)
        for i in range(16, 22):
            second = self.observe(i * 200, box(0.64), epoch=2)
        for track in self.tracker.stop():
            self.record.end(track)
        self.assertFalse(self.record._paths)
        rows = self.feed.detail(first)["observations"]
        self.assertIn("gap", [row["kind"] for row in rows])
        self.assertFalse(any(row["spatial"] for row in rows))
        self.assertEqual(
            [
                f["kind"]
                for row in self.feed.detail(second)["observations"]
                for f in row["spatial"]
            ],
            ["dwell", "stop"],
        )

    def test_projected_audio_zone_and_concurrent_tracks_keep_their_own_facts(self):
        self.camera.spatial.projection = [-1, 0, 1, 0, 1, 0, 0, 0]
        self.camera.audio.enabled = True
        self.camera.audio.zone = "path"
        self.start()
        for i in range(7):
            visit = self.observe(i * 200, box(0.35), box(0.65))
        self.writer.signal(
            1,
            Signal("sound", "knock", 0.9),
            START + timedelta(milliseconds=500),
            source="mic",
            producer="fixture",
            sound_stamp=SoundStamp(end_ms=975, group_id=uuid4(), shared_playback=True),
        )
        detail = self.feed.detail(visit)
        (context,) = detail["sound_context"]
        rows = detail["observations"]
        nearby = next(row for row in rows if row["id"] == context["sighting_id"])
        self.assertLess(nearby["box"][2], 0.5)
        (confirmed,) = [row for row in rows if row["spatial"]]
        self.assertEqual(confirmed["member_id"], nearby["member_id"])
        self.assertEqual(
            [fact["kind"] for fact in confirmed["spatial"]], ["dwell", "stop"]
        )
        self.store.mark_good(1)
        self.camera.spatial = None
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})
        self.assertEqual(self.feed.detail(visit)["sound_context"], [context])
