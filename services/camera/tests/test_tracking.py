"""Labeled, synthetic scans. Never open a camera, gallery or external service."""

import asyncio
import os
import unittest
from dataclasses import replace
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from uuid import UUID

from haven_camera.domain import Detection
from haven_camera.video import Timestamp

TRACKING = all(find_spec(name) for name in ("lap", "numpy", "PIL"))
MODEL = os.environ.get("HAVEN_CAMERA_TEST_MODEL")
if TRACKING:
    from haven_camera.association import ByteTrack, Overlap
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.tracking import HISTORY, MAX_TRACKS, Tracker
    from haven_camera.tracking_replay import PRODUCER, START, box, compare


@unittest.skipUnless(TRACKING, "requires detection extra")
class TrackingTests(unittest.TestCase):
    def setUp(self):
        self.tracker = Tracker("demo")
        self.session = object()

    def scan(self, ms, *rows, reason="motion", epoch=1):
        at = START + timedelta(milliseconds=ms)
        source = Timestamp(("demo", "sub"), epoch, ms + 1, ms, at, at, 3, self.session)
        return Scan(source, PRODUCER, reason, int(reason != "quiet"), rows)

    def step(self, ms, *rows, **kwargs):
        return self.tracker.update(self.scan(ms, *rows, **kwargs))

    def test_comparison_is_repeatable_and_counts_intentional_splits(self):
        result = compare()
        self.assertEqual(result, compare())
        for adapter in (Overlap(), ByteTrack()):
            self.assertTrue(adapter.healthy())
            self.assertEqual(adapter.manifest.interface_version, 1)
            counts = result[adapter.manifest.adapter_id]
            self.assertEqual((counts["subjects"], counts["boxes"]), (7, 34))
            self.assertEqual(counts["missed"], 0)
            self.assertEqual(counts["merged_abstentions"], 1)
            self.assertEqual(counts["mixed_keys"], 0)
        self.assertEqual(
            result["bytetrack"],
            {
                "subjects": 7,
                "boxes": 34,
                "missed": 0,
                "switches": 0,
                "splits": 2,
                "mixed_tracks": 0,
                "identity_keys": 7,
                "mixed_keys": 0,
                "false_starts": 0,
                "merged_abstentions": 1,
            },
        )
        self.assertEqual(result["overlap"]["switches"], 2)
        self.assertEqual(result["overlap"]["splits"], 3)
        self.assertEqual(result["overlap"]["false_starts"], 1)
        self.assertEqual(result["overlap"]["identity_keys"], 0)

    def test_crossing_uses_elapsed_time_and_separate_person_keys(self):
        # Sequence and arrival deltas are deliberately unrelated to source time.
        start = self.step(0, box(0.23), box(0.77))
        self.assertTrue(all(a.identity_key is None for a in start.associations))
        second = self.step(200, box(0.68), box(0.32))
        b, a = (hit.identity_key for hit in second.associations)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertNotEqual(a, b)
        before = self.step(400, box(0.41), box(0.59))
        self.assertEqual([h.identity_key for h in before.associations], [a, b])
        scan = self.scan(800, box(0.41, score=0.95), box(0.59, score=0.76))
        delayed = replace(
            scan.source, sequence=402, received_at=START + timedelta(days=1)
        )
        after = self.tracker.update(replace(scan, source=delayed))
        self.assertEqual([h.identity_key for h in after.associations], [b, a])
        labels = {a: "resident"}
        self.assertNotIn(after.associations[0].identity_key, labels)
        self.assertEqual(labels[after.associations[1].identity_key], "resident")
        left, right = (h.track for h in after.associations)
        self.assertLess(left.displacement[0], 0)
        self.assertGreater(right.displacement[0], 0)
        self.assertEqual(right.last.source, delayed)
        self.assertGreater(right.last.overlap, 0.95)
        self.assertEqual([p.source.observed_ms for p in left.trail], [0, 200, 400, 800])

    def test_merged_box_splits_only_the_two_conflicting_tracks(self):
        for ms in (0, 200):
            start = self.step(ms, box(0.21), box(0.39), box(0.8))
        ids = {hit.track.track_id for hit in start.associations[:2]}
        unrelated = start.associations[2].identity_key
        merged = self.step(400, box(0.305), box(0.8))
        self.assertEqual({t.track_id for t in merged.ended}, ids)
        self.assertTrue(all(t.end_reason == "ambiguous" for t in merged.ended))
        self.assertIsNone(merged.associations[0].track)
        self.assertIsNone(merged.associations[0].identity_key)
        self.assertEqual(merged.associations[1].identity_key, unrelated)
        split = self.step(600, box(0.39), box(0.21), box(0.8))
        for hit in split.associations[:2]:
            self.assertNotIn(hit.track.track_id, ids)
            self.assertIsNone(hit.identity_key)
        confirmed = self.step(800, box(0.39), box(0.21), box(0.8))
        self.assertEqual(len({h.identity_key for h in confirmed.associations}), 3)

    def test_competing_detections_abstain_before_confidence_split(self):
        for order in (True, False):
            tracker = Tracker("demo")
            tracker.update(self.scan(0, box(0.5)))
            tracker.update(self.scan(200, box(0.5)))
            pair = [box(0.42), box(0.58, score=0.56)]
            result = tracker.update(
                self.scan(400, *(pair if order else reversed(pair)))
            )
            self.assertEqual([h.reason for h in result.associations], ["ambiguous"] * 2)
            self.assertFalse(result.tracks)
            self.assertEqual(result.ended[0].end_reason, "ambiguous")

    def test_exact_overlap_across_classes_never_shares_tracks(self):
        rows = [box(0.5, label) for label in ("vehicle", "package", "person", "animal")]
        result = self.step(0, *rows)
        ids = {h.detection.label: h.track.track_id for h in result.associations}
        self.assertEqual(len(set(ids.values())), 4)
        for hit in self.step(200, *reversed(rows)).associations:
            self.assertEqual(hit.track.track_id, ids[hit.detection.label])
            self.assertEqual(
                hit.identity_key is not None, hit.detection.label == "person"
            )

    def test_strong_neighbor_does_not_take_a_better_weak_continuation(self):
        self.step(0, box(0.5))
        original = self.step(200, box(0.5)).associations[0]
        neighbor, weak = self.step(400, box(0.58), box(0.5, score=0.55)).associations
        self.assertEqual(weak.reason, "weak")
        self.assertEqual(weak.track.track_id, original.track.track_id)
        self.assertEqual(neighbor.reason, "start")
        self.assertNotEqual(neighbor.track.track_id, original.track.track_id)
        self.assertIsNone(neighbor.identity_key)
        self.assertIsNone(weak.identity_key)

    def test_weak_recovery_does_not_start_confirm_or_revive(self):
        weak = box(0.5, score=0.59)
        self.assertEqual(self.step(0, weak).associations[0].reason, "below_start")
        start = self.step(100, box(0.5)).tracks[0]
        self.assertEqual(start.state, "tentative")
        self.assertIsNone(self.step(200, weak).associations[0].track)
        self.step(300, box(0.5))
        key = self.step(400, box(0.5)).associations[0].identity_key
        hit = self.step(500, weak).associations[0]
        self.assertEqual(hit.reason, "weak")
        self.assertEqual(hit.track.track_id, start.track_id)
        self.assertIsNone(hit.identity_key)
        self.assertIsNone(self.step(600, box(0.5)).associations[0].identity_key)
        self.assertNotEqual(self.step(700, box(0.5)).associations[0].identity_key, key)
        self.step(800)
        self.assertIsNone(self.step(900, weak).associations[0].track)

    def test_quiet_gap_and_empty_are_different_and_do_not_refresh_last_seen(self):
        self.step(0, box(0.5))
        hit = self.step(200, box(0.501)).associations[0]
        quiet = self.step(400, reason="quiet")
        self.assertEqual(quiet.coverage, "quiet")
        self.assertFalse(quiet.associations)
        self.assertEqual(quiet.tracks, (hit.track,))
        still = self.step(1000, box(0.502), reason="periodic").associations[0]
        self.assertEqual(still.identity_key, hit.identity_key)
        self.assertEqual(still.track.stationary_ms, 1000)
        gap = self.tracker.gap(self.scan(1200).source)
        self.assertEqual(gap.coverage, "gap")
        self.assertEqual((gap.tracks[0].state, gap.tracks[0].misses), ("lost", 0))
        self.assertFalse(gap.associations)
        self.assertEqual(gap.tracks[0].last, still.track.last)
        recovered = self.step(1400, box(0.5)).associations[0]
        self.assertEqual(recovered.track.track_id, hit.track.track_id)
        self.assertIsNone(recovered.identity_key)
        self.assertIsNone(recovered.track.displacement)
        self.assertEqual(recovered.track.stationary_ms, 0)
        again = self.step(1600, box(0.5)).associations[0]
        self.assertNotEqual(again.identity_key, hit.identity_key)
        self.assertEqual(again.track.stationary_ms, 200)
        empty = self.step(1800)
        self.assertEqual(empty.coverage, "empty")
        self.assertEqual((empty.tracks[0].state, empty.tracks[0].misses), ("lost", 1))
        self.assertEqual(empty.tracks[0].last, again.track.last)
        self.assertFalse(self.step(3599, reason="quiet").ended)
        expiry = self.tracker.gap(self.scan(3600).source)
        self.assertFalse(expiry.tracks)
        self.assertEqual(expiry.ended[0].end_reason, "timeout")
        self.assertNotEqual(
            self.step(3700, box(0.5)).tracks[0].track_id, hit.track.track_id
        )

    def test_empty_during_occlusion_breaks_face_continuity_only_for_missing_person(
        self,
    ):
        self.step(0, box(0.2), box(0.85))
        old = self.step(200, box(0.28), box(0.85)).associations
        partial = self.step(400, box(0.85))
        self.assertEqual(partial.coverage, "observed")
        self.assertEqual(partial.associations[0].identity_key, old[1].identity_key)
        after = self.step(600, box(0.44), box(0.85)).associations
        self.assertEqual(after[0].track.track_id, old[0].track.track_id)
        self.assertIsNone(after[0].identity_key)
        self.assertEqual(after[1].identity_key, old[1].identity_key)
        new = self.step(800, box(0.52)).associations[0]
        self.assertIsNotNone(new.identity_key)
        self.assertNotEqual(new.identity_key, old[0].identity_key)

    def test_epoch_reset_reordering_and_camera_isolation(self):
        a = self.scan(200, box(0.4))
        other = Tracker("peer")
        b = replace(
            a, source=replace(a.source, stream=("peer", "sub"), session=object())
        )
        first = self.tracker.update(a).tracks[0]
        peer = other.update(b).tracks[0]
        self.assertNotEqual(first.track_id, peer.track_id)
        for source in (
            a.source,
            b.source,
            replace(a.source, stream=("demo", "main")),
            replace(a.source, sequence=300, observed_ms=199),
            replace(a.source, sequence=100, observed_ms=300),
            replace(a.source, session=object(), epoch=2),
        ):
            with self.assertRaises(StaleFrame):
                self.tracker.gap(source)
        reset = self.step(0, box(0.4), epoch=2, reason="initial")
        self.assertEqual(reset.ended, (first.end("reset"),))
        self.assertNotEqual(reset.tracks[0].track_id, first.track_id)
        self.assertIsNone(reset.associations[0].identity_key)
        with self.assertRaises(StaleFrame):
            self.tracker.update(a)
        next_peer = other.update(
            replace(b, source=replace(b.source, sequence=202, observed_ms=400))
        )
        self.assertEqual(next_peer.tracks[0].track_id, peer.track_id)
        self.assertEqual(
            self.tracker.gap(self.scan(1, epoch=3).source).ended[0].end_reason, "reset"
        )

    def test_stop_exit_and_new_session(self):
        first = self.step(0, box(0.2), box(0.8)).tracks
        self.assertIsInstance(first[0].track_id, UUID)
        self.assertEqual(self.tracker.exit(first[0].track_id).end_reason, "exit")
        self.assertEqual(self.tracker.stop(), (first[1].end("stop"),))
        self.assertFalse(self.tracker.stop())
        with self.assertRaises(StaleFrame):
            self.step(100, box(0.8), epoch=2)
        self.tracker = Tracker("demo")
        self.session = object()
        self.assertNotIn(
            self.step(0, box(0.8)).tracks[0].track_id, {t.track_id for t in first}
        )

    def test_invalid_rows_and_coverage_are_atomic(self):
        first = self.step(0, box(0.5)).tracks[0]
        valid = self.scan(100, box(0.5))
        for scan in (
            replace(valid, calls=0),
            replace(valid, calls=3),
            replace(valid, reason="quiet"),
            replace(valid, reason="gap", detections=()),
            self.scan(100, box(0.5, "motion")),
            self.scan(100, box(0.5, score=float("nan"))),
            self.scan(100, box(1)),
            self.scan(100, *([box(0.5)] * 129)),
        ):
            with self.assertRaises(ValueError):
                self.tracker.update(scan)
        self.assertEqual(self.tracker.update(valid).tracks[0].track_id, first.track_id)

    def test_history_and_track_limits(self):
        for i in range(HISTORY + 5):
            track = self.step(i * 100, box(0.5)).tracks[0]
        self.assertEqual(len(track.trail), HISTORY)
        self.assertEqual(track.started.observed_ms, 0)
        self.assertEqual(track.stationary_ms, (HISTORY + 4) * 100)
        rows = tuple(
            Detection("vehicle", 0.9, (i / 256, 0.2, (i + 0.9) / 256, 0.9))
            for i in range(MAX_TRACKS)
        )
        update = self.step((HISTORY + 5) * 100, *rows)
        self.assertEqual(len(update.tracks), MAX_TRACKS)
        self.assertEqual(update.associations[-1].reason, "capacity")
        self.assertIsNone(update.associations[-1].track)


@unittest.skipUnless(
    TRACKING and MODEL and find_spec("onnxruntime"), "requires local ONNX model"
)
class PanoramaTracking(unittest.IsolatedAsyncioTestCase):
    async def test_periodic_scans_preserve_seam_person_and_second_arrival(self):
        from haven_camera.benchmark import camera
        from haven_camera.cpu import CpuDetector
        from haven_camera.detection import Scanner
        from haven_camera.panorama import FRAMES, scene

        cpu = await asyncio.to_thread(CpuDetector, Path(MODEL))
        scanner = Scanner(camera(preferred="cpu", layout="tiles"), cpu)
        self.addCleanup(scanner.stop)
        tracker = Tracker("panorama")
        session = object()
        people = {}
        quiet = 0
        for i in range(FRAMES):
            frame, _ = scene(i, session)
            scan = await scanner.scan(
                frame,
                current=lambda _: True,
                deadline=asyncio.get_running_loop().time() + 2,
            )
            result = tracker.update(scan)
            quiet += result.coverage == "quiet"
            for hit in result.associations:
                if hit.detection.label == "person":
                    self.assertIsNotNone(hit.track)
                    people.setdefault(hit.track.track_id, []).append(i)
                    self.assertFalse(hasattr(hit.track.last.source, "sample"))
        self.assertEqual(quiet, 11)
        self.assertEqual(
            list(people.values()), [[2, 3, 4, 5, 10, 15, 16, 17, 18], [16, 17, 18]]
        )
