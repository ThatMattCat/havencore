"""Generated preview changes, a short RTSP walk and a two-minute activity window."""

import asyncio
import os
import tempfile
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path

from test_detection import DETECTION, Recorded, scan
from test_rtsp import play

CONFIG = Path(__file__).resolve().parents[1] / "fixtures" / "motion"
MODEL = os.getenv("HAVEN_CAMERA_TEST_MODEL")

if DETECTION:
    from PIL import Image

    from haven_camera.benchmark import camera
    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scanner
    from haven_camera.domain import Detection
    from haven_camera.ingest import Supervisor
    from haven_camera.motion import MotionWindow
    from haven_camera.panorama import scene
    from haven_camera.settings import Activity, Detector, Region
    from haven_camera.tracking import Tracker


@unittest.skipUnless(DETECTION, "requires detection extras")
class LocalMotion(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = object()

    def frame(self, index, box=None, level=15, noise=False):
        base, _ = scene(index, self.session)
        image = Image.new("RGB", (160, 90), (level,) * 3)
        if box:
            image.paste("white", box)
        if noise:
            for x in range(1, 160, 3):
                image.putpixel((x, 30), (255,) * 3)
                image.putpixel((x, 32), (255,) * 3)
        data = image.tobytes()
        header = base.sample.header.model_copy(
            update={"width": 160, "height": 90, "size": len(data)}
        )
        return replace(base, sample=replace(base.sample, header=header, data=data))

    async def test_edge_motion_followup_then_quiet_and_epoch_reset(self):
        profile = camera(activity={"quiet_ms": 600}, periodic_ms=3000)
        scanner = Scanner(profile, Recorded())
        edge = (157, 85, 160, 90)
        await scan(scanner, self.frame(0))
        self.assertEqual((await scan(scanner, self.frame(1, edge))).reason, "motion")
        self.assertEqual(scanner.activity.counts["motion_local"], 1)
        self.assertEqual(
            (await scan(scanner, self.frame(2, edge, 16))).reason, "followup"
        )
        self.assertEqual((await scan(scanner, self.frame(3, edge, 16))).reason, "quiet")
        self.assertEqual((await scan(scanner, self.frame(4, edge, 17))).reason, "quiet")
        await scan(scanner, self.frame(5))
        await scan(scanner, replace(self.frame(6, edge), epoch=2))
        self.assertIsNone(scanner.activity.started_ms)
        self.assertEqual(scanner.activity.counts["motion_windows"], 2)

    async def test_noise_light_and_mask_do_not_start_windows(self):
        mask = Region(polygon=[[0, 0], [0.1, 0], [0.1, 1], [0, 1]])
        scanner = Scanner(replace(camera(activity={}), masks=(mask,)), Recorded())
        await scan(scanner, self.frame(0))
        for index, box in enumerate([(0, 0, 14, 90), None], 1):
            result = await scan(scanner, self.frame(index, box, noise=index == 2))
            self.assertEqual(result.reason, "quiet")
        self.assertEqual(
            (await scan(scanner, self.frame(3, level=100))).reason, "exposure"
        )
        self.assertIsNone(scanner.activity.started_ms)
        self.assertEqual(
            (await scan(scanner, self.frame(4, level=101))).reason, "quiet"
        )

    def competing(self, i, step=20):
        frame = self.frame(i)
        image = Image.new("RGB", (640, 180), (15, 15, 15))
        if i:
            # Strong, wide motion at the left. Small, narrow motion at the right.
            x, u = step * i, 630 - 8 * i
            image.paste("red", (x, 70, x + 120, 140))
            image.paste("white", (u, 88, u + 8, 124))
        data = image.tobytes()
        header = frame.sample.header.model_copy(
            update={"width": 640, "height": 180, "size": len(data)}
        )
        return replace(frame, sample=replace(frame.sample, header=header, data=data))

    async def test_vehicle_cannot_monopolize_close_views_of_a_distant_walker(self):
        backend = Recorded()
        scanner = Scanner(camera(activity={"focus": True}), backend)
        for i in range(5):
            result = await scan(scanner, self.competing(i))
            self.assertEqual(result.calls, 2 if i else 1)
            if i:
                overview, detail = backend.inputs[-2:]
                self.assertGreater(overview.getextrema()[1][1], 140)
                self.assertEqual(detail.getextrema()[1][1] > 140, i % 2 == 0)
        self.assertEqual(scanner.activity.counts["split_focus"], 3)

    async def test_second_look_keeps_overview_periodic_scan_and_other_subject(self):
        # A hit on the right of the overview cannot hold the empty left crop.
        right = Detection("person", 0.9, (0.9, 0.4, 0.95, 0.6))
        close = Detection("animal", 0.9, (0.3, 0.3, 0.6, 0.6))
        vehicle = replace(close, label="vehicle")
        animal_view = [(), (close,)]
        vehicle_view = [(), (vehicle,)]
        backend = Recorded(
            (),
            (right,),
            (),
            *animal_view,
            *animal_view,
            *vehicle_view,
            *vehicle_view,
            (),
            (),
        )
        scanner = Scanner(camera(activity={"focus": True}, periodic_ms=600), backend)
        await scan(scanner, self.competing(0))
        for i, expect_right in enumerate([False, True, True, False, False, True], 1):
            # Keep the wide shape entirely in the left crop for all six steps.
            result = await scan(scanner, self.competing(i, step=16))
            self.assertEqual(result.calls, 2)
            self.assertEqual(result.reason, "periodic" if i % 3 == 0 else "motion")
            overview, detail = backend.inputs[-2:]
            self.assertGreater(overview.getextrema()[1][1], 140)
            self.assertEqual(detail.getextrema()[1][1] > 140, expect_right)

    async def test_higher_score_for_overview_box_does_not_earn_second_look(self):
        # Same left-hand subject after undoing both letterboxes. A second,
        # below-threshold row in the close view must not hold the crop either.
        full = Detection("person", 0.7, (0.11, 0.42, 0.21, 0.57))
        close = Detection("person", 0.9, (0.31, 0.29, 0.60, 0.72))
        low = Detection("animal", 0.49, close.box)
        backend = Recorded((), (full,), (close, low), (), ())
        scanner = Scanner(camera(activity={"focus": True}), backend)
        await scan(scanner, self.competing(0))
        result = await scan(scanner, self.competing(1))
        self.assertEqual([d.score for d in result.detections], [0.9])
        await scan(scanner, self.competing(2))
        self.assertGreater(backend.inputs[-1].getextrema()[1][1], 140)

    def test_second_look_follows_position_until_timeout_or_epoch_change(self):
        window = MotionWindow(Activity(focus=True))
        stamp = self.frame(0).timestamp()
        for elapsed, epoch, expected in [(100, 1, 0.23), (600, 1, 0.8), (100, 2, 0.8)]:
            window.reset()
            window.observe(stamp, "local", (0.2, 0.8))
            self.assertEqual(window.focus(), 0.2)
            window.detail_hit(stamp)
            later = replace(stamp, observed_ms=elapsed, epoch=epoch, sequence=4)
            window.observe(later, "local", (0.8, 0.23))
            self.assertEqual(window.focus(), expected)

    async def test_exact_repeat_consumes_second_look_without_scanning(self):
        hit = Detection("person", 0.9, (0.3, 0.3, 0.6, 0.6))
        backend = Recorded((), (), (hit,), (), ())
        scanner = Scanner(camera(activity={"focus": True}), backend)
        await scan(scanner, self.competing(0))
        first = self.competing(1)
        await scan(scanner, first)
        repeat = replace(first, sequence=3, observed_ms=400)
        self.assertEqual((await scan(scanner, repeat)).calls, 0)
        await scan(scanner, self.competing(3))
        self.assertGreater(backend.inputs[-1].getextrema()[1][1], 140)

    def test_second_look_does_not_cross_motion_windows(self):
        window = MotionWindow(Activity(focus=True, quiet_ms=300))
        peaks = (0.2, 0.8)
        window.observe(self.frame(0).timestamp(), "local", peaks)
        self.assertEqual(window.focus(), 0.2)
        late = self.frame(1).timestamp()
        window.observe(late, "quiet")
        self.assertEqual(window.focus(), 0.8)
        window.detail_hit(late)
        # The old window closed at 300 ms. This hit starts a new pair.
        fresh = self.frame(2).timestamp()
        window.observe(fresh, "local", peaks)
        self.assertEqual(window.focus(), 0.2)
        window.detail_hit(fresh)
        window.observe(self.frame(3).timestamp(), "local", peaks)
        self.assertEqual(window.focus(), 0.2)

    async def test_periodic_hit_gets_a_second_look_without_motion(self):
        person = Detection("person", 0.9, (0.1, 0.3, 0.2, 0.6))
        scanner = Scanner(
            camera(activity={}, periodic_ms=400), Recorded((), (person,), (person,))
        )
        tracker = Tracker("panorama")
        for i in range(4):
            result = await scan(scanner, self.frame(i, level=15 + i))
            update = tracker.update(result)
        self.assertEqual(result.reason, "followup")
        self.assertEqual(update.associations[0].reason, "match")
        self.assertIsNone(scanner.activity.started_ms)

    async def test_timed_out_motion_is_counted_and_next_sample_retries(self):
        from haven_camera.shadow import analyze

        backend = Recorded()
        detect = backend.detect
        scanner = Scanner(camera(activity={}), backend)
        await scan(scanner, self.frame(0))

        async def timeout(*args):
            raise asyncio.TimeoutError

        backend.detect = timeout
        counts = Counter()
        update = await analyze(
            self.frame(1, (7, 6, 12, 10)),
            lambda _: True,
            scanner,
            Tracker("panorama"),
            counts,
            0,
            0,
        )
        self.assertEqual(update.coverage, "gap")
        self.assertEqual(counts["motion_local"], 1)
        self.assertEqual(counts["timeouts"], 1)
        self.assertIsNotNone(scanner.activity.started_ms)
        backend.detect = detect
        self.assertEqual(
            (await scan(scanner, self.frame(2, level=16))).reason, "followup"
        )
        scanner.stop()
        self.assertIsNone(scanner.activity.started_ms)

    def test_minute_boundaries_keep_activity_until_quiet(self):
        from haven_camera.motion_trial import WindowReport
        from haven_camera.tracking import Association, Update

        reports = []
        summary = WindowReport(reports.append)
        matched = Association(Detection("person", 0.9, (0.2, 0.2, 0.4, 0.5)), "match")
        window = MotionWindow(Activity())
        stamp = self.frame(0).timestamp()
        for second in range(126):
            now = replace(stamp, observed_ms=second * 1000)
            self.assertTrue(window.observe(now, "local"))
            summary.observe(window, Update(now, "observed", (matched,), (), ()))
            self.assertEqual(window.segment, 1 + second // 60)
            self.assertEqual(window.started_ms, 0)
        self.assertEqual(window.counts["motion_windows"], 1)
        self.assertEqual(window.counts["motion_segments"], 3)
        self.assertEqual(summary.person_windows, 1)
        self.assertFalse(window.observe(replace(stamp, observed_ms=133000), "quiet"))
        summary.observe(window, Update(now, "quiet", (), (), ()))
        self.assertEqual(
            [
                (a["window"], a["samples"], a["end"])
                for a in (r["activity"] for r in reports)
            ],
            [(1, 60, "continued"), (1, 60, "continued"), (1, 6, "quiet")],
        )
        later = replace(stamp, observed_ms=135000)
        self.assertTrue(window.observe(later, "local"))
        summary.observe(window, Update(later, "empty", (), (), ()))
        self.assertEqual((summary.number, summary.person_windows), (2, 1))

    def test_legacy_settings_stable_and_bounds(self):
        self.assertNotIn("activity", Detector().model_dump())
        for bad in (
            {"motion": False, "activity": {}},
            {"layout": "tiles", "activity": {"focus": True}},
            {"activity": {"local_pixels": 0}},
            {"activity": {"quiet_ms": 99999}},
            {"activity": {"segment_s": 0}},
        ):
            with self.assertRaises(ValueError):
                Detector(**bad)


@unittest.skipUnless(
    DETECTION and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "opt-in synthetic RTSP and CPU model",
)
class MotionTrial(unittest.IsolatedAsyncioTestCase):
    async def test_motion_and_real_rewind_without_sensors_or_writers(self):
        from test_rtsp_visit import sequence

        from haven_camera.motion_trial import inputs, observe

        frames = sequence([None] * 15 + [148, 154, 160, 166, 172, 178] + [None] * 23)
        server = await asyncio.start_server(
            lambda r, w: play(r, w, frames, fps=5), "127.0.0.1", 0
        )
        async with server:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                for role in ["main", "sub"]:
                    (root / role).write_text(
                        f"rtsp://127.0.0.1:{server.sockets[0].getsockname()[1]}/{role}"
                    )
                config, streams = inputs(CONFIG, root)
            config.capture.pre_roll_s = 2
            backend = CpuDetector(Path(MODEL))
            reports = []
            async with Supervisor(streams) as source:
                self.assertTrue(
                    await observe(config, source, backend, 7, reports.append)
                )
                ring = source.buffers[config.camera.id, "main"].ring
                self.assertGreater(ring.span_ms, 2000)
            self.assertEqual(ring.size, 0)
        counts = reports[-1]["total"]
        self.assertGreater(counts.get("motion_windows", 0), 0, counts)
        self.assertGreater(counts.get("person_frames", 0), 0, counts)
        (row,) = [r["activity"] for r in reports if "activity" in r]
        self.assertLessEqual(row["first_candidate_ms"], row["first_match_ms"])
        self.assertEqual(row["person_frames"], counts["person_frames"])
        self.assertGreaterEqual(row["longest_person_run"], 1)
        self.assertGreaterEqual(reports[-2]["rewind"]["span_ms"], 2000)
        self.assertNotIn("rtsp://", str(reports))
