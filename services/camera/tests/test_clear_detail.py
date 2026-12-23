"""Masked generated video and recorded model outputs, with no matcher."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from test_clear_replay import MARGINS, MASKS, PLANE, Timeline, make_feeds
from test_clear_tracks import row

from haven_camera.domain import Detection
from haven_camera.video import Timestamp

EXTRAS = all(find_spec(n) for n in ("PIL", "numpy", "lap", "onnxruntime"))
if EXTRAS:
    from PIL import Image
    from test_detection import Recorded, deadline

    from haven_camera.benchmark import camera
    from haven_camera.clear_detail import DetailMotion, refine, square, tentative_type
    from haven_camera.clear_tracks import ClearTracks
    from haven_camera.detection import Scan, _merge
    from haven_camera.face_views import CroppedPicture
    from haven_camera.tracking import HISTORY, Tracker
    from haven_camera.tracking_replay import START, box


def profile(*objects, periodic=False):
    base = camera(motion=periodic, fraction=1.0)
    return replace(
        base,
        masks=MASKS,
        binding=base.binding.model_copy(update={"objects": list(objects)}),
    )


@unittest.skipUnless(EXTRAS, "requires detection extra")
class DetailTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.source = Timestamp(
            ("panorama", "main"), 1, 1, 100, START, START, 0, object()
        )

    def test_persistence_locality_exposure_and_rolling_call_limit(self):
        motion = DetailMotion(20)

        def change(i, x, level=0):
            image = Image.new("RGB", (640, 180), (level,) * 3)
            image.paste("white", (x, 40, x + 8, 56))
            return motion.select(image.tobytes(), image.size, i * 100)

        self.assertIsNone(change(0, 0))
        self.assertIsNone(change(1, 4))
        allowed = [i for i in range(2, 22) if change(i, i * 4)]
        self.assertEqual(allowed, [2, 3, 4, 5, 12, 13, 14, 15])
        self.assertIsNone(change(22, 84))
        self.assertIsNone(change(23, 88, 100))
        self.assertIsNone(change(24, 92, 100))
        self.assertIsNone(change(25, 92, 100))
        self.assertIsNone(change(26, 550, 100))
        self.assertIsNone(change(27, 554, 100))
        self.assertIsNotNone(change(28, 558, 100))
        self.assertEqual(square((0, 0), (7680, 2160)), (0, 0, 512, 512))
        self.assertEqual(square((1, 1), (7680, 2160)), (7168, 1648, 7680, 2160))

    def vote(self, *rows):
        tracker = Tracker("panorama", replay=True)
        for n, d in enumerate(rows):
            # Deliberately reorder packet IDs without reversing source time.
            source = replace(self.source, sequence=100 - n, observed_ms=n * 100)
            update = tracker.update(Scan(source, Recorded.manifest, "motion", 1, (d,)))
            (a,) = update.associations
            self.assertIsNone(a.identity_key)
        return tentative_type(a.track)

    def test_two_strong_times_same_segment_or_abstain(self):
        cat = replace(box(0.4, "animal", 0.8), animal_type="cat")
        car = replace(box(0.4, "vehicle"), vehicle_type="car")
        self.assertEqual(self.vote(cat, cat), "cat")
        self.assertEqual(self.vote(car, car), "car")
        for rows in (
            (cat,),
            (car, replace(car, score=0.799)),
            (cat, cat, replace(cat, animal_type="dog", score=0.65)),
            (car, replace(car, vehicle_type="truck"), car),
            (car, replace(car, vehicle_type=None), car),
            (replace(cat, animal_type="fox"),) * 2,
            (replace(car, vehicle_type="van"),) * 2,
            (cat, replace(cat, score=0.55), cat),
            (cat,) * (HISTORY + 1),
            (cat, replace(cat, box=(0.7, 0.2, 0.9, 0.8))),
        ):
            self.assertIsNone(self.vote(*rows))

    async def test_filter_project_and_merge_before_tracking(self):
        source = self.source
        region = (128, 0, 272, 144)
        picture = CroppedPicture(
            **vars(source),
            width=512,
            height=144,
            regions={region: bytes(144 * 144 * 3)},
        )
        cat = Detection("animal", 0.90, (0, 0.25, 1, 0.75), "cat")
        car = Detection("vehicle", 0.99, (0, 0.25, 1, 0.75), vehicle_type="car")
        backend = Recorded(
            (
                car,
                cat,
                replace(cat, label="person"),
                replace(cat, label="package"),
                replace(cat, score=0.49, box=(0.2, 0.2, 0.3, 0.3)),
                replace(cat, box=(0, 0, float("nan"), 1)),
            )
        )
        scan = Scan(source, backend.manifest, "quiet", 0, ())
        result = await refine(
            scan, picture, region, profile("animal"), backend, lambda: True, deadline()
        )
        expected = replace(cat, box=(0.25, 0.25, 272 / 512, 0.75))
        self.assertEqual(
            result, Scan(source, backend.manifest, "motion", 1, (expected,))
        )
        # A stronger row must not conceal a different subtype in another window.
        other = replace(expected, animal_type="dog", score=0.51)
        scan = replace(scan, reason="motion", calls=2, detections=(other,))
        result = await refine(
            scan,
            picture,
            region,
            profile("animal"),
            Recorded((cat,)),
            lambda: True,
            deadline(),
        )
        broad = replace(expected, animal_type=None)
        self.assertEqual(result.detections, (broad,))
        self.assertEqual(result.calls, 3)
        self.assertIsNone(self.vote(expected, broad, expected))
        self.assertEqual(
            _merge([cat, car], replay=True),
            (replace(car, vehicle_type=None), replace(cat, animal_type=None)),
        )

    async def test_detail_requires_one_clear_picture_and_one_producer(self):
        source = self.source
        region = (0, 0, 32, 32)
        picture = CroppedPicture(
            **vars(source), width=512, height=144, regions={region: bytes(32 * 32 * 3)}
        )
        backend = Recorded()
        scan = Scan(source, backend.manifest, "quiet", 0, ())
        for stamp in (
            replace(source, sequence=2),
            replace(source, session=object()),
            replace(source, stream=("panorama", "sub")),
        ):
            with self.assertRaises(ValueError):
                await refine(
                    replace(scan, source=stamp),
                    picture,
                    region,
                    profile("animal"),
                    backend,
                    lambda: True,
                    deadline(),
                )
        self.assertFalse(backend.inputs)
        with self.assertRaises(ValueError):
            await refine(
                replace(scan, producer=replace(scan.producer, adapter_id="other")),
                picture,
                region,
                profile("animal"),
                backend,
                lambda: True,
                deadline(),
            )


def moving(frame, tick):
    y = frame.planes[0]
    if 5 <= tick <= 15:
        for r in range(45, 95):
            offset = r * y.line_size + 55 + (tick - 5) * 6
            memoryview(y)[offset : offset + 40] = bytes([220]) * 40


@unittest.skipUnless(EXTRAS and find_spec("av"), "requires video and detection extras")
class ExchangeTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name), moving)

    def open(self, codec, backend, *objects, periodic=False):
        clock = Timeline(*self.feeds[codec])
        trigger = clock.until(1000)
        with patch("haven_camera.ingest._now", return_value=clock.now):
            tracks = ClearTracks(
                clock.capture,
                PLANE,
                trigger,
                profile(*objects, periodic=periodic),
                backend,
                detail=True,
                **MARGINS,
            )
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        return clock, tracks

    async def test_native_only_keeps_mask_time_and_class_without_face_requests(self):
        for codec in self.feeds:
            detector = Recorded()
            crops = []

            async def respond(image, deadline, crops=crops):
                if image.getpixel((0, 0))[0] == 114:  # Letterboxed preview.
                    return ()
                crops.append(image)
                return (
                    Detection(
                        "vehicle", 0.95, (0.25, 0.25, 0.75, 0.75), vehicle_type="bus"
                    ),
                    row(0.5, "animal"),
                    row(0.5, "person"),
                )

            detector.detect = respond
            clock, tracks = self.open(codec, detector, "vehicle", "person")
            frames = []
            self.assertFalse((await tracks.read(frames.append)).gaps)
            self.assertTrue(tracks.complete)
            self.assertEqual(tracks.counts["crops"], 0)
            self.assertEqual(tracks.counts["detail_calls"], 4)
            self.assertEqual(tracks.counts["detail_bytes"], 4 * 144 * 144 * 3)
            self.assertEqual(len(crops), 4)
            self.assertEqual(crops[0].getpixel((0, 0)), (0, 0, 0))
            self.assertGreater(crops[0].getpixel((50, 45))[0], 100)
            selected = [f for f in frames if f.detail_region]
            self.assertEqual(
                [f.scan.source.observed_ms - clock.start for f in selected],
                [700, 800, 900, 1000],
            )
            for f in selected:
                (a,) = f.update.associations
                self.assertEqual(a.detection.label, "vehicle")
                self.assertIsNone(a.identity_key)
                self.assertEqual(f.scan.source, a.track.last.source)
                self.assertFalse(f.views)
            self.assertEqual(
                tentative_type(selected[-1].update.associations[0].track), "bus"
            )

    async def test_person_priority_and_no_object_search_when_filtered(self):
        for objects, batch in ((("person",), ()), (("person", "animal"), (row(0.5),))):
            detector = Recorded(*([batch] * 14))
            _, tracks = self.open("h264", detector, *objects)
            frames = []
            self.assertFalse((await tracks.read(frames.append)).gaps)
            self.assertEqual(tracks.counts["detail_calls"], 0)
            self.assertEqual(len(detector.inputs), 14)
            self.assertEqual(sum(len(f.views) for f in frames), 13 if batch else 0)

    async def test_reset_or_timeout_during_extra_call_discards_sample(self):
        for reason in ("scan_timeout", "reset"):
            detector = Recorded()
            clock, tracks = self.open("hevc", detector, "animal")

            async def fail(image, deadline, clock=clock, reason=reason):
                if image.getpixel((0, 0))[0] != 114:
                    if reason == "reset":
                        clock.main.reset("stall", clock.now)
                    else:
                        raise asyncio.TimeoutError
                return ()

            detector.detect = fail
            frames = []
            chunk = await tracks.read(frames.append)
            self.assertEqual(chunk.gaps[0].reason, reason)
            self.assertEqual(len(frames), 2)
            self.assertFalse(tracks.complete)
            self.assertFalse(clock.capture._jobs)
            self.assertIsNone(await tracks.read(self.fail))

    async def test_crop_only_miss_cannot_break_a_quiet_person_track(self):
        detector = Recorded((row(0.5),), (row(0.5),))
        clock, tracks = self.open("h264", detector, "animal", "person", periodic=True)
        frames = []
        self.assertFalse((await tracks.read(frames.append)).gaps)
        self.assertEqual(len(detector.inputs), 2)
        self.assertEqual(tracks.counts["detail_calls"], 0)
        self.assertEqual(
            [v.source.observed_ms - clock.start for f in frames for v in f.views],
            [1500],
        )
