"""Only generated pixels, known boxes and an optional checksum-pinned local model."""

import asyncio
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from haven_camera.domain import Detection, Manifest
from haven_camera.settings import Region

DETECTION = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime"))
MODEL = os.environ.get("HAVEN_CAMERA_TEST_MODEL")
if DETECTION:
    import numpy as np
    from PIL import Image

    from haven_camera.benchmark import Counts, camera, compare, score
    from haven_camera.cpu import CpuDetector, _decode
    from haven_camera.detection import Scan, Scanner, StaleFrame, _windows
    from haven_camera.panorama import scene
    from haven_camera.video import Sample


class Recorded:
    size = 90
    manifest = Manifest("fixture", 1, ("person", "animal", "vehicle"), "rgb", "test")

    def __init__(self, *batches):
        self.batches = iter(batches)
        self.inputs = []

    def healthy(self):
        return True

    async def detect(self, image, deadline):
        self.inputs.append(image)
        return next(self.batches, ())


def deadline():
    return asyncio.get_running_loop().time() + 2


async def scan(scanner, video, current=lambda _: True):
    return await scanner.scan(video, current=current, deadline=deadline())


@unittest.skipUnless(DETECTION, "requires detection extra")
class CameraScans(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.session = object()

    def frame(self, index, brightness=0):
        frame, _ = scene(index, self.session)
        h = frame.sample.header.model_copy(
            update={"width": 160, "height": 90, "size": 160 * 90 * 3}
        )
        return replace(frame, sample=Sample(h, b"codec", bytes([brightness]) * h.size))

    async def test_seam_keeps_best_box_and_independent_objects(self):
        # 160 wide frame gives two 90px crops at x=0 and x=70.
        left = (74 / 90, 10 / 90, 86 / 90, 70 / 90)
        right = (4 / 90, 10 / 90, 16 / 90, 70 / 90)
        backend = Recorded(
            (Detection("person", 0.6, left), Detection("vehicle", 0.8, left)),
            (
                Detection("person", 0.9, right),
                Detection("animal", 0.5, right),
                Detection("person", 1, (0.7, 0.1, 0.8, 0.7)),
            ),
        )
        scanner = Scanner(camera(layout="tiles"), backend)
        result = await scan(scanner, self.frame(0))
        self.assertEqual(result.calls, 2)
        self.assertEqual(
            [(d.label, d.score) for d in result.detections],
            [("person", 1), ("person", 0.9), ("vehicle", 0.8), ("animal", 0.5)],
        )
        self.assertEqual(
            result.detections[1].box, (74 / 160, 10 / 90, 86 / 160, 70 / 90)
        )
        self.assertEqual(result.source.session, self.session)
        self.assertFalse(hasattr(result.source, "sample"))

    def test_portrait_odd_padding_and_clipping(self):
        (window,) = _windows(Image.new("RGB", (15, 30)), 90, False)
        # 45 columns of content after 22 columns of left padding.
        self.assertIsNone(window.project(Detection("person", 1, (0, 0, 0.2, 1))))
        self.assertEqual(
            window.project(Detection("person", 1, (0, 0.1, 0.55, 1.2))).box,
            (0, 0.1, (0.55 * 90 - 22) / 45, 1),
        )

    async def test_reject_unknown_low_score_nonfinite_and_empty_boxes(self):
        full = (0, 0, 1, 1)
        rows = (
            Detection("smoke", 1, full),
            Detection("package", 1, full),
            Detection("animal", 1, full),
            Detection("vehicle", 0.49, full),
            Detection("person", float("nan"), full),
            Detection("person", 1, (0, 0, float("inf"), 1)),
            Detection("person", 1, (0.5, 0, 0.5, 1)),
            Detection("person", 1, (0, 0, 1, 0.1)),
            Detection("person", 0.5, full),
        )
        profile = camera()
        profile.binding.objects.remove("animal")
        result = await scan(Scanner(profile, Recorded(rows)), self.frame(0))
        self.assertEqual(result.detections, (rows[-1],))

    async def test_repeats_only_compare_adjacent_masked_samples_in_one_epoch(self):
        mask = Region(polygon=[[0, 0], [0.25, 0], [0.25, 1], [0, 1]])
        scanner = Scanner(replace(camera(), masks=(mask,)), Recorded())
        first = self.frame(0)
        self.assertFalse((await scan(scanner, first)).repeated)
        frame = self.frame(1)
        sample = replace(frame.sample, data=b"abc" + frame.sample.data[3:])
        self.assertTrue((await scan(scanner, replace(frame, sample=sample))).repeated)
        self.assertFalse((await scan(scanner, self.frame(2, 1))).repeated)
        self.assertFalse(
            (await scan(scanner, replace(self.frame(3, 1), epoch=2))).repeated
        )
        scanner.stop()
        self.assertIsNone(scanner._fingerprint)

    async def test_masks_before_motion_and_inference(self):
        profile = camera(layout="tiles")
        left = Region(polygon=[[0, 0], [0.25, 0], [0.25, 1], [0, 1]])
        right = Region(polygon=[[0.75, 0], [1, 0], [1, 1], [0.75, 1]])
        backend = Recorded()
        scanner = Scanner(replace(profile, masks=(left, right)), backend)
        await scan(scanner, self.frame(0, 255))
        self.assertEqual(backend.inputs[0].getbbox(), (41, 0, 90, 90))
        self.assertEqual(backend.inputs[1].getbbox(), (0, 0, 50, 90))
        frame = self.frame(1)
        data = (bytes(40 * 3) + b"\xff" * 80 * 3 + bytes(40 * 3)) * 90
        frame = replace(frame, sample=replace(frame.sample, data=data))
        result = await scan(scanner, frame)
        self.assertEqual((result.calls, result.reason), (0, "quiet"))

    async def test_motion_against_last_scan_and_periodic_clock(self):
        scanner = Scanner(camera(), Recorded())
        # Small changes accumulate. Motion at 800ms must not postpone the 1s scan.
        results = [
            await scan(scanner, self.frame(i, level))
            for i, level in enumerate([0, 10, 20, 20, 42, 42, 42])
        ]
        self.assertEqual(
            [r.reason for r in results],
            ["initial", "quiet", "motion", "quiet", "motion", "periodic", "quiet"],
        )
        self.assertEqual([r.calls for r in results], [1, 0, 1, 0, 1, 1, 0])
        reset = replace(self.frame(7, 42), epoch=2)
        self.assertEqual((await scan(scanner, reset)).reason, "initial")
        for stale in [
            reset,
            self.frame(8),
            replace(reset, sequence=9, observed_ms=5),
            replace(reset, sequence=9, session=object()),
        ]:
            with self.assertRaises(StaleFrame):
                await scan(scanner, stale)

    async def test_subthreshold_arrival_is_recovered_while_stationary(self):
        person = Detection("person", 0.9, (0.1, 0.4, 0.2, 0.6))
        scanner = Scanner(camera(periodic_ms=400), Recorded((), (person,)))
        await scan(scanner, self.frame(0))
        # A 6x10 arrival changes less than 0.5% of this 160x90 picture.
        pixels = Image.new("RGB", (160, 90))
        pixels.paste("white", (20, 36, 26, 46))
        results = []
        for index in (1, 2):
            frame = self.frame(index)
            sample = replace(frame.sample, data=pixels.tobytes())
            results.append(await scan(scanner, replace(frame, sample=sample)))
        quiet, periodic = results
        self.assertEqual((quiet.calls, quiet.detections), (0, ()))
        self.assertEqual((periodic.reason, periodic.calls), ("periodic", 1))
        self.assertEqual(periodic.detections[0].label, "person")

    async def test_reject_wrong_camera_role_disabled_and_backend(self):
        profile = camera()
        with self.assertRaises(ValueError):
            Scanner(camera(preferred="cpu"), Recorded())
        scanner = Scanner(profile, Recorded())
        for key in [("elsewhere", "sub"), ("panorama", "main")]:
            with self.assertRaises(ValueError):
                await scan(scanner, replace(self.frame(1), stream=key))
        profile.camera.enabled = False
        with self.assertRaises(ValueError):
            Scanner(profile, Recorded())

    async def test_invalidation_during_and_after_tiles_discards_entire_scan(self):
        for fail_at in [0, 1, 2]:
            backend = Recorded()
            scanner = Scanner(camera(layout="tiles"), backend)
            with self.assertRaises(StaleFrame):
                await scan(
                    scanner,
                    self.frame(1),
                    lambda _, b=backend, n=fail_at: len(b.inputs) < n,
                )
            self.assertEqual(len(backend.inputs), fail_at)
            self.assertEqual((await scan(scanner, self.frame(1))).reason, "initial")

    async def test_timeout_cancellation_stop_and_restart(self):
        backend = Recorded()
        scanner = Scanner(camera(), backend)
        frame = self.frame(0)
        entered = asyncio.Event()

        async def stall(image, end):
            entered.set()
            await asyncio.Event().wait()

        with patch.object(backend, "detect", stall):
            with self.assertRaises(asyncio.TimeoutError):
                await scanner.scan(
                    frame,
                    current=lambda _: True,
                    deadline=asyncio.get_running_loop().time() + 0.1,
                )
            entered.clear()
            task = asyncio.create_task(scan(scanner, frame))
            await asyncio.wait_for(entered.wait(), 1)
            with self.assertRaisesRegex(RuntimeError, "busy"):
                await scan(scanner, frame)
            scanner.stop()
            with self.assertRaises(asyncio.CancelledError):
                await task
        with self.assertRaises(StaleFrame):
            await scan(scanner, frame)
        self.assertEqual(
            (await scan(Scanner(camera(), backend), frame)).reason, "initial"
        )

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    async def test_decoded_substream_scan(self):
        import av

        from haven_camera.ingest import Supervisor
        from haven_camera.video import Stream

        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "demo.mkv"
            with av.open(str(path), "w") as output:
                stream = output.add_stream("libx264", rate=5)
                stream.width, stream.height = 160, 90
                frame = av.VideoFrame.from_image(Image.new("RGB", (160, 90), "white"))
                for packet in stream.encode(frame) + stream.encode(None):
                    output.mux(packet)
            stream = Stream(camera="panorama", role="sub", source=path)
            backend = Recorded()
            async with Supervisor([stream]) as capture:
                sub = await asyncio.wait_for(capture.next(), 5)
                result = await scan(Scanner(camera(), backend), sub, capture.current)
                self.assertEqual(result.source.sequence, sub.sequence)
                self.assertGreater(backend.inputs[0].getpixel((45, 45))[0], 240)
                await capture.stop("panorama")
                with self.assertRaises(StaleFrame):
                    await scan(Scanner(camera(), backend), sub, capture.current)


@unittest.skipUnless(DETECTION, "requires detection extra")
class CpuTests(unittest.IsolatedAsyncioTestCase):
    def test_model_pin_checked_before_session(self):
        with patch("haven_camera.cpu.ort.InferenceSession") as create:
            with self.assertRaisesRegex(ValueError, "checksum"):
                CpuDetector(Path(__file__))
            create.assert_not_called()

    def test_coco_ids_axis_order_and_counts(self):
        classes = np.zeros((1, 100))
        classes[0, :11] = [1, 18, 2, 3, 4, 6, 8, 5, 300, 1.5, 1]
        scores = np.ones((1, 100))
        boxes = np.zeros((1, 100, 4))
        boxes[0, 0] = (0.1, 0.3, 0.7, 0.6)
        rows = _decode(boxes, classes, scores, np.array([10]))
        self.assertEqual(
            [r.label for r in rows],
            ["person", "animal"] + ["vehicle"] * 5,
        )
        self.assertEqual(
            [r.vehicle_type for r in rows],
            [None, None, "bicycle", "car", "motorcycle", "bus", "truck"],
        )
        self.assertEqual(rows[1].animal_type, "dog")
        self.assertEqual(rows[0].box, (0.3, 0.1, 0.6, 0.7))
        for bad in (101, 0.5, -1, float("nan")):
            with self.assertRaises(ValueError):
                _decode(boxes, classes, scores, np.array([bad]))

    async def test_native_call_keeps_slot_until_cancel_drains(self):
        path = Path(__file__)
        with (
            patch(
                "haven_camera.cpu.MODEL_SHA256", sha256(path.read_bytes()).hexdigest()
            ),
            patch("haven_camera.cpu.ort.InferenceSession") as create,
        ):
            backend = CpuDetector(path)
        release = threading.Event()
        started = asyncio.Event()
        loop = asyncio.get_running_loop()
        options = []

        def block(names, inputs, run_options):
            options.append(run_options)
            loop.call_soon_threadsafe(started.set)
            release.wait(2)
            raise RuntimeError("private native error")

        create.return_value.run.side_effect = block
        image = Image.new("RGB", (300, 300))
        task = asyncio.create_task(backend.detect(image, deadline()))
        try:
            await asyncio.wait_for(started.wait(), 1)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertTrue(options[0].terminate)
            with self.assertRaisesRegex(RuntimeError, "unavailable"):
                await backend.detect(image, deadline())
        finally:
            release.set()
        for _ in range(100):
            if not backend._busy:
                break
            await asyncio.sleep(0.01)
        self.assertFalse(backend._busy)
        self.assertTrue(backend.healthy())
        with self.assertRaisesRegex(RuntimeError, "^CPU detection failed$"):
            await backend.detect(image, deadline())
        self.assertFalse(backend.healthy())

    def test_count_one_to_one_by_class_and_overlap(self):
        frame, truth = scene(16, object())
        first = truth[0]
        counts = {
            label: Counts() for label in ("person", "animal", "vehicle", "package")
        }
        rows = (
            first,
            first,
            replace(first, label="vehicle"),
            replace(first, box=(0, 0, 0.1, 0.1)),
        )
        score(counts, truth, Scan(frame, CpuDetector.manifest, "always", 1, rows))
        self.assertEqual(
            counts["person"], Counts(expected=2, hits=1, missed=1, false_positives=2)
        )
        self.assertEqual(
            counts["vehicle"], Counts(expected=1, missed=1, false_positives=1)
        )
        self.assertEqual(counts["animal"], Counts(expected=1, missed=1))

    @unittest.skipUnless(MODEL, "requires HAVEN_CAMERA_TEST_MODEL")
    async def test_actual_model_motion_and_box_comparison(self):
        backend = await asyncio.to_thread(CpuDetector, Path(MODEL))
        report = await compare(backend)
        runs = report["runs"]
        self.assertEqual([r["calls"] for r in runs], [24, 10, 13, 48, 20, 26])
        for run in runs:
            self.assertGreater(run["frames_per_s"], 0)
            self.assertEqual(run["classes"]["package"]["unsupported"], 4)
            for row in run["classes"].values():
                self.assertEqual(
                    row["expected"],
                    sum(row[k] for k in ("hits", "missed", "skipped", "unsupported")),
                )
        for label in ("person", "animal", "vehicle"):
            self.assertGreater(runs[3]["classes"][label]["hits"], 0)
        self.assertGreater(
            runs[3]["classes"]["person"]["hits"], runs[0]["classes"]["person"]["hits"]
        )
        self.assertEqual(runs[5]["reasons"]["periodic"], 4)
        self.assertGreater(
            runs[5]["classes"]["person"]["hits"], runs[4]["classes"]["person"]["hits"]
        )
