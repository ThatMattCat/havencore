"""Synthetic pipes, device failures and fair dispatch. Never open a USB device."""

import asyncio
import json
import os
import sys
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from haven_camera import edgetpu as wire
from haven_camera.domain import Detection

DETECTION = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime"))
if DETECTION:
    import numpy as np
    from PIL import Image

    from haven_camera.benchmark import camera
    from haven_camera.coral import CoralPool, CoverageGap
    from haven_camera.cpu import CpuDetector, _decode
    from haven_camera.detection import Scanner, StaleFrame
    from haven_camera.panorama import scene
    from haven_camera.tflite import TfliteDetector, WorkerError, _start, tflite


def deadline():
    return asyncio.get_running_loop().time() + 2


class Pipe:
    """A single worker's stdin, stdout and lifetime."""

    def __init__(self, *responses):
        self.stdin = self
        self.stdout = asyncio.StreamReader()
        self.returncode = None
        self.responses = iter(responses)
        self.writes = []
        self.started = asyncio.Event()

    def write(self, data):
        self.writes.append(data)
        self.started.set()
        response = next(self.responses, None)
        if response is not None:
            self.stdout.feed_data(response)
            if not response:
                self.stdout.feed_eof()

    async def drain(self):
        pass


def reply(sequence, *labels):
    return wire.REPLY.pack(sequence, len(labels)) + b"".join(
        wire.ROW.pack(label, 0.75, 0.25, 0.125, 0.75, 0.5) for label in labels
    )


class RuntimeTests(unittest.TestCase):
    def test_unpinned_interpreter_and_packages_stop_before_native_import(self):
        spec = wire.runtime(True)
        installed = {"numpy": spec["numpy"], "tflite-runtime": spec["tflite-runtime"]}
        for key in ("python", *installed):
            with (
                self.subTest(key=key),
                patch.object(sys, "version_info", (3, 9, 23)),
                patch.object(wire, "version", side_effect=installed.__getitem__),
                patch.dict(sys.modules, {"tflite_runtime": None}),
                self.assertRaisesRegex(ValueError, "^runtime$"),
            ):
                wire.check_runtime({**spec, key: "other"})

    def test_nonstandard_library_rejected_before_loading(self):
        spec = {**wire.runtime(True), "delegate": __file__}
        with (
            patch.object(sys, "version_info", (3, 9, 23)),
            patch.object(wire, "version", side_effect=spec.__getitem__),
            patch.dict(
                sys.modules, {"tflite_runtime": SimpleNamespace(interpreter=None)}
            ),
            patch("ctypes.CDLL", side_effect=AssertionError),
            self.assertRaisesRegex(ValueError, "^delegate$"),
        ):
            wire.check_runtime(spec)


@unittest.skipUnless(DETECTION, "requires detection extra")
class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_mismatched_protocol_device_model_and_runtime(self):
        for key in (
            "protocol",
            "device",
            "model_sha256",
            "python",
            "tflite-runtime",
            "numpy",
            "delegate_sha256",
            "runtime_version",
        ):
            spec = {**wire.runtime(True), key: "other"}
            pipe = Pipe(json.dumps(spec).encode() + b"\n")
            with self.assertRaisesRegex(WorkerError, "^runtime_mismatch$"):
                await _start(pipe, Path("private.tflite"), True)

    async def test_child_refuses_unpinned_bytes_before_native_import(self):
        with self.assertRaisesRegex(WorkerError, "^model_error$"):
            async with tflite(Path(sys.executable), Path(__file__)):
                self.fail("child accepted a non-model")

    async def test_pixel_bounds_labels_and_axes(self):
        # The same sparse COCO classes enter the two adapters one ID apart.
        categories = [1, 2, 3, 4, 6, 8, *range(16, 26), 5, 26, 1000]
        pipe = Pipe(reply(1, *(k - 1 for k in categories)), reply(2))
        backend = TfliteDetector(pipe, True)
        self.assertEqual(backend.manifest.model_checksum, wire.EDGE_SHA)
        self.assertEqual(backend.manifest.fallback, "cpu")
        with self.assertRaises(ValueError):
            await backend.detect(Image.new("L", (300, 300)), deadline())
        image = Image.new("RGB", (300, 300), (10, 11, 12))
        rows = await backend.detect(image, deadline())
        self.assertEqual(pipe.writes, [wire.REQUEST.pack(1) + image.tobytes()])
        classes = np.zeros((1, 100))
        classes[0, : len(categories)] = categories
        boxes = np.tile([0.25, 0.125, 0.75, 0.5], (1, 100, 1))
        cpu = _decode(
            boxes, classes, np.full_like(classes, 0.75), np.array([len(categories)])
        )
        self.assertEqual(rows, cpu)
        self.assertEqual(
            [row.label for row in rows], ["person"] + ["vehicle"] * 5 + ["animal"] * 10
        )
        self.assertEqual(
            [r.vehicle_type for r in rows[1:6]],
            ["bicycle", "car", "motorcycle", "bus", "truck"],
        )
        self.assertEqual(
            (rows[6].animal_type, rows[-1].animal_type), ("bird", "giraffe")
        )
        self.assertEqual(rows[0].box, (0.125, 0.25, 0.5, 0.75))
        self.assertEqual(await backend.detect(image, deadline()), ())

    async def test_corrupt_or_late_replies_poison_pipe(self):
        image = Image.new("RGB", (300, 300))
        for bad in (
            reply(2),
            wire.REPLY.pack(1, 21),
            reply(1, 1.5),
            reply(1, float("nan")),
            b"",
        ):
            pipe = Pipe(bad, reply(1))
            backend = TfliteDetector(pipe, True)
            with self.assertRaises(WorkerError):
                await backend.detect(image, deadline())
            self.assertFalse(backend.healthy())
            with self.assertRaises(WorkerError):
                await backend.detect(image, deadline())
            self.assertEqual(len(pipe.writes), 1)


class Cpu:
    size = wire.SIZE

    def __init__(self):
        self.manifest = CpuDetector.manifest
        self.calls = []
        self.ready = True

    def healthy(self):
        return self.ready

    async def detect(self, image, end):
        self.calls.append(image.tobytes())
        return (Detection("animal", 0.9, (0.1, 0.4, 0.3, 0.6)),)


@unittest.skipUnless(DETECTION, "requires detection extra")
class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.clock = 0
        self.session = object()
        self.cpu = Cpu()
        self.devices = []
        self.closed = []

        @asynccontextmanager
        async def open_worker(python, model):
            device = self.devices.pop(0)
            if device is None:
                raise WorkerError("initialization_failed")
            try:
                yield TfliteDetector(device, True)
            finally:
                self.closed.append(device)
                device.returncode = -9

        mock = patch("haven_camera.coral.tflite", open_worker)
        mock.start()
        self.addCleanup(mock.stop)
        self.pool = CoralPool(
            ["panorama", "b", "c"],
            Path("python"),
            Path("ssd"),
            self.cpu,
            clock=lambda: self.clock,
            monitor=True,
        )

    async def scan(self, scanner, index, *, epoch=1, current=lambda _: True):
        frame, _ = scene(index, self.session)
        return await scanner.scan(
            replace(frame, epoch=epoch), current=current, deadline=deadline()
        )

    def submit(self, name, value, *, fresh=lambda: True):
        frame, _ = scene(0, self.session)
        image = Image.new("RGB", (300, 300), (value, 0, 0))
        return self.pool.detect_frame(
            replace(frame, stream=(name, "sub")), (image,), fresh, deadline()
        )

    @unittest.skipUnless(find_spec("lap"), "requires tracking dependency")
    async def test_tracking_preserves_source_across_switch_gap_and_recovery(self):
        from haven_camera.tracking import Tracker

        self.devices = [Pipe(reply(1, 0), b""), Pipe(reply(1, 0))]
        profile = camera(preferred="coral_usb", motion=False)
        cpu_rows = (Detection("person", 0.9, (0.125, 0.25, 0.5, 0.75)),)
        tracker = Tracker("panorama")
        async with self.pool as pool:
            scanner = Scanner(profile, pool)
            with patch.object(self.cpu, "detect", return_value=cpu_rows):
                start = tracker.update(await self.scan(scanner, 0))
                cpu = tracker.update(await self.scan(scanner, 1))
                self.assertIsNotNone(cpu.associations[0].identity_key)
                with self.assertRaisesRegex(CoverageGap, "rate_limited"):
                    await self.scan(scanner, 2)
                frame, _ = scene(2, self.session)
                gap = tracker.gap(frame)
                self.assertFalse(hasattr(gap.source, "sample"))
                self.assertEqual(gap.tracks[0].misses, 0)
                self.clock = 1
                resumed = tracker.update(await self.scan(scanner, 3))
                self.assertIsNone(resumed.associations[0].identity_key)
                usb = tracker.update(await self.scan(scanner, 4))
            scanner.stop()
        (track,) = usb.tracks
        self.assertEqual(track.track_id, start.tracks[0].track_id)
        self.assertEqual([s.source.sequence for s in track.trail], [1, 2, 4, 5])
        self.assertEqual(
            [s.producer.adapter_id for s in track.trail],
            ["coral_usb", "cpu", "cpu", "coral_usb"],
        )
        self.assertIsNotNone(usb.associations[0].identity_key)
        self.assertNotEqual(
            usb.associations[0].identity_key, cpu.associations[0].identity_key
        )

    async def test_unplug_on_second_tile_replays_both_on_cpu_then_recovers(self):
        first = Pipe(reply(1, 0), b"")
        second = Pipe(reply(1, 0), reply(2, 1))
        self.devices = [first, second]
        profile = camera(preferred="coral_usb", layout="tiles", motion=False)
        async with self.pool as pool:
            scanner = Scanner(profile, pool)
            result = await self.scan(scanner, 0)
            self.assertEqual((pool.active, pool.reason), ("cpu", "worker_lost"))
            self.assertEqual(self.closed, [first])
            self.assertEqual(result.producer, self.cpu.manifest)
            self.assertEqual(
                [row.label for row in result.detections], ["animal", "animal"]
            )
            self.assertEqual(
                self.cpu.calls, [buf[wire.REQUEST.size :] for buf in first.writes]
            )
            with self.assertRaisesRegex(CoverageGap, "rate_limited"):
                await self.scan(scanner, 1)
            self.assertEqual((await self.scan(scanner, 2)).producer.adapter_id, "cpu")
            self.assertEqual((await self.scan(scanner, 3, epoch=2)).reason, "initial")
            self.assertEqual(pool.counts["starts"], 1)
            self.clock = 1
            self.assertEqual(
                (await self.scan(scanner, 5, epoch=2)).producer.adapter_id, "cpu"
            )
            result = await self.scan(scanner, 6, epoch=2)
            self.assertEqual((pool.active, pool.reason), ("coral_usb", None))
            self.assertEqual(result.producer, pool.manifest)
            self.assertEqual(result.source.sequence, 7)
            self.assertEqual(pool.counts["starts"], 2)
            self.assertEqual(pool.counts["coral_frames"], 1)
            stats = pool.load.read()["cameras"]["panorama"]
            self.assertEqual(stats["coral_calls"], 4)  # Includes the failed pair.
            self.assertEqual(stats["cpu_calls"], 8)
            self.assertEqual(stats["fallback_scans"], 4)
            self.assertEqual(stats["wait_ms"]["samples"], 6)
        self.assertEqual(self.closed, [first, second])
        self.assertEqual(pool.active, "closed")

    async def test_timeout_fallback_and_stale_after_failure(self):
        for stale in (False, True):
            hung = Pipe()
            self.devices = [hung]
            self.cpu.calls.clear()
            async with self.pool as pool:
                scanner = Scanner(camera(preferred="coral_usb"), pool)
                if stale:
                    with self.assertRaises(StaleFrame):
                        await self.scan(
                            scanner, 0, current=lambda _, p=hung: not p.writes
                        )
                    self.assertFalse(self.cpu.calls)
                else:
                    self.assertEqual(
                        (await self.scan(scanner, 0)).producer.adapter_id, "cpu"
                    )
                self.assertEqual(pool.reason, "timeout")
                self.assertIn(hung, self.closed)

    async def test_cancel_active_and_queued_no_late_delivery(self):
        hung = Pipe()
        self.devices = [hung]
        async with self.pool as pool:
            scanner = Scanner(camera(preferred="coral_usb"), pool)
            active = asyncio.create_task(self.scan(scanner, 0))
            await asyncio.wait_for(hung.started.wait(), 1)
            queued = asyncio.create_task(self.submit("b", 2))
            await asyncio.sleep(0)
            self.clock = 0.012
            queued.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await queued
            scanner.stop()
            with self.assertRaises(asyncio.CancelledError):
                await active
            self.assertEqual((pool.active, pool.reason), ("cpu", "cancelled"))
            self.assertFalse(self.cpu.calls)
            self.assertEqual(len(hung.writes), 1)
            load = pool.load.read()
            self.assertEqual(load["outstanding"]["current"], 0)
            self.assertEqual(load["outstanding"]["overlap_ms"], 12)
            self.assertEqual(load["cameras"]["b"]["wait_ms"]["max"], 12)
            self.assertEqual(load["cameras"]["b"]["coral_calls"], 0)
            self.assertEqual((await self.submit("b", 3)).producer.adapter_id, "cpu")

    async def test_one_slot_per_camera_fifo_under_flood_and_expiry(self):
        device = Pipe(None, reply(2), reply(3), reply(4))
        self.devices = [device]
        async with self.pool as pool:
            first = asyncio.create_task(self.submit("panorama", 1))
            await asyncio.wait_for(device.started.wait(), 1)
            self.assertTrue(pool.healthy())
            b = asyncio.create_task(self.submit("b", 2))
            c = asyncio.create_task(self.submit("c", 3))
            await asyncio.sleep(0)
            for _ in range(12):
                with self.assertRaisesRegex(CoverageGap, "busy"):
                    await self.submit("panorama", 99)
            with self.assertRaises(ValueError):
                await self.submit("d", 4)
            self.clock = 0.025
            device.stdout.feed_data(reply(1))
            await first
            await asyncio.gather(self.submit("panorama", 4), b, c)
            self.assertEqual(
                [buf[wire.REQUEST.size] for buf in device.writes], [1, 2, 3, 4]
            )
            self.assertEqual(pool.counts["busy"], 12)
            load = pool.load.read()
            self.assertEqual(load["outstanding"]["peak"], 3)
            self.assertEqual(load["outstanding"]["bands"]["three_plus"]["ms"], 25)
            self.assertEqual(load["motion"]["overlaps"], 0)
            self.assertEqual(load["cameras"]["panorama"]["wait_ms"]["samples"], 2)
            for name in ("b", "c"):
                self.assertEqual(load["cameras"][name]["wait_ms"]["mean"], 25)
                self.assertEqual(load["cameras"][name]["coral_calls"], 1)
            with self.assertRaises(StaleFrame):
                await self.submit("c", 5, fresh=lambda: False)
            self.assertEqual(len(device.writes), 4)

    async def test_queue_deadline_does_not_interrupt_another_camera(self):
        device = Pipe(None, reply(2))
        self.devices = [device]
        frame, _ = scene(0, self.session)
        async with self.pool as pool:
            scanner = Scanner(camera(preferred="coral_usb"), pool)
            first = asyncio.create_task(self.submit("b", 1))
            await asyncio.wait_for(device.started.wait(), 1)
            with self.assertRaises(asyncio.TimeoutError):
                await scanner.scan(
                    frame,
                    current=lambda _: True,
                    deadline=asyncio.get_running_loop().time() + 0.05,
                )
            device.stdout.feed_data(reply(1))
            self.assertEqual((await first).producer, pool.manifest)
            self.assertEqual((await self.scan(scanner, 0)).reason, "initial")
            self.assertTrue(pool.healthy())
            self.assertEqual(len(device.writes), 2)

    async def test_three_scanners_share_cpu_cadence_during_slow_reinitialization(self):
        self.devices = [None]
        ready = asyncio.Event()

        @asynccontextmanager
        async def reconnect(*args):
            await ready.wait()
            yield TfliteDetector(Pipe(*(reply(i) for i in range(1, 7))), True)

        async with self.pool as pool:
            scanners = {}
            for name in ("panorama", "b", "c"):
                profile = camera(preferred="coral_usb", layout="tiles", motion=False)
                profile.camera.id = name
                scanners[name] = Scanner(profile, pool)

            async def group(index):
                frame, _ = scene(index, self.session)
                return await asyncio.gather(
                    *(
                        scanner.scan(
                            replace(frame, stream=(name, "sub")),
                            current=lambda _: True,
                            deadline=deadline(),
                        )
                        for name, scanner in scanners.items()
                    ),
                    return_exceptions=True,
                )

            with patch("haven_camera.coral.tflite", reconnect):
                self.clock = 1
                try:
                    for index in range(6):
                        results = await group(index)
                        if index % 2:
                            self.assertTrue(
                                all(isinstance(x, CoverageGap) for x in results)
                            )
                        else:
                            self.assertEqual(
                                [x.producer.adapter_id for x in results], ["cpu"] * 3
                            )
                    self.assertEqual(pool.counts["starts"], 2)
                    self.assertEqual(pool.counts["rate_limited"], 9)
                    self.assertEqual(len(self.cpu.calls), 18)
                finally:
                    ready.set()
                results = await group(6)
                self.assertEqual(
                    [x.producer.adapter_id for x in results], ["coral_usb"] * 3
                )
                for camera_load in pool.load.read()["cameras"].values():
                    self.assertEqual(camera_load["wait_ms"]["samples"], 7)
                    self.assertEqual(camera_load["cpu_calls"], 6)
                    self.assertEqual(camera_load["fallback_scans"], 3)
                    self.assertEqual(camera_load["coral_calls"], 2)

    async def test_missing_device_and_cpu_backoff_without_inventing_detections(self):
        self.cpu.ready = False
        self.devices = [None] * 9 + [Pipe(reply(1, 0))]
        async with self.pool as pool:
            self.assertEqual(pool.active, "sensor_only")
            self.assertEqual(pool.reason, "initialization_failed")
            for index, delay in enumerate([1, 2, 4, 8, 16, 32, 60, 60, 60], 1):
                self.clock += delay - 0.5
                with self.assertRaisesRegex(CoverageGap, "sensor_only"):
                    await self.submit("b", 1)
                self.assertEqual(pool.counts["starts"], index)
                self.clock += 0.5
                with self.assertRaisesRegex(CoverageGap, "sensor_only"):
                    await self.submit("c", 1)
                await asyncio.sleep(0)
                self.assertEqual(pool.counts["starts"], index + 1)
            self.assertEqual((await self.submit("b", 2)).regions[0][0].label, "person")
            self.assertTrue(pool.healthy())


@unittest.skipUnless(
    DETECTION and os.getenv("HAVEN_CAMERA_TEST_MODEL"), "requires ONNX model"
)
class CpuFallbackTest(unittest.IsolatedAsyncioTestCase):
    async def test_real_onnx_on_unavailable_worker(self):
        cpu = await asyncio.to_thread(
            CpuDetector, Path(os.environ["HAVEN_CAMERA_TEST_MODEL"])
        )
        profile = camera(preferred="coral_usb", layout="tiles")
        frame, _ = scene(16, object())
        async with CoralPool(
            ["panorama"], Path(sys.executable), Path(__file__), cpu
        ) as pool:
            self.assertEqual((pool.active, pool.reason), ("cpu", "model_error"))
            result = await Scanner(profile, pool).scan(
                frame, current=lambda _: True, deadline=deadline()
            )
            self.assertEqual(result.producer, cpu.manifest)
            self.assertEqual(result.calls, 2)
            self.assertIn("person", {d.label for d in result.detections})
