"""Shared RegionDetector v1 checks. Only explicit, local factories participate."""

import asyncio
import os
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from haven_camera.scenario import OBJECTS
from haven_camera.settings import Region

DETECTION = all(find_spec(name) for name in ("PIL", "onnxruntime", "numpy"))
MODEL = os.environ.get("HAVEN_CAMERA_TEST_MODEL")
if DETECTION:
    from PIL import Image

    from haven_camera.benchmark import camera
    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scanner, StaleFrame, iou
    from haven_camera.panorama import scene
    from haven_camera.sample_adapter import PaintedParcel


class DetectorContract:
    """Supply a fresh adapter, a positive panorama frame and its expected class."""

    async def test_region_contract(self):
        adapter = await asyncio.to_thread(self.create)
        spec = adapter.manifest
        self.assertEqual(spec.interface_version, 1)
        self.assertEqual(spec.configuration_schema, "detector/v1")
        self.assertLessEqual(set(spec.classes), set(OBJECTS))
        self.assertIn(self.label, spec.classes)
        self.assertTrue(adapter.healthy())
        loop = asyncio.get_running_loop()
        square = (adapter.size, adapter.size)
        image = Image.new("RGB", square)
        for invalid in (image.convert("L"), Image.new("RGB", (1, 2))):
            with self.assertRaises(ValueError):
                await adapter.detect(invalid, loop.time() + 2)
        for invalid in (loop.time() - 1, float("nan"), float("inf")):
            with self.assertRaises(asyncio.TimeoutError):
                await adapter.detect(image, invalid)
        task = asyncio.create_task(adapter.detect(image, loop.time() + 2))
        await asyncio.sleep(0)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task

        profile = camera(preferred=spec.adapter_id, layout="tiles")
        frame, truth = scene(self.index, object())
        for masked in (False, True):
            restarted = await asyncio.to_thread(self.create)
            self.assertEqual(restarted.manifest, spec)
            self.assertTrue(restarted.healthy())
            mask = Region(polygon=[[0, 0], [1, 0], [1, 1], [0, 1]])
            config = replace(profile, masks=(mask,)) if masked else profile
            scanner = Scanner(config, restarted)

            async def scan(scanner=scanner):
                return await scanner.scan(
                    frame, current=lambda _: True, deadline=loop.time() + 2
                )

            result = await scan()
            scanner.stop()
            with self.assertRaises(StaleFrame):
                await scan()
            self.assertEqual(result.producer, spec)
            self.assertEqual(result.calls, 2)
            if masked:
                self.assertFalse(result.detections)
                continue
            self.assertTrue(
                any(
                    row.label == target.label == self.label
                    and iou(row.box, target.box) >= 0.5
                    for row in result.detections
                    for target in truth
                )
            )
            for row in result.detections:
                self.assertIn(row.label, spec.classes)
                self.assertTrue(0 <= row.score <= 1)
                x, y, u, v = row.box
                self.assertTrue(0 <= x < u <= 1 and 0 <= y < v <= 1)


@unittest.skipUnless(DETECTION, "requires detection extra")
class SampleTests(DetectorContract, unittest.IsolatedAsyncioTestCase):
    index, label = 19, "package"

    def create(self):
        return PaintedParcel()

    async def test_ignores_unknown_paint_and_normalizes_box_without_changing_input(
        self,
    ):
        adapter = await asyncio.to_thread(self.create)
        image = Image.new("RGB", (300, 300), "#8c2426")
        end = asyncio.get_running_loop().time() + 2
        self.assertEqual(await adapter.detect(image, end), ())
        image.paste("#ad7644", (30, 60, 90, 180))
        before = image.tobytes()
        (row,) = await adapter.detect(image, end)
        self.assertEqual((row.label, row.box), ("package", (0.1, 0.2, 0.3, 0.6)))
        self.assertEqual(before, image.tobytes())


@unittest.skipUnless(DETECTION and MODEL, "requires detection extra and local SSD")
class CpuTests(DetectorContract, unittest.IsolatedAsyncioTestCase):
    index, label = 15, "person"

    def create(self):
        return CpuDetector(Path(MODEL))
