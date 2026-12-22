"""Inside the isolated Coral image only. No USB mount, network or hardware."""

import asyncio
import hashlib
import os
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from haven_camera import edgetpu
from haven_camera.benchmark import camera
from haven_camera.coral import CoralPool, CoverageGap
from haven_camera.cpu import CpuDetector
from haven_camera.detection import Scanner
from haven_camera.panorama import scene
from haven_camera.shadow import SCAN_MS
from haven_camera.tflite import WorkerError, tflite

PYTHON = Path("/opt/coral/bin/python")
MODELS = Path("/models")
EDGE = MODELS / "ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite"
CONTROL = MODELS / "ssd_mobilenet_v1_coco_quant_postprocess.tflite"
ONNX = MODELS / "ssd_mobilenet_v1_12.onnx"


async def check_models():
    for model, usb, reason in (
        (CONTROL, True, "model_error"),
        (EDGE, False, "model_error"),
        (EDGE, True, "initialization_failed"),
    ):
        try:
            async with tflite(PYTHON, model, usb=usb):
                raise AssertionError("unexpected worker")
        except WorkerError as error:
            assert str(error) == reason, error
    async with tflite(PYTHON, CONTROL, usb=False) as detector:
        frame, _ = scene(16, object())
        scanner = Scanner(camera(preferred="cpu", layout="tiles"), detector)
        result = await scanner.scan(
            frame,
            current=lambda _: True,
            deadline=asyncio.get_running_loop().time() + 2,
        )
        assert result.producer.model_checksum == edgetpu.CONTROL_SHA
        assert any(d.label == "person" for d in result.detections)
        scanner.stop()
    print(
        "Model swaps rejected. No USB worker without a device. TFLite control detected a person."
    )


async def recovery():
    bus = Path("/tmp/synthetic-usb/002")
    bus.mkdir(parents=True)
    first = bus / "004"
    first.write_text("0")
    cpu = await asyncio.to_thread(CpuDetector, ONNX)
    session = object()
    names = ("a", "b", "c")
    now = 0
    pool = CoralPool(names, PYTHON, EDGE, cpu, clock=lambda: now)
    scanners = {}
    for name in names:
        profile = camera(preferred="coral_usb", motion=False, layout="tiles")
        profile.camera.id = name
        scanners[name] = Scanner(profile, pool)

    async def tick(index, expected, label=None):
        frame, _ = scene(index, session)
        end = asyncio.get_running_loop().time() + SCAN_MS / 1000
        results = await asyncio.gather(
            *(
                scanner.scan(
                    replace(frame, stream=(name, "sub")),
                    current=lambda _: True,
                    deadline=end,
                )
                for name, scanner in scanners.items()
            ),
            return_exceptions=True,
        )
        for name, scan in zip(names, results, strict=True):
            if expected == "rate_limited":
                assert isinstance(scan, CoverageGap) and str(scan) == expected, scan
                continue
            if isinstance(scan, BaseException):
                raise scan
            assert scan.source.stream == (name, "sub") and scan.calls == 2
            assert scan.producer.adapter_id == expected
            assert label in {d.label for d in scan.detections}

    # Use real child processes, checksum checks, warmup, pipes and ONNX.
    # Only the device and delegated inference are simulated.
    with patch.object(edgetpu, "__file__", "/synthetic_coral.py"):
        async with pool:
            await tick(3, "coral_usb", "person")
            first.unlink()
            await tick(4, "cpu", "person")
            assert (pool.active, pool.reason) == ("cpu", "worker_lost")
            await tick(5, "rate_limited")
            now = 1
            await tick(6, "cpu", "person")
            if pool._connecting:
                await asyncio.wait_for(pool._connecting, 6)
            assert pool.reason == "initialization_failed"
            (bus / "009").write_text("2")
            await tick(7, "rate_limited")
            await tick(8, "cpu", "person")
            assert pool.counts["starts"] == 2
            now = 3
            await tick(9, "rate_limited")
            if pool._connecting:
                await asyncio.wait_for(pool._connecting, 6)
            assert pool.healthy() and pool.reason is None
            await tick(10, "coral_usb", "vehicle")
            assert pool.counts["starts"] == 3 and pool.counts["coral_frames"] == 6
            assert pool.counts["cpu_frames"] == pool.counts["rate_limited"] == 9
            for scanner in scanners.values():
                scanner.stop()
    print(
        "Simulated 002/004 loss and 002/009 recovery. Per camera 3 ONNX scans, 3 rate limits."
    )


async def main():
    assert os.getuid() == 1883 and not edgetpu.USB_ROOT.exists()
    # Recheck the testing notice from the pinned 20221024 binary archive.
    notice = Path("/opt/coral/libedgetpu.LICENSE").read_bytes()
    assert hashlib.sha256(notice).hexdigest() == (
        "461ae1c6584f55d8a8c8160bde0b07a5ff5852b77248367c9454b70ec1ba80af"
    ), "Review the changed libedgetpu runtime terms"
    await check_models()
    await recovery()


asyncio.run(main())
