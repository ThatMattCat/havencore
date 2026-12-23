"""Opt-in USB comparison on one generated camera. No endpoints or visit writes."""

import argparse
import asyncio
import json
import os
import tempfile
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from detail_comparison import child_cpu
from replay_capacity import Usage, fixtures, visit

from haven_camera.clear_detector import ClearDetector
from haven_camera.coral import CoralPool
from haven_camera.cpu import CpuDetector
from haven_camera.detection import infer
from haven_camera.tflite import tflite
from haven_camera.walk import percentiles

PLACEMENTS = ("cpu", "clear", "fluent", "both")


class SharedUSB:
    """One warm delegate. Queue complete scans so the two roles cannot interleave."""

    def __init__(self, detector):
        self.detector = detector
        self.size = detector.size
        self.manifest = detector.manifest
        self.lock = asyncio.Lock()
        self.calls = Counter()

    def healthy(self):
        return self.detector.healthy()

    async def detect_frame(self, source, images, current, deadline):
        async with self.lock:
            result = await infer(self.detector, images, current, deadline)
            self.calls[source.stream[1]] += len(images)
            return result


def worker_cpu(pid):
    # A warm child is still running, so RUSAGE_CHILDREN excludes its work.
    stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return (int(stat[11]) + int(stat[12])) / os.sysconf("SC_CLK_TCK")


async def measure(scene, mode, placement, model, edge):
    usb = SharedUSB(edge)
    fluent = placement in ("fluent", "both")
    clear = placement in ("clear", "both")
    live = usb if fluent else CoralPool(["cam0"], None, model, CpuDetector(model))
    replay = usb if clear else ClearDetector("cam0", model)
    usage = Usage(True, False, True, True, overlap=True, reuse=True)
    with patch("haven_camera.recovery.worker", usage.watch):
        async with nullcontext() if fluent else live:
            start = perf_counter()
            parent, children, delegate = (
                process_time(),
                child_cpu(),
                worker_cpu(edge._child.pid),
            )
            report = await visit(
                "cam0", scene, live, replay, mode, 10, False, reuse=True
            )
            wall = perf_counter() - start
            cpu = process_time() - parent + child_cpu() - children
            cpu += worker_cpu(edge._child.pid) - delegate
    if not edge.healthy() or bool(usb.calls["sub"]) != fluent:
        raise RuntimeError("USB dispatch failed")
    if (
        report["replay"]
        and report["replay"]["scans"]
        and bool(usb.calls["main"]) != clear
    ):
        raise RuntimeError("wrong Clear detector")
    return {
        "placement": placement,
        "usb_calls": usb.calls,
        "cpu_s": round(cpu, 3),
        "wall_s": round(wall, 3),
        "person_ms": percentiles(
            [
                ms
                for key, ms in report["live"]["first_ms"].items()
                if key.startswith(("outbound", "return"))
            ]
        ),
        "report": report,
    }


async def compare(args, scene):
    start = perf_counter()
    async with tflite(args.coral_python, args.coral_model, usb=True) as detector:
        startup = round((perf_counter() - start) * 1000)
        for placement in args.placement or PLACEMENTS:
            result = await measure(
                scene, args.mode, placement, args.cpu_model, detector
            )
            result.update(
                case=args.case, codec=args.codec, mode=args.mode, startup_ms=startup
            )
            print(json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coral-python", type=Path, required=True)
    parser.add_argument("--coral-model", type=Path, required=True)
    parser.add_argument("--cpu-model", type=Path, required=True)
    parser.add_argument("--codec", choices=("hevc", "h264"), default="hevc")
    parser.add_argument("--mode", choices=("replay", "search"), default="search")
    parser.add_argument("--case", choices=("busy", "sustained"), default="busy")
    parser.add_argument("--placement", choices=PLACEMENTS, action="append")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as root:
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as executor:
            scenes = executor.submit(
                fixtures, Path(root), args.codec, [args.case]
            ).result()
        asyncio.run(compare(args, scenes[args.case]))


if __name__ == "__main__":
    main()
