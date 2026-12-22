"""Compare whole and tiled detection on the same synthetic panorama. No media I/O."""

import argparse
import asyncio
import json
import math
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter, process_time

from .detection import RegionDetector, Scan, Scanner, iou
from .domain import Detection
from .panorama import FRAMES, scene
from .scenario import OBJECTS
from .settings import Inventory, Settings, resolve


@dataclass
class Counts:
    expected: int = 0
    hits: int = 0
    missed: int = 0
    skipped: int = 0
    unsupported: int = 0
    false_positives: int = 0


def score(counts: dict[str, Counts], truth: list[Detection], scan: Scan) -> None:
    """Match in descending confidence order, same class, one-to-one at IoU >= 0.5."""
    remaining = truth.copy()
    for target in truth:
        counts[target.label].expected += 1
    for row in sorted(scan.detections, key=lambda d: -d.score):
        candidates = (t for t in remaining if t.label == row.label)
        best = max(candidates, key=lambda t: iou(row.box, t.box), default=None)
        if best and iou(row.box, best.box) >= 0.5:
            counts[row.label].hits += 1
            remaining.remove(best)
        else:
            counts[row.label].false_positives += 1
    for target in remaining:
        result = counts[target.label]
        if target.label not in scan.producer.classes:
            result.unsupported += 1
        elif not scan.calls:
            result.skipped += 1
        else:
            result.missed += 1


def camera(**config):
    source = {"adapter": "fixture", "ref": "shapes"}
    settings = Settings(
        schema_version=1,
        mode="replay",
        delivery="dry_run",
        cameras=[
            {
                "id": "panorama",
                "profile": "panoramic_yard",
                "source": source,
                "capture": {"pre_roll_s": 0},
                "detector": config,
            }
        ],
    )
    inventory = Inventory(schema_version=1, sources=[{"camera": "panorama", **source}])
    return resolve(settings, inventory)["panorama"]


async def measure(backend: RegionDetector, frames, **config) -> dict:
    profile = camera(preferred=backend.manifest.adapter_id, **config)
    scanner = Scanner(profile, backend)
    counts = {label: Counts() for label in OBJECTS}
    reasons = Counter()
    calls = 0
    elapsed = 0.0
    cpu = 0.0
    latencies = []
    for frame, truth in frames:
        cpu_start = process_time()
        start = perf_counter()
        scan = await scanner.scan(
            frame,
            current=lambda _: True,
            deadline=asyncio.get_running_loop().time() + 2,
        )
        duration = perf_counter() - start
        cpu += process_time() - cpu_start
        elapsed += duration
        reasons[scan.reason] += 1
        calls += scan.calls
        if scan.calls:
            latencies.append(duration)
        score(counts, truth, scan)
    scanner.stop()
    latencies.sort()
    return {
        "detector": profile.camera.detector.model_dump(),
        "min_score": profile.min_score,
        "frames": len(frames),
        "reasons": dict(reasons),
        "calls": calls,
        "cpu_seconds": round(cpu, 3),
        "wall_seconds": round(elapsed, 6),
        "p50_scanned_frame_ms": round(
            1000 * latencies[math.ceil(len(latencies) * 0.5) - 1], 2
        ),
        "frames_per_s": round(len(frames) / elapsed, 2),
        "calls_per_s": round(calls / elapsed, 2),
        "mean_ms_per_call": round(1000 * elapsed / calls, 2),
        "p95_scanned_frame_ms": round(
            1000 * latencies[math.ceil(len(latencies) * 0.95) - 1], 2
        ),
        "classes": {k: asdict(v) for k, v in counts.items()},
    }


async def compare(backend: RegionDetector) -> dict:
    session = object()
    frames = [scene(index, session) for index in range(FRAMES)]
    await measure(backend, frames[:1])  # Exclude first native call and thread startup.
    runs = []
    for layout in ("whole", "tiles"):
        for tuning in (
            {"motion": False},
            {"periodic_ms": 30000},
            {"periodic_ms": 1000},
        ):
            runs.append(await measure(backend, frames, layout=layout, **tuning))
    return {
        "fixture": "panorama/v1",
        "manifest": asdict(backend.manifest),
        "iou": 0.5,
        "runs": runs,
    }


async def _worker_comparison(python: Path, model: Path, usb: bool) -> dict:
    from .edgetpu import runtime
    from .tflite import tflite

    start = perf_counter()
    async with tflite(python, model, usb=usb) as backend:
        startup = perf_counter() - start
        report = await compare(backend)
    report["runtime"] = runtime(usb)
    report["startup_and_probe_ms"] = round(1000 * startup, 2)
    for run in report["runs"]:
        run["parent_cpu_seconds"] = run.pop("cpu_seconds")
    return report


def main() -> int:
    from .cpu import CpuDetector

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model", type=Path, help="local SSD MobileNet V1 file (default ONNX)"
    )
    worker = parser.add_mutually_exclusive_group()
    worker.add_argument("--coral-python", type=Path, help="isolated USB worker Python")
    worker.add_argument(
        "--control-python", type=Path, help="isolated TFLite CPU control Python"
    )
    args = parser.parse_args()
    try:
        python = args.coral_python or args.control_python
        if python:
            report = asyncio.run(
                _worker_comparison(python, args.model, bool(args.coral_python))
            )
        else:
            report = asyncio.run(compare(CpuDetector(args.model)))
    except (OSError, ValueError, RuntimeError, asyncio.TimeoutError):
        print("Benchmark failed. Check model, runtime and device.", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
