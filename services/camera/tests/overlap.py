"""One and three paced, generated walks. No endpoints, writers or notifications."""

import argparse
import asyncio
import json
import tempfile
import zlib
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import asynccontextmanager, nullcontext
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from time import perf_counter, process_time, thread_time
from unittest.mock import patch

from coral_replay import worker_cpu
from detail_comparison import child_cpu
from replay_capacity import fixtures, visit
from replay_reuse import Reuse

from haven_camera.clear_detector import ClearDetector
from haven_camera.clear_recovery import ClearRecovery
from haven_camera.coral import CoralPool
from haven_camera.cpu import CpuDetector
from haven_camera.walk import percentiles


class Simulated:
    """Replay CPU answers for identical generated tiles at a nominal 18 ms/call."""

    manifest = CoralPool.manifest
    size = CoralPool.size

    def __init__(self, model):
        self.cpu = CpuDetector(model)
        self.answers = {}
        self.misses = 0

    def healthy(self):
        return self.cpu.healthy()

    async def detect(self, image, deadline):
        start = perf_counter()
        key = sha256(image.tobytes()).digest()
        if key not in self.answers:
            # A skipped preview can change the next focus crop. Never answer
            # from a different image or fill a missing box from ground truth.
            self.misses += 1
            self.answers[key] = await self.cpu.detect(image, deadline)
        await asyncio.sleep(max(0, 0.018 - (perf_counter() - start)))
        return self.answers[key]

    @asynccontextmanager
    async def connect(self, python, model):
        yield self


def compete(stop):
    """Fixed independent CPU work. Large blocks release the GIL."""
    block = bytes(1 << 20)
    begin = thread_time()
    while not stop.is_set():
        zlib.crc32(block)
    return thread_time() - begin


def coverage(score):
    if not score:
        return None
    passes = score["passes"]
    people = {k: v for k, v in passes.items() if k.startswith(("outbound", "return"))}
    moving = {**people, **score["moving_bicycle"]}
    return {
        "person_ms": percentiles(
            [ms for name, ms in score["first_ms"].items() if name in people]
        ),
        "missed_passes": [k for k, v in moving.items() if not v["confirmed"]],
        "confirmed": {k: v["confirmed"] for k, v in moving.items()},
        "visible": {k: v["visible"] for k, v in moving.items()},
        "samples": score["samples"],
        "extra": score["extra"],
    }


def result(row):
    replay = row["replay"]
    counts = row["analysis"]
    return {
        "fluent": coverage(row["live"]),
        "scans": counts["scans"],
        "tiles": counts["tiles"],
        "overwritten": row["overwritten"],
        "gaps": counts["gap"],
        "timeouts": counts["timeouts"],
        "rate_limited": counts["rate_limited"],
        "clear": {
            **coverage(replay),
            **{
                k: replay[k]
                for k in (
                    "complete",
                    "gaps",
                    "under_load_fps",
                    "covered_during_input_ms",
                    "peak_backlog_ms",
                    "waiting_ms",
                    "from_end_ms",
                    "chunks_ms",
                )
            },
        }
        if replay
        else None,
    }


async def walks(scene, pool, clear):
    tasks = [
        asyncio.create_task(
            visit(
                name,
                scene,
                pool,
                backend,
                "replay",
                10,
                False,
                reuse=True,
                load=pool.load,
            )
        )
        for name, backend in clear.items()
    ]
    try:
        return await asyncio.wait_for(asyncio.gather(*tasks), 75)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def measure(args, scene, count, mode, monitor, sim):
    names = [f"cam{i}" for i in range(count)]
    cpu = CpuDetector(args.cpu_model)
    python = {"cpu": None, "simulated": Path("simulated"), "usb": args.coral_python}[
        mode
    ]
    pool = CoralPool(
        names, python, args.coral_model or args.cpu_model, cpu, monitor=monitor
    )
    clear = {
        name: ClearDetector(
            name,
            args.cpu_model,
            calls=pool.load.cameras[name].clear_calls if pool.load else None,
        )
        for name in names
    }
    begin = perf_counter()
    async with pool:
        startup = round(1000 * (perf_counter() - begin))
        if not pool.healthy():
            raise RuntimeError("preferred detector unavailable")
        pid = pool._edge._child.pid if mode == "usb" else None
        misses = sim.misses if sim else 0
        with ThreadPoolExecutor(2) as workers:
            stop = Event()
            start, parent, children = perf_counter(), process_time(), child_cpu()
            delegate = worker_cpu(pid) if pid else 0
            jobs = [workers.submit(compete, stop) for _ in range(2)]
            try:
                rows = await walks(scene, pool, clear)
                load = pool.load.read() if pool.load else None
            finally:
                stop.set()
            background = sum(job.result() for job in jobs)
            elapsed = perf_counter() - start
            used = process_time() - parent + child_cpu() - children - background
            if mode != "cpu" and (
                not pool.healthy()
                or pool.counts["starts"] != 1
                or pool.counts["cpu_frames"]
                or not pool.counts["coral_frames"]
            ):
                raise RuntimeError("delegate lost or unused, comparison invalid")
            if pid:
                used += worker_cpu(pid) - delegate
        reports = {row["camera"]: result(row) for row in rows}
        observed = {
            k: v["fluent"]["person_ms"]["p100"]
            for k, v in reports.items()
            if v["fluent"]["person_ms"]["samples"]
        }
        return {
            "detector": mode,
            "monitored": monitor,
            "cameras": reports,
            "slowest_person": max(observed, key=observed.get) if observed else None,
            "pool": pool.counts,
            "load": load,
            "startup_ms": startup,
            "wall_s": round(elapsed, 3),
            "cpu_s": round(used, 3),
            "competing_cpu_s": round(background, 3),
            "sim_cpu_misses": sim.misses - misses if mode == "simulated" else None,
        }


async def compare(args, scenes):
    sim = None
    if not args.usb:
        sim = Simulated(args.cpu_model)
        # Seed only the synthetic reply cache, before any timed run.
        await visit("cam0", scenes["busy"], sim, sim, "fluent", 10, False)
        warm = sim.answers.copy()
    with (
        patch("haven_camera.coral.tflite", sim.connect) if sim else nullcontext(),
        patch.object(Reuse, "launch", ClearRecovery.launch),
    ):
        for count in (1, 3):
            for mode in ("cpu", "usb" if args.usb else "simulated"):
                for monitor in (True,) if args.usb else (False, True):
                    if sim:
                        sim.answers = warm.copy()
                    report = await measure(
                        args, scenes[args.case], count, mode, monitor, sim
                    )
                    print(json.dumps(dict(case=args.case, **report)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=("busy", "sustained"), default="sustained")
    parser.add_argument("--cpu-model", type=Path, required=True)
    parser.add_argument(
        "--usb", action="store_true", help="separately approved physical comparison"
    )
    parser.add_argument("--coral-python", type=Path)
    parser.add_argument("--coral-model", type=Path)
    args = parser.parse_args()
    if args.usb != bool(args.coral_python) or args.usb != bool(args.coral_model):
        parser.error("physical comparison requires --usb and both Coral paths together")
    with tempfile.TemporaryDirectory() as root:
        with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as executor:
            scenes = executor.submit(
                fixtures, Path(root), "hevc", sorted({"busy", args.case})
            ).result()
        asyncio.run(compare(args, scenes))


if __name__ == "__main__":
    main()
