"""Test harness for recovery variants and profiling the Clear child."""

import asyncio
import json
import sys
from contextlib import asynccontextmanager
from time import monotonic_ns

from haven_camera import unpack
from haven_camera.clear_worker import (
    BANDS,
    MAX_CHUNKS,
    BandedRGB,
    Lookahead,
    frame_codec,
    worker_env,
)
from haven_camera.worker import limit_memory, subprocess_worker


def stages(profile):
    """Wall time per caller, separating native conversion from preview resize."""
    import pstats

    calls = {}
    for (_, _, name), (*_, callers) in pstats.Stats(profile).stats.items():
        # pstats labels native methods as "<method 'name' of 'type' objects>".
        if name.startswith("<method '"):
            name = name.split("'")[1]
        for (_, _, caller), (*_, cumulative) in callers.items():
            calls[caller, name] = cumulative

    return {
        "decode": calls["decode", "decode"],
        "native_rgb": calls["_masked", "reformat"],
        "native_mask": calls["_masked", "apply_to"],
        "resize": calls["_resize", "reformat"],
        "preview_mask": calls["_resize", "apply"],
        "write": calls["_preview", "write"] + calls["_regions", "write"],
        "reply": calls["_requested_regions", "readline"],
    }


@asynccontextmanager
async def experiment(
    threaded, timings=None, *, bands=False, heap=False, overlap=False, reuse=False
):
    """Read the timing footer only on a successful profiled test exchange."""
    if bands and not threaded:
        raise ValueError("band comparison requires frame threads")
    if heap and not bands:
        raise ValueError("heap comparison requires banded resize")
    if overlap and not heap:
        raise ValueError("overlap requires heap preparation")
    if reuse and (not overlap or timings is not None):
        raise ValueError("reuse requires unprofiled overlap")
    variant = "bands" if bands else "frame" if threaded else "serial"
    if overlap and timings is not None:
        timings["launch"] = monotonic_ns() // 1000
    async with subprocess_worker(
        sys.executable,
        __file__,
        "overlap" if overlap else variant,
        "reuse" if reuse else "profile" if timings is not None else "plain",
        env=worker_env(heap),
    ) as child:
        yield child
        if timings is not None:
            line = await asyncio.wait_for(child.stdout.readline(), 1)
            timings.update(json.loads(line))
    if overlap and timings is not None:
        timings["reaped"] = monotonic_ns() // 1000


def run(create):
    if sys.argv[2] == "profile":
        import cProfile
        from collections import Counter

        # Count only the calling thread through conversion and native masking.
        # Decoder threads can still be working on subsequent pictures.
        usage = Counter()
        masked = unpack._masked

        def measured(frame, mask):
            before = resource.getrusage(resource.RUSAGE_THREAD)
            rgb = masked(frame, mask)
            after = resource.getrusage(resource.RUSAGE_THREAD)
            usage["native_minor_faults"] += after.ru_minflt - before.ru_minflt
            usage["native_system"] += after.ru_stime - before.ru_stime
            return rgb

        if sys.platform == "linux":
            import resource

            unpack._masked = measured
        profile = cProfile.Profile()
        profile.runcall(unpack._run, create)
        print(json.dumps({**stages(profile), **usage}), flush=True)
    else:
        unpack._run(create)


if __name__ == "__main__":
    limit_memory()
    if sys.argv[1] in ("bands", "overlap"):
        from concurrent.futures import ThreadPoolExecutor

        masked = unpack._masked
        with ThreadPoolExecutor(max_workers=BANDS) as pool:
            unpack._masked = lambda frame, mask: BandedRGB(masked(frame, mask), pool)
            if sys.argv[1] == "overlap":
                with ThreadPoolExecutor(max_workers=1) as preparation:
                    trace = None
                    if sys.argv[2] == "profile":
                        import av  # noqa: F401 - include unpack's import in startup

                        trace = {
                            "ready": monotonic_ns() // 1000,
                            "decode": [],
                            "prepare": [],
                            "wait": [],
                        }
                    # Each end marker flushes through the normal protocol.
                    # Share only imports, heap and thread pools across plans.
                    for _ in range(MAX_CHUNKS if sys.argv[2] == "reuse" else 1):
                        pipeline = Lookahead(preparation, trace)
                        unpack._run(pipeline.codec, preview=pipeline.preview)
                        if pipeline.pending is not None or pipeline.skipped is not None:
                            raise RuntimeError("unflushed Clear picture")
                        del pipeline
                    if trace is not None:
                        trace["done"] = monotonic_ns() // 1000
                        print(json.dumps(trace, separators=(",", ":")), flush=True)
            else:
                run(frame_codec)
    else:
        run(frame_codec if sys.argv[1] == "frame" else unpack._codec)
