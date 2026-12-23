"""Test-only Clear worker. The normal launcher always uses one decode thread."""

import asyncio
import json
import os
import platform
import sys
from contextlib import asynccontextmanager

from haven_camera import unpack
from haven_camera.worker import limit_memory, subprocess_worker

BANDS = 4
HEAP_SUPPORTED = sys.platform == "linux" and platform.libc_ver()[0] == "glibc"


def worker_env(heap=False):
    env = {
        "PYTHONPATH": os.environ.get("PYTHONPATH", ""),
        "OPENBLAS_NUM_THREADS": "1",
    }
    if heap:
        if not HEAP_SUPPORTED:
            raise ValueError("heap comparison requires Linux with glibc")
        # Keep a freed 47.5 MiB RGB plane eligible for reuse until child exit.
        # These thresholds affect all allocations in this one recovery process.
        threshold = str(64 << 20)
        env.update(MALLOC_MMAP_THRESHOLD_=threshold, MALLOC_TRIM_THRESHOLD_=threshold)
    return env


class BandedRGB:
    """Expose the same masked plane to crop reads. Split only its AREA resize."""

    def __init__(self, rgb, pool):
        self.rgb, self.pool = rgb, pool
        self.width, self.height, self.planes = rgb.width, rgb.height, rgb.planes

    def reformat(self, width, height, *, format, interpolation):
        import av
        import numpy as np

        # Restrict this experiment to packed RGB and integral sampling grids.
        # Each band owns whole output rows, with no filter crossing a join.
        if (
            format != "rgb24"
            or self.rgb.format.name != format
            or interpolation != "AREA"
            or self.planes[0].line_size != self.width * 3
            or height % BANDS
            or self.height % height
            or self.width % width
        ):
            raise ValueError("unsupported band geometry")

        def resize(rows):
            band = av.VideoFrame.from_numpy_buffer(rows, format=format)
            small = band.reformat(
                width, height // BANDS, format=format, interpolation=interpolation
            )
            return small.to_ndarray()

        # Packed RGB24 gives NumPy views of the already masked native picture.
        # map preserves row order and finishes before the normal preview mask.
        rows = np.split(self.rgb.to_ndarray(), BANDS)
        data = np.concatenate(list(self.pool.map(resize, rows)))
        return av.VideoFrame.from_numpy_buffer(data, format=format)


def frame_codec(header, parameters):
    # Queue compressed frames inside the codec. The worker still masks, scans
    # and crops one picture at a time, including delayed output during flush.
    codec = unpack._codec(header, parameters)
    codec.thread_type = "FRAME"
    codec.thread_count = 4
    return codec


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
        "resize": calls["_preview", "reformat"],
        "preview_mask": calls["_preview", "apply"],
        "write": calls["_preview", "write"] + calls["_regions", "write"],
        "reply": calls["_preview", "readline"],
    }


@asynccontextmanager
async def experiment(threaded, timings=None, *, bands=False, heap=False):
    """Read the timing footer only on a successful profiled test exchange."""
    if bands and not threaded:
        raise ValueError("band comparison requires frame threads")
    if heap and not bands:
        raise ValueError("heap comparison requires banded resize")
    async with subprocess_worker(
        sys.executable,
        __file__,
        "bands" if bands else "frame" if threaded else "serial",
        "profile" if timings is not None else "plain",
        env=worker_env(heap),
    ) as child:
        yield child
        if timings is not None:
            line = await asyncio.wait_for(child.stdout.readline(), 1)
            timings.update(json.loads(line))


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
    if sys.argv[1] == "bands":
        from concurrent.futures import ThreadPoolExecutor

        masked = unpack._masked
        with ThreadPoolExecutor(max_workers=BANDS) as pool:
            unpack._masked = lambda frame, mask: BandedRGB(masked(frame, mask), pool)
            run(frame_codec)
    else:
        run(frame_codec if sys.argv[1] == "frame" else unpack._codec)
