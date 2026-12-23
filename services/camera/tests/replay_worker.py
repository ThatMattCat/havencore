"""Test-only Clear worker. The normal launcher always uses one decode thread."""

import asyncio
import json
import os
import platform
import sys
from contextlib import asynccontextmanager
from time import monotonic_ns

from haven_camera import unpack
from haven_camera.worker import limit_memory, subprocess_worker

BANDS = 4
MAX_CHUNKS = 3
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
    # Queue compressed frames inside the codec, including delayed output on flush.
    codec = unpack._codec(header, parameters)
    codec.thread_type = "FRAME"
    codec.thread_count = 4
    return codec


class Lookahead:
    """Prepare one more Clear picture while the parent scans the previous one."""

    def __init__(self, pool, trace=None):
        self.pool = pool
        self.trace = trace
        self.pending = self.skipped = None

    def tick(self):
        # Relative microseconds keep the two-second fixture's timing footer
        # within the existing 4096-byte line limit. Linux shares this clock.
        return monotonic_ns() // 1000 - self.trace["ready"]

    def codec(self, header, parameters):
        if self.pending is not None or self.skipped is not None:
            raise RuntimeError("unflushed Clear picture")
        self.decoder = frame_codec(header, parameters)
        return self

    def decode(self, packet):
        if self.trace is not None:
            start = self.tick()
        frames = self.decoder.decode(packet)
        if self.trace is not None:
            # The generator can suspend across a whole preview round trip.
            self.trace["decode"].append((start, self.tick()))
        yield from frames
        if packet is None:
            # Release this group before the next keyframe. Deliver the last
            # delayed picture before acknowledging a new group or plan end.
            self.decoder = None
            self.finish()

    def prepare(self, frame, mask, small_mask, size):
        if self.trace is not None:
            start = self.tick()
        unpack.preview_bytes(size, frame.width, frame.height)
        rgb = unpack._masked(frame, mask)
        if self.trace is not None:
            masked = self.tick()
        small = rgb.reformat(*size, format="rgb24", interpolation="AREA")
        data = small_mask.apply(unpack._rgb(small), *size)
        if self.trace is not None:
            self.trace["prepare"].append((start, masked, self.tick()))
        return rgb, data

    def preview(self, source, output, sequence, frame, mask, small_mask, size):
        if size is None:
            # At 20 -> 10 fps only one coverage marker needs to wait behind
            # a sample. Drain before accepting any more, even on an odd cadence.
            if self.skipped is not None:
                self.finish()
            if self.pending is None:
                output.write(json.dumps([sequence, None]).encode() + b"\n")
            else:
                self.skipped = sequence
            return
        future = self.pool.submit(self.prepare, frame, mask, small_mask, size)
        self.finish()
        self.pending = source, output, sequence, size, future

    def finish(self):
        if self.pending is None:
            return
        source, output, sequence, size, future = self.pending
        self.pending = None
        if self.trace is not None:
            start = self.tick()
        rgb, data = future.result()
        if self.trace is not None:
            self.trace["wait"].append((sequence, start, self.tick()))
        # Only the decoder thread touches either pipe. One preview, decision
        # and crop response at a time, bound to this exact masked plane.
        output.write(json.dumps([sequence, size]).encode() + b"\n")
        output.write(data)
        output.flush()
        number, boxes = json.loads(source.readline(4096))
        if (
            type(number) is not int
            or number != sequence
            or not isinstance(boxes, list)
            or len(boxes) > unpack.MAX_PEOPLE
        ):
            raise RuntimeError("unexpected preview reply")
        unpack._regions(output, sequence, rgb, boxes)
        if self.skipped is not None:
            output.write(json.dumps([self.skipped, None]).encode() + b"\n")
            self.skipped = None
        output.flush()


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
                        unpack._preview = pipeline.preview
                        unpack._run(pipeline.codec)
                        if pipeline.pending is not None or pipeline.skipped is not None:
                            raise RuntimeError("unflushed Clear picture")
                        del unpack._preview, pipeline
                    if trace is not None:
                        trace["done"] = monotonic_ns() // 1000
                        print(json.dumps(trace, separators=(",", ":")), flush=True)
            else:
                run(frame_codec)
    else:
        run(frame_codec if sys.argv[1] == "frame" else unpack._codec)
