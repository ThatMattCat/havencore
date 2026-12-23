"""Bounded Clear recovery child. Each plan flushes its own codec and pictures."""

import json
import os
import platform
import sys
from concurrent.futures import ThreadPoolExecutor
from time import monotonic_ns

from . import unpack
from .worker import limit_memory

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
            raise ValueError("Clear heap tuning requires Linux with glibc")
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

        # Restrict parallel resize to packed RGB and integral sampling grids.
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

    def __init__(self, pool, trace=None, *, bands=None):
        self.pool = pool
        self.bands = bands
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
        # Padded rows and fractional scales use PyAV's original whole-plane resize.
        if (
            self.bands is not None
            and rgb.planes[0].line_size == rgb.width * 3
            and not size[1] % BANDS
            and not rgb.height % size[1]
            and not rgb.width % size[0]
        ):
            rgb = BandedRGB(rgb, self.bands)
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


if __name__ == "__main__":
    limit_memory()
    with (
        ThreadPoolExecutor(max_workers=BANDS) as bands,
        ThreadPoolExecutor(max_workers=1) as preparation,
    ):
        for _ in range(MAX_CHUNKS):
            pipeline = Lookahead(preparation, bands=bands)
            unpack._run(pipeline.codec, preview=pipeline.preview)
            if pipeline.pending is not None or pipeline.skipped is not None:
                raise RuntimeError("unflushed Clear picture")
