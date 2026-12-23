"""One admission per group of consecutive Clear chunks of the same visit."""

import asyncio
import sys
from time import perf_counter
from weakref import proxy

from . import recovery
from .clear_worker import MAX_CHUNKS, worker_env
from .ingest import _now
from .ring import missing
from .worker import subprocess_worker


class ClearRecovery:
    """Private capture adapter for exactly one ClearTracks consumer."""

    def __init__(self, capture, *, load=None):
        if capture._limits.decode_ms > 10000:
            raise ValueError("recovery deadline exceeds 10 s")
        self.capture = capture
        self.buffers = capture.buffers
        self.current = capture.current
        self.tracks = self.child = None
        self.load = load
        self._samples = 0

    def launch(self):
        return subprocess_worker(
            sys.executable, "-m", "haven_camera.clear_worker", env=worker_env(heap=True)
        )

    async def run(self, tracks, wake, receive, record=None):
        """Drain one interval. Optionally account for validated chunk service time."""
        if self.tracks is not None or tracks._capture is not self:
            raise RuntimeError("expected a new private interval")
        # Tracks own this adapter. A strong back-reference keeps the previous
        # trial's detector sessions and ring alive until cyclic collection.
        self.tracks = proxy(tracks)
        self.camera = tracks._plane.camera
        try:
            while not tracks.complete:
                reason = await self._ready(wake) or await self._group(
                    wake, receive, record
                )
                if reason:
                    tracks._lost = True
                    return reason
        except BaseException:
            tracks._lost = True
            raise
        finally:
            # Cancellation or a timeout can occur between reads or during reap.
            if tracks._lost:
                tracks._scanner.stop()
                tracks._tracker.stop()
                tracks._motion = None

    async def _ready(self, wake):
        tracks = self.tracks
        while True:
            if reason := tracks._invalid():
                return reason
            if tracks._closed or (
                tracks._activity_end - tracks._skew >= tracks._cursor + tracks._chunk_ms
            ):
                return None
            wake.clear()
            # A reader reset need not deliver another Fluent frame.
            try:
                await asyncio.wait_for(wake.wait(), 0.1)
            except asyncio.TimeoutError:
                pass

    async def _group(self, wake, receive, record):
        tracks = self.tracks
        last = None
        invalid = None
        begin = perf_counter()

        async def run(buffer):
            nonlocal last, begin, invalid
            async with self.launch() as child:
                self.child = child
                try:
                    for index in range(MAX_CHUNKS):
                        if index:
                            if invalid := await self._ready(wake):
                                return
                            begin = perf_counter()
                        start = tracks._cursor
                        chunk = await tracks.read(receive)
                        if not chunk or chunk.start_ms != start:
                            raise RuntimeError("nonconsecutive Clear chunk")
                        if chunk.gaps or tracks.complete or index == MAX_CHUNKS - 1:
                            last = chunk
                            return
                        self._record(chunk, begin, record)
                finally:
                    self.child = None

        # One admission, including idle time between chunks, launch and reap.
        failure = await self.capture._recovery(self.camera, run)
        failure = failure or invalid or tracks._invalid()
        if failure:
            return failure
        if last:
            self._record(last, begin, record)
            if last.gaps:
                return last.gaps[0].reason
        return None

    def _record(self, chunk, begin, record):
        if self.load and not chunk.gaps:
            tracks = self.tracks
            count = tracks.counts["samples"]
            end = tracks._activity_end + (tracks._after if tracks._closed else 0)
            self.load.chunk(
                count - self._samples, perf_counter() - begin, end - chunk.start_ms
            )
            self._samples = count
        if record:
            record(chunk, begin)

    async def recover_batch(self, camera, ready, select, emit, *, prepare, preview):
        """ClearWindow still selects, verifies and commits each chunk separately."""
        if (
            self.child is None
            or camera != self.camera
            or self.capture._jobs.get(camera) is not asyncio.current_task()
            or ready
            or prepare
            or preview is None
        ):
            raise RuntimeError("unexpected Clear exchange")
        buffer = self.buffers[camera, "main"]
        ring = buffer.ring
        ring.expire(_now())
        plan, regions = select()
        tracks = self.tracks
        start = tracks._cursor
        end = start + tracks._chunk_ms
        if tracks._closed:
            end = min(end, tracks._activity_end + tracks._after)
        # Reject known holes and foreign packets before touching the pipe.
        # The decoder and normal callbacks must still prove actual coverage.
        ends = ring.replay_ends()
        spans = [(start, tracks._covered_to)]
        for seq, wanted in plan:
            item = ring._packet(seq)
            if (
                item is None
                or item.stream != (camera, "main")
                or item.sequence != seq
                or item.session is not buffer.session
                or item.epoch != buffer.epoch
            ):
                return "ambiguous"
            if wanted:
                spans.append((item.observed_ms, ends[seq]))
        if missing(start, end, spans):
            return "missing"
        if plan:
            await recovery.decode(
                buffer.stream,
                ring,
                plan,
                emit,
                [],
                regions=regions,
                prepared=self.child,
                preview=preview,
            )
        return None
