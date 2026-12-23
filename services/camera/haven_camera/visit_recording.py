"""One guarded original writer, plus room for one overlapping visit's prefix."""

import asyncio
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from uuid import UUID

from . import recording_store
from .media_volume import StoragePressure
from .recording import PacketQueue, RecordingLimits
from .settings import FRAME_MAX_AGE_MS
from .video import Timestamp
from .worker import _finish


@dataclass
class Window:
    visit: UUID
    trigger: Timestamp
    packets: PacketQueue
    finished: asyncio.Future


class VisitRecording:
    """React only to committed Fluent updates. No file or catalog operations on this loop."""

    def __init__(self, source, files, config, stopping):
        self.source, self.files, self.stopping = source, files, stopping
        self.pre = config.capture.pre_roll_s * 1000
        self.post = max(1, config.capture.post_roll_s * 1000)
        self.main = source.buffers.get((config.camera.id, "main"))
        self.counts = Counter()
        if self.main is None:
            self.counts["unavailable"] += 1
        self._visit = None
        self._live = None
        self._writer = asyncio.Lock()
        self._windows: dict[UUID, Window] = {}
        self._tasks = set()

    def tick(self, live, now):
        self._live = live
        # A committed tick can close the visit without another Fluent frame.
        # Allow delayed and reordered packets to arrive, even after closure.
        for window in self._windows.values():
            if (
                not window.finished.done()
                and window.visit != live
                and now >= window.packets.until_ms + FRAME_MAX_AGE_MS
            ):
                window.packets.close()
                window.finished.set_result(None)

    @property
    def busy(self):
        return self._live is not None or bool(self._windows)

    def observe(self, visit, update, recorded, now):
        self.tick(visit, now)
        if not visit or self.stopping.is_set():
            return
        stamp = update.source
        end = stamp.observed_ms + self.post
        if visit == self._visit:
            # SQL keeps only heartbeat boxes. Count confirmed measurements
            # between heartbeats too, never tentative boxes or predictions.
            window = self._windows.get(visit)
            if window and any(a.reason == "match" for a in update.associations):
                window.packets.extend(end)
            return
        if not recorded:
            return
        self._visit = visit  # A failed attempt cannot restart on every heartbeat.
        self.counts["triggered"] += 1
        if self.main is None:
            self.counts["failed"] += 1
            return
        ring = self.main.ring
        if ring.waiting is not None or len(self._windows) >= 2:
            self.counts["busy"] += 1
            self.counts["failed"] += 1
            return
        # Subscribe before yielding for a reservation or the preceding tail.
        # One pending prefix can outlive ring eviction. No second disk writer.
        ring.waiting = PacketQueue(
            self.main,
            stamp.observed_ms - self.pre,
            now,
            RecordingLimits(),
            until_ms=end,
        )
        window = Window(
            visit, stamp, ring.waiting, asyncio.get_running_loop().create_future()
        )
        self._windows[visit] = window
        task = asyncio.create_task(self._run(window))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    async def _run(self, window):
        packets, ring = window.packets, self.main.ring
        try:
            async with self._writer:
                if not self.stopping.is_set():
                    await self._save(window)
        except StoragePressure:
            self.counts["storage_pressure"] += 1
            self.counts["failed"] += 1
        except Exception:  # noqa: BLE001 - optional media must never retract a report
            self.counts["failed"] += 1
        finally:
            if ring.waiting is packets:
                ring.waiting = None
                packets.discard()
                if ring.recording is None and not ring:
                    ring.discontinuity()
            del self._windows[window.visit]
            self.counts["dropped"] += packets.dropped
            for name in ("peak_bytes", "peak_packets"):
                self.counts[name] = max(self.counts[name], getattr(packets, name))

    async def _save(self, window):
        packets = window.packets
        lease = ExitStack()
        try:
            slot = await asyncio.to_thread(
                lease.enter_context,
                recording_store.reserve(
                    self.files, window.visit, window.trigger, packets.start_ms
                ),
            )
            if self.stopping.is_set():
                return
            job = slot.record(self.source, prefix=packets)
            self.counts["started"] += 1
            try:
                await asyncio.wait(
                    (window.finished, job.task), return_when=asyncio.FIRST_COMPLETED
                )
                if self.stopping.is_set():
                    return
                video = await job.finish(packets.until_ms)
                if self.stopping.is_set():
                    return
                await asyncio.to_thread(slot.publish, video)
                self.counts["published"] += 1
                if slot.replay_skipped:
                    self.counts["replay_skipped"] += 1
                gaps = await asyncio.to_thread(lambda: video.gaps)
                self.counts["gaps"] += len(gaps)
                self.counts["missing_ms"] += sum(g.end_ms - g.start_ms for g in gaps)
            finally:
                if not job.task.done():
                    await job.cancel()
        finally:
            await asyncio.to_thread(lease.close)

    def health(self):
        counts = self.counts.copy()
        counts["in_flight"] = len(self._windows)
        for window in self._windows.values():
            q = window.packets
            counts["pending_bytes"] += q.pending_bytes
            counts["pending_packets"] += len(q.pending)
            counts["dropped"] += q.dropped
            counts["peak_bytes"] = max(counts["peak_bytes"], q.peak_bytes)
            counts["peak_packets"] = max(counts["peak_packets"], q.peak_packets)
        return counts

    async def finish(self):
        # Wake tail waiters, cancel the muxer and drain threaded operations
        # before releasing the pilot guard or closing the catalog connection.
        for window in self._windows.values():
            if not window.finished.done():
                window.finished.set_result(None)

        async def drain():
            await asyncio.gather(*self._tasks, return_exceptions=True)

        _, cancelled = await _finish(drain())
        if cancelled:
            raise cancelled
