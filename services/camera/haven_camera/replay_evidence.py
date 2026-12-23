"""Bounded evidence requests from committed replay or pilot sightings."""

import asyncio
from collections import Counter
from dataclasses import dataclass
from functools import partial
from itertools import groupby
from queue import SimpleQueue
from uuid import UUID

from .encoding import MAX_CLIP_MS
from .evidence import Unavailable
from .media_volume import StoragePressure
from .tracking import MAX_TRACKS
from .video import Timestamp


@dataclass
class Window:
    member: UUID
    track: UUID
    trigger: Timestamp
    start: int
    end: int
    limit: int


class ReplayEvidence:
    """One camera, one catalog worker. Queue timestamps, never a history of RGB."""

    def __init__(self, source, files, config, stopping):
        self.source, self.files, self.stopping = source, files, stopping
        self.camera = config.camera.id
        self.media = config.camera.media
        self.pre = config.capture.pre_roll_s * 1000
        self.post = config.capture.post_roll_s * 1000
        self.loop = asyncio.get_running_loop()
        self.counts = Counter()
        self.pending = asyncio.Queue(maxsize=32)
        self.windows: dict[UUID, Window] = {}
        self.through: dict[UUID, int] = {}
        self.floor = source.buffers[self.camera, "main"].start_ms
        self.visit = None
        self.closing = False
        self.task = asyncio.create_task(self._run())

    def _offer(self, job):
        if self.task.done():
            self.task.result()
        try:
            self.pending.put_nowait(job)
        except asyncio.QueueFull:
            self.counts["busy"] += 1

    def face(self, owner, decision):
        if self.media.save_stills and decision.crop:
            self._offer((owner, decision))

    def observe(self, visit, update, recorded):
        if not self.media.save_clips:
            return
        stamp = update.source
        now = stamp.observed_ms
        # Never extend an old member into a continuation or across scan loss.
        boundary = update.coverage == "gap" or (self.visit and visit != self.visit)
        self.visit = visit
        for member, window in list(self.windows.items()):
            if boundary or now >= window.end:
                if boundary:
                    window.end = min(window.end, now)
                self.through[member] = window.end
                self._offer(self.windows.pop(member))
        if boundary:
            self.floor = now
            self.through.clear()
        self.through = {m: t for m, t in self.through.items() if t > now - self.pre}
        if update.coverage == "gap":
            self.floor = now + 1
            return

        for member, track in recorded.items():
            if member not in self.windows:
                if len(self.windows) >= MAX_TRACKS:
                    self.counts["busy"] += 1
                    continue
                # Leave time for decoding before the first packet ages out.
                span = min(MAX_CLIP_MS, (self.pre + self.post) * 3 // 4)
                start = max(
                    self.floor,
                    self.through.pop(member, 0),
                    now - min(self.pre, span * 3 // 4),
                )
                self.windows[member] = Window(
                    member, track, stamp, start, now, start + span
                )
            window = self.windows[member]
            window.end = min(window.limit, now + max(1, self.post))

    async def before_prepare(self, ready: float):
        """Give already queued stills and clips the first use of the decoder."""
        remaining = ready - self.loop.time()
        if remaining > 0:
            try:
                await asyncio.wait_for(self.pending.join(), remaining)
            except asyncio.TimeoutError:
                # Admission still rejects a busy camera at the batch boundary.
                pass

    async def finish(self):
        if not self.stopping.is_set():
            for window in self.windows.values():
                self._offer(window)
        self.windows.clear()
        self.closing = True
        if self.pending.empty():
            self.pending.put_nowait(None)
        try:
            await asyncio.shield(self.task)
        except asyncio.CancelledError:
            # Invalidate delayed checks and drain the storage thread before
            # its dedicated connection or the capture loop can disappear.
            self.stopping.set()
            await self.task
            raise

    async def _run(self):
        sweep = self.loop.time() + 60
        try:
            while not self.stopping.is_set():
                if self.closing and self.pending.empty():
                    break
                if self.loop.time() >= sweep:
                    await asyncio.to_thread(self.files.sweep)
                    sweep = self.loop.time() + 60
                try:
                    job = await asyncio.wait_for(self.pending.get(), 1)
                except asyncio.TimeoutError:
                    continue
                try:
                    if job is None:
                        break
                    if isinstance(job, Window):
                        await self._clip(job)
                    else:
                        await self._still(*job)
                except StoragePressure:
                    self.counts["storage_pressure"] += 1
                except Unavailable:
                    self.counts["unavailable"] += 1
                except (OSError, EOFError, ValueError):
                    self.counts["media_error"] += 1
                finally:
                    self.pending.task_done()
        except Exception:
            self.stopping.set()
            raise

    def _current(self, trigger, picture):
        # Called from the store thread, including just before publication.
        async def check():
            preview = self.source.buffers[trigger.stream]
            return (
                not self.stopping.is_set()
                and trigger.session is preview.session
                and trigger.epoch == preview.epoch
                and picture.stream == (self.camera, "main")
                and self.source.current(picture)
            )

        return asyncio.run_coroutine_threadsafe(check(), self.loop).result(3)

    async def _still(self, owner, decision):
        stamp = decision.main
        if not self.source.current(stamp):
            raise Unavailable
        frames = []
        at = stamp.observed_ms
        gaps = await self.source.recover(self.camera, at, at + 1, frames.append)
        if gaps or len(frames) != 1 or frames[0].timestamp() != stamp:
            raise Unavailable
        await asyncio.to_thread(
            self.files.save_still,
            frames[0],
            (owner,),
            current=partial(self._current, decision.sub),
            track_id=decision.key[0],
            crop=decision.crop,
            thumbnail=True,
            known=decision.result.outcome == "identified",
        )
        self.counts["stills"] += 1

    async def _clip(self, window):
        # Backpressure applies to the recovery child only. Leave room for
        # the end marker even if encoding stops while the pipe is full.
        frames = SimpleQueue()
        slots = asyncio.Semaphore(2)

        async def emit(picture):
            await slots.acquire()
            frames.put(picture)

        def pictures():
            while (picture := frames.get()) is not None:
                self.loop.call_soon_threadsafe(slots.release)
                yield picture

        async def recover():
            try:
                gaps = await self.source.recover(
                    self.camera, window.start, window.end, emit
                )
                self.counts["gaps"] += len(gaps)
            finally:
                frames.put(None)

        producer = asyncio.create_task(recover())
        try:
            await asyncio.to_thread(self._save_intervals, window, pictures())
        finally:
            if not producer.done():
                producer.cancel()
            await asyncio.gather(producer, return_exceptions=True)
        producer.result()

    def _save_intervals(self, window, pictures):
        previous = None
        part = 0

        def interval(frame):
            nonlocal previous, part
            if frame.epoch != window.trigger.epoch or not frame.duration_ms:
                previous = None
                return None
            if previous is None or not (
                previous.observed_ms
                < frame.observed_ms
                <= previous.observed_ms + previous.duration_ms
            ):
                part += 1
            previous = frame
            return part

        for key, group in groupby(pictures, interval):
            if key is None:
                self.counts["invalid"] += 1
                continue
            try:
                self.files.save_clip(
                    group,
                    (window.member,),
                    current=partial(self._current, window.trigger),
                    track_id=window.track,
                )
                self.counts["clips"] += 1
            except Unavailable:
                # A pre-roll fragment without a sighting has no valid owner.
                self.counts["unavailable"] += 1
            except ValueError:
                self.counts["incomplete"] += 1
