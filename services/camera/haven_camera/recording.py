"""Stage silent original video from a single private, unmasked Clear reader."""

import asyncio
import json
import shutil
import tempfile
from collections import deque
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import Field

from .ring import MAX_PACKETS, missing
from .settings import Model
from .video import Gap, Video
from .worker import _finish, worker

if TYPE_CHECKING:
    from .ingest import Buffer


class RecordingLimits(Model, frozen=True):
    queue_bytes: int = Field(64 << 20, ge=1, le=256 << 20)
    queue_packets: int = Field(MAX_PACKETS, ge=1, le=MAX_PACKETS)
    file_bytes: int = Field(256 << 20, ge=1, le=2**32)
    packets: int = Field(65536, ge=1, le=262144)
    segments: int = Field(64, ge=1, le=256)
    write_ms: int = Field(5000, ge=100, le=60000)


class RecordingError(Exception):
    """No files from the failed staging attempt are available for publication."""


@dataclass(frozen=True, slots=True)
class PacketTime:
    """Source ticks in decode order and the corresponding reader observation."""

    pts: int
    dts: int
    duration_ticks: int
    observed_ms: int
    duration_ms: int
    uncertainty_ms: int | None


@dataclass(frozen=True)
class Segment:
    path: Path = field(repr=False)
    size: int
    epoch: int
    codec: str
    width: int
    height: int
    time_base: Fraction
    packets: tuple[PacketTime, ...] = field(repr=False)

    def presentation(self):
        """Decode ordinal, original packet and exclusive end on the review clock."""
        ordered = sorted(enumerate(self.packets, 1), key=lambda pair: pair[1].pts)
        for i, (index, packet) in enumerate(ordered):
            end = packet.observed_ms + max(1, packet.duration_ms)
            if i + 1 < len(ordered):
                following = ordered[i + 1][1]
                # As in PacketRing.replay_ends, account for the reader's 1 ms
                # forward slew only with proof of continuous source video.
                if (
                    following.observed_ms == end + 1
                    and packet.duration_ms > 0
                    and packet.pts + packet.duration_ticks == following.pts
                ):
                    end = following.observed_ms
            yield index, packet, end


@dataclass(frozen=True)
class RecordingIndex:
    """One half-open review interval, including the packets needed to decode it."""

    directory: Path = field(repr=False)
    camera: str
    start_ms: int
    end_ms: int
    segments: tuple[Segment, ...]
    dropped: int

    @property
    def lead_in_ms(self) -> int:
        if not self.segments:
            return 0
        return max(0, self.start_ms - self.segments[0].packets[0].observed_ms)

    @property
    def gaps(self) -> list[Gap]:
        coverage = []
        for segment in self.segments:
            for _, p, end in segment.presentation():
                left = max(self.start_ms, p.observed_ms)
                right = min(self.end_ms, end)
                if left < right:
                    coverage.append((left, right))
        return missing(self.start_ms, self.end_ms, coverage)


@dataclass(frozen=True)
class StagedRecording(RecordingIndex):
    """The caller owns this private directory until publication or disposal."""


async def _exchange(child, item: Video | None, *, setup=False):
    if item is None:
        child.stdin.write(b"end\n")
    else:
        sample = item.sample
        child.stdin.write(sample.header.model_dump_json().encode() + b"\n")
        if setup:
            child.stdin.write(sample.parameters)
        child.stdin.write(sample.data)
    await child.stdin.drain()
    reply = await child.stdout.readline()
    if item is None:
        if not reply:
            raise RecordingError("segment close failed")
        return json.loads(reply)
    if reply != b"ok\n":
        raise RecordingError("packet write failed")


class PacketQueue:
    """One bounded decode-order prefix. Only packets needed for the tail may reach disk."""

    def __init__(self, buffer: "Buffer", start_ms, now, limits, *, until_ms=None):
        ring = buffer.ring
        if ring is None or buffer.stream.masks:
            raise ValueError("expected unmasked buffered video")
        self.buffer = buffer
        self.start_ms = start_ms
        self.limits = limits
        self.until_ms = until_ms
        self.pending: deque[tuple[Video, bool]] = deque()
        self.ready = asyncio.Event()
        self.closed = False
        self._need_key = True
        self._count = self.writable = 0
        self.pending_bytes = self.dropped = 0
        self.peak_bytes = self.peak_packets = 0
        ring.expire(now)
        for item, restart in ring._pre_roll(start_ms):
            self.offer(item, restart)

    def extend(self, until_ms):
        # A later confirmation releases intervening packets, including future
        # reference pictures preceding a wanted B-frame in decode order.
        if self.closed or until_ms <= self.until_ms:
            return
        self.until_ms = until_ms
        for index, (item, _) in enumerate(reversed(self.pending)):
            if item.observed_ms < until_ms:
                self.writable = len(self.pending) - index
                self.ready.set()
                break

    def close(self):
        self.closed = True
        self.ready.set()

    def discard(self):
        self.close()
        self.pending.clear()
        self.pending_bytes = self.writable = 0

    def offer(self, item: Video, restart: bool):
        """Never wait on the muxer. A dropped reference invalidates dependents."""
        if self.closed:
            return
        h = item.sample.header
        self._need_key |= restart
        if (
            (self._need_key and not h.keyframe)
            or h.codec not in {"h264", "hevc"}
            or not item.sample.parameters
            or h.dts is None
            or not h.duration_ticks
            or len(self.pending) >= self.limits.queue_packets
            or self.pending_bytes + item.size > self.limits.queue_bytes
            or self._count >= self.limits.packets
        ):
            self.dropped += 1
            self._need_key = True
            return
        self.pending.append((item, self._need_key))
        self.pending_bytes += item.size
        self._count += 1
        self._need_key = False
        self.peak_bytes = max(self.peak_bytes, self.pending_bytes)
        self.peak_packets = max(self.peak_packets, len(self.pending))
        if self.until_ms is None or item.observed_ms < self.until_ms:
            self.writable = len(self.pending)
            self.ready.set()


class Recording:
    """One nonblocking producer, one cancellable writer and no RGB queue."""

    def __init__(
        self,
        buffer: "Buffer",
        root: Path,
        start_ms: int,
        now: int,
        limits: RecordingLimits,
        *,
        prefix: PacketQueue | None = None,
    ):
        ring = buffer.ring
        if ring is None or buffer.stream.masks:
            raise ValueError("expected unmasked buffered video")
        if ring.recording is not None or ring.waiting is not prefix:
            raise RuntimeError("already recording")
        if prefix is not None and (
            prefix.buffer is not buffer
            or prefix.start_ms != start_ms
            or prefix.limits.model_copy(update={"file_bytes": limits.file_bytes})
            != limits
        ):
            raise ValueError("invalid recording prefix")
        self.queue = prefix or PacketQueue(buffer, start_ms, now, limits)
        self._start = start_ms
        self._camera = buffer.stream.camera
        self._end: int | None = None
        self._limits = limits

        def release(task):
            ring.recording = None
            if not ring and ring.waiting is None:
                ring.discontinuity()
            self.queue.discard()
            if not task.cancelled():
                # Observe early failures even if capture stops before finish.
                task.exception()

        self.task = asyncio.create_task(self._run(root))
        self.task.add_done_callback(release)
        ring.waiting = None
        ring.recording = self

    @property
    def pending_bytes(self):
        return self.queue.pending_bytes

    @property
    def dropped(self):
        return self.queue.dropped

    async def finish(self, end_ms: int) -> StagedRecording:
        """Stop admission now. Keep all decode dependencies outside the review window."""
        if self._end is not None or end_ms <= self._start:
            raise ValueError("invalid recording end")
        self._end = end_ms
        self.queue.close()
        return await self.task

    async def cancel(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def _available(self):
        while not self.queue.writable and self._end is None:
            self.queue.ready.clear()
            await self.queue.ready.wait()
        return bool(self.queue.writable)

    async def _segment(self, path, remaining):
        timeout = self._limits.write_ms / 1000
        times = []
        first = self.queue.pending[0][0]
        epoch, header = first.epoch, first.sample.header
        del first
        async with worker("haven_camera.remux") as child:
            child.stdin.write(json.dumps([str(path), remaining]).encode() + b"\n")
            while True:
                item, setup = self.queue.pending[0]
                await asyncio.wait_for(_exchange(child, item, setup=setup), timeout)
                h = item.sample.header
                times.append(
                    PacketTime(
                        h.pts,
                        h.dts,
                        h.duration_ticks,
                        item.observed_ms,
                        h.duration_ms,
                        item.uncertainty_ms,
                    )
                )
                self.queue.pending.popleft()
                self.queue.pending_bytes -= item.size
                self.queue.writable -= 1
                del item
                if not await self._available() or self.queue.pending[0][1]:
                    break
            size, width, height = await asyncio.wait_for(
                _exchange(child, None), timeout
            )
            if not 0 < size <= remaining:
                raise RecordingError("invalid recording size")
        return Segment(
            path,
            size,
            epoch,
            header.codec,
            width,
            height,
            Fraction(header.numerator, header.denominator),
            tuple(times),
        )

    async def _run(self, root):
        # A cancelled mkdir must not leave an unowned staging directory.
        directory, cancelled = await _finish(
            asyncio.to_thread(tempfile.mkdtemp, dir=root, prefix="clear-")
        )
        directory = Path(directory)
        try:
            if cancelled:
                raise cancelled
            remaining = self._limits.file_bytes
            segments = []
            while await self._available():
                if len(segments) >= self._limits.segments or not remaining:
                    raise RecordingError("recording limit")
                segment = await self._segment(
                    directory / f"{len(segments)}.mp4", remaining
                )
                remaining -= segment.size
                segments.append(segment)
            return StagedRecording(
                directory,
                self._camera,
                self._start,
                self._end,
                tuple(segments),
                self.dropped,
            )
        except BaseException:
            await _finish(asyncio.to_thread(shutil.rmtree, directory))
            raise
