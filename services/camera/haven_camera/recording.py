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
            for p in segment.packets:
                left = max(self.start_ms, p.observed_ms)
                right = min(self.end_ms, p.observed_ms + max(1, p.duration_ms))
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


class Recording:
    """One nonblocking producer, one cancellable writer and no RGB queue."""

    def __init__(
        self,
        buffer: "Buffer",
        root: Path,
        start_ms: int,
        now: int,
        limits: RecordingLimits,
    ):
        ring = buffer.ring
        if ring is None or buffer.stream.masks:
            raise ValueError("expected unmasked buffered video")
        if ring.recording is not None:
            raise RuntimeError("already recording")
        ring.expire(now)
        self._start = start_ms
        self._camera = buffer.stream.camera
        self._end: int | None = None
        self._limits = limits
        self._pending: deque[tuple[Video, bool]] = deque()
        self._ready = asyncio.Event()
        self._need_key = True
        self._count = 0
        self.pending_bytes = self.dropped = 0

        def release(task):
            ring.recording = None
            if not ring:
                ring.discontinuity()
            self._pending.clear()
            self.pending_bytes = 0
            if not task.cancelled():
                # Observe early failures even if capture stops before finish.
                task.exception()

        self.task = asyncio.create_task(self._run(root))
        self.task.add_done_callback(release)
        ring.recording = self
        for item, restart in ring._pre_roll(start_ms):
            self._offer(item, restart)

    def _offer(self, item: Video, restart: bool):
        """Never wait on the muxer. A dropped reference invalidates dependents."""
        if self._end is not None or self.task.done():
            return
        h = item.sample.header
        self._need_key |= restart
        if (
            (self._need_key and not h.keyframe)
            or h.codec not in {"h264", "hevc"}
            or not item.sample.parameters
            or h.dts is None
            or not h.duration_ticks
            or len(self._pending) >= self._limits.queue_packets
            or self.pending_bytes + item.size > self._limits.queue_bytes
            or self._count >= self._limits.packets
        ):
            self.dropped += 1
            self._need_key = True
            return
        self._pending.append((item, self._need_key))
        self.pending_bytes += item.size
        self._count += 1
        self._need_key = False
        self._ready.set()

    async def finish(self, end_ms: int) -> StagedRecording:
        """Stop admission now. Keep all decode dependencies outside the review window."""
        if self._end is not None or end_ms <= self._start:
            raise ValueError("invalid recording end")
        self._end = end_ms
        self._ready.set()
        return await self.task

    async def cancel(self):
        self.task.cancel()
        await asyncio.gather(self.task, return_exceptions=True)

    async def _available(self):
        while not self._pending and self._end is None:
            self._ready.clear()
            await self._ready.wait()
        return bool(self._pending)

    async def _segment(self, path, remaining):
        timeout = self._limits.write_ms / 1000
        times = []
        first = self._pending[0][0]
        epoch, header = first.epoch, first.sample.header
        del first
        async with worker("haven_camera.remux") as child:
            child.stdin.write(json.dumps([str(path), remaining]).encode() + b"\n")
            while True:
                item, setup = self._pending[0]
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
                self._pending.popleft()
                self.pending_bytes -= item.size
                del item
                if not await self._available() or self._pending[0][1]:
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
