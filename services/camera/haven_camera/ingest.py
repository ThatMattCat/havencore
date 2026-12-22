"""Private video input. Run one supervisor outside the API and inference loops."""

import asyncio
import json
import os
import random
import sys
import time
from collections import Counter, deque
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path

from pydantic import Field

from .domain import Manifest
from .settings import Model
from .video import MAX_PAYLOAD, Header, Sample, Stream, StreamKey


def _now() -> int:
    return time.monotonic_ns() // 1_000_000


class Limits(Model, frozen=True):
    """Per-reader bounds. Unconsumed packets cannot borrow another stream's space."""

    open_ms: int = Field(8000, ge=100, le=60000)
    stall_ms: int = Field(3000, ge=100, le=60000)
    max_age_ms: int = Field(1000, ge=1, le=10000)
    queue_bytes: int = Field(2 * MAX_PAYLOAD, ge=1, le=64 * 1024 * 1024)
    queue_items: int = Field(16, ge=1, le=128)


@dataclass(frozen=True)
class Video:
    stream: StreamKey
    epoch: int
    sequence: int
    observed_ms: int
    observed_at: datetime
    received_at: datetime
    sample: Sample

    @property
    def size(self) -> int:
        return len(self.sample.data) + len(self.sample.parameters)


@dataclass(frozen=True)
class Gap:
    reason: str
    start_ms: int
    end_ms: int | None = None


class Buffer:
    """One epoch at a time. The producer never waits for the consumer."""

    def __init__(self, stream: Stream, limits: Limits, start_ms: int):
        self.stream = stream
        self.limits = limits
        self.epoch = 1
        self.start_ms = start_ms
        self.last_ms: int | None = None
        self.gaps: deque[Gap] = deque(maxlen=32)
        self.counts: Counter[str] = Counter()
        self.pending: deque[Video] = deque()
        self.pending_bytes = 0
        self._format = None
        self._last_order: int | None = None
        self._offset = 0
        self._sampled: int | None = None

    def _pop(self) -> Video:
        item = self.pending.popleft()
        self.pending_bytes -= item.size
        return item

    def reset(self, reason: str, now: int) -> None:
        """Invalidate both pending and already issued work immediately."""
        if not self.gaps or self.gaps[-1].end_ms is not None:
            start = self.last_ms if self.last_ms is not None else self.start_ms
            self.gaps.append(Gap(reason, start))
        self.counts[reason] += 1
        self.counts["flushed"] += len(self.pending)
        self.pending.clear()
        self.pending_bytes = 0
        self.epoch += 1
        self.start_ms = now
        self.last_ms = self._format = self._last_order = self._sampled = None

    def current(self, item: Video, now: int) -> bool:
        return (
            item.stream == self.stream.key
            and item.epoch == self.epoch
            and self.last_ms is not None
            and now - self.last_ms <= self.limits.stall_ms
            and item.sample.header.arrival_ms >= self.start_ms
            and now - min(item.observed_ms, item.sample.header.arrival_ms)
            <= self.limits.max_age_ms
        )

    def take(self, now: int) -> Video | None:
        while self.pending:
            item = self._pop()
            if self.current(item, now):
                return item
            self.counts["expired"] += 1
        return None

    def push(self, sample: Sample, now: int) -> bool:
        """Use DTS for compressed ordering. Never sort B-frames by PTS."""
        h = sample.header
        arrival = h.arrival_ms
        order = h.millis(h.pts if h.dts is None else h.dts)
        if not self.start_ms <= arrival <= now or now - arrival > min(
            self.limits.max_age_ms, self.limits.stall_ms
        ):
            self.counts["stale"] += 1
            return False
        if self.last_ms is not None and arrival < self.last_ms:
            self.counts["stale"] += 1
            return False
        if self._last_order is not None:
            delta = order - self._last_order
            if delta <= -self.limits.stall_ms:
                raise ClockReset
            if delta <= 0 or now - (order + self._offset) > self.limits.max_age_ms:
                self.counts["stale"] += 1
                return False
            if sample.format != self._format:
                self.reset("format", arrival)
            elif (
                delta > self.limits.stall_ms
                or order + self._offset - arrival > self.limits.max_age_ms
            ):
                self.reset("jump", arrival)
        if self._last_order is None:
            self._format = sample.format
            self._offset = arrival - order
        self._last_order = order
        self.last_ms = arrival
        self.counts["received"] += 1
        if self.gaps and self.gaps[-1].end_ms is None:
            gap = self.gaps.pop()
            self.gaps.append(Gap(gap.reason, gap.start_ms, arrival))
        if (
            self.stream.role == "sub"
            and self._sampled is not None
            and (order - self._sampled) * self.stream.detect_fps < 1000
        ):
            self.counts["sampled_out"] += 1
            return False
        self._sampled = order
        observed = self._offset + h.millis(h.pts)
        received = datetime.now(timezone.utc) - timedelta(milliseconds=now - arrival)
        item = Video(
            self.stream.key,
            self.epoch,
            self.counts["received"],
            observed,
            received + timedelta(milliseconds=observed - arrival),
            received,
            sample,
        )
        return self._enqueue(item)

    def _enqueue(self, item: Video) -> bool:
        if item.size > self.limits.queue_bytes:
            self.counts["oversized"] += 1
            return False
        capacity = 1 if self.stream.role == "sub" else self.limits.queue_items
        while (
            len(self.pending) >= capacity
            or self.pending_bytes + item.size > self.limits.queue_bytes
        ):
            self._pop()
            self.counts["overwritten"] += 1
        self.pending.append(item)
        self.pending_bytes += item.size
        return True


class ClockReset(Exception):
    """Reconnect before accepting a regressed source clock."""


@asynccontextmanager
async def _decoder(stream: Stream, origin: int):
    # Never place an endpoint on the command line or log native diagnostics.
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "haven_camera.decoder",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        # The child needs its package, never other cameras' secrets or DB access.
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        limit=4096,
    )
    try:
        fixture = isinstance(stream.source, Path)
        request = {
            "source": str(stream.source)
            if fixture
            else stream.source.get_secret_value(),
            "role": stream.role,
            "origin_ms": origin if fixture else None,
        }
        process.stdin.write(json.dumps(request).encode())
        process.stdin.close()
        yield process.stdout
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        # Drain a partial frame as well. A full pipe can otherwise block wait().
        while await process.stdout.read(65536):
            pass
        # Keep a timer armed while reaping. In an isolated runtime the
        # child watcher's wakeup socket may be disabled even for local IPC.
        while process.returncode is None:
            await asyncio.sleep(0.01)
        await process.wait()


async def _read(pipe: asyncio.StreamReader, stream: Stream) -> Sample | None:
    line = await pipe.readline()
    if line == b"end\n":
        return None
    header = Header.model_validate_json(line)
    if stream.role == "sub" and header.size != header.width * header.height * 3:
        raise ValueError("invalid RGB length")
    parameters = await pipe.readexactly(header.parameters_size)
    return Sample(header, parameters, await pipe.readexactly(header.size))


def _backoff(failures: int) -> float:
    ceiling = min(30.0, 0.5 * 2 ** min(failures, 6))
    return random.uniform(ceiling / 2, ceiling)


class Supervisor:
    """One child per stream, with round-robin delivery to a single dispatcher."""

    manifest = Manifest("pyav", 1, (), "rgb24 or compressed video", "stream/v1")

    def __init__(self, streams: list[Stream], limits: Limits | None = None):
        if not 1 <= len(streams) <= 64 or len({s.key for s in streams}) != len(streams):
            raise ValueError("expected 1-64 unique camera and role pairs")
        self._streams = tuple(streams)
        self._limits = limits or Limits()
        self._stopped = False
        self._ready = asyncio.Event()
        self._order = deque(s.key for s in streams)
        self._tasks: dict[StreamKey, asyncio.Task] = {}
        self.buffers: dict[StreamKey, Buffer] = {}

    async def __aenter__(self):
        if self.buffers:
            raise RuntimeError("supervisor already used")
        if find_spec("av") is None:
            raise RuntimeError("install the video extra before starting readers")
        start = _now()
        for stream in self._streams:
            buffer = self.buffers[stream.key] = Buffer(stream, self._limits, start)
            self._tasks[stream.key] = asyncio.create_task(self._run(buffer, start))
        return self

    async def __aexit__(self, *_):
        self._stopped = True
        for task in self._tasks.values():
            task.cancel()
        for buffer in self.buffers.values():
            buffer.reset("stopped", _now())
        self._ready.set()
        results = await asyncio.gather(*self._tasks.values(), return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result

    def healthy(self) -> bool:
        now = _now()
        return bool(self.buffers) and all(
            b.last_ms is not None
            and now - b.last_ms <= b.limits.stall_ms
            and not self._tasks[key].done()
            for key, b in self.buffers.items()
        )

    def current(self, item: Video) -> bool:
        """Check again before using a result from asynchronous work."""
        buffer = self.buffers.get(item.stream)
        return not self._stopped and buffer is not None and buffer.current(item, _now())

    async def next(self) -> Video | None:
        """Return None once every finite fixture is exhausted or stopped."""
        while self.buffers and not self._stopped:
            for _ in range(len(self._order)):
                key = self._order[0]
                self._order.rotate(-1)
                if item := self.buffers[key].take(_now()):
                    return item
            if all(t.done() for t in self._tasks.values()):
                return None
            self._ready.clear()
            await self._ready.wait()
        return None

    async def _pump(self, buffer: Buffer, pipe: asyncio.StreamReader, began: int):
        # Only fresh, ordered input renews the deadline. Duplicates or delayed
        # data arriving continuously must not keep a dead camera healthy.
        deadline = began + buffer.limits.open_ms
        while not self._stopped:
            sample = await asyncio.wait_for(
                _read(pipe, buffer.stream), (deadline - _now()) / 1000
            )
            if self._stopped or sample is None:
                return
            if buffer.push(sample, _now()):
                self._ready.set()
            del sample
            if buffer.last_ms is not None:
                deadline = buffer.last_ms + buffer.limits.stall_ms

    async def _run(self, buffer: Buffer, origin: int):
        failures = 0
        try:
            while not self._stopped:
                began = _now()
                buffer.start_ms = began if buffer.epoch > 1 else origin
                buffer.counts["opens"] += 1
                try:
                    async with _decoder(buffer.stream, origin) as pipe:
                        await self._pump(buffer, pipe, began)
                    if isinstance(buffer.stream.source, Path):
                        buffer.counts["ended"] += 1
                        return
                    reason = "disconnected"
                except asyncio.TimeoutError:
                    reason = "stall"
                except ClockReset:
                    reason = "jump"
                except (OSError, ValueError, EOFError, OverflowError):
                    reason = "decoder_error"
                if self._stopped:
                    return
                if buffer.last_ms is not None and buffer.last_ms - began >= 10000:
                    failures = 0
                buffer.reset(reason, _now())
                await asyncio.sleep(_backoff(failures))
                failures += 1
        finally:
            self._ready.set()
