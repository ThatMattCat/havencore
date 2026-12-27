"""Private video input. Run one supervisor outside the API and inference loops."""

import asyncio
import json
import os
import time
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, nullcontext
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path

from pydantic import Field

from .domain import Manifest
from .encoding import Crop
from .recording import PacketQueue, Recording, RecordingLimits
from .recovery import Preview, RegionSink, Sink, decode
from .ring import PacketRing, missing
from .settings import FACE_ALIGNMENT_MS, FRAME_MAX_AGE_MS, Model
from .video import (
    MAX_PAYLOAD,
    Gap,
    Header,
    Picture,
    Sample,
    Stream,
    StreamKey,
    Timestamp,
    Video,
)
from .worker import backoff as _backoff
from .worker import worker


# Clear packets may trail their timestamps by this much before the reader
# starts a new epoch. Lateness alone never drops recorded video.
CLEAR_DRIFT_MS = 5000


def _now() -> int:
    return time.monotonic_ns() // 1_000_000


class Limits(Model, frozen=True):
    """Per-reader bounds. Unconsumed packets cannot borrow another stream's space."""

    open_ms: int = Field(8000, ge=100, le=60000)
    stall_ms: int = Field(3000, ge=100, le=60000)
    max_age_ms: int = Field(FRAME_MAX_AGE_MS, ge=1, le=10000)
    queue_bytes: int = Field(2 * MAX_PAYLOAD, ge=1, le=64 * 1024 * 1024)
    queue_items: int = Field(16, ge=1, le=128)
    decode_ms: int = Field(10000, ge=100, le=60000)
    decoders: int = Field(2, ge=1, le=4)
    wait_for_keyframe: bool = False
    reconnect: bool = True


class SampleClock:
    """Keep fractional phase across ordered samples without catching up after gaps."""

    def __init__(self, fps: int):
        self._fps = fps
        self._next: int | None = None

    def take(self, at: int) -> bool:
        """Advance only when this sample reaches the next scheduled tick."""
        # Restarting the interval on each accepted frame can halve 15 fps
        # (66/67 ms), or reduce a 10 fps request to 7.5 fps.
        tick = at * self._fps
        if self._next is None or tick >= self._next + 1000:
            self._next = tick
        if tick + self._fps - 1 < self._next:
            return False
        self._next += 1000
        return True


class Buffer:
    """One epoch at a time. The producer never waits for the consumer."""

    def __init__(
        self, stream: Stream, limits: Limits, start_ms: int, *, fixture_utc=None
    ):
        self.stream = stream
        if stream.stall_ms:
            limits = limits.model_copy(update={"stall_ms": stream.stall_ms})
        self.limits = limits
        self.session = object()
        self.ring = PacketRing(stream.ring) if stream.ring else None
        self.epoch = 1
        self.start_ms = start_ms
        self._fixture_utc = fixture_utc
        self.last_ms: int | None = None
        self.gaps: deque[Gap] = deque(maxlen=32)
        self.counts: Counter[str] = Counter()
        self.pending: deque[Video] = deque()
        self.pending_bytes = 0
        self._format = None
        self._opening_format = None
        self.format_changes: tuple[str, ...] = ()
        self._last_order: int | None = None
        self._offset = 0
        self._slew_ms = 0
        self._clock = SampleClock(stream.detect_fps)

    @property
    def dimensions(self) -> tuple[int, int] | None:
        return self._format[2:4] if self._format else None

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
        if self.ring is not None:
            self.ring.clear()
        self.epoch += 1
        self.start_ms = now
        self.last_ms = self._format = self._last_order = None
        self._clock = SampleClock(self.stream.detect_fps)
        self._opening_format = None

    def current(self, item: Video, now: int) -> bool:
        return (
            item.stream == self.stream.key
            and item.session is self.session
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

    def _stale(self, why: str = "other") -> bool:
        self.counts["stale"] += 1
        self.counts["stale_" + why] += 1
        if self.ring is not None:
            self.ring.discontinuity()
        return False

    def push(self, sample: Sample, now: int) -> bool:
        """Use DTS for compressed ordering. Never sort B-frames by PTS."""
        h = sample.header
        arrival = h.arrival_ms
        order = h.millis(h.pts if h.dts is None else h.dts)
        # A picture beyond a hole can arrive with the preceding group's DTS.
        # Keep that group until the ordered clock jumps or the watchdog fires.
        if (
            self.ring is not None
            and abs(h.millis(h.pts) - order) > self.limits.stall_ms
        ):
            return self._stale("pts")
        # A late Clear packet is still good video for the recording. Only the
        # live Fluent picture has to be fresh.
        buffered = self.ring is not None
        if not self.start_ms <= arrival <= now or (
            not buffered
            and now - arrival > min(self.limits.max_age_ms, self.limits.stall_ms)
        ):
            return self._stale("arrival")
        if self.last_ms is not None and arrival < self.last_ms:
            return self._stale("order")
        # The walk can join mid-GOP. Until the first keyframe no main
        # packet is usable, so don't start the clock or extend open_ms.
        if (
            self.limits.wait_for_keyframe
            and self.ring is not None
            and self.last_ms is None
        ):
            if self._opening_format and sample.format != self._opening_format:
                changes = sample.changed_fields(self._opening_format)
                if changes != ("parameters",):
                    self.format_changes = changes
                    self.reset("format", arrival)
                    return False
                self.counts["startup_parameters"] += 1
            self._opening_format = None if h.keyframe else sample.format
            if not h.keyframe:
                self.counts["before_keyframe"] += 1
                return False
        ticks = h.pts if h.dts is None else h.dts
        last_ticks = getattr(self, "_last_ticks", None)
        if (
            buffered
            and self._last_order is not None
            and last_ticks is not None
            and -self.limits.stall_ms < order - self._last_order <= 0
        ):
            # This camera sometimes stamps two consecutive Clear frames with
            # the same time. Both are real pictures: keep the second, one
            # millisecond later, so the recording stays in order.
            step = -(-h.denominator // (h.numerator * 1000))
            shift = last_ticks + step - ticks
            h = h.model_copy(
                update={"pts": h.pts + shift, "dts": None if h.dts is None else h.dts + shift}
            )
            sample = Sample(h, sample.parameters, sample.data)
            ticks += shift
            order = h.millis(ticks)
            self.counts["retimed"] += 1
        if self._last_order is not None:
            delta = order - self._last_order
            if delta <= -self.limits.stall_ms:
                raise ClockReset
            late = now - (order + self._offset)
            if delta <= 0 or (not buffered and late > self.limits.max_age_ms):
                return self._stale("dts" if delta <= 0 else "late")
            if buffered and abs(late) > self.limits.max_age_ms:
                self.counts["late"] += 1
            changes = (
                sample.changed_fields(self._format) if sample.format != self._format else ()
            )
            if buffered and h.keyframe and changes == ("parameters",):
                # Some cameras (Reolink Duo 2) alternate between two sets of
                # codec headers from one key frame to the next. Every key
                # frame carries its own, so the video is continuous.
                self._format = sample.format
                self.counts["parameters"] += 1
                changes = ()
            if changes:
                self.format_changes = changes
                self.reset("format", arrival)
            elif (
                delta > self.limits.stall_ms
                or (not buffered and order + self._offset - arrival > self.limits.max_age_ms)
                # The camera clock has drifted too far for the slow correction.
                or (buffered and abs(late) > CLEAR_DRIFT_MS)
            ):
                self.reset("jump", arrival)
        if self._last_order is None:
            self._format = sample.format
            self._offset = arrival - order
            self._slew_ms = arrival
        # Follow slow source drift at most 1 ms/s. Charge the remaining
        # arrival jitter to this frame instead of moving the clock abruptly.
        residual = arrival - order - self._offset
        allowance = (arrival - self._slew_ms) // 1000
        if allowance:
            self._offset += max(-allowance, min(allowance, residual))
            self._slew_ms += allowance * 1000
        if self.stream.timing and (
            now - (order + self._offset - self.stream.timing.delay_ms)
            > self.limits.max_age_ms
        ):
            return self._stale()
        self._last_order = order
        self._last_ticks = ticks
        self.last_ms = arrival
        self.counts["received"] += 1
        if self.gaps and self.gaps[-1].end_ms is None:
            gap = self.gaps.pop()
            self.gaps.append(Gap(gap.reason, gap.start_ms, arrival))
        if self.stream.role == "sub" and not self._clock.take(order):
            self.counts["sampled_out"] += 1
            return False
        observed = self._offset + h.millis(h.pts)
        uncertainty = None
        if isinstance(self.stream.source, Path) and h.presentation_ms is not None:
            observed = h.presentation_ms
            uncertainty = 1
        elif timing := self.stream.timing:
            observed -= timing.delay_ms
            uncertainty = timing.error_ms(residual)
        received = datetime.now(timezone.utc) - timedelta(milliseconds=now - arrival)
        if self._fixture_utc is not None and h.presentation_ms is not None:
            # Paired fixtures have a common presentation clock. Per-packet
            # wall-clock rounding can put the sighting just before its clip.
            received = self._fixture_utc + timedelta(milliseconds=arrival)
        item = Video(
            self.stream.key,
            self.epoch,
            self.counts["received"],
            observed,
            received + timedelta(milliseconds=observed - arrival),
            received,
            uncertainty,
            self.session,
            sample,
        )
        if self.ring is not None:
            self.ring.append(item, now)
            return False  # Buffered packets never reach the dispatcher.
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


class ClockReset(ValueError):
    """Reconnect before accepting a regressed source clock."""


@asynccontextmanager
async def _decoder(stream: Stream, origin: int, tap=None):
    # The sound test (see ``sound``) gets a pipe of its own from a Fluent
    # reader: the child writes to it and ``tap`` takes the reading end.
    # Without a tap the child is started and asked exactly as before.
    heard = said = None
    if tap and stream.role == "sub":
        try:
            heard, said = os.pipe()
        except OSError:
            pass  # no sound from this reader
    try:
        async with worker(
            "haven_camera.decoder", pass_fds=() if said is None else (said,)
        ) as process:
            fixture = isinstance(stream.source, Path)
            request = {
                "source": str(stream.source)
                if fixture
                else stream.source.get_secret_value(),
                "role": stream.role,
                "keyframes": stream.keyframes,
                "masks": [m.model_dump() for m in stream.masks],
                "origin_ms": origin if fixture else None,
            }
            if said is not None:
                request["sound_fd"] = said
                os.close(said)  # the child holds its own copy
                said = None
                try:
                    tap(stream.key, heard)
                    heard = None  # the tap closes it
                except Exception:  # noqa: BLE001 - sound never stops video
                    pass
            process.stdin.write(json.dumps(request).encode())
            process.stdin.close()
            yield process.stdout
    finally:
        for fd in (heard, said):
            if fd is not None:
                os.close(fd)


async def _read(pipe: asyncio.StreamReader, stream: Stream) -> Sample | None:
    line = await pipe.readline()
    if line == b"end\n":
        return None
    header = Header.model_validate_json(line)
    if stream.role == "sub" and header.size != header.width * header.height * 3:
        raise ValueError("invalid RGB length")
    parameters = await pipe.readexactly(header.parameters_size)
    return Sample(header, parameters, await pipe.readexactly(header.size))


class Supervisor:
    """One child per stream, with round-robin delivery to a single dispatcher."""

    manifest = Manifest("pyav", 1, (), "rgb24 or compressed video", "stream/v1")

    def __init__(self, streams: list[Stream], limits: Limits | None = None, *, tap=None):
        if not 1 <= len(streams) <= 64 or len({s.key for s in streams}) != len(streams):
            raise ValueError("expected 1-64 unique camera and role pairs")
        masks = {}
        for stream in streams:
            if masks.setdefault(stream.camera, stream.masks) != stream.masks:
                raise ValueError("camera roles must share the same masks")
        self._streams = tuple(s.model_copy(deep=True) for s in streams)
        self._limits = limits or Limits()
        # Called with (stream key, pipe) for each opened Fluent reader's sound.
        self._tap = tap
        self._stopped = False
        self._ready = asyncio.Event()
        self._order = deque(s.key for s in streams)
        self._tasks: dict[StreamKey, asyncio.Task] = {}
        self._jobs: dict[str, asyncio.Task] = {}
        self._closed: set[str] = set()
        self._timers: dict[str, asyncio.TimerHandle] = {}
        self.buffers: dict[StreamKey, Buffer] = {}

    async def __aenter__(self):
        if self.buffers:
            raise RuntimeError("supervisor already used")
        if find_spec("av") is None:
            raise RuntimeError("install the video extra before starting readers")
        start = _now()
        fixture_utc = datetime.now(timezone.utc) - timedelta(
            microseconds=time.monotonic_ns() // 1000
        )
        for stream in self._streams:
            buffer = self.buffers[stream.key] = Buffer(
                stream,
                self._limits,
                start,
                fixture_utc=fixture_utc if isinstance(stream.source, Path) else None,
            )
            self._tasks[stream.key] = asyncio.create_task(self._run(buffer, start))
        return self

    async def __aexit__(self, *_):
        await self.stop()

    async def stop(self, camera: str | None = None):
        """Invalidate synchronously before awaiting any child. Resume with new readers."""
        if camera is None:
            self._stopped = True
        tasks = []
        for key, buffer in self.buffers.items():
            name, role = key
            if camera is not None and camera != name:
                continue
            tasks.append(self._tasks[key])
            if name not in self._closed:
                buffer.reset("stopped", _now())
                self._tasks[key].cancel()
            if role == "main":
                if buffer.ring is not None and buffer.ring.waiting is not None:
                    buffer.ring.waiting.discard()
                    buffer.ring.waiting = None
                if buffer.ring is not None and (recording := buffer.ring.recording):
                    if name not in self._closed:
                        recording.task.cancel()
                    tasks.append(recording.task)
                if timer := self._timers.pop(name, None):
                    timer.cancel()
                if job := self._jobs.get(name):
                    if name not in self._closed:
                        job.cancel()
                    tasks.append(job)
        self._closed.update(key[0] for key in self.buffers if camera in (None, key[0]))
        self._ready.set()
        results = await asyncio.gather(*tasks, return_exceptions=True)
        for result in results:
            if isinstance(result, Exception):
                raise result

    def healthy(self) -> bool:
        now = _now()
        active = {k: b for k, b in self.buffers.items() if k[0] not in self._closed}
        return bool(active) and all(
            b.last_ms is not None
            and now - b.last_ms <= b.limits.stall_ms
            and not self._tasks[key].done()
            for key, b in active.items()
        )

    def current(self, item: Timestamp) -> bool:
        """Main pictures can release their RGB and recheck just the packet stamp."""
        buffer = self.buffers.get(item.stream)
        if buffer is None or self._stopped or item.stream[0] in self._closed:
            return False
        if not isinstance(item, Video):
            ring = buffer.ring
            if ring is not None:
                ring.expire(_now())
            return (
                item.stream[1] == "main"
                and item.session is buffer.session
                and item.epoch == buffer.epoch
                and ring is not None
                and ring.retains(item)
            )
        return buffer.current(item, _now())

    def record(
        self,
        camera: str,
        root: Path,
        start_ms: int,
        limits: RecordingLimits | None = None,
        *,
        prefix: PacketQueue | None = None,
    ) -> Recording:
        """Attach to an existing unmasked main reader in one event-loop turn."""
        buffer = self.buffers.get((camera, "main"))
        if self._stopped or camera in self._closed or buffer is None:
            raise RuntimeError("reader unavailable")
        return Recording(
            buffer, root, start_ms, _now(), limits or RecordingLimits(), prefix=prefix
        )

    async def _recovery(
        self, camera: str, run: Callable[[Buffer], Awaitable[None]]
    ) -> str | None:
        """One slot from admission through child cleanup, including any warm-up."""
        buffer = self.buffers.get((camera, "main"))
        if self._stopped or camera in self._closed:
            return "stopped"
        if buffer is None or buffer.ring is None:
            return "disabled"
        ring = buffer.ring
        if camera in self._jobs or len(self._jobs) >= self._limits.decoders:
            ring.counts["busy"] += 1
            return "busy"
        epoch = buffer.epoch
        ring.expire(_now())

        async def execute():
            if epoch == buffer.epoch:
                await run(buffer)

        job = self._jobs[camera] = asyncio.create_task(execute())
        # Release on actual exit, including cancellation before first dispatch.
        job.add_done_callback(lambda _: self._jobs.pop(camera))
        failure = None
        try:
            await asyncio.wait_for(job, self._limits.decode_ms / 1000)
        except asyncio.CancelledError:
            if camera not in self._closed:
                raise
        except (OSError, EOFError, asyncio.TimeoutError):
            ring.counts["decode_error"] += 1
            failure = "decode_error"
        if camera in self._closed:
            return "stopped"
        if epoch != buffer.epoch:
            return "reset"
        return failure

    async def recover(
        self, camera: str, start_ms: int, end_ms: int, emit: Sink
    ) -> list[Gap]:
        """Read [start, end) from the current main epoch, reporting absent intervals."""
        if start_ms >= end_ms:
            raise ValueError("empty recovery window")
        coverage = []

        async def run(buffer):
            ring = buffer.ring
            plan = ring.plan(start_ms, end_ms)
            if plan:
                await decode(buffer.stream, ring, plan, emit, coverage)

        failure = await self._recovery(camera, run)
        if failure and failure != "decode_error":
            return [Gap(failure, start_ms, end_ms)]
        gaps = missing(start_ms, end_ms, coverage)
        self.buffers[camera, "main"].ring.counts["gaps"] += len(gaps)
        return gaps

    async def recover_batch(
        self,
        camera: str,
        ready: float,
        select: Callable[
            [], tuple[list[tuple[int, bool]], dict[int, tuple[Crop, ...]] | None]
        ],
        emit: Sink | RegionSink,
        *,
        prepare: bool,
        preview: Preview | None = None,
    ) -> str | None:
        """Select once at the end of the preview wait. Never lend out a child."""

        async def run(buffer):
            epoch = buffer.epoch
            async with (
                worker("haven_camera.unpack") if prepare else nullcontext() as child
            ):
                await asyncio.sleep(max(0, ready - asyncio.get_running_loop().time()))
                if buffer.epoch != epoch:
                    return
                buffer.ring.expire(_now())
                plan, regions = select()
                if plan:
                    await decode(
                        buffer.stream,
                        buffer.ring,
                        plan,
                        emit,
                        [],
                        regions=regions,
                        prepared=child,
                        preview=preview,
                    )

        return await self._recovery(camera, run)

    def aligned_plan(
        self, sub: Video, dimensions: tuple[int, int]
    ) -> tuple[Timestamp, list[tuple[int, bool]]] | None:
        """Pin an unambiguous main packet and its decode prefix without its bytes."""
        at = self.aligned_time(sub)
        if at is None:
            return None
        ring = self.buffers[sub.stream[0], "main"].ring
        prefix = ring.plan(at, at + 1)
        if not prefix:
            return None
        item = ring._packet(prefix[-1][0])
        header = item.sample.header
        if (header.width, header.height) != dimensions:
            raise ValueError("changed main geometry")
        return item.timestamp(), prefix

    async def aligned(
        self, sub: Video, tolerance_ms: int = FACE_ALIGNMENT_MS
    ) -> Picture | None:
        """Only pair a current sub frame with a sufficiently certain main picture."""
        at = self.aligned_time(sub, tolerance_ms)
        if at is None:
            return None
        frames = []
        gaps = await self.recover(sub.stream[0], at, at + 1, frames.append)
        if (
            gaps
            or len(frames) != 1
            or not self.current(sub)
            or not self.current(frames[0])
        ):
            return None
        return frames[0]

    def aligned_time(
        self, sub: Video, tolerance_ms: int = FACE_ALIGNMENT_MS
    ) -> int | None:
        """Plan only. Recheck both frames for freshness after decoding."""
        camera, role = sub.stream
        if role != "sub" or not 0 <= tolerance_ms <= 250:
            raise ValueError("expected substream and 0-250 ms tolerance")
        main = self.buffers.get((camera, "main"))
        if (
            main is None
            or main.ring is None
            or not self.current(sub)
            or sub.uncertainty_ms is None
            or sub.observed_ms < main.start_ms
        ):
            return None
        at = main.ring.nearest(sub.observed_ms, tolerance_ms - sub.uncertainty_ms)
        if at is None or at < self.buffers[sub.stream].start_ms:
            return None
        return at

    def _expire(self, camera: str, ring: PacketRing):
        """Enforce the time cap even during a stall or after EOF."""
        self._timers.pop(camera, None)
        now = _now()
        ring.expire(now)
        deadline = ring.expires_ms
        if deadline is not None:
            self._timers[camera] = asyncio.get_running_loop().call_later(
                (deadline - now) / 1000, self._expire, camera, ring
            )

    async def next(self) -> Video | None:
        """Return None once every finite fixture is exhausted or stopped."""
        while self.buffers and not self._stopped:
            for _ in range(len(self._order)):
                key = self._order[0]
                self._order.rotate(-1)
                if item := self.buffers[key].take(_now()):
                    return item
            if all(k[0] in self._closed or t.done() for k, t in self._tasks.items()):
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
            camera = buffer.stream.camera
            if self._stopped or camera in self._closed or sample is None:
                return
            if buffer.push(sample, _now()):
                self._ready.set()
            if buffer.ring and camera not in self._timers:
                self._expire(camera, buffer.ring)
            del sample
            if buffer.last_ms is not None:
                deadline = buffer.last_ms + buffer.limits.stall_ms

    async def _run(self, buffer: Buffer, origin: int):
        failures = 0
        try:
            while not self._stopped and buffer.stream.camera not in self._closed:
                began = _now()
                buffer.start_ms = began if buffer.epoch > 1 else origin
                buffer.counts["opens"] += 1
                try:
                    async with _decoder(buffer.stream, origin, self._tap) as pipe:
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
                if self._stopped or buffer.stream.camera in self._closed:
                    return
                if buffer.last_ms is not None and buffer.last_ms - began >= 10000:
                    failures = 0
                buffer.reset(reason, _now())
                if not self._limits.reconnect:
                    return
                await asyncio.sleep(_backoff(failures))
                failures += 1
        finally:
            self._ready.set()


async def probe(stream: Stream) -> dict:
    """Return dimensions only. Require fresh clock progress for a private feed."""
    fixture = isinstance(stream.source, Path)
    if fixture and stream.source.is_symlink():
        raise ValueError("expected local file")
    limits = Limits()
    origin = _now()
    buffer = Buffer(stream, limits, origin)
    deadline = origin + (3000 if fixture else limits.open_ms)
    async with _decoder(stream, origin) as pipe:
        while True:
            sample = await asyncio.wait_for(
                _read(pipe, stream), (deadline - _now()) / 1000
            )
            if not sample:
                raise ValueError("incomplete stream")
            if not fixture:
                buffer.push(sample, _now())
                if buffer.counts["stale"] or buffer.gaps:
                    raise ValueError("stale or discontinuous stream")
                if buffer.counts["received"] < 2:
                    deadline = min(deadline, buffer.last_ms + limits.stall_ms)
                    continue
            return {"width": sample.header.width, "height": sample.header.height}
