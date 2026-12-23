"""One fair frame scheduler for the directly attached USB Coral and CPU fallback."""

import asyncio
import math
import time
from collections import Counter
from collections.abc import Callable, Collection
from contextlib import AsyncExitStack
from pathlib import Path

from PIL import Image

from .detection import Inference, RegionDetector, StaleFrame, infer
from .edgetpu import SIZE
from .load import Load
from .tflite import WorkerError, manifest, tflite
from .video import Timestamp


class CoverageGap(RuntimeError):
    """No scan was committed. Never infer an empty scene from a gap."""


class CoralPool:
    """Share across scanners on one event loop. Stop scanners before closing."""

    manifest = manifest(usb=True)
    size = SIZE

    def __init__(
        self,
        cameras: Collection[str],
        python: Path | None,
        model: Path,
        cpu: RegionDetector | None,
        *,
        clock: Callable[[], float] = time.monotonic,
        monitor: bool = False,
    ):
        if not 1 <= len(cameras) <= 32 or len(set(cameras)) != len(cameras):
            raise ValueError("expected unique camera IDs")
        if cpu and (
            cpu.size != self.size
            or cpu.manifest.adapter_id != self.manifest.fallback
            or cpu.manifest.interface_version != self.manifest.interface_version
            or cpu.manifest.classes != self.manifest.classes
        ):
            raise ValueError("incompatible CPU fallback")
        self._cameras = frozenset(cameras)
        self._python, self._model, self._cpu = python, model, cpu
        if python is None:
            if not cpu:
                raise ValueError("CPU mode requires a detector")
            self.manifest = cpu.manifest
        self._clock = clock
        self.load = Load(cameras, clock) if monitor else None
        self._lock = asyncio.Lock()
        self._admitted: set[str] = set()
        self._last_cpu: dict[str, tuple[object, int, int]] = {}
        self._stack = AsyncExitStack()
        self._edge = None
        self._connecting: asyncio.Task | None = None
        self._open = False
        self._retry = 0.0
        self._backoff = 1
        self._reason: str | None = "closed"
        self.counts: Counter[str] = Counter()

    @property
    def active(self) -> str:
        if not self._open:
            return "closed"
        if self._edge and self._edge.healthy():
            return "coral_usb"
        if self._cpu and self._cpu.healthy():
            return "cpu"
        return "sensor_only"

    def healthy(self) -> bool:
        return self.active == ("cpu" if self._python is None else "coral_usb")

    @property
    def reason(self) -> str | None:
        if self._open and self._python is None and not self._cpu.healthy():
            return "cpu_unavailable"
        if self._edge and not self._edge.healthy():
            return "worker_lost"
        return self._reason

    async def __aenter__(self):
        if self._open:
            raise RuntimeError("pool already open")
        if self._python is None:
            self._reason = "cpu_selected"
        else:
            await self._connect()
        self._open = True
        return self

    async def __aexit__(self, *_):
        self._open = False
        async with self._lock:
            if self._connecting:
                await self._connecting
            await self._stack.aclose()
            self._edge = None
            self._last_cpu.clear()
            self._reason = "closed"

    def _failed(self, reason: str):
        self._edge = None
        self.counts[reason] += 1
        self._reason = reason
        self._retry = self._clock() + self._backoff
        self._backoff = min(60, self._backoff * 2)

    async def _connect(self):
        self.counts["starts"] += 1
        try:
            self._edge = await self._stack.enter_async_context(
                tflite(self._python, self._model)
            )
            self._reason = None
        except WorkerError as error:
            self._failed(str(error))
        finally:
            self._connecting = None

    async def detect_frame(
        self,
        source: Timestamp,
        images: tuple[Image.Image, ...],
        current: Callable[[], bool],
        deadline: float,
    ) -> Inference:
        camera, role = source.stream
        if camera not in self._cameras or role != "sub" or not 1 <= len(images) <= 2:
            raise ValueError("unbound input")
        if not self._open:
            raise CoverageGap("closed")
        if camera in self._admitted:
            self.counts["busy"] += 1
            raise CoverageGap("busy")
        # asyncio.Lock queues in FIFO order. Each configured camera can hold
        # at most one place including the frame in service. Scanner owns the
        # absolute timeout, including waiting, and cancels on camera stop.
        self._admitted.add(camera)
        if self.load:
            queued = self._clock() * 1000
            self.load.outstanding.change(1, queued)
        try:
            async with self._lock:
                if self.load:
                    self.load.cameras[camera].waits.add(self._clock() * 1000 - queued)
                    queued = None
                if not self._open:
                    raise CoverageGap("closed")
                if (
                    not math.isfinite(deadline)
                    or asyncio.get_running_loop().time() >= deadline
                ):
                    raise asyncio.TimeoutError
                if current() is not True:
                    raise StaleFrame
                return await self._dispatch(source, images, current, deadline)
        finally:
            self._admitted.remove(camera)
            if self.load:
                now = self._clock() * 1000
                self.load.outstanding.change(-1, now)
                if queued is not None:  # Cancelled while waiting for the lock.
                    self.load.cameras[camera].waits.add(now - queued)

    async def _dispatch(self, source, images, current, deadline):
        camera = source.stream[0]
        calls = self.load.cameras[camera].calls if self.load else None
        if self._edge:
            try:
                result = await infer(self._edge, images, current, deadline, calls)
            except (WorkerError, asyncio.TimeoutError, asyncio.CancelledError) as error:
                if isinstance(error, asyncio.CancelledError):
                    reason = "cancelled"
                elif isinstance(error, asyncio.TimeoutError):
                    reason = "timeout"
                else:
                    reason = str(error)
                self._failed(reason)
                await self._stack.aclose()
                if isinstance(error, asyncio.CancelledError):
                    raise
            else:
                self._backoff = 1
                self._last_cpu.pop(camera, None)
                self.counts["coral_frames"] += 1
                return result
        elif (
            self._python is not None
            and self._connecting is None
            and self._clock() >= self._retry
        ):
            # Cold start can take seconds. Continue serving fresh CPU work.
            self._connecting = asyncio.create_task(self._connect())

        if not self._cpu or not self._cpu.healthy():
            self.counts["sensor_only"] += 1
            raise CoverageGap("sensor_only")
        last = self._last_cpu.get(camera)
        if (
            self._python is not None
            and last
            and source.session is last[0]
            and source.epoch == last[1]
            and source.observed_ms - last[2] < 400
        ):
            self.counts["rate_limited"] += 1
            raise CoverageGap("rate_limited")
        # Retry *all* tiles, only while current and within the original deadline.
        # Keep one producer per scan, even when the second TPU call failed.
        if asyncio.get_running_loop().time() >= deadline:
            raise asyncio.TimeoutError
        self._last_cpu[camera] = (source.session, source.epoch, source.observed_ms)
        try:
            result = await infer(self._cpu, images, current, deadline, calls)
        except RuntimeError:
            self.counts["cpu_unavailable"] += 1
            raise CoverageGap("cpu_unavailable") from None
        self.counts["cpu_frames"] += 1
        if self.load and self._python is not None:
            self.load.cameras[camera].fallback += 1
        return result
