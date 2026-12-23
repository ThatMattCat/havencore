"""Supervise one serial, isolated SSD worker without importing its native runtime."""

import asyncio
import json
import math
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from pathlib import Path

from PIL import Image

from . import edgetpu as wire
from .cpu import ANIMALS, LABELS, VEHICLES
from .domain import Detection, Manifest
from .settings import SSD_CLASSES
from .worker import subprocess_worker


def manifest(usb: bool) -> Manifest:
    spec = wire.runtime(usb)
    return Manifest(
        "coral_usb" if usb else "cpu",
        1,
        SSD_CLASSES,
        spec["input"],
        "detector/v1",
        model_checksum=spec["model_sha256"],
        required_devices=(spec["device"],),
        fallback="cpu" if usb else None,
    )


class WorkerError(RuntimeError):
    """Only fixed, public diagnostic codes cross the supervisor boundary."""


class TfliteDetector:
    size = wire.SIZE

    def __init__(self, process: asyncio.subprocess.Process, usb: bool):
        self.manifest = manifest(usb)
        self._timeout = 0.25 if usb else 1.5
        self._child = process
        self._sequence = 0
        self._busy = False
        self._failed = False

    def healthy(self) -> bool:
        return not self._failed and self._child.returncode is None

    async def _exchange(self, image):
        self._sequence += 1
        reader, writer = self._child.stdout, self._child.stdin
        writer.write(wire.REQUEST.pack(self._sequence) + image.tobytes())
        await writer.drain()
        sequence, count = wire.REPLY.unpack(await reader.readexactly(wire.REPLY.size))
        if sequence != self._sequence or count > wire.MAX_ROWS:
            raise WorkerError("invalid_reply")
        data = await reader.readexactly(count * wire.ROW.size)
        rows = []
        for row in wire.ROW.iter_unpack(data):
            index, score, y, x, v, u = row
            if (
                not all(map(math.isfinite, row))
                or not index.is_integer()
                or not 0 <= score <= 1
            ):
                raise WorkerError("invalid_reply")
            # The embedded label file starts at zero, ONNX uses sparse IDs from one.
            category = index + 1
            label = LABELS.get(category)
            if label:
                rows.append(
                    Detection(
                        label,
                        score,
                        (x, y, u, v),
                        ANIMALS.get(category),
                        VEHICLES.get(category),
                    )
                )
        return tuple(rows)

    async def detect(
        self, image: Image.Image, deadline: float
    ) -> tuple[Detection, ...]:
        loop = asyncio.get_running_loop()
        remaining = deadline - loop.time()
        if not math.isfinite(remaining) or remaining <= 0:
            raise asyncio.TimeoutError
        if image.mode != "RGB" or image.size != (self.size, self.size):
            raise ValueError("invalid SSD input")
        if self._busy or not self.healthy():
            raise WorkerError("worker_unavailable")
        self._busy = True
        completed = False
        try:
            # Never reuse a pipe after interruption, even if a late reply arrives.
            result = await asyncio.wait_for(
                self._exchange(image), min(remaining, self._timeout)
            )
            if loop.time() >= deadline:
                raise asyncio.TimeoutError
            completed = True
            return result
        except asyncio.TimeoutError:
            # On Python 3.11+ the asyncio timeout is also an OSError.
            # Preserve the scheduler's distinction from a lost USB worker.
            raise
        except (OSError, EOFError):
            raise WorkerError("worker_lost") from None
        finally:
            self._failed = not completed
            self._busy = False


async def _start(process, model: Path, usb: bool):
    spec = wire.runtime(usb)
    config = json.dumps([spec["device"], str(model)]).encode() + b"\n"
    if len(config) > 4096:
        raise WorkerError("model_error")
    process.stdin.write(config)
    await process.stdin.drain()
    ready = await process.stdout.readline()
    if ready == b"model_error\n":
        raise WorkerError("model_error")
    if not ready:
        raise WorkerError("initialization_failed")
    if ready != json.dumps(spec).encode() + b"\n":
        raise WorkerError("runtime_mismatch")


@asynccontextmanager
async def tflite(python: Path, model: Path, *, usb: bool = True):
    """Only the operator binds local paths. The child gets no parent environment."""
    async with AsyncExitStack() as stack:
        try:
            child = await stack.enter_async_context(
                subprocess_worker(python.absolute(), "-I", "-B", wire.__file__, env={})
            )
            await asyncio.wait_for(_start(child, model, usb), 5)
        except asyncio.TimeoutError:
            raise WorkerError("initialization_timeout") from None
        except (OSError, ValueError):
            raise WorkerError("worker_unavailable") from None
        detector = TfliteDetector(child, usb)
        try:
            yield detector
        finally:
            if detector.healthy():
                # Give an idle delegate a chance to close the USB handle normally.
                child.stdin.close()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(child.wait(), 0.5)
