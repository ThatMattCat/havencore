"""One Clear frame at a time on two private CPU sessions."""

import asyncio
from collections import Counter

from .coral import CoverageGap
from .cpu import CpuDetector
from .detection import Inference, StaleFrame, infer


async def infer_pair(
    first_cpu, second_cpu, images, current, deadline, counts, calls=None
):
    """Run the two windows of one Clear frame under the scanner's deadline."""
    loop = asyncio.get_running_loop()
    if loop.time() >= deadline:
        raise asyncio.TimeoutError
    jobs = [
        asyncio.create_task(infer(cpu, (image,), current, deadline, calls))
        for cpu, image in zip((first_cpu, second_cpu), images, strict=True)
    ]
    try:
        # gather preserves window order even when the second call wins.
        first, second = await asyncio.gather(*jobs)
    except BaseException as error:
        # A failure in one child does not automatically cancel its sibling.
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)
        if isinstance(error, RuntimeError):
            counts["cpu_unavailable"] += 1
            raise CoverageGap("cpu_unavailable") from None
        raise
    if loop.time() >= deadline:
        raise asyncio.TimeoutError
    if current() is not True:
        raise StaleFrame
    if first.producer != second.producer:
        raise ValueError("inconsistent Clear detector")
    return Inference(first.producer, first.regions + second.regions)


class ClearDetector:
    manifest = CpuDetector.manifest
    size = CpuDetector.size

    def __init__(self, camera, model, *, calls=None):
        self.camera = camera
        self.left = CpuDetector(model)
        self.right = CpuDetector(model)
        self.pending = False
        self.counts = Counter()
        self.calls = calls

    def healthy(self):
        return self.left.healthy() and self.right.healthy()

    async def detect_frame(self, source, images, current, deadline):
        if source.stream != (self.camera, "main") or not 1 <= len(images) <= 2:
            raise ValueError("unexpected Clear scan")
        # A cancelled native call can still own either lane.
        if self.pending or self.left._busy or self.right._busy:
            raise CoverageGap("busy")
        self.pending = True
        try:
            if len(images) == 2:
                return await infer_pair(
                    self.left,
                    self.right,
                    images,
                    current,
                    deadline,
                    self.counts,
                    self.calls,
                )
            return await infer(self.left, images, current, deadline, self.calls)
        finally:
            self.pending = False
