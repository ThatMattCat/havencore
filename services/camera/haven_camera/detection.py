"""Bounded, camera-local motion filtering and masked RGB object scans."""

import asyncio
import math
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Protocol, runtime_checkable

from PIL import Image, ImageChops

from .domain import Adapter, Detection, Manifest
from .load import Load
from .masking import Mask
from .motion import MotionWindow, movement
from .settings import EffectiveCamera
from .video import MAX_PAYLOAD, Picture, Timestamp, Video

SCAN_MS = 400


class RegionDetector(Adapter, Protocol):
    """One square RGB input. Boxes are relative to the padded square."""

    size: int

    async def detect(
        self, image: Image.Image, deadline: float
    ) -> tuple[Detection, ...]:
        """Deadline in event loop seconds, shared by all regions of a frame."""
        ...


@dataclass(frozen=True)
class Inference:
    """All regions of one frame, from exactly one model."""

    producer: Manifest
    regions: tuple[tuple[Detection, ...], ...]


@runtime_checkable
class FrameDetector(Adapter, Protocol):
    size: int

    async def detect_frame(
        self,
        source: Timestamp,
        images: tuple[Image.Image, ...],
        current: Callable[[], bool],
        deadline: float,
    ) -> Inference: ...


async def infer(
    backend: RegionDetector,
    images: tuple[Image.Image, ...],
    current: Callable[[], bool],
    deadline: float,
    calls: Counter | None = None,
) -> Inference:
    regions = []
    for image in images:
        if current() is not True:
            raise StaleFrame
        if calls is not None:
            calls[backend.manifest.adapter_id] += 1
        rows = await backend.detect(image, deadline)
        if len(rows) > 128:
            raise ValueError("too many detector outputs")
        regions.append(rows)
    return Inference(backend.manifest, tuple(regions))


async def detect_regions(backend, source, images, current, deadline) -> Inference:
    if isinstance(backend, FrameDetector):
        return await backend.detect_frame(source, images, current, deadline)
    return await infer(backend, images, current, deadline)


@dataclass(frozen=True)
class Scan:
    source: Timestamp
    producer: Manifest
    reason: str
    calls: int
    detections: tuple[Detection, ...]
    repeated: bool = False


class StaleFrame(Exception):
    """Lost coverage. Never interpret a stale or failed scan as an empty scene."""


def iou(a, b) -> float:
    """Intersection over union for two positive-area xyxy boxes."""
    x = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    y = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1])
    return x * y / (area - x * y)


def _overlaps(item: Detection, others: list[Detection]) -> bool:
    return any(
        item.label == other.label and iou(item.box, other.box) >= 0.5
        for other in others
    )


def _merge(candidates: list[Detection], *, replay=False) -> tuple[Detection, ...]:
    kept = []
    for item in sorted(candidates, key=lambda d: -d.score):
        if not _overlaps(item, kept):
            # Suppression must not hide a conflicting vote in another window.
            if (
                replay
                and item.label in ("animal", "vehicle")
                and any(
                    (other.label, other.animal_type, other.vehicle_type)
                    != (item.label, item.animal_type, item.vehicle_type)
                    and iou(item.box, other.box) >= 0.5
                    for other in candidates
                )
            ):
                item = replace(item, animal_type=None, vehicle_type=None)
            kept.append(item)
    return tuple(kept)


@dataclass(frozen=True)
class Window:
    """The exact resize and horizontal crop used for one inference call."""

    image: Image.Image = field(repr=False)
    offset: int
    width: int
    frame_width: int
    scaled: tuple[int, int]

    def project(self, detection: Detection) -> Detection | None:
        """Undo letterboxing, clip at the crop edges and return camera coordinates."""
        if not all(math.isfinite(v) for v in detection.box):
            return None
        size = self.image.width
        w, h = self.scaled

        def unpad(value, length):
            coord = (value * size - (size - length) // 2) / length
            return min(1.0, max(0.0, coord))

        def horizontal(value):
            return (self.offset + self.width * unpad(value, w)) / self.frame_width

        x, y, u, v = detection.box
        box = horizontal(x), unpad(y, h), horizontal(u), unpad(v, h)
        if box[0] >= box[2] or box[1] >= box[3]:
            return None
        return replace(detection, box=box)


def _windows(
    image: Image.Image, size: int, tiled: bool, focus: float | None = None
) -> list[Window]:
    # Each panorama tile covers 9/16 of the width, sharing the central eighth.
    width, height = image.size
    span = (width * 9 + 15) // 16 if tiled else width
    crops = [(0, span)]
    if span < width:
        crops.append((width - span, span))
    elif focus is not None:
        # Keep the whole scene and add at most one full-height close view.
        detail = round(1.25 * height)
        if detail < width:
            left = min(width - detail, max(0, round(focus * width - detail / 2)))
            crops.append((left, detail))
    result = []
    for left, span in crops:
        scale = size / max(span, height)
        scaled = max(1, round(span * scale)), max(1, round(height * scale))
        pad = tuple((size - length) // 2 for length in scaled)
        tile = image.crop((left, 0, left + span, height))
        square = Image.new("RGB", (size, size), (114, 114, 114))
        square.paste(tile.resize(scaled, Image.Resampling.BICUBIC), pad)
        result.append(Window(square, left, span, width, scaled))
    return result


class Scanner:
    """Use one instance per resolved camera and capture session on the capture loop."""

    def __init__(
        self,
        camera: EffectiveCamera,
        backend: RegionDetector | FrameDetector,
        *,
        replay: bool = False,
        load: Load | None = None,
    ):
        manifest = backend.manifest
        if not camera.camera.enabled or (
            manifest.adapter_id != camera.camera.detector.preferred
            or manifest.interface_version != 1
            or not 1 <= backend.size <= 1024
        ):
            raise ValueError("unavailable detector or camera")
        self._camera = camera
        self._replay = replay
        self._config = camera.camera.detector
        policy = self._config.activity
        self.activity = MotionWindow(policy, load, camera.camera.id) if policy else None
        self._mask = Mask(camera.masks)
        self._backend = backend
        self._classes = set(camera.objects).intersection(manifest.classes)
        self._reference: Image.Image | None = None
        self._last: Timestamp | None = None
        self._fingerprint = None
        self._periodic = 0
        self._active: asyncio.Task | None = None
        self._preparing = False
        self._stopped = False

    def stop(self) -> None:
        self._stopped = True
        if self.activity:
            self.activity.reset()
        self._reference = self._last = self._fingerprint = None
        if self._active is not None:
            self._active.cancel()

    def _prepare(
        self, frame: Video | Picture, forced: str | None, reference: Image.Image | None
    ):
        if isinstance(frame, Picture):
            h, data = frame, frame.rgb
        else:
            h, data = frame.sample.header, frame.sample.data
        data = self._mask.apply(data, h.width, h.height)
        # Compare consecutive masked samples without holding another frame.
        # This process-local value never leaves the scanner.
        fingerprint = (frame.epoch, h.width, h.height, hash(data))
        image = Image.frombytes("RGB", (h.width, h.height), data)
        thumb = image.convert("L").resize((160, 90), Image.Resampling.BOX)
        change, centers = "quiet", ()
        if reference is not None and forced != "initial":
            if self.activity:
                change, centers = movement(
                    reference, thumb, self._config, round(1.25 * h.height) / h.width
                )
            elif forced is None:
                delta = ImageChops.difference(reference, thumb).histogram()
                if sum(delta[self._config.delta :]) >= self._config.fraction * sum(
                    delta
                ):
                    change = "global"
        return thumb, fingerprint, image, change, centers

    async def scan(
        self,
        frame: Video | Picture,
        *,
        current: Callable[[Video | Picture], bool],
        deadline: float,
    ) -> Scan:
        """Check freshness on the capture loop. Commit only complete, current scans."""
        if self._active is not None or self._preparing:
            raise RuntimeError("camera scanner busy")
        key = (self._camera.camera.id, "sub")
        if self._replay:
            if (
                not isinstance(frame, Picture)
                or frame.stream != (self._camera.camera.id, "main")
                or len(frame.rgb) > MAX_PAYLOAD
            ):
                raise ValueError("expected a bounded Clear preview")
        elif (
            not isinstance(frame, Video)
            or frame.stream != key
            or frame.sample.header.size != len(frame.sample.data)
        ):
            raise ValueError("expected packed substream RGB")
        loop = asyncio.get_running_loop()
        if not math.isfinite(deadline) or deadline <= loop.time():
            raise asyncio.TimeoutError
        if self._stopped or current(frame) is not True:
            raise StaleFrame
        last = self._last
        if last and (
            frame.session is not last.session
            or frame.epoch < last.epoch
            or (
                frame.epoch == last.epoch
                and (
                    frame.sequence == last.sequence
                    or (not self._replay and frame.sequence < last.sequence)
                    or (self._replay and frame.observed_ms == last.observed_ms)
                    or frame.observed_ms < last.observed_ms
                )
            )
        ):
            raise StaleFrame
        reason = None
        if not last or last.epoch != frame.epoch:
            reason = "initial"
        elif not self._config.motion:
            reason = "always"
        elif frame.observed_ms - self._periodic >= self._config.periodic_ms:
            reason = "periodic"

        source = frame.timestamp()
        self._active = loop.create_task(
            self._run(frame, source, current, deadline, reason)
        )
        try:
            thumb, fingerprint, scan, detail_hit = await asyncio.wait_for(
                self._active, deadline - loop.time()
            )
        finally:
            self._active = None
        if loop.time() >= deadline:
            raise asyncio.TimeoutError
        if self._stopped or current(frame) is not True:
            raise StaleFrame
        self._fingerprint = fingerprint
        self._last = source
        if scan.calls:
            self._reference = thumb
        if self.activity:
            if any(d.label in ("person", "animal") for d in scan.detections):
                self.activity.candidate(source)
            if detail_hit:
                self.activity.detail_hit(source)
        if scan.reason in ("initial", "periodic"):
            self._periodic = frame.observed_ms
        return scan

    def _prepared(self, job: asyncio.Future) -> None:
        self._preparing = False
        if not job.cancelled():
            job.exception()

    async def _run(self, frame, source, current, deadline, reason):
        # Cancellation cannot preempt a native resize. Keep its slot and
        # mask cache exclusive until the thread has actually finished.
        thumb, fingerprint, image, change, centers = await self._prepare_job(
            self._prepare, frame, reason, self._reference
        )
        if self._stopped or current(frame) is not True:
            raise StaleFrame
        repeated = fingerprint == self._fingerprint
        if reason is None and change in ("global", "local"):
            reason = "motion"
        if self.activity:
            following = self.activity.observe(source, change, centers)
            if repeated:
                reason = None
            elif reason is None and change == "exposure":
                reason = "exposure"
            elif reason is None and following:
                reason = "followup"
        if not reason:
            return (
                thumb,
                fingerprint,
                Scan(source, self._backend.manifest, "quiet", 0, (), repeated),
                False,
            )
        windows = await self._prepare_job(
            _windows,
            image,
            self._backend.size,
            self._config.layout == "tiles",
            self.activity.focus() if self.activity else None,
        )
        result, detections, detail_hit = await self._detect(
            frame, source, current, deadline, windows
        )
        scan = Scan(
            source, result.producer, reason, len(result.regions), detections, repeated
        )
        return thumb, fingerprint, scan, detail_hit

    async def _prepare_job(self, func, *args):
        job = asyncio.get_running_loop().run_in_executor(None, func, *args)
        self._preparing = True
        job.add_done_callback(self._prepared)
        return await asyncio.shield(job)

    async def _detect(self, frame, source, current, deadline, windows):
        images = tuple(w.image for w in windows)

        def fresh():
            return not self._stopped and current(frame) is True

        result = await detect_regions(self._backend, source, images, fresh, deadline)
        candidates = []
        overview = None
        for window, rows in zip(windows, result.regions, strict=True):
            for row in rows:
                if (
                    row.label in self._classes
                    and self._camera.min_score <= row.score <= 1
                ):
                    projected = window.project(row)
                    if projected is not None:
                        candidates.append(projected)
            if window.width == window.frame_width and len(windows) == 2:
                overview = candidates.copy()
        detections = _merge(candidates, replay=self._replay)
        # Only spend a second look on a box the overview missed.
        detail_hit = overview is not None and any(
            not _overlaps(d, overview) for d in detections
        )
        return result, detections, detail_hit
