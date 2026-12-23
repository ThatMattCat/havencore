"""One optional, motion-selected object search on a masked Clear picture."""

from collections import deque
from collections.abc import Callable
from dataclasses import replace

import numpy as np
from PIL import Image

from .detection import (
    FrameDetector,
    RegionDetector,
    Scan,
    _merge,
    _windows,
    detect_regions,
)
from .encoding import Crop
from .face_views import CroppedPicture, head_bytes
from .settings import EffectiveCamera
from .tracking import Track

SIDE = 512
BURST = 4


class DetailMotion:
    """One stream, one interval. A hotspot can schedule a scan, never label it."""

    def __init__(self, delta: int):
        self._delta = delta
        self._previous = self._center = None
        self._recent = deque(maxlen=BURST)

    def select(
        self, rgb: bytes, size: tuple[int, int], at: int, *, available: bool = True
    ) -> tuple[float, float] | None:
        image = Image.frombytes("RGB", size, rgb)
        thumb = image.convert("L")
        thumb.thumbnail((640, 180), Image.Resampling.BOX)
        current = np.asarray(thumb, dtype=np.int16)
        previous, self._previous = self._previous, current
        last, self._center = self._center, None
        if previous is None:
            return None
        changed = np.abs(current - previous) >= self._delta
        if changed.sum() > changed.size // 4:
            return None
        # Pick the densest 40x40 neighborhood, with a half-cell stride.
        # A centroid of the entire image could land between moving objects.
        y, x = np.nonzero(changed)
        if len(x) < 12:
            return None
        height, width = changed.shape
        cells = np.zeros(((height + 19) // 20 + 1, (width + 19) // 20 + 1), int)
        np.add.at(cells, (y // 20, x // 20), 1)
        counts = cells[:-1, :-1] + cells[1:, :-1] + cells[:-1, 1:] + cells[1:, 1:]
        row, col = np.unravel_index(counts.argmax(), counts.shape)
        if counts[row, col] < 12:
            return None
        near = (abs(x - (col * 20 + 19.5)) < 20) & (abs(y - (row * 20 + 19.5)) < 20)
        cx, cy = float(x[near].mean()) + 0.5, float(y[near].mean()) + 0.5
        self._center = cx, cy
        if (
            not available
            or last is None
            or max(abs(cx - last[0]), abs(cy - last[1])) > 20
            or (len(self._recent) == BURST and at - self._recent[0] < 1000)
        ):
            return None
        self._recent.append(at)
        return cx / width, cy / height


def square(center: tuple[float, float], size: tuple[int, int]) -> Crop:
    side = min(SIDE, *size)
    x, y = (
        min(n - side, max(0, round(c * n - side / 2)))
        for c, n in zip(center, size, strict=True)
    )
    return x, y, x + side, y + side


async def refine(
    scan: Scan,
    picture: CroppedPicture,
    region: Crop,
    camera: EffectiveCamera,
    backend: RegionDetector | FrameDetector,
    current: Callable[[], bool],
    deadline: float,
) -> Scan:
    """Merge before tracking. A detail scan can never contribute a person."""
    x, y, u, v = region
    if (
        scan.source.stream != (camera.camera.id, "main")
        or picture.timestamp() != scan.source
        or max(u - x, v - y) > SIDE
        or head_bytes(region, picture.width, picture.height)
        != len(picture.regions[region])
    ):
        raise ValueError("invalid Clear detail source or region")
    image = Image.frombytes("RGB", (u - x, v - y), picture.regions[region])
    (window,) = _windows(image, backend.size, False)
    result = await detect_regions(
        backend, scan.source, (window.image,), current, deadline
    )
    (rows,) = result.regions
    if result.producer != scan.producer or len(rows) > 128:
        raise ValueError("inconsistent Clear detector")
    allowed = {"animal", "vehicle"}.intersection(
        camera.objects, result.producer.classes
    )
    candidates = list(scan.detections)
    for row in rows:
        if row.label not in allowed or not camera.min_score <= row.score <= 1:
            continue
        projected = window.project(row)
        if projected is None:
            continue
        left, top, right, bottom = projected.box
        box = (
            (x + left * (u - x)) / picture.width,
            (y + top * (v - y)) / picture.height,
            (x + right * (u - x)) / picture.width,
            (y + bottom * (v - y)) / picture.height,
        )
        candidates.append(replace(row, box=box))
    return replace(
        scan,
        reason=scan.reason if scan.calls else "motion",
        calls=scan.calls + 1,
        detections=_merge(candidates, replay=True),
    )


def tentative_type(track: Track) -> str | None:
    """Use the whole reliable segment or abstain, including after history truncation."""
    from .cpu import ANIMALS, VEHICLES

    if (
        track.started.stream[1] != "main"
        or track.state != "active"
        or track.segment is None
    ):
        return None
    expected = None
    strong = 0
    for sighting in reversed(track.trail):
        row = sighting.detection
        if row.label == "animal" and row.animal_type in ANIMALS.values():
            value = row.animal_type
        elif row.label == "vehicle" and row.vehicle_type in VEHICLES.values():
            value = row.vehicle_type
        else:
            return None
        if expected is not None and value != expected:
            return None
        expected = value
        # Tracker accepts one update per increasing observation time.
        strong += row.score >= 0.80
        if sighting.source.sequence == track.segment:
            return expected if strong >= 2 else None
    return None
