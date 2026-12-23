"""Cheap masked preview analysis. A window schedules work, never a sighting."""

from collections import Counter

from PIL import Image

from .load import Load
from .settings import Activity, Detector
from .video import Timestamp


def movement(
    reference: Image.Image, thumb: Image.Image, detector: Detector, detail_width: float
) -> tuple[str, tuple[float, ...]]:
    """Compare 160x90 luma. Test overlapping cells so a subject can cross a seam."""
    import numpy as np

    delta = np.asarray(thumb, dtype=np.int16) - np.asarray(reference)
    changed = np.abs(delta) >= detector.delta
    count = int(changed.sum())
    threshold = detector.fraction * changed.size
    if count < min(threshold, detector.activity.local_pixels):
        return "quiet", ()

    # A whole-scene exposure step deserves a scan, but does not by itself
    # justify an extended motion event. Never turn masked black into motion.
    exposure = False
    if count > changed.size // 2:
        shift = int(np.median(delta))
        if abs(shift) >= detector.delta:
            changed &= np.abs(delta - shift) >= detector.delta
            exposure = True

    # Drop isolated bright pixels. A real moving vertical or horizontal edge
    # can be only one pixel thick at this scale.
    neighbor = np.zeros_like(changed)
    adjacent = changed[:, 1:] & changed[:, :-1]
    neighbor[:, 1:] |= adjacent
    neighbor[:, :-1] |= adjacent
    adjacent = changed[1:, :] & changed[:-1, :]
    neighbor[1:, :] |= adjacent
    neighbor[:-1, :] |= adjacent
    # Integral image for 10x10 cells on a five-pixel stride, including edges.
    area = np.pad(neighbor, ((1, 0), (1, 0))).cumsum(0).cumsum(1)[::5, ::5]
    cells = area[2:, 2:] - area[2:, :-2] - area[:-2, 2:] + area[:-2, :-2]
    if neighbor.sum() >= threshold:
        reason = "global"
    elif cells.max() >= detector.activity.local_pixels:
        reason = "local"
    else:
        return ("exposure" if exposure else "quiet"), ()
    if not detector.activity.focus or detail_width >= 1:
        return reason, ()
    # Keep the strongest cell and a competing hotspot outside that crop.
    # A large moving vehicle should not take every close look from a walker.
    peaks = cells.max(axis=0)
    x = (np.arange(len(peaks)) * 5 + 5) / thumb.width
    radius = detail_width / 2
    centers = np.clip(x, radius, 1 - radius)
    first = float(centers[peaks.argmax()])
    peaks[np.abs(x - first) <= radius] = 0
    if peaks.max() >= detector.activity.local_pixels:
        return reason, (first, float(centers[peaks.argmax()]))
    return reason, (first,)


class MotionWindow:
    """One camera, one epoch. Keep constant space even across hours of activity."""

    def __init__(self, policy: Activity, load: Load | None = None, camera: str = ""):
        self.policy = policy
        self._load, self._camera = load, camera
        self.counts = Counter()
        self.center: float | None = None
        self._centers: tuple[float, ...] = ()
        self.started_ms: int | None = None
        self.segment = 0
        self._epoch = None
        self._until = self._retry = 0
        self._repeat_until = 0
        self._second_look = False

    def reset(self):
        if self._load and self.started_ms is not None:
            self._load.observe(self._camera, None, 0)
        self.center = self.started_ms = self._epoch = None
        self._centers = ()
        self.segment = self._until = self._retry = self._repeat_until = 0
        self._second_look = False

    def observe(
        self, stamp: Timestamp, change: str, centers: tuple[float, ...] = ()
    ) -> bool:
        """Run before inference so a detector timeout cannot erase motion."""
        now = stamp.observed_ms
        if stamp.epoch != self._epoch:
            self.reset()
            self._epoch = stamp.epoch
        # Spend the opportunity on the next preview, even on a repeat or
        # timeout. Source sequence numbers can skip at the configured fps.
        self._second_look = now < self._repeat_until
        self._repeat_until = 0
        if self.started_ms is not None and now >= self._until:
            self.center = self.started_ms = None
            self._centers = ()
            self.segment = 0
        if change in ("local", "global"):
            self._centers = centers
            self.counts["motion_" + change] += 1
            if self.started_ms is None:
                self.started_ms = now
                self.counts["motion_windows"] += 1
            self._until = now + self.policy.quiet_ms
            if self._load:
                self._load.observe(self._camera, self.started_ms, self._until)
        elif change == "exposure":
            self.counts["exposure"] += 1
        if self.started_ms is not None:
            number = 1 + (now - self.started_ms) // (self.policy.segment_s * 1000)
            self.counts["motion_segments"] += number - self.segment
            self.segment = number
            return True
        return now < self._retry

    def focus(self) -> float | None:
        """Follow a hit once, then switch peaks even if their strengths swap."""
        if not self._centers:
            return None
        if len(self._centers) == 2 and self.center is not None:
            self.counts["split_focus"] += 1
            choose = min if self._second_look else max
            self.center = choose(self._centers, key=lambda x: abs(x - self.center))
        else:
            self.center = self._centers[0]
        return self.center

    def detail_hit(self, stamp: Timestamp):
        """Give a close-only detection one more view during competition."""
        if len(self._centers) == 2 and not self._second_look:
            self._repeat_until = min(stamp.observed_ms + 500, self._until)

    def candidate(self, stamp: Timestamp):
        """A periodic person/animal hit gets more chances even without motion."""
        self._retry = stamp.observed_ms + min(2000, self.policy.quiet_ms)
