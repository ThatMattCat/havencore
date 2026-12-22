"""Passive copy of one legacy MQTT burst. No HA client or trigger subscription."""

import asyncio
import time
from collections import Counter
from datetime import timedelta
from uuid import UUID, uuid4

from .video import Header, Sample, Video
from .visit_feed import utcnow

MAX_RGB = 960 * 540 * 3
MAX_AGE_MS = 1000
REJECTIONS = (
    "not_detected",
    "ambiguous",
    "too_small",
    "partial",
    "pose",
    "lighting",
    "blur",
    "low_contrast",
    "low_quality",
    "below_review",
    "other",
)
OUTCOMES = ("identified", "unknown", "no_face", "no_frames", "failed")


def millis():
    # Both processes run on the same Linux host and monotonic clock.
    return time.monotonic_ns() // 1_000_000


class LegacySource:
    """A single producer, one latest sample and a terminal comparison per burst."""

    def __init__(self, camera: str, fps: int):
        self.camera, self.fps = camera, fps
        self.counts = Counter()
        self.rejections = Counter()
        self._session = object()
        self._epoch = 0
        self._ticket = None
        self._expires = 0
        self._pending = None
        self._ready = asyncio.Event()
        self._busy = False
        self._outcome = None
        self._last = 0
        self._stopped = False

    @property
    def epoch(self):
        # Signals can precede the first ever copied burst or arrive without video.
        return max(1, self._epoch)

    def begin(self) -> UUID | None:
        now = millis()
        if self._stopped or self._busy or (self._ticket and now < self._expires):
            return None
        if self._ticket:
            self.counts["abandoned"] += 1
        self._pending = self._outcome = None
        self._person = self._observed = False
        self._start = now
        self._expires = now + 15000
        self._ticket = uuid4()
        self._epoch += 1
        self._sequence = 0
        self.counts["bursts"] += 1
        return self._ticket

    def accepts(self, ticket):
        return (
            self._ticket is not None
            and ticket == self._ticket
            and self._outcome is None
            and millis() < self._expires
        )

    def offer(self, ticket, at: int, width: int, height: int, rgb: bytes):
        now = millis()
        if (
            not self.accepts(ticket)
            or not 1 <= width <= 960
            or not 1 <= height <= 540
            or len(rgb) != width * height * 3
            or not self._start <= at <= now
            or now - at >= MAX_AGE_MS
            or at <= self._last
        ):
            return False
        if self._sequence and (at - self._last) * self.fps < 1000:
            self.counts["sampled_out"] += 1
            return True
        if self._pending:
            self.counts["overwritten"] += 1
        self._expires = now + 15000
        self._sequence += 1
        self._last = at
        received = utcnow()
        # This is the HA proxy receipt time. Camera exposure time is unknown.
        header = Header(
            codec="legacy",
            pixel_format="rgb24",
            width=width,
            height=height,
            numerator=1,
            denominator=1000,
            pts=at,
            dts=None,
            keyframe=True,
            arrival_ms=now,
            size=len(rgb),
            parameters_size=0,
        )
        self._pending = Video(
            (self.camera, "sub"),
            self._epoch,
            self._sequence,
            at,
            received - timedelta(milliseconds=now - at),
            received,
            None,
            self._session,
            Sample(header, b"", rgb),
        )
        self._ready.set()
        return True

    @property
    def pending(self):
        return int(self._pending is not None)

    def recognition(self):
        return {
            **{
                outcome: sum(
                    self.counts[f"{outcome}/{kind}"]
                    for kind in ("person", "other", "gap")
                )
                for outcome in OUTCOMES
            },
            "rejections": dict(self.rejections),
        }

    def finish(self, ticket, outcome, rejection=None):
        if not self.accepts(ticket) or outcome not in OUTCOMES:
            return False
        if rejection not in (None, "none") and rejection not in REJECTIONS:
            return False
        self._rejection = rejection
        self._outcome = outcome
        self._compare()
        return True

    def _compare(self):
        if self._outcome and not self._busy and self._pending is None:
            coverage = (
                "person" if self._person else "other" if self._observed else "gap"
            )
            self.counts[f"{self._outcome}/{coverage}"] += 1
            if (
                self._outcome in ("unknown", "no_face")
                and self._rejection in REJECTIONS
            ):
                self.rejections[self._rejection] += 1
            self._ticket = self._outcome = None

    def current(self, frame):
        return (
            not self._stopped
            and frame.session is self._session
            and frame.epoch == self._epoch
            and millis() - frame.observed_ms < MAX_AGE_MS
        )

    async def next(self):
        while not self._stopped and self._pending is None:
            await self._ready.wait()
            self._ready.clear()
        frame, self._pending = self._pending, None
        self._busy = frame is not None
        return frame

    def complete(self, update):
        self._busy = False
        self._observed |= update.coverage in ("empty", "observed")
        self._person |= any(
            a.reason == "match" and a.detection.label == "person"
            for a in update.associations
        )
        self._compare()

    async def stop(self):
        self._stopped = True
        self._ticket = self._pending = self._outcome = None
        self._ready.set()
