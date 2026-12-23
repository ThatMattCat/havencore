"""Independent motion timing from sparse, masked rows. Never calibrate a stream."""

import math
from collections import Counter, deque
from itertools import pairwise
from statistics import median

import numpy as np
from PIL import Image

from .settings import FACE_ALIGNMENT_MS

SEARCH_MS = 350
BURST_MS = 500
MAX_SPREAD_MS = 40


def strips(size):
    width, height = size
    return tuple((0, y, width, y + 1) for y in (height * i // 8 for i in range(3, 7)))


def edges(rows, width):
    """Find isolated rising and falling edges in four bands across each row.

    Positions are in preview pixels. Skip mask boundaries, weak contrast and
    competing peaks of the same polarity. No RGB or luma history.
    """
    image = Image.frombytes("RGB", (len(rows[0]) // 3, len(rows)), b"".join(rows))
    gray = np.asarray(
        image.convert("L").resize((width, len(rows)), Image.Resampling.BOX),
        dtype=np.int16,
    )
    delta = gray[:, 2:] - gray[:, :-2]
    delta[(gray[:, 2:] == 0) | (gray[:, :-2] == 0)] = 0
    changes = np.stack((delta, -delta))
    result = {}
    for band, section in enumerate(np.array_split(changes, 4, axis=2)):
        for sign, row in zip(*np.nonzero(section.max(axis=2) >= 40)):
            strength = section[sign, row]
            peaks = np.flatnonzero(strength >= 0.7 * strength.max())
            if peaks[-1] - peaks[0] <= 3:
                result[band, sign, row] = (int(peaks[0]) + int(peaks[-1])) / 2
    return result


def _crossing(sub, key, at, position, direction):
    candidates = []
    for (a, left), (b, right) in pairwise(sub):
        if key not in left or key not in right or not 0 < b - a <= 150:
            continue
        x, y = left[key], right[key]
        if not min(x, y) <= position < max(x, y):
            continue
        rate = (b - a) / (y - x)
        delay = at - (a + (position - x) * rate)
        if abs(delay) <= SEARCH_MS:
            candidates.append((delay, rate))
    # Repeated crossings (including a reversal) have no unique correspondence.
    if len(candidates) == 1:
        delay, rate = candidates[0]
        if rate * direction > 0 and abs(rate) <= 25:
            return delay, 2 * abs(rate) + 2
    return None


def estimate(sub, main):
    """Compare three independent arrivals against *moving* preview edges."""
    if len(main) != 3 or any(
        not 50 <= b - a <= 150 for (a, _), (b, _) in pairwise(main)
    ):
        return None
    readings = []
    for key in main[0][1].keys() & main[1][1].keys() & main[2][1].keys():
        x, y, z = (row[key] for _, row in main)
        if (y - x) * (z - y) <= 0 or min(abs(y - x), abs(z - y)) < 3:
            continue
        points = [_crossing(sub, key, t, row[key], z - x) for t, row in main]
        if all(points):
            readings.extend(points)
    if len(readings) < 6:  # At least two independently measured features.
        return None
    offsets, errors = zip(*readings)
    center = median(offsets)
    return center, max(errors) + max(abs(d - center) for d in offsets), len(readings)


class TimingProbe:
    """Queue only scalars while the crop selector owns the decoder."""

    def __init__(self, plane, source):
        self.plane = plane
        self.source = source
        self.rows = strips(plane.main)
        self.preview = deque(maxlen=48)
        self.pending = deque(maxlen=12)
        self.next_ms = None
        self.counts = Counter()
        self.estimates = []

    def observe(self, frame, active):
        h = frame.sample.header
        rows = [
            frame.sample.data[3 * y * h.width : 3 * (y + 1) * h.width]
            for _, y, _, _ in strips(self.plane.sub)
        ]
        at = h.arrival_ms
        self.preview.append((at, edges(rows, h.width)))
        if self.next_ms is None:
            self.next_ms = at + 1400
        if at >= self.next_ms:
            self.next_ms = at + BURST_MS
            preview = tuple(p for p in self.preview if p[0] >= at - 1400)
            if active and any(
                abs(left[k] - right[k]) >= 3
                for (_, left), (_, right) in pairwise(preview)
                for k in left.keys() & right.keys()
            ):
                if len(self.pending) == self.pending.maxlen:
                    self.counts["overwritten"] += 1
                self.pending.append((at - 700, preview))

    async def sample(self):
        center, preview = self.pending.popleft()
        ring = self.source.buffers[self.plane.camera, "main"].ring
        expected, samples = {}, []

        def select():
            plan = {}
            # A nearby keyframe can shorten the decode prefix. Leave the
            # entire search interval inside the measured preview window.
            start = center - 100
            anchor = ring.by_arrival(start, key=True)
            if anchor and abs(anchor[1].arrival_ms - start) <= 200:
                start = anchor[1].arrival_ms
            for at in (start, start + 100, start + 200):
                pair = ring.by_arrival(at)
                if pair is None:
                    return [], {}
                stamp, header = pair
                if (header.width, header.height) != self.plane.main:
                    raise ValueError("main geometry changed")
                if abs(header.arrival_ms - at) > 50 or any(
                    stamp.observed_ms <= s.observed_ms for s in expected
                ):
                    return [], {}
                prefix = ring.plan(stamp.observed_ms, stamp.observed_ms + 1)
                if [seq for seq, wanted in prefix if wanted] != [stamp.sequence]:
                    return [], {}
                expected[stamp] = header.arrival_ms
                for seq, wanted in prefix:
                    plan[seq] = wanted or plan.get(seq, False)
            return sorted(plan.items()), {s.sequence: self.rows for s in expected}

        def receive(picture):
            arrival = expected.pop(picture.timestamp())
            rows = [picture.regions[box] for box in self.rows]
            samples.append((arrival, edges(rows, self.plane.sub[0])))

        failure = await self.source.recover_batch(
            self.plane.camera, 0, select, receive, prepare=False
        )
        if failure or expected or len(samples) != 3:
            self.counts["incomplete"] += 1
            return
        samples.sort(key=lambda s: s[0])
        result = estimate(preview, samples)
        if result is None:
            self.counts["inconclusive"] += 1
        else:
            self.estimates.append(result)

    def summary(self, failure):
        counts = dict(
            self.counts,
            bursts=len(self.estimates),
            timeouts=self.counts["timeouts"],
            inconclusive=self.counts["inconclusive"],
        )
        if not failure and len(self.estimates) >= 2:
            offsets, errors, points = zip(*self.estimates)
            center = median(offsets)
            error = math.ceil(max(e + abs(d - center) for d, e in zip(offsets, errors)))
            if max(offsets) - min(offsets) > MAX_SPREAD_MS:
                failure = "drift"
            elif error > FACE_ALIGNMENT_MS:
                failure = "uncertain"
            else:
                return counts | {
                    "status": "measured",
                    "crossings": sum(points),
                    "main_minus_sub_ms": round(center, 1),
                    "uncertainty_ms": error,
                }
        if not failure:
            if counts["timeouts"]:
                failure = "timeout"
            elif self.counts["incomplete"] and not counts["inconclusive"]:
                failure = "incomplete"
            else:
                failure = "motion"
        return counts | {"status": "insufficient", "reason": failure}
