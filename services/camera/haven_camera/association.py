"""One-to-one association in the camera plane. No appearance or gallery data."""

from dataclasses import dataclass
from typing import Protocol

import lap
import numpy as np

from .domain import Adapter, Detection, Manifest
from .scenario import OBJECTS

Box = tuple[float, float, float, float]
Point = tuple[float, float]
HIGH_SCORE = 0.60
MIN_IOU = 0.20
RECOVERY_IOU = 0.50


def _center(box: Box) -> Point:
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


@dataclass(frozen=True)
class Motion:
    """Constant velocity Kalman filter. Both center axes share a covariance."""

    position: Point
    velocity: Point = (0.0, 0.0)
    # Position variance, position/velocity covariance, velocity variance.
    covariance: tuple[float, float, float] = (0.005**2, 0.0, 0.5**2)

    def predict(self, seconds: float) -> Point:
        x, y = self.position
        vx, vy = self.velocity
        return x + seconds * vx, y + seconds * vy

    def update(self, box: Box, seconds: float) -> "Motion":
        # Trial noise in frame units: acceleration 0.4/s², measurement 0.005.
        p, c, v = self.covariance
        t = seconds
        p += 2 * t * c + t**2 * v + 0.4**2 * t**4 / 4
        c += t * v + 0.4**2 * t**3 / 2
        v += 0.4**2 * t**2
        innovation = p + 0.005**2
        kp, kv = p / innovation, c / innovation
        x, y = self.predict(t)
        mx, my = _center(box)
        dx, dy = mx - x, my - y
        vx, vy = self.velocity
        return Motion(
            (x + kp * dx, y + kp * dy),
            (vx + kv * dx, vy + kv * dy),
            ((1 - kp) * p, (1 - kp) * c, v - kv * c),
        )

    @classmethod
    def start(cls, box: Box) -> "Motion":
        return cls(_center(box))


@dataclass(frozen=True)
class Target:
    last: Detection
    active: bool
    motion: Motion
    elapsed_ms: int
    after_quiet: bool

    def predicted_box(self) -> Box:
        x, y = self.motion.predict(self.elapsed_ms / 1000)
        left, top, right, bottom = self.last.box
        w, h = (right - left) / 2, (bottom - top) / 2
        return x - w, y - h, x + w, y + h


@dataclass(frozen=True)
class Match:
    target: int
    overlap: float
    mutual_best: bool


@dataclass
class Matches:
    # Keyed by detection index, including second-pass hits.
    pairs: dict[int, Match]
    ambiguous_targets: set[int]
    ambiguous_detections: set[int]


class Associator(Adapter, Protocol):
    high_score: float
    allow_identity: bool

    def match(self, targets: list[Target], rows: tuple[Detection, ...]) -> Matches: ...


def _overlaps(boxes, targets, rows):
    a = np.asarray(boxes)[:, None, :]
    b = np.asarray([d.box for d in rows])[None, :, :]
    size = np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])
    intersection = np.prod(np.maximum(size, 0), axis=2)
    area = np.prod(a[..., 2:] - a[..., :2], axis=2) + np.prod(
        b[..., 2:] - b[..., :2], axis=2
    )
    same = np.equal.outer([t.last.label for t in targets], [d.label for d in rows])
    return np.where(same, intersection / (area - intersection), 0.0)


def _ambiguous(scores):
    """Mark competing plausible boxes in both directions before score splitting."""
    plausible = scores >= MIN_IOU
    near = plausible & (scores >= scores.max(axis=1, keepdims=True) - 0.10)
    return near & (near.sum(axis=1, keepdims=True) > 1)


def _associate(targets, rows, boxes, high_score):
    result = Matches({}, set(), set())
    if not targets or not rows:
        return result
    scores = _overlaps(boxes, targets, rows)
    # A moving subject may have stopped just before motion filtering kicked in.
    # Accept a stationary alternative only when neither side has a prediction.
    if any(t.after_quiet for t in targets):
        resting = _overlaps([t.last.box for t in targets], targets, rows)
        eligible = (
            np.array([t.after_quiet for t in targets])[:, None]
            & (scores.max(axis=1, keepdims=True) < MIN_IOU)
            & (scores.max(axis=0, keepdims=True) < MIN_IOU)
            & (resting >= 0.70)
        )
        scores = np.where(eligible, resting, scores)
    uncertain = _ambiguous(scores) | _ambiguous(scores.T).T
    ti, di = np.nonzero(uncertain)
    result.ambiguous_targets.update(ti.tolist())
    result.ambiguous_detections.update(di.tolist())
    best_target = scores.max(axis=0)
    best_detection = scores.max(axis=1)

    def assign(tracks, detections, minimum):
        if not tracks or not detections:
            return
        matrix = scores[np.ix_(tracks, detections)]
        # Put impossible edges outside the limit, including across classes.
        cost = np.where(matrix >= minimum, 1 - matrix, 2.0)
        _, selected, _ = lap.lapjv(cost, extend_cost=True, cost_limit=1.0)
        for i, j in enumerate(selected):
            if j >= 0:
                t, d = tracks[i], detections[j]
                overlap = float(matrix[i, j])
                mutual = bool(overlap == best_target[d] == best_detection[t])
                result.pairs[d] = Match(t, overlap, mutual)

    available = [i for i in range(len(targets)) if i not in result.ambiguous_targets]
    high, low = [], []
    for j, row in enumerate(rows):
        if j not in result.ambiguous_detections:
            (high if row.score >= high_score else low).append(j)
    # A weak but much closer continuation must not give a new, higher-score
    # neighbor the established track. Reserve that target for the second pass.
    primary = available
    if low and high:
        recovery = scores[:, low].max(axis=1)
        primary = [
            i
            for i in available
            if not (
                targets[i].active
                and recovery[i] >= RECOVERY_IOU
                and recovery[i] > scores[i, high].max()
            )
        ]
    assign(primary, high, MIN_IOU)
    matched = {m.target for m in result.pairs.values()}
    remaining = [i for i in available if targets[i].active and i not in matched]
    assign(remaining, low, RECOVERY_IOU)
    return result


class Overlap:
    """Single pass on last measured boxes, with the same abstention rules."""

    manifest = Manifest("overlap", 1, OBJECTS, "normalized xyxy", "tracker-v1")
    high_score = 0.0
    allow_identity = False

    def healthy(self) -> bool:
        return True

    def match(self, targets: list[Target], rows: tuple[Detection, ...]) -> Matches:
        return _associate(targets, rows, [t.last.box for t in targets], self.high_score)


class ByteTrack:
    """BYTE association adapted for source time, class gates and abstention."""

    manifest = Manifest(
        "bytetrack", 1, OBJECTS, "normalized xyxy", "tracker-v1", fallback="overlap"
    )
    high_score = HIGH_SCORE
    allow_identity = True

    def healthy(self) -> bool:
        return True

    def match(self, targets: list[Target], rows: tuple[Detection, ...]) -> Matches:
        boxes = [t.predicted_box() for t in targets]
        return _associate(targets, rows, boxes, self.high_score)
