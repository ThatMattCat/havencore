"""Measured paths for one visit member. No images, identity or predicted positions."""

from dataclasses import dataclass, replace
from math import hypot
from uuid import UUID

from psycopg.types.json import Jsonb

from .settings import Region

MAX_POINTS = 128
PAGE_SIZE = 16


@dataclass(frozen=True)
class Sample:
    ms: int
    foot: tuple[float, float]
    start: bool
    pinned: bool


def _simplify(points: tuple[Sample, ...], masks: tuple[Region, ...]):
    # Rank interior points by the position error at their actual sample time.
    # A reversal on a straight line matters too. Prefer short steps on ties.
    candidates = []
    for i in range(1, len(points) - 1):
        a, b, c = points[i - 1 : i + 2]
        if b.start or c.start or b.pinned:
            continue
        span = c.ms - a.ms
        fraction = (b.ms - a.ms) / span
        x, y = a.foot
        u, v = c.foot
        error = hypot(
            b.foot[0] - (x + fraction * (u - x)),
            b.foot[1] - (y + fraction * (v - y)),
        )
        candidates.append((round(error, 8), span, i))
    for _, _, i in sorted(candidates):
        if not any(m.touches(points[i - 1].foot, points[i + 1].foot) for m in masks):
            return points[:i] + points[i + 1 :]
    # Even breaks and protected crossings can exceed the budget. Keep the
    # original anchor and latest measurements, cutting the discarded interval.
    return (points[0], replace(points[2], start=True), *points[3:])


@dataclass(frozen=True)
class ObjectPath:
    member: UUID
    anchor: UUID
    origin_ms: int
    segment: int | None = None
    points: tuple[Sample, ...] = ()
    simplified: bool = False
    dirty: bool = False

    def measure(self, track, masks, max_gap_ms, *, pin=False):
        now = track.last.source.observed_ms - self.origin_ms
        foot = track.last.foot
        points = self.points
        start = (
            not points
            or self.segment != track.segment
            or now - points[-1].ms > max_gap_ms
            or track.trail[-2].source.observed_ms != self.origin_ms + points[-1].ms
            or any(mask.touches(points[-1].foot, foot) for mask in masks)
        )
        if pin and not start:
            points = (*points[:-1], replace(points[-1], pinned=True))
        points = (*points, Sample(now, foot, start, pin))
        compact = len(points) > MAX_POINTS
        return replace(
            self,
            segment=track.segment,
            points=_simplify(points, masks) if compact else points,
            simplified=self.simplified or compact,
            dirty=True,
        )

    def save(self, cur, visit, mask_revision):
        # The in-memory tail may predate an erasure. Recheck ownership inside
        # the same writer transaction as the visit revision and its notice.
        cur.execute(
            """INSERT INTO camera_member_paths
                   (member_id,anchor_id,mask_revision,simplified,points)
               SELECT m.id,%s,%s,%s,%s FROM camera_current_members m
               WHERE m.visit_id=%s AND m.id=%s AND NOT EXISTS (
                   SELECT FROM camera_evidence_erased d WHERE d.scope='owner'
                     AND d.id IN (m.id,m.visit_id,m.track_id))
               ON CONFLICT (member_id) DO UPDATE
                   SET points=excluded.points,simplified=excluded.simplified""",
            (
                self.anchor,
                mask_revision,
                self.simplified,
                Jsonb(
                    [
                        {"ms": p.ms, "x": p.foot[0], "y": p.foot[1], "start": p.start}
                        for p in self.points
                    ]
                ),
                visit,
                self.member,
            ),
        )
