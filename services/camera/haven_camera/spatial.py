"""Camera-local geometry on reliable sightings, before visit compaction."""

from dataclasses import dataclass, field, replace
from math import dist
from uuid import UUID

from .association import Point
from .settings import EffectiveCamera, Line, Rule, Spatial, Zone
from .tracking import Association, Update

# Normalized decimal coordinates can round to either side of an exact margin.
EPSILON = 1e-10


def _distance(a, b, point: Point) -> tuple[float, float]:
    """Signed perpendicular distance and fractional position along A -> B."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    x, y = point[0] - a[0], point[1] - a[1]
    length = dist(a, b)
    return (dx * y - dy * x) / length, (dx * x + dy * y) / (length * length)


def _side(zone: Zone, point: Point, options: Spatial) -> int:
    inside = zone.contains(*point)
    margin = options.entry_margin if inside else options.exit_margin
    for i, b in enumerate(zone.polygon):
        a = zone.polygon[i - 1]
        offset, position = _distance(a, b, point)
        if position < 0:
            distance = dist(point, a)
        elif position > 1:
            distance = dist(point, b)
        else:
            distance = abs(offset)
        if distance <= margin + EPSILON:
            return 0
    return 1 if inside else -1


@dataclass(frozen=True)
class _Side:
    """Neutral samples interrupt confirmation without flipping the stable side."""

    stable: int = 0
    last: int = 0
    count: int = 0
    since: int = 0

    def sample(self, side: int, now: int, persistence: int) -> "_Side":
        count = min(self.count + 1, persistence) if side == self.last else 1
        stable = side if side and count == persistence else self.stable
        return _Side(stable, side, count, self.since if side == self.last else now)


@dataclass
class _Occupancy:
    side: _Side = _Side()
    dwell: int = 0
    reported: int = 0
    anchor: Point | None = None
    stationary: int = 0
    stopped: bool = False


@dataclass(frozen=True)
class _Crossing:
    side: _Side = _Side()
    at: int | None = None
    uncertainty_ms: int | None = None


@dataclass(frozen=True)
class TrackPath:
    epoch: int
    segment: int
    ms: int
    foot: Point
    point: Point
    uncertainty_ms: int | None
    zones: dict[str, _Occupancy] = field(default_factory=dict)
    lines: dict[str, _Crossing] = field(default_factory=dict)


def _zone(
    zone: Zone,
    options: Spatial,
    prior: TrackPath,
    current: TrackPath,
    thresholds: tuple[int, ...],
    facts: list[dict],
) -> _Occupancy:
    old = prior.zones.get(zone.id, _Occupancy())
    point, now = current.point, current.ms
    elapsed = now - prior.ms
    sample = _side(zone, point, options)
    side = old.side.sample(sample, now, options.persistence)
    if side.stable != old.side.stable and old.side.stable:
        if side.stable == -1:
            facts.append(
                {
                    "kind": "exit",
                    "zone": zone.id,
                    "at_ms": side.since,
                    "duration_ms": old.dwell,
                }
            )
        else:
            facts.append({"kind": "entry", "zone": zone.id, "at_ms": side.since})

    # Start at the first clear inside sample. A confirmed exit re-arms both
    # timers. A boundary sample never contributes time in either direction.
    state = replace(old, side=side)
    if state.anchor and dist(point, state.anchor) > options.stop_radius + EPSILON:
        state.anchor, state.stationary, state.stopped = None, 0, False
    if sample != 1:
        return state if side.stable == 1 else _Occupancy(side)
    if old.side.last != 1:
        elapsed = 0
    elif zone.touches(prior.point, point):
        # A straight step across the cutout of a concave zone.
        state = _Occupancy(side)
        elapsed = 0
    state.dwell += elapsed
    if state.anchor is None:
        state.anchor = point
    else:
        state.stationary += elapsed

    if side.stable == 1:
        for seconds in thresholds:
            if state.reported < seconds * 1000 <= state.dwell:
                facts.append(
                    {
                        "kind": "dwell",
                        "zone": zone.id,
                        "at_ms": now,
                        "duration_ms": state.dwell,
                        "threshold_s": seconds,
                    }
                )
        state.reported = state.dwell
        if not state.stopped and state.stationary >= options.stop_s * 1000:
            facts.append(
                {
                    "kind": "stop",
                    "zone": zone.id,
                    "at_ms": now,
                    "duration_ms": state.stationary,
                    "threshold_s": options.stop_s,
                }
            )
            state.stopped = True
    return state


def _line(
    line: Line,
    options: Spatial,
    prior: TrackPath,
    current: TrackPath,
    facts: list[dict],
) -> _Crossing:
    old = prior.lines.get(line.id, _Crossing())
    a, b = line.points
    offset, position = _distance(a, b, current.point)
    margin = options.entry_margin + EPSILON
    sample = 1 if offset > margin else -1 if offset < -margin else 0
    side = old.side.sample(sample, current.ms, options.persistence)
    origin = old.side.stable
    at, error = old.at, old.uncertainty_ms
    if origin:
        # Intersect consecutive measured steps, never a shortcut from the
        # last stable side. Remember the crossing while confirming direction.
        before, start = _distance(a, b, prior.point)
        if origin * offset > 0:
            at = None
        elif origin * before > 0:
            fraction = before / (before - offset)
            along = start + fraction * (position - start)
            at = (
                round(prior.ms + (current.ms - prior.ms) * fraction)
                if EPSILON < along < 1 - EPSILON
                else None
            )
            # The intersection estimates where within a measured step the
            # crossing happened. Allow the entire step plus both clock errors.
            error = None
            if (
                at is not None
                and prior.uncertainty_ms is not None
                and current.uncertainty_ms is not None
                and min(prior.uncertainty_ms, current.uncertainty_ms) >= 0
            ):
                error = max(
                    at - prior.ms + prior.uncertainty_ms,
                    current.ms - at + current.uncertainty_ms,
                )
        elif offset == 0 and not EPSILON < position < 1 - EPSILON:
            at = None
        if side.stable != origin and at is not None:
            confirmation = current.uncertainty_ms
            facts.append(
                {
                    "kind": "crossing",
                    "line": line.id,
                    "at_ms": at,
                    "uncertainty_ms": max(error, confirmation)
                    if error is not None
                    and confirmation is not None
                    and confirmation >= 0
                    else None,
                    "direction": "negative_to_positive"
                    if origin < 0
                    else "positive_to_negative",
                }
            )
            at = None
    return _Crossing(side, at, error)


class SpatialRules:
    """Immutable camera policy. Stage a fresh path map for the writer to commit."""

    def __init__(self, config: EffectiveCamera, rules: list[Rule]):
        if not config.camera.spatial:
            raise ValueError("spatial analysis disabled")
        self.options = config.camera.spatial
        self.masks = config.masks
        self.zones = config.camera.zones
        self.minimum = config.min_score
        # Record facts at the configured class thresholds even when no mode
        # is known. Mode, schedule and action decisions belong to the agent.
        thresholds = {
            zone.id: {label: {self.options.dwell_s} for label in config.objects}
            for zone in self.zones
        }
        for rule in rules:
            if rule.camera == config.camera.id:
                thresholds[rule.zone][rule.when.label].add(rule.when.dwell_s)
        self.thresholds = {
            zone: {label: tuple(sorted(times)) for label, times in labels.items()}
            for zone, labels in thresholds.items()
        }

    def masked(self, foot: Point) -> bool:
        return any(mask.contains(*foot, boundary=True) for mask in self.masks)

    def advance(
        self, update: Update, matched: list[Association], paths: dict[UUID, TrackPath]
    ):
        """Filter confirmed matches and stage their next paths and facts."""
        stamp = update.source
        now = stamp.observed_ms
        options = self.options
        if update.coverage == "quiet":
            return (
                [],
                {
                    t.track_id: path
                    for t in update.tracks
                    if (path := paths.get(t.track_id))
                    and path.epoch == stamp.epoch
                    and path.segment == t.segment
                    and now - path.ms <= options.max_gap_ms
                },
                {},
            )

        # Gaps, misses, weak associations, ambiguity and ends all drop the
        # affected paths. Only a fresh reliable match can contribute facts.
        if update.coverage != "observed":
            return [], {}, {}
        visible, current, events = [], {}, {}
        for match in matched:
            track = match.track
            if match.reason != "match" or not track:
                continue
            foot = track.last.foot
            if self.masked(foot):
                continue
            visible.append(match)
            point = options.project(*foot)
            if (
                point is None
                or track.segment is None
                or match.detection.score < self.minimum
            ):
                continue
            path, facts = self.step(
                paths.get(track.track_id),
                TrackPath(
                    stamp.epoch, track.segment, now, foot, point, stamp.uncertainty_ms
                ),
                match.detection.label,
                match.detection.score,
            )
            current[track.track_id] = path
            if facts:
                events[track.track_id] = facts
        return visible, current, events

    def step(self, old: TrackPath | None, path: TrackPath, label: str, score: float):
        """Advance one reliable, visible foot in both live processing and preview."""
        options = self.options
        if (
            not old
            or old.epoch != path.epoch
            or old.segment != path.segment
            or path.ms - old.ms > options.max_gap_ms
            or any(m.touches(old.foot, path.foot) for m in self.masks)
        ):
            old = path
        facts = []
        for z in self.zones:
            if z.min_score is not None and score < z.min_score:
                continue
            thresholds = self.thresholds[z.id].get(label, (options.dwell_s,))
            path.zones[z.id] = _zone(z, options, old, path, thresholds, facts)
        for line in options.lines:
            path.lines[line.id] = _line(line, options, old, path, facts)
        return path, sorted(facts, key=lambda fact: fact["at_ms"])
