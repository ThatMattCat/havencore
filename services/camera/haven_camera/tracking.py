"""Bounded tracking for one scanner session. Uses only source time and masked boxes."""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from math import dist
from typing import Literal
from uuid import UUID, uuid4

from .association import HIGH_SCORE, Associator, ByteTrack, Motion, Point, Target
from .detection import Scan, StaleFrame
from .domain import Detection, Manifest
from .video import Timestamp

MAX_TRACKS = 128
HISTORY = 32
EndReason = Literal["reset", "timeout", "exit", "ambiguous", "stop"]
Coverage = Literal["quiet", "gap", "empty", "observed"]
IdentityKey = tuple[UUID, int]


@dataclass(frozen=True)
class Sighting:
    source: Timestamp
    producer: Manifest
    detection: Detection
    overlap: float | None

    @property
    def foot(self) -> Point:
        left, _, right, bottom = self.detection.box
        return (left + right) / 2, bottom


@dataclass(frozen=True)
class Track:
    track_id: UUID
    started: Timestamp
    state: Literal["tentative", "active", "lost", "ended"]
    trail: tuple[Sighting, ...]
    # First sequence of this uninterrupted run of reliable observations.
    segment: int | None
    _motion: Motion = field(repr=False)
    _anchor: Sighting | None = field(repr=False)
    misses: int = 0
    end_reason: EndReason | None = None

    @property
    def last(self) -> Sighting:
        return self.trail[-1]

    @property
    def stationary_ms(self) -> int:
        if self._anchor is None:
            return 0
        return self.last.source.observed_ms - self._anchor.source.observed_ms

    @property
    def displacement(self) -> Point | None:
        """Normalized bottom-center change. No inferred travel across a break."""
        if (
            self._anchor is None
            or len(self.trail) < 2
            or self.segment == self.last.source.sequence
        ):
            return None
        x, y = self.last.foot
        prev_x, prev_y = self.trail[-2].foot
        return x - prev_x, y - prev_y

    def end(self, reason: EndReason) -> "Track":
        return replace(self, state="ended", end_reason=reason)

    def seen(self, sighting: Sighting, reliable: bool) -> "Track":
        anchor = self._anchor
        segment = self.segment
        if segment is None:
            segment = sighting.source.sequence
        dt = sighting.source.observed_ms - self.last.source.observed_ms
        if anchor is None or dist(sighting.foot, anchor.foot) > 0.01:
            anchor = sighting
            motion = self._motion.update(sighting.detection.box, dt / 1000)
        else:
            # A measured stop should not extrapolate old velocity or rebound.
            motion = Motion.start(sighting.detection.box)
        return Track(
            self.track_id,
            self.started,
            "active",
            (*self.trail[1 - HISTORY :], sighting),
            segment if reliable else None,
            motion,
            anchor if reliable else None,
        )


@dataclass(frozen=True)
class Association:
    """One entry per input detection, in scan order. No predicted observations."""

    detection: Detection
    reason: Literal["start", "match", "weak", "ambiguous", "below_start", "capacity"]
    track: Track | None = None
    # Only confirmed, unambiguous person runs can group face evidence.
    identity_key: IdentityKey | None = None


@dataclass(frozen=True)
class Update:
    source: Timestamp
    coverage: Coverage
    associations: tuple[Association, ...]
    tracks: tuple[Track, ...]
    ended: tuple[Track, ...]


def check_order(
    source: Timestamp, last: Timestamp | None, *, replay: bool = False
) -> None:
    """Tracker and its consumers must agree on which updates can advance time."""
    if last and (
        source.session is not last.session
        or source.epoch < last.epoch
        or (
            source.epoch == last.epoch
            and (
                # Main sequence identifies the original packet in decode order.
                source.sequence == last.sequence
                or (not replay and source.sequence < last.sequence)
                or source.observed_ms <= last.observed_ms
            )
        )
    ):
        raise StaleFrame


class Tracker:
    """Single writer. Submit one complete scan or one gap per source sample."""

    def __init__(
        self,
        camera: str,
        adapter: Associator | None = None,
        *,
        timeout_ms: int = 2000,
        next_id: Callable[[], UUID] = uuid4,
        replay: bool = False,
    ):
        if adapter is None:
            adapter = ByteTrack()
        if (
            adapter.manifest.interface_version != 1
            or type(timeout_ms) is not int
            or not 0 < timeout_ms <= 60000
        ):
            raise ValueError("incompatible tracker or timeout")
        self._stream = camera, "main" if replay else "sub"
        self.adapter = adapter
        self._timeout = timeout_ms
        self._next_id = next_id
        self._tracks: tuple[Track, ...] = ()
        self._last: Timestamp | None = None
        self._quiet = False
        self._stopped = False

    def stop(self) -> tuple[Track, ...]:
        """Drain once and reject all later work, even from a newer epoch."""
        ended = tuple(t.end("stop") for t in self._tracks)
        self._stopped = True
        self._tracks = ()
        self._last = None
        return ended

    def exit(self, track_id: UUID) -> Track:
        """An independently confirmed exit. A detector miss alone cannot call it."""
        for i, track in enumerate(self._tracks):
            if track.track_id == track_id:
                self._tracks = self._tracks[:i] + self._tracks[i + 1 :]
                return track.end("exit")
        raise KeyError("unknown track")

    def gap(self, source: Timestamp) -> Update:
        """Rate limit, timeout or other loss of coverage with a source timestamp."""
        return self._advance(source.timestamp(), None)

    def update(self, scan: Scan) -> Update:
        if scan.reason == "quiet":
            if scan.calls or scan.detections:
                raise ValueError("invalid quiet frame")
        elif (
            scan.reason
            not in ("initial", "motion", "periodic", "always", "followup", "exposure")
            # A Clear replay can add one native region to the preview scan.
            or scan.calls not in ((1, 2, 3) if self._stream[1] == "main" else (1, 2))
            or len(scan.detections) > 128 * scan.calls
        ):
            raise ValueError("expected a complete scan")
        for d in scan.detections:
            x, y, u, v = d.box
            if not (
                d.label in self.adapter.manifest.classes
                and d.label in scan.producer.classes
                and 0 <= d.score <= 1
                and 0 <= x < u <= 1
                and 0 <= y < v <= 1
                and (u - x) * (v - y) > 0
            ):
                raise ValueError("invalid detection")
        return self._advance(scan.source.timestamp(), scan)

    def _advance(self, source: Timestamp, scan: Scan | None) -> Update:
        if self._stopped or source.stream != self._stream:
            raise StaleFrame
        check_order(source, self._last, replay=self._stream[1] == "main")

        live, ended = [], []
        for track in self._tracks:
            if track.started.epoch != source.epoch:
                ended.append(track.end("reset"))
            elif source.observed_ms - track.last.source.observed_ms >= self._timeout:
                ended.append(track.end("timeout"))
            else:
                live.append(track)

        associations = []
        if scan is None:
            coverage = "gap"
            live = [replace(t, state="lost", segment=None, _anchor=None) for t in live]
        elif scan.calls == 0:
            coverage = "quiet"
        else:
            coverage = "observed" if scan.detections else "empty"
            live, associations = self._match(source, scan, live, ended)
        self._last = source
        self._quiet = coverage == "quiet"
        self._tracks = tuple(live)
        return Update(source, coverage, tuple(associations), self._tracks, tuple(ended))

    def _match(
        self, source: Timestamp, scan: Scan, live: list[Track], ended: list[Track]
    ):
        targets = [
            Target(
                t.last.detection,
                t.state == "active",
                t._motion,
                source.observed_ms - t.last.source.observed_ms,
                self._quiet and t.state != "lost",
            )
            for t in live
        ]
        matches = self.adapter.match(targets, scan.detections)
        matched = {m.target for m in matches.pairs.values()}
        retained = []
        for i, t in enumerate(live):
            if i in matches.ambiguous_targets:
                ended.append(t.end("ambiguous"))
            elif i not in matched:
                retained.append(
                    replace(
                        t, state="lost", segment=None, _anchor=None, misses=t.misses + 1
                    )
                )

        associations = []
        slots = MAX_TRACKS - len(retained) - len(matched)
        for j, row in enumerate(scan.detections):
            if j in matches.ambiguous_detections:
                associations.append(Association(row, "ambiguous"))
            elif j in matches.pairs:
                match = matches.pairs[j]
                sighting = Sighting(source, scan.producer, row, match.overlap)
                previous = live[match.target]
                reliable = (
                    match.mutual_best
                    and row.score >= HIGH_SCORE
                    and match.overlap >= 0.35
                )
                track = previous.seen(sighting, reliable)
                retained.append(track)
                key = None
                if (
                    self.adapter.allow_identity
                    and row.label == "person"
                    and reliable
                    and previous.segment is not None
                ):
                    key = track.track_id, previous.segment
                associations.append(
                    Association(row, "match" if reliable else "weak", track, key)
                )
            elif row.score < self.adapter.high_score:
                associations.append(Association(row, "below_start"))
            elif not slots:
                associations.append(Association(row, "capacity"))
            else:
                sighting = Sighting(source, scan.producer, row, None)
                track = Track(
                    self._next_id(),
                    source,
                    "tentative",
                    (sighting,),
                    source.sequence if row.score >= HIGH_SCORE else None,
                    Motion.start(row.box),
                    sighting if row.score >= HIGH_SCORE else None,
                )
                slots -= 1
                retained.append(track)
                associations.append(Association(row, "start", track))
        return retained, associations
