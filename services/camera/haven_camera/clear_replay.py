"""One private Clear replay per Fluent activity interval. No live associations."""

from dataclasses import dataclass, replace

from .face_views import Calibration, CroppedPicture
from .ingest import Supervisor
from .recovery import Preview, RegionSink, Sink
from .ring import missing
from .video import Gap, Picture, Video


@dataclass(frozen=True)
class Chunk:
    start_ms: int
    end_ms: int
    gaps: tuple[Gap, ...]


class _Invalid(Exception):
    """Abort the supervised exchange, including any remaining picture writes."""


class ClearWindow:
    """Pin both readers at onset. A single consumer drains incrementally in RAM."""

    def __init__(
        self,
        capture: Supervisor,
        plane: Calibration,
        trigger: Video,
        *,
        pre_ms: int,
        tail_ms: int,
        skew_ms: int,
        previous_end_ms: int | None = None,
    ):
        sub = capture.buffers.get((plane.camera, "sub"))
        main = capture.buffers.get((plane.camera, "main"))
        if (
            sub is None
            or main is None
            or main.ring is None
            or trigger.stream != sub.stream.key
            or not capture.current(trigger)
            or trigger.observed_ms < main.start_ms
            or sub.dimensions != plane.sub
            or main.dimensions != plane.main
            or sub.stream.masks != main.stream.masks
        ):
            raise ValueError("expected a current preview and compatible buffered view")
        self._capture = capture
        self._plane = plane
        self._trigger = trigger.timestamp()
        self._session = main.session
        self._epoch = main.epoch
        # Regions contain mutable coordinate lists, even on frozen streams.
        self._masks = tuple(m.model_copy(deep=True) for m in main.stream.masks)
        self._retention = main.ring.limits.seconds * 1000
        self._chunk_ms = min(2000, self._retention // 2)
        if (
            any(type(n) is not int or n <= 0 for n in (pre_ms, tail_ms, skew_ms))
            or max(pre_ms, tail_ms) + skew_ms > self._chunk_ms
            or (previous_end_ms is not None and type(previous_end_ms) is not int)
        ):
            raise ValueError("expected positive replay margins within one chunk")
        self._before = pre_ms + skew_ms
        self._after = tail_ms + skew_ms
        self._skew = skew_ms
        self._activity_end = trigger.observed_ms
        self._floor = max(sub.start_ms, main.start_ms)
        self._cursor = trigger.observed_ms - self._before
        self._neighbor = False
        if previous_end_ms is not None:
            self._floor = max(self._floor, previous_end_ms + self._after)
            self._neighbor = previous_end_ms + self._after > self._cursor
        # Independent frame phases can put the left edge between pictures.
        # Never widen into an earlier epoch or another visit's padding.
        first = main.ring.covering_start(self._cursor)
        if first >= max(self._floor, trigger.observed_ms - self._chunk_ms):
            self._cursor = first
        self._covered_to = self._cursor
        self._closed = self._reading = self._lost = False

    def advance(
        self, end_ms: int, *, final: bool = False, next_start_ms: int | None = None
    ):
        """Supply the exclusive activity end. Finalize after observing the tail."""
        if (
            self._closed
            or type(end_ms) is not int
            or (next_start_ms is not None and type(next_start_ms) is not int)
            or end_ms < self._activity_end
            or end_ms <= self._trigger.observed_ms
            or (next_start_ms is not None and not final)
        ):
            raise ValueError("expected an ordered activity interval")
        self._activity_end = end_ms
        self._closed = final
        if next_start_ms is not None:
            # Neither visit owns an overlap, even if only the padding intersects.
            self._neighbor |= end_ms + self._after > next_start_ms - self._before

    def _invalid(self) -> str | None:
        if self._neighbor:
            return "neighbor"
        sub = self._capture.buffers[self._trigger.stream]
        main = self._capture.buffers[self._plane.camera, "main"]
        if (
            self._trigger.session is not sub.session
            or self._trigger.epoch != sub.epoch
            or self._session is not main.session
            or self._epoch != main.epoch
        ):
            return "reset"
        if (
            sub.dimensions != self._plane.sub
            or main.dimensions != self._plane.main
            or sub.stream.masks != self._masks
            or main.stream.masks != self._masks
        ):
            return "view"
        return None

    @property
    def complete(self) -> bool:
        """Coverage only. This says nothing about subject identity or alignment."""
        return (
            self._closed
            and self._cursor == self._activity_end + self._after
            and not self._lost
            and not self._invalid()
        )

    async def _read(
        self, emit: Sink | RegionSink, *, preview: Preview | None = None
    ) -> Chunk | None:
        """Try one chunk. None means caught up. Treat emitted pictures as provisional."""
        if self._reading:
            raise RuntimeError("concurrent replay read")
        start = self._cursor
        limit = self._activity_end + (self._after if self._closed else -self._skew)
        if start >= limit or (not self._closed and limit - start < self._chunk_ms):
            return None
        end = min(limit, start + self._chunk_ms)
        if reason := self._invalid():
            end = limit
            gaps = (Gap(reason, start, end),)
        elif limit - start > self._retention:
            # Collapse an arbitrarily long backlog without scheduling stale jobs.
            end = limit - self._retention
            gaps = (Gap("late", start, end),)
        else:
            self._reading = True
            try:
                gaps = await self._decode(start, end, emit, preview)
            finally:
                self._reading = False
        self._cursor = end
        self._lost |= bool(gaps)
        return Chunk(start, end, gaps)

    async def _decode(
        self, start: int, end: int, emit: Sink | RegionSink, preview: Preview | None
    ) -> tuple[Gap, ...]:
        ring = self._capture.buffers[self._plane.camera, "main"].ring
        prefix = None
        coverage = []
        expected = {}

        def check():
            if reason := self._invalid():
                raise _Invalid(reason)
            # Eviction removes whole groups, oldest first. Pin only the ID.
            if prefix is not None and prefix not in ring:
                raise _Invalid("evicted")

        def select():
            nonlocal prefix
            check()
            plan = ring.plan(max(start, self._floor), end)
            if plan:
                prefix = plan[0][0]
            # The codec returns PTS, not packet IDs. Duplicate PTS in a decode
            # group cannot name an exact picture, even in the dependency prefix.
            ends = ring.replay_ends()
            seen = set()
            for seq, wanted in plan:
                packet = ring._packet(seq)
                h = packet.sample.header
                if h.keyframe:
                    seen.clear()
                if h.pts in seen:
                    raise _Invalid("ambiguous")
                seen.add(h.pts)
                if wanted:
                    at = packet.observed_ms
                    if at in expected:
                        raise _Invalid("ambiguous")
                    expected[at] = seq, ends[seq]
            return plan, None

        def current(picture, size):
            # Checking retention can itself expire the keyframe.
            retained = self._capture.current(picture)
            check()
            at = picture.observed_ms
            if (
                picture.stream != (self._plane.camera, "main")
                or (picture.width, picture.height) != size
                or not retained
                or at not in expected
                or expected[at][0] != picture.sequence
                or (coverage and at <= coverage[-1][0])
            ):
                raise _Invalid("ambiguous")
            # Never continue a reliable segment across a missing picture.
            if preview and at > (coverage[-1][1] if coverage else self._covered_to):
                raise _Invalid("missing")

        async def choose(picture: Picture):
            current(picture, preview.size)
            boxes = await preview.choose(picture)
            current(picture, preview.size)
            return boxes

        async def receive(picture: Picture | CroppedPicture):
            current(picture, self._plane.main)
            at = picture.observed_ms
            _, right = expected.pop(at)
            pending = emit(picture)
            if pending is not None:
                await pending
            check()
            coverage.append((at, right))

        try:
            failure = await self._capture.recover_batch(
                self._plane.camera,
                0,
                select,
                receive,
                prepare=False,
                preview=replace(preview, choose=choose) if preview else None,
            )
            if failure:
                return (Gap(failure, start, end),)
            check()
        except _Invalid as exc:
            return (Gap(str(exc), start, end),)

        # A frame straddling a chunk edge is delivered once. Carry its measured
        # duration across the edge without carrying its pixels or repeating it.
        if self._covered_to > start:
            coverage.append((start, self._covered_to))
        gaps = tuple(missing(start, end, coverage))
        if expected and not gaps:
            return (Gap("incomplete", start, end),)
        self._covered_to = max((right for _, right in coverage), default=end)
        return gaps


class ClearReplay(ClearWindow):
    """Recover full masked pictures for the offline interval check."""

    async def read(self, emit: Sink) -> Chunk | None:
        """Try one chunk. None means caught up. Treat pictures as provisional."""
        return await self._read(emit)
