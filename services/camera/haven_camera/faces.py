"""Select recent views on the capture loop, independently of scanner progress."""

import asyncio
import math
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass, field
from uuid import UUID

from .detection import StaleFrame
from .encoding import Crop
from .face_views import (
    MAX_HEAD_PIXELS,
    MAX_PEOPLE,
    MAX_VIEWS,
    Calibration,
    CroppedPicture,
    Head,
    Matcher,
    MatchReply,
    Reply,
    Revisions,
    extract,
    intersects,
)
from .ingest import Supervisor
from .settings import FACE_ALIGNMENT_MS
from .tracking import IdentityKey, Update, check_order
from .video import Timestamp, Video


@dataclass(frozen=True)
class Decision:
    key: IdentityKey
    result: Reply
    # Exact masked main picture and absolute half-open face bounds, if usable.
    sub: Timestamp
    main: Timestamp
    crop: Crop | None
    revisions: Revisions | None = None

    @property
    def final(self) -> bool:
        return self.result.outcome in ("identified", "uncertain")


@dataclass(frozen=True)
class _Sample:
    sub: Video
    regions: dict[IdentityKey, tuple[Crop, Crop]]


@dataclass(frozen=True)
class _View:
    sub: Video
    main: Timestamp
    region: Crop
    head: Head = field(repr=False)


def aligned(sub: Timestamp, main: Timestamp) -> bool:
    a, b = sub.uncertainty_ms, main.uncertainty_ms
    return (
        main.stream == (sub.stream[0], "main")
        and a is not None
        and a >= 0
        and b is not None
        and b >= 0
        and abs(main.observed_ms - sub.observed_ms) + a + b <= FACE_ALIGNMENT_MS
    )


class FaceSelector:
    """One per tracker session. Feed every update, including gaps, even while busy."""

    def __init__(self, calibration: Calibration, capture: Supervisor, matcher: Matcher):
        if matcher.interface_version != 1:
            raise ValueError("incompatible face matcher")
        self._plane = calibration
        self._capture = capture
        self._matcher = matcher
        self._last: Timestamp | None = None
        self._pending: deque[_Sample] = deque(maxlen=MAX_VIEWS)
        self._live: dict[IdentityKey, Decision | None] = {}
        self._job: asyncio.Task | None = None
        self._generation = 0
        self._stopped = False
        self.counts: Counter[str] = Counter()

    @property
    def decisions(self) -> dict[IdentityKey, Decision]:
        return {k: d for k, d in self._live.items() if d is not None}

    @property
    def pending(self) -> bool:
        return bool(self._pending)

    def reset(self) -> None:
        """A continuation visit can keep the same physical track and segment."""
        self._generation += 1
        self._live.clear()
        self._pending.clear()

    def stop(self) -> None:
        self._stopped = True
        self._last = None
        self.reset()
        if self._job is not None:
            self._job.cancel()

    def _retain(self, keys: set[IdentityKey]) -> None:
        for key in self._live.keys() - keys:
            del self._live[key]
        self._prune()

    def _prune(self) -> None:
        # Observations can arrive while the previous batch is in flight.
        # Drop newly resolved people without dropping their neighbors.
        wanted = {k for k, d in self._live.items() if not d or not d.final}
        for sample in self._pending:
            for key in sample.regions.keys() - wanted:
                del sample.regions[key]
        self._pending = deque((s for s in self._pending if s.regions), maxlen=MAX_VIEWS)

    def exit(self, track_id: UUID) -> None:
        self._retain({k for k in self._live if k[0] != track_id})

    def observe(self, update: Update, sub: Video | None = None) -> None:
        """Invalidate broken segments synchronously. Never wait for decode or GPU."""
        source, last = update.source, self._last
        if self._stopped or source.stream != (self._plane.camera, "sub"):
            raise StaleFrame
        check_order(source, last)
        if last and source.epoch != last.epoch:
            self._retain(set())
        self._last = source
        if update.coverage == "quiet":
            self._retain(
                {
                    (t.track_id, t.segment)
                    for t in update.tracks
                    if t.state == "active" and t.segment is not None
                }
            )
            return

        people = [a for a in update.associations if a.detection.label == "person"]
        keys = {
            i: a.identity_key
            for i, a in enumerate(people)
            if a.identity_key
            and a.track
            and a.reason == "match"
            and a.track.last.source == source
            and a.track.last.detection == a.detection
            and a.identity_key == (a.track.track_id, a.track.segment)
        }
        self._retain(set(keys.values()))
        if not keys:
            return
        self.counts["eligible"] += len(keys)
        if sub is None or sub.timestamp() != source or not self._capture.current(sub):
            self.counts["stale"] += 1
            return
        if (sub.sample.header.width, sub.sample.header.height) != self._plane.sub:
            self.counts["geometry"] += 1
            return
        regions = [self._plane.region(a.detection) for a in people]
        ready = {}
        for i, key in keys.items():
            old = self._live.setdefault(key, None)
            if old and old.final:
                continue
            region, owner = regions[i]
            # Even weak and unassociated bystanders can own a face. Neither
            # their score nor a better face inside the overlap breaks the tie.
            if any(
                i != j and intersects(region, r) for j, (r, _) in enumerate(regions)
            ):
                self.counts["ambiguous"] += 1
                continue
            x, y, u, v = region
            if (u - x) * (v - y) > MAX_HEAD_PIXELS:
                self.counts["oversize"] += 1
                continue
            ready[key] = region, owner
        if ready:
            self.counts["queued"] += len(ready)
            if len(self._pending) == MAX_VIEWS:
                self.counts["superseded"] += 1
            self._pending.append(_Sample(sub, ready))

    async def resolve(
        self,
        *,
        deadline: float,
        cycle: asyncio.Lock | None = None,
        save: Callable[[Decision], Awaitable[bool]] | None = None,
    ) -> tuple[Decision, ...]:
        """Drain once under a shared event-loop deadline. Return only changes."""
        if self._stopped or not self._pending:
            return ()
        if self._job is not None:
            self.counts["busy"] += 1
            return ()
        remaining = deadline - asyncio.get_running_loop().time()
        if not math.isfinite(remaining) or remaining <= 0:
            self.counts["timeout"] += 1
            self._pending.clear()
            return ()
        samples = tuple(reversed(self._pending))
        self._pending.clear()
        results = []
        generation = self._generation
        self._job = asyncio.create_task(
            self._batch(samples, results, deadline, generation)
        )
        try:
            try:
                await asyncio.wait_for(self._job, remaining)
            except asyncio.TimeoutError:
                self.counts["timeout"] += 1
                return ()
            # Scanning and SQL share this lock. Never hold it over decode or
            # matching. Recheck all contributors after waiting for the writer.
            async with cycle if cycle is not None else nullcontext():
                changed = []
                for key, views, reply, revisions in results:
                    if asyncio.get_running_loop().time() >= deadline:
                        self.counts["timeout"] += 1
                        break
                    if generation != self._generation or not all(
                        self._current(key, v) for v in views
                    ):
                        self.counts["stale"] += 1
                        continue
                    decision = self._decide(key, views, reply, revisions)
                    if not decision:
                        continue
                    if save and not await save(decision):
                        self.counts["stale"] += 1
                        continue
                    self._live[key] = decision
                    self.counts[decision.result.outcome] += 1
                    changed.append(decision)
                self._prune()
                return tuple(changed)
        finally:
            self._job = None

    async def _collect(self, samples: tuple[_Sample, ...]):
        # Rotate admission across batches. Each main frame is decoded once
        # for all people and released as soon as their crops have been copied.
        eligible = [k for k in self._live if any(k in s.regions for s in samples)]
        self.counts["capacity"] += max(0, len(eligible) - MAX_PEOPLE)
        batches: dict[IdentityKey, list[_View]] = {k: [] for k in eligible[:MAX_PEOPLE]}
        await self._recover(samples, batches)
        return batches

    async def _recover(self, samples, batches):
        for sample in samples:
            sub = sample.sub
            keys = batches.keys() & sample.regions.keys() & self._live.keys()
            if not keys or not self._capture.current(sub):
                self.counts["stale"] += 1
                continue
            try:
                main = await self._capture.aligned(sub, tolerance_ms=FACE_ALIGNMENT_MS)
            except (ValueError, OSError, EOFError):
                self.counts["decode_error"] += 1
                continue
            self._append(sample, main, batches)
            del main

    def _append(self, sample, main, batches):
        sub = sample.sub
        keys = batches.keys() & sample.regions.keys()
        if main is None or not aligned(sub, main):
            self.counts["unaligned"] += 1
            return
        if (main.width, main.height) != self._plane.main or (
            not isinstance(main, CroppedPicture)
            and len(main.rgb) != main.width * main.height * 3
        ):
            self.counts["geometry"] += 1
            return
        if not self._capture.current(main) or not self._capture.current(sub):
            self.counts["stale"] += 1
            return
        self.counts["aligned"] += 1
        stamp = main.timestamp()
        for key in keys & self._live.keys():
            if any(v.main == stamp for v in batches[key]):
                continue
            region, owner = sample.regions[key]
            head = extract(main, region, owner)
            batches[key].append(_View(sub, stamp, region, head))

    async def _batch(self, samples, results, deadline, generation):
        if not self._matcher.healthy():
            self.counts["unavailable"] += 1
            return
        batches = await self._collect(samples)
        for key, group in batches.items():
            if generation != self._generation:
                return
            if asyncio.get_running_loop().time() >= deadline:
                raise asyncio.TimeoutError
            fresh = [v for v in group if self._current(key, v)]
            if not fresh:
                continue
            self._live[key] = self._live.pop(key)
            heads = tuple(v.head for v in fresh)
            self.counts["requests"] += 1
            self.counts["views"] += len(heads)
            try:
                data = await self._matcher.match(self._plane.camera, heads)
                if isinstance(data, MatchReply):
                    reply, revisions = data.result, data.revisions
                else:
                    reply, revisions = Reply.model_validate(data), None
                reply.validate_for(heads)
            except asyncio.TimeoutError:
                raise
            except BlockingIOError:
                self.counts["busy"] += 1
                return
            except Exception:  # noqa: BLE001 - keep private adapter failures local
                self.counts["unavailable"] += 1
                continue
            if asyncio.get_running_loop().time() >= deadline:
                raise asyncio.TimeoutError
            results.append((key, fresh, reply, revisions))

    def _decide(
        self,
        key: IdentityKey,
        fresh: list[_View],
        reply: Reply,
        revisions: Revisions | None,
    ) -> Decision | None:
        previous = self._live[key]
        if (
            previous
            and reply.outcome == "no_face"
            and previous.result == reply
            and previous.revisions == revisions
        ):
            return None
        if previous and previous.result.outcome == "unmatched":
            if reply.outcome == "no_face" or (
                reply.outcome == "unmatched"
                and reply.quality <= previous.result.quality
            ):
                return None
            if reply.outcome == "identified":
                reply = Reply(outcome="uncertain", reason="conflicting_views")
        view = fresh[reply.index or 0]
        crop = None
        if reply.box:
            a, b, _, _ = view.region
            x, y, u, v = reply.box
            crop = a + x, b + y, a + u, b + v
        return Decision(key, reply, view.sub.timestamp(), view.main, crop, revisions)

    def _current(self, key, view):
        return (
            key in self._live
            and self._capture.current(view.sub)
            and self._capture.current(view.main)
        )
