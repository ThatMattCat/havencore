"""Select recent views on the capture loop, independently of scanner progress."""

import asyncio
import math
from collections import Counter, deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field, replace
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
from .tracking import Association, IdentityKey, Update, check_order
from .video import Timestamp, Video

FACE_BATCH_MS = 750


def improved_reply(previous: Reply | None, reply: Reply) -> Reply | None:
    """Compare another view of the same reliable segment, in observation order."""
    if previous and previous.outcome == "unmatched":
        if reply.outcome == "no_face" or (
            reply.outcome == "unmatched" and reply.quality <= previous.quality
        ):
            return None
        if reply.outcome == "identified":
            return Reply(outcome="uncertain", reason="conflicting_views")
    return reply


def absolute_crop(region: Crop, reply: Reply) -> Crop | None:
    if not reply.box:
        return None
    a, b, _, _ = region
    x, y, u, v = reply.box
    return a + x, b + y, a + u, b + v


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
        return self.result.final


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


def eligible_people(update: Update) -> tuple[list[Association], dict[int, IdentityKey]]:
    """Use only reliable matches. Keep every other person as a possible bystander."""
    source = update.source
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
    return people, keys


def head_regions(
    plane: Calibration,
    people: list[Association],
    keys: dict[int, IdentityKey],
    counts: Counter,
) -> dict[IdentityKey, tuple[Crop, Crop]]:
    """Reject oversized or shared crops before any region request."""
    regions = [plane.region(a.detection) for a in people]
    ready = {}
    for i, key in keys.items():
        region, owner = regions[i]
        # Even weak and unassociated bystanders can own a face. Neither
        # their score nor a better face inside the overlap breaks the tie.
        if any(i != j and intersects(region, r) for j, (r, _) in enumerate(regions)):
            counts["ambiguous"] += 1
            continue
        x, y, u, v = region
        if (u - x) * (v - y) > MAX_HEAD_PIXELS:
            counts["oversize"] += 1
            continue
        ready[key] = region, owner
    return ready


class FaceSelector:
    """One per tracker session. Feed every update, including gaps, even while busy."""

    prepare_decoder = True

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

        people, keys = eligible_people(update)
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
        pending = {}
        for i, key in keys.items():
            old = self._live.setdefault(key, None)
            if not old or not old.final:
                pending[i] = key
        ready = head_regions(self._plane, people, pending, self.counts)
        if ready:
            self.counts["queued"] += len(ready)
            if len(self._pending) == MAX_VIEWS:
                self.counts["superseded"] += 1
            self._pending.append(_Sample(sub, ready))

    async def resolve(
        self,
        *,
        deadline: float,
        ready: float | None = None,
        cycle: asyncio.Lock | None = None,
        save: Callable[[Decision], Awaitable[bool]] | None = None,
    ) -> tuple[Decision, ...]:
        """Drain once under a shared event-loop deadline. Return only changes."""
        if self._stopped or not self._pending:
            return ()
        if self._job is not None:
            self.counts["busy"] += 1
            return ()
        loop = asyncio.get_running_loop()
        if ready is None:
            ready = loop.time()
        remaining = deadline - loop.time()
        if not math.isfinite(ready) or not math.isfinite(remaining) or remaining <= 0:
            self.counts["timeout"] += 1
            self._pending.clear()
            return ()
        results = []
        generation = self._generation
        self._job = asyncio.create_task(
            self._batch(ready, results, deadline, generation)
        )
        try:
            try:
                await asyncio.wait_for(self._job, remaining)
                if not results:
                    return ()
                # The scanner and SQL share this lock. Charge contention to
                # the batch, but never abandon a thread mid-transaction.
                if cycle is not None:
                    await asyncio.wait_for(cycle.acquire(), deadline - loop.time())
            except asyncio.TimeoutError:
                self.counts["timeout"] += 1
                return ()
            try:
                changed = []
                for key, views, reply, revisions in results:
                    if loop.time() >= deadline:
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
                    if save:
                        saved = await save(decision)
                        if loop.time() >= deadline:
                            self.counts["timeout"] += 1
                            break
                        if (
                            not saved
                            or generation != self._generation
                            or not all(self._current(key, v) for v in views)
                        ):
                            self.counts["stale"] += 1
                            continue
                    self._live[key] = decision
                    self.counts[decision.result.outcome] += 1
                    changed.append(decision)
                self._prune()
                return tuple(changed)
            finally:
                if cycle is not None:
                    cycle.release()
        finally:
            self._job = None

    def _take(
        self, generation: int
    ) -> tuple[tuple[_Sample, ...], dict[IdentityKey, list[_View]]]:
        """Consume only this visit's samples, in newest-first order."""
        if generation != self._generation:
            return (), {}
        samples = tuple(reversed(self._pending))
        self._pending.clear()
        if not self._matcher.healthy():
            self.counts["unavailable"] += 1
            return (), {}
        eligible = [k for k in self._live if any(k in s.regions for s in samples)]
        self.counts["capacity"] += max(0, len(eligible) - MAX_PEOPLE)
        return samples, {k: [] for k in eligible[:MAX_PEOPLE]}

    def _select(self, candidates, batches):
        if not any(self._live[key] is None for key in batches):
            return candidates
        # Prefer a short decode prefix on the first attempt. Stable ties
        # favor the newest preview. Different people may need different frames.
        remaining = set(batches)
        selected = []
        for sample, stamp, prefix in sorted(
            candidates, key=lambda option: len(option[2])
        ):
            keys = remaining.intersection(sample.regions)
            if keys:
                regions = {key: sample.regions[key] for key in keys}
                selected.append((replace(sample, regions=regions), stamp, prefix))
                remaining.difference_update(keys)
        self.counts["superseded"] += len(candidates) - len(selected)
        return selected

    def _regions(self, targets, batches):
        # Keep owners in the parent. Two previews can select the same packet.
        requests = {}
        for stamp, samples in targets.items():
            boxes = {
                sample.regions[key][0]
                for sample in samples
                for key in batches.keys() & sample.regions.keys() & self._live.keys()
            }
            requests[stamp.sequence] = tuple(sorted(boxes))
        return requests

    def _plan(self, samples, batches, targets):
        candidates = []
        for sample in samples:
            if not batches.keys() & sample.regions.keys() or not self._capture.current(
                sample.sub
            ):
                self.counts["stale"] += 1
                continue
            try:
                pair = self._capture.aligned_plan(sample.sub, self._plane.main)
            except ValueError:
                self.counts["geometry"] += 1
                continue
            if pair is None:
                self.counts["unaligned"] += 1
                continue
            candidates.append((sample, *pair))

        # Sequence numbers follow decode order, including reordered pictures.
        plan = {}
        for sample, stamp, prefix in self._select(candidates, batches):
            targets.setdefault(stamp, []).append(sample)
            for seq, wanted in prefix:
                plan[seq] = wanted or plan.get(seq, False)
        return sorted(plan.items()), self._regions(targets, batches)

    async def _collect(self, ready, generation):
        targets: dict[Timestamp, list[_Sample]] = {}
        batches = None

        def select():
            nonlocal batches
            samples, batches = self._take(generation)
            return self._plan(samples, batches, targets)

        def collect(picture):
            samples = targets.pop(picture.timestamp(), None)
            if samples is None:
                raise ValueError("unexpected main packet")
            if generation == self._generation:
                for sample in samples:
                    self._append(sample, picture, batches)

        try:
            failure = await self._capture.recover_batch(
                self._plane.camera, ready, select, collect, prepare=self.prepare_decoder
            )
        except (ValueError, OSError, EOFError, RuntimeError):
            failure = "decode_error"
        finally:
            # Admission, startup or timeout can fail before selection. Never
            # spin on the same queue or clear a continuation's new samples.
            if batches is None and generation == self._generation:
                self._pending.clear()
        if failure:
            self.counts[failure] += 1
            return {}
        self.counts["stale"] += sum(map(len, targets.values()))
        for group in batches.values():
            group.sort(key=lambda view: view.sub.sequence, reverse=True)
        return batches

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

    async def _batch(self, ready, results, deadline, generation):
        if generation != self._generation:
            return
        if not self._matcher.healthy():
            self._pending.clear()
            self.counts["unavailable"] += 1
            return
        batches = await self._collect(ready, generation)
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
        reply = improved_reply(previous.result if previous else None, reply)
        if reply is None:
            return None
        view = fresh[reply.index or 0]
        crop = absolute_crop(view.region, reply)
        return Decision(key, reply, view.sub.timestamp(), view.main, crop, revisions)

    def _current(self, key, view):
        return (
            key in self._live
            and self._capture.current(view.sub)
            and self._capture.current(view.main)
        )
