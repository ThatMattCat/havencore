"""Private, single-camera Clear staging. Never writes to the visit catalog."""

import asyncio
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from dataclasses import dataclass
from datetime import timedelta
from uuid import UUID

from . import ingest
from .clear_replay import _Invalid
from .clear_tracks import ClearFrame, ClearTracks
from .coral import CoverageGap
from .detection import FrameDetector, RegionDetector, StaleFrame, iou
from .encoding import Crop
from .face_socket import SocketMatcher
from .face_views import Calibration, Reply, Revisions
from .faces import FACE_BATCH_MS, absolute_crop, improved_reply
from .settings_store import RevisionConflict
from .tracking import IdentityKey, Sighting, Update
from .video import Timestamp, Video
from .visit_tracks import TrackRecorder
from .visits import MAX_OBSERVATIONS, VisitStore

MAX_INTERVALS = 2  # Includes the one in flight.
MAX_SIGHTINGS = 8192
DRAIN_MS = 28_000


@dataclass(frozen=True)
class ClearObservation:
    track_id: UUID
    segment: int
    sighting: Sighting


@dataclass(frozen=True)
class StagedFace:
    """Only the owning Clear observation and scalar evidence. No paired timestamp."""

    observation: ClearObservation
    result: Reply
    crop: Crop | None
    revisions: Revisions


@dataclass(frozen=True)
class StagedInterval:
    """One immutable candidate. All times are exclusive-end supervisor intervals."""

    visit_id: UUID
    visit_revision: int
    run_id: UUID
    settings_revision: int
    mask_revision: str
    plane: Calibration
    trigger: Timestamp
    end_ms: int
    covered_from_ms: int
    covered_to_ms: int
    expires_ms: int
    members: frozenset[UUID]
    observations: tuple[ClearObservation, ...]
    faces: tuple[StagedFace, ...] = ()


def _guarded(store: VisitStore, plane: Calibration) -> bool:
    if (
        not store.pilot
        or store.pilot.run_id != store.run_id
        or not store.face_config
        or store.face_config is not store.path_config
    ):
        return False
    try:
        return store.face_config.camera.recognition.calibration(store.camera) == plane
    except ValueError:
        return False


def _conflict(update: Update) -> bool:
    return update.coverage == "gap" or any(
        a.reason in ("ambiguous", "capacity") for a in update.associations
    )


class _Interval(ClearTracks):
    """One continuous tracker across chunks. Keep only confirmed measurements."""

    def __init__(
        self,
        store: VisitStore,
        visit_id: UUID,
        capture,
        plane,
        trigger,
        backend,
        matcher: SocketMatcher | None,
        **options,
    ):
        super().__init__(capture, plane, trigger, store.path_config, backend, **options)
        self.store = store
        self.visit_id = visit_id
        self.run = store.run_id
        self.revision = store.revision
        self.mask = store.path_mask_revision
        self.start = self._cursor
        self.limit = trigger.observed_ms + store.policy.maximum_s * 1000 + DRAIN_MS
        self.members: dict[UUID, UUID] = {}
        self.latest: dict[UUID, Sighting] = {}
        self.rows: list[ClearObservation] = []
        self.matcher = matcher
        self.faces: dict[IdentityKey, StagedFace] = {}
        self.revisions: Revisions | None = None
        self.wake = asyncio.Event()
        self.failure = None
        self.empty_at = None
        self.left_clear = False

    @property
    def expires(self):
        return min(self.limit, self._activity_end + DRAIN_MS)

    def _invalid(self):
        if self.failure:
            return self.failure
        if ingest._now() >= self.expires:
            return "expired"
        if (
            self.store.run_id != self.run
            or self.store.revision != self.revision
            or self.store.camera != self._plane.camera
            or self.store.path_config is not self._camera
            or self.store.path_mask_revision != self.mask
            or self._camera.mask_revision != self.mask
        ):
            return "writer"
        if self.matcher and (
            self.store.pilot is not self.matcher.pilot
            or not _guarded(self.store, self._plane)
        ):
            return "writer"
        return super()._invalid()

    def discard(self):
        self.rows.clear()
        self.faces.clear()
        self.revisions = None
        self.members.clear()
        self.latest.clear()
        self.wake.set()

    def extend(self, update, recorded):
        self.members.update(recorded)
        # The writer saves heartbeats. Also check the actual last match
        # of each member, which may have moved since that heartbeat.
        enrolled = set(self.members.values())
        for a in update.associations:
            if a.reason == "match" and a.track.track_id in enrolled:
                self.latest[a.track.track_id] = a.track.last
        self.advance(update.source.observed_ms + 1)
        self.wake.set()

    def _masked(self, sighting: Sighting) -> bool:
        return any(m.contains(*sighting.foot, boundary=True) for m in self._masks)

    def _want_head(self, key: IdentityKey, sighting: Sighting) -> bool:
        previous = self.faces.get(key)
        return (
            self.matcher is not None
            and not self._masked(sighting)
            and (not previous or not previous.result.final)
        )

    def receive(self, frame: ClearFrame):
        update = frame.update
        if _conflict(update):
            raise _Invalid("conflict")
        if update.coverage == "quiet":
            return
        # Require actual scans on both sides. A track cut by the window
        # could belong to a neighbor, even if all its packets arrived.
        if update.coverage == "empty":
            self.empty_at = update.source.observed_ms
            self.left_clear |= self.empty_at < self._trigger.observed_ms
            return
        if not self.left_clear:
            raise _Invalid("boundary")
        self.empty_at = None
        owners = {}
        for association in update.associations:
            if association.reason != "match":
                continue
            track = association.track
            if self._masked(track.last):
                continue
            if len(self.rows) >= MAX_SIGHTINGS:
                raise _Invalid("capacity")
            row = ClearObservation(track.track_id, track.segment, track.last)
            self.rows.append(row)
            if association.identity_key:
                owners[association.identity_key] = row
        if self.matcher and frame.views:
            return self._recognize(frame, owners)

    async def _recognize(
        self, frame: ClearFrame, owners: dict[IdentityKey, ClearObservation]
    ):
        # Run inside the supervised picture exchange. Never queue crops or use
        # the Fluent recorder's current membership as authority for a Clear name.
        loop = asyncio.get_running_loop()
        deadline = loop.time() + FACE_BATCH_MS / 1000
        for view in frame.views:
            row = owners.get(view.key)
            if not row or not self._want_head(view.key, row.sighting):
                raise _Invalid("face_owner")
            stamp, head = view.source, view.head
            region, owner = self._plane.region(row.sighting.detection)
            x, y, u, v = region
            if (
                view.key != (row.track_id, row.segment)
                or row.sighting.detection.label != "person"
                or stamp != row.sighting.source
                or stamp != frame.scan.source
                or stamp != frame.update.source
                or stamp.stream != (self._plane.camera, "main")
                or view.region != region
                or (head.width, head.height, head.owner) != (u - x, v - y, owner)
            ):
                raise _Invalid("face_owner")
            self._current(stamp)
            try:
                data = await asyncio.wait_for(
                    self.matcher.match(self._plane.camera, (head,)),
                    deadline - loop.time(),
                )
                data.result.validate_for((head,))
            except asyncio.TimeoutError:
                raise _Invalid("face_timeout") from None
            except RevisionConflict:
                raise
            except (OSError, ValueError, EOFError):
                raise _Invalid("face_unavailable") from None
            self._current(stamp)
            if loop.time() >= deadline:
                raise _Invalid("face_timeout")
            if self.revisions and self.revisions != data.revisions:
                raise _Invalid("face_revision")
            self.revisions = data.revisions
            previous = self.faces.get(view.key)
            reply = improved_reply(previous.result if previous else None, data.result)
            if reply:
                self.faces[view.key] = StagedFace(
                    row, reply, absolute_crop(region, reply), data.revisions
                )

    def _original(self):
        """Read the first pass under its existing writer and settings fences."""
        with self.store._write() as cur:
            visit = cur.execute(
                """SELECT v.revision FROM camera_visits v
                   JOIN camera_visit_streams s USING(camera,run_id,epoch)
                   WHERE v.id=%s AND v.camera=%s AND v.run_id=%s AND v.epoch=%s
                     AND v.config_revision=%s
                     AND (v.end_reason IS NULL OR v.end_reason='quiet')""",
                (
                    self.visit_id,
                    self._plane.camera,
                    self.run,
                    self._trigger.epoch,
                    self.revision,
                ),
            ).fetchone()
            if not visit:
                raise _Invalid("writer")

            # A continuation or a late independent visit can have its own ID
            # without changing either reader epoch. Do not borrow its padding.
            def wall(ms):
                return self._trigger.observed_at + timedelta(
                    milliseconds=ms - self._trigger.observed_ms
                )

            neighbor = cur.execute(
                """SELECT 1 FROM camera_visits WHERE camera=%s AND run_id=%s
                   AND id<>%s AND started_at<%s AND last_at>=%s LIMIT 1""",
                (
                    self._plane.camera,
                    self.run,
                    self.visit_id,
                    wall(self._cursor + self._before),
                    wall(self.start - self._after),
                ),
            ).fetchone()
            if neighbor:
                raise _Invalid("neighbor")
            rows = cur.execute(
                """SELECT m.id, m.track_id, o.kind, o.label, o.box, o.epoch,
                          o.sequence, o.observed_at, (o.timing->>'observed_ms')::bigint AS ms
                   FROM camera_visit_members m JOIN camera_observations o ON o.member_id=m.id
                   WHERE m.visit_id=%s AND o.kind IN ('object','gap') LIMIT %s""",
                (self.visit_id, MAX_OBSERVATIONS + 1),
            ).fetchall()
        if len(rows) > MAX_OBSERVATIONS:
            raise _Invalid("capacity")
        return visit["revision"], rows

    def _check_subjects(self, original):
        # Compare extent and class in the common view only as a veto. Never
        # attach a Fluent path, ID or face to a Clear track or vice versa.
        times = [r.sighting.source.observed_ms for r in self.rows]
        first = self._trigger.observed_ms
        covered = {}
        anchored = False

        def require(member, at, label, box):
            start = bisect_left(times, at - self._skew)
            end = bisect_right(times, at + self._skew)
            candidates = {
                item.track_id
                for item in self.rows[start:end]
                if item.sighting.detection.label == label
                and iou(box, item.sighting.detection.box) >= 0.35
            }
            if not candidates:
                raise _Invalid("missing_subject")
            if len(candidates) != 1:
                raise _Invalid("conflict")
            candidate = candidates.pop()
            if covered.setdefault(member, candidate) != candidate:
                raise _Invalid("conflict")

        for row in original:
            at = row["ms"]
            if at is None or row["epoch"] != self._trigger.epoch:
                raise _Invalid("gap")
            if not self.start <= at < self._cursor:
                if row["id"] in self.members:
                    raise _Invalid("boundary")
                continue
            if row["kind"] == "gap":
                raise _Invalid("gap")
            if (
                not first <= at < self._activity_end
                or self.members.get(row["id"]) != row["track_id"]
            ):
                raise _Invalid("boundary")
            anchored |= (
                at == first
                and row["sequence"] == self._trigger.sequence
                and row["observed_at"] == self._trigger.observed_at
            )
            require(row["id"], at, row["label"], row["box"])
        if (
            not anchored
            or covered.keys() != self.members.keys()
            or self.latest.keys() != set(self.members.values())
        ):
            raise _Invalid("missing_subject")
        for member, track_id in self.members.items():
            last = self.latest[track_id]
            require(
                member,
                last.source.observed_ms,
                last.detection.label,
                last.detection.box,
            )
        if len(set(covered.values())) != len(covered):
            raise _Invalid("conflict")
        # An additional confirmed animal or other object is useful only if
        # observed during this activity. Padding alone does not establish it.
        within = {
            r.track_id
            for r, at in zip(self.rows, times)
            if first <= at < self._activity_end
        }
        within.update(covered.values())
        if any(r.track_id not in within for r in self.rows):
            raise _Invalid("boundary")

    def finish(self) -> StagedInterval:
        if (
            not self.complete
            or self.empty_at is None
            or self.empty_at < self._activity_end
        ):
            raise _Invalid("boundary")
        revision, original = self._original()
        self._check_subjects(original)
        if reason := self._invalid():
            raise _Invalid(reason)
        return StagedInterval(
            self.visit_id,
            revision,
            self.run,
            self.revision,
            self.mask,
            self._plane,
            self._trigger,
            self._activity_end,
            self.start,
            self._cursor,
            self.expires,
            frozenset(self.members),
            tuple(self.rows),
            tuple(self.faces.values()),
        )


class VisitReplay:
    """Feed committed Fluent updates in order. One async consumer drains the queue."""

    def __init__(
        self,
        recorder: TrackRecorder,
        capture: ingest.Supervisor,
        plane: Calibration,
        backend: FrameDetector | RegionDetector,
        *,
        pre_ms: int,
        tail_ms: int,
        skew_ms: int,
        detail: bool = False,
        recognize: bool = False,
    ):
        store = recorder.store
        if not store.path_config or store.camera != plane.camera:
            raise ValueError("expected the writer's resolved camera and common view")
        if type(recognize) is not bool or (recognize and not _guarded(store, plane)):
            raise ValueError("expected guarded recognition for the calibrated camera")
        self.recorder = recorder
        self.capture = capture
        self.plane = plane
        self.backend = backend
        self.options = {
            "pre_ms": pre_ms,
            "tail_ms": tail_ms,
            "skew_ms": skew_ms,
            "detail": detail,
            "matcher": SocketMatcher(store.pilot.directory, pilot=store.pilot)
            if recognize
            else None,
        }
        self._queue: deque[_Interval] = deque()
        self._open = self._busy = None
        self._clear: Timestamp | None = None
        self._previous_end = None
        self.counts = Counter()

    def _discard(self, job, reason):
        if job is self._open:
            self._open = None
            self._clear = None
        job.failure = job.failure or reason
        job.discard()
        if job is not self._busy:
            self._queue.remove(job)
            self.counts[job.failure] += 1

    def expire(self):
        for job in tuple(self._queue):
            if reason := job._invalid():
                self._discard(job, reason)

    def observe(self, video: Video, update: Update):
        """Call after TrackRecorder.observe, including gaps and empty scans."""
        self.expire()
        stamp = update.source
        if stamp != video.timestamp() or stamp.stream != (self.plane.camera, "sub"):
            raise StaleFrame
        visit = self.recorder.visit_for(stamp)
        at, job = stamp.observed_ms, self._open
        if _conflict(update) or (job and visit != job.visit_id):
            if job:
                self._discard(job, "neighbor" if visit != job.visit_id else "conflict")
            self._clear = None
            return
        if update.coverage == "empty" and not update.tracks:
            if job:
                # No live or lost track can span this cut. Also wait out
                # enough quiet for the next trigger's entire pre-roll.
                end = job._activity_end
                if at < end + job._after + job._before:
                    return
                job.advance(end, final=True)
                job.wake.set()
                self._previous_end = end
                self._open = None
            self._clear = stamp
            return
        if not any(a.reason == "match" for a in update.associations):
            return
        if not job:
            clear, self._clear = self._clear, None
            if not (
                clear
                and clear.session is stamp.session
                and clear.epoch == stamp.epoch
                and clear.observed_ms < at
                and visit
                and self.recorder.recorded
            ):
                self.counts["boundary"] += 1
                return
            if len(self._queue) >= MAX_INTERVALS:
                self.counts["full"] += 1
                return
            try:
                job = _Interval(
                    self.recorder.store,
                    visit,
                    self.capture,
                    self.plane,
                    video,
                    self.backend,
                    previous_end_ms=self._previous_end,
                    **self.options,
                )
            except ValueError:
                self.counts["unavailable"] += 1
                return
            self._open = job
            self._queue.append(job)
        # Extend the same cursor even when the consumer is already decoding.
        job.extend(update, self.recorder.recorded)
        if len(job.members) > MAX_OBSERVATIONS:
            self._discard(job, "capacity")

    async def _drain(self, job):
        while not job.complete:
            if reason := job._invalid():
                raise _Invalid(reason)
            job.wake.clear()
            chunk = await job.read(job.receive)
            if chunk:
                if chunk.gaps:
                    raise _Invalid(chunk.gaps[0].reason)
                continue
            try:
                await asyncio.wait_for(job.wake.wait(), 0.1)
            except asyncio.TimeoutError:
                pass

    async def process(self) -> StagedInterval | None:
        """Consume one interval exactly once. No partial result or DB writes."""
        if self._busy:
            raise RuntimeError("concurrent visit replay")
        self.expire()
        if not self._queue:
            return None
        job = self._busy = self._queue[0]
        try:
            await self._drain(job)
            result = job.finish()
            self.counts["complete"] += 1
            return result
        except RevisionConflict:
            self.counts["writer"] += 1
            return None
        except (_Invalid, CoverageGap, StaleFrame) as error:
            reason = str(error) if isinstance(error, _Invalid) else "unavailable"
            self.counts[job.failure or reason] += 1
            return None
        finally:
            if self._open is job:
                self._open = self._clear = None
            self._queue.popleft()
            self._busy = None
            job.discard()
            job._scanner.stop()
            job._tracker.stop()
