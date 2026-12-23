"""Single-camera Clear staging with explicit history-only publication."""

import asyncio
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from uuid import UUID
from weakref import WeakKeyDictionary

from . import ingest
from .clear_recovery import ClearRecovery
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
from .visit_publication import ClearReport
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


@dataclass(frozen=True, eq=False)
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


def guarded_recognition(store: VisitStore, plane: Calibration) -> bool:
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


def conflicted(update: Update) -> bool:
    return update.coverage == "gap" or any(
        a.reason in ("ambiguous", "capacity") for a in update.associations
    )


async def recognize(
    frame: ClearFrame,
    owners: dict[IdentityKey, ClearObservation],
    plane,
    matcher,
    faces,
    check,
):
    # Run inside the supervised picture exchange. Never queue crops or use
    # the Fluent recorder's current membership as authority for a Clear name.
    loop = asyncio.get_running_loop()
    deadline = loop.time() + FACE_BATCH_MS / 1000
    for view in frame.views:
        row = owners.get(view.key)
        if not row or (view.key in faces and faces[view.key].result.final):
            raise _Invalid("face_owner")
        stamp, head = view.source, view.head
        region, owner = plane.region(row.sighting.detection)
        x, y, u, v = region
        if (
            view.key != (row.track_id, row.segment)
            or row.sighting.detection.label != "person"
            or stamp != row.sighting.source
            or stamp != frame.scan.source
            or stamp != frame.update.source
            or stamp.stream != (plane.camera, "main")
            or view.region != region
            or (head.width, head.height, head.owner) != (u - x, v - y, owner)
        ):
            raise _Invalid("face_owner")
        await check(stamp)
        try:
            data = await asyncio.wait_for(
                matcher.match(plane.camera, (head,)),
                deadline - loop.time(),
            )
            data.result.validate_for((head,))
        except asyncio.TimeoutError:
            raise _Invalid("face_timeout") from None
        except RevisionConflict:
            raise
        except (OSError, ValueError, EOFError):
            raise _Invalid("face_unavailable") from None
        await check(stamp)
        if loop.time() >= deadline:
            raise _Invalid("face_timeout")
        if faces and next(iter(faces.values())).revisions != data.revisions:
            raise _Invalid("face_revision")
        previous = faces.get(view.key)
        reply = improved_reply(previous.result if previous else None, data.result)
        if reply:
            faces[view.key] = StagedFace(
                row, reply, absolute_crop(region, reply), data.revisions
            )


def original_rows(cur, visit_id):
    rows = cur.execute(
        """SELECT m.id, m.track_id, m.state, o.id AS observation, o.kind, o.label,
                  o.source, o.box, o.epoch, o.sequence, o.observed_at, o.animal_type,
                  (o.timing->>'observed_ms')::bigint AS ms,
                  o.spatial<>'[]' AS spatial, f.id AS decision,
                  p.anchor_id AS anchor, p.points, p.mask_revision
           FROM camera_current_members m JOIN camera_observations o ON o.member_id=m.id
           LEFT JOIN camera_visit_faces f ON f.observation_id=o.id
           LEFT JOIN camera_member_paths p ON p.member_id=m.id AND p.anchor_id=o.id
           WHERE m.visit_id=%s AND o.kind IN ('object','gap') ORDER BY o.id LIMIT %s""",
        (visit_id, MAX_OBSERVATIONS + 1),
    ).fetchall()
    if len(rows) > MAX_OBSERVATIONS:
        raise _Invalid("capacity")
    return rows


def check_subjects(rows, original, skew, first, end_ms, extras=()):
    """Require unique coverage. Never use the comparison to transfer an identity."""
    times = [r.sighting.source.observed_ms for r in rows]
    covered = {}

    def require(member, at, label, box):
        start = bisect_left(times, at - skew)
        end = bisect_right(times, at + skew)
        candidates = {
            item.track_id
            for item in rows[start:end]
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
        require(row["id"], row["ms"], row["label"], row["box"])
    for extra in extras:
        require(*extra)
    if len(set(covered.values())) != len(covered):
        raise _Invalid("conflict")
    # An additional confirmed animal or other object is useful only if
    # observed during this activity. Padding alone does not establish it.
    within = {r.track_id for r, at in zip(rows, times) if first <= at < end_ms}
    within.update(covered.values())
    if any(r.track_id not in within for r in rows):
        raise _Invalid("boundary")

    return covered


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
        self.pilot = store.pilot
        self.report = ClearReport(store, plane)
        self.start = self._cursor
        self.limit = trigger.observed_ms + store.policy.maximum_s * 1000 + DRAIN_MS
        self.members: dict[UUID, UUID] = {}
        self.latest: dict[UUID, Sighting] = {}
        self.rows: list[ClearObservation] = []
        self.matcher = matcher
        self.faces: dict[IdentityKey, StagedFace] = {}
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
            or self.store.pilot is not self.pilot
        ):
            return "writer"
        if self.pilot:
            try:
                self.pilot.check(self._plane.camera, self.revision, self.run)
            except (RevisionConflict, OSError):
                return "writer"
        if self.matcher and (
            self.store.pilot is not self.matcher.pilot
            or not guarded_recognition(self.store, self._plane)
        ):
            return "writer"
        return super()._invalid()

    def discard(self, *, keep_report=False):
        if not keep_report:
            self.report = None
        self.rows.clear()
        self.faces.clear()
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
        if conflicted(update):
            raise _Invalid("conflict")
        matched = [
            a
            for a in update.associations
            if a.reason == "match" and not self._masked(a.track.last)
        ]
        self.report.measure(update, matched)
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
        for association in matched:
            track = association.track
            if len(self.rows) >= MAX_SIGHTINGS:
                raise _Invalid("capacity")
            row = ClearObservation(track.track_id, track.segment, track.last)
            self.rows.append(row)
            if association.identity_key:
                owners[association.identity_key] = row
        if self.matcher and frame.views:
            return recognize(
                frame, owners, self._plane, self.matcher, self.faces, self._check_face
            )

    async def _check_face(self, stamp):
        self._current(stamp)

    def _authority(self, cur, members, faces, *, lock=False):
        """Also usable while waiting for the last Fluent update or publication."""
        visit = cur.execute(
            """SELECT v.* FROM camera_settings_state s, camera_visits v
               JOIN camera_visit_streams w USING(camera,run_id,epoch)
               WHERE v.id=%s AND v.camera=%s AND v.run_id=%s AND v.epoch=%s
                 AND v.config_revision=%s AND s.active=v.config_revision
                 AND s.media_inventory=%s AND (v.end_reason IS NULL OR v.end_reason='quiet')"""
            + (" FOR UPDATE OF v" if lock else ""),
            (
                self.visit_id,
                self._plane.camera,
                self.run,
                self._trigger.epoch,
                self.revision,
                self.store.media_revision,
            ),
        ).fetchone()
        if not visit:
            raise _Invalid("writer")
        profiles = [
            sha256(f.result.person_id.bytes).digest()
            for f in faces
            if f.result.person_id
        ]
        if cur.execute(
            """SELECT 1 FROM camera_erased_profiles WHERE fingerprint=ANY(%s::bytea[])
               UNION ALL SELECT 1 FROM camera_current_members m
               JOIN camera_evidence_erased d ON d.scope='owner'
                 AND d.id IN (m.id,m.visit_id,m.track_id)
               WHERE m.id=ANY(%s::uuid[]) LIMIT 1""",
            (profiles, list(members)),
        ).fetchone():
            raise _Invalid("erased")
        if cur.execute(
            """SELECT 1 FROM camera_visit_moves WHERE from_id=%s OR to_id=%s
               UNION ALL SELECT 1 WHERE (
                   SELECT count(*) FROM camera_current_members
                   WHERE visit_id=%s AND id=ANY(%s::uuid[]))<>%s LIMIT 1""",
            (self.visit_id, self.visit_id, self.visit_id, list(members), len(members)),
        ).fetchone():
            raise _Invalid("edited")
        return visit

    def _original(self, cur, members, faces):
        """Re-read the complete interval under the same locks at staging and commit."""
        visit = self._authority(cur, members, faces, lock=True)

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
        rows = original_rows(cur, self.visit_id)
        original = []
        for row in rows:
            at = row["ms"]
            if at is None:
                raise _Invalid("gap")
            if self.start <= at < self._cursor:
                if row["kind"] == "gap" or row["epoch"] != self._trigger.epoch:
                    raise _Invalid("gap")
                if row["id"] not in members:
                    raise _Invalid("boundary")
                if row["anchor"] and row["mask_revision"] != self.mask:
                    raise _Invalid("mask")
                original.append(row)
            elif row["id"] in members:
                raise _Invalid("boundary")
        return visit, original

    def _check_subjects(self, original):
        # Compare extent and class in the common view only as a veto. Never
        # attach a Fluent path, ID or face to a Clear track or vice versa.
        first = self._trigger.observed_ms
        anchored = False
        extras = []
        for row in original:
            at = row["ms"]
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
        if (
            not anchored
            or {row["id"] for row in original} != self.members.keys()
            or self.latest.keys() != set(self.members.values())
        ):
            raise _Invalid("missing_subject")
        for member, track_id in self.members.items():
            last = self.latest[track_id]
            extras.append(
                (
                    member,
                    last.source.observed_ms,
                    last.detection.label,
                    last.detection.box,
                )
            )
        return check_subjects(
            self.rows, original, self._skew, first, self._activity_end, extras
        )

    def finish(self) -> StagedInterval:
        if (
            not self.complete
            or self.empty_at is None
            or self.empty_at < self._activity_end
        ):
            raise _Invalid("boundary")
        with self.store._write() as cur:
            visit, original = self._original(cur, self.members, self.faces.values())
        covered = self._check_subjects(original)
        if reason := self._invalid():
            raise _Invalid(reason)
        staged = StagedInterval(
            self.visit_id,
            visit["revision"],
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
        if not self.report.prepare(staged, original, covered, self._skew):
            self.report = None
        if reason := self._invalid():
            raise _Invalid(reason)
        return staged

    def publish(self, staged, expected):
        # Acquire the short, non-waiting gallery hold only after the SQL work.
        # ExitStack releases it after the writer commits or rolls back.
        report = self.report
        with ExitStack() as stack, self.store._write() as cur:
            visit, original = self._original(cur, staged.members, staged.faces)
            if not report or not self.complete or original != report.original:
                raise _Invalid("original")
            if visit["revision"] != expected:
                raise _Invalid("stale")
            report.write(cur, visit, staged)
            if staged.faces:
                try:
                    stack.enter_context(
                        self.matcher.hold(self._plane.camera, staged.faces[0].revisions)
                    )
                except OSError:
                    raise _Invalid("face_revision") from None
            if reason := self._invalid():
                raise _Invalid(reason)
        return visit["revision"]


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
        if type(recognize) is not bool or (
            recognize and not guarded_recognition(store, plane)
        ):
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
        # Only the exact result of this queue's complete decode can authorize
        # a write. Dropping the result also drops its private measurements.
        self._ready: WeakKeyDictionary[StagedInterval, _Interval] = WeakKeyDictionary()
        self._queue: deque[_Interval] = deque()
        self._open = self._busy = None
        self._clear: Timestamp | None = None
        self._previous_end = None
        self._stopped = False
        self._pending = asyncio.Event()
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

    def publish(
        self, staged: StagedInterval, *, expected_revision: int | None = None
    ) -> int | None:
        """Commit once. Retry a disjoint change only against a freshly read revision."""
        job = self._ready.get(staged)
        expected = (
            staged.visit_revision if expected_revision is None else expected_revision
        )
        if not job:
            return None
        if (
            job._invalid()
            or job.store.mode == "shadow"
            or (job.store.origin and job.store.origin["delivery_authorized"])
        ):
            self._release(staged)
            return None
        if type(expected) is not int or expected < staged.visit_revision:
            return None
        try:
            revision = job.publish(staged, expected)
        except RevisionConflict:
            self._release(staged)
            return None
        except _Invalid as error:
            if str(error) not in ("stale", "capacity"):
                self._release(staged)
            return None
        self._release(staged)
        return revision

    def _release(self, staged):
        if job := self._ready.pop(staged, None):
            job.failure = "released"
            job.discard()

    def stop(self):
        """Withdraw even caller-held write permissions and wake an idle decoder."""
        self._stopped = True
        self._pending.set()
        self._clear = None
        for staged in list(self._ready):
            self._release(staged)
        for job in tuple(self._queue):
            self._discard(job, "stopped")

    @staticmethod
    def _revoked(job, members, faces):
        try:
            with job.store.db.cursor() as cur:
                job._authority(cur, members, faces)
        except _Invalid as error:
            return str(error)
        return None

    def expire(self, *, check_catalog=True):
        """Recheck idle work after maintenance, even without another frame."""

        def invalid(job, members, faces):
            if reason := job._invalid():
                return reason
            if check_catalog:
                return self._revoked(job, members, faces)
            return None

        for staged, job in list(self._ready.items()):
            if invalid(job, staged.members, staged.faces):
                self._release(staged)
        for job in tuple(self._queue):
            if reason := invalid(job, job.members, job.faces.values()):
                self._discard(job, reason)

    def interrupt(self, reason="gap"):
        """No pending interval may bridge an uncommitted Fluent update."""
        if self._open:
            self._discard(self._open, reason)
        self._clear = None

    def observe(self, video: Video, update: Update):
        """Call after TrackRecorder.observe, including gaps and empty scans."""
        if self._stopped:
            return
        self.expire(check_catalog=False)
        stamp = update.source
        if stamp != video.timestamp() or stamp.stream != (self.plane.camera, "sub"):
            raise StaleFrame
        visit = self.recorder.visit_for(stamp)
        at, job = stamp.observed_ms, self._open
        if conflicted(update) or (job and visit != job.visit_id):
            self.interrupt("neighbor" if job and visit != job.visit_id else "conflict")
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
            self._pending.set()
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

    _check_on_start = True

    async def _finish(self, job):
        return job.finish()

    async def process(self) -> StagedInterval | None:
        """Consume one interval exactly once. No partial result or DB writes."""
        if self._busy:
            raise RuntimeError("concurrent visit replay")
        self.expire(check_catalog=self._check_on_start)
        if not self._queue:
            return None
        job = self._busy = self._queue[0]
        try:
            await self._drain(job)
            result = await self._finish(job)
            if job.report:
                # The caller may keep results for inspection. Bound how many
                # still hold publication state independently of the decode queue.
                if len(self._ready) >= MAX_INTERVALS:
                    self._release(next(iter(self._ready)))
                self._ready[result] = job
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
            job.discard(keep_report=job in self._ready.values())
            job._scanner.stop()
            job._tracker.stop()
            job._motion = None


class PilotReplay(VisitReplay):
    """One consumer. Only catalog operations share the Fluent writer lock."""

    _check_on_start = False  # Tick and post-maintenance checks hold the writer lock.

    def __init__(self, recorder, capture, backend, cycle, *, load=None):
        store = recorder.store
        camera = store.path_config.camera
        if (
            not store.clear_replay
            or not store.pilot
            or store.origin["delivery_authorized"]
            or store.media_config
            or store.audio_config
        ):
            raise ValueError("expected a guarded history-only writer")
        super().__init__(
            recorder,
            capture,
            camera.recognition.view(store.camera),
            backend,
            pre_ms=300,
            tail_ms=300,
            skew_ms=200,
            recognize=camera.recognition.enabled,
        )
        self.cycle = cycle
        self.load = load

    async def check_pending(self):
        """Called under cycle. Decoding can still progress during a catalog read."""
        self.expire(check_catalog=False)
        for job in tuple(self._queue):
            reason = await asyncio.to_thread(
                self._revoked, job, tuple(job.members), tuple(job.faces.values())
            )
            if reason and job in self._queue:
                self._discard(job, reason)

    async def _drain(self, job):
        adapter = ClearRecovery(self.capture, load=self.load)
        job._capture = adapter
        try:
            reason = await adapter.run(job, job.wake, job.receive)
        except (ValueError, RuntimeError, OSError, EOFError) as error:
            # Malformed recovery replies and detector failures lose only detail.
            raise _Invalid("unavailable") from error
        if reason:
            raise _Invalid(reason)

    async def _finish(self, job):
        async with self.cycle:
            if reason := job._invalid():
                raise _Invalid(reason)
            return await asyncio.to_thread(job.finish)

    async def run(self):
        while not self._stopped:
            if not self._queue:
                self._pending.clear()
                await self._pending.wait()
                continue
            staged = await self.process()
            if staged is not None:
                async with self.cycle:
                    revision = await asyncio.to_thread(self.publish, staged)
                    self.counts["published" if revision else "unchanged"] += 1
                    if self.load:
                        self.load.finish.add(max(0, ingest._now() - staged.end_ms))
                    self._release(staged)
                del staged
