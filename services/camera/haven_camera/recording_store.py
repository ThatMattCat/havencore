"""Visit-owned originals. Synchronous catalog and disk work belongs off the reader loop."""

import errno
import os
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from uuid import UUID, uuid4

from psycopg.types.json import Jsonb

from . import recording_files
from .evidence import EvidenceStore, Unavailable
from .media_volume import MissingMedia, StoragePressure, locked_volume
from .recording import Recording, RecordingLimits, StagedRecording
from .video import Timestamp

MAX_PENDING = 8


@dataclass
class Reservation:
    store: EvidenceStore = field(repr=False)
    id: UUID
    visit: UUID
    revision: int
    trigger: Timestamp = field(repr=False)
    start_ms: int
    limits: RecordingLimits
    directory: Path = field(repr=False)
    _job: Recording | None = field(default=None, init=False, repr=False)
    replay_skipped: bool = field(default=False, init=False)

    @property
    def camera(self):
        return self.trigger.stream[0]

    def _wall(self, ms):
        return self.trigger.observed_at + timedelta(
            milliseconds=ms - self.trigger.observed_ms
        )

    def _owner(self, *, publishing=False):
        """Under the settings lock. Serialize with writer replacement and grouping edits."""
        store = self.store
        policy = store.recording_config(self.camera, self.revision)
        if (
            not policy.camera.enabled
            or policy.masks
            or not policy.camera.media.save_clips
        ):
            raise Unavailable
        if store.production:
            if not policy.camera.local_recording or not store.pilot:
                raise Unavailable
            store.pilot.check(self.camera, self.revision, store.visit_run)
        elif policy.binding.adapter != "fixture":
            raise Unavailable
        if not store.db.execute(
            "SELECT 1 FROM camera_visit_streams WHERE camera=%s AND run_id=%s FOR SHARE",
            (self.camera, store.visit_run),
        ).fetchone():
            raise Unavailable
        row = store.db.execute(
            """SELECT v.revision, v.state FROM camera_visits v
               WHERE v.id=%s AND v.camera=%s AND v.run_id=%s AND v.config_revision=%s
                 AND EXISTS (SELECT FROM camera_visit_members m
                     JOIN camera_observations o ON o.member_id=m.id
                     WHERE m.visit_id=v.id AND o.source='tracker' AND o.kind='object'
                       AND o.timing=%s)
                 AND NOT EXISTS (SELECT FROM camera_visit_moves
                     WHERE from_id=v.id OR to_id=v.id)
                 AND NOT EXISTS (SELECT FROM camera_visit_members m
                     JOIN camera_evidence_erased d ON d.scope='owner'
                         AND d.id IN (v.id,m.id,m.track_id)
                     WHERE m.visit_id=v.id)""",
            (
                self.visit,
                self.camera,
                store.visit_run,
                self.revision,
                Jsonb(self.trigger.timing()),
            ),
        ).fetchone()
        if not row or (store.production and publishing and row[1] != "closed"):
            raise Unavailable
        return policy, row[0]

    def _reserve(self, volume, *, flexible):
        store = self.store
        with store._active(self.revision):
            policy = store.recording_config(self.camera, self.revision)
            start = self._wall(self.start_ms)
            deadline = start + timedelta(seconds=policy.camera.media.clip.seconds)
            pre_roll = self.trigger.observed_ms - self.start_ms
            if (
                not 0 <= pre_roll <= policy.capture.pre_roll_s * 1000
                or deadline <= store.clock()
                or store.db.execute(
                    "SELECT 1 FROM camera_recordings WHERE visit_id=%s", (self.visit,)
                ).fetchone()
            ):
                raise Unavailable
            budget = store._budget(
                self.camera,
                [("clip", self.limits.file_bytes)],
                flexible=flexible,
            )
            self.limits = self.limits.model_copy(update={"file_bytes": budget})
            store._space(volume, [budget], segments=self.limits.segments)
            # Do not hold the visit writer's row lock across a disk check.
            _, visit_revision = self._owner()
            store.db.execute(
                """INSERT INTO camera_evidence
                   (id,camera,kind,revision,mask_revision,epoch,start_at,end_at,
                    owners,size_bytes,digest,expires_at,state)
                   VALUES (%s,%s,'clip',%s,%s,%s,%s,%s,%s,%s,%s,%s,'writing')""",
                (
                    self.id,
                    self.camera,
                    self.revision,
                    policy.mask_revision,
                    self.trigger.epoch,
                    start,
                    start,
                    [self.visit],
                    self.limits.file_bytes,
                    bytes(32),
                    deadline,
                ),
            )
            store.db.execute(
                """INSERT INTO camera_recordings
                   (id,visit_id,visit_revision,review_at,start_ms,max_segments)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (
                    self.id,
                    self.visit,
                    visit_revision,
                    start,
                    self.start_ms,
                    self.limits.segments,
                ),
            )

    def record(self, capture, *, prefix=None) -> Recording:
        """Only this step runs on the reader loop. Require the confirming Fluent session."""
        sub = capture.buffers.get(self.trigger.stream)
        if (
            self._job
            or not sub
            or sub.stream.masks
            or self.trigger.session is not sub.session
            or self.trigger.epoch != sub.epoch
        ):
            raise Unavailable
        self._job = capture.record(
            self.camera, self.directory, self.start_ms, self.limits, prefix=prefix
        )
        return self._job

    def publish(self, video: StagedRecording) -> UUID:
        if (
            not self._job
            or not self._job.task.done()
            or self._job.task.result() is not video
            or video.directory.parent != self.directory
            or video.camera != self.camera
            or video.start_ms != self.start_ms
            or video.end_ms <= self.trigger.observed_ms
        ):
            raise Unavailable
        # Hash and sync off the catalog locks. No stored path comes from a client.
        size, digest = recording_files.seal(
            video, self.limits, self.id, self.visit, self._wall(self.start_ms)
        )
        store = self.store
        with locked_volume(store._root) as volume:
            os.rename(video.directory, volume.root / (self.id.hex + ".event"))
            self.directory.rmdir()
            os.fsync(volume.fd)
            store._space(volume, [], finishing=self.id)
            with store._active(self.revision):
                policy, revision = self._owner(publishing=True)
                start = self._wall(video.start_ms - video.lead_in_ms)
                expires = start + timedelta(seconds=policy.camera.media.clip.seconds)
                now = store.clock()
                if (
                    expires <= now
                    or not store.db.execute(
                        """UPDATE camera_evidence SET size_bytes=%s,digest=%s,start_at=%s,
                           end_at=%s,expires_at=least(expires_at,%s),state='ready'
                       WHERE id=%s AND state='writing' AND NOT blocked AND expires_at>%s
                         AND NOT EXISTS (SELECT FROM camera_evidence_erased
                             WHERE scope='evidence' AND id=%s)
                       RETURNING id""",
                        (
                            size,
                            digest,
                            start,
                            self._wall(video.end_ms),
                            expires,
                            self.id,
                            now,
                            self.id,
                        ),
                    ).fetchone()
                ):
                    raise Unavailable
                if (
                    store.db.execute(
                        """UPDATE camera_recordings SET end_ms=%s
                       WHERE id=%s AND visit_id=%s AND start_ms=%s AND end_ms IS NULL""",
                        (video.end_ms, self.id, self.visit, self.start_ms),
                    ).rowcount
                    != 1
                ):
                    raise Unavailable
                if policy.camera.recorded_replay:
                    # Admission is serialized by the publication lock. Never wait
                    # for capacity or let a full queue displace a playable clip.
                    (status,) = store.db.execute(
                        """INSERT INTO camera_recording_replays
                           (id,visit_id,visit_revision,status)
                           SELECT %s,%s,%s,CASE WHEN count(*) < %s
                               THEN 'pending' ELSE 'skipped' END
                           FROM camera_recording_replays WHERE status='pending'
                           RETURNING status""",
                        (self.id, self.visit, revision, MAX_PENDING),
                    ).fetchone()
                    self.replay_skipped = status == "skipped"
                if store.production:
                    store.pilot.check(self.camera, self.revision, store.visit_run)
        return self.id


@contextmanager
def reserve(
    store: EvidenceStore,
    visit: UUID,
    trigger: Timestamp,
    start_ms: int,
    limits: RecordingLimits | None = None,
):
    """Own an attempt until publication or cancellation. A crash releases the directory lock."""
    if trigger.stream[1] != "sub" or store.visit_run is None:
        raise Unavailable
    key = uuid4()
    directory = store._root / (key.hex + ".pending")
    slot = Reservation(
        store,
        key,
        visit,
        store._revision,
        trigger,
        start_ms,
        limits or RecordingLimits(),
        directory,
    )
    reserved = False
    with ExitStack() as lease:
        try:
            with locked_volume(store._root) as volume:
                slot._reserve(volume, flexible=limits is None)
                reserved = True
                directory.mkdir(mode=0o700)
                lease.enter_context(locked_volume(directory))
            yield slot
        except OSError as exc:
            if exc.errno in (errno.ENOSPC, errno.EDQUOT):
                raise StoragePressure("recording volume full") from None
            raise
        finally:
            # A lost commit reply can leave a ready revision. Never unlink
            # without establishing that this attempt is still unpublished.
            if reserved:
                with locked_volume(store._root) as volume:
                    lease.close()
                    store._discard_writes(volume, [key])


@contextmanager
def read(store: EvidenceStore, camera: str, visit: UUID, key: UUID, *, pins=None):
    """Private verified segments for a bounded local reader. Paths expire with this scope."""

    def current():
        with store._active():
            row = store.db.execute(
                """SELECT e.size_bytes,e.digest,r.start_ms,r.end_ms,r.review_at FROM camera_recordings r
                   JOIN camera_evidence e USING(id) JOIN camera_visits v ON v.id=r.visit_id
                   WHERE r.id=%s AND v.id=%s AND v.camera=%s AND e.camera=v.camera
                     AND e.revision=v.config_revision AND e.owners=ARRAY[v.id]
                     AND e.state='ready' AND NOT e.blocked AND e.expires_at>%s
                     AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                         WHERE (d.scope='owner' AND d.id=v.id)
                            OR (d.scope='evidence' AND d.id=e.id))""",
                (key, visit, camera, store.clock()),
            ).fetchone()
            if not row:
                raise Unavailable
            return row

    with locked_volume(store._root, shared=True) as volume:
        size, digest, start, end, anchor = current()
        try:
            video = recording_files.verify(volume, key, size, digest, pins=pins)
        except (OSError, MissingMedia):
            raise Unavailable from None
        if (
            video.camera,
            video.visit_id,
            video.start_ms,
            video.end_ms,
            video.review_at,
        ) != (camera, visit, start, end, anchor):
            raise Unavailable
        current()
        yield video
