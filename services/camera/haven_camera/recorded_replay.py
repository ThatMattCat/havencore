"""One low-priority consumer of closed, visit-owned originals."""

import asyncio
import json
import os
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass, replace
from datetime import timedelta
from uuid import UUID

from psycopg.rows import dict_row

from . import recording_store
from .clear_detector import ClearDetector
from .clear_replay import _Invalid
from .detection import SCAN_MS, Scanner
from .face_socket import SocketMatcher
from .ingest import SampleClock
from .recorded_report import RecordedReport
from .settings_store import RevisionConflict
from .tracking import Tracker
from .video import Picture, preview_bytes
from .visit_replay import guarded_recognition
from .worker import _finish, backoff, worker

POLL = 0.2
MAX_FAILURES = 3


class _Yield(Exception):
    """Capture interrupted verification. No failure or partial result."""


class _Stale(Exception):
    """The visit or recording is no longer eligible."""


@dataclass(frozen=True)
class Job:
    id: UUID
    visit: UUID
    failures: int
    age_ms: int
    ready: bool


class _Pins(ExitStack):
    """Keep only verified open descriptors. Never reopen a path after unlocking."""

    def __init__(self, check):
        super().__init__()
        self.check = check
        self.fds = []

    def retain(self, file):
        fd = os.dup(file.fileno())
        self.callback(os.close, fd)
        self.fds.append(fd)


class _Tracks:
    """Keep the recording clock across segments, but never bridge a gap."""

    def __init__(self, replay, video, job):
        self.job = job
        self.report = RecordedReport(replay, video)
        self.replay = replay
        self.video = video
        self.clock = SampleClock(replay.profile.capture.detect_fps)
        self.samples = self.sequence = 0
        self.last = self.covered = None
        self.scanner = self.tracker = None

    def reset(self):
        if self.scanner:
            self.scanner.stop()
            self.tracker.stop()
            self.scanner = self.tracker = None

    def select(self, packet, end):
        at = packet.observed_ms
        if self.last is not None and at <= self.last:
            raise ValueError("ambiguous recording clock")
        self.last = at
        if self.covered is not None and at > self.covered:
            self.reset()
        self.covered = max(self.covered or at, end)
        return self.video.start_ms <= at < self.video.end_ms and self.clock.take(at)

    async def _check_face(self, stamp):
        if stamp.session is not self.video.id:
            raise _Stale
        await asyncio.to_thread(self.replay._current, self.job)
        self.replay._idle()

    async def scan(self, epoch, index, packet, rgb, child):
        replay = self.replay
        if self.scanner is None:
            self.scanner = Scanner(replay.profile, replay.backend, replay=True)
            self.tracker = Tracker(replay.camera, replay=True)
        wall = self.video.review_at + timedelta(
            milliseconds=packet.observed_ms - self.video.start_ms
        )
        picture = Picture(
            (replay.camera, "main"),
            epoch,
            self.sequence + index,
            packet.observed_ms,
            wall,
            wall,
            packet.uncertainty_ms,
            self.video.id,
            *replay.plane.sub,
            rgb,
            packet.duration_ms,
        )
        scan = await self.scanner.scan(
            picture,
            current=lambda _: not replay.events.stopping.is_set(),
            deadline=asyncio.get_running_loop().time() + SCAN_MS / 1000,
        )
        update = self.tracker.update(scan)
        replay.receive(update)
        await self.report.observe(child, scan, update, self._check_face)
        self.samples += 1


async def _exchange(child, offset=None, size=0, sequence=None):
    if offset is None:
        child.stdin.write(b"end\n")
    else:
        request = [offset.numerator, offset.denominator, bool(size), sequence]
        child.stdin.write(json.dumps(request).encode() + b"\n")
    await child.stdin.drain()
    data = await child.stdout.readexactly(size)
    if await child.stdout.readline() != b"ok\n":
        raise ValueError("incomplete recording")
    return data


class RecordedReplay:
    """Exactly one consumer under the pilot and catalog supervisor locks.

    No claim survives a process. An unfinished job is replayed from its first
    keyframe under the next writer of the same approved settings revision.
    """

    def __init__(self, files, writer, config, model, load):
        self.writer = writer
        self.files = files
        self.camera = config.camera.id
        self.revision = files._revision
        if (
            not files.pilot
            or files.pilot is not writer.pilot
            or files.visit_run != writer.run_id
            or writer.revision != self.revision
            or writer.path_config != config
            or not writer.history_only
            or writer.origin["delivery_authorized"]
            or not config.camera.recorded_replay
            or config.masks
            or files.recording_config(self.camera, self.revision) != config
        ):
            raise ValueError("expected a guarded recording replay")
        self.plane = config.camera.recognition.view(self.camera)
        self.matcher = None
        if config.camera.recognition.enabled:
            if not guarded_recognition(writer, self.plane):
                raise ValueError("expected a guarded matcher for this recording")
            self.matcher = SocketMatcher(writer.pilot.directory, pilot=writer.pilot)
        self.size = preview_bytes(self.plane.sub, *self.plane.main)
        # Motion gates live work only. Inspect every selected recorded sample.
        detector = config.camera.detector.model_copy(
            update={"preferred": "cpu", "motion": False, "activity": None}
        )
        self.profile = replace(
            config, camera=config.camera.model_copy(update={"detector": detector})
        )
        self.load = load
        self.backend = None
        self.counts = Counter()
        self._since = None
        # ONNX session construction can hold the GIL longer than the reader
        # watchdog even inside to_thread. Prepare before opening either reader.
        try:
            self.backend = ClearDetector(self.camera, model, calls=load.clear_calls)
        except Exception:  # noqa: BLE001 - keep recording until a healthy restart
            self.counts["unavailable"] += 1

    def _pending(self):
        return [
            Job(*row)
            for row in self.files.db.execute(
                """SELECT id, visit_id, failures,
                          greatest(0, extract(epoch FROM now()-queued_at)*1000)::bigint,
                          retry_at <= now()
                   FROM camera_recording_replays WHERE status='pending' ORDER BY queued_at,id"""
            )
        ]

    async def _poll(self, *, processing=False):
        jobs = await asyncio.to_thread(self._pending)
        now = asyncio.get_running_loop().time()
        self._next_poll = now + POLL
        counts = self.counts
        counts["pending"] = len(jobs)
        counts["peak_pending"] = max(len(jobs), counts["peak_pending"])
        counts["oldest_ms"] = jobs[0].age_ms if jobs else 0
        counts["peak_age_ms"] = max(counts["peak_age_ms"], counts["oldest_ms"])
        self.load.backlog_ms = max(self.load.backlog_ms, counts["oldest_ms"])
        if jobs and self._since is None:
            self._since = now
        if not jobs and self._since is not None and not processing:
            counts["drain_ms"] = round((now - self._since) * 1000)
            self._since = None
        return next((job for job in jobs if job.ready), None)

    def _guard(self):
        self.files.pilot.check(self.camera, self.revision, self.files.visit_run)

    def _current(self, job, *, lock=False):
        # A previous run may own the closed visit. Only the current run may
        # process it. Check the immutable recording and the *closed* revision.
        self._guard()
        row = self.files.db.execute(
            """SELECT e.expires_at FROM camera_recording_replays j
               JOIN camera_recordings r ON r.id=j.id AND r.visit_id=j.visit_id
               JOIN camera_evidence e ON e.id=r.id
               JOIN camera_visits v ON v.id=r.visit_id
               JOIN camera_visit_streams w ON w.camera=v.camera
               JOIN camera_settings_state s ON s.active=v.config_revision
               WHERE j.id=%s AND j.visit_id=%s AND j.status='pending' AND j.failures=%s
                 AND w.run_id=%s AND v.camera=%s AND v.config_revision=%s
                 AND v.state='closed' AND v.revision=j.visit_revision AND r.end_ms IS NOT NULL
                 AND e.camera=v.camera AND e.revision=v.config_revision AND e.owners=ARRAY[v.id]
                 AND e.mask_revision=%s AND e.state='ready' AND NOT e.blocked AND e.expires_at>%s
                 AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                     WHERE (d.scope='owner' AND d.id=v.id)
                        OR (d.scope='evidence' AND d.id=e.id))
                 AND NOT EXISTS (SELECT FROM camera_visit_members m
                     JOIN camera_evidence_erased d ON d.scope='owner' AND d.id IN (m.id,m.track_id)
                     WHERE m.visit_id=v.id)"""
            + (" FOR SHARE OF w,r,e FOR UPDATE OF v,j" if lock else ""),
            (
                job.id,
                job.visit,
                job.failures,
                self.files.visit_run,
                self.camera,
                self.revision,
                self.profile.mask_revision,
                self.files.clock(),
            ),
        ).fetchone()
        if not row:
            raise _Stale
        return row[0]

    def _complete(self, job, tracks, missing):
        report = tracks.report
        publish = report.prepare()
        self._idle()
        # No partial publication, even if a matcher hold or final job update
        # fails. Release the short gallery hold only after SQL commit.
        with ExitStack() as stack, self.files._active(self.revision):
            expires = self._current(job, lock=True)
            if publish:
                with self.files.db.cursor(row_factory=dict_row) as cur:
                    try:
                        report.write(cur)
                    except _Invalid as exc:
                        raise _Stale from exc
            self.files.db.execute(
                """UPDATE camera_recording_replays SET status=%s,samples=%s,missing_ms=%s
                   WHERE id=%s""",
                ("partial" if missing else "complete", tracks.samples, missing, job.id),
            )
            self._idle()
            if publish and report.decisions:
                revisions = next(iter(report.faces)).revisions
                stack.enter_context(self.matcher.hold(self.camera, revisions))
            self._idle()
            self._guard()
            if expires <= self.files.clock():
                raise _Stale
        return publish

    def _discard(self, job, stale):
        failures = job.failures + int(not stale)
        status = (
            "cancelled"
            if stale
            else ("failed" if failures >= MAX_FAILURES else "pending")
        )
        # A replaced worker cannot cancel its successor's pending attempt.
        with self.files._active(self.revision):
            self._guard()
            if not self.files.db.execute(
                """SELECT 1 FROM camera_visit_streams WHERE camera=%s
                   AND run_id=%s FOR SHARE""",
                (self.camera, self.files.visit_run),
            ).fetchone():
                raise RevisionConflict("inactive replay writer")
            self.files.db.execute(
                """UPDATE camera_recording_replays SET status=%s, failures=%s, retry_at=now()+%s
                   WHERE id=%s AND status='pending' AND failures=%s""",
                (
                    status,
                    failures,
                    timedelta(seconds=backoff(failures)),
                    job.id,
                    job.failures,
                ),
            )
            self._guard()
        return "retries" if status == "pending" else status

    def _idle(self):
        if self.events.busy or self.events.stopping.is_set():
            raise _Yield

    def _open(self, job, pins):
        self._current(job)
        self._idle()
        with recording_store.read(
            self.files, self.camera, job.visit, job.id, pins=pins
        ) as video:
            self._idle()
        return video, sum(g.end_ms - g.start_ms for g in video.gaps)

    async def _checkpoint(self, job):
        paused = False
        while not self.events.stopping.is_set():
            if asyncio.get_running_loop().time() >= self._next_poll:
                await self._poll(processing=True)
            await asyncio.to_thread(self._current, job)
            if not self.events.busy:
                return
            if not paused:
                self.counts["yields"] += 1
                paused = True
            await asyncio.sleep(POLL)
        raise _Yield

    async def _segment(self, job, segment, fd, tracks):
        if (segment.width, segment.height) != self.plane.main:
            raise ValueError("changed recording dimensions")
        # The decoder returns presentation order. Keep the original decode
        # ordinal as the picture's sequence even for reordered HEVC.
        ordered = await asyncio.to_thread(list, segment.presentation())
        await self._checkpoint(job)
        async with worker("haven_camera.recorded_decoder", pass_fds=(fd,)) as child:
            setup = [fd, segment.codec, self.plane.main, self.plane.sub]
            child.stdin.write(json.dumps(setup).encode() + b"\n")
            for index, packet, end in ordered:
                await self._checkpoint(job)
                take = tracks.select(packet, end)
                offset = (packet.pts - segment.packets[0].pts) * segment.time_base
                sequence = tracks.sequence + index if take and self.matcher else None
                rgb = await asyncio.wait_for(
                    _exchange(child, offset, self.size if take else 0, sequence), 5
                )
                if take:
                    if self.events.busy:
                        await self._checkpoint(job)
                    await tracks.scan(segment.epoch, index, packet, rgb, child)
                del rgb
            await self._checkpoint(job)
            await asyncio.wait_for(_exchange(child), 5)
        tracks.sequence += len(segment.packets)

    async def _replay(self, job):
        with _Pins(self._idle) as pins:
            # Never close a descriptor underneath the thread verifying it.
            (video, missing), cancelled = await _finish(
                asyncio.to_thread(self._open, job, pins)
            )
            if cancelled:
                raise cancelled
            tracks = _Tracks(self, video, job)
            for segment, fd in zip(video.segments, pins.fds, strict=True):
                try:
                    await self._segment(job, segment, fd, tracks)
                finally:
                    tracks.reset()
            await self._checkpoint(job)
            published = await asyncio.to_thread(self._complete, job, tracks, missing)
            self.counts["published" if published else "unchanged"] += 1
            return tracks.samples, missing

    def receive(self, update):
        """Count provisional measurements separately from committed results."""
        self.counts["matches"] += sum(a.reason == "match" for a in update.associations)

    async def _process(self, job):
        loop = asyncio.get_running_loop()
        start = loop.time()
        try:
            samples, missing = await self._replay(job)
        except (_Yield, RevisionConflict):
            self.counts["yields"] += 1
            await asyncio.sleep(POLL)
        except Exception as error:  # noqa: BLE001 - optional replay cannot stop capture
            if self.events.stopping.is_set():
                return
            outcome = await asyncio.to_thread(
                self._discard, job, isinstance(error, _Stale)
            )
            self.counts[outcome] += 1
        else:
            elapsed = loop.time() - start
            self.load.chunk(samples, elapsed, job.age_ms)
            self.load.finish.add(job.age_ms + elapsed * 1000)
            self.counts["partial" if missing else "complete"] += 1
            self.counts["missing_ms"] += missing

    async def run(self, events):
        self.events = events
        while not events.stopping.is_set():
            try:
                job = await self._poll()
                if job and not events.busy and self.backend and self.backend.healthy():
                    await self._process(job)
                    continue
            except Exception:  # noqa: BLE001 - leave pending work for recovery
                self.counts["unavailable"] += 1
            await asyncio.sleep(POLL)
