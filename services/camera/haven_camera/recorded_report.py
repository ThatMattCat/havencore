"""Private, attempt-local measurements from one sealed Clear recording."""

import asyncio
from collections import defaultdict
from datetime import timedelta
from hashlib import sha256

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .clear_replay import _Invalid
from .clear_tracks import ClearFrame, ClearView, select_heads
from .face_views import Head, head_bytes
from .recovery import request_regions
from .visit_publication import ClearReport
from .visit_replay import (
    MAX_SIGHTINGS,
    ClearObservation,
    check_subjects,
    conflicted,
    original_rows,
    recognize,
)

SKEW_MS = 200  # Same coverage veto as the guarded ring replay.


async def _views(child, source, plane, selected):
    boxes = tuple(region for _, (region, _) in selected)
    await request_regions(child, source.sequence, boxes, *plane.main)
    views = []
    for key, (region, owner) in selected:
        size = head_bytes(region, *plane.main)
        x, y, u, v = region
        head = Head(u - x, v - y, owner, await child.stdout.readexactly(size))
        views.append(ClearView(source, key, region, head))
    return tuple(views)


class RecordedReport:
    """No references to preview pixels or face crops survive a sample."""

    def __init__(self, replay, video):
        self.replay = replay
        self.video = video
        self.mask_revision = replay.profile.mask_revision
        self.report = ClearReport(replay.writer, replay.plane, timed=True)
        capture = replay.profile.capture
        # The recording coordinator extends the tail at *every* confirmed
        # match, including matches after the last stored Fluent heartbeat.
        self.first = video.start_ms + capture.pre_roll_s * 1000
        self.last = video.end_ms - max(1, capture.post_roll_s * 1000)
        self.observations = []
        self.decisions = {}
        self.eligible = set()
        self.reason = None

    @property
    def faces(self):
        return self.decisions.values()

    async def observe(self, child, scan, update, check):
        matched = [a for a in update.associations if a.reason == "match"]
        if conflicted(update):
            self.reason = "conflict"
        if len(self.observations) + len(matched) > MAX_SIGHTINGS:
            self.reason = "capacity"
        owners = {}
        if not self.reason:
            self.report.measure(update, matched)
            for a in matched:
                track = a.track
                key = track.track_id
                row = ClearObservation(key, track.segment, track.last)
                self.observations.append(row)
                if (
                    self.first - SKEW_MS
                    <= update.source.observed_ms
                    <= self.last + SKEW_MS
                ):
                    self.eligible.add((key, track.segment))
                # Only a sample safe enough for the measured path may own a face.
                if (
                    a.identity_key
                    and (key, update.source.sequence) in self.report.starts
                ):
                    owners[a.identity_key] = row
        replay = self.replay
        if not replay.matcher:
            return

        def want(key, _sighting):
            previous = self.decisions.get(key)
            return (
                key in owners
                and key in self.eligible
                and (not previous or not previous.result.final)
            )

        selected = select_heads(update, replay.plane, want, replay.counts)
        views = await asyncio.wait_for(
            _views(child, update.source, replay.plane, selected), 5
        )
        if views:
            await recognize(
                ClearFrame(scan, update, views),
                owners,
                replay.plane,
                replay.matcher,
                self.decisions,
                check,
            )

    def _original(self, cur):
        video = self.video
        visit = cur.execute(
            "SELECT * FROM camera_visits WHERE id=%s", (video.visit_id,)
        ).fetchone()
        if not visit or visit["end_reason"] not in ("quiet", "limit"):
            raise _Invalid("boundary")
        end = video.review_at + timedelta(milliseconds=video.end_ms - video.start_ms)
        if cur.execute(
            """SELECT 1 FROM camera_visit_moves WHERE from_id=%s OR to_id=%s
               UNION ALL SELECT 1 FROM camera_visits
               WHERE camera=%s AND run_id=%s AND id<>%s AND started_at<%s AND last_at>=%s
               LIMIT 1""",
            (
                visit["id"],
                visit["id"],
                video.camera,
                visit["run_id"],
                visit["id"],
                end,
                video.review_at,
            ),
        ).fetchone():
            raise _Invalid("neighbor")
        # Existing coverage markers are separate members. Leave them current.
        rows = [r for r in original_rows(cur, video.visit_id) if r["kind"] == "object"]
        if (
            not rows
            or not any(
                r["ms"] == self.first
                and r["observed_at"]
                == video.review_at + timedelta(milliseconds=self.first - video.start_ms)
                for r in rows
            )
            or any(
                r["epoch"] != visit["epoch"]
                or r["ms"] is None
                or not self.first <= r["ms"] <= self.last
                or (r["anchor"] and r["mask_revision"] != self.mask_revision)
                for r in rows
            )
        ):
            raise _Invalid("boundary")
        return visit, rows

    def prepare(self):
        """Do the expensive comparison and grouping before taking any writer lock."""
        if self.reason or not self.observations:
            return False
        try:
            with self.replay.files.db.cursor(row_factory=dict_row) as cur:
                _, original = self._original(cur)
            self.members = {r["id"] for r in original}
            # Do not count an unrelated track seen only in the pre-roll or tail.
            active = {key for key, segment in self.eligible}
            self.observations = [
                row for row in self.observations if row.track_id in active
            ]
            self.report.paths = {
                key: path for key, path in self.report.paths.items() if key in active
            }
            self.report.measured = {
                key: times
                for key, times in self.report.measured.items()
                if key in active
            }
            covered = check_subjects(
                self.observations, original, SKEW_MS, self.first, self.last + 1
            )
            if not self.report.prepare(self, original, covered, SKEW_MS):
                return False
        except _Invalid as error:
            self.reason = str(error)
            return False

        self.series = defaultdict(list)
        self.labels = {}
        for row in self.observations:
            key = row.track_id
            stamp, box = row.sighting.source, row.sighting.detection
            start = self.report.starts.get((key, stamp.sequence))
            if start is None:
                continue
            self.labels[key] = box.label
            self.series[key].append(
                [
                    stamp.observed_ms - self.video.start_ms,
                    stamp.sequence,
                    row.segment,
                    start,
                    box.box,
                    box.score,
                    self.report.types.get((key, row.segment)),
                ]
            )
        return True

    def write(self, cur):
        """The caller locks the closed revision, recording, job and writer together."""
        visit, original = self._original(cur)
        if original != self.report.original:
            raise _Invalid("edited")
        profiles = [
            sha256(f.result.person_id.bytes).digest()
            for f in self.faces
            if f.result.person_id
        ]
        if (
            profiles
            and cur.execute(
                "SELECT 1 FROM camera_erased_profiles WHERE fingerprint=ANY(%s::bytea[])",
                (profiles,),
            ).fetchone()
        ):
            raise _Invalid("erased")
        self.report.write(cur, visit, self)
        cur.executemany(
            """INSERT INTO camera_recording_boxes
               (member_id,recording_id,revision,label,samples) VALUES (%s,%s,%s,%s,%s)""",
            [
                (
                    self.report.paths[key].member,
                    self.video.id,
                    visit["revision"],
                    self.labels[key],
                    Jsonb(samples),
                )
                for key, samples in self.series.items()
            ],
        )
