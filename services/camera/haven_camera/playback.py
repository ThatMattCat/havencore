"""Current, visit-owned recording reads. Never persist a playback derivative."""

import json
import os
import subprocess
import sys
from dataclasses import dataclass
from fractions import Fraction
from threading import BoundedSemaphore

from psycopg.rows import dict_row

from . import recording_files, visit_media
from .media_volume import MissingMedia, locked_volume

# Bound on-demand work independently of ingest and deferred analysis.
_ENCODER = BoundedSemaphore(1)
_INDEX = BoundedSemaphore(1)


class Busy(Exception):
    pass


@dataclass(frozen=True, slots=True)
class Frame:
    file: int
    sequence: int
    pts: Fraction
    ms: int
    end: int


def _parts(video):
    """Keep the review clock across files. Each MP4 starts at zero."""
    base = 0
    parts = []
    for file, segment in enumerate(video.segments):
        ordered = list(segment.presentation())
        first = segment.packets[0].pts
        for i, (index, packet, end) in enumerate(ordered):
            # Roundoff can put the end of a picture just inside the next one.
            if i + 1 < len(ordered):
                end = min(end, ordered[i + 1][1].observed_ms)
            elif file + 1 < len(video.segments):
                end = min(end, video.segments[file + 1].packets[0].observed_ms)
            start = max(video.start_ms, packet.observed_ms)
            end = min(video.end_ms, end)
            if start >= end:
                continue
            ms = start - video.start_ms
            if parts and ms < parts[-1][-1].end:
                raise MissingMedia
            if (
                not parts
                or parts[-1][-1].file != file
                or parts[-1][-1].end != ms
                or ms - parts[-1][0].ms >= 5000
                or len(parts[-1]) >= 300
            ):
                parts.append([])
            parts[-1].append(
                Frame(
                    file,
                    base + index,
                    (packet.pts - first) * segment.time_base,
                    ms,
                    end - video.start_ms,
                )
            )
        base += len(segment.packets)
    return parts


def _encode(video, pins, frames):
    file = frames[0].file
    segment = video.segments[file]
    fd = pins.fds[file]
    pictures = [
        [f.pts.numerator, f.pts.denominator, f.ms - frames[0].ms, f.end - f.ms]
        for f in frames
    ]
    payload = [fd, segment.codec, segment.width, segment.height, pictures]
    try:
        result = subprocess.run(
            [sys.executable, "-m", "haven_camera.playback_encoder"],
            input=json.dumps(payload).encode(),
            pass_fds=(fd,),
            env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            check=True,
            timeout=10,
        )
    except subprocess.TimeoutExpired:
        raise Busy from None
    except subprocess.CalledProcessError:
        raise MissingMedia from None
    return result.stdout


def _strokes(feed, video, row, revision, parts):
    # Same visible paths as VisitFeed.paths, restricted to the publication
    # from this original. A later review can advance the current revision.
    rows = feed.db.execute(
        """SELECT m.id,p.anchor_id,(o.timing->>'observed_ms')::bigint,b.label,b.samples
           FROM camera_recording_boxes b JOIN camera_member_paths p USING(member_id)
           JOIN camera_current_members m ON m.id=b.member_id
           JOIN camera_observations o ON o.id=p.anchor_id AND o.member_id=m.id
           JOIN camera_recording_replays j ON j.id=b.recording_id AND j.visit_id=m.visit_id
           WHERE b.recording_id=%s AND m.visit_id=%s AND p.mask_revision=%s
             AND b.revision=j.visit_revision+1 AND b.revision<=%s
             AND o.camera=%s AND o.kind='object' AND o.source='clear' AND o.label=b.label
             AND NOT EXISTS (SELECT FROM camera_evidence_erased d
                 WHERE d.scope='owner' AND d.id IN (m.id,m.visit_id,m.track_id))
           ORDER BY m.id""",
        (video.id, video.visit_id, row["mask_revision"], revision, video.camera),
    )
    indexed = {frame.sequence: frame for part in parts for frame in part}
    strokes = []
    for member, anchor, origin, label, samples in rows:
        last = stroke = None
        for ms, sequence, segment, start, box, score, detail in samples:
            frame = indexed.get(sequence)
            if not frame or frame.ms != ms or (last and last.ms >= ms):
                raise MissingMedia
            if (
                not stroke
                or start
                or last.file != frame.file
                or segment != stroke["segment"]
            ):
                stroke = {
                    "member_id": member,
                    "anchor_id": anchor,
                    "anchor_ms": origin - video.start_ms,
                    "label": label,
                    "segment": segment,
                    "samples": [],
                }
                strokes.append(stroke)
            stroke["samples"].append(
                {
                    "ms": ms,
                    "end_ms": frame.end,
                    "box": box,
                    "score": score,
                    "detail": detail,
                }
            )
            last = frame
    return strokes


def read(feed, root, camera, visit, revision, key, *, part=None, annotations=False):
    if root is None:
        raise MissingMedia

    def current():
        with feed.db.cursor(row_factory=dict_row) as cur:
            row = visit_media.recording(cur, camera, visit, revision, feed.clock())
        if not row or row["recording_id"] != key:
            raise MissingMedia
        return row

    slot = _INDEX if part is None else _ENCODER
    if not slot.acquire(blocking=False):
        raise Busy
    try:
        row = current()
        with recording_files.Pins(lambda: None) as pins:
            with locked_volume(root / row["media_volume"].hex, shared=True) as volume:
                video = recording_files.verify(
                    volume, key, row["size_bytes"], row["digest"], pins=pins
                )
            # No lock on capture, cleanup or correction during transcoding.
            if (
                video.visit_id != visit
                or video.camera != camera
                or video.review_at != row["review_at"]
                or video.start_ms != row["start_ms"]
                or video.end_ms - video.start_ms != row["duration_ms"]
                or current() != row
            ):
                raise MissingMedia
            parts = _parts(video)
            if part is not None:
                if not 0 <= part < len(parts):
                    raise MissingMedia
                result = _encode(video, pins, parts[part])
            else:
                result = dict(
                    schema_version=1,
                    camera=camera,
                    visit_id=visit,
                    revision=revision,
                    **visit_media.reference(row),
                    parts=[[p[0].ms, p[-1].end] for p in parts],
                    gaps=[
                        [g.start_ms - video.start_ms, g.end_ms - video.start_ms]
                        for g in video.gaps
                    ],
                )
                if annotations:
                    result["strokes"] = _strokes(feed, video, row, revision, parts)
            if current() != row:
                raise MissingMedia
            return result
    finally:
        slot.release()
