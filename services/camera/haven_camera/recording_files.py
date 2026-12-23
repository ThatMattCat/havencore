"""Seal and verify one directory of original segments. No codec or database I/O."""

import json
import os
from contextlib import ExitStack
from dataclasses import dataclass
from datetime import datetime
from fractions import Fraction
from hashlib import sha256
from uuid import UUID, uuid4

from .media_volume import MissingMedia, StoragePressure, Volume, locked_volume
from .recording import (
    PacketTime,
    RecordingIndex,
    RecordingLimits,
    Segment,
    StagedRecording,
)

MAX_INDEX = 64 << 20


@dataclass(frozen=True)
class StoredRecording(RecordingIndex):
    """The catalog owns these files. review_at is the UTC anchor for start_ms."""

    id: UUID
    visit_id: UUID
    review_at: datetime


class Pins(ExitStack):
    """Keep only verified open descriptors. Never reopen a path after unlocking."""

    def __init__(self, check):
        super().__init__()
        self.check = check
        self.fds = []

    def retain(self, file):
        fd = os.dup(file.fileno())
        self.callback(os.close, fd)
        self.fds.append(fd)


def _digest(directory, name, size, *, sync=False, pins=None):
    digest = sha256()
    with directory.private_file(name, size) as (file, actual):
        if actual != size:
            raise MissingMedia
        if sync:
            os.fsync(file.fileno())
        while block := file.read(1 << 20):
            if pins is not None:
                pins.check()
            digest.update(block)
        if file.tell() != size:
            raise MissingMedia
        if pins is not None:
            file.seek(0)
            pins.retain(file)
    return digest.hexdigest()


def _coverage(video):
    cursor = video.start_ms
    covered, gaps = [], []
    for gap in video.gaps:
        if cursor < gap.start_ms:
            covered.append([cursor, gap.start_ms])
        gaps.append([gap.start_ms, gap.end_ms])
        cursor = gap.end_ms
    if cursor < video.end_ms:
        covered.append([cursor, video.end_ms])
    return {"covered": covered, "missing": gaps, "lead_in_ms": video.lead_in_ms}


def seal(
    video: StagedRecording,
    limits: RecordingLimits,
    key: UUID,
    visit: UUID,
    review_at: datetime,
):
    """Replace local ordinals with opaque IDs and sync the complete set before rename."""
    size = sum(s.size for s in video.segments)
    if (
        size > limits.file_bytes
        or len(video.segments) > limits.segments
        or sum(len(s.packets) for s in video.segments) > limits.packets
    ):
        raise StoragePressure("recording limit")
    index = {
        "version": 1,
        "id": key.hex,
        "visit": visit.hex,
        "review_at": review_at.isoformat(),
        "camera": video.camera,
        "start_ms": video.start_ms,
        "end_ms": video.end_ms,
        "dropped": video.dropped,
        **_coverage(video),
        "segments": [],
    }
    with locked_volume(video.directory) as directory:
        if len(os.listdir(directory.fd)) != len(video.segments):
            raise MissingMedia
        for ordinal, s in enumerate(video.segments):
            name = f"{ordinal}.mp4"
            if s.path != video.directory / name or not s.packets:
                raise MissingMedia
            digest = _digest(directory, name, s.size, sync=True)
            segment_id = uuid4().hex
            os.rename(
                name, segment_id, src_dir_fd=directory.fd, dst_dir_fd=directory.fd
            )
            index["segments"].append(
                {
                    "id": segment_id,
                    "size": s.size,
                    "digest": digest,
                    "epoch": s.epoch,
                    "codec": s.codec,
                    "width": s.width,
                    "height": s.height,
                    "time_base": [s.time_base.numerator, s.time_base.denominator],
                    "packets": [
                        [
                            p.pts,
                            p.dts,
                            p.duration_ticks,
                            p.observed_ms,
                            p.duration_ms,
                            p.uncertainty_ms,
                        ]
                        for p in s.packets
                    ],
                }
            )
        data = json.dumps(index, separators=(",", ":")).encode()
        size += len(data)
        if size > limits.file_bytes or len(data) > MAX_INDEX:
            raise StoragePressure("recording index limit")
        fd = os.open(
            "index", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=directory.fd
        )
        with os.fdopen(fd, "wb") as file:
            file.write(data)
            file.flush()
            os.fsync(fd)
        os.fsync(directory.fd)
    return size, sha256(data).digest()


def verify(
    volume: Volume, key: UUID, size: int, digest: bytes, *, pins=None
) -> StoredRecording:
    """Verify the catalog digest before interpreting the private index."""
    root = volume.root / (key.hex + ".event")
    try:
        with locked_volume(root, shared=True) as directory:
            with directory.private_file("index", min(size, MAX_INDEX)) as (
                file,
                length,
            ):
                data = file.read(length + 1)
            if len(data) != length or sha256(data).digest() != digest:
                raise MissingMedia
            if pins is not None:
                pins.check()
            index = json.loads(data)
            if index["version"] != 1 or index["id"] != key.hex:
                raise MissingMedia
            segments = []
            for item in index["segments"]:
                name = UUID(hex=item["id"]).hex
                length += item["size"]
                if (
                    length > size
                    or _digest(directory, name, item["size"], pins=pins)
                    != item["digest"]
                ):
                    raise MissingMedia
                segments.append(
                    Segment(
                        root / name,
                        item["size"],
                        item["epoch"],
                        item["codec"],
                        item["width"],
                        item["height"],
                        Fraction(*item["time_base"]),
                        tuple(PacketTime(*p) for p in item["packets"]),
                    )
                )
            if length != size or len(os.listdir(directory.fd)) != len(segments) + 1:
                raise MissingMedia
            return StoredRecording(
                root,
                index["camera"],
                index["start_ms"],
                index["end_ms"],
                tuple(segments),
                index["dropped"],
                key,
                UUID(hex=index["visit"]),
                datetime.fromisoformat(index["review_at"]),
            )
    except (FileNotFoundError, NotADirectoryError, PermissionError):
        raise MissingMedia from None
