"""One camera's expiring supervisor snapshot. Never forward a raw worker record."""

from datetime import UTC, datetime, timedelta
from typing import Annotated, Literal

from pydantic import AwareDatetime, Field, ValidationError

from . import visit_models as wire

Count = Annotated[int, Field(strict=True, ge=0, le=2**53 - 1)]
Rejection = Literal[
    "not_detected",
    "ambiguous",
    "too_small",
    "partial",
    "pose",
    "lighting",
    "blur",
    "low_contrast",
    "low_quality",
    "below_review",
    "other",
]
Backend = Literal["cpu", "coral_usb", "sensor_only", "closed"]
Reason = Literal[
    "worker_lost",
    "worker_unavailable",
    "initialization_failed",
    "initialization_timeout",
    "model_error",
    "runtime_mismatch",
    "invalid_reply",
    "timeout",
    "cancelled",
    "cpu_unavailable",
    "cpu_selected",
    "closed",
    "no_video_configured",
]


class Stream(wire.Record):
    preferred: Literal["cpu", "coral_usb"] | None = None
    target_fps: Count | None = None
    lag_ms: Count | None = None
    samples: Count | None = None
    repeated: Count | None = None
    scans: Count | None = None
    mean_scan_ms: Count | None = None
    gaps: Count | None = None
    timeouts: Count | None = None
    rate_limited: Count | None = None
    pending: Count | None = None
    overwritten: Count | None = None


class Recognition(wire.Record):
    identified: Count | None = None
    unknown: Count | None = None
    no_face: Count | None = None
    no_frames: Count | None = None
    failed: Count | None = None
    rejections: dict[Rejection, Count] | None = None


class Sensors(wire.Record):
    inputs: list[dict] | None = Field(None, max_length=32)
    dropped: Count | None = None


class Audio(wire.Record):
    status: Literal["off", "starting", "running", "stopped", "ended", "unavailable"]
    flag: Literal["clear", "warming", "wind", "rain", "echo", "silence", "clipping"] | None = None
    dropped: Count | None = None


class Worker(wire.Record):
    status: Literal["running", "waiting", "stalled", "idle", "ended", "sensor_only"]
    started_at: AwareDatetime | None = None
    last_sample: AwareDatetime | None = None
    last_scan: AwareDatetime | None = None
    stream: Stream | None = None
    ha: Sensors | None = None
    audio: Audio | None = None
    recognition: Recognition | None = None


class Feed(wire.Record):
    schema_version: Literal[1]
    observed_at: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None
    status: Literal["ok", "degraded", "stopped"] | None = None
    backend: Backend | None = None
    reason: Reason | None = None
    storage: Literal["pending", "ok", "low_space", "damaged"] | None = None
    broker: Literal["connected", "offline", "unacknowledged"] | None = None
    paused: list[wire.Camera] = Field(default_factory=list, max_length=32)
    cameras: dict[wire.Camera, object] = Field(default_factory=dict, max_length=32)


class Report(wire.Record):
    schema_version: Literal[1] = 1
    camera: wire.Camera
    status: Literal[
        "stale",
        "missing",
        "paused",
        "stopped",
        "running",
        "waiting",
        "stalled",
        "idle",
        "ended",
        "sensor_only",
    ]
    observed_at: AwareDatetime | None = None
    expires_at: AwareDatetime | None = None
    started_at: AwareDatetime | None = None
    last_sample: AwareDatetime | None = None
    last_scan: AwareDatetime | None = None
    stream: Stream | None = None
    backend: Backend | None = None
    reason: Reason | None = None
    sensor_inputs: Count | None = None
    sensor_offline: Count | None = None
    sensor_dropped: Count | None = None
    audio: Audio | None = None
    recognition: Recognition | None = None
    storage: Literal["pending", "ok", "low_space", "damaged"] | None = None
    broker: Literal["connected", "offline", "unacknowledged"] | None = None


async def read(reader, camera):
    from . import camera_visits as visits

    reader.require(camera)
    feed = await visits._read(Feed, "/health")
    await reader.check()
    now = datetime.now(UTC)
    at, expires = feed.observed_at, feed.expires_at
    if not at or not expires or not feed.status:
        return Report(camera=camera, status="missing")
    if not at <= now < expires or expires - at > timedelta(seconds=5):
        return Report(camera=camera, status="stale")
    report = Report(camera=camera, status="missing", observed_at=at, expires_at=expires)
    if feed.status == "stopped":
        report.status = "stopped"
        return report
    if camera in feed.paused:
        report.status = "paused"
        return report
    # Parse only this camera and its authorized metric groups. A malformed
    # peer, revoked sound label or hidden face outcome cannot affect the result.
    raw = feed.cameras.get(camera)
    if not isinstance(raw, dict):
        return report
    row = raw.copy()
    if not reader.access.people:
        row.pop("recognition", None)
    if camera not in reader.access.sound_cameras:
        row.pop("audio", None)
    try:
        worker = Worker.model_validate(row)
    except ValidationError:
        return report
    if any(t and t > at for t in (worker.started_at, worker.last_sample, worker.last_scan)):
        return report
    if worker.status == "running":
        if not worker.last_sample:
            return report
        if at - worker.last_sample > timedelta(seconds=3):
            worker.status = "idle" if row.get("producer") == "legacy" else "stalled"
    report.status = worker.status
    report.started_at = worker.started_at
    report.audio = worker.audio
    if worker.ha:
        inputs = worker.ha.inputs
        if inputs is not None:
            report.sensor_inputs = len(inputs)
            report.sensor_offline = sum(item.get("status") != "available" for item in inputs)
        report.sensor_dropped = worker.ha.dropped
    if worker.status != "sensor_only":
        report.last_sample, report.last_scan = worker.last_sample, worker.last_scan
        report.stream, report.recognition = worker.stream, worker.recognition
        report.backend, report.reason = feed.backend, feed.reason
    if reader.dashboard:
        report.storage, report.broker = feed.storage, feed.broker
    return report
