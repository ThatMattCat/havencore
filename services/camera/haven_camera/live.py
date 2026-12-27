"""Always-on camera worker.

Each camera's own person, vehicle and animal sensors, read from Home
Assistant, open and close events. Clear is kept in RAM and saved around each
event, then analysed afterwards by ``live_post``. Fluent only supplies the
live picture, from its key frames. Its detector is loaded as the trigger
only while Home Assistant has been unreachable for CAMERA_HA_FALLBACK_S, or
for a camera with no such sensors. Events are plain directories:

    /media/events/<id>/event.json   trigger report, then the Clear analysis
    /media/events/<id>/thumb.jpg    Fluent picture at the trigger
    /media/events/<id>/thumbs/*.jpg small pictures for lists (see ``thumbs``)
    /media/events/<id>/clear/*.mp4  original Clear packets
    /media/events/<id>/play.mp4     browser-friendly copy of Clear

An event whose analysis finds nothing moving keeps only event.json and
its pictures (state "empty") unless CAMERA_KEEP_EMPTY=1.

The cameras are listed in /media/cameras.json, written through the API.
They share the login saved by ``scripts/cam``.

With CAMERA_ARCHIVE set, finished events move to that network share (see
``archive``). Recording and new analysis always use the local disk.
"""

import asyncio
import io
import json
import os
import re
import shutil
import sys
import tempfile
import time
import traceback
import urllib.error
import urllib.request
import uuid
from collections import Counter, deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import quote

from PIL import Image, ImageDraw

from . import __version__, context, corrections, pictures, species, thumbs, verdict, watch, zones
from . import index as listing
from . import jobs as bulk
from . import sound as hearing
from .archive import FINAL, Archive, Unavailable, detached, tree
from .cpu import CpuDetector
from .detection import SCAN_MS, Scanner, StaleFrame
from .ingest import Supervisor, probe
from .recording import RecordingLimits
from .sensors import KINDS, Feed, slug, websocket_url
from .settings import FRAME_MAX_AGE_MS, Inventory, Settings, resolve
from .settings_io import load
from .tracking import Tracker
from .trash import LOCAL, SHARE, Busy, Refused, Trash
from .video import bind_stream

CONFIG = Path(os.environ.get("CAMERA_CONFIG", "/config"))
LOGIN = Path(os.environ.get("CAMERA_LOGIN", "/run/camera-login"))
MODEL = Path(os.environ.get("CAMERA_MODEL", "/models/ssd_mobilenet_v1_12.onnx"))
MEDIA = Path(os.environ.get("CAMERA_MEDIA", "/media"))
PORT = int(os.environ.get("CAMERA_PORT", "6020"))
MAX_GB = float(os.environ.get("CAMERA_MAX_GB", "50"))
# Container path of the network share for finished events. Empty turns it off.
ARCHIVE = os.environ.get("CAMERA_ARCHIVE", "").strip()
ARCHIVE_MAX_GB = float(os.environ.get("CAMERA_ARCHIVE_MAX_GB", "1800"))
ARCHIVE_EVERY_S = 15
# A deleted event is kept this long in "Recently deleted" and can be brought
# back. 0 removes it at once, as before.
try:
    TRASH_HOURS = max(0.0, float(os.environ.get("CAMERA_TRASH_HOURS", "24") or 24))
except ValueError:
    TRASH_HOURS = 24.0
TRASH_EVERY_S = 60
# Nothing is removed for good in the first minutes after a start: the
# machine's clock may not be set yet.
TRASH_SETTLE_S = 300
QUIET_MS = int(os.environ.get("CAMERA_QUIET_MS", "15000"))
MAX_EVENT_MS = int(os.environ.get("CAMERA_MAX_EVENT_MS", "300000"))
# Home Assistant supplies the camera sensors. The token is only used to read.
HA_URL = websocket_url(os.environ.get("HAOS_URL", ""))
HA_TOKEN = os.environ.get("HAOS_TOKEN", "")
# The Fluent detector takes over as the trigger after this long without it.
HA_FALLBACK_S = int(os.environ.get("CAMERA_HA_FALLBACK_S", "300"))
SYNC_EVERY_S = 900
# "Is this a concern": a verdict per finished event, from rules and then the
# chat model. Off stores no verdict. Nothing here notifies anyone.
VERDICT = os.environ.get("CAMERA_VERDICT", "1").strip().lower() in ("1", "true", "yes")
VERDICT_URL = os.environ.get("CAMERA_VERDICT_URL", "http://vllm:8000/v1").strip()
VERDICT_TIMEOUT_S = float(os.environ.get("CAMERA_VERDICT_TIMEOUT_S", "30"))
# Empty asks the server which model it serves.
VERDICT_MODEL = os.environ.get("CAMERA_VERDICT_MODEL", "").strip()
# A notable or concern verdict gets a second look with two pictures cut from
# the stored video. 0 keeps verdicts to the text facts.
VERDICT_PICTURES = os.environ.get("CAMERA_VERDICT_PICTURES", "1").strip().lower() in ("1", "true", "yes")
VERDICT_PICTURE_TIMEOUT_S = float(os.environ.get("CAMERA_VERDICT_PICTURE_TIMEOUT_S", "45"))
# The chat model also serves the household. One question at a time, with a
# breath after each, and a job stops after this many unanswered in a row.
VERDICT_PAUSE_S = 0.5
# Animal subjects of one event put to the model for their species.
SPECIES_MAX = 3
VERDICT_GIVE_UP = 3
# A breath after each event of a "make the small pictures" job, so capture,
# the API and the share come first.
THUMBS_PAUSE_S = 0.05
# A Fluent stream read for its key frames is quiet for seconds at a time.
PICTURE_STALL_MS = 15000
EVENTS = MEDIA / "events"
STAGING = MEDIA / "staging"
CAMERAS = MEDIA / "cameras.json"
FACE_URL = os.environ.get("FACE_URL", "")
EVENT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}$")
LIMITS = RecordingLimits(
    queue_bytes=256 << 20, file_bytes=2**32, packets=262144, segments=256
)
COLORS = {"person": "#ff4d4d", "vehicle": "#4da6ff", "animal": "#5fd35f"}


def log(*parts):
    print(datetime.now().strftime("%H:%M:%S"), *parts, flush=True)


def millis():
    return time.monotonic_ns() // 1_000_000


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)


def endpoints(directory: Path, address: str):
    """Write one camera's two Reolink RTSP addresses to RAM, with the saved login."""
    _, user, password = json.loads(LOGIN.read_text())
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}"
    for role in ("sub", "main"):
        path = directory / role
        path.write_text(f"rtsp://{auth}@{address}:554/Preview_01_{role}")
        path.chmod(0o600)


def inputs(directory: Path, endpoints: Path, camera: str):
    """One camera's capture settings and its Fluent and Clear streams.

    The settings files describe one camera. Every camera uses them under
    its own id.
    """
    settings = load(Settings, directory / "settings.yaml")
    inventory = load(Inventory, directory / "inventory.yaml")
    if len(settings.cameras) != 1 or len(inventory.sources) != 1:
        raise ValueError("expected one camera")
    settings = settings.model_copy(
        update={"cameras": [settings.cameras[0].model_copy(update={"id": camera})]}
    )
    inventory = inventory.model_copy(
        update={"sources": [inventory.sources[0].model_copy(update={"camera": camera})]}
    )
    (config,) = resolve(settings, inventory).values()
    camera = config.camera
    if (
        not camera.enabled
        or camera.source.adapter != "rtsp"
        or camera.detector.preferred != "cpu"
        or not camera.detector.activity
        or not config.capture.pre_roll_s
    ):
        raise ValueError("expected CPU activity detection on a recorded RTSP camera")
    streams = [
        bind_stream(
            config.binding,
            role,
            reverse=camera.reverse_streams,
            capture=config.capture,
            paths={},
            endpoints=endpoints,
            masks=config.masks,
        )
        for role in ("sub", "main")
    ]
    return config, streams


def streams_for(camera: str, address: str):
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        endpoints(Path(tmp), address)
        return inputs(CONFIG, Path(tmp), camera)


async def reachable(camera: str, address: str) -> bool:
    """Do both of this camera's streams open with the saved login?"""
    try:
        _, streams = streams_for(camera, address)
        for stream in streams:
            await probe(stream)
        return True
    except Exception:  # noqa: BLE001 - messages can hold the address
        return False


def read_cameras() -> list[dict]:
    """The configured cameras. The first start lists the one saved by scripts/cam."""
    try:
        rows = json.loads(CAMERAS.read_text())["cameras"]
        return [r for r in rows if EVENT_ID.match(f"00000000-000000-{r['id']}") and r["address"]]
    except FileNotFoundError:
        pass
    try:
        camera = load(Settings, CONFIG / "settings.yaml").cameras[0].id
        address = json.loads(LOGIN.read_text())[0]
    except Exception:  # noqa: BLE001
        return []
    return [{"id": camera, "name": camera, "address": address, "sensors": {}, "extra": []}]


async def analyze(frame, current, scanner, tracker, counts, start, lag_ms):
    """Scan one Fluent frame within its deadline and update the tracker."""
    remaining = FRAME_MAX_AGE_MS - lag_ms
    deadline = asyncio.get_running_loop().time() + min(SCAN_MS, remaining) / 1000
    try:
        scan = await scanner.scan(frame, current=current, deadline=deadline)
    except (StaleFrame, asyncio.TimeoutError, RuntimeError, ValueError) as error:
        if isinstance(error, asyncio.TimeoutError):
            counts["timeouts"] += 1
        update = tracker.gap(frame.timestamp())
    else:
        update = tracker.update(scan)
        if scanner.activity and scan.reason == "followup":
            counts["followup"] += 1
        if scan.repeated:
            counts["repeated"] += 1
        if scan.calls:
            counts["scans"] += 1
            counts["tiles"] += scan.calls
            counts["scan_ms"] += millis() - start
    counts[update.coverage] += 1
    if scanner.activity:
        counts.update(scanner.activity.counts)
        scanner.activity.counts.clear()
        for association in update.associations:
            counts[association.detection.label + "_" + association.reason] += 1
        if any(
            a.detection.label == "person" and a.reason == "match"
            for a in update.associations
        ):
            counts["person_frames"] += 1
            counts["person_latency_ms"] += millis() - frame.sample.header.arrival_ms
    return update


def moving(track) -> bool:
    """Has this track's foot point moved, as opposed to a parked car?"""
    if track is None or len(track.trail) < 2:
        return False
    xs = [s.foot[0] for s in track.trail]
    ys = [s.foot[1] for s in track.trail]
    return max(xs) - min(xs) > 0.02 or max(ys) - min(ys) > 0.04


def clear_start(source, camera, wanted_ms, floor_ms):
    """Where a clip may begin so that it shares no Clear with the one before.

    A recording begins at the key frame before its start. If that frame is
    older than the previous clip's end, begin at the first key frame after
    it instead. None means that key frame has not arrived yet.
    """
    buffer = source.buffers.get((camera, "main")) if source else None
    ring = buffer.ring if buffer else None
    if floor_ms is None or ring is None:
        return wanted_ms
    keys = [p.observed_ms for p in ring._packets.values() if p.sample.header.keyframe]
    before = [k for k in keys if k <= wanted_ms]
    if before and before[-1] >= floor_ms:
        return wanted_ms
    return next((k for k in keys if k >= floor_ms), None)


class Event:
    def __init__(self, cam, trigger_ms, when, source):
        self.cam = cam
        self.camera = cam.id
        self.source = source
        self.t0 = trigger_ms - cam.pre_ms
        self.wanted_ms = self.t0
        self.trigger_ms = trigger_ms
        self.last_active = trigger_ms
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        self.started_at = when
        self.id = f"{when.astimezone().strftime('%Y%m%d-%H%M%S')}-{self.camera}"
        self.dir = EVENTS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self.sensors = []  # every on and off of this camera's sensors, in ms
        self.held = {}
        self.labels = Counter()
        self.rec = None
        self.rec_attempts = 0
        self.rec_error = None
        self.saved = 0
        self.fluent_size = None
        self.thumbs = None  # the small pictures made from the first one
        latest = cam.latest
        if latest and time.time() - latest[4] < 20:
            width, height, rgb = latest[:3]
            self.fluent_size = [width, height]
            try:
                first = Image.frombytes("RGB", (width, height), rgb)
                first.save(self.dir / "thumb.jpg", quality=85)
                # Small enough for a list while the event is still open. The
                # analysis replaces them with a view of what moved.
                self.thumbs = thumbs.at_start(self.dir, first)
            except Exception:  # noqa: BLE001
                pass
        self.record()
        self.save("recording")

    def record(self):
        if self.rec is not None or self.rec_attempts >= 50:
            return
        cam = self.cam
        # The previous clip's exact end is known once it is sealed.
        if cam.finishing and millis() - self.trigger_ms < 10000:
            return
        start = clear_start(cam.clear, self.camera, self.wanted_ms, cam.clear_end)
        if start is None:
            return
        if start != self.t0:
            for sample in self.samples:
                sample["t"] += self.t0 - start
            self.t0 = start
        self.rec_attempts += 1
        try:
            STAGING.mkdir(parents=True, exist_ok=True)
            self.rec = cam.clear.record(self.camera, STAGING, self.t0, LIMITS)
            self.rec_error = None
        except Exception as error:  # noqa: BLE001 - busy with the previous clip
            self.rec_error = f"{type(error).__name__}: {error}"

    def sense(self, on, now):
        """Note which of the camera's sensors are on. Any of them keeps the event open."""
        current = {entity for _, entity in on}
        for kind, entity in on:
            if entity not in self.held and len(self.sensors) < 1000:
                row = self.held[entity] = {"kind": kind, "entity": entity, "on": now, "off": None}
                self.sensors.append(row)
                if kind in KINDS:
                    self.labels[kind] += 1
        for entity in [e for e in self.held if e not in current]:
            self.held.pop(entity)["off"] = now
        if on:
            self.last_active = now

    def observe(self, update, active):
        """Fluent detections, while the Fluent detector is the trigger."""
        stamp = update.source
        boxes = []
        for a in update.associations:
            if a.reason not in ("match", "start", "weak") or a.track is None:
                continue
            d = a.detection
            boxes.append(
                {
                    "track": str(a.track.track_id)[:8],
                    "label": d.label,
                    "type": d.animal_type or d.vehicle_type,
                    "score": round(d.score, 3),
                    "box": [round(v, 4) for v in d.box],
                    "confirmed": a.reason == "match",
                }
            )
            if a.reason == "match":
                self.labels[d.label] += 1
        if boxes:
            self.samples.append({"t": stamp.observed_ms - self.t0, "boxes": boxes})
        if active:
            self.last_active = max(self.last_active, stamp.observed_ms)

    def summary(self, stage, **extra):
        return {
            "id": self.id,
            "camera": self.camera,
            "version": __version__,
            "started_at": self.started_at.isoformat(),
            "state": stage,
            "pre_roll_ms": self.trigger_ms - self.t0,
            "duration_ms": max(0, self.last_active - self.t0),
            "labels": dict(self.labels),
            "trigger": {
                "source": self.source,
                "sensors": [
                    {
                        "kind": row["kind"],
                        "entity": row["entity"],
                        "on": row["on"] - self.t0,
                        "off": None if row["off"] is None else row["off"] - self.t0,
                    }
                    for row in self.sensors
                ],
            },
            "fluent": {"size": self.fluent_size, "samples": self.samples},
            **({"thumbs": self.thumbs} if self.thumbs else {}),
            **extra,
        }

    def save(self, stage, **extra):
        self.saved = millis()
        write_json(self.dir / "event.json", self.summary(stage, **extra))

    async def finish(self, end_ms, reason):
        """Seal the Clear clip, publish the trigger report and queue analysis."""
        cam = self.cam
        for row in self.held.values():
            row["off"] = end_ms
        extra = {"closed": reason, "duration_ms": max(0, end_ms - self.t0)}
        video = None
        if self.rec is None:
            extra["recording_error"] = self.rec_error or "not started"
        else:
            try:
                video = await self.rec.finish(end_ms)
            except Exception as error:  # noqa: BLE001
                extra["recording_error"] = f"{type(error).__name__}: {error}"
        if video is not None and video.segments:
            await asyncio.to_thread(shutil.move, video.directory, self.dir / "clear")
            segments = []
            for i, seg in enumerate(video.segments):
                rows = list(seg.presentation())
                cam.clear_end = max(cam.clear_end or 0, rows[-1][2])
                segments.append(
                    {
                        "file": f"clear/{i}.mp4",
                        "start": rows[0][1].observed_ms - self.t0,
                        "end": rows[-1][2] - self.t0,
                        "frames": len(rows),
                        "bytes": seg.size,
                        "codec": seg.codec,
                        "size": [seg.width, seg.height],
                    }
                )
            wall = lambda ms: (  # noqa: E731
                self.started_at + timedelta(milliseconds=ms - (self.trigger_ms - self.t0))
            ).isoformat()
            extra["clear"] = {
                "from": wall(min(s["start"] for s in segments)),
                "to": wall(max(s["end"] for s in segments)),
                "segments": segments,
                "dropped": video.dropped,
                "gaps": [
                    {"start": g.start_ms - self.t0, "end": g.end_ms - self.t0}
                    for g in video.gaps
                    # The camera's frame spacing is uneven. Tens of ms is not lost video.
                    if g.end_ms - g.start_ms >= 250
                ],
            }
            self.save("recorded", **extra)
            await cam.state.jobs.put(self.id)
        else:
            if video is not None:
                shutil.rmtree(video.directory, ignore_errors=True)
                extra.setdefault("recording_error", "empty recording")
            self.save("fluent_only", **extra)
        log("event closed", self.id, reason, extra.get("recording_error", "saved"))
        await asyncio.to_thread(prune, cam.state.trash)


def face_enrol(jpeg: bytes, box, person: str | None):
    """Send one saved head region to the face service. Returns (status, reply)."""
    fields = {"box": json.dumps(box), "check_only": "false" if person else "true"}
    if person:
        fields["person_id"] = person
    boundary = uuid.uuid4().hex
    body = b""
    for name, value in fields.items():
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        ).encode()
    body += (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="f.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        FACE_URL + "/api/track-faces/enrol",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as reply:
            return reply.status, json.load(reply)
    except urllib.error.HTTPError as error:
        try:
            detail = json.load(error).get("detail")
        except ValueError:
            detail = None
        return error.code, {"detail": detail if isinstance(detail, str) else "Face service refused the picture"}
    except (OSError, ValueError):
        return 503, {"detail": "Face service unavailable"}


def prune(trash=None):
    """Delete the oldest events once the media folder passes its budget.

    Deleted events that are still kept count too, and go first.
    """
    rows = []
    for path in EVENTS.iterdir() if EVENTS.exists() else ():
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        rows.append((path.name, size, path))
    rows.sort()
    total = sum(r[1] for r in rows)
    if trash is not None:
        # An event deleted while the folders were read is in both lists:
        # it counts once.
        seen = {row[0] for row in rows}
        held = lambda: trash.used(LOCAL, seen)  # noqa: E731
        over = total + held() - MAX_GB * 2**30
        if over > 0 and held():
            log("emptied Recently deleted for room", f"{trash.release(LOCAL, over) / 2**20:.1f} MiB")
        total += held()
    while rows and total > MAX_GB * 2**30:
        name, size, path = rows.pop(0)
        shutil.rmtree(path, ignore_errors=True)
        total -= size
        log("pruned", name)


class Cam:
    """One camera: its Clear ring, its Fluent picture and its open event."""

    def __init__(self, state, row: dict):
        self.state = state
        self.row = row
        self.id = row["id"]
        self.clear = None  # the Clear reader and its ring
        self.fluent = None  # the Fluent reader
        self.mode = None  # "picture", or "detect" while Fluent is the trigger
        self.pre_ms = 30000
        self.event: Event | None = None
        self.latest = None  # (width, height, rgb, boxes, wall time)
        self.finishing = set()
        self.clear_end = None  # where the last saved Clear clip stopped
        self.manual_until = 0
        self.counts = Counter()
        self.errors = deque(maxlen=20)
        self.task = None

    def sensors(self) -> list[str]:
        return [*self.row.get("sensors", {}).values(), *self.row.get("extra", [])]

    def on(self) -> list[tuple[str, str]]:
        """This camera's sensors that are on now, as (kind, entity)."""
        feed = self.state.feed
        if feed is None:
            return []
        found = [(k, e) for k, e in self.row.get("sensors", {}).items() if feed.on(e)]
        return found + [("rule", e) for e in self.row.get("extra", []) if feed.on(e)]

    def detecting(self) -> bool:
        """Must the Fluent detector be the trigger for this camera now?"""
        sensors = self.row.get("sensors", {})
        return self.state.fallback() or not any(sensors.get(kind) for kind in KINDS)

    def open(self, trigger_ms, when, source):
        self.event = Event(self, trigger_ms, when, source)
        self.counts["events"] += 1
        self.counts["events_" + source] += 1
        log("event opened", self.event.id, source)

    def tick(self, now):
        """Open on a person, vehicle or animal sensor. Close after the quiet time."""
        on = self.on()
        manual = now < self.manual_until
        event = self.event
        if event is not None:
            # Plain motion and the camera's line or area rules extend an event
            # but never open one.
            event.sense(on, now)
            if manual:
                event.last_active = now
            if (
                now - event.last_active > QUIET_MS
                or event.last_active - event.trigger_ms > MAX_EVENT_MS
            ):
                close(self, now, "quiet" if now - event.last_active > QUIET_MS else "max")
        if self.event is None:
            source = (
                "sensors" if any(kind in KINDS for kind, _ in on)
                else "manual" if manual
                else None
            )
            if source:
                self.open(now, datetime.now(timezone.utc), source)
                self.event.sense(on, now)
        event = self.event
        if event is not None:
            event.record()
            if now - event.saved > 2000:
                event.save("recording")

    def snapshot(self):
        feed = self.state.feed
        row = {
            "id": self.id,
            "name": self.row.get("name") or self.id,
            "model": self.row.get("model"),
            "healthy": bool(self.clear and self.clear.healthy()),
            "picture": bool(self.fluent and self.fluent.healthy()),
            "trigger": "fluent" if self.mode == "detect" else "sensors",
            "event": self.event.id if self.event else None,
            "event_started_at": self.event.started_at.isoformat() if self.event else None,
            "sensors": {
                kind: {"entity": entity, "state": feed.states.get(entity) if feed else None}
                for kind, entity in self.row.get("sensors", {}).items()
            },
            "rules": [
                {"entity": entity, "state": feed.states.get(entity) if feed else None}
                for entity in self.row.get("extra", [])
            ],
            "counts": dict(self.counts),
            "errors": list(self.errors),
        }
        for role, source in (("sub", self.fluent), ("main", self.clear)):
            for buffer in source.buffers.values() if source else ():
                info = {
                    "size": buffer.dimensions,
                    "epoch": buffer.epoch,
                    "counts": dict(buffer.counts),
                }
                if buffer.format_changes:
                    info["format_changed"] = list(buffer.format_changes)
                if buffer.ring is not None:
                    info["ring"] = {
                        "seconds": round(buffer.ring.span_ms / 1000, 1),
                        "mib": round(buffer.ring.size / 2**20, 1),
                        "packets": len(buffer.ring),
                        "counts": dict(buffer.ring.counts),
                    }
                row[role] = info
        return row


class State:
    def __init__(self):
        self.cams: dict[str, Cam] = {}
        self.feed: Feed | None = None
        self.jobs: asyncio.Queue = asyncio.Queue()
        self.counts = Counter()
        self.started = time.time()
        self.job = None
        self.share: Archive | None = None
        self.index: listing.Index | None = None  # every stored event as a list row
        self.trash: Trash | None = None  # Recently deleted
        self.bulk = bulk.Jobs(job_handlers(self), log)  # jobs over many events
        # The sound test: off unless CAMERA_SOUND_TEST is set. Its captures
        # are not events and nothing else here reads them.
        self.sound = hearing.Sound(MEDIA / "sound_test", lambda: self.cams.values(), log)
        self.archiving = None  # event being moved to the share
        self.deleting = set()
        self.sealing = set()  # events whose recording is being finished and saved
        self.tagging = None  # event whose tags are being rewritten
        self.tag_lock = asyncio.Lock()
        self.retag = {"running": False}  # the last "re-tag a camera" job
        self.verdicts: asyncio.Queue = asyncio.Queue()  # events waiting for a verdict
        self.judging = {"running": False}  # the last "judge again" job
        self.picturing = {"running": False}  # the last "make the small pictures" job
        self.model = verdict.Model(VERDICT_URL, VERDICT_TIMEOUT_S, VERDICT_MODEL) if VERDICT else None
        self.model_lock = asyncio.Lock()
        self.unanswered = 0  # model questions without an answer, in a row
        self.tasks = set()
        self.archive = {"last_archived_at": None, "last_event": None, "waiting": 0,
                        "local_bytes": None, "last_error": None}

    def fallback(self) -> bool:
        """Has Home Assistant been away long enough for Fluent to take over?"""
        return self.feed is None or self.feed.down_for() > HA_FALLBACK_S

    def busy(self, event: str) -> bool:
        """Is this event recording, queued, under analysis or being deleted?"""
        return (
            any(cam.event is not None and cam.event.id == event for cam in self.cams.values())
            or self.job == event
            or event in self.jobs._queue
            or event in self.deleting
            or event in self.sealing
            or event == self.tagging
        )

    def wants_verdict(self, event: str):
        """Queue one event for its verdict. It never holds up the caller."""
        if VERDICT:
            self.verdicts.put_nowait((event, 0))

    def save(self):
        write_json(CAMERAS, {"version": 1, "cameras": [cam.row for cam in self.cams.values()]})

    def follow(self):
        """Subscribe to exactly the sensors of the configured cameras."""
        if self.feed is not None:
            self.feed.want(e for cam in self.cams.values() for e in cam.sensors())

    def start(self, row: dict) -> Cam:
        cam = self.cams[row["id"]] = Cam(self, row)
        cam.task = asyncio.create_task(camera_forever(cam))
        self.follow()
        return cam

    async def stop(self, camera: str):
        cam = self.cams.pop(camera)
        cam.task.cancel()
        await asyncio.gather(cam.task, return_exceptions=True)
        self.follow()

    def ha_state(self):
        feed = self.feed
        if feed is None:
            return {"configured": False, "connected": False, "fallback": True}
        return {
            "configured": True,
            "connected": feed.connected,
            "down_s": int(feed.down_for()),
            "fallback_after_s": HA_FALLBACK_S,
            "fallback": self.fallback(),
            "sensors": len(feed.wanted),
            "changes": feed.changes,
            "connects": feed.connects,
            "last_error": feed.last_error,
        }

    def archive_state(self):
        share = self.share
        if share is None:
            return {"enabled": False}
        gib = lambda n: None if n is None else round(n / 2**30, 2)  # noqa: E731
        return {
            "enabled": True,
            "mounted": share.mounted_now,
            "available": not share.down,
            "archiving": self.archiving,
            "waiting": self.archive["waiting"],
            "last_archived_at": self.archive["last_archived_at"],
            "last_event": self.archive["last_event"],
            "last_error": self.archive["last_error"],
            "local_gb": gib(self.archive["local_bytes"]),
            "local_max_gb": MAX_GB,
            "share_gb": gib(share.used()),
            "share_max_gb": ARCHIVE_MAX_GB,
            "share_events": len(share.sizes),
            "share_free_gb": gib(share.free),
        }

    def camera_names(self) -> dict:
        return {cam.id: cam.row.get("name") or cam.id for cam in self.cams.values()}

    def index_state(self):
        """How many events are stored, and the token that moves when the list does."""
        index = self.index
        if index is None:
            return None
        index.refresh()
        return {**index.state(), "token": index.token()}

    def snapshot(self):
        cams = [cam.snapshot() for cam in self.cams.values()]
        return {
            "version": __version__,
            "uptime_s": int(time.time() - self.started),
            "healthy": bool(cams) and all(cam["healthy"] for cam in cams),
            "home_assistant": self.ha_state(),
            "cameras": cams,
            "event": next((cam["event"] for cam in cams if cam["event"]), None),
            "analysing": self.job,
            "queued": self.jobs.qsize(),
            "counts": dict(self.counts),
            "quiet_ms": QUIET_MS,
            "retag": self.retag,
            "verdict": {
                "enabled": VERDICT,
                "pictures": VERDICT and VERDICT_PICTURES,
                "model": self.model.name if self.model else None,
                "queued": self.verdicts.qsize(),
                "unanswered": self.unanswered,
                "job": self.judging,
            },
            "thumbs": self.picturing,
            "archive": self.archive_state(),
            "index": self.index_state(),
            "trash": self.trash.state() if self.trash else None,
            "jobs": self.bulk.state(),
            "sound": self.sound.summary(),
            # What the owner can correct on an event, and what an animal can
            # be said to be: the page shows a control per word.
            "corrections": list(corrections.WHAT),
            "animals": list(corrections.ANIMALS),
        }


async def picture(cam: Cam, stream):
    """Fluent key frames for the live picture and the event thumbnail. No detector."""
    last = millis()
    async with Supervisor([stream], tap=cam.state.sound.tap(cam)) as source:
        cam.fluent = source
        try:
            while True:
                try:
                    frame = await asyncio.wait_for(source.next(), 1.0)
                except asyncio.TimeoutError:
                    if millis() - last > 30000:
                        raise RuntimeError("no Fluent picture for 30 s") from None
                    continue
                if frame is None:
                    raise RuntimeError("reader stopped")
                last = millis()
                header = frame.sample.header
                cam.latest = (header.width, header.height, frame.sample.data, [], time.time())
                cam.counts["pictures"] += 1
        finally:
            cam.fluent = None


async def detect(cam: Cam, config, stream):
    """The Fluent detector as the trigger, while the camera's sensors are out of reach."""
    backend = CpuDetector(MODEL)
    scanner, tracker = Scanner(config, backend), Tracker(cam.id)
    counts = cam.counts
    last_frame = millis()
    try:
        async with Supervisor([stream], tap=cam.state.sound.tap(cam)) as source:
            cam.fluent = source
            while True:
                try:
                    frame = await asyncio.wait_for(source.next(), 0.5)
                except asyncio.TimeoutError:
                    if millis() - last_frame > 30000:
                        raise RuntimeError("no Fluent frames for 30 s") from None
                    continue
                if frame is None:
                    raise RuntimeError("readers stopped")
                last_frame = start = millis()
                header = frame.sample.header
                lag = start - min(frame.observed_ms, header.arrival_ms)
                update = await analyze(
                    frame, source.current, scanner, tracker, counts, start, lag
                )
                in_motion = scanner.activity.started_ms is not None
                confirmed = [
                    a for a in update.associations if a.reason == "match" and a.track
                ]
                # People and animals count even standing still. A vehicle must move.
                active = in_motion and any(
                    a.detection.label != "vehicle" or moving(a.track) for a in confirmed
                )
                opening = in_motion and any(moving(a.track) for a in confirmed)
                cam.latest = (
                    header.width,
                    header.height,
                    frame.sample.data,
                    [
                        (a.detection.label, a.detection.box, a.reason == "match")
                        for a in update.associations
                    ],
                    time.time(),
                )
                if cam.event is None and opening:
                    cam.open(update.source.observed_ms, update.source.observed_at, "fluent")
                if cam.event is not None:
                    cam.event.observe(update, active)
                del frame
    finally:
        scanner.stop()
        tracker.stop()
        cam.fluent = None


def close(cam: Cam, end_ms, reason):
    event, cam.event = cam.event, None
    if event.rec is not None:
        cam.clear_end = max(cam.clear_end or 0, end_ms)
    # Until its video is saved and it is queued, the event is still being
    # recorded as far as a delete or an edit is concerned.
    sealing = cam.state.sealing
    sealing.add(event.id)
    task = asyncio.create_task(event.finish(end_ms, reason))
    cam.finishing.add(task)
    task.add_done_callback(cam.finishing.discard)
    task.add_done_callback(lambda _: sealing.discard(event.id))


def failure(cam: Cam, error, what):
    where = traceback.extract_tb(error.__traceback__)[-1]
    note = f"{what}: {type(error).__name__} at {Path(where.filename).name}:{where.lineno}"
    cam.errors.append({"at": datetime.now().isoformat(), "error": note})
    return note


async def camera(cam: Cam):
    """One session: keep Clear in its ring and run the Fluent reader beside it.

    The two readers are separate, so the Fluent reader can change between
    the live picture and the detector without losing the Clear ring.
    """
    config, (sub, main) = streams_for(cam.id, cam.row["address"])
    cam.pre_ms = config.capture.pre_roll_s * 1000
    still = sub.model_copy(update={"keyframes": True, "stall_ms": PICTURE_STALL_MS})
    side = None
    retry_at = 0
    async with Supervisor([main]) as clear:
        cam.clear = clear
        clear_ok = millis()
        log("Clear reader started for", cam.id)
        try:
            while True:
                now = millis()
                want = "detect" if cam.detecting() else "picture"
                if side is not None and (side.done() or want != cam.mode):
                    if not side.done():
                        side.cancel()
                    (result,) = await asyncio.gather(side, return_exceptions=True)
                    if isinstance(result, Exception):
                        cam.counts["fluent_restarts"] += 1
                        cam.state.sound.fluent_failed(cam.id)
                        log(cam.id, failure(cam, result, "Fluent"), "- retrying in 5 s")
                        retry_at = now + 5000
                    side = None
                if side is None and now >= retry_at:
                    cam.mode = want
                    side = asyncio.create_task(
                        detect(cam, config, sub) if want == "detect" else picture(cam, still)
                    )
                    log(cam.id, "Fluent:", "detector is the trigger" if want == "detect" else "live picture only")
                if clear.healthy():
                    clear_ok = now
                elif now - clear_ok > 60000:
                    raise RuntimeError("no Clear video for 60 s")
                cam.tick(now)
                await asyncio.sleep(0.25)
        finally:
            if cam.event:
                close(cam, millis(), "stopped")
            if side is not None:
                side.cancel()
                await asyncio.gather(side, return_exceptions=True)
            # Seal the open clip while the Clear reader still exists.
            if cam.finishing:
                await asyncio.gather(*cam.finishing, return_exceptions=True)
            cam.clear = None


async def camera_forever(cam: Cam):
    while True:
        try:
            await camera(cam)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - messages can hold the address
            cam.counts["restarts"] += 1
            log(cam.id, failure(cam, error, "capture"), "- retrying in 5 s")
            await asyncio.sleep(5)


def matched(row: dict, found: list[dict]) -> dict | None:
    """The Home Assistant device for a configured camera: by id, then by address."""
    for key in ("device", "address"):
        for device in found:
            if row.get(key) and device.get(key) == row[key]:
                return device
    return None


async def sync(state: State):
    """Take each camera's name, sensors and address from Home Assistant."""
    found = await state.feed.registry()
    changed = False
    for cam in list(state.cams.values()):
        device = matched(cam.row, found)
        if device is None:
            continue
        new = {
            **cam.row,
            "device": device["device"],
            "name": device["name"],
            "model": device["model"],
            "sensors": device["sensors"],
            "extra": device["extra"],
            "address": device["address"] or cam.row["address"],
        }
        if new == cam.row:
            continue
        moved = new["address"] != cam.row["address"]
        cam.row = new
        changed = True
        log(cam.id, "sensors from Home Assistant:", ", ".join(sorted(new["sensors"])) or "none",
            f"and {len(new['extra'])} rules")
        if moved:
            # A new address needs new readers.
            await state.stop(cam.id)
            state.start(new)
    if changed:
        state.save()
        state.follow()


async def sync_forever(state: State):
    while True:
        await state.feed.up.wait()
        try:
            await sync(state)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            log("camera sync failed:", type(error).__name__)
            await asyncio.sleep(30)
            continue
        await asyncio.sleep(SYNC_EVERY_S)


async def analyse_forever(state: State):
    """One Clear analysis at a time, in its own low-priority process."""
    for path in sorted(EVENTS.iterdir()) if EVENTS.exists() else ():
        try:
            data = json.loads((path / "event.json").read_text())
        except (OSError, ValueError):
            continue
        if data.get("state") == "recorded":
            await state.jobs.put(path.name)
        elif data.get("state") == "recording":
            data["state"], data["closed"] = "fluent_only", "interrupted"
            write_json(path / "event.json", data)
    while True:
        event = await state.jobs.get()
        state.job = event  # set before any wait, so the archiver leaves it alone
        started = time.time()
        try:
            while event in (state.archiving, state.tagging):
                await asyncio.sleep(0.5)
            share = state.share
            directory = EVENTS / event
            archived = not (directory / "event.json").is_file()
            if archived:
                # Re-analysis of an archived event reads and writes the share.
                directory = share.events / event if share and share.has(event) else None
                if directory is None or not await asyncio.to_thread(
                    share.call, (directory / "event.json").is_file
                ):
                    raise FileNotFoundError(event)
            child = await asyncio.create_subprocess_exec(
                sys.executable, "-m", "haven_camera.live_post", str(directory)
            )
            try:
                code = await asyncio.wait_for(child.wait(), 3600 if archived else None)
            except asyncio.TimeoutError:
                child.kill()
                code = await child.wait()
            log("analysis", event, "exit", code, f"{time.time() - started:.1f}s")
            state.counts["analysed" if code == 0 else "analysis_failed"] += 1
            if archived:
                await asyncio.to_thread(share.call, lambda: share.refresh(event), 30)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            log("analysis failed", event, type(error).__name__)
        state.job = None
        state.wants_verdict(event)


async def retag_event(state: State, event: str) -> str:
    """Re-tag one stored event. New tags are followed by a new verdict."""
    result = await _retag(state, event)
    if result == "tagged":
        state.wants_verdict(event)
    return result


async def _retag(state: State, event: str) -> str:
    """Re-apply the camera's shapes to one stored event, wherever it is.

    Only event.json is rewritten. Returns "tagged", "unchanged", "skipped"
    (no analysis), "busy" (recording, queued, being analysed, moved or
    deleted: an analysis tags it anyway), "unavailable" (on the share, which
    is away), "missing" or "failed".
    """
    async with state.tag_lock:
        if state.busy(event) or state.archiving == event:
            return "busy"
        state.tagging = event  # keeps the archiver and the analysis away
        try:
            directory = EVENTS / event
            if (directory / "event.json").is_file():
                return await asyncio.to_thread(zones.retag, directory, MEDIA)
            share = state.share
            if share is None or not share.has(event):
                return "missing"

            def work():
                result = zones.retag(share.events / event, MEDIA)
                if result == "tagged":
                    share.refresh(event)  # the list row carries the tags
                return result

            try:
                return await asyncio.to_thread(share.call, work, 30)
            except Unavailable:
                return "unavailable"
        except FileNotFoundError:
            return "missing"
        except (OSError, ValueError, KeyError) as error:
            log("re-tag failed", event, type(error).__name__)
            return "failed"
        finally:
            state.tagging = None


async def with_event(state: State, event: str, work, timeout=30.0):
    """Run `work(folder)` on one stored event while nothing else writes it.

    `work` returns (result, changed). A change to an archived event also
    rebuilds its list row. Instead of the result this returns "busy"
    (recording, queued, being analysed, moved or deleted), "unavailable"
    (on the share, which is away), "missing" or "failed".
    """
    async with state.tag_lock:
        if state.busy(event) or state.archiving == event:
            return "busy"
        state.tagging = event  # keeps the archiver and the analysis away
        try:
            directory = EVENTS / event
            if (directory / "event.json").is_file():
                return (await asyncio.to_thread(work, directory))[0]
            share = state.share
            if share is None or not share.has(event):
                return "missing"

            def shared():
                result, changed = work(share.events / event)
                if changed:
                    share.refresh(event)
                return result

            try:
                return await asyncio.to_thread(share.call, shared, timeout)
            except Unavailable:
                return "unavailable"
        except FileNotFoundError:
            return "missing"
        except (OSError, ValueError, KeyError) as error:
            log("event edit failed", event, type(error).__name__)
            return "failed"
        finally:
            state.tagging = None


def in_use(state: State, event: str):
    """Why this event cannot be changed just now, in plain words, or None."""
    if event in state.sealing or any(cam.event is not None and cam.event.id == event for cam in state.cams.values()):
        return "This event is still being recorded."
    if state.job == event or event in state.jobs._queue:
        return "This event is waiting for its analysis or being analysed. Try again when it has finished."
    if state.archiving == event:
        return "This event is being moved to the share. Try again shortly."
    trash = state.trash
    if event in state.deleting or (trash is not None and event in trash.moving):
        return "This event is being deleted or moved just now. Try again shortly."
    return None


async def correct_event(state: State, event: str, work, timeout=30.0):
    """Change what the owner said on one stored event: ``with_event``, and more.

    The thread that writes also holds the claim a move to or from Recently
    deleted takes (``Trash.claim``), so a correction can never write into a
    folder that such a move is still working on after its caller stopped
    waiting for a slow share. An event that is being moved answers "busy".
    """
    trash = state.trash

    def claimed(directory):
        if trash is None:
            return work(directory)
        with trash.claim(event):
            return work(directory)

    try:
        return await with_event(state, event, claimed, timeout)
    except Busy:
        return "busy"


async def name_animals(state: State, event: str) -> int:
    """Settle the species of one event's animal subjects. Returns the questions asked.

    The detector's votes over each whole subject decide where they can.
    A moving animal they cannot settle is shown to the chat model once, as
    one close crop cut from the stored video, and the answer is stored with
    its source. The video is only read. A failure leaves the detector's
    guess and is tried again with the next verdict.
    """

    def look(directory):
        path = directory / "event.json"
        data = json.loads(path.read_text())
        analysis = data.get("analysis") or {}
        if data.get("state") not in FINAL or not analysis.get("subjects"):
            return [], False
        before = json.dumps([s.get("species") for s in analysis["subjects"]], sort_keys=True)
        pending = species.apply(analysis)
        changed = json.dumps([s.get("species") for s in analysis["subjects"]], sort_keys=True) != before
        if changed:
            write_json(path, data)
        crops = []
        tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
        for subject in analysis["subjects"] if state.model is not None else ():
            if subject.get("id") not in pending[:SPECIES_MAX]:
                continue
            points = [p for i in subject["tracks"] for p in (tracks.get(i) or {}).get("points", ())]
            point = pictures.best_point(points)
            row = {"subject": subject["id"], "basis": species.fingerprint(subject["species"]), "t": point["t"]}
            try:
                image, row["from"] = pictures.frame(directory, data, point["t"])
                row["picture"] = pictures.data_url(pictures.crop(image, point["box"]))
            except Exception as error:  # noqa: BLE001 - no video, or it cannot be read
                row["error"] = f"no picture could be cut ({type(error).__name__})"
            crops.append(row)
        return crops, changed

    crops = await with_event(state, event, look, 60.0)
    if isinstance(crops, str) or not crops:
        return 0
    for row in crops:
        if "error" in row:
            continue
        started = time.monotonic()
        async with state.model_lock:
            try:
                text = await asyncio.to_thread(
                    state.model.ask, species.SYSTEM, species.QUESTION, (row.pop("picture"),),
                    species.SCHEMA, "animal",
                )
                row["answer"] = species.parse(text)
            except verdict.NoVerdict as error:
                row["error"] = str(error)
            except ValueError as error:
                row["error"] = f"the model's answer was refused: {error}"
            await asyncio.sleep(VERDICT_PAUSE_S)
        row["ms"] = round((time.monotonic() - started) * 1000)

    def store(directory):
        path = directory / "event.json"
        data = json.loads(path.read_text())
        analysis = data.get("analysis") or {}
        species.apply(analysis)
        changed = False
        for subject in analysis.get("subjects") or ():
            row = next((r for r in crops if r["subject"] == subject.get("id")), None)
            found = subject.get("species")
            if row is None or not found or species.fingerprint(found) != row["basis"]:
                continue  # analysed again meanwhile
            if (subject.get("corrected") or {}).get("species"):
                continue  # the owner said what it is while the model was asked
            asked = {"t": row["t"], "by": state.model.name}
            asked.update((k, row[k]) for k in ("answer", "error", "from", "ms") if k in row)
            if "answer" not in asked and (found.get("model") or {}).get("error") == asked.get("error"):
                continue  # the same failure as last time
            asked["at"] = datetime.now().astimezone().isoformat(timespec="seconds")
            subject["species"] = {
                **(species.settle(found, asked["answer"]) if "answer" in asked else found),
                "model": asked,
            }
            changed = True
        if changed:
            write_json(path, data)
        return None, changed

    await with_event(state, event, store)
    asked = [row for row in crops if "ms" in row]
    if asked:
        log("species", event, ", ".join(row.get("answer") or "no answer" for row in asked))
    return len(asked)


def around(state: State, event: str, this: dict) -> list:
    """The summaries of the events near this one in time, on every camera.

    Local events are read from their reports. Archived ones come from their
    list rows, so the share is not touched.
    """
    at = datetime.strptime(event[:15], "%Y%m%d-%H%M%S")
    here = {p.name for p in EVENTS.iterdir()} if EVENTS.exists() else set()
    share = state.share
    rows = []
    for name in sorted(here | set(share.names() if share else ())):
        if name == event or not EVENT_ID.match(name):
            continue
        # The id is the local time of the trigger: a cheap first cut.
        apart = (datetime.strptime(name[:15], "%Y%m%d-%H%M%S") - at).total_seconds()
        if abs(apart) > context.VISITS_S + 2 * MAX_EVENT_MS / 1000:
            continue
        try:
            if name in here:
                data = json.loads((EVENTS / name / "event.json").read_text())
                found = context.brief(data) if data.get("state") in FINAL else None
            else:
                found = share.row(name).get("context")
        except (OSError, ValueError, KeyError):
            continue
        if found and found.get("v") == context.VERSION and context.window(this, found):
            rows.append(found)
    return rows


async def place_event(state: State, event: str):
    """Put one event among its neighbours. Returns its context, or None.

    Subjects that carry on from the previous event of the same camera, or
    into the next, are linked on both events. Only the link fields of the
    subjects are written. An event whose links changed is judged again.
    """

    def read(directory):
        data = json.loads((directory / "event.json").read_text())
        return (context.brief(data) if data.get("state") in FINAL else None), False

    this = await with_event(state, event, read)
    if this is None or isinstance(this, str):
        return None
    found = context.build(this, await asyncio.to_thread(around, state, event, this))
    ids = sorted(str(s["id"]) for s in this["subjects"])

    def write(directory):
        path = directory / "event.json"
        data = json.loads(path.read_text())
        now = context.brief(data)
        if now is None or sorted(str(s["id"]) for s in now["subjects"]) != ids:
            return "stale", False  # analysed again meanwhile
        changed = context.apply(data["analysis"], found["links"])
        if changed:
            write_json(path, data)
        return changed, changed

    if await with_event(state, event, write) == "stale":
        return None
    for (name, subject), wanted in found["neighbours"].items():

        def fix(directory, subject=subject, wanted=wanted):
            path = directory / "event.json"
            data = json.loads(path.read_text())
            changed = context.patch(data.get("analysis") or {}, subject, wanted)
            if changed:
                write_json(path, data)
            return changed, changed

        if await with_event(state, name, fix) is True:
            state.wants_verdict(name)  # what it carries on from or into changed
    return found


async def picture_event(state: State, event: str, force=False) -> str:
    """Make or refresh one stored event's small pictures (see ``thumbs``).

    They show the subject the verdict rests on, else the most significant
    moving one, else the whole view. The stored video is only read. Nothing
    is written while the pictures still show what the report asks for.
    Returns "made", "unchanged", "no_picture" (no video and no first
    picture to make them from), "busy", "unavailable" (on the share, which
    is away), "missing" or "failed".
    """

    def work(directory):
        path = directory / "event.json"
        data = json.loads(path.read_text())
        if data.get("state") not in FINAL:
            return "busy", False
        try:
            record, changed = thumbs.make(directory, data, force)
        except FileNotFoundError:
            return "no_picture", False
        if changed:
            data["thumbs"] = record
            write_json(path, data)
        return ("made" if changed else "unchanged"), changed

    result = await with_event(state, event, work, 60.0)
    state.counts["thumbs_" + result] += 1
    return result


async def picture_many(state: State, names: list[str], force: bool):
    """Make the small pictures of stored events in the background, one at a time."""
    info = state.picturing
    started = time.time()
    try:
        for name in names:
            result = await picture_event(state, name, force)
            info[result] = info.get(result, 0) + 1
            info["done"] += 1
            info["seconds"] = round(time.time() - started, 1)
            await asyncio.sleep(THUMBS_PAUSE_S)  # capture and the API come first
    finally:
        info["running"] = False
        info["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        log("small pictures", info.get("camera") or "all cameras",
            {k: v for k, v in info.items() if isinstance(v, int) and not isinstance(v, bool)},
            f"{time.time() - started:.1f}s")


async def judge_event(state: State, event: str, force=False) -> str:
    """Give one stored event its verdict from its report.

    Returns "ruled" (a rule decided), "judged" (the model decided),
    "unchanged" (the stored verdict rests on the same facts and notes),
    "no_verdict" (the model gave none: the reason is stored unless a good
    verdict from the same facts is already there), "skipped" (the event was
    never analysed), "busy", "unavailable", "missing" or "failed".

    The event's small pictures are then checked against the verdict: they
    are made again when it rests on another subject than they show.
    """
    result = await _judge(state, event, force)
    if result not in ("busy", "unavailable", "missing", "failed"):
        try:
            if await picture_event(state, event) == "made":
                log("small pictures", event)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001 - a picture never costs a verdict
            log("small pictures failed", event, type(error).__name__)
    return result


async def _judge(state: State, event: str, force=False) -> str:
    """The verdict itself: see ``judge_event``."""
    notes = verdict.load_notes(MEDIA)
    # What kind of animal comes first: the verdict reads it. Then where the
    # event stands among its neighbours.
    await name_animals(state, event)
    near = await place_event(state, event)

    def look(data, subject):
        """Two pictures of one subject, cut from the stored video. Read only."""
        directory = EVENTS / event
        if (directory / "event.json").is_file():
            return pictures.pair(directory, data, subject)
        share = state.share
        if share is None or not share.has(event):
            raise FileNotFoundError(event)
        return share.call(lambda: pictures.pair(share.events / event, data, subject), 30)

    def read(directory):
        data = json.loads((directory / "event.json").read_text())
        analysis = data.get("analysis") or {}
        dark = verdict.darkness(analysis)
        if dark is None:
            try:
                dark = verdict.darkness(analysis, (directory / "thumb.jpg").read_bytes())
            except OSError:
                pass
        return (data, dark), False

    for _ in range(2):
        found = await with_event(state, event, read)
        if isinstance(found, str):
            return found
        data, dark = found
        if data.get("state") not in FINAL:
            return "busy"
        if not force and verdict.current(data, notes, dark, near, VERDICT_PICTURES):
            return "unchanged"
        seen = (lambda subject, data=data: look(data, subject)) if VERDICT_PICTURES else None
        # What the owner said other verdicts should have been. The verdict
        # chooses the few that are about an event like this one.
        said = state.index.lessons() if state.index is not None else []
        async with state.model_lock:
            made = await asyncio.to_thread(
                verdict.judge, data, notes, state.model, dark, (), near, seen, VERDICT_PICTURE_TIMEOUT_S, said
            )
            by_model = made["by"].startswith("model")
            if by_model:
                # Reaching the model matters here, not whether its answer passed.
                reached = made["level"] is not None or made.get("answered")
                state.unanswered = 0 if reached else state.unanswered + 1
                await asyncio.sleep(VERDICT_PAUSE_S)
        if made["by"] == "rule:not_analysed":
            result = "skipped"
        elif made["level"] is None:
            result = "no_verdict"
        else:
            result = "judged" if by_model else "ruled"

        def write(directory):
            path = directory / "event.json"
            fresh = json.loads(path.read_text())
            if verdict.basis_of(fresh, notes, dark, near) != made["basis"]:
                return "stale", False  # analysed or tagged again meanwhile
            old = fresh.get("verdict") or {}
            if made["level"] is None and old.get("level") and old.get("basis") == made["basis"]:
                return result, False  # the stored verdict still holds
            fresh["verdict"] = made
            write_json(path, fresh)
            return result, True

        wrote = await with_event(state, event, write)
        if wrote != "stale":
            if wrote in ("judged", "ruled") and near:
                # A new verdict here can change what the linked events carry.
                for row in near["links"].values():
                    for key in ("continues_from", "continues_in"):
                        if row.get(key):
                            state.wants_verdict(row[key]["event"])
            return wrote
        near = await place_event(state, event)
    return "busy"


async def try_event(state: State, event: str, lessons=True):
    """What one stored event's verdict would be now. Nothing is stored.

    The report is read once and nothing is written: no species is asked
    for, no link is rewritten, no picture is cut (text only) and the stored
    verdict stays. `lessons=False` leaves the owner's corrections of other
    events out, to see what they change. Returns the answer, or what
    ``with_event`` says.
    """
    notes = verdict.load_notes(MEDIA)

    def read(directory):
        data = json.loads((directory / "event.json").read_text())
        analysis = data.get("analysis") or {}
        dark = verdict.darkness(analysis)
        if dark is None:
            try:
                dark = verdict.darkness(analysis, (directory / "thumb.jpg").read_bytes())
            except OSError:
                pass
        return (data, dark), False

    found = await with_event(state, event, read)
    if isinstance(found, str):
        return found
    data, dark = found
    if data.get("state") not in FINAL:
        return "busy"
    this = context.brief(data)
    near = context.build(this, await asyncio.to_thread(around, state, event, this)) if this else None
    said = state.index.lessons() if lessons and state.index is not None else []
    async with state.model_lock:
        made = await asyncio.to_thread(verdict.judge, data, notes, state.model, dark, (), near, None, None, said)
        if (made.get("by") or "").startswith("model"):
            await asyncio.sleep(VERDICT_PAUSE_S)
    told = corrections.similar(verdict.facts(data, dark, near), said, event) if said else []
    return {
        "event": event,
        "dry": True,
        "lessons": bool(lessons),
        "stored": verdict.brief(data.get("verdict"), data.get("feedback")),
        "verdict": made,
        # The lines the model read about the owner's corrections, if any.
        "told": verdict.corrected(told, data.get("camera"))[1:-1],
    }


async def verdict_forever(state: State):
    """Verdicts for newly analysed and re-tagged events, one at a time."""
    while True:
        event, tries = await state.verdicts.get()
        try:
            result = await judge_event(state, event)
            if result == "busy" and tries < 6:
                # Being moved to the share, or analysed again. Look again soon.
                await asyncio.sleep(5)
                state.verdicts.put_nowait((event, tries + 1))
                continue
            state.counts["verdict_" + result] += 1
            if result not in ("unchanged", "ruled"):
                log("verdict", event, result)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            log("verdict failed", event, type(error).__name__)


async def judge_many(state: State, names: list[str], force: bool):
    """Judge stored events again in the background, one at a time."""
    info = state.judging
    started = time.time()
    state.unanswered = 0
    try:
        for name in names:
            if state.unanswered >= VERDICT_GIVE_UP:
                info["stopped"] = "The model is not answering. The remaining events were left as they are."
                break
            result = await judge_event(state, name, force)
            info[result] = info.get(result, 0) + 1
            info["done"] += 1
            info["seconds"] = round(time.time() - started, 1)
            await asyncio.sleep(0)  # capture and the API come first
    finally:
        info["running"] = False
        info["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        log("judged", info.get("camera") or "all cameras",
            {k: v for k, v in info.items() if isinstance(v, int) and not isinstance(v, bool)},
            f"{time.time() - started:.1f}s")


def events_of(state: State, camera: str) -> list[str]:
    """Every event of one camera, local or on the share, oldest first."""
    here = {p.name for p in EVENTS.iterdir()} if EVENTS.exists() else set()
    names = here | set(state.share.names() if state.share else ())
    return sorted(n for n in names if EVENT_ID.match(n) and n[16:] == camera)


async def retag_camera(state: State, camera: str, names: list[str]):
    """Re-tag every event of one camera in the background, one at a time."""
    info = state.retag
    started = time.time()
    try:
        for name in names:
            result = await retag_event(state, name)
            info[result] = info.get(result, 0) + 1
            info["done"] += 1
            info["seconds"] = round(time.time() - started, 1)
            await asyncio.sleep(0)  # capture and the API come first
    finally:
        info["running"] = False
        info["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
        log("re-tagged", camera, {k: v for k, v in info.items() if isinstance(v, int)},
            f"{time.time() - started:.1f}s")


def local_events():
    """Each local event's name, state and size, oldest first."""
    rows = []
    for path in sorted(EVENTS.iterdir()) if EVENTS.exists() else ():
        try:
            stage = json.loads((path / "event.json").read_text()).get("state")
            rows.append((path.name, stage, sum(tree(path).values())))
        except (OSError, ValueError):
            continue
    return rows


async def archive_forever(state: State):
    """Move finished events to the share, one at a time, oldest first."""
    share, info = state.share, state.archive
    reconciled = 0.0
    was_up = None

    def failed(error):
        note = f"{type(error).__name__}: {getattr(error, 'strerror', None) or error}"
        info["last_error"] = {"at": datetime.now().isoformat(), "error": note}
        log("archive failed:", note)

    while True:
        try:
            up = await asyncio.to_thread(share.probe)
            if up != was_up:
                log("archive share", "available" if up else "unavailable - events stay local")
                was_up = up
                reconciled = 0.0  # the share may have changed while it was away
            rows = await asyncio.to_thread(local_events)
            info["local_bytes"] = sum(row[2] for row in rows)
            waiting = [name for name, stage, _ in rows if stage in FINAL]
            info["waiting"] = len(waiting)
            if up and time.time() - reconciled > 3600:
                await detached(share.reconcile)
                if state.trash is not None:
                    await detached(state.trash.reconcile_share)
                reconciled = time.time()
            for name in waiting if up else ():
                if state.busy(name):
                    continue
                state.archiving = name
                try:
                    size = await detached(lambda: share.store(EVENTS / name))
                finally:
                    state.archiving = None
                info["waiting"] -= 1
                info["local_bytes"] -= size
                info["last_archived_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
                info["last_event"] = name
                log("archived", name, f"{size / 2**20:.1f} MiB")
            if up:
                trash = state.trash
                held = trash.used(SHARE) if trash else 0
                over = share.used() + held - share.max_bytes
                if over > 0 and held:
                    # Deleted events go before stored ones.
                    freed = await detached(lambda: trash.release(SHARE, over))
                    log("emptied Recently deleted on the share for room", f"{freed / 2**20:.1f} MiB")
                    held = trash.used(SHARE)
                keep = {state.job, *state.jobs._queue}
                await detached(lambda: share.prune(keep, (lambda: trash.used(SHARE)) if trash else 0))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            failed(error)
        await asyncio.sleep(ARCHIVE_EVERY_S)


async def delete_event(state: State, event: str) -> tuple:
    """Move one event to Recently deleted. Returns (result, reason).

    "deleted", or the event stays exactly where it is: "recording", "busy"
    (queued, being analysed, moved to the share, re-tagged or judged),
    "unavailable" (on the share, which is away), "missing" or "failed".
    With CAMERA_TRASH_HOURS=0 the event is removed at once instead.
    """
    if event in state.sealing or any(cam.event is not None and cam.event.id == event for cam in state.cams.values()):
        return "recording", "This event is still being recorded."
    if state.archiving == event:
        return "busy", "This event is being moved to the share. Try again shortly."
    if state.tagging == event:
        return "busy", "This event is being re-tagged or judged. Try again shortly."
    if state.job == event or event in state.jobs._queue:
        return "busy", "This event is waiting for its analysis. Try again when it has finished."
    if event in state.deleting:
        return "busy", "This event is already being deleted."
    share, trash = state.share, state.trash
    here = (EVENTS / event / "event.json").is_file()
    archived = share is not None and share.has(event)
    if not here and not archived:
        return "missing", None
    state.deleting.add(event)  # keeps the archiver, the analysis and every edit away
    try:
        row = state.index.row(event) if state.index is not None else None
        linked = (row or {}).get("linked") or {}
        if trash is None or TRASH_HOURS <= 0:
            if archived:
                await asyncio.to_thread(share.call, lambda: share.remove(event), 60)
            await asyncio.to_thread(shutil.rmtree, EVENTS / event, True)
        elif archived:
            # The share's copy is the event. A local one beside it is the
            # copy the archiver had not removed yet.
            await asyncio.to_thread(share.call, lambda: trash.put_share(event), 60)
            await asyncio.to_thread(shutil.rmtree, EVENTS / event, True)
        else:
            await asyncio.to_thread(trash.put_local, event, row)
    except Unavailable:
        return "unavailable", "The recordings share is unavailable."
    except Busy:
        return "busy", "This event is being moved just now. Try again shortly."
    except Refused as error:
        return "failed", f"{error}."
    except FileNotFoundError:
        return "missing", None
    except OSError as error:
        log("delete failed", event, type(error).__name__)
        return "failed", "The event could not be moved. It is where it was."
    finally:
        state.deleting.discard(event)
    log("deleted", event, "at once" if trash is None or TRASH_HOURS <= 0 else "to Recently deleted")
    if state.index is not None:
        state.index.refresh(True)
    for other in linked.values():
        state.wants_verdict(other)  # what it carried on from or into is gone
    return "deleted", None


async def restore_event(state: State, event: str) -> tuple:
    """Bring one event back from Recently deleted. Returns (result, reason)."""
    trash = state.trash
    where = trash.where(event) if trash else None
    if where is None:
        return "missing", None
    try:
        if where == LOCAL:
            await asyncio.to_thread(trash.restore, event)
        elif state.share is None:
            return "unavailable", "The recordings share is not set up."
        else:
            await asyncio.to_thread(state.share.call, lambda: trash.restore(event), 60)
    except Unavailable:
        return "unavailable", "The recordings share is unavailable."
    except Busy:
        return "busy", "This event is being moved just now. Try again shortly."
    except Refused as error:
        return "exists", f"{error}."
    except FileNotFoundError:
        return "missing", None
    except OSError as error:
        log("restore failed", event, type(error).__name__)
        return "failed", "The event could not be moved back. It is still in Recently deleted."
    log("restored", event)
    if state.index is not None:
        state.index.refresh(True)
    state.wants_verdict(event)  # its place among its neighbours
    return "restored", None


async def purge_event(state: State, event: str) -> tuple:
    """Remove one trashed event for good, now. Returns (result, reason)."""
    trash = state.trash
    where = trash.where(event) if trash else None
    if where is None:
        return "missing", None
    try:
        if where == LOCAL:
            await asyncio.to_thread(trash.purge, event)
        elif state.share is None:
            return "unavailable", "The recordings share is not set up."
        else:
            await asyncio.to_thread(state.share.call, lambda: trash.purge(event), 300)
    except Busy:
        return "busy", "This event is being moved just now. Try again shortly."
    except Unavailable:
        return "unavailable", "The recordings share is unavailable."
    except OSError as error:
        log("removing for good failed", event, type(error).__name__)
        return "failed", "The event could not be removed."
    return "removed", None


async def mark_right(state: State, event: str) -> str:
    """Store "this verdict was right" on one event and keep its note.

    Returns "marked", "already_right", "no_verdict" (nothing to confirm),
    "corrected" (the owner said what the verdict should have been, which a
    job over many events never takes back) or what ``with_event`` says.
    """

    def work(directory):
        path = directory / "event.json"
        data = json.loads(path.read_text())
        if not (data.get("verdict") or {}).get("level"):
            return "no_verdict", False
        said = data.get("feedback") or {}
        if said.get("right") is True:
            return "already_right", False
        if corrections.should_of(data):
            return "corrected", False  # the owner said what it should have been: that stays
        data["feedback"] = verdict.feedback(data, True, said.get("note") or "")
        write_json(path, data)
        return "marked", True

    return await with_event(state, event, work)


async def trash_forever(state: State):
    """Remove deleted events for good once their time is over."""
    await asyncio.sleep(TRASH_SETTLE_S)
    while True:
        try:
            trash, share = state.trash, state.share
            for name in trash.due():
                # One event that cannot be removed now never holds up the rest.
                try:
                    if trash.where(name) == LOCAL:
                        await asyncio.to_thread(trash.expire, name)
                    elif share is not None and not share.down:
                        await asyncio.to_thread(share.call, lambda name=name: trash.expire(name), 300)
                except Unavailable:
                    break  # the share went away: the rest waits
                except Busy:
                    continue
                except OSError as error:
                    log("could not remove from Recently deleted", name, type(error).__name__)
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            log("emptying Recently deleted failed:", type(error).__name__)
        await asyncio.sleep(TRASH_EVERY_S)


SKIPPED = {
    "recording": "being recorded",
    "unavailable": "on the share, which is unavailable",
    "busy": "in use by the worker",
    "missing": "no longer there",
    "skipped": "never analysed",
    "no_verdict": "no verdict to confirm",
    "already_right": "already marked right",
    "corrected": "you said what it should have been",
}


def job_handlers(state: State) -> dict:
    """What each job does to one event: (kind, word, reason). See ``jobs``."""

    def told(result, reason, done):
        if result == done:
            return "ok", result, None
        if result == "busy":
            return "busy", result, reason or SKIPPED["busy"]
        if result in SKIPPED:
            return "skipped", result, SKIPPED[result]
        return "failed", result, reason or "The worker could not do it."

    async def delete(name, job):
        return told(*await delete_event(state, name), "deleted")

    async def restore(name, job):
        return told(*await restore_event(state, name), "restored")

    async def purge(name, job):
        return told(*await purge_event(state, name), "removed")

    async def judge(name, job):
        if job.done == 0:
            state.unanswered = 0
        if state.unanswered >= VERDICT_GIVE_UP:
            job.stopped = "The model is not answering. The remaining events were left as they are."
            return "skipped", "not_asked", "the model is not answering"
        result = await judge_event(state, name, bool(job.options.get("force", True)))
        if result in ("ruled", "judged", "unchanged"):
            return "ok", result, None
        if result == "no_verdict":
            return "failed", result, "The model gave no verdict."
        return told(result, None, "")

    async def right(name, job):
        return told(await mark_right(state, name), None, "marked")

    return {"delete": delete, "restore": restore, "purge": purge, "judge": judge, "right": right}


def build_app(state: State):
    from fastapi import Body, FastAPI, HTTPException, Request
    from fastapi.responses import FileResponse, Response

    app = FastAPI(title="HavenCore camera", version=__version__)

    share = state.share

    def shared(function, timeout=5.0):
        """Share I/O for a request: a quick answer or 503, never a hang."""
        try:
            return share.call(function, timeout)
        except Unavailable:
            raise HTTPException(503, "The recordings share is unavailable") from None
        except FileNotFoundError:
            raise HTTPException(404) from None
        except OSError:
            raise HTTPException(503, "The recordings share returned an error") from None

    def local(path: Path) -> bool:
        return EVENTS in path.parents

    def folder(event: str) -> Path:
        """The event's folder, on the local disk or on the share."""
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        path = EVENTS / event
        if (path / "event.json").is_file():
            return path
        if share and share.has(event):
            path = share.events / event
            if shared((path / "event.json").is_file):
                return path
        raise HTTPException(404)

    def present(path: Path) -> bool:
        return path.is_file() if local(path) else shared(path.is_file)

    def is_dir(path: Path) -> bool:
        return path.is_dir() if local(path) else shared(path.is_dir)

    def read(path: Path) -> bytes:
        return path.read_bytes() if local(path) else shared(path.read_bytes, 15)

    def send(path: Path, media_type: str):
        if not present(path):
            raise HTTPException(404)
        return FileResponse(path, media_type=media_type)

    small = {}  # local event -> (its report's time and size, its `thumbs`)

    def pictured(event: str):
        """(folder, `thumbs`) of one event, without asking the share.

        A local event's report says which small pictures it has. For an
        archived event its list row does, so a request that only checks a
        version is answered while the share is away.
        """
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        path = EVENTS / event
        try:
            stat = (path / "event.json").stat()
        except OSError:
            small.pop(event, None)
            if not (share and share.has(event)):
                raise HTTPException(404) from None
            try:
                return share.events / event, share.row(event).get("thumbs")
            except (OSError, ValueError):
                return share.events / event, None
        key = (stat.st_mtime_ns, stat.st_size)
        if small.get(event, (None,))[0] != key:
            try:
                found = json.loads((path / "event.json").read_text()).get("thumbs")
            except (OSError, ValueError):
                found = None
            if len(small) >= 2000:
                small.clear()
            small[event] = (key, found)
        return path, small[event][1]

    def fetch(path: Path) -> bytes:
        """One small file, or 404. Never a hang on the share."""
        try:
            return read(path)
        except FileNotFoundError:
            raise HTTPException(404) from None

    @app.get("/health")
    def health():
        return state.snapshot()

    if state.index is None:
        state.index = listing.Index(EVENTS, share, state.camera_names, log)
    index = state.index
    if state.trash is None:
        state.trash = Trash(MEDIA, EVENTS, share, TRASH_HOURS, log)
    trash = state.trash

    @app.get("/events")
    def events(limit: int = 100):
        """The newest events, newest first, at most 500: the list before paging."""
        return index.newest(limit)

    def asked(request: Request) -> listing.Filter:
        return listing.Filter(dict(request.query_params))

    @app.get("/events/page")
    def page(request: Request, before: str = "", limit: int = listing.PAGE, days: bool = False,
             ids: str = "", counts: bool = False):
        """One page of the list, newest first, with the page's own filters.

        `before` is the `next` of the page before. `days=1` lets a page run
        on to the end of its last day. `ids` asks for those events
        whatever the filters say. `counts=1` adds what `/events/counts` says.
        """
        filters = asked(request)
        if before and not EVENT_ID.match(before):
            raise HTTPException(422, "before is an event id")
        wanted = [name for name in ids.split(",") if EVENT_ID.match(name)] if ids else None
        found = index.page(filters, before, limit, days, wanted)
        if counts:
            found["counts"] = index.counts(filters)
        return found

    @app.get("/events/counts")
    def counted(request: Request):
        """The count beside every filter choice, per day, and the totals."""
        return index.counts(asked(request))

    @app.get("/events/changes")
    def changed(request: Request, since: str = "", oldest: str = ""):
        """The rows that changed since a token, for a page that already has the list.

        Nothing changed answers with the token and the total alone. `reset`
        says the token is too old: read the list again.
        """
        filters = asked(request)
        found = index.changes(since, filters, oldest if EVENT_ID.match(oldest) else "")
        if "changed" in found:
            found["counts"] = index.counts(filters)
        return found

    def chosen_events(body: dict) -> list:
        """The events a request body names: `ids`, or `filter` less `except`."""
        ids, without = body.get("ids"), body.get("except") or []
        if ids is not None and (not isinstance(ids, list) or len(ids) > 20000):
            raise HTTPException(422, "ids is a list of event ids")
        if not isinstance(without, list) or len(without) > 20000:
            raise HTTPException(422, "except is a list of event ids")
        if ids is None and not isinstance(body.get("filter"), dict):
            raise HTTPException(422, "Send ids, or filter with what to leave out in except")
        if ids is None:
            # A filter that is not understood word for word selects nothing.
            wrong = listing.Filter.problems(body["filter"])
            if wrong:
                raise HTTPException(422, "; ".join(wrong))
        wanted = None if ids is None else [name for name in ids if isinstance(name, str)]
        return index.ids(listing.Filter(body.get("filter")), wanted, [n for n in without if isinstance(n, str)])

    @app.post("/events/selection")
    def selection(body: dict = Body(...)):
        """What a selection holds: `ids`, or `filter` less `except`. Changes nothing.

        The answer counts what an action would meet: the bytes, the
        verdicts, people, and what is being recorded or on a share that is
        away. `list=true` adds the ids, newest first.
        """
        names = chosen_events(body)
        found = index.selection(names)
        if body.get("list"):
            found["ids"] = names
        return found

    @app.get("/events/{event}")
    def detail(event: str):
        path = folder(event)
        data = json.loads(read(path / "event.json"))
        data["has_video"] = present(path / "play.mp4")
        data["stored"] = "local" if local(path) else "share"
        # The owner's level stands where one was given, the verdict's beside it.
        level = verdict.shown(data)
        if level is not None or "verdict" in data:
            data["verdict"] = level
        return data

    @app.get("/events/{event}/thumb.jpg")
    def thumb(event: str, request: Request, kind: str = "", size: int = 1, v: str = ""):
        """One picture of an event.

        `kind=subject` is the 16:9 crop around the subject that matters and
        `kind=wide` the whole view, each at `size` 1 or 2 (see ``thumbs``).
        An event with no subject picture answers `subject` with its wide
        one. Without `kind`, or before the small pictures exist, this is
        the first picture as it was saved, large.

        Every answer has an ETag and a matching If-None-Match gets 304.
        With `v` set to the version in the event's row the picture may be
        cached for good: a changed picture has another version.
        """
        if kind not in ("", *thumbs.KINDS) or size not in thumbs.WIDE_WIDTHS:
            raise HTTPException(422, "kind is subject or wide and size is 1 or 2")
        asked = request.headers.get("if-none-match")
        path, stored = pictured(event)
        found = thumbs.served(stored, kind, size) if kind else None
        if found:
            name, etag = found
            headers = {"ETag": etag, "Cache-Control": thumbs.cache_control(stored, v)}
            if thumbs.not_modified(asked, etag):
                return Response(status_code=304, headers=headers)
            try:
                return Response(fetch(path / thumbs.FOLDER / name), media_type="image/jpeg", headers=headers)
            except HTTPException as error:
                if error.status_code != 404:
                    raise
        # The first picture, as saved when the event opened.
        path = path / "thumb.jpg"
        try:
            stat = path.stat() if local(path) else shared(path.stat)
        except FileNotFoundError:
            raise HTTPException(404) from None
        etag = f'"{stat.st_mtime_ns:x}-{stat.st_size:x}"'
        headers = {"ETag": etag, "Cache-Control": thumbs.CACHE_CHECK}
        if thumbs.not_modified(asked, etag):
            return Response(status_code=304, headers=headers)
        return Response(fetch(path), media_type="image/jpeg", headers=headers)

    @app.get("/events/{event}/video.mp4")
    def video(event: str):
        return send(folder(event) / "play.mp4", "video/mp4")

    watching = asyncio.Lock()

    @app.get("/events/{event}/watch.mp4")
    async def small_video(event: str, frames: int = watch.FRAMES):
        """A small copy of the playback video for a model to watch (see ``watch``).

        Made for this request, one at a time, and not stored.
        """

        def load():
            path = folder(event) / "play.mp4"
            if not present(path):
                raise HTTPException(404, "This event has no video")
            # Off the share first: a slow decode there would count as the
            # share not answering.
            return path.read_bytes() if local(path) else shared(path.read_bytes, 30)

        async with watching:
            video = await asyncio.to_thread(load)
            try:
                small, count, length = await asyncio.to_thread(watch.copy, video, frames)
            except (ValueError, IndexError, OSError):
                raise HTTPException(422, "This event's video could not be read") from None
        headers = {"X-Frames": str(count), "X-Seconds": f"{length:.1f}", "Cache-Control": "no-store"}
        return Response(small, media_type="video/mp4", headers=headers)

    @app.get("/events/{event}/clear/{index}.mp4")
    def original(event: str, index: int):
        return send(folder(event) / "clear" / f"{index}.mp4", "video/mp4")

    @app.get("/events/{event}/faces/{name}.jpg")
    def face(event: str, name: str):
        if not re.fullmatch(r"[a-z0-9]{1,16}", name):
            raise HTTPException(404)
        return send(folder(event) / "faces" / f"{name}.jpg", "image/jpeg")

    @app.post("/events/{event}/faces/{name}/enrol")
    async def enrol(event: str, name: str, person: str = "", check: bool = False):
        """Add a saved face to an enrolled person's gallery, then re-analyse.

        With `check=true` and no person, only the quality checks run.
        """
        if not re.fullmatch(r"[a-z0-9]{1,16}", name):
            raise HTTPException(404)
        if person:
            try:
                person = str(uuid.UUID(person))
            except ValueError:
                raise HTTPException(422, "person must be an enrolled person's id") from None
        if not person and not check:
            raise HTTPException(422, "Choose a person first")
        if not FACE_URL:
            raise HTTPException(503, "Face service is not configured")
        if state.job == event:
            raise HTTPException(409, "This event is being analysed. Try again when it finishes.")

        def saved():
            """The face's box and head region, from the local disk or the share."""
            path = folder(event)
            tracks = (json.loads(read(path / "event.json")).get("analysis") or {}).get("tracks", [])
            entry = next(
                (f for t in tracks for f in t.get("faces") or () if f.get("file") == name), None
            )
            if entry is None:
                raise HTTPException(404, "No such face picture")
            region = path / "faces" / f"{name}.region.jpg"
            if "box" not in entry or not present(region):
                raise HTTPException(
                    409, "This picture was saved before naming was supported. Re-analyse the event first."
                )
            return entry, read(region)

        entry, jpeg = await asyncio.to_thread(saved)
        # The face service decides. Its limits for a view a person confirmed
        # are looser than the ones used to rank views during analysis.
        status, reply = await asyncio.to_thread(
            face_enrol, jpeg, entry["box"], None if check else person
        )
        if status >= 400:
            raise HTTPException(status, reply.get("detail"))
        if reply.get("stored"):
            log("face named", event, name)
            await state.jobs.put(event)
            reply["reanalysing"] = True
        return reply

    STATUS = {"missing": 404, "recording": 409, "busy": 409, "exists": 409, "unavailable": 503, "failed": 500}

    def refused(result, reason):
        return HTTPException(STATUS.get(result, 500), reason or "No such event")

    @app.delete("/events/{event}")
    async def delete(event: str):
        """Move one event to Recently deleted. It can be brought back for CAMERA_TRASH_HOURS."""
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        result, reason = await delete_event(state, event)
        if result != "deleted":
            raise refused(result, reason)
        kept = trash.shown(event)
        return {"deleted": event, "trashed": kept is not None, "purge_at": kept["purge_at"] if kept else None}

    @app.get("/trash")
    def trashed():
        """Recently deleted: the events that can still be brought back, the last deleted first."""
        return {**trash.state(), "rows": trash.rows()}

    @app.get("/trash/{event}")
    def trashed_one(event: str):
        found = trash.shown(event) if EVENT_ID.match(event) else None
        if found is None:
            raise HTTPException(404, "Not in Recently deleted")
        return found

    @app.post("/trash/{event}/restore")
    async def restore(event: str):
        """Bring one event back to where it was."""
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        result, reason = await restore_event(state, event)
        if result != "restored":
            raise refused(result, reason or "Not in Recently deleted")
        return {"restored": event}

    @app.delete("/trash/{event}")
    async def purge(event: str):
        """Remove one deleted event for good, now."""
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        result, reason = await purge_event(state, event)
        if result != "removed":
            raise refused(result, reason or "Not in Recently deleted")
        return {"removed": event}

    @app.post("/jobs")
    async def start_job(body: dict = Body(...)):  # async: it wakes the job runner, on its loop
        """Start a job over many events. It goes on when the page is closed.

        `action` is delete, judge or right over stored events (`ids`, or
        `filter` less `except`), or restore or purge over Recently deleted
        (`ids`, `job` for what a delete job moved there, or `all`).
        `GET /jobs/<id>` follows it and `POST /jobs/<id>/stop` ends it.
        """
        action = body.get("action")
        if action in ("delete", "judge", "right"):
            if action == "judge":
                judging_on()
            names = await asyncio.to_thread(chosen_events, body)
            about = {"selection": "ids" if body.get("ids") is not None else "filter"}
        elif action in ("restore", "purge"):
            kept = trash.names()
            if body.get("all") is True:
                names, about = kept, {"selection": "all"}
            elif isinstance(body.get("job"), str):
                source = state.bulk.get(body["job"])
                if source is None or source.action != "delete":
                    raise HTTPException(404, "No such delete job")
                wanted = set(source.touched)
                names, about = [n for n in kept if n in wanted], {"selection": "job", "of": source.id}
            elif isinstance(body.get("ids"), list) and len(body["ids"]) <= 20000:
                wanted = {n for n in body["ids"] if isinstance(n, str)}
                names, about = [n for n in kept if n in wanted], {"selection": "ids"}
            else:
                raise HTTPException(422, "Send ids, job or all")
        else:
            raise HTTPException(422, "action is delete, restore, purge, judge or right")
        try:
            job = state.bulk.submit(action, names, {"force": body.get("force", True) is not False}, about)
        except bulk.Full as error:
            raise HTTPException(409, str(error)) from None
        return job.shown()

    @app.get("/jobs")
    async def jobs_state():
        return {**state.bulk.state(), "jobs": state.bulk.listed()}

    @app.get("/jobs/{job}")
    async def job_state(job: str):
        found = state.bulk.get(job)
        if found is None:
            raise HTTPException(404, "No such job. Jobs are forgotten when the worker restarts.")
        return found.shown()

    @app.post("/jobs/{job}/stop")
    async def stop_job(job: str):
        found = state.bulk.stop(job)
        if found is None:
            raise HTTPException(404, "No such job")
        return found.shown()

    @app.post("/events/{event}/analyse")
    async def analyse(event: str):
        if not await asyncio.to_thread(lambda: is_dir(folder(event) / "clear")):
            raise HTTPException(409, "No Clear video is stored for this event")
        await state.jobs.put(event)
        return {"queued": event}

    def chosen(camera: str) -> Cam:
        """The named camera, or the first one."""
        cam = state.cams.get(camera) if camera else next(iter(state.cams.values()), None)
        if cam is None:
            raise HTTPException(404, "No such camera")
        return cam

    @app.post("/record")
    def record(seconds: int = 15, camera: str = ""):
        """Record now, with the usual pre-roll, without waiting for a sensor."""
        cam = chosen(camera)
        cam.manual_until = millis() + max(1, min(seconds, 120)) * 1000
        return {"camera": cam.id, "recording_s": max(1, min(seconds, 120))}

    @app.get("/live.jpg")
    def live(request: Request, camera: str = "", boxes: bool = True):
        latest = chosen(camera).latest
        if latest is None:
            raise HTTPException(503, "no picture yet")
        width, height, rgb, found, when = latest
        # The same picture as last time answers 304 with no body. A page
        # that sends If-None-Match then pays only for new pictures.
        etag = f'"{int(when * 1000):x}-{int(boxes)}"'
        age = {"Cache-Control": "no-store", "X-Frame-Age-Ms": str(int((time.time() - when) * 1000))}
        if thumbs.not_modified(request.headers.get("if-none-match"), etag):
            return Response(status_code=304, headers={**age, "ETag": etag})
        image = Image.frombytes("RGB", (width, height), rgb)
        if boxes and found:
            draw = ImageDraw.Draw(image)
            for label, (x, y, u, v), confirmed in found:
                draw.rectangle(
                    (x * width, y * height, u * width, v * height),
                    outline=COLORS.get(label, "#ffffff"),
                    width=3 if confirmed else 1,
                )
        out = io.BytesIO()
        image.save(out, "JPEG", quality=80)
        return Response(out.getvalue(), media_type="image/jpeg", headers={**age, "ETag": etag})

    async def offered():
        """Camera devices in Home Assistant, each with the camera it already is here."""
        if state.feed is None:
            raise HTTPException(503, "Home Assistant is not configured for the camera worker")
        try:
            found = await state.feed.registry()
        except (ConnectionError, asyncio.TimeoutError, RuntimeError):
            raise HTTPException(503, "Home Assistant is not answering") from None
        for device in found:
            device["added"] = next(
                (
                    cam.id
                    for cam in state.cams.values()
                    if cam.row.get("device") == device["device"]
                    or (device["address"] and cam.row["address"] == device["address"])
                ),
                None,
            )
        return found

    @app.get("/cameras")
    def cameras():
        return {
            "cameras": [cam.snapshot() for cam in state.cams.values()],
            "home_assistant": state.ha_state(),
        }

    @app.get("/cameras/available")
    async def available():
        return [{k: v for k, v in d.items() if k != "address"} for d in await offered()]

    @app.post("/cameras")
    async def add(device: str):
        """Add a camera by its Home Assistant device. Its sensors come with it."""
        found = next((d for d in await offered() if d["device"] == device), None)
        if found is None:
            raise HTTPException(404, "Home Assistant has no such camera")
        if found["added"]:
            raise HTTPException(409, "This camera is already added")
        if not found["usable"]:
            raise HTTPException(422, found["reason"])
        name = slug(found["name"])
        camera = next(
            c for c in (name, *(f"{name[:45]}_{n}" for n in range(2, 99))) if c not in state.cams
        )
        if not LOGIN.is_file():
            raise HTTPException(503, "No camera login is saved. Run scripts/cam on the host first.")
        if not await reachable(camera, found["address"]):
            raise HTTPException(
                422,
                "The saved camera login could not open this camera's Clear and Fluent streams. "
                "The cameras share the login saved by scripts/cam.",
            )
        row = {k: found[k] for k in ("device", "name", "model", "address", "sensors", "extra")}
        cam = state.start({"id": camera, **row})
        state.save()
        log("camera added", camera)
        return cam.snapshot()

    @app.delete("/cameras/{camera}")
    async def remove(camera: str):
        """Stop watching a camera. Its events stay."""
        if camera not in state.cams:
            raise HTTPException(404, "No such camera")
        await state.stop(camera)
        state.save()
        log("camera removed", camera)
        return {"removed": camera}

    def known(camera: str) -> str:
        """A camera that is watched, has shapes or has events."""
        if not zones.CAMERA_ID.match(camera) or not (
            camera in state.cams or camera in zones.read_all(MEDIA) or events_of(state, camera)
        ):
            raise HTTPException(404, "No such camera")
        return camera

    def vocabulary() -> dict:
        """What a shape can be, and each kind's sentence as a verdict is told
        it: the Zones page shows these and keeps no wording of its own."""
        return {"kinds": zones.KINDS, "line_kinds": zones.LINE_KINDS, "words": verdict.wording()}

    @app.get("/cameras/{camera}/zones")
    def shapes(camera: str):
        """The areas and lines drawn on this camera's picture, in 0..1 coordinates."""
        found = zones.load(MEDIA, known(camera))
        return {**found, **vocabulary(), "events": len(events_of(state, camera))}

    @app.put("/cameras/{camera}/zones")
    def draw(camera: str, body: dict = Body(...)):
        """Replace this camera's shapes. `revision`, when sent, must be the stored one."""
        known(camera)
        expected = body.get("revision")
        if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int)):
            raise HTTPException(422, "revision must be a whole number")
        try:
            found = zones.save(MEDIA, camera, body, expected)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except LookupError:
            raise HTTPException(
                409, "These shapes were changed elsewhere. Reload them before saving."
            ) from None
        log("zones saved", camera, "revision", found["revision"],
            f"{len(found['areas'])} areas, {len(found['lines'])} lines")
        return {**found, **vocabulary(), "events": len(events_of(state, camera))}

    @app.post("/events/{event}/retag")
    async def retag(event: str):
        """Re-apply the camera's current shapes to one event. No video is read."""
        await asyncio.to_thread(folder, event)
        result = await retag_event(state, event)
        if result == "unavailable":
            raise HTTPException(503, "The recordings share is unavailable")
        if result in ("missing", "failed"):
            raise HTTPException(404 if result == "missing" else 500, f"Re-tag {result}")
        return {"event": event, "result": result}

    @app.post("/cameras/{camera}/retag")
    async def retag_all(camera: str):
        """Start re-tagging every event of this camera. `GET /retag` follows it."""
        known(camera)
        if state.retag.get("running"):
            raise HTTPException(409, "A re-tag is already running")
        names = events_of(state, camera)
        state.retag = {
            "running": True,
            "camera": camera,
            "revision": zones.load(MEDIA, camera)["revision"],
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "total": len(names),
            "done": 0,
            "seconds": 0.0,
        }
        task = asyncio.create_task(retag_camera(state, camera, names))
        state.tasks.add(task)
        task.add_done_callback(state.tasks.discard)
        return state.retag

    @app.get("/retag")
    def retag_state():
        return state.retag

    @app.post("/events/{event}/thumbs")
    async def picture_one(event: str, force: bool = False):
        """Make one event's small pictures again if they are out of date.

        The stored video is only read. `force` draws them again even when
        the report asks for the same pictures.
        """
        await asyncio.to_thread(folder, event)
        result = await picture_event(state, event, force)
        if result == "unavailable":
            raise HTTPException(503, "The recordings share is unavailable")
        if result == "busy":
            raise HTTPException(409, "This event is busy. Try again shortly.")
        if result in ("missing", "failed"):
            raise HTTPException(404 if result == "missing" else 500, f"Small pictures {result}")
        return {"event": event, "result": result}

    @app.post("/thumbs")
    async def picture_all(camera: str = "", force: bool = False):
        """Start making the small pictures of every stored event, or of one camera's.

        Events that already have the pictures their report asks for are
        left alone, so this can be run again at any time. `GET /thumbs`
        follows it.
        """
        if camera:
            known(camera)
        if state.picturing.get("running"):
            raise HTTPException(409, "Small pictures are already being made")
        if camera:
            names = events_of(state, camera)
        else:
            here = {p.name for p in EVENTS.iterdir()} if EVENTS.exists() else set()
            names = sorted(n for n in here | set(share.names() if share else ()) if EVENT_ID.match(n))
        state.picturing = {
            "running": True,
            "camera": camera or None,
            "force": force,
            "version": thumbs.VERSION,
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "total": len(names),
            "done": 0,
            "seconds": 0.0,
        }
        task = asyncio.create_task(picture_many(state, names, force))
        state.tasks.add(task)
        task.add_done_callback(state.tasks.discard)
        return state.picturing

    @app.get("/thumbs")
    def picturing_state():
        return state.picturing

    def judging_on():
        if not VERDICT:
            raise HTTPException(409, "Verdicts are turned off (CAMERA_VERDICT)")

    @app.post("/events/{event}/verdict")
    async def judge_one(event: str, force: bool = False, dry: bool = False, lessons: bool = True):
        """Judge one event again from its stored report. No video is read.

        Without `force` an event whose facts and notes are unchanged keeps
        its verdict and the model is not asked. The owner's answer to "it
        should have been" is never changed by this: the new verdict stands
        beside it.

        `dry=true` stores nothing and answers with the verdict the event
        would get now (`verdict`), the stored one (`stored`) and the lines
        about the owner's corrections the model read (`told`). With
        `lessons=false` those corrections are left out.
        """
        judging_on()
        await asyncio.to_thread(folder, event)
        if dry:
            found = await try_event(state, event, lessons)
            if found == "unavailable":
                raise HTTPException(503, "The recordings share is unavailable")
            if found == "busy":
                raise HTTPException(409, in_use(state, event) or "This event is busy. Try again shortly.")
            if isinstance(found, str):
                raise HTTPException(404 if found == "missing" else 500, f"Verdict {found}")
            return found
        result = await judge_event(state, event, force)
        if result == "unavailable":
            raise HTTPException(503, "The recordings share is unavailable")
        if result in ("missing", "failed"):
            raise HTTPException(404 if result == "missing" else 500, f"Verdict {result}")
        return {"event": event, "result": result}

    def judge_all(camera: str | None, force: bool):
        judging_on()
        if state.judging.get("running"):
            raise HTTPException(409, "Events are already being judged")
        if camera is None:
            here = {p.name for p in EVENTS.iterdir()} if EVENTS.exists() else set()
            names = sorted(n for n in here | set(share.names() if share else ()) if EVENT_ID.match(n))
        else:
            names = events_of(state, camera)
        state.judging = {
            "running": True,
            "camera": camera,
            "force": force,
            "notes_revision": verdict.load_notes(MEDIA)["revision"],
            "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "total": len(names),
            "done": 0,
            "seconds": 0.0,
        }
        task = asyncio.create_task(judge_many(state, names, force))
        state.tasks.add(task)
        task.add_done_callback(state.tasks.discard)
        return state.judging

    @app.post("/cameras/{camera}/verdict")
    async def judge_camera(camera: str, force: bool = False):
        """Start judging every event of this camera again. `GET /verdict` follows it."""
        return judge_all(known(camera), force)

    @app.post("/verdict")
    async def judge_everything(force: bool = False):
        """Start judging every stored event again. `GET /verdict` follows it."""
        return judge_all(None, force)

    @app.get("/verdict")
    def judging_state():
        return state.judging

    def shown_notes(found: dict) -> dict:
        return {
            **found,
            "max": verdict.MAX_NOTES,
            "enabled": VERDICT,
            "camera_ids": sorted(set(state.cams) | set(found["cameras"])),
        }

    @app.get("/notes")
    def notes():
        """The owner's household notes: what is normal here, in plain text."""
        return shown_notes(verdict.load_notes(MEDIA))

    @app.put("/notes")
    def write_notes(body: dict = Body(...)):
        """Replace the notes. `revision`, when sent, must be the stored one."""
        expected = body.get("revision")
        if expected is not None and (isinstance(expected, bool) or not isinstance(expected, int)):
            raise HTTPException(422, "revision must be a whole number")
        try:
            found = verdict.save_notes(MEDIA, body, expected)
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        except LookupError:
            raise HTTPException(
                409, "The notes were changed elsewhere. Reload them before saving."
            ) from None
        log("household notes saved, revision", found["revision"])
        return shown_notes(found)

    def editable(event: str):
        """Refuse a change to an event that is in use: 409 with the reason.

        An event in Recently deleted answers 404 here as on every route.
        """
        if not EVENT_ID.match(event):
            raise HTTPException(404)
        reason = in_use(state, event)
        if reason:
            raise HTTPException(409, reason)

    def edited(result, what: str):
        """The answer of ``correct_event``, or the refusal it stands for."""
        if result == "unavailable":
            raise HTTPException(503, "The recordings share is unavailable")
        if result == "busy":
            raise HTTPException(409, "This event is busy. Try again shortly.")
        if result in ("missing", "failed"):
            raise HTTPException(404 if result == "missing" else 500, f"{what} {result}")
        return result

    @app.put("/events/{event}/feedback")
    async def feedback(event: str, body: dict = Body(...)):
        """Store the owner's "was this right?" on the event, whole.

        With `"right": false`, `should` says what the level should have
        been (none, notable or concern): the event's rows and pages then
        show that level as the owner's, with the verdict's beside it. The
        stored verdict is not touched and nothing is judged again. `right`
        null with an empty note removes the answer.
        """
        editable(event)
        await asyncio.to_thread(folder, event)
        right, note, should = body.get("right"), body.get("note"), body.get("should")

        def work(directory):
            path = directory / "event.json"
            data = json.loads(path.read_text())
            if right is None and not note:
                if "feedback" not in data:
                    return (None, verdict.brief(data.get("verdict"))), False
                data.pop("feedback")
            else:
                data["feedback"] = verdict.feedback(data, right, note, should)
            write_json(path, data)
            return (data.get("feedback"), verdict.brief(data.get("verdict"), data.get("feedback"))), True

        try:
            verdict.feedback({}, right, note, should)  # check before touching the event
        except ValueError as error:
            raise HTTPException(422, str(error)) from None
        said, level = edited(await correct_event(state, event, work), "Feedback")
        if (said or {}).get("should"):
            log("corrected", event, "should")
        return {"event": event, "feedback": said, "verdict": level}

    async def say(event: str, subject: str, what: str, body):
        """Store or remove (`body` None) one correction on a subject. See ``corrections``."""
        editable(event)
        if not re.fullmatch(corrections.SUBJECT_ID, subject):
            raise HTTPException(404, "No such subject")
        await asyncio.to_thread(folder, event)

        def work(directory):
            path = directory / "event.json"
            data = json.loads(path.read_text())
            if data.get("state") not in FINAL:
                return ("busy", None), False
            try:
                if body is None:
                    if not corrections.unsay(data, what, subject):
                        return ("nothing", None), False
                    entry = None
                elif what == "identity":
                    entry = corrections.say_identity(data, subject, body)
                else:
                    entry = corrections.say_species(data, subject, body)
            except LookupError:
                return ("no_subject", None), False
            except ValueError as error:
                return ("invalid", str(error)), False
            write_json(path, data)
            rows = (data.get("analysis") or {}).get("subjects")
            if rows is None:
                rows = (data.get("analysis") or {}).get("tracks") or []
            row = next((r for r in rows if r.get("id") == subject), None) or {}
            linked = [row[key]["event"] for key in ("continues_from", "continues_in") if (row.get(key) or {}).get("event")]
            found = {
                "event": event,
                "subject": subject,
                "correction": corrections.shown(entry) if entry else None,
                "corrected": row.get("corrected") or None,
                "should": corrections.should_of(data),
            }
            return ("done", (found, linked)), True

        result, found = edited(await correct_event(state, event, work), "Correction")
        if result == "busy":
            raise HTTPException(409, "This event has not been analysed yet. Try again when it has finished.")
        if result == "nothing":
            raise HTTPException(404, "There is no such correction on this event")
        if result == "no_subject":
            raise HTTPException(404, "No such subject in this event")
        if result == "invalid":
            raise HTTPException(422, found)
        found, linked = found
        log("corrected" if body is not None else "correction removed", event, what)
        # Who somebody is and what an animal is are facts a verdict rests
        # on: judge again, unless the owner already said what the level
        # should be. What the linked events carry is settled either way.
        found["judging"] = bool(VERDICT) and not found["should"]
        if found["judging"]:
            state.wants_verdict(event)
        else:
            # A verdict is followed by the small pictures. Without one they
            # are looked at here, so their label follows the correction.
            async def pictured():
                try:
                    await picture_event(state, event)
                except Exception as error:  # noqa: BLE001 - a picture never costs a correction
                    log("small pictures failed", event, type(error).__name__)

            task = asyncio.create_task(pictured())
            state.tasks.add(task)
            task.add_done_callback(state.tasks.discard)
        for other in linked:
            state.wants_verdict(other)
        return found

    @app.post("/events/{event}/subjects/{subject}/identity")
    async def identity(event: str, subject: str, body: dict = Body(...)):
        """ "Yes, this is NAME" (`{"confirm": true}`) or "Not NAME" (`{"name": null}`)
        for the name this person shows, recognised or carried over.

        Only this event's report changes. No face is enrolled and the face
        service is not asked: "Who is this?" teaches recognition.
        """
        return await say(event, subject, "identity", body)

    @app.delete("/events/{event}/subjects/{subject}/identity")
    async def identity_removed(event: str, subject: str):
        """Remove the owner's word on who this person is."""
        return await say(event, subject, "identity", None)

    @app.put("/events/{event}/subjects/{subject}/species")
    async def species_said(event: str, subject: str, body: dict = Body(...)):
        """ "Not a cat": `{"wrong": true}`, with `"species"` when the owner knows
        what it was (one of `animals` in `/health`, or "none" for not an animal)."""
        return await say(event, subject, "species", body)

    @app.delete("/events/{event}/subjects/{subject}/species")
    async def species_removed(event: str, subject: str):
        """Remove the owner's word on what this animal is."""
        return await say(event, subject, "species", None)

    hearing.routes(app, state.sound)
    return app


async def main():
    import uvicorn

    EVENTS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(STAGING, ignore_errors=True)
    state = State()
    if ARCHIVE:
        state.share = Archive(ARCHIVE, MEDIA / "archived", ARCHIVE_MAX_GB * 2**30, log)
    # Built from the local disk alone, so a share that is away cannot delay the start.
    state.trash = Trash(MEDIA, EVENTS, state.share, TRASH_HOURS, log)
    state.index = listing.Index(EVENTS, state.share, state.camera_names, log)
    state.index.refresh(True)
    log("event index", state.index.state(), "recently deleted", state.trash.state())
    if HA_URL and HA_TOKEN:
        state.feed = Feed(HA_URL, HA_TOKEN, log)
    else:
        log("Home Assistant is not configured: the Fluent detector is the trigger")
    for row in read_cameras():
        state.start(row)
    if not state.cams:
        log("no camera: run scripts/cam on the host, then restart")
    server = uvicorn.Server(
        uvicorn.Config(build_app(state), host="0.0.0.0", port=PORT, log_level="warning")
    )
    tasks = [
        asyncio.create_task(server.serve()),
        asyncio.create_task(analyse_forever(state)),
        asyncio.create_task(state.bulk.forever()),
        asyncio.create_task(trash_forever(state)),
    ]
    if state.feed:
        tasks += [asyncio.create_task(state.feed.run()), asyncio.create_task(sync_forever(state))]
    if state.share:
        tasks.append(asyncio.create_task(archive_forever(state)))
    if VERDICT:
        tasks.append(asyncio.create_task(verdict_forever(state)))
    log(f"camera worker {__version__} on port {PORT}, {len(state.cams)} cameras")
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in [*tasks, *(cam.task for cam in state.cams.values())]:
        task.cancel()
    await asyncio.gather(
        *tasks, *(cam.task for cam in state.cams.values()), return_exceptions=True
    )


if __name__ == "__main__":
    asyncio.run(main())
