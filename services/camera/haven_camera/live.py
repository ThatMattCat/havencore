"""Always-on camera worker.

Fluent drives detection. Clear is kept in RAM and saved around each event,
then analysed afterwards by ``live_post``. Events are plain directories:

    /media/events/<id>/event.json   Fluent report, then the Clear analysis
    /media/events/<id>/thumb.jpg    Fluent frame at the trigger
    /media/events/<id>/clear/*.mp4  original Clear packets
    /media/events/<id>/play.mp4     browser-friendly copy of Clear

An event whose analysis finds nothing moving keeps only event.json and
thumb.jpg (state "empty") unless CAMERA_KEEP_EMPTY=1.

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

from . import __version__
from .archive import FINAL, Archive, Unavailable, detached, summary, tree
from .cpu import CpuDetector
from .detection import SCAN_MS, Scanner, StaleFrame
from .ingest import Supervisor
from .recording import RecordingLimits
from .settings import FRAME_MAX_AGE_MS, Inventory, Settings, resolve
from .settings_io import load
from .tracking import Tracker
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
QUIET_MS = int(os.environ.get("CAMERA_QUIET_MS", "20000"))
MAX_EVENT_MS = int(os.environ.get("CAMERA_MAX_EVENT_MS", "300000"))
EVENTS = MEDIA / "events"
STAGING = MEDIA / "staging"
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


def endpoints(directory: Path):
    """Write the two Reolink RTSP addresses to RAM from the saved login."""
    address, user, password = json.loads(LOGIN.read_text())
    auth = f"{quote(user, safe='')}:{quote(password, safe='')}"
    for role in ("sub", "main"):
        path = directory / role
        path.write_text(f"rtsp://{auth}@{address}:554/Preview_01_{role}")
        path.chmod(0o600)


def inputs(directory: Path, endpoints: Path):
    """The one camera in the settings and its Fluent and Clear streams."""
    settings = load(Settings, directory / "settings.yaml")
    inventory = load(Inventory, directory / "inventory.yaml")
    if len(settings.cameras) != 1:
        raise ValueError("expected one camera")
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
    def __init__(self, state, update, frame, pre_ms):
        stamp = update.source
        self.state = state
        self.camera = state.camera
        self.t0 = stamp.observed_ms - pre_ms
        self.wanted_ms = self.t0
        self.trigger_ms = stamp.observed_ms
        self.last_active = stamp.observed_ms
        when = stamp.observed_at
        if when.tzinfo is None:
            when = when.replace(tzinfo=timezone.utc)
        self.started_at = when
        self.id = f"{when.astimezone().strftime('%Y%m%d-%H%M%S')}-{self.camera}"
        self.dir = EVENTS / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.samples = []
        self.labels = Counter()
        self.rec = None
        self.rec_attempts = 0
        self.rec_error = None
        self.saved = 0
        h = frame.sample.header
        self.fluent_size = [h.width, h.height]
        try:
            Image.frombytes("RGB", (h.width, h.height), frame.sample.data).save(
                self.dir / "thumb.jpg", quality=85
            )
        except Exception:  # noqa: BLE001
            pass
        self.record()
        self.save("recording")

    def record(self):
        if self.rec is not None or self.rec_attempts >= 50:
            return
        # The previous clip's exact end is known once it is sealed.
        if self.state.finishing and millis() - self.trigger_ms < 10000:
            return
        start = clear_start(
            self.state.source, self.camera, self.wanted_ms, self.state.clear_end
        )
        if start is None:
            return
        if start != self.t0:
            for sample in self.samples:
                sample["t"] += self.t0 - start
            self.t0 = start
        self.rec_attempts += 1
        try:
            STAGING.mkdir(parents=True, exist_ok=True)
            self.rec = self.state.source.record(self.camera, STAGING, self.t0, LIMITS)
            self.rec_error = None
        except Exception as error:  # noqa: BLE001 - busy with the previous clip
            self.rec_error = f"{type(error).__name__}: {error}"

    def observe(self, update, active):
        self.record()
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
            self.last_active = stamp.observed_ms
        if millis() - self.saved > 2000:
            self.save("recording")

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
            "fluent": {"size": self.fluent_size, "samples": self.samples},
            **extra,
        }

    def save(self, stage, **extra):
        self.saved = millis()
        write_json(self.dir / "event.json", self.summary(stage, **extra))

    async def finish(self, end_ms, reason):
        """Seal the Clear clip, publish the Fluent report and queue analysis."""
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
                self.state.clear_end = max(self.state.clear_end or 0, rows[-1][2])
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
            await self.state.jobs.put(self.id)
        else:
            if video is not None:
                shutil.rmtree(video.directory, ignore_errors=True)
                extra.setdefault("recording_error", "empty recording")
            self.save("fluent_only", **extra)
        log("event closed", self.id, reason, extra.get("recording_error", "saved"))
        await asyncio.to_thread(prune)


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


def prune():
    """Delete the oldest events once the media folder passes its budget."""
    rows = []
    for path in EVENTS.iterdir() if EVENTS.exists() else ():
        size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
        rows.append((path.name, size, path))
    rows.sort()
    total = sum(r[1] for r in rows)
    while rows and total > MAX_GB * 2**30:
        name, size, path = rows.pop(0)
        shutil.rmtree(path, ignore_errors=True)
        total -= size
        log("pruned", name)


class State:
    def __init__(self):
        self.camera = None
        self.source = None
        self.jobs: asyncio.Queue = asyncio.Queue()
        self.counts = Counter()
        self.started = time.time()
        self.event: Event | None = None
        self.latest = None  # (width, height, rgb, boxes, wall time)
        self.finishing = set()
        self.job = None
        self.health = {}
        self.errors = deque(maxlen=20)
        self.manual_until = 0
        self.clear_end = None  # where the last saved Clear clip stopped
        self.share: Archive | None = None
        self.archiving = None  # event being moved to the share
        self.deleting = set()
        self.archive = {"last_archived_at": None, "last_event": None, "waiting": 0,
                        "local_bytes": None, "last_error": None}

    def busy(self, event: str) -> bool:
        """Is this event recording, queued, under analysis or being deleted?"""
        return (
            (self.event is not None and self.event.id == event)
            or self.job == event
            or event in self.jobs._queue
            or event in self.deleting
        )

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

    def snapshot(self):
        source = self.source
        row = {
            "version": __version__,
            "camera": self.camera,
            "uptime_s": int(time.time() - self.started),
            "healthy": bool(source and source.healthy()),
            "event": self.event.id if self.event else None,
            "analysing": self.job,
            "queued": self.jobs.qsize(),
            "counts": dict(self.counts),
            "errors": list(self.errors),
            "archive": self.archive_state(),
        }
        if source:
            for (camera, role), buffer in source.buffers.items():
                info = {
                    "size": buffer.dimensions,
                    "epoch": buffer.epoch,
                    "counts": dict(buffer.counts),
                }
                if buffer.ring is not None:
                    info["ring"] = {
                        "seconds": round(buffer.ring.span_ms / 1000, 1),
                        "mib": round(buffer.ring.size / 2**20, 1),
                        "packets": len(buffer.ring),
                        "counts": dict(buffer.ring.counts),
                    }
                row[role] = info
        return row


async def capture(state: State):
    """One session: open both feeds and run until the readers fail."""
    with tempfile.TemporaryDirectory(dir="/dev/shm") as tmp:
        endpoints(Path(tmp))
        config, streams = inputs(CONFIG, Path(tmp))
    backend = CpuDetector(MODEL)
    camera = state.camera = config.camera.id
    pre_ms = config.capture.pre_roll_s * 1000
    scanner, tracker = Scanner(config, backend), Tracker(camera)
    counts = state.counts
    last_frame = millis()
    try:
        async with Supervisor(streams) as source:
            state.source = source
            log("readers started for", camera)
            while True:
                now = millis()
                event = state.event
                if event and (
                    now - event.last_active > QUIET_MS
                    or event.last_active - event.trigger_ms > MAX_EVENT_MS
                ):
                    close(state, now, "quiet" if now - event.last_active > QUIET_MS else "max")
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
                state.latest = (
                    header.width,
                    header.height,
                    frame.sample.data,
                    [
                        (a.detection.label, a.detection.box, a.reason == "match")
                        for a in update.associations
                    ],
                    time.time(),
                )
                manual = start < state.manual_until
                if state.event is None and (opening or manual):
                    state.event = Event(state, update, frame, pre_ms)
                    counts["events"] += 1
                    log("event opened", state.event.id)
                elif state.event is not None:
                    state.event.observe(update, active or manual)
                del frame
    finally:
        if state.event:
            close(state, millis(), "stopped")
        scanner.stop()
        tracker.stop()
        state.source = None


def close(state: State, end_ms, reason):
    event, state.event = state.event, None
    if event.rec is not None:
        state.clear_end = max(state.clear_end or 0, end_ms)
    task = asyncio.create_task(event.finish(end_ms, reason))
    state.finishing.add(task)
    task.add_done_callback(state.finishing.discard)


async def capture_forever(state: State):
    while True:
        try:
            await capture(state)
        except asyncio.CancelledError:
            if state.finishing:
                await asyncio.gather(*state.finishing, return_exceptions=True)
            raise
        except Exception as error:  # noqa: BLE001 - messages can hold the address
            where = traceback.extract_tb(error.__traceback__)[-1]
            note = f"{type(error).__name__} at {Path(where.filename).name}:{where.lineno}"
            state.errors.append({"at": datetime.now().isoformat(), "error": note})
            state.counts["restarts"] += 1
            log("capture failed:", note, "- retrying in 5 s")
            await asyncio.sleep(5)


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
            while state.archiving == event:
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
                keep = {state.job, *state.jobs._queue}
                await detached(lambda: share.prune(keep))
        except asyncio.CancelledError:
            raise
        except Exception as error:  # noqa: BLE001
            failed(error)
        await asyncio.sleep(ARCHIVE_EVERY_S)


def build_app(state: State):
    from fastapi import FastAPI, HTTPException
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

    @app.get("/health")
    def health():
        return state.snapshot()

    @app.get("/events")
    def events(limit: int = 100):
        rows = []
        here = {p.name for p in EVENTS.iterdir()} if EVENTS.exists() else set()
        names = sorted(here | set(share.names() if share else ()), reverse=True)
        for name in names[: max(1, min(limit, 500))]:
            data = None
            if name in here:
                try:
                    data = summary(
                        json.loads((EVENTS / name / "event.json").read_text()),
                        (EVENTS / name / "play.mp4").is_file(),
                    )
                    data["stored"] = "local"
                except (OSError, ValueError):
                    pass
            if data is None and share and share.has(name):
                # Archived rows come from the local index, never from the share.
                try:
                    data = share.row(name)
                except (OSError, ValueError):
                    continue
                data["stored"] = "share"
                data["available"] = not share.down
            if data is not None:
                rows.append(data)
        return rows

    @app.get("/events/{event}")
    def detail(event: str):
        path = folder(event)
        data = json.loads(read(path / "event.json"))
        data["has_video"] = present(path / "play.mp4")
        data["stored"] = "local" if local(path) else "share"
        return data

    @app.get("/events/{event}/thumb.jpg")
    def thumb(event: str):
        return send(folder(event) / "thumb.jpg", "image/jpeg")

    @app.get("/events/{event}/video.mp4")
    def video(event: str):
        return send(folder(event) / "play.mp4", "video/mp4")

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

    @app.delete("/events/{event}")
    async def delete(event: str):
        await asyncio.to_thread(folder, event)
        if state.event and state.event.id == event:
            raise HTTPException(409, "event is still recording")
        if state.archiving == event:
            raise HTTPException(409, "This event is being moved to the share. Try again shortly.")
        state.deleting.add(event)  # keeps the archiver away until both copies are gone
        try:
            if share and share.has(event):
                await asyncio.to_thread(shared, lambda: share.remove(event), 60)
            await asyncio.to_thread(shutil.rmtree, EVENTS / event, True)
        finally:
            state.deleting.discard(event)
        return {"deleted": event}

    @app.post("/events/{event}/analyse")
    async def analyse(event: str):
        if not await asyncio.to_thread(lambda: is_dir(folder(event) / "clear")):
            raise HTTPException(409, "No Clear video is stored for this event")
        await state.jobs.put(event)
        return {"queued": event}

    @app.post("/record")
    def record(seconds: int = 15):
        """Record now, with the usual pre-roll, without waiting for motion."""
        state.manual_until = millis() + max(1, min(seconds, 120)) * 1000
        return {"recording_s": max(1, min(seconds, 120))}

    @app.get("/live.jpg")
    def live(boxes: bool = True):
        latest = state.latest
        if latest is None:
            raise HTTPException(503, "no frame yet")
        width, height, rgb, found, when = latest
        image = Image.frombytes("RGB", (width, height), rgb)
        if boxes:
            draw = ImageDraw.Draw(image)
            for label, (x, y, u, v), confirmed in found:
                draw.rectangle(
                    (x * width, y * height, u * width, v * height),
                    outline=COLORS.get(label, "#ffffff"),
                    width=3 if confirmed else 1,
                )
        out = io.BytesIO()
        image.save(out, "JPEG", quality=80)
        return Response(
            out.getvalue(),
            media_type="image/jpeg",
            headers={"Cache-Control": "no-store", "X-Frame-Age-Ms": str(int((time.time() - when) * 1000))},
        )

    return app


async def main():
    import uvicorn

    EVENTS.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(STAGING, ignore_errors=True)
    state = State()
    if ARCHIVE:
        state.share = Archive(ARCHIVE, MEDIA / "archived", ARCHIVE_MAX_GB * 2**30, log)
    server = uvicorn.Server(
        uvicorn.Config(build_app(state), host="0.0.0.0", port=PORT, log_level="warning")
    )
    tasks = [
        asyncio.create_task(server.serve()),
        asyncio.create_task(capture_forever(state)),
        asyncio.create_task(analyse_forever(state)),
    ]
    if state.share:
        tasks.append(asyncio.create_task(archive_forever(state)))
    log(f"camera worker {__version__} on port {PORT}")
    await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


if __name__ == "__main__":
    asyncio.run(main())
