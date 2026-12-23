"""Explicit, time-limited, video-only trial. No database, messaging or media writer."""

import asyncio
import json
import resource
import signal
import sys
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .cpu import CpuDetector
from .detection import Scanner
from .face_views import Calibration
from .ingest import Supervisor
from .legacy import millis
from .settings import Inventory, Settings, resolve
from .settings_cli import Parser
from .settings_io import load
from .shadow import analyze
from .tracking import Tracker
from .video import bind_stream
from .walk import Walk

FIRST_SCAN_MS = 8000


class WindowReport:
    """One anonymous row per segment. Never retain a frame, track or box."""

    def __init__(self, emit):
        self.emit = emit
        self.key = None
        self.number = 0
        self.person_windows = 0
        self.last_matched = None
        self.row = {}

    def finish(self, reason):
        if self.row:
            self.emit({"activity": self.row | {"end": reason}})
            self.row = {}

    def observe(self, activity, update):
        stamp = update.source
        if activity.started_ms is None:
            self.finish("quiet")
            self.key = None
            return
        key = stamp.epoch, activity.started_ms
        if key != self.key:
            self.finish("reset")
            self.number += 1
            self.key = key
        if self.row and self.row["segment"] != activity.segment:
            self.finish("continued")
        if not self.row:
            self.row = {
                "window": self.number,
                "segment": activity.segment,
                "samples": 0,
                "gaps": 0,
                "person_frames": 0,
                "longest_person_run": 0,
            }
            self.run = 0
        row = self.row
        elapsed = stamp.observed_ms - activity.started_ms
        row["elapsed_ms"] = elapsed
        row["samples"] += 1
        row["gaps"] += int(update.coverage == "gap")
        people = [a for a in update.associations if a.detection.label == "person"]
        if people:
            row.setdefault("first_candidate_ms", elapsed)
        if any(a.reason == "match" for a in people):
            if self.last_matched != self.number:
                self.person_windows += 1
                self.last_matched = self.number
            row.setdefault("first_match_ms", elapsed)
            row["last_match_ms"] = elapsed
            row["person_frames"] += 1
            self.run += 1
            row["longest_person_run"] = max(row["longest_person_run"], self.run)
        else:
            self.run = 0


def inputs(directory: Path, endpoints: Path, *, fluent_only=False):
    settings = load(Settings, directory / "settings.yaml")
    inventory = load(Inventory, directory / "inventory.yaml")
    if settings.mode != "shadow" or len(settings.cameras) != 1:
        raise ValueError("expected one shadow camera")
    if fluent_only:
        # The front operator can reuse the reviewed masks and detector settings
        # from a paired profile. Override pre-roll only on this in-memory copy.
        if settings.cameras[0].reverse_streams:
            raise ValueError("expected physical preview")
        settings.cameras[0].capture.pre_roll_s = 0
    (config,) = resolve(settings, inventory).values()
    camera = config.camera
    if (
        not camera.enabled
        or camera.source.adapter != "rtsp"
        or camera.audio.enabled
        or camera.ha_inputs
        or camera.detector.preferred != "cpu"
        or not camera.detector.activity
        or (not fluent_only and not config.capture.pre_roll_s)
    ):
        raise ValueError("expected standalone CPU activity detection and video")
    roles = ("sub",) if fluent_only else ("sub", "main")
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
        for role in roles
    ]
    if fluent_only:
        return config, streams
    sub, main = [urlsplit(s.source.get_secret_value()) for s in streams]
    if sub.hostname != main.hostname or (sub.port or 554, sub.path, sub.query) == (
        main.port or 554,
        main.path,
        main.query,
    ):
        raise ValueError("expected distinct roles on one camera")
    return config, streams


async def rewind(source, camera, target):
    """Prove a real earlier frame decodes. Do not retain or identify the picture."""
    decoded = []

    def measure(picture):
        decoded.append((picture.width, picture.height))

    gaps = await source.recover(camera, target, target + 1, measure)
    return decoded[0] if len(decoded) == 1 and not gaps else None


async def observe(
    config, source, backend, seconds, report, *, walk=None, on_ready=None
):
    camera = config.camera.id
    sub = source.buffers[camera, "sub"]
    main = walk.readers.get("main") if walk else source.buffers[camera, "main"]
    ring = main.ring if main else None
    if not walk and ring is None:
        raise ValueError("rewind requires buffered video")
    scanner, tracker = Scanner(config, backend), Tracker(camera)
    startup_overwrites = sub.counts["overwritten"]
    counts = Counter()
    windows = WindowReport(report)
    previous = Counter()
    origin = millis()
    front = on_ready is not None
    end = origin + seconds * 1000
    tick = origin + 5000
    pre_ms = config.capture.pre_roll_s * 1000
    preview = proof = task = None
    last_try = origin
    last_healthy = origin

    def status(now):
        nonlocal previous
        counts["preview_overwrites"] = sub.counts["overwritten"] - startup_overwrites
        row = {
            "elapsed_ms": now - origin,
            "healthy": source.healthy(),
            "preview": preview,
            "sub": dict(sub.counts),
            "segment": scanner.activity.segment,
            "recent": dict(counts - previous),
        }
        if ring is not None:
            row.update(
                rewind=proof,
                buffer_ms=ring.span_ms,
                packets=len(ring),
                bytes=ring.size,
                ring=dict(ring.counts),
                main=dict(main.counts),
            )
        report(row)
        previous = counts.copy()

    try:
        while (now := millis()) < end:
            if walk and not walk.check():
                break
            if on_ready and now - origin >= FIRST_SCAN_MS:
                walk.failure = "no_scan"
                break
            if task and task.done():
                epoch, result = task.result()
                if epoch == main.epoch and result:
                    proof = result
                else:
                    counts["rewind_failed"] += 1
                task = None
            if source.healthy():
                last_healthy = now
            elif front:
                walk.failure = "unavailable"
                break
            elif now - last_healthy > 25000:
                counts["unavailable"] += 1
                break
            if proof and proof["epoch"] != main.epoch:
                proof = None
            if (
                not walk
                and not proof
                and not task
                and now - last_try >= 5000
                and ring.span_ms >= pre_ms
                and (target := ring.rewind_target(pre_ms))
            ):
                last_try = now
                task = asyncio.create_task(
                    check_buffer(source, camera, main.epoch, *target)
                )
            if now >= tick:
                status(now)
                tick = now + 5000
            try:
                until = min(tick, end, now + 250) if walk else min(tick, end)
                frame = await asyncio.wait_for(
                    source.next(), max(0, until - millis()) / 1000
                )
            except asyncio.TimeoutError:
                continue
            if frame is None or (walk and not walk.check()):
                break
            header = frame.sample.header
            preview = (header.width, header.height)
            start = millis()
            lag = start - min(frame.observed_ms, header.arrival_ms)
            analysis = analyze(
                frame, source.current, scanner, tracker, counts, start, lag
            )
            if walk:
                try:
                    update = await asyncio.wait_for(analysis, (end - start) / 1000)
                except asyncio.TimeoutError:
                    break
                walk.observe(update, frame, scanner.activity.started_ms is not None)
                if on_ready and millis() - origin >= FIRST_SCAN_MS:
                    walk.failure = walk.failure or "no_scan"
                    break
                if on_ready and counts["scans"] and source.healthy() and walk.check():
                    on_ready()
                    on_ready = None
            else:
                update = await analysis
            windows.observe(scanner.activity, update)
            del frame
        if walk:
            walk.check()
            if on_ready:
                walk.failure = walk.failure or "no_scan"
            if not source.healthy() or not counts["scans"]:
                walk.failure = walk.failure or "unavailable"
        windows.finish("stop")
        status(millis())
        report({"total": dict(counts)})
    finally:
        scanner.stop()
        tracker.stop()
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        if walk:
            await walk.stop()
    if walk:
        result = walk.summary(counts)
        result.update(
            motion_windows=windows.number, person_windows=windows.person_windows
        )
        report({"walk": result})
        return walk.successful(result)
    return bool(
        proof
        and proof["epoch"] == main.epoch
        and ring.rewind_target(pre_ms)
        and source.healthy()
        and counts["scans"]
        and not counts["unavailable"]
    )


async def check_buffer(source, camera, epoch, at, span):
    size = await rewind(source, camera, at)
    return epoch, {"epoch": epoch, "size": size, "span_ms": span} if size else None


def revision(directory):
    files = ((directory / name).stat() for name in ("settings.yaml", "inventory.yaml"))
    return tuple(
        (s.st_dev, s.st_ino, s.st_ctime_ns, s.st_mtime_ns, s.st_size) for s in files
    )


async def run(args):
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, asyncio.current_task().cancel)
    initial = revision(args.config)
    config, streams = inputs(args.config, args.endpoints)
    plane = None
    if view := args.verified_upright_view:
        plane = Calibration(
            camera=config.camera.id, sub=tuple(view[:2]), main=tuple(view[2:])
        )
        if min(plane.sub) < 16:
            raise ValueError("invalid view")
        if args.crops:
            config.binding.rtsp.check_face_timing("walk")
        if initial != revision(args.config):
            raise ValueError("configuration changed")
    backend = CpuDetector(args.model)

    def report(data):
        print(json.dumps(data), flush=True)

    async with Supervisor(streams) as source:
        ok = await observe(
            config,
            source,
            backend,
            args.seconds,
            report,
            walk=Walk(
                plane,
                source,
                args.crops,
                unchanged=lambda: initial == revision(args.config),
            )
            if plane
            else None,
        )
    if plane:
        report({"resources": resources()})
    return ok


def resources():
    parent = resource.getrusage(resource.RUSAGE_SELF)
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    scale = 1 if sys.platform == "darwin" else 1024
    return {
        "peak_rss_bytes": parent.ru_maxrss * scale,
        "largest_child_peak_rss_bytes": children.ru_maxrss * scale,
        "cpu_seconds": round(
            sum(r.ru_utime + r.ru_stime for r in (parent, children)), 3
        ),
    }


def main():
    parser = Parser(description=__doc__, allow_abbrev=False)
    for key in ("config", "endpoints", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    parser.add_argument(
        "--verified-upright-view",
        type=int,
        nargs=4,
        metavar=("SUB_W", "SUB_H", "MAIN_W", "MAIN_H"),
        help="Measure walk timing only after verifying the same upright field, crop and stitch.",
    )
    parser.add_argument(
        "--crops",
        action="store_true",
        help="Also measure delivery with reviewed inventory timing.",
    )
    args = parser.parse_args()
    if not 1 <= args.seconds <= 1800:
        parser.error("expected a duration of 1 to 1800 seconds")
    if (
        args.crops
        and not args.verified_upright_view
        or args.verified_upright_view
        and args.seconds > 180
    ):
        parser.error("walk requires a verified view and at most 180 seconds")
    try:
        ok = asyncio.run(run(args))
    except (KeyboardInterrupt, asyncio.CancelledError):
        raise SystemExit("Video trial stopped.") from None
    except Exception:  # noqa: BLE001 - keep native stream diagnostics private
        raise SystemExit(
            "Video trial failed. Check private inputs and model."
        ) from None
    if not ok:
        if args.verified_upright_view:
            raise SystemExit("Incomplete walk timing or crop coverage.")
        raise SystemExit("Incomplete preview or rewind check.")


if __name__ == "__main__":
    main()
