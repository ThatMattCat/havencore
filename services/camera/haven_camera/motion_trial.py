"""Explicit, time-limited, video-only trial. No database, messaging or media writer."""

import asyncio
import json
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

from .cpu import CpuDetector
from .detection import Scanner
from .ingest import Supervisor
from .legacy import millis
from .settings import Inventory, Settings, resolve
from .settings_cli import Parser
from .settings_io import load
from .shadow import analyze
from .tracking import Tracker
from .video import bind_stream


class WindowReport:
    """One anonymous row per segment. Never retain a frame, track or box."""

    def __init__(self, emit):
        self.emit = emit
        self.key = None
        self.number = 0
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
            row.setdefault("first_match_ms", elapsed)
            row["last_match_ms"] = elapsed
            row["person_frames"] += 1
            self.run += 1
            row["longest_person_run"] = max(row["longest_person_run"], self.run)
        else:
            self.run = 0


def inputs(directory: Path, endpoints: Path):
    settings = load(Settings, directory / "settings.yaml")
    inventory = load(Inventory, directory / "inventory.yaml")
    if settings.mode != "shadow" or len(settings.cameras) != 1:
        raise ValueError("expected one shadow camera")
    (config,) = resolve(settings, inventory).values()
    camera = config.camera
    if (
        not camera.enabled
        or camera.source.adapter != "rtsp"
        or camera.audio.enabled
        or camera.ha_inputs
        or camera.detector.preferred != "cpu"
        or not camera.detector.activity
        or not config.capture.pre_roll_s
    ):
        raise ValueError("expected standalone CPU activity detection and paired video")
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
    sub, main = [urlsplit(s.source.get_secret_value()) for s in streams]
    if sub.hostname != main.hostname or (sub.port, sub.path, sub.query) == (
        main.port,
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


async def observe(config, source, backend, seconds, report):
    camera = config.camera.id
    scanner, tracker = Scanner(config, backend), Tracker(camera)
    sub, main = (source.buffers[camera, role] for role in ("sub", "main"))
    ring = main.ring
    counts = Counter()
    windows = WindowReport(report)
    previous = Counter()
    origin = millis()
    end = origin + seconds * 1000
    tick = origin + 5000
    pre_ms = config.capture.pre_roll_s * 1000
    preview = proof = task = None
    last_try = origin
    last_healthy = origin

    def status(now):
        nonlocal previous
        span = ring.span_ms
        report(
            {
                "elapsed_ms": now - origin,
                "healthy": source.healthy(),
                "preview": preview,
                "rewind": proof,
                "buffer_ms": span,
                "packets": len(ring),
                "bytes": ring.size,
                "ring": dict(ring.counts),
                "sub": dict(sub.counts),
                "main": dict(main.counts),
                "segment": scanner.activity.segment,
                "recent": dict(counts - previous),
            }
        )
        previous = counts.copy()

    try:
        while (now := millis()) < end:
            if task and task.done():
                epoch, result = task.result()
                if epoch == main.epoch and result:
                    proof = result
                else:
                    counts["rewind_failed"] += 1
                task = None
            if source.healthy():
                last_healthy = now
            elif now - last_healthy > 25000:
                counts["unavailable"] += 1
                break
            if proof and proof["epoch"] != main.epoch:
                proof = None
            if (
                not proof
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
                frame = await asyncio.wait_for(
                    source.next(), max(0, min(tick, end) - millis()) / 1000
                )
            except asyncio.TimeoutError:
                continue
            if frame is None:
                break
            header = frame.sample.header
            preview = (header.width, header.height)
            start = millis()
            lag = start - min(frame.observed_ms, header.arrival_ms)
            update = await analyze(
                frame, source.current, scanner, tracker, counts, start, lag
            )
            windows.observe(scanner.activity, update)
            del frame
        windows.finish("stop")
        status(millis())
        report({"total": dict(counts)})
        return bool(
            proof
            and proof["epoch"] == main.epoch
            and ring.rewind_target(pre_ms)
            and source.healthy()
            and counts["scans"]
            and not counts["unavailable"]
        )
    finally:
        scanner.stop()
        tracker.stop()
        if task:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


async def check_buffer(source, camera, epoch, at, span):
    size = await rewind(source, camera, at)
    return epoch, {"epoch": epoch, "size": size, "span_ms": span} if size else None


async def run(args):
    config, streams = inputs(args.config, args.endpoints)
    backend = CpuDetector(args.model)
    async with Supervisor(streams) as source:
        return await observe(
            config,
            source,
            backend,
            args.seconds,
            lambda data: print(json.dumps(data), flush=True),
        )


def main():
    parser = Parser(description=__doc__)
    for key in ("config", "endpoints", "model"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seconds", type=int, required=True)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 1800:
        parser.error("expected a duration of 1 to 1800 seconds")
    try:
        ok = asyncio.run(run(args))
    except Exception:  # noqa: BLE001 - keep native stream diagnostics private
        raise SystemExit(
            "Video trial failed. Check private inputs and model."
        ) from None
    if not ok:
        raise SystemExit("Incomplete preview or rewind check.")


if __name__ == "__main__":
    main()
