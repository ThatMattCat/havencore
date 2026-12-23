"""Fixed paired-video trial. No operator inputs, matcher service or persistent state."""

import asyncio
import math
import resource
import sys
import tempfile
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from statistics import median
from time import perf_counter

from .alignment_fixture import (
    DELAY,
    DROP_MS,
    END_MS,
    FPS,
    MASKS,
    PLANE,
    RESET_MS,
    Shapes,
    arrival,
    generate,
    positions,
    read_marker,
)
from .benchmark import camera
from .detection import Scanner
from .face_views import CroppedPicture
from .faces import FaceSelector
from .ingest import Supervisor, _decoder, _read
from .legacy import millis
from .motion_trial import WindowReport
from .recovery import decode
from .settings import FACE_ALIGNMENT_MS, Timing
from .shadow import FACE_BATCH_MS, FACE_WAIT_MS, analyze
from .tracking import Tracker
from .video import RingLimits, Stream
from .worker import worker


def estimate(sub, main):
    """Compare raw arrival times at unique marker crossings within one interval."""
    # A stationary point can coincide with one moving crossing repeatedly.
    # This fixture moves left to right. Require clear progress in both roles.
    for points in (sub, main):
        visible = [x for _, x in points if x is not None]
        if len(visible) < 3 or any(b - a < 5 for a, b in pairwise(visible)):
            return None
    offsets, errors = [], []
    for at, x in sub:
        if x is None:
            continue
        for (a, left), (b, right) in pairwise(main):
            if left is None or right is None or not 0 < b - a <= 65:
                continue
            if left <= x < right:
                ms_per_pixel = (b - a) / (right - left)
                offsets.append(a + (x - left) * ms_per_pixel - at)
                # Allow two preview pixels of localization error and rounding.
                errors.append(2 * ms_per_pixel + 2)
                break
    if len(offsets) < 3:
        return None
    center = median(offsets)
    return {
        "crossings": len(offsets),
        "main_minus_sub_ms": round(center, 1),
        "uncertainty_ms": math.ceil(
            max(errors) + max(abs(d - center) for d in offsets)
        ),
    }


def timing(paths, plane):
    if plane != PLANE:
        raise ValueError("expected the generated common view")
    data = {r: list(positions(paths[r], r, plane)) for r in FPS}
    # Never interpolate over a stop, a changed epoch or another pass.
    result = []
    for start, end in ((0, 1000), (1200, DROP_MS), (RESET_MS, 2300), (3000, END_MS)):
        points = [
            [(a, x) for t, a, x in data[r] if start <= t < end] for r in ("sub", "main")
        ]
        result.append({"start_ms": start, "end_ms": end, "estimate": estimate(*points)})
    return result


def percentiles(samples):
    values = sorted(samples)
    return {
        "samples": len(values),
        **{
            f"p{p}": round(values[math.ceil(p * len(values) / 100) - 1], 2)
            if values
            else None
            for p in (50, 95, 100)
        },
    }


class Replay(Supervisor):
    """Replace only transport with paced file readers and a synthetic arrival clock."""

    async def _run(self, buffer, origin):
        stream = buffer.stream
        if not isinstance(stream.source, Path):
            raise TypeError("expected generated video")
        role = stream.role
        start = origin + 600
        try:
            async with _decoder(stream, start) as pipe:
                for i in range(END_MS * FPS[role] // 1000):
                    sample = await _read(pipe, stream)
                    if (
                        sample is None
                        or sample.header.presentation_ms
                        != start + i * 1000 // FPS[role]
                    ):
                        raise ValueError("incomplete fixture")
                    h = sample.header
                    tick = h.presentation_ms - start
                    if role == "main" and tick == DROP_MS:
                        continue
                    due = start + arrival(role, tick)
                    await asyncio.sleep(max(0, due - millis()) / 1000)
                    if tick == RESET_MS:
                        buffer.reset("disconnected", start + tick)
                    # Exercise the normal arrival clock, including residuals.
                    # The special common-clock fixture shortcut must stay off.
                    header = h.model_copy(
                        update={"presentation_ms": None, "arrival_ms": due}
                    )
                    if buffer.push(replace(sample, header=header), millis()):
                        self._ready.set()
        finally:
            self._ready.set()


class Meter:
    """In-memory sink in the matcher slot. No socket, recognition or saved images."""

    interface_version = 1

    def __init__(self):
        self.codes = set()
        self.unusable = 0
        self.expected = {}
        self.covered = set()
        self.latency = []
        self.crop_ms = []
        self.mismatches = 0
        self.received_bytes = 0
        self.full_picture_bytes = 0

    def healthy(self):
        return True

    async def match(self, camera, views):
        for head in views:
            code = read_marker(head)
            expected, sequence, arrived = self.expected[id(head)]
            if code is None:
                self.unusable += 1
            elif code != expected:
                self.mismatches += 1
            elif code not in self.codes:
                self.codes.add(code)
                self.covered.add(sequence)
                self.latency.append(millis() - arrived)
        return {"outcome": "no_face", "reason": "measurement"}


class MeasuredSelector(FaceSelector):
    """Keep only scalar ground truth for the current batch at the sink."""

    prepare_decoder = False
    prepared = None

    def _append(self, sample, main, batches):
        # Include final freshness and geometry checks and the RGB copy. A
        # subsequent timeout or loss of ownership can still discard the view.
        before = sum(map(len, batches.values()))
        started = perf_counter()
        super()._append(sample, main, batches)
        elapsed = (perf_counter() - started) * 1000
        if sum(map(len, batches.values())) > before:
            self._matcher.crop_ms.append(elapsed)

    async def _collect(self, samples):
        groups = await super()._collect(samples)
        ring = self._capture.buffers[self._plane.camera, "main"].ring
        self._matcher.expected.clear()
        for group in groups.values():
            for view in group:
                if not self._capture.current(view.main):
                    continue
                h = ring._packet(view.main.sequence).sample.header
                self._matcher.expected[id(view.head)] = (
                    h.millis(h.pts) * FPS["main"] // 1000,
                    view.sub.sequence,
                    view.sub.sample.header.arrival_ms,
                )
        return groups


class LatestSelector(MeasuredSelector):
    """One main picture per drain, using the incumbent decode path."""

    async def _recover(self, samples, batches):
        self.counts["superseded"] += len(samples) - 1
        await super()._recover(samples[:1], batches)


class SharedSelector(MeasuredSelector):
    """Offline alternative. One decode process and one prefix per keyframe."""

    def _regions(self, ring, plan, targets, batches):
        return None

    def _select(self, candidates, batches):
        return candidates

    async def _recover(self, samples, batches):
        main = self._capture.buffers[self._plane.camera, "main"]
        ring = main.ring
        candidates = []
        for sample in samples:
            if not (
                batches.keys() & sample.regions.keys() & self._live.keys()
            ) or not self._capture.current(sample.sub):
                self.counts["stale"] += 1
                continue
            at = self._capture.aligned_time(sample.sub)
            if at is None:
                self.counts["unaligned"] += 1
                continue
            prefix = ring.plan(at, at + 1)
            if prefix:
                candidates.append((sample, at, prefix))
        targets = {}
        plan = {}
        for sample, at, prefix in self._select(candidates, batches):
            targets.setdefault(at, []).append(sample)
            for seq, wanted in prefix:
                plan[seq] = wanted or plan.get(seq, False)

        def collect(picture):
            self._matcher.full_picture_bytes += picture.width * picture.height * 3
            self._matcher.received_bytes += (
                sum(map(len, picture.regions.values()))
                if isinstance(picture, CroppedPicture)
                else len(picture.rgb)
            )
            for sample in targets.pop(picture.observed_ms):
                self._append(sample, picture, batches)

        # Sequence numbers are in DTS order. As in recover(), retain no
        # packet copies and release each picture before reading the next.
        if plan:
            try:
                await decode(
                    main.stream,
                    ring,
                    sorted(plan.items()),
                    collect,
                    [],
                    regions=self._regions(ring, plan, targets, batches),
                    prepared=self.prepared,
                )
            except (ValueError, OSError, EOFError):
                self.counts["decode_error"] += 1
            self.counts["stale"] += sum(map(len, targets.values()))
            for group in batches.values():
                group.sort(key=lambda view: view.sub.sequence, reverse=True)


class CroppedSelector(SharedSelector):
    """Same samples, ownership and deadlines. Only masked head pixels cross the pipe."""

    def _regions(self, ring, plan, targets, batches):
        requests = {}
        for seq, wanted in plan.items():
            if not wanted:
                continue
            item = ring._packet(seq)
            if (
                item is None
                or (item.sample.header.width, item.sample.header.height)
                != self._plane.main
            ):
                raise ValueError("missing or changed main picture")
            # Different previews can select the same main PTS. Keep each
            # distinct region once and retain the owner on the parent side.
            requests[seq] = tuple(
                sorted(
                    {
                        sample.regions[key][0]
                        for sample in targets[item.observed_ms]
                        for key in batches.keys()
                        & sample.regions.keys()
                        & self._live.keys()
                    }
                )
            )
        return requests


class PreparedSelector(CroppedSelector):
    """Overlap imports with the existing wait. Never reuse a child's state."""

    prepare_decoder = True


class FirstSelector(PreparedSelector):
    """Get a first view before a short-lived track can exit. Then try all views."""

    def _select(self, candidates, batches):
        if not any(self._live[key] is None for key in batches):
            return candidates
        # Packet count is a cheap proxy for work from the preceding keyframe.
        # Stable ties prefer the newest preview. Cover each admitted person,
        # even if they do not all appear in the same picture.
        remaining = set(batches)
        selected = []
        for sample, at, prefix in sorted(candidates, key=lambda option: len(option[2])):
            keys = remaining.intersection(sample.regions)
            if keys:
                regions = {key: sample.regions[key] for key in keys}
                selected.append((replace(sample, regions=regions), at, prefix))
                remaining.difference_update(keys)
        self.counts["superseded"] += len(candidates) - len(selected)
        return selected


async def trial(paths, plane, strategy):
    if plane != PLANE:
        raise ValueError("expected the generated common view")
    streams = [
        Stream(
            camera=plane.camera,
            role=r,
            source=paths[r],
            masks=MASKS,
            timing=Timing(delay_ms=DELAY[r], uncertainty_ms=4),
            detect_fps=FPS["sub"],
            ring=RingLimits(bytes=8 << 20, seconds=5, packet_jitter_ms=20)
            if r == "main"
            else None,
        )
        for r in FPS
    ]
    scanner = Scanner(replace(camera(activity={"focus": True}), masks=MASKS), Shapes())
    tracker = Tracker(plane.camera)
    counts = Counter()
    tracks = {}
    windows, elapsed = [], []
    report = WindowReport(windows.append)
    meter = Meter()
    async with Replay(streams) as source:
        selector = strategy(plane, source, meter)

        async def drain():
            while selector.pending:
                loop = asyncio.get_running_loop()
                ready = loop.time() + FACE_WAIT_MS / 1000
                process = (
                    worker("haven_camera.unpack")
                    if selector.prepare_decoder
                    else nullcontext()
                )
                async with process as child:
                    await asyncio.sleep(max(0, ready - loop.time()))
                    start = perf_counter()
                    selector.prepared = child
                    try:
                        await selector.resolve(deadline=ready + FACE_BATCH_MS / 1000)
                    finally:
                        selector.prepared = None
                elapsed.append((perf_counter() - start) * 1000)

        task = None
        try:
            while (frame := await source.next()) is not None:
                start = millis()
                lag = start - min(frame.observed_ms, frame.sample.header.arrival_ms)
                update = await analyze(
                    frame, source.current, scanner, tracker, counts, start, lag
                )
                report.observe(scanner.activity, update)
                for a in update.associations:
                    if a.identity_key:
                        tracks.setdefault(a.identity_key[0], set()).add(frame.sequence)
                selector.observe(update, frame)
                if task and task.done():
                    task.result()
                    task = None
                if not task and selector.pending:
                    task = asyncio.create_task(drain())
            if task:
                await task
            report.finish("stop")
            sub, main = [source.buffers[plane.camera, r] for r in ("sub", "main")]
            if (
                meter.mismatches
                or selector.counts["unavailable"]
                or selector.counts["geometry"]
            ):
                raise ValueError("invalid crop measurement")
            return {
                "eligible_tracks": len(tracks),
                "tracks_without_crop": sum(
                    not (sequences & meter.covered) for sequences in tracks.values()
                ),
                "eligible_samples": selector.counts["eligible"],
                "queued": selector.counts["queued"],
                "superseded": selector.counts["superseded"],
                "aligned": selector.counts["aligned"],
                "unaligned": selector.counts["unaligned"],
                "stale": selector.counts["stale"],
                "decode_errors": main.ring.counts["decode_error"]
                + selector.counts["decode_error"],
                "timeouts": selector.counts["timeout"],
                "unique_usable_crops": len(meter.codes),
                "unusable_crops": meter.unusable,
                "received_rgb_bytes": meter.received_bytes
                if isinstance(selector, SharedSelector)
                else None,
                "full_picture_rgb_bytes": meter.full_picture_bytes
                if isinstance(selector, SharedSelector)
                else None,
                "crop_ms": percentiles(meter.crop_ms),
                "arrival_to_crop_ms": percentiles(meter.latency),
                "packet_gaps": main.ring.counts["gap"],
                "missing_key": main.ring.counts["missing_key"],
                "epochs": [sub.epoch, main.epoch],
                "overwritten": sub.counts["overwritten"],
                "input_stale": sub.counts["stale"] + main.counts["stale"],
                "scan_gaps": counts["gap"],
                "split_focus": counts["split_focus"],
                "competing_matches": counts["vehicle_match"],
                "windows": windows,
                "batch_ms": percentiles(elapsed),
            }
        finally:
            if task and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
            selector.stop()
            scanner.stop()
            tracker.stop()


def run(*, hevc=False):
    with tempfile.TemporaryDirectory() as root:
        paths = {r: Path(root) / (r + ".mkv") for r in FPS}
        for r, path in paths.items():
            generate(path, r, getattr(PLANE, r), hevc=hevc and r == "main")
        results = {
            "fixture": "paired-panorama/v1",
            "main_codec": "hevc" if hevc else "h264",
            "sub": PLANE.sub,
            "main": PLANE.main,
            "fps": FPS,
            "alignment_ms": FACE_ALIGNMENT_MS,
            "batch_deadline_ms": FACE_BATCH_MS,
            "batch_wait_ms": FACE_WAIT_MS,
            "injected_offset_ms": DELAY["main"] - DELAY["sub"],
            "timing": timing(paths, PLANE),
        }
        measurements = {
            name: asyncio.run(asyncio.wait_for(trial(paths, PLANE, strategy), 15))
            for name, strategy in (
                ("selector", MeasuredSelector),
                ("shared", SharedSelector),
                ("latest", LatestSelector),
                ("cropped", CroppedSelector),
                ("prepared", PreparedSelector),
                ("first", FirstSelector),
            )
        }
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    measurements["largest_child_peak_rss_bytes"] = peak * (
        1 if sys.platform == "darwin" else 1024
    )
    return results, measurements
