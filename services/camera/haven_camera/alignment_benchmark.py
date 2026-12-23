"""Fixed paired-video trial. No operator inputs, matcher service or persistent state."""

import asyncio
import math
import resource
import sys
import tempfile
from collections import Counter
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
from .settings import FACE_ALIGNMENT_MS, Timing
from .shadow import FACE_BATCH_MS, FACE_WAIT_MS, analyze
from .tracking import Tracker
from .video import RingLimits, Stream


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

    def _measure(self, emit):
        def receive(picture):
            self.full_picture_bytes += picture.width * picture.height * 3
            self.received_bytes += (
                sum(map(len, picture.regions.values()))
                if isinstance(picture, CroppedPicture)
                else len(picture.rgb)
            )
            return emit(picture)

        return receive

    received_bytes = full_picture_bytes = 0

    async def recover_batch(self, camera, ready, select, emit, *, prepare):
        return await super().recover_batch(
            camera, ready, select, self._measure(emit), prepare=prepare
        )

    async def recover(self, camera, start_ms, end_ms, emit):
        return await super().recover(camera, start_ms, end_ms, self._measure(emit))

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

    def _append(self, sample, main, batches):
        # Include final freshness and geometry checks and the RGB copy. A
        # subsequent timeout or loss of ownership can still discard the view.
        before = sum(map(len, batches.values()))
        started = perf_counter()
        super()._append(sample, main, batches)
        elapsed = (perf_counter() - started) * 1000
        if sum(map(len, batches.values())) > before:
            self._matcher.crop_ms.append(elapsed)

            ring = self._capture.buffers[self._plane.camera, "main"].ring
            h = ring._packet(main.sequence).sample.header
            for group in batches.values():
                if group and group[-1].sub is sample.sub:
                    self._matcher.expected[id(group[-1].head)] = (
                        h.millis(h.pts) * FPS["main"] // 1000,
                        sample.sub.sequence,
                        sample.sub.sample.header.arrival_ms,
                    )


class WholeSelector(MeasuredSelector):
    """Original pilot baseline. One full-picture recovery per preview."""

    latest = False

    async def _collect(self, ready, generation):
        await asyncio.sleep(max(0, ready - asyncio.get_running_loop().time()))
        samples, batches = self._take(generation)
        if self.latest and samples:
            self.counts["superseded"] += len(samples) - 1
            samples = samples[:1]
        for sample in samples:
            sub = sample.sub
            keys = batches.keys() & sample.regions.keys() & self._live.keys()
            if not keys or not self._capture.current(sub):
                self.counts["stale"] += 1
                continue
            try:
                main = await self._capture.aligned(sub, tolerance_ms=FACE_ALIGNMENT_MS)
            except (ValueError, OSError, EOFError):
                self.counts["decode_error"] += 1
                continue
            self._append(sample, main, batches)
            del main
        return batches


class LatestSelector(WholeSelector):
    latest = True


class PreparedSelector(MeasuredSelector):
    """Try all views even on the first attempt."""

    def _select(self, candidates, batches):
        return candidates


class CroppedSelector(PreparedSelector):
    prepare_decoder = False


class SharedSelector(CroppedSelector):
    """Shared decode prefixes with whole-picture transfer."""

    def _regions(self, targets, batches):
        return None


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
                meter.expected.clear()
                await selector.resolve(
                    ready=ready, deadline=ready + FACE_BATCH_MS / 1000
                )
                elapsed.append(max(0, loop.time() - ready) * 1000)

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
                "useful_views_per_track": [
                    len(sequences & meter.covered) for sequences in tracks.values()
                ],
                "tracks_without_crop": sum(
                    not (sequences & meter.covered) for sequences in tracks.values()
                ),
                "eligible_samples": selector.counts["eligible"],
                "queued": selector.counts["queued"],
                "superseded": selector.counts["superseded"],
                "aligned": selector.counts["aligned"],
                "unaligned": selector.counts["unaligned"],
                "stale": selector.counts["stale"],
                # Batch recovery reports supervisor failures to the selector.
                # The original single-picture read reports them only on the ring.
                "decode_errors": selector.counts["decode_error"]
                + (
                    main.ring.counts["decode_error"]
                    if isinstance(selector, WholeSelector)
                    else 0
                ),
                "timeouts": selector.counts["timeout"],
                "unique_usable_crops": len(meter.codes),
                "unusable_crops": meter.unusable,
                "received_rgb_bytes": source.received_bytes,
                "full_picture_rgb_bytes": source.full_picture_bytes,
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
                ("selector", WholeSelector),
                ("shared", SharedSelector),
                ("latest", LatestSelector),
                ("cropped", CroppedSelector),
                ("prepared", PreparedSelector),
                ("first", MeasuredSelector),
            )
        }
    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    measurements["largest_child_peak_rss_bytes"] = peak * (
        1 if sys.platform == "darwin" else 1024
    )
    return results, measurements
