"""Paced, generated input only. No live endpoints, USB, identity or visit writes."""

import argparse
import asyncio
import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager, nullcontext, suppress
from dataclasses import replace
from fractions import Fraction
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import av
from detail_comparison import child_cpu
from detail_comparison import generate as objects
from focus_comparison import assign, reference, summary
from replay_profile import OverlapProfile
from replay_reuse import Reuse
from replay_worker import BANDS, HEAP_SUPPORTED, experiment
from stream_choice import MASKS, PLANE, generate

from haven_camera.benchmark import camera
from haven_camera.clear_detail import DetailMotion, tentative_type
from haven_camera.clear_replay import ClearWindow
from haven_camera.clear_tracks import ClearFrame, ClearTracks
from haven_camera.coral import CoralPool, CoverageGap
from haven_camera.cpu import CpuDetector
from haven_camera.detection import Inference, Scanner, StaleFrame, infer
from haven_camera.domain import Detection
from haven_camera.face_views import CroppedPicture
from haven_camera.ingest import Limits, SampleClock, Supervisor, _now
from haven_camera.masking import Mask
from haven_camera.recovery import Preview, _fields
from haven_camera.settings import PROFILES, EffectiveCamera
from haven_camera.shadow import analyze
from haven_camera.tracking import Tracker, Update
from haven_camera.video import Picture, RingLimits, Stream, Video, preview_bytes
from haven_camera.visits import DEFAULT_POLICY
from haven_camera.walk import percentiles
from haven_camera.worker import worker

CASES = ("quiet", "busy", "sustained", "stall", "bicycle", "weak_clutter", "car")
Labels = list[dict[str, Detection]]
Scene = tuple[Path, Path, Labels]
LEAD_MS = 1000
WALK_SAMPLES = 40
RING = PROFILES["panoramic_yard"]


def mux(
    path: Path, codec: str, fps: int, packets: list[av.Packet], stall: bool = False
) -> None:
    """Repeat closed groups without re-encoding. A gap tests the reader watchdog."""
    with av.open(str(path), "w") as out:
        video = out.add_stream(codec, rate=fps)
        video.width, video.height = PLANE.sub if fps == 10 else PLANE.main
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 1
        if codec == "hevc":
            video.options = {"x265-params": "pools=none:log-level=error"}
        lead = fps * LEAD_MS // 1000
        for i, unit in enumerate(packets[:1] * lead + packets):
            packet = av.Packet(bytes(unit))
            packet.time_base = Fraction(1, fps)
            delay = 4 * fps if stall and i >= lead + 5 * fps // 2 else 0
            packet.pts = packet.dts = i + delay
            packet.duration = 1
            packet.stream = video
            packet.is_keyframe = unit.is_keyframe
            out.mux(packet)


def fixtures(root: Path, codec: str, cases: Sequence[str]) -> dict[str, Scene]:
    """Run in a separate process so native encoder allocations leave before timing."""
    scenes = {}
    walk = blank = None
    for case in cases:
        if case in ("busy", "sustained", "stall"):
            if walk is None:
                walk = generate(6, 32, pause=False, codec=codec)
            cycles = 6 if case == "sustained" else 1
            low, high = [packets * cycles for packets in walk]
            labels = [
                {
                    f"{name}_{i // WALK_SAMPLES}": box
                    for name, box in reference(i % WALK_SAMPLES, False, False).items()
                }
                for i in range(len(low))
            ]
        else:
            if case in ("quiet", "weak_clutter"):
                if blank is None:
                    blank = objects("weak_clutter", codec=codec)
                low, high, truth = blank
            else:
                low, high, truth = objects(case, codec=codec)
            labels = [{case: row} if row else {} for row in truth]
            if case == "quiet":
                low, high, labels = low[:1] * 40, high[:1] * 80, [{}] * 40
        sub, main = [root / f"{case}-{role}.ts" for role in ("sub", "main")]
        mux(sub, "h264", 10, low)
        mux(main, codec, 20, high)
        if case == "stall":
            mux(root / "stall.ts", codec, 20, high, stall=True)
        scenes[case] = sub, main, labels
    return scenes


class Prepare(ClearWindow):
    """Run the normal supervised exchange with an immediate empty crop reply."""

    def __init__(self, capture, plane, trigger, samples, **margins):
        super().__init__(capture, plane, trigger, **margins)
        self.samples = samples
        self.start = self._cursor
        self.counts = Counter()
        self.clock = SampleClock(10)

    async def choose(self, picture):
        # Keep only the first cycle of this repeating generated fixture.
        # No native RGB, timestamps, sessions or detections enter the scan run.
        index = self.counts["samples"]
        assert picture.observed_ms == self.start + 100 * index
        if len(self.samples) < WALK_SAMPLES:
            self.samples.append(picture.rgb)
        elif picture.rgb != self.samples[index % WALK_SAMPLES]:
            raise ValueError("Clear preview differs from the control walk")
        elif index < WALK_SAMPLES:
            # Reuse the same 40 slots for the candidate's subsequent scan.
            self.samples[index] = picture.rgb
        self.counts["samples"] += 1
        return ()

    def receive(self, picture):
        assert not picture.regions
        self.counts["decoded"] += 1

    async def read(self, emit):
        preview = Preview(self._plane.sub, self.clock.take, self.choose)
        return await self._read(self.receive, preview=preview)


class ReadyWalk:
    """Replace decode only for the identical closed, in-order generated groups."""

    def __init__(self, path: Path, samples: list[bytes]):
        mask = Mask(MASKS)
        size = preview_bytes(PLANE.sub, *PLANE.main)
        if len(samples) != WALK_SAMPLES or any(
            len(rgb) != size or mask.apply(rgb, *PLANE.sub) != rgb for rgb in samples
        ):
            raise ValueError("expected one complete masked Clear walk")
        self.path = path
        self.samples = tuple(samples)
        self.index = 0

    async def decode(self, stream, ring, plan, emit, coverage, *, preview, **kwargs):
        # ClearWindow still plans and checks every packet before and after
        # inference. Never synthesize a current stamp from the fixture clock.
        assert stream.source == self.path and stream.role == "main"
        assert stream.masks == MASKS and preview.size == PLANE.sub
        for seq, wanted in plan:
            item = ring._packet(seq)
            if item is None:
                return
            header = item.sample.header
            assert wanted and seq == LEAD_MS // 50 + self.index + 1
            assert (header.width, header.height) == PLANE.main
            assert header.duration_ms == 50 and header.keyframe == (
                self.index % 40 == 0
            )
            sampled = preview.sample(item.observed_ms)
            assert sampled == (self.index % 2 == 0)
            if sampled:
                rgb = self.samples[self.index // 2 % WALK_SAMPLES]
                picture = Picture(*_fields(item), *PLANE.sub, rgb, header.duration_ms)
                boxes = await preview.choose(picture)
                assert not boxes
            await emit(CroppedPicture(*_fields(item), *PLANE.main, {}))
            self.index += 1


class TrialPool(CoralPool):
    """One CPU FIFO, with at most one pending scan per camera and stream."""

    def __init__(
        self, cameras: list[str], model: Path, cpu: CpuDetector, *, parallel=False
    ):
        super().__init__(cameras, None, model, cpu)
        self.partner = CpuDetector(model) if parallel else None
        self.service = Counter()
        self.calls = Counter()
        self.clear_pairs = []
        self.waits = defaultdict(list)
        self.queued = {}
        self.pending = set()

    @property
    def clear_wait(self):
        return sum(self.waits["main"])

    async def detect_frame(self, source, images, current, deadline):
        # Cancellation can outlive the awaiting task. CpuDetector._finished
        # drains the native job and clears _busy. Keep both slots together.
        draining = self.partner and (self._cpu._busy or self.partner._busy)
        if source.stream in self.pending or draining:
            self.counts["busy"] += 1
            raise CoverageGap("busy")
        self.pending.add(source.stream)
        self.queued[source.stream] = perf_counter()
        try:
            return await self._admit(source, images, current, deadline)
        finally:
            self.pending.remove(source.stream)
            # Count even an interrupted wait, without including inference.
            if source.stream in self.queued:
                self._waited(source.stream)

    def _waited(self, stream):
        self.waits[stream[1]].append(perf_counter() - self.queued.pop(stream))

    async def _admit(self, source, images, current, deadline):
        if source.stream[1] == "sub":
            return await super().detect_frame(source, images, current, deadline)
        # Live admission intentionally accepts only sub. Keep the original
        # Clear timestamp, this pool's lock and model, and the absolute deadline.
        assert source.stream[0] in self._cameras and source.stream[1] == "main"
        assert self.active == "cpu" and 1 <= len(images) <= 2
        async with self._lock:
            return await self._dispatch(source, images, current, deadline)

    async def _dispatch(self, source, images, current, deadline):
        self._waited(source.stream)
        role = source.stream[1]
        start = perf_counter()
        try:
            if self.partner and role == "main" and len(images) == 2:
                result = await self._pair(images, current, deadline)
                self.counts["cpu_frames"] += 1
            else:
                result = await super()._dispatch(source, images, current, deadline)
            self.calls[role] += len(images)
            if role == "main" and len(images) == 2:
                # Two detector calls in one Clear scan. Exclude
                # single-image scans, including all native detail searches.
                self.clear_pairs.append(perf_counter() - start)
            return result
        finally:
            self.service[role] += perf_counter() - start

    async def _pair(self, images, current, deadline):
        """Run the two windows of one Clear frame under the scanner's deadline."""
        loop = asyncio.get_running_loop()
        if loop.time() >= deadline:
            raise asyncio.TimeoutError
        jobs = [
            asyncio.create_task(infer(cpu, (image,), current, deadline))
            for cpu, image in zip((self._cpu, self.partner), images, strict=True)
        ]
        try:
            # gather preserves window order even when the second call wins.
            first, second = await asyncio.gather(*jobs)
        except BaseException as error:
            # A failure in one child does not automatically cancel its sibling.
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
            if isinstance(error, RuntimeError):
                self.counts["cpu_unavailable"] += 1
                raise CoverageGap("cpu_unavailable") from None
            raise
        if loop.time() >= deadline:
            raise asyncio.TimeoutError
        if current() is not True:
            raise StaleFrame
        if first.producer != second.producer:
            raise ValueError("inconsistent Clear detector")
        return Inference(first.producer, first.regions + second.regions)


class Usage:
    """Linux RSS for this process and its own readers and recovery children."""

    def __init__(self, threaded, profile, bands, heap, overlap=False, reuse=False):
        self.threaded = threaded
        self.bands = bands
        self.heap = heap
        self.overlap = overlap
        self.reuse = reuse
        self.recovery_ms = []
        self.profile = OverlapProfile() if profile and overlap else None
        self.timings = Counter() if profile and not overlap else None
        self.children = {}
        self.peak = 0
        self.parent_threads = 0
        self.cpu = {}

    @asynccontextmanager
    async def watch(self, module):
        start = perf_counter()
        instrument = module == "haven_camera.unpack" and (
            self.threaded or self.timings is not None
        )
        async with (
            experiment(
                self.threaded,
                self.profile.child if self.profile else self.timings,
                bands=self.bands,
                heap=self.heap,
                overlap=self.overlap,
                reuse=self.reuse,
            )
            if instrument
            else worker(module)
        ) as child:
            self.children[child.pid] = module
            try:
                yield child
            finally:
                self.sample()
                self.children.pop(child.pid)
        if module == "haven_camera.unpack":
            self.recovery_ms.append(round((perf_counter() - start) * 1000, 2))

    def sample(self):
        """Sample Linux stat for faults, CPU ticks, thread count and RSS."""
        rss = 0
        for pid in (os.getpid(), *self.children):
            try:
                # Process names in field 2 can contain spaces.
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            rss += int(fields[21])
            if pid == os.getpid():
                self.parent_threads = max(self.parent_threads, int(fields[17]))
            if self.children.get(pid) == "haven_camera.unpack":
                self.cpu[pid] = int(fields[7]), int(fields[11]), int(fields[12])
        self.peak = max(self.peak, rss)

    async def monitor(self):
        while True:
            self.sample()
            await asyncio.sleep(0.05)


class Score:
    """Keep denominators even if an entire pass disappears or replay fails."""

    def __init__(self, labels: Labels):
        self.labels = labels
        self.rows = defaultdict(dict)
        self.samples = 0
        self.first = {}
        self.first_track_ms = None
        self.last = None
        self.extras = Counter()
        self.types = {}
        for i, truth in enumerate(labels):
            for name in truth:
                self.rows[name][i] = (i, False, None)

    def add(self, update: Update, start: int, views=()) -> None:
        """Match an observation only against its own drawing time."""
        at = update.source.observed_ms
        i = (at - start) // 100
        assert at == start + i * 100 and 0 <= i < len(self.labels)
        self.samples += 1
        hits, extras = assign(self.labels[i], update.associations)
        self.extras.update(a.detection.label for a in extras)
        assert all(any(v.key == a.identity_key for a in hits.values()) for v in views)
        for name in self.labels[i]:
            hit = hits.get(name)
            rows = self.rows[name]
            rows[i] = (i, update.coverage in ("observed", "empty"), hit)
            if hit and hit.reason == "match":
                elapsed = _now() - start
                if self.first_track_ms is None:
                    self.first_track_ms = elapsed
                self.first.setdefault(name, elapsed - 100 * min(rows))
                self.last = at
                if (
                    update.source.stream[1] == "main"
                    and hit.detection.label != "person"
                ):
                    self.types[hit.track.track_id, hit.track.segment] = tentative_type(
                        hit.track
                    )

    def report(self) -> dict:
        return {
            "samples": self.samples,
            "moving_bicycle": {
                name: summary([row for i, row in rows.items() if i % WALK_SAMPLES > 20])
                for name, rows in self.rows.items()
                if name.startswith("bicycle_")
            },
            "passes": {
                name: summary(list(rows.values())) for name, rows in self.rows.items()
            },
            "extra": self.extras,
            "first_ms": self.first,
            "first_track_ms": self.first_track_ms,
            "suggestions": Counter(t or "broad" for t in self.types.values()),
        }


class Replay:
    """One reader, advancing the exclusive end as the scripted visit unfolds."""

    def __init__(
        self,
        start: int,
        labels: Labels,
        capture: Supervisor,
        profile: EffectiveCamera,
        pool: TrialPool,
        trigger: Video,
        fps: int,
        detail: bool,
        samples: list[bytes] | None = None,
        reuse: bool = False,
    ):
        self.start = self.cursor = start
        self.end = start + 100 * len(labels)
        self.frames = Score(labels)
        plane = PLANE.model_copy(update={"camera": profile.camera.id})
        margins = {
            "pre_ms": trigger.observed_ms - start - 100,
            "skew_ms": 100,
            "tail_ms": 100,
        }
        self.reuse = Reuse(capture) if reuse else None
        self.tracks = (
            Prepare(capture, plane, trigger, samples, **margins)
            if samples is not None
            else ClearTracks(
                self.reuse or capture,
                plane,
                trigger,
                profile,
                pool,
                fps=fps,
                detail=detail,
                **margins,
            )
        )
        self.wake = asyncio.Event()
        self.final = False
        self.gaps = []
        self.chunks = []
        self.service_ms = []
        self.chunk_samples = {0: 0}
        self.chunk_scans = {0: 0}
        self.scans = 0
        self.oldest = self.backlog = self.waiting = 0

    def advance(self, at: int, final: bool = False) -> None:
        """Coalesce advances while a chunk is in flight. Leave room for the tail."""
        if not self.gaps and (final or at <= self.end - 200):
            self.final = final
            self.tracks.advance(at, final=final)
            self.wake.set()

    def receive(self, frame: ClearFrame) -> None:
        self.scans += bool(frame.scan.calls)
        self.frames.add(frame.update, self.start, frame.views)

    def measure(self) -> int:
        """Include in-flight work until the entire chunk has passed validation."""
        now = _now()
        self.oldest = max(self.oldest, now - self.cursor)
        self.backlog = max(self.backlog, min(self.end, now) - self.cursor)
        return now - self.start

    async def drain(self) -> None:
        try:
            if self.reuse:
                await self.reuse.drain(self)
            else:
                await self.read_chunks()
        except CoverageGap as error:
            # A timed-out native call can still own the shared CPU lane.
            # Keep the other readers running. Never count partial work as final.
            self.measure()
            self.gaps.append(str(error))

    async def read_chunks(self) -> None:
        while True:
            await self.wake.wait()
            self.wake.clear()
            while True:
                begin = perf_counter()
                chunk = await self.tracks.read(self.receive)
                if not chunk:
                    break
                self.record(chunk, begin)
                if chunk.gaps or self.tracks.complete:
                    return
            if self.final:
                assert self.tracks.complete
                return

    def record(self, chunk, begin):
        self.service_ms.append(round((perf_counter() - begin) * 1000, 2))
        assert chunk.start_ms == self.cursor
        elapsed = self.measure()
        self.chunks.append((chunk.end_ms - self.start, elapsed))
        if chunk.gaps:
            self.gaps.extend(g.reason for g in chunk.gaps)
            return
        self.cursor = chunk.end_ms
        self.chunk_samples[self.cursor - self.start] = self.tracks.counts["samples"]
        self.chunk_scans[self.cursor - self.start] = self.scans
        if not self.tracks.complete:
            # Age of the first picture waiting behind this completed chunk.
            self.waiting = max(self.waiting, self.start + elapsed - self.cursor)

    def progress(self, *, scanning=True) -> dict:
        # Count only whole validated chunks while Fluent is active. Exclude
        # waiting for input and faster work after the last input.
        covered = work = 0
        for (end, elapsed), ms in zip(self.chunks, self.service_ms, strict=True):
            if self.start + end > self.cursor or self.start + elapsed > self.end:
                break
            covered = end
            work += ms
        progress = {
            "gaps": self.gaps,
            "chunks_ms": self.chunks,
            "service_ms": self.service_ms,
            "peak_backlog_ms": self.backlog,
            "oldest_ms": self.oldest,
            "waiting_ms": self.waiting,
            "covered_ms": self.cursor - self.start,
            "covered_during_input_ms": covered,
            "under_load_fps": round(1000 * self.chunk_samples[covered] / work, 3)
            if work
            else None,
        }
        if scanning:
            # A quiet sample advances coverage without submitting a model scan.
            submitted = self.chunk_scans[covered]
            progress.update(
                scans_during_input=submitted,
                under_load_scans_s=round(1000 * submitted / work, 3) if work else None,
            )
        return progress

    def report(self, last: int | None) -> dict:
        finished = self.start + self.chunks[-1][1] if self.tracks.complete else None
        return dict(
            **self.progress(),
            complete=self.tracks.complete,
            counts=self.tracks.counts,
            scans=self.scans,
            **timing(finished, self.end, last),
            **self.frames.report(),
        )

    def stage_report(self, mode: str) -> dict:
        # Partial experiments can never report a complete replay or visit timing.
        counts = self.tracks.counts
        complete = self.tracks.complete
        report = {
            **self.progress(scanning=mode != "prepare"),
            "stage_complete": complete,
            "drain_ms": self.start + self.chunks[-1][1] - self.end
            if complete
            else None,
            "samples": counts["samples"],
            "unprocessed": len(self.frames.labels) - counts["samples"],
        }
        if mode == "prepare":
            report["decoded"] = counts["decoded"]
        else:
            report.update(
                self.frames.report(),
                scans=self.scans,
                packets=counts["decoded"],
            )
        return report


def timing(finished: int | None, end: int, last: int | None) -> dict:
    # No SQL writer. Project quiet closure only if Fluent had a reliable sighting.
    lag = finished - end if finished is not None else None
    sighting = finished - last if finished is not None and last is not None else None
    return {
        "from_end_ms": lag,
        "from_last_ms": sighting,
        "from_close_ms": sighting - DEFAULT_POLICY.quiet_s * 1000
        if sighting is not None
        else None,
        "by_seconds": [
            lag is not None and lag <= seconds * 1000 for seconds in (1, 3, 5)
        ],
    }


async def visit(
    name: str,
    scene: Scene,
    pool: TrialPool,
    clear_pool: TrialPool,
    mode: str,
    fps: int,
    stall: bool,
    samples: list[bytes] | None = None,
    reuse: bool = False,
) -> dict:
    """Follow the live camera loop with scripted bounds and no history writer."""
    low, high, labels = scene
    streams = [Stream(camera=name, role="sub", source=low, masks=MASKS, detect_fps=10)]
    if mode != "fluent":
        streams.append(
            Stream(
                camera=name,
                role="main",
                source=high.with_name("stall.ts") if stall else high,
                masks=MASKS,
                ring=RingLimits(
                    seconds=RING.pre_roll_s + RING.post_roll_s,
                    bytes=RING.ring_mib << 20,
                ),
            )
        )
    profile = camera(preferred="cpu", activity={"focus": True})
    profile = replace(
        profile,
        camera=profile.camera.model_copy(update={"id": name}),
        binding=profile.binding.model_copy(update={"camera": name}),
        masks=MASKS,
    )
    scanner = Scanner(profile, pool)
    gate = (
        DetailMotion(profile.camera.detector.delta)
        if mode in ("gate", "search")
        else None
    )
    tracker = Tracker(name)
    live = Score(labels)
    counts = Counter()
    replay = ordinary = persistent = None
    task = None
    peak_bytes = 0
    async with Supervisor(streams, Limits(reconnect=False, decoders=1)) as capture:
        sub = capture.buffers[name, "sub"]
        main = capture.buffers.get((name, "main"))
        start = sub.start_ms + LEAD_MS
        try:
            while frame := await capture.next():
                at = frame.observed_ms
                if at < start:
                    continue
                now = _now()
                update = await analyze(
                    frame, capture.current, scanner, tracker, counts, now, now - at
                )
                live.add(update, start)
                if ordinary is None and (
                    scanner.activity.started_ms is not None or update.associations
                ):
                    ordinary = at - start
                if (
                    gate
                    and gate.select(frame.sample.data, PLANE.sub, at)
                    and persistent is None
                ):
                    persistent = at - start
                if not main:
                    continue
                peak_bytes = max(peak_bytes, main.ring.size)
                if replay:
                    replay.advance(at)
                elif (
                    (ordinary is not None or persistent is not None)
                    and 200 <= at - start <= 2000
                    and capture.current(frame)
                ):
                    replay = Replay(
                        start,
                        labels,
                        capture,
                        profile,
                        clear_pool,
                        frame,
                        fps,
                        mode == "search",
                        samples,
                        reuse,
                    )
                    task = asyncio.create_task(replay.drain())
            if replay:
                replay.advance(replay.end - 200, final=True)
                await task
        finally:
            scanner.stop()
            tracker.stop()
            if task and not task.done():
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)
        assert (
            sub.counts["ended"]
            and not sub.counts["stale"]
            and not sub.counts["expired"]
        ), sub.counts
        assert sub.counts["received"] == len(labels) + LEAD_MS // 100
        assert 0 <= len(labels) - live.samples <= sub.counts["overwritten"]
        if main:
            assert main.counts["stall" if stall else "ended"], main.counts
            assert not main.counts["stale"] and peak_bytes <= main.ring.limits.bytes
        stage = mode in ("prepare", "scan")
        return {
            "camera": name,
            "overwritten": len(labels) - live.samples,
            "live": live.report(),
            "analysis": counts,
            "preview": dict(sub.counts),
            "main": dict(main.counts) if main else None,
            "ring_peak_bytes": peak_bytes,
            "ordinary_ms": ordinary,
            "persistent_ms": persistent,
            "replay": replay.report(live.last) if replay and not stage else None,
            "stage": replay.stage_report(mode) if replay and stage else None,
        }


async def trial(
    model: Path,
    cpu: CpuDetector,
    scene: Scene,
    case: str,
    codec: str,
    count: int,
    mode: str,
    fps: int = 10,
    *,
    threaded: bool = False,
    profile: bool = False,
    bands: bool = False,
    heap: bool = False,
    dedicated: bool = False,
    combined: bool = False,
    parallel: bool = False,
    reuse: bool = False,
    samples: list[bytes] | None = None,
) -> dict:
    """Time loaded detectors through drain. Limit combined trials to one camera."""
    names = [f"cam{i}" for i in range(count)]
    if reuse and (not parallel or profile):
        raise ValueError("worker reuse requires unprofiled parallel Clear calls")
    if parallel and not combined:
        raise ValueError("parallel Clear calls require combined replay")
    if combined:
        if (
            count != 1
            or fps != 10
            or (profile and case != "sustained")
            or samples is not None
            or mode not in ("replay", "gate", "search")
        ):
            raise ValueError("combined replay requires one full 10 fps trial")
        threaded = bands = heap = dedicated = True
    elif dedicated and (mode != "scan" or count != 1 or fps != 10):
        raise ValueError("dedicated CPU requires one ready walk at 10 fps")
    extra = (
        TrialPool(names, model, CpuDetector(model), parallel=parallel)
        if dedicated
        else None
    )
    usage = Usage(threaded, profile, bands, heap, combined, reuse)
    begin, parent, children = perf_counter(), process_time(), child_cpu()
    monitor = asyncio.create_task(usage.monitor())
    try:
        with (
            patch("haven_camera.ingest.worker", usage.watch),
            patch("haven_camera.recovery.worker", usage.watch),
            patch("haven_camera.ingest.decode", usage.profile.decode)
            if usage.profile
            else nullcontext(),
        ):
            async with (
                TrialPool(names, model, cpu) as pool,
                extra or nullcontext(pool) as clear_pool,
            ):
                cameras = await asyncio.gather(
                    *(
                        visit(
                            name,
                            scene,
                            pool,
                            clear_pool,
                            mode,
                            fps,
                            case == "stall" and i == 0,
                            samples,
                            reuse,
                        )
                        for i, name in enumerate(names)
                    )
                )
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
    assert not usage.children
    pools = (pool, clear_pool) if dedicated else (pool,)
    hz = os.sysconf("SC_CLK_TCK")
    timings = dict(usage.timings or {})
    return {
        "case": case,
        "codec": codec,
        "mode": mode,
        "fps": fps,
        "clear_threads": 0 if mode == "scan" else 4 if threaded else 1,
        "resize_bands": (BANDS if bands else 1)
        if mode == "prepare" or combined
        else None,
        "heap_reuse": heap if mode == "prepare" or combined else None,
        "combined": combined,
        "overlap_profile": usage.profile.report(cameras[0]["replay"])
        if usage.profile
        else None,
        "parallel_calls": parallel,
        "worker_reuse": reuse,
        "recovery_ms": usage.recovery_ms,
        "cpu_sessions": len(pools) + int(parallel),
        "peak_parent_threads": usage.parent_threads,
        "clear_wait_s": round(clear_pool.clear_wait, 3),
        "clear_pair_scans": len(clear_pool.clear_pairs),
        "clear_pair_s": round(sum(clear_pool.clear_pairs), 3),
        "wait_ms": {
            role: percentiles([t * 1000 for t in times])
            for lane in pools
            for role, times in lane.waits.items()
        },
        "native_minor_faults": timings.pop("native_minor_faults", None),
        "clear_stages_s": {k: round(v, 3) for k, v in timings.items()},
        "duration_ms": len(scene[2]) * 100,
        "wall_s": round(perf_counter() - begin, 3),
        "parent_s": round(process_time() - parent, 3),
        "children_s": round(child_cpu() - children, 3),
        "unpack_s": round(sum(u + s for _, u, s in usage.cpu.values()) / hz, 3),
        "unpack_system_s": round(sum(s for _, _, s in usage.cpu.values()) / hz, 3),
        "unpack_minor_faults": sum(f for f, _, _ in usage.cpu.values()),
        "peak_mib": round(usage.peak * os.sysconf("SC_PAGE_SIZE") / 2**20, 1),
        "inference_s": {
            k: round(v, 3) for lane in pools for k, v in lane.service.items()
        },
        "calls": sum((lane.calls for lane in pools), Counter()),
        "pool": sum((lane.counts for lane in pools), Counter()),
        "first_ms": percentiles(
            [
                c["live"]["first_track_ms"]
                for c in cameras
                if c["live"]["first_track_ms"] is not None
            ]
        ),
        "person_ms": percentiles(
            [
                t
                for c in cameras
                for k, t in c["live"]["first_ms"].items()
                if k.startswith(("outbound", "return"))
            ]
        ),
        "cameras": cameras,
    }


def comparisons(case: str) -> tuple[str, ...]:
    if case in ("quiet", "busy", "sustained"):
        return (
            ("fluent", "replay", "search") if case == "busy" else ("fluent", "replay")
        )
    if case == "stall":
        return ("replay",)
    return ("replay", "gate", "search")


async def stages(
    model: Path,
    cpu: CpuDetector,
    scene: Scene,
    case: str,
    codec: str,
    comparison: str,
    profile: bool,
):
    """Fluent alone, then preparation and ready scans alongside Fluent."""
    assert case in ("busy", "sustained")
    args = model, cpu, scene, case, codec, 1
    print(json.dumps(await trial(*args, "fluent")), flush=True)
    samples = []
    # Each adjacent pair differs by just one experimental change.
    variants = {
        "stages": ("whole",),
        "resize": ("whole", "bands"),
        "heap": ("bands", "heap"),
        "detectors": ("bands", "heap"),
    }
    for variant in variants[comparison]:
        prep = await trial(
            *args,
            "prepare",
            threaded=True,
            profile=profile,
            bands=variant != "whole",
            heap=variant == "heap",
            samples=samples,
        )
        print(json.dumps(prep), flush=True)
        stage = prep["cameras"][0]["stage"]
        if not stage or stage["covered_ms"] < 100 * WALK_SAMPLES:
            raise ValueError("preparation did not validate the first generated cycle")
    if comparison == "detectors" and not stage["stage_complete"]:
        raise ValueError("detector comparison requires complete heap preparation")
    for dedicated in (False, True) if comparison == "detectors" else (False,):
        ready = ReadyWalk(scene[1], samples)
        with (
            patch("haven_camera.ingest.decode", ready.decode),
            patch("haven_camera.clear_tracks.head_regions", lambda *_: {}),
        ):
            scan = await trial(*args, "scan", dedicated=dedicated)
        print(json.dumps(scan), flush=True)


async def compare(
    model: Path,
    scenes: dict[str, Scene],
    codec: str,
    counts: tuple[int, ...],
    fps: int,
    *,
    compare_threads: bool = False,
    compare_calls: bool = False,
    compare_workers: bool = False,
    combined: bool = False,
    profile: bool = False,
    comparison: str | None = None,
) -> None:
    """Use identical packets for each comparison and print one JSON line per run."""
    cpu = CpuDetector(model)
    for case, scene in scenes.items():
        if comparison:
            await stages(model, cpu, scene, case, codec, comparison, profile)
            continue
        for n in counts:
            modes = comparisons(case)
            if combined and case == "sustained":
                modes += ("search",)
            for mode in modes:
                variants = (False,)
                if (
                    combined
                    and (profile or compare_calls or compare_workers)
                    and mode != "fluent"
                ):
                    # Pair each variant with the same uninstrumented packets.
                    # Reverse order on the second codec.
                    variants = (False, True) if codec == "hevc" else (True, False)
                elif compare_threads and mode != "fluent":
                    variants = (False, True)
                for candidate in variants:
                    result = await trial(
                        model,
                        cpu,
                        scene,
                        case,
                        codec,
                        n,
                        mode,
                        fps,
                        threaded=compare_threads and candidate,
                        profile=profile and (not combined or candidate),
                        parallel=(compare_calls and candidate)
                        or (compare_workers and mode != "fluent"),
                        reuse=compare_workers and candidate,
                        combined=combined and mode != "fluent",
                    )
                    print(json.dumps(result), flush=True)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("hevc", "h264"))
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--cameras", type=int, choices=(1, 3))
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--combined",
        action="store_true",
        help="Overlap supervised Clear preparation with dedicated scans on one camera",
    )
    group.add_argument(
        "--stages",
        action="store_const",
        dest="comparison",
        const="stages",
        help="Measure four-thread preparation and ready scans separately with Fluent",
    )
    group.add_argument(
        "--compare-resize",
        action="store_const",
        dest="comparison",
        const="resize",
        help="Repeat four-thread preparation with a four-band AREA resize before scanning",
    )
    group.add_argument(
        "--compare-heap",
        action="store_const",
        dest="comparison",
        const="heap",
        help="Repeat four-band preparation with glibc heap reuse before scanning",
    )
    group.add_argument(
        "--compare-detectors",
        action="store_const",
        dest="comparison",
        const="detectors",
        help="Compare shared and dedicated CPU scans on identical heap previews",
    )
    group.add_argument(
        "--compare-threads",
        action="store_true",
        help="Repeat replay with four Clear decoder threads",
    )
    measurement = parser.add_mutually_exclusive_group()
    measurement.add_argument(
        "--profile-clear", action="store_true", help="Time completed Clear exchanges"
    )
    measurement.add_argument(
        "--compare-calls",
        action="store_true",
        help="Pair serial and parallel two-image Clear scans in --combined replay",
    )
    measurement.add_argument(
        "--compare-workers",
        action="store_true",
        help="Pair fresh and reused children with parallel calls in --combined replay",
    )
    parser.add_argument(
        "--fps", type=int, choices=(10, 5), default=10, help="Clear only"
    )
    options = parser.parse_args()
    if options.compare_calls and not options.combined:
        parser.error("--compare-calls requires --combined")
    if options.compare_workers and not options.combined:
        parser.error("--compare-workers requires --combined")
    if (
        options.combined or options.comparison in ("heap", "detectors")
    ) and not HEAP_SUPPORTED:
        parser.error("heap comparison requires Linux with glibc")
    if options.combined:
        if options.cameras == 3 or options.fps != 10:
            parser.error("combined replay requires one camera at 10 fps")
        if options.profile_clear:
            options.case = options.case or ["sustained"]
            if options.case != ["sustained"]:
                parser.error("combined profiling requires --case sustained")
        options.cameras = 1
    if options.comparison:
        options.case = options.case or ["busy", "sustained"]
        if (
            options.cameras == 3
            or options.fps != 10
            or (options.profile_clear and options.case != ["busy"])
            or set(options.case) - {"busy", "sustained"}
        ):
            parser.error(
                "stages require one camera and 10 fps walks. Profile --case busy only"
            )
        options.cameras = 1
    model = Path(os.environ["HAVEN_CAMERA_TEST_MODEL"])
    counts = (options.cameras,) if options.cameras else (1, 3)
    for codec in [options.codec] if options.codec else ("hevc", "h264"):
        with tempfile.TemporaryDirectory() as root:
            with ProcessPoolExecutor(1, mp_context=get_context("spawn")) as executor:
                scenes = executor.submit(
                    fixtures, Path(root), codec, options.case or CASES
                ).result()
            asyncio.run(
                compare(
                    model,
                    scenes,
                    codec,
                    counts,
                    options.fps,
                    compare_threads=options.compare_threads,
                    compare_calls=options.compare_calls,
                    compare_workers=options.compare_workers,
                    combined=options.combined,
                    profile=options.profile_clear,
                    comparison=options.comparison,
                )
            )


if __name__ == "__main__":
    run()
