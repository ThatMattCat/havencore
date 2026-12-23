"""Paced, generated input only. No live endpoints, USB, identity or visit writes."""

import argparse
import asyncio
import json
import os
import tempfile
from collections import Counter, defaultdict
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager, suppress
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
from replay_worker import experiment
from stream_choice import MASKS, PLANE, generate

from haven_camera.benchmark import camera
from haven_camera.clear_detail import DetailMotion, tentative_type
from haven_camera.clear_tracks import ClearFrame, ClearTracks
from haven_camera.coral import CoralPool, CoverageGap
from haven_camera.cpu import CpuDetector
from haven_camera.detection import Scanner
from haven_camera.domain import Detection
from haven_camera.ingest import Limits, Supervisor, _now
from haven_camera.settings import PROFILES, EffectiveCamera
from haven_camera.shadow import analyze
from haven_camera.tracking import Tracker, Update
from haven_camera.video import RingLimits, Stream, Video
from haven_camera.visits import DEFAULT_POLICY
from haven_camera.walk import percentiles
from haven_camera.worker import worker

CASES = ("quiet", "busy", "sustained", "stall", "bicycle", "weak_clutter", "car")
Labels = list[dict[str, Detection]]
Scene = tuple[Path, Path, Labels]
LEAD_MS = 1000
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
                    f"{name}_{i // 40}": box
                    for name, box in reference(i % 40, False, False).items()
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


class TrialPool(CoralPool):
    """CPU only. One Clear consumer per camera joins the same FIFO as live scans."""

    def __init__(self, cameras: list[str], model: Path, cpu: CpuDetector):
        super().__init__(cameras, None, model, cpu)
        self.service = Counter()
        self.calls = Counter()
        self.clear_wait = 0.0

    async def detect_frame(self, source, images, current, deadline):
        if source.stream[1] == "sub":
            return await super().detect_frame(source, images, current, deadline)
        # Live admission intentionally accepts only sub. Keep the original
        # Clear timestamp and the shared lock, model and absolute scan deadline.
        assert source.stream[0] in self._cameras and source.stream[1] == "main"
        assert self.active == "cpu" and 1 <= len(images) <= 2
        start = perf_counter()
        async with self._lock:
            self.clear_wait += perf_counter() - start
            return await self._dispatch(source, images, current, deadline)

    async def _dispatch(self, source, images, current, deadline):
        role = source.stream[1]
        start = perf_counter()
        try:
            result = await super()._dispatch(source, images, current, deadline)
            self.calls[role] += len(images)
            return result
        finally:
            self.service[role] += perf_counter() - start


class Usage:
    """Linux RSS for this process and its own readers and recovery children."""

    def __init__(self, threaded, profile):
        self.threaded = threaded
        self.timings = Counter() if profile else None
        self.children = {}
        self.peak = 0
        self.cpu = {}

    @asynccontextmanager
    async def watch(self, module):
        instrument = module == "haven_camera.unpack" and (
            self.threaded or self.timings is not None
        )
        async with (
            experiment(self.threaded, self.timings) if instrument else worker(module)
        ) as child:
            self.children[child.pid] = module
            try:
                yield child
            finally:
                self.sample()
                self.children.pop(child.pid)

    def sample(self):
        """Read Linux stat fields 14, 15 and 24 for CPU ticks and RSS pages."""
        rss = 0
        for pid in (os.getpid(), *self.children):
            try:
                # Process names in field 2 can contain spaces.
                fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except (FileNotFoundError, ProcessLookupError):
                continue
            rss += int(fields[21])
            if pid in self.children:
                self.cpu[pid] = (self.children[pid], int(fields[11]) + int(fields[12]))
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
    ):
        self.start = self.cursor = start
        self.end = start + 100 * len(labels)
        self.frames = Score(labels)
        self.tracks = ClearTracks(
            capture,
            PLANE.model_copy(update={"camera": profile.camera.id}),
            trigger,
            profile,
            pool,
            fps=fps,
            detail=detail,
            pre_ms=trigger.observed_ms - start - 100,
            skew_ms=100,
            tail_ms=100,
        )
        self.wake = asyncio.Event()
        self.final = False
        self.gaps = []
        self.chunks = []
        self.oldest = self.backlog = self.waiting = 0

    def advance(self, at: int, final: bool = False) -> None:
        """Coalesce advances while a chunk is in flight. Leave room for the tail."""
        if not self.gaps and (final or at <= self.end - 200):
            self.final = final
            self.tracks.advance(at, final=final)
            self.wake.set()

    def receive(self, frame: ClearFrame) -> None:
        self.frames.add(frame.update, self.start, frame.views)

    def measure(self) -> int:
        """Include in-flight work until the entire chunk has passed validation."""
        now = _now()
        self.oldest = max(self.oldest, now - self.cursor)
        self.backlog = max(self.backlog, min(self.end, now) - self.cursor)
        return now - self.start

    async def drain(self) -> None:
        try:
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
            while chunk := await self.tracks.read(self.receive):
                assert chunk.start_ms == self.cursor
                elapsed = self.measure()
                self.chunks.append((chunk.end_ms - self.start, elapsed))
                if chunk.gaps:
                    self.gaps.extend(g.reason for g in chunk.gaps)
                    return
                self.cursor = chunk.end_ms
                if self.tracks.complete:
                    return
                # Age of the first picture waiting behind this completed chunk.
                self.waiting = max(self.waiting, self.start + elapsed - self.cursor)
            if self.final:
                assert self.tracks.complete
                return

    def report(self, last: int | None) -> dict:
        finished = self.start + self.chunks[-1][1] if self.tracks.complete else None
        return dict(
            complete=self.tracks.complete,
            gaps=self.gaps,
            chunks_ms=self.chunks,
            peak_backlog_ms=self.backlog,
            oldest_ms=self.oldest,
            waiting_ms=self.waiting,
            covered_ms=self.cursor - self.start,
            counts=self.tracks.counts,
            **timing(finished, self.end, last),
            **self.frames.report(),
        )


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
    name: str, scene: Scene, pool: TrialPool, mode: str, fps: int, stall: bool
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
    async with Supervisor(streams, Limits(reconnect=False)) as capture:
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
                        pool,
                        frame,
                        fps,
                        mode == "search",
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
            "replay": replay.report(live.last) if replay else None,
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
) -> dict:
    """Run overlapping cameras against one loaded detector, including drain time."""
    names = [f"cam{i}" for i in range(count)]
    usage = Usage(threaded, profile)
    begin, parent, children = perf_counter(), process_time(), child_cpu()
    monitor = asyncio.create_task(usage.monitor())
    try:
        with (
            patch("haven_camera.ingest.worker", usage.watch),
            patch("haven_camera.recovery.worker", usage.watch),
        ):
            async with TrialPool(names, model, cpu) as pool:
                cameras = await asyncio.gather(
                    *(
                        visit(name, scene, pool, mode, fps, case == "stall" and i == 0)
                        for i, name in enumerate(names)
                    )
                )
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
    assert not usage.children
    return {
        "case": case,
        "codec": codec,
        "mode": mode,
        "fps": fps,
        "clear_threads": 4 if threaded else 1,
        "clear_wait_s": round(pool.clear_wait, 3),
        "clear_stages_s": {k: round(v, 3) for k, v in (usage.timings or {}).items()},
        "duration_ms": len(scene[2]) * 100,
        "wall_s": round(perf_counter() - begin, 3),
        "parent_s": round(process_time() - parent, 3),
        "children_s": round(child_cpu() - children, 3),
        "unpack_s": round(
            sum(
                t for module, t in usage.cpu.values() if module == "haven_camera.unpack"
            )
            / os.sysconf("SC_CLK_TCK"),
            3,
        ),
        "peak_mib": round(usage.peak * os.sysconf("SC_PAGE_SIZE") / 2**20, 1),
        "inference_s": {k: round(v, 3) for k, v in pool.service.items()},
        "calls": pool.calls,
        "pool": pool.counts,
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


async def compare(
    model: Path,
    scenes: dict[str, Scene],
    codec: str,
    counts: tuple[int, ...],
    fps: int,
    *,
    compare_threads: bool = False,
    profile: bool = False,
) -> None:
    """Use identical packets for each comparison and print one JSON line per run."""
    cpu = CpuDetector(model)
    for case, scene in scenes.items():
        for n in counts:
            for mode in comparisons(case):
                repeat = compare_threads and mode != "fluent"
                for threaded in (False, True) if repeat else (False,):
                    result = await trial(
                        model,
                        cpu,
                        scene,
                        case,
                        codec,
                        n,
                        mode,
                        fps,
                        threaded=threaded,
                        profile=profile,
                    )
                    print(json.dumps(result), flush=True)


def run() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=("hevc", "h264"))
    parser.add_argument("--case", choices=CASES, action="append")
    parser.add_argument("--cameras", type=int, choices=(1, 3))
    parser.add_argument(
        "--compare-threads",
        action="store_true",
        help="Repeat replay with four Clear decoder threads",
    )
    parser.add_argument(
        "--profile-clear", action="store_true", help="Time completed Clear exchanges"
    )
    parser.add_argument(
        "--fps", type=int, choices=(10, 5), default=10, help="Clear only"
    )
    options = parser.parse_args()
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
                    profile=options.profile_clear,
                )
            )


if __name__ == "__main__":
    run()
