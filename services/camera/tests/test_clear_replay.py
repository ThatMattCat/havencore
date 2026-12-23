"""Generated closed GOPs, a simulated arrival clock and real recovery children."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from haven_camera.clear_replay import Chunk, ClearReplay
from haven_camera.face_views import Calibration
from haven_camera.ingest import Buffer, Limits, Supervisor, _decoder, _now, _read
from haven_camera.settings import Region
from haven_camera.video import Gap, RingLimits, Stream

PLANE = Calibration(camera="panorama", sub=(256, 72), main=(512, 144))
MARGINS = {"pre_ms": 300, "tail_ms": 300, "skew_ms": 200}
MASKS = (
    Region(polygon=[[0, 0], [0.1, 0], [0.1, 1], [0, 1]]),
    Region(polygon=[[0.9, 0], [1, 0], [1, 1], [0.9, 1]]),
)


def generate(path, size, hevc=False, paint=None, ticks=121):
    """Two short passes. Gray level numbers each frame in the four-second trial."""
    import av

    with av.open(str(path), "w") as output:
        video = output.add_stream("libx265" if hevc else "libx264", rate=10)
        video.width, video.height = size
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 1
        video.options = (
            {"g": "20", "bf": "2", "sc_threshold": "0", "b_strategy": "0"}
            if not hevc
            else {
                "x265-params": (
                    "pools=none:frame-threads=1:wpp=0:log-level=error:"
                    "open-gop=0:scenecut=0:keyint=20:bframes=2:b-adapt=0"
                )
            }
        )
        for t in range(ticks):
            frame = av.VideoFrame(*size, "yuv420p")
            frame.pts = t
            for i, plane in enumerate(frame.planes):
                plane.update(
                    bytes([128 if i else 32 + (t % 41) * 4]) * plane.buffer_size
                )
            if paint:
                paint(frame, t)
            elif 10 <= t < 14 or 24 <= t < 28:
                y = frame.planes[0]
                for row in range(size[1] // 3, 2 * size[1] // 3):
                    x = row * y.line_size + size[0] * (3 + t % 4) // 10
                    memoryview(y)[x : x + 24] = bytes([235]) * 24
            for p in video.encode(frame):
                output.mux(p)
        for p in video.encode(None):
            output.mux(p)


async def read(stream):
    async with _decoder(stream, 0) as pipe:
        data = []
        while sample := await _read(pipe, stream):
            data.append(sample)
        return data


class Timeline:
    """Drive the normal buffers with the generated samples. No second RGB queue."""

    def __init__(
        self, streams, samples, *, unknown=False, drop=None, cap=1 << 20, cadence=False
    ):
        low, high = (s.model_copy(deep=True) for s in streams)
        high = high.model_copy(
            update={"ring": RingLimits(seconds=6, bytes=cap, packet_jitter_ms=25)}
        )
        self.capture = Supervisor([low, high])
        self.start = self.now = _now()
        self.sub = self.capture.buffers[low.key] = Buffer(low, Limits(), self.start)
        self.main = self.capture.buffers[high.key] = Buffer(high, Limits(), self.start)
        self.samples = samples
        self.unknown, self.drop, self.cadence = unknown, drop, cadence
        self.index = 0

    def until(self, ms):
        while self.index <= ms // 100:
            i = self.index
            self.index += 1
            for buffer, samples in zip(
                (self.main, self.sub), self.samples, strict=True
            ):
                if buffer is self.main and i == self.drop:
                    continue
                sample = samples[i]
                h = sample.header
                # Arrival jitter without a common presentation clock in the
                # unknown case. Main PTS then leads Fluent by two frame periods.
                jitter = 0 if not i % 10 else (15 if i % 2 else -15)
                arrival = self.start + h.arrival_ms + jitter
                at = self.start + h.presentation_ms
                duration = h.duration_ms
                if buffer is self.main and self.cadence:
                    if h.pts == 2400:
                        duration = 125
                    if h.pts == 2500:
                        at += 25
                        duration = 75
                header = h.model_copy(
                    update={
                        "arrival_ms": arrival,
                        "presentation_ms": None if self.unknown else at,
                        "duration_ms": duration,
                    }
                )
                buffer.push(replace(sample, header=header), arrival)
                self.now = arrival
        return self.sub.take(self.now)

    def open(self, trigger, **options):
        with patch("haven_camera.ingest._now", return_value=self.now):
            return ClearReplay(self.capture, PLANE, trigger, **(MARGINS | options))


def make_feeds(root, paint=None, *, ticks=121, plane=PLANE, masks=MASKS):
    feeds = {}
    low = root / "sub.mkv"
    generate(low, plane.sub, ticks=ticks)
    sub = Stream(
        camera=plane.camera, role="sub", source=low, masks=masks, detect_fps=10
    )
    preview = asyncio.run(read(sub))
    for codec in ("h264", "hevc"):
        path = root / (codec + ".mkv")
        generate(path, plane.main, hevc=codec == "hevc", paint=paint, ticks=ticks)
        main = Stream(
            camera=plane.camera,
            role="main",
            source=path,
            masks=masks,
            ring=RingLimits(seconds=6, bytes=1 << 20),
        )
        feeds[codec] = (sub, main), (asyncio.run(read(main)), preview)
    return feeds


@unittest.skipUnless(find_spec("av"), "requires video extra")
class ClearTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name))

    async def test_three_seconds_late_reordered_masked_before_motion_through_tail(self):
        for codec, feed in self.feeds.items():
            for unknown in (False, True):
                with self.subTest(codec=codec, unknown=unknown):
                    await self.check_recovery(codec, feed, unknown)

    async def check_recovery(self, codec, feed, unknown):
        clock = Timeline(*feed, unknown=unknown)
        trigger = clock.until(1000)
        replay = clock.open(trigger)
        latest = clock.until(4000)
        t = clock.start
        ring = clock.main.ring
        self.assertEqual((len(ring), clock.main.pending_bytes), (41, 0))
        self.assertEqual(ring._packet(1).sample.header.codec, codec)
        self.assertEqual(ring.plan(t + 500, t + 1900)[0], (1, False))
        self.assertEqual(clock.now - trigger.observed_ms, 3000)
        with patch("haven_camera.ingest._now", return_value=clock.now):
            self.assertFalse(clock.capture.current(trigger))
            self.assertIsNone(clock.capture.aligned_time(trigger))
            self.assertTrue(clock.capture.current(latest))
            if unknown:
                self.assertIsNone(clock.capture.aligned_time(latest))
        with self.assertRaises(ValueError):
            clock.open(trigger)
        replay.advance(t + 1400, final=True)
        stamps, numbers, motion = [], [], []

        def inspect(picture):
            self.assertEqual((picture.width, picture.height), PLANE.main)
            self.assertEqual(picture.stream, (PLANE.camera, "main"))
            self.assertEqual(picture.uncertainty_ms, None if unknown else 1)
            self.assertEqual(picture.rgb[:3], bytes(3))
            self.assertEqual(picture.rgb[-3:], bytes(3))
            row = picture.width * 3
            self.assertGreater(picture.rgb[row // 2], 0)
            # Limited range Y to RGB, separate from the moving patch.
            level = round((picture.rgb[row // 2] * 219 / 255 - 16) / 4)
            numbers.append(level)
            if max(picture.rgb[72 * row : 73 * row]) > 230:
                motion.append(level)
            stamps.append(picture.timestamp())

        result = await replay.read(inspect)
        self.assertEqual(result, Chunk(t + 500, t + 1900, ()))
        self.assertTrue(replay.complete)
        self.assertIsNone(await replay.read(self.fail))
        self.assertEqual(
            [s.observed_ms - t for s in stamps], list(range(500, 1900, 100))
        )
        self.assertNotEqual(
            [s.sequence for s in stamps], sorted(s.sequence for s in stamps)
        )
        shift = 2 if unknown else 0
        self.assertEqual(numbers, list(range(5 - shift, 19 - shift)))
        self.assertEqual(motion, [10, 11, 12, 13])
        self.assertEqual(clock.main.counts["opens"], 0)
        self.assertFalse(clock.capture._jobs)

    async def test_neighbors_touch_or_overlap_both_directions(self):
        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                clock = Timeline(*feed)
                t = clock.start
                trigger = clock.until(1000)
                first = clock.open(trigger)
                conflict = clock.open(trigger)
                other = clock.until(2400)
                second = clock.open(other, previous_end_ms=t + 1400)
                mixed = clock.open(other, previous_end_ms=t + 1401)
                clock.until(4000)
                first.advance(t + 1400, final=True, next_start_ms=t + 2400)
                second.advance(t + 2800, final=True)
                conflict.advance(t + 1400, final=True, next_start_ms=t + 2399)
                mixed.advance(t + 2800, final=True)
                for replay in (conflict, mixed):
                    chunk = await replay.read(self.fail)
                    self.assertEqual(
                        chunk.gaps, (Gap("neighbor", chunk.start_ms, chunk.end_ms),)
                    )
                    self.assertFalse(replay.complete)
                for replay, start in ((first, 500), (second, 1900)):
                    ticks = []
                    chunk = await replay.read(
                        lambda p, ticks=ticks, t=t: ticks.append(p.observed_ms - t)
                    )
                    self.assertEqual(chunk.gaps, ())
                    self.assertTrue(replay.complete)
                    self.assertEqual(ticks, list(range(start, start + 1400, 100)))

    async def test_loss_and_eviction_keep_only_the_next_decodable_group(self):
        for codec, feed in self.feeds.items():
            packets = feed[1][0]
            cap = sum(len(s.data) + len(s.parameters) for s in packets[20:41])
            for cause in ("loss", "bytes", "age"):
                with self.subTest(codec=codec, cause=cause):
                    clock = Timeline(
                        *feed,
                        drop=10 if cause == "loss" else None,
                        cap=cap if cause == "bytes" else 1 << 20,
                    )
                    t = clock.start
                    replay = clock.open(clock.until(1000))
                    clock.until(4000)
                    ring = clock.main.ring
                    if cause == "age":
                        ring.expire(t + 6000)
                    reason = {"loss": "gap", "bytes": "pressure", "age": "expired"}[
                        cause
                    ]
                    self.assertGreater(ring.counts[reason], 0)
                    if cause != "loss":
                        self.assertEqual((ring.oldest_ms, len(ring)), (t + 2000, 21))
                    replay.advance(t + 1900, final=True)
                    ticks = []
                    chunk = await replay.read(
                        lambda p, ticks=ticks, t=t: ticks.append(p.observed_ms - t)
                    )
                    left = 1000 if cause == "loss" else 500
                    self.assertEqual(chunk.gaps, (Gap("missing", t + left, t + 2000),))
                    self.assertEqual(
                        ticks, [*range(500, left, 100), *range(2000, 2400, 100)]
                    )
                    self.assertFalse(replay.complete)

    async def test_reset_either_epoch_session_mask_or_eviction_at_last_callback(self):
        for codec, feed in self.feeds.items():
            for change in ("sub", "main", "session", "mask", "expire"):
                with self.subTest(codec=codec, change=change):
                    await self.check_invalidated(feed, change)

    async def check_invalidated(self, feed, change):
        clock = Timeline(*feed)
        t = clock.start
        replay = clock.open(clock.until(1000))
        clock.until(4000)
        replay.advance(t + 1400, final=True)
        ticks = []

        async def invalidate(p):
            ticks.append(p.observed_ms - t)
            if change == "expire" and ticks[-1] != 1800:
                return
            await asyncio.sleep(0)
            if change == "expire":
                clock.main.ring.expire(t + 6000)
            elif change == "mask":
                for b in (clock.main, clock.sub):
                    b.stream.masks[0].polygon[0][0] = 0.05
            elif change == "session":
                clock.main.session = object()
            else:
                getattr(clock, change).reset("stall", clock.now)

        chunk = await replay.read(invalidate)
        reason = {"expire": "evicted", "mask": "view"}.get(change, "reset")
        self.assertEqual(chunk.gaps, (Gap(reason, t + 500, t + 1900),))
        self.assertEqual(ticks[-1], 1800 if change == "expire" else 500)
        self.assertFalse(replay.complete)
        self.assertFalse(clock.capture._jobs)

    async def test_drain_during_motion_across_expiry_and_a_fractional_chunk_edge(self):
        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                clock = Timeline(*feed, cadence=True)
                t = clock.start
                replay = clock.open(clock.until(1000))
                stamps = []

                def receive(p, stamps=stamps):
                    stamps.append(p.timestamp())

                replay.advance(t + 2000)
                self.assertIsNone(await replay.read(self.fail))
                for end in (2700, 4700, 6700, 8700):
                    clock.until(end)
                    replay.advance(t + end)
                    chunk = await replay.read(receive)
                    self.assertEqual(chunk, Chunk(t + end - 2200, t + end - 200, ()))
                    self.assertFalse(replay.complete)
                    self.assertIsNone(await replay.read(self.fail))
                self.assertFalse(clock.capture.current(stamps[0]))
                self.assertGreater(clock.main.ring.counts["jitter"], 0)
                clock.until(11500)
                replay.advance(t + 10300, final=True)
                self.assertEqual(
                    await replay.read(receive), Chunk(t + 8500, t + 10500, ())
                )
                self.assertEqual(
                    await replay.read(receive), Chunk(t + 10500, t + 10800, ())
                )
                self.assertTrue(replay.complete)
                self.assertEqual(
                    [p.observed_ms - t for p in stamps],
                    [2525 if i == 2500 else i for i in range(500, 10800, 100)],
                )
                clock.sub.reset("format", clock.now)
                self.assertFalse(replay.complete)

    async def test_fractional_start_cannot_reach_an_earlier_visit_or_preview_epoch(
        self,
    ):
        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                clock = Timeline(*feed)
                t = clock.start
                clock.until(300)
                clock.sub.reset("stall", t + 350)
                trigger = clock.until(1000)
                between = clock.open(trigger, pre_ms=275)
                previous = clock.open(trigger, pre_ms=275, previous_end_ms=t + 25)
                old = clock.open(trigger, pre_ms=600)
                clock.until(4000)
                # Start at the picture on screen at 525 ms only when safe.
                for replay, start, first in (
                    (between, 500, 500),
                    (previous, 525, 600),
                    (old, 200, 400),
                ):
                    replay.advance(t + 1400, final=True)
                    seen = []
                    chunk = await replay.read(
                        lambda p, seen=seen: seen.append(p.observed_ms)
                    )
                    self.assertEqual(chunk.start_ms, t + start)
                    self.assertEqual(seen, list(range(t + first, t + 1900, 100)))
                    self.assertEqual(
                        chunk.gaps,
                        ()
                        if start == first
                        else (Gap("missing", t + start, t + first),),
                    )
                    self.assertEqual(replay.complete, start == first)

    async def test_require_current_camera_session_geometry_masks_and_bounded_padding(
        self,
    ):
        clock = Timeline(*self.feeds["h264"])
        trigger = clock.until(1000)
        for bad in (
            replace(trigger, session=object()),
            replace(trigger, stream=("other", "sub")),
            replace(trigger, epoch=2),
        ):
            with self.assertRaises(ValueError):
                clock.open(bad)
        for plane in (
            Calibration(camera="other", sub=PLANE.sub, main=PLANE.main),
            Calibration(camera=PLANE.camera, sub=(128, 36), main=PLANE.main),
            Calibration(camera=PLANE.camera, sub=PLANE.sub, main=(1024, 288)),
        ):
            with self.assertRaises(ValueError):
                ClearReplay(clock.capture, plane, trigger, **MARGINS)
        for key in MARGINS:
            for value in (0, -1, 2000):
                with self.assertRaises(ValueError):
                    clock.open(trigger, **{key: value})
        clock.main.stream.masks[0].polygon[0][0] = 0.05
        with self.assertRaises(ValueError):
            clock.open(trigger)

    async def test_overload_is_a_gap_and_does_not_queue_unbounded_retries(self):
        clock = Timeline(*self.feeds["hevc"])
        t = clock.start
        trigger = clock.until(1000)
        replay = clock.open(trigger)
        busy = clock.open(trigger)
        clock.until(4000)
        busy.advance(t + 1400, final=True)

        async def occupy(p):
            if p.observed_ms == t + 500:
                with self.assertRaises(RuntimeError):
                    await replay.read(self.fail)
                chunk = await busy.read(self.fail)
                self.assertEqual(chunk.gaps, (Gap("busy", t + 500, t + 1900),))

        replay.advance(t + 2700)
        self.assertEqual(await replay.read(occupy), Chunk(t + 500, t + 2500, ()))
        self.assertFalse(busy.complete)
        self.assertIsNone(await busy.read(self.fail))
        self.assertFalse(clock.capture._jobs)
        with self.assertRaises(ValueError):
            replay.advance(t + 2600)
        replay.advance(t + 3600000, final=True)
        with self.assertRaises(ValueError):
            replay.advance(t + 3600001)
        late = await replay.read(self.fail)
        self.assertEqual(late.gaps, (Gap("late", t + 2500, t + 3594500),))
        for _ in range(3):
            chunk = await replay.read(self.fail)
            self.assertEqual(chunk.end_ms - chunk.start_ms, 2000)
            self.assertEqual(
                chunk.gaps, (Gap("missing", chunk.start_ms, chunk.end_ms),)
            )
        self.assertIsNone(await replay.read(self.fail))
        self.assertFalse(replay.complete)

    async def test_duplicate_presentation_time_does_not_count_as_coverage(self):
        clock = Timeline(*self.feeds["h264"])
        packets, preview = clock.samples
        duplicate = packets[6]
        header = duplicate.header.model_copy(update={"presentation_ms": 600})
        clock.samples = (
            [*packets[:6], replace(duplicate, header=header), *packets[7:]],
            preview,
        )
        replay = clock.open(clock.until(1000))
        clock.until(4000)
        t = clock.start
        replay.advance(t + 1400, final=True)
        chunk = await replay.read(self.fail)
        self.assertEqual(chunk.gaps, (Gap("ambiguous", t + 500, t + 1900),))
        self.assertFalse(replay.complete)
