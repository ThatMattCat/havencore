"""Only generated video. Verify ownership in native pixels, including B-frames."""

import asyncio
import tempfile
import unittest
import weakref
from collections import Counter
from dataclasses import replace
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from test_clear_replay import MARGINS, MASKS, PLANE, Timeline, make_feeds
from test_ring import buffered, packet

from haven_camera import recovery
from haven_camera.domain import Detection
from haven_camera.ingest import _now
from haven_camera.video import preview_bytes

EXTRAS = all(find_spec(n) for n in ("av", "PIL", "numpy", "lap"))
if EXTRAS:
    from replay_profile import OverlapProfile
    from replay_worker import experiment
    from test_detection import Recorded

    from haven_camera.benchmark import camera
    from haven_camera.clear_tracks import ClearTracks
    from haven_camera.clear_worker import HEAP_SUPPORTED
    from haven_camera.tracking import HISTORY

    VARIANTS = [{}, {"bands": True}]
    if HEAP_SUPPORTED:
        VARIANTS.extend(
            {"bands": True, "heap": True, "overlap": overlap}
            for overlap in (False, True)
        )


def paint(frame, tick):
    """Two different luma markers exchange sides. The background numbers frames."""
    if 5 <= tick <= 18:
        y = frame.planes[0]
        x = 126 + (tick - 5) * 20
        for center, top, value in ((x, 30, 235), (512 - x, 42, 174)):
            for row in range(top, top + 70):
                start = row * y.line_size + center - 23
                memoryview(y)[start : start + 46] = bytes([value]) * 46


def row(center, label="person", score=0.95, width=0.08):
    # Whole 256 x 72 image letterboxed in a square.
    return Detection(label, score, (center - width / 2, 0.42, center + width / 2, 0.58))


def open_tracks(clock, detector, fps=10, **config):
    trigger = clock.until(1000)
    profile = replace(camera(motion=False, **config), masks=MASKS)
    with patch("haven_camera.ingest._now", return_value=clock.now):
        return ClearTracks(
            clock.capture, PLANE, trigger, profile, detector, fps=fps, **MARGINS
        )


class Protocol(unittest.IsolatedAsyncioTestCase):
    async def test_preview_bound_and_wrong_frame_or_box_never_reach_sink(self):
        self.assertEqual(preview_bytes((1536, 432), 7680, 2160), 1990656)
        for size in ((7680, 2160), (3840, 1080), (0, 2), (True, 2), (10, 2161)):
            with self.assertRaises(ValueError):
                preview_bytes(size, 7680, 2160)
        b = buffered()
        b.push(packet(_now()), _now())
        child = Mock()
        child.stdin.drain = AsyncMock()
        box = (0, 0, 1, 1)
        for reply in (
            b"[2,[1,1]]\n",
            b"[1,[1,2]]\n",
            b"[1,[1,1]]\nabc[2,[[0,0,1,1]]]\nxyz",
            b"[1,[1,1]]\nabc[1,[[1,0,2,1]]]\nxyz",
            b"[1,[1,1]]\nabc[1,[[0,0,1,1]]]\nxy",
        ):
            child.stdout = asyncio.StreamReader()
            child.stdout.feed_data(reply)
            child.stdout.feed_eof()
            preview = recovery.Preview(
                (1, 1), lambda _: True, AsyncMock(return_value=(box,))
            )
            with self.subTest(reply=reply), self.assertRaises((ValueError, EOFError)):
                await recovery.decode(
                    b.stream,
                    b.ring,
                    [(1, True)],
                    self.fail,
                    [],
                    preview=preview,
                    prepared=child,
                )


@unittest.skipUnless(EXTRAS, "requires detection and video extras")
class ClearTrackTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name), paint)

    def test_mask_native_plane_before_any_resize(self):
        import av

        from haven_camera.masking import Mask
        from haven_camera.unpack import _preview

        frame = av.VideoFrame(80, 24, "rgb24")
        plane = frame.planes[0]
        plane.update(bytes([255]) * plane.buffer_size)
        resize = frame.reformat

        def masked(*args, **kwargs):
            # Includes the boundary pixel at x=8.
            self.assertEqual(bytes(plane)[:30], bytes(27) + bytes([255]) * 3)
            return resize(*args, **kwargs)

        rgb = Mock(wraps=frame)
        rgb.planes = frame.planes
        rgb.reformat = masked
        native = Mock(width=80, height=24)
        native.reformat.return_value = rgb
        out = BytesIO()
        _preview(
            BytesIO(b"[7, []]\n"), out, 7, native, Mask(MASKS), Mask(MASKS), (40, 12)
        )
        out.seek(0)
        self.assertEqual(out.readline(), b"[7, [40, 12]]\n")
        self.assertEqual(out.read(40 * 12 * 3)[:15], bytes(15))
        self.assertEqual(out.read(), b"[7, []]\n")

    def test_reject_wrong_camera_masks_and_sample_rate(self):
        clock = Timeline(*self.feeds["h264"])
        trigger = clock.until(1000)
        profile = replace(camera(), masks=MASKS)
        other = profile.camera.model_copy(update={"id": "other"})
        for candidate, fps in (
            (replace(profile, camera=other), 10),
            (camera(), 10),
            (profile, 0),
            (profile, 31),
        ):
            with (
                patch("haven_camera.ingest._now", return_value=clock.now),
                self.assertRaisesRegex(ValueError, "scanner binding"),
            ):
                ClearTracks(
                    clock.capture,
                    PLANE,
                    trigger,
                    candidate,
                    Recorded(),
                    fps=fps,
                    **MARGINS,
                )

    @unittest.skipUnless(find_spec("onnxruntime"), "requires CPU detector")
    def test_guarded_clear_requires_its_own_cpu_policy(self):
        from haven_camera.coral import CoralPool
        from haven_camera.cpu import CpuDetector

        clock = Timeline(*self.feeds["h264"])
        trigger = clock.until(1000)
        profile = replace(
            camera(preferred="coral_usb", activity={"focus": True}), masks=MASKS
        )
        profile.camera.clear_replay = True

        def bind(backend):
            return ClearTracks(
                clock.capture, PLANE, trigger, profile, backend, **MARGINS
            )

        with patch("haven_camera.ingest._now", return_value=clock.now):
            with self.assertRaisesRegex(ValueError, "unavailable detector"):
                bind(CoralPool)
            clear = bind(CpuDetector)._scanner
        fluent = profile.camera.detector
        self.assertEqual(
            (fluent.preferred, clear._config.preferred), ("coral_usb", "cpu")
        )
        self.assertIsNot(clear._config.activity, fluent.activity)
        self.assertEqual(clear._config.activity, fluent.activity)

    async def test_crossing_reorders_packets_and_keeps_exact_native_markers(self):
        class Shapes(Recorded):
            size = 256

            async def detect(self, image, deadline):
                # Read the shoulders of one and the lower edge of the other.
                # Return detections left to right, reversing their order at the seam.
                people = []
                for y, top in ((109, 107), (145, 113)):
                    xs = [x for x in range(256) if image.getpixel((x, y))[0] > 145]
                    if xs:
                        box = (
                            min(xs) / 256,
                            top / 256,
                            (max(xs) + 1) / 256,
                            (top + 35) / 256,
                        )
                        people.append(Detection("person", 0.95, box))
                return tuple(sorted(people, key=lambda p: p.box[0]))

        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                await self.check_crossing(feed, Shapes())
            for variant in VARIANTS:
                with (
                    self.subTest(codec=codec, threads=4, **variant),
                    patch.object(
                        recovery,
                        "worker",
                        return_value=experiment(True, **variant),
                    ),
                ):
                    await self.check_crossing(feed, Shapes())

    async def test_threaded_masked_pixels_through_keyframe_and_flush(self):
        async def collect(feed, fps=10):
            clock = Timeline(*feed)
            detector = Recorded(*([(row(0.12),)] * 20))
            detector.size = 256
            tracks = open_tracks(clock, detector, fps)
            clock.until(4000)
            tracks.advance(clock.start + 2000, final=True)
            frames = []
            self.assertFalse((await tracks.read(frames.append)).gaps)
            self.assertTrue(tracks.complete)
            self.assertEqual(tracks.counts["decoded"], 20)
            self.assertEqual(tracks.counts["crops"], 2 * fps - 1)
            pixels = []
            for image, frame in zip(detector.inputs, frames, strict=True):
                self.assertEqual(image.getpixel((24, 128)), (0, 0, 0))
                views = []
                for view in frame.views:
                    self.assertEqual(view.source, frame.scan.source)
                    cut = (52 - view.region[0]) * 3
                    self.assertGreater(cut, 0)
                    self.assertEqual(view.head.rgb[:cut], bytes(cut))
                    self.assertGreater(view.head.rgb[cut], 0)
                    views.append((view.region, view.head))
                pixels.append((frame.scan.source.sequence, image.tobytes(), views))
            return pixels

        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                expected = await collect(feed)
                for variant in VARIANTS:
                    if variant.get("overlap"):
                        # Also exercise one unsampled picture after each scan,
                        # including the final delayed frames on both codecs.
                        for fps in (10, 5):
                            control = (
                                expected if fps == 10 else await collect(feed, fps)
                            )
                            child = experiment(True, **variant)
                            with patch.object(recovery, "worker", return_value=child):
                                self.assertEqual(await collect(feed, fps), control)
                            profile = OverlapProfile()
                            child = experiment(True, profile.child, **variant)
                            with (
                                patch.object(recovery, "worker", return_value=child),
                                patch("haven_camera.ingest.decode", profile.decode),
                            ):
                                self.assertEqual(await collect(feed, fps), control)
                            self.assertEqual(len(profile.child["wait"]), 2 * fps)
                            ((wall, work),) = profile.chunks
                            self.assertGreater(wall["startup"], 0)
                            self.assertGreater(wall["cleanup"], 0)
                            self.assertGreater(wall["scan"], 0)
                            self.assertGreater(work["native"], 0)
                            self.assertGreater(work["resize"], 0)
                        continue
                    timings = Counter()
                    child = experiment(True, timings, **variant)
                    with patch.object(recovery, "worker", return_value=child):
                        self.assertEqual(await collect(feed), expected)
                    if variant.get("heap"):
                        self.assertIn("native_minor_faults", timings)
                        self.assertIn("native_system", timings)
                    for stage in (
                        "decode",
                        "native_rgb",
                        "native_mask",
                        "resize",
                        "preview_mask",
                        "write",
                        "reply",
                    ):
                        self.assertGreater(timings[stage], 0)

    @unittest.skipUnless(find_spec("onnxruntime"), "requires CPU detector")
    async def test_parallel_tiles_keep_reordered_mask_edge_crops(self):
        if not HEAP_SUPPORTED:
            self.skipTest("requires glibc")
        from replay_capacity import TrialPool

        from haven_camera.cpu import CpuDetector

        class Tile(Recorded):
            manifest, size = CpuDetector.manifest, CpuDetector.size
            _busy = False

            async def detect(self, image, deadline):
                self.inputs.append(image.tobytes())
                # Only the left tile contains the scripted person. Its native
                # head straddles the mask edge at column 52.
                if image.getpixel((20, 150)) == (0, 0, 0):
                    return (row(0.21, width=0.14),)
                return ()

        async def collect(feed, parallel):
            clock = Timeline(*feed)
            left, right = Tile(), Tile()
            with patch("replay_capacity.CpuDetector", return_value=right):
                pool = TrialPool(
                    [PLANE.camera], Path("unused"), left, parallel=parallel
                )
            child = experiment(True, bands=True, heap=True, overlap=True)
            async with pool:
                tracks = open_tracks(clock, pool, preferred="cpu", layout="tiles")
                clock.until(4000)
                tracks.advance(clock.start + 2000, final=True)
                frames = []
                with patch.object(recovery, "worker", return_value=child):
                    self.assertFalse((await tracks.read(frames.append)).gaps)
                self.assertTrue(tracks.complete)
            self.assertEqual(len(pool.clear_pairs), 20)
            self.assertEqual(tracks.counts["crops"], 19)
            crops = []
            for tick, frame in enumerate(frames[1:], 6):
                (view,) = frame.views
                self.assertEqual(view.source, frame.scan.source)
                self.assertEqual(view.source.observed_ms, clock.start + tick * 100)
                cut = (52 - view.region[0]) * 3
                self.assertGreater(cut, 0)
                self.assertEqual(view.head.rgb[:cut], bytes(cut))
                level = round((view.head.rgb[cut] * 219 / 255 - 16) / 4)
                self.assertEqual(level, tick)
                crops.append((view.source.sequence, view.region, view.head))
            if parallel:
                return list(zip(left.inputs, right.inputs, strict=True)), crops
            return list(zip(left.inputs[::2], left.inputs[1::2], strict=True)), crops

        for codec, feed in self.feeds.items():
            with self.subTest(codec=codec):
                control = await collect(feed, False)
                self.assertEqual(await collect(feed, True), control)

    async def check_crossing(self, feed, detector):
        clock = Timeline(*feed)
        tracks = open_tracks(clock, detector)
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        seen = []
        sequences = []
        owners = {}

        def inspect(frame):
            stamp = frame.update.source
            tick = 5 + len(sequences)
            sequences.append(stamp.sequence)
            self.assertEqual(stamp, clock.main.ring._packet(stamp.sequence).timestamp())
            self.assertEqual(stamp, frame.scan.source)
            self.assertEqual(stamp.observed_ms, clock.start + tick * 100)
            self.assertIs(stamp.session, clock.main.session)
            self.assertEqual(stamp.stream, (PLANE.camera, "main"))
            self.assertEqual(len(frame.update.associations), 2)
            self.assertEqual(len(frame.views), 0 if tick in (5, 11, 12) else 2)
            for view in frame.views:
                self.assertEqual(view.source, stamp)
                left, top, right, bottom = view.region
                head = view.head
                self.assertEqual(
                    (head.width, head.height), (right - left, bottom - top)
                )
                self.assertEqual(len(head.rgb), head.width * head.height * 3)
                self.assertNotIn("rgb", repr(view))
                # Gray before the shoulder identifies the exact picture.
                number = round((head.rgb[3 * (head.width // 2)] * 219 / 255 - 16) / 4)
                self.assertEqual(number, tick)
                level = head.rgb[3 * (head.width * 20 + head.width // 2)]
                self.assertGreater(level, 155)
                east = level > 220
                self.assertEqual(owners.setdefault(view.key, east), east)
                x = 126 + (tick - 5) * 20
                self.assertAlmostEqual(
                    (left + right) / 2, x if east else 512 - x, delta=3
                )
                seen.append((tick, east))

        chunk = await tracks.read(inspect)
        self.assertEqual(chunk.gaps, ())
        self.assertTrue(tracks.complete)
        self.assertNotEqual(sequences, sorted(sequences))
        self.assertEqual(len(owners), 2)
        self.assertEqual(tracks.counts["ambiguous"], 4)
        self.assertEqual(seen[:2], [(6, True), (6, False)])
        self.assertEqual(seen[-2:], [(18, False), (18, True)])
        self.assertFalse(clock.capture._jobs)

    async def test_seam_and_masked_edge_bounded_regions_and_non_people(self):
        clock = Timeline(*self.feeds["hevc"])
        batch = tuple(row(x) for x in (0.12, 0.32, 0.5, 0.68, 0.88)) + (
            row(0.5, "vehicle"),
        )
        detector = Recorded(*([batch] * 7))
        detector.size = 256
        tracks = open_tracks(clock, detector, fps=5)
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        frames = []
        chunk = await tracks.read(frames.append)
        self.assertFalse(chunk.gaps)
        self.assertEqual(tracks.counts["decoded"], 14)
        self.assertEqual(
            [f.scan.source.observed_ms - clock.start for f in frames],
            list(range(500, 1900, 200)),
        )
        self.assertFalse(frames[0].views)
        self.assertEqual(tracks.counts["capacity"], 6)
        for image in detector.inputs:
            self.assertEqual(image.getpixel((24, 128)), (0, 0, 0))
            self.assertGreater(image.getpixel((28, 128))[0], 0)
        for frame in frames[1:]:
            self.assertEqual(len(frame.views), 4)
            self.assertEqual(
                [view.key for view in frame.views],
                [a.identity_key for a in frame.update.associations[:4]],
            )
            left, _, seam, _ = frame.views
            self.assertLess(seam.region[0], 256)
            self.assertGreater(seam.region[2], 256)
            cut = 52 - left.region[0]
            self.assertGreater(cut, 0)
            self.assertEqual(left.head.rgb[: cut * 3], bytes(cut * 3))
            self.assertGreater(left.head.rgb[cut * 3], 0)

    async def test_expiry_epoch_and_mask_change_during_inference(self):
        for cause in ("evicted", "reset", "view", "scan_timeout"):
            with self.subTest(cause=cause):
                await self.check_invalidation(cause)
            for variant in VARIANTS:
                if not variant.get("heap"):
                    continue
                with (
                    self.subTest(cause=cause, **variant),
                    patch.object(
                        recovery,
                        "worker",
                        return_value=experiment(True, **variant),
                    ),
                ):
                    await self.check_invalidation(cause)

    async def test_changed_session_during_crop_read_discards_the_reply(self):
        await self.check_session()
        if HEAP_SUPPORTED:
            child = experiment(True, bands=True, heap=True, overlap=True)
            with patch.object(recovery, "worker", return_value=child):
                await self.check_session()

    async def check_session(self):
        clock = Timeline(*self.feeds["hevc"])
        tracks = open_tracks(clock, Recorded((row(0.5),), (row(0.5),)))
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        read = recovery._picture
        emitted = []

        async def change_session(output, item, regions):
            if regions:
                clock.main.session = object()
            return await read(output, item, regions)

        with patch.object(recovery, "_picture", change_session):
            chunk = await tracks.read(emitted.append)
        self.assertEqual(chunk.gaps[0].reason, "reset")
        self.assertEqual(len(emitted), 1)
        self.assertFalse(emitted[0].views)
        self.assertFalse(tracks.complete)
        self.assertFalse(clock.capture._jobs)

    async def check_invalidation(self, cause):
        clock = Timeline(*self.feeds["h264"])
        detector = Recorded()
        tracks = open_tracks(clock, detector)
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        emitted = []

        async def detect(image, deadline):
            if emitted:
                if cause == "reset":
                    clock.main.reset("stall", clock.now)
                elif cause == "view":
                    clock.sub.stream.masks[0].polygon[0][0] = 0.02
                elif cause == "evicted":
                    clock.main.ring.expire(clock.start + 6000)
                else:
                    raise asyncio.TimeoutError
            return (row(0.5),)

        detector.detect = detect
        chunk = await tracks.read(emitted.append)
        self.assertEqual(chunk.gaps[0].reason, cause)
        self.assertEqual(len(emitted), 1)
        self.assertFalse(emitted[0].views)
        self.assertFalse(tracks.complete)
        self.assertIsNone(await tracks.read(self.fail))
        self.assertFalse(clock.capture._jobs)

    async def test_weak_match_and_bystander_withhold_crops_and_break_continuity(self):
        clock = Timeline(*self.feeds["h264"])
        one = (row(0.5), row(0.8, "animal"))
        detector = Recorded(
            one, one, one + (row(0.58, score=0.51),), (row(0.5, score=0.55),), one, one
        )
        tracks = open_tracks(clock, detector)
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        frames = []
        self.assertFalse((await tracks.read(frames.append)).gaps)
        self.assertEqual([len(f.views) for f in frames], [0, 1, 0, 0, 0, 1] + [0] * 8)
        self.assertEqual(tracks.counts["ambiguous"], 1)
        self.assertNotEqual(frames[1].views[0].key, frames[5].views[0].key)

    async def test_missing_packets_end_tracking_even_at_a_reduced_scan_rate(self):
        clock = Timeline(*self.feeds["hevc"], drop=11)
        tracks = open_tracks(clock, Recorded(*([(row(0.5),)] * 14)), fps=5)
        clock.until(4000)
        tracks.advance(clock.start + 1900, final=True)
        stamps = []
        chunk = await tracks.read(lambda f: stamps.append(f.update.source.observed_ms))
        self.assertEqual(chunk.gaps[0].reason, "missing")
        self.assertEqual(stamps, [clock.start + n for n in (500, 700, 900)])
        self.assertFalse(tracks.complete)
        self.assertIsNone(await tracks.read(self.fail))

    async def test_cancel_while_waiting_for_crop_decision_reaps_child(self):
        await self.check_cancel()
        for variant in VARIANTS:
            if variant.get("bands"):
                child = experiment(True, **variant)
                with patch.object(recovery, "worker", return_value=child):
                    await self.check_cancel()

    async def check_cancel(self):
        clock = Timeline(*self.feeds["hevc"])
        detector = Recorded()
        entered = asyncio.Event()

        async def hold(image, deadline):
            entered.set()
            await asyncio.Event().wait()

        detector.detect = hold
        tracks = open_tracks(clock, detector)
        clock.until(4000)
        tracks.advance(clock.start + 1400, final=True)
        task = asyncio.create_task(tracks.read(self.fail))
        await asyncio.wait_for(entered.wait(), 4)
        with self.assertRaises(RuntimeError):
            await tracks.read(self.fail)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(clock.capture._jobs)
        self.assertFalse(tracks.complete)
        self.assertIsNone(await tracks.read(self.fail))

    async def test_continuation_keeps_metadata_only_and_bounds_trails(self):
        clock = Timeline(*self.feeds["h264"])

        class Fixed(Recorded):
            async def detect(self, image, deadline):
                return (row(0.5),)

        tracks = open_tracks(clock, Fixed())
        first = None
        last = None

        def inspect(frame):
            nonlocal first, last
            if frame.views:
                if first is None:
                    first = frame.views[0].key
                else:
                    self.assertEqual(first, frame.views[0].key)
                    self.assertIsNone(last())
                last = weakref.ref(frame.views[0].head)
            self.assertLessEqual(len(frame.update.tracks[0].trail), HISTORY)
            self.assertFalse(hasattr(frame.scan.source, "rgb"))

        for end in (2700, 4700, 6700, 8700):
            clock.until(end)
            tracks.advance(clock.start + end)
            self.assertFalse((await tracks.read(inspect)).gaps)
        clock.until(11500)
        tracks.advance(clock.start + 10300, final=True)
        while chunk := await tracks.read(inspect):
            self.assertFalse(chunk.gaps)
        self.assertTrue(tracks.complete)
        self.assertEqual(tracks.counts["samples"], 103)
        self.assertEqual(tracks.counts["crops"], 102)
        self.assertIsNone(last())
        self.assertLessEqual(clock.main.ring.size, clock.main.ring.limits.bytes)
