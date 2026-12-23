"""Consecutive generated Clear chunks, including reordered keyframe prefixes."""

import asyncio
import tempfile
import unittest
import weakref
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

from test_clear_replay import MASKS, PLANE, Timeline, make_feeds
from test_replay_capacity import EXTRAS

if EXTRAS:
    from replay_capacity import Replay, TrialPool
    from replay_worker import experiment
    from test_clear_tracks import row
    from test_detection import Recorded

    from haven_camera import recovery, worker
    from haven_camera.benchmark import camera
    from haven_camera.clear_worker import HEAP_SUPPORTED
    from haven_camera.cpu import CpuDetector
    from haven_camera.ingest import Limits


@unittest.skipUnless(EXTRAS and HEAP_SUPPORTED, "requires CPU, video and glibc")
class ReuseTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name))

    def walk(self, codec="h264", *, reuse=True, pool=None, deadline=10000):
        clock = Timeline(*self.feeds[codec])
        clock.capture._limits = Limits(decoders=1, decode_ms=deadline)
        replay = self.interval(clock, 1000, pool, reuse)
        clock.until(3000)
        replay.advance(clock.start + 2600)
        return clock, replay

    def interval(self, clock, at, pool=None, reuse=True):
        trigger = clock.until(at)
        config = {"preferred": "cpu", "layout": "tiles"} if pool else {}
        profile = replace(camera(motion=False, **config), masks=MASKS)
        with (
            patch("replay_capacity.PLANE", PLANE),
            patch("haven_camera.ingest._now", return_value=clock.now),
        ):
            return Replay(
                clock.start + at - 500,
                [{}] * 80,
                clock.capture,
                profile,
                pool or Recorded(),
                trigger,
                10,
                False,
                reuse=reuse,
            )

    @asynccontextmanager
    async def workers(self, clock, reuse=True):
        children = []

        @asynccontextmanager
        async def launch(module):
            self.assertEqual(module, "haven_camera.unpack")
            self.assertEqual(
                clock.capture._jobs, {PLANE.camera: asyncio.current_task()}
            )
            async with experiment(
                True, bands=True, heap=True, overlap=True, reuse=reuse
            ) as child:
                children.append(child)
                yield child

        with patch.object(recovery, "worker", launch):
            yield children
        self.assertFalse(clock.capture._jobs)
        for child in children:
            self.assertIsNotNone(child.returncode)
            self.assertTrue(child.stdout.at_eof())
            self.assertTrue(child.stdin.is_closing())

    async def test_four_chunks_keep_exact_masked_crops_and_rotate_after_three(self):
        class Tile(Recorded):
            manifest, size = CpuDetector.manifest, CpuDetector.size
            _busy = False

            async def detect(self, image, deadline):
                self.inputs.append(image.tobytes())
                if image.getpixel((20, 150)) == (0, 0, 0):
                    return (row(0.21, width=0.14),)
                return ()

        async def collect(codec, reuse):
            left, right = Tile(), Tile()
            with patch("replay_capacity.CpuDetector", return_value=right):
                pool = TrialPool([PLANE.camera], Path("unused"), left, parallel=True)
            clock, replay = self.walk(codec, reuse=reuse, pool=pool)
            frames = []
            replay.receive = frames.append
            record = replay.record
            launches = []

            def advance(chunk, begin):
                record(chunk, begin)
                launches.append(len(children))
                if not replay.tracks.complete:
                    end = replay.cursor + 2000
                    clock.until(end - clock.start + 500)
                    final = end == replay.end
                    replay.advance(end - 200 if final else end + 100, final=final)

            replay.record = advance
            async with pool, self.workers(clock, reuse) as children:
                await replay.drain()
            self.assertTrue(replay.tracks.complete, replay.gaps)
            self.assertEqual(launches, [1, 1, 1, 2] if reuse else [1, 2, 3, 4])
            self.assertEqual(len(pool.clear_pairs), 80)
            self.assertEqual(replay.tracks.counts["crops"], 79)
            crops = []
            for tick, frame in enumerate(frames[1:], 6):
                (view,) = frame.views
                self.assertEqual(view.source, frame.scan.source)
                self.assertEqual(view.source.observed_ms, clock.start + tick * 100)
                cut = (52 - view.region[0]) * 3
                self.assertGreater(cut, 0)
                self.assertEqual(view.head.rgb[:cut], bytes(cut))
                level = round((view.head.rgb[cut] * 219 / 255 - 16) / 4)
                self.assertEqual(level, tick % 41)
                crops.append((view.source.sequence, view.region, view.head))
            return left.inputs, right.inputs, crops

        for codec in self.feeds:
            with self.subTest(codec=codec):
                self.assertEqual(
                    await collect(codec, True), await collect(codec, False)
                )

    async def test_short_tail_releases_detector_without_cyclic_collection(self):
        clock, replay = self.walk()
        detector = weakref.ref(replay.tracks._backend)
        clock.until(3500)
        replay.advance(clock.start + 2600, final=True)
        async with self.workers(clock) as children:
            await replay.drain()
        self.assertTrue(replay.tracks.complete, replay.gaps)
        self.assertEqual([end for end, _ in replay.chunks], [2000, 2300])
        self.assertEqual(len(children), 1)
        del replay
        await asyncio.sleep(0)
        self.assertIsNone(detector())

    async def test_invalidation_before_second_plan_never_sends_more_packets(self):
        for cause, reason in (
            ("main", "reset"),
            ("sub", "reset"),
            ("session", "reset"),
            ("mask", "view"),
            ("dimensions", "view"),
            ("neighbor", "neighbor"),
            ("hole", "missing"),
            ("foreign", "ambiguous"),
        ):
            with self.subTest(cause=cause):
                await self.invalidate(cause, reason)

    async def invalidate(self, cause, reason):
        clock, replay = self.walk()
        record = replay.record

        def invalidate(chunk, begin):
            record(chunk, begin)
            if chunk.gaps:
                return
            clock.until(5000)
            if cause in ("main", "sub"):
                getattr(clock, cause).reset("stall", clock.now)
            elif cause == "session":
                clock.main.session = object()
            elif cause == "mask":
                clock.sub.stream.masks[0].polygon[0][0] = 0.02
            elif cause == "dimensions":
                clock.main._format = ("test", "rgb24", 128, 72)
            elif cause == "neighbor":
                replay.tracks.advance(
                    clock.start + 4300, final=True, next_start_ms=clock.start + 4500
                )
                return
            else:
                ring = clock.main.ring
                seq = next(
                    i
                    for i, wanted in ring.plan(replay.cursor, replay.cursor + 2000)
                    if wanted
                )
                if cause == "hole":
                    del ring._packets[seq]
                else:
                    ring._packets[seq] = replace(
                        ring._packet(seq), stream=("other", "main")
                    )
            replay.advance(clock.start + 4600)

        replay.record = invalidate
        with patch.object(recovery, "decode", wraps=recovery.decode) as decode:
            async with self.workers(clock) as children:
                await replay.drain()
        self.assertEqual(len(children), 1)
        decode.assert_awaited_once()
        self.assertEqual(replay.gaps, [reason])
        self.assertEqual(replay.tracks.counts["decoded"], 20)
        self.assertIsNone(replay.report(None)["from_end_ms"])
        self.assertIsNone(await replay.tracks.read(self.fail))

    async def test_wait_holds_slot_and_cannot_lend_child_to_another_visit(self):
        clock, replay = self.walk()
        ready = asyncio.Event()
        record = replay.record

        def first(chunk, begin):
            record(chunk, begin)
            ready.set()

        replay.record = first
        async with self.workers(clock) as children:
            task = asyncio.create_task(replay.drain())
            await asyncio.wait_for(ready.wait(), 4)
            self.assertIsNone(children[0].returncode)
            other = self.interval(clock, 3500)
            other.advance(clock.start + 5100)
            await other.drain()
            self.assertEqual(other.gaps, ["busy"])
            with self.assertRaisesRegex(RuntimeError, "private interval"):
                await replay.reuse.drain(other)
            for camera_id in (PLANE.camera, "other"):
                with self.assertRaisesRegex(RuntimeError, "unexpected Clear"):
                    await replay.reuse.recover_batch(
                        camera_id, 0, self.fail, self.fail, prepare=False, preview=True
                    )
            # Even without another Fluent frame an idle child sees a reset.
            clock.sub.reset("stall", clock.now)
            await asyncio.wait_for(task, 1)
        self.assertEqual(replay.gaps, ["reset"])
        self.assertEqual(len(children), 1)

    async def test_timeout_includes_wait_and_does_not_renew_between_chunks(self):
        clock, replay = self.walk(deadline=2000)
        capture = clock.capture
        with patch.object(capture, "_recovery", wraps=capture._recovery) as admission:
            async with self.workers(clock) as children:
                await replay.drain()
        admission.assert_awaited_once()
        self.assertEqual(len(children), 1)
        self.assertEqual(replay.cursor - replay.start, 2000)
        self.assertEqual(replay.gaps, ["decode_error"])
        self.assertFalse(replay.tracks.complete)
        self.assertIsNone(await replay.tracks.read(self.fail))

    async def test_pipe_error_stop_and_cancel_reap_before_readmission(self):
        for reason in ("error", "stop", "cancel"):
            with self.subTest(reason=reason):
                await self.interrupt(reason)

    async def interrupt(self, reason):
        clock, replay = self.walk()
        capture = clock.capture
        clock.until(5000)
        replay.advance(clock.start + 4600)
        entered = asyncio.Event()
        decode, reap = recovery.decode, worker._reap

        async def hold(*args, **kwargs):
            if replay.cursor == replay.start:
                return await decode(*args, **kwargs)
            entered.set()
            if reason == "error":
                raise EOFError
            await asyncio.Event().wait()

        async def check_reap(child, **kwargs):
            self.assertIn(PLANE.camera, capture._jobs)
            await reap(child, **kwargs)
            self.assertIn(PLANE.camera, capture._jobs)

        with (
            patch.object(worker, "_reap", side_effect=check_reap) as reaped,
            patch.object(recovery, "decode", side_effect=hold),
        ):
            async with self.workers(clock) as children:
                task = asyncio.create_task(replay.drain())
                await asyncio.wait_for(entered.wait(), 4)
                if reason == "cancel":
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task
                else:
                    if reason == "stop":
                        capture._tasks = {
                            key: asyncio.create_task(asyncio.sleep(30))
                            for key in capture.buffers
                        }
                        await capture.stop()
                    await task
                    self.assertEqual(
                        replay.gaps, ["stopped" if reason == "stop" else "decode_error"]
                    )
        reaped.assert_awaited_once()
        self.assertEqual(len(children), 1)
        self.assertFalse(replay.tracks.complete)
        self.assertEqual(replay.cursor - replay.start, 2000)
        self.assertIsNone(await replay.tracks.read(self.fail))
