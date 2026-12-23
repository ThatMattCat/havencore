"""End-to-end recovery with generated video. No camera, credentials or media store."""

import asyncio
import sys
import tempfile
import time
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from test_ingest import generate
from test_ring import buffered
from test_ring import packet as sample_packet

from haven_camera import recovery, worker
from haven_camera.face_views import CroppedPicture, extract, head_bytes
from haven_camera.ingest import Limits, Supervisor, _now
from haven_camera.settings import Inventory, Region, Settings
from haven_camera.settings_io import load
from haven_camera.video import Gap, RingLimits, Stream, fixture_streams


def numbered(path, width, count):
    """H.264 with two B-frames, a key every second and a numbered gray level."""
    import av

    with av.open(str(path), "w") as output:
        video = output.add_stream("libx264", rate=10)
        video.width, video.height = width, width // 2
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 1
        video.options = {"g": "10", "bf": "2", "sc_threshold": "0", "b_strategy": "0"}
        for t in range(count):
            frame = av.VideoFrame(video.width, video.height, "yuv420p")
            frame.pts = t
            for i, plane in enumerate(frame.planes):
                plane.update(bytes([128 if i else 32 + t * 6]) * plane.buffer_size)
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode(None):
            output.mux(packet)


async def drain(sup):
    frames = []
    while (item := await asyncio.wait_for(sup.next(), 6)) is not None:
        frames.append(item)
    return frames


class RegionProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_invalid_requests_never_expand_to_full_frame(self):
        b = buffered()
        b.push(sample_packet(0), 0)
        box = (0, 0, 1, 1)
        for boxes in ({}, {1: ()}, {1: (box, box)}, {2: (box,)}, {1: (box,) * 13}):
            with self.assertRaises(ValueError):
                await recovery.decode(
                    b.stream, b.ring, [(1, True)], self.fail, [], regions=boxes
                )
        for invalid in (
            (0, 0, 0, 1),
            (-1, 0, 2, 2),
            (1, 2, 7681, 3),
            (0, 0, 2048, 1025),
            (True, 0, 2, 2),
        ):
            with self.assertRaises(ValueError):
                head_bytes(invalid, 7680, 2160)

    async def test_wrong_returned_box_or_short_read_never_reaches_sink(self):
        b = buffered()
        b.push(sample_packet(0), 0)
        child = Mock()
        child.stdin.drain = AsyncMock()
        for response, exc in (
            (b"1\n", ValueError),
            (b"[true, [[0, 0, 1, 1]]]\n", ValueError),
            (b"[1, [[0, 0, 1.0, 1]]]\n", ValueError),
            (b"[1, [[1, 0, 2, 1]]]\n", ValueError),
            (b"[1, [[0, 0, 1, 1]]]\nxx", EOFError),
        ):
            child.stdout = asyncio.StreamReader()
            child.stdout.feed_data(response)
            child.stdout.feed_eof()
            with self.subTest(response=response), self.assertRaises(exc):
                await recovery.decode(
                    b.stream,
                    b.ring,
                    [(1, True)],
                    self.fail,
                    [],
                    regions={1: ((0, 0, 1, 1),)},
                    prepared=child,
                )

    async def test_eviction_and_reset_during_the_last_read_drop_all_regions(self):
        for reset in (False, True):
            b = buffered()
            now = time.monotonic_ns() // 1_000_000
            b.push(sample_packet(now), now)
            output = asyncio.StreamReader()
            output.feed_data(b"[1, [[0, 0, 1, 1], [1, 0, 2, 1]]]\nabc")
            child = Mock(stdout=output)
            child.stdin.drain = AsyncMock()
            seen = []
            task = asyncio.create_task(
                recovery.decode(
                    b.stream,
                    b.ring,
                    [(1, True)],
                    seen.append,
                    [],
                    regions={1: ((0, 0, 1, 1), (1, 0, 2, 1))},
                    prepared=child,
                )
            )
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            self.assertIn(1, b.ring)
            if reset:
                b.reset("disconnected", now + 100)
            else:
                b.ring.expire(now + 20000)
            output.feed_data(b"defok\nok\n")
            await asyncio.wait_for(task, 1)
            self.assertFalse(seen)


@unittest.skipUnless(find_spec("av"), "requires video extra")
class RecoveryTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def main(self, name, ticks, seconds=10):
        path = self.root / (name + ".mkv")
        generate(path, [(64, ticks)])
        return Stream(
            camera=name,
            role="main",
            source=path,
            ring=RingLimits(bytes=65536, seconds=seconds),
        )

    def assert_reaped(self, child):
        self.assertIsNotNone(child.returncode)
        self.assertTrue(child.stdin.is_closing())
        self.assertEqual(child.stdin.transport.get_write_buffer_size(), 0)
        self.assertTrue(child.stdout.at_eof())

    async def test_b_frames_pre_roll_both_masks_and_aligned_main(self):
        fixtures = Path(__file__).resolve().parents[1] / "fixtures"
        settings = load(Settings, fixtures / "settings.yaml")
        settings.cameras[1].enabled = False
        inventory = load(Inventory, fixtures / "inventory.yaml")
        low = self.root / "sub.mkv"
        high = self.root / "main.ts"
        numbered(low, 64, 15)
        numbered(high, 128, 15)
        streams = fixture_streams(
            settings,
            inventory,
            {
                ("two_arrivals", "sub"): low,
                ("two_arrivals", "main"): high,
            },
        )
        self.assertEqual(streams[1].ring, RingLimits(bytes=64 << 20, seconds=28))
        camera = streams[0].camera
        async with Supervisor(streams, Limits(max_age_ms=3000)) as sup:
            main = sup.buffers[camera, "main"]
            start = main.start_ms
            sub = await drain(sup)
            self.assertTrue(all(v.stream == (camera, "sub") for v in sub))
            self.assertEqual(main.pending_bytes, 0)
            self.assertEqual(len(main.ring), 15)
            self.assertLess(main.ring.size, 128 * 64 * 3)
            # A B-frame needs the future reference in decode order, even
            # though this request ends before that reference's PTS.
            self.assertEqual(
                main.ring.plan(start + 100, start + 200),
                [(1, False), (2, False), (3, True)],
            )
            for v in sub:
                self.assertEqual(v.sample.data[:3], bytes(3))
                self.assertEqual(v.sample.data[63 * 3 : 64 * 3], bytes(3))
            target = next(v for v in sub if v.observed_ms == start + 1200)
            self.assertIsNone(await sup.aligned(target, tolerance_ms=1))
            self.assertIsNone(await sup.aligned(replace(target, uncertainty_ms=None)))
            high_frame = await sup.aligned(target, tolerance_ms=2)
            self.assertTrue(sup.current(high_frame))
            self.assertEqual(high_frame.observed_ms, target.observed_ms)
            self.assertEqual((high_frame.width, high_frame.height), (128, 64))
            self.assertAlmostEqual(high_frame.rgb[-1], target.sample.data[-1], delta=3)
            self.assertIsNone(await sup.aligned(replace(target, session=object())))
            pictures = []
            gaps = await sup.recover(camera, start + 100, start + 1400, pictures.append)
            self.assertEqual(gaps, [])
            self.assertEqual(
                [f.observed_ms - start for f in pictures], list(range(100, 1400, 100))
            )
            for f in [high_frame, *pictures]:
                self.assertEqual(f.rgb[:3], bytes(3))  # inventory
                self.assertEqual(f.rgb[127 * 3 : 128 * 3], bytes(3))  # camera
                self.assertEqual(len(f.rgb), 128 * 64 * 3)
                self.assertGreater(f.rgb[-1], 0)
                self.assertNotIn("rgb=", repr(f))
            self.assertEqual(
                sorted(f.rgb[-1] for f in pictures), [f.rgb[-1] for f in pictures]
            )
            main.reset("jump", start + 1500)
            self.assertFalse(sup.current(high_frame))
            self.assertIsNone(await sup.aligned(target))
            self.assertEqual(main.ring.size, 0)

    async def test_masked_crops_match_full_rgb_with_padding_edges_and_b_frames(self):
        path = self.root / "main.mkv"
        numbered(path, 124, 12)
        masks = (
            Region(polygon=[[0, 0], [0.12, 0], [0.2, 1], [0, 1]]),
            Region(polygon=[[0.6, 0.4], [1, 0.75], [0.6, 0.5]]),
        )
        high = Stream(
            camera="test",
            role="main",
            source=path,
            masks=masks,
            ring=RingLimits(seconds=10, bytes=65536),
        )
        async with Supervisor([high]) as sup:
            self.assertEqual(await drain(sup), [])
            b = sup.buffers[high.key]
            start = b.start_ms + 100
            full, cropped = [], []
            self.assertEqual(
                await sup.recover("test", start, start + 300, full.append), []
            )
            plan = b.ring.plan(start, start + 300)
            boxes = ((0, 0, 41, 62), (59, 3, 124, 61))
            requests = {n: boxes for n, wanted in plan if wanted}
            self.assertIsNone(
                await sup.recover_batch(
                    "test", 0, lambda: (plan, requests), cropped.append, prepare=True
                )
            )
            self.assertFalse(sup._jobs)
            self.assertEqual(len(cropped), 3)
            self.assertNotEqual([p.sequence for p in cropped], sorted(requests))
            for image, partial in zip(full, cropped, strict=True):
                self.assertIsInstance(partial, CroppedPicture)
                self.assertTrue(sup.current(partial))
                self.assertFalse(hasattr(partial, "rgb"))
                self.assertNotIn("regions=", repr(partial))
                self.assertEqual(partial.timestamp(), image.timestamp())
                self.assertEqual(tuple(partial.regions), boxes)
                for box in boxes:
                    owner = (2, 4, 22, 30)
                    head = extract(partial, box, owner)
                    self.assertEqual(head, extract(image, box, owner))
                    self.assertIn(bytes(3), head.rgb)
                    self.assertGreater(max(head.rgb), 0)
                    self.assertFalse(head.owns((22, 4, 32, 9)))
                with self.assertRaises(ValueError):
                    extract(partial, (0, 0, 1, 1), owner)
                with self.assertRaises(ValueError):
                    extract(replace(partial, regions={box: b"a"}), box, owner)
            b.reset("format", start + 300)
            self.assertFalse(any(sup.current(frame) for frame in cropped))

    async def test_leading_missing_dts_age_expiry_and_no_more_input(self):
        path = self.root / "main.mkv"
        numbered(path, 96, 4)
        main = Stream(
            camera="test",
            role="main",
            source=path,
            ring=RingLimits(seconds=1, bytes=65536),
        )
        async with Supervisor([main]) as sup:
            self.assertEqual(await drain(sup), [])
            b = sup.buffers[main.key]
            origin = b.start_ms
            self.assertEqual(len(b.ring), 4)
            pictures = []
            gaps = await sup.recover("test", origin, origin + 400, pictures.append)
            self.assertEqual(gaps, [])
            self.assertEqual(len(pictures), 4)
            await asyncio.sleep(1.05)
            self.assertEqual((len(b.ring), b.ring.size), (0, 0))
            self.assertFalse(sup.current(pictures[0]))
            self.assertEqual(
                await sup.recover("test", origin, origin + 400, pictures.append),
                [Gap("missing", origin, origin + 400)],
            )
            self.assertEqual(len(pictures), 4)

    async def test_report_missing_middle_and_both_ends_and_reject_bad_geometry(self):
        stream = self.main("test", [0, 1, 2, 6, 7, 8, 9, 10, 11])
        async with Supervisor([stream]) as sup:
            await drain(sup)
            b = sup.buffers[stream.key]
            t = b.start_ms
            pictures = []
            gaps = await sup.recover("test", t - 100, t + 1400, pictures.append)
            self.assertEqual(
                gaps,
                [
                    Gap("missing", t - 100, t),
                    Gap("missing", t + 300, t + 600),
                    Gap("missing", t + 1200, t + 1400),
                ],
            )
            self.assertEqual(
                [p.observed_ms - t for p in pictures],
                [0, 100, 200, 600, 700, 800, 900, 1000, 1100],
            )
            # The native decoder sees 64 pixels even if a stale container says 96.
            sample = b.ring._packet(1).sample
            h = sample.header.model_copy(update={"width": 96})
            b.reset("format", t)
            b.push(replace(sample, header=h), t)
            self.assertEqual(
                await sup.recover("test", t, t + 100, pictures.append),
                [Gap("missing", t, t + 100)],
            )
            self.assertEqual(len(pictures), 9)

    async def test_consumer_failure_and_mid_read_reset(self):
        stream = self.main("test", range(4))
        async with Supervisor([stream]) as sup:
            await drain(sup)
            b = sup.buffers[stream.key]
            t = b.start_ms

            def failed(picture):
                raise OSError("synthetic failure")

            with self.assertRaisesRegex(RuntimeError, "consumer"):
                await sup.recover("test", t, t + 400, failed)
            issued = []

            def reset(picture):
                issued.append(picture)
                b.reset("stall", t + 400)

            gaps = await sup.recover("test", t, t + 400, reset)
            self.assertEqual(gaps, [Gap("reset", t, t + 400)])
            self.assertEqual(len(issued), 1)
            self.assertFalse(sup.current(issued[0]))

    async def test_preparation_shares_camera_and_global_slots_with_media(self):
        streams = [self.main(name, range(4)) for name in ("first", "clip", "peer")]
        async with Supervisor(streams, Limits(decoders=2)) as sup:
            await drain(sup)
            start = sup.buffers["first", "main"].start_ms
            spawned, entered, release = (
                asyncio.Event(),
                asyncio.Event(),
                asyncio.Event(),
            )
            children = []
            spawn = asyncio.create_subprocess_exec

            async def record(*args, **kwargs):
                child = await spawn(*args, **kwargs)
                children.append(child)
                spawned.set()
                return child

            async def hold(picture):
                entered.set()
                await release.wait()

            async def prepare(camera):
                ready = asyncio.get_running_loop().time() + 5
                return await sup.recover_batch(
                    camera, ready, self.fail, self.fail, prepare=True
                )

            with patch("asyncio.create_subprocess_exec", record):
                crop = asyncio.create_task(prepare("first"))
                await asyncio.wait_for(spawned.wait(), 2)
                # No packets sent during preparation. A still on the same
                # camera cannot take the second slot. An unrelated clip can.
                self.assertEqual(
                    await sup.recover("first", start, start + 1, self.fail),
                    [Gap("busy", start, start + 1)],
                )
                clip = asyncio.create_task(
                    sup.recover("clip", start, start + 300, hold)
                )
                await asyncio.wait_for(entered.wait(), 3)
                self.assertEqual(await prepare("clip"), "busy")
                self.assertEqual(await prepare("peer"), "busy")
                self.assertEqual(
                    await sup.recover("peer", start, start + 1, self.fail),
                    [Gap("busy", start, start + 1)],
                )
                self.assertEqual(len(children), 2)
                crop.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await crop
                self.assertIsNotNone(children[0].returncode)
                self.assertEqual(set(sup._jobs), {"clip"})
                self.assertEqual(await prepare("clip"), "busy")
                spawned.clear()
                next_crop = asyncio.create_task(prepare("peer"))
                await asyncio.wait_for(spawned.wait(), 2)
                await sup.stop("peer")
                self.assertEqual(await next_crop, "stopped")
                self.assertIsNotNone(children[2].returncode)
                self.assertEqual(set(sup._jobs), {"clip"})
                release.set()
                self.assertEqual(await clip, [])
            self.assertFalse(sup._jobs)
            for child in children:
                self.assert_reaped(child)
            images = []
            self.assertEqual(
                await sup.recover("first", start, start + 1, images.append), []
            )
            self.assertEqual(len(images), 1)

    async def test_cancel_during_cleanup_holds_slot_until_reaped(self):
        stream = self.main("test", range(4))
        async with Supervisor([stream]) as sup:
            await drain(sup)
            reaping, release = asyncio.Event(), asyncio.Event()
            children = []
            reap = worker._reap

            async def delayed(process, *, completed):
                children.append(process)
                reaping.set()
                await release.wait()
                await reap(process, completed=completed)

            with patch.object(worker, "_reap", delayed):
                request = asyncio.create_task(
                    sup.recover_batch(
                        "test", 0, lambda: ([], {}), self.fail, prepare=True
                    )
                )
                try:
                    await asyncio.wait_for(reaping.wait(), 2)
                    request.cancel()
                    await asyncio.sleep(0.02)
                    self.assertFalse(request.done())
                    # A concurrent stop can cancel the same job again.
                    sup._jobs["test"].cancel()
                    await asyncio.sleep(0.02)
                    self.assertFalse(request.done())
                    self.assertEqual(
                        await sup.recover("test", 0, 1, self.fail), [Gap("busy", 0, 1)]
                    )
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await request
            self.assert_reaped(children[0])
            self.assertFalse(sup._jobs)

    async def test_cancel_while_starting_keeps_ownership_until_child_is_reaped(self):
        stream = self.main("test", range(4))
        async with Supervisor([stream], Limits(decoders=1)) as sup:
            await drain(sup)
            before = asyncio.all_tasks()
            spawn = asyncio.create_subprocess_exec
            started, release = asyncio.Event(), asyncio.Event()
            children = []

            async def starting(*args, **kwargs):
                # The OS child exists but the caller has no Process handle yet.
                child = await spawn(*args, **kwargs)
                children.append(child)
                started.set()
                try:
                    await release.wait()
                except asyncio.CancelledError:
                    child.kill()
                    await child.communicate()
                    self.fail("lost ownership during startup")
                return child

            with patch("asyncio.create_subprocess_exec", starting):
                request = asyncio.create_task(
                    sup.recover_batch("test", 0, self.fail, self.fail, prepare=True)
                )
                try:
                    await asyncio.wait_for(started.wait(), 2)
                    request.cancel()
                    await asyncio.sleep(0.02)
                    self.assertFalse(request.done())
                    self.assertEqual(
                        await sup.recover("test", 0, 1, self.fail), [Gap("busy", 0, 1)]
                    )
                finally:
                    release.set()
                with self.assertRaises(asyncio.CancelledError):
                    await request
            self.assert_reaped(children[0])
            self.assertFalse(sup._jobs)
            self.assertEqual(asyncio.all_tasks(), before)

    async def test_timeout_discards_blocked_packet_before_reusing_slot(self):
        stream = self.main("test", range(4)).model_copy(
            update={"ring": RingLimits(seconds=10, bytes=4 << 20)}
        )
        async with Supervisor([stream], Limits(decoders=1, decode_ms=500)) as sup:
            await drain(sup)
            before = asyncio.all_tasks()
            buffer = sup.buffers[stream.key]
            now = _now()
            buffer.reset("format", now)
            buffer.push(sample_packet(now, data=bytes(2 << 20)), now)
            plan = buffer.ring.plan(now, now + 1)
            size = buffer.ring.size
            spawn = asyncio.create_subprocess_exec
            children = []
            pending = []

            async def stalled(*args, **kwargs):
                child = await spawn(
                    sys.executable, "-c", "import time; time.sleep(30)", **kwargs
                )
                drain_packet = child.stdin.drain

                async def measure():
                    pending.append(child.stdin.transport.get_write_buffer_size())
                    await drain_packet()

                child.stdin.drain = measure
                children.append(child)
                return child

            with patch("asyncio.create_subprocess_exec", stalled):
                request = sup.recover_batch(
                    "test", 0, lambda: (plan, None), self.fail, prepare=False
                )
                self.assertEqual(await asyncio.wait_for(request, 2), "decode_error")
            (child,) = children
            self.assertGreater(
                pending[0], child.stdin.transport.get_write_buffer_limits()[1]
            )
            self.assert_reaped(child)
            await child.stdin.wait_closed()  # discarded, not flushed to a dead child
            self.assertEqual(buffer.ring.size, size)
            self.assertEqual(buffer.ring.counts["decode_error"], 1)
            self.assertFalse(sup._jobs)
            self.assertEqual(asyncio.all_tasks(), before)
            self.assertIsNone(
                await sup.recover_batch(
                    "test", 0, lambda: ([], {}), self.fail, prepare=True
                )
            )
        self.assertEqual((buffer.pending_bytes, buffer.ring.size), (0, 0))
        self.assertFalse(sup._timers)
        self.assertTrue(all(task.done() for task in sup._tasks.values()))

    async def test_stalled_child_deadline_start_failure_and_reuse(self):
        stream = self.main("test", range(4))
        async with Supervisor([stream], Limits(decoders=1, decode_ms=500)) as sup:
            await drain(sup)
            buffer = sup.buffers[stream.key]
            t = buffer.start_ms
            plan = buffer.ring.plan(t, t + 1)
            request = {plan[-1][0]: ((0, 0, 1, 1),)}

            def select():
                return plan, request

            with patch("haven_camera.ingest.worker", side_effect=OSError):
                self.assertEqual(
                    await sup.recover_batch("test", 0, select, self.fail, prepare=True),
                    "decode_error",
                )
            self.assertFalse(sup._jobs)
            spawn = asyncio.create_subprocess_exec
            children = []

            async def stalled(*args, **kwargs):
                child = await spawn(
                    sys.executable, "-c", "import time; time.sleep(30)", **kwargs
                )
                children.append(child)
                return child

            with patch("asyncio.create_subprocess_exec", stalled):
                result = await asyncio.wait_for(
                    sup.recover_batch("test", 0, select, self.fail, prepare=True), 2
                )
            self.assertEqual(result, "decode_error")
            self.assertEqual(len(children), 1)
            self.assert_reaped(children[0])
            self.assertFalse(sup._jobs)
            self.assertEqual(buffer.ring.counts["decode_error"], 2)
            views = []
            self.assertIsNone(
                await sup.recover_batch("test", 0, select, views.append, prepare=True)
            )
            self.assertTrue(sup.current(views[0]))
            self.assertFalse(sup._jobs)

    async def test_reset_during_prepare_cannot_select_new_epoch(self):
        stream = self.main("test", range(4))
        async with Supervisor([stream]) as sup:
            await drain(sup)
            buffer = sup.buffers[stream.key]
            spawn = asyncio.create_subprocess_exec
            children = []

            async def reset(*args, **kwargs):
                child = await spawn(*args, **kwargs)
                children.append(child)
                buffer.reset("disconnected", buffer.last_ms)
                return child

            with patch("asyncio.create_subprocess_exec", reset):
                result = await sup.recover_batch(
                    "test", 0, self.fail, self.fail, prepare=True
                )
            self.assertEqual(result, "reset")
            self.assert_reaped(children[0])
            self.assertEqual((buffer.pending_bytes, buffer.ring.size), (0, 0))
            self.assertFalse(sup._jobs)

    async def test_stop_one_camera_cancels_its_job_and_readers_only(self):
        stopped = self.main("stop", [*range(7), 40, 41])
        sub = Stream(camera="stop", role="sub", source=stopped.source)
        peer = self.main("peer", range(28))
        other = self.main("other", range(28))
        spawn = asyncio.create_subprocess_exec
        unpack = asyncio.Event()
        children = []

        async def record(*args, **kwargs):
            child = await spawn(*args, **kwargs)
            if args[-1] == "haven_camera.unpack":
                children.append(child)
                unpack.set()
            return child

        with patch("asyncio.create_subprocess_exec", record):
            async with Supervisor(
                [stopped, sub, peer, other], Limits(decoders=1)
            ) as sup:
                b = sup.buffers[stopped.key]
                t = b.start_ms
                low = await asyncio.wait_for(sup.next(), 3)

                async def ready():
                    while any(
                        len(sup.buffers[s.key].ring) < 4 for s in (stopped, peer, other)
                    ):
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(ready(), 3)
                pictures = []
                request = asyncio.create_task(
                    sup.recover("stop", t, t + 400, pictures.append)
                )
                await asyncio.wait_for(unpack.wait(), 3)
                self.assertEqual(
                    await sup.recover("peer", t, t + 300, pictures.append),
                    [Gap("busy", t, t + 300)],
                )
                await sup.stop("stop")
                self.assertEqual(await request, [Gap("stopped", t, t + 400)])
                self.assert_reaped(children[0])
                self.assertFalse(sup._jobs)
                self.assertFalse(sup.current(low))
                self.assertFalse(pictures)
                self.assertEqual(b.ring.size, 0)
                self.assertEqual(sup.buffers[sub.key].pending_bytes, 0)
                self.assertTrue(sup.healthy())
                await sup.stop("stop")
                self.assertEqual(
                    await sup.recover("stop", t, t + 100, pictures.append),
                    [Gap("stopped", t, t + 100)],
                )
                for s in (peer, other):
                    self.assertEqual(
                        await sup.recover(s.camera, t, t + 300, pictures.append), []
                    )
                self.assertEqual(len(pictures), 6)
                await sup.stop()
                self.assertIsNone(await sup.next())
                self.assertFalse(any(sup.current(f) for f in pictures))
                self.assertTrue(all(not x.ring for x in sup.buffers.values()))
