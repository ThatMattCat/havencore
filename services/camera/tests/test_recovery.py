"""End-to-end recovery with generated video. No camera, credentials or media store."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from test_ingest import generate

from haven_camera.ingest import Limits, Supervisor
from haven_camera.settings import Inventory, Settings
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
                self.assertIsNotNone(children[0].returncode)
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
