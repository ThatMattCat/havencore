"""Transport safety tests only. Never use a camera, login or saved sample."""

import asyncio
import os
import signal
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

if find_spec("haven_camera") and find_spec("av"):
    import camera_pair as pair
    from haven_camera import front_walk
else:
    raise unittest.SkipTest("requires local camera dependencies and source")

PROFILE = Path(__file__).resolve().parents[1] / "services/camera/fixtures/motion"
if not PROFILE.exists():
    PROFILE = Path("/config")


class Paired(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = tempfile.TemporaryDirectory(dir="/dev/shm")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.config = pair.profile(PROFILE)

    async def test_preserve_offsets_reordered_video_and_main_recording(self):
        from haven_camera.video import Stream
        from test_clear_replay import generate, read

        sizes = {"sub": (128, 72), "main": (256, 144)}
        originals = {}
        for role, size in sizes.items():
            path = self.root / (role + ".ts")
            generate(path, size, hevc=role == "main", ticks=13)
            original = await read(Stream(camera="demo", role="main", source=path))
            originals[role] = original
            with (self.root / (role + ".video")).open("xb") as file:
                for sample in original:
                    h = sample.header
                    shift = 100 if role == "main" else 270
                    update = {
                        "arrival_ms": 5000 + shift + h.arrival_ms,
                        "presentation_ms": None,
                    }
                    pair.save(
                        file,
                        pair.replace(sample, header=h.model_copy(update=update)),
                        5000,
                    )
            path.unlink()
        pair.seal(self.root)
        with patch.object(pair, "_decoder", side_effect=AssertionError):
            for _ in range(2):
                async with pair.Replay(self.root, self.config, sizes=sizes) as replay:
                    sub, main = replay.buffers.values()
                    await asyncio.wait_for(asyncio.gather(*replay._tasks.values()), 5)
                    self.assertEqual(replay.first, {"sub": 270, "main": 100})
                    self.assertEqual(replay.last, {"sub": 1470, "main": 1300})
                    self.assertEqual(replay.previews, 13)
                    self.assertEqual(sub.counts["received"], 13)
                    self.assertEqual(len(main.ring), 13)
                    for i, src in enumerate(originals["main"], 1):
                        dst = main.ring._packet(i)
                        self.assertIsNone(dst.uncertainty_ms)
                        self.assertEqual(dst.sample.data, src.data)
                        self.assertEqual(dst.sample.header.pts, src.header.pts)
                        self.assertEqual(dst.sample.header.dts, src.header.dts)
                    self.assertEqual(
                        main.ring._packet(1).sample.header.arrival_ms - replay.origin,
                        100,
                    )
                    job = replay.record(
                        main.stream.camera, self.root, main.ring.oldest_ms
                    )
                    recorded = await job.finish(main.ring.oldest_ms + 1300)
                    self.assertFalse(recorded.gaps)
                    self.assertEqual(len(recorded.segments[0].packets), 13)
        (self.root / "main.video").write_bytes(b"truncated")
        with self.assertRaises(ValueError):
            pair.Replay(self.root, self.config, sizes=sizes)

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1", "fake RTSP opt-in"
    )
    async def test_loopback_pair(self):
        from test_rtsp import pictures, play

        peers = []
        sizes = {"sub": (96, 64), "main": (128, 64)}
        for role, (width, _) in sizes.items():
            frames = list(pictures(width)) * 3

            async def serve(reader, writer, frames=frames):
                peers.append(writer)
                await play(reader, writer, frames)

            server = await asyncio.start_server(serve, "127.0.0.1", 0)
            self.addAsyncCleanup(server.wait_closed)
            self.addCleanup(server.close)
            port = server.sockets[0].getsockname()[1]
            (self.root / role).write_text(
                f"rtsp://fake:canary@127.0.0.1:{port}/synthetic"
            )
        config, streams = front_walk.trial.inputs(PROFILE, self.root)
        for role in sizes:
            (self.root / role).unlink()
        capture = pair.Capture(streams, self.root, sizes=sizes)
        async with capture:

            async def ready():
                while min(capture.totals[r] for r in sizes) < 10:
                    await asyncio.sleep(0.05)

            await asyncio.wait_for(ready(), 5)
        self.assertEqual(len(peers), 2)
        self.assertTrue(all(t.done() for t in capture._tasks.values()))
        pair.seal(self.root)
        for path in self.root.iterdir():
            for secret in (b"canary", b"rtsp://", b"127.0.0.1"):
                self.assertNotIn(secret, path.read_bytes())
        async with pair.Replay(self.root, config, sizes=sizes) as replay:
            await asyncio.wait_for(asyncio.gather(*replay._tasks.values()), 7)
            self.assertEqual(replay.first, capture.first)
            self.assertEqual(replay.last, capture.last)
            self.assertEqual(replay.totals, capture.totals)
            self.assertEqual(replay.previews, capture.previews)
            self.assertEqual(len(peers), 2)

    async def test_stalled_pair_never_cues_or_publishes(self):
        config, streams = front_walk.bind(
            PROFILE,
            front_walk.private_address("10.0.0.1"),
            "fake",
            "canary",
            mode="paired",
        )

        async def stall(*_):
            await asyncio.Future()
            yield

        class Dummy:
            manifest = pair.CpuDetector.manifest
            size = 300

        source = pair.Capture(streams, self.root)
        with patch.object(source, "receive", stall), patch("builtins.print") as report:
            with self.assertRaises(ValueError):
                await pair.observe(source, config, Dummy(), stop_ms=50, warm_ms=20)
            report.assert_not_called()
        self.assertTrue(all(t.done() for t in source._tasks.values()))
        self.assertFalse(list(self.root.iterdir()))

    async def test_lost_terminal_cancels_or_prevents_startup(self):
        started = asyncio.Event()

        async def check_watchdog(*_):
            self.assertLessEqual(signal.getitimer(signal.ITIMER_REAL)[0], 90)
            self.assertGreater(signal.getitimer(signal.ITIMER_REAL)[0], 89)
            started.set()
            await asyncio.Future()

        reader, writer = os.pipe()
        with (
            os.fdopen(reader, "rb") as terminal,
            os.fdopen(writer, "wb") as operator,
            patch.object(sys, "stdin", terminal),
            patch.object(pair, "observe", check_watchdog),
            patch("builtins.print"),
        ):
            task = asyncio.create_task(pair.connected(None, None, None))
            await asyncio.wait_for(started.wait(), 1)
            operator.close()
            with self.assertRaises(asyncio.CancelledError):
                await asyncio.wait_for(task, 1)
            self.assertEqual(signal.getitimer(signal.ITIMER_REAL)[0], 0)
            with self.assertRaises(EOFError):
                await pair.connected(None, None, None)
