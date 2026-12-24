"""Scheduling, pressure and recovery, with only generated video and fake input."""

import asyncio
import sys
import tempfile
import unittest
from fractions import Fraction
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

from pydantic import SecretStr

from haven_camera import worker
from haven_camera.ingest import Buffer, ClockReset, Limits, Supervisor, _backoff, _read
from haven_camera.settings import Inventory, Settings
from haven_camera.settings_io import load
from haven_camera.video import MAX_PAYLOAD, Header, Sample, Stream, fixture_streams


def stream(camera="test", role="sub"):
    # Never opened. Buffer tests have no transport.
    return Stream(camera=camera, role=role, source=SecretStr("rtsp://127.0.0.1/demo"))


def sample(at, pts=None, *, width=2, data=b"pixels", dts=None, params=b""):
    return Sample(
        Header(
            codec="test",
            pixel_format="rgb24",
            width=width,
            height=1,
            numerator=1,
            denominator=1000,
            pts=pts if pts is not None else at,
            dts=dts,
            keyframe=True,
            arrival_ms=at,
            size=len(data),
            parameters_size=len(params),
        ),
        params,
        data,
    )


class BufferTests(unittest.TestCase):
    def test_nonintegral_preview_period_stays_on_cadence_without_catchup(self):
        for fps in (5, 10, 15, 30):
            b = Buffer(stream().model_copy(update={"detect_fps": fps}), Limits(), 0)
            for i in range(150):
                t = i * 1000 // 15
                b.push(sample(t), t)
            self.assertEqual(150 - b.counts["sampled_out"], min(fps, 15) * 10)
            self.assertTrue(b.push(sample(11000), 11000))
            self.assertFalse(b.push(sample(11001), 11001))

    def test_latest_only_and_expiry_at_dispatch(self):
        b = Buffer(stream(), Limits(max_age_ms=300), 0)
        for t in range(0, 1001, 50):
            b.push(sample(t), t)
        self.assertEqual(len(b.pending), 1)
        self.assertEqual(b.pending[0].observed_ms, 1000)
        self.assertEqual(b.counts["sampled_out"], 15)
        self.assertEqual(b.counts["overwritten"], 5)
        self.assertIsNone(b.take(1301))
        self.assertEqual(b.pending_bytes, 0)
        self.assertEqual(b.counts["expired"], 1)

    def test_main_packets_keep_decode_order_and_obey_both_caps(self):
        b = Buffer(stream(role="main"), Limits(queue_bytes=16, queue_items=2), 0)
        for i, pts in enumerate([0, 300, 100]):
            self.assertTrue(b.push(sample(i * 100, pts, dts=i * 100), i * 100))
        self.assertEqual([x.observed_ms for x in b.pending], [300, 100])
        self.assertEqual(b.epoch, 1)
        self.assertTrue(b.push(sample(300, 200, dts=300, params=b"test"), 300))
        self.assertEqual(b.epoch, 2)  # codec parameter change
        self.assertTrue(b.push(sample(400, params=b"test"), 400))
        self.assertEqual(b.pending_bytes, 10)
        self.assertEqual(b.counts["overwritten"], 2)
        self.assertFalse(b.push(sample(500, params=b"test", data=b"x" * 13), 500))
        self.assertEqual(b.counts["oversized"], 1)
        self.assertEqual(b.take(500).observed_ms, 400)

    def test_reject_stale_duplicate_reordered_and_earlier_epoch(self):
        b = Buffer(stream(), Limits(max_age_ms=500), 500)
        self.assertTrue(b.push(sample(500), 500))
        issued = b.take(500)
        self.assertTrue(b.current(issued, 500))
        self.assertFalse(b.push(sample(600, 500), 600))  # duplicate PTS
        self.assertFalse(b.push(sample(600, 450), 600))  # regressed PTS
        self.assertFalse(b.push(sample(600, 700), 1200))  # old on arrival
        self.assertFalse(b.push(sample(1200, 650), 1200))  # source lag
        self.assertEqual(b.last_ms, 500)
        b.reset("stall", 1200)
        self.assertFalse(b.push(sample(1190), 1220))
        self.assertTrue(b.push(sample(1210, 0), 1220))
        self.assertEqual(b.gaps[-1].start_ms, 500)
        self.assertEqual(b.gaps[-1].end_ms, 1210)
        self.assertEqual(b.take(1220).epoch, 2)

    def test_new_codec_headers_at_a_key_frame_keep_the_ring(self):
        from haven_camera.video import RingLimits

        ring = RingLimits(seconds=60, bytes=1 << 20)
        b = Buffer(stream(role="main").model_copy(update={"ring": ring}), Limits(), 0)
        for at, params in ((0, b"one"), (50, b"one"), (100, b"two"), (150, b"one")):
            b.push(sample(at, dts=at, params=params), at)
        self.assertEqual((b.epoch, len(b.ring), b.counts["parameters"]), (1, 4, 2))
        self.assertFalse(b.gaps)
        # A new picture size is still a new stream.
        b.push(sample(200, dts=200, params=b"one", width=3), 200)
        self.assertEqual((b.epoch, [g.reason for g in b.gaps]), (2, ["format"]))

    def test_a_key_frame_only_stream_may_be_quiet_for_longer(self):
        still = stream().model_copy(update={"keyframes": True, "stall_ms": 15000})
        b = Buffer(still, Limits(), 0)
        b.push(sample(0), 0)
        b.push(sample(4000), 4000)
        self.assertEqual((b.epoch, b.counts["received"]), (1, 2))
        self.assertEqual(Buffer(stream(), Limits(), 0).limits.stall_ms, 3000)

    def test_format_changes_and_clock_jumps_flush_pending(self):
        b = Buffer(stream(), Limits(), 0)
        b.push(sample(0), 0)
        issued = b.take(0)
        b.push(sample(200), 200)
        b.push(sample(300, width=3), 300)
        self.assertFalse(b.current(issued, 300))
        self.assertEqual(b.counts["flushed"], 1)
        b.push(sample(400, 5000, width=3), 400)
        self.assertEqual(b.epoch, 3)
        self.assertEqual([g.reason for g in b.gaps], ["format", "jump"])
        with self.assertRaises(ClockReset):
            b.push(sample(450, 0, width=3), 450)

    def test_local_only_redaction_duplicate_stream_and_limits(self):
        for source in (
            "http://127.0.0.1/",
            "rtsp://example.org/",
            "rtsp://8.8.8.8/",
            "file:///test",
        ):
            with self.assertRaises(ValueError) as error:
                Stream(camera="test", role="sub", source=SecretStr(source))
            self.assertNotIn(source, str(error.exception))
        self.assertNotIn("127.0.0.1", repr(stream()))
        self.assertNotIn("pixels", repr(sample(0)))
        with self.assertRaises(ValueError):
            Supervisor([stream(), stream()])
        with self.assertRaises(ValueError):
            Limits(queue_items=0)
        for failure in range(50):
            seconds = _backoff(failure)
            cap = min(30, 0.5 * 2**failure)
            self.assertTrue(cap / 2 <= seconds <= cap)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_peer_exit_reports_failed_write_without_masking_original_error(self):
        # Close the read end with a packet still queued. No drain() observes
        # the failure here, so the worker must check the writer on exit.
        command = "import sys; sys.stdin.buffer.read(1)"
        for failed in (False, True):
            error = ValueError if failed else (BrokenPipeError, ConnectionResetError)
            with self.subTest(failed=failed), self.assertRaises(error):
                async with worker.subprocess_worker(
                    sys.executable, "-c", command, env={}
                ) as child:
                    child.stdin.write(bytes(2 << 20))
                    self.assertEqual(
                        await asyncio.wait_for(child.stdout.read(), 2), b""
                    )
                    if failed:
                        raise ValueError("consumer failed")
            self.assertIsNotNone(child.returncode)
            self.assertTrue(child.stdin.is_closing())
            self.assertEqual(child.stdin.transport.get_write_buffer_size(), 0)

    async def test_reject_bad_size_before_reading_payload(self):
        for size in (7, MAX_PAYLOAD + 1):
            pipe = asyncio.StreamReader()
            h = sample(0).header.model_copy(update={"size": size})
            pipe.feed_data(h.model_dump_json().encode() + b"\n")
            with self.assertRaises(ValueError):
                await asyncio.wait_for(_read(pipe, stream()), 1)

    @patch("haven_camera.ingest.find_spec", return_value=True)
    async def test_round_robin_even_with_busy_main_packets(self, _find_spec):
        a, b, c = [stream(camera, "main") for camera in ("a", "b", "c")]
        # Preload all queues while the event loop is still in the caller.
        async with Supervisor([a, b, c]) as sup:
            for buf in sup.buffers.values():
                for i in range(3):
                    buf.push(sample(buf.start_ms + i), buf.start_ms + i)
            items = [(await sup.next()).stream for _ in range(6)]
            self.assertEqual(items, [a.key, b.key, c.key] * 2)


def generate(path, sections):
    """Mux numbered luma levels. A new encoder can change width mid-stream."""
    import av

    with av.open(str(path), "w") as output:
        stream = output.add_stream("mpeg2video", rate=10)
        stream.width, stream.height = sections[0][0], 32
        stream.pix_fmt = "yuv420p"
        for width, ticks in sections:
            codec = av.CodecContext.create("mpeg2video", "w")
            codec.time_base = Fraction(1, 10)
            codec.width, codec.height = width, 32
            codec.pix_fmt = "yuv420p"
            codec.thread_count = 1
            for tick in [*ticks, None]:
                frame = None
                if tick is not None:
                    frame = av.VideoFrame(width, 32, "yuv420p")
                    frame.pts = tick
                    for i, plane in enumerate(frame.planes):
                        plane.update(
                            bytes([128 if i else 32 + tick * 4]) * plane.buffer_size
                        )
                for packet in codec.encode(frame):
                    packet.stream = stream
                    output.mux(packet)


@unittest.skipUnless(find_spec("av"), "requires video extra")
class GeneratedStreamTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def fixture(self, name, sections, role="sub"):
        path = self.root / (name + ".mkv")
        generate(path, sections)
        return Stream(camera=name, role=role, source=path, detect_fps=10)

    async def test_stop_while_one_frame_file_is_closing_at_eof(self):
        source = self.fixture("end", [(64, [0])])
        before = asyncio.all_tasks()
        ending, release = asyncio.Event(), asyncio.Event()
        children = []
        reap = worker._reap

        async def at_end(child, *, completed):
            self.assertTrue(completed)
            children.append(child)
            ending.set()
            await asyncio.wait_for(release.wait(), 3)
            await reap(child, completed=completed)

        with patch.object(worker, "_reap", at_end):
            async with Supervisor([source]) as sup:
                await asyncio.wait_for(ending.wait(), 3)
                buffer = sup.buffers[source.key]
                try:
                    self.assertGreater(buffer.pending_bytes, 0)
                    stopping = asyncio.create_task(sup.stop("end"))
                    await asyncio.sleep(0)
                    self.assertEqual(buffer.pending_bytes, 0)
                    self.assertFalse(stopping.done())
                finally:
                    release.set()
                await asyncio.wait_for(stopping, 2)
                self.assertIsNone(await sup.next())
        (child,) = children
        self.assertIsNotNone(child.returncode)
        self.assertTrue(child.stdin.is_closing())
        self.assertTrue(child.stdout.at_eof())
        self.assertTrue(sup._tasks[source.key].done())
        self.assertEqual(asyncio.all_tasks(), before)

    def test_bind_only_requested_roles_and_enabled_cameras(self):
        fixtures = Path(__file__).resolve().parents[1] / "fixtures"
        settings = load(Settings, fixtures / "settings.yaml")
        inventory = load(Inventory, fixtures / "inventory.yaml")
        settings.cameras[1].enabled = False
        paths = {("two_arrivals", "sub"): self.fixture("sub", [(64, range(3))]).source}
        with self.assertRaisesRegex(TypeError, "missing local fixture"):
            fixture_streams(settings, inventory, paths)
        paths["two_arrivals", "main"] = self.fixture("main", [(128, range(3))]).source
        specs = fixture_streams(settings, inventory, paths)
        self.assertEqual(
            [s.key for s in specs], [("demo_entry", "sub"), ("demo_entry", "main")]
        )
        self.assertEqual(specs[0].detect_fps, 5)
        settings.cameras[0].capture.pre_roll_s = 0
        self.assertEqual(fixture_streams(settings, inventory, paths), specs[:1])

    async def test_compressed_parameter_change_starts_new_epoch(self):
        main = self.fixture("mixed", [(64, range(7)), (96, range(7, 12))], "main")
        async with Supervisor([main]) as sup:
            headers = {}
            while (item := await asyncio.wait_for(sup.next(), 3)) is not None:
                headers[item.epoch] = item.sample.parameters
            self.assertEqual(set(headers), {1, 2})
            self.assertNotEqual(headers[1], headers[2])
            self.assertEqual(sup.buffers[main.key].counts["format"], 1)

    async def test_three_cameras_stall_format_change_and_recovery(self):
        stalled = self.fixture("stalled", [(62, [*range(13), *range(28, 40)])])
        changing = self.fixture("changing", [(64, range(18)), (96, range(18, 40))])
        steady = self.fixture("steady", [(80, range(40))])
        streams = [stalled, changing, steady]
        trace = {s.key: [] for s in streams}
        async with Supervisor(streams, Limits(stall_ms=600)) as sup:
            while (item := await asyncio.wait_for(sup.next(), 6)) is not None:
                h = item.sample.header
                self.assertEqual(len(item.sample.data), h.width * h.height * 3)
                trace[item.stream].append(item)
            one, two, three = (sup.buffers[s.key] for s in streams)
            self.assertEqual(one.counts["stall"], 1)
            self.assertEqual(one.counts["opens"], 2)
            self.assertGreater(one.counts["stale"], 0)
            self.assertEqual(two.counts["format"], 1)
            self.assertEqual(three.epoch, 1)
            self.assertEqual(three.counts["opens"], 1)
            gap = one.gaps[-1]
            self.assertGreaterEqual(gap.end_ms - gap.start_ms, 1500)
            for peer in (changing, steady):
                self.assertTrue(
                    any(
                        gap.start_ms < f.observed_ms < gap.end_ms
                        for f in trace[peer.key]
                    )
                )
            first, last = trace[stalled.key][0], trace[stalled.key][-1]
            self.assertEqual((first.epoch, last.epoch), (1, 2))
            self.assertFalse(sup.current(first))
            self.assertTrue(
                all(
                    f.sample.header.pts >= 2800 and f.sample.data[0] > 140
                    for f in trace[stalled.key]
                    if f.epoch == 2
                )
            )
            self.assertEqual(
                {(f.epoch, f.sample.header.width) for f in trace[changing.key]},
                {(1, 64), (2, 96)},
            )
            for frames in trace.values():
                pts = [f.sample.header.pts for f in frames]
                self.assertEqual(pts, sorted(set(pts)))
        self.assertFalse(sup.current(last))

    async def test_main_is_compressed_and_stop_reaps_blocked_decoder(self):
        source = self.fixture("test", [(64, [0, 1, 2, 3, 4, 40])], "main")
        import av

        with av.open(str(source.source)) as container:
            first = next(container.demux(video=0))
            expected = bytes(first)
        children = []
        spawn = asyncio.create_subprocess_exec

        async def record(*args, **kwargs):
            proc = await spawn(*args, **kwargs)
            children.append(proc)
            return proc

        with patch("asyncio.create_subprocess_exec", record):
            async with Supervisor([source]) as sup:
                item = await asyncio.wait_for(sup.next(), 3)
                self.assertTrue(sup.healthy())
                self.assertEqual(item.sample.data, expected)
                self.assertTrue(item.sample.header.keyframe)
                self.assertTrue(item.sample.parameters)
                await asyncio.sleep(0.5)
                buf = sup.buffers[source.key]
                self.assertGreater(buf.pending_bytes, 0)
        self.assertEqual(buf.pending_bytes, 0)
        self.assertFalse(sup.current(item))
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].returncode)

    async def test_bad_media_retries_with_backoff_and_can_be_cancelled(self):
        path = self.root / "broken.ts"
        path.write_bytes(b"not video")
        bad = Stream(camera="bad", role="sub", source=path)
        with patch("haven_camera.ingest._backoff", return_value=30) as delay:
            async with Supervisor([bad]) as sup:
                buf = sup.buffers[bad.key]

                async def failed():
                    while not buf.counts["decoder_error"]:
                        await asyncio.sleep(0.01)

                await asyncio.wait_for(failed(), 3)
                self.assertFalse(sup.healthy())
                self.assertEqual(buf.counts["opens"], 1)
                self.assertEqual(buf.gaps[-1].reason, "decoder_error")
                self.assertIsNone(buf.gaps[-1].end_ms)
                delay.assert_called_once_with(0)
