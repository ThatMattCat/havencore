"""Generated originals only. The reader and muxer never share a stream or a path."""

import asyncio
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from unittest.mock import patch

from test_clear_replay import MASKS, generate, read

from haven_camera import worker
from haven_camera.ingest import Buffer, Limits, Supervisor
from haven_camera.recording import RecordingError, RecordingLimits
from haven_camera.video import Gap, RingLimits, Stream


def main(path, **options):
    return Stream(
        camera="generated",
        role="main",
        source=path,
        ring=RingLimits(seconds=28, bytes=64 << 20),
        **options,
    )


def packets(path):
    import av

    with av.open(str(path)) as source:
        return [
            (p.pts, p.dts, p.duration, p.time_base, bytes(p))
            for p in source.demux(video=0)
            if p.size
        ]


def frames(path):
    import av

    with av.open(str(path)) as source:
        if len(source.streams) != 1:
            raise AssertionError("expected only video")
        return [
            (f.pts * f.time_base, sha256(f.to_rgb().to_ndarray()).digest())
            for f in source.decode(video=0)
        ]


def fractional(path):
    """One audio track plus sub-ms video ticks with reordered pictures."""
    import av

    with av.open(str(path), "w") as out:
        video = out.add_stream("libx264", rate=Fraction(30000, 1001))
        video.width, video.height = 128, 72
        video.options = {"g": "20", "bf": "2", "b_strategy": "0", "threads": "1"}
        audio = out.add_stream("aac", rate=48000)
        sound = av.AudioFrame(format="fltp", layout="stereo", samples=1024)
        sound.sample_rate = 48000
        sound.pts = 0
        for plane in sound.planes:
            plane.update(bytes(plane.buffer_size))
        for packet in [*audio.encode(sound), *audio.encode(None)]:
            out.mux(packet)
        for i in range(45):
            frame = av.VideoFrame(128, 72, "yuv420p")
            frame.pts = i
            for plane in frame.planes:
                plane.update(bytes([80 + i]) * plane.buffer_size)
            for packet in video.encode(frame):
                out.mux(packet)
        for packet in video.encode(None):
            out.mux(packet)


async def drained(job):
    async def wait():
        while job.pending_bytes and not job.task.done():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(wait(), 5)
    if job.task.done():
        await job.task
        raise AssertionError("early writer exit")


@unittest.skipUnless(
    find_spec("av") and find_spec("numpy"), "video and detection extras"
)
class LocalRecording(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def attach(self, stream):
        self.capture = Supervisor([stream])
        self.buffer = self.capture.buffers[stream.key] = Buffer(stream, Limits(), 0)

    def push(self, samples, offset=0):
        for sample in samples:
            h = sample.header
            arrival = h.arrival_ms + offset
            if offset:
                h = h.model_copy(
                    update={
                        "arrival_ms": arrival,
                        "presentation_ms": h.presentation_ms + offset,
                    }
                )
                sample = replace(sample, header=h)
            self.assertFalse(self.buffer.push(sample, arrival))

    def record(self, start=0, **limits):
        with patch("haven_camera.ingest._now", return_value=self.buffer.last_ms or 0):
            job = self.capture.record(
                "generated", self.root, start, RecordingLimits(**limits)
            )
        self.addAsyncCleanup(job.cancel)
        return job

    async def video(self, suffix="mkv", **options):
        path = self.root / f"input.{suffix}"
        generate(path, (128, 72), **options)
        stream = main(path)
        self.attach(stream)
        samples = await read(stream)
        reference = frames(path)
        # No reader, template or input file survives the handoff to the writer.
        path.unlink()
        return samples, reference

    async def test_closed_event_outlives_ring_and_preserves_every_picture(self):
        for codec in ("h264", "hevc"):
            for suffix in ("mkv", "ts"):
                with self.subTest(codec=codec, suffix=suffix):
                    data, reference = await self.video(
                        suffix, hevc=codec == "hevc", ticks=380
                    )
                    self.push(data[:51])
                    job = self.record(3000)
                    await drained(job)
                    self.push(data[51:360])
                    self.assertGreater(self.buffer.ring.oldest_ms, 5000)
                    self.buffer.ring.clear()
                    result = await job.finish(36000)
                    self.assertEqual(result.lead_in_ms, 1000)
                    self.assertEqual((result.gaps, result.dropped), ([], 0))
                    (segment,) = result.segments
                    self.assertEqual(
                        (segment.codec, segment.width, segment.height), (codec, 128, 72)
                    )
                    self.assertEqual(segment.size, segment.path.stat().st_size)
                    self.assertEqual(segment.path.stat().st_mode & 0o777, 0o600)
                    self.assertEqual(result.directory.stat().st_mode & 0o777, 0o700)
                    self.assertNotIn(str(self.root), repr(result))
                    got = packets(segment.path)
                    self.assertEqual(len(got), 340)
                    base = data[20].header.pts
                    self.assertTrue(any(p[0] > q[0] for p, q in pairwise(got)))
                    for sample, p in zip(data[20:360], got, strict=True):
                        h = sample.header
                        self.assertEqual(
                            p[:4],
                            (
                                h.pts - base,
                                h.dts - base,
                                h.duration_ticks,
                                Fraction(h.numerator, h.denominator),
                            ),
                        )
                        if suffix == "mkv":  # Annex B input needs different framing.
                            self.assertEqual(p[4], sample.data)
                    self.assertEqual(
                        frames(segment.path),
                        [
                            (t - reference[20][0], digest)
                            for t, digest in reference[20:360]
                        ],
                    )

    async def test_one_supervised_reader_exact_fractional_ticks_and_no_audio(self):
        import av

        path = self.root / "fractional.ts"
        fractional(path)
        with av.open(str(path)) as source:
            self.assertEqual(len(source.streams.audio), 1)
        reference = packets(path)
        stream = main(path)
        async with Supervisor([stream]) as capture:
            buf = capture.buffers[stream.key]
            origin = buf.start_ms
            job = capture.record(stream.camera, self.root, origin)
            with self.assertRaises(RuntimeError):
                capture.record(stream.camera, self.root, origin)
            self.assertIsNone(await asyncio.wait_for(capture.next(), 6))
            self.assertEqual(buf.counts["opens"], 1)
            result = await job.finish(origin + 1501)
            self.assertIsNone(buf.ring.recording)
        path.unlink()
        (segment,) = result.segments
        self.assertEqual(result.gaps, [])
        self.assertEqual(len(frames(segment.path)), 45)
        base = reference[0][0]
        for src, dst in zip(reference, packets(segment.path), strict=True):
            self.assertEqual(src[2], 3003)
            self.assertEqual(
                dst[:4], (src[0] - base, src[1] - base, 3003, Fraction(1, 90000))
            )

    async def test_mid_group_join_gap_before_key_and_reconnect(self):
        data, reference = await self.video(ticks=60)
        self.push(data[5:39])  # No usable key until 2 s.
        self.push(data[40:44])  # Drop just before a key, inside pre-roll.
        job = self.record()
        self.push(data[44:])
        self.buffer.reset("disconnected", 6000)
        self.push(data[3:40], offset=6000)  # Same format and a new decode clock.
        result = await job.finish(10300)
        self.assertEqual(
            result.gaps,
            [
                Gap("missing", 0, 2000),
                Gap("missing", 3900, 4000),
                Gap("missing", 6000, 8000),
                Gap("missing", 10000, 10300),
            ],
        )
        self.assertEqual([s.epoch for s in result.segments], [1, 1, 2])
        for seg, (first, end) in zip(
            result.segments, [(20, 39), (40, 60), (20, 40)], strict=True
        ):
            self.assertEqual(
                frames(seg.path),
                [
                    (t - reference[first][0], digest)
                    for t, digest in reference[first:end]
                ],
            )

    async def test_in_band_parameter_change_uses_new_sequence_dimensions(self):
        for hevc in (False, True):
            data, _ = await self.video("ts", hevc=hevc, ticks=40)
            path = self.root / "new.ts"
            generate(path, (160, 96), hevc=hevc, ticks=40)
            changed = await read(main(path))
            path.unlink()
            job = self.record()
            self.push(data[:20])
            # Mimic a demuxer that updates the sequence header but still reports
            # the old stream width and height. Timestamps keep advancing.
            self.push(
                [
                    replace(
                        s,
                        header=s.header.model_copy(update={"width": 128, "height": 72}),
                    )
                    for s in changed[20:]
                ]
            )
            result = await job.finish(4000)
            self.assertEqual(self.buffer.format_changes, ("parameters",))
            self.assertEqual(result.gaps, [])
            self.assertEqual(
                [(s.width, s.height) for s in result.segments], [(128, 72), (160, 96)]
            )
            self.assertEqual([len(frames(s.path)) for s in result.segments], [20, 20])

    async def test_queue_caps_include_setup_and_recover_only_at_key(self):
        data, _ = await self.video(ticks=40)
        first = data[0]
        size = len(first.data) + len(first.parameters)
        job = self.record(queue_bytes=size)
        self.push(data[:2])
        self.assertEqual(job.pending_bytes, size)
        await drained(job)
        self.push(data[2:20])
        self.assertEqual(job.pending_bytes, 0)
        self.push(data[20:21])
        result = await job.finish(2100)
        self.assertEqual(result.dropped, 19)
        self.assertEqual(result.gaps, [Gap("missing", 100, 2000)])
        self.assertEqual([len(frames(s.path)) for s in result.segments], [1, 1])
        self.buffer.ring.clear()
        job = self.record(queue_packets=1)
        self.push(data[21:])
        self.buffer.reset("disconnected", 4000)
        self.push(data[:2], offset=4000)
        result = await job.finish(4200)
        self.assertEqual(result.dropped, 1)
        self.assertEqual(
            result.gaps, [Gap("missing", 0, 4000), Gap("missing", 4100, 4200)]
        )

    async def test_active_group_outlives_entire_ring_but_still_detects_loss(self):
        data, reference = await self.video(ticks=60)
        self.buffer.ring.limits = RingLimits(seconds=1, bytes=1 << 20)
        self.push(data[:5])
        job = self.record()
        self.push(data[5:39])
        self.assertFalse(self.buffer.ring)
        self.push(data[40:])  # The missing packet was outside the retained ring.
        result = await job.finish(6000)
        self.assertEqual(result.gaps, [Gap("missing", 3900, 4000)])
        first, last = result.segments
        self.assertEqual(frames(first.path), reference[:39])
        self.assertEqual(len(frames(last.path)), 20)

    async def test_stop_between_reference_and_dependents_does_not_fill_the_hole(self):
        data, reference = await self.video(ticks=20)
        job = self.record(packets=2)
        self.push(data)
        result = await job.finish(400)
        self.assertEqual(result.dropped, 18)
        self.assertEqual(result.gaps, [Gap("missing", 100, 300)])
        self.assertEqual(frames(result.segments[0].path), [reference[0], reference[3]])

    async def test_file_cap_includes_index_and_previous_segments(self):
        data, _ = await self.video(ticks=40)
        self.push(data[:19])
        self.push(data[20:])
        result = await self.record().finish(4000)
        a, b = result.segments
        job = self.record(file_bytes=a.size + b.size - 1)
        with self.assertRaises(RecordingError):
            await job.finish(4000)
        self.assertEqual(list(self.root.iterdir()), [result.directory])
        self.assertEqual(job.pending_bytes, 0)

    async def test_masked_reader_refused_and_no_recording_by_default(self):
        data, _ = await self.video(ticks=20)
        self.assertIsNone(self.buffer.ring.recording)
        self.attach(self.buffer.stream.model_copy(update={"masks": MASKS}))
        self.push(data)
        with self.assertRaises(ValueError):
            self.record()
        self.assertEqual(list(self.root.iterdir()), [])

    async def test_cancel_removes_partial_file_and_releases_slot(self):
        data, _ = await self.video(ticks=20)
        self.push(data)
        job = self.record()
        await drained(job)
        self.assertTrue(list(self.root.glob("*/*.mp4")))
        await job.cancel()
        self.assertTrue(job.task.cancelled())
        self.assertIsNone(self.buffer.ring.recording)
        self.assertEqual(list(self.root.iterdir()), [])
        result = await self.record().finish(2000)
        self.assertEqual(result.gaps, [])

    async def test_stalled_writer_is_reaped_on_timeout_and_supervisor_stop(self):
        path = self.root / "source.mkv"
        generate(path, (128, 72), ticks=30)
        stream = main(path)
        for stop in (True, False):
            started = asyncio.Event()

            @asynccontextmanager
            async def stalled(module, started=started):
                nonlocal child
                async with worker.subprocess_worker(
                    sys.executable, "-c", "import time; time.sleep(30)", env={}
                ) as child:
                    started.set()
                    yield child

            child = None
            async with Supervisor([stream]) as capture:
                buf = capture.buffers[stream.key]
                with patch("haven_camera.recording.worker", stalled):
                    job = capture.record(
                        stream.camera,
                        self.root,
                        buf.start_ms,
                        RecordingLimits(write_ms=500),
                    )
                    await asyncio.wait_for(started.wait(), 4)
                    if stop:
                        await capture.stop()
                        self.assertTrue(job.task.cancelled())
                    else:
                        with self.assertRaises(asyncio.TimeoutError):
                            await job.finish(buf.start_ms + 500)
                    self.assertEqual(job.pending_bytes, 0)
                    self.assertIsNotNone(child.returncode)
                    self.assertEqual(list(self.root.iterdir()), [path])
