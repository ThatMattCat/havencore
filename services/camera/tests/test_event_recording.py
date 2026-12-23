"""Local event recording experiment. Only generated video in private temp dirs."""

import tempfile
import unittest
from fractions import Fraction
from hashlib import sha256
from importlib.util import find_spec
from pathlib import Path

from test_clear_replay import generate

from haven_camera.decoder import _leading_dts
from haven_camera.ingest import Buffer, Limits
from haven_camera.video import Header, RingLimits, Sample, Stream


def encoded(stream, source):
    """Simulate reader arrivals at decode time, including reordered pictures."""
    video = source.streams.video[0]
    codec = video.codec_context
    parameters = codec.extradata or b""
    buf = Buffer(stream, Limits(), 0)
    for i, packet in enumerate(_leading_dts(source.demux(video))):
        if not packet.size:
            continue
        tick = packet.time_base
        if i == 0:
            origin, first_pts = packet.dts, packet.pts
        arrival = int(1000 * tick * (packet.dts - origin))
        header = Header(
            codec=codec.name,
            pixel_format=codec.pix_fmt,
            width=codec.width,
            height=codec.height,
            numerator=tick.numerator,
            denominator=tick.denominator,
            pts=packet.pts,
            dts=packet.dts,
            duration_ms=int(1000 * tick * packet.duration),
            arrival_ms=arrival,
            presentation_ms=int(1000 * tick * (packet.pts - first_pts)),
            keyframe=packet.is_keyframe,
            size=packet.size,
            parameters_size=len(parameters),
        )
        buf.push(Sample(header, parameters, bytes(packet)), arrival)
        yield buf.ring, buf.ring._packet(buf.counts["received"])


def capture(stream, target):
    """Scripted confirmation at 5 s, last activity at 34 s and tail through 36 s."""
    import av

    with av.open(str(stream.source)) as source:
        feed = encoded(stream, source)
        for ring, item in feed:
            if item.sample.header.arrival_ms >= 5000:
                break
        # Request 2 s of pre-roll. Preserve decoder dependencies before 3 s.
        plan = ring.plan(3000, 5001)
        first_seq = plan[0][0]
        first = ring._packet(first_seq)
        base, start = first.sample.header.pts, first.observed_ms
        del first
        with av.open(str(target), "w", format="matroska") as output:
            dest = output.add_stream_from_template(source.streams.video[0], opaque=True)

            def copy(video):
                h = video.sample.header
                packet = av.Packet(video.sample.data)
                packet.stream = dest
                packet.time_base = Fraction(h.numerator, h.denominator)
                packet.pts, packet.dts = h.pts - base, h.dts - base
                packet.duration = int(Fraction(h.duration_ms, 1000) / packet.time_base)
                packet.is_keyframe = h.keyframe
                output.mux(packet)

            # The reader has already seen the entire decode prefix at trigger.
            for seq in range(first_seq, item.sequence + 1):
                copy(ring._packet(seq))
            for ring, item in feed:
                if item.observed_ms >= 36000 and item.sample.header.keyframe:
                    break
                copy(item)
        oldest = ring.oldest_ms
        ring.clear()
        return start, oldest


def packets(path):
    import av

    with av.open(str(path)) as source:
        return [
            (int(p.pts * p.time_base * 1000), bytes(p))
            for p in source.demux(video=0)
            if p.size
        ]


def frames(path):
    import av

    with av.open(str(path)) as source:
        if len(source.streams) != 1:
            raise AssertionError("expected only video")
        return [
            (int(1000 * f.pts * f.time_base), sha256(f.to_rgb().to_ndarray()).digest())
            for f in source.decode(video=0)
        ]


@unittest.skipUnless(
    find_spec("av") and find_spec("numpy"), "video and detection extras"
)
class LocalRecording(unittest.TestCase):
    def test_closed_event_outlives_ring_and_preserves_every_picture(self):
        for codec, suffix in (
            ("h264", "mkv"),
            ("hevc", "mkv"),
            ("h264", "ts"),
            ("hevc", "ts"),
        ):
            with (
                self.subTest(codec=codec, suffix=suffix),
                tempfile.TemporaryDirectory() as root,
            ):
                original = Path(root) / f"camera.{suffix}"
                target = Path(root) / "event.mkv"
                generate(original, (128, 72), hevc=codec == "hevc", ticks=380)
                stream = Stream(
                    camera="generated",
                    role="main",
                    source=original,
                    ring=RingLimits(seconds=28, bytes=64 << 20),
                )
                start, oldest = capture(stream, target)
                self.assertEqual(start, 2000)
                self.assertGreater(oldest, 5000)
                # Same container preserves payload bytes. Transport-stream
                # input uses Annex B framing, which the muxer may rewrite.
                if suffix == "mkv":
                    expected = [
                        (pts - start, data)
                        for pts, data in packets(original)
                        if start <= pts < 36000
                    ]
                    self.assertEqual(len(expected), 340)
                    self.assertTrue(
                        any(i * 100 != pts for i, (pts, _) in enumerate(expected))
                    )
                    self.assertEqual(packets(target), expected)
                reference = frames(original)
                original.unlink()
                base = reference[0][0] + start
                got = frames(target)
                self.assertEqual(len(got), 340)
                self.assertEqual(
                    got, [(ms - base, digest) for ms, digest in reference[20:360]]
                )
