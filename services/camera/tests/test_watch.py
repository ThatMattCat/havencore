"""The small copy of an event's video: timing, size, limits and its route."""

import io
import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import av
import numpy as np
from test_thumbs import get

from haven_camera import live, watch

NAME = "20260310-131500-front"


def video(seconds, width=1920, height=540, rate=10, skip=()):
    """An MP4 whose picture gets brighter with time. `skip` leaves a span of seconds out."""
    out = io.BytesIO()
    with av.open(out, "w", format="mp4") as target:
        stream = target.add_stream("libx264", rate=rate)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"preset": "ultrafast"}
        for i in range(int(seconds * rate)):
            if skip and skip[0] <= i / rate < skip[1]:
                continue
            shade = int(20 + 200 * i / (seconds * rate))
            frame = av.VideoFrame.from_ndarray(np.full((height, width, 3), shade, np.uint8), format="rgb24")
            frame.pts, frame.time_base = i, Fraction(1, rate)
            target.mux(stream.encode(frame))
        target.mux(stream.encode())
    return out.getvalue()


def look(data):
    with av.open(io.BytesIO(data)) as source:
        stream = source.streams.video[0]
        frames = [(float(f.pts * stream.time_base), f.to_ndarray(format="gray").mean()) for f in source.decode(stream)]
        return stream.width, stream.height, float(stream.duration * stream.time_base), frames


class Copy(unittest.TestCase):
    def test_a_long_video_is_sampled_evenly_and_keeps_its_length(self):
        small, count, length = watch.copy(video(40), 16)
        width, height, lasts, frames = look(small)
        self.assertEqual((count, len(frames), width, height), (16, 16, 1280, 360))
        self.assertAlmostEqual(length, 40, delta=0.2)
        self.assertAlmostEqual(lasts, 40, delta=0.5)
        for at, shade in frames:  # each picture is of the moment it is shown at
            self.assertAlmostEqual(shade, 20 + 200 * at / 40, delta=6)

    def test_a_short_video_gives_two_frames_a_second_and_is_never_enlarged(self):
        small, count, _ = watch.copy(video(5, 640, 360), 64)
        width, height, _, frames = look(small)
        self.assertEqual((count, len(frames), width, height), (10, 10, 640, 360))

    def test_a_gap_in_the_recording_does_not_shift_what_follows(self):
        small, _, _ = watch.copy(video(40, skip=(10, 20)), 16)
        for at, shade in look(small)[3]:
            if at >= 20:
                self.assertAlmostEqual(shade, 20 + 200 * at / 40, delta=6)

    def test_the_number_of_frames_is_clamped(self):
        self.assertEqual(watch.copy(video(40), 5000)[1], watch.MAX_FRAMES)
        self.assertEqual(watch.copy(video(40), -3)[1], 2)

    def test_what_is_no_video_is_refused(self):
        with self.assertRaises((ValueError, OSError)):
            watch.copy(b"not a video")


class Route(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (("EVENTS", root / "events"), ("MEDIA", root)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.folder = root / "events" / NAME
        self.folder.mkdir(parents=True)
        (self.folder / "event.json").write_text(json.dumps({"id": NAME}))
        self.app = live.build_app(live.State())

    async def test_the_copy_is_served_and_nothing_is_stored(self):
        original = video(6)
        (self.folder / "play.mp4").write_bytes(original)
        status, headers, body = await get(self.app, f"/events/{NAME}/watch.mp4")
        self.assertEqual((status, headers["content-type"], headers["x-frames"]), (200, "video/mp4", "12"))
        self.assertAlmostEqual(float(headers["x-seconds"]), 6, delta=0.2)
        self.assertEqual(len(look(body)[3]), 12)
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()), ["event.json", "play.mp4"])
        self.assertEqual((self.folder / "play.mp4").read_bytes(), original)

    async def test_no_video_no_event_and_a_broken_video(self):
        self.assertEqual((await get(self.app, f"/events/{NAME}/watch.mp4"))[0], 404)
        self.assertEqual((await get(self.app, "/events/20260310-000000-front/watch.mp4"))[0], 404)
        (self.folder / "play.mp4").write_bytes(b"broken")
        self.assertEqual((await get(self.app, f"/events/{NAME}/watch.mp4"))[0], 422)


if __name__ == "__main__":
    unittest.main()
