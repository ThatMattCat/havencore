"""Generate one silent MP4 from a verified descriptor. No paths or credentials."""

import json
import os
import sys
from fractions import Fraction

from .encoding import TIME_BASE, _Output
from .video import MAX_PIXELS
from .worker import limit_memory


def encode(file, codec, width, height, pictures):
    import av

    data = _Output()
    options = {"threads": "1", "max_pixels": str(MAX_PIXELS), "err_detect": "explode"}
    with (
        av.open(file, format="mp4", options=options) as source,
        av.open(data, "w", format="mp4") as output,
    ):
        (stream,) = source.streams
        if (
            stream.type != "video"
            or codec not in ("h264", "hevc")
            or stream.codec_context.name != codec
            or not 0 < width * height <= MAX_PIXELS
        ):
            raise ValueError("unexpected video")
        stream.codec_context.thread_count = 1
        stream.codec_context.options = options
        dest = output.add_stream("libx264")
        scale = min(1, 1280 / width, 720 / height)
        dest.width = max(2, 2 * int(width * scale / 2))
        dest.height = max(2, 2 * int(height * scale / 2))
        dest.pix_fmt = "yuv420p"
        dest.time_base = dest.codec_context.time_base = TIME_BASE
        dest.codec_context.thread_count = 1
        dest.options = {
            "profile": "baseline",
            "preset": "veryfast",
            "tune": "zerolatency",
            "crf": "21",
            "g": "30",
        }
        # Seek back to a keyframe, then match the exact presentation ticks.
        # Decode lead-in and reordered references without publishing them.
        start = Fraction(*pictures[0][:2])
        if start:
            source.seek(int(start / stream.time_base), stream=stream)
        frames = source.decode(stream)
        for numerator, denominator, offset, duration in pictures:
            expected = Fraction(numerator, denominator)
            frame = next(frames)
            while frame.pts * stream.time_base < expected:
                frame = next(frames)
            if (
                frame.is_corrupt
                or frame.pts * stream.time_base != expected
                or (frame.width, frame.height) != (width, height)
            ):
                raise ValueError("unexpected recorded picture")
            frame = frame.reformat(
                width=dest.width, height=dest.height, format="yuv420p"
            )
            frame.pict_type = 0
            frame.time_base, frame.pts = TIME_BASE, offset
            (packet,) = dest.encode(frame)
            packet.duration = duration
            output.mux(packet)
        if dest.encode(None):
            raise ValueError("delayed pictures")
    return data.getvalue()


if __name__ == "__main__":
    limit_memory()
    os.nice(10)
    fd, *args = json.loads(sys.stdin.buffer.read())
    with os.fdopen(fd, "rb") as source:
        sys.stdout.buffer.write(encode(source, *args))
