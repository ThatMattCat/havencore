"""One already verified, silent MP4. Decode only on demand from the private pipe."""

import json
import os
import sys
from fractions import Fraction

from .masking import Mask
from .unpack import _masked, _requested_regions, _resize
from .video import MAX_PIXELS, preview_bytes
from .worker import limit_memory


def _run():
    import av

    source, output = sys.stdin.buffer, sys.stdout.buffer
    fd, codec, main, size = json.loads(source.readline(4096))
    preview_bytes(size, *main)
    options = {"threads": "1", "max_pixels": str(MAX_PIXELS), "err_detect": "explode"}
    mask, small = Mask(()), Mask(())
    with (
        os.fdopen(fd, "rb") as file,
        av.open(file, format="mp4", options=options) as video,
    ):
        (stream,) = video.streams
        if (
            stream.type != "video"
            or codec not in ("h264", "hevc")
            or stream.codec_context.name != codec
        ):
            raise ValueError("unexpected recording format")
        stream.codec_context.thread_count = 1
        stream.codec_context.options = options
        frames = video.decode(stream)
        first = True
        for line in source:
            if line == b"end\n":
                if next(frames, None) is not None:
                    raise ValueError("extra picture")
                output.write(b"ok\n")
                output.flush()
                return
            numerator, denominator, wanted, sequence = json.loads(line)
            frame = next(frames)
            if (
                frame.is_corrupt
                or frame.pts is None
                or frame.pts * stream.time_base != Fraction(numerator, denominator)
                or [frame.width, frame.height] != main
                or (first and not frame.key_frame)
            ):
                raise ValueError("unexpected recorded picture")
            first = False
            if wanted:
                rgb = _masked(frame, mask)
                output.write(_resize(rgb, size, small))
            del frame
            output.write(b"ok\n")
            output.flush()
            if wanted:
                if sequence is not None:
                    _requested_regions(source, output, sequence, rgb)
                del rgb


if __name__ == "__main__":
    limit_memory()
    os.nice(10)
    _run()
