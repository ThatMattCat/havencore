"""One private MP4 segment. Only codec setup and compressed video enter this child."""

import io
import json
import os
import sys
from fractions import Fraction

from .video import MAX_PIXELS, Header
from .worker import limit_memory


class _Output(io.BufferedWriter):
    """Charge the container, including the final index and any seek-back writes."""

    def __init__(self, path, limit):
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        super().__init__(io.FileIO(fd, "w"))
        self.limit = limit

    def write(self, data):
        if self.tell() + len(data) > self.limit:
            raise OSError("recording limit")
        return super().write(data)


def _read(source, size):
    data = source.read(size)
    if len(data) != size:
        raise EOFError
    return data


def _run():
    import av

    source = sys.stdin.buffer
    path, limit = json.loads(source.readline(8192))
    first = Header.model_validate_json(source.readline(4096))
    if (
        first.codec not in {"h264", "hevc"}
        or not first.keyframe
        or not first.parameters_size
    ):
        raise ValueError("missing video setup")
    parameters = _read(source, first.parameters_size)
    data = _read(source, first.size)
    tick = Fraction(first.numerator, first.denominator)
    # Match the edit list and track clocks. Rounding the movie duration to ms
    # can otherwise clip the last picture on a fractional-rate source.
    scale = str(tick.denominator)
    options = {"video_track_timescale": scale, "movie_timescale": scale}
    with (
        _Output(path, limit) as file,
        av.open(io.BytesIO(), format=first.codec) as template,
        av.open(file, "w", format="mp4", options=options) as output,
    ):
        # PyAV 16 requires a Stream to remux without an encoder. The empty
        # elementary stream supplies only the codec type. All setup comes
        # from this key, even when the demuxer's original dimensions are stale.
        dest = output.add_stream_from_template(template.streams.video[0], opaque=True)
        dest.time_base = tick
        codec = dest.codec_context
        codec.thread_count = 1
        codec.options = {"max_pixels": str(MAX_PIXELS)}
        codec.extradata = parameters
        codec.open()
        codec.parse(data)
        codec.parse(None)
        width, height = codec.width, codec.height
        if not 0 < width * height <= MAX_PIXELS:
            raise ValueError("missing sequence dimensions")

        h = first
        while True:
            packet = av.Packet(data)
            packet.stream = dest
            packet.time_base = tick
            packet.pts, packet.dts = h.pts - first.pts, h.dts - first.pts
            packet.duration = h.duration_ticks
            packet.is_keyframe = h.keyframe
            output.mux(packet)
            print("ok", flush=True)
            line = source.readline(4096)
            if line == b"end\n":
                break
            h = Header.model_validate_json(line)
            data = _read(source, h.size)
    print(json.dumps([os.stat(path).st_size, width, height]), flush=True)


if __name__ == "__main__":
    limit_memory()
    _run()
