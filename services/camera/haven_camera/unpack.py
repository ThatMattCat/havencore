"""On-demand PyAV worker. Decode only requested prefixes, return only masked RGB."""

import json
import sys
from fractions import Fraction

from .decoder import _rgb
from .face_views import MAX_PEOPLE, MAX_VIEWS, head_bytes
from .masking import Mask
from .settings import Region
from .video import MAX_PIXELS, Header, preview_bytes
from .worker import limit_memory


def _masked(frame, mask):
    rgb = frame.reformat(format="rgb24")
    plane = rgb.planes[0]
    mask.apply_to(memoryview(plane), frame.width, frame.height, plane.line_size)
    return rgb


def _regions(output, sequence, rgb, regions):
    for region in regions:
        head_bytes(region, rgb.width, rgb.height)
    plane = rgb.planes[0]
    pixels = memoryview(plane)
    stride = plane.line_size
    output.write(json.dumps([sequence, regions]).encode() + b"\n")
    for x, y, u, v in regions:
        output.write(
            b"".join(
                pixels[i * stride + x * 3 : i * stride + u * 3] for i in range(y, v)
            )
        )


def _write_regions(output, sequence, frame, mask, regions):
    """Mask at full resolution. No unmasked pixel or row padding leaves here."""
    if not isinstance(regions, list) or not 1 <= len(regions) <= MAX_PEOPLE * MAX_VIEWS:
        raise ValueError("invalid crop request")
    _regions(output, sequence, _masked(frame, mask), regions)


def _resize(rgb, size, small_mask):
    small = rgb.reformat(*size, format="rgb24", interpolation="AREA")
    return small_mask.apply(_rgb(small), *size)


def _preview(source, output, sequence, frame, mask, small_mask, size):
    """Keep just this picture available for one round trip, even during flush."""
    if size is None:
        output.write(json.dumps([sequence, None]).encode() + b"\n")
        return
    preview_bytes(size, frame.width, frame.height)
    rgb = _masked(frame, mask)
    data = _resize(rgb, size, small_mask)
    output.write(json.dumps([sequence, size]).encode() + b"\n")
    output.write(data)
    output.flush()
    _requested_regions(source, output, sequence, rgb)


def _requested_regions(source, output, sequence, rgb):
    number, boxes = json.loads(source.readline(4096))
    if (
        type(number) is not int
        or number != sequence
        or not isinstance(boxes, list)
        or len(boxes) > MAX_PEOPLE
    ):
        raise ValueError("unexpected preview reply")
    _regions(output, sequence, rgb, boxes)
    output.flush()


def _codec(header, parameters):
    import av

    codec = av.CodecContext.create(header.codec, "r")
    codec.thread_count = 1
    codec.options = {"max_pixels": str(MAX_PIXELS), "err_detect": "explode"}
    codec.width, codec.height = header.width, header.height
    if parameters:
        codec.extradata = parameters
    return codec


def _run(make_codec=_codec, *, preview=_preview):
    import av

    source, output = sys.stdin.buffer, sys.stdout.buffer
    mask = Mask(tuple(Region.model_validate(m) for m in json.loads(source.readline())))
    small_mask = Mask(mask.regions)
    codec = None
    targets = {}

    def decode(packet):
        nonlocal codec, first
        try:
            for frame in codec.decode(packet):
                if (
                    frame.is_corrupt
                    or frame.pts is None
                    or (frame.width, frame.height) != dimensions
                    or (first and (not frame.key_frame or frame.pts != key_pts))
                ):
                    raise ValueError("invalid decoded picture")
                first = False
                target = targets.pop(frame.pts, None)
                if target is None:
                    continue
                sequence, request = target
                if request is True:
                    rgb = mask.apply(_rgb(frame, MAX_PIXELS * 3), *dimensions)
                    output.write(f"{sequence}\n".encode())
                    output.write(rgb)
                elif isinstance(request, dict):
                    preview(
                        source,
                        output,
                        sequence,
                        frame,
                        mask,
                        small_mask,
                        request["preview"],
                    )
                else:
                    _write_regions(output, sequence, frame, mask, request)
        except (av.error.FFmpegError, ValueError):
            # Never continue with concealed or mismapped references.
            codec = None

    for line in source:
        if line == b"end\n":
            if codec is not None:
                decode(None)
            output.write(b"ok\n")
            output.flush()
            return
        seq, wanted, fields = json.loads(line)
        header = Header.model_validate(fields)
        parameters = source.read(header.parameters_size)
        data = source.read(header.size)
        if len(data) != header.size:
            raise EOFError
        if header.keyframe:
            if codec is not None:
                decode(None)
            targets.clear()
            dimensions = header.width, header.height
            first = True
            key_pts = header.pts
            codec = make_codec(header, parameters)
        if codec is not None:
            packet = av.Packet(data)
            packet.pts, packet.dts = header.pts, header.dts
            packet.time_base = Fraction(header.numerator, header.denominator)
            if wanted:
                targets[header.pts] = seq, wanted
            decode(packet)
        # Acknowledge every packet to keep both pipe directions bounded.
        output.write(b"ok\n")
        output.flush()


if __name__ == "__main__":
    limit_memory()
    _run()
