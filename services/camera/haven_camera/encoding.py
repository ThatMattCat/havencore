"""Event encoders. Accept only recovered RGB, never remux camera packets."""

import io
from collections.abc import Iterable
from fractions import Fraction
from itertools import chain

from .masking import Mask
from .video import MAX_PIXELS, Picture

TIME_BASE = Fraction(1, 1000)
MAX_FILE = 64 << 20
MAX_CLIP_MS = 30_000
Crop = tuple[int, int, int, int]


def _frame(picture: Picture, mask: Mask, crop: Crop | None = None):
    import av

    w, h = picture.width, picture.height
    if not (0 < w <= 16384 and 0 < h <= 16384 and w * h <= MAX_PIXELS):
        raise ValueError("invalid picture size")
    # Reapply BOTH resolved masks at full resolution before cropping or scaling.
    rgb = memoryview(mask.apply(picture.rgb, w, h))
    left, top, right, bottom = crop if crop is not None else (0, 0, w, h)
    if not (
        all(type(n) is int for n in (left, top, right, bottom))
        and 0 <= left < right <= w
        and 0 <= top < bottom <= h
    ):
        raise ValueError("invalid crop")
    frame = av.VideoFrame(right - left, bottom - top, "rgb24")
    plane = frame.planes[0]
    pixels = memoryview(plane)
    stride = frame.width * 3
    for row in range(frame.height):
        start = ((row + top) * w + left) * 3
        dest = row * plane.line_size
        pixels[dest : dest + stride] = rgb[start : start + stride]
    return frame


def _png(frame) -> bytes:
    import av

    codec = av.CodecContext.create("png", "w")
    codec.width, codec.height = frame.width, frame.height
    codec.pix_fmt = "rgb24"
    codec.time_base = TIME_BASE
    codec.thread_count = 1
    (packet,) = codec.encode(frame)
    if packet.size > MAX_FILE:
        raise ValueError("still too large")
    return bytes(packet)


def still(picture: Picture, mask: Mask, crop: Crop | None, thumbnail: bool):
    frame = _frame(picture, mask, crop)
    image = _png(frame)
    if not thumbnail:
        return image, None
    scale = min(1, 256 / max(frame.width, frame.height))
    small = frame.reformat(
        width=max(1, int(frame.width * scale)), height=max(1, int(frame.height * scale))
    )
    return image, _png(small)


class _Output(io.BytesIO):
    def write(self, data):
        if self.tell() + len(data) > MAX_FILE:
            raise ValueError("clip too large")
        return super().write(data)


def clip(first: Picture, rest: Iterable[Picture], mask: Mask) -> tuple[bytes, int]:
    """One contiguous main-stream interval. Preserve variable millisecond PTS."""
    import av

    data = _Output()
    with av.open(data, "w", format="mp4") as output:
        video = output.add_stream("libx264rgb")
        video.width, video.height = first.width, first.height
        video.pix_fmt = "rgb24"
        # Tag the lossless RGB as sRGB. Without the primaries and transfer
        # metadata Chromium can interpret the three planes as YUV.
        video.codec_context.color_primaries = 1  # BT.709
        video.codec_context.color_trc = 13  # IEC 61966-2-1
        video.codec_context.colorspace = 0  # identity matrix
        video.codec_context.color_range = 2  # full
        video.time_base = video.codec_context.time_base = TIME_BASE
        video.codec_context.thread_count = 1
        # Lossless RGB keeps exclusion edges black without chroma subsampling.
        video.options = {"crf": "0", "preset": "ultrafast", "tune": "zerolatency"}
        previous = -1
        end = 0
        for index, picture in enumerate(chain((first,), rest)):
            offset = picture.observed_ms - first.observed_ms
            if (
                not isinstance(picture, Picture)
                or picture.session is not first.session
                or picture.epoch != first.epoch
                or picture.stream != first.stream
                or (picture.width, picture.height) != (first.width, first.height)
                or not previous < offset <= end
                or not 0 < picture.duration_ms <= 10000
            ):
                raise ValueError("discontinuous clip")
            previous, end = offset, offset + picture.duration_ms
            if index >= 900 or end > MAX_CLIP_MS:
                raise ValueError("clip too long")
            frame = _frame(picture, mask)
            frame.time_base, frame.pts = TIME_BASE, offset
            (packet,) = video.encode(frame)
            packet.duration = picture.duration_ms
            output.mux(packet)
        if index == 0 or video.encode(None):
            raise ValueError("incomplete clip")
    return data.getvalue(), end
