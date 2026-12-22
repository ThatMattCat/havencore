"""One-shot CPU worker for a single masked camera-store MP4. No file or URL inputs."""

import base64
import io
import json
import sys
from fractions import Fraction

MAX_SOURCE = 64 << 20
MAX_OUTPUT = 8 << 20
STEP = 500  # Glimmer's two samples per second
GRID = 32


def _targets(at, duration, mode, seconds):
    if mode == "action":
        # Align the sampling grid to the actual transition, even near an edge.
        # Use whole seconds so temporal pairs survive a second sampling pass.
        left = at // STEP
        right = (duration - 1 - at) // STEP
        count = min(left + 1 + right, seconds * 2)
        count -= count % 2
        if count >= 4:
            start = at - min(left, max(count // 2, count - 1 - right)) * STEP
            return range(start, start + STEP * count, STEP)
    if mode == "change" and at >= STEP and duration - at > STEP:
        return [at - STEP, at + STEP]
    return [at]


def _frames(data, duration):
    import av

    # The camera encoder writes a single lossless RGB stream with millisecond
    # PTS. Reject unknown tracks, jumps and stretched frames instead of filling
    # missing coverage with the last picture.
    with av.open(io.BytesIO(data), format="mp4") as source:
        (stream,) = source.streams
        if (
            stream.type != "video"
            or stream.codec_context.name != "h264"
            or not 0 < stream.width * stream.height <= 4096 * 2160
            or not 2 <= stream.frames <= 900
        ):
            raise ValueError("unexpected camera stream")
        stream.thread_count = 1
        end = i = 0
        for i, frame in enumerate(source.decode(stream), 1):
            start = frame.pts * frame.time_base * 1000
            length = frame.duration * frame.time_base * 1000
            if (
                i > stream.frames
                or frame.is_corrupt
                or frame.format.name != "gbrp"
                or (frame.width, frame.height) != (stream.width, stream.height)
                or start != end
                or length.denominator != 1
                or not 0 < length <= STEP
            ):
                raise ValueError("incomplete camera coverage")
            end += int(length)
            yield int(start), end, frame
        if end != duration or i != stream.frames:
            raise ValueError("camera timing mismatch")


def _sharpness(frame):
    # Small luma gradient score. Use only within a narrow time tolerance
    # for context views, never to replace the frame containing an instant.
    plane = frame.reformat(width=64, height=36, format="gray").planes[0]
    pixels = memoryview(plane)
    return sum(
        abs(pixels[i] - pixels[i - 1])
        for row in range(36)
        for i in range(row * plane.line_size + 1, row * plane.line_size + 64)
    )


def _rgb(frame):
    scale = min(1, 640 / max(frame.width, frame.height))
    return frame.reformat(
        width=max(1, int(frame.width * scale)),
        height=max(1, int(frame.height * scale)),
        format="rgb24",
    )


def _png(frame):
    import av

    codec = av.CodecContext.create("png", "w")
    codec.width, codec.height = frame.width, frame.height
    codec.pix_fmt = "rgb24"
    codec.time_base = Fraction(1, 2)
    codec.thread_count = 1
    (packet,) = codec.encode(frame)
    return bytes(packet)


def _video(frames):
    import av

    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as output:
        stream = output.add_stream("libx264rgb", rate=2)
        stream.width, stream.height = frames[0].width, frames[0].height
        stream.pix_fmt = "rgb24"
        stream.thread_count = 1
        stream.options = {"crf": "0", "preset": "ultrafast", "tune": "zerolatency"}
        for index, frame in enumerate(frames):
            frame.pts, frame.time_base = index, Fraction(1, 2)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))
    return data.getvalue()


def doorstep(data, duration_ms, region):
    """Sample the same small rectangle at both ends. Never fill a gap."""
    if not 0 < len(data) <= MAX_SOURCE or not 3000 <= duration_ms <= 30_000:
        raise ValueError("invalid doorstep clip")
    left, top, right, bottom = region
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError("invalid doorstep")
    targets = (
        0,
        STEP,
        2 * STEP,
        duration_ms - 3 * STEP,
        duration_ms - 2 * STEP,
        duration_ms - STEP,
    )
    offsets, media = [], []
    for start, end, frame in _frames(data, duration_ms):
        if len(offsets) == len(targets) or not start <= targets[len(offsets)] < end:
            continue
        w, h = frame.width, frame.height
        dx, dy = (right - left) * w / GRID, (bottom - top) * h / GRID
        if min(dx, dy) < 1:
            raise ValueError("doorstep too small")
        rgb = frame.reformat(format="rgb24").planes[0]
        pixels = memoryview(rgb)
        patch = bytearray()
        for y in range(GRID):
            row = int(top * h + (y + 0.5) * dy) * rgb.line_size
            for x in range(GRID):
                pos = row + int(left * w + (x + 0.5) * dx) * 3
                patch.extend(pixels[pos : pos + 3])
        offsets.append(start)
        media.append(base64.b64encode(patch).decode("ascii"))
    if len(offsets) != 6:
        raise ValueError("incomplete doorstep views")
    return {"offsets": offsets, "media": media}


def select(data, duration_ms, at_ms, mode, seconds=4):
    """Return original PTS offsets and either 1-2 PNGs or one silent 2 fps MP4."""
    if (
        not 0 < len(data) <= MAX_SOURCE
        or not 0 <= at_ms < duration_ms <= 30_000
        or mode not in ("view", "instant", "change", "action")
        or not 2 <= seconds <= 16
    ):
        raise ValueError("invalid selection")
    targets = _targets(at_ms, duration_ms, mode, seconds)
    chosen = {}
    for start, end, frame in _frames(data, duration_ms):
        for target in targets:
            exact = start <= target < end
            if mode == "view" or len(targets) == 2:
                distance = abs(target - start)
                if not exact and distance > 125:
                    continue
                # A slight contrast change at a mask edge should not shift
                # the timestamp. Require 10% more detail to move by 100 ms.
                rank = (_sharpness(frame) / (1000 + distance), -distance)
            elif exact:
                rank = (0, 0)
            else:
                continue
            if target not in chosen or rank > chosen[target][0]:
                chosen[target] = (rank, start, _rgb(frame))

    offsets = [chosen[t][1] for t in targets]
    frames = [chosen[t][2] for t in targets]
    if len(frames) > 2:
        media = [_video(frames)]
    else:
        media = [_png(frame) for frame in frames]
        if len(media) == 2 and media[0] == media[1]:
            offsets.pop()
            media.pop()
    if sum(map(len, media)) > MAX_OUTPUT:
        raise ValueError("selection too large")
    return {
        "offsets": offsets,
        "media": [base64.b64encode(item).decode("ascii") for item in media],
    }


if __name__ == "__main__":
    import os
    import resource

    os.nice(10)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_CPU, (8, 8))
    resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
    request = json.loads(sys.stdin.buffer.readline(512))
    decode = doorstep if "region" in request else select
    result = decode(sys.stdin.buffer.read(MAX_SOURCE + 1), **request)
    json.dump(result, sys.stdout)
