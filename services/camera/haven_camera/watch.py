"""A small copy of an event's playback video, for a model to watch.

A model looks at a few dozen pictures of a clip, not at every frame, and
shrinks each one anyway. This takes evenly spaced frames, makes them at
most ``WIDTH`` wide and writes them as one short MP4 in memory. The copy
plays as long as the original, so a moment in it is the same moment in the
event. The original is only read, and nothing is stored.
"""

import io
from fractions import Fraction

WIDTH = 1280
# The chat model samples video at two frames a second.
PER_SECOND = 2
FRAMES, MAX_FRAMES = 48, 64
THREADS = 4


def copy(video: bytes, frames: int = FRAMES):
    """(MP4 bytes, frames in it, seconds it lasts). ValueError without a picture."""
    import av

    frames = max(2, min(int(frames), MAX_FRAMES))
    with av.open(io.BytesIO(video)) as source:
        stream = source.streams.video[0]
        stream.thread_type = "AUTO"
        stream.codec_context.thread_count = THREADS
        start = float((stream.start_time or 0) * stream.time_base)
        if stream.duration:
            length = float(stream.duration * stream.time_base)
        else:
            length = (source.duration or 0) / 1_000_000
        if length <= 0:
            raise ValueError("the video has no length")
        frames = max(2, min(frames, int(length * PER_SECOND)))
        gap = length / frames
        width = min(WIDTH, stream.width) // 2 * 2
        height = max(2, round(stream.height * width / stream.width / 2) * 2)
        kept = []
        for frame in source.decode(stream):
            if frame.pts is None:
                continue
            at = float(frame.pts * stream.time_base) - start
            # A gap in the recording repeats the picture that ended it, so
            # the copy keeps the original's timing.
            small = None
            while len(kept) < frames and at + 1e-6 >= len(kept) * gap:
                small = small or frame.reformat(width, height, "yuv420p")
                kept.append(small)
            if len(kept) == frames:
                break
    if not kept:
        raise ValueError("the video has no picture")
    kept += [kept[-1]] * (frames - len(kept))

    out = io.BytesIO()
    rate = Fraction(frames / length).limit_denominator(1000)
    with av.open(out, "w", format="mp4") as target:
        dest = target.add_stream("libx264", rate=rate)
        dest.width, dest.height, dest.pix_fmt = width, height, "yuv420p"
        dest.codec_context.thread_count = THREADS
        dest.options = {"preset": "veryfast", "crf": "23", "bf": "0"}
        for index, picture in enumerate(kept):
            frame = av.VideoFrame.from_ndarray(picture.to_ndarray(), format="yuv420p")
            frame.pts, frame.time_base = index, 1 / rate
            target.mux(dest.encode(frame))
        target.mux(dest.encode())
    return out.getvalue(), len(kept), length
