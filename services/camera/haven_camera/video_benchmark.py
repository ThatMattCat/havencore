"""Measure action survival through actual masking, encoding and scene selection."""

import base64
import io
from datetime import datetime, timedelta, timezone
from time import perf_counter

import av

from .encoding import clip
from .masking import Mask
from .settings import Region
from .video import Picture

# Frame intervals are half-open. The blue channel is a synthetic reader,
# independent of frame numbers, for scoring recovered actions without a VLM.
ACTIONS = (
    ("approach", 105, 150),
    ("place", 356, 357),
    ("leave", 707, 727),
)
FPS = 30
SECONDS = 30
MAX_FRAMES = 32


def numbered(seconds: int, markers: dict[int, int]) -> tuple[bytes, int]:
    session = object()
    origin = datetime(2030, 1, 1, tzinfo=timezone.utc)

    def picture(i):
        start = i * 1000 // FPS
        at = origin + timedelta(milliseconds=start)
        # Two lossless color channels encode the source number. The third
        # marks a labeled action. The left edge must stay black throughout.
        pixel = bytes([i // 256, i % 256, markers.get(i, 0)])
        return Picture(
            ("demo", "main"),
            1,
            i,
            start,
            at,
            at,
            0,
            session,
            96,
            64,
            pixel * (96 * 64),
            (i + 1) * 1000 // FPS - start,
        )

    mask = Mask((Region(polygon=[[0, 0], [0.2, 0], [0.2, 1], [0, 1]]),))
    return clip(picture(0), map(picture, range(1, seconds * FPS)), mask)


def _decode(data: bytes, indices=None) -> list[tuple[int, int]]:
    samples = []
    with av.open(io.BytesIO(data)) as source:
        (stream,) = source.streams
        if stream.type != "video":
            raise ValueError("unexpected stream")
        stream.thread_count = 1
        for i, frame in enumerate(source.decode(stream)):
            if indices is not None and i not in indices:
                continue
            pixels = frame.to_ndarray(format="rgb24")
            if pixels[:, :20].any():
                raise ValueError("unmasked sample")
            high, low, marker = map(int, pixels[32, 48])
            samples.append((high * 256 + low, marker))
    return samples


def _score(batches, markers) -> dict:
    sequence = []
    frames = []
    previous = -1
    for samples in batches:
        if not 0 < len(samples) <= MAX_FRAMES:
            raise ValueError("invalid selection size")
        frames.append([])
        for number, marker in samples:
            ordered = previous < number < SECONDS * FPS
            if not ordered or marker != markers.get(number, 0):
                raise ValueError("damaged or unordered sample")
            previous = number
            frames[-1].append(number)
            if marker:
                label = ACTIONS[marker - 1][0]
                if not sequence or sequence[-1] != label:
                    sequence.append(label)
    truth = [label for label, _, _ in ACTIONS]
    return {
        "requests": len(batches),
        "frames_by_request": frames,
        "samples": sum(map(len, frames)),
        "recovered_sequence": sequence,
        "missed": [label for label in truth if label not in sequence],
        "complete_sequence": sequence == truth,
    }


def run(select) -> tuple[dict, dict]:
    """Compare four policies. Each clip gets its own request and source time map."""
    import numpy as np

    markers = {
        i: code
        for code, (_, start, end) in enumerate(ACTIONS, 1)
        for i in range(start, end)
    }
    source, duration = numbered(SECONDS, markers)
    runs = {}
    timings = {}
    # Synthetic sensor cues. Only 'place' aligns exactly with a one-frame action.
    for policy, mode, anchors in (
        ("still_pair", "change", [371]),
        ("uniform", None, []),
        ("window", "action", [356]),
        ("multiple_clips", "action", [120, 356, 720]),
    ):
        start = perf_counter()
        batches = []
        size = 0
        if mode is None:
            # Match the capped uniform grid checked by camera_loader.py.
            indices = np.linspace(0, FPS * SECONDS - 1, MAX_FRAMES, dtype=int).tolist()
            samples = _decode(source, set(indices))
            if [i for i, _ in samples] != indices:
                raise ValueError("uniform sampling mismatch")
            batches.append(samples)
            size = len(source)
        else:
            for at in anchors:
                selected = select(source, duration, at * 1000 // FPS, mode, 4)
                media = selected["media"]
                if len(media) != (2 if mode == "change" else 1):
                    raise ValueError("unexpected media count")
                samples = []
                for encoded in media:
                    data = base64.b64decode(encoded, validate=True)
                    size += len(data)
                    samples.extend(_decode(data))
                if (
                    len(samples) != (2 if mode == "change" else 8)
                    or [i * 1000 // FPS for i, _ in samples] != selected["offsets"]
                ):
                    raise ValueError("source time mismatch")
                batches.append(samples)
        timings[policy] = round((perf_counter() - start) * 1000, 3)
        runs[policy] = {
            "anchor_frames": anchors,
            "payload_bytes": size,
            **_score(batches, markers),
        }
    return {
        "fixture": "numbered-actions/v1",
        "source_frames": SECONDS * FPS,
        "source_fps": FPS,
        "duration_ms": duration,
        "actions": [
            {"label": label, "first": a, "end_exclusive": b} for label, a, b in ACTIONS
        ],
        "window_seconds": 4,
        "window_fps": 2,
        "video_limit_per_request": MAX_FRAMES,
        "reader": "synthetic_rgb_markers",
        "runs": runs,
        "model_inference": None,
    }, {"selection_and_decode_ms": timings}
