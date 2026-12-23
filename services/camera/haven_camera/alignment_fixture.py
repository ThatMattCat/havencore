"""Two generated H.264 tracks. Only the fixture generator knows the common plane."""

from pathlib import Path

import av
import numpy as np

from .domain import Detection, Manifest
from .face_views import Calibration
from .settings import Region

PLANE = Calibration(camera="panorama", sub=(1536, 432), main=(7680, 2160))
FPS = {"sub": 10, "main": 20}
DELAY = {"sub": 20, "main": 60}
PHASE = {"sub": 0, "main": 20}
RESET_MS = 2000
END_MS = 4000
DROP_MS = 1650
# Cover a short stretch of the head's route, leaving the body visible.
MASKS = (Region(polygon=[[0.67, 0.2], [0.7, 0.2], [0.7, 0.42], [0.67, 0.42]]),)


def arrival(role, tick):
    # Independent sampling phase, constant transport offset, then increasing
    # delay after reconnect. Neither clock correction nor a larger packet
    # jitter allowance should make the late samples safe to pair.
    drift = max(0, tick - 3000) // 7 if role == "main" else 0
    return tick + PHASE[role] + DELAY[role] + drift


def _paint(size, t, role):
    width, height = size
    frame = av.VideoFrame(width, height, "yuv420p")
    for i, plane in enumerate(frame.planes):
        np.frombuffer(plane, np.uint8).fill(128 if i else 32)
    y = np.frombuffer(frame.planes[0], np.uint8).reshape(height, -1)

    def box(x, top, w, h, value):
        a, b = round((x - w / 2) * width), round(top * height)
        y[b : b + round(h * height), a : a + round(w * width)] = value

    # A large competing vehicle stays well away from the smaller subject.
    box(0.14 + 0.18 * abs(t % 1200 - 600) / 600, 0.52, 0.2, 0.34, 92)
    if 100 <= t < 1000 or 1200 <= t:
        # Brief pass, then a longer pass with a stop across the reconnect.
        x = (
            0.55 + t / 5000
            if t < 1000
            else 0.51 + (min(t, 1900) - 1200 + max(0, t - 2300)) / 6000
        )
        box(x, 0.25, 0.075, 0.55, 158)
        box(x, 0.28, 0.023, 0.09, 235)
        if role == "main":
            for i in range(7):
                if (t * FPS["main"] // 1000) & (1 << i):
                    box(x + (i - 3) * 0.023 / 9, 0.31, 0.002, 0.02, 158)
    return frame


def generate(path: Path, role: str, size, *, hevc=False, quiet_s=0):
    rate = FPS[role]
    with av.open(str(path), "w", format="matroska") as output:
        video = output.add_stream("libx265" if hevc else "libx264", rate=rate)
        video.width, video.height = size
        video.pix_fmt = "yuv420p"
        video.codec_context.thread_count = 2
        options = {
            "preset": "ultrafast",
            "g": str(rate // 2),
            "bf": "0",
            "tune": "zerolatency",
        }
        if hevc:
            # Keep the same closed half-second groups. Avoid sizing native
            # thread pools from every CPU on the host for this tiny scene.
            options["x265-params"] = (
                "pools=none:frame-threads=1:wpp=0:log-level=error:"
                "open-gop=0:scenecut=0:bframes=0"
            )
        else:
            options["sc_threshold"] = "0"
        video.options = options
        for i in range(END_MS * rate // 1000 + quiet_s * rate):
            tick = i * 1000 // rate + PHASE[role]
            frame = _paint(size, tick if tick < END_MS else 0, role)
            frame.pts = i
            for packet in video.encode(frame):
                output.mux(packet)
        for packet in video.encode(None):
            output.mux(packet)


class Shapes:
    """Read painted silhouettes in the scanner's actual masked, padded windows."""

    manifest = Manifest("fixture", 1, ("person", "vehicle"), "RGB", "detector/v1")
    size = 384

    def healthy(self):
        return True

    async def detect(self, image, deadline):
        plane = image.getchannel(0)
        found = []
        for label, low, high in (("person", 145, 255), ("vehicle", 77, 101)):
            bounds = plane.point(
                [255 if low <= p <= high else 0 for p in range(256)]
            ).getbbox()
            if bounds:
                box = tuple(n / self.size for n in bounds)
                found.append(Detection(label, 0.95, box))
        return tuple(found)


def positions(path, role, plane):
    """Measure the white marker independently of detection and clock correction."""
    from .decoder import _rgb
    from .masking import Mask

    mask = Mask(MASKS)
    with path.open("rb") as file, av.open(file, format="matroska") as source:
        stream = source.streams.video[0]
        stream.thread_count = 1
        size = getattr(plane, role)
        for frame in source.decode(stream):
            if (frame.width, frame.height) != size:
                raise ValueError("unexpected field of view")
            t = int(frame.pts * frame.time_base * 1000)
            if role == "main" and DROP_MS <= t < RESET_MS:
                continue
            # Sample the same masked plane at preview scale for both roles.
            rgb = mask.apply(_rgb(frame.reformat(*plane.sub)), *plane.sub)
            width, height = plane.sub
            row = np.frombuffer(rgb, np.uint8).reshape(height, width, 3)[
                height // 3, :, 0
            ]
            yield t, arrival(role, t), marker(row)


def marker(row):
    """Reject missing, partial, masked or competing marks."""
    lit = np.flatnonzero(row > 225)
    if not len(lit) or lit[-1] - lit[0] + 1 != len(lit):
        return None
    if not 0.021 * len(row) <= len(lit) <= 0.025 * len(row):
        return None
    return (int(lit[0]) + int(lit[-1]) + 1) / 2


def read_marker(head):
    """Read the seven-bit frame number only from an intact, owned main marker."""
    pixels = np.frombuffer(head.rgb, np.uint8).reshape(head.height, head.width, 3)
    x, y, u, v = head.owner
    patch = pixels[y:v, x:u, 0]
    rows, cols = np.nonzero(patch > 225)
    if not len(rows):
        return None
    a, b = int(cols.min()), int(cols.max()) + 1
    if abs((b - a) - round(PLANE.main[0] * 0.023)) > 2:
        return None
    # A mask across even part of the mark invalidates the reading.
    mark = patch[rows.min() : rows.max() + 1, a:b]
    if not mark.size or mark.min() < 10:
        return None
    return sum(
        int(mark[len(mark) // 2, (2 * i + 3) * mark.shape[1] // 18] < 200) << i
        for i in range(7)
    )
