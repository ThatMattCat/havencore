"""Still pictures cut from a stored event, for the chat model to look at.

One frame is decoded at a chosen moment: from the original Clear file when
it is there, else from the playback copy. The video is only read. Nothing
is written to the event.
"""

import base64
import io
from pathlib import Path

# The wide picture's width and the close crop's longer side, in pixels.
WIDE_WIDTH = 1536
CROP_PIXELS = (384, 768)
# Room around the subject's box in the close crop, as a share of its longer side.
CROP_MARGIN = 0.4
# Frames decoded past a key frame before giving up on a moment.
MAX_FRAMES = 240


def best_point(points):
    """The moment a subject shows best: large in the picture and sure."""

    def worth(p):
        box = p["box"]
        return p.get("score", 0.5) * ((box[2] - box[0]) * (box[3] - box[1])) ** 0.5

    return max(points, key=worth)


def _decode(path: Path, seconds: float):
    """The frame of one video file nearest after `seconds` from its start."""
    import av

    with av.open(str(path)) as source:
        stream = source.streams.video[0]
        stream.thread_type = "AUTO"
        start = stream.start_time or 0
        target = start + int(max(0.0, seconds) / stream.time_base)
        source.seek(target, stream=stream, backward=True)
        last = None
        for count, frame in enumerate(source.decode(stream)):
            if frame.pts is None:
                continue
            last = frame
            if frame.pts >= target or count >= MAX_FRAMES:
                break
        if last is None:
            raise ValueError("no picture at that moment")
        return last.to_image()


def frame(directory: Path, data: dict, t: float):
    """(picture, source) of an event at clip time `t` ms: Clear, else playback."""
    directory = Path(directory)
    segments = (data.get("clear") or {}).get("segments") or []
    inside = [s for s in segments if s["start"] <= t <= s["end"]]
    for segment in inside or sorted(segments, key=lambda s: min(abs(t - s["start"]), abs(t - s["end"])))[:1]:
        path = directory / segment["file"]
        if path.is_file():
            try:
                return _decode(path, (t - segment["start"]) / 1000), "clear"
            except Exception:  # noqa: BLE001 - fall back to the playback copy
                break
    video = data.get("video") or {}
    path = directory / video.get("file", "play.mp4")
    return _decode(path, (t - video.get("offset_ms", 0)) / 1000), "play"


def crop(image, box, margin=CROP_MARGIN, pixels=CROP_PIXELS):
    """A close picture of one box (0..1 coordinates), with room around it."""
    width, height = image.size
    left, top, right, bottom = box[0] * width, box[1] * height, box[2] * width, box[3] * height
    pad = margin * max(right - left, bottom - top)
    area = (
        int(max(0, left - pad)),
        int(max(0, top - pad)),
        int(min(width, right + pad)),
        int(min(height, bottom + pad)),
    )
    cut = image.crop(area)
    longer = max(cut.size)
    wanted = min(max(longer, pixels[0]), pixels[1])
    if wanted != longer:
        scale = wanted / longer
        cut = cut.resize((max(1, round(cut.width * scale)), max(1, round(cut.height * scale))))
    return cut


def wide(image, box=None, width=WIDE_WIDTH):
    """The whole picture, smaller, with the subject's box marked."""
    from PIL import ImageDraw

    small = image.resize((width, max(1, round(image.height * width / image.width))))
    if box is not None:
        w, h = small.size
        ImageDraw.Draw(small).rectangle(
            (box[0] * w - 3, box[1] * h - 3, box[2] * w + 3, box[3] * h + 3), outline="#ff2020", width=3
        )
    return small


def data_url(image, quality=88) -> str:
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(out.getvalue()).decode()


def points_of(data: dict, subject) -> list:
    """Every box of one subject (or track) of an event, in time order."""
    analysis = data.get("analysis") or {}
    tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
    for row in analysis.get("subjects") or ():
        if row.get("id") == subject:
            found = [p for i in row.get("tracks") or () for p in (tracks.get(i) or {}).get("points", ())]
            return sorted(found, key=lambda p: p["t"])
    return list((tracks.get(subject) or {}).get("points", ()))


def pair(directory: Path, data: dict, subject) -> tuple:
    """A wide picture and a close crop of one subject at its best moment.

    Returns ([wide, crop] as data URLs, {"t", "from"}).
    """
    points = points_of(data, subject)
    if not points:
        raise ValueError("the subject has no path")
    point = best_point(points)
    image, source = frame(directory, data, point["t"])
    urls = [data_url(wide(image, point["box"])), data_url(crop(image, point["box"]))]
    return urls, {"t": point["t"], "from": source}
