"""Small pictures of one event, for lists.

Two kinds, each in two sizes, kept in the event's own folder so they move
to the share with it:

    thumbs/subject-1.jpg   320x180   a 16:9 crop around the subject that matters
    thumbs/subject-2.jpg   640x360   the same for sharp screens
    thumbs/wide-1.jpg      480 wide  the whole view, in the camera's own shape
    thumbs/wide-2.jpg      960 wide

The subject is the one the verdict rests on, else the most significant
moving one: a person before an animal before a vehicle, one that went
somewhere before one that only shifted on its spot, then the one that was
in view longest and largest. The picture is cut from the stored video
at a good moment for that subject: its best face view when it has one,
else where it is large, whole and slow. An event with nothing moving, or
with no video left, has only the wide pictures, made from ``thumb.jpg``.

The video is only read. ``thumb.jpg`` is never changed. What was made is
recorded as ``thumbs`` in event.json: ``v`` changes whenever a picture
changes, so an address that carries it can be cached for good.
"""

import hashlib
import io
import json
import os
import time
from datetime import datetime
from pathlib import Path

from . import pictures

# Counts changes to how the pictures are chosen and drawn. A stored event
# made with another number is made again by the next refresh or backfill.
VERSION = 1
FOLDER = "thumbs"
KINDS = ("subject", "wide")
ASPECT = 16 / 9
# Pixels of each size. The wide picture keeps the camera's own shape.
SUBJECT_SIZES = {1: (320, 180), 2: (640, 360)}
WIDE_WIDTHS = {1: 480, 2: 960}
QUALITY = {1: 76, 2: 68}
ORDER = {"person": 0, "animal": 1, "vehicle": 2}
# The crop is this many times the subject's height, and this many times
# its width, whichever asks for more: the rest is the scene around it.
ROOM_HIGH = 2.0
ROOM_WIDE = 1.6
# The crop is never smaller than this share of the picture's height, so a
# far subject keeps its surroundings and is not blown up into a blur.
LEAST = 0.25
# A subject whose centre moved less than this many of its own lengths only
# shifted on its spot: a parked car that damaged video made look alive
# comes after a car that drove past, however large it is.
WENT = 0.5
# A box this close to the picture's border is cut off by it.
EDGE = 0.01
# What a cut-off subject is worth against a whole one. Feet at the bottom
# border are common close to the camera and matter least.
CUT_SIDE = 0.5
CUT_BOTTOM = 0.85
# A fast subject blurs. Body lengths per second, weighted this much.
SPEED_WEIGHT = 0.25
# A face view counts when its time lies this close to a tracked box.
FACE_REACH_MS = 1500
CACHE_FOREVER = "private, max-age=31536000, immutable"
CACHE_CHECK = "private, no-cache"


# ---- which subject ---------------------------------------------------------
def _rows(analysis: dict) -> list:
    """Subjects, or the tracks of an event analysed before they were joined."""
    rows = analysis.get("subjects")
    return rows if rows is not None else analysis.get("tracks") or []


def _area(box) -> float:
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])


def weight(points) -> float:
    """How much of the event a subject fills: long in view and large."""
    return sum(_area(p["box"]) ** 0.5 for p in points)


def travel(points) -> float:
    """How far a subject's centre went, in its own lengths."""
    if len(points) < 2:
        return 0.0
    xs = sorted((p["box"][0] + p["box"][2]) / 2 for p in points)
    ys = sorted((p["box"][1] + p["box"][3]) / 2 for p in points)
    lengths = sorted(max(p["box"][2] - p["box"][0], p["box"][3] - p["box"][1]) for p in points)
    trim = len(points) // 50  # one stray box is not a journey
    reach = max(xs[-1 - trim] - xs[trim], ys[-1 - trim] - ys[trim])
    return reach / max(lengths[len(lengths) // 2], 1e-6)


def decided(data: dict):
    """The subject the stored verdict rests on, or None."""
    verdict = data.get("verdict")
    if not isinstance(verdict, dict):
        return None
    found = (verdict.get("facts") or {}).get("subject")
    if found:
        return found
    # A second look that stands was about one subject, also when the text
    # answer named none.
    if verdict.get("stands") == "picture":
        return (verdict.get("picture") or {}).get("subject")
    return None


def choose(data: dict):
    """(subject row, its points, why) for the subject to show, or (None, [], None).

    `why` is "verdict" for the subject the verdict rests on and "largest"
    for the most significant moving one. Still objects are never shown. A
    subject inside ignore areas is shown only when nothing else moved, and
    one that only shifted on its spot only when no other of its kind went
    anywhere.
    """
    analysis = data.get("analysis") or {}
    found = []
    for row in _rows(analysis):
        if row.get("static"):
            continue
        points = pictures.points_of(data, row.get("id"))
        if points:
            found.append((row, points))
    if not found:
        return None, [], None
    wanted = decided(data)
    for row, points in found:
        if wanted is not None and row.get("id") == wanted:
            return row, points, "verdict"
    row, points = min(
        found,
        key=lambda pair: (
            bool(pair[0].get("ignored")),
            ORDER.get(pair[0].get("label"), 3),
            travel(pair[1]) < WENT,
            -weight(pair[1]),
            str(pair[0].get("id")),
        ),
    )
    return row, points, "largest"


# ---- which moment ----------------------------------------------------------
def whole(box) -> float:
    """1 for a box clear of the picture's border, less for one it cuts."""
    if box[0] <= EDGE or box[2] >= 1 - EDGE or box[1] <= EDGE:
        return CUT_SIDE
    return CUT_BOTTOM if box[3] >= 1 - EDGE else 1.0


def _speed(before, point, after) -> float:
    """Body lengths a second around one box, from its neighbours in time."""
    fastest = 0.0
    for other in (before, after):
        if other is None:
            continue
        seconds = abs(point["t"] - other["t"]) / 1000
        if not 0 < seconds <= 2:
            continue
        a, b = point["box"], other["box"]
        moved = (((a[0] + a[2] - b[0] - b[2]) / 2) ** 2 + ((a[1] + a[3] - b[1] - b[3]) / 2) ** 2) ** 0.5
        length = max(a[2] - a[0], a[3] - a[1], 1e-6)
        fastest = max(fastest, moved / length / seconds)
    return fastest


def best_point(points):
    """The box that shows a subject best: large, sure, whole and slow."""
    best, top = None, -1.0
    for i, point in enumerate(points):
        box = point["box"]
        before = points[i - 1] if i else None
        after = points[i + 1] if i + 1 < len(points) else None
        worth = (
            point.get("score", 0.5)
            * _area(box) ** 0.5
            * whole(box)
            / (1 + SPEED_WEIGHT * _speed(before, point, after))
        )
        if worth > top:
            best, top = point, worth
    return best


def box_at(points, t):
    """A subject's box at clip time `t`, between its two nearest boxes.

    None when the subject was not tracked within FACE_REACH_MS of `t`.
    """
    earlier = [p for p in points if p["t"] <= t]
    later = [p for p in points if p["t"] > t]
    before = earlier[-1] if earlier else None
    after = later[0] if later else None
    if before and after and after["t"] - before["t"] <= 2 * FACE_REACH_MS:
        k = (t - before["t"]) / (after["t"] - before["t"])
        return [a + (b - a) * k for a, b in zip(before["box"], after["box"])]
    near = min((p for p in (before, after) if p), key=lambda p: abs(p["t"] - t), default=None)
    if near is None or abs(near["t"] - t) > FACE_REACH_MS:
        return None
    return list(near["box"])


def face_views(data: dict, row: dict) -> list:
    """The saved face views of one subject: [{"t", "score", "box"}], best first.

    `box` is the subject's whole box at the view's time, not the face.
    """
    analysis = data.get("analysis") or {}
    tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
    members = [tracks[i] for i in row.get("tracks") or () if i in tracks] or (
        [row] if "points" in row else []
    )
    # A subject lists the views its pooled vote used. A lone track keeps its own.
    listed = row.get("faces") if "tracks" in row else None
    names = {f for f in listed or () if isinstance(f, str)}
    views = []
    for track in members:
        for face in track.get("faces") or ():
            if not isinstance(face, dict) or not isinstance(face.get("t"), (int, float)):
                continue
            if names and face.get("file") not in names:
                continue
            box = box_at(track.get("points") or [], face["t"])
            if box is not None:
                views.append({"t": int(face["t"]), "score": face.get("score") or 0.0, "box": box})
    return sorted(views, key=lambda v: v["score"] * whole(v["box"]), reverse=True)


def moment(data: dict, row: dict, points) -> dict:
    """{"t", "box", "moment"}: when to show one subject and where it is then."""
    if row.get("label") == "person":
        views = face_views(data, row)
        if views:
            return {"t": views[0]["t"], "box": views[0]["box"], "moment": "face"}
    point = best_point(points)
    return {"t": int(point["t"]), "box": list(point["box"]), "moment": "largest"}


# ---- the crop --------------------------------------------------------------
def window(box, size, aspect=ASPECT) -> tuple:
    """The crop of a picture around one box: (left, top, right, bottom) in pixels.

    `box` is in 0..1 of the picture and `size` is the picture's (width,
    height). The crop has the wanted shape, holds the box with the scene
    around it and never leaves the picture: near a border it slides
    inwards, so the subject sits off centre instead of beside a black bar.
    A box too large for any crop of that shape is centred and cut.
    """
    width, height = size
    left, top = min(max(box[0], 0.0), 1.0) * width, min(max(box[1], 0.0), 1.0) * height
    right, bottom = min(max(box[2], 0.0), 1.0) * width, min(max(box[3], 0.0), 1.0) * height
    high = max((bottom - top) * ROOM_HIGH, (right - left) * ROOM_WIDE / aspect, LEAST * height)
    high = min(high, height, width / aspect)
    wide = high * aspect
    x = min(max((left + right) / 2 - wide / 2, 0.0), width - wide)
    y = min(max((top + bottom) / 2 - high / 2, 0.0), height - high)
    x0, y0 = int(round(x)), int(round(y))
    return x0, y0, min(width, x0 + max(1, int(round(wide)))), min(height, y0 + max(1, int(round(high))))


def inside(box, area, size) -> list:
    """Where a box (0..1 of the picture) lies inside a crop, 0..1 of the crop."""
    width, height = size
    w, h = area[2] - area[0], area[3] - area[1]
    return [
        round(min(max((box[0] * width - area[0]) / w, 0.0), 1.0), 4),
        round(min(max((box[1] * height - area[1]) / h, 0.0), 1.0), 4),
        round(min(max((box[2] * width - area[0]) / w, 0.0), 1.0), 4),
        round(min(max((box[3] * height - area[1]) / h, 0.0), 1.0), 4),
    ]


# ---- drawing ---------------------------------------------------------------
def _jpeg(image, quality) -> bytes:
    out = io.BytesIO()
    image.convert("RGB").save(out, "JPEG", quality=quality, optimize=True, progressive=True)
    return out.getvalue()


def cut(image, area, scale: int) -> bytes:
    """One subject picture: the crop `area` of a frame at one of the sizes."""
    from PIL import Image

    small = image.resize(SUBJECT_SIZES[scale], Image.LANCZOS, box=area, reducing_gap=3.0)
    return _jpeg(small, QUALITY[scale])


def shrink(image, scale: int) -> bytes:
    """One wide picture: the whole frame, smaller, in its own shape."""
    from PIL import Image

    width = WIDE_WIDTHS[scale]
    size = (width, max(1, round(image.height * width / image.width)))
    return _jpeg(image.resize(size, Image.LANCZOS, reducing_gap=3.0), QUALITY[scale])


def _size(blob: bytes) -> list:
    from PIL import Image

    with Image.open(io.BytesIO(blob)) as image:
        return [image.width, image.height, len(blob)]


def token(files: dict) -> str:
    """A short name for a set of pictures. It changes when any of them does."""
    digest = hashlib.sha256()
    for name in sorted(files):
        digest.update(name.encode() + b"\0" + hashlib.sha256(files[name]).digest())
    return digest.hexdigest()[:16]


def name_of(kind: str, scale: int) -> str:
    return f"{kind}-{scale}.jpg"


# ---- one event -------------------------------------------------------------
def plan(data: dict) -> dict:
    """What an event's pictures should show, from its report alone."""
    row, points, why = choose(data)
    if row is None:
        return {"shows": "wide"}
    at = moment(data, row, points)
    return {
        "shows": "subject",
        "subject": row.get("id"),
        "label": row.get("label", "object"),
        "why": why,
        "moment": at["moment"],
        "t": at["t"],
        "frame_box": [round(v, 4) for v in at["box"]],
    }


def basis(wanted: dict) -> str:
    """The fingerprint of a plan under this version of the drawing."""
    text = json.dumps([VERSION, wanted], sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def current(directory: Path, data: dict, wanted: dict | None = None) -> bool:
    """Do the stored pictures still show what this report asks for?"""
    stored = data.get("thumbs")
    if not isinstance(stored, dict) or stored.get("error"):
        return False
    if stored.get("basis") != basis(plan(data) if wanted is None else wanted):
        return False
    folder = Path(directory) / FOLDER
    try:
        for kind, sizes in (stored.get("sizes") or {}).items():
            for scale, (_, _, length) in sizes.items():
                if (folder / name_of(kind, int(scale))).stat().st_size != length:
                    return False
    except (OSError, ValueError, TypeError):
        return False
    return bool(stored.get("sizes"))


def _store(folder: Path, files: dict):
    """Put the pictures in place and remove the ones no longer made."""
    try:
        os.mkdir(folder)  # one level only: never create a missing event folder
    except FileExistsError:
        pass
    for name, blob in files.items():
        path = folder / name
        try:
            if path.read_bytes() == blob:
                continue
        except OSError:
            pass
        tmp = folder / (name + ".tmp")
        tmp.write_bytes(blob)
        os.replace(tmp, path)
    for path in folder.iterdir():
        if path.name not in files:
            path.unlink()


def record_of(wanted: dict, files: dict, extra: dict, started: float) -> dict:
    sizes = {}
    for name, blob in files.items():
        kind, scale = name.removesuffix(".jpg").split("-")
        sizes.setdefault(kind, {})[scale] = _size(blob)
    return {
        "v": token(files),
        "made": VERSION,
        "basis": basis(wanted),
        "shows": "subject" if "subject" in sizes else "wide",
        **{k: wanted[k] for k in ("subject", "label", "why", "moment", "t") if k in wanted and "subject" in sizes},
        **extra,
        "sizes": sizes,
        "ms": round((time.monotonic() - started) * 1000),
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def wide_files(image) -> dict:
    return {name_of("wide", scale): shrink(image, scale) for scale in WIDE_WIDTHS}


def make(directory: Path, data: dict, force=False) -> tuple:
    """Make one event's pictures. Returns (the `thumbs` record, changed).

    Nothing is done while the stored pictures still show what the report
    asks for. The caller stores a changed record in event.json. With no
    frame to cut (no video, or it cannot be read) the wide pictures come
    from ``thumb.jpg`` and the record says why under `error`, so the next
    refresh tries again. Raises OSError when not even that is there.
    """
    from PIL import Image

    directory = Path(directory)
    wanted = plan(data)
    stored = data.get("thumbs") if isinstance(data.get("thumbs"), dict) else None
    if not force and current(directory, data, wanted):
        return stored, False
    started = time.monotonic()
    files, extra = None, {}
    if wanted["shows"] == "subject":
        try:
            image, source = pictures.frame(directory, data, wanted["t"])
            area = window(wanted["frame_box"], image.size)
            files = {name_of("subject", scale): cut(image, area, scale) for scale in SUBJECT_SIZES}
            files.update(wide_files(image))
            extra = {
                "from": source,
                "crop": [
                    round(area[0] / image.width, 4),
                    round(area[1] / image.height, 4),
                    round(area[2] / image.width, 4),
                    round(area[3] / image.height, 4),
                ],
                "box": inside(wanted["frame_box"], area, image.size),
                "wide_box": [round(min(max(v, 0.0), 1.0), 4) for v in wanted["frame_box"]],
            }
        except Exception as error:  # noqa: BLE001 - no video, or it cannot be read
            extra = {"error": f"no frame could be cut ({type(error).__name__})"}
    if files is None:
        with Image.open(directory / "thumb.jpg") as image:
            image.load()
            files = wide_files(image)
        extra["from"] = "thumb"
    _store(directory / FOLDER, files)
    record = record_of(wanted, files, extra, started)  # `ms` counts the storing too
    same = stored is not None and all(
        stored.get(k) == v for k, v in record.items() if k not in ("ms", "at")
    ) and set(stored) == set(record)
    return (stored, False) if same else (record, True)


def at_start(directory: Path, image) -> dict | None:
    """The wide pictures of an event that has just opened, from its first picture."""
    started = time.monotonic()
    files = wide_files(image)
    _store(Path(directory) / FOLDER, files)
    return record_of({"shows": "wide"}, files, {"from": "thumb"}, started)


def brief(stored) -> dict | None:
    """The part of `thumbs` that goes into an /events row."""
    if not isinstance(stored, dict) or not stored.get("v"):
        return None
    wide = ((stored.get("sizes") or {}).get("wide") or {}).get("1") or [None, None]
    row = {"v": stored["v"], "shows": stored.get("shows", "wide"), "wide": list(wide[:2])}
    if row["shows"] == "subject":
        row.update((k, stored.get(k)) for k in ("subject", "label", "why", "box", "wide_box"))
    return row


# ---- serving ---------------------------------------------------------------
def served(stored, kind: str, scale: int):
    """(file name, ETag) for one request, or None when there is no such picture.

    An event with no subject picture answers a request for one with its
    wide picture: the row's `shows` says which it is.
    """
    if not isinstance(stored, dict) or not stored.get("v") or kind not in KINDS:
        return None
    sizes = stored.get("sizes")
    has = (lambda k: str(scale) in (sizes.get(k) or {})) if isinstance(sizes, dict) else (
        # A list row has no sizes: it says what the event shows.
        lambda k: scale in WIDE_WIDTHS and (k == "wide" or stored.get("shows") == "subject")
    )
    actual = kind if has(kind) else "wide"
    if not has(actual):
        return None
    return name_of(actual, scale), f'"{stored["v"]}-{kind[0]}{scale}"'


def cache_control(stored, asked: str) -> str:
    """Cache for good under the address of this very version, else ask every time."""
    return CACHE_FOREVER if asked and isinstance(stored, dict) and asked == stored.get("v") else CACHE_CHECK


def not_modified(header, etag: str) -> bool:
    """Does an If-None-Match header name this ETag?"""
    if not header or not etag:
        return False
    for part in header.split(","):
        part = part.strip()
        if part == "*" or part.removeprefix("W/") == etag:
            return True
    return False
