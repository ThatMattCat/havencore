"""Property lines and zones: where each subject of an event was.

The owner draws shapes on a camera's picture: areas (polygons with a kind
such as street or door) and lines with a kind and an inside. They are stored
per camera in /media/zones.json, in coordinates relative to the picture
(0..1), so they fit Clear, the playback copy and the live picture alike.

A line's kind says what lies on its inside, and so what crossing it means:

    boundary  an edge of the property        the inside is the property
    doorway   in front of a door of the      the inside is the house
              house
    passage   where a way from another part  the inside is this camera's
              of the property reaches this   view
              camera's view

A line stored without a kind is a boundary, as every line was before there
were kinds. `CROSSED` holds the words and the tag of each kind and direction.

After an event is analysed, every subject and track is tagged from the point
where it touches the ground (the bottom centre of its box): the areas it was
in, in order, each line crossing with its direction, and one line of plain
words. Tagging reads only the stored paths, so `retag` re-applies changed
shapes to an event without decoding any video.

Nothing here hides or removes video. A subject whose whole path lies inside
an "ignore" area is only marked `ignored`.
"""

import json
import math
import re
import threading
import uuid
from datetime import datetime
from pathlib import Path

from . import subjects as grouping

# ---- what may be stored ----------------------------------------------------
KINDS = ("property", "street", "driveway", "door", "other", "ignore")
SIDES = ("left", "right")
LINE_KINDS = ("boundary", "doorway", "passage")
# What crossing a line means, by its kind and the direction. A step that ends
# on the line's inside is "onto", the other way is "off". `tag` marks the
# subject and the event, `told` goes before the line's name wherever a
# crossing is put into words, and `short` stands alone where no line is named.
CROSSED = {
    "boundary": {
        "onto": {"tag": "crossed_onto", "told": "crossed onto the property over", "short": "came onto the property"},
        "off": {"tag": "crossed_off", "told": "left the property over", "short": "left the property"},
    },
    "doorway": {
        "onto": {"tag": "went_in", "told": "went into the house through", "short": "went into the house"},
        "off": {"tag": "came_out", "told": "came out of the house through", "short": "came out of the house"},
    },
    "passage": {
        "onto": {
            "tag": "came_into_view",
            "told": "came into view from",
            "short": "came into view from elsewhere on the property",
        },
        "off": {
            "tag": "went_out_of_view",
            "told": "went out of view towards",
            "short": "went out of view to elsewhere on the property",
        },
    },
}
# Each crossing tag back to its kind and direction.
MOVES = {words["tag"]: (kind, way) for kind, ways in CROSSED.items() for way, words in ways.items()}
MAX_AREAS = 24
MAX_LINES = 12
AREA_POINTS = (3, 40)
LINE_POINTS = (2, 20)
MAX_NAME = 40
# A polygon smaller than this share of the picture is a slip of the hand.
MIN_AREA = 0.00002
# Two neighbouring line points closer than this are the same point.
MIN_STEP = 0.001
CAMERA_ID = re.compile(r"^[a-z0-9_]{1,48}$")
SHAPE_ID = re.compile(r"^[a-z0-9]{1,12}$")

# ---- tagging limits --------------------------------------------------------
# A foot point jitters by a few pixels from sample to sample (5 a second).
# Leaving an area for less than this is not leaving it, and a stay shorter
# than this is not reported, unless the whole path is that short.
MIN_STAY_MS = 600
# A subject standing on a line crosses it back and forth. An onto and an off
# crossing of one line this close together cancel each other.
FLICKER_MS = 1500
# In a summary, leaving an area and returning within this long is one stay.
SAME_STAY_MS = 3000
# Changes listed in a summary before it says "and N more".
MAX_SUMMARY = 8

PHRASES = {
    "property": "on the property",
    "street": "on the street",
    "driveway": "on the driveway",
    "door": "at the door",
}
# Which stay names an event row, most telling first.
TAG_ORDER = ("at_door", "on_property", "on_driveway", "crossed_onto", "crossed_off",
             "went_in", "came_out", "came_into_view", "went_out_of_view",
             "on_street", "in_other", "outside")
_lock = threading.Lock()


# ---- storage ---------------------------------------------------------------
def empty(camera: str) -> dict:
    return {"camera": camera, "revision": 0, "updated_at": None, "areas": [], "lines": []}


def read_all(media: Path) -> dict:
    try:
        return json.loads((Path(media) / "zones.json").read_text())["cameras"]
    except (OSError, ValueError, KeyError):
        return {}


def kind_of(row) -> str:
    """The kind of a line, or of a crossing of one. A line drawn before there
    were kinds has none and is a boundary, and so is a kind this code does
    not know."""
    kind = row.get("kind")
    return kind if kind in LINE_KINDS else "boundary"


def words_of(crossing) -> dict:
    """The tag and the words of one crossing (see ``CROSSED``)."""
    return CROSSED[kind_of(crossing)]["onto" if crossing["direction"] == "onto" else "off"]


def load(media: Path, camera: str) -> dict:
    """One camera's shapes, every line with its kind. A camera with none has
    revision 0. Nothing is written: a line stored without a kind stays so."""
    found = read_all(media).get(camera)
    if not found:
        return empty(camera)
    return {**found, "lines": [{**line, "kind": kind_of(line)} for line in found.get("lines", ())]}


def save(media: Path, camera: str, body, expected=None) -> dict:
    """Replace one camera's shapes. Raises ValueError on bad shapes and
    LookupError when `expected` is not the stored revision."""
    areas, lines = validate(body)
    with _lock:
        cameras = read_all(media)
        old = cameras.get(camera) or empty(camera)
        if expected is not None and expected != old["revision"]:
            raise LookupError(old["revision"])
        cameras[camera] = {
            "camera": camera,
            "revision": old["revision"] + 1,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            "areas": areas,
            "lines": lines,
        }
        path = Path(media) / "zones.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"version": 1, "cameras": cameras}, separators=(",", ":")))
        tmp.replace(path)
        return cameras[camera]


def _name(row) -> str:
    name = row.get("name")
    if not isinstance(name, str):
        raise ValueError("Every shape needs a name")
    name = " ".join("".join(c for c in name if c.isprintable()).split())
    if not 1 <= len(name) <= MAX_NAME:
        raise ValueError(f"A name must have 1 to {MAX_NAME} characters")
    return name


def _points(row, least, most, what) -> list:
    points = row.get("points")
    if not isinstance(points, list) or not least <= len(points) <= most:
        raise ValueError(f"{what} needs {least} to {most} points")
    out = []
    for point in points:
        if (
            not isinstance(point, (list, tuple))
            or len(point) != 2
            or any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in point)
            or not all(math.isfinite(v) and 0 <= v <= 1 for v in point)
        ):
            raise ValueError("Every point must be two numbers from 0 to 1")
        out.append([round(float(point[0]), 4), round(float(point[1]), 4)])
    return out


def _id(row, used) -> str:
    found = row.get("id")
    if not isinstance(found, str) or not SHAPE_ID.match(found) or found in used:
        found = uuid.uuid4().hex[:8]
    used.add(found)
    return found


def validate(body) -> tuple[list, list]:
    """Checked and rounded (areas, lines) from a request body."""
    if not isinstance(body, dict):
        raise ValueError("Expected an object with areas and lines")
    areas, lines = body.get("areas", []), body.get("lines", [])
    if not isinstance(areas, list) or not isinstance(lines, list):
        raise ValueError("areas and lines must be lists")
    if len(areas) > MAX_AREAS or len(lines) > MAX_LINES:
        raise ValueError(f"At most {MAX_AREAS} areas and {MAX_LINES} lines a camera")
    if not all(isinstance(row, dict) for row in [*areas, *lines]):
        raise ValueError("Every shape must be an object")
    used = set()
    out_areas, out_lines = [], []
    for row in areas:
        name = _name(row)
        if row.get("kind") not in KINDS:
            raise ValueError(f"An area's kind must be one of: {', '.join(KINDS)}")
        points = _points(row, *AREA_POINTS, "An area")
        if size(points) < MIN_AREA:
            raise ValueError(f"The area “{name}” is too small or has no inside")
        out_areas.append({"id": _id(row, used), "name": name, "kind": row["kind"], "points": points})
    for row in lines:
        name = _name(row)
        points = _points(row, *LINE_POINTS, "A line")
        if any(math.dist(a, b) < MIN_STEP for a, b in zip(points, points[1:])):
            raise ValueError(f"The line “{name}” has two points in the same place")
        inside = row.get("inside", "left")
        if inside not in SIDES:
            raise ValueError("A line's inside must be left or right")
        kind = row.get("kind", "boundary")
        if kind not in LINE_KINDS:
            raise ValueError(f"A line's kind must be one of: {', '.join(LINE_KINDS)}")
        out_lines.append({"id": _id(row, used), "name": name, "kind": kind, "inside": inside, "points": points})
    return out_areas, out_lines


# ---- geometry --------------------------------------------------------------
def size(polygon) -> float:
    """Area of a polygon, as a share of the picture."""
    total = 0.0
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        total += x0 * y1 - x1 * y0
    return abs(total) / 2


def within(point, polygon) -> bool:
    """Is the point inside the polygon? (Even-odd rule.)"""
    x, y = point
    found = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y0 > y) != (y1 > y) and x < x0 + (y - y0) * (x1 - x0) / (y1 - y0):
            found = not found
    return found


def side(a, b, p) -> float:
    """Positive when p is on the right of the walk from a to b, as seen in the
    picture (y grows downwards), negative on the left."""
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def crossings(p, q, line) -> list:
    """Where a step from p to q crosses a line: (fraction of the step, onto).

    `onto` is True when the step ends on the line's inside. A point exactly
    on the line counts as on its left.
    """
    found = []
    points = line["points"]
    for index, (a, b) in enumerate(zip(points, points[1:])):
        before, after = side(a, b, p), side(a, b, q)
        if (before > 0) == (after > 0):
            continue
        k = before / (before - after)
        x, y = p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k
        length = (b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2
        along = ((x - a[0]) * (b[0] - a[0]) + (y - a[1]) * (b[1] - a[1])) / length
        # A corner belongs to the segment that starts there, so a step
        # through a corner is one crossing.
        last = index == len(points) - 2
        if 0 <= along < 1 or (last and along == 1):
            found.append((k, (after > 0) == (line["inside"] == "right")))
    return sorted(found)


def behind(point, line) -> bool:
    """Is the point just behind the line: on its inside, beside one of its
    segments and no further from it than the line is long?

    A line has two sides only where it runs. This is how a path that begins
    at a door is told from one that walks round the end of the door's line.
    """
    points = line["points"]
    reach = sum(math.dist(a, b) for a, b in zip(points, points[1:]))
    for a, b in zip(points, points[1:]):
        length = math.dist(a, b)
        along = ((point[0] - a[0]) * (b[0] - a[0]) + (point[1] - a[1]) * (b[1] - a[1])) / length**2
        across = side(a, b, point)
        if 0 <= along <= 1 and (across > 0) == (line["inside"] == "right") and abs(across) / length <= reach:
            return True
    return False


def foot(point) -> tuple:
    """Where a box touches the ground: its bottom centre."""
    box = point["box"]
    return ((box[0] + box[2]) / 2, box[3])


# ---- tagging ---------------------------------------------------------------
def clock(ms) -> str:
    seconds = (max(0, int(ms)) + 500) // 1000
    return f"{seconds // 60}:{seconds % 60:02d}"


def _runs(samples, flags):
    """Stays in one area: runs of samples inside it, as [first, last] indexes."""
    runs = []
    for index, flag in enumerate(flags):
        if not flag:
            continue
        if runs and (
            runs[-1][1] == index - 1
            # Out for a moment and back in is one stay.
            or samples[index][0] - samples[runs[-1][1]][0] < MIN_STAY_MS
        ):
            runs[-1][1] = index
        else:
            runs.append([index, index])
    whole = samples[-1][0] - samples[0][0]
    return [
        run for run in runs
        if samples[run[1]][0] - samples[run[0]][0] >= min(MIN_STAY_MS, whole)
    ]


def tag(pieces, shapes, offset=0) -> dict:
    """Tag one path. `pieces` are the point lists of its tracks in time order.

    Times are in ms on the clip's clock, like the points. `offset` is where
    the playback copy starts, so the summary's times match the player.
    """
    samples = [(p["t"], foot(p), n) for n, piece in enumerate(pieces) for p in piece]
    areas = sorted(shapes["areas"], key=lambda a: size(a["points"]))
    inside = {a["id"]: [within(s[1], a["points"]) for s in samples] for a in areas}
    ignore = [a for a in areas if a["kind"] == "ignore"]
    ignored = bool(ignore and samples) and all(
        any(inside[a["id"]][i] for a in ignore) for i in range(len(samples))
    )
    # Every stay in every area, with the time not seen between joined pieces.
    stays = []
    covered = {}
    for area in areas:
        for first, last in _runs(samples, inside[area["id"]]) if samples else ():
            stay = {
                "area": area["id"],
                "name": area["name"],
                "kind": area["kind"],
                "from": samples[first][0],
                "to": samples[last][0],
                "ms": samples[last][0] - samples[first][0],
            }
            unseen = sum(
                samples[i + 1][0] - samples[i][0]
                for i in range(first, last)
                if samples[i][2] != samples[i + 1][2]
            )
            if unseen:
                stay["unseen_ms"] = unseen
            stays.append(stay)
            for i in range(first, last + 1):
                # Areas are sorted smallest first: the door wins over the property.
                if area["kind"] != "ignore":
                    covered.setdefault(i, stay)
    stays.sort(key=lambda s: (s["from"], s["to"]))
    # Line crossings, step by step. A step between two joined pieces was not
    # seen, so a crossing there is inferred.
    crossed = []
    for line in shapes["lines"]:
        rows = []
        for (t0, p0, n0), (t1, p1, n1) in zip(samples, samples[1:]):
            for k, onto in crossings(p0, p1, line):
                row = {
                    "line": line["id"],
                    "name": line["name"],
                    "t": int(t0 + (t1 - t0) * k),
                    "direction": "onto" if onto else "off",
                }
                if kind_of(line) != "boundary":
                    # A boundary's crossing is stored as it always was.
                    row["kind"] = kind_of(line)
                if n0 != n1:
                    row["inferred"] = True
                    row["unseen"] = [t0, t1]
                rows.append(row)
        kept = []
        for row in rows:
            if kept and kept[-1]["direction"] != row["direction"] and row["t"] - kept[-1]["t"] < FLICKER_MS:
                kept.pop()
            else:
                kept.append(row)
        if kept and kind_of(line) == "doorway" and kept[0]["direction"] == "off" and behind(samples[0][1], line):
            # The path begins right behind the door's line and first crosses
            # it outwards: this subject came from inside the house.
            kept[0]["began_inside"] = True
        crossed += kept
    crossed.sort(key=lambda c: c["t"])
    moved = {words_of(c)["tag"] for c in crossed}
    kinds = {s["kind"] for s in stays if s["kind"] != "ignore"}
    tags = [
        name for name, wanted in (
            ("ignored", ignored),
            ("at_door", "door" in kinds),
            ("on_property", "property" in kinds),
            ("on_driveway", "driveway" in kinds),
            ("on_street", "street" in kinds),
            ("in_other", "other" in kinds),
            *((name, name in moved) for name in MOVES),
            ("outside", not kinds and not ignored),
        ) if wanted
    ]
    result = {"stays": stays, "crossings": crossed, "tags": tags, "ignored": ignored}
    result["summary"] = _summary(samples, covered, result, shapes, offset, ignore, inside)
    return result


def _summary(samples, covered, result, shapes, offset, ignore, inside) -> str:
    if not samples:
        return ""
    if result["ignored"]:
        names = [a["name"] for a in ignore if any(inside[a["id"]])]
        return f"inside the ignore area “{names[0]}” the whole time (ignored)"
    several = {k for k in PHRASES if sum(a["kind"] == k for a in shapes["areas"]) > 1}

    def phrase(stay):
        if stay["kind"] not in PHRASES:
            return f"in “{stay['name']}”"
        extra = f" (“{stay['name']}”)" if stay["kind"] in several else ""
        return PHRASES[stay["kind"]] + extra

    # The path as a row of stays in the most specific area at each moment.
    runs = []
    for index in range(len(samples)):
        stay = covered.get(index)
        if runs and runs[-1][0] is stay:
            runs[-1][2] = index
        else:
            runs.append([stay, index, index])
    # Out of an area and back in it within a few seconds reads as one stay.
    joined = []
    for run in runs:
        if (
            len(joined) > 1
            and joined[-1][0] is None
            and run[0] is not None
            and joined[-2][0] is not None
            and joined[-2][0]["area"] == run[0]["area"]
            and samples[run[1]][0] - samples[joined[-2][2]][0] < SAME_STAY_MS
        ):
            joined.pop()
            joined[-1][2] = run[2]
        else:
            joined.append(run)
    runs = joined
    crossed = result["crossings"]
    start, end = samples[0][0], samples[-1][0]
    if len(runs) == 1 and not crossed:
        return f"{phrase(runs[0][0])} the whole time" if runs[0][0] else "outside every drawn area"
    at = lambda t: clock(t - offset)  # noqa: E731
    items = [(c["t"], 0, c) for c in crossed]
    items += [(samples[first][0], 1, (stay, first, last)) for stay, first, last in runs if stay]
    parts = []
    # Once the summary has said the subject is on the property, later stays
    # on it between the door and the line need no words of their own.
    on_property = False
    named_lines = len(shapes["lines"]) > 1
    for _, order, item in sorted(items, key=lambda i: i[:2]):
        if order == 0:
            if kind_of(item) == "boundary":
                which = f" over “{item['name']}”" if named_lines else ""
                text = (
                    f"crossed onto the property{which} at {at(item['t'])}"
                    if item["direction"] == "onto"
                    else f"left the property{which} at {at(item['t'])}"
                )
                on_property = item["direction"] == "onto"
            else:
                # A doorway or a passage is always named: its name says which
                # door, or where the subject came from.
                text = f"{words_of(item)['told']} “{item['name']}” at {at(item['t'])}"
            if item.get("inferred"):
                text += " (inferred, not seen then)"
            parts.append(text)
            continue
        stay, first, last = item
        if stay["kind"] == "property":
            if on_property:
                continue
            on_property = True
        elif stay["kind"] == "street":
            on_property = False
        began, ended = samples[first][0], samples[last][0]
        # A stay ends when the next one begins, not at its own last sample,
        # unless the subject was not seen in between.
        seen = last + 1 < len(samples) and samples[last + 1][2] == samples[last][2]
        until = samples[last + 1][0] if seen else ended
        if began == start and ended == end:
            parts.append(f"{phrase(stay)} the whole time")
        elif began == start:
            parts.append(f"{phrase(stay)} until {at(until)}")
        elif ended == end:
            parts.append(f"{phrase(stay)} from {at(began)}")
        else:
            parts.append(f"{phrase(stay)} {at(began)} to {at(until)}")
    if len(parts) > MAX_SUMMARY:
        parts = parts[:MAX_SUMMARY] + [f"and {len(parts) - MAX_SUMMARY} more changes"]
    return ", ".join(parts) if parts else "outside every drawn area"


def apply(analysis: dict, shapes: dict, offset=0):
    """Write the tags of one event's analysis in place, or remove them when
    the camera has no shapes."""
    tracks = analysis.get("tracks") or []
    found = analysis.get("subjects") or []
    for row in [*tracks, *found]:
        row.pop("zones", None)
        row.pop("ignored", None)
    analysis.pop("zones", None)
    if not shapes["areas"] and not shapes["lines"]:
        return
    by_id = {t["id"]: t for t in tracks}
    for track in tracks:
        track["zones"] = tag([track["points"]], shapes, offset)
    for subject in found:
        subject["zones"] = tag(
            [by_id[i]["points"] for i in subject["tracks"] if i in by_id], shapes, offset
        )
    for row in [*tracks, *found]:
        if row["zones"].pop("ignored"):
            row["ignored"] = True
    analysis["zones"] = {
        "revision": shapes["revision"],
        "updated_at": shapes["updated_at"],
        "areas": [{k: a[k] for k in ("id", "name", "kind")} for a in shapes["areas"]],
        # A boundary is listed as every line was before there were kinds.
        "lines": [
            {**{k: line[k] for k in ("id", "name", "inside")},
             **({} if kind_of(line) == "boundary" else {"kind": kind_of(line)})}
            for line in shapes["lines"]
        ],
    }


def row(analysis: dict):
    """The tags of an event for its /events row: the shapes' revision, what
    its moving subjects did and how many were ignored."""
    info = analysis.get("zones")
    if not info:
        return None
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks", [])
    seen = {
        t for r in rows if not r.get("static") and not r.get("ignored")
        for t in (r.get("zones") or {}).get("tags", ())
    }
    return {
        "revision": info["revision"],
        "tags": [t for t in TAG_ORDER if t in seen],
        "ignored": sum(1 for r in rows if r.get("ignored")),
    }


def retag(directory: Path, media: Path) -> str:
    """Re-apply the camera's current shapes to one stored event.

    Only event.json is read and written. Returns "tagged", "unchanged" or
    "skipped" (an event with no analysis).
    """
    path = Path(directory) / "event.json"
    data = json.loads(path.read_text())
    analysis = data.get("analysis")
    if not isinstance(analysis, dict) or "tracks" not in analysis:
        return "skipped"
    before = json.dumps([analysis, data.get("clear_labels")], sort_keys=True)
    apply(analysis, load(media, data["camera"]), (data.get("video") or {}).get("offset_ms", 0))
    data["clear_labels"] = grouping.counts(analysis)
    if json.dumps([analysis, data["clear_labels"]], sort_keys=True) == before:
        return "unchanged"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)
    return "tagged"
