"""What a phone draws over a recorded event's clip: boxes, paths and shapes.

`event_playback.detail` leaves the track points out. This route adds them in
the smallest form that still draws smoothly: for each subject of the detail,
the boxes of its tracks on the playback video's clock, thinned to the points a
straight line between neighbours cannot stand in for, and for a still subject
one box. The camera's drawn areas and lines come along only while they are the
ones the event was tagged with.

The same rules as the other paired event routes apply: the `event_cameras`
grant for the event's camera, fixed worker paths (the event report and the
camera's shapes), an allowlisted answer and no writes. Detector scores, track
ids, join evidence, area ids and the shapes' edit times stay behind.
"""
import gzip
import json
from statistics import median

from fastapi import HTTPException, Response

from selene_agent.api import event_playback
from selene_agent.api.event_playback import _camera, _int, _json, _number, _recheck, _text
from selene_agent.api.private_routes import HEADERS
from selene_agent.utils.device_registry import Device

KINDS = ("property", "street", "driveway", "door", "other", "ignore")
# What lies on a line's inside: the property, the house, or this camera's view.
# A line from before there were kinds, or of a kind not known here, is a boundary.
LINE_KINDS = ("boundary", "doorway", "passage")
# The worker samples about five boxes a second. A point is left out while every
# box it stands for lies within this share of the picture of the line drawn
# through the points kept. Each later step is tried only for an event whose
# points pass MAX_POINTS.
TOLERANCES = (0.002, 0.004, 0.008, 0.016)
MAX_POINTS = 2500
# No point is further than this from the one before, so a path grows steadily.
MAX_STEP_MS = 2000
# A track the detector lost for longer starts a new piece. No box is drawn between the two.
LAPSE_MS = 1000
MAX_PIECES = 48
MAX_AREAS = 24
MAX_LINES = 12
_GZIP_FROM = 1024


def _point(found, offset: int) -> tuple | None:
    if not isinstance(found, dict):
        return None
    t, box = _int(found.get("t")), found.get("box")
    if t is None or not isinstance(box, list) or len(box) != 4:
        return None
    sides = [_number(v) for v in box]
    if any(v is None or v != v for v in sides):
        return None
    x0, y0, x1, y1 = (min(max(v, 0.0), 1.0) for v in sides)
    # Times are on the playback video's clock, which can start a little before the report's.
    return max(t - offset, 0), min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)


def _between(a: tuple, b: tuple, t: int) -> list[float]:
    k = (t - a[0]) / (b[0] - a[0]) if b[0] > a[0] else 0.0
    return [a[i] + (b[i] - a[i]) * k for i in range(1, 5)]


def _thin(points: list[tuple], tolerance: float) -> list[tuple]:
    """The points a straight line between neighbours cannot stand in for."""
    if len(points) < 3:
        return points
    kept = [points[0]]
    start = 0
    while start < len(points) - 1:
        end = start + 1
        # Reach as far as every point passed over stays on the line.
        for reach in range(start + 2, len(points)):
            if points[reach][0] - points[start][0] > MAX_STEP_MS:
                break
            if any(abs(u - v) > tolerance
                   for middle in points[start + 1:reach]
                   for u, v in zip(_between(points[start], points[reach], middle[0]), middle[1:])):
                break
            end = reach
        kept.append(points[end])
        start = end
    return kept


def _runs(track: dict, offset: int) -> list[list[tuple]]:
    """One track's boxes in time order, split where the detector lost it."""
    found = sorted({p[0]: p for p in (_point(row, offset) for row in track.get("points") or []) if p}.values())
    runs: list[list[tuple]] = []
    for point in found:
        if runs and point[0] - runs[-1][-1][0] <= LAPSE_MS:
            runs[-1].append(point)
        else:
            runs.append([point])
    return runs


def _rows(data: dict) -> tuple[list[dict], int]:
    """The subjects in the order of the detail with their tracks, and the video's offset."""
    analysis = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
    found = [t for t in analysis.get("tracks") or [] if isinstance(t, dict)]
    tracks = {t["id"]: t for t in found if isinstance(t.get("id"), str)}
    video = data.get("video") if isinstance(data.get("video"), dict) else {}
    offset = _int(video.get("offset_ms")) or 0
    listed = analysis.get("subjects")
    if not isinstance(listed, list):
        listed = found  # One subject per track in older reports.
    rows = []
    for row in listed[:event_playback._MAX_SUBJECTS]:
        shown = event_playback._subject(row, tracks, offset, data["camera"]) if isinstance(row, dict) else None
        if shown:
            ids = row.get("tracks") if isinstance(row.get("tracks"), list) else [shown["id"]]
            rows.append({"shown": shown, "tracks": [tracks[t] for t in ids if isinstance(t, str) and t in tracks]})
    # The detail's order. `order` is a subject's place in it and picks its colour.
    rows.sort(key=lambda r: (r["shown"]["static"], r["shown"]["ignored"], r["shown"]["start_ms"]))
    return rows, offset


def _still(key: str, order: int, runs: list[list[list[tuple]]]) -> dict | None:
    points = [p for track in runs for run in track for p in run]
    if not points:
        return None
    return {
        "id": key, "order": order, "static": True,
        "start_ms": min(p[0] for p in points), "end_ms": max(p[0] for p in points),
        # It never moved, so one box says where it is. The middle one ignores a stray reading.
        "box": [round(median(p[i] for p in points), 4) for i in range(1, 5)],
        "pieces": [],
    }


def _moving(key: str, order: int, runs: list[list[list[tuple]]], tolerance: float) -> dict | None:
    pieces = []
    for index, track in enumerate(sorted((t for t in runs if t), key=lambda t: t[0][0][0])):
        for part, run in enumerate(track):
            pieces.append({
                # What came before this piece: another joined track, or a lapse in the same one.
                "gap": None if not pieces else "lapse" if part else "joined",
                "points": [[p[0], *(round(v, 4) for v in p[1:])] for p in _thin(run, tolerance)],
            })
    if not pieces:
        return None
    pieces = pieces[:MAX_PIECES]
    return {
        "id": key, "order": order, "static": False,
        "start_ms": pieces[0]["points"][0][0], "end_ms": max(p["points"][-1][0] for p in pieces),
        "box": None,
        "pieces": pieces,
    }


def _subjects(data: dict) -> tuple[list[dict], bool]:
    """Every subject that has a box, and whether they fit the limit."""
    rows, offset = _rows(data)
    measured = [(order, row["shown"], [_runs(track, offset) for track in row["tracks"]])
                for order, row in enumerate(rows)]
    stills = [s for s in (_still(shown["id"], order, runs) for order, shown, runs in measured if shown["static"]) if s]
    for tolerance in TOLERANCES:
        moving = [s for s in (_moving(shown["id"], order, runs, tolerance)
                              for order, shown, runs in measured if not shown["static"]) if s]
        if sum(len(piece["points"]) for s in moving for piece in s["pieces"]) <= MAX_POINTS:
            return sorted(stills + moving, key=lambda s: s["order"]), True
    # Too much moved to draw. The still boxes are few bytes and stay.
    return stills, False


def _shape(row, least: int, most: int) -> dict | None:
    if not isinstance(row, dict) or not isinstance(row.get("points"), list):
        return None
    points = []
    for pair in row["points"][:most]:
        if not isinstance(pair, list) or len(pair) != 2:
            return None
        x, y = _number(pair[0]), _number(pair[1])
        if x is None or y is None or x != x or y != y:
            return None
        points.append([round(min(max(x, 0.0), 1.0), 4), round(min(max(y, 0.0), 1.0), 4)])
    return {"name": _text(row.get("name"), 40) or "", "points": points} if len(points) >= least else None


def _zones(tagged, shapes) -> dict:
    """The shapes an event was tagged with. The worker keeps only the current ones."""
    none = {"state": "none", "areas": [], "lines": []}
    if not isinstance(tagged, dict):
        return none
    revision = _int(tagged.get("revision"))
    if not isinstance(shapes, dict):
        return none | {"state": "unavailable"}
    if revision is None or _int(shapes.get("revision")) != revision:
        # Redrawn since. Today's shapes would not match the event's tags.
        return none | {"state": "changed"}
    areas, lines = [], []
    for row in (shapes.get("areas") if isinstance(shapes.get("areas"), list) else [])[:MAX_AREAS]:
        shape = _shape(row, 3, 40)
        if shape:
            areas.append(shape | {"kind": row.get("kind") if row.get("kind") in KINDS else "other"})
    for row in (shapes.get("lines") if isinstance(shapes.get("lines"), list) else [])[:MAX_LINES]:
        shape = _shape(row, 2, 20)
        if shape:
            lines.append(shape | {
                "inside": "left" if row.get("inside") == "left" else "right",
                "kind": row.get("kind") if row.get("kind") in LINE_KINDS else "boundary",
            })
    return {"state": "current", "areas": areas, "lines": lines}


def project(data: dict, shapes) -> dict:
    """The overlay of one worker report. `shapes` is the camera's current zones answer, or None."""
    analysis = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
    playable = data.get("has_video") is True and bool(analysis)
    subjects, fits = _subjects(data) if playable else ([], True)
    return {
        "id": data["id"],
        "camera": data["camera"],
        # "none": nothing was analysed or no clip was kept. "too_large": more moved than a phone should draw.
        "state": "none" if not playable else "ready" if fits else "too_large",
        "subjects": subjects,
        "zones": _zones(analysis.get("zones"), shapes) if playable else {"state": "none", "areas": [], "lines": []},
    }


async def overlay(device: Device, event: str, encodings: str = "") -> Response:
    camera = _camera(device, event)
    data = await _json(f"events/{event}")
    if not isinstance(data, dict) or data.get("id") != event or data.get("camera") != camera:
        event_playback.fail(502, "camera_error")
    analysis = data.get("analysis") if isinstance(data.get("analysis"), dict) else {}
    shapes = None
    if data.get("has_video") is True and isinstance(analysis.get("zones"), dict):
        try:
            shapes = await _json(f"cameras/{camera}/zones")
        except HTTPException:
            shapes = None  # The shapes are a courtesy. The boxes still draw.
    await _recheck(device, [camera])
    body = json.dumps(project(data, shapes), separators=(",", ":")).encode()
    headers = dict(HEADERS) | {"Vary": "Accept-Encoding"}
    accepted = {part.split(";")[0].strip().lower() for part in encodings.split(",")
                if not part.replace(" ", "").lower().endswith(";q=0")}
    if "gzip" in accepted and len(body) >= _GZIP_FROM:
        body = gzip.compress(body, 6)
        headers["Content-Encoding"] = "gzip"
    return Response(body, media_type="application/json", headers=headers)
