"""One person stays one person: group the tracks of one event into subjects.

The tracker ends a track when a person is hidden, leaves the picture or the
camera stream has a hole. This module joins tracks that are the same subject
and leaves the tracks themselves untouched. A subject lists its member
tracks in time order and one join per pair of neighbours: the gap, the kind,
the evidence and its strength.

The evidence is time, position, clothing colour and the face vote. A wrong
join can put a name on a stranger, so every doubt leaves the tracks apart.
Vehicles are never joined. Nothing here joins across events or cameras.
"""

import numpy as np

# ---- limits, chosen from the real events of 2026-12-24 -------------------
# Only these labels are joined. Cars passing one after another on the street
# look alike and follow the same path, so vehicles stay one track each.
JOIN_LABELS = ("person", "animal")
# Hidden behind something or missed by the detector: the longest wait. The
# real breaks away from the picture border were 0.2 to 2.3 s. A pillar or parked car hides a walking
# person for a few seconds at most.
HIDDEN_GAP_MS = 8000
# Left the picture and came back on the same side: a longer wait is allowed
# because the colours and the side must then agree as well.
RETURN_GAP_MS = 20000
# A break shorter than this is a miss, not a leave-and-return, even at the
# edge: nobody walks out of the picture and back in that fast, and a person
# close to the camera always touches the bottom border.
QUICK_GAP_MS = 2000
# A stream hole counts when the earlier track was still seen this close to
# the end of its part and the later one this soon after the next part began.
# The tracker itself gives up after 1.5 s; a still person is found again
# within about 1.3 s of a part starting.
HOLE_EDGE_MS = 1500
# How far the later track may begin from where the earlier one ended: the
# empty space between the two boxes in body lengths (the longer side of the
# larger box). A fixed part for box jitter and a part that grows with the
# wait. A brisk walk is roughly one body length a second.
REACH_BASE = 0.5
REACH_PER_S = 1.5
# A box within this fraction of the picture's left, right or bottom border
# is "at the edge".
EDGE = 0.02
# A track that never moved joins only a track that ended or began in the
# same spot (box overlap), so a porch light read as a person cannot
# swallow somebody who walked past it.
STILL_IOU = 0.5
# Clothing colour, compared as histograms (0 = nothing shared, 1 = equal)
# between where one track ends and the next begins. Across the 17 real
# joins of one person in daylight it measured 0.49 to 0.98. Below
# LOOK_APART the colours are taken as different clothes and refuse the
# join. A leave-and-return join needs at least LOOK_AGREE (the two real
# ones measured 0.71 and 0.90). Colour is only good between neighbouring
# pieces: unrelated tracks of the same person in the same clothes scored
# 0.11 to 0.95, and a person against a cat or dog 0.04 to 0.86.
LOOK_APART = 0.45
LOOK_AGREE = 0.65
# Infrared night video is grey, so clothing only differs in brightness.
# There it never confirms a join (weight below) and only vetoes when very
# different, and a leave-and-return join is not made on it at all.
LOOK_APART_GREY = 0.30
# Weights of the evidence in a join's strength (renormalised over what is
# available). Grey video halves the weight of appearance.
W_POSITION, W_TIME, W_LOOK = 0.4, 0.2, 0.4
GREY_LOOK_WEIGHT = 0.5
# Both tracks recognised as the same enrolled person lifts a join to this.
FACE_STRENGTH = 0.9
# Joins weaker than this are not made.
MIN_STRENGTH = 0.45
# When two tracks that cannot be one subject could both continue (or both
# precede) a third and score within this of each other, neither joins.
AMBIGUOUS_MARGIN = 0.15
# Refused joins kept in the report for review.
MAX_APART = 20
# A person track that never moved is scenery unless faces show a person
# standing still. One stray detection does not: a still object at the
# picture's edge got one weak face in 226 frames (20261224-191621-front).
# The real people who stood still had 20 faces in 193 frames over 15.6 s and
# 51 in 69 over 5.1 s. So: at least this many detections the face service
# was sure of (not "low_detector_confidence"), first to last at least this
# far apart.
FACE_PROOF_MIN = 3
FACE_PROOF_SPAN_MS = 1000

# ---- appearance ----------------------------------------------------------
HUES, GREYS = 8, 6
BINS = HUES + GREYS
LOOK_EDGE_SAMPLES = 5  # samples in a track's first and last look (about 1 s)


def describe(rgb):
    """Colour histogram of one body crop: torso then legs, or None if tiny.

    Coloured pixels are counted by hue, the rest (black, grey, white) by
    brightness. Each half sums to one.
    """
    height, width = rgb.shape[:2]
    if height < 16 or width < 6:
        return None
    step = max(1, width // 32)
    pixels = rgb[::step, ::step].astype(np.float32) / 255.0
    rows = pixels.shape[0]
    parts = []
    for part in (pixels[: rows * 45 // 100], pixels[rows * 45 // 100 :]):
        flat = part.reshape(-1, 3)
        high, low = flat.max(1), flat.min(1)
        spread = high - low
        coloured = (spread > 0.25 * np.maximum(high, 1e-6)) & (high > 0.2)
        r, g, b = flat[:, 0], flat[:, 1], flat[:, 2]
        safe = np.where(spread > 0, spread, 1.0)
        hue = np.where(
            high == r, ((g - b) / safe) % 6, np.where(high == g, (b - r) / safe + 2, (r - g) / safe + 4)
        ) / 6.0
        hist = np.zeros(BINS, np.float32)
        hist[:HUES] = np.bincount(
            np.minimum((hue[coloured] * HUES).astype(int), HUES - 1), minlength=HUES
        )
        hist[HUES:] = np.bincount(
            np.minimum((high[~coloured] * GREYS).astype(int), GREYS - 1), minlength=GREYS
        )
        parts.append(hist / max(1.0, float(hist.sum())))
    return np.concatenate(parts)


def body_region(box, width, height):
    """Clear-pixel bounds of the middle of a box, clear of most background."""
    left, top, right, bottom = box
    w, h = (right - left) * width, (bottom - top) * height
    x0 = int(left * width + 0.25 * w) // 2 * 2
    x1 = int(right * width - 0.25 * w) // 2 * 2
    y0 = int(top * height + 0.15 * h) // 2 * 2
    y1 = int(top * height + 0.90 * h)
    y1 = y0 + (y1 - y0) // 4 * 4  # whole chroma rows for crop_rgb
    if x1 - x0 < 6 or y1 - y0 < 16:
        return None
    return x0, y0, x1, y1


class Looks:
    """Each track's clothing colours at its start, at its end and overall."""

    def __init__(self):
        self.tracks = {}

    def add(self, track, rgb, grey):
        row = describe(rgb)
        if row is None:
            return
        state = self.tracks.setdefault(
            track, {"first": [], "last": [], "sum": np.zeros(2 * BINS), "n": 0, "grey": 0}
        )
        if len(state["first"]) < LOOK_EDGE_SAMPLES:
            state["first"].append(row)
        state["last"] = (state["last"] + [row])[-LOOK_EDGE_SAMPLES:]
        state["sum"] += row
        state["n"] += 1
        state["grey"] += bool(grey)

    def finish(self, tracks):
        for track in tracks:
            state = self.tracks.get(track["id"])
            if not state:
                continue
            track["look"] = {
                "samples": state["n"],
                "grey": state["grey"] * 2 > state["n"],
                "start": [round(float(v), 3) for v in np.mean(state["first"], 0)],
                "end": [round(float(v), 3) for v in np.mean(state["last"], 0)],
                "all": [round(float(v), 3) for v in state["sum"] / state["n"]],
            }


def alike(a, b):
    """Shared share of two looks, 0 to 1: the mean over torso and legs."""
    a, b = np.asarray(a, np.float32), np.asarray(b, np.float32)
    return float(np.minimum(a, b).sum()) / 2.0


def look_score(earlier, later):
    """(similarity or None, grey) for an earlier and a later track."""
    one, two = earlier.get("look"), later.get("look")
    if not one or not two:
        return None, False
    # Where one ends against where the next begins has the most similar light
    # and pose. The whole-track average steadies a short or half-hidden end.
    score = max(alike(one["end"], two["start"]), alike(one["all"], two["all"]))
    return round(score, 3), bool(one.get("grey") or two.get("grey"))


# ---- a person standing still ---------------------------------------------
def face_proof(track) -> bool:
    """Do this track's faces show a person, not a still object?

    Several sure face detections spread in time. A single detection, a
    burst within a second or only weak ones prove nothing.
    """
    return (
        track.get("face_sure", 0) >= FACE_PROOF_MIN
        and track.get("face_span_ms", 0) >= FACE_PROOF_SPAN_MS
    )


def keep_standing(tracks):
    """A person who stood still is not scenery: unmark the still person
    tracks whose faces prove a person, and say so on the track."""
    for track in tracks:
        if track.get("static") and track.get("label") == "person" and face_proof(track):
            track["static"] = False
            track["standing"] = True


# ---- geometry ------------------------------------------------------------
def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def edges(box):
    """The picture borders a box touches. The top is not a way out."""
    found = set()
    if box[0] <= EDGE:
        found.add("left")
    if box[2] >= 1 - EDGE:
        found.add("right")
    if box[3] >= 1 - EDGE:
        found.add("bottom")
    return found


def body_lengths(a, b, size):
    """Empty space between two boxes in units of the larger box's longer side.

    Boxes that touch or overlap are 0 apart. A box changes shape from one
    moment to the next (a turn, a crouch, a cut at the picture border), so
    its centre jumps while its nearest side does not.
    """
    width, height = size
    dx = max(0.0, max(a[0], b[0]) - min(a[2], b[2])) * width
    dy = max(0.0, max(a[1], b[1]) - min(a[3], b[3])) * height
    body = max(
        (a[2] - a[0]) * width, (a[3] - a[1]) * height, (b[2] - b[0]) * width, (b[3] - b[1]) * height
    )
    return (dx * dx + dy * dy) ** 0.5 / max(1.0, body)


def hole_between(earlier, later, parts):
    """The stream hole (ms) that ended one track and began the next, or None.

    `parts` are the recorded parts as (start, end) in clip time.
    """
    end, start = earlier["points"][-1]["t"], later["points"][0]["t"]
    for (_, first_end), (second_start, _) in zip(parts, parts[1:]):
        if (
            end <= first_end + 1
            and start >= second_start - 1
            and first_end - end <= HOLE_EDGE_MS
            and start - second_start <= HOLE_EDGE_MS
        ):
            return int(second_start - first_end)
    return None


# ---- the join rule -------------------------------------------------------
# Marks a refusal that also keeps the two tracks out of one subject joined
# through other pieces. The softer refusals (too long a wait, weak evidence,
# no colour to confirm a return) only mean this pair is not joined directly.
IMPOSSIBLE = "!"


def consider(earlier, later, size, parts, people):
    """Weigh joining two tracks. Returns (join or None, reason it was refused).

    `people` maps a track id to the enrolled person its own faces matched.
    """
    end, start = earlier["points"][-1], later["points"][0]
    gap = start["t"] - end["t"]
    if gap <= 0:
        return None, IMPOSSIBLE + "in view at the same moment"
    one, two = people.get(earlier["id"]), people.get(later["id"])
    if one and two and one != two:
        return None, IMPOSSIBLE + "faces recognised as different people"
    hole = hole_between(earlier, later, parts)
    left, came = edges(end["box"]), edges(start["box"])
    overlap = iou(end["box"], start["box"])
    still = earlier.get("static") or later.get("static")
    if hole is not None:
        kind, limit = "hole", HIDDEN_GAP_MS
    elif still:
        kind, limit = "still", HIDDEN_GAP_MS
    elif left & came and gap > QUICK_GAP_MS:
        kind, limit = "returned", RETURN_GAP_MS
    else:
        kind, limit = "hidden", HIDDEN_GAP_MS
    if gap > limit:
        return None, f"{gap / 1000:.1f} s apart, over the {limit / 1000:.0f} s limit"
    distance = body_lengths(end["box"], start["box"], size)
    reach = REACH_BASE + REACH_PER_S * gap / 1000
    if still and overlap < STILL_IOU:
        return None, "one of them never moved and they are not in the same spot"
    if distance > reach:
        return None, IMPOSSIBLE + f"{distance:.1f} body lengths apart after {gap / 1000:.1f} s, too far to walk"
    look, grey = look_score(earlier, later)
    same_face = bool(one and one == two)
    if look is not None and look < (LOOK_APART_GREY if grey else LOOK_APART) and not same_face:
        return None, IMPOSSIBLE + f"clothing colours differ ({look:.2f})"
    if kind == "returned" and not same_face:
        if look is None or grey:
            return None, "left and came back, with no colour to compare"
        if look < LOOK_AGREE:
            return None, f"left and came back, clothing colours not alike enough ({look:.2f})"
    evidence = {"position": round(1 - distance / reach, 3), "time": round(1 - gap / limit, 3)}
    total = W_POSITION * evidence["position"] + W_TIME * evidence["time"]
    weight = W_POSITION + W_TIME
    if look is not None:
        share = W_LOOK * (GREY_LOOK_WEIGHT if grey else 1.0)
        evidence["appearance"] = look
        total += share * look
        weight += share
    strength = total / weight
    if same_face:
        evidence["face"] = "same"
        strength = max(strength, FACE_STRENGTH)
    if grey:
        evidence["grey"] = True
    if strength < MIN_STRENGTH:
        return None, f"evidence too weak ({strength:.2f})"
    join = {
        "from": earlier["id"],
        "to": later["id"],
        "kind": kind,
        "gap_ms": int(gap),
        "strength": round(strength, 2),
        "evidence": evidence,
        "distance": round(distance, 2),
    }
    if hole is not None:
        join["hole_ms"] = hole
    join["why"] = explain(join, earlier["label"])
    return join, None


def explain(join, label):
    """Why two tracks were joined, in plain words for the dashboard."""
    gap = f"{join['gap_ms'] / 1000:.1f} s"
    if join["kind"] == "hole":
        text = f"The camera sent nothing for {join['hole_ms'] / 1000:.1f} s"
    elif join["kind"] == "still":
        text = f"Not seen for {gap} while standing still in the same spot"
    elif join["kind"] == "returned":
        text = f"Left the picture and came back on the same side {gap} later"
    else:
        text = f"Hidden or missed for {gap}"
    text += f"; the {label} reappears {join['distance']:.1f} body lengths away"
    evidence = join["evidence"]
    if evidence.get("face") == "same":
        text += ", both faces match the same person"
    if "appearance" in evidence:
        what = "clothing colours" if label == "person" else "colours"
        text += (
            f", brightness alike {evidence['appearance']:.2f} (infrared, no colour)"
            if evidence.get("grey")
            else f", {what} alike {evidence['appearance']:.2f}"
        )
    return text + "."


def overlaps(a, b):
    return a["points"][0]["t"] <= b["points"][-1]["t"] and b["points"][0]["t"] <= a["points"][-1]["t"]


def group(tracks, size, parts=(), people=None, forbid=()):
    """Group tracks into subjects. Returns (subjects, refused joins).

    `forbid` holds frozensets of track ids that must stay in different
    subjects, for a pooled face vote that came back with two names.
    """
    people = people or {}
    parts = [tuple(p) for p in parts]
    by_id = {t["id"]: t for t in tracks}
    first = lambda i: by_id[i]["points"][0]["t"]  # noqa: E731
    candidates, apart, never = [], [], set(forbid)
    for earlier in tracks:
        for later in tracks:
            if (
                earlier is later
                or earlier["label"] != later["label"]
                or earlier["label"] not in JOIN_LABELS
                or (first(later["id"]), later["id"]) < (first(earlier["id"]), earlier["id"])
                or later["points"][0]["t"] - earlier["points"][-1]["t"] > RETURN_GAP_MS
            ):
                continue
            join, reason = consider(earlier, later, size, parts, people)
            if join:
                candidates.append(join)
                continue
            if reason.startswith(IMPOSSIBLE):
                reason = reason[len(IMPOSSIBLE) :]
                never.add(frozenset((earlier["id"], later["id"])))
            if not overlaps(earlier, later) and not (earlier.get("static") and later.get("static")):
                # Worth a note for review. Two still objects are scenery.
                apart.append({"from": earlier["id"], "to": later["id"], "reason": reason})
    candidates.sort(key=lambda j: (-j["strength"], j["gap_ms"]))
    passed = {(j["from"], j["to"]): j for j in candidates}
    # Two tracks that cannot be one subject must not both join a third. When
    # they fit it about equally well, neither joins.
    refused = set()
    for join in candidates:
        for other in candidates:
            if other is join or abs(other["strength"] - join["strength"]) > AMBIGUOUS_MARGIN:
                continue
            if (other["from"] == join["from"] and frozenset((other["to"], join["to"])) in never) or (
                other["to"] == join["to"] and frozenset((other["from"], join["from"])) in never
            ):
                refused.add((join["from"], join["to"]))
    member = {t["id"]: [t["id"]] for t in tracks}
    made = []
    for join in candidates:
        one, two = member[join["from"]], member[join["to"]]
        if one is two:
            continue
        reason = None
        if (join["from"], join["to"]) in refused:
            reason = "two tracks that cannot be the same fit equally well"
        elif any(frozenset((a, b)) in forbid for a in one for b in two):
            reason = "their pooled faces matched different people"
        elif any(frozenset((a, b)) in never for a in one for b in two):
            reason = "it would put two tracks together that cannot be the same"
        if reason:
            apart.append({"from": join["from"], "to": join["to"], "reason": reason})
            continue
        made.append(join)
        merged = sorted(one + two, key=lambda i: (first(i), i))
        for track in merged:
            member[track] = merged
    subjects, seen = [], set()
    for track in tracks:
        ids = member[track["id"]]
        if id(ids) in seen:
            continue
        seen.add(id(ids))
        rows = [by_id[i] for i in ids]
        longest = max(rows, key=lambda t: len(t["points"]))
        subject = {
            "id": "s" + rows[0]["id"],
            "label": track["label"],
            "type": longest.get("type"),
            "tracks": ids,
            # Standing still after walking in is not scenery.
            "static": all(t.get("static") for t in rows),
            "start": rows[0]["points"][0]["t"],
            "end": max(t["points"][-1]["t"] for t in rows),
        }
        if len(rows) > 1:
            # Explain each gap by the join of its two neighbours where that
            # pair passed on its own. A join across other pieces is listed
            # only when a gap between its ends has no such explanation.
            pairs = list(zip(ids, ids[1:]))
            shown = [passed[pair] for pair in pairs if pair in passed]
            for join in made:
                if join["from"] not in ids or (join["from"], join["to"]) in pairs:
                    continue
                span = pairs[ids.index(join["from"]) : ids.index(join["to"])]
                if not all(pair in passed for pair in span):
                    shown.append(join)
            subject["joins"] = sorted(shown, key=lambda j: (first(j["to"]), first(j["from"])))
        subjects.append(subject)
    subjects.sort(key=lambda s: s["start"])
    # A pair that ended up together through other pieces needs no note.
    apart = [row for row in apart if member[row["from"]] is not member[row["to"]]]
    return subjects, apart[:MAX_APART]


def counts(analysis):
    """Moving things by label: subjects when grouped, tracks for older events.

    A subject that stayed inside an ignore area (see ``zones``) is left out.
    """
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks", [])
    found = {}
    for row in rows:
        if not row.get("static") and not row.get("ignored"):
            label = row.get("label", "object")
            found[label] = found.get(label, 0) + 1
    return found


def names(analysis):
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks", [])
    return sorted({row["name"] for row in rows if row.get("name")})
