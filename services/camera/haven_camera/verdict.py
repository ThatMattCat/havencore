"""Is this a concern: one verdict per finished event.

After an event is analysed and tagged, it gets a level from a short fixed
scale, one plain sentence of reason and the facts the sentence rests on:

    none      ordinary and expected
    notable   worth a look later
    concern   the owner would want to know soon

Rules decide the clear cases without any model call: nothing moved, or only
vehicles that stayed outside every drawn area. Everything else is described
to the chat model in a few factual lines built from the stored report (who,
where, when, how long) together with the owner's household notes. The answer
must be a small JSON object and is checked here. A bad or missing answer, a
time-out or a model that is away gives "no verdict" with the reason.

Who a person is comes only from the face in this event or from a link to a
recognised person in a neighbouring event. A person recognised in some other
event, by time alone, never lowers the level for a person here. That is kept
by what the model is told (`facts`) and by a check on its answer (`hold`),
not by the prompt alone.

One thing besides a face explains a person: a path that begins right behind
a doorway line and first crosses it outwards. That person came out of the
house (`came_out`), so a household member or a guest, and may be none
without a note, unless they then stay long at another door.

A line has a kind (``zones.CROSSED``) and every crossing is worded by it. On
a camera whose lines are all boundaries the message, the system prompt and
the fingerprint are what they were before there were kinds.

Only event.json is read and written. No video is decoded, no picture is sent
and nothing is notified: this module only produces the verdict.
"""

import hashlib
import io
import json
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

from . import context as nearby
from . import corrections as owner
from . import species as naming
from . import zones as shapes

LEVELS = ("none", "notable", "concern")
# Bump when the rules or the wording of the facts change, so stored verdicts
# are judged again instead of counted as unchanged. A changed prompt does
# that by itself.
VERSION = 3
# Area kinds a vehicle may be in and still be plain traffic.
PASSING = ("street", "ignore")
# A none for a person nothing explains must rest on the household notes, and
# its reason must say so in these words. Saying that the notes do not cover
# it is not saying so.
NOTED = re.compile(r"\bhousehold notes?\b", re.I)
NOT_NOTED = re.compile(
    r"\b(?:no|without) household notes?\b|\bhousehold notes? (?:do|does|did|are|is|were|was)(?: not|n'?t)\b", re.I
)
# What the second look may say the red box holds. The last three say that a
# subject taken for a person is not one.
SHOWS = ("person", "unclear", "animal", "vehicle", "object")
NOT_A_PERSON = SHOWS[2:]
# Subjects described one by one. More than this and the rest are counted.
MAX_SUBJECTS = 8
# Stays and crossings listed per subject.
MAX_MOVES = 8
# A join weaker than this is pointed out to the model.
WEAK_JOIN = 0.6
# A subject whose foot point stayed within this share of the picture's
# width and height, ignoring the odd partial box, did not go anywhere. The
# analysis uses the same limits for "static".
STILL = (0.015, 0.03)
# After coming out of the house, a stay longer than this at a door other
# than the one the person came out of is no longer explained by coming out.
LONG_STAY_S = 60
MAX_NOTES = 1000
MAX_REASON = 240
MAX_FEEDBACK = 300
# One line per correction a verdict is told about (``corrected``), each cut
# to this length, with the owner's note and the old reason cut shorter.
MAX_LESSON_LINE = 420
MAX_LESSON_NOTE = 160
MAX_LESSON_REASON = 140
CORRECTED_HEAD = (
    "The owner has corrected similar events. Each line is the owner's own word about that one earlier event:"
)
CORRECTED_FOOT = (
    "Use a correction only when this event matches it in the kind of subject, who it is, where it was and the "
    "light. Then move the level the way the owner did, and write in the reason that the owner corrected a "
    "similar event: where the owner raised a level, give at least the level the owner said, and where the "
    "owner lowered one, give at most that level. A correction never says who a person in this event is: a "
    "person who is unknown or has no usable face is never none because of a correction. The household notes "
    "outweigh a correction. When no correction matches, judge as if there were none."
)
# A picture whose colour channels differ by less than this on average is
# grey, as infrared night video is.
GREY_SPREAD = 4.0
ORDER = {"person": 0, "animal": 1, "vehicle": 2}
_lock = threading.Lock()

SYSTEM = """You review one event from a home security camera for the owner. Decide whether the owner would want to be told about it.

Judge only from the facts in the message. Add nothing that is not stated: no positions, intentions, objects or identities beyond the facts. When a fact is unknown, say that it is unknown instead of assuming.

Levels:
- none: ordinary and expected. A recognised enrolled person coming or going, and a vehicle that arrives or leaves in the same event as that person. Traffic or passers-by that stay in a drawn street area. A pet or small animal.
- notable: worth a look later, not urgent. In daylight, an unknown person or a person with no usable face whose position is not known, however long they are in view. In daylight, such a person on the property or at the door for under a minute. In darkness, such a person in view for under a minute whose position is not known. A vehicle that comes onto or leaves the property with nobody recognised in the event or shortly before it. Something the facts cannot explain.
- concern: the owner would want to know soon. Only these cases:
  1. In darkness, or between 22:00 and 06:00, an unknown person or a person with no usable face who is on the property, at the door, or in view for more than a minute.
  2. In daylight, an unknown person or a person with no usable face who stays in a drawn property or door area for more than a minute.
  3. Anything the household notes say is not expected.

Guidance:
- A person recognised by face as an enrolled person is known to the household and is normally none at any hour, unless the household notes say otherwise.
- "No usable face" means it is not known who this is. It is neither a stranger nor a household member. Say "no usable face" in the reason.
- "Unknown" means a usable face matched nobody enrolled.
- "In none of the drawn areas" means the owner has drawn no area where the subject was. It does not mean off the property. The position is then not known: say so, and do not call it on or off the property.
- When the camera has no drawn areas at all, no position is known. Then do not say where a subject was, such as on the property, at the door or on the street. Judge from who, when and how long.
- An animal's species is given with how sure it is. "Species not settled" means it is not known what animal it is, or whether it is one: do not name a species then.
- A subject that stayed in one place the whole time may be a still object mistaken for a person or an animal. Keep the level the other facts give, and say in the reason that it did not move and may be an object.
- A crossing marked inferred was not seen and is less certain.
- A weak join means the pieces of one subject might be two different people.
- "Recently" lists other events that ended shortly before this one, on any camera. It is by time only and never says that a subject here is the same as one there. It never lowers the level for a person. A vehicle has no identity of its own, so time alone can explain one: a vehicle that leaves or arrives on a camera where an enrolled person was recognised in the minutes before is probably the household's own, so none, and say that the person was recognised shortly before. Never write that a subject is that person.
- "Carried over" means place, time and clothing link this subject to a person recognised by face in a neighbouring event on the same camera. Treat the subject as probably that person, normally none, and write "probably NAME, carried over from the event at HH:MM". Never write that the subject was recognised. With a weak link, lower the level by one at most. When the facts say that a face and the link disagree, lower the level by one at most and never to none, and say that a face matched nobody.
- A person who is unknown or has no usable face, with no link to a recognised person, is never none because of somebody recognised in another event. Such a person is none only when they stayed in a drawn street area or the household notes say this is normal.
- "Earlier separate visits by an unidentified person" counts other visits on this camera in the last hour. With two or more, an unidentified person here keeps coming back: raise the level by one and say how many visits.
- Household notes are the owner's own words about what is normal here. They outweigh the levels above. When they decide the level, say in the reason that the household notes say so. With no notes, use this guidance alone.

Answer with one JSON object and nothing else, like this:
{"level": "none", "subject": "S1", "reason": "One plain sentence."}
"level" is none, notable or concern. "subject" is the label of the subject that decided the level, or "" when nothing stands out. "reason" is one plain sentence of at most 30 words using only letters, digits, commas and a full stop: no quotation marks, emojis or special characters. Say what kind of subject, who it is or that the face is unknown or not usable, where it was or that the position is not known, and the time. Do not write labels such as S1 in the reason."""

# Added to the guidance only for a camera that has a doorway or a passage
# line, so that every other camera's prompt, and with it the fingerprint of
# its stored verdicts, stays as it was.
LINE_KINDS = (
    "- The lines of this camera are of three kinds, and a crossing is worded by the kind of its line. A boundary "
    'line is an edge of the property: "crossed onto the property" and "left the property" mean that. A doorway '
    'line lies in front of a door of the house: "came out of the house" means the subject came from inside the '
    'house, and "went into the house" means it went in through that door. A passage line is where a way from '
    'another part of the property reaches this camera\'s view: "came into view from" and "went out of view '
    'towards" say only where the subject appeared or went, and never that it came onto or left the property.\n'
    '- "Came from inside the house" is stated for a person who was first seen right behind a doorway line and '
    "came out through it. That person is a household member or a guest: normally none, in daylight and in "
    "darkness, also when unknown or with no usable face and with no link to a recognised person, and however "
    "long they are then on the property. This outweighs the levels above. Say in the reason that the person came "
    "out of the house. It does not hold when the facts say that the person then stayed at another door for more "
    "than a minute, or when the household notes say otherwise.\n"
    '- A person who "went into the house" without first coming out of it came from outside: judge that person '
    "as any other person, and say in the reason that the person went into the house. Coming into view over a "
    "passage line explains nobody.\n"
)
_LAST_GUIDE = "- Household notes are the owner's own words"

SCHEMA = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": list(LEVELS)},
        "subject": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["level", "subject", "reason"],
    "additionalProperties": False,
}

# Levels that get a second look with pictures.
SECOND_LOOK = ("notable", "concern")
_PICTURE_SYSTEM = """You check one verdict on an event from a home security camera against two pictures of it. The verdict was made from the event's facts alone.

Picture 1 is the whole camera view at one moment, with the subject in a red box. Picture 2 is a close crop of that subject at the same moment.

Confirm the level or change it, using only what the pictures show that the facts cannot say: what the subject is doing or carrying, that an animal is plainly a pet, that a person or animal is really an object, a shadow or a reflection, that a vehicle is on the road and not on the property.

Rules:
- Never identify a person from the pictures. Do not say who somebody is, might be or looks like, and do not use the pictures to confirm or doubt a name. Who somebody is comes only from the facts. Do not describe a face, age, skin or build.
- The pictures do not say who a person is. They make a person who is unknown or has no usable face none only by showing that the subject is not a person at all, or when the household notes say that what the pictures show is normal.
- The facts stand unless the pictures plainly contradict them. When the pictures are unclear or too dark, or the subject cannot be made out, keep the level and say so.
- Describe only what is visible. Do not guess what somebody intends.
- A subject that is plainly not a person, animal or vehicle at all makes the level none.
- Blocks of garbled colours mean the camera's video broke up for a moment. A parked vehicle or still object inside such damage did not move: make the level none and say that the video was damaged there.
- Use the same levels and guidance as the first verdict:

{guidance}

Answer with one JSON object and nothing else, like this:
{{"level": "notable", "subject": "S1", "shows": "person", "seen": "One plain sentence.", "reason": "One plain sentence."}}
"level" is none, notable or concern. "subject" is the subject's label from the facts. "shows" is what the red box holds in the pictures, one word: person, animal, vehicle, object (a thing, a shadow, a reflection or damaged video, not a person, animal or vehicle) or unclear. "seen" is one plain sentence of at most 30 words on what the pictures show of the subject. "reason" is one plain sentence of at most 30 words for the level, written like the first verdict's reason and changed where the pictures change it. Use only letters, digits, commas and a full stop: no quotation marks, emojis or special characters. Do not write labels such as S1 in either sentence."""


def _for_pictures(system: str) -> str:
    """The second look's prompt, with the levels and guidance of `system`."""
    return _PICTURE_SYSTEM.format(
        guidance=system[system.index("Levels:") : system.index("\n\nAnswer with one JSON object")]
    )


PICTURE_SYSTEM = _for_pictures(SYSTEM)


def kinds_drawn(found: dict) -> bool:
    """Has this camera a doorway or a passage line? (`found` is ``facts``.)"""
    return bool(found.get("line_kinds"))


def system_for(found: dict, pictures=False) -> str:
    """The system prompt for one event's facts: SYSTEM, or PICTURE_SYSTEM for
    the second look. A camera with a doorway or a passage line gets the
    guidance on line kinds as well."""
    text = SYSTEM
    if kinds_drawn(found):
        text = SYSTEM.replace(_LAST_GUIDE, LINE_KINDS + _LAST_GUIDE)
    return _for_pictures(text) if pictures else text


PICTURE_SCHEMA = {
    "type": "object",
    "properties": {
        "level": {"type": "string", "enum": list(LEVELS)},
        "subject": {"type": "string"},
        "shows": {"type": "string", "enum": list(SHOWS)},
        "seen": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["level", "subject", "shows", "seen", "reason"],
    "additionalProperties": False,
}

# Words that claim a position. A camera with no drawn areas has none to give.
# What a doorway line says is such a claim too. "In view" is not: every
# subject is said to be in view, with or without shapes.
POSITIONS = re.compile(
    r"\b(?:on|onto|off|left|entered|crossed onto|inside|outside) the property\b"
    r"|\bat the (?:front |back )?door\b"
    r"|\bon the (?:street|driveway|porch)\b"
    r"|\b(?:came|come|comes|coming) out of the house\b"
    r"|\b(?:went|go|goes|going|gone) into the house\b",
    re.I,
)


class NoVerdict(Exception):
    """The model gave no usable answer. The message says why, in plain words."""


class BadAnswer(NoVerdict):
    """The model answered, but not with a verdict that passes the checks."""


# ---- household notes -------------------------------------------------------
def empty_notes() -> dict:
    return {"revision": 0, "updated_at": None, "global": "", "cameras": {}}


def load_notes(media: Path) -> dict:
    """The owner's notes on what is normal here. None written is revision 0."""
    try:
        found = json.loads((Path(media) / "notes.json").read_text())
        return {
            "revision": int(found["revision"]),
            "updated_at": found.get("updated_at"),
            "global": str(found.get("global") or ""),
            "cameras": {str(k): str(v) for k, v in (found.get("cameras") or {}).items() if v},
        }
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return empty_notes()


def _note(text) -> str:
    if not isinstance(text, str):
        raise ValueError("Notes must be text")
    lines = [
        " ".join("".join(c if c.isprintable() else " " for c in line).split())
        for line in text.replace("\r", "\n").split("\n")
    ]
    text = "\n".join(line for line in lines if line)
    if len(text) > MAX_NOTES:
        raise ValueError(f"Notes may have at most {MAX_NOTES} characters")
    return text


def save_notes(media: Path, body, expected=None) -> dict:
    """Replace the notes. Raises ValueError on bad notes and LookupError when
    `expected` is not the stored revision."""
    if not isinstance(body, dict):
        raise ValueError("Expected an object with global and cameras")
    cameras = body.get("cameras", {})
    if not isinstance(cameras, dict) or len(cameras) > 64:
        raise ValueError("cameras must be an object of camera id to text")
    for camera in cameras:
        if not isinstance(camera, str) or not re.fullmatch(r"[a-z0-9_]{1,48}", camera):
            raise ValueError("Unknown camera id in notes")
    notes = {
        "global": _note(body.get("global", "")),
        "cameras": {k: v for k, v in ((k, _note(v)) for k, v in cameras.items()) if v},
    }
    with _lock:
        old = load_notes(media)
        if expected is not None and expected != old["revision"]:
            raise LookupError(old["revision"])
        found = {
            "version": 1,
            "revision": old["revision"] + 1,
            "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            **notes,
        }
        path = Path(media) / "notes.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(found, separators=(",", ":")))
        tmp.replace(path)
    found.pop("version")
    return found


def notes_for(notes: dict, camera: str) -> str:
    """The notes that apply to one camera: the general ones, then its own."""
    parts = [notes.get("global") or ""]
    own = (notes.get("cameras") or {}).get(camera)
    if own:
        parts.append(f"For this camera: {own}")
    return "\n".join(p for p in parts if p)


# ---- facts -----------------------------------------------------------------
def plain(text, limit=None) -> str:
    """Letters, digits and simple punctuation only, so it can be spoken."""
    text = str(text).replace("\u2019", "'").replace("\u2018", "'")
    text = "".join(c if c.isalnum() or c in " .,:;()'-/%" else " " for c in text)
    text = " ".join(text.split())
    if limit and len(text) > limit:
        text = text[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-") + "."
    return text


def grey_picture(jpeg: bytes):
    """Is this picture grey, as the camera's infrared night picture is?"""
    try:
        from PIL import Image

        image = Image.open(io.BytesIO(jpeg)).convert("RGB").resize((64, 36))
    except Exception:  # noqa: BLE001 - a missing or broken thumbnail
        return None
    raw = image.tobytes()
    spread = sum(max(raw[i : i + 3]) - min(raw[i : i + 3]) for i in range(0, len(raw), 3)) / (64 * 36)
    return spread < GREY_SPREAD


def darkness(analysis: dict, thumb: bytes | None = None):
    """Was the camera in infrared night mode? None when the report cannot say.

    The analysis notes it per person and animal track. An event without one
    falls back to the event's thumbnail.
    """
    seen = [t["look"]["grey"] for t in analysis.get("tracks") or () if (t.get("look") or {}).get("grey") is not None]
    if seen:
        return sum(seen) * 2 > len(seen)
    return grey_picture(thumb) if thumb else None


def _rows(analysis: dict) -> list:
    """Subjects, or the tracks of an event analysed before they were joined."""
    rows = analysis.get("subjects")
    return rows if rows is not None else analysis.get("tracks", [])


def _span(row) -> tuple:
    if "start" in row and "end" in row:
        return row["start"], row["end"]
    points = row.get("points") or [{"t": 0}]
    return points[0]["t"], points[-1]["t"]


def _stayed_put(row, tracks: dict) -> bool:
    """Did this subject stay in one place? A still object that the analysis
    took for a person, because a face was once seen on it, looks like this."""
    if "points" in row:
        points = row["points"]
    else:
        points = [p for i in row.get("tracks") or () for p in (tracks.get(i) or {}).get("points", ())]
    if len(points) < 3:
        return False
    xs = sorted((p["box"][0] + p["box"][2]) / 2 for p in points)
    ys = sorted(p["box"][3] for p in points)
    trim = len(points) // 10
    return xs[-1 - trim] - xs[trim] < STILL[0] and ys[-1 - trim] - ys[trim] < STILL[1]


def _who(row) -> tuple:
    """(who, name): recognised, unknown, no_usable_face or not_checked."""
    if row.get("label") != "person":
        return None, None
    result = row.get("face_result")
    if result == "recognised" and row.get("name"):
        return "recognised", row["name"]
    if result == "service_unavailable":
        return "not_checked", None
    if row.get("faces") and result in ("unknown_person", "no_match", "unknown"):
        return "unknown", None
    return "no_usable_face", None


def _came_out(tagged: dict):
    """Did this path come out of the house, from a subject's stored zone tags?

    Yes when its first crossing of any line is outwards through a doorway
    line, was seen and not inferred, and the path began right behind that
    line (``zones.behind``). Returns the line's name, and under `other_door`
    the longest stay of more than LONG_STAY_S at a door area the subject was
    not in when it came out: with that, coming out explains the person no
    longer.
    """
    crossed = sorted(tagged.get("crossings") or (), key=lambda c: c["t"])
    first = crossed[0] if crossed else None
    if (
        not first
        or shapes.kind_of(first) != "doorway"
        or first["direction"] != "off"
        or first.get("inferred")
        or not first.get("began_inside")
    ):
        return None
    doors = [s for s in tagged.get("stays") or () if s["kind"] == "door"]
    own = {s["area"] for s in doors if s["from"] <= first["t"]}
    others = [s for s in doors if s["area"] not in own and s["ms"] > LONG_STAY_S * 1000]
    found = {"line": first["name"]}
    if others:
        longest = max(others, key=lambda s: s["ms"])
        found["other_door"] = {"name": longest["name"], "seconds": round(longest["ms"] / 1000)}
    return found


def facts(data: dict, dark=None, around=None) -> dict:
    """What a verdict may rest on, from one event.json. No model, no video.

    `around` is the event's context from ``context.build``: its links to the
    neighbouring events of its camera and what happened shortly before.

    `unexplained` lists the people nothing here explains: with one, a none
    is only accepted from the household notes or from pictures that show no
    person (``hold``). `recent` holds only what the model may use: people
    recognised in other events are in it for a vehicle alone
    (`recent_names`), never beside an unexplained person.
    """
    near = nearby.facts(around) if around else {"subjects": {}, "recent": [], "visits": []}
    analysis = data.get("analysis") or {}
    began = datetime.fromisoformat(data["started_at"]).astimezone()
    lead = data.get("pre_roll_ms", 0)

    def wall(ms):
        return began + timedelta(milliseconds=ms - lead)

    info = analysis.get("zones")
    rows = _rows(analysis)
    tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
    subjects = []
    for row in rows:
        if row.get("static") or row.get("ignored"):
            continue
        start, end = _span(row)
        who, name = _who(row)
        tagged = row.get("zones") or {}
        joins = row.get("joins") or []
        subject = {
            "id": row.get("id"),
            "label": row.get("label", "object"),
            "type": row.get("type"),
            "who": who,
            "name": name,
            "confidence": row.get("confidence") if who == "recognised" else None,
            "from": wall(start).strftime("%H:%M:%S"),
            "to": wall(end).strftime("%H:%M:%S"),
            "seconds": round((end - start) / 1000),
            "stays": [
                {
                    "name": s["name"],
                    "kind": s["kind"],
                    "from": wall(s["from"]).strftime("%H:%M:%S"),
                    "seconds": round(s["ms"] / 1000),
                }
                for s in tagged.get("stays", ())
                if s["kind"] != "ignore"
            ],
            "crossings": [
                {
                    "name": c["name"],
                    "direction": c["direction"],
                    "at": wall(c["t"]).strftime("%H:%M:%S"),
                    "inferred": bool(c.get("inferred")),
                    # A boundary's crossing is told as it always was.
                    **({} if shapes.kind_of(c) == "boundary" else {"kind": shapes.kind_of(c)}),
                }
                for c in tagged.get("crossings", ())
            ],
            "tags": list(tagged.get("tags", ())),
            "stayed_put": _stayed_put(row, tracks),
            "pieces": len(row.get("tracks") or [1]),
            "weakest_join": min((j["strength"] for j in joins), default=None),
        }
        out = _came_out(tagged) if subject["label"] == "person" else None
        if out:
            subject["came_out"] = out
        if subject["label"] == "animal" and row.get("species"):
            # One species over the whole subject, and how sure it is. The
            # detector's own label for one track can be wrong.
            found = row["species"]
            subject["type"] = found.get("name")
            subject["species"] = naming.words(found)
        linked = near["subjects"].get(row.get("id"))
        if linked:
            # Links to the events before and after. A name that comes over
            # a link is "carried": it is never this subject's own identity.
            subject.update(linked)
        # What the owner said about this subject (see ``corrections``). The
        # row's own fields already say it: this is for the wording.
        marked = row.get("corrected") or {}
        if marked.get("identity"):
            said = marked["identity"]
            subject["said"] = {"identity": said.get("said"), "name": said.get("name")}
            if said.get("said") == "not":
                # The name the owner rejected is not brought back by a link.
                if (subject.get("carried") or {}).get("name") == said.get("name"):
                    subject.pop("carried")
                for key in ("earlier", "later"):
                    if (subject.get(key) or {}).get("name") == said.get("name"):
                        subject[key] = {**subject[key], "who": None, "name": None}
        elif marked.get("species") and subject["label"] == "object":
            subject["said"] = {"species": owner.NOT_AN_ANIMAL}
        subjects.append(subject)
    # People first, then animals, then vehicles. Within each, the ones that
    # touched a drawn area or line, then the longest.
    subjects.sort(
        key=lambda s: (
            ORDER.get(s["label"], 3),
            not (s["stays"] or s["crossings"]),
            -s["seconds"],
            str(s["id"]),
        )
    )
    # The people nothing here explains keep the event at notable or above.
    held = [s["id"] for s in subjects if unexplained(s)]
    # A person recognised in another event explains a vehicle of this camera,
    # by time alone, and never a person. With an unexplained person in the
    # event the model is not told about such people at all, so it has
    # nothing to lower that person with.
    named = not held and any(s["label"] == "vehicle" and not (info and passing(s)) for s in subjects)
    return {
        "camera": data.get("camera"),
        "time": began.isoformat(timespec="seconds"),
        "dark": dark,
        "seconds": round(data.get("duration_ms", 0) / 1000),
        "analysed": "tracks" in analysis,
        "zones": bool(info),
        "areas": [{"name": a["name"], "kind": a["kind"]} for a in (info or {}).get("areas", ())],
        "lines": [line["name"] for line in (info or {}).get("lines", ())],
        # Only with a doorway or a passage line: the kind of each line.
        **(
            {"line_kinds": [shapes.kind_of(line) for line in info["lines"]]}
            if any(shapes.kind_of(line) != "boundary" for line in (info or {}).get("lines", ()))
            else {}
        ),
        "zones_revision": (info or {}).get("revision"),
        "subjects": subjects,
        "still": sum(1 for r in rows if r.get("static") and not r.get("ignored")),
        "ignored": sum(1 for r in rows if r.get("ignored")),
        "unexplained": held,
        "recent": nearby.told(near["recent"], data.get("camera"), named),
        "recent_names": named,
        "visits": near["visits"],
    }


def passing(subject: dict) -> bool:
    """A vehicle that touched no line and no area but the street."""
    return (
        subject["label"] == "vehicle"
        and not subject["crossings"]
        and all(s["kind"] in PASSING for s in subject["stays"])
    )


def passer_by(subject: dict) -> bool:
    """A person who was in a drawn street area and in no other drawn area."""
    return (
        subject["label"] == "person"
        and bool(subject["stays"])
        and not subject["crossings"]
        and all(s["kind"] == "street" for s in subject["stays"])
    )


def disagrees(subject: dict) -> bool:
    """Do a face and the link to a recognised person disagree?

    The subject is carried over from a recognised person, but its own usable
    face matched nobody, or the links pass a subject whose face did.
    """
    carried = subject.get("carried")
    return bool(carried) and (subject["who"] == "unknown" or bool(carried.get("unknown_between")))


def from_house(subject: dict) -> bool:
    """Did this person come out of the house, and not stay long at another door?

    See ``_came_out``. Going into the house does not count, and neither does
    a passage line: only a path that begins behind a doorway line.
    """
    out = subject.get("came_out")
    return subject["label"] == "person" and bool(out) and not out.get("other_door")


def unexplained(subject: dict) -> bool:
    """Is this a person nothing in the facts explains?

    Not recognised by face in this event, not a passer-by in a drawn street
    area, not come out of the house through a doorway line and not linked
    to a recognised person, or linked while a face says otherwise. Such a
    person keeps the event at notable or above. Somebody recognised in
    another event does not change that. Only the household notes can.
    """
    if subject["label"] != "person" or subject["who"] == "recognised" or passer_by(subject):
        return False
    if from_house(subject):
        return False
    return not subject.get("carried") or disagrees(subject)


# ---- rules -----------------------------------------------------------------
def rule(found: dict):
    """The clear cases: (level, reason, rule name), or None for the model."""
    if not found["analysed"]:
        return None, "This event was not analysed, so there is nothing to judge.", "not_analysed"
    moving = found["subjects"]
    if not moving:
        if found["ignored"]:
            return "none", "The only movement was inside an ignore area.", "ignored_only"
        return "none", "Nothing moved in this event.", "nothing_moving"
    if all((s.get("said") or {}).get("species") == owner.NOT_AN_ANIMAL for s in moving):
        return "none", "The owner said that what moved here is not an animal.", "owner_not_an_animal"
    if found["zones"] and all(passing(s) for s in moving):
        count = len(moving)
        what = "One vehicle" if count == 1 else f"{count} vehicles"
        return (
            "none",
            f"{what} moved without entering a drawn area or crossing a line.",
            "vehicles_outside",
        )
    return None


# ---- the question for the model -------------------------------------------
def _identity(subject) -> str:
    who = subject["who"]
    said = subject.get("said") or {}
    if who == "recognised":
        name = plain(subject["name"])
        if said.get("identity") == "is":
            if subject["confidence"] is None:
                return f"Identity: {name}, an enrolled person. The owner confirmed that this is {name}."
            return (
                f"Identity: recognised by face as {name}, an enrolled person (match {subject['confidence']}). "
                "The owner confirmed it."
            )
        return f"Identity: recognised by face as {name}, an enrolled person (match {subject['confidence']})."
    # The owner's "not NAME" says who this is not. It does not say who it is.
    told = f" The owner said that this is not {plain(said['name'])}." if said.get("identity") == "not" else ""
    if who == "unknown":
        return "Identity: unknown, a usable face matched nobody enrolled." + told
    if who == "not_checked":
        return "Identity: not checked, the face service was unavailable. It is not known who this is." + told
    return "Identity: no usable face, so it is not known who this is." + told


def stay_words(name: str, kind: str, since: str, seconds) -> str:
    """One stay in a drawn area, as the model is told it."""
    return f"in {name} ({kind}) from {since} for {seconds} s"


def ignored_words(count: int) -> str:
    """The subjects that stayed inside ignore areas, as the model is told of them."""
    return f"Inside ignore areas the whole time (not judged): {count}"


def crossing_words(kind: str, direction: str, name: str, at: str = "", inferred=False) -> str:
    """One crossing of a line, as the model is told it."""
    text = f"{shapes.CROSSED[kind]['onto' if direction == 'onto' else 'off']['told']} {name}"
    if at:
        text += f" at {at}"
    return text + (" (inferred, not seen)" if inferred else "")


def wording() -> dict:
    """An example of every sentence about a place, exactly as the model is
    told it, with "<name>" where the shape's name goes. The Zones page shows
    these beside each kind, so its help cannot drift from the message. An
    ignore area is never named: its subjects are only counted."""
    return {
        "areas": {
            kind: [ignored_words(1) if kind == "ignore" else stay_words("<name>", kind, "14:03:07", 38)]
            for kind in shapes.KINDS
        },
        "lines": {
            kind: {way: crossing_words(kind, way, "<name>") for way in ("onto", "off")} for kind in shapes.LINE_KINDS
        },
        "tags": {words["tag"]: words["short"] for ways in shapes.CROSSED.values() for words in ways.values()},
    }


def _position(subject) -> str:
    moves = [
        (s["from"], stay_words(plain(s["name"]), s["kind"], s["from"], s["seconds"]))
        for s in subject["stays"]
    ] + [
        (c["at"], crossing_words(shapes.kind_of(c), c["direction"], plain(c["name"]), c["at"], c["inferred"]))
        for c in subject["crossings"]
    ]
    if not moves:
        return "Position: in none of the drawn areas the whole time, so the position is not known."
    moves.sort()
    words = [m[1] for m in moves[:MAX_MOVES]]
    if len(moves) > MAX_MOVES:
        words.append(f"and {len(moves) - MAX_MOVES} more changes")
    text = "Position: " + "; ".join(words) + "."
    out = subject.get("came_out")
    if out:
        text += (
            f" Came from inside the house: this person was first seen right behind {plain(out['line'])} and came"
            " out through it."
        )
        other = out.get("other_door")
        if other:
            text += (
                f" After coming out, this person stayed {other['seconds']} s at {plain(other['name'])}, another"
                " door, so coming out of the house does not explain this person."
            )
    return text


def _moved(rows) -> list:
    """Crossings of doorway and passage lines in words, from [tag, line name] rows."""
    found = []
    for row in rows or ():
        tag, name = (list(row) + [""])[:2] if isinstance(row, (list, tuple)) else (row, "")
        if tag not in shapes.MOVES or shapes.MOVES[tag][0] == "boundary":
            continue
        kind, way = shapes.MOVES[tag]
        found.append(crossing_words(kind, way, plain(name)) if name else shapes.CROSSED[kind][way]["short"])
    return list(dict.fromkeys(found))


def _linked(subject) -> list:
    """What the links to the neighbouring events say about one subject."""
    label = subject["label"]
    carried, earlier, later = subject.get("carried"), subject.get("earlier"), subject.get("later")
    parts = []
    if carried:
        weak = " (weak)" if carried["strength"] < WEAK_JOIN else ""
        text = (
            f"Carried over: probably the same person as in the event at {carried['at']} on this camera, "
            f"{carried['hops']} {'link' if carried['hops'] == 1 else 'links'} {carried['direction']}, "
            f"weakest link {carried['strength']}{weak}, who was recognised there by face as "
            f"{plain(carried['name'])}. This is not a recognition in this event."
        )
        if subject.get("who") == "unknown":
            text += " The usable face in this event matched nobody enrolled, so the face and the link disagree."
        elif carried.get("unknown_between"):
            text += (
                " A usable face in a linked event between the two matched nobody enrolled, so that face and"
                " the link disagree."
            )
        parts.append(text)
    for row, word in ((earlier, "earlier"), (later, "later")):
        if not row:
            continue
        weak = " (weak)" if row["strength"] < WEAK_JOIN else ""
        text = (
            f"Probably the same {label} as in the event {row['seconds']} s {word} on this camera "
            f"(same place and colours, link {row['strength']}{weak})"
        )
        if label == "person" and not carried and subject.get("who") != "recognised":
            text += {
                "recognised": f", who was recognised there by face as {plain(row.get('name') or '')}",
                "unknown": ", whose face there matched nobody enrolled",
                "no_usable_face": ", who had no usable face there either",
            }.get(row.get("who"), "")
        parts.append(text + ".")
    if label == "person" and not carried and subject.get("who") != "recognised":
        parts.append("No link to a recognised person.")
    return parts


def _person(entry) -> str:
    if entry.get("name"):
        return f"a person recognised by face as {plain(entry['name'])}"
    words = "a person with an unknown face" if entry.get("who") == "unknown" else "a person with no usable face"
    if entry.get("carried"):
        words += f" (probably {plain(entry['carried'])}, carried over from a neighbouring event)"
    return words


def _recent(found: dict) -> list:
    """The "Recently" lines of the message.

    People recognised in other events are only among them for a vehicle
    (`recent_names`), so the line that says nothing was seen names what was
    looked for.
    """
    minutes = nearby.RECENT_S // 60
    if not found.get("recent"):
        people = (
            "a person recognised on this camera, an unidentified person"
            if found.get("recent_names")
            else "an unidentified person"
        )
        lines = [
            f"Recently: no other event with {people}, or a vehicle on or off the property, ended in the "
            f"{minutes} minutes before this one."
        ]
    else:
        lines = [f"Recently, by time only (other events that ended in the {minutes} minutes before this one):"]
        for row in found["recent"]:
            what = [_person(p) for p in row["people"]]
            for vehicle in row["vehicles"]:
                kind = f"a vehicle ({plain(vehicle['type'])})" if vehicle.get("type") else "a vehicle"
                moves = [
                    ("came onto the property" if d == "onto" else "left the property") for d in vehicle["crossed"]
                ]
                over = f" over {', '.join(plain(n) for n in vehicle['lines'])}" if vehicle["lines"] else ""
                # Doorway and passage lines, each in the words of its kind.
                told = ([" and ".join(moves) + over] if moves else []) + _moved(vehicle.get("moved"))
                what.append(kind + " " + (" and ".join(told) if told else "on the property"))
            lines.append(
                f"- {row['at']} on {row['camera']}, ended {nearby.ago(row['ago_s'])} before: " + "; ".join(what) + "."
            )
    if found.get("visits"):
        lines.append(
            f"Earlier separate visits by an unidentified person on this camera in the last "
            f"{nearby.VISITS_S // 60} minutes: {len(found['visits'])} ({', '.join(found['visits'])})."
        )
    return lines


def _lesson(row: dict, camera) -> str:
    """One correction as a line for the model, cut to MAX_LESSON_LINE."""
    subject = row.get("subject") or {}
    kind = subject.get("kind")
    if kind == "person":
        if subject.get("who") == "recognised":
            what = f"a person recognised as {plain(subject.get('name') or 'an enrolled person', 60)}"
        else:
            what = "a person with an unknown face" if subject.get("who") == "unknown" else "a person with no usable face"
            if subject.get("carried"):
                what += f", probably {plain(subject['carried'], 60)} by a link to another event"
    elif kind == "animal":
        what = f"an animal ({plain(subject['species'], 30)})" if subject.get("species") else "an animal, species not settled"
    elif kind == "vehicle":
        what = "a vehicle"
    else:
        what = "a still or unnamed object"
    if subject.get("areas"):
        what += ", in " + " and ".join(plain(name, 30) for name in subject["areas"][:4])
    moves = [("came onto the property" if d == "onto" else "left the property") for d in subject.get("crossed") or ()]
    moves += _moved(subject.get("moved"))
    if moves:
        what += ", " + " and ".join(moves)
    if not subject.get("areas") and not moves:
        what += ", position not known"
    if isinstance(subject.get("seconds"), (int, float)):
        what += f", {round(subject['seconds'])} s in view"
    if subject.get("stayed_put"):
        what += ", it stayed in one place"
    try:
        when = datetime.fromisoformat(row.get("time")).strftime("%A %d %B %Y %H:%M")
    except (TypeError, ValueError):
        when = "An earlier event"
    # A camera's id is written as in the message's own "Camera:" line.
    other = str(row.get("camera") or "")
    other = other if re.fullmatch(r"[a-z0-9_]{1,48}", other) else plain(other or "unknown", 48)
    place = "this camera" if row.get("camera") == camera else f"the camera {other}"
    light = {True: "dark", False: "colour picture"}.get(row.get("dark"), "light not known")
    text = f"- {when} on {place}, {light}: {what}. "
    if row.get("level") in LEVELS:
        reason = plain(row.get("reason") or "", MAX_LESSON_REASON)
        text += f"The verdict was {row['level']}" + (f" ({reason.rstrip('. ')}). " if reason else ". ")
    else:
        text += "There was no verdict. "
    text += f"The owner said it should have been {row['should']}"
    if row.get("level") in LEVELS and row["level"] != row["should"]:
        raised = LEVELS.index(row["should"]) > LEVELS.index(row["level"])
        text += ", which raised the level" if raised else ", which lowered the level"
    note = plain(row.get("note") or "", MAX_LESSON_NOTE)
    text += f", and wrote: {note.rstrip('. ')}." if note else "."
    return text if len(text) <= MAX_LESSON_LINE else text[: MAX_LESSON_LINE - 1].rstrip() + "."


def corrected(lessons, camera) -> list:
    """The "owner has corrected similar events" lines of the message, or none.

    `lessons` are the corrections ``corrections.similar`` chose for this
    event: at most `corrections.MAX_LESSONS`, each one line of at most
    MAX_LESSON_LINE characters, between two fixed sentences.
    """
    rows = list(lessons or ())[: owner.MAX_LESSONS]
    if not rows:
        return []
    return [CORRECTED_HEAD, *(_lesson(row, camera) for row in rows), CORRECTED_FOOT]


def describe(found: dict, notes: str = "", lessons=()) -> tuple:
    """The message for the model and the labels it may name: (text, {label: id}).

    `lessons` are the owner's corrections of similar events, already chosen
    (``corrections.similar``). Without any the message is the same as it
    was before there were corrections.
    """
    when = datetime.fromisoformat(found["time"])
    lines = [
        f"Camera: {found['camera']}",
        f"Local date and time: {when.strftime('%A %d %B %Y, %H:%M')}",
        "Light: "
        + {
            True: "dark, the camera was in infrared night mode",
            False: "the camera had a colour picture (daylight or a lit scene)",
            None: "not known",
        }[found["dark"]],
    ]
    if found["zones"]:
        areas = ", ".join(f"{plain(a['name'])} ({a['kind']})" for a in found["areas"]) or "none"
        text = f"Drawn areas on this camera: {areas}."
        if kinds_drawn(found):
            # Listed by kind, in the words each kind's crossings use.
            for kind, words in (
                ("boundary", "Lines onto the property"),
                ("doorway", "Doorway lines in front of a door of the house"),
                ("passage", "Passage lines where a way from another part of the property reaches this view"),
            ):
                names = [plain(n) for n, k in zip(found["lines"], found["line_kinds"]) if k == kind]
                if names:
                    text += f" {words}: " + ", ".join(names) + "."
        elif found["lines"]:
            text += " Lines onto the property: " + ", ".join(plain(n) for n in found["lines"]) + "."
        lines.append(text)
    else:
        lines.append("Drawn areas on this camera: none. Positions are not known.")
    lines.append(f"Event length: {found['seconds']} s")
    plainly = [s for s in found["subjects"] if found["zones"] and passing(s)]
    told = [s for s in found["subjects"] if s not in plainly][:MAX_SUBJECTS]
    rest = len(found["subjects"]) - len(told) - len(plainly)
    lines.append(f"Moving subjects: {len(found['subjects'])}")
    labels = {}
    for number, subject in enumerate(told, 1):
        label = f"S{number}"
        labels[label] = subject["id"]
        detail = subject.get("species") or subject["type"]
        kind = subject["label"] + (f" ({plain(detail)})" if detail else "")
        parts = [f"{label}: {kind}."]
        if subject["label"] == "person":
            parts.append(_identity(subject))
        elif (subject.get("said") or {}).get("species") == owner.NOT_AN_ANIMAL:
            parts.append("The owner said that this is not an animal.")
        parts += _linked(subject)
        parts.append(f"In view from {subject['from']} to {subject['to']} ({subject['seconds']} s).")
        if found["zones"]:
            parts.append(_position(subject))
        if subject["stayed_put"] and subject["label"] != "vehicle":
            parts.append("Movement: it stayed in one place the whole time, so it may be a still object.")
        if subject["pieces"] > 1:
            weakest = subject["weakest_join"]
            weak = weakest is not None and weakest < WEAK_JOIN
            parts.append(
                f"Followed in {subject['pieces']} pieces joined into one subject, weakest join "
                f"{weakest}{' (weak)' if weak else ''}."
            )
        lines.append(" ".join(parts))
    if plainly:
        count = len(plainly)
        lines.append(
            ("Also moving: one vehicle that" if count == 1 else f"Also moving: {count} vehicles that")
            + " entered no drawn area and crossed no line."
        )
    if rest > 0:
        lines.append(f"Also moving, not described: {rest} more.")
    if found["still"]:
        lines.append(f"Not moving the whole time (parked vehicles or scenery, not judged): {found['still']}")
    if found["ignored"]:
        lines.append(ignored_words(found["ignored"]))
    lines += _recent(found)
    lines += corrected(lessons, found["camera"])
    lines.append("Household notes: " + (f"\n{notes}" if notes else "none given."))
    return "\n".join(lines), labels


def basis(found: dict, notes: str) -> str:
    """A fingerprint of everything a verdict rests on."""
    text = json.dumps([VERSION, system_for(found), found, notes], sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


# ---- the answer ------------------------------------------------------------
def parse(text, labels: dict, zones: bool) -> dict:
    """Check the model's answer. Raises NoVerdict with the reason."""
    if not isinstance(text, str) or not text.strip():
        raise BadAnswer("the model gave an empty answer")
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise BadAnswer("the model's answer was not a JSON object")
    try:
        found = json.loads(text[start : end + 1])
    except ValueError:
        raise BadAnswer("the model's answer was not valid JSON") from None
    if not isinstance(found, dict):
        raise BadAnswer("the model's answer was not a JSON object")
    level = found.get("level")
    if level not in LEVELS:
        raise BadAnswer("the model's answer had no level of none, notable or concern")
    reason = found.get("reason")
    if not isinstance(reason, str):
        raise BadAnswer("the model's answer had no reason")
    reason = plain(reason, MAX_REASON)
    if len(reason) < 8:
        raise BadAnswer("the model's answer had no reason")
    if not zones and POSITIONS.search(reason):
        raise BadAnswer("the reason named a position, but this camera has no drawn areas")
    subject = found.get("subject")
    subject = subject.strip() if isinstance(subject, str) else ""
    if subject and subject not in labels:
        raise BadAnswer("the model's answer named a subject that was not described")
    if level != "none" and not subject and len(labels) == 1:
        subject = next(iter(labels))
    if reason[-1] not in ".!?":
        reason += "."
    return {"level": level, "reason": reason, "subject": labels.get(subject)}


def hold(answer: dict, found: dict, notes: str, labels: dict, pictured=None) -> None:
    """Refuse a none that the facts do not allow. Raises BadAnswer.

    With a person in the event whom nothing explains (see ``unexplained``),
    the level is notable or concern. Somebody recognised in another event
    is no ground for none, and neither is a link that a face contradicts.
    A person who came out of the house through a doorway line is explained
    (``from_house``): a none for them is let through, by day and by night.
    Two things are: the household notes, when there are any and the reason
    says that they say so, and, in the second look, pictures that show the
    subject in the red box (`pictured`) is not a person at all.
    """
    if answer["level"] != "none":
        return
    left = [s for s in found["unexplained"] if not (s == pictured and answer.get("shows") in NOT_A_PERSON)]
    if not left:
        return
    if notes and NOTED.search(answer["reason"]) and not NOT_NOTED.search(answer["reason"]):
        return
    names = [label for label, subject in labels.items() if subject in left] or ["a person in this event"]
    text = (
        f"the level was none, but {', '.join(names)} "
        + ("is not recognised and has" if len(names) == 1 else "are not recognised and have")
        + " no sure link to a recognised person, so the level must be notable or concern"
    )
    unless = []
    if pictured is not None and left == [pictured]:
        unless.append('"shows" says that the red box holds no person')
    if notes:
        unless.append("the household notes say this is normal and the reason says that the household notes say so")
    raise BadAnswer(text + (" unless " + " or ".join(unless) if unless else ""))


def parse_seen(text, labels: dict, zones: bool) -> dict:
    """Check the answer to the second look. Raises NoVerdict with the reason."""
    found = parse(text, labels, zones)
    start, end = text.find("{"), text.rfind("}")
    raw = json.loads(text[start : end + 1])
    seen = raw.get("seen")
    seen = plain(seen, MAX_REASON) if isinstance(seen, str) else ""
    if len(seen) < 8:
        raise BadAnswer("the model's answer did not say what the pictures show")
    if seen[-1] not in ".!?":
        seen += "."
    # What the red box holds. Anything but a listed word counts as unclear,
    # which lowers nothing.
    shows = raw.get("shows")
    shows = shows.strip().lower() if isinstance(shows, str) else ""
    return {**found, "seen": seen, "shows": shows if shows in SHOWS else "unclear"}


class Model:
    """The chat model, reached over its OpenAI-compatible API."""

    def __init__(self, url: str, timeout: float = 30.0, name: str = ""):
        self.url = url.rstrip("/")
        self.timeout = timeout
        self.fixed = name
        self.name = name

    def _post(self, path, body, timeout):
        request = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as reply:
            return json.load(reply)

    def detect(self) -> str:
        if not self.name:
            self.name = self._post("/models", None, min(self.timeout, 10))["data"][0]["id"]
        return self.name

    def ask(self, system: str, user: str, pictures=(), schema=None, name="verdict", timeout=None) -> str:
        """One short answer. Raises NoVerdict when the model cannot be asked."""
        if not self.url:
            raise NoVerdict("no model address is configured")
        limit = timeout or self.timeout
        deadline = time.monotonic() + limit
        content = user
        if pictures:
            content = [{"type": "text", "text": user}] + [
                {"type": "image_url", "image_url": {"url": url}} for url in pictures[:2]
            ]
        for attempt in (0, 1):
            try:
                body = {
                    "model": self.detect(),
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": content},
                    ],
                    # The same facts must give the same verdict.
                    "temperature": 0,
                    "seed": 0,
                    "max_tokens": 700,
                    "response_format": {
                        "type": "json_schema",
                        "json_schema": {"name": name, "schema": schema or SCHEMA, "strict": True},
                    },
                }
                left = deadline - time.monotonic()
                if left <= 0:
                    raise TimeoutError
                found = self._post("/chat/completions", body, left)
                return found["choices"][0]["message"].get("content") or ""
            except urllib.error.HTTPError as error:
                if error.code == 404 and attempt == 0 and not self.fixed:
                    self.name = ""  # the server now serves another model
                    continue
                raise NoVerdict(f"the model refused the request (HTTP {error.code})") from None
            except (TimeoutError, urllib.error.URLError, OSError) as error:
                timed_out = isinstance(error, TimeoutError) or isinstance(
                    getattr(error, "reason", None), TimeoutError
                )
                raise NoVerdict(
                    f"the model did not answer within {limit:g} s"
                    if timed_out
                    else "the model could not be reached"
                ) from None
            except (ValueError, KeyError, IndexError, TypeError):
                raise NoVerdict("the model's reply could not be read") from None
        raise NoVerdict("the model could not be reached")


# ---- one verdict -----------------------------------------------------------
def _stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _kept(found: dict, subject=None) -> dict:
    """The facts stored with a verdict: enough to see what it rests on."""
    rows = found["subjects"]
    chosen = [s for s in rows if s["id"] == subject] or rows[:MAX_SUBJECTS]
    return {
        "camera": found["camera"],
        "time": found["time"],
        "dark": found["dark"],
        "zones": found["zones"],
        "zones_revision": found["zones_revision"],
        "moving": len(rows),
        "unexplained": found["unexplained"],
        "recent": found["recent"],
        "recent_names": found["recent_names"],
        "visits": found["visits"],
        "subject": subject,
        "subjects": [
            {
                "id": s["id"],
                "kind": s["label"],
                "who": s["name"] if s["who"] == "recognised" else s["who"],
                "from": s["from"],
                "seconds": s["seconds"],
                "stayed_put": s["stayed_put"],
                **({"species": s["species"]} if s.get("species") else {}),
                **({"said": s["said"]} if s.get("said") else {}),
                **({"carried": s["carried"]} if s.get("carried") else {}),
                **({k: s[k] for k in ("earlier", "later") if s.get(k)}),
                "areas": [x["name"] for x in s["stays"]],
                # "onto NAME 14:03:07" for a boundary, and the crossing's
                # tag in place of the direction for the other kinds.
                "crossings": [
                    f"{c['direction'] if shapes.kind_of(c) == 'boundary' else shapes.words_of(c)['tag']} "
                    f"{c['name']} {c['at']}" + (" inferred" if c["inferred"] else "")
                    for c in s["crossings"]
                ],
                **({"came_out": s["came_out"]} if s.get("came_out") else {}),
            }
            for s in chosen
        ],
    }


def second_look(
    verdict: dict, found: dict, message: str, labels: dict, model: Model, look, timeout=None, notes: str = ""
):
    """Check a notable or concern verdict against two pictures, in place.

    `look(subject id)` returns ([wide, crop] as data URLs, details). The text
    verdict is kept under "text" and the answer under "picture". "stands"
    says which one the event's level and reason are: the picture's, unless
    the pictures could not be cut or the model gave no usable answer. An
    answer that makes a person nothing explains none is such an answer,
    unless the pictures show no person or the `notes` say so (see ``hold``).
    """
    started = time.monotonic()
    first = {"level": verdict["level"], "reason": verdict["reason"], "ms": verdict.get("ms")}
    subject = verdict["facts"].get("subject") or next(iter(labels.values()), None)
    label = next((k for k, v in labels.items() if v == subject), "")
    picture = {"subject": subject}
    verdict.update(text=first, picture=picture, stands="text")
    if subject is None:
        picture["error"] = "there is no described subject to show"
        return
    try:
        urls, details = look(subject)
        picture.update(details)
    except Exception as error:  # noqa: BLE001 - no video, a share that is away, a broken file
        picture["error"] = f"no picture could be cut ({type(error).__name__})"
        return
    picture["cut_ms"] = round((time.monotonic() - started) * 1000)
    asked = time.monotonic()
    question = (
        f"{message}\n\nThe verdict from these facts alone: {first['level']}. {first['reason']}\n"
        f"The pictures show {label}."
    )

    def answer(text):
        seen = parse_seen(
            model.ask(system_for(found, pictures=True), text, urls, PICTURE_SCHEMA, "second_look", timeout),
            labels, found["zones"],
        )
        hold(seen, found, notes, labels, subject)
        return seen

    try:
        try:
            seen = answer(question)
        except BadAnswer as error:
            seen = answer(
                f"{question}\n\nYour last answer was rejected: {error}. Answer again with the JSON object only."
            )
            picture["retried"] = str(error)
    except NoVerdict as error:
        picture["error"] = str(error)
        # The model may only have been busy: worth another try later.
        picture["retry"] = not isinstance(error, BadAnswer)
        picture["ms"] = round((time.monotonic() - asked) * 1000)
        return
    picture.update(level=seen["level"], reason=seen["reason"], seen=seen["seen"], shows=seen["shows"])
    picture["ms"] = round((time.monotonic() - asked) * 1000)
    verdict.update(level=seen["level"], reason=seen["reason"], stands="picture")


def judge(
    data: dict, notes: dict, model: Model | None, dark=None, pictures=(), around=None, look=None,
    look_timeout=None, lessons=(),
) -> dict:
    """The verdict for one event.json. Never raises for a model failure.

    With `look`, a notable or concern verdict gets a second look with
    pictures (see ``second_look``). `lessons` are the owner's corrections
    of other events (``corrections.lesson``): the model is told about the
    few that are about an event like this one, and the verdict lists them
    under `corrections`. They are no part of `basis`: a new correction
    leaves the stored verdicts as they are.
    """
    found = facts(data, dark, around)
    text = notes_for(notes, found["camera"] or "")
    started = time.monotonic()
    verdict = {
        "level": None,
        "reason": None,
        "by": None,
        "at": _stamp(),
        "basis": basis(found, text),
        "notes_revision": notes.get("revision", 0),
        "facts": _kept(found),
    }
    ruled = rule(found)
    if ruled:
        level, reason, name = ruled
        verdict.update(level=level, by=f"rule:{name}")
        verdict["reason" if level else "error"] = reason
        return verdict
    if model is None:
        verdict.update(by="model", error="the model verdict is turned off")
        return verdict
    told = owner.similar(found, lessons, data.get("id")) if lessons else []
    message, labels = describe(found, text, told)
    if told:
        verdict["corrections"] = [{"event": row.get("event"), "should": row["should"]} for row in told]

    def ask(question):
        said = parse(model.ask(system_for(found), question, pictures), labels, found["zones"])
        hold(said, found, text, labels)
        return said

    answer = None
    try:
        try:
            answer = ask(message)
        except BadAnswer as error:
            # One more try, telling the model what was wrong with its answer.
            answer = ask(
                f"{message}\n\nYour last answer was rejected: {error}. Answer again with the JSON object only."
            )
            verdict["retried"] = str(error)
    except NoVerdict as error:
        verdict["error"] = str(error)
        # An answer that failed the checks still shows the model is there.
        verdict["answered"] = isinstance(error, BadAnswer)
    verdict["by"] = f"model:{model.name}" if model.name else "model"
    verdict["ms"] = round((time.monotonic() - started) * 1000)
    if answer:
        verdict.update(level=answer["level"], reason=answer["reason"])
        verdict["facts"] = _kept(found, answer["subject"])
        if look is not None and answer["level"] in SECOND_LOOK:
            second_look(verdict, found, message, labels, model, look, look_timeout, text)
            verdict["ms"] = round((time.monotonic() - started) * 1000)
    return verdict


def brief(verdict, feedback=None) -> dict | None:
    """The part of a verdict that goes into an /events row.

    When the owner said what the level should have been (`feedback.should`),
    that is the row's `level`, `owner` is true and `model` holds the level
    the verdict gave, or null.
    """
    said = feedback.get("should") if isinstance(feedback, dict) else None
    said = said if said in LEVELS else None
    if not isinstance(verdict, dict):
        return {"level": said, "owner": True, "model": None} if said else None
    row = {"level": verdict.get("level")}
    row.update((k, verdict[k]) for k in ("reason", "by", "at", "error") if verdict.get(k) is not None)
    if verdict.get("stands") == "picture":
        # Pictures were looked at, and what they showed.
        row["pictures"] = True
        row["seen"] = verdict["picture"].get("seen")
    if said:
        row.update(model=row["level"], level=said, owner=True)
    return row


def shown(data: dict):
    """An event's verdict as a page or a phone reads it from the report.

    The stored verdict is the model's or a rule's and stays so. When the
    owner said what the level should have been, the answer's `level` is the
    owner's, `owner` is true and `model` is the level the verdict gave.
    """
    stored = data.get("verdict")
    said = owner.should_of(data)
    if not said:
        return stored
    found = dict(stored) if isinstance(stored, dict) else {"reason": None, "by": None}
    found.update(model=found.get("level"), level=said, owner=True)
    return found


def basis_of(data: dict, notes: dict, dark=None, around=None) -> str:
    """The fingerprint a verdict for this event.json would carry today."""
    found = facts(data, dark, around)
    return basis(found, notes_for(notes, found["camera"] or ""))


def current(data: dict, notes: dict, dark=None, around=None, pictures=False) -> bool:
    """Does the stored verdict still rest on today's report, shapes and notes?

    With `pictures`, a notable or concern text verdict that never had its
    second look, or whose second look the model did not answer, is not.
    """
    stored = data.get("verdict")
    if not isinstance(stored, dict) or stored.get("level") not in LEVELS:
        return False
    if stored.get("basis") != basis_of(data, notes, dark, around):
        return False
    if pictures and (stored.get("by") or "").startswith("model"):
        first = (stored.get("text") or stored).get("level")
        looked = stored.get("picture")
        if first in SECOND_LOOK and (looked is None or looked.get("retry")):
            return False
    return True


def feedback(data: dict, right, note, should=None) -> dict:
    """The owner's "was this right?" for an event, and with "wrong" what the
    level should have been (`should`).

    The stored verdict is not touched. `about` keeps what that verdict was
    about, so the correction still says what it corrected after the event
    is judged again.
    """
    if right is not None and not isinstance(right, bool):
        raise ValueError("right must be true, false or null")
    if should is not None and should not in LEVELS:
        raise ValueError("should must be none, notable or concern")
    if should is not None and right is not False:
        raise ValueError('should goes with "right": false')
    if note is None:
        note = ""
    if not isinstance(note, str):
        raise ValueError("note must be text")
    note = " ".join("".join(c if c.isprintable() else " " for c in note).split())
    if len(note) > MAX_FEEDBACK:
        raise ValueError(f"A note may have at most {MAX_FEEDBACK} characters")
    stored = data.get("verdict") or {}
    found = {
        "right": right,
        "note": note,
        "at": _stamp(),
        "level": stored.get("level"),
        "verdict_at": stored.get("at"),
    }
    if should is not None:
        found.update(should=should, about=owner.about(data))
    return found
