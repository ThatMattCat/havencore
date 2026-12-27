"""
Camera MCP server: read-only questions about what the house cameras recorded.

Six tools over the camera worker (``camera`` in compose, ``haven_camera.live``):

  camera_recent_events   who and what was seen lately, newest first
  camera_event_details   everything the worker's report says about one event
  camera_activity_now    is an event open right now, and what just ended
  camera_look_at_event   ask the vision model about an event's stored pictures
  camera_watch_event     ask the vision model about an event's video
  camera_look_now        ask the vision model about a live picture

The worker owns the data. This module only sends it GET requests: it starts
no recording, stores no correction, deletes nothing and judges nothing again.
The two picture tools ask the vision-capable chat model
(``VISION_API_BASE``) one question with at most two pictures, and
``camera_watch_event`` one with a small copy of the event's video.

Every result is plain text for a voice assistant: short sentences, the
home's local time, no tables, emojis or symbols. A problem is a sentence
too (worker away, unknown camera, no such event), never a stack trace.

What a caller guesses is settled here and not left to the tool
descriptions: camera names ("front door", "back left", "driveway"),
people's names, event ids, time words and out-of-range numbers.

Names of people come only from the worker's event reports. The vision
prompts forbid naming anybody from a picture.

Nothing from an event (names, sentences, pictures) is written to the log.
"""

import asyncio
import base64
import difflib
import os
import re
import sys
import traceback
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from zoneinfo import ZoneInfo

import aiohttp
from pydantic import Field, WrapValidator

from mcp.server import MCPServer

from selene_agent.utils import config
from selene_agent.utils.logger import get_logger

logger = get_logger('loki')


# The same address the agent's dashboard relay uses (api/camera_events.py).
CAMERA_URL = os.getenv("CAMERA_WORKER_URL", "http://camera:6020").rstrip("/")
HTTP_TIMEOUT_SEC = float(os.getenv("CAMERA_TOOLS_HTTP_TIMEOUT_SEC", "10"))
VISION_TIMEOUT_SEC = float(os.getenv("CAMERA_TOOLS_VISION_TIMEOUT_SEC", "90"))
# Making the small copy of a long video. With the model's time after it, a
# call has to end within the agent's MCP_TOOL_TIMEOUT_SECONDS (120).
CLIP_TIMEOUT_SEC = float(os.getenv("CAMERA_TOOLS_CLIP_TIMEOUT_SEC", "40"))
WATCH_BUDGET_SEC = 110.0

DEFAULT_HOURS, MAX_HOURS = 24.0, 24.0 * 31
DEFAULT_LIMIT, MAX_LIMIT = 10, 25
DEFAULT_MINUTES, MAX_MINUTES = 5.0, 60.0
# The worker gives at most this many rows a page; a question reads a few pages.
PAGE, MAX_PAGES = 500, 6
# A list longer than this drops verdict sentences, never events.
LIST_BUDGET = 1400
# The chat model takes two pictures a prompt.
MAX_PICTURES = 2
MAX_SUBJECTS = 8
MAX_MOVES = 6
MAX_CANDIDATES = 5
SPECIES_TIMEOUT_SEC = 8.0

EVENT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}$")
PENDING = ("recording", "recorded")
KINDS = ("person", "vehicle", "animal")
LEVELS = ("none", "notable", "concern")
LEVEL_WORDS = {"none": "No concern", "notable": "Notable", "concern": "Concern", "unknown": "No verdict"}

# The worker's own words for places (haven_camera/zones.py and index.py),
# copied because its package is not in this image. A row names the most
# telling places (TAG_WEIGHT), in the order a visit usually has them (TAG_ORDER).
TAG_WEIGHT = ("at_door", "went_in", "came_out", "crossed_onto", "crossed_off", "on_driveway",
              "on_property", "came_into_view", "went_out_of_view", "on_street", "in_other")
TAG_ORDER = ("crossed_onto", "came_into_view", "on_driveway", "on_property", "at_door", "went_in",
             "came_out", "went_out_of_view", "crossed_off", "on_street", "in_other")
PLACE_WORDS = {
    "at_door": "at the door",
    "on_property": "on the property",
    "on_driveway": "on the driveway",
    "on_street": "on the street",
    "in_other": "in a marked area",
    "crossed_onto": "came onto the property",
    "crossed_off": "left the property",
    "went_in": "went into the house",
    "came_out": "came out of the house",
    "came_into_view": "came into view from elsewhere on the property",
    "went_out_of_view": "went out of view to elsewhere on the property",
}
STAY_WORDS = {
    "property": "on the property",
    "street": "on the street",
    "driveway": "on the driveway",
    "door": "at the door",
}
CROSSED = {
    "boundary": {"onto": "crossed onto the property over", "off": "left the property over"},
    "doorway": {"onto": "went into the house through", "off": "came out of the house through"},
    "passage": {"onto": "came into view from", "off": "went out of view towards"},
}

NEVER_IDENTIFY = (
    "Never identify or name a person from a picture, and never guess who someone is "
    "from how they look. A name may be used only when a report given with the pictures "
    "states it, and then only as that report's finding."
)
VISION_SYSTEM = (
    "You look at pictures from a home's security cameras and tell the home's owner what "
    "they show. " + NEVER_IDENTIFY + " Describe people only by what is visible: clothing, "
    "what they carry and what they do. Say so plainly when the pictures do not show what "
    "is asked. Do not guess at anyone's intent. Answer in at most three short plain "
    "sentences, with no lists, no emojis and no special characters."
)
WATCH_SYSTEM = (
    "You watch a video from a home's security camera and tell the home's owner what happens "
    "in it. " + NEVER_IDENTIFY.replace("from a picture", "from the video").replace("with the pictures", "with the video")
    + " Describe people only by what is visible: clothing, what they carry and what they do, "
    "in the order it happens. The video is a sample of a few dozen moments, so something quick "
    "may be missing: say so plainly when it does not show what is asked. Do not guess at "
    "anyone's intent. Answer in at most five short plain sentences, with no lists, no emojis "
    "and no special characters."
)
DEFAULT_WATCH_QUESTION = (
    "What do the people, animals and vehicles do in this video, from start to end?"
)
DEFAULT_EVENT_QUESTION = (
    "What do the pictures show of the people, animals and vehicles in this event?"
)
DEFAULT_LIVE_QUESTION = (
    "What is in view right now? Mention people, animals, vehicles, parcels and anything "
    "that looks out of place."
)
NAME_NOTE = (
    "A name only exists after an event has closed and been analysed, which takes a "
    "minute or two, so an open or just closed event is not yet identified."
)


class WorkerDown(Exception):
    """The camera worker did not answer."""


class WorkerSaid(Exception):
    """The camera worker answered with an error."""

    def __init__(self, status: int, detail: str = ""):
        super().__init__(f"HTTP {status}")
        self.status = status
        self.detail = detail


class VisionDown(Exception):
    """The vision model could not be asked, or gave nothing."""


# ---- lenient parameters ------------------------------------------------------
# A value the model got slightly wrong is read as it was meant, or dropped for
# the default. None of these changes the generated schema.
def _text(value: Any, handler: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        return ", ".join(str(v) for v in value)
    return str(value)


_UNITS = {
    "hours": (("min", 1 / 60), ("sec", 1 / 3600), ("week", 168.0), ("day", 24.0)),
    "minutes": (("sec", 1 / 60), ("hour", 60.0), ("hr", 60.0), ("day", 1440.0)),
    "count": (),
}


def read_number(value: Any, unit: str = "count") -> Optional[float]:
    """A number from whatever was sent: 24, "24", "2 days", "half an hour". None when there is none."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if value == value and abs(value) != float("inf") else None
    text = str(value).lower()
    found = re.search(r"\d+(?:\.\d+)?", text)
    if found:
        number = float(found.group())
    elif "half" in text:
        number = 0.5
    elif re.search(r"\b(a|an|one)\b", text):
        number = 1.0
    else:
        return None
    for word, times in _UNITS.get(unit, ()):
        if word in text:
            return number * times
    return number


def _number(unit: str):
    def read(value: Any, handler: Any) -> Any:
        number = read_number(value, unit)
        if number is None:
            return None
        return int(round(number)) if unit == "count" else number
    return read


def _flag(value: Any, handler: Any) -> Any:
    if value is None:
        return None
    if isinstance(value, str):
        return value.strip().lower() in ("1", "true", "yes", "y", "on", "all", "include")
    return bool(value)


TEXT = WrapValidator(_text)
HOURS = WrapValidator(_number("hours"))
MINUTES = WrapValidator(_number("minutes"))
COUNT = WrapValidator(_number("count"))
FLAG = WrapValidator(_flag)


def clamp(value: Optional[float], default: float, low: float, high: float) -> float:
    """Out of range is brought into range, never refused."""
    if value is None or value <= 0:
        return default
    return max(low, min(high, value))


# ---- words -------------------------------------------------------------------
_QUOTES = str.maketrans({"\u201c": "", "\u201d": "", "\u2018": "'", "\u2019": "'", "\u2014": ", ", "\u2013": "-"})
_KEPT = set(" .,;:!?'()-/%+&")


def plain(text: Any) -> str:
    """Text as a voice can say it: no quotation marks, symbols or emojis."""
    text = str(text or "").translate(_QUOTES)
    text = "".join(c if c.isalnum() or c in _KEPT else " " for c in text)
    return re.sub(r"\s+([.,;:!?])", r"\1", " ".join(text.split()))


def sentence(text: Any) -> str:
    """`plain`, ending in a full stop."""
    text = plain(text).rstrip(" ,;:")
    return text if not text or text[-1] in ".!?" else text + "."


def count(n: int, one: str, many: str = "") -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def listed(words: List[str]) -> str:
    words = [w for w in words if w]
    if len(words) < 3:
        return " and ".join(words)
    return ", ".join(words[:-1]) + " and " + words[-1]


def span(seconds: float) -> str:
    """A length of time in words."""
    if seconds < 1:
        return "under a second"
    seconds = int(round(seconds))
    if seconds < 60:
        return count(seconds, "second")
    minutes, rest = divmod(seconds, 60)
    if minutes < 60:
        return count(minutes, "minute") + (f" {count(rest, 'second')}" if rest and minutes < 10 else "")
    hours, rest = divmod(minutes, 60)
    if hours < 48:
        return count(hours, "hour") + (f" {count(rest, 'minute')}" if rest else "")
    return count(round(hours / 24), "day")


def the_last(seconds: float) -> str:
    """"in the last 24 hours", "in the last hour"."""
    words = span(seconds)
    return f"in the last {words[2:] if words.startswith('1 ') else words}"


def home_tz() -> ZoneInfo:
    """The house's time zone, as the rest of the agent reads it."""
    name = (config.CURRENT_TIMEZONE or os.getenv("TZ") or "UTC").strip() or "UTC"
    try:
        return ZoneInfo(name)
    except Exception:
        return ZoneInfo("UTC")


def clock(when: datetime) -> str:
    """4:50 PM"""
    return f"{when.hour % 12 or 12}:{when.minute:02d} {'AM' if when.hour < 12 else 'PM'}"


def day_words(when: datetime, now: datetime) -> str:
    """today, yesterday, or Friday December 25."""
    days = (now.date() - when.date()).days
    if days == 0:
        return "today"
    if days == 1:
        return "yesterday"
    return f"{when.strftime('%A %B')} {when.day}"


def moment(when: datetime, now: datetime) -> str:
    return f"{day_words(when, now)} at {clock(when)}"


# ---- what was asked ------------------------------------------------------------
_ALL_CAMERAS = {"", "all", "any", "every", "everywhere", "anywhere", "both", "house", "home", "outside"}
_FILLER = {"the", "a", "an", "my", "our", "camera", "cameras", "cam", "cams", "view", "feed", "at",
           "on", "in", "of", "by", "near", "side", "area", "and", "outside", "all", "any", "every"}


def _tokens(text: Any) -> List[str]:
    return [t for t in re.split(r"[^a-z0-9]+", str(text or "").lower()) if t]


def _alike(asked: str, own: str) -> bool:
    """"back" and "yard" are in "backyard", "drive" begins "driveway"."""
    if asked == own:
        return True
    if len(asked) >= 3 and asked in own:
        return True
    return len(own) >= 3 and asked.startswith(own)


def _nearly(asked: str, own: str) -> bool:
    """A slip of spelling in a word long enough to tell: "gardn", "bakyard"."""
    return min(len(asked), len(own)) >= 4 and difflib.SequenceMatcher(None, asked, own).ratio() >= 0.8


def _score(asked: List[str], text: str, alike=_alike) -> int:
    own = [t for t in _tokens(text) if t not in _FILLER]
    return sum(1 for word in asked if any(alike(word, t) for t in own))


def match_cameras(query: Any, cameras: List[dict], places: Optional[Dict[str, str]] = None) -> List[dict]:
    """The cameras a loosely worded name stands for: all for "", [] when none fits.

    "front door" is the camera called front, "backyard" is both backyard
    cameras, "back left" only the left one. `places` maps a camera id to the
    names of its drawn areas and lines, for "driveway" or "porch".
    """
    words = _tokens(query)
    text = " ".join(words)
    if not cameras or text in _ALL_CAMERAS:
        return list(cameras)
    for cam in cameras:
        if text in (" ".join(_tokens(cam["id"])), " ".join(_tokens(cam.get("name")))):
            return [cam]
    asked = [w for w in words if w not in _FILLER]
    if not asked:
        return list(cameras)
    for source, alike in (("names", _alike), ("places", _alike), ("names", _nearly)):
        if source == "places" and not places:
            continue
        scores = [
            _score(asked, f"{cam['id']} {cam.get('name') or ''}" if source == "names" else places.get(cam["id"], ""), alike)
            for cam in cameras
        ]
        if max(scores):
            return [cam for cam, score in zip(cameras, scores) if score == max(scores)]
    return []


_UNKNOWN_PEOPLE = ("unknown", "unidentified", "stranger", "unrecognised", "unrecognized", "unfamiliar",
                   "not recognised", "not recognized", "not known", "nobody known", "anonymous", "unnamed")


def asks_unknown(who: Any) -> bool:
    text = " ".join(_tokens(who))
    return any(word in text for word in _UNKNOWN_PEOPLE)


def match_people(query: Any, people: List[str]) -> List[str]:
    """The enrolled names a loosely given name stands for. [] when none is close."""
    text = " ".join(_tokens(query))
    if not text:
        return []
    lowered = {" ".join(_tokens(name)): name for name in people}
    if text in lowered:
        return [lowered[text]]
    asked = [w for w in text.split() if w not in ("the", "mr", "mrs", "ms", "miss", "dr")]
    found = [name for low, name in lowered.items() if any(word in low.split() for word in asked)]
    if not found:
        found = [name for low, name in lowered.items() if any(len(w) >= 3 and w in low for w in asked)]
    if not found:
        # Close in spelling. Short first names need a strict limit.
        words = {word: name for low, name in lowered.items() for word in [low, *low.split()]}
        for word in [text, *asked]:
            for close in difflib.get_close_matches(word, list(words), n=3, cutoff=0.75):
                if words[close] not in found:
                    found.append(words[close])
    return found


_KIND_WORDS = {
    "person": ("person", "people", "human", "someone", "somebody", "anyone", "anybody", "visitor",
               "man", "woman", "men", "women", "child", "kid", "guest", "stranger", "pedestrian"),
    "vehicle": ("vehicle", "car", "truck", "van", "suv", "bus", "motorcycle", "motorbike", "bike",
                "bicycle", "delivery", "traffic"),
    "animal": ("animal", "pet", "dog", "cat", "bird", "wildlife", "critter", "raccoon", "racoon",
               "squirrel", "deer", "coyote", "fox", "rabbit", "possum", "opossum", "skunk", "bear"),
}


def read_kind(value: Any) -> Optional[str]:
    """person, vehicle or animal from "people", "a car", "dog". None when it names none."""
    for word in _tokens(value):
        single = word[:-1] if word.endswith("s") and len(word) > 3 else word
        for kind, words in _KIND_WORDS.items():
            if word in words or single in words:
                return kind
    return None


def read_levels(value: Any) -> Optional[List[str]]:
    """The verdict levels asked for: [] for any, None when the word means nothing here."""
    text = " ".join(_tokens(value))
    if text in ("", "any", "all", "every", "everything"):
        return []
    if text in ("none", "no", "ok", "okay", "fine", "normal", "routine", "nothing", "low") or "no concern" in text:
        return ["none"]
    if any(word in text for word in ("flag", "important", "attention", "worth", "anything", "problem")):
        return ["notable", "concern"]
    if any(word in text for word in ("notable", "notabl", "noteworthy", "interesting", "unusual", "medium")):
        return ["notable"]
    if any(word in text for word in ("concern", "alert", "alarm", "suspicious", "danger", "threat", "serious",
                                     "worry", "worrying", "urgent", "high")):
        return ["concern"]
    return None


_WEEKDAYS = ("monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday")
_MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december")
_PARTS = {"morning": (5, 12), "afternoon": (12, 17), "evening": (17, 22), "night": (21, 30)}


def read_when(value: Any, now: datetime) -> Optional[Tuple[datetime, datetime, str]]:
    """(from, to, words) for "today", "yesterday", "last night", "this morning",
    "friday evening", "2026-12-25", "december 25", "3 days ago", "the last 2 hours".
    None when nothing is understood, or it has not begun yet. `now` is the home's local time."""
    text = " ".join(str(value or "").lower().replace(",", " ").split())
    if not text:
        return None
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    if re.search(r"\b(last night|overnight)\b", text):
        return midnight - timedelta(hours=6), min(now, midnight + timedelta(hours=6)), "last night (6 PM to 6 AM)"
    if "tonight" in text:
        start = midnight + timedelta(hours=18) if now.hour >= 6 else midnight - timedelta(hours=6)
        return (start, now, "tonight (since 6 PM)") if start < now else None
    day = None
    found = re.search(r"\b(\d+)\s+days?\s+ago\b", text)
    if "day before yesterday" in text:
        day = midnight - timedelta(days=2)
    elif "yesterday" in text:
        day = midnight - timedelta(days=1)
    elif "today" in text or re.search(r"\bthis (morning|afternoon|evening)\b", text):
        day = midnight
    elif found:
        day = midnight - timedelta(days=min(int(found.group(1)), 366))
    if day is None:
        for index, name in enumerate(_WEEKDAYS):
            if re.search(rf"\b({name}|{name[:3]})\b", text):
                back = (now.weekday() - index) % 7
                day = midnight - timedelta(days=back or (7 if "last" in text else 0))
                break
    if day is None:
        day = _date(text, midnight)
    part = next((name for name in _PARTS if name in text), None)
    if day is None:
        if part:
            day = midnight
        else:
            # "the last 2 hours", "past week", "30 minutes".
            hours = 168.0 if re.search(r"\b(this|past|last)\s+week\b", text) else read_number(text, "hours")
            if hours is None or not re.search(r"\d|week|hour|minute|day", text):
                return None
            hours = clamp(hours, DEFAULT_HOURS, 1 / 60, MAX_HOURS)
            return now - timedelta(hours=hours), now, the_last(hours * 3600)
    start, end = (day + timedelta(hours=_PARTS[part][0]), day + timedelta(hours=_PARTS[part][1])) if part else (
        day, day + timedelta(days=1))
    if start >= now:
        return None
    words = day_words(day, now)
    words = words if words in ("today", "yesterday") else f"on {words}"
    if part:
        words = ("tonight" if part == "night" else f"this {part}") if words == "today" else f"{words} {part}"
    return start, min(end, now), words


def _date(text: str, midnight: datetime) -> Optional[datetime]:
    """A calendar day named in `text`: 2026-12-25, 12/25, december 25, 25 december."""
    def made(year, month, day):
        try:
            found = midnight.replace(year=year, month=month, day=day)
        except ValueError:
            return None
        # A day without a year is the last one that has been.
        return found.replace(year=year - 1) if found > midnight and year == midnight.year else found

    found = re.search(r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", text)
    if found:
        try:
            return midnight.replace(year=int(found.group(1)), month=int(found.group(2)), day=int(found.group(3)))
        except ValueError:
            return None
    found = re.search(r"\b(\d{1,2})/(\d{1,2})\b", text)
    if found:
        return made(midnight.year, int(found.group(1)), int(found.group(2)))
    names = "|".join(f"{m}|{m[:3]}" for m in _MONTHS)
    found = re.search(rf"\b({names})[a-z]*\.?\s+(\d{{1,2}})\b", text) or re.search(
        rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({names})", text)
    if found:
        one, two = found.groups()
        month, number = (one, two) if one[0].isalpha() else (two, one)
        index = next(i for i, m in enumerate(_MONTHS) if m.startswith(month[:3]))
        return made(midnight.year, index + 1, int(number))
    return None


# ---- what an event row says ----------------------------------------------------
def started(row: dict) -> Optional[datetime]:
    """When the sensors tripped, as an aware time."""
    try:
        when = datetime.fromisoformat(str(row.get("started_at")))
        return when if when.tzinfo else when.replace(tzinfo=timezone.utc)
    except ValueError:
        pass
    try:
        # The id is the home's own clock.
        return datetime.strptime(str(row.get("id"))[:15], "%Y%m%d-%H%M%S").replace(tzinfo=home_tz())
    except ValueError:
        return None


def ended(row: dict) -> Optional[datetime]:
    """When the recording stopped. `duration_ms` counts the lead-in before the trigger too."""
    when = started(row)
    if when is None:
        return None
    return when + timedelta(milliseconds=max(0, (row.get("duration_ms") or 0) - (row.get("pre_roll_ms") or 0)))


def short_id(event_id: str) -> str:
    """20261226-165054-front as 1226-165054: enough to find it again."""
    return f"{event_id[4:8]}-{event_id[9:15]}"


def shown_ids(rows: List[dict]) -> Dict[str, str]:
    """The id to print for each row: short, or whole where two rows share the short one."""
    seen: Dict[str, int] = {}
    for row in rows:
        seen[short_id(row["id"])] = seen.get(short_id(row["id"]), 0) + 1
    return {row["id"]: short_id(row["id"]) if seen[short_id(row["id"])] == 1 else row["id"] for row in rows}


def kinds_of(row: dict) -> Dict[str, int]:
    found = row.get("kinds") or row.get("clear_labels")
    if found is None:
        found = row.get("labels") or {}
    return {kind: int(found.get(kind) or 0) for kind in KINDS}


def level_of(row: dict) -> str:
    if row.get("state") in PENDING:
        return ""
    verdict = row.get("verdict")
    return (verdict.get("level") if isinstance(verdict, dict) else None) or "unknown"


def camera_name(camera: Any, cameras: List[dict]) -> str:
    for cam in cameras:
        if cam["id"] == camera:
            return plain(cam.get("name") or camera)
    return plain(str(camera or "an unlisted camera").replace("_", " "))


def sensor_words(row: dict) -> str:
    """"the person and vehicle sensors": what tripped, motion only when nothing else did."""
    kinds = []
    for sensor in ((row.get("trigger") or {}).get("sensors") or []):
        kind = sensor.get("kind")
        if kind and kind not in kinds:
            kinds.append(kind)
    if not kinds:
        kinds = [kind for kind, n in (row.get("labels") or {}).items() if n]
    named = [kind for kind in KINDS if kind in kinds]
    if named:
        return f"the {listed(named)} sensor{'' if len(named) == 1 else 's'}"
    if "rule" in kinds:
        return "one of the camera's own line or zone rules"
    return "the motion sensor" if kinds else ""


def who_what(row: dict, species: Optional[List[str]] = None, vehicles: bool = False) -> str:
    """Who and what a row holds: names, unidentified people, animals, vehicles.

    Vehicles are counted when nothing else moved, or with `vehicles`: beside
    a person or an animal they are mostly the street's traffic.
    """
    if row.get("state") in PENDING:
        tripped = sensor_words(row)
        return f"opened by {tripped}" if tripped else "just opened"
    kinds = kinds_of(row)
    names = [plain(name) for name in row.get("names") or []]
    carried = [plain(name) for name in row.get("carried") or [] if plain(name) not in names]
    whos = row.get("whos") or []
    parts = list(names)
    parts += [f"probably {name} (name carried from a linked event)" for name in carried]
    unnamed = kinds["person"] - len(names) - len(carried)
    if unnamed <= 0 and ("unknown" in whos or "noface" in whos):
        unnamed = 1
    if unnamed > 0:
        # "unknown" is a face that was seen and matched no one enrolled.
        seen = " (a face matched no one)" if "unknown" in whos else ""
        parts.append(("an unidentified person" if unnamed == 1 else f"{unnamed} unidentified people") + seen)
    if kinds["animal"]:
        named = [plain(word) for word in species or [] if word]
        rest = kinds["animal"] - len(named)
        for word in dict.fromkeys(named):
            parts.append(f"a {word}" if named.count(word) == 1 else f"{named.count(word)} {word}s")
        if rest > 0:
            parts.append("an animal" if rest == 1 else f"{rest} animals")
    if kinds["vehicle"] and (vehicles or not parts):
        parts.append("a vehicle" if kinds["vehicle"] == 1 else f"{kinds['vehicle']} vehicles")
    if not parts:
        return "nothing moving" if row.get("state") in ("empty", "analysed") else "not analysed"
    return listed(parts)


def place_words(row: dict, most: int = 2) -> str:
    tags = (row.get("zones") or {}).get("tags") or []
    told = [tag for tag in TAG_WEIGHT if tag in tags][:most]
    return ", ".join(PLACE_WORDS[tag] for tag in TAG_ORDER if tag in told)


def verdict_words(row: dict, with_sentence: bool = True) -> str:
    """"No concern: <the verdict's sentence>", or what the event is doing."""
    state = row.get("state")
    if state == "recording":
        return "Recording now, not yet identified."
    if state == "recorded":
        return "Being analysed, not yet identified."
    verdict = row.get("verdict") if isinstance(row.get("verdict"), dict) else {}
    level = level_of(row)
    words = LEVEL_WORDS.get(level, "No verdict")
    if verdict.get("owner"):
        words += ", the owner's own answer"
    reason = sentence(verdict.get("reason"))
    if not reason and state == "analysis_failed":
        reason = "The analysis failed."
    if not with_sentence or not reason:
        return words + "."
    return f"{words}: {reason}"


def row_line(row: dict, cameras: List[dict], tz, ids: Dict[str, str], species=None,
             with_sentence: bool = True, vehicles: bool = False) -> str:
    when = started(row)
    at = clock(when.astimezone(tz)) if when else "time unknown"
    text = f"{at}, {camera_name(row.get('camera'), cameras)}: {who_what(row, species, vehicles)}"
    where = place_words(row)
    if where:
        text += f", {where}"
    return f"{text}. {verdict_words(row, with_sentence)} Id {ids.get(row['id'], row['id'])}."


def by_day(rows: List[dict], lines: List[str], tz, now: datetime) -> List[str]:
    """The rows' lines under a heading for each day."""
    out, last = [], None
    for row, line in zip(rows, lines):
        when = started(row)
        day = day_words(when.astimezone(tz), now) if when else "unknown day"
        if day != last:
            out.append(f"{day[0].upper()}{day[1:]}:")
            last = day
        out.append(line)
    return out


# ---- what an event's report says -----------------------------------------------
def moving(data: dict) -> Tuple[List[dict], int]:
    """(the subjects that moved, how many things did not). Tracks for old reports."""
    analysis = data.get("analysis") or {}
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks") or []
    kept = [row for row in rows if not row.get("static") and not row.get("ignored")]
    order = {"person": 0, "animal": 1, "vehicle": 2}
    kept.sort(key=lambda row: (order.get(row.get("label"), 3), row.get("start") or 0))
    return kept, len(rows) - len(kept)


def person_words(subject: dict) -> str:
    """How a person is named, and where that name comes from."""
    said = (subject.get("corrected") or {}).get("identity") or {}
    name = subject.get("name") if subject.get("face_result") == "recognised" else None
    carried = (subject.get("carried") or {}).get("name")
    result = subject.get("face_result")
    if name and said.get("said") == "is" and said.get("name") == name:
        words = (f"{plain(name)}, set by the owner's correction" if said.get("was")
                 else f"{plain(name)}, recognised by face and confirmed by the owner")
    elif name:
        words = f"{plain(name)}, recognised by face"
    elif carried:
        words = (f"probably {plain(carried)}: that name is carried over from a linked event, "
                 "this person's own face was not matched here")
    elif subject.get("faces") and result in ("unknown_person", "no_match", "unknown"):
        words = "not identified: a face was seen and matched no one enrolled"
    elif result == "service_unavailable":
        words = "not identified: the face check was unavailable"
    else:
        words = "not identified: no usable face"
    if said.get("said") == "not" and said.get("name"):
        words += f"; the owner said this is not {plain(said['name'])}"
    return words


def species_words(subject: dict) -> str:
    species = subject.get("species") or {}
    name = species.get("name")
    if species.get("source") == "owner":
        if name:
            return f"{plain(name)}, named by the owner"
        return "species not settled" + (f", the owner said it is not a {plain(species['not'])}" if species.get("not") else "")
    if name:
        return f"{plain(name)}, {species.get('sure') or 'low'} confidence"
    guess = species.get("detector") or subject.get("type")
    return "species not settled" + (f", the detector guessed {plain(guess)}" if guess else "")


def species_of(data: dict) -> List[str]:
    """The settled species of the animals that moved, for a list row."""
    found = []
    for subject in moving(data)[0]:
        name = (subject.get("species") or {}).get("name")
        if subject.get("label") == "animal" and name:
            found.append(str(name))
    return found


def moves_words(subject: dict, began: Optional[datetime], tz) -> str:
    """Where a subject went: stays in drawn areas and crossings of drawn lines, in order."""
    tagged = subject.get("zones") or {}

    def at(ms):
        return f" at {clock((began + timedelta(milliseconds=ms)).astimezone(tz))}" if began else ""

    moves = []
    for stay in tagged.get("stays") or []:
        if stay.get("kind") == "ignore":
            continue
        where = STAY_WORDS.get(stay.get("kind"), "in a marked area")
        name = plain(stay.get("name"))
        moves.append((stay.get("from") or 0, 1, f"{where}{f' ({name})' if name else ''} for {span((stay.get('ms') or 0) / 1000)}"))
    for crossing in tagged.get("crossings") or []:
        kind = crossing.get("kind") if crossing.get("kind") in CROSSED else "boundary"
        told = CROSSED[kind]["onto" if crossing.get("direction") == "onto" else "off"]
        text = f"{told} {plain(crossing.get('name'))}{at(crossing.get('t') or 0)}"
        if crossing.get("inferred"):
            text += " (inferred, not seen)"
        moves.append((crossing.get("t") or 0, 0, text))
    if not moves:
        return "stayed outside every drawn area" if "outside" in (tagged.get("tags") or []) else ""
    words = [text for _, _, text in sorted(moves, key=lambda m: m[:2])]
    if len(words) > MAX_MOVES:
        words = words[:MAX_MOVES] + [f"and {len(words) - MAX_MOVES} more moves"]
    return ", then ".join(words)


def link_words(subject: dict) -> str:
    words = []
    for key, told in (("continues_from", "continues from"), ("continues_in", "continues in")):
        link = subject.get(key) or {}
        if link.get("event"):
            gap = f", {span((link.get('gap_ms') or 0) / 1000)} apart" if link.get("gap_ms") is not None else ""
            words.append(f"{told} event {short_id(str(link['event']))}{gap}")
    return " and ".join(words)


def subject_line(subject: dict, began: Optional[datetime], tz) -> str:
    label = subject.get("label") or "object"
    if label == "person":
        head = f"Person, {person_words(subject)}"
    elif label == "animal":
        head = f"Animal, {species_words(subject)}"
    elif label == "vehicle":
        head = "Vehicle" + (f" ({plain(subject['type'])})" if subject.get("type") else "")
    else:
        head = "Something the owner said is not an animal"
    if "start" in subject and "end" in subject:
        head += f". In view {span((subject['end'] - subject['start']) / 1000)}"
    parts = [head]
    where = moves_words(subject, began, tz)
    if where:
        parts.append(where[0].upper() + where[1:])
    link = link_words(subject)
    if link:
        parts.append(f"This {label} {link}")
    return ". ".join(parts) + "."


def verdict_detail(data: dict) -> List[str]:
    state = data.get("state")
    if state == "recording":
        return ["Still recording. " + NAME_NOTE]
    if state == "recorded":
        return ["Recorded and waiting to be analysed. " + NAME_NOTE]
    verdict = data.get("verdict") if isinstance(data.get("verdict"), dict) else {}
    level = verdict.get("level") or "unknown"
    if not verdict:
        return ["No verdict." + (" The analysis failed." if state == "analysis_failed" else "")]
    out = []
    if verdict.get("owner"):
        was = LEVEL_WORDS.get(verdict.get("model") or "unknown", "No verdict").lower()
        out.append(f"Verdict: {LEVEL_WORDS.get(level, 'No verdict').lower()}, set by the owner. The verdict itself had said {was}.")
    else:
        out.append(f"Verdict: {LEVEL_WORDS.get(level, 'No verdict').lower()}.")
    reason = sentence(verdict.get("reason"))
    if reason:
        out.append(f"Reason: {reason}")
    by = str(verdict.get("by") or "")
    looked = verdict.get("stands") == "picture" or verdict.get("pictures")
    if by.startswith("rule"):
        out.append("Decided by a fixed rule, without the chat model and without pictures.")
    elif looked:
        seen = sentence((verdict.get("picture") or {}).get("seen") or verdict.get("seen"))
        out.append("Decided by the chat model, which also checked pictures of the event."
                   + (f" In them it saw: {seen}" if seen else ""))
    elif by.startswith("model"):
        out.append("Decided by the chat model from the event's facts. Pictures were not checked.")
    return out


def owner_words(data: dict) -> List[str]:
    """What the owner said about the verdict and corrected on the event."""
    out = []
    said = data.get("feedback") if isinstance(data.get("feedback"), dict) else {}
    if said.get("right") is True:
        out.append("The owner marked the verdict as right.")
    elif said.get("right") is False:
        out.append(f"The owner said the verdict was wrong and should have been {said['should']}."
                   if said.get("should") in LEVELS else "The owner marked the verdict as wrong.")
    if said.get("note"):
        out.append(f"The owner's note: {sentence(said['note'])}")
    what = sorted({str(entry.get("what")) for entry in data.get("corrections") or [] if entry.get("what")})
    told = {"identity": "who a person is", "species": "what an animal is"}
    if what:
        out.append(f"The owner corrected {listed([told.get(w, w) for w in what])} on this event.")
    return out


def describe_event(data: dict, cameras: List[dict], tz, now: datetime) -> str:
    """One event's report in sentences: when, how long, who, where, the verdict, the owner."""
    when = started(data)
    name = camera_name(data.get("camera"), cameras)
    head = f"Event {short_id(str(data.get('id')))} on {name}"
    if when:
        head += f", {moment(when.astimezone(tz), now)}"
    lines = [head + "."]
    lead = (data.get("pre_roll_ms") or 0) / 1000
    length = (data.get("duration_ms") or 0) / 1000
    if length and data.get("state") != "recording":
        lines.append(f"The recording is {span(length)} long"
                     + (f", {span(lead)} of it from before the trigger." if lead else "."))
    tripped = sensor_words(data)
    if tripped:
        lines.append(f"Opened by {tripped}.")
    lines += verdict_detail(data)
    began = when - timedelta(milliseconds=data.get("pre_roll_ms") or 0) if when else None
    subjects, still = moving(data)
    if data.get("state") in PENDING:
        pass
    elif subjects:
        # A vehicle that touched no drawn area or line is the street's traffic.
        passing = [s for s in subjects if s.get("label") == "vehicle"
                   and not (s.get("zones") or {}).get("stays") and not (s.get("zones") or {}).get("crossings")]
        told = [s for s in subjects if s not in passing]
        lines.append(f"{count(len(subjects), 'subject')} moved:")
        lines += [subject_line(subject, began, tz) for subject in told[:MAX_SUBJECTS]]
        if len(told) > MAX_SUBJECTS:
            lines.append(f"And {len(told) - MAX_SUBJECTS} more.")
        if passing:
            lines.append(f"{count(len(passing), 'vehicle')} moved without entering a drawn area or crossing a line.")
    else:
        lines.append("Nothing moved.")
    if still and subjects:
        lines.append(f"{count(still, 'thing')} that never moved or sat in an ignored area "
                     f"{'is' if still == 1 else 'are'} left out.")
    lines += owner_words(data)
    return "\n".join(lines)


# ---- finding an event by what was given ----------------------------------------
_LATEST = ("latest", "last", "newest", "recent", "current", "previous", "now")


def read_id(text: Any) -> Tuple[str, str]:
    """(the digits of an id's date and time, whatever words came after them)."""
    raw = str(text or "").strip().lower()
    found = re.search(r"\d[\d\s:\-_/.]*", raw)
    if not found:
        return "", raw
    return re.sub(r"\D", "", found.group()), raw[found.end():].strip(" -_.,")


def find_events(digits: str, words: str, rows: List[dict]) -> Tuple[List[dict], List[dict]]:
    """(the rows an id's digits name, rows that are merely close), newest first.

    The digits are the end of an id's date and time: all 14, the short id's
    10 (MMDDHHMMSS), or fewer down to the time alone. Three or four digits
    are a time of day, hours and minutes.
    """
    def stamp(row):
        return row["id"][:8] + row["id"][9:15]

    size = len(digits)
    if size in (3, 4):
        hour, minute = int(digits[:-2]), digits[-2:]
        hours = {hour}
        if re.search(r"\bp\.?m\b", words) and hour < 12:
            hours = {hour + 12}
        elif re.search(r"\ba\.?m\b", words):
            hours = {hour % 12}
        elif hour <= 12:
            hours = {hour % 24, (hour + 12) % 24}
        return [row for row in rows if stamp(row)[8:12] in {f"{h:02d}{minute}" for h in hours}], []
    if size < 5:
        return [], []
    wanted = digits[-14:]
    exact = [row for row in rows if stamp(row).endswith(wanted)]
    if not exact:
        # Cut short: "1225-1304" is the month, day, hour and minute.
        exact = [row for row in rows if any(stamp(row).startswith(wanted, at) for at in (0, 2, 4, 6, 8))]
    if exact:
        return exact, []
    tails = {}
    for row in rows:
        tails.setdefault(stamp(row)[-min(size, 14):], row)
    close = difflib.get_close_matches(digits[-14:], list(tails), n=MAX_CANDIDATES, cutoff=0.8)
    return [], [tails[tail] for tail in close]


def day_of(digits: str, today: datetime) -> str:
    """The day (YYYYMMDD) an id's digits name, or '' when they name none."""
    if len(digits) >= 14:
        day = digits[-14:-6]
    elif len(digits) >= 10:
        day = f"{today.year}{digits[-10:-6]}"
        if day > today.strftime("%Y%m%d"):
            day = f"{today.year - 1}{digits[-10:-6]}"
    else:
        return ""
    try:
        datetime.strptime(day, "%Y%m%d")
    except ValueError:
        return ""
    return day


class CameraMCPServer:
    """The camera tools and the HTTP behind them.

    ``self.mcp`` is the configured mcp 2.0 ``MCPServer``. The decorated
    closures in ``_build_mcp`` are the MCP surface and hand over to the
    ``_tool`` methods, which return the text of an answer.
    """

    def __init__(self):
        self.mcp = self._build_mcp()

    # --- the worker: GET only ------------------------------------------

    async def _get(self, path: str, params: Optional[dict], picture: bool, timeout: float = HTTP_TIMEOUT_SEC):
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.get(f"{CAMERA_URL}{path}", params=params or None) as reply:
                    if reply.status >= 400:
                        try:
                            detail = str((await reply.json()).get("detail") or "")
                        except Exception:
                            detail = ""
                        raise WorkerSaid(reply.status, detail)
                    if picture:
                        return await reply.read(), dict(reply.headers)
                    return await reply.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            raise WorkerDown(type(error).__name__) from None

    async def _get_json(self, path: str, params: Optional[dict] = None) -> Any:
        return await self._get(path, params, False)

    async def _get_picture(self, path: str, params: Optional[dict] = None) -> Tuple[bytes, dict]:
        return await self._get(path, params, True)

    async def _get_clip(self, event: str) -> Tuple[bytes, dict]:
        """A small copy of an event's video, made by the worker for this question."""
        return await self._get(f"/events/{event}/watch.mp4", None, True, CLIP_TIMEOUT_SEC)

    def _now(self) -> datetime:
        return datetime.now(timezone.utc)

    # --- the vision model ----------------------------------------------

    async def _ask_vision(self, system: str, text: str, pictures: List[bytes],
                          video: Optional[bytes] = None, timeout: float = VISION_TIMEOUT_SEC) -> str:
        """One answer from the vision-capable chat model about at most two pictures, or one video."""
        base = (config.VISION_API_BASE or "").rstrip("/")
        if not base:
            raise VisionDown("no vision model is configured")
        content: List[Dict[str, Any]] = [{"type": "text", "text": text}]
        for picture in pictures[:MAX_PICTURES]:
            url = "data:image/jpeg;base64," + base64.b64encode(picture).decode()
            content.append({"type": "image_url", "image_url": {"url": url}})
        if video:
            url = "data:video/mp4;base64," + base64.b64encode(video).decode()
            content.append({"type": "video_url", "video_url": {"url": url}})
        body = {
            "model": config.VISION_SERVED_NAME,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
            "max_tokens": 700,
            "temperature": 0.2,
            "stream": False,
        }
        kwargs = config.vision_chat_template_kwargs()
        if kwargs:
            body["chat_template_kwargs"] = kwargs
        headers = {"Authorization": f"Bearer {config.VISION_API_KEY}"} if config.VISION_API_KEY else {}
        try:
            async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=timeout)) as session:
                async with session.post(f"{base}/chat/completions", json=body, headers=headers) as reply:
                    if reply.status >= 400:
                        raise VisionDown(f"the vision model answered HTTP {reply.status}")
                    data = await reply.json()
        except (aiohttp.ClientError, asyncio.TimeoutError) as error:
            raise VisionDown(f"the vision model could not be reached ({type(error).__name__})") from None
        try:
            answer = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise VisionDown("the vision model's reply could not be read") from None
        if not answer or not str(answer).strip():
            raise VisionDown("the vision model gave no answer")
        return str(answer)

    # --- reading the worker --------------------------------------------

    async def _cameras(self) -> List[dict]:
        found = await self._get_json("/cameras")
        return [cam for cam in (found.get("cameras") or []) if cam.get("id")]

    async def _places(self, cameras: List[dict]) -> Dict[str, str]:
        """The names of each camera's drawn areas and lines: "driveway", "porch"."""
        async def one(cam):
            try:
                shapes = await self._get_json(f"/cameras/{cam['id']}/zones")
            except (WorkerDown, WorkerSaid):
                return ""
            return " ".join(str(s.get("name") or "") for key in ("areas", "lines") for s in shapes.get(key) or []
                            if s.get("kind") != "ignore")
        names = await asyncio.gather(*(one(cam) for cam in cameras))
        return {cam["id"]: name for cam, name in zip(cameras, names)}

    async def _choose_cameras(self, query: Any, cameras: List[dict]) -> List[dict]:
        found = match_cameras(query, cameras)
        if not found and cameras:
            found = match_cameras(query, cameras, await self._places(cameras))
        return found

    @staticmethod
    def _no_camera(query: Any, cameras: List[dict]) -> str:
        if not cameras:
            return "The camera worker has no cameras set up."
        names = listed([camera_name(cam["id"], cameras) for cam in cameras])
        return f"No camera matches {plain(query)}. The cameras are {names}."

    async def _scan(self, params: dict, start: datetime, end: datetime, by_end: bool = False) -> List[dict]:
        """The worker's rows for `params` whose start (or end) is inside a time window, newest first.

        The worker filters by day. The day before and after are asked for
        too, so its clock and this one need not agree on where a day ends.
        """
        tz = home_tz()
        query = {
            **params,
            "from": (start.astimezone(tz) - timedelta(days=1)).strftime("%Y%m%d"),
            "to": (end.astimezone(tz) + timedelta(days=1)).strftime("%Y%m%d"),
            "limit": str(PAGE),
        }
        rows, before = [], ""
        for _ in range(MAX_PAGES):
            page = await self._get_json("/events/page", {**query, "before": before} if before else query)
            for row in page.get("events") or []:
                if not EVENT_ID.match(str(row.get("id") or "")):
                    continue
                when = ended(row) if by_end else started(row)
                if when is not None and start <= when <= end:
                    rows.append(row)
            before = page.get("next") or ""
            if not before:
                break
        return rows

    async def _species(self, rows: List[dict]) -> Dict[str, List[str]]:
        """The species of the animals in these rows, read from each event's report.

        A list row has no species. A report that cannot be read in time
        leaves its row saying "an animal".
        """
        wanted = [row["id"] for row in rows if kinds_of(row)["animal"] and row.get("state") not in PENDING]
        if not wanted:
            return {}
        gate = asyncio.Semaphore(4)

        async def one(name):
            async with gate:
                try:
                    return species_of(await self._get_json(f"/events/{name}"))
                except (WorkerDown, WorkerSaid):
                    return []
        try:
            found = await asyncio.wait_for(asyncio.gather(*(one(name) for name in wanted)), SPECIES_TIMEOUT_SEC)
        except asyncio.TimeoutError:
            return {}
        return dict(zip(wanted, found))

    async def _find(self, text: Any, cameras: List[dict]) -> Tuple[Optional[dict], str]:
        """(the list row of the event an id names, '') or (None, what to say instead)."""
        tz, now = home_tz(), self._now()
        raw = str(text or "").strip().lower()
        for _ in range(2):  # "event id 1226-165054"
            raw = re.sub(r"^(the\s+)?(event|id|number|no)\b[\s:#.]*", "", raw).strip(" .#")
        if EVENT_ID.match(raw):
            page = await self._get_json("/events/page", {"ids": raw})
            if page.get("events"):
                return page["events"][0], ""
        digits, words = read_id(raw)

        def narrowed(rows):
            """By the camera named after the digits, when that leaves any."""
            asked = [w for w in _tokens(words) if w not in ("am", "pm", "a", "p", "m", *_LATEST) and w not in _FILLER]
            if not asked or len(rows) < 2:
                return rows
            ids = {cam["id"] for cam in match_cameras(" ".join(asked), cameras)}
            return [row for row in rows if row.get("camera") in ids] or rows

        def offered(rows, ids):
            return "; ".join(
                f"{ids[row['id']]} ({moment(started(row).astimezone(tz), now.astimezone(tz)) if started(row) else 'time unknown'}"
                f" on {camera_name(row.get('camera'), cameras)}, {who_what(row)})"
                for row in rows[:MAX_CANDIDATES]
            )

        if not digits:
            # "the latest", "last one on the front camera", or nothing at all:
            # the newest event that is not a minor one, else the newest.
            said = _tokens(raw)
            params = {"limit": "1"}
            chosen = match_cameras(" ".join(w for w in said if w not in (*_LATEST, "one", "event", "most")), cameras)
            if chosen and len(chosen) < len(cameras):
                params["cam"] = ",".join(cam["id"] for cam in chosen)
            if said and not any(word in _LATEST for word in said):
                page = await self._get_json("/events/page", {"limit": "3", "quiet": "0"})
                rows = page.get("events") or []
                if not rows:
                    return None, f"No camera event has the id {plain(text)}, and no events are stored."
                return None, (f"No camera event has the id {plain(text)}. "
                              f"The newest events are: {offered(rows, shown_ids(rows))}.")
            for quiet in ({"quiet": "0"}, {}):
                page = await self._get_json("/events/page", {**params, **quiet})
                if page.get("events"):
                    return page["events"][0], ""
            return None, "There are no camera events stored."

        day = day_of(digits, now.astimezone(tz))
        pool = []
        if day:
            pool = (await self._get_json("/events/page", {"from": day, "to": day, "limit": str(PAGE)})).get("events") or []
        exact, close = find_events(digits, words, pool)
        if not exact:
            pool = (await self._get_json("/events/page", {"limit": str(PAGE)})).get("events") or []
            exact, close = find_events(digits, words, pool)
        exact = narrowed(exact)
        if len(exact) > 1 and len(digits) < 5:
            # A time of day alone: the one from the last day, if there is just one.
            fresh = [row for row in exact if started(row) and now - started(row) <= timedelta(hours=24)]
            if len(fresh) == 1:
                exact = fresh
        if len(exact) == 1:
            return exact[0], ""
        asked = plain(text) or "that"
        if exact:
            ids = shown_ids(exact)
            return None, (f"{count(len(exact), 'event')} match {asked}. Give the id of the one you mean: "
                          f"{offered(exact, ids)}.")
        rows = close
        if not rows:
            # Nothing close: offer the newest that are not minor, else the newest.
            newest = await self._get_json("/events/page", {"limit": "3", "quiet": "0"})
            rows = newest.get("events") or pool[:3]
        if not rows:
            return None, f"No camera event has the id {asked}, and no events are stored."
        return None, (f"No camera event has the id {asked}. "
                      f"{'The closest are' if close else 'The newest events are'}: {offered(rows, shown_ids(rows))}.")

    # --- the tools ------------------------------------------------------

    async def _recent_events(self, args: Dict[str, Any]) -> str:
        cameras = await self._cameras()
        tz, now = home_tz(), self._now()
        notes, told, params = [], [], {}

        if args.get("camera"):
            chosen = await self._choose_cameras(args["camera"], cameras)
            if not chosen:
                return self._no_camera(args["camera"], cameras)
            if len(chosen) < len(cameras):
                params["cam"] = ",".join(cam["id"] for cam in chosen)
                told.append(f"on {listed([camera_name(cam['id'], cameras) for cam in chosen])}")

        kind = read_kind(args.get("kind"))
        if kind:
            params["has"] = kind
            told.append(f"with {'an' if kind == 'animal' else 'a'} {kind}")
        elif args.get("kind") and " ".join(_tokens(args["kind"])) not in ("any", "all", "anything", "everything"):
            notes.append(f"The kind {plain(args['kind'])} was not understood and is ignored; it can be person, vehicle or animal.")

        who = args.get("who")
        if who and asks_unknown(who):
            # Both a face that matched no one and a person whose face was not seen.
            params["who"] = "unknown,noface"
            told.append("with an unidentified person")
        elif who and " ".join(_tokens(who)) not in ("any", "anyone", "anybody", "all", "everyone", "everybody", "someone"):
            people = [str(name) for name in (await self._get_json("/events/counts")).get("people") or []]
            names = match_people(who, people)
            if not names:
                known = f" The people named in stored events are {listed([plain(p) for p in people])}." if people else ""
                return (f"No stored camera event names anyone like {plain(who)}.{known} "
                        "Say unknown to list unidentified people.")
            params["who"] = ",".join("is:" + quote(name, safe="-_.!~*'()") for name in names)
            told.append(f"with {' or '.join(plain(name) for name in names)}")

        levels = read_levels(args.get("level"))
        if levels:
            params["level"] = ",".join(levels)
            told.append(f"rated {' or '.join(LEVEL_WORDS[level].lower() for level in levels)}")
        elif levels is None:
            notes.append(f"The level {plain(args['level'])} was not understood and is ignored; it can be none, notable or concern.")

        window = read_when(args.get("when"), now.astimezone(tz))
        if window is None:
            if args.get("when"):
                notes.append(f"The time {plain(args['when'])} could not be used, so this is the usual window.")
            hours = clamp(args.get("hours"), DEFAULT_HOURS, 1 / 60, MAX_HOURS)
            window = (now - timedelta(hours=hours), now, the_last(hours * 3600))
        start, end, when_words = window
        limit = int(clamp(args.get("limit"), DEFAULT_LIMIT, 1, MAX_LIMIT))
        minor = bool(args.get("include_minor"))

        if minor:
            rows, hidden = await self._scan(params, start, end), 0
        else:
            # The dashboard's own rule for a quiet event, applied by the worker.
            rows, left_out = await asyncio.gather(
                self._scan({**params, "quiet": "0"}, start, end),
                self._scan({**params, "quiet": "1"}, start, end),
            )
            hidden = len(left_out)

        where = f" {' '.join(told)}" if told else ""
        left = ""
        if hidden:
            left = (f" {count(hidden, 'minor event')} (passing vehicles or nothing moving) "
                    f"{'is' if hidden == 1 else 'are'} left out and can be listed by including minor events.")
        if not rows:
            return " ".join([f"No camera events {when_words}{where}.{left}", *notes]).strip()

        shown = rows[:limit]
        species = await self._species(shown)
        ids = shown_ids(shown)
        if len(rows) > len(shown):
            head = f"The newest {len(shown)} of {len(rows)} camera events {when_words}{where}.{left}"
        else:
            head = f"{count(len(rows), 'camera event')} {when_words}{where}, newest first.{left}"

        def build(full):
            lines = [row_line(row, cameras, tz, ids, species.get(row["id"]), row["id"] in full, kind == "vehicle")
                     for row in shown]
            more = [] if len(full) == len(shown) else ["Ask for one event's details to hear the reason for its verdict."]
            return "\n".join([head, *by_day(shown, lines, tz, now.astimezone(tz)), *more, *notes])

        # Every event is listed. The verdict's sentence is added while the
        # answer stays short enough to say: events of concern first, then
        # notable ones, then the rest, newest first within each.
        order = {"concern": 0, "notable": 1, "unknown": 2, "": 2, "none": 3}
        full, text = set(), build(set())
        for row in sorted(shown, key=lambda row: order.get(level_of(row), 2)):
            longer = build(full | {row["id"]})
            if len(longer) > LIST_BUDGET:
                break
            full.add(row["id"])
            text = longer
        return text

    async def _event_details(self, args: Dict[str, Any]) -> str:
        cameras = await self._cameras()
        row, problem = await self._find(args.get("event_id"), cameras)
        if row is None:
            return problem
        try:
            data = await self._get_json(f"/events/{row['id']}")
        except WorkerSaid as error:
            return self._event_problem(row, error)
        tz = home_tz()
        return describe_event(data, cameras, tz, self._now().astimezone(tz))

    @staticmethod
    def _event_problem(row: dict, error: WorkerSaid) -> str:
        name = short_id(row["id"])
        if error.status == 404:
            return f"Event {name} is no longer stored."
        if error.status == 503:
            return f"Event {name} is on the recordings share, which is unavailable right now."
        return f"The camera worker could not give event {name} (HTTP {error.status})."

    async def _activity_now(self, args: Dict[str, Any]) -> str:
        cameras = await self._cameras()
        chosen = await self._choose_cameras(args.get("camera"), cameras) if args.get("camera") else list(cameras)
        if not chosen:
            return self._no_camera(args.get("camera"), cameras)
        minutes = clamp(args.get("minutes"), DEFAULT_MINUTES, 1, MAX_MINUTES)
        tz, now = home_tz(), self._now()
        params = {"cam": ",".join(cam["id"] for cam in chosen)} if len(chosen) < len(cameras) else {}

        opened = [cam["event"] for cam in chosen if cam.get("event")]
        rows = {}
        if opened:
            page = await self._get_json("/events/page", {"ids": ",".join(opened)})
            rows = {row["id"]: row for row in page.get("events") or []}
        lines = []
        for cam in chosen:
            name = camera_name(cam["id"], cameras)
            on = [kind for kind, sensor in (cam.get("sensors") or {}).items()
                  if (sensor or {}).get("state") == "on" and kind != "motion"]
            lit = f" Its {listed(on)} sensor{' is' if len(on) == 1 else 's are'} on right now." if on else ""
            if cam.get("event"):
                text = f"{name}: an event is open right now"
                try:
                    began = datetime.fromisoformat(str(cam.get("event_started_at")))
                    began = began if began.tzinfo else began.replace(tzinfo=timezone.utc)
                    text += f". It started {span((now - began).total_seconds())} ago at {clock(began.astimezone(tz))}"
                except ValueError:
                    pass
                tripped = sensor_words(rows.get(cam["event"]) or {})
                if tripped:
                    text += f", opened by {tripped}"
                lines.append(f"{text}.{lit} Not yet identified. Id {short_id(cam['event'])}.")
            else:
                away = "" if cam.get("healthy", True) else " This camera's recording stream is not healthy at the moment."
                lines.append(f"{name}: no event is open right now.{lit}{away}")

        start = now - timedelta(minutes=minutes)
        recent, quiet = await asyncio.gather(
            self._scan({**params, "quiet": "0"}, start, now, by_end=True),
            self._scan({**params, "quiet": "1"}, start, now, by_end=True),
        )
        recent = [row for row in recent if row.get("state") != "recording" and row["id"] not in opened]
        quiet = [row for row in quiet if row.get("state") != "recording"]
        lasting = the_last(minutes * 60)
        if recent:
            ids = shown_ids(recent)
            species = await self._species(recent[:MAX_LIMIT])
            lines.append(f"Ended {lasting}:")
            lines += [row_line(row, cameras, tz, ids, species.get(row["id"])) for row in recent[:MAX_LIMIT]]
        else:
            lines.append(f"No event ended {lasting}.")
        if quiet:
            lines.append(f"Also {count(len(quiet), 'minor event')} (passing vehicles or nothing moving).")
        lines.append(NAME_NOTE)
        return "\n".join(lines)

    async def _event_pictures(self, row: dict) -> List[Tuple[bytes, str]]:
        """At most two stored pictures of an event, each with what it is."""
        small = row.get("thumbs") or {}
        wanted = []
        if small:
            wanted.append(({"kind": "wide", "size": "2"}, "the whole camera view at one moment of the event"))
            if small.get("shows") == "subject":
                label = small.get("label") if small.get("label") in KINDS else "subject"
                wanted.append(({"kind": "subject", "size": "2"}, f"a closer crop around one {label} of the event"))
        else:
            wanted.append((None, "the camera view when the event opened"))

        async def one(params):
            try:
                return (await self._get_picture(f"/events/{row['id']}/thumb.jpg", params))[0]
            except WorkerSaid as error:
                return error
        found = await asyncio.gather(*(one(params) for params, _ in wanted))
        pictures = [(picture, words) for picture, (_, words) in zip(found, wanted) if isinstance(picture, bytes) and picture]
        if not pictures:
            raise next((p for p in found if isinstance(p, WorkerSaid)), WorkerSaid(404))
        return pictures[:MAX_PICTURES]

    async def _look_at_event(self, args: Dict[str, Any]) -> str:
        cameras = await self._cameras()
        row, problem = await self._find(args.get("event_id"), cameras)
        if row is None:
            return problem
        name = short_id(row["id"])
        if row.get("state") == "recording":
            return (f"Event {name} is still being recorded and has no stored pictures yet. "
                    "A live look through that camera shows what it sees right now.")
        tz, now = home_tz(), self._now()
        try:
            data = await self._get_json(f"/events/{row['id']}")
            pictures = await self._event_pictures(row)
        except WorkerSaid as error:
            if error.status == 404:
                return f"Event {name} has no stored pictures."
            return self._event_problem(row, error)
        question = sentence(args.get("question")) or DEFAULT_EVENT_QUESTION
        shown = " ".join(f"Picture {index} is {words}." for index, (_, words) in enumerate(pictures, 1))
        text = (
            "The camera system's report of this event, which is the only source of names:\n"
            f"{describe_event(data, cameras, tz, now.astimezone(tz))}\n\n"
            f"{shown} A red box, if there is one, marks a subject of the event.\n\n"
            f"Question: {question}"
        )
        answer = await self._ask_vision(VISION_SYSTEM, text, [picture for picture, _ in pictures])
        when = started(row)
        where = f"{camera_name(row.get('camera'), cameras)}, {moment(when.astimezone(tz), now.astimezone(tz))}" if when else camera_name(row.get("camera"), cameras)
        return (f"From {count(len(pictures), 'stored picture')} of event {name} ({where}): {sentence(answer)} "
                "People are not identified from pictures; any name comes from the event's report.")

    async def _watch_event(self, args: Dict[str, Any]) -> str:
        began_at = asyncio.get_running_loop().time()
        cameras = await self._cameras()
        row, problem = await self._find(args.get("event_id"), cameras)
        if row is None:
            return problem
        name = short_id(row["id"])
        if row.get("state") in PENDING:
            return (f"Event {name} is still being recorded or analysed, so its video is not ready yet. "
                    "Try again in a minute or two, or take a live look through that camera.")
        tz, now = home_tz(), self._now()
        try:
            data = await self._get_json(f"/events/{row['id']}")
            if data.get("has_video") is False:
                return f"Event {name} has no stored video, only pictures."
            try:
                clip, headers = await self._get_clip(row["id"])
            except WorkerDown:
                return f"The video of event {name} could not be prepared in time. Its stored pictures can still be looked at."
        except WorkerSaid as error:
            if error.status in (404, 422):
                return f"Event {name} has no video that can be watched."
            return self._event_problem(row, error)
        try:
            length = float(next((v for k, v in (headers or {}).items() if k.lower() == "x-seconds"), 0))
        except ValueError:
            length = 0.0
        when = started(data)
        starts = ""
        if when:
            offset = ((data.get("video") or {}).get("offset_ms") or 0) - (data.get("pre_roll_ms") or 0)
            starts = f" It starts at {clock((when + timedelta(milliseconds=offset)).astimezone(tz))}."
        question = sentence(args.get("question")) or DEFAULT_WATCH_QUESTION
        text = (
            "The camera system's report of this event, which is the only source of names:\n"
            f"{describe_event(data, cameras, tz, now.astimezone(tz))}\n\n"
            f"The video is the recording of the event{f', {span(length)} long' if length else ''}.{starts}\n\n"
            f"Question: {question}"
        )
        left = WATCH_BUDGET_SEC - (asyncio.get_running_loop().time() - began_at)
        answer = await self._ask_vision(WATCH_SYSTEM, text, [], video=clip, timeout=max(10.0, left))
        where = camera_name(row.get("camera"), cameras)
        if when:
            where += f", {moment(when.astimezone(tz), now.astimezone(tz))}"
        return (f"From the video of event {name} ({where}): {sentence(answer)} "
                "People are not identified from the video; any name comes from the event's report.")

    async def _look_now(self, args: Dict[str, Any]) -> str:
        cameras = await self._cameras()
        if not cameras:
            return self._no_camera(args.get("camera"), cameras)
        chosen = await self._choose_cameras(args.get("camera"), cameras)
        if not chosen:
            return self._no_camera(args.get("camera"), cameras)
        if len(chosen) > MAX_PICTURES:
            names = listed([camera_name(cam["id"], cameras) for cam in chosen])
            return f"Say which camera to look through, at most two at a time. The cameras are {names}."

        async def one(cam):
            try:
                return await self._get_picture("/live.jpg", {"camera": cam["id"], "boxes": "false"})
            except WorkerSaid as error:
                return error
        found = await asyncio.gather(*(one(cam) for cam in chosen))
        views, missing = [], []
        for cam, result in zip(chosen, found):
            if isinstance(result, WorkerSaid) or not result[0]:
                missing.append(camera_name(cam["id"], cameras))
            else:
                views.append((cam, *result))
        if not views:
            return f"{listed(missing)} {'has' if len(missing) == 1 else 'have'} no live picture right now."
        names = [camera_name(cam["id"], cameras) for cam, _, _ in views]
        shown = " ".join(f"Picture {index} is the live view of the camera called {name}."
                         for index, name in enumerate(names, 1))
        question = sentence(args.get("question")) or DEFAULT_LIVE_QUESTION
        text = (f"{shown} No report comes with {'it' if len(views) == 1 else 'them'}, so name nobody.\n\n"
                f"Question: {question}")
        answer = await self._ask_vision(VISION_SYSTEM, text, [picture for _, picture, _ in views])
        ages = []
        for _, _, headers in views:
            age = next((v for k, v in (headers or {}).items() if k.lower() == "x-frame-age-ms"), None)
            ages.append(int(age) / 1000 if str(age or "").isdigit() else 0)
        old = f" The picture is {span(max(ages))} old." if max(ages) > 15 else ""
        out = [f"{listed(names)} right now: {sentence(answer)}{old}"]
        if missing:
            out.append(f"{listed(missing)} {'has' if len(missing) == 1 else 'have'} no live picture right now.")
        opened = [camera_name(cam["id"], cameras) for cam, _, _ in views if cam.get("event")]
        if opened:
            out.append(f"An event is open on {listed(opened)} right now.")
        out.append("People are not identified from a live picture.")
        return " ".join(out)

    # --- MCP wiring ----------------------------------------------------

    def _build_mcp(self) -> MCPServer:
        """Register the decorated tool surface.

        structured_output=False on every tool: a result is one TextContent
        string. Every parameter is optional or read leniently, so a value
        the model got slightly wrong is answered, not refused.
        """
        mcp = MCPServer("havencore-camera-tools", version="1.0.0")
        camera_words = (
            "Which camera, in everyday words: 'front', 'front door', 'back left', 'backyard', "
            "'driveway'. Matched loosely against the cameras' names and their drawn areas."
        )

        @mcp.tool(
            name="camera_recent_events",
            description=(
                "List what the house security cameras recorded recently, newest first: who or "
                "what was seen (enrolled people by name, unidentified people, animals by "
                "species, vehicles), where on the property, and whether it was rated a concern. "
                "Use for 'who came by today', 'was anyone at the front door last night', 'did a "
                "car pull into the driveway', 'anything suspicious outside'. Minor events "
                "(passing street traffic, nothing moving) are left out unless include_minor is "
                "true, and the result says how many. Every event has an id for "
                "camera_event_details and camera_look_at_event. Read-only."
            ),
            structured_output=False,
        )
        async def camera_recent_events(
            camera: Annotated[str, TEXT, Field(description=camera_words + " Omit for all cameras.")] = None,
            hours: Annotated[float, HOURS, Field(
                description="How far back to look, in hours. Default 24. Fractions are fine: 0.5 is half an hour."
            )] = None,
            when: Annotated[str, TEXT, Field(
                description=(
                    "A named time instead of hours: 'today', 'yesterday', 'last night', 'this morning', "
                    "'friday evening', a date such as '2026-12-25'. Wins over hours."
                )
            )] = None,
            kind: Annotated[str, TEXT, Field(
                description="Only events with this kind of subject.",
                json_schema_extra={"enum": list(KINDS)},
            )] = None,
            who: Annotated[str, TEXT, Field(
                description=(
                    "Only events with this person: an enrolled person's name, or 'unknown' for "
                    "people who were not identified."
                )
            )] = None,
            level: Annotated[str, TEXT, Field(
                description="Only events with this verdict: none (no concern), notable or concern.",
                json_schema_extra={"enum": list(LEVELS)},
            )] = None,
            limit: Annotated[int, COUNT, Field(description="How many events to list. Default 10, at most 25.")] = None,
            include_minor: Annotated[bool, FLAG, Field(
                description="true also lists minor events: passing vehicles and events with nothing moving."
            )] = None,
        ) -> str:
            return await self._dispatch("camera_recent_events", self._recent_events, {
                "camera": camera, "hours": hours, "when": when, "kind": kind, "who": who,
                "level": level, "limit": limit, "include_minor": include_minor,
            })

        @mcp.tool(
            name="camera_event_details",
            description=(
                "Everything the camera system recorded about one event: when and how long, each "
                "person, animal and vehicle that moved (and how a person was named: recognised "
                "by face, carried over from a linked event, or set by the owner), where each one "
                "went (areas, lines and doors crossed), the verdict with its reason, links to "
                "earlier and later events, and the owner's feedback. Takes an id from "
                "camera_recent_events or camera_activity_now. Read-only."
            ),
            structured_output=False,
        )
        async def camera_event_details(
            event_id: Annotated[str, TEXT, Field(
                description=(
                    "The event's id as listed, such as '1226-165054'. The full id also works, and "
                    "'latest' is the newest event."
                )
            )] = None,
        ) -> str:
            return await self._dispatch("camera_event_details", self._event_details, {"event_id": event_id})

        @mcp.tool(
            name="camera_activity_now",
            description=(
                "What the house security cameras are picking up right now and in the last few "
                "minutes. Use for 'is anyone at the front door', 'is someone outside', 'what "
                "just set off the camera'. Says for each camera whether an event is open (which "
                "sensors opened it and for how long) and lists the events that just ended. A "
                "person's name is only known a minute or two after an event closes, so an open "
                "event is reported as not yet identified: use camera_look_now to see what is "
                "there. Read-only."
            ),
            structured_output=False,
        )
        async def camera_activity_now(
            camera: Annotated[str, TEXT, Field(description=camera_words + " Omit for all cameras.")] = None,
            minutes: Annotated[float, MINUTES, Field(
                description="Also list events that ended within this many minutes. Default 5, at most 60."
            )] = None,
        ) -> str:
            return await self._dispatch("camera_activity_now", self._activity_now, {
                "camera": camera, "minutes": minutes,
            })

        @mcp.tool(
            name="camera_look_at_event",
            description=(
                "Look at the stored pictures of one camera event and answer a question about "
                "what they show: what a person was carrying or wearing, what kind of vehicle it "
                "was, what an animal was doing. Takes an id from camera_recent_events or "
                "camera_activity_now. People are never identified from the pictures: a name "
                "comes only from the event's own report. Takes several seconds."
            ),
            structured_output=False,
        )
        async def camera_look_at_event(
            event_id: Annotated[str, TEXT, Field(
                description="The event's id as listed, such as '1226-165054'. 'latest' is the newest event."
            )] = None,
            question: Annotated[str, TEXT, Field(
                description="What to find out from the pictures. Omit for a short description."
            )] = None,
        ) -> str:
            return await self._dispatch("camera_look_at_event", self._look_at_event, {
                "event_id": event_id, "question": question,
            })

        @mcp.tool(
            name="camera_watch_event",
            description=(
                "Watch the recorded video of one camera event and answer a question about what "
                "happens in it: what a person did and in what order, where they went, whether "
                "they left something or took it, how an animal behaved. Use it for actions and "
                "movement; for what someone wore or carried, camera_look_at_event is much "
                "faster. Takes an id from camera_recent_events or camera_activity_now. People "
                "are never identified from the video: a name comes only from the event's own "
                "report. Takes a minute or more, so use it for one event at a time."
            ),
            structured_output=False,
        )
        async def camera_watch_event(
            event_id: Annotated[str, TEXT, Field(
                description="The event's id as listed, such as '1226-165054'. 'latest' is the newest event."
            )] = None,
            question: Annotated[str, TEXT, Field(
                description="What to find out from the video. Omit for an account of what happens."
            )] = None,
        ) -> str:
            return await self._dispatch("camera_watch_event", self._watch_event, {
                "event_id": event_id, "question": question,
            })

        @mcp.tool(
            name="camera_look_now",
            description=(
                "Look through one of the house security cameras right now: takes a live picture "
                "straight from the camera system and describes it or answers a question about "
                "it. Use for 'what is in the backyard right now', 'is there a parcel on the "
                "porch', 'is the driveway empty'. This is the tool for the fixed outdoor cameras "
                "that record events (the ones camera_activity_now lists). People are never "
                "identified from the picture. Takes several seconds."
            ),
            structured_output=False,
        )
        async def camera_look_now(
            camera: Annotated[str, TEXT, Field(description=camera_words)] = None,
            question: Annotated[str, TEXT, Field(
                description="What to find out from the picture. Omit for a short description."
            )] = None,
        ) -> str:
            return await self._dispatch("camera_look_now", self._look_now, {
                "camera": camera, "question": question,
            })

        return mcp

    async def _dispatch(self, name: str, impl, args: Dict[str, Any]) -> str:
        """Run one tool. Whatever goes wrong comes back as a sentence, never as an error.

        The log gets the tool's name and the kind of failure: nothing an
        event says.
        """
        logger.info(f"camera tool called: {name}")
        try:
            return await impl(args)
        except WorkerDown as error:
            logger.warning(f"camera tool {name}: worker unreachable ({error})")
            return ("The camera system is not reachable right now, so camera events and live "
                    "pictures cannot be read. Try again in a moment.")
        except WorkerSaid as error:
            logger.warning(f"camera tool {name}: worker answered HTTP {error.status}")
            return f"The camera system could not answer that right now (HTTP {error.status})."
        except VisionDown as error:
            logger.warning(f"camera tool {name}: vision model unavailable ({error})")
            seen = "video could not be watched" if name == "camera_watch_event" else "picture could not be looked at"
            return f"The {seen} because {error}."
        except Exception as error:
            # Where it failed, without the exception's own words: they may quote an event.
            where = "".join(traceback.format_tb(error.__traceback__)[-3:])
            logger.error(f"camera tool {name} failed: {type(error).__name__}\n{where}")
            return f"The camera tool ran into a problem and has no answer ({type(error).__name__})."


def main():
    """Stdio entry point (``python -m selene_agent.modules.mcp_camera_tools``)."""
    logger.info("Starting Camera Tools MCP Server (stdio)...")
    CameraMCPServer().mcp.run("stdio")


if __name__ == "__main__":
    try:
        main()  # MCPServer.run("stdio") is synchronous (it owns the event loop)
    except KeyboardInterrupt:
        logger.info("Server stopped by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Server error: {e}")
        sys.exit(1)
