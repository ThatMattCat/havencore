"""Bounded English questions. Never drop an unrecognized qualifier to widen a search."""

import re
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import Field

from . import visit_models as wire


class Question(wire.Target):
    schema_version: int = Field(strict=True, ge=1, le=1)
    question: str = Field(min_length=1, max_length=256, pattern=r"^[^\x00-\x1f\x7f]+$")
    zone: wire.Camera | None = None
    person_id: UUID | None = None


@dataclass(frozen=True)
class Search:
    since: datetime
    until: datetime
    label: wire.Label | None
    zone: str | None


class Clarify(ValueError):
    """Only fixed prompts are safe to return to the caller."""


_TIME = (
    "Please give a day or a time range. Use a 24 hour clock or specify AM or PM. "
    "For a repeated hour include the UTC offset."
)
_SUBJECT = "Please ask about one activity, such as people, animals or packages."
_SUBJECTS = {
    "activity": None,
    "what happened": None,
    "visits": None,
    "person": "person",
    "people": "person",
    "visitors": "person",
    "did anyone stop by": "person",
    "did anyone visit": "person",
    "vehicles": "vehicle",
    "cars": "vehicle",
    "animals": "animal",
    "wildlife": "animal",
    "what animals visited": "animal",
    "packages": "package",
    "deliveries": "package",
    "parcels": "package",
    "doorbell": "doorbell",
    "motion": "motion",
    "contact": "contact",
    "knocks": "knock",
    "barking": "bark",
    "impacts": "impact",
    "alarms": "alarm",
    "horns": "horn",
    "breaking glass": "glass_break",
    "loud sounds": "loud_change",
}
_DAY = r"(?:today|yesterday|(?:on )?\d{4}-\d\d-\d\d)"
_ZONE = re.compile(r"\b(?:in|at) (?:the )?(?:zone )?([a-z][a-z0-9_]{0,47})(?: zone)?\b")
_SPAN = re.compile(
    r"(?:in the |over the |for the )?(?:last|past) (\d{1,4}|one|an?) (minutes?|hours?)"
)
_RANGE = re.compile(r"(?:between (.+) and (.+)|from (.+) to (.+))")


def _instant(day: date, clock: str, tz: ZoneInfo) -> datetime:
    """Reject skipped wall times and folds unless an explicit offset disambiguates."""
    clock = {"noon": "12:00", "midnight": "00:00"}.get(clock, clock)
    meridian = re.fullmatch(r"(0?[1-9]|1[0-2])(?::([0-5]\d))? ?([ap]m)", clock)
    if meridian:
        hour, minute, half = meridian.groups()
        clock = f"{int(hour) % 12 + 12 * (half == 'pm'):02}:{minute or '00'}"
    if not re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d(?:[+-](?:[01]\d|2[0-3]):[0-5]\d)?", clock):
        raise Clarify(_TIME)
    wall = datetime.combine(day, time.fromisoformat(clock))
    candidates = set()
    for fold in (0, 1):
        local = wall.replace(tzinfo=tz, fold=fold)
        utc = local.astimezone(UTC)
        if utc.astimezone(tz) != local:
            continue
        if wall.tzinfo is None or local.utcoffset() == wall.utcoffset():
            candidates.add(utc)
    if len(candidates) != 1:
        raise Clarify(_TIME)
    return candidates.pop()


def _interval(period: str, now: datetime, tz: ZoneInfo):
    day = now.astimezone(tz).date()
    span = _SPAN.fullmatch(period)
    if span:
        count, unit = span.groups()
        amount = int(count) if count.isdecimal() else 1
        minutes = amount * (60 if unit.startswith("hour") else 1)
        if not 1 <= minutes <= 1440:
            raise Clarify(_TIME)
        return now - timedelta(minutes=minutes), now
    if period in ("overnight", "last night"):
        return _instant(day - timedelta(days=1), "18:00", tz), _instant(day, "06:00", tz)
    # A day may precede or follow the clock range. A lone clock range means today.
    marker = re.search(rf"^({_DAY})(?: |$)| ({_DAY})$", period)
    if marker:
        name = marker.group().strip()
        if name == "yesterday":
            day -= timedelta(days=1)
        elif name != "today":
            day = date.fromisoformat(name.removeprefix("on "))
        period = (period[: marker.start()] + period[marker.end() :]).strip()
        if not period:
            return _instant(day, "00:00", tz), _instant(day + timedelta(days=1), "00:00", tz)
    interval = _RANGE.fullmatch(period)
    if interval:
        start, end = (s for s in interval.groups() if s)
        return _instant(day, start, tz), _instant(day, end, tz)
    raise Clarify(_TIME)


def parse(query: Question, now: datetime, tz: ZoneInfo) -> Search:
    text = " ".join(query.question.lower().split()).rstrip("?.")
    text = text.removeprefix("please ").removeprefix("show me ").removeprefix("show ")
    if re.search(r"\b(i|me|my|we|us|our)\b", text):
        raise Clarify(
            "I cannot identify the speaker or infer time away from this phone. "
            "Choose a person and a time range or ask about all visitors."
        )
    subject = next((s for s in _SUBJECTS if text == s or text.startswith(s + " ")), None)
    if not subject:
        raise Clarify(_SUBJECT)
    label = _SUBJECTS[subject]
    if query.person_id:
        if label not in (None, "person"):
            raise Clarify(_SUBJECT)
        label = "person"
    period = text[len(subject) :].strip()
    zone = query.zone
    match = next(
        (m for m in _ZONE.finditer(period) if m[1] not in ("last", "past", "noon", "midnight")),
        None,
    )
    if match:
        if zone and match[1] != zone:
            raise Clarify("Please select a single zone.")
        zone = match[1]
        period = (period[: match.start()] + period[match.end() :]).strip()
    try:
        since, end = _interval(period, now, tz)
        until = min(now, end)
        if not timedelta(0) < until - since <= timedelta(hours=25):
            raise Clarify(_TIME)
    except (ValueError, OverflowError):
        raise Clarify(_TIME) from None
    return Search(since, until, label, zone)
