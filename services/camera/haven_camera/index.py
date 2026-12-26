"""Every stored event as one small row in memory: the list, its filters and counts.

The rows are those of ``archive.summary`` with what a list needs added:
`kinds`, `who`, `whos`, `carried`, `linked`, `night` and `bytes`. A row's
`corrected` says what the owner corrected on the event (``corrections``),
and its verdict's `level` is then the owner's where one was given. A local
event is read from its report whenever that file changes. An archived event
comes from its row file on the local disk (see ``archive``), so nothing
here ever touches the share: a hung share cannot hold the list up, and
after a restart the index is built again from the same files.

Filters are those of the dashboard's list (``lib/cameras/list.js``): "or"
within a group, "and" between groups, and the count beside each choice is
what it would show with the other groups as they are.

Every change moves `revision`. `changes(token)` answers with the rows that
changed since a token, so a page polls without reading the list again.
"""

import json
import os
import re
import threading
import time
import uuid
from collections import deque
from pathlib import Path
from urllib.parse import unquote

from . import zones
from .archive import summary

EVENT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}$")
PENDING = ("recording", "recorded")
LEVELS = ("concern", "notable", "none", "unknown")
KINDS = ("person", "vehicle", "animal")
WHO = ("recognised", "carried", "unknown", "noface")
NAMED = "is:"
# Every crossing of a line, of whatever kind, is on the property.
ON_THE_PROPERTY = ("at_door", "on_property", "on_driveway", "in_other", *zones.MOVES)
PLACE_WORDS = {
    "at_door": "at the door",
    "on_property": "on the property",
    "on_driveway": "on the driveway",
    "on_street": "on the street",
    "in_other": "in a marked area",
    # "came onto the property", "came out of the house" and the rest.
    **{words["tag"]: words["short"] for ways in zones.CROSSED.values() for words in ways.values()},
}
# Hours of the home's clock that count as night when an event cannot say.
NIGHT_UNTIL, NIGHT_FROM = 6, 21
PAGE = 50
MAX_PAGE = 500
# A page that ends inside a day goes on to the end of that day, up to this
# many rows more, so a day's heading, strip and folded runs are whole.
DAY_SLACK = 1000
MAX_IDS = 200
GONE = 5000  # removed ids remembered for `changes`
SCAN_EVERY_S = 0.5


# ---- what a row says ---------------------------------------------------------
def kinds_of(row: dict) -> dict:
    """People, vehicles and animals: the analysis' count, else the sensors'."""
    found = row.get("clear_labels")
    if found is None:
        found = row.get("labels") or {}
    return {kind: int(found.get(kind) or 0) for kind in KINDS}


def others_of(row: dict) -> int:
    """Moving things that are no person, vehicle or animal: what the owner
    said is not an animal (`object`, see ``corrections``). They are under no
    kind and in no kind's count, and the event is not one where nothing moved."""
    found = row.get("clear_labels")
    if found is None:
        found = row.get("labels") or {}
    return sum(int(count or 0) for label, count in found.items() if label not in KINDS)


def level_of(row: dict) -> str:
    """concern, notable, none, or unknown for a finished event without one. '' while pending."""
    if row.get("state") in PENDING:
        return ""
    verdict = row.get("verdict")
    return ((verdict.get("level") if isinstance(verdict, dict) else None) or "unknown")


def people_of(row: dict) -> tuple:
    """(who, whos, carried names, linked) from what the event's summary says.

    `whos` holds every kind of person in the event: recognised, carried (a
    name reached over links), unknown (a usable face that matched nobody)
    and noface. `who` is the one a row shows: the first of those present.
    """
    names = row.get("names") or []
    context = row.get("context") or {}
    whos, carried, linked = set(), set(), {}
    if names:
        whos.add("recognised")
    people = 0
    for subject in context.get("subjects") or ():
        for key, side in (("continues_from", "previous"), ("continues_in", "next")):
            other = (subject.get(key) or {}).get("event")
            if other and side not in linked:
                linked[side] = other
        if subject.get("label") != "person":
            continue
        people += 1
        name = (subject.get("carried") or {}).get("name")
        if subject.get("who") == "recognised":
            whos.add("recognised")
        elif name:
            whos.add("carried")
            carried.add(name)
        elif subject.get("who") == "unknown":
            whos.add("unknown")
        else:
            whos.add("noface")
    if not people and row.get("state") not in PENDING and kinds_of(row)["person"] and not names:
        # Not analysed, or analysed before subjects were summarised.
        whos.add("unknown" if row.get("faces") else "noface")
    who = next((kind for kind in WHO if kind in whos), "")
    return who, sorted(whos), sorted(carried), linked


def night_of(row: dict) -> bool:
    """Dark when the event says so, else by the home's clock (its id)."""
    if isinstance(row.get("night"), bool):
        return row["night"]
    hour = int(row["id"][9:11])
    return hour < NIGHT_UNTIL or hour >= NIGHT_FROM


def sentence_of(row: dict) -> str:
    """The sentence of a list row: the verdict's, or what the event is doing."""
    state = row.get("state")
    if state == "recording":
        return "Recording now."
    if state == "recorded":
        return "Being analysed. This takes about a minute."
    verdict = row.get("verdict") or {}
    if verdict.get("reason"):
        return verdict["reason"]
    if state == "analysis_failed":
        return "The analysis failed, so there is no verdict."
    if row.get("verdict"):
        return "The chat model gave no verdict."
    return "Nothing moved." if state == "empty" else "Not judged yet."


def dress(row: dict) -> dict:
    """A summary as a list row: the derived fields added, `context` removed."""
    row = dict(row)
    who, whos, carried, linked = people_of(row)
    row.pop("context", None)
    row["kinds"] = kinds_of(row)
    row["who"] = who
    row["whos"] = whos
    if carried:
        row["carried"] = carried
    if linked:
        row["linked"] = linked
    row["night"] = night_of(row)
    return row


class Facts:
    """What the filters ask of one row, worked out once."""

    __slots__ = ("level", "kinds", "whos", "names", "tags", "camera", "day", "worth", "quiet",
                 "still", "text", "bytes", "state", "corrected")

    def __init__(self, row: dict):
        kinds = row["kinds"]
        tags = (row.get("zones") or {}).get("tags") or []
        names = row.get("names") or []
        carried = row.get("carried") or []
        self.level = level_of(row)
        self.kinds = frozenset(kind for kind in KINDS if kinds[kind])
        self.whos = frozenset(row["whos"])
        self.names = frozenset([*names, *carried])
        self.tags = frozenset(tags)
        self.camera = row.get("camera") or row["id"][16:]
        self.day = row["id"][:8]
        self.state = row.get("state")
        self.bytes = int(row.get("bytes") or 0)
        self.corrected = bool(row.get("corrected"))  # the owner corrected something here
        self.worth = self.level in ("concern", "notable", "unknown") or "unknown" in self.whos
        self.still = not self.kinds and not others_of(row)
        # "No concern" with nothing moving, or only vehicles that stayed off
        # the property, and nothing the owner said about it.
        self.quiet = (
            self.level == "none" and not row.get("feedback") and not self.corrected
            and not kinds["person"] and not kinds["animal"] and not names
            and not any(tag in ON_THE_PROPERTY for tag in tags)
        )
        words = [self.camera, *names, *carried, sentence_of(row), *self.kinds,
                 *(PLACE_WORDS.get(tag, "") for tag in tags)]
        if "unknown" in self.whos:
            words.append("unknown")
        if self.quiet:
            vehicles = kinds["vehicle"]
            words.append(
                "nothing moved" if not vehicles
                else f"{vehicles} vehicle{'' if vehicles == 1 else 's'} "
                     f"{'on the street' if 'on_street' in tags else 'passing'}"
            )
        self.text = " ".join(words).lower()


# ---- filters -----------------------------------------------------------------
class Filter:
    """One set of filters, read from a query or a request body."""

    GROUPS = ("level", "has", "who", "tag", "cam")

    def __init__(self, source=None):
        source = source or {}

        def many(key):
            value = source.get(key)
            if isinstance(value, str):
                value = value.split(",")
            if not isinstance(value, (list, tuple)):
                return ()
            return tuple(dict.fromkeys(str(v).strip()[:120] for v in value if str(v).strip()))[:40]

        def flag(key):
            value = source.get(key)
            if value in (True, 1, "1", "true"):
                return True
            if value in (False, 0, "0", "false"):
                return False
            return None

        def day(key):
            value = str(source.get(key) or "").replace("-", "")
            return value if re.fullmatch(r"[0-9]{8}", value) else ""

        self.chosen = {group: many(group) for group in self.GROUPS}
        self.look = flag("look") is True
        self.quiet = flag("quiet")  # True only quiet events, False none of them
        self.still = flag("still")  # the same for events in which nothing moved
        self.corrected = flag("corrected")  # the same for events the owner corrected
        self.q = str(source.get("q") or "")[:100]
        self.words = tuple(self.q.lower().split())
        self.since, self.until = day("from"), day("to")

    KEYS = (*GROUPS, "look", "quiet", "still", "corrected", "q", "from", "to")

    @classmethod
    def problems(cls, source) -> list:
        """What in a filter would not be understood, for a request that must not guess.

        A filter with a misspelt key or a bad day would otherwise match more
        than was meant: every event, for an empty one.
        """
        if not isinstance(source, dict):
            return ["filter is an object"]
        found = [f"unknown filter {key!r}" for key in source if key not in cls.KEYS]
        for key in cls.GROUPS:
            value = source.get(key)
            if value is not None and not (isinstance(value, str) or (isinstance(value, list) and all(isinstance(v, str) for v in value))):
                found.append(f"{key} is text or a list of texts")
        for key in ("look", "quiet", "still", "corrected"):
            if source.get(key) is not None and source[key] not in (True, False, 0, 1, "0", "1", "true", "false"):
                found.append(f"{key} is 1 or 0")
        for key in ("from", "to"):
            if source.get(key) not in (None, "") and not re.fullmatch(r"[0-9]{4}-?[0-9]{2}-?[0-9]{2}", str(source[key])):
                found.append(f"{key} is a day as YYYYMMDD")
        if source.get("q") is not None and not isinstance(source["q"], str):
            found.append("q is text")
        return found

    def plain(self) -> dict:
        """The filters as they were understood, for an answer."""
        found = {group: list(values) for group, values in self.chosen.items() if values}
        if self.look:
            found["look"] = True
        for key in ("quiet", "still", "corrected"):
            if getattr(self, key) is not None:
                found[key] = getattr(self, key)
        if self.q:
            found["q"] = self.q
        if self.since:
            found["from"] = self.since
        if self.until:
            found["to"] = self.until
        return found

    @staticmethod
    def test(facts: Facts, group: str, option: str) -> bool:
        if group == "level":
            return facts.level == option
        if group == "has":
            return option in facts.kinds
        if group == "who":
            if option.startswith(NAMED):
                return unquote(option[len(NAMED):]) in facts.names
            return option in facts.whos
        if group == "tag":
            return option in facts.tags
        if group == "cam":
            return facts.camera == option
        return True

    def base(self, facts: Facts, name: str = "") -> bool:
        """Everything but the chips and "worth a look": the search, the days, quiet."""
        if self.since and facts.day < self.since:
            return False
        if self.until and facts.day > self.until:
            return False
        if self.quiet is not None and facts.quiet != self.quiet:
            return False
        if self.still is not None and facts.still != self.still:
            return False
        if self.corrected is not None and facts.corrected != self.corrected:
            return False
        if self.words:
            text = f"{name.lower()} {facts.text}" if name else facts.text
            return all(word in text for word in self.words)
        return True

    def chips(self, facts: Facts, without: str = "") -> bool:
        for group, values in self.chosen.items():
            if group == without or not values:
                continue
            if not any(self.test(facts, group, option) for option in values):
                return False
        return True

    def match(self, facts: Facts, name: str = "") -> bool:
        return self.base(facts, name) and self.chips(facts) and (not self.look or facts.worth)


# ---- the index ---------------------------------------------------------------
def folder_bytes(path: Path) -> int:
    total = 0
    for root, _, files in os.walk(path):
        for name in files:
            try:
                total += os.stat(os.path.join(root, name)).st_size
            except OSError:
                continue
    return total


class Index:
    def __init__(self, events: Path, share=None, names=lambda: {}, log=print):
        self.events = Path(events)
        self.share = share
        self.names = names  # camera id -> the name the owner gave it
        self.log = log
        self.lock = threading.RLock()
        self.boot = uuid.uuid4().hex[:8]
        self.revision = 1
        self.rows: dict[str, dict] = {}
        self.facts: dict[str, Facts] = {}
        self.stamp: dict[str, int] = {}  # id -> the revision of its last change
        self.gone: deque = deque(maxlen=GONE)  # (revision, id) of rows that left
        self.forgotten = 0  # the newest revision that fell out of `gone`
        self.local: dict[str, tuple] = {}  # id -> its report's time and size, video
        self.archived: dict[str, int] = {}  # id -> the archive's mark for its row
        self.order: list | None = None
        self.scanned = 0.0
        self.built_s = None

    # Keeping it current.

    def _put(self, name: str, row: dict):
        row = dress(row)
        if self.rows.get(name) == row:
            return
        if name not in self.rows:
            self.order = None
        self.revision += 1
        self.rows[name] = row
        self.facts[name] = Facts(row)
        self.stamp[name] = self.revision

    def _drop(self, name: str):
        if self.rows.pop(name, None) is None:
            return
        self.facts.pop(name, None)
        self.stamp.pop(name, None)
        self.order = None
        self.revision += 1
        if len(self.gone) == self.gone.maxlen:
            self.forgotten = self.gone[0][0]
        self.gone.append((self.revision, name))

    def _read_local(self, name: str, key: tuple):
        path = self.events / name
        data = summary(json.loads((path / "event.json").read_text()), key[2])
        data["stored"] = "local"
        data["bytes"] = folder_bytes(path)
        return data

    def refresh(self, force=False):
        """Look at the local events and the archive's rows. Cheap, and never the share."""
        with self.lock:
            now = time.monotonic()
            if not force and now - self.scanned < SCAN_EVERY_S:
                return
            started = time.monotonic()
            here = {}
            try:
                entries = list(os.scandir(self.events))
            except OSError:
                entries = []
            for entry in entries:
                if not EVENT_ID.match(entry.name):
                    continue
                try:
                    stat = os.stat(os.path.join(entry.path, "event.json"))
                except OSError:
                    continue
                here[entry.name] = (
                    stat.st_mtime_ns, stat.st_size, os.path.isfile(os.path.join(entry.path, "play.mp4"))
                )
            for name, key in here.items():
                if self.local.get(name) == key:
                    continue
                try:
                    self._put(name, self._read_local(name, key))
                    self.local[name] = key
                except (OSError, ValueError, KeyError):
                    # Half written, or gone again: the next look settles it.
                    here[name] = self.local.get(name)
            share = self.share
            marks = share.marked() if share is not None else {}
            for name in [n for n in self.local if n not in here]:
                del self.local[name]
                if name not in marks:
                    self._drop(name)
                else:
                    self.archived.pop(name, None)  # read its row below
            for name, mark in marks.items():
                if name in here or self.archived.get(name) == mark:
                    continue
                try:
                    row = share.row(name)
                except (OSError, ValueError):
                    continue
                row["stored"] = "share"
                self._put(name, row)
                self.archived[name] = mark
            for name in [n for n in self.archived if n not in marks]:
                del self.archived[name]
                if name not in here:
                    self._drop(name)
            self.scanned = time.monotonic()
            if self.built_s is None:
                self.built_s = round(self.scanned - started, 3)

    # Reading it.

    def _order(self) -> list:
        if self.order is None:
            self.order = sorted(self.rows, reverse=True)
        return self.order

    def _serve(self, name: str) -> dict:
        row = dict(self.rows[name])
        if row.get("stored") == "share":
            row["available"] = not self.share.down if self.share is not None else False
        linked = {side: other for side, other in (row.get("linked") or {}).items() if other in self.rows}
        if linked:
            row["linked"] = linked
        else:
            row.pop("linked", None)
        return row

    def _name(self, facts: Facts, names: dict) -> str:
        return names.get(facts.camera) or ""

    def token(self) -> str:
        return f"{self.boot}-{self.revision}"

    def has(self, name: str) -> bool:
        with self.lock:
            return name in self.rows

    def row(self, name: str):
        """One event's list row as it is now, or None."""
        self.refresh(True)
        with self.lock:
            return self._serve(name) if name in self.rows else None

    def newest(self, limit: int) -> list:
        """The newest rows, newest first: the list as it was before paging."""
        self.refresh(True)
        with self.lock:
            return [self._serve(name) for name in self._order()[: max(1, min(limit, MAX_PAGE))]]

    def ids(self, filters: Filter | None = None, ids=None, without=()) -> list:
        """The events a selection stands for, newest first: ids, or a filter less some."""
        self.refresh(True)
        names = self.names()
        skip = set(without)
        with self.lock:
            if ids is not None:
                wanted = set(ids)
                return [name for name in self._order() if name in wanted and name not in skip]
            filters = filters or Filter()
            return [
                name for name in self._order()
                if name not in skip and filters.match(self.facts[name], self._name(self.facts[name], names))
            ]

    def page(self, filters: Filter, before: str = "", limit: int = PAGE, whole_days=False, ids=None) -> dict:
        """One page, newest first, older than `before`. `next` is the cursor of the following one."""
        self.refresh(True)
        names = self.names()
        limit = max(1, min(limit, MAX_PAGE))
        with self.lock:
            if ids is not None:
                found = [self._serve(name) for name in sorted(set(ids), reverse=True)[:MAX_IDS] if name in self.rows]
                return {"events": found, "next": None, "total": len(self.rows), "token": self.token()}
            rows, following = [], None
            for name in self._order():
                if before and name >= before:
                    continue
                facts = self.facts[name]
                if not filters.match(facts, self._name(facts, names)):
                    continue
                if len(rows) >= limit and not (
                    whole_days and len(rows) < limit + DAY_SLACK and name[:8] == rows[-1]["id"][:8]
                ):
                    following = rows[-1]["id"]
                    break
                rows.append(self._serve(name))
            return {"events": rows, "next": following, "total": len(self.rows), "token": self.token()}

    def counts(self, filters: Filter) -> dict:
        """The number beside every choice, the days, and what the choices can be."""
        self.refresh(True)
        names = self.names()
        with self.lock:
            groups = {
                "level": dict.fromkeys(LEVELS, 0),
                "has": dict.fromkeys(KINDS, 0),
                "who": dict.fromkeys(WHO, 0),
                "tag": {},
                "cam": {},
            }
            people, cameras, days = set(), set(), {}
            matched = worth = look = bytes_ = corrected = 0
            # "Corrected by you" is a choice of its own: its count is what it
            # would show with every other filter as it is.
            wide = filters
            if filters.corrected is not True:
                wide = Filter({**filters.plain(), "corrected": True})
            for name in self._order():
                facts = self.facts[name]
                cameras.add(facts.camera)
                people.update(facts.names)
                if facts.corrected and wide.match(facts, self._name(facts, names)):
                    corrected += 1
                if not filters.base(facts, self._name(facts, names)):
                    continue
                passed = {group: filters.chips(facts, group) for group in Filter.GROUPS}
                everything = filters.chips(facts)
                if everything and facts.worth:
                    look += 1  # what "worth a look" would show
                if filters.look and not facts.worth:
                    continue
                if passed["level"] and facts.level:
                    groups["level"][facts.level] = groups["level"].get(facts.level, 0) + 1
                if passed["has"]:
                    for kind in facts.kinds:
                        groups["has"][kind] += 1
                if passed["who"]:
                    for kind in facts.whos:
                        groups["who"][kind] += 1
                    for person in facts.names:
                        key = NAMED + _quote(person)
                        groups["who"][key] = groups["who"].get(key, 0) + 1
                if passed["tag"]:
                    for tag in facts.tags:
                        groups["tag"][tag] = groups["tag"].get(tag, 0) + 1
                if passed["cam"]:
                    groups["cam"][facts.camera] = groups["cam"].get(facts.camera, 0) + 1
                if everything:
                    matched += 1
                    bytes_ += facts.bytes
                    day = days.setdefault(facts.day, [0, 0])
                    day[0] += 1
                    if facts.worth:
                        worth += 1
                        day[1] += 1
            return {
                "total": len(self.rows),
                "matched": matched,
                "worth": worth,
                "look": look,
                "corrected": corrected,
                "bytes": bytes_,
                "groups": groups,
                "days": [{"day": day, "events": n, "worth": w} for day, (n, w) in sorted(days.items(), reverse=True)],
                "people": sorted(people),
                "cameras": sorted(cameras),
                "filter": filters.plain(),
                "token": self.token(),
            }

    def selection(self, names: list) -> dict:
        """What is in a selection, for the question before an action on it."""
        with self.lock:
            found = {"events": 0, "bytes": 0, "none": 0, "flagged": 0, "people": 0,
                     "recording": 0, "unavailable": 0, "judged": 0, "right": 0}
            down = self.share is not None and self.share.down
            for name in names:
                row, facts = self.rows.get(name), self.facts.get(name)
                if row is None:
                    continue
                found["events"] += 1
                if facts.state == "recording":
                    found["recording"] += 1
                    continue
                if row.get("stored") == "share" and down:
                    found["unavailable"] += 1
                    continue
                found["bytes"] += facts.bytes
                found["none"] += facts.level == "none"
                found["flagged"] += facts.level in ("notable", "concern")
                found["people"] += bool("person" in facts.kinds or row.get("names"))
                found["judged"] += facts.level in ("none", "notable", "concern")
                found["right"] += (row.get("feedback") or {}).get("right") is True
            return found

    def changes(self, token: str, filters: Filter, oldest: str = "") -> dict:
        """What moved since `token`: rows to put in, ids to take out.

        `oldest` is the oldest row the caller holds: older rows that changed
        are left for the page that will bring them. A token from before a
        restart, or one too old to answer from, gets `reset`.
        """
        self.refresh(True)
        names = self.names()
        with self.lock:
            now = self.token()
            boot, _, number = str(token or "").partition("-")
            since = int(number) if number.isdigit() else -1
            if boot != self.boot or since < self.forgotten or since > self.revision:
                return {"token": now, "total": len(self.rows), "reset": True}
            if since == self.revision:
                return {"token": now, "total": len(self.rows)}
            changed, gone = [], [name for revision, name in self.gone if revision > since and name not in self.rows]
            for name, revision in self.stamp.items():
                if revision <= since:
                    continue
                facts = self.facts[name]
                if not filters.match(facts, self._name(facts, names)):
                    gone.append(name)
                elif not oldest or name >= oldest:
                    changed.append(self._serve(name))
            changed.sort(key=lambda row: row["id"], reverse=True)
            return {"token": now, "total": len(self.rows), "changed": changed, "gone": sorted(set(gone))}

    def lessons(self) -> list:
        """What the owner said the verdict of an event should have been, for
        every stored event with such an answer: see ``corrections.similar``."""
        self.refresh(True)
        with self.lock:
            return [
                row["corrected"]["lesson"] for row in self.rows.values()
                if (row.get("corrected") or {}).get("lesson")
            ]

    def state(self) -> dict:
        with self.lock:
            return {"events": len(self.rows), "local": len(self.local), "revision": self.revision,
                    "built_s": self.built_s}


def _quote(text: str) -> str:
    """As the dashboard's encodeURIComponent writes a person's name."""
    from urllib.parse import quote

    return quote(text, safe="-_.!~*'()")
