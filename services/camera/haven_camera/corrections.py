"""The owner's corrections to one event.

Three things can be corrected, each next to what it corrects:

    should     what the verdict should have been (kept in `feedback`)
    identity   "yes, this is NAME" or "not NAME" on one person
    species    "not a cat", with what it was or "not an animal"

**Stored** in the event's report, so a correction moves with the event to
the share, into Recently deleted and back. `feedback.should` holds the
level. `corrections` is a list with one entry per corrected subject: what
was said, when, and an `anchor` (the subject's kind, time in view and a few
of its boxes).

**The report then says what the owner said.** `apply` writes the owner's
word into the subject's own fields (`name`, `face_result`, `species`,
`label`), so every reader of a report gets the corrected values without
knowing about corrections: the verdict, the links to neighbouring events,
the list rows and counts, the pictures and the paired phone routes. What
the analysis had found is kept beside it, under the subject's
`corrected.<what>.was`, and is put back when the correction is removed.

**After a new analysis** the subjects are new and may have other ids.
`apply` finds each correction's subject again by its anchor: the same kind,
in view at about the same time and in the same place. A correction that
fits no subject, or two about equally well, stays on the event marked
`unattached`. It is tried again after every analysis and never dropped.

A correction never enrols a face and never changes the face service.

**Later verdicts** are told about the owner's `should` answers on similar
events (`similar`): see ``verdict.corrected``. Nothing is trained.

Nothing here reads video, asks a model or writes a file.
"""

import json
from datetime import datetime, timedelta

from . import species as naming
from . import subjects as grouping
from . import zones

# What `/health` lists under `corrections`: the page shows a control per word.
WHAT = ("should", "identity", "species")
LEVELS = ("none", "notable", "concern")
# What an animal may be said to be, and the word for "not an animal".
ANIMALS = (*naming.HOUSE, *naming.YARD, *naming.UNLIKELY)
NOT_AN_ANIMAL = "none"
SUBJECT_ID = r"[A-Za-z0-9_-]{1,32}"
# An anchor keeps this many of the subject's boxes, spread over its time in view.
ANCHOR_POINTS = 6
# A subject of a new analysis is the corrected one when the two were in view
# for mostly the same time (overlap over the whole span) and its boxes lie
# where the anchor's were (mean overlap of the boxes nearest in time).
ATTACH_TIME = 0.5
ATTACH_PLACE = 0.3
ATTACH_REACH_MS = 1500
# Two subjects that fit about equally well leave the correction unattached.
ATTACH_MARGIN = 0.1
# A verdict is told about at most this many corrections, from events at most
# this long before or after the one it judges.
MAX_LESSONS = 3
LESSON_DAYS = 90
UNIDENTIFIED = ("unknown", "no_usable_face", "not_checked")


def _stamp() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _rows(analysis: dict) -> list:
    rows = analysis.get("subjects")
    return rows if rows is not None else analysis.get("tracks") or []


def _points(row: dict, tracks: dict) -> list:
    if row.get("points"):
        return row["points"]
    found = [p for i in row.get("tracks") or () for p in (tracks.get(i) or {}).get("points", ())]
    return sorted(found, key=lambda p: p["t"])


def _was(row: dict, key: str):
    """A subject's field as the analysis left it, whatever the owner said since."""
    for marker in (row.get("corrected") or {}).values():
        if key in (marker.get("was") or {}):
            return marker["was"][key]
    return row.get(key)


# ---- finding a subject again ---------------------------------------------------
def anchor(row: dict, tracks: dict) -> dict:
    """What says which subject a correction is about, when its id is gone."""
    points = _points(row, tracks)
    count = min(ANCHOR_POINTS, len(points))
    picks = sorted({round(i * (len(points) - 1) / max(1, count - 1)) for i in range(count)})
    return {
        "label": _was(row, "label"),
        "start": points[0]["t"] if points else row.get("start", 0),
        "end": points[-1]["t"] if points else row.get("end", 0),
        "points": [[points[i]["t"], *(round(v, 4) for v in points[i]["box"])] for i in picks],
    }


def agreement(mark: dict, points: list) -> float:
    """How well a subject's path fits an anchor: 0, or time overlap times box overlap."""
    if not points or not mark.get("points"):
        return 0.0
    start, end = points[0]["t"], points[-1]["t"]
    both = min(end, mark["end"]) - max(start, mark["start"])
    whole = max(end, mark["end"]) - min(start, mark["start"])
    if both < 0:
        return 0.0
    time = both / whole if whole > 0 else 1.0
    if time < ATTACH_TIME:
        return 0.0
    found = []
    for t, *box in mark["points"]:
        near = min(points, key=lambda p: abs(p["t"] - t))
        if abs(near["t"] - t) <= ATTACH_REACH_MS:
            found.append(grouping.iou(box, near["box"]))
    if len(found) * 2 < len(mark["points"]):
        return 0.0
    place = sum(found) / len(found)
    return time * place if place >= ATTACH_PLACE else 0.0


def _match(entry: dict, rows: list, tracks: dict, taken: set):
    """The subject an entry's anchor fits, or None when none or two do."""
    mark = entry.get("anchor") or {}
    scores = []
    for row in rows:
        if (entry["what"], row.get("id")) in taken or row.get("label") != mark.get("label"):
            continue
        score = agreement(mark, _points(row, tracks))
        if score > 0:
            scores.append((score, str(row.get("id")), row))
    scores.sort(key=lambda s: (-s[0], s[1]))
    if not scores or (len(scores) > 1 and scores[0][0] - scores[1][0] < ATTACH_MARGIN):
        return None
    return scores[0][2]


# ---- the report says what the owner said ---------------------------------------
def _restore(row: dict):
    """Put back what the analysis had found on one subject."""
    for marker in (row.pop("corrected", None) or {}).values():
        for key, value in (marker.get("was") or {}).items():
            if value is None:
                row.pop(key, None)
            else:
                row[key] = value


def _keep(row: dict, keys) -> dict:
    return {key: row.get(key) for key in keys}


def _identity(entry: dict, row: dict) -> dict:
    name, was = entry["name"], {}
    own = row.get("name") if row.get("face_result") == "recognised" else None
    carried = row.get("carried") or {}
    if entry["said"] == "is":
        if own != name:
            # The owner's word stands where a face match would: the subject
            # is this person. No match strength is claimed.
            was = _keep(row, ("name", "confidence", "face_result", "carried"))
            row.update(name=name, face_result="recognised")
            row.pop("confidence", None)
            row.pop("carried", None)
    else:
        if own == name:
            # A usable face, and the owner says it is not this person.
            was = _keep(row, ("name", "confidence", "face_result"))
            row.pop("name", None)
            row.pop("confidence", None)
            row["face_result"] = "unknown_person"
        if carried.get("name") == name:
            was["carried"] = row.pop("carried")
    return {"said": entry["said"], "name": name, "source": entry.get("source"), "at": entry.get("at"), "was": was}


def _species(entry: dict, row: dict) -> dict:
    pick, called = entry.get("species"), entry.get("not")
    machine = row.get("species") or {}
    if pick == NOT_AN_ANIMAL:
        was = _keep(row, ("label", "type", "species"))
        row["label"] = "object"
        row.pop("type", None)
        row.pop("species", None)
    else:
        was = _keep(row, ("species",))
        found = {k: machine[k] for k in ("votes", "samples", "detector", "share", "model") if k in machine}
        found.update(name=pick, sure="high" if pick else "low", source="owner")
        if called and called != pick:
            found["not"] = called
        row["species"] = found
    return {"species": pick, "not": called, "at": entry.get("at"), "was": was}


WRITE = {"identity": _identity, "species": _species}


def apply(data: dict, trusted=()) -> bool:
    """Write the owner's corrections onto the subjects of one report, in place.

    It can be called at any time and as often as wanted: every subject is
    first put back to what the analysis found, then each correction is
    written onto its subject. A subject that still carries a correction's
    mark keeps it by id (also the pairs in `trusted`, for a correction made
    just now). After a new analysis no subject carries a mark, and each
    correction is attached again by its anchor, or marked `unattached`.
    `clear_labels` follows. Returns whether the report changed.
    """
    analysis = data.get("analysis")
    entries = data.get("corrections")
    if not isinstance(analysis, dict):
        return False
    rows = _rows(analysis)
    if not entries and not any(row.get("corrected") for row in rows):
        if entries is not None and not entries:
            del data["corrections"]
            return True
        return False
    before = _print(data)
    held = set(trusted)
    for row in rows:
        held |= {(what, row.get("id")) for what in row.get("corrected") or ()}
        _restore(row)
    by_id = {row.get("id"): row for row in rows}
    tracks = {t.get("id"): t for t in analysis.get("tracks") or ()}
    taken = set()
    # Corrections whose subject is known come first, so an anchor can never
    # take a subject that is somebody else's by id.
    order = sorted(entries or (), key=lambda e: (e["what"], e.get("subject")) not in held)
    for entry in order:
        key = (entry["what"], entry.get("subject"))
        row = by_id.get(entry.get("subject")) if key in held and key not in taken else None
        if row is None:
            row = _match(entry, rows, tracks, taken)
        if row is None:
            entry["unattached"] = True
            continue
        entry.pop("unattached", None)
        entry["subject"] = row.get("id")
        taken.add((entry["what"], row.get("id")))
        row.setdefault("corrected", {})[entry["what"]] = WRITE[entry["what"]](entry, row)
    if not entries:
        data.pop("corrections", None)
    if "tracks" in analysis and "clear_labels" in data:
        data["clear_labels"] = grouping.counts(analysis)
    return _print(data) != before


def _print(data: dict) -> str:
    return json.dumps(
        [_rows(data.get("analysis") or {}), data.get("corrections"), data.get("clear_labels")], sort_keys=True
    )


# ---- saying it -----------------------------------------------------------------
def _subject(data: dict, subject: str):
    analysis = data.get("analysis") or {}
    rows = _rows(analysis)
    row = next((r for r in rows if r.get("id") == subject), None)
    return row, {t.get("id"): t for t in analysis.get("tracks") or ()}


def _entry(data: dict, what: str, subject: str):
    return next(
        (e for e in data.get("corrections") or () if e["what"] == what and e.get("subject") == subject), None
    )


def _put(data: dict, entry: dict):
    kept = [
        e for e in data.get("corrections") or ()
        if not (e["what"] == entry["what"] and e.get("subject") == entry["subject"])
    ]
    data["corrections"] = [*kept, entry]
    apply(data, {(entry["what"], entry["subject"])})


def shown_name(row: dict) -> tuple:
    """(name, where it comes from) of the name a person's card shows, or (None, None)."""
    if row.get("face_result") == "recognised" and row.get("name"):
        return row["name"], "recognised"
    carried = row.get("carried") or {}
    if carried.get("name"):
        return carried["name"], "carried"
    return None, None


def say_identity(data: dict, subject: str, body) -> dict:
    """ "Yes, this is NAME" (`{"confirm": true}`) or "Not NAME" (`{"name": null}`
    or `{"confirm": false}`) for the name one person shows. Returns the entry.

    Raises LookupError for no such subject and ValueError, with the reason
    in plain words, for anything that cannot be said.
    """
    if not isinstance(body, dict) or not ({"confirm", "name"} & set(body)) or set(body) - {"confirm", "name"}:
        raise ValueError('Send {"confirm": true} for "yes, this is them" or {"name": null} for "not them"')
    confirm = body.get("confirm")
    if "name" in body and (body["name"] is not None or confirm is True):
        raise ValueError('"name" can only be null, which says that the subject is not the person it shows')
    if "name" not in body and not isinstance(confirm, bool):
        raise ValueError("confirm must be true or false")
    row, tracks = _subject(data, subject)
    if row is None:
        raise LookupError(subject)
    if _was(row, "label") != "person":
        raise ValueError("Only a person can be confirmed or rejected")
    old = _entry(data, "identity", subject)
    name, source = (old["name"], old.get("source")) if old else shown_name(row)
    if not name:
        raise ValueError('This person shows no name to confirm or reject. Use "Who is this?" to name a face')
    entry = {
        "what": "identity", "subject": subject, "said": "is" if confirm is True else "not",
        "name": name, "source": source, "at": _stamp(), "anchor": anchor(row, tracks),
    }
    _put(data, entry)
    return entry


def say_species(data: dict, subject: str, body) -> dict:
    """ "Not a cat" (`{"wrong": true}`), with what it was (`"species"`: an
    animal of `ANIMALS`, or "none" for not an animal). Returns the entry.
    """
    if not isinstance(body, dict) or set(body) - {"wrong", "species"}:
        raise ValueError('Send {"wrong": true} and, when known, "species"')
    wrong, pick = body.get("wrong", False), body.get("species")
    if not isinstance(wrong, bool):
        raise ValueError("wrong must be true or false")
    if pick is not None and pick not in (*ANIMALS, NOT_AN_ANIMAL):
        raise ValueError('species must be one of the listed animals, or "none" for not an animal')
    if pick is None and not wrong:
        raise ValueError("Say that the species is wrong, what it was, or both")
    row, tracks = _subject(data, subject)
    if row is None:
        raise LookupError(subject)
    if _was(row, "label") != "animal":
        raise ValueError("Only an animal has a species to correct")
    machine = _was(row, "species") or {}
    called = machine.get("name") or machine.get("detector")
    if pick is None and not called:
        raise ValueError("No species is shown for this animal. Say what it is")
    if pick is not None and pick == machine.get("name"):
        raise ValueError(f"The report already says {pick}")
    entry = {
        "what": "species", "subject": subject, "not": called if called != pick else None,
        "species": pick, "at": _stamp(), "anchor": anchor(row, tracks),
    }
    _put(data, entry)
    return entry


def unsay(data: dict, what: str, subject: str) -> bool:
    """Remove one correction, attached or not. Returns whether there was one."""
    if _entry(data, what, subject) is None:
        return False
    data["corrections"] = [
        e for e in data["corrections"] if not (e["what"] == what and e.get("subject") == subject)
    ]
    apply(data)
    return True


def shown(entry: dict) -> dict:
    """A correction as a route answers it: without its anchor."""
    return {key: value for key, value in entry.items() if key != "anchor"}


# ---- the level the owner said --------------------------------------------------
def should_of(data: dict):
    """The level the owner said the verdict should have been, or None."""
    said = (data.get("feedback") or {}).get("should")
    return said if said in LEVELS else None


def about(data: dict) -> dict:
    """What the verdict the owner answers was about: kept with the answer, so
    a later verdict on this event does not change what was corrected."""
    stored = data.get("verdict") or {}
    facts = stored.get("facts") or {}
    rows = facts.get("subjects") or []
    row = next((r for r in rows if r.get("id") == facts.get("subject")), rows[0] if rows else None)
    found = {
        "camera": data.get("camera"),
        "time": facts.get("time") or data.get("started_at"),
        "dark": facts.get("dark") if isinstance(facts.get("dark"), bool) else None,
    }
    if stored.get("reason"):
        found["reason"] = stored["reason"]
    if row:
        subject = {"kind": row.get("kind"), "seconds": row.get("seconds")}
        who = row.get("who")
        if subject["kind"] == "person":
            carried = (row.get("carried") or {}).get("name")
            if who in UNIDENTIFIED or not who:
                subject["who"] = who or "no_usable_face"
                if carried:
                    subject["carried"] = carried
            else:
                subject.update(who="recognised", name=who)
        words = row.get("species") or ""
        if subject["kind"] == "animal" and words and not words.startswith("species not settled"):
            subject["species"] = words.split(",")[0].strip()
        if row.get("areas"):
            subject["areas"] = list(dict.fromkeys(row["areas"]))[:4]
        ways = {str(c).split(" ")[0] for c in row.get("crossings") or ()}
        crossed = sorted(ways & {"onto", "off"})
        if crossed:
            subject["crossed"] = crossed
        # Crossings of doorway and passage lines, by their tags.
        moved = sorted(ways & set(zones.MOVES) - {"crossed_onto", "crossed_off"})
        if moved:
            subject["moved"] = moved
        if row.get("stayed_put"):
            subject["stayed_put"] = True
        found["subject"] = subject
    return found


def lesson(data: dict):
    """One owner's `should` as later verdicts hear it, or None."""
    said = data.get("feedback") or {}
    if said.get("should") not in LEVELS:
        return None
    found = {"event": data.get("id"), "at": said.get("at"), "should": said["should"], "level": said.get("level")}
    if said.get("note"):
        found["note"] = said["note"]
    found.update(said.get("about") or {"camera": data.get("camera"), "time": data.get("started_at")})
    return found


def brief(data: dict):
    """The part of an event's corrections that goes into its /events row."""
    what = ["should"] if should_of(data) else []
    loose = 0
    for entry in data.get("corrections") or ():
        if entry["what"] not in what:
            what.append(entry["what"])
        loose += bool(entry.get("unattached"))
    if not what:
        return None
    row = {"what": [w for w in WHAT if w in what]}
    if loose:
        row["unattached"] = loose
    found = lesson(data)
    if found:
        row["lesson"] = found
    return row


# ---- which corrections a verdict hears -----------------------------------------
def _known(subject: dict) -> bool:
    """Is this person of a verdict's facts known: by face, the owner or a sure link?"""
    if subject.get("who") == "recognised":
        return True
    carried = subject.get("carried")
    return bool(carried) and subject.get("who") != "unknown" and not carried.get("unknown_between")


def _when(text):
    try:
        found = datetime.fromisoformat(text)
        return found if found.tzinfo else found.astimezone()
    except (TypeError, ValueError):
        return None


def similar(found: dict, lessons, event=None, limit=MAX_LESSONS) -> list:
    """The owner's corrections that are about an event like this one.

    `found` is ``verdict.facts`` of the event being judged. A correction is
    only used when its subject is of a kind that moved here, a person of
    the same sort (known, or not identified), an animal of the same species
    where both are settled, and in the same light where both are known. One
    from the event itself is never used. This camera's come first, then the
    newest, and never more than `limit`.
    """
    when = _when(found.get("time"))
    people = {_known(s) for s in found["subjects"] if s["label"] == "person"}
    animals = [s.get("type") for s in found["subjects"] if s["label"] == "animal"]
    kinds = {s["label"] for s in found["subjects"]}
    chosen = []
    for row in lessons or ():
        subject = row.get("subject") or {}
        kind = subject.get("kind")
        if row.get("event") == event or row.get("should") not in LEVELS or kind not in kinds:
            continue
        if isinstance(row.get("dark"), bool) and isinstance(found.get("dark"), bool) and row["dark"] != found["dark"]:
            continue
        then = _when(row.get("time"))
        if when and then and abs(when - then) > timedelta(days=LESSON_DAYS):
            continue
        if kind == "person":
            known = subject.get("who") == "recognised" or bool(subject.get("carried"))
            if known not in people:
                continue
        elif kind == "animal":
            wanted = subject.get("species")
            if wanted and not any(name is None or name == wanted for name in animals):
                continue
        chosen.append(row)
    chosen.sort(key=lambda row: str(row.get("at") or ""), reverse=True)
    chosen.sort(key=lambda row: row.get("camera") != found.get("camera"))
    return chosen[: max(0, limit)]
