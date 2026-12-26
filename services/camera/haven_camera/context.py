"""What happened just before: recent events and subjects that carry on.

An event is judged with what the cameras saw shortly before it:

- **Recently.** The events on any camera that ended in the last few minutes:
  when, where, who was recognised or that an unidentified person was seen,
  and vehicles that came onto or left the property. This is by time only.
  It never says that somebody here is the same as somebody there. So a
  person recognised there says nothing about who a person here is: a
  verdict is only told about them for a vehicle, which has no identity of
  its own (`told`).
- **Continuations.** A person or animal that starts where one of the
  previous event on the same camera ended (a short time between, the same
  spot, the same colours) is linked to it. The link is stored on both
  events. The events stay two events and the subjects keep their own
  identity. A name reached through such links is "carried over": it is
  described as probable and never written into the subject's own fields.
  A name carried past a subject whose usable face matched nobody is
  marked, because that face and the links disagree.
- **Earlier visits.** How many separate times an unidentified person was on
  this camera in the last hour, for "the same unknown person keeps coming
  back".

The safety rule of track joining applies: subjects recognised as different
people are never linked, and every doubt leaves them unlinked. Appearance
is never compared across cameras.

Everything here works on a small summary of each event (`brief`), kept in
the event list rows, so no video and no other event's report is read.
"""

from datetime import datetime

from . import subjects as grouping
from . import zones

VERSION = 1
# Events that ended within this long before an event began are "recent".
RECENT_S = 600
# Recent events described one by one. More than this and the oldest are left
# out. Counted after the rows a verdict is not told about are dropped.
MAX_RECENT = 4
# Separate earlier visits by an unidentified person are counted this far back.
VISITS_S = 3600
# A subject carries on only from an event that ended at most this long
# before. Between the real back yard events of 2026-12-24 the same person
# stood in the same spot across unrecorded gaps of 0.9, 53, 54, 72 and 104 s.
LINK_GAP_S = 120
# How far the later subject may begin from where the earlier one was last
# seen: the empty space between the two boxes in body lengths. It does not
# grow with the wait, because "it could have walked there" is no evidence
# after a minute. The five real continuations measured 0.0.
LINK_REACH = 1.0
# Colours must agree this well (the five real ones: 0.86 to 0.97). The same
# person 104 s later, 2.9 body lengths away, measured 0.41 and is not linked.
LINK_LOOK = grouping.LOOK_AGREE
# In infrared there is no colour to confirm with. Then only a break as short
# as one inside an event is linked.
LINK_GREY_GAP_S = grouping.HIDDEN_GAP_MS / 1000
# Links weaker than this are not made, and two rivals within the margin of
# each other leave both unlinked.
LINK_MIN = 0.5
LINK_MARGIN = grouping.AMBIGUOUS_MARGIN
# A name is carried over at most this many links.
MAX_HOPS = 8
LINKED = ("person", "animal")
FIELDS = ("continues_from", "continues_in", "carried")


def _epoch(text) -> int:
    return round(datetime.fromisoformat(text).timestamp() * 1000)


def who_of(row) -> tuple:
    """(who, name) of a person row: recognised, unknown, no_usable_face or not_checked."""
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


# ---- the summary of one event ---------------------------------------------
def brief(data: dict):
    """What other events need to know about this one, or None before analysis.

    Times are wall-clock milliseconds. Only moving subjects that were not
    ignored are listed.
    """
    analysis = data.get("analysis") or {}
    if "tracks" not in analysis or not data.get("started_at"):
        return None
    began = _epoch(data["started_at"]) - data.get("pre_roll_ms", 0)
    tracks = {t.get("id"): t for t in analysis["tracks"]}
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis["tracks"]
    found = []
    last_seen = 0
    for row in rows:
        members = [tracks[i] for i in row.get("tracks") or () if i in tracks] or [row]
        members = [t for t in members if t.get("points")]
        if not members:
            continue
        last_seen = max(last_seen, max(t["points"][-1]["t"] for t in members))
        if row.get("static") or row.get("ignored"):
            continue
        first = min(members, key=lambda t: t["points"][0]["t"])
        last = max(members, key=lambda t: t["points"][-1]["t"])
        tagged = row.get("zones") or {}
        label = row.get("label", "object")
        who, name = who_of(row)
        subject = {
            "id": row.get("id"),
            "label": label,
            "start": began + first["points"][0]["t"],
            "end": began + last["points"][-1]["t"],
        }
        kind = (row.get("species") or {}).get("name") if label == "animal" else row.get("type")
        if kind:
            subject["type"] = kind
        if who:
            subject["who"] = who
        if name:
            subject["name"] = name
        # Onto and off the property are crossings of boundary lines. What a
        # doorway or a passage line saw is listed apart, as [tag, line name].
        edges = [c for c in tagged.get("crossings", ()) if zones.kind_of(c) == "boundary"]
        crossed = sorted({c["direction"] for c in edges})
        if crossed:
            subject["crossed"] = crossed
            subject["lines"] = sorted({c["name"] for c in edges})
        moved = sorted(
            {(zones.words_of(c)["tag"], c["name"]) for c in tagged.get("crossings", ()) if c not in edges}
        )
        if moved:
            subject["moved"] = [list(m) for m in moved]
        areas = sorted({s["kind"] for s in tagged.get("stays", ()) if s["kind"] != "ignore"})
        if areas:
            subject["areas"] = areas
        if label in LINKED:
            subject["first"] = first["points"][0]["box"]
            subject["last"] = last["points"][-1]["box"]
            one, two = first.get("look"), last.get("look")
            if one and two:
                subject["look"] = {
                    "start": one["start"],
                    "end": two["end"],
                    "first_all": one["all"],
                    "last_all": two["all"],
                    "grey": bool(one.get("grey") or two.get("grey")),
                }
        for key in FIELDS:
            if row.get(key):
                subject[key] = row[key]
        # A name the owner said this subject is not (see ``corrections``).
        said = (row.get("corrected") or {}).get("identity") or {}
        if said.get("said") == "not" and said.get("name"):
            subject["not"] = [said["name"]]
        found.append(subject)
    length = data.get("duration_ms") or last_seen
    return {
        "v": VERSION,
        "id": data.get("id"),
        "camera": data.get("camera"),
        "from": began,
        "to": began + length,
        "size": analysis.get("size") or [16, 9],
        "subjects": found,
    }


# ---- continuations -----------------------------------------------------------
def weigh(earlier: dict, later: dict, size) -> tuple:
    """Weigh linking a subject of one event to a subject of the next.

    Returns (link or None, reason it was refused).
    """
    if earlier["label"] != later["label"] or earlier["label"] not in LINKED:
        return None, "different kinds"
    gap = later["start"] - earlier["end"]
    if gap <= 0:
        return None, "in view at the same moment"
    if gap > LINK_GAP_S * 1000:
        return None, f"{gap / 1000:.0f} s apart, over the {LINK_GAP_S} s limit"
    one, two = earlier.get("name"), later.get("name")
    if one and two and one != two:
        return None, "faces recognised as different people"
    if earlier["label"] == "animal" and earlier.get("type") and later.get("type") and earlier["type"] != later["type"]:
        return None, "different species"
    if "last" not in earlier or "first" not in later:
        return None, "no position to compare"
    distance = grouping.body_lengths(earlier["last"], later["first"], size)
    if distance > LINK_REACH:
        return None, f"{distance:.1f} body lengths from where the other was last seen"
    same_face = bool(one and one == two)
    look, grey = None, False
    if earlier.get("look") and later.get("look"):
        a, b = earlier["look"], later["look"]
        grey = bool(a.get("grey") or b.get("grey"))
        look = grouping.alike(a["end"], b["start"])
        look = max(look, grouping.alike(a["last_all"], b["first_all"]))
        look = round(look, 3)
    if not same_face:
        if look is None or grey:
            if gap > LINK_GREY_GAP_S * 1000:
                return None, "no colour to compare after a long wait"
            if look is not None and look < grouping.LOOK_APART_GREY:
                return None, f"brightness differs ({look:.2f})"
        elif look < LINK_LOOK:
            return None, f"colours not alike enough ({look:.2f})"
    evidence = {
        "position": round(1 - distance / LINK_REACH, 3),
        "time": round(1 - gap / (LINK_GAP_S * 1000), 3),
    }
    total = grouping.W_POSITION * evidence["position"] + grouping.W_TIME * evidence["time"]
    weight = grouping.W_POSITION + grouping.W_TIME
    if look is not None:
        share = grouping.W_LOOK * (grouping.GREY_LOOK_WEIGHT if grey else 1.0)
        evidence["appearance"] = look
        total += share * look
        weight += share
    strength = total / weight
    if same_face:
        evidence["face"] = "same"
        strength = max(strength, grouping.FACE_STRENGTH)
    if grey:
        evidence["grey"] = True
    if strength < LINK_MIN:
        return None, f"evidence too weak ({strength:.2f})"
    return {
        "gap_ms": int(gap),
        "strength": round(strength, 2),
        "distance": round(distance, 2),
        "evidence": evidence,
    }, None


def explain(link: dict, label: str) -> str:
    """Why two subjects of neighbouring events were linked, in plain words."""
    evidence = link["evidence"]
    text = (
        f"The {label} begins {link['distance']:.1f} body lengths from where the {label} of the "
        f"other event was last seen, {link['gap_ms'] / 1000:.0f} s apart"
    )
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


def link(earlier: dict, later: dict) -> list:
    """Continuations between two events of one camera: [(earlier id, later id, link)].

    One to one, strongest first. Two rivals that fit about equally well
    leave both unlinked.
    """
    if earlier.get("camera") != later.get("camera") or later["from"] < earlier["from"]:
        return []
    size = earlier.get("size") or later.get("size") or [16, 9]
    candidates = []
    for one in earlier["subjects"]:
        for two in later["subjects"]:
            found, _ = weigh(one, two, size)
            if found:
                candidates.append((one, two, found))
    candidates.sort(key=lambda c: (-c[2]["strength"], c[2]["gap_ms"]))
    refused = set()
    for a in candidates:
        for b in candidates:
            if a is b or abs(a[2]["strength"] - b[2]["strength"]) > LINK_MARGIN:
                continue
            if a[0] is b[0] or a[1] is b[1]:
                refused.add((a[0]["id"], a[1]["id"]))
    made, used_one, used_two = [], set(), set()
    for one, two, found in candidates:
        if (one["id"], two["id"]) in refused or one["id"] in used_one or two["id"] in used_two:
            continue
        used_one.add(one["id"])
        used_two.add(two["id"])
        found["why"] = explain(found, one["label"])
        made.append((one["id"], two["id"], found))
    return made


# ---- everything around one event ---------------------------------------------
def _links(rows: list) -> tuple:
    """Fresh links between every pair of neighbouring events of each camera.

    Returns (back, forward): {(event, subject): (event, subject, link)}.
    """
    back, forward = {}, {}
    cameras = {}
    for row in sorted(rows, key=lambda r: (r["from"], str(r["id"]))):
        cameras.setdefault(row["camera"], []).append(row)
    for events in cameras.values():
        for index, later in enumerate(events):
            for earlier in events[:index]:
                if later["from"] - earlier["to"] > LINK_GAP_S * 1000:
                    continue
                for one, two, found in link(earlier, later):
                    if (earlier["id"], one) in forward or (later["id"], two) in back:
                        continue
                    forward[earlier["id"], one] = (later["id"], two, found)
                    back[later["id"], two] = (earlier["id"], one, found)
    return back, forward


def build(this: dict, others: list) -> dict:
    """The context of one event from its own summary and those of others.

    Returns {"links": {subject id: {"continues_from", "continues_in",
    "carried"}}, "neighbours": {(event, subject): {field: link or None}},
    "recent": [...], "visits": [...]}. `neighbours` says what the linked
    subjects of the events next to this one should carry.
    """
    rows = [r for r in others if r and r.get("id") != this["id"]] + [this]
    by_id = {r["id"]: r for r in rows}
    subject_of = {(r["id"], s["id"]): s for r in rows for s in r["subjects"]}
    back, forward = _links(rows)

    def stored(event, subject, found):
        """A link as kept on a subject, with who the other subject was there."""
        other = subject_of[event, subject]
        row = {"event": event, "subject": subject, **found}
        if other.get("who"):
            row["who"] = other["who"]
        if other.get("name"):
            row["name"] = other["name"]
        return row

    def carried(key):
        """A name reached through links: (name, event, subject, direction, hops, weakest).

        `unknown_between` marks a name that was only reached past a subject
        whose usable face matched nobody: that face and the links disagree.
        """
        results = []
        for direction, table in (("earlier", back), ("later", forward)):
            at, hops, weakest, doubt = key, 0, 1.0, False
            # Names the owner said a subject on the way is not. Such a name
            # is carried neither to that subject nor past it.
            barred = set(subject_of[key].get("not") or ())
            while at in table and hops < MAX_HOPS:
                event, subject, found = table[at]
                at, hops, weakest = (event, subject), hops + 1, min(weakest, found["strength"])
                name = subject_of[at].get("name")
                if name:
                    if name in barred:
                        break
                    row = {"name": name, "event": event, "subject": subject, "direction": direction,
                           "hops": hops, "strength": weakest, "at": subject_of[at]["start"]}
                    if doubt:
                        row["unknown_between"] = True
                    results.append(row)
                    break
                barred |= set(subject_of[at].get("not") or ())
                doubt = doubt or subject_of[at].get("who") == "unknown"
        if not results or len({r["name"] for r in results}) > 1:
            return None  # nobody, or two names: carry neither
        # The way without an unknown face between, when there is one.
        return min(results, key=lambda r: bool(r.get("unknown_between")))

    links = {}
    for subject in this["subjects"]:
        key = (this["id"], subject["id"])
        found = {}
        if key in back:
            found["continues_from"] = stored(*back[key])
        if key in forward:
            found["continues_in"] = stored(*forward[key])
        if found and subject["label"] == "person" and not subject.get("name"):
            name = carried(key)
            if name:
                found["carried"] = name
        if found:
            links[subject["id"]] = found
    # What the subjects of the neighbouring events should say about this one.
    neighbours = {}
    for row in rows:
        if row is this or row["camera"] != this["camera"]:
            continue
        for subject in row["subjects"]:
            key = (row["id"], subject["id"])
            wanted = {}
            if key in forward and forward[key][0] == this["id"]:
                wanted["continues_in"] = stored(*forward[key])
            elif (subject.get("continues_in") or {}).get("event") == this["id"]:
                wanted["continues_in"] = None
            if key in back and back[key][0] == this["id"]:
                wanted["continues_from"] = stored(*back[key])
            elif (subject.get("continues_from") or {}).get("event") == this["id"]:
                wanted["continues_from"] = None
            if wanted:
                neighbours[key] = wanted

    def identified(key):
        subject = subject_of[key]
        return bool(subject.get("name") or carried(key))

    def chain(key):
        """Every subject linked with this one, itself included."""
        seen, todo = set(), [key]
        while todo:
            at = todo.pop()
            if at in seen:
                continue
            seen.add(at)
            todo += [table[at][:2] for table in (back, forward) if at in table]
        return seen

    # The subjects of other events that are linked with a subject of this one.
    mine = set()
    for subject in this["subjects"]:
        mine |= chain((this["id"], subject["id"]))
    recent = []
    for row in sorted(rows, key=lambda r: -r["to"]):
        ago = this["from"] - row["to"]
        if row is this or row["from"] >= this["from"] or ago > RECENT_S * 1000:
            continue
        people, vehicles = [], []
        for subject in row["subjects"]:
            if (row["id"], subject["id"]) in mine:
                continue  # this event's own subject a moment earlier: said with the subject
            if subject["label"] == "person":
                name = subject.get("name")
                entry = {"who": subject.get("who") or "no_usable_face"}
                if name:
                    entry["name"] = name
                elif row["camera"] == this["camera"]:
                    probable = carried((row["id"], subject["id"]))
                    if probable:
                        entry["carried"] = probable["name"]
                people.append(entry)
            elif subject["label"] == "vehicle" and (
                subject.get("crossed") or subject.get("moved") or set(subject.get("areas", ())) - {"street"}
            ):
                vehicles.append(
                    {"type": subject.get("type"), "crossed": subject.get("crossed", []),
                     "lines": subject.get("lines", []),
                     **({"moved": subject["moved"]} if subject.get("moved") else {})}
                )
        if people or vehicles:
            recent.append(
                {"event": row["id"], "camera": row["camera"], "at": row["from"],
                 "ago_s": max(0, round(ago / 1000)), "people": people, "vehicles": vehicles}
            )
    # Separate earlier visits by an unidentified person on this camera: one
    # per chain of linked subjects, leaving out the chains that reach this event.
    visits, counted = [], set()
    for row in sorted(rows, key=lambda r: r["from"]):
        if row is this or row["camera"] != this["camera"] or row["from"] >= this["from"]:
            continue
        if this["from"] - row["to"] > VISITS_S * 1000:
            continue
        for subject in row["subjects"]:
            key = (row["id"], subject["id"])
            if subject["label"] != "person" or key in counted or key in mine:
                continue
            members = chain(key)
            counted |= members
            if not any(identified(k) for k in members):
                visits.append({"event": row["id"], "at": subject["start"]})
    # Every recent event, latest first. `told` chooses what a verdict hears.
    return {"links": links, "neighbours": neighbours, "recent": recent, "visits": visits}


def window(this: dict, row: dict) -> bool:
    """Could this other event matter to the context of `this`?

    An hour either way: what came before is "recent" or an earlier visit,
    and a name can be carried back from a later event over several links.
    """
    reach = max(VISITS_S, RECENT_S, LINK_GAP_S) * 1000
    return row["from"] - this["to"] <= reach and this["from"] - row["to"] <= reach


def apply(analysis: dict, links: dict) -> bool:
    """Write the links of one event onto its subjects. Returns whether anything changed.

    Only `continues_from`, `continues_in` and `carried` are touched. A
    subject's own name and face fields never are.
    """
    changed = False
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks") or []
    for row in rows:
        wanted = links.get(row.get("id")) or {}
        for key in FIELDS:
            if row.get(key) != wanted.get(key):
                changed = True
                if wanted.get(key) is None:
                    row.pop(key, None)
                else:
                    row[key] = wanted[key]
    return changed


def patch(analysis: dict, subject: str, wanted: dict) -> bool:
    """Set or remove single link fields on one subject of a neighbouring event."""
    changed = False
    rows = analysis.get("subjects")
    if rows is None:
        rows = analysis.get("tracks") or []
    for row in rows:
        if row.get("id") != subject:
            continue
        for key, value in wanted.items():
            if row.get(key) == value:
                continue
            changed = True
            if value is None:
                row.pop(key, None)
                row.pop("carried", None)
            else:
                row[key] = value
    return changed


def local(ms) -> datetime:
    return datetime.fromtimestamp(ms / 1000).astimezone()


def ago(seconds) -> str:
    if seconds < 90:
        return f"{seconds} s"
    return f"{round(seconds / 60)} min"


def facts(found: dict) -> dict:
    """The part of an event's context a verdict rests on, in plain values."""

    def side(row):
        if not row:
            return None
        return {
            "seconds": round(row["gap_ms"] / 1000),
            "strength": row["strength"],
            "who": row.get("who"),
            "name": row.get("name"),
        }

    subjects = {}
    for key, row in found["links"].items():
        entry = {"earlier": side(row.get("continues_from")), "later": side(row.get("continues_in"))}
        carried = row.get("carried")
        if carried:
            entry["carried"] = {
                "name": carried["name"],
                "direction": carried["direction"],
                "hops": carried["hops"],
                "strength": carried["strength"],
                "at": local(carried["at"]).strftime("%H:%M"),
            }
            if carried.get("unknown_between"):
                entry["carried"]["unknown_between"] = True
        subjects[key] = entry
    return {
        "subjects": subjects,
        "recent": [
            {
                "at": local(row["at"]).strftime("%H:%M"),
                "camera": row["camera"],
                "ago_s": row["ago_s"],
                "people": row["people"],
                "vehicles": row["vehicles"],
            }
            for row in found["recent"]
        ],
        "visits": [local(row["at"]).strftime("%H:%M") for row in found["visits"]],
    }


def told(recent: list, camera, named: bool) -> list:
    """The recent events a verdict is told about, latest first, at most MAX_RECENT.

    "Recently" is by time only. A person recognised in another event, or
    probably somebody by links there, says nothing about who a person in
    this event is. Such people are only listed with `named`, which the
    verdict sets for a vehicle (it has no identity of its own), and only
    from this camera. Unidentified people and vehicles are always listed.
    A row with nothing left to say is dropped before the rows are counted.
    """
    rows = []
    for row in recent:
        people = row["people"]
        if not (named and row["camera"] == camera):
            people = [p for p in people if not (p.get("name") or p.get("carried"))]
        if people or row["vehicles"]:
            rows.append({**row, "people": people})
    return rows[:MAX_RECENT]
