"""The event index with temporary folders and invented reports. No camera, video or share."""

import json
import shutil
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from asgi import call
from haven_camera import index as listing
from haven_camera import live
from haven_camera.archive import Archive
from haven_camera.index import Filter, Index


def report(name, state="analysed", people=(), vehicles=0, animals=0, tags=(), level="none",
           reason="", dark=None, feedback=None, labels=None):
    """One event's report. `people` are dicts: who, name, carried, previous, next, faces."""
    tracks, subjects = [], []

    def add(label, extra=None):
        number = len(subjects)
        tracks.append({"id": f"t{number}", "label": label, "points": [
            {"t": 1000, "box": [0.1, 0.1, 0.2, 0.3]}, {"t": 4000, "box": [0.3, 0.1, 0.4, 0.3]}]})
        row = {"id": f"s{number}", "label": label, "tracks": [f"t{number}"], **(extra or {})}
        if tags and not subjects:
            row["zones"] = {"tags": list(tags), "stays": [], "crossings": []}
        subjects.append(row)

    for person in people:
        extra = {}
        who = person.get("who", "noface")
        if who == "recognised":
            extra.update(face_result="recognised", name=person["name"], faces=[{"file": "a"}])
        elif who == "unknown":
            extra.update(face_result="unknown_person", faces=[{"file": "a"}])
        if person.get("carried"):
            extra["carried"] = {"name": person["carried"], "direction": "back", "hops": 1, "strength": 0.8, "at": 0}
        if person.get("previous"):
            extra["continues_from"] = {"event": person["previous"], "subject": "s0"}
        if person.get("next"):
            extra["continues_in"] = {"event": person["next"], "subject": "s0"}
        add("person", extra)
    for _ in range(vehicles):
        add("vehicle")
    for _ in range(animals):
        add("animal")
    data = {
        "id": name, "camera": name[16:], "state": state, "pre_roll_ms": 30000, "duration_ms": 44000,
        "started_at": f"{name[:4]}-{name[4:6]}-{name[6:8]}T{name[9:11]}:{name[11:13]}:{name[13:15]}+00:00",
        "labels": labels if labels is not None else {},
        "fluent": {"samples": []},
    }
    if state in ("analysed", "empty"):
        data["clear_labels"] = {
            key: count for key, count in (("person", len(people)), ("vehicle", vehicles), ("animal", animals)) if count
        }
        data["analysis"] = {"size": [16, 9], "tracks": tracks, "subjects": subjects}
        if tags:
            data["analysis"]["zones"] = {"revision": 3}
        if level != "unjudged":
            data["verdict"] = {"level": None if level == "unknown" else level, "reason": reason, "by": "rule:test",
                               "facts": {"dark": dark}}
    if feedback is not None:
        data["feedback"] = {"right": feedback}
    return data


def local(events: Path, data: dict, video=True):
    path = events / data["id"]
    path.mkdir(parents=True, exist_ok=True)
    (path / "event.json").write_text(json.dumps(data))
    (path / "thumb.jpg").write_bytes(b"t" * 10)
    if video:
        (path / "play.mp4").write_bytes(b"p" * 100)
    return path


class Fixture(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.events = self.tmp / "events"
        self.events.mkdir()
        # The share itself is a path that does not exist: reading it would fail.
        self.archive = Archive(self.tmp / "no-such-share", self.tmp / "archived", 10**12, log=lambda *a: None)

    def archived(self, data: dict, size=1000):
        self.archive.remember(data["id"], data, {"event.json": 10, "play.mp4": size})

    def index(self):
        made = Index(self.events, self.archive, lambda: {"front": "Front door", "yard": "Back yard"}, log=lambda *a: None)
        made.refresh(True)
        return made

    def story(self):
        """Eleven events over two days and two cameras, of every kind."""
        rows = [
            report("20270112-032110-front", people=[{"who": "unknown"}], tags=("at_door",), level="concern",
                   reason="An unknown person stood at the door.", dark=True),
            report("20270112-081500-front", people=[{"who": "recognised", "name": "Ann Lee"}], tags=("on_driveway",),
                   reason="Ann Lee came home."),
            report("20270112-090000-front", vehicles=2, tags=("on_street",), reason="Two vehicles passed."),
            report("20270112-090500-front", state="empty", reason="Nothing moved."),
            report("20270112-101000-yard", animals=1, level="notable", reason="A cat crossed the yard."),
            report("20270112-154000-yard", people=[{"next": "20270112-154200-yard"}], level="notable",
                   reason="A person with no usable face."),
            report("20270112-154200-yard", people=[{"previous": "20270112-154000-yard", "carried": "Ann Lee"}],
                   reason="Probably Ann Lee."),
            report("20270111-120000-front", people=[{"who": "unknown"}, {"who": "recognised", "name": "Bo"}],
                   reason="Bo and somebody else."),
            report("20270111-130000-front", level="unknown", vehicles=1, tags=("crossed_onto",)),
            report("20270111-140000-yard", state="fluent_only", labels={"person": 2}),
            report("20270111-150000-yard", vehicles=1, feedback=True, reason="A vehicle passed."),
        ]
        for data in rows[:3]:
            local(self.events, data)
        for data in rows[3:]:
            self.archived(data)
        return rows


class Rows(Fixture):
    def test_built_from_local_reports_and_archive_rows_without_the_share(self):
        self.story()
        index = self.index()
        rows = index.newest(500)
        self.assertEqual(len(rows), 11)
        self.assertEqual([r["id"] for r in rows], sorted((r["id"] for r in rows), reverse=True))
        by = {r["id"]: r for r in rows}
        self.assertEqual(by["20270112-032110-front"]["stored"], "local")
        self.assertGreater(by["20270112-032110-front"]["bytes"], 100)
        self.assertEqual(by["20270112-101000-yard"]["stored"], "share")
        self.assertEqual(by["20270112-101000-yard"]["bytes"], 1010)
        self.assertIs(by["20270112-101000-yard"]["available"], False)  # the share is down
        self.assertNotIn("context", by["20270112-101000-yard"])
        self.assertFalse((self.tmp / "no-such-share").exists())

    def test_a_row_says_what_a_list_needs(self):
        self.story()
        by = {r["id"]: r for r in self.index().newest(500)}
        door = by["20270112-032110-front"]
        self.assertEqual(door["kinds"], {"person": 1, "vehicle": 0, "animal": 0})
        self.assertEqual((door["who"], door["whos"]), ("unknown", ["unknown"]))
        self.assertIs(door["night"], True)  # the verdict noted the dark
        self.assertEqual(by["20270112-081500-front"]["who"], "recognised")
        self.assertIs(by["20270112-081500-front"]["night"], False)  # by the clock: 08:15
        self.assertEqual(by["20270112-154000-yard"]["linked"], {"next": "20270112-154200-yard"})
        carried = by["20270112-154200-yard"]
        self.assertEqual((carried["who"], carried["carried"]), ("carried", ["Ann Lee"]))
        self.assertEqual(carried["linked"], {"previous": "20270112-154000-yard"})
        both = by["20270111-120000-front"]
        self.assertEqual((both["who"], both["whos"]), ("recognised", ["recognised", "unknown"]))
        sensed = by["20270111-140000-yard"]  # never analysed: the sensors' count
        self.assertEqual((sensed["kinds"]["person"], sensed["who"]), (2, "noface"))
        self.assertEqual(by["20270112-090500-front"]["kinds"], {"person": 0, "vehicle": 0, "animal": 0})

    def test_night_from_the_analysis_when_there_is_no_verdict(self):
        data = report("20270112-120000-front", people=[{}], level="unjudged")
        data["analysis"]["tracks"][0]["look"] = {"grey": True, "start": [0.1], "end": [0.1], "all": [0.1]}
        local(self.events, data)
        self.assertIs(self.index().newest(1)[0]["night"], True)

    def test_a_link_to_an_event_that_is_gone_is_not_shown(self):
        self.archived(report("20270112-154200-yard", people=[{"previous": "20270112-154000-yard"}]))
        self.assertNotIn("linked", self.index().newest(1)[0])

    def test_the_same_after_a_restart(self):
        self.story()
        first = self.index().newest(500)
        again = Archive(self.tmp / "no-such-share", self.tmp / "archived", 10**12, log=lambda *a: None)
        second = Index(self.events, again, lambda: {}, log=lambda *a: None)
        second.refresh(True)
        self.assertEqual(first, second.newest(500))

    def test_the_old_list_is_capped_at_500(self):
        for n in range(520):
            self.archived(report(f"20270101-{n // 3600:02d}{n // 60 % 60:02d}{n % 60:02d}-front", state="empty"))
        index = self.index()
        self.assertEqual(len(index.newest(9999)), 500)
        self.assertEqual(len(index.newest(100)), 100)
        self.assertEqual(index.state()["events"], 520)


class Current(Fixture):
    def test_follows_a_local_event_to_the_share_and_away(self):
        data = report("20270112-032110-front", state="recording")
        path = local(self.events, data, video=False)
        index = self.index()
        token = index.token()
        self.assertEqual(index.newest(5)[0]["state"], "recording")
        self.assertEqual(index.changes(token, Filter()), {"token": token, "total": 1})

        done = report("20270112-032110-front", people=[{"who": "unknown"}], level="notable")
        (path / "event.json").write_text(json.dumps(done))
        (path / "play.mp4").write_bytes(b"p" * 100)
        index.refresh(True)
        found = index.changes(token, Filter())
        self.assertEqual([r["state"] for r in found["changed"]], ["analysed"])
        self.assertTrue(found["changed"][0]["has_video"])
        self.assertEqual(found["gone"], [])
        token = found["token"]

        self.archived(done)  # the archiver: the row first, then the local folder goes
        shutil.rmtree(path)
        index.refresh(True)
        found = index.changes(token, Filter())
        self.assertEqual([(r["id"], r["stored"]) for r in found["changed"]], [(done["id"], "share")])
        self.assertEqual(found["gone"], [])
        token = found["token"]

        self.archive.forget(done["id"])
        index.refresh(True)
        found = index.changes(token, Filter())
        self.assertEqual((found["changed"], found["gone"], found["total"]), ([], [done["id"]], 0))

    def test_changes_respect_the_filter_and_the_oldest_row_held(self):
        self.story()
        index = self.index()
        token = index.token()
        self.archived(report("20270112-101000-yard", animals=1, level="none", reason="A cat."))
        self.archived(report("20270111-150000-yard", vehicles=1, feedback=False, reason="A vehicle passed."))
        index.refresh(True)
        only = Filter({"level": "notable"})
        self.assertEqual(index.changes(token, only)["gone"], ["20270111-150000-yard", "20270112-101000-yard"])
        found = index.changes(token, Filter(), oldest="20270112-000000-a")
        self.assertEqual([r["id"] for r in found["changed"]], ["20270112-101000-yard"])
        self.assertEqual(len(index.changes(token, Filter())["changed"]), 2)

    def test_an_unknown_or_old_token_asks_for_a_new_start(self):
        self.story()
        index = self.index()
        for token in ("", "nonsense", "abcd1234-1", f"{index.boot}-999999"):
            self.assertIs(index.changes(token, Filter()).get("reset"), True, token)
        index.gone = type(index.gone)(maxlen=2)
        token = index.token()
        for name in ("20270111-150000-yard", "20270111-140000-yard", "20270111-130000-front"):
            self.archive.forget(name)
        index.refresh(True)
        self.assertIs(index.changes(token, Filter()).get("reset"), True)

    def test_a_half_written_report_is_read_on_the_next_look(self):
        path = local(self.events, report("20270112-032110-front"))
        (path / "event.json").write_text("{")
        index = self.index()
        self.assertEqual(index.newest(5), [])
        (path / "event.json").write_text(json.dumps(report("20270112-032110-front")))
        index.refresh(True)
        self.assertEqual(len(index.newest(5)), 1)


def brute(rows, chosen, look=False, q=""):
    """The dashboard's own arithmetic (lib/ui/chips.js, lib/cameras/list.js), written out again."""
    def level(r):
        return "" if r["state"] in ("recording", "recorded") else ((r.get("verdict") or {}).get("level") or "unknown")

    def test(r, group, option):
        if group == "level":
            return level(r) == option
        if group == "has":
            return r["kinds"][option] > 0
        if group == "who":
            if option.startswith("is:"):
                return option[3:].replace("%20", " ") in [*r.get("names", []), *r.get("carried", [])]
            return option in r["whos"]
        if group == "tag":
            return option in (r.get("zones") or {}).get("tags", [])
        return r["camera"] == option

    def passes(r, without=None):
        return all(any(test(r, g, o) for o in values) for g, values in chosen.items() if g != without and values)

    def worth(r):
        return level(r) in ("concern", "notable", "unknown") or "unknown" in r["whos"]

    pool = [r for r in rows if not q or all(w in json.dumps(r).lower() for w in q.lower().split())]
    chipped = [r for r in pool if passes(r)]
    matching = [r for r in chipped if worth(r)] if look else chipped
    counted = [r for r in pool if worth(r)] if look else pool

    def count(group, option):
        return sum(1 for r in counted if passes(r, group) and test(r, group, option))

    return matching, sum(1 for r in chipped if worth(r)), count


class Filters(Fixture):
    def setUp(self):
        super().setUp()
        self.story()
        self.made = self.index()
        self.rows = self.made.newest(500)

    def ids(self, **filters):
        return [r["id"] for r in self.made.page(Filter(filters), limit=500)["events"]]

    def test_each_filter(self):
        self.assertEqual(self.ids(level="concern"), ["20270112-032110-front"])
        self.assertEqual(self.ids(level="concern,notable"),
                         ["20270112-154000-yard", "20270112-101000-yard", "20270112-032110-front"])
        self.assertEqual(self.ids(level="unknown"), ["20270111-140000-yard", "20270111-130000-front"])
        self.assertEqual(self.ids(has="animal"), ["20270112-101000-yard"])
        self.assertEqual(len(self.ids(has="person")), 6)
        self.assertEqual(self.ids(who="unknown"), ["20270112-032110-front", "20270111-120000-front"])
        self.assertEqual(self.ids(who="carried"), ["20270112-154200-yard"])
        self.assertEqual(self.ids(who="recognised"), ["20270112-081500-front", "20270111-120000-front"])
        self.assertEqual(self.ids(who="is:Ann%20Lee"), ["20270112-154200-yard", "20270112-081500-front"])
        self.assertEqual(self.ids(who="noface"), ["20270112-154000-yard", "20270111-140000-yard"])
        self.assertEqual(self.ids(tag="at_door,crossed_onto"), ["20270112-032110-front", "20270111-130000-front"])
        self.assertEqual(len(self.ids(cam="yard")), 5)
        self.assertEqual(len(self.ids(cam="yard,front")), 11)
        self.assertEqual(self.ids(cam="yard", has="person", level="none"), ["20270112-154200-yard"])

    def test_the_tags_of_doorway_and_passage_lines_filter_and_count(self):
        local(self.events, report("20270113-070000-front", people=[{}], tags=("at_door", "came_out"),
                                  reason="A person left."))
        local(self.events, report("20270113-071000-front", people=[{"who": "unknown"}], tags=("went_in",),
                                  level="notable", reason="An unknown person."))
        local(self.events, report("20270113-072000-yard", vehicles=1, tags=("came_into_view", "went_out_of_view"),
                                  reason="A vehicle."))
        made = self.index()
        ids = lambda **filters: [r["id"] for r in made.page(Filter(filters), limit=500)["events"]]  # noqa: E731
        self.assertEqual(ids(tag="came_out"), ["20270113-070000-front"])
        self.assertEqual(ids(tag="went_in"), ["20270113-071000-front"])
        self.assertEqual(ids(tag="came_into_view"), ["20270113-072000-yard"])
        self.assertEqual(ids(tag="went_out_of_view"), ["20270113-072000-yard"])
        self.assertEqual(ids(tag="came_out,went_in"), ["20270113-071000-front", "20270113-070000-front"])
        self.assertEqual(ids(tag="went_in", level="none"), [])
        # A boundary's tags are for boundaries alone.
        self.assertEqual(ids(tag="crossed_onto"), ["20270111-130000-front"])
        self.assertEqual(ids(tag="crossed_off"), [])
        counted = made.counts(Filter({}))["groups"]["tag"]
        self.assertEqual({k: counted[k] for k in ("came_out", "went_in", "came_into_view", "went_out_of_view",
                                                  "crossed_onto", "at_door")},
                         {"came_out": 1, "went_in": 1, "came_into_view": 1, "went_out_of_view": 1,
                          "crossed_onto": 1, "at_door": 2})
        self.assertEqual(made.counts(Filter({"tag": "came_out"}))["matched"], 1)
        # The words of each tag can be searched, and a vehicle that came into view is not folded away.
        self.assertEqual(ids(q="came out of the house"), ["20270113-070000-front"])
        self.assertEqual(ids(q="went into the house"), ["20270113-071000-front"])
        self.assertEqual(ids(q="came into view"), ["20270113-072000-yard"])
        self.assertNotIn("20270113-072000-yard", ids(quiet="1"))
        self.assertEqual(listing.PLACE_WORDS["crossed_onto"], "came onto the property")
        self.assertEqual(listing.PLACE_WORDS["crossed_off"], "left the property")
        self.assertEqual(listing.ON_THE_PROPERTY[:4], ("at_door", "on_property", "on_driveway", "in_other"))

    def test_worth_a_look(self):
        self.assertEqual(self.ids(look="1"), [
            "20270112-154000-yard", "20270112-101000-yard", "20270112-032110-front",
            "20270111-140000-yard", "20270111-130000-front", "20270111-120000-front"])

    def test_quiet_and_nothing_moving(self):
        # A vehicle the owner answered about is not quiet. One that came onto the property is not either.
        self.assertEqual(self.ids(quiet="1"), ["20270112-090500-front", "20270112-090000-front"])
        self.assertEqual(len(self.ids(quiet="0")), 9)
        self.assertEqual(self.ids(still="1"), ["20270112-090500-front"])
        self.assertEqual(len(self.ids(still="0")), 10)

    def test_search_over_names_cameras_and_reasons(self):
        self.assertEqual(self.ids(q="ann"), ["20270112-154200-yard", "20270112-081500-front"])
        self.assertEqual(len(self.ids(q="back yard")), 5)  # the camera's name
        self.assertEqual(self.ids(q="cat yard"), ["20270112-101000-yard"])
        self.assertEqual(self.ids(q="stood at the door"), ["20270112-032110-front"])
        self.assertEqual(self.ids(q="came onto the property"), ["20270111-130000-front"])
        self.assertEqual(self.ids(q="nothing moved"), ["20270112-090500-front"])
        self.assertEqual(self.ids(q="2 vehicles on the street"), ["20270112-090000-front"])
        self.assertEqual(self.ids(q="zebra"), [])

    def test_days(self):
        self.assertEqual(len(self.ids(**{"from": "20270112"})), 7)
        self.assertEqual(len(self.ids(to="20270111")), 4)
        self.assertEqual(len(self.ids(**{"from": "2027-01-11", "to": "2027-01-11"})), 4)
        self.assertEqual(len(self.ids(**{"from": "tomorrow"})), 11)  # not a day: ignored

    def test_counts_equal_the_dashboards_arithmetic(self):
        cases = [
            ({}, False), ({"level": ["notable"]}, False), ({"cam": ["yard"], "has": ["person"]}, False),
            ({"who": ["unknown", "is:Ann%20Lee"]}, False), ({"tag": ["at_door"], "level": ["concern", "none"]}, True),
            ({"cam": ["front"]}, True), ({}, True),
        ]
        for chosen, look in cases:
            matching, looks, count = brute(self.rows, chosen, look)
            found = self.made.counts(Filter({**{g: ",".join(v) for g, v in chosen.items()}, "look": "1" if look else ""}))
            self.assertEqual(found["matched"], len(matching), (chosen, look))
            self.assertEqual(found["look"], looks, (chosen, look))
            self.assertEqual(found["total"], 11)
            for group, options in (("level", listing.LEVELS), ("has", listing.KINDS), ("who", listing.WHO),
                                   ("tag", ("at_door", "on_street", "crossed_onto", "on_driveway")),
                                   ("cam", ("front", "yard")), ("who", ("is:Ann%20Lee", "is:Bo"))):
                for option in options:
                    self.assertEqual(found["groups"][group].get(option, 0), count(group, option), (chosen, look, group, option))
            self.assertEqual(sum(day["events"] for day in found["days"]), len(matching))
            self.assertEqual(found["worth"], sum(day["worth"] for day in found["days"]))
        everything = self.made.counts(Filter())
        self.assertEqual(everything["days"], [{"day": "20270112", "events": 7, "worth": 3},
                                               {"day": "20270111", "events": 4, "worth": 3}])
        self.assertEqual((everything["people"], everything["cameras"]), (["Ann Lee", "Bo"], ["front", "yard"]))
        self.assertEqual(everything["bytes"], sum(r["bytes"] for r in self.rows))

    def test_a_selection_is_ids_or_a_filter_less_some(self):
        every = self.made.ids(Filter({"cam": "yard"}))
        self.assertEqual(len(every), 5)
        less = self.made.ids(Filter({"cam": "yard"}), without=every[:2])
        self.assertEqual(less, every[2:])
        self.assertEqual(self.made.ids(ids=["20270111-150000-yard", "nope", "20270112-032110-front"]),
                         ["20270112-032110-front", "20270111-150000-yard"])
        found = self.made.selection(self.made.ids(Filter()))
        self.assertEqual(found["unavailable"], 8)  # the share is down: only the local three count
        self.assertEqual((found["events"], found["flagged"], found["people"], found["none"]), (11, 1, 2, 2))
        self.archive.down = False
        found = self.made.selection(self.made.ids(Filter()))
        self.assertEqual((found["unavailable"], found["none"], found["flagged"], found["people"]), (0, 6, 3, 6))
        self.assertEqual((found["judged"], found["right"]), (9, 1))
        self.assertEqual(found["bytes"], sum(r["bytes"] for r in self.rows))

    def test_explicit_ids_ignore_the_filters(self):
        found = self.made.page(Filter({"cam": "front"}), ids=["20270111-150000-yard", "20270112-999999-zz"])
        self.assertEqual([r["id"] for r in found["events"]], ["20270111-150000-yard"])


class Paging(Fixture):
    DAYS = 20
    PER_DAY = 65

    def setUp(self):
        super().setUp()
        for day in range(self.DAYS):
            for n in range(self.PER_DAY):
                name = f"202701{day + 1:02d}-{n // 60:02d}{n % 60:02d}00-{'front' if n % 2 else 'yard'}"
                self.archived(report(name, state="empty") if n % 5 else report(name, people=[{}], level="notable"))
        self.made = self.index()

    def test_pages_by_cursor_reach_every_event_once(self):
        seen, before, pages = [], "", 0
        while True:
            found = self.made.page(Filter(), before, 50)
            seen += [r["id"] for r in found["events"]]
            pages += 1
            before = found["next"]
            if not before:
                break
        self.assertEqual(len(seen), self.DAYS * self.PER_DAY)  # 1,300: well past 500
        self.assertEqual(seen, sorted(set(seen), reverse=True))
        self.assertEqual(pages, 26)
        self.assertEqual(found["total"], 1300)

    def test_whole_days(self):
        found = self.made.page(Filter(), "", 50, whole_days=True)
        self.assertEqual(len(found["events"]), 65)
        self.assertEqual({r["id"][:8] for r in found["events"]}, {"20270120"})
        second = self.made.page(Filter(), found["next"], 50, whole_days=True)
        self.assertEqual({r["id"][:8] for r in second["events"]}, {"20270119"})
        third = self.made.page(Filter(), second["next"], 70, whole_days=True)
        self.assertEqual(len(third["events"]), 130)

    def test_a_filtered_page_and_its_end(self):
        found = self.made.page(Filter({"level": "notable", "cam": "yard"}), "", 500)
        self.assertEqual(len(found["events"]), 140)
        self.assertIsNone(found["next"])
        counts = self.made.counts(Filter({"level": "notable", "cam": "yard"}))
        self.assertEqual((counts["matched"], counts["total"]), (140, 1300))
        self.assertEqual(counts["groups"]["cam"], {"yard": 140, "front": 120})

    def test_quick_enough_for_thousands(self):
        for day in range(20, 28):
            for n in range(500):
                name = f"202702{day:02d}-{n // 60:02d}{n % 60:02d}00-front"
                self.archived(report(name, vehicles=1, tags=("on_street",)))
        started = time.perf_counter()
        made = self.index()
        built = time.perf_counter() - started
        self.assertEqual(made.state()["events"], 5300)
        timed = {}
        for what, work in (
            ("page", lambda: made.page(Filter(), "", 50, whole_days=True)),
            ("deep page", lambda: made.page(Filter({"has": "person"}), "20270102-000000-a", 50)),
            ("counts", lambda: made.counts(Filter({"cam": "front", "q": "vehicle"}))),
            ("no change", lambda: made.changes(made.token(), Filter())),
        ):
            made.scanned = 0  # with the look at the folders
            started = time.perf_counter()
            work()
            timed[what] = round((time.perf_counter() - started) * 1000, 1)
        print(f"\nindex of 5,300 events: built in {built:.2f} s; ms per request: {timed}")
        self.assertLess(built, 20)
        self.assertLess(max(timed.values()), 1500)


class Routes(unittest.IsolatedAsyncioTestCase):
    """The list routes of the worker, on invented reports."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        live.EVENTS.mkdir()
        for n in range(130):
            name = f"202701{10 + n // 60:02d}-00{n % 60:02d}00-{'front' if n % 3 else 'yard'}"
            local(live.EVENTS, report(name, people=[{"who": "unknown"}], level="notable") if n % 10 == 0 else report(name, state="empty"))
        self.state = live.State()
        self.app = live.build_app(self.state)

    async def get(self, path, query=""):
        status, _, body = await call(self.app, "GET", path, query)
        self.assertEqual(status, 200, body)
        return body

    async def test_the_old_list_keeps_its_shape(self):
        rows = await self.get("/events", "limit=7")
        self.assertIsInstance(rows, list)
        self.assertEqual(len(rows), 7)
        self.assertEqual(rows[0]["id"], "20270112-000900-yard")
        for key in ("id", "camera", "state", "started_at", "duration_ms", "labels", "names", "tracks", "faces",
                    "has_video", "stored", "kinds", "who", "night", "bytes"):
            self.assertIn(key, rows[0])
        self.assertNotIn("context", rows[0])
        self.assertEqual(len(await self.get("/events")), 100)
        self.assertEqual(len(await self.get("/events", "limit=9999")), 130)

    async def test_pages_counts_and_changes(self):
        first = await self.get("/events/page", "limit=20&days=1&counts=1")
        # Twenty at least, then on to the end of the day the twentieth is in.
        self.assertEqual({r["id"][:8] for r in first["events"]}, {"20270112", "20270111"})
        self.assertEqual((len(first["events"]), first["total"], first["counts"]["matched"]), (70, 130, 130))
        self.assertEqual(first["counts"]["groups"]["level"], {"concern": 0, "notable": 13, "none": 117, "unknown": 0})
        second = await self.get("/events/page", f"limit=20&days=1&before={first['next']}")
        self.assertEqual((len(second["events"]), second["events"][0]["id"][:8], second["next"]), (60, "20270110", None))
        some = await self.get("/events/page", "level=notable&cam=yard&limit=3")
        self.assertEqual(len(some["events"]), 3)
        self.assertTrue(all(r["camera"] == "yard" and r["verdict"]["level"] == "notable" for r in some["events"]))
        counted = await self.get("/events/counts", "level=notable&cam=yard")
        self.assertEqual((counted["matched"], counted["groups"]["cam"]), (5, {"yard": 5, "front": 8}))
        self.assertEqual(counted["filter"], {"level": ["notable"], "cam": ["yard"]})
        named = await self.get("/events/page", "ids=20270110-000000-yard,20270110-000100-front,nope&cam=nowhere")
        self.assertEqual([r["id"] for r in named["events"]], ["20270110-000100-front", "20270110-000000-yard"])
        self.assertEqual((await call(self.app, "GET", "/events/page", "before=x"))[0], 422)

        quiet = await self.get("/events/changes", f"since={first['token']}")
        self.assertEqual(quiet, {"token": first["token"], "total": 130})
        shutil.rmtree(live.EVENTS / "20270110-000100-front")
        local(live.EVENTS, report("20270112-100000-front", people=[{}], level="concern"))
        self.state.index.scanned = 0
        moved = await self.get("/events/changes", f"since={first['token']}&level=concern")
        self.assertEqual(([r["id"] for r in moved["changed"]], moved["gone"]), (["20270112-100000-front"], ["20270110-000100-front"]))
        self.assertEqual((moved["total"], moved["counts"]["matched"], moved["counts"]["total"]), (130, 1, 130))
        self.assertIs((await self.get("/events/changes", "since=old-1"))["reset"], True)
        health = await self.get("/health")
        self.assertEqual((health["index"]["events"], health["index"]["token"]), (130, moved["token"]))

    async def test_a_selection_by_ids_or_by_filter(self):
        status, _, found = await call(self.app, "POST", "/events/selection", body={"filter": {"level": "notable"}, "list": True})
        self.assertEqual((status, found["events"], found["flagged"], found["people"], len(found["ids"])), (200, 13, 13, 13, 13))
        less = (await call(self.app, "POST", "/events/selection", body={"filter": {"level": "notable"}, "except": found["ids"][:3]}))[2]
        self.assertEqual((less["events"], "ids" in less), (10, False))
        named = (await call(self.app, "POST", "/events/selection", body={"ids": ["20270110-000100-front", "nope"]}))[2]
        self.assertEqual((named["events"], named["none"], named["bytes"] > 0), (1, 1, True))
        for body in ({}, {"ids": "x"}, {"filter": {}, "except": "x"}):
            self.assertEqual((await call(self.app, "POST", "/events/selection", body=body or {"x": 1}))[0], 422)


if __name__ == "__main__":
    unittest.main()
