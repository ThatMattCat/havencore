"""Recent events and continuations. Hand-written reports, no video, no model."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from haven_camera import archive, context, live, verdict

RED = [1.0] + [0.0] * 13 + [1.0] + [0.0] * 13
BLUE = [0.0] * 5 + [1.0] + [0.0] * 8 + [0.0] * 5 + [1.0] + [0.0] * 8
SPOT = [0.40, 0.40, 0.46, 0.80]
NEAR = [0.41, 0.40, 0.47, 0.80]
FAR = [0.80, 0.40, 0.86, 0.80]


def track(name, start, end, first=SPOT, last=None, label="person", look=RED, grey=False, **more):
    row = {
        "id": name, "label": label, "static": False,
        "points": [{"t": start, "box": first, "score": 0.9}, {"t": end, "box": last or first, "score": 0.9}],
        **more,
    }
    if look:
        row["look"] = {"start": look, "end": look, "all": look, "grey": grey, "samples": 9}
    return row


def subject(*tracks, **more):
    first = tracks[0]
    return {"id": "s" + first["id"], "label": first["label"], "tracks": [t["id"] for t in tracks],
            "static": False, **more}


def named(name="Alex"):
    return {"faces": ["f"], "face_result": "recognised", "name": name, "confidence": 0.9}


UNKNOWN = {"faces": ["f"], "face_result": "unknown_person"}


def event(clock, tracks, subjects, camera="yard", length=60000, pre=30000, day="2026-12-24"):
    """An event whose clip begins at `clock` (HH:MM:SS, UTC)."""
    hour, minute, second = (int(v) for v in clock.split(":"))
    trigger = hour * 3600 + minute * 60 + second + pre // 1000
    started = f"{day}T{trigger // 3600:02d}:{trigger % 3600 // 60:02d}:{trigger % 60:02d}+00:00"
    return {
        "id": f"{day.replace('-', '')}-{clock.replace(':', '')}-{camera}", "camera": camera,
        "state": "analysed", "started_at": started, "pre_roll_ms": pre, "duration_ms": length,
        "analysis": {"size": [4608, 1728], "tracks": list(tracks), "subjects": list(subjects)},
    }


def one(clock, name, start=500, end=59500, extra=None, camera="yard", **more):
    """An event with one person standing on the usual spot."""
    row = track(name, start, end, **more)
    return event(clock, [row], [subject(row, **(extra or {}))], camera=camera)


def briefs(*events):
    return [context.brief(e) for e in events]


class Brief(unittest.TestCase):
    def test_a_summary_holds_what_other_events_need(self):
        car = {"id": "c", "label": "vehicle", "type": "car", "static": False,
               "points": [{"t": 1000, "box": SPOT}, {"t": 9000, "box": FAR}],
               "zones": {"stays": [{"kind": "driveway", "name": "Drive", "from": 0, "to": 1, "ms": 1}],
                         "crossings": [{"name": "Entrance", "direction": "off", "t": 5000}]}}
        walker = track("a", 2000, 30000, SPOT, FAR)
        scenery = {**track("z", 0, 60000), "static": True}
        data = event("08:00:00", [walker, car, scenery],
                     [subject(walker, **named()), subject(car, type="car", zones=car["zones"]),
                      subject(scenery, static=True)])
        found = context.brief(data)
        self.assertEqual((found["v"], found["camera"], found["to"] - found["from"]), (context.VERSION, "yard", 60000))
        person, vehicle = found["subjects"]
        self.assertEqual((person["who"], person["name"], person["end"] - person["start"]), ("recognised", "Alex", 28000))
        self.assertEqual((person["first"], person["last"]), (SPOT, FAR))
        self.assertEqual(person["look"]["grey"], False)
        self.assertEqual((vehicle["crossed"], vehicle["lines"], vehicle["areas"]), (["off"], ["Entrance"], ["driveway"]))
        self.assertNotIn("look", vehicle)
        # The clip began 30 s before the trigger.
        self.assertEqual(person["start"] - found["from"], 2000)

    def test_an_event_that_was_never_analysed_has_none(self):
        self.assertIsNone(context.brief({"id": "e", "camera": "yard", "started_at": "2026-12-24T08:00:00+00:00"}))

    def test_older_events_without_subjects_use_their_tracks(self):
        data = event("08:00:00", [track("a", 0, 9000)], [])
        del data["analysis"]["subjects"]
        self.assertEqual([s["id"] for s in context.brief(data)["subjects"]], ["a"])


class Links(unittest.TestCase):
    """The six back yard events of 2026-12-24 in small: one person, same spot."""

    def pair(self, gap_s=54, **later):
        first = one("15:40:00", "a")
        second_clock = 15 * 3600 + 40 * 60 + 60 + gap_s
        clock = f"{second_clock // 3600:02d}:{second_clock % 3600 // 60:02d}:{second_clock % 60:02d}"
        second = one(clock, "b", start=0, end=59000, **later)
        return briefs(first, second)

    def test_the_same_spot_and_colours_a_minute_later_is_a_continuation(self):
        earlier, later = self.pair()
        ((a, b, found),) = context.link(earlier, later)
        self.assertEqual((a, b), ("sa", "sb"))
        self.assertEqual(found["gap_ms"], 54500)
        self.assertEqual(found["distance"], 0.0)
        self.assertGreaterEqual(found["strength"], 0.8)
        self.assertIn("54 s apart", found["why"])
        self.assertIn("clothing colours alike 1.00", found["why"])

    def test_too_long_after(self):
        self.assertEqual(context.link(*self.pair(gap_s=271)), [])

    def test_somewhere_else_is_not_linked_however_soon(self):
        self.assertEqual(context.link(*self.pair(gap_s=5, first=FAR)), [])

    def test_other_clothes_are_not_linked(self):
        self.assertEqual(context.link(*self.pair(look=BLUE)), [])

    def test_faces_recognised_as_different_people_are_never_linked(self):
        first = one("15:40:00", "a", extra=named("Alex"))
        second = one("15:41:01", "b", start=0, extra=named("Sam"))
        self.assertEqual(context.link(*briefs(first, second)), [])
        again = one("15:41:01", "b", start=0, extra=named("Alex"), look=BLUE)
        ((_, _, found),) = context.link(*briefs(first, again))
        self.assertEqual((found["evidence"]["face"], found["strength"]), ("same", 0.9))

    def test_infrared_links_only_across_a_short_break(self):
        self.assertEqual(context.link(*self.pair(gap_s=54, grey=True)), [])
        first = one("15:40:00", "a", grey=True)
        second = one("15:41:01", "b", start=0, grey=True)
        ((_, _, found),) = context.link(*briefs(first, second))
        self.assertTrue(found["evidence"]["grey"])

    def test_a_person_is_not_linked_to_an_animal_and_vehicles_never(self):
        first = one("15:40:00", "a")
        cat = one("15:41:10", "b", start=0, label="animal")
        self.assertEqual(context.link(*briefs(first, cat)), [])
        car = one("15:40:00", "a", label="vehicle")
        car2 = one("15:41:10", "b", start=0, label="vehicle")
        self.assertEqual(context.link(*briefs(car, car2)), [])

    def test_two_rivals_leave_both_unlinked(self):
        first = one("15:40:00", "a")
        b, c = track("b", 0, 20000, NEAR), track("c", 21000, 40000, SPOT)
        second = event("15:41:10", [b, c], [subject(b), subject(c)])
        self.assertEqual(context.link(*briefs(first, second)), [])

    def test_other_cameras_are_never_linked(self):
        first = one("15:40:00", "a")
        second = one("15:41:10", "b", start=0, camera="front")
        self.assertEqual(context.link(*briefs(first, second)), [])
        self.assertEqual(context.build(briefs(second)[0], briefs(first))["links"], {})

    def test_still_scenery_is_never_linked(self):
        first = one("15:40:00", "a")
        second = one("15:41:10", "b", start=0)
        second["analysis"]["subjects"][0]["static"] = True
        self.assertEqual(context.link(*briefs(first, second)), [])


class Around(unittest.TestCase):
    def chain(self):
        """Four events on one spot. The person is recognised in the third only."""
        return [
            one("15:40:00", "a"),
            one("15:41:54", "b", start=0),
            one("15:43:50", "c", start=0, extra=named()),
            one("15:45:40", "d", start=0),
        ]

    def test_links_go_on_both_events(self):
        events = self.chain()
        rows = briefs(*events)
        found = context.build(rows[1], [rows[0], rows[2], rows[3]])
        mine = found["links"]["sb"]
        self.assertEqual((mine["continues_from"]["event"], mine["continues_from"]["subject"]), (events[0]["id"], "sa"))
        self.assertEqual((mine["continues_in"]["event"], mine["continues_in"]["subject"]), (events[2]["id"], "sc"))
        self.assertEqual(found["neighbours"][events[0]["id"], "sa"]["continues_in"]["subject"], "sb")
        self.assertEqual(found["neighbours"][events[2]["id"], "sc"]["continues_from"]["subject"], "sb")
        self.assertNotIn((events[3]["id"], "sd"), found["neighbours"])

    def test_a_name_is_carried_along_the_links_in_both_directions(self):
        events = self.chain()
        rows = briefs(*events)
        for index, (direction, hops) in {0: ("later", 2), 1: ("later", 1), 3: ("earlier", 1)}.items():
            found = context.build(rows[index], [r for r in rows if r is not rows[index]])
            carried = found["links"]["s" + "abcd"[index]]["carried"]
            self.assertEqual((carried["name"], carried["event"], carried["direction"], carried["hops"]),
                             ("Alex", events[2]["id"], direction, hops))
        # The recognised subject carries nothing: its own recognition stands.
        own = context.build(rows[2], [rows[0], rows[1], rows[3]])["links"]["sc"]
        self.assertNotIn("carried", own)

    def test_carried_names_never_touch_the_subject_itself(self):
        events = self.chain()
        rows = briefs(*events)
        found = context.build(rows[3], rows[:3])
        analysis = copy.deepcopy(events[3]["analysis"])
        self.assertTrue(context.apply(analysis, found["links"]))
        row = analysis["subjects"][0]
        self.assertEqual(row["carried"]["name"], "Alex")
        for key in ("name", "confidence", "face_result", "faces"):
            self.assertNotIn(key, row)
        self.assertEqual(context.who_of(row), ("no_usable_face", None))
        self.assertFalse(context.apply(analysis, found["links"]))  # nothing new the second time
        # The summary carries the link, so the next event can follow it.
        self.assertEqual(context.brief({**events[3], "analysis": analysis})["subjects"][0]["carried"]["name"], "Alex")
        self.assertTrue(context.apply(analysis, {}))
        self.assertNotIn("carried", row)
        self.assertNotIn("continues_from", row)

    def test_two_names_on_one_chain_carry_neither(self):
        events = self.chain()
        events[0]["analysis"]["subjects"][0].update(named("Sam"))
        # Sam, then somebody with no face, then Alex: the links stand on
        # place and clothing, but nobody's name goes onto the one between.
        rows = briefs(*events)
        found = context.build(rows[1], [rows[0], rows[2], rows[3]])
        self.assertIn("continues_from", found["links"]["sb"])
        self.assertNotIn("carried", found["links"]["sb"])

    def test_a_stale_link_on_a_neighbour_is_removed(self):
        events = self.chain()[:2]
        events[0]["analysis"]["subjects"][0]["continues_in"] = {"event": events[1]["id"], "subject": "sold"}
        events[1]["analysis"]["tracks"][0]["look"] = {"start": BLUE, "end": BLUE, "all": BLUE, "grey": False}
        rows = briefs(*events)
        found = context.build(rows[1], [rows[0]])
        self.assertEqual(found["links"], {})
        self.assertEqual(found["neighbours"], {(events[0]["id"], "sa"): {"continues_in": None}})
        analysis = events[0]["analysis"]
        self.assertTrue(context.patch(analysis, "sa", {"continues_in": None}))
        self.assertNotIn("continues_in", analysis["subjects"][0])

    def test_recently_lists_other_events_by_time_only(self):
        car = {"id": "c", "label": "vehicle", "type": "car", "static": False,
               "points": [{"t": 1000, "box": SPOT}, {"t": 9000, "box": FAR}]}
        zones = {"stays": [], "crossings": [{"name": "Driveway Entrance 2", "direction": "off", "t": 5000}]}
        leaving = event("08:25:16", [car], [subject(car, type="car", zones=zones)], camera="front", length=34000)
        seen = one("08:24:12", "a", camera="front", extra=named())
        street = event("08:20:00", [car], [subject(car, type="car")], camera="front")
        yard = one("08:16:00", "y", camera="yard", extra=UNKNOWN)
        old = one("08:00:00", "o", camera="front")
        rows = briefs(leaving, seen, street, yard, old)
        found = context.build(rows[0], rows[1:])
        self.assertEqual([r["event"] for r in found["recent"]], [seen["id"], yard["id"]])
        first, second = found["recent"]
        self.assertEqual((first["camera"], first["ago_s"], first["people"]), ("front", 4, [{"who": "recognised", "name": "Alex"}]))
        self.assertEqual((second["camera"], second["people"]), ("yard", [{"who": "unknown"}]))
        self.assertEqual(found["links"], {})
        # The other way round: the car leaving is recent for what comes after.
        later = one("08:29:11", "p", camera="front")
        found = context.build(context.brief(later), rows)
        self.assertEqual(found["recent"][0]["vehicles"], [{"type": "car", "crossed": ["off"], "lines": ["Driveway Entrance 2"]}])

    def test_separate_earlier_visits_by_an_unidentified_person_are_counted(self):
        first = one("14:10:00", "a", extra=UNKNOWN)
        second = one("14:30:00", "b")
        third = one("14:31:55", "c", start=0)  # carries on from the second: one visit
        known = one("14:40:00", "k", extra=named())
        other = one("14:45:00", "x", camera="front")
        long_ago = one("13:00:00", "l")
        now = one("15:00:00", "n")
        rows = briefs(now, first, second, third, known, other, long_ago)
        found = context.build(rows[0], rows[1:])
        self.assertEqual([v["event"] for v in found["visits"]], [first["id"], second["id"]])

    def test_a_visit_that_runs_into_this_event_is_not_an_earlier_visit(self):
        events = self.chain()
        for row in events:
            row["analysis"]["subjects"][0].pop("name", None)
            row["analysis"]["subjects"][0].pop("face_result", None)
        rows = briefs(*events)
        self.assertEqual(context.build(rows[3], rows[:3])["visits"], [])

    def test_the_window(self):
        this, near, far = briefs(one("15:00:00", "n"), one("14:05:00", "a"), one("13:58:00", "b"))
        self.assertTrue(context.window(this, near))
        self.assertFalse(context.window(this, far))
        after, later = briefs(one("15:02:30", "c"), one("16:02:00", "d"))
        self.assertTrue(context.window(this, after))
        self.assertFalse(context.window(this, later))


def judged(events, index, notes=""):
    """(facts, message) for one of several events, with the others around it."""
    rows = briefs(*events)
    found = context.build(rows[index], [r for r in rows if r is not rows[index]])
    facts = verdict.facts(events[index], False, found)
    return facts, verdict.describe(facts, notes)[0]


class Message(unittest.TestCase):
    """What the verdict model is told about the neighbours."""

    def test_a_carried_name_is_described_as_probable_never_as_a_recognition(self):
        events = Around().chain()
        facts, text = judged(events, 3)
        person = facts["subjects"][0]
        self.assertEqual((person["who"], person["name"]), ("no_usable_face", None))
        self.assertEqual((person["carried"]["name"], person["carried"]["direction"]), ("Alex", "earlier"))
        self.assertIn("Identity: no usable face, so it is not known who this is.", text)
        self.assertIn("Carried over: probably the same person as in the event at 15:43 on this camera, 1 link earlier", text)
        self.assertIn("who was recognised there by face as Alex. This is not a recognition in this event.", text)
        self.assertNotIn("Identity: recognised", text)
        # Two links away, and from a later event.
        _, text = judged(events, 0)
        self.assertIn("2 links later", text)
        self.assertIn("Probably the same person as in the event 54 s later on this camera", text)

    def test_a_continuation_without_a_name_says_who_the_other_was(self):
        events = Around().chain()[:2]
        facts, text = judged(events, 1)
        self.assertEqual(facts["subjects"][0]["earlier"]["seconds"], 54)
        self.assertNotIn("carried", facts["subjects"][0])
        self.assertIn("Probably the same person as in the event 54 s earlier on this camera (same place and colours, link", text)
        self.assertIn("who had no usable face there either.", text)
        self.assertNotIn("Carried over", text)

    def test_recently_and_the_car_that_leaves_after_the_owner_was_seen(self):
        car = {"id": "c", "label": "vehicle", "type": "car", "static": False,
               "points": [{"t": 1000, "box": SPOT}, {"t": 9000, "box": FAR}]}
        zones = {"stays": [], "tags": ["crossed_off"],
                 "crossings": [{"name": "Driveway Entrance 2", "direction": "off", "t": 5000}]}
        leaving = event("08:25:16", [car], [subject(car, type="car", zones=zones)], camera="front", length=34000)
        leaving["analysis"]["zones"] = {"revision": 5, "areas": [], "lines": [{"name": "Driveway Entrance 2"}]}
        seen = one("08:24:12", "a", camera="front", extra=named())
        facts, text = judged([leaving, seen], 0)
        self.assertIsNone(verdict.rule(facts))
        self.assertEqual(facts["recent"][0]["people"], [{"who": "recognised", "name": "Alex"}])
        self.assertIn("Recently, by time only (other events that ended in the 10 minutes before this one):", text)
        self.assertIn("- 08:24 on front, ended 4 s before: a person recognised by face as Alex.", text)
        # The other way round the car is the recent thing.
        _, text = judged([one("08:26:30", "p", camera="front"), leaving], 0)
        self.assertIn("a vehicle (car) left the property over Driveway Entrance 2.", text)

    def test_nothing_recent_is_said_too(self):
        facts, text = judged([one("15:40:00", "a")], 0)
        self.assertEqual((facts["recent"], facts["visits"]), ([], []))
        self.assertIn("Recently: no other event with a person", text)
        self.assertNotIn("Earlier separate visits", text)

    def test_repeated_visits_are_counted_for_the_model(self):
        events = [one("15:00:00", "n"), one("14:10:00", "a", extra=UNKNOWN), one("14:30:00", "b")]
        facts, text = judged(events, 0)
        self.assertEqual(len(facts["visits"]), 2)
        self.assertIn("Earlier separate visits by an unidentified person on this camera in the last 60 minutes: 2 (", text)

    def test_context_is_part_of_the_fingerprint_and_of_the_kept_facts(self):
        events = Around().chain()
        alone = verdict.facts(events[3], False)
        facts, text = judged(events, 3)
        self.assertNotEqual(verdict.basis(alone, ""), verdict.basis(facts, ""))
        kept = verdict._kept(facts)
        self.assertEqual(kept["subjects"][0]["carried"]["name"], "Alex")
        self.assertEqual(kept["subjects"][0]["who"], "no_usable_face")
        # The same person a moment earlier is said with the subject, not under Recently.
        self.assertEqual(kept["recent"], [])
        self.assertIn("Recently: no other event", text)

    def test_recently_leaves_out_the_subjects_own_earlier_pieces(self):
        events = Around().chain()
        other = track("x", 0, 20000, FAR, look=BLUE)
        events[2]["analysis"]["tracks"].append(other)
        events[2]["analysis"]["subjects"].append(subject(other, **UNKNOWN))
        facts, text = judged(events, 3)
        self.assertEqual([r["people"] for r in facts["recent"]], [[{"who": "unknown"}]])
        self.assertIn("a person with an unknown face.", text)
        self.assertNotIn("a person recognised by face as Alex.", text)
        self.assertIn("who was recognised there by face as Alex. This is not a recognition", text)

    def test_the_guidance_lowers_and_raises(self):
        for words in ("Recently", "Carried over", "Never write that the subject was recognised",
                      "Earlier separate visits by an unidentified person", "raise the level by one",
                      "by time only"):
            self.assertIn(words, verdict.SYSTEM)
        self.assertTrue(verdict.SYSTEM.isascii())


class Answering:
    """A model that answers every question the same way and keeps the questions."""

    name = "test-model"

    def __init__(self, level="none"):
        self.level = level
        self.asked = []

    def ask(self, system, user, pictures=(), schema=None, name="verdict", timeout=None):
        self.asked.append(user)
        return json.dumps({"level": self.level, "subject": "S1", "reason": "A person was in view in daylight."})


class Worker(unittest.IsolatedAsyncioTestCase):
    """Links are stored on both events, and a change is followed by a new verdict."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.patches = [
            mock.patch.object(live, "EVENTS", root / "events"),
            mock.patch.object(live, "MEDIA", root),
            mock.patch.object(live, "VERDICT_PAUSE_S", 0),
        ]
        for patch in self.patches:
            patch.start()
        self.events = Around().chain()
        for data in self.events:
            folder = root / "events" / data["id"]
            folder.mkdir(parents=True)
            (folder / "play.mp4").write_bytes(b"video")
            (folder / "event.json").write_text(json.dumps(data))
        self.state = live.State()
        self.state.model = Answering()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.tmp.cleanup()

    def stored(self, index):
        return json.loads((live.EVENTS / self.events[index]["id"] / "event.json").read_text())

    def subject(self, index):
        return self.stored(index)["analysis"]["subjects"][0]

    async def drain(self):
        """Judge whatever the worker queued, as its verdict loop would."""
        done = []
        while not self.state.verdicts.empty():
            name, _ = self.state.verdicts.get_nowait()
            done.append((name, await live.judge_event(self.state, name)))
        return done

    async def test_judging_one_event_links_it_on_both_sides(self):
        ids = [e["id"] for e in self.events]
        self.assertEqual(await live.judge_event(self.state, ids[1]), "judged")
        mine = self.subject(1)
        self.assertEqual((mine["continues_from"]["event"], mine["continues_in"]["event"]), (ids[0], ids[2]))
        self.assertEqual((mine["carried"]["name"], mine["carried"]["direction"]), ("Alex", "later"))
        for key in ("name", "face_result", "confidence"):
            self.assertNotIn(key, mine)
        self.assertEqual(self.subject(0)["continues_in"]["event"], ids[1])
        self.assertEqual(self.subject(2)["continues_from"]["event"], ids[1])
        self.assertEqual(self.subject(2)["name"], "Alex")
        self.assertNotIn("carried", self.subject(2))
        self.assertIn("Carried over: probably the same person", self.state.model.asked[-1])
        # The neighbours whose links changed are judged next, and theirs after.
        done = await self.drain()
        self.assertEqual({name for name, _ in done}, set(ids))
        self.assertEqual(self.subject(0)["carried"]["hops"], 2)
        self.assertEqual(self.subject(3)["carried"]["direction"], "earlier")
        for index in range(4):
            self.assertEqual(self.stored(index)["verdict"]["level"], "none")
            folder = live.EVENTS / ids[index]
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["event.json", "play.mp4"])
            self.assertEqual((folder / "play.mp4").read_bytes(), b"video")
        # Nothing changed since: nobody is asked again.
        asked = len(self.state.model.asked)
        for name in ids:
            self.assertEqual(await live.judge_event(self.state, name), "unchanged")
        self.assertEqual(len(self.state.model.asked), asked)
        self.assertEqual(await self.drain(), [])

    async def test_a_re_analysis_that_breaks_a_link_removes_it_on_the_neighbour(self):
        ids = [e["id"] for e in self.events]
        for name in ids:
            await live.judge_event(self.state, name)
        await self.drain()
        self.assertEqual(self.subject(3)["carried"]["name"], "Alex")
        # The third event is analysed again: new ids, and other clothes.
        data = self.stored(2)
        data["analysis"]["tracks"][0].update(id="n", look={"start": BLUE, "end": BLUE, "all": BLUE, "grey": False})
        data["analysis"]["subjects"] = [subject(data["analysis"]["tracks"][0], **named())]
        (live.EVENTS / ids[2] / "event.json").write_text(json.dumps(data))
        await live.judge_event(self.state, ids[2])
        await self.drain()
        self.assertNotIn("continues_in", self.subject(1))
        self.assertNotIn("carried", self.subject(1))
        self.assertNotIn("continues_from", self.subject(3))
        self.assertNotIn("carried", self.subject(3))
        self.assertEqual(self.subject(1)["continues_from"]["event"], ids[0])

    async def test_the_list_row_carries_the_summary_but_the_list_does_not_show_it(self):
        row = archive.summary(self.stored(0), True)
        self.assertEqual(row["context"]["subjects"][0]["id"], "sa")
        self.assertEqual(row["context"]["v"], context.VERSION)
        self.assertIsNone(archive.summary({"id": "e", "camera": "yard"}, False)["context"])


if __name__ == "__main__":
    unittest.main()
