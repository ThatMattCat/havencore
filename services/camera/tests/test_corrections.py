"""The owner's corrections: stored, written onto the report, found again, told to later verdicts.

Hand-written reports, temporary folders and a stand-in model. No video, no network.
"""

import asyncio
import copy
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asgi import call
from haven_camera import archive, context, corrections, live, species, subjects, verdict
from haven_camera.archive import Archive
from haven_camera.index import Filter, Index
from haven_camera.trash import Trash
from test_context import Answering, Around, GivesWay, briefs, named, one, subject, track
from test_context import event as report
from test_verdict import AT_DOOR, ZONES, Fake, good, known, person, stranger
from test_verdict import event as judged_event

SHM = Path("/dev/shm")
CAT = {"cat": [20, 17.5]}
BEAR = {"bear": [12, 9.0], "cat": [3, 2.0]}


def animal(name, start=1000, end=9000, first=None, votes=None, **more):
    return track(name, start, end, first=first or [0.2, 0.5, 0.3, 0.7], label="animal", look=None,
                 type=max(votes or CAT, key=lambda k: (votes or CAT)[k][1]), types=votes or CAT, **more)


def yard(tracks, clock="10:10:00", **extra):
    """An analysed back yard event of these tracks, one subject each, species settled."""
    data = report(clock, tracks, [subject(t, **extra.get(t["id"], {})) for t in tracks])
    species.apply(data["analysis"])
    data["clear_labels"] = subjects.counts(data["analysis"])
    return data


def rows_of(data):
    return {row["id"]: row for row in data["analysis"]["subjects"]}


class Identity(unittest.TestCase):
    def test_not_them_makes_a_recognised_person_unknown_and_can_be_taken_back(self):
        data = one("15:40:00", "a", extra=named("Ann Lee"))
        before = copy.deepcopy(data)
        entry = corrections.say_identity(data, "sa", {"name": None})
        row = rows_of(data)["sa"]
        self.assertEqual((entry["said"], entry["name"], entry["source"]), ("not", "Ann Lee", "recognised"))
        self.assertEqual((row.get("name"), row["face_result"], row.get("confidence")), (None, "unknown_person", None))
        self.assertEqual(verdict._who(row), ("unknown", None))
        self.assertEqual(subjects.names(data["analysis"]), [])
        self.assertEqual(row["corrected"]["identity"]["was"],
                         {"name": "Ann Lee", "confidence": 0.9, "face_result": "recognised"})
        self.assertEqual(context.brief(data)["subjects"][0]["not"], ["Ann Lee"])
        self.assertEqual(archive.summary(data, True)["corrected"], {"what": ["identity"]})
        # Saying it twice changes nothing, and neither does writing it again.
        once = json.dumps(data, sort_keys=True)
        self.assertFalse(corrections.apply(data))
        self.assertEqual(json.dumps(data, sort_keys=True), once)
        self.assertTrue(corrections.unsay(data, "identity", "sa"))
        self.assertEqual(data, before)
        self.assertFalse(corrections.unsay(data, "identity", "sa"))

    def test_yes_them_on_a_recognised_person_only_marks_it(self):
        data = one("15:40:00", "a", extra=named("Ann Lee"))
        corrections.say_identity(data, "sa", {"confirm": True})
        row = rows_of(data)["sa"]
        self.assertEqual((row["name"], row["confidence"], row["face_result"]), ("Ann Lee", 0.9, "recognised"))
        self.assertEqual((row["corrected"]["identity"]["said"], row["corrected"]["identity"]["was"]), ("is", {}))

    def test_yes_them_on_a_carried_name_makes_it_the_persons_own(self):
        carried = {"name": "Ann Lee", "event": "20261224-153800-yard", "subject": "sx", "direction": "earlier",
                   "hops": 1, "strength": 0.9, "at": 0}
        data = one("15:40:00", "a", extra={"carried": carried})
        before = copy.deepcopy(data)
        entry = corrections.say_identity(data, "sa", {"confirm": True})
        row = rows_of(data)["sa"]
        self.assertEqual((entry["said"], entry["source"]), ("is", "carried"))
        self.assertEqual((row["name"], row["face_result"], "confidence" in row, "carried" in row),
                         ("Ann Lee", "recognised", False, False))
        self.assertEqual(verdict._who(row), ("recognised", "Ann Lee"))
        self.assertEqual(subjects.names(data["analysis"]), ["Ann Lee"])
        # The owner changes their mind: the same name, now rejected.
        entry = corrections.say_identity(data, "sa", {"confirm": False})
        row = rows_of(data)["sa"]
        self.assertEqual((entry["said"], entry["name"], len(data["corrections"])), ("not", "Ann Lee", 1))
        self.assertEqual((row.get("name"), row.get("face_result"), "carried" in row), (None, None, False))
        self.assertEqual(row["corrected"]["identity"]["was"], {"carried": carried})
        corrections.unsay(data, "identity", "sa")
        self.assertEqual(data, before)

    def test_what_cannot_be_said(self):
        data = yard([track("a", 500, 59500), animal("c")])
        for body in ({}, {"confirm": "yes"}, {"name": "Ann Lee"}, {"name": None, "confirm": True}, {"other": 1}, None):
            with self.assertRaises(ValueError, msg=body):
                corrections.say_identity(data, "sa", body)
        with self.assertRaisesRegex(ValueError, "Who is this"):
            corrections.say_identity(data, "sa", {"confirm": True})  # no name is shown
        with self.assertRaisesRegex(ValueError, "Only a person"):
            corrections.say_identity(data, "sc", {"confirm": True})
        with self.assertRaises(LookupError):
            corrections.say_identity(data, "nobody", {"confirm": True})
        self.assertNotIn("corrections", data)

    def test_a_rejected_name_is_carried_neither_to_the_subject_nor_past_it(self):
        events = Around().chain()  # a, b, c (recognised as Alex), d: one visit
        rows = briefs(*events)

        def carried(index, rows):
            found = context.build(rows[index], [r for r in rows if r is not rows[index]])
            return (found["links"]["s" + "abcd"[index]].get("carried") or {}).get("name")

        self.assertEqual([carried(i, rows) for i in (0, 1, 3)], ["Alex", "Alex", "Alex"])
        # "Not Alex" on b: b has no name, and a, which only reaches Alex past b, has none either.
        events[1]["analysis"]["subjects"][0]["carried"] = {"name": "Alex"}
        corrections.say_identity(events[1], "sb", {"name": None})
        rows = briefs(*events)
        self.assertEqual([carried(i, rows) for i in (0, 1, 3)], [None, None, "Alex"])
        # The links stay: it is still one visit.
        found = context.build(rows[1], [rows[0], rows[2], rows[3]])
        self.assertEqual(set(found["links"]["sb"]), {"continues_from", "continues_in"})
        # "Not Alex" on the recognised subject itself: nobody carries the name.
        events = Around().chain()
        corrections.say_identity(events[2], "sc", {"name": None})
        rows = briefs(*events)
        self.assertEqual([carried(i, rows) for i in (0, 1, 3)], [None, None, None])


class Species(unittest.TestCase):
    def test_not_a_cat_with_and_without_what_it_was(self):
        data = yard([animal("c")])
        before = copy.deepcopy(data)
        self.assertEqual(rows_of(data)["sc"]["species"]["name"], "cat")
        entry = corrections.say_species(data, "sc", {"wrong": True})
        found = rows_of(data)["sc"]["species"]
        self.assertEqual((entry["not"], entry["species"]), ("cat", None))
        self.assertEqual((found["name"], found["sure"], found["source"], found["not"]), (None, "low", "owner", "cat"))
        self.assertEqual(species.words(found), "species not settled, the owner said it is not a cat")
        self.assertEqual(data["clear_labels"], {"animal": 1})
        # What it was: one of the worker's animals.
        entry = corrections.say_species(data, "sc", {"wrong": True, "species": "raccoon"})
        found = rows_of(data)["sc"]["species"]
        self.assertEqual((entry["not"], len(data["corrections"])), ("cat", 1))
        self.assertEqual((found["name"], found["sure"], found["source"], found["votes"]), ("raccoon", "high", "owner", {"cat": 17.5}))
        self.assertEqual(species.words(found), "raccoon, named by the owner")
        self.assertEqual(context.brief(data)["subjects"][0]["type"], "raccoon")
        # The detector's votes do not bring the cat back.
        self.assertEqual(species.apply(data["analysis"]), [])
        self.assertEqual(rows_of(data)["sc"]["species"]["name"], "raccoon")
        corrections.unsay(data, "species", "sc")
        self.assertEqual(data, before)

    def test_not_an_animal_takes_it_out_of_the_animals(self):
        data = yard([animal("c"), animal("d", first=[0.7, 0.5, 0.8, 0.7])])
        before = copy.deepcopy(data)
        corrections.say_species(data, "sc", {"wrong": True, "species": "none"})
        row = rows_of(data)["sc"]
        self.assertEqual((row["label"], "species" in row, "type" in row), ("object", False, False))
        self.assertEqual(data["clear_labels"], {"animal": 1, "object": 1})
        self.assertEqual(archive.summary(data, True)["clear_labels"], {"animal": 1, "object": 1})
        self.assertEqual([s["label"] for s in context.brief(data)["subjects"]], ["object", "animal"])
        self.assertEqual(species.apply(data["analysis"]), [])
        self.assertEqual(rows_of(data)["sc"]["label"], "object")
        corrections.unsay(data, "species", "sc")
        self.assertEqual(data, before)

    def test_an_unsettled_animal_can_be_named(self):
        data = yard([animal("c", votes=BEAR)])
        self.assertIsNone(rows_of(data)["sc"]["species"]["name"])
        entry = corrections.say_species(data, "sc", {"species": "dog"})
        self.assertEqual((entry["not"], rows_of(data)["sc"]["species"]["name"]), ("bear", "dog"))

    def test_what_cannot_be_said(self):
        data = yard([track("a", 500, 59500), animal("c")])
        for body in ({}, {"wrong": False}, {"wrong": "yes"}, {"species": "dragon"}, {"wrong": True, "name": "cat"}, None):
            with self.assertRaises(ValueError, msg=body):
                corrections.say_species(data, "sc", body)
        with self.assertRaisesRegex(ValueError, "already says cat"):
            corrections.say_species(data, "sc", {"species": "cat"})
        with self.assertRaisesRegex(ValueError, "Only an animal"):
            corrections.say_species(data, "sa", {"wrong": True})
        with self.assertRaises(LookupError):
            corrections.say_species(data, "sx", {"wrong": True})
        self.assertNotIn("corrections", data)
        self.assertEqual(set(corrections.ANIMALS), set(species.ANSWERS) - {"other", "none", "unclear"})


class AfterAnotherAnalysis(unittest.TestCase):
    """A new analysis makes new subjects. The corrections find theirs again."""

    def corrected(self):
        data = yard([track("a", 500, 59500), animal("c"), animal("d", first=[0.7, 0.5, 0.8, 0.7])],
                    a=named("Ann Lee"))
        corrections.say_identity(data, "sa", {"name": None})
        corrections.say_species(data, "sc", {"wrong": True, "species": "raccoon"})
        return data

    def analysed_again(self, data, tracks, **extra):
        """What ``live_post`` does: a whole new analysis, then the corrections."""
        fresh = yard(tracks, **extra)
        data = {**copy.deepcopy(data), "analysis": fresh["analysis"], "clear_labels": fresh["clear_labels"]}
        corrections.apply(data)
        return data

    def test_other_ids_the_same_tracks(self):
        data = self.analysed_again(self.corrected(), [
            animal("t7", first=[0.7, 0.5, 0.8, 0.7]), animal("t8", 1100, 9100, first=[0.21, 0.5, 0.31, 0.7]),
            track("t9", 600, 59400),
        ], t9=named("Ann Lee"))
        rows = rows_of(data)
        self.assertEqual({(e["what"], e["subject"]) for e in data["corrections"]}, {("identity", "st9"), ("species", "st8")})
        self.assertFalse(any(e.get("unattached") for e in data["corrections"]))
        self.assertEqual((rows["st8"]["species"]["name"], rows["st7"]["species"]["name"]), ("raccoon", "cat"))
        self.assertEqual((rows["st9"].get("name"), rows["st9"]["face_result"]), (None, "unknown_person"))
        self.assertNotIn("corrected", rows["st7"])
        # Removing one by its new id puts the analysis' own word back.
        corrections.unsay(data, "species", "st8")
        self.assertEqual(rows_of(data)["st8"]["species"]["name"], "cat")

    def test_one_that_fits_no_subject_stays_on_the_event_unattached(self):
        once = self.corrected()
        data = self.analysed_again(once, [track("t9", 600, 59400)], t9=named("Ann Lee"))
        kept = {e["what"]: e for e in data["corrections"]}
        self.assertEqual((kept["species"].get("unattached"), kept["species"]["subject"], kept["species"]["species"]),
                         (True, "sc", "raccoon"))
        self.assertNotIn("unattached", kept["identity"])
        self.assertEqual(archive.summary(data, True)["corrected"], {"what": ["identity", "species"], "unattached": 1})
        # Another analysis finds the animal again: the correction is back on it.
        data = self.analysed_again(data, [track("t1", 600, 59400), animal("t2")], t1=named("Ann Lee"))
        self.assertFalse(any(e.get("unattached") for e in data["corrections"]))
        self.assertEqual(rows_of(data)["st2"]["species"]["name"], "raccoon")
        self.assertNotIn("unattached", archive.summary(data, True)["corrected"])
        # An unattached one can still be removed, by the id it had.
        data = self.analysed_again(once, [track("t9", 600, 59400)])
        self.assertTrue(corrections.unsay(data, "species", "sc"))
        self.assertEqual([e["what"] for e in data["corrections"]], ["identity"])

    def test_the_wrong_kind_time_or_place_is_not_taken(self):
        once = self.corrected()
        for tracks in (
            [track("t2", 1000, 9000, first=[0.2, 0.5, 0.3, 0.7])],  # a person where the animal was
            [animal("t2", 30000, 39000)],  # an animal there, half a minute later
            [animal("t2", first=[0.6, 0.1, 0.7, 0.3])],  # an animal then, elsewhere
        ):
            data = self.analysed_again(once, tracks)
            kept = {e["what"]: e for e in data["corrections"]}
            self.assertTrue(kept["species"].get("unattached"), tracks)
            self.assertTrue(all("corrected" not in row or "species" not in row["corrected"]
                                for row in data["analysis"]["subjects"]))

    def test_two_that_fit_equally_well_leave_it_unattached(self):
        data = self.analysed_again(self.corrected(), [animal("t2"), animal("t3")])
        self.assertTrue(next(e for e in data["corrections"] if e["what"] == "species").get("unattached"))
        self.assertEqual([row["species"]["name"] for row in data["analysis"]["subjects"]], ["cat", "cat"])

    def test_a_new_id_that_was_another_subjects_is_not_trusted(self):
        """After a new analysis "sc" may be a different animal: the anchor decides, not the id."""
        data = self.analysed_again(self.corrected(), [animal("c", first=[0.7, 0.5, 0.8, 0.7]), animal("t5")])
        self.assertEqual(next(e for e in data["corrections"] if e["what"] == "species")["subject"], "st5")
        self.assertEqual((rows_of(data)["sc"]["species"]["name"], rows_of(data)["st5"]["species"]["name"]), ("cat", "raccoon"))

    def test_a_retag_keeps_them(self):
        data = self.corrected()
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "events" / data["id"]
            folder.mkdir(parents=True)
            (folder / "event.json").write_text(json.dumps(data))
            (Path(tmp) / "zones.json").write_text(json.dumps({"version": 1, "cameras": {"yard": {
                "revision": 1, "updated_at": "2026-12-25T10:00:00+00:00", "areas": [{"id": "a", "name": "Lawn", "kind": "property",
                                          "points": [[0, 0], [1, 0], [1, 1], [0, 1]]}], "lines": []}}}))
            from haven_camera import zones

            self.assertEqual(zones.retag(folder, Path(tmp)), "tagged")
            stored = json.loads((folder / "event.json").read_text())
        rows = rows_of(stored)
        self.assertEqual((rows["sc"]["species"]["name"], rows["sa"]["face_result"]), ("raccoon", "unknown_person"))
        self.assertEqual(stored["corrections"], data["corrections"])
        self.assertIn("zones", rows["sc"])


def lesson(should="none", level="notable", kind="person", camera="front", time="2026-12-20T14:00:00+00:00",
           dark=False, event="20261220-140000-front", note="", **subject):
    row = {"event": event, "at": "2026-12-21T09:00:00+00:00", "should": should, "level": level, "camera": camera,
           "time": time, "dark": dark, "reason": "An unknown person stood at the door in daylight.",
           "subject": {"kind": kind, "seconds": 25, **({"who": "unknown"} if kind == "person" else {}), **subject}}
    if note:
        row["note"] = note
    return row


class Should(unittest.TestCase):
    def test_the_owners_level_is_stored_beside_the_verdict(self):
        data = judged_event([stranger()], started="2026-12-24T14:21:30+00:00")
        data["verdict"] = verdict.judge(data, verdict.empty_notes(), Fake(good("concern")), dark=False)
        said = verdict.feedback(data, False, "  the meter  reader ", "none")
        self.assertEqual((said["right"], said["should"], said["note"], said["level"]), (False, "none", "the meter reader", "concern"))
        self.assertEqual(said["about"]["subject"], {
            "kind": "person", "seconds": 25, "who": "unknown", "areas": ["Front Yard", "Front Porch"], "crossed": ["off", "onto"]})
        self.assertEqual((said["about"]["camera"], said["about"]["dark"]), ("front", False))
        data["feedback"] = said
        self.assertEqual(data["verdict"]["level"], "concern")  # the stored verdict is the model's
        shown = verdict.shown(data)
        self.assertEqual((shown["level"], shown["owner"], shown["model"], shown["reason"]),
                         ("none", True, "concern", data["verdict"]["reason"]))
        row = archive.summary(data, True)
        self.assertEqual((row["verdict"]["level"], row["verdict"]["owner"], row["verdict"]["model"]), ("none", True, "concern"))
        self.assertEqual(row["corrected"]["what"], ["should"])
        self.assertNotIn("about", row["feedback"])
        self.assertNotIn("corrections", row)
        heard = row["corrected"]["lesson"]
        self.assertEqual((heard["event"], heard["should"], heard["level"], heard["note"], heard["subject"]["who"]),
                         (data["id"], "none", "concern", "the meter reader", "unknown"))

    def test_what_cannot_be_said(self):
        for right, should in ((True, "none"), (None, "none"), (False, "maybe"), (False, 3)):
            with self.assertRaises(ValueError, msg=(right, should)):
                verdict.feedback({}, right, "", should)
        self.assertNotIn("should", verdict.feedback({}, False, "", None))
        self.assertIsNone(verdict.shown({}))
        self.assertEqual(verdict.shown({"verdict": {"level": "none"}}), {"level": "none"})
        # An event without a verdict can still be given a level by the owner.
        self.assertEqual(verdict.brief(None, {"right": False, "should": "notable"}),
                         {"level": "notable", "owner": True, "model": None})
        self.assertIsNone(verdict.brief(None, {"right": False}))

    def test_a_later_verdict_on_the_event_leaves_what_was_corrected(self):
        data = judged_event([stranger()], started="2026-12-24T14:21:30+00:00")
        data["verdict"] = verdict.judge(data, verdict.empty_notes(), Fake(good("concern")), dark=False)
        data["feedback"] = verdict.feedback(data, False, "", "none")
        data["verdict"] = verdict.judge(data, verdict.empty_notes(), Fake(good("notable", reason="A person stood at the door.")), dark=False)
        heard = corrections.lesson(data)
        self.assertEqual((heard["level"], heard["reason"]), ("concern", "An unknown person stood at the door at 03:21 in darkness."))
        self.assertEqual(verdict.shown(data)["model"], "notable")


class Lessons(unittest.TestCase):
    """What a verdict hears of the owner's corrections, and what it never hears."""

    def facts(self, subjects, **more):
        more.setdefault("started", "2026-12-24T14:21:30+00:00")
        return verdict.facts(judged_event(subjects, **more), more.pop("dark", False))

    def test_only_corrections_of_events_like_this_one(self):
        here = self.facts([stranger()])
        fits = lesson()
        for row, why in (
            (lesson(kind="vehicle"), "another kind of subject"),
            (lesson(kind="animal", species="cat"), "an animal"),
            (lesson(who="recognised", name="Ann Lee"), "a known person, here an unknown one"),
            (lesson(who="no_usable_face", carried="Ann Lee"), "probably a known person"),
            (lesson(dark=True), "at night, here daylight"),
            (lesson(time="2026-08-01T14:00:00+00:00"), "too long ago"),
            (lesson(event="20261224-032130-front"), "this event's own"),
            ({**lesson(), "should": "maybe"}, "no level"),
            ({**lesson(), "subject": {}}, "nothing it was about"),
        ):
            self.assertEqual(corrections.similar(here, [row, fits], "20261224-032130-front"), [fits], why)
        self.assertEqual(corrections.similar(here, [lesson(who="no_usable_face")], "x"), [lesson(who="no_usable_face")])
        self.assertEqual(corrections.similar(here, [lesson(dark=None)], "x"), [lesson(dark=None)])
        # A known person here hears of known people only.
        home = self.facts([known()])
        self.assertEqual(corrections.similar(home, [fits, lesson(who="recognised", name="Sam")], "x"),
                         [lesson(who="recognised", name="Sam")])
        # An animal hears of its own species, or of one that was never settled.
        cat = verdict.facts(yard([animal("c")]), False)
        told = corrections.similar(cat, [lesson(kind="animal", species="dog"), lesson(kind="animal", species="cat"),
                                         lesson(kind="animal")], "x")
        self.assertEqual([row["subject"].get("species") for row in told], ["cat", None])

    def test_this_camera_first_then_the_newest_and_never_more_than_three(self):
        here = self.facts([stranger()])
        rows = [
            {**lesson(camera="yard", event="e1"), "at": "2026-12-23T09:00:00+00:00"},
            {**lesson(event="e2"), "at": "2026-12-19T09:00:00+00:00"},
            {**lesson(camera="yard", event="e3"), "at": "2026-12-22T09:00:00+00:00"},
            {**lesson(event="e4"), "at": "2026-12-22T09:00:00+00:00"},
            {**lesson(event="e5"), "at": "2026-12-18T09:00:00+00:00"},
        ]
        self.assertEqual([row["event"] for row in corrections.similar(here, rows, "x")], ["e4", "e2", "e5"])
        self.assertEqual([row["event"] for row in corrections.similar(here, rows[:3], "x")], ["e2", "e1", "e3"])
        self.assertEqual(corrections.similar(here, rows, "x", limit=0), [])

    def test_the_section_stays_small_whatever_the_owner_wrote(self):
        here = self.facts([stranger()])
        rows = [{**lesson(event=f"e{n}", note="the gardener comes on Tuesdays " * 40, areas=["A very long area name " * 9] * 9),
                 "reason": "word " * 300, "at": f"2026-12-21T09:{n:02d}:00+00:00"} for n in range(50)]
        told = corrections.similar(here, rows, "x")
        lines = verdict.corrected(told, "front")
        self.assertEqual((len(told), len(lines)), (corrections.MAX_LESSONS, corrections.MAX_LESSONS + 2))
        self.assertTrue(all(len(line) <= verdict.MAX_LESSON_LINE for line in lines[1:-1]))
        self.assertLessEqual(len("\n".join(lines)), 3 * verdict.MAX_LESSON_LINE + len(verdict.CORRECTED_HEAD) + len(verdict.CORRECTED_FOOT) + 4)
        self.assertLess(len("\n".join(lines)), 2000)
        # More than three handed over are still three lines.
        self.assertEqual(len(verdict.corrected(rows, "front")), corrections.MAX_LESSONS + 2)
        self.assertEqual(verdict.corrected([], "front"), [])

    def test_a_line_says_what_was_seen_where_when_and_what_the_owner_said(self):
        line = verdict._lesson(lesson(note="That is the meter reader, \"fine\".", areas=["Front Porch"], crossed=["onto"]), "front")
        self.assertEqual(
            line,
            "- Sunday 20 December 2026 14:00 on this camera, colour picture: a person with an unknown face, in Front Porch, "
            "came onto the property, 25 s in view. The verdict was notable (An unknown person stood at the door in daylight). "
            "The owner said it should have been none, which lowered the level, and wrote: That is the meter reader, fine.",
        )
        other = verdict._lesson(lesson(camera="yard", kind="animal", species="cat", dark=True, level=None), "front")
        self.assertIn("on the camera yard, dark: an animal (cat), position not known, 25 s in view. There was no verdict. "
                      "The owner said it should have been none.", other)

    def test_the_model_reads_them_and_the_verdict_lists_them(self):
        data = judged_event([stranger()], started="2026-12-24T14:21:30+00:00")
        plain = verdict.describe(verdict.facts(data, False))[0]
        model = Fake(good("notable", reason="An unknown person stood at the door, the owner corrected a similar event."))
        made = verdict.judge(data, verdict.empty_notes(), model, dark=False,
                             lessons=[lesson(should="notable", level="concern"), lesson(kind="vehicle")])
        asked = model.asked[0]
        self.assertEqual(made["corrections"], [{"event": "20261220-140000-front", "should": "notable"}])
        self.assertEqual(made["level"], "notable")
        self.assertIn(verdict.CORRECTED_HEAD, asked)
        self.assertIn("The owner said it should have been notable, which lowered the level.", asked)
        self.assertEqual(asked.count("\n- "), 1)  # the vehicle's correction is not in it
        self.assertLess(asked.index(verdict.CORRECTED_FOOT), asked.index("Household notes:"))
        # Take the section out and the message is the one from before corrections.
        start = asked.index(verdict.CORRECTED_HEAD)
        end = asked.index(verdict.CORRECTED_FOOT) + len(verdict.CORRECTED_FOOT) + 1
        self.assertEqual(asked[:start] + asked[end:], plain)

    def test_without_a_fitting_correction_nothing_changes(self):
        data = judged_event([stranger()], started="2026-12-24T14:21:30+00:00")
        without, model = Fake(good()), Fake(good())
        one = verdict.judge(data, verdict.empty_notes(), without, dark=False)
        two = verdict.judge(data, verdict.empty_notes(), model, dark=False,
                            lessons=[lesson(kind="vehicle"), lesson(dark=True), lesson(who="recognised", name="Ann Lee")])
        self.assertEqual(without.asked, model.asked)
        self.assertNotIn("corrections", two)
        self.assertEqual((one["basis"], one["level"]), (two["basis"], two["level"]))
        # A correction that fits is no part of the fingerprint: stored verdicts stay current.
        three = verdict.judge(data, verdict.empty_notes(), Fake(good()), dark=False, lessons=[lesson()])
        self.assertEqual(three["basis"], one["basis"])
        self.assertIn("corrections", three)
        # A rule's verdict never hears of them.
        ruled = verdict.judge(judged_event([]), verdict.empty_notes(), Fake(), lessons=[lesson()])
        self.assertEqual((ruled["by"], "corrections" in ruled), ("rule:nothing_moving", False))

    def test_a_correction_never_makes_an_unknown_person_none(self):
        data = judged_event([stranger()], started="2026-12-24T14:21:30+00:00")
        model = Fake(good("none", reason="The owner corrected a similar event with an unknown person at the door."),
                     good("notable", reason="An unknown person stood at the door, the owner corrected a similar event."))
        made = verdict.judge(data, verdict.empty_notes(), model, dark=False, lessons=[lesson(should="none")])
        self.assertEqual(made["level"], "notable")
        self.assertIn("must be notable or concern", made["retried"])
        self.assertIn("never none because of a correction", model.asked[0])


class InTheFacts(unittest.TestCase):
    def test_a_confirmed_name_is_a_known_person(self):
        carried = {"name": "Ann Lee", "direction": "earlier", "hops": 1, "strength": 0.9, "at": 0}
        data = judged_event([person(carried=carried)])
        self.assertEqual(verdict.facts(data)["unexplained"], ["sp1"])
        corrections.say_identity(data, "sp1", {"confirm": True})
        found = verdict.facts(data)
        self.assertEqual((found["unexplained"], found["subjects"][0]["who"], found["subjects"][0]["said"]),
                         ([], "recognised", {"identity": "is", "name": "Ann Lee"}))
        text = verdict.describe(found)[0]
        self.assertIn("Identity: Ann Lee, an enrolled person. The owner confirmed that this is Ann Lee.", text)
        self.assertNotIn("match None", text)
        self.assertEqual(verdict._kept(found)["subjects"][0]["said"], {"identity": "is", "name": "Ann Lee"})
        # A face match the owner confirms keeps its strength.
        data = judged_event([known()])
        corrections.say_identity(data, "sp1", {"confirm": True})
        self.assertIn("(match 0.97). The owner confirmed it.", verdict.describe(verdict.facts(data))[0])

    def test_a_rejected_name_is_gone_from_everything_the_model_reads(self):
        data = judged_event([known()])
        before = verdict.basis_of(data, verdict.empty_notes())
        corrections.say_identity(data, "sp1", {"name": None})
        link = {"event": "20261224-032000-front", "subject": "sx", "gap_ms": 20000, "strength": 0.9,
                "distance": 0.0, "who": "recognised", "name": "Alex"}
        around = {"links": {"sp1": {"continues_from": link, "carried": {
            "name": "Alex", "event": link["event"], "subject": "sx", "direction": "earlier", "hops": 1,
            "strength": 0.9, "at": 1798111200000}}}, "neighbours": {}, "recent": [], "visits": []}
        found = verdict.facts(data, None, around)
        self.assertEqual((found["unexplained"], found["subjects"][0]["who"]), (["sp1"], "unknown"))
        self.assertNotIn("carried", found["subjects"][0])
        text = verdict.describe(found)[0]
        self.assertIn("Identity: unknown, a usable face matched nobody enrolled. The owner said that this is not Alex.", text)
        self.assertEqual(text.count("Alex"), 1)
        self.assertIn("Probably the same person as in the event 20 s earlier on this camera", text)
        self.assertNotEqual(verdict.basis_of(data, verdict.empty_notes()), before)  # the verdict is out of date

    def test_something_the_owner_said_is_no_animal(self):
        data = yard([animal("c")])
        corrections.say_species(data, "sc", {"wrong": True, "species": "none"})
        made = verdict.judge(data, verdict.empty_notes(), Fake())
        self.assertEqual((made["level"], made["by"], made["reason"]),
                         ("none", "rule:owner_not_an_animal", "The owner said that what moved here is not an animal."))
        # Beside a person the model is told, and the person is judged as before.
        data = yard([animal("c"), track("a", 500, 59500)])
        corrections.say_species(data, "sc", {"wrong": True, "species": "none"})
        model = Answering("notable")
        made = verdict.judge(data, verdict.empty_notes(), model)
        self.assertEqual(made["level"], "notable")
        self.assertIn("S2: object. The owner said that this is not an animal.", model.asked[0])
        # A named animal is described with whose word it is.
        data = yard([animal("c")])
        corrections.say_species(data, "sc", {"species": "raccoon"})
        model = Answering("none")
        verdict.judge(data, verdict.empty_notes(), model)
        self.assertIn("S1: animal (raccoon, named by the owner).", model.asked[0])


class Listed(unittest.TestCase):
    def test_rows_filters_and_counts_go_by_what_the_owner_said(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp, True)
        events = tmp / "events"
        events.mkdir()
        plain = one("15:40:00", "a", camera="front")
        plain["verdict"] = {"level": "notable", "reason": "A person with no usable face.", "by": "model:m"}
        said = one("15:50:00", "b", camera="front")
        said["verdict"] = {"level": "notable", "reason": "A person with no usable face.", "by": "model:m"}
        said["feedback"] = verdict.feedback(said, False, "me", "none")
        cat = yard([animal("c")], clock="16:00:00")
        cat["verdict"] = {"level": "none", "reason": "A cat.", "by": "model:m"}
        corrections.say_species(cat, "sc", {"wrong": True, "species": "none"})
        for data in (plain, said, cat):
            (events / data["id"]).mkdir()
            (events / data["id"] / "event.json").write_text(json.dumps(data))
        index = Index(events, None, lambda: {}, log=lambda *a: None)
        index.refresh(True)
        rows = {row["id"]: row for row in index.newest(10)}
        self.assertEqual(rows[said["id"]]["verdict"], {"level": "none", "reason": "A person with no usable face.",
                                                       "by": "model:m", "model": "notable", "owner": True})
        self.assertEqual((rows[said["id"]]["corrected"]["what"], rows[cat["id"]]["corrected"], rows[plain["id"]].get("corrected")),
                         (["should"], {"what": ["species"]}, None))
        self.assertEqual(rows[cat["id"]]["kinds"], {"person": 0, "vehicle": 0, "animal": 0})
        counts = index.counts(Filter())
        self.assertEqual((counts["groups"]["level"]["none"], counts["groups"]["level"]["notable"], counts["corrected"]), (2, 1, 2))
        self.assertEqual(counts["groups"]["has"]["animal"], 0)
        self.assertEqual(index.ids(Filter({"corrected": "1"})), [cat["id"], said["id"]])
        self.assertEqual(index.ids(Filter({"corrected": "0"})), [plain["id"]])
        self.assertEqual(index.ids(Filter({"level": "none", "corrected": True})), [cat["id"], said["id"]])
        self.assertEqual(index.ids(Filter({"level": "notable"})), [plain["id"]])
        self.assertEqual(index.counts(Filter({"level": "notable"}))["corrected"], 0)
        self.assertEqual(index.counts(Filter({"corrected": "1"}))["corrected"], 2)
        self.assertEqual(Filter({"corrected": "1"}).plain(), {"corrected": True})
        self.assertEqual(Filter.problems({"corrected": "yes"}), ["corrected is 1 or 0"])
        # A corrected event is never one of the quiet ones that are folded away.
        self.assertFalse(index.facts[cat["id"]].quiet)
        self.assertEqual([row["event"] for row in index.lessons()], [said["id"]])


class Worker(unittest.IsolatedAsyncioTestCase):
    """The correction routes of the worker, on temporary folders."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp), ("TRASH_HOURS", 24.0),
                            ("VERDICT_PAUSE_S", 0), ("VERDICT", True), ("VERDICT_PICTURES", False)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        live.EVENTS.mkdir()
        self.events = Around().chain()  # a, b, c (recognised as Alex), d: one visit in the yard
        self.cat = yard([animal("c")], clock="16:00:00")
        for data in (*self.events, self.cat):
            self.put(data)
        self.ids = [e["id"] for e in self.events]
        self.state = live.State()
        self.state.model = Answering("notable")
        self.app = live.build_app(self.state)

    def put(self, data):
        folder = live.EVENTS / data["id"]
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "play.mp4").write_bytes(b"video")
        (folder / "event.json").write_text(json.dumps(data))

    def stored(self, name):
        return json.loads((live.EVENTS / name / "event.json").read_text())

    def subject(self, name):
        return self.stored(name)["analysis"]["subjects"][0]

    async def ask(self, method, path, body=None, query=""):
        status, _, found = await call(self.app, method, path, query, body)
        return status, found

    async def drain(self):
        done = []
        while not self.state.verdicts.empty():
            name, _ = self.state.verdicts.get_nowait()
            done.append((name, await live.judge_event(self.state, name)))
        return done

    async def row(self, name):
        return next(r for r in (await self.ask("GET", "/events/page"))[1]["events"] if r["id"] == name)

    async def test_health_says_what_can_be_corrected(self):
        health = (await self.ask("GET", "/health"))[1]
        self.assertEqual(health["corrections"], ["should", "identity", "species"])
        self.assertEqual(health["animals"], list(corrections.ANIMALS))
        self.assertIn("raccoon", health["animals"])

    async def test_it_should_have_been_and_judge_again_keeps_it(self):
        name = self.ids[0]
        self.assertEqual(await live.judge_event(self.state, name), "judged")
        await self.drain()
        self.assertEqual((await self.row(name))["verdict"]["level"], "notable")
        status, found = await self.ask("PUT", f"/events/{name}/feedback", {"right": False, "should": "none", "note": "that was me"})
        self.assertEqual((status, found["feedback"]["should"], found["feedback"]["level"]), (200, "none", "notable"))
        self.assertEqual(found["verdict"]["level"], "none")
        self.assertEqual((found["verdict"]["owner"], found["verdict"]["model"]), (True, "notable"))
        self.assertTrue(self.state.verdicts.empty())  # nothing is judged because of it
        row = await self.row(name)
        self.assertEqual((row["verdict"]["level"], row["verdict"]["model"], row["corrected"]["what"]), ("none", "notable", ["should"]))
        detail = (await self.ask("GET", f"/events/{name}"))[1]
        self.assertEqual((detail["verdict"]["level"], detail["verdict"]["owner"], detail["verdict"]["model"]), ("none", True, "notable"))
        self.assertEqual(detail["feedback"]["about"]["subject"]["kind"], "person")
        counts = (await self.ask("GET", "/events/counts"))[1]
        self.assertEqual((counts["groups"]["level"]["none"], counts["corrected"]), (1, 1))
        page = (await self.ask("GET", "/events/page", query="corrected=1"))[1]
        self.assertEqual([r["id"] for r in page["events"]], [name])
        # Judge again: the model's verdict is new, the owner's level stands.
        self.state.model = Answering("concern")
        status, found = await self.ask("POST", f"/events/{name}/verdict", query="force=true")
        self.assertEqual((status, found["result"]), (200, "judged"))
        stored = self.stored(name)
        self.assertEqual((stored["verdict"]["level"], stored["feedback"]["should"], stored["feedback"]["level"]), ("concern", "none", "notable"))
        row = await self.row(name)
        self.assertEqual((row["verdict"]["level"], row["verdict"]["model"]), ("none", "concern"))
        # A job that marks many events right never takes the owner's answer back.
        self.assertEqual(await live.mark_right(self.state, name), "corrected")
        self.assertEqual(self.stored(name)["feedback"]["should"], "none")
        # "Remove my answer" takes it back, and the model's level shows again.
        status, found = await self.ask("PUT", f"/events/{name}/feedback", {"right": None, "note": ""})
        self.assertEqual((status, found["feedback"], found["verdict"]["level"]), (200, None, "concern"))
        self.assertNotIn("corrected", await self.row(name))
        for body in ({"right": True, "should": "none"}, {"right": False, "should": "bad"}, {"right": None, "should": "none"}):
            self.assertEqual((await self.ask("PUT", f"/events/{name}/feedback", body))[0], 422, body)

    async def test_not_them_and_yes_them_on_a_visit(self):
        for name in self.ids:
            await live.judge_event(self.state, name)
        await self.drain()
        self.assertEqual([self.subject(n).get("carried", {}).get("name") for n in self.ids], ["Alex", "Alex", None, "Alex"])
        asked = len(self.state.model.asked)
        # "Yes, Alex" on d, whose name is carried over from c.
        status, found = await self.ask("POST", f"/events/{self.ids[3]}/subjects/sd/identity", {"confirm": True})
        self.assertEqual((status, found["correction"]["said"], found["correction"]["name"], found["judging"]), (200, "is", "Alex", True))
        self.assertNotIn("anchor", found["correction"])
        self.assertEqual(found["corrected"]["identity"]["said"], "is")
        mine = self.subject(self.ids[3])
        self.assertEqual((mine["name"], mine["face_result"], "carried" in mine), ("Alex", "recognised", False))
        self.assertEqual(sorted(n for n, _ in self.state.verdicts._queue), sorted([self.ids[3], self.ids[2]]))
        await self.drain()
        self.assertGreater(len(self.state.model.asked), asked)
        self.assertIn("The owner confirmed that this is Alex.", self.state.model.asked[-1] + self.state.model.asked[-2])
        self.assertEqual((await self.row(self.ids[3]))["names"], ["Alex"])
        self.assertEqual((await self.row(self.ids[3]))["who"], "recognised")
        # "Not Alex" on c, the recognised one: nobody on the visit carries the name from it.
        status, found = await self.ask("POST", f"/events/{self.ids[2]}/subjects/sc/identity", {"name": None})
        self.assertEqual((status, found["correction"]["said"]), (200, "not"))
        await self.drain()
        self.assertEqual([self.subject(n).get("carried", {}).get("name") for n in self.ids], [None, None, None, None])
        self.assertEqual([(await self.row(n))["who"] for n in self.ids], ["noface", "noface", "unknown", "recognised"])
        self.assertEqual((await self.row(self.ids[2]))["names"], [])
        self.assertEqual(self.subject(self.ids[3])["name"], "Alex")  # the owner's own word on d stays
        # "Remove my correction" on c: the face match is back and is carried again.
        status, found = await self.ask("DELETE", f"/events/{self.ids[2]}/subjects/sc/identity")
        self.assertEqual((status, found["correction"], found["corrected"]), (200, None, None))
        await self.drain()
        self.assertEqual(self.subject(self.ids[2])["name"], "Alex")
        self.assertEqual([self.subject(n).get("carried", {}).get("name") for n in self.ids[:2]], ["Alex", "Alex"])
        self.assertEqual((await self.ask("DELETE", f"/events/{self.ids[2]}/subjects/sc/identity"))[0], 404)

    async def test_no_new_verdict_when_the_owner_said_the_level(self):
        for name in self.ids:
            await live.judge_event(self.state, name)
        await self.drain()
        name = self.ids[3]
        await self.ask("PUT", f"/events/{name}/feedback", {"right": False, "should": "none"})
        at = self.stored(name)["verdict"]["at"], len(self.state.model.asked)
        status, found = await self.ask("POST", f"/events/{name}/subjects/sd/identity", {"name": None})
        self.assertEqual((status, found["judging"], found["should"]), (200, False, "none"))
        self.assertEqual([n for n, _ in self.state.verdicts._queue], [self.ids[2]])  # only what it is linked to
        await self.drain()
        self.assertEqual((await self.row(name))["verdict"]["level"], "none")
        self.assertEqual((await self.row(name))["corrected"]["what"], ["should", "identity"])

    async def test_not_a_cat(self):
        name = self.cat["id"]
        await live.judge_event(self.state, name)
        status, found = await self.ask("PUT", f"/events/{name}/subjects/sc/species", {"wrong": True, "species": "raccoon"})
        self.assertEqual((status, found["correction"]["species"], found["correction"]["not"], found["judging"]), (200, "raccoon", "cat", True))
        self.assertEqual(self.subject(name)["species"]["name"], "raccoon")
        await self.drain()
        self.assertIn("raccoon, named by the owner", self.state.model.asked[-1])
        status, found = await self.ask("PUT", f"/events/{name}/subjects/sc/species", {"wrong": True, "species": "none"})
        self.assertEqual(status, 200)
        self.assertEqual(await self.drain(), [(name, "ruled")])
        row = await self.row(name)
        self.assertEqual((row["kinds"]["animal"], row["clear_labels"], row["verdict"]["by"]), (0, {"object": 1}, "rule:owner_not_an_animal"))
        # What is no animal is under no kind: not in a chip's list or count.
        # Something did move, so it is not "nothing moved" nor a quiet event.
        before = (await self.ask("GET", "/events/counts"))[1]

        async def listed(query):
            return name in [r["id"] for r in (await self.ask("GET", "/events/page", query=query))[1]["events"]]

        for kind in ("animal", "person", "vehicle"):
            self.assertFalse(await listed(f"has={kind}"), kind)
        self.assertEqual(
            [await listed(query) for query in ("still=1", "still=0", "quiet=1", "corrected=1", "level=none", "q=not+an+animal")],
            [False, True, False, True, True, True],
        )
        self.assertEqual((await self.ask("GET", "/events/counts", query="still=1&corrected=1"))[1]["matched"], 0)
        status, found = await self.ask("DELETE", f"/events/{name}/subjects/sc/species")
        self.assertEqual(status, 200)
        await self.drain()
        row = await self.row(name)
        self.assertEqual((row["kinds"]["animal"], self.subject(name)["species"]["name"], "corrected" in row), (1, "cat", False))
        after = (await self.ask("GET", "/events/counts"))[1]
        self.assertEqual(after["groups"]["has"]["animal"], before["groups"]["has"]["animal"] + 1)
        self.assertEqual((before["corrected"], after["corrected"]), (1, 0))

    async def test_refusals(self):
        name, cat = self.ids[2], self.cat["id"]
        for method, path, body, status in (
            ("POST", f"/events/{name}/subjects/sc/identity", {"confirm": "yes"}, 422),
            ("POST", f"/events/{name}/subjects/sc/identity", {"name": "Somebody"}, 422),
            ("POST", f"/events/{name}/subjects/nobody/identity", {"confirm": True}, 404),
            ("POST", f"/events/{name}/subjects/s%2Fc/identity", {"confirm": True}, 404),
            ("POST", f"/events/{self.ids[0]}/subjects/sa/identity", {"confirm": True}, 422),  # shows no name
            ("POST", "/events/20270101-000000-yard/subjects/sc/identity", {"confirm": True}, 404),
            ("POST", "/events/nonsense/subjects/sc/identity", {"confirm": True}, 404),
            ("PUT", f"/events/{cat}/subjects/sc/species", {"species": "dragon"}, 422),
            ("PUT", f"/events/{cat}/subjects/sc/species", {}, 422),
            ("PUT", f"/events/{name}/subjects/sc/species", {"wrong": True}, 422),  # a person
            ("DELETE", f"/events/{cat}/subjects/sc/species", None, 404),
        ):
            got, found = await self.ask(method, path, body)
            self.assertEqual(got, status, (method, path, body, found))
            if status == 422:
                self.assertTrue(found["detail"])
        before = self.stored(name), self.stored(cat)
        self.assertEqual((self.stored(name), self.stored(cat)), before)
        self.assertNotIn("corrections", self.stored(name))
        # In use: 409 with the reason, and nothing is written.
        body = {"name": None}
        self.state.job = name
        got, found = await self.ask("POST", f"/events/{name}/subjects/sc/identity", body)
        self.assertEqual((got, "analys" in found["detail"]), (409, True))
        self.assertEqual((await self.ask("PUT", f"/events/{name}/feedback", {"right": False, "should": "none"}))[0], 409)
        self.state.job = None
        self.state.archiving = name
        got, found = await self.ask("POST", f"/events/{name}/subjects/sc/identity", body)
        self.assertEqual((got, "moved to the share" in found["detail"]), (409, True))
        self.state.archiving = None
        self.state.deleting.add(name)
        self.assertEqual((await self.ask("POST", f"/events/{name}/subjects/sc/identity", body))[0], 409)
        self.state.deleting.clear()
        self.state.sealing.add(name)
        got, found = await self.ask("DELETE", f"/events/{name}/subjects/sc/identity")
        self.assertEqual((got, "recorded" in found["detail"]), (409, True))
        self.state.sealing.clear()
        # A move to Recently deleted that still runs holds the claim: the correction waits.
        with self.state.trash.claim(name):
            got, found = await self.ask("POST", f"/events/{name}/subjects/sc/identity", body)
            self.assertEqual((got, "moved" in found["detail"]), (409, True))
            self.assertEqual((await self.ask("PUT", f"/events/{name}/feedback", {"right": False, "should": "none"}))[0], 409)
        self.assertEqual(self.stored(name), before[0])
        # A report that is not finished has no subjects to correct yet.
        data = self.stored(name)
        data["state"] = "recorded"
        self.put(data)
        self.assertEqual((await self.ask("POST", f"/events/{name}/subjects/sc/identity", body))[0], 409)
        self.assertIsNone(self.state.tagging)

    async def test_the_claim_is_held_while_a_correction_is_written(self):
        name, seen = self.ids[2], []
        real = corrections.say_identity

        def slow(data, subject, body):
            seen.append(name in self.state.trash.moving)
            with self.assertRaises(live.Busy):
                with self.state.trash.claim(name):  # what a delete, restore or removal would do
                    pass
            return real(data, subject, body)

        with mock.patch.object(corrections, "say_identity", slow):
            self.assertEqual((await self.ask("POST", f"/events/{name}/subjects/sc/identity", {"name": None}))[0], 200)
        self.assertEqual((seen, self.state.trash.moving), ([True], set()))

    async def test_into_recently_deleted_and_back(self):
        name = self.ids[2]
        await self.ask("POST", f"/events/{name}/subjects/sc/identity", {"name": None})
        await self.ask("PUT", f"/events/{name}/feedback", {"right": False, "should": "concern", "note": "not Alex"})
        before = self.stored(name)
        self.assertEqual((await self.ask("DELETE", f"/events/{name}"))[0], 200)
        trashed = (await self.ask("GET", f"/trash/{name}"))[1]
        self.assertEqual((trashed["corrected"]["what"], trashed["verdict"]["level"]), (["should", "identity"], "concern"))
        # In Recently deleted it is no stored event: 404, as on every route.
        self.assertEqual((await self.ask("POST", f"/events/{name}/subjects/sc/identity", {"confirm": True}))[0], 404)
        self.assertEqual(self.state.index.lessons(), [])
        self.assertEqual((await self.ask("POST", f"/trash/{name}/restore"))[0], 200)
        self.assertEqual(self.stored(name), before)
        row = await self.row(name)
        self.assertEqual((row["corrected"]["what"], row["verdict"]["level"], row["who"]), (["should", "identity"], "concern", "unknown"))
        self.assertEqual(len(self.state.index.lessons()), 1)

    async def test_a_dry_run_shows_the_effect_and_stores_nothing(self):
        for name in self.ids[:2]:
            await live.judge_event(self.state, name)
        await self.drain()
        await self.ask("PUT", f"/events/{self.ids[0]}/feedback", {"right": False, "should": "concern", "note": "nobody should stand there"})
        name = self.ids[1]
        before = (live.EVENTS / name / "event.json").read_bytes(), len(self.state.model.asked)
        status, found = await self.ask("POST", f"/events/{name}/verdict", query="dry=true")
        self.assertEqual((status, found["dry"], found["lessons"]), (200, True, True))
        self.assertEqual((found["stored"]["level"], found["verdict"]["level"]), ("notable", "notable"))
        self.assertEqual(found["verdict"]["corrections"], [{"event": self.ids[0], "should": "concern"}])
        self.assertEqual(len(found["told"]), 1)
        self.assertIn("The owner said it should have been concern, which raised the level, and wrote: nobody should stand there.", found["told"][0])
        self.assertIn(found["told"][0], self.state.model.asked[-1])
        status, plain = await self.ask("POST", f"/events/{name}/verdict", query="dry=true&lessons=false")
        self.assertEqual((status, plain["told"], "corrections" in plain["verdict"]), (200, [], False))
        self.assertNotIn(verdict.CORRECTED_HEAD, self.state.model.asked[-1])
        self.assertEqual((live.EVENTS / name / "event.json").read_bytes(), before[0])
        self.assertEqual(len(self.state.model.asked), before[1] + 2)
        self.assertTrue(self.state.verdicts.empty())
        self.assertIsNone(self.state.tagging)
        # The stored verdict is still current: a correction elsewhere does not make it stale.
        self.assertEqual(await live.judge_event(self.state, name), "unchanged")
        # The next real verdict on a like event hears it, and says so in its report.
        self.assertEqual(await live.judge_event(self.state, name, force=True), "judged")
        self.assertEqual(self.stored(name)["verdict"]["corrections"], [{"event": self.ids[0], "should": "concern"}])
        self.assertEqual((await self.ask("POST", "/events/20270101-000000-yard/verdict", query="dry=true"))[0], 404)

    async def test_a_new_analysis_keeps_the_corrections(self):
        """``live_post`` writes a whole new analysis and then calls ``corrections.apply``."""
        name = self.cat["id"]
        await self.ask("PUT", f"/events/{name}/subjects/sc/species", {"wrong": True, "species": "raccoon"})
        data = self.stored(name)
        fresh = yard([animal("t4", 1100, 9200)], clock="16:00:00")
        data.update(analysis=fresh["analysis"], clear_labels=fresh["clear_labels"])
        corrections.apply(data)
        self.put(data)
        detail = (await self.ask("GET", f"/events/{name}"))[1]
        self.assertEqual((detail["corrections"][0]["subject"], detail["analysis"]["subjects"][0]["species"]["name"]), ("st4", "raccoon"))
        self.assertEqual((await self.ask("DELETE", f"/events/{name}/subjects/st4/species"))[0], 200)
        self.assertEqual(self.subject(name)["species"]["name"], "cat")


class OnTheShare(unittest.IsolatedAsyncioTestCase):
    """A correction on an archived event is written to the share and its list row follows."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        shutil.rmtree(SHM / "events", True)
        shutil.rmtree(SHM / "trash", True)
        self.addCleanup(shutil.rmtree, SHM / "events", True)
        self.addCleanup(shutil.rmtree, SHM / "trash", True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp), ("TRASH_HOURS", 24.0),
                            ("VERDICT_PAUSE_S", 0), ("VERDICT", True), ("VERDICT_PICTURES", False)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        live.EVENTS.mkdir()
        self.share = Archive(SHM, self.tmp / "archived", 10**9, log=lambda *a: None)
        self.share.probe()
        self.data = one("15:43:50", "c", extra=named())
        folder = live.EVENTS / self.data["id"]
        folder.mkdir()
        (folder / "play.mp4").write_bytes(b"video")
        (folder / "event.json").write_text(json.dumps(self.data))
        self.share.store(folder)
        shutil.rmtree(folder, True)
        self.state = live.State()
        self.state.share = self.share
        self.state.model = Answering("notable")
        self.state.trash = Trash(self.tmp, live.EVENTS, self.share, 24.0, log=lambda *a: None)
        self.app = live.build_app(self.state)

    async def test_corrected_on_the_share_deleted_and_brought_back(self):
        name = self.data["id"]
        status, _, found = await call(self.app, "POST", f"/events/{name}/subjects/sc/identity", "", {"name": None})
        self.assertEqual((status, found["correction"]["said"]), (200, "not"))
        status, _, found = await call(self.app, "PUT", f"/events/{name}/feedback", "", {"right": False, "should": "concern"})
        self.assertEqual((status, found["verdict"]["level"]), (200, "concern"))
        stored = json.loads((self.share.events / name / "event.json").read_text())
        self.assertEqual((stored["corrections"][0]["said"], stored["feedback"]["should"]), ("not", "concern"))
        self.assertFalse((live.EVENTS / name).exists())
        row = self.share.row(name)
        self.assertEqual((row["corrected"]["what"], row["names"], row["verdict"]["level"]), (["should", "identity"], [], "concern"))
        self.assertEqual(len(self.state.index.lessons()), 1)
        # While the share is away the correction is refused and nothing is half written.
        self.share.down = True
        status, _, found = await call(self.app, "DELETE", f"/events/{name}/subjects/sc/identity")
        self.assertEqual(status, 503)
        self.share.down = False
        # To Recently deleted on the share and back: the report is the same file.
        self.assertEqual((await call(self.app, "DELETE", f"/events/{name}"))[0], 200)
        self.assertEqual(self.state.index.lessons(), [])
        self.assertEqual((await call(self.app, "POST", f"/trash/{name}/restore"))[0], 200)
        self.assertEqual(json.loads((self.share.events / name / "event.json").read_text()), stored)
        self.assertEqual(self.share.row(name)["corrected"]["what"], ["should", "identity"])


if __name__ == "__main__":
    unittest.main()
