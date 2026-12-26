"""Verdicts: the rules, the message for the model and the checks on its answer.

Hand-written reports and a stand-in model. No video, no network.
"""

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from haven_camera import archive, live, verdict
from haven_camera.archive import Archive

ZONES = {
    "revision": 3,
    "updated_at": "2026-12-25T10:00:00+00:00",
    "areas": [
        {"id": "yd", "name": "Front Yard", "kind": "property"},
        {"id": "dr", "name": "Front Porch", "kind": "door"},
    ],
    "lines": [{"id": "ln", "name": "Driveway Entrance 1", "inside": "right"}],
}
OUTSIDE = {"stays": [], "crossings": [], "tags": ["outside"], "summary": "outside every drawn area"}
AT_DOOR = {
    "stays": [
        {"area": "yd", "name": "Front Yard", "kind": "property", "from": 31000, "to": 52000, "ms": 21000},
        {"area": "dr", "name": "Front Porch", "kind": "door", "from": 36000, "to": 50000, "ms": 14000},
    ],
    "crossings": [
        {"line": "ln", "name": "Driveway Entrance 1", "t": 30500, "direction": "onto"},
        {"line": "ln", "name": "Driveway Entrance 1", "t": 53000, "direction": "off",
         "inferred": True, "unseen": [52000, 54000]},
    ],
    "tags": ["at_door", "on_property", "crossed_onto", "crossed_off"],
    "summary": "crossed onto the property at 0:31, at the door 0:36 to 0:50",
}


def car(key="c1", static=False, zones=OUTSIDE, **more):
    return {"id": "s" + key, "label": "vehicle", "type": "car", "tracks": [key], "static": static,
            "start": 1000, "end": 9000, **({"zones": zones} if zones else {}), **more}


def person(key="p1", zones=AT_DOOR, **more):
    return {"id": "s" + key, "label": "person", "type": None, "tracks": [key], "static": False,
            "start": 30000, "end": 55000, **({"zones": zones} if zones else {}), **more}


def known(**more):
    return person(faces=["p1"], name="Alex", confidence=0.97, face_result="recognised", **more)


def stranger(**more):
    return person(faces=["p1"], face_result="unknown_person", **more)


def event(subjects, zones=ZONES, started="2026-12-24T11:21:30+00:00", camera="front", **more):
    analysis = {"tracks": [], "subjects": list(subjects)}
    if zones:
        analysis["zones"] = zones
    return {"id": f"20261224-032130-{camera}", "camera": camera, "state": "analysed",
            "started_at": started, "pre_roll_ms": 30000, "duration_ms": 60000,
            "analysis": analysis, **more}


class Fake:
    """A model that gives the prepared answers in turn."""

    name = "test-model"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []
        self.sent = []

    def ask(self, system, user, pictures=(), schema=None, name="verdict", timeout=None):
        self.asked.append(user)
        self.sent.append((system, tuple(pictures), name, timeout))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


def good(level="concern", subject="S1", reason="An unknown person stood at the door at 03:21 in darkness."):
    return json.dumps({"level": level, "subject": subject, "reason": reason})


NOTES = verdict.empty_notes()


class Rules(unittest.TestCase):
    def ruled(self, data):
        return verdict.rule(verdict.facts(data))

    def test_nothing_moving_is_none(self):
        self.assertEqual(self.ruled(event([]))[::2], ("none", "nothing_moving"))
        self.assertEqual(self.ruled(event([car(static=True)]))[::2], ("none", "nothing_moving"))
        empty = event([car(static=True)], state="empty")
        self.assertEqual(self.ruled(empty)[::2], ("none", "nothing_moving"))

    def test_only_ignored_movement_is_none(self):
        self.assertEqual(self.ruled(event([person(ignored=True)]))[::2], ("none", "ignored_only"))

    def test_vehicles_outside_every_area_are_none(self):
        street = {"stays": [{"area": "st", "name": "Road", "kind": "street", "from": 0, "to": 9, "ms": 9}],
                  "crossings": [], "tags": ["on_street"]}
        level, reason, name = self.ruled(event([car("a"), car("b", zones=street), car("c", static=True)]))
        self.assertEqual((level, name), ("none", "vehicles_outside"))
        self.assertIn("2 vehicles", reason)

    def test_a_vehicle_that_crosses_or_enters_goes_to_the_model(self):
        crossed = {**OUTSIDE, "crossings": [AT_DOOR["crossings"][0]]}
        self.assertIsNone(self.ruled(event([car("a"), car("b", zones=crossed)])))
        parked = {**OUTSIDE, "stays": [AT_DOOR["stays"][0]]}
        self.assertIsNone(self.ruled(event([car(zones=parked)])))

    def test_people_and_animals_go_to_the_model(self):
        self.assertIsNone(self.ruled(event([known()])))
        self.assertIsNone(self.ruled(event([person(zones=OUTSIDE)])))
        cat = {**person(zones=OUTSIDE), "label": "animal", "type": "cat"}
        self.assertIsNone(self.ruled(event([cat])))

    def test_a_camera_without_areas_cannot_call_vehicles_outside(self):
        self.assertIsNone(self.ruled(event([car(zones=None)], zones=None)))
        self.assertEqual(self.ruled(event([car(static=True, zones=None)], zones=None))[2], "nothing_moving")

    def test_an_event_without_analysis_gets_no_level(self):
        data = {"camera": "front", "state": "fluent_only", "started_at": "2026-12-24T11:21:30+00:00"}
        self.assertEqual(self.ruled(data)[::2], (None, "not_analysed"))
        made = verdict.judge(data, NOTES, Fake())
        self.assertIsNone(made["level"])
        self.assertEqual(made["by"], "rule:not_analysed")
        self.assertIn("not analysed", made["error"])

    def test_older_events_without_subjects_use_their_tracks(self):
        data = event([])
        del data["analysis"]["subjects"]
        data["analysis"]["tracks"] = [
            {"id": "aa", "label": "vehicle", "type": "car", "static": False, "zones": OUTSIDE,
             "points": [{"t": 1000, "box": [0, 0, 1, 1]}, {"t": 5000, "box": [0, 0, 1, 1]}]}
        ]
        found = verdict.facts(data)
        self.assertEqual(found["subjects"][0]["seconds"], 4)
        self.assertEqual(verdict.rule(found)[2], "vehicles_outside")

    def test_a_rule_needs_no_model(self):
        model = Fake()
        made = verdict.judge(event([car()]), NOTES, model)
        self.assertEqual((made["level"], made["by"]), ("none", "rule:vehicles_outside"))
        self.assertEqual(model.asked, [])
        self.assertEqual(verdict.judge(event([car()]), NOTES, None)["level"], "none")


class Message(unittest.TestCase):
    def text(self, data, dark=None, notes=""):
        return verdict.describe(verdict.facts(data, dark), notes)

    def test_a_recognised_person_at_the_door_at_night(self):
        with mock.patch.dict("os.environ", {"TZ": "UTC"}):
            text, labels = self.text(event([known(), car("x"), car("y", static=True)]), dark=True)
        self.assertEqual(labels, {"S1": "sp1"})
        self.assertIn("Camera: front", text)
        self.assertIn("Thursday 24 December 2026", text)
        self.assertIn("Light: dark, the camera was in infrared night mode", text)
        self.assertIn("Drawn areas on this camera: Front Yard (property), Front Porch (door).", text)
        self.assertIn("Lines onto the property: Driveway Entrance 1.", text)
        self.assertIn("S1: person. Identity: recognised by face as Alex, an enrolled person (match 0.97).", text)
        self.assertIn("(25 s)", text)
        self.assertIn("in Front Porch (door) from", text)
        self.assertIn("for 14 s", text)
        self.assertIn("crossed onto the property over Driveway Entrance 1 at", text)
        self.assertIn("(inferred, not seen)", text)
        self.assertIn("Also moving: one vehicle that entered no drawn area and crossed no line.", text)
        self.assertIn("Not moving the whole time (parked vehicles or scenery, not judged): 1", text)
        self.assertTrue(text.endswith("Household notes: none given."))
        # Playback times and curly quotes from the tag summary never reach the model.
        self.assertNotIn("0:31", text)
        self.assertTrue(text.isascii())

    def test_times_are_wall_clock_from_the_trigger(self):
        found = verdict.facts(event([person()], started="2026-12-24T11:21:30+00:00"))
        subject = found["subjects"][0]
        # The clip starts 30 s before the trigger. 30000 ms on its clock is the trigger.
        began = __import__("datetime").datetime.fromisoformat("2026-12-24T11:21:30+00:00").astimezone()
        self.assertEqual(subject["from"], began.strftime("%H:%M:%S"))
        self.assertEqual(subject["seconds"], 25)
        self.assertEqual(found["time"], began.isoformat(timespec="seconds"))

    def test_identity_is_stated_never_guessed(self):
        text, _ = self.text(event([stranger()]))
        self.assertIn("Identity: unknown, a usable face matched nobody enrolled.", text)
        text, _ = self.text(event([person(face_frames=40, face_usable=0)]))
        self.assertIn("Identity: no usable face, so it is not known who this is.", text)
        text, _ = self.text(event([person(faces=["p1"], face_result="conflicting_views")]))
        self.assertIn("Identity: no usable face", text)
        text, _ = self.text(event([person(face_result="service_unavailable")]))
        self.assertIn("Identity: not checked, the face service was unavailable.", text)
        self.assertIn("Light: not known", text)

    def test_a_camera_without_areas_gives_no_positions(self):
        text, _ = self.text(event([stranger(zones=None)], zones=None, camera="backyard"), dark=False)
        self.assertIn("Drawn areas on this camera: none. Positions are not known.", text)
        self.assertNotIn("Position:", text)
        self.assertNotIn("drawn areas the whole time", text)
        self.assertIn("colour picture", text)

    def test_an_undrawn_part_of_the_picture_is_not_off_the_property(self):
        text, _ = self.text(event([stranger(zones=OUTSIDE)]), dark=True)
        self.assertIn("Position: in none of the drawn areas the whole time, so the position is not known.", text)
        self.assertNotIn("outside", text)
        self.assertIn("does not mean off the property", verdict.SYSTEM)

    def test_notes_general_and_for_one_camera(self):
        notes = {"global": "Deliveries by day are normal.", "cameras": {"front": "The post comes at ten."}}
        self.assertEqual(
            verdict.notes_for(notes, "front"),
            "Deliveries by day are normal.\nFor this camera: The post comes at ten.",
        )
        self.assertEqual(verdict.notes_for(notes, "back"), "Deliveries by day are normal.")
        self.assertEqual(verdict.notes_for(NOTES, "front"), "")
        text, _ = self.text(event([known()]), notes=verdict.notes_for(notes, "front"))
        self.assertTrue(text.endswith("Household notes: \nDeliveries by day are normal.\nFor this camera: The post comes at ten."))

    def test_a_subject_that_never_moved_is_pointed_out(self):
        data = event([person(zones=OUTSIDE, tracks=["p1"])])
        box = lambda n: [0.86 + 0.001 * (n % 3), 0.67, 0.99, 0.995]  # noqa: E731
        data["analysis"]["tracks"] = [{"id": "p1", "label": "person",
                                       "points": [{"t": n * 200, "box": box(n)} for n in range(40)]}]
        found = verdict.facts(data)
        self.assertTrue(found["subjects"][0]["stayed_put"])
        text, _ = verdict.describe(found)
        self.assertIn("Movement: it stayed in one place the whole time, so it may be a still object.", text)
        # A walk across the picture is not.
        data["analysis"]["tracks"][0]["points"] = [
            {"t": n * 200, "box": [0.1 + n * 0.01, 0.4, 0.15 + n * 0.01, 0.8]} for n in range(40)
        ]
        found = verdict.facts(data)
        self.assertFalse(found["subjects"][0]["stayed_put"])
        self.assertNotIn("Movement:", verdict.describe(found)[0])
        self.assertTrue(verdict.judge(data, NOTES, Fake(good()))["facts"]["subjects"][0]["stayed_put"] is False)

    def test_joined_pieces_and_a_weak_join(self):
        joined = person(joins=[{"strength": 0.92}, {"strength": 0.52}])
        joined["tracks"] = ["a", "b", "c"]
        text, _ = self.text(event([joined]))
        self.assertIn("Followed in 3 pieces joined into one subject, weakest join 0.52 (weak).", text)

    def test_people_first_and_many_subjects_are_counted(self):
        crossed = {**OUTSIDE, "crossings": [AT_DOOR["crossings"][0]]}
        cars = [car(f"c{n}", zones=crossed) for n in range(10)]
        text, labels = self.text(event([*cars, stranger()]))
        self.assertEqual(labels["S1"], "sp1")
        self.assertEqual(len(labels), verdict.MAX_SUBJECTS)
        self.assertIn("Also moving, not described: 3 more.", text)

    def test_the_fingerprint_follows_facts_and_notes(self):
        data = event([known()])
        first = verdict.basis_of(data, NOTES, True)
        self.assertEqual(first, verdict.basis_of(json.loads(json.dumps(data)), NOTES, True))
        self.assertNotEqual(first, verdict.basis_of(data, NOTES, False))
        self.assertNotEqual(first, verdict.basis_of(data, {**NOTES, "global": "Nobody is expected at night."}, True))
        other = {**NOTES, "cameras": {"back": "x"}}
        self.assertEqual(first, verdict.basis_of(data, other, True))
        self.assertNotEqual(first, verdict.basis_of(event([stranger()]), NOTES, True))

    def test_the_prompt_is_plain_and_names_the_scale(self):
        self.assertTrue(verdict.SYSTEM.isascii())
        for level in verdict.LEVELS:
            self.assertIn(f"- {level}:", verdict.SYSTEM)
        self.assertEqual(verdict.SCHEMA["properties"]["level"]["enum"], list(verdict.LEVELS))


class Answers(unittest.TestCase):
    LABELS = {"S1": "sp1", "S2": "sc1"}

    def test_a_good_answer(self):
        found = verdict.parse(good(), self.LABELS, True)
        self.assertEqual(found, {"level": "concern", "subject": "sp1",
                                 "reason": "An unknown person stood at the door at 03:21 in darkness."})

    def test_words_around_the_object_are_ignored(self):
        found = verdict.parse("```json\n" + good("none", "") + "\n```", self.LABELS, True)
        self.assertEqual((found["level"], found["subject"]), ("none", None))

    def test_bad_answers_are_refused(self):
        for text in (
            "", None, "A person was at the door.", "[1, 2]", '{"level": "concern"',
            json.dumps({"level": "alarm", "subject": "S1", "reason": "A person was at the door."}),
            json.dumps({"level": "concern", "subject": "S1"}),
            json.dumps({"level": "concern", "subject": "S1", "reason": 7}),
            json.dumps({"level": "concern", "subject": "S1", "reason": "?!"}),
            json.dumps({"level": "concern", "subject": "S9", "reason": "A person was at the door."}),
        ):
            with self.assertRaises(verdict.BadAnswer, msg=text):
                verdict.parse(text, self.LABELS, True)

    def test_the_reason_is_made_plain(self):
        text = json.dumps({"level": "notable", "subject": "S1",
                           "reason": "An “unknown” person \U0001f6a8 was *seen* at 03:21 — no usable face"})
        reason = verdict.parse(text, self.LABELS, True)["reason"]
        self.assertEqual(reason, "An unknown person was seen at 03:21 no usable face.")
        long = json.dumps({"level": "notable", "subject": "S1", "reason": "word " * 200})
        self.assertLessEqual(len(verdict.parse(long, self.LABELS, True)["reason"]), verdict.MAX_REASON + 1)

    def test_no_positions_without_drawn_areas(self):
        for reason in ("An unknown person was on the property at 15:40.",
                       "An unknown person stood at the front door at 15:40.",
                       "A car was on the driveway at 15:40."):
            text = good("notable", "S1", reason)
            with self.assertRaises(verdict.BadAnswer):
                verdict.parse(text, self.LABELS, False)
            self.assertEqual(verdict.parse(text, self.LABELS, True)["level"], "notable")
        fine = good("notable", "S1", "An unknown person was in view for 80 seconds at 15:40, position not known.")
        self.assertEqual(verdict.parse(fine, self.LABELS, False)["level"], "notable")

    def test_the_only_subject_is_the_one_meant(self):
        found = verdict.parse(good(subject=""), {"S1": "sp1"}, True)
        self.assertEqual(found["subject"], "sp1")


class Judging(unittest.TestCase):
    def test_the_model_decides_and_the_facts_are_kept(self):
        model = Fake(good())
        made = verdict.judge(event([stranger(), car("x")]), NOTES, model, dark=True)
        self.assertEqual(made["level"], "concern")
        self.assertEqual(made["by"], "model:test-model")
        self.assertEqual(made["reason"], "An unknown person stood at the door at 03:21 in darkness.")
        facts = made["facts"]
        self.assertEqual((facts["camera"], facts["dark"], facts["zones"], facts["moving"]), ("front", True, True, 2))
        self.assertEqual(facts["subject"], "sp1")
        self.assertEqual(facts["subjects"][0]["who"], "unknown")
        self.assertEqual(facts["subjects"][0]["areas"], ["Front Yard", "Front Porch"])
        self.assertIn("onto Driveway Entrance 1", facts["subjects"][0]["crossings"][0])
        self.assertTrue(facts["subjects"][0]["crossings"][1].endswith("inferred"))
        self.assertNotIn("error", made)
        self.assertEqual(len(model.asked), 1)
        self.assertEqual(verdict.judge(event([known()]), NOTES, Fake(good("none")))["facts"]["subjects"][0]["who"], "Alex")

    def test_one_more_try_after_a_bad_answer(self):
        model = Fake("It looks like a concern.", good())
        made = verdict.judge(event([stranger()]), NOTES, model)
        self.assertEqual(made["level"], "concern")
        self.assertIn("not a JSON object", made["retried"])
        self.assertIn("Your last answer was rejected", model.asked[1])

    def test_two_bad_answers_give_no_verdict(self):
        made = verdict.judge(event([stranger()]), NOTES, Fake("no", "still no"))
        self.assertIsNone(made["level"])
        self.assertIsNone(made["reason"])
        self.assertTrue(made["answered"])
        self.assertIn("JSON", made["error"])

    def test_a_model_that_is_away_gives_no_verdict(self):
        made = verdict.judge(event([stranger()]), NOTES, Fake(verdict.NoVerdict("the model could not be reached")))
        self.assertIsNone(made["level"])
        self.assertEqual(made["error"], "the model could not be reached")
        self.assertFalse(made["answered"])
        self.assertEqual(verdict.judge(event([stranger()]), NOTES, None)["error"], "the model verdict is turned off")

    def test_an_address_nobody_answers_at(self):
        model = verdict.Model("http://127.0.0.1:9/v1", 2)
        with self.assertRaises(verdict.NoVerdict):
            model.ask("s", "u")
        with self.assertRaises(verdict.NoVerdict):
            verdict.Model("", 2).ask("s", "u")

    def test_row_and_feedback(self):
        made = verdict.judge(event([stranger()]), NOTES, Fake(good()))
        row = archive.summary({**event([stranger()]), "verdict": made, "feedback": {"right": False}}, True)
        self.assertEqual(set(row["verdict"]), {"level", "reason", "by", "at"})
        self.assertEqual(row["feedback"], {"right": False})
        self.assertNotIn("analysis", row)
        none = verdict.brief({"level": None, "error": "the model could not be reached", "by": "model", "at": "x"})
        self.assertEqual(none["level"], None)
        self.assertNotIn("reason", none)
        said = verdict.feedback({"verdict": made}, False, "  It was the\npost.  ")
        self.assertEqual((said["right"], said["note"], said["level"]), (False, "It was the post.", "concern"))
        self.assertEqual(said["verdict_at"], made["at"])
        with self.assertRaises(ValueError):
            verdict.feedback({}, "yes", "")
        with self.assertRaises(ValueError):
            verdict.feedback({}, True, "x" * (verdict.MAX_FEEDBACK + 1))


STREET = {"stays": [{"area": "st", "name": "Road", "kind": "street", "from": 30000, "to": 52000, "ms": 22000}],
          "crossings": [], "tags": ["on_street"]}
CROSSED = {**OUTSIDE, "crossings": [AT_DOOR["crossings"][0]]}
HOME = {**NOTES, "revision": 1, "global": "A person with a cat in daylight is me."}
BY_TIME = "An unknown person was in view at 03:21, and Alex was recognised shortly before."
BY_NOTES = "An unknown person with a cat was in view, which the household notes say is normal."
IN_VIEW = "An unknown person was in view for 25 seconds at 03:21."


def linked(name="Alex", between=False, recent=()):
    """The context of an event whose person carries on from a recognised one."""
    link = {"event": "20261224-032000-front", "subject": "sx", "gap_ms": 20000, "strength": 0.9,
            "distance": 0.0, "who": "recognised", "name": name}
    carried = {"name": name, "event": link["event"], "subject": "sx", "direction": "earlier", "hops": 1,
               "strength": 0.9, "at": 1798111200000}
    if between:
        carried["unknown_between"] = True
    return {"links": {"sp1": {"continues_from": link, "carried": carried}}, "neighbours": {},
            "recent": list(recent), "visits": []}


def before(*people, camera="front", ago=240, vehicles=()):
    """One row of "Recently" as ``context.build`` gives it. Alex recognised, unless told otherwise."""
    return {"event": f"20261224-0316{ago % 60:02d}-{camera}", "camera": camera, "at": 1798111000000 - ago * 1000,
            "ago_s": ago, "people": list(people or [{"who": "recognised", "name": "Alex"}]),
            "vehicles": list(vehicles)}


def recently(*rows):
    return {"links": {}, "neighbours": {}, "recent": list(rows), "visits": []}


class Unexplained(unittest.TestCase):
    """Who keeps an event at notable or above, and what the model is told of other events."""

    def found(self, subjects, around=None, **more):
        return verdict.facts(event(subjects, **more), None, around)

    def test_a_person_nobody_can_place_is_unexplained(self):
        for one in (stranger(), person(), person(face_result="service_unavailable"),
                    stranger(zones=OUTSIDE), stranger(zones=None)):
            found = self.found([one])
            self.assertEqual(found["unexplained"], ["sp1"], one)
        kept = verdict.judge(event([stranger()]), NOTES, Fake(good()))["facts"]
        self.assertEqual((kept["unexplained"], kept["recent_names"]), (["sp1"], False))

    def test_a_face_a_street_or_a_link_explains(self):
        cat = {**person(zones=OUTSIDE), "label": "animal", "type": "cat"}
        for subjects in ([known()], [stranger(zones=STREET)], [person(zones=STREET)], [car(zones=CROSSED)], [cat]):
            found = self.found(subjects)
            self.assertEqual(found["unexplained"], [], subjects)
        found = self.found([person()], linked())
        self.assertEqual(found["unexplained"], [])
        self.assertEqual(found["subjects"][0]["carried"]["name"], "Alex")
        # A street area and something else that is drawn is not passing by.
        both = {**STREET, "stays": STREET["stays"] + [AT_DOOR["stays"][0]]}
        self.assertEqual(self.found([stranger(zones=both)])["unexplained"], ["sp1"])
        self.assertEqual(self.found([stranger(zones={**STREET, "crossings": CROSSED["crossings"]})])["unexplained"], ["sp1"])

    def test_a_link_that_a_face_contradicts_does_not_explain(self):
        # The subject's own usable face matched nobody, yet the link says Alex.
        found = self.found([stranger()], linked())
        self.assertEqual(found["unexplained"], ["sp1"])
        text, _ = verdict.describe(found)
        self.assertIn("Identity: unknown, a usable face matched nobody enrolled. Carried over: probably the same person", text)
        self.assertIn("The usable face in this event matched nobody enrolled, so the face and the link disagree.", text)
        self.assertNotIn("No link to a recognised person.", text)
        # No face here, but the links pass a subject whose usable face matched nobody.
        found = self.found([person()], linked(between=True))
        self.assertEqual(found["unexplained"], ["sp1"])
        self.assertIn("A usable face in a linked event between the two matched nobody enrolled, so that face and the link disagree.",
                      verdict.describe(found)[0])
        # A link with nothing against it says neither.
        self.assertNotIn("disagree", verdict.describe(self.found([person()], linked()))[0])

    def test_the_message_says_when_there_is_no_link(self):
        for one in (stranger(), person(), person(face_result="service_unavailable")):
            self.assertIn("No link to a recognised person. In view from", verdict.describe(self.found([one]))[0])
        self.assertNotIn("No link", verdict.describe(self.found([known()]))[0])
        self.assertNotIn("No link", verdict.describe(self.found([person()], linked()))[0])
        self.assertNotIn("No link", verdict.describe(self.found([car(zones=CROSSED)]))[0])

    def test_somebody_recognised_in_another_event_is_not_told_for_a_person(self):
        for one in (stranger(), person(), person(face_result="service_unavailable")):
            alone = self.found([one])
            found = self.found([one], recently(before()))
            self.assertEqual((found["recent"], found["recent_names"]), ([], False))
            text = verdict.describe(found)[0]
            self.assertNotIn("Alex", text)
            # Word for word what the model reads without that event, and the same fingerprint.
            self.assertEqual(text, verdict.describe(alone)[0])
            self.assertEqual(verdict.basis(found, ""), verdict.basis(alone, ""))
            self.assertIn("Recently: no other event with an unidentified person, or a vehicle on or off the property, "
                          "ended in the 10 minutes before this one.", text)

    def test_nor_is_somebody_probably_known_by_links_there(self):
        probably = before({"who": "no_usable_face", "carried": "Alex"}, {"who": "unknown", "carried": "Alex"})
        found = self.found([stranger()], recently(probably))
        self.assertEqual(found["recent"], [])
        self.assertEqual(verdict.describe(found)[0], verdict.describe(self.found([stranger()]))[0])

    def test_a_vehicle_is_told_who_was_recognised_on_its_camera(self):
        found = self.found([car(zones=CROSSED)], recently(before()))
        self.assertTrue(found["recent_names"])
        self.assertEqual(found["recent"][0]["people"], [{"who": "recognised", "name": "Alex"}])
        text = verdict.describe(found)[0]
        self.assertIn("ended 4 min before: a person recognised by face as Alex.", text)
        # On a camera without drawn areas every moving vehicle is described.
        found = self.found([car(zones=None)], recently(before(camera="backyard")), zones=None, camera="backyard")
        self.assertEqual(len(found["recent"]), 1)
        # A recognised person here and a vehicle: as before.
        self.assertEqual(len(self.found([known(), car(zones=CROSSED)], recently(before()))["recent"]), 1)
        # Somebody probably known by links counts for a vehicle as it did.
        probably = before({"who": "no_usable_face", "carried": "Alex"})
        self.assertIn("a person with no usable face (probably Alex, carried over from a neighbouring event)",
                      verdict.describe(self.found([car(zones=CROSSED)], recently(probably)))[0])

    def test_but_not_from_another_camera_and_not_beside_an_unexplained_person(self):
        found = self.found([car(zones=CROSSED)], recently(before(camera="backyard")))
        self.assertEqual((found["recent"], found["recent_names"]), ([], True))
        self.assertIn("Recently: no other event with a person recognised on this camera, an unidentified person, "
                      "or a vehicle on or off the property, ended in the 10 minutes before this one.",
                      verdict.describe(found)[0])
        # A vehicle that only passed is not described, so nothing is told for it.
        self.assertFalse(self.found([known(), car()], recently(before()))["recent_names"])
        # With somebody unexplained in the event the model hears of nobody recognised elsewhere,
        # so a vehicle beside that person cannot bring the reason in.
        pair = [stranger(), car(zones=CROSSED)]
        found = self.found(pair, recently(before()))
        self.assertEqual((found["recent"], found["recent_names"], found["unexplained"]), ([], False, ["sp1"]))
        self.assertEqual(verdict.describe(found)[0], verdict.describe(self.found(pair))[0])

    def test_unidentified_people_and_vehicles_are_always_told(self):
        left = {"type": "car", "crossed": ["off"], "lines": ["Driveway Entrance 2"]}
        rows = recently(
            before(vehicles=[left], ago=60),
            before({"who": "unknown"}, {"who": "recognised", "name": "Alex"}, camera="backyard", ago=120),
            before({"who": "no_usable_face"}, ago=180),
        )
        found = self.found([stranger()], rows)
        self.assertEqual([r["people"] for r in found["recent"]], [[], [{"who": "unknown"}], [{"who": "no_usable_face"}]])
        text = verdict.describe(found)[0]
        self.assertIn("ended 60 s before: a vehicle (car) left the property over Driveway Entrance 2.", text)
        self.assertIn("on backyard, ended 2 min before: a person with an unknown face.", text)
        self.assertNotIn("Alex", text)

    def test_the_rows_are_counted_after_the_untold_ones_are_dropped(self):
        rows = [before(ago=60 + n) for n in range(5)] + [before({"who": "unknown"}, ago=500)]
        found = self.found([stranger()], recently(*rows))
        self.assertEqual([r["ago_s"] for r in found["recent"]], [500])
        told = self.found([car(zones=CROSSED)], recently(*rows))["recent"]
        self.assertEqual([r["ago_s"] for r in told], [60, 61, 62, 63])

    def test_the_guidance_says_so(self):
        for words in ("It never lowers the level for a person", "A vehicle has no identity of its own",
                      "time alone can explain one", "never none because of somebody recognised in another event",
                      "a face and the link disagree", "never to none",
                      "say in the reason that the household notes say so", "They outweigh the levels above"):
            self.assertIn(words, verdict.SYSTEM)
        self.assertNotIn("may be one level lower than otherwise", verdict.SYSTEM)


class Hold(unittest.TestCase):
    """A none for a person must rest on a face, a link, a street area or the household notes."""

    def judge(self, subjects, *answers, notes=NOTES, around=None, **more):
        model = Fake(*answers)
        return verdict.judge(event(subjects, **more), notes, model, around=around), model

    def test_none_for_a_person_nothing_explains_is_refused_and_asked_again(self):
        for one in (stranger(), person(), person(face_result="service_unavailable"), stranger(zones=None)):
            made, model = self.judge([one], good("none", reason=BY_TIME), good("notable", reason=IN_VIEW),
                                     zones=ZONES if "zones" in one else None)
            self.assertEqual(made["level"], "notable", one)
            self.assertEqual(
                made["retried"],
                "the level was none, but S1 is not recognised and has no sure link to a recognised person, "
                "so the level must be notable or concern",
            )
            self.assertTrue(model.asked[1].endswith(
                "so the level must be notable or concern. Answer again with the JSON object only."))
            self.assertEqual(len(model.asked), 2)

    def test_twice_none_gives_no_verdict_with_the_reason(self):
        made, model = self.judge([stranger()], good("none", reason=BY_TIME), good("none", reason=BY_TIME))
        self.assertIsNone(made["level"])
        self.assertIsNone(made["reason"])
        self.assertIn("S1 is not recognised and has no sure link to a recognised person", made["error"])
        self.assertTrue(made["answered"])  # the model is there: no reason to stop a job

    def test_a_recognised_member_in_recently_cannot_lower_a_person(self):
        # Whatever the model makes of it, the answer does not pass.
        made, model = self.judge([stranger()], good("none", reason=BY_TIME), good("concern"),
                                 around=recently(before()))
        self.assertEqual(made["level"], "concern")
        self.assertNotIn("Alex", model.asked[0])
        self.assertEqual(made["facts"]["recent"], [])

    def test_the_household_notes_can_make_it_none_when_the_reason_says_so(self):
        made, model = self.judge([stranger()], good("none", reason=BY_NOTES), notes=HOME)
        self.assertEqual((made["level"], len(model.asked)), ("none", 1))
        self.assertNotIn("retried", made)
        # The notes are there, but the reason rests on something else.
        made, model = self.judge([stranger()], good("none", reason=BY_TIME), good("none", reason=BY_NOTES), notes=HOME)
        self.assertEqual(made["level"], "none")
        self.assertTrue(made["retried"].endswith(
            "unless the household notes say this is normal and the reason says that the household notes say so"))
        # Saying that the notes do not cover it is not saying that they say so.
        for said in ("An unknown person was in view with no cat, so the household notes do not apply.",
                     "An unknown person was in view and the household notes dont cover this.",
                     "An unknown person was in view and no household notes apply here."):
            made, model = self.judge([stranger()], good("none", reason=said), good("notable", reason=IN_VIEW), notes=HOME)
            self.assertEqual((made["level"], len(model.asked)), ("notable", 2), said)
        made, _ = self.judge([stranger()], good("none", reason="An unknown person with a cat, which the household "
                                                               "notes say is not unusual."), notes=HOME)
        self.assertEqual(made["level"], "none")
        # Words about notes that do not exist prove nothing.
        made, _ = self.judge([stranger()], good("none", reason=BY_NOTES), good("none", reason=BY_NOTES))
        self.assertIsNone(made["level"])
        self.assertNotIn("unless", made["error"])
        # Notes for another camera are not notes for this one.
        other = {**NOTES, "revision": 1, "cameras": {"backyard": "A person with a cat is me."}}
        made, _ = self.judge([stranger()], good("none", reason=BY_NOTES), good("notable"), notes=other)
        self.assertEqual(made["level"], "notable")

    def test_a_face_a_street_or_a_link_may_be_none(self):
        for subjects, around in (([known()], None), ([stranger(zones=STREET)], None),
                                 ([person()], linked()), ([car(zones=CROSSED)], recently(before()))):
            made, model = self.judge(subjects, good("none", reason="Nothing here stands out at 03:21."), around=around)
            self.assertEqual((made["level"], len(model.asked)), ("none", 1), subjects)

    def test_a_link_never_lowers_an_unknown_face_to_none(self):
        said = "An unknown person, probably Alex carried over from the event at 03:20, stood at the door."
        made, model = self.judge([stranger()], good("none", reason=said), good("notable", reason=said), around=linked())
        self.assertEqual(made["level"], "notable")
        self.assertIn("the face and the link disagree", model.asked[0])
        self.assertIn("has no sure link to a recognised person", made["retried"])
        # The same when the name was carried past somebody else's unknown face.
        made, _ = self.judge([person()], good("none", reason=said), good("none", reason=said),
                             around=linked(between=True))
        self.assertIsNone(made["level"])
        # The household notes still outweigh it.
        made, _ = self.judge([stranger()], good("none", reason=BY_NOTES), notes=HOME, around=linked())
        self.assertEqual(made["level"], "none")

    def test_an_unexplained_person_beside_others_still_holds(self):
        made, model = self.judge([known(), stranger(key="p2"), car(zones=CROSSED)],
                                 good("none", subject="", reason=BY_TIME), good("notable", subject="S2"),
                                 around=recently(before()))
        self.assertEqual((made["level"], made["facts"]["subject"]), ("notable", "sp2"))
        self.assertIn("S2 is not recognised", made["retried"])
        made, _ = self.judge([stranger(), stranger(key="p2")], good("none"), good("none"))
        self.assertIn("S1, S2 are not recognised and have no sure link to a recognised person", made["error"])

    def test_raising_and_keeping_are_never_refused(self):
        for level in ("notable", "concern"):
            for subjects, around in (([stranger()], None), ([known()], None), ([person()], linked()),
                                     ([car(zones=CROSSED)], recently(before()))):
                made, model = self.judge(subjects, good(level), around=around)
                self.assertEqual((made["level"], len(model.asked)), (level, 1))

    def test_the_check_itself(self):
        found = verdict.facts(event([stranger()]))
        labels = {"S1": "sp1"}
        none = {"level": "none", "reason": BY_NOTES}
        with self.assertRaises(verdict.BadAnswer):
            verdict.hold(none, found, "", labels)
        verdict.hold(none, found, "A person with a cat is me.", labels)
        verdict.hold({"level": "notable", "reason": BY_TIME}, found, "", labels)
        verdict.hold({"level": "none", "reason": BY_TIME}, verdict.facts(event([known()])), "", labels)
        for shows in verdict.SHOWS:
            said = {"level": "none", "reason": BY_TIME, "shows": shows}
            if shows in verdict.NOT_A_PERSON:
                verdict.hold(said, found, "", labels, "sp1")
            else:
                with self.assertRaises(verdict.BadAnswer):
                    verdict.hold(said, found, "", labels, "sp1")
            with self.assertRaises(verdict.BadAnswer):  # pictures of another subject clear nothing
                verdict.hold(said, found, "", labels, "sc1")
        self.assertEqual(verdict.NOT_A_PERSON, ("animal", "vehicle", "object"))


def seen(level="notable", subject="S1", saw="A person in a hooded jacket stands on the porch holding a parcel.",
         reason="An unknown person stood at the door at 03:21 in darkness holding a parcel.", shows=None):
    row = {"level": level, "subject": subject, "seen": saw, "reason": reason}
    if shows:
        row["shows"] = shows
    return json.dumps(row)


PICTURES = (["data:image/jpeg;base64,WIDE", "data:image/jpeg;base64,CROP"], {"t": 41000, "from": "clear"})


class SecondLook(unittest.TestCase):
    """Pictures for verdicts that matter: asked once more, both answers kept."""

    def judge(self, *answers, look=lambda subject: PICTURES, subjects=None, notes=NOTES, **more):
        model = Fake(*answers)
        made = verdict.judge(event(subjects or [stranger()]), notes, model, look=look, **more)
        return made, model

    def test_the_pictures_confirm_and_add_what_they_show(self):
        made, model = self.judge(good("concern"), seen("concern"))
        self.assertEqual((made["level"], made["stands"]), ("concern", "picture"))
        self.assertEqual(made["text"]["level"], "concern")
        self.assertEqual(made["text"]["reason"], "An unknown person stood at the door at 03:21 in darkness.")
        self.assertEqual(made["picture"]["seen"], "A person in a hooded jacket stands on the porch holding a parcel.")
        self.assertEqual(made["reason"], made["picture"]["reason"])
        self.assertEqual((made["picture"]["subject"], made["picture"]["t"], made["picture"]["from"]), ("sp1", 41000, "clear"))
        # Two pictures at most, the same facts and the first verdict.
        system, sent, name, _ = model.sent[1]
        self.assertEqual((sent, name), (tuple(PICTURES[0]), "second_look"))
        self.assertEqual(system, verdict.PICTURE_SYSTEM)
        self.assertEqual(model.sent[0][1], ())
        self.assertTrue(model.asked[1].startswith(model.asked[0]))
        self.assertIn("The verdict from these facts alone: concern. An unknown person stood at the door", model.asked[1])
        self.assertIn("The pictures show S1.", model.asked[1])
        self.assertEqual(verdict.brief(made)["pictures"], True)
        self.assertEqual(verdict.brief(made)["seen"], made["picture"]["seen"])

    def test_the_pictures_change_the_level(self):
        made, _ = self.judge(good("notable"), seen("none", saw="The red box holds a garden statue, not a person.",
                                                   reason="The subject at the door is a garden statue, not a person.",
                                                   shows="object"))
        self.assertEqual((made["level"], made["stands"], made["text"]["level"]), ("none", "picture", "notable"))
        self.assertEqual(made["reason"], "The subject at the door is a garden statue, not a person.")
        self.assertEqual(made["picture"]["shows"], "object")
        made, _ = self.judge(good("notable"), seen("concern"))
        self.assertEqual((made["level"], made["text"]["level"]), ("concern", "notable"))
        self.assertEqual(made["picture"]["shows"], "unclear")  # not said: nothing is taken from it

    def test_the_pictures_cannot_make_a_person_nothing_explains_none(self):
        # Not by who it might be, and not by somebody recognised in another event.
        again = "An unknown person stood at the door, and Alex was recognised shortly before."
        made, model = self.judge(good("notable"), seen("none", reason=again, shows="person"),
                                 seen("none", reason=again, shows="person"))
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))
        self.assertIn("S1 is not recognised and has no sure link to a recognised person", made["picture"]["error"])
        self.assertFalse(made["picture"]["retry"])
        self.assertIn('unless "shows" says that the red box holds no person', model.asked[2])
        self.assertNotIn("household notes", model.asked[2].split("rejected:")[1])  # there are none to cite
        # Asked again, it keeps the level: that answer stands.
        made, model = self.judge(good("concern"), seen("none", shows="person"), seen("notable", shows="person"))
        self.assertEqual((made["level"], made["stands"]), ("notable", "picture"))
        self.assertIn("has no sure link", made["picture"]["retried"])
        # A word that is not on the list is no proof that nobody is there.
        made, _ = self.judge(good("notable"), seen("none", shows="statue"), seen("none", shows=""))
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))

    def test_pictures_that_show_no_person_can(self):
        for shows in verdict.NOT_A_PERSON:
            made, model = self.judge(good("notable"), seen("none", shows=shows.upper() + " "))
            self.assertEqual((made["level"], made["stands"], len(model.asked)), ("none", "picture", 2), shows)
            self.assertEqual(made["picture"]["shows"], shows)
        # Only the subject in the red box is cleared. A second person nothing explains still holds.
        two = [stranger(), stranger(key="p2")]
        made, model = self.judge(good("notable"), seen("none", shows="object"), seen("none", shows="object"),
                                 subjects=two)
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))
        self.assertIn("S2 is not recognised", made["picture"]["error"])
        self.assertNotIn("red box", made["picture"]["error"])

    def test_the_household_notes_can_with_what_the_pictures_show(self):
        notes = {**NOTES, "revision": 1, "global": "A person with a cat in daylight is me."}
        said = "An unknown person walks a cat, which the household notes say is normal."
        made, model = self.judge(good("notable"), seen("none", reason=said, shows="person"), notes=notes)
        self.assertEqual((made["level"], made["stands"], len(model.asked)), ("none", "picture", 2))
        # The notes must be what the reason rests on.
        made, model = self.judge(good("notable"), seen("none", shows="person"), seen("none", shows="person"),
                                 notes=notes)
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))
        self.assertIn("the reason says that the household notes say so", model.asked[2])

    def test_a_verdict_of_none_gets_no_pictures(self):
        looked = []
        made, model = self.judge(good("none"), look=lambda subject: looked.append(subject) or PICTURES,
                                 subjects=[known()])
        self.assertEqual((made["level"], looked, len(model.asked)), ("none", [], 1))
        for key in ("text", "picture", "stands"):
            self.assertNotIn(key, made)
        self.assertNotIn("pictures", verdict.brief(made))

    def test_a_rule_gets_no_pictures(self):
        made, model = self.judge(subjects=[car()])
        self.assertEqual((made["by"], model.asked), ("rule:vehicles_outside", []))
        self.assertNotIn("picture", made)

    def test_pictures_turned_off(self):
        made, model = self.judge(good("concern"), look=None)
        self.assertEqual((made["level"], len(model.asked)), ("concern", 1))
        self.assertNotIn("picture", made)

    def test_no_picture_can_be_cut(self):
        def broken(subject):
            raise FileNotFoundError("play.mp4")

        made, model = self.judge(good("concern"), look=broken)
        self.assertEqual((made["level"], made["stands"], len(model.asked)), ("concern", "text", 1))
        self.assertEqual(made["picture"]["error"], "no picture could be cut (FileNotFoundError)")
        self.assertNotIn("retry", made["picture"])
        self.assertEqual(made["reason"], made["text"]["reason"])
        self.assertNotIn("pictures", verdict.brief(made))

    def test_the_model_times_out_on_the_pictures(self):
        made, model = self.judge(good("notable"), verdict.NoVerdict("the model did not answer within 45 s"), look_timeout=45)
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))
        self.assertEqual(made["picture"]["error"], "the model did not answer within 45 s")
        self.assertTrue(made["picture"]["retry"])
        self.assertEqual(model.sent[1][3], 45)
        self.assertNotIn("error", made)

    def test_a_bad_answer_is_asked_for_once_more_and_then_dropped(self):
        made, model = self.judge(good("notable"), "I see a person.", seen("notable"))
        self.assertEqual((made["stands"], len(model.asked)), ("picture", 3))
        self.assertIn("rejected", model.asked[2])
        self.assertIn("retried", made["picture"])
        made, _ = self.judge(good("notable"), seen(level="maybe"), seen(saw=""))
        self.assertEqual((made["level"], made["stands"]), ("notable", "text"))
        self.assertIn("did not say what the pictures show", made["picture"]["error"])
        self.assertFalse(made["picture"]["retry"])

    def test_the_sentences_are_made_plain_and_keep_to_the_rules(self):
        made, _ = self.judge(good("notable"), seen(saw='He carries a "parcel" — and a torch 🔦'))
        self.assertEqual(made["picture"]["seen"], "He carries a parcel and a torch.")
        # A camera without drawn areas still gets no position in the reason.
        model = Fake(good("notable", reason="A person with no usable face was in view at 03:21."),
                     seen(reason="A person stood on the property at 03:21."),
                     seen(reason="A person stood on the property at 03:21."))
        made = verdict.judge(event([person(zones=None)], zones=None), NOTES, model, look=lambda s: PICTURES)
        self.assertEqual(made["stands"], "text")
        self.assertIn("no drawn areas", made["picture"]["error"])

    def test_the_prompt_forbids_identifying_people(self):
        text = verdict.PICTURE_SYSTEM
        self.assertIn("Never identify a person from the pictures", text)
        self.assertIn("Who somebody is comes only from the facts", text)
        self.assertIn("red box", text)
        self.assertIn("- concern: the owner would want to know soon", text)
        self.assertTrue(text.isascii())
        self.assertEqual(verdict.PICTURE_SCHEMA["required"], ["level", "subject", "shows", "seen", "reason"])
        self.assertEqual(verdict.PICTURE_SCHEMA["properties"]["shows"]["enum"], list(verdict.SHOWS))
        # The pictures do not say who somebody is, so they lower no unidentified person by that.
        self.assertIn("only by showing that the subject is not a person at all", text)
        self.assertIn('"shows" is what the red box holds', text)
        self.assertIn("It never lowers the level for a person", text)  # the first verdict's guidance

    def test_a_missing_second_look_makes_a_stored_verdict_out_of_date(self):
        data = event([stranger()])
        data["verdict"], _ = self.judge(good("notable"), look=None)
        self.assertTrue(verdict.current(data, NOTES))
        self.assertFalse(verdict.current(data, NOTES, pictures=True))
        data["verdict"], _ = self.judge(good("notable"), seen("none", shows="object"))
        self.assertTrue(verdict.current(data, NOTES, pictures=True))  # lowered by the pictures
        data["verdict"], _ = self.judge(good("notable"), verdict.NoVerdict("the model could not be reached"))
        self.assertFalse(verdict.current(data, NOTES, pictures=True))  # worth another try
        data["verdict"], _ = self.judge(good("notable"), look=lambda s: (_ for _ in ()).throw(OSError()))
        self.assertTrue(verdict.current(data, NOTES, pictures=True))  # no video: asking again changes nothing
        data = event([known()])
        data["verdict"], _ = self.judge(good("none"), subjects=[known()])
        self.assertTrue(verdict.current(data, NOTES, pictures=True))


# A camera with a line of every kind. Front Porch is the door the doorway
# line lies in front of, Side Door another door further along the wall.
KINDS = {
    "revision": 4,
    "updated_at": "2026-12-26T10:00:00+00:00",
    "areas": [*ZONES["areas"], {"id": "sd", "name": "Side Door", "kind": "door"}],
    "lines": [
        *ZONES["lines"],
        {"id": "dw", "name": "Front Door", "inside": "left", "kind": "doorway"},
        {"id": "ps", "name": "Side Path", "inside": "right", "kind": "passage"},
    ],
}
PORCH = {"area": "dr", "name": "Front Porch", "kind": "door", "from": 30000, "to": 34000, "ms": 4000}
YARD = {"area": "yd", "name": "Front Yard", "kind": "property", "from": 30000, "to": 52000, "ms": 22000}
OUT = {"line": "dw", "name": "Front Door", "t": 33000, "direction": "off", "kind": "doorway", "began_inside": True}
IN = {"line": "dw", "name": "Front Door", "t": 48000, "direction": "onto", "kind": "doorway"}
ARRIVED = {"line": "ps", "name": "Side Path", "t": 31000, "direction": "onto", "kind": "passage"}
LEFT_VIEW = {"line": "ps", "name": "Side Path", "t": 50000, "direction": "off", "kind": "passage"}


def moved(*crossings, stays=(PORCH, YARD)):
    return {"stays": list(stays), "crossings": list(crossings), "tags": [], "summary": ""}


def at_side_door(seconds, since=40000):
    return {"area": "sd", "name": "Side Door", "kind": "door", "from": since, "to": since + seconds * 1000,
            "ms": seconds * 1000}


FROM_HOUSE = "A person with no usable face came out of the house through the front door at 03:21 in darkness."


class LineKinds(unittest.TestCase):
    def found(self, zones, dark=None, **more):
        return verdict.facts(event([person(zones=zones, **more)], zones=KINDS), dark)

    def text(self, zones, dark=None, **more):
        return verdict.describe(self.found(zones, dark, **more))[0]

    # ---- a camera whose lines are all boundaries is told what it always was ----
    def test_a_camera_with_boundaries_only_gets_the_same_message_prompt_and_fingerprint(self):
        """Written by the code before there were line kinds, for the same report."""
        crossed = {**OUTSIDE, "crossings": [AT_DOOR["crossings"][0]]}
        found = verdict.facts(event([stranger(), car("c1", zones=crossed)]), True)
        found["recent"] = [{"event": "e1", "camera": "front", "at": "03:10", "ago_s": 300, "people": [],
                            "vehicles": [{"type": "car", "crossed": ["off", "onto"], "lines": ["Driveway Entrance 1"]}]}]
        lesson = {"event": "e0", "should": "none", "level": "notable", "camera": "front",
                  "time": "2026-12-20T10:00:00+00:00", "dark": True,
                  "subject": {"kind": "vehicle", "crossed": ["onto"], "seconds": 12}}
        text, _ = verdict.describe(found, "Deliveries come before noon.", [lesson])
        self.assertEqual(text.split("\n")[3:9], [
            "Drawn areas on this camera: Front Yard (property), Front Porch (door). Lines onto the property: "
            "Driveway Entrance 1.",
            "Event length: 60 s",
            "Moving subjects: 2",
            "S1: person. Identity: unknown, a usable face matched nobody enrolled. No link to a recognised person. "
            "In view from 11:21:30 to 11:21:55 (25 s). Position: crossed onto the property over Driveway Entrance 1 "
            "at 11:21:30; in Front Yard (property) from 11:21:31 for 21 s; in Front Porch (door) from 11:21:36 for "
            "14 s; left the property over Driveway Entrance 1 at 11:21:53 (inferred, not seen).",
            "S2: vehicle (car). In view from 11:21:01 to 11:21:09 (8 s). Position: crossed onto the property over "
            "Driveway Entrance 1 at 11:21:30.",
            "Recently, by time only (other events that ended in the 10 minutes before this one):",
        ])
        self.assertIn("- 03:10 on front, ended 5 min before: a vehicle (car) left the property and came onto the "
                      "property over Driveway Entrance 1.", text)
        self.assertIn("dark: a vehicle, came onto the property, 12 s in view.", text)
        digest = lambda value: hashlib.sha256(value.encode()).hexdigest()  # noqa: E731
        self.assertEqual(digest(text), "61c6f19cd7c5ddcf84d4a77cf94e49f2a68a41db663c5d389c3b980a2e9b2efa")
        self.assertEqual(verdict.basis(found, "Deliveries come before noon."), "f23a3db76119f7ad")
        self.assertEqual(digest(verdict.SYSTEM), "7b2678ce9e103e507e320d77a1dc0d5b1d6aed841ba2177ba6af63865bca2e98")
        self.assertEqual(digest(verdict.PICTURE_SYSTEM),
                         "b50c68928cf327300449ca502e723d39015fd4b1b95974b495df5e38c53607ae")
        self.assertIs(verdict.system_for(found), verdict.SYSTEM)
        self.assertEqual(verdict.system_for(found, pictures=True), verdict.PICTURE_SYSTEM)
        self.assertNotIn("line_kinds", found)
        self.assertTrue(all("kind" not in c for s in found["subjects"] for c in s["crossings"]))
        self.assertEqual(verdict._kept(found)["subjects"][0]["crossings"],
                         ["onto Driveway Entrance 1 11:21:30", "off Driveway Entrance 1 11:21:53 inferred"])
        # A line stored with the kind "boundary" is the same thing.
        named = {**ZONES, "lines": [{**ZONES["lines"][0], "kind": "boundary"}]}
        again = verdict.facts(event([stranger(), car("c1", zones=crossed)], zones=named), True)
        again["recent"] = found["recent"]
        self.assertEqual(again, found)

    # ---- every sentence that mentions a crossing uses the words of its kind ----
    def test_the_position_is_worded_by_the_kind_of_each_line(self):
        text = self.text(moved(AT_DOOR["crossings"][0], ARRIVED, OUT, IN, LEFT_VIEW, stays=()))
        self.assertIn(
            "Position: crossed onto the property over Driveway Entrance 1 at 11:21:30; came into view from Side Path "
            "at 11:21:31; came out of the house through Front Door at 11:21:33; went into the house through Front "
            "Door at 11:21:48; went out of view towards Side Path at 11:21:50.", text)
        inferred = self.text(moved({**IN, "inferred": True}, stays=()))
        self.assertIn("went into the house through Front Door at 11:21:48 (inferred, not seen).", inferred)
        for wrong in ("crossed onto the property over Front Door", "left the property over Front Door",
                      "the property over Side Path"):
            self.assertNotIn(wrong, text)

    def test_the_lines_of_a_camera_are_listed_by_kind(self):
        text = self.text(moved(OUT))
        self.assertIn(
            "Drawn areas on this camera: Front Yard (property), Front Porch (door), Side Door (door). Lines onto the "
            "property: Driveway Entrance 1. Doorway lines in front of a door of the house: Front Door. Passage lines "
            "where a way from another part of the property reaches this view: Side Path.", text)
        only = {**KINDS, "lines": [KINDS["lines"][1]]}
        text = verdict.describe(verdict.facts(event([person(zones=moved(OUT))], zones=only)))[0]
        self.assertIn("Side Door (door). Doorway lines in front of a door of the house: Front Door.\n", text)
        self.assertNotIn("Lines onto the property", text)

    def test_recently_words_a_vehicle_by_the_kind_of_its_lines(self):
        found = self.found(moved(OUT))
        found["recent"] = [
            {"event": "e1", "camera": "front", "at": "03:10", "ago_s": 300, "people": [],
             "vehicles": [{"type": "car", "crossed": ["onto"], "lines": ["Driveway Entrance 1"],
                           "moved": [["went_out_of_view", "Side Path"]]}]},
            {"event": "e2", "camera": "front", "at": "03:05", "ago_s": 600, "people": [],
             "vehicles": [{"type": None, "crossed": [], "lines": [], "moved": [["came_into_view", "Side Path"]]}]},
        ]
        text = verdict.describe(found)[0]
        self.assertIn("a vehicle (car) came onto the property over Driveway Entrance 1 and went out of view towards "
                      "Side Path.", text)
        self.assertIn("ended 10 min before: a vehicle came into view from Side Path.", text)

    def test_a_lesson_words_its_crossings_by_kind(self):
        row = {"event": "e0", "should": "none", "level": "notable", "camera": "front", "dark": False,
               "time": "2026-12-20T10:00:00+00:00",
               "subject": {"kind": "person", "who": "no_usable_face", "seconds": 12, "crossed": ["onto"],
                           "moved": ["came_out", "went_in", "came_into_view", "went_out_of_view"]}}
        self.assertIn(
            "a person with no usable face, came onto the property and came out of the house and went into the house "
            "and came into view from elsewhere on the property and went out of view to elsewhere on the property, "
            "12 s in view.", verdict._lesson(row, "front"))

    def test_the_owners_answer_keeps_how_the_subject_moved(self):
        data = event([person(zones=moved(OUT, IN))], zones=KINDS)
        data["verdict"] = verdict.judge(data, NOTES, Fake(good("none", reason=FROM_HOUSE)), dark=True)
        kept = data["verdict"]["facts"]["subjects"][0]
        self.assertEqual(kept["crossings"], ["came_out Front Door 11:21:33", "went_in Front Door 11:21:48"])
        self.assertEqual(kept["came_out"], {"line": "Front Door"})
        about = verdict.feedback(data, False, "", "notable")["about"]["subject"]
        self.assertEqual(about["moved"], ["came_out", "went_in"])
        self.assertNotIn("crossed", about)

    def test_the_prompt_explains_the_kinds_only_where_there_are_some(self):
        found = self.found(moved(OUT))
        system = verdict.system_for(found)
        self.assertEqual(found["line_kinds"], ["boundary", "doorway", "passage"])
        self.assertEqual(system.replace(verdict.LINE_KINDS, ""), verdict.SYSTEM)
        self.assertTrue(system.isascii())
        for words in ("A boundary line is an edge of the property", "A doorway line lies in front of a door",
                      "A passage line is where a way from another part of the property",
                      "never that it came onto or left the property", "came from inside the house",
                      "normally none, in daylight and in darkness",
                      "then stayed at another door for more than a minute",
                      "judge that person as any other person", "Coming into view over a passage line explains nobody"):
            self.assertIn(words, system)
        # Every phrase the guidance quotes is one the message uses.
        for ways in verdict.shapes.CROSSED.values():
            for words in ways.values():
                self.assertIn(words["told"].rsplit(" ", 1)[0], system)
        # The notes still have the last word, and the second look has the same guidance.
        self.assertLess(system.index(verdict.LINE_KINDS), system.index("- Household notes are"))
        self.assertIn(verdict.LINE_KINDS, verdict.system_for(found, pictures=True))
        self.assertNotIn("doorway", verdict.SYSTEM)
        # The kinds are part of the fingerprint: drawing a doorway judges the camera's events again.
        plain = verdict.facts(event([person(zones=moved(OUT))], zones={**KINDS, "lines": ZONES["lines"]}))
        self.assertNotEqual(verdict.basis(found, ""), verdict.basis(plain, ""))

    def test_the_model_is_asked_with_the_prompt_for_its_camera(self):
        look = lambda subject: (["data:wide", "data:crop"], {})  # noqa: E731
        answer = json.dumps({"level": "notable", "subject": "S1", "shows": "person", "seen": "A person walks.",
                             "reason": "A person with no usable face went into the house in darkness."})
        model = Fake(good("notable", reason="A person with no usable face went into the house."), answer)
        verdict.judge(event([person(zones=moved(IN))], zones=KINDS), NOTES, model, look=look)
        self.assertEqual([sent[0] for sent in model.sent],
                         [verdict.system_for({"line_kinds": ["doorway"]}),
                          verdict.system_for({"line_kinds": ["doorway"]}, pictures=True)])
        model = Fake(good(), answer.replace("went into the house", "stood at the door"))
        verdict.judge(event([stranger()]), NOTES, model, look=look)
        self.assertEqual([sent[0] for sent in model.sent], [verdict.SYSTEM, verdict.PICTURE_SYSTEM])

    def test_the_examples_for_the_zones_page_are_the_sentences_of_the_message(self):
        words = verdict.wording()
        self.assertEqual(set(words["lines"]), set(verdict.shapes.LINE_KINDS))
        self.assertEqual(set(words["areas"]), set(verdict.shapes.KINDS))
        self.assertEqual(words["lines"], {
            "boundary": {"onto": "crossed onto the property over <name>", "off": "left the property over <name>"},
            "doorway": {"onto": "went into the house through <name>", "off": "came out of the house through <name>"},
            "passage": {"onto": "came into view from <name>", "off": "went out of view towards <name>"},
        })
        self.assertEqual(words["areas"]["driveway"], ["in <name> (driveway) from 14:03:07 for 38 s"])
        self.assertEqual(words["areas"]["ignore"], ["Inside ignore areas the whole time (not judged): 1"])
        ignored = verdict.describe(verdict.facts(event([person(), person("p2", ignored=True)])))[0]
        self.assertIn("\n" + words["areas"]["ignore"][0] + "\n", ignored)
        # The dashboard's tests show these very sentences in the Zones help (tests/wording.json).
        pinned = json.loads((Path(__file__).parent / "wording.json").read_text())
        self.assertEqual(pinned, json.loads(json.dumps(words)), "wording.json is out of step with verdict.wording()")
        text = self.text(moved(AT_DOOR["crossings"][0], AT_DOOR["crossings"][1], ARRIVED, OUT, IN, LEFT_VIEW))
        names = {"boundary": "Driveway Entrance 1", "doorway": "Front Door", "passage": "Side Path"}
        for kind, ways in words["lines"].items():
            for sentence in ways.values():
                self.assertIn(sentence.replace("<name>", names[kind]) + " at ", text)
        self.assertIn(words["areas"]["door"][0].replace("<name>", "Front Porch").split(" from ")[0] + " from ", text)
        self.assertEqual(words["tags"]["came_out"], "came out of the house")
        self.assertEqual(set(words["tags"]), set(verdict.shapes.MOVES))

    # ---- who came out of the house is explained ----
    def test_a_person_who_came_out_of_the_house_is_explained_by_day_and_by_night(self):
        for dark in (False, True, None):
            found = self.found(moved(OUT), dark)
            self.assertEqual(found["subjects"][0]["came_out"], {"line": "Front Door"})
            self.assertEqual(found["unexplained"], [], dark)
            self.assertIn("at 11:21:33. Came from inside the house: this person was first seen right behind Front "
                          "Door and came out through it.", verdict.describe(found)[0])
            # None is accepted as it is, with no household notes and no second question.
            model = Fake(good("none", reason=FROM_HOUSE))
            made = verdict.judge(event([person(zones=moved(OUT))], zones=KINDS), NOTES, model, dark=dark)
            self.assertEqual((made["level"], made.get("retried"), len(model.asked)), ("none", None, 1), dark)
        # An unknown face that came out is explained as well, and a model that raises it is not stopped.
        self.assertEqual(self.found(moved(OUT), True, faces=["p1"], face_result="unknown_person")["unexplained"], [])
        made = verdict.judge(event([person(zones=moved(OUT))], zones=KINDS), NOTES, Fake(good("notable")), dark=True)
        self.assertEqual(made["level"], "notable")

    def test_a_long_stay_at_another_door_afterwards_is_not_explained(self):
        for seconds, explained in ((45, True), (60, True), (61, False), (200, False)):
            stays = (PORCH, YARD, at_side_door(seconds))
            found = self.found(moved(OUT, stays=stays), True)
            self.assertEqual(found["unexplained"] == [], explained, seconds)
            self.assertEqual("other_door" in found["subjects"][0]["came_out"], not explained)
        found = self.found(moved(OUT, stays=(PORCH, YARD, at_side_door(200))), True)
        self.assertEqual(found["subjects"][0]["came_out"],
                         {"line": "Front Door", "other_door": {"name": "Side Door", "seconds": 200}})
        self.assertIn("After coming out, this person stayed 200 s at Side Door, another door, so coming out of the "
                      "house does not explain this person.", verdict.describe(found)[0])
        data = event([person(zones=moved(OUT, stays=(PORCH, YARD, at_side_door(200))))], zones=KINDS)
        model = Fake(good("none", reason=FROM_HOUSE), good("concern", reason=FROM_HOUSE))
        made = verdict.judge(data, NOTES, model, dark=True)
        self.assertEqual(made["level"], "concern")
        self.assertIn("so the level must be notable or concern", made["retried"])
        # However long at the door they came out of: locking it, waiting on the porch.
        waiting = {**PORCH, "to": 230000, "ms": 200000}
        self.assertEqual(self.found(moved(OUT, stays=(waiting, YARD)), True)["unexplained"], [])
        back = {**PORCH, "from": 100000, "to": 300000, "ms": 200000}
        self.assertEqual(self.found(moved(OUT, stays=(PORCH, back, YARD)), True)["unexplained"], [])

    def test_going_into_the_house_is_not_explained(self):
        for crossings in ((IN,), (IN, {**OUT, "t": 52000, "began_inside": False}),
                          (AT_DOOR["crossings"][0], IN)):
            crossings = [{k: v for k, v in c.items() if k != "began_inside"} for c in crossings]
            for dark in (False, True):
                found = self.found(moved(*crossings), dark)
                self.assertEqual(found["unexplained"], ["sp1"], crossings)
                self.assertNotIn("came_out", found["subjects"][0])
                self.assertNotIn("Came from inside the house", verdict.describe(found)[0])
        self.assertIn("went into the house through Front Door at 11:21:48", self.text(moved(IN)))
        data = event([person(zones=moved(IN))], zones=KINDS)
        made = verdict.judge(data, NOTES, Fake(good("none", reason=FROM_HOUSE), good("notable", reason=FROM_HOUSE)))
        self.assertEqual(made["level"], "notable")
        self.assertIn("is not recognised and has no sure link to a recognised person", made["retried"])

    def test_coming_out_is_only_believed_from_behind_the_line_and_when_seen(self):
        cases = {
            "walked round the end of the line": [{k: v for k, v in OUT.items() if k != "began_inside"}],
            "in a gap between two pieces": [{**OUT, "inferred": True, "unseen": [32000, 34000]}],
            "came from elsewhere first": [ARRIVED, {**OUT, "t": 40000}],
            "came onto the property first": [AT_DOOR["crossings"][0], {**OUT, "t": 40000}],
            "a boundary marked by mistake": [{**OUT, "kind": "boundary"}],
            "a passage marked by mistake": [{**OUT, "kind": "passage"}],
        }
        for why, crossings in cases.items():
            self.assertEqual(self.found(moved(*crossings), True)["unexplained"], ["sp1"], why)
        # Only a person: a vehicle or an animal has no household to belong to.
        dog = {**person(zones=moved(OUT)), "label": "animal", "type": "dog"}
        self.assertNotIn("came_out", verdict.facts(event([dog], zones=KINDS))["subjects"][0])

    def test_a_passage_explains_nobody_and_is_never_the_property_line(self):
        for crossings in ((ARRIVED,), (LEFT_VIEW,), (ARRIVED, LEFT_VIEW)):
            for dark in (False, True):
                found = self.found(moved(*crossings, stays=(YARD,)), dark)
                self.assertEqual(found["unexplained"], ["sp1"])
                text = verdict.describe(found)[0]
                self.assertNotIn("onto the property over Side Path", text)
                self.assertNotIn("left the property over Side Path", text)
        self.assertIn("came into view from Side Path at 11:21:31", self.text(moved(ARRIVED)))
        self.assertIn("went out of view towards Side Path at 11:21:50", self.text(moved(LEFT_VIEW)))
        data = event([person(zones=moved(ARRIVED))], zones=KINDS)
        made = verdict.judge(data, NOTES, Fake(good("none", reason=FROM_HOUSE), good("notable", reason=FROM_HOUSE)))
        self.assertEqual((made["level"], "retried" in made), ("notable", True))

    def test_a_vehicle_over_any_line_is_not_plain_traffic(self):
        for crossing in (ARRIVED, LEFT_VIEW, OUT, IN):
            found = verdict.facts(event([car(zones={**OUTSIDE, "crossings": [crossing]})], zones=KINDS))
            self.assertIsNone(verdict.rule(found))

    def test_a_reason_may_not_claim_the_house_where_nothing_is_drawn(self):
        labels = {"S1": "sp1"}
        for reason in ("A person came out of the house at 14:00.", "A person went into the house at 14:00.",
                       "A person is going into the house."):
            with self.assertRaises(verdict.BadAnswer):
                verdict.parse(good("notable", reason=reason), labels, False)
            self.assertEqual(verdict.parse(good("notable", reason=reason), labels, True)["level"], "notable")
        # Every subject is said to be in view, with or without shapes.
        for reason in ("A person with no usable face came into view for 20 s.", "A person went out of view at 14:00."):
            self.assertEqual(verdict.parse(good("notable", reason=reason), labels, False)["level"], "notable")


class Light(unittest.TestCase):
    def test_tracks_say_whether_the_picture_was_infrared(self):
        tracks = [{"look": {"grey": True}}, {"look": None}, {}]
        self.assertTrue(verdict.darkness({"tracks": tracks}))
        self.assertFalse(verdict.darkness({"tracks": [{"look": {"grey": False}}]}))
        self.assertIsNone(verdict.darkness({"tracks": [{}]}))
        self.assertIsNone(verdict.darkness({}))

    def test_the_thumbnail_is_the_fallback(self):
        from PIL import Image

        def jpeg(colour):
            out = io.BytesIO()
            Image.new("RGB", (64, 36), colour).save(out, "JPEG")
            return out.getvalue()

        self.assertTrue(verdict.darkness({}, jpeg((90, 90, 90))))
        self.assertFalse(verdict.darkness({}, jpeg((40, 120, 60))))
        self.assertIsNone(verdict.darkness({}, b"not a picture"))


class Notes(unittest.TestCase):
    def test_notes_start_empty_and_count_saves(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp)
            self.assertEqual(verdict.load_notes(media), verdict.empty_notes())
            first = verdict.save_notes(media, {"global": "  Deliveries by day\r\n\r\nare normal. ",
                                               "cameras": {"front": "The post comes at ten.", "back": " "}})
            self.assertEqual(first["revision"], 1)
            self.assertEqual(first["global"], "Deliveries by day\nare normal.")
            self.assertEqual(first["cameras"], {"front": "The post comes at ten."})
            self.assertEqual(verdict.load_notes(media)["cameras"], first["cameras"])
            with self.assertRaises(LookupError):
                verdict.save_notes(media, {"global": "x"}, expected=0)
            self.assertEqual(verdict.save_notes(media, {"global": ""}, expected=1)["revision"], 2)
            self.assertEqual(verdict.load_notes(media)["global"], "")
            for bad in ([], {"global": 5}, {"global": "x" * (verdict.MAX_NOTES + 1)},
                        {"cameras": []}, {"cameras": {"../x": "y"}}, {"cameras": {"front": 1}}):
                with self.assertRaises(ValueError, msg=bad):
                    verdict.save_notes(media, bad)
            self.assertEqual(verdict.load_notes(media)["revision"], 2)
            self.assertEqual(sorted(p.name for p in media.iterdir()), ["notes.json"])


class Worker(unittest.IsolatedAsyncioTestCase):
    async def test_judging_rewrites_only_event_json(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live, "MEDIA", Path(tmp)), \
                mock.patch.object(live, "VERDICT_PAUSE_S", 0):
            name = "20261224-032130-front"
            folder = Path(tmp) / "events" / name
            folder.mkdir(parents=True)
            (folder / "play.mp4").write_bytes(b"video")
            (folder / "event.json").write_text(json.dumps(event([stranger()])))
            state = live.State()
            state.model = Fake(good(), verdict.NoVerdict("the model could not be reached"), good("notable"))
            self.assertEqual(await live.judge_event(state, name), "judged")
            stored = json.loads((folder / "event.json").read_text())
            self.assertEqual(stored["verdict"]["level"], "concern")
            self.assertEqual(stored["analysis"], event([stranger()])["analysis"])
            # The same facts and notes: the model is not asked again.
            self.assertEqual(await live.judge_event(state, name), "unchanged")
            self.assertEqual(len(state.model.asked), 1)
            # Asked again while the model is away: the good verdict stays.
            self.assertEqual(await live.judge_event(state, name, force=True), "no_verdict")
            self.assertEqual(json.loads((folder / "event.json").read_text())["verdict"], stored["verdict"])
            self.assertEqual(state.unanswered, 1)
            # New notes are new grounds.
            verdict.save_notes(Path(tmp), {"global": "The neighbour waters the plants."})
            self.assertEqual(await live.judge_event(state, name), "judged")
            again = json.loads((folder / "event.json").read_text())["verdict"]
            self.assertEqual((again["level"], again["notes_revision"]), ("notable", 1))
            self.assertIn("The neighbour waters the plants.", state.model.asked[-1])
            self.assertEqual(state.unanswered, 0)
            self.assertEqual((folder / "play.mp4").read_bytes(), b"video")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["event.json", "play.mp4"])
            self.assertIsNone(state.tagging)

    async def test_a_verdict_that_matters_gets_its_pictures_from_the_stored_video(self):
        cut = []

        def pair(directory, data, subject):
            cut.append((directory.name, subject))
            return PICTURES

        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live, "MEDIA", Path(tmp)), \
                mock.patch.object(live, "VERDICT_PAUSE_S", 0), \
                mock.patch.object(live.pictures, "pair", pair):
            name = "20261224-032130-front"
            folder = Path(tmp) / "events" / name
            folder.mkdir(parents=True)
            (folder / "play.mp4").write_bytes(b"video")
            (folder / "event.json").write_text(json.dumps(event([stranger()])))
            state = live.State()
            state.model = Fake(good("concern"), seen("notable"), good("concern"),
                               verdict.NoVerdict("the model did not answer within 45 s"), good("concern"))
            self.assertEqual(await live.judge_event(state, name), "judged")
            stored = json.loads((folder / "event.json").read_text())["verdict"]
            self.assertEqual((stored["level"], stored["stands"], stored["text"]["level"]), ("notable", "picture", "concern"))
            self.assertEqual(cut, [(name, "sp1")])
            self.assertEqual(state.model.sent[1][1], tuple(PICTURES[0]))
            self.assertEqual(archive.summary(json.loads((folder / "event.json").read_text()), True)["verdict"]["pictures"], True)
            self.assertEqual(await live.judge_event(state, name), "unchanged")
            # The model answers the facts but not the pictures: the text verdict stands
            # and the event is worth another look later.
            self.assertEqual(await live.judge_event(state, name, force=True), "judged")
            stored = json.loads((folder / "event.json").read_text())["verdict"]
            self.assertEqual((stored["level"], stored["stands"]), ("concern", "text"))
            self.assertEqual(stored["picture"]["error"], "the model did not answer within 45 s")
            self.assertEqual(state.unanswered, 0)
            # Turned off: text only, as before.
            with mock.patch.object(live, "VERDICT_PICTURES", False):
                self.assertEqual(await live.judge_event(state, name), "unchanged")
                self.assertEqual(await live.judge_event(state, name, force=True), "judged")
            stored = json.loads((folder / "event.json").read_text())["verdict"]
            self.assertEqual(stored["level"], "concern")
            self.assertNotIn("picture", stored)
            self.assertEqual((folder / "play.mp4").read_bytes(), b"video")
            self.assertEqual(sorted(p.name for p in folder.iterdir()), ["event.json", "play.mp4"])

    async def test_no_verdict_is_stored_with_its_reason(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live, "MEDIA", Path(tmp)), \
                mock.patch.object(live, "VERDICT_PAUSE_S", 0):
            name = "20261224-032130-front"
            folder = Path(tmp) / "events" / name
            folder.mkdir(parents=True)
            data = event([stranger()])
            (folder / "event.json").write_text(json.dumps(data))
            state = live.State()
            state.model = Fake(verdict.NoVerdict("the model did not answer within 30 s"))
            self.assertEqual(await live.judge_event(state, name), "no_verdict")
            stored = json.loads((folder / "event.json").read_text())
            self.assertIsNone(stored["verdict"]["level"])
            self.assertEqual(stored["verdict"]["error"], "the model did not answer within 30 s")
            self.assertEqual({k: v for k, v in stored.items() if k != "verdict"}, data)

    async def test_judging_copes_with_an_absent_share_and_busy_events(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live, "MEDIA", Path(tmp)):
            state = live.State()
            state.model = Fake()
            state.share = Archive(Path(tmp) / "share", Path(tmp) / "index", 1e12)
            state.share.sizes["20261224-000000-front"] = 1
            self.assertEqual(await live.judge_event(state, "20261224-000000-front"), "unavailable")
            self.assertEqual(await live.judge_event(state, "20261224-000001-front"), "missing")
            state.job = "20261224-000000-front"  # under analysis
            self.assertEqual(await live.judge_event(state, "20261224-000000-front"), "busy")
            self.assertEqual(state.model.asked, [])

    async def test_a_job_stops_when_the_model_stays_away(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live, "MEDIA", Path(tmp)), \
                mock.patch.object(live, "VERDICT_PAUSE_S", 0):
            names = [f"20261224-0000{n:02d}-front" for n in range(6)]
            for name in names:
                folder = Path(tmp) / "events" / name
                folder.mkdir(parents=True)
                (folder / "event.json").write_text(json.dumps(event([stranger()])))
            state = live.State()
            away = verdict.NoVerdict("the model could not be reached")
            state.model = Fake(*[away] * 6)
            state.judging = {"running": True, "total": 6, "done": 0}
            await live.judge_many(state, names, True)
            self.assertEqual(state.judging["no_verdict"], live.VERDICT_GIVE_UP)
            self.assertEqual(state.judging["done"], live.VERDICT_GIVE_UP)
            self.assertIn("not answering", state.judging["stopped"])
            self.assertFalse(state.judging["running"])
            untouched = json.loads((Path(tmp) / "events" / names[-1] / "event.json").read_text())
            self.assertNotIn("verdict", untouched)


if __name__ == "__main__":
    unittest.main()
