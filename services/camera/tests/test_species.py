"""One species per animal subject. Hand-written tracks, no video, no model."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

from haven_camera import live, species, verdict


def track(name, kind, count, score=0.8, **more):
    points = [{"t": i * 200, "box": [0.4, 0.5, 0.45, 0.56], "score": score} for i in range(count)]
    return {"id": name, "label": "animal", "type": kind, "points": points, "static": False, **more}


def subject(*ids, **more):
    return {"id": "s" + ids[0], "label": "animal", "tracks": list(ids), "static": False, **more}


class Votes(unittest.TestCase):
    def test_a_cat_in_five_pieces_is_one_cat(self):
        # 20261224-154018-backyard_left_cam: 120 detections, all cat.
        found = species.decide([track(str(i), "cat", n) for i, n in enumerate((15, 6, 34, 59, 6))])
        self.assertEqual((found["name"], found["sure"], found["source"], found["ask"]), ("cat", "high", "detector", False))
        self.assertEqual((found["samples"], found["share"]), (120, 1.0))

    def test_the_whole_subject_outvotes_one_piece(self):
        # The same cat once as cat and once, for a shorter piece, as bear.
        found = species.decide([track("a", "cat", 40), track("b", "bear", 10)])
        self.assertEqual((found["name"], found["ask"]), ("cat", False))
        self.assertEqual(found["votes"], {"cat": 32.0, "bear": 8.0})
        # An unlikely species counts half: 32 against 4.
        self.assertEqual(found["share"], 0.89)
        self.assertEqual(found["sure"], "medium")

    def test_votes_are_weighted_by_confidence(self):
        found = species.decide([track("a", "dog", 10, score=0.45), track("b", "cat", 8, score=0.9)])
        self.assertEqual(found["detector"], "cat")
        self.assertTrue(found["ask"])  # 7.2 against 4.5 is no clear majority

    def test_votes_kept_per_frame_are_used(self):
        mixed = track("a", "cat", 20, types={"cat": [14, 11.2], "dog": [6, 3.0]})
        found = species.decide([mixed])
        self.assertEqual(found["votes"], {"cat": 11.2, "dog": 3.0})
        self.assertEqual((found["name"], found["share"], found["samples"]), ("cat", 0.79, 20))

    def test_a_bear_is_never_settled_by_the_detector_alone(self):
        # 20261224-155759-backyard_left_cam: 52 detections, all bear.
        found = species.decide([track("a", "bear", 52, score=0.85)])
        self.assertEqual((found["name"], found["sure"], found["detector"], found["ask"]), (None, "low", "bear", True))

    def test_a_few_detections_are_a_guess(self):
        found = species.decide([track("a", "dog", 3)])
        self.assertEqual((found["name"], found["sure"], found["ask"]), ("dog", "low", True))

    def test_no_type_at_all(self):
        found = species.decide([track("a", None, 9)])
        self.assertEqual((found["name"], found["ask"]), (None, True))


class Model(unittest.TestCase):
    def bear(self):
        return species.decide([track("a", "bear", 52)])

    def test_the_model_corrects_a_bear_to_a_cat(self):
        found = species.settle(self.bear(), "cat")
        self.assertEqual((found["name"], found["sure"], found["source"]), ("cat", "medium", "model"))
        self.assertEqual(found["detector"], "bear")
        self.assertNotIn("ask", found)

    def test_a_bear_needs_the_detector_and_the_model(self):
        found = species.settle(self.bear(), "bear")
        self.assertEqual((found["name"], found["sure"], found["source"]), ("bear", "medium", "detector+model"))
        # The model alone says bear of something the detector called a dog.
        found = species.settle(species.decide([track("a", "dog", 4)]), "bear")
        self.assertEqual((found["name"], found["sure"]), (None, "low"))
        # A bear in a minority of the detector's votes is not enough either.
        split = species.decide([track("a", "dog", 20), track("b", "bear", 30)])
        self.assertTrue(split["ask"])
        self.assertIsNone(species.settle(split, "bear")["name"])

    def test_the_model_agrees_with_the_detector(self):
        found = species.settle(species.decide([track("a", "dog", 3)]), "dog")
        self.assertEqual((found["name"], found["sure"], found["source"]), ("dog", "high", "detector+model"))

    def test_a_yard_animal_only_the_model_can_name(self):
        found = species.settle(self.bear(), "raccoon")
        self.assertEqual((found["name"], found["sure"], found["source"]), ("raccoon", "medium", "model"))

    def test_the_model_against_a_leaning_detector_is_a_low_answer(self):
        # 20261224-220314-front, infrared: the detector leaned to cat (0.55
        # of its votes) and the model called the animal a squirrel.
        leaning = species.decide([track("a", "cat", 6, score=0.78), track("b", "bird", 5, score=0.66), track("c", "dog", 1, score=0.57)])
        self.assertEqual((leaning["name"], leaning["share"], leaning["ask"]), ("cat", 0.55, True))
        found = species.settle(leaning, "squirrel")
        self.assertEqual((found["name"], found["sure"], found["source"]), ("squirrel", "low", "model"))
        self.assertEqual(species.words(found), "squirrel, low confidence")

    def test_unclear_and_other_leave_the_detector_guess(self):
        guess = species.decide([track("a", "dog", 3)])
        for answer in ("unclear", "other", "a horse, probably"):
            found = species.settle(guess, answer)
            self.assertEqual((found["name"], found["sure"], found["source"]), ("dog", "low", "detector"))
        self.assertIsNone(species.settle(self.bear(), "unclear")["name"])

    def test_no_animal_in_the_picture_names_nothing(self):
        found = species.settle(species.decide([track("a", "dog", 3)]), "none")
        self.assertEqual((found["name"], found["source"]), (None, "model"))

    def test_the_answer_is_checked_against_the_list(self):
        self.assertEqual(species.parse('{"animal": "cat"}'), "cat")
        self.assertEqual(species.parse('Sure: {"animal": "Raccoon"} '), "raccoon")
        self.assertEqual(species.parse("dog."), "dog")
        for bad in ('{"animal": "tiger"}', '{"animal": "a cat or a dog"}', '{"pet": "cat"}', "{", "", None, "It is a cat"):
            with self.assertRaises(ValueError, msg=bad):
                species.parse(bad)

    def test_the_question_lists_every_answer_and_forbids_guessing(self):
        for word in species.ANSWERS:
            self.assertIn(word, species.SYSTEM)
        self.assertIn("Do not guess", species.SYSTEM)
        self.assertTrue(species.SYSTEM.isascii())
        self.assertEqual(species.SCHEMA["properties"]["animal"]["enum"], list(species.ANSWERS))


class Tracking(unittest.TestCase):
    def test_a_track_keeps_every_type_the_detector_gave_it(self):
        from haven_camera import live_post

        tracks = live_post.Tracks()
        for index, kind in enumerate(["cat"] * 6 + ["bear"] * 2 + ["cat"] * 4):
            box = (0.30 + index * 0.01, 0.5, 0.36 + index * 0.01, 0.6)
            tracks.update(index * 200, [{"label": "animal", "type": kind, "score": 0.8, "box": box}])
        (row,) = tracks.finish()
        self.assertEqual(row["type"], "cat")
        self.assertEqual(row["types"], {"cat": [10, 8.0], "bear": [2, 1.6]})
        found = species.decide([row])
        self.assertEqual((found["name"], found["samples"], found["votes"]), ("cat", 12, {"cat": 8.0, "bear": 1.6}))
        # A person has no types to keep.
        people = live_post.Tracks()
        for index in range(4):
            people.update(index * 200, [{"label": "person", "type": None, "score": 0.9, "box": (0.1, 0.2, 0.2, 0.6)}])
        self.assertNotIn("types", people.finish()[0])


class Report(unittest.TestCase):
    def analysis(self):
        tracks = [
            track("a", "cat", 40), track("b", "bear", 10), track("c", "bear", 52),
            track("d", "bear", 30, static=True),
            {"id": "p", "label": "person", "type": None, "points": [], "static": False},
        ]
        subjects = [
            subject("a", "b"), subject("c"), subject("d", static=True),
            {"id": "sp", "label": "person", "tracks": ["p"], "static": False},
        ]
        return {"tracks": tracks, "subjects": subjects}

    def test_every_animal_subject_gets_a_species_and_tracks_keep_their_label(self):
        analysis = self.analysis()
        before = json.dumps(analysis["tracks"])
        pending = species.apply(analysis)
        one, two, still, person = analysis["subjects"]
        self.assertEqual((one["species"]["name"], one["species"]["source"]), ("cat", "detector"))
        self.assertEqual((two["species"]["name"], two["species"]["detector"]), (None, "bear"))
        self.assertNotIn("species", person)
        self.assertNotIn("ask", two["species"])
        # Only a moving subject is worth a question. Scenery is not.
        self.assertEqual(pending, ["sc"])
        self.assertIsNone(still["species"]["name"])
        self.assertEqual(json.dumps(analysis["tracks"]), before)

    def test_a_stored_answer_for_the_same_votes_is_kept(self):
        analysis = self.analysis()
        species.apply(analysis)
        two = analysis["subjects"][1]
        asked = {"answer": "cat", "by": "test-model", "at": "2026-12-25T10:00:00+00:00", "ms": 900}
        two["species"] = {**species.settle(two["species"], "cat"), "model": asked}
        self.assertEqual(species.apply(analysis), [])
        self.assertEqual((two["species"]["name"], two["species"]["source"], two["species"]["model"]), ("cat", "model", asked))
        # New votes are new grounds: the model is asked again.
        analysis["tracks"][2]["points"].pop()
        self.assertEqual(species.apply(analysis), ["sc"])
        self.assertNotIn("model", two["species"])

    def test_a_failed_question_is_asked_again(self):
        analysis = self.analysis()
        species.apply(analysis)
        analysis["subjects"][1]["species"]["model"] = {"error": "the model could not be reached"}
        self.assertEqual(species.apply(analysis), ["sc"])

    def test_words(self):
        self.assertEqual(species.words({"name": "cat", "sure": "high"}), "cat, high confidence")
        self.assertEqual(
            species.words({"name": None, "detector": "bear"}), "species not settled, the detector said bear"
        )
        self.assertEqual(
            species.words({"name": None, "detector": "dog", "model": {"answer": "none"}}),
            "species not settled, the picture may show no animal",
        )
        self.assertEqual(species.words(None), "")


class Fake:
    """A model that gives the prepared answers in turn and keeps what it was sent."""

    name = "test-model"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked = []

    def ask(self, system, user, pictures=(), schema=None, name="verdict", timeout=None):
        self.asked.append((system, user, tuple(pictures), name))
        answer = self.answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer


class Worker(unittest.IsolatedAsyncioTestCase):
    """The worker asks once per unsettled moving animal and stores the answer."""

    NAME = "20261224-155759-backyard_left_cam"

    def event(self):
        analysis = {
            "tracks": [track("a", "cat", 40), track("c", "bear", 52), track("d", "bear", 30, static=True)],
            "subjects": [subject("a"), subject("c"), subject("d", static=True)],
        }
        return {"id": self.NAME, "camera": "backyard_left_cam", "state": "analysed",
                "started_at": "2026-12-24T23:57:59+00:00", "pre_roll_ms": 9000, "duration_ms": 50000,
                "analysis": analysis}

    def patched(self, tmp, frame):
        return (
            mock.patch.object(live, "EVENTS", Path(tmp) / "events"),
            mock.patch.object(live, "MEDIA", Path(tmp)),
            mock.patch.object(live, "VERDICT_PAUSE_S", 0),
            mock.patch.object(live.pictures, "frame", frame),
        )

    async def run_step(self, model, frame=None, stored=None):
        frame = frame or (lambda directory, data, t: (Image.new("RGB", (640, 240), "#335533"), "clear"))
        with tempfile.TemporaryDirectory() as tmp:
            one, two, three, four = self.patched(tmp, frame)
            with one, two, three, four:
                folder = Path(tmp) / "events" / self.NAME
                folder.mkdir(parents=True)
                (folder / "play.mp4").write_bytes(b"video")
                (folder / "event.json").write_text(json.dumps(stored or self.event()))
                state = live.State()
                state.model = model
                asked = await live.name_animals(state, self.NAME)
                again = await live.name_animals(state, self.NAME)
                data = json.loads((folder / "event.json").read_text())
                self.assertEqual((folder / "play.mp4").read_bytes(), b"video")
                self.assertEqual(sorted(p.name for p in folder.iterdir()), ["event.json", "play.mp4"])
                self.assertIsNone(state.tagging)
                return asked, again, data, state

    async def test_the_bear_is_shown_to_the_model_once_and_becomes_a_cat(self):
        model = Fake('{"animal": "cat"}')
        asked, again, data, _ = await self.run_step(model)
        self.assertEqual((asked, again), (1, 0))
        cat, bear, still = data["analysis"]["subjects"]
        self.assertEqual((cat["species"]["name"], cat["species"]["source"]), ("cat", "detector"))
        found = bear["species"]
        self.assertEqual((found["name"], found["sure"], found["source"], found["detector"]), ("cat", "medium", "model", "bear"))
        self.assertEqual((found["model"]["answer"], found["model"]["by"], found["model"]["from"]), ("cat", "test-model", "clear"))
        self.assertIsNone(still["species"]["name"])
        self.assertNotIn("model", still["species"])
        # One question, with one picture, and the tracks keep their labels.
        self.assertEqual(len(model.asked), 1)
        system, user, sent, name = model.asked[0]
        self.assertEqual((system, user, name), (species.SYSTEM, species.QUESTION, "animal"))
        self.assertEqual(len(sent), 1)
        self.assertTrue(sent[0].startswith("data:image/jpeg;base64,"))
        self.assertEqual([t["type"] for t in data["analysis"]["tracks"]], ["cat", "bear", "bear"])

    async def test_a_model_that_is_away_leaves_the_guess_and_is_asked_again(self):
        model = Fake(verdict.NoVerdict("the model could not be reached"), '{"animal": "cat"}')
        asked, again, data, _ = await self.run_step(model)
        self.assertEqual((asked, again), (1, 1))
        self.assertEqual(data["analysis"]["subjects"][1]["species"]["name"], "cat")
        only = Fake(verdict.NoVerdict("the model could not be reached"), verdict.NoVerdict("the model could not be reached"))
        _, _, data, _ = await self.run_step(only)
        found = data["analysis"]["subjects"][1]["species"]
        self.assertEqual((found["name"], found["source"], found["model"]["error"]), (None, "detector", "the model could not be reached"))

    async def test_an_answer_outside_the_list_is_refused(self):
        _, _, data, _ = await self.run_step(Fake('{"animal": "panther"}', '{"animal": "unclear"}'))
        found = data["analysis"]["subjects"][1]["species"]
        self.assertEqual((found["name"], found["model"]["answer"]), (None, "unclear"))

    async def test_no_picture_no_question(self):
        def broken(directory, data, t):
            raise OSError("no video")

        model = Fake()
        asked, _, data, _ = await self.run_step(model, frame=broken)
        self.assertEqual((asked, model.asked), (0, []))
        found = data["analysis"]["subjects"][1]["species"]
        self.assertEqual((found["name"], found["model"]["error"]), (None, "no picture could be cut (OSError)"))

    async def test_verdicts_turned_off_ask_nothing(self):
        asked, _, data, _ = await self.run_step(None)
        self.assertEqual(asked, 0)
        self.assertEqual(data["analysis"]["subjects"][1]["species"]["detector"], "bear")

    async def test_the_verdict_reads_the_settled_species(self):
        model = Fake('{"animal": "cat"}')
        _, _, data, _ = await self.run_step(model)
        text, _ = verdict.describe(verdict.facts(data))
        self.assertIn("animal (cat, high confidence)", text)
        self.assertIn("animal (cat, medium confidence)", text)
        self.assertNotIn("bear", text)
        unsettled = self.event()
        species.apply(unsettled["analysis"])
        text, _ = verdict.describe(verdict.facts(unsettled))
        self.assertIn("animal (species not settled, the detector said bear)", text)


if __name__ == "__main__":
    unittest.main()
