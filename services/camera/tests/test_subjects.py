"""Joining the tracks of one event into subjects. Hand-written tracks, no video."""

import unittest

import numpy as np

from haven_camera import subjects
from haven_camera.archive import summary

SIZE = (4608, 1728)
RED = [1.0] + [0.0] * 13 + [1.0] + [0.0] * 13
BLUE = [0.0] * 5 + [1.0] + [0.0] * 8 + [0.0] * 5 + [1.0] + [0.0] * 8
DARK = [0.0] * 8 + [1.0] + [0.0] * 5 + [0.0] * 8 + [1.0] + [0.0] * 5
PALE = [0.0] * 13 + [1.0] + [0.0] * 13 + [1.0]


def box(x, y=0.5, w=0.05, h=0.3):
    return [x, y, x + w, y + h]


def track(name, start, end, first, last=None, label="person", look=None, grey=False, static=False):
    """A track seen every 200 ms, moving in a line from one box to another."""
    last = last or first
    steps = max(2, (end - start) // 200)
    points = [
        {"t": start + (end - start) * i // steps, "box": [a + (b - a) * i / steps for a, b in zip(first, last)]}
        for i in range(steps + 1)
    ]
    row = {"id": name, "label": label, "points": points, "static": static}
    if look:
        row["look"] = {"start": look, "end": look, "all": look, "grey": grey, "samples": 9}
    return row


def members(found):
    return [s["tracks"] for s in found]


class Join(unittest.TestCase):
    def test_stream_holes_make_one_person_of_three_parts(self):
        parts = [(0, 31000), (32850, 44580), (46840, 108000)]
        tracks = [
            track("a", 28000, 30960, box(0.02), box(0.10), look=RED),
            track("b", 32850, 44530, box(0.14), box(0.33), look=RED),
            track("c", 47430, 108000, box(0.35), box(0.30), look=RED),
        ]
        found, apart = subjects.group(tracks, SIZE, parts)
        self.assertEqual(members(found), [["a", "b", "c"]])
        self.assertEqual([j["kind"] for j in found[0]["joins"]], ["hole", "hole"])
        self.assertEqual(found[0]["joins"][0]["hole_ms"], 1850)
        self.assertEqual([(j["from"], j["to"]) for j in found[0]["joins"]], [("a", "b"), ("b", "c")])
        self.assertIn("camera sent nothing for 1.9 s", found[0]["joins"][0]["why"])
        self.assertFalse(found[0]["static"])
        self.assertEqual((found[0]["start"], found[0]["end"]), (28000, 108000))
        self.assertEqual(apart, [])

    def test_tracks_in_view_together_never_join(self):
        tracks = [
            track("a", 0, 5000, box(0.2), look=RED),
            track("b", 4000, 9000, box(0.2), look=RED),
        ]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a"], ["b"]])
        join, reason = subjects.consider(tracks[0], tracks[1], SIZE, [], {})
        self.assertIsNone(join)
        self.assertEqual(reason, subjects.IMPOSSIBLE + "in view at the same moment")

    def test_a_join_may_not_bring_overlapping_pieces_together(self):
        # b and c are two people in view together. Each could follow a.
        tracks = [
            track("a", 0, 5000, box(0.2), look=RED),
            track("b", 6000, 9000, box(0.21), look=RED),
            track("c", 6400, 9000, box(0.19), look=RED),
        ]
        found, apart = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a"], ["b"], ["c"]])
        self.assertTrue(all(r["reason"] == "two tracks that cannot be the same fit equally well" for r in apart))

    def test_the_clearly_better_of_two_rivals_joins(self):
        tracks = [
            track("a", 0, 5000, box(0.2), look=RED),
            track("b", 5400, 9000, box(0.2), look=RED),
            track("c", 7900, 9000, box(0.45), look=RED),
        ]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "b"], ["c"]])

    def test_different_recognised_faces_never_join(self):
        tracks = [track("a", 0, 5000, box(0.2), look=RED), track("b", 5400, 9000, box(0.2), look=RED)]
        found, apart = subjects.group(tracks, SIZE, people={"a": "p1", "b": "p2"})
        self.assertEqual(members(found), [["a"], ["b"]])
        self.assertEqual(apart[0]["reason"], "faces recognised as different people")

    def test_different_faces_stay_apart_through_a_piece_between(self):
        tracks = [
            track("a", 0, 5000, box(0.2), look=RED),
            track("m", 5400, 6000, box(0.2), look=RED),
            track("b", 6400, 9000, box(0.2), look=RED),
        ]
        found, _ = subjects.group(tracks, SIZE, people={"a": "p1", "b": "p2"})
        self.assertEqual(len(found), 2)
        self.assertFalse(any({"a", "b"} <= set(s["tracks"]) for s in found))

    def test_same_recognised_face_is_strong_evidence(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 5400, 9000, box(0.2))]
        found, _ = subjects.group(tracks, SIZE, people={"a": "p1", "b": "p1"})
        self.assertEqual(members(found), [["a", "b"]])
        self.assertEqual(found[0]["joins"][0]["evidence"]["face"], "same")
        self.assertGreaterEqual(found[0]["joins"][0]["strength"], subjects.FACE_STRENGTH)

    def test_too_far_to_walk(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 5400, 9000, box(0.6))]
        found, apart = subjects.group(tracks, SIZE)
        self.assertEqual(len(found), 2)
        self.assertIn("too far to walk", apart[0]["reason"])

    def test_further_is_allowed_after_a_longer_wait(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 7000, 15000, box(0.7), look=RED)]
        self.assertEqual(len(subjects.group(tracks, SIZE)[0]), 2)  # 4.4 body lengths in 2 s
        tracks = [track("a", 0, 5000, box(0.2), look=RED), track("b", 9000, 15000, box(0.7), look=RED)]
        self.assertEqual(members(subjects.group(tracks, SIZE)[0]), [["a", "b"]])

    def test_too_long_hidden(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 13500, 15000, box(0.2))]
        found, apart = subjects.group(tracks, SIZE)
        self.assertEqual(len(found), 2)
        self.assertIn("over the 8 s limit", apart[0]["reason"])

    def test_different_clothes_veto(self):
        tracks = [track("a", 0, 5000, box(0.2), look=RED), track("b", 5400, 9000, box(0.2), look=BLUE)]
        found, apart = subjects.group(tracks, SIZE)
        self.assertEqual(len(found), 2)
        self.assertIn("clothing colours differ", apart[0]["reason"])

    def test_infrared_brightness_only_vetoes_when_very_different(self):
        half = [(a + b) / 2 for a, b in zip(DARK, PALE)]
        tracks = [
            track("a", 0, 5000, box(0.2), look=DARK, grey=True),
            track("b", 5400, 9000, box(0.2), look=half, grey=True),
        ]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "b"]])  # 0.5 alike: a colour veto, not a grey one
        self.assertTrue(found[0]["joins"][0]["evidence"]["grey"])
        self.assertIn("infrared", found[0]["joins"][0]["why"])
        tracks[1] = track("b", 5400, 9000, box(0.2), look=PALE, grey=True)
        self.assertEqual(len(subjects.group(tracks, SIZE)[0]), 2)

    def test_leave_and_return_needs_matching_colours(self):
        def pair(look_a, look_b, grey=False, x=0.95):
            return [
                track("a", 0, 5000, box(0.6), box(0.95), look=look_a, grey=grey),
                track("b", 17000, 20000, box(x), box(0.6), look=look_b, grey=grey),
            ]

        found, _ = subjects.group(pair(RED, RED), SIZE)
        self.assertEqual(members(found), [["a", "b"]])
        self.assertEqual(found[0]["joins"][0]["kind"], "returned")
        for tracks, words in (
            (pair(None, None), "no colour to compare"),
            (pair(DARK, DARK, grey=True), "no colour to compare"),
            (pair(RED, [(a + b) / 2 for a, b in zip(RED, BLUE)]), "not alike enough"),
            (pair(RED, RED, x=0.0), "over the 8 s limit"),
        ):
            found, apart = subjects.group(tracks, SIZE)
            self.assertEqual(len(found), 2, words)
            self.assertIn(words, apart[0]["reason"])
        # Away from the edge 12 s is simply too long.
        tracks = [track("a", 0, 5000, box(0.5), look=RED), track("b", 17000, 20000, box(0.5), look=RED)]
        self.assertEqual(len(subjects.group(tracks, SIZE)[0]), 2)

    def test_same_face_allows_a_return_in_infrared(self):
        tracks = [
            track("a", 0, 5000, box(0.6), box(0.95), look=DARK, grey=True),
            track("b", 17000, 20000, box(0.95), box(0.6), look=DARK, grey=True),
        ]
        found, _ = subjects.group(tracks, SIZE, people={"a": "p1", "b": "p1"})
        self.assertEqual(members(found), [["a", "b"]])

    def test_a_short_break_at_the_edge_is_not_a_return(self):
        low = [0.3, 0.7, 0.4, 1.0]
        tracks = [track("a", 0, 5000, low), track("b", 5700, 9000, low)]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(found[0]["joins"][0]["kind"], "hidden")

    def test_a_still_track_joins_only_in_the_same_spot(self):
        stood = track("b", 6000, 20000, box(0.4), static=True)
        found, _ = subjects.group([track("a", 0, 5000, box(0.2), box(0.4)), stood], SIZE)
        self.assertEqual(members(found), [["a", "b"]])
        self.assertEqual(found[0]["joins"][0]["kind"], "still")
        self.assertFalse(found[0]["static"])
        found, apart = subjects.group([track("a", 0, 5000, box(0.2), box(0.44)), stood], SIZE)
        self.assertEqual(len(found), 2)
        self.assertTrue(found[1]["static"])
        self.assertIn("never moved", apart[0]["reason"])

    def test_vehicles_are_never_joined(self):
        tracks = [
            track("a", 0, 5000, box(0.2), label="vehicle"),
            track("b", 5400, 9000, box(0.2), label="vehicle"),
        ]
        found, apart = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a"], ["b"]])
        self.assertEqual(apart, [])

    def test_a_person_is_not_joined_to_an_animal(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 5400, 9000, box(0.2), label="animal")]
        self.assertEqual(len(subjects.group(tracks, SIZE)[0]), 2)

    def test_animals_join_like_people(self):
        tracks = [
            track("a", 0, 5000, box(0.2, w=0.04, h=0.05), label="animal", look=RED),
            track("b", 5400, 9000, box(0.2, w=0.04, h=0.05), label="animal", look=RED),
        ]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "b"]])
        self.assertNotIn("clothing", found[0]["joins"][0]["why"])

    def test_two_tracks_too_far_apart_do_not_meet_through_a_third(self):
        # y begins too far from where x ended 0.2 s before. Both could precede w.
        tracks = [
            track("x", 0, 5000, box(0.2), look=RED),
            track("y", 5200, 5600, box(0.44), look=RED),
            track("w", 6600, 9000, box(0.32), look=RED),
        ]
        found, apart = subjects.group(tracks, SIZE)
        self.assertFalse(any({"x", "y"} <= set(s["tracks"]) for s in found))
        reasons = [r["reason"] for r in apart]
        self.assertTrue(any("too far to walk" in r for r in reasons))
        self.assertTrue(any("cannot be the same" in r for r in reasons))

    def test_a_weak_pair_may_meet_through_a_third(self):
        # A return that the colours do not confirm is only a soft refusal.
        half = [(a + b) / 2 for a, b in zip(RED, BLUE)]
        low = [0.3, 0.7, 0.4, 1.0]
        tracks = [
            track("a", 0, 5000, low, look=RED),
            track("m", 5400, 5800, low, look=RED),
            track("b", 9000, 12000, low, look=half),
        ]
        tracks[1]["look"]["end"] = tracks[1]["look"]["all"] = half
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "m", "b"]])
        self.assertEqual([(j["from"], j["to"]) for j in found[0]["joins"]], [("a", "m"), ("m", "b")])
        self.assertIsNone(subjects.consider(tracks[0], tracks[2], SIZE, [], {})[0])

    def test_a_join_across_a_piece_is_listed_when_the_neighbours_did_not_pass(self):
        low = [0.3, 0.7, 0.4, 1.0]
        tracks = [
            track("a", 0, 5000, low, look=RED),
            track("m", 5400, 5800, low, look=RED),
            track("b", 9000, 12000, low, look=RED),
        ]
        tracks[1]["look"]["end"] = tracks[1]["look"]["all"] = [(a + b) / 2 for a, b in zip(RED, BLUE)]
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "m", "b"]])
        self.assertEqual([(j["from"], j["to"]) for j in found[0]["joins"]], [("a", "m"), ("a", "b")])

    def test_forbidden_pairs_stay_apart(self):
        tracks = [track("a", 0, 5000, box(0.2)), track("b", 5400, 9000, box(0.2))]
        found, apart = subjects.group(tracks, SIZE, forbid={frozenset(("a", "b"))})
        self.assertEqual(len(found), 2)
        self.assertEqual(apart[0]["reason"], "their pooled faces matched different people")

    def test_raw_tracks_are_left_unchanged(self):
        tracks = [track("a", 0, 5000, box(0.2), look=RED), track("b", 5400, 9000, box(0.2), look=RED)]
        before = repr(tracks)
        subjects.group(tracks, SIZE)
        self.assertEqual(repr(tracks), before)


class StandingStill(unittest.TestCase):
    """A still person track counts as a person only on real face evidence."""

    def still(self, **faces):
        return {**track("a", 0, 15000, box(0.95), static=True), **faces}

    def test_one_stray_face_proves_nothing(self):
        # 20261224-191621-front: one weak detection in 226 frames.
        row = self.still(face_frames=226, face_detected=1, face_sure=0, face_span_ms=0)
        self.assertFalse(subjects.face_proof(row))
        subjects.keep_standing([row])
        self.assertTrue(row["static"])
        self.assertNotIn("standing", row)
        found, _ = subjects.group([row], SIZE)
        self.assertTrue(found[0]["static"])
        self.assertEqual(subjects.counts({"tracks": [row], "subjects": found}), {})

    def test_one_sure_face_or_a_burst_proves_nothing(self):
        self.assertFalse(subjects.face_proof(self.still(face_sure=1, face_span_ms=0)))
        self.assertFalse(subjects.face_proof(self.still(face_sure=4, face_span_ms=400)))
        self.assertFalse(subjects.face_proof(self.still(face_sure=2, face_span_ms=9000)))
        # Reports written before the faces were counted this way.
        self.assertFalse(subjects.face_proof(self.still(face_detected=1)))

    def test_faces_spread_in_time_show_a_person_standing_still(self):
        # A person at a door for a minute, looking round now and then.
        row = self.still(face_frames=290, face_detected=20, face_sure=20, face_span_ms=52000)
        subjects.keep_standing([row])
        self.assertFalse(row["static"])
        self.assertTrue(row["standing"])
        found, _ = subjects.group([row], SIZE)
        self.assertFalse(found[0]["static"])
        self.assertEqual(subjects.counts({"tracks": [row], "subjects": found}), {"person": 1})

    def test_the_least_evidence_that_counts(self):
        self.assertTrue(subjects.face_proof(self.still(face_sure=3, face_span_ms=1000)))

    def test_only_still_person_tracks_are_touched(self):
        moving = {**track("m", 0, 9000, box(0.1), box(0.6)), "face_sure": 0}
        cat = {**track("c", 0, 9000, box(0.3), label="animal", static=True), "face_sure": 9, "face_span_ms": 5000}
        subjects.keep_standing([moving, cat])
        self.assertFalse(moving["static"])
        self.assertTrue(cat["static"])
        self.assertNotIn("standing", moving)

    def test_a_person_standing_still_without_a_face_still_joins_the_walk_in(self):
        # Standing with the back to the camera after walking in: the join
        # keeps the person, with no face at all.
        tracks = [
            track("a", 0, 5000, box(0.1), box(0.4), look=RED),
            track("b", 5600, 60000, box(0.4), look=RED, static=True),
        ]
        subjects.keep_standing(tracks)
        found, _ = subjects.group(tracks, SIZE)
        self.assertEqual(members(found), [["a", "b"]])
        self.assertFalse(found[0]["static"])


class Appearance(unittest.TestCase):
    @staticmethod
    def crop(top, bottom):
        rgb = np.zeros((120, 40, 3), np.uint8)
        rgb[:54], rgb[54:] = top, bottom
        return rgb

    def test_colours(self):
        red_blue = subjects.describe(self.crop((200, 20, 20), (20, 20, 200)))
        again = subjects.describe(self.crop((190, 30, 25), (30, 25, 190)))
        green = subjects.describe(self.crop((20, 200, 20), (20, 200, 20)))
        self.assertAlmostEqual(subjects.alike(red_blue, again), 1.0, places=2)
        self.assertLess(subjects.alike(red_blue, green), 0.05)
        # The same colours worn the other way round are different clothes.
        self.assertLess(subjects.alike(red_blue, subjects.describe(self.crop((20, 20, 200), (200, 20, 20)))), 0.05)

    def test_grey_is_told_by_brightness(self):
        dark = subjects.describe(self.crop((30, 30, 30), (30, 30, 30)))
        pale = subjects.describe(self.crop((220, 220, 220), (220, 220, 220)))
        self.assertLess(subjects.alike(dark, pale), 0.05)
        self.assertAlmostEqual(float(dark[: subjects.HUES].sum()), 0.0)

    def test_tiny_crops_have_no_look(self):
        self.assertIsNone(subjects.describe(np.zeros((10, 4, 3), np.uint8)))
        self.assertIsNone(subjects.body_region([0.5, 0.5, 0.501, 0.505], *SIZE))

    def test_looks_keep_start_end_and_all(self):
        looks = subjects.Looks()
        for colour in [(200, 20, 20)] * 6 + [(20, 20, 200)] * 6:
            looks.add("a", self.crop(colour, colour), False)
        row = {"id": "a"}
        looks.finish([row, {"id": "none"}])
        self.assertEqual(row["look"]["samples"], 12)
        self.assertFalse(row["look"]["grey"])
        self.assertLess(subjects.alike(row["look"]["start"], row["look"]["end"]), 0.05)
        self.assertAlmostEqual(subjects.alike(row["look"]["start"], row["look"]["all"]), 0.5, places=2)


class Summary(unittest.TestCase):
    def analysis(self):
        tracks = [
            {"id": "a", "label": "person", "static": False, "name": "Ann", "faces": [{"file": "a"}]},
            {"id": "b", "label": "person", "static": False, "faces": [{"file": "b"}]},
            {"id": "c", "label": "person", "static": True},
            {"id": "d", "label": "vehicle", "static": False},
        ]
        grouped = [
            {"id": "sa", "label": "person", "static": False, "tracks": ["a", "b", "c"], "name": "Ann"},
            {"id": "sd", "label": "vehicle", "static": False, "tracks": ["d"]},
        ]
        return tracks, grouped

    def test_rows_count_subjects(self):
        tracks, grouped = self.analysis()
        analysis = {"tracks": tracks, "subjects": grouped}
        self.assertEqual(subjects.counts(analysis), {"person": 1, "vehicle": 1})
        row = summary({"id": "e", "analysis": analysis}, True)
        self.assertEqual((row["tracks"], row["names"], row["faces"]), (2, ["Ann"], 2))

    def test_older_events_count_tracks(self):
        tracks, _ = self.analysis()
        self.assertEqual(subjects.counts({"tracks": tracks}), {"person": 2, "vehicle": 1})
        row = summary({"id": "e", "analysis": {"tracks": tracks}}, True)
        self.assertEqual((row["tracks"], row["names"]), (3, ["Ann"]))
        self.assertEqual(summary({"id": "e"}, False)["tracks"], 0)

    def test_a_name_the_pooled_vote_dropped_is_not_listed(self):
        tracks, grouped = self.analysis()
        del grouped[0]["name"]
        self.assertEqual(subjects.names({"tracks": tracks, "subjects": grouped}), [])


if __name__ == "__main__":
    unittest.main()
