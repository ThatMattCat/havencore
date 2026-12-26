"""Zones: geometry, validation and tagging of hand-written paths. No video."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asgi import call
from haven_camera import live, subjects, verdict, zones
from haven_camera.archive import Archive

STREET = {"id": "st", "name": "Street", "kind": "street", "points": [[0, 0.8], [1, 0.8], [1, 1], [0, 1]]}
YARD = {"id": "yd", "name": "Yard", "kind": "property", "points": [[0, 0], [1, 0], [1, 0.7], [0, 0.7]]}
DOOR = {"id": "dr", "name": "Front door", "kind": "door", "points": [[0.4, 0.1], [0.6, 0.1], [0.6, 0.3], [0.4, 0.3]]}
TREE = {"id": "tr", "name": "Tree", "kind": "ignore", "points": [[0.8, 0.0], [1, 0.0], [1, 0.4], [0.8, 0.4]]}
# Drawn left to right across the picture. Above it (the yard) is on the left.
LINE = {"id": "ln", "name": "Property line", "inside": "left", "points": [[0, 0.75], [1, 0.75]]}


def shapes(areas=(), lines=(), revision=3):
    return {"camera": "front", "revision": revision, "updated_at": "2026-12-25T10:00:00+00:00",
            "areas": list(areas), "lines": list(lines)}


def path(*feet, step=200, start=0):
    """Points whose foot (bottom centre of the box) is at each given place."""
    return [
        {"t": start + i * step, "box": [x - 0.02, y - 0.1, x + 0.02, y]}
        for i, (x, y) in enumerate(feet)
    ]


def walk(a, b, n):
    return [(a[0] + (b[0] - a[0]) * i / (n - 1), a[1] + (b[1] - a[1]) * i / (n - 1)) for i in range(n)]


class Geometry(unittest.TestCase):
    def test_point_in_polygon(self):
        square = [[0.2, 0.2], [0.6, 0.2], [0.6, 0.6], [0.2, 0.6]]
        self.assertTrue(zones.within((0.4, 0.4), square))
        self.assertFalse(zones.within((0.7, 0.4), square))
        self.assertFalse(zones.within((0.4, 0.1), square))
        # An L shape: the notch is outside.
        ell = [[0, 0], [0.6, 0], [0.6, 0.3], [0.3, 0.3], [0.3, 0.6], [0, 0.6]]
        self.assertTrue(zones.within((0.1, 0.5), ell))
        self.assertTrue(zones.within((0.5, 0.1), ell))
        self.assertFalse(zones.within((0.5, 0.5), ell))
        self.assertAlmostEqual(zones.size(square), 0.16)

    def test_foot_is_bottom_centre(self):
        self.assertEqual(zones.foot({"box": [0.2, 0.1, 0.4, 0.9]}), (0.30000000000000004, 0.9))

    def test_crossing_and_direction(self):
        up = zones.crossings((0.5, 0.9), (0.5, 0.6), LINE)
        self.assertEqual(len(up), 1)
        self.assertAlmostEqual(up[0][0], 0.5)
        self.assertTrue(up[0][1])  # ends above the line, its left: onto
        down = zones.crossings((0.5, 0.6), (0.5, 0.9), LINE)
        self.assertFalse(down[0][1])
        flipped = {**LINE, "inside": "right"}
        self.assertFalse(zones.crossings((0.5, 0.9), (0.5, 0.6), flipped)[0][1])
        # The same line drawn right to left has its sides swapped.
        back = {**LINE, "points": [[1, 0.75], [0, 0.75]]}
        self.assertFalse(zones.crossings((0.5, 0.9), (0.5, 0.6), back)[0][1])

    def test_no_crossing_beside_or_along(self):
        short = {**LINE, "points": [[0.4, 0.75], [0.6, 0.75]]}
        self.assertEqual(zones.crossings((0.2, 0.9), (0.2, 0.6), short), [])
        self.assertEqual(zones.crossings((0.1, 0.9), (0.9, 0.9), LINE), [])
        self.assertEqual(zones.crossings((0.5, 0.9), (0.5, 0.8), LINE), [])

    def test_corner_is_one_crossing(self):
        bent = {**LINE, "points": [[0, 0.75], [0.5, 0.75], [1, 0.75]]}
        self.assertEqual(len(zones.crossings((0.5, 0.9), (0.5, 0.6), bent)), 1)
        # Cutting a real corner goes in and out again.
        corner = {"id": "c", "name": "c", "inside": "left", "points": [[0.5, 1], [0.5, 0.5], [1, 0.5]]}
        found = zones.crossings((0.45, 0.7), (0.7, 0.45), corner)
        self.assertEqual([onto for _, onto in found], [False, True])


class Validation(unittest.TestCase):
    def test_accepts_and_rounds(self):
        areas, lines = zones.validate({
            "areas": [{"name": "  Front   yard ", "kind": "property", "points": [[0, 0], [1, 0], [0.123456, 1]]}],
            "lines": [{"name": "Line", "points": [[0, 0.5], [1, 0.5]]}],
        })
        self.assertEqual(areas[0]["name"], "Front yard")
        self.assertEqual(areas[0]["points"][2], [0.1235, 1.0])
        self.assertEqual(lines[0]["inside"], "left")
        self.assertRegex(areas[0]["id"], r"^[a-z0-9]{8}$")
        self.assertNotEqual(areas[0]["id"], lines[0]["id"])

    def test_keeps_ids_and_replaces_duplicates(self):
        areas, _ = zones.validate({"areas": [{**STREET, "id": "same"}, {**YARD, "id": "same"}]})
        self.assertEqual(areas[0]["id"], "same")
        self.assertNotEqual(areas[1]["id"], "same")

    def test_refuses(self):
        good = {"name": "A", "kind": "street", "points": [[0, 0], [1, 0], [1, 1]]}
        bad = [
            [],
            {"areas": "x"},
            {"areas": [5]},
            {"areas": [{**good, "name": ""}]},
            {"areas": [{**good, "name": "x" * 41}]},
            {"areas": [{**good, "name": 5}]},
            {"areas": [{**good, "kind": "garden"}]},
            {"areas": [{**good, "points": [[0, 0], [1, 1]]}]},
            {"areas": [{**good, "points": [[0, 0]] * 41}]},
            {"areas": [{**good, "points": [[0, 0], [1, 0], [1, 1.2]]}]},
            {"areas": [{**good, "points": [[0, 0], [1, 0], [1, "1"]]}]},
            {"areas": [{**good, "points": [[0, 0], [1, 0], [1, float("nan")]]}]},
            {"areas": [{**good, "points": [[0, 0], [1, 0], [True, 1]]}]},
            {"areas": [{**good, "points": [[0, 0], [0.5, 0.5], [1, 1]]}]},  # no inside
            {"areas": [good] * 25},
            {"lines": [{"name": "L", "points": [[0, 0]]}]},
            {"lines": [{"name": "L", "points": [[0, 0], [0, 0]]}]},
            {"lines": [{"name": "L", "points": [[0, 0], [1, 1]], "inside": "up"}]},
            {"lines": [{"name": "L", "points": [[0, 0], [1, 1]]}] * 13},
        ]
        for body in bad:
            with self.assertRaises(ValueError, msg=json.dumps(body)[:80]):
                zones.validate(body)

    def test_store_counts_revisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp)
            self.assertEqual(zones.load(media, "front")["revision"], 0)
            first = zones.save(media, "front", {"areas": [STREET]})
            self.assertEqual((first["revision"], len(first["areas"]), first["lines"]), (1, 1, []))
            zones.save(media, "back", {"lines": [LINE]})
            second = zones.save(media, "front", {"areas": []}, expected=1)
            self.assertEqual((second["revision"], second["areas"]), (2, []))
            self.assertEqual(zones.load(media, "back")["revision"], 1)
            with self.assertRaises(LookupError):
                zones.save(media, "front", {"areas": []}, expected=1)
            with self.assertRaises(ValueError):
                zones.save(media, "front", {"areas": [{"name": "x"}]})
            self.assertEqual(zones.load(media, "front")["revision"], 2)


class Tagging(unittest.TestCase):
    def test_street_the_whole_time(self):
        found = zones.tag([path(*walk((0.1, 0.9), (0.9, 0.9), 20))], shapes([STREET, YARD], [LINE]))
        self.assertEqual(found["summary"], "on the street the whole time")
        self.assertEqual(found["tags"], ["on_street"])
        self.assertEqual(found["crossings"], [])
        self.assertEqual([(s["area"], s["from"], s["to"], s["ms"]) for s in found["stays"]], [("st", 0, 3800, 3800)])

    def test_through_several_areas_with_line(self):
        # Street, over the line into the yard, to the door, back out.
        feet = (
            walk((0.5, 0.95), (0.5, 0.85), 10)      # 0.0 s  street
            + walk((0.5, 0.68), (0.5, 0.35), 20)    # 2.0 s  yard
            + walk((0.5, 0.28), (0.5, 0.2), 30)     # 6.0 s  door
            + walk((0.5, 0.35), (0.5, 0.68), 20)    # 12.0 s yard
            + walk((0.5, 0.85), (0.5, 0.95), 10)    # 16.0 s street
        )
        found = zones.tag([path(*feet)], shapes([STREET, YARD, DOOR], [LINE]), offset=0)
        self.assertEqual(
            [(s["area"], s["from"], s["to"]) for s in found["stays"]],
            [("st", 0, 1800), ("yd", 2000, 15800), ("dr", 6000, 11800), ("st", 16000, 17800)],
        )
        self.assertEqual(
            [(c["direction"], c["t"] // 100) for c in found["crossings"]], [("onto", 19), ("off", 158)]
        )
        self.assertNotIn("inferred", found["crossings"][0])
        self.assertEqual(
            found["summary"],
            "on the street until 0:02, crossed onto the property at 0:02, at the door 0:06 to 0:12, "
            "left the property at 0:16, on the street from 0:16",
        )
        self.assertEqual(
            found["tags"], ["at_door", "on_property", "on_street", "crossed_onto", "crossed_off"]
        )

    def test_without_a_line_the_property_is_named(self):
        feet = walk((0.5, 0.95), (0.5, 0.85), 10) + walk((0.5, 0.65), (0.5, 0.35), 20)
        found = zones.tag([path(*feet)], shapes([STREET, YARD]), offset=1000)
        self.assertEqual(found["summary"], "on the street until 0:01, on the property from 0:01")

    def test_summary_times_follow_the_player(self):
        feet = walk((0.5, 0.95), (0.5, 0.85), 10) + walk((0.5, 0.65), (0.5, 0.35), 20)
        found = zones.tag([path(*feet, start=30000)], shapes([STREET, YARD]), offset=20000)
        self.assertEqual(found["summary"], "on the street until 0:12, on the property from 0:12")
        self.assertEqual(found["stays"][1]["from"], 32000)

    def test_standing_still_gets_its_area(self):
        found = zones.tag([path(*[(0.5, 0.2)] * 30)], shapes([STREET, YARD, DOOR]))
        self.assertEqual(found["summary"], "at the door the whole time")
        self.assertEqual({s["area"] for s in found["stays"]}, {"dr", "yd"})

    def test_outside_everything(self):
        found = zones.tag([path(*[(0.5, 0.75)] * 5)], shapes([STREET, DOOR]))
        self.assertEqual((found["summary"], found["tags"], found["stays"]), ("outside every drawn area", ["outside"], []))

    def test_jitter_at_an_edge_is_one_stay(self):
        feet = [(0.5, 0.9)] * 10 + [(0.5, 0.79)] + [(0.5, 0.9)] * 10
        found = zones.tag([path(*feet)], shapes([STREET]))
        self.assertEqual(len(found["stays"]), 1)
        self.assertEqual(found["summary"], "on the street the whole time")

    def test_standing_on_a_line_does_not_cross(self):
        feet = [(0.5, 0.76), (0.5, 0.74), (0.5, 0.76), (0.5, 0.74), (0.5, 0.76)] * 3
        found = zones.tag([path(*feet)], shapes([], [LINE]))
        self.assertLessEqual(len(found["crossings"]), 1)
        back = zones.tag([path(*(feet + [(0.5, 0.76)]))], shapes([], [LINE]))
        self.assertEqual(back["crossings"], [])

    def test_gap_inside_one_area_is_one_stay(self):
        one = path(*walk((0.1, 0.9), (0.3, 0.9), 10))
        two = path(*walk((0.5, 0.9), (0.9, 0.9), 10), start=5000)
        found = zones.tag([one, two], shapes([STREET], [LINE]))
        self.assertEqual(len(found["stays"]), 1)
        self.assertEqual(found["stays"][0]["unseen_ms"], 3200)
        self.assertEqual(found["summary"], "on the street the whole time")

    def test_crossing_in_a_gap_is_inferred(self):
        one = path(*walk((0.5, 0.95), (0.5, 0.85), 10))
        two = path(*walk((0.5, 0.6), (0.5, 0.4), 10), start=4800)
        found = zones.tag([one, two], shapes([STREET, YARD], [LINE]))
        (crossing,) = found["crossings"]
        self.assertEqual((crossing["direction"], crossing["inferred"], crossing["unseen"]), ("onto", True, [1800, 4800]))
        self.assertTrue(1800 < crossing["t"] < 4800)
        self.assertEqual(
            found["summary"],
            "on the street until 0:02, crossed onto the property at 0:03 (inferred, not seen then)",
        )
        # The same pieces as two separate tracks cross nothing.
        self.assertEqual(zones.tag([one], shapes([STREET, YARD], [LINE]))["crossings"], [])

    def test_ignore_needs_the_whole_path(self):
        inside = zones.tag([path(*[(0.9, 0.2)] * 10)], shapes([YARD, TREE]))
        self.assertTrue(inside["ignored"])
        self.assertEqual(inside["tags"][0], "ignored")
        self.assertEqual(inside["summary"], "inside the ignore area “Tree” the whole time (ignored)")
        passing = zones.tag([path(*walk((0.5, 0.2), (0.95, 0.2), 20))], shapes([YARD, TREE]))
        self.assertFalse(passing["ignored"])
        self.assertEqual(passing["summary"], "on the property the whole time")
        self.assertIn("tr", {s["area"] for s in passing["stays"]})

    def test_summary_joins_a_short_absence_and_names_lines(self):
        feet = [(0.5, 0.9)] * 10 + [(0.5, 0.75)] * 6 + [(0.5, 0.9)] * 10
        other = {**LINE, "id": "l2", "name": "Far line", "points": [[0, 0.1], [1, 0.1]]}
        found = zones.tag([path(*feet)], shapes([STREET], [LINE, other]))
        self.assertEqual(len(found["stays"]), 2)
        self.assertEqual(found["summary"], "on the street the whole time")
        feet = [(0.5, 0.9)] * 10 + [(0.5, 0.6)] * 10
        found = zones.tag([path(*feet)], shapes([STREET], [LINE, other]))
        self.assertEqual(
            found["summary"],
            "on the street until 0:02, crossed onto the property over “Property line” at 0:02",
        )

    def test_two_areas_of_one_kind_are_named(self):
        other = {**STREET, "id": "s2", "name": "Alley", "points": [[0, 0], [1, 0], [1, 0.1], [0, 0.1]]}
        found = zones.tag([path(*[(0.5, 0.05)] * 5)], shapes([STREET, other]))
        self.assertEqual(found["summary"], "on the street (“Alley”) the whole time")


def analysis():
    one = {"id": "aaaa", "label": "person", "static": False, "points": path(*walk((0.5, 0.95), (0.5, 0.85), 10))}
    two = {"id": "bbbb", "label": "person", "static": False,
           "points": path(*walk((0.5, 0.6), (0.5, 0.4), 10), start=4800)}
    leaf = {"id": "cccc", "label": "person", "static": False, "points": path(*walk((0.85, 0.2), (0.95, 0.3), 10))}
    car = {"id": "dddd", "label": "vehicle", "static": True, "points": path(*[(0.2, 0.9)] * 10)}
    return {
        "tracks": [one, two, leaf, car],
        "subjects": [
            {"id": "saaaa", "label": "person", "static": False, "tracks": ["aaaa", "bbbb"]},
            {"id": "scccc", "label": "person", "static": False, "tracks": ["cccc"]},
            {"id": "sdddd", "label": "vehicle", "static": True, "tracks": ["dddd"]},
        ],
    }


class Events(unittest.TestCase):
    def test_apply_marks_subjects_and_tracks(self):
        data = analysis()
        zones.apply(data, shapes([STREET, YARD, TREE], [LINE]))
        person, leaf, car = data["subjects"]
        self.assertEqual(person["zones"]["crossings"][0]["inferred"], True)
        self.assertNotIn("ignored", person)
        self.assertTrue(leaf["ignored"])
        self.assertEqual(car["zones"]["summary"], "on the street the whole time")
        self.assertEqual(data["tracks"][0]["zones"]["summary"], "on the street the whole time")
        self.assertEqual(data["tracks"][0]["zones"]["crossings"], [])
        self.assertEqual(data["zones"]["revision"], 3)
        self.assertEqual([a["kind"] for a in data["zones"]["areas"]], ["street", "property", "ignore"])
        # The ignored subject leaves the counts. Its track is still not static,
        # which is what decides whether a new recording keeps its video.
        self.assertEqual(subjects.counts(data), {"person": 1})
        self.assertFalse(data["tracks"][2]["static"])
        self.assertEqual(
            zones.row(data), {"revision": 3, "tags": ["on_property", "crossed_onto", "on_street"], "ignored": 1}
        )

    def test_apply_without_shapes_removes_every_tag(self):
        data = analysis()
        clean = json.dumps(data, sort_keys=True)
        zones.apply(data, shapes([STREET, YARD, TREE], [LINE]))
        zones.apply(data, shapes(revision=4))
        self.assertEqual(json.dumps(data, sort_keys=True), clean)
        self.assertIsNone(zones.row(data))
        self.assertEqual(subjects.counts(data), {"person": 2})

    def test_older_events_without_subjects(self):
        data = analysis()
        del data["subjects"]
        zones.apply(data, shapes([YARD, TREE]))
        self.assertTrue(data["tracks"][2]["ignored"])
        self.assertEqual(subjects.counts(data), {"person": 2})

    def test_retag_only_rewrites_event_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp)
            event = media / "events" / "20261224-000000-front"
            event.mkdir(parents=True)
            (event / "play.mp4").write_bytes(b"video")
            data = {"camera": "front", "state": "analysed", "analysis": analysis(),
                    "video": {"offset_ms": 0}, "clear_labels": {"person": 2}}
            (event / "event.json").write_text(json.dumps(data))
            self.assertEqual(zones.retag(event, media), "unchanged")
            zones.save(media, "front", {"areas": [STREET, YARD, TREE], "lines": [LINE]})
            self.assertEqual(zones.retag(event, media), "tagged")
            self.assertEqual(zones.retag(event, media), "unchanged")
            stored = json.loads((event / "event.json").read_text())
            self.assertEqual(stored["clear_labels"], {"person": 1})
            self.assertEqual(stored["analysis"]["zones"]["revision"], 1)
            self.assertEqual(stored["state"], "analysed")
            zones.save(media, "front", {})
            self.assertEqual(zones.retag(event, media), "tagged")
            stored = json.loads((event / "event.json").read_text())
            self.assertEqual(stored["analysis"], data["analysis"])
            self.assertEqual(stored["clear_labels"], {"person": 2})
            self.assertEqual((event / "play.mp4").read_bytes(), b"video")
            self.assertEqual(sorted(p.name for p in event.iterdir()), ["event.json", "play.mp4"])
            (event / "event.json").write_text(json.dumps({"camera": "front", "state": "fluent_only"}))
            self.assertEqual(zones.retag(event, media), "skipped")


# A door in the top wall of the picture: the house is above DOORWAY, whose
# inside is on the left of the walk from its first point to its second.
DOORWAY = {"id": "dw", "name": "Front door", "kind": "doorway", "inside": "left", "points": [[0.4, 0.3], [0.6, 0.3]]}
# The left edge of this camera's view, where a side path arrives. Drawn from
# the bottom up, so the view is on its right.
PASSAGE = {"id": "ps", "name": "Side path", "kind": "passage", "inside": "right", "points": [[0.1, 1], [0.1, 0]]}
OUT = walk((0.5, 0.25), (0.5, 0.6), 8)  # begins at the door and walks away from the house
IN = walk((0.5, 0.6), (0.5, 0.25), 8)
ARRIVES = walk((0.02, 0.5), (0.4, 0.5), 8)
LEAVES = walk((0.4, 0.5), (0.02, 0.5), 8)


class LineKinds(unittest.TestCase):
    def test_a_line_without_a_kind_is_a_boundary(self):
        _, lines = zones.validate({"lines": [{"name": "Fence", "points": [[0, 0.5], [1, 0.5]]}]})
        self.assertEqual(lines[0]["kind"], "boundary")
        self.assertEqual(list(lines[0]), ["id", "name", "kind", "inside", "points"])
        for kind in zones.LINE_KINDS:
            _, lines = zones.validate({"lines": [{"name": "L", "kind": kind, "points": [[0, 0.5], [1, 0.5]]}]})
            self.assertEqual(lines[0]["kind"], kind)
        self.assertEqual(zones.LINE_KINDS, ("boundary", "doorway", "passage"))

    def test_an_unknown_kind_is_refused_in_plain_words(self):
        for kind in ("gate", "", None, 3, ["doorway"], "Doorway"):
            with self.assertRaises(ValueError) as refused:
                zones.validate({"lines": [{"name": "L", "kind": kind, "points": [[0, 0.5], [1, 0.5]]}]})
            self.assertEqual(str(refused.exception), "A line's kind must be one of: boundary, doorway, passage")

    def test_stored_lines_read_back_with_a_kind_and_are_not_rewritten(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp)
            # As every line was stored before there were kinds, beside a kind
            # that only a later version knows.
            old = {"version": 1, "cameras": {"front": {
                "camera": "front", "revision": 7, "updated_at": "2026-12-25T10:00:00+00:00", "areas": [YARD],
                "lines": [LINE, {**LINE, "id": "l2", "name": "Tunnel", "kind": "tunnel"}]}}}
            text = json.dumps(old, separators=(",", ":"))
            (media / "zones.json").write_text(text)
            found = zones.load(media, "front")
            self.assertEqual([line["kind"] for line in found["lines"]], ["boundary", "boundary"])
            self.assertEqual({k: found["lines"][0][k] for k in LINE}, LINE)
            self.assertEqual((found["revision"], found["areas"]), (7, [YARD]))
            self.assertEqual((media / "zones.json").read_text(), text)
            self.assertEqual(zones.kind_of({}), "boundary")
            # A save stores the kind, counts the revision as before and
            # leaves the other cameras' shapes as they were.
            zones.save(media, "back", {"lines": [DOORWAY, PASSAGE, LINE]}, expected=0)
            stored = json.loads((media / "zones.json").read_text())["cameras"]
            self.assertEqual(stored["front"], old["cameras"]["front"])
            self.assertEqual([line["kind"] for line in stored["back"]["lines"]], ["doorway", "passage", "boundary"])
            self.assertEqual(stored["back"]["revision"], 1)
            with self.assertRaises(LookupError):
                zones.save(media, "back", {"lines": []}, expected=0)

    def tagged(self, feet, *lines, areas=()):
        return zones.tag([path(*feet)], shapes(areas, lines))

    def test_every_kind_and_direction_has_its_tag_and_words(self):
        cases = [
            (OUT, DOORWAY, "off", "came_out", "came out of the house through “Front door” at 0:00"),
            (IN, DOORWAY, "onto", "went_in", "went into the house through “Front door” at 0:01"),
            (ARRIVES, PASSAGE, "onto", "came_into_view", "came into view from “Side path” at 0:00"),
            (LEAVES, PASSAGE, "off", "went_out_of_view", "went out of view towards “Side path” at 0:01"),
        ]
        for feet, line, direction, tag, words in cases:
            found = self.tagged(feet, line)
            self.assertEqual(len(found["crossings"]), 1, tag)
            crossing = found["crossings"][0]
            self.assertEqual((crossing["direction"], crossing["kind"], crossing["name"]),
                             (direction, line["kind"], line["name"]))
            self.assertEqual(found["tags"], [tag, "outside"])
            self.assertEqual(found["summary"], words)
            self.assertEqual(zones.words_of(crossing)["tag"], tag)
        # The other side is the inside when the line is flipped.
        flipped = self.tagged(OUT, {**DOORWAY, "inside": "right"})
        self.assertEqual(flipped["tags"], ["went_in", "outside"])

    def test_a_boundary_is_tagged_and_stored_as_before_there_were_kinds(self):
        up = walk((0.5, 0.9), (0.5, 0.5), 8)
        plain = self.tagged(up, LINE)
        explicit = self.tagged(up, {**LINE, "kind": "boundary"})
        self.assertEqual(plain, explicit)
        self.assertEqual(plain["tags"], ["crossed_onto", "outside"])
        self.assertEqual(plain["summary"], "crossed onto the property at 0:01")
        self.assertEqual(set(plain["crossings"][0]), {"line", "name", "t", "direction"})
        down = self.tagged(up[::-1], LINE)
        self.assertEqual((down["tags"], down["summary"]), (["crossed_off", "outside"], "left the property at 0:01"))
        # Only a boundary says on or off the property, and with a second line it is named.
        both = self.tagged(walk((0.5, 0.9), (0.5, 0.25), 12), LINE, DOORWAY, areas=[YARD])
        self.assertEqual(both["tags"], ["on_property", "crossed_onto", "went_in"])
        self.assertEqual(
            both["summary"],
            "crossed onto the property over “Property line” at 0:01, went into the house through “Front door” at 0:02",
        )

    def test_the_tags_of_all_kinds_are_in_the_row_order(self):
        for ways in zones.CROSSED.values():
            for words in ways.values():
                self.assertIn(words["tag"], zones.TAG_ORDER)
                self.assertEqual(zones.CROSSED[zones.MOVES[words["tag"]][0]][zones.MOVES[words["tag"]][1]], words)
        self.assertEqual(len(zones.MOVES), 6)
        data = analysis()
        data["subjects"][0]["tracks"] = ["aaaa"]
        data["tracks"][0]["points"] = path(*OUT)
        zones.apply(data, shapes([YARD], [DOORWAY, PASSAGE, LINE]))
        self.assertEqual(zones.row(data)["tags"][:2], ["on_property", "came_out"])
        # The kind is stored with a line only where it is not a boundary.
        self.assertEqual(
            data["zones"]["lines"],
            [{"id": "dw", "name": "Front door", "inside": "left", "kind": "doorway"},
             {"id": "ps", "name": "Side path", "inside": "right", "kind": "passage"},
             {"id": "ln", "name": "Property line", "inside": "left"}],
        )

    def test_coming_out_needs_a_path_that_begins_behind_the_line(self):
        out = self.tagged(OUT, DOORWAY)["crossings"][0]
        self.assertTrue(out["began_inside"])
        # Along the wall, round the end of the line and then away from the
        # house across it: outwards, but not from behind the door.
        round_the_end = [(0.9, 0.28), (0.8, 0.28), (0.7, 0.28), (0.58, 0.28), (0.5, 0.28), (0.5, 0.4), (0.5, 0.6)]
        sneaked = self.tagged(round_the_end, DOORWAY)["crossings"]
        self.assertEqual([c["direction"] for c in sneaked], ["off"])
        self.assertNotIn("began_inside", sneaked[0])
        # From far inside the picture, further behind the line than it is long.
        far = self.tagged(walk((0.5, 0.05), (0.5, 0.6), 8), DOORWAY)["crossings"][0]
        self.assertNotIn("began_inside", far)
        # Went in and came out again: the first crossing is inwards.
        visit = zones.tag([path(*IN, *OUT, step=600)], shapes(lines=[DOORWAY]))["crossings"]
        self.assertEqual([c["direction"] for c in visit], ["onto", "off"])
        self.assertFalse(any("began_inside" in c for c in visit))
        # A boundary or a passage never says so.
        self.assertNotIn("began_inside", self.tagged(OUT, {**DOORWAY, "kind": "boundary"})["crossings"][0])
        self.assertNotIn("began_inside", self.tagged(OUT, {**DOORWAY, "kind": "passage"})["crossings"][0])
        self.assertTrue(zones.behind((0.5, 0.25), DOORWAY))
        self.assertFalse(zones.behind((0.5, 0.35), DOORWAY))  # in front of it
        self.assertFalse(zones.behind((0.7, 0.25), DOORWAY))  # beside it
        self.assertFalse(zones.behind((0.5, 0.05), DOORWAY))  # too far behind it

    def test_a_crossing_in_a_gap_is_inferred_for_every_kind(self):
        pieces = [path(*OUT[:2]), path(*OUT[6:], start=3000)]
        found = zones.tag(pieces, shapes(lines=[DOORWAY]))
        self.assertTrue(found["crossings"][0]["inferred"])
        self.assertIn("came out of the house through “Front door” at 0:0", found["summary"])
        self.assertTrue(found["summary"].endswith("(inferred, not seen then)"))

    def test_retag_applies_a_changed_kind_from_the_stored_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            media = Path(tmp)
            event = media / "events" / "20261224-000000-front"
            event.mkdir(parents=True)
            report = analysis()
            report["tracks"][0]["points"] = path(*OUT)
            report["subjects"][0]["tracks"] = ["aaaa"]
            data = {"camera": "front", "state": "analysed", "analysis": report, "video": {"offset_ms": 0}}
            (event / "event.json").write_text(json.dumps(data))
            zones.save(media, "front", {"lines": [{**DOORWAY, "kind": "boundary"}]})
            self.assertEqual(zones.retag(event, media), "tagged")
            first = json.loads((event / "event.json").read_text())["analysis"]
            self.assertEqual(first["subjects"][0]["zones"]["tags"], ["crossed_off", "outside"])
            self.assertNotIn("kind", first["subjects"][0]["zones"]["crossings"][0])
            self.assertNotIn("kind", first["zones"]["lines"][0])
            # The same line, now a doorway: only event.json is read.
            zones.save(media, "front", {"lines": [DOORWAY]})
            self.assertEqual(zones.retag(event, media), "tagged")
            second = json.loads((event / "event.json").read_text())["analysis"]
            crossing = second["subjects"][0]["zones"]["crossings"][0]
            self.assertEqual((crossing["kind"], crossing["direction"], crossing["began_inside"]), ("doorway", "off", True))
            self.assertEqual(second["subjects"][0]["zones"]["tags"], ["came_out", "outside"])
            self.assertEqual(second["zones"]["lines"][0]["kind"], "doorway")
            self.assertEqual(zones.retag(event, media), "unchanged")


class Worker(unittest.IsolatedAsyncioTestCase):
    async def test_retag_copes_with_an_absent_share_and_busy_events(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(live, "EVENTS", Path(tmp) / "events"):
            state = live.State()
            # A share that is not mounted, with one event listed on it.
            state.share = Archive(Path(tmp) / "share", Path(tmp) / "index", 1e12)
            state.share.sizes["20261224-000000-front"] = 1
            self.assertEqual(await live.retag_event(state, "20261224-000000-front"), "unavailable")
            self.assertEqual(await live.retag_event(state, "20261224-000001-front"), "missing")
            state.job = "20261224-000000-front"  # under analysis
            self.assertEqual(await live.retag_event(state, "20261224-000000-front"), "busy")
            self.assertIsNone(state.tagging)
            self.assertEqual(live.events_of(state, "front"), ["20261224-000000-front"])
            self.assertEqual(live.events_of(state, "fro"), [])


class Routes(unittest.IsolatedAsyncioTestCase):
    """The worker's zones route with line kinds, on an invented event."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        event = live.EVENTS / "20261224-000000-front"
        event.mkdir(parents=True)
        (event / "event.json").write_text(json.dumps({"id": event.name, "camera": "front", "state": "empty"}))
        self.app = live.build_app(live.State())

    async def test_the_route_serves_the_kinds_and_the_words_and_refuses_an_unknown_kind(self):
        status, _, found = await call(self.app, "GET", "/cameras/front/zones")
        self.assertEqual((status, found["revision"], found["lines"]), (200, 0, []))
        self.assertEqual(found["line_kinds"], ["boundary", "doorway", "passage"])
        self.assertEqual(found["kinds"], list(zones.KINDS))
        self.assertEqual(found["words"], json.loads(json.dumps(verdict.wording())))
        self.assertEqual(found["words"]["lines"]["doorway"]["off"], "came out of the house through <name>")
        # Without a kind, as a page from before there were kinds sends it.
        body = {"revision": 0, "areas": [], "lines": [{"name": "Fence", "points": [[0, 0.5], [1, 0.5]]}, DOORWAY]}
        status, _, saved = await call(self.app, "PUT", "/cameras/front/zones", body=body)
        self.assertEqual((status, saved["revision"]), (200, 1))
        self.assertEqual([line["kind"] for line in saved["lines"]], ["boundary", "doorway"])
        self.assertEqual(saved["line_kinds"], found["line_kinds"])
        again = (await call(self.app, "GET", "/cameras/front/zones"))[2]
        self.assertEqual((again["lines"], again["revision"]), (saved["lines"], 1))
        bad = {"revision": 1, "lines": [{**DOORWAY, "kind": "gate"}]}
        status, _, refused = await call(self.app, "PUT", "/cameras/front/zones", body=bad)
        self.assertEqual((status, refused["detail"]), (422, "A line's kind must be one of: boundary, doorway, passage"))
        self.assertEqual((await call(self.app, "GET", "/cameras/front/zones"))[2]["revision"], 1)


if __name__ == "__main__":
    unittest.main()
