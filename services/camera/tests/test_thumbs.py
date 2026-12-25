"""Small pictures of an event: which subject, which moment, the crop, versions.

Hand-written reports and a generated video with one red and one green
rectangle on black. No camera, no network and no real recording.
"""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from PIL import Image

from haven_camera import live, thumbs
from haven_camera.archive import Archive, summary

SHM = Path("/dev/shm")
SIZE = (960, 270)  # 32:9, like the front camera
NAME = "20261224-082442-front"


def boxes(count, start, step=(0.0, 0.0), size=(0.06, 0.4), score=0.8, every=100, t0=0):
    """A track's points: a box of one size that moves by `step` every `every` ms."""
    return [
        {
            "t": t0 + i * every,
            "box": [
                round(start[0] + step[0] * i, 4),
                round(start[1] + step[1] * i, 4),
                round(start[0] + step[0] * i + size[0], 4),
                round(start[1] + step[1] * i + size[1], 4),
            ],
            "score": score,
        }
        for i in range(count)
    ]


def track(name, label, points, **more):
    return {"id": name, "label": label, "points": points, "static": False, **more}


def subject(name, label, *ids, **more):
    return {"id": name, "label": label, "tracks": list(ids), "static": False, **more}


def report(tracks, subjects=None, **more):
    analysis = {"tracks": tracks}
    if subjects is not None:
        analysis["subjects"] = subjects
    return {"id": NAME, "camera": "front", "state": "analysed", "analysis": analysis, **more}


def judged(subject_id, **more):
    return {"level": "notable", "reason": "A reason.", "facts": {"subject": subject_id}, **more}


RED = boxes(20, (0.10, 0.30), step=(0.03, 0.0))  # a person walking to the right
GREEN = boxes(20, (0.80, 0.05), step=(-0.02, 0.0), size=(0.10, 0.2))  # a car driving left


def video(path: Path, count=20):
    """H.264, 10 pictures a second: the red and the green box where the tracks say."""
    import av

    width, height = SIZE
    with av.open(str(path), "w") as output:
        stream = output.add_stream("libx264", rate=10)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.codec_context.thread_count = 1
        stream.options = {"g": "10", "crf": "12"}
        for i in range(count):
            picture = np.zeros((height, width, 3), np.uint8)
            for points, colour in ((RED, (230, 20, 20)), (GREEN, (20, 230, 20))):
                x0, y0, x1, y1 = points[i]["box"]
                picture[int(y0 * height):int(y1 * height), int(x0 * width):int(x1 * width)] = colour
            frame = av.VideoFrame.from_ndarray(picture, format="rgb24")
            frame.pts = i
            for packet in stream.encode(frame):
                output.mux(packet)
        for packet in stream.encode(None):
            output.mux(packet)


def event(directory: Path, data: dict, clip=True, first=True):
    """One stored event: its report, the first picture and, with `clip`, its video."""
    folder = directory / data["id"]
    folder.mkdir(parents=True)
    if clip:
        (folder / "clear").mkdir()
        video(folder / "clear" / "0.mp4")
        data = {**data, "clear": {"segments": [{"file": "clear/0.mp4", "start": 0, "end": 1900, "size": list(SIZE)}]}}
    if first:
        Image.new("RGB", (768, 216), "#203040").save(folder / "thumb.jpg", quality=85)
    (folder / "event.json").write_text(json.dumps(data))
    return folder, data


def colour(path: Path, box):
    """The mean colour of one part (0..1) of a stored picture."""
    with Image.open(path) as image:
        w, h = image.size
        part = image.convert("RGB").crop((int(box[0] * w), int(box[1] * h), max(int(box[2] * w), 1), max(int(box[3] * h), 1)))
        return tuple(round(v) for v in np.asarray(part).reshape(-1, 3).mean(axis=0))


def middle(box, share=0.5):
    """The inner part of a box, clear of its edges."""
    w, h = (box[2] - box[0]) * (1 - share) / 2, (box[3] - box[1]) * (1 - share) / 2
    return [box[0] + w, box[1] + h, box[2] - w, box[3] - h]


def hashes(folder: Path) -> dict:
    return {
        str(p.relative_to(folder)): (hashlib.sha256(p.read_bytes()).hexdigest(), p.stat().st_mtime_ns)
        for p in sorted(folder.rglob("*"))
        if p.is_file() and thumbs.FOLDER not in p.parts and p.name != "event.json"
    }


class Subject(unittest.TestCase):
    def chosen(self, data):
        row, points, why = thumbs.choose(data)
        return (row and row["id"]), why

    def test_the_verdict_subject_comes_first(self):
        data = report(
            [track("p", "person", RED), track("c", "vehicle", GREEN)],
            [subject("sp", "person", "p"), subject("sc", "vehicle", "c")],
            verdict=judged("sc"),
        )
        self.assertEqual(self.chosen(data), ("sc", "verdict"))

    def test_a_second_look_that_stands_names_the_subject(self):
        data = report(
            [track("p", "person", RED), track("c", "vehicle", GREEN)],
            [subject("sp", "person", "p"), subject("sc", "vehicle", "c")],
            verdict={"level": "none", "facts": {"subject": None}, "stands": "picture", "picture": {"subject": "sc"}},
        )
        self.assertEqual(self.chosen(data), ("sc", "verdict"))
        data["verdict"]["stands"] = "text"
        self.assertEqual(self.chosen(data), ("sp", "largest"))

    def test_a_verdict_subject_that_is_gone_falls_back(self):
        # Analysed again since: the old verdict names a subject that no longer exists.
        data = report([track("p", "person", RED)], [subject("sp", "person", "p")], verdict=judged("sold"))
        self.assertEqual(self.chosen(data), ("sp", "largest"))

    def test_person_then_animal_then_vehicle(self):
        big = boxes(60, (0.2, 0.1), step=(0.01, 0.0), size=(0.3, 0.6))
        tracks = [track("c", "vehicle", big), track("a", "animal", GREEN), track("p", "person", RED[:5])]
        rows = [subject("sc", "vehicle", "c"), subject("sa", "animal", "a"), subject("sp", "person", "p")]
        self.assertEqual(self.chosen(report(tracks, rows)), ("sp", "largest"))
        self.assertEqual(self.chosen(report(tracks[:2], rows[:2])), ("sa", "largest"))
        self.assertEqual(self.chosen(report(tracks[:1], rows[:1])), ("sc", "largest"))

    def test_longest_and_largest_of_a_kind(self):
        short = boxes(5, (0.1, 0.3), step=(0.03, 0.0))
        long = boxes(30, (0.1, 0.3), step=(0.02, 0.0))
        large = boxes(30, (0.1, 0.3), step=(0.02, 0.0), size=(0.12, 0.6))
        rows = [subject("s1", "person", "a"), subject("s2", "person", "b"), subject("s3", "person", "c")]
        tracks = [track("a", "person", short), track("b", "person", long), track("c", "person", large)]
        self.assertEqual(self.chosen(report(tracks[:2], rows[:2])), ("s2", "largest"))
        self.assertEqual(self.chosen(report(tracks, rows)), ("s3", "largest"))

    def test_a_parked_car_that_only_shifted_comes_after_one_that_drove_past(self):
        # 20261224-104152-front: damaged video kept the parked car's track
        # alive. It fills half the picture and never left its spot.
        parked = boxes(138, (0.38, 0.29), step=(0.0004, 0.0), size=(0.44, 0.70), every=300)
        passing = boxes(40, (0.70, 0.20), step=(0.005, 0.0), size=(0.016, 0.033), every=300)
        data = report([track("park", "vehicle", parked), track("pass", "vehicle", passing)])
        self.assertLess(thumbs.travel(parked), thumbs.WENT)
        self.assertGreater(thumbs.travel(passing), thumbs.WENT)
        self.assertGreater(thumbs.weight(parked), 10 * thumbs.weight(passing))
        self.assertEqual(self.chosen(data), ("pass", "largest"))
        # Alone, the parked car is still what the event shows.
        self.assertEqual(self.chosen(report([track("park", "vehicle", parked)])), ("park", "largest"))
        # A person who stood in one place still comes before any vehicle.
        stood = boxes(50, (0.5, 0.3), size=(0.05, 0.3))
        data["analysis"]["tracks"].append(track("p", "person", stood))
        self.assertEqual(self.chosen(data), ("p", "largest"))

    def test_still_objects_are_never_shown_and_ignored_ones_only_alone(self):
        tracks = [track("a", "person", RED, static=True), track("b", "vehicle", GREEN)]
        rows = [subject("sa", "person", "a", static=True), subject("sb", "vehicle", "b", ignored=True)]
        self.assertEqual(self.chosen(report(tracks, rows)), ("sb", "largest"))
        rows.append(subject("sc", "vehicle", "c"))
        tracks.append(track("c", "vehicle", GREEN[:3]))
        self.assertEqual(self.chosen(report(tracks, rows)), ("sc", "largest"))
        self.assertEqual(self.chosen(report(tracks[:1], rows[:1])), (None, None))

    def test_reports_from_before_subjects_use_their_tracks(self):
        data = report([track("c", "vehicle", GREEN), track("p", "person", RED)], verdict=judged("c"))
        self.assertEqual(self.chosen(data), ("c", "verdict"))
        data.pop("verdict")
        self.assertEqual(self.chosen(data), ("p", "largest"))

    def test_nothing_moving_is_the_whole_view(self):
        for data in (report([]), {"id": NAME, "state": "empty"}, {"id": NAME, "state": "fluent_only"}):
            self.assertEqual(thumbs.plan(data), {"shows": "wide"})


class Moment(unittest.TestCase):
    def test_the_largest_whole_box(self):
        # The box grows as the subject comes closer, then the border cuts it.
        points = boxes(5, (0.5, 0.5), size=(0.05, 0.2)) + [
            {"t": 5000, "box": [0.5, 0.4, 0.58, 0.72], "score": 0.8},
            {"t": 9000, "box": [0.86, 0.2, 1.0, 0.9], "score": 0.8},
        ]
        self.assertEqual(thumbs.best_point(points)["t"], 5000)
        # Without the whole one, a cut box wins only by being much larger.
        self.assertEqual(thumbs.best_point(points[:5] + points[6:])["t"], 9000)
        points[6]["box"] = [0.93, 0.3, 1.0, 0.75]
        self.assertEqual(thumbs.best_point(points[:5] + points[6:])["t"], 0)

    def test_feet_at_the_bottom_border_cost_little(self):
        points = [
            {"t": 0, "box": [0.4, 0.5, 0.46, 0.8], "score": 0.8},
            {"t": 100, "box": [0.4, 0.3, 0.52, 0.999], "score": 0.8},
        ]
        self.assertEqual(thumbs.best_point(points)["t"], 100)
        self.assertEqual(thumbs.whole(points[1]["box"]), thumbs.CUT_BOTTOM)
        self.assertEqual(thumbs.whole([0.0, 0.3, 0.2, 0.6]), thumbs.CUT_SIDE)
        self.assertEqual(thumbs.whole([0.3, 0.3, 0.5, 0.6]), 1.0)

    def test_a_slow_moment_beats_a_fast_one_of_the_same_size(self):
        fast = boxes(6, (0.1, 0.4), step=(0.1, 0.0), size=(0.05, 0.2))
        slow = boxes(6, (0.7, 0.4), step=(0.001, 0.0), size=(0.05, 0.2), t0=600)
        self.assertGreaterEqual(thumbs.best_point(fast + slow)["t"], 600)

    def test_a_sure_box_beats_an_unsure_one(self):
        points = [
            {"t": 0, "box": [0.4, 0.4, 0.5, 0.6], "score": 0.3},
            {"t": 100, "box": [0.4, 0.4, 0.5, 0.6], "score": 0.9},
        ]
        self.assertEqual(thumbs.best_point(points)["t"], 100)

    def test_a_face_view_decides_the_moment(self):
        faces = [
            {"file": "p", "t": 450, "score": 0.44},
            {"file": "pb", "t": 1250, "score": 0.57},
            {"file": "pc", "t": 90000, "score": 0.99},  # far from every tracked box
        ]
        row = track("p", "person", RED, faces=faces)
        found = thumbs.moment(report([row]), row, RED)
        self.assertEqual((found["t"], found["moment"]), (1250, "face"))
        # The box is the body's, between the two boxes around that time.
        self.assertAlmostEqual(found["box"][0], (RED[12]["box"][0] + RED[13]["box"][0]) / 2, places=4)
        self.assertEqual(found["box"][1], RED[12]["box"][1])

    def test_a_subject_uses_the_views_of_its_pooled_vote(self):
        first = track("a", "person", RED[:10], faces=[{"file": "a", "t": 300, "score": 0.9}])
        second = track("b", "person", RED[10:], faces=[{"file": "b", "t": 1500, "score": 0.5}])
        row = subject("sa", "person", "a", "b", faces=["b"])
        data = report([first, second], [row])
        self.assertEqual(thumbs.moment(data, row, RED)["t"], 1500)
        row["faces"] = ["a", "b"]
        self.assertEqual(thumbs.moment(data, row, RED)["t"], 300)

    def test_no_face_view_or_no_person_is_the_largest_moment(self):
        row = track("p", "person", RED)
        self.assertEqual(thumbs.moment(report([row]), row, RED)["moment"], "largest")
        car = track("c", "vehicle", GREEN, faces=[{"file": "c", "t": 300, "score": 0.9}])
        self.assertEqual(thumbs.moment(report([car]), car, GREEN)["moment"], "largest")

    def test_the_box_between_two_boxes(self):
        points = [{"t": 0, "box": [0.1, 0.1, 0.2, 0.2]}, {"t": 1000, "box": [0.3, 0.1, 0.4, 0.2]}]
        self.assertEqual([round(v, 3) for v in thumbs.box_at(points, 250)], [0.15, 0.1, 0.25, 0.2])
        self.assertEqual(thumbs.box_at(points, 1400), [0.3, 0.1, 0.4, 0.2])
        self.assertIsNone(thumbs.box_at(points, 1000 + thumbs.FACE_REACH_MS + 1))
        self.assertIsNone(thumbs.box_at([], 0))


class Window(unittest.TestCase):
    FRONT = (7680, 2160)
    YARD = (4608, 1728)

    def check(self, box, size):
        """The crop is 16:9, inside the picture and holds the box's centre."""
        area = thumbs.window(box, size)
        width, height = area[2] - area[0], area[3] - area[1]
        self.assertGreaterEqual(area[0], 0)
        self.assertGreaterEqual(area[1], 0)
        self.assertLessEqual(area[2], size[0])
        self.assertLessEqual(area[3], size[1])
        self.assertAlmostEqual(width / height, 16 / 9, delta=0.01)
        seen = [min(max(v, 0.0), 1.0) for v in box]  # the part of the box in the picture
        cx, cy = (seen[0] + seen[2]) / 2 * size[0], (seen[1] + seen[3]) / 2 * size[1]
        self.assertTrue(area[0] <= cx <= area[2] and area[1] <= cy <= area[3], (box, area))
        return area

    def test_a_person_in_the_middle_is_centred_with_room_around(self):
        box = [0.47, 0.40, 0.53, 0.80]  # 461 by 864 pixels
        area = self.check(box, self.FRONT)
        self.assertEqual(area[3] - area[1], round(864 * thumbs.ROOM_HIGH))
        self.assertAlmostEqual((area[0] + area[2]) / 2, 3840, delta=1)
        self.assertAlmostEqual((area[1] + area[3]) / 2, 1296, delta=1)
        inside = thumbs.inside(box, area, self.FRONT)
        self.assertAlmostEqual(inside[3] - inside[1], 1 / thumbs.ROOM_HIGH, places=2)
        self.assertAlmostEqual(inside[0], 1 - inside[2], places=2)

    def test_at_every_border_the_crop_slides_inwards(self):
        for size in (self.FRONT, self.YARD):
            for box in (
                [0.0, 0.40, 0.04, 0.70],  # left
                [0.96, 0.40, 1.0, 0.70],  # right
                [0.40, 0.0, 0.45, 0.12],  # top
                [0.40, 0.75, 0.48, 1.0],  # bottom
                [0.0, 0.0, 0.05, 0.2],  # corners
                [0.95, 0.8, 1.0, 1.0],
                [0.0, 0.8, 0.05, 1.0],
                [0.95, 0.0, 1.0, 0.2],
            ):
                area = self.check(box, size)
                inside = thumbs.inside(box, area, size)
                # The whole box is in the crop, off centre.
                self.assertTrue(all(0.0 <= v <= 1.0 for v in inside))
                self.assertGreater(inside[2] - inside[0], 0.02)
                self.assertGreater(inside[3] - inside[1], 0.1)
        # At the right border of the front camera the crop ends at the last pixel.
        self.assertEqual(thumbs.window([0.96, 0.40, 1.0, 0.70], self.FRONT)[2], 7680)
        self.assertEqual(thumbs.window([0.0, 0.40, 0.04, 0.70], self.FRONT)[0], 0)

    def test_a_far_subject_keeps_its_surroundings(self):
        box = [0.60, 0.20, 0.61, 0.22]  # a car on the street, 77 by 43 pixels
        area = self.check(box, self.FRONT)
        self.assertEqual(area[3] - area[1], round(thumbs.LEAST * 2160))
        self.assertGreaterEqual(area[2] - area[0], 640)  # the larger picture is not blown up

    def test_a_subject_larger_than_any_crop_is_centred_and_cut(self):
        box = [0.05, 0.0, 0.95, 1.0]  # a lorry across the whole front view
        area = self.check(box, self.FRONT)
        self.assertEqual((area[1], area[3]), (0, 2160))
        self.assertEqual(area[2] - area[0], 3840)
        self.assertAlmostEqual((area[0] + area[2]) / 2, 3840, delta=1)
        self.assertEqual(thumbs.inside(box, area, self.FRONT), [0.0, 0.0, 1.0, 1.0])
        # The 8:3 camera gives the same shape from a narrower view.
        area = self.check(box, self.YARD)
        self.assertEqual((area[2] - area[0], area[3] - area[1]), (3072, 1728))

    def test_a_wide_subject_gets_room_at_its_sides(self):
        box = [0.30, 0.50, 0.50, 0.60]  # a car side on: 1536 by 216 pixels
        area = self.check(box, self.FRONT)
        self.assertAlmostEqual(area[2] - area[0], 1536 * thumbs.ROOM_WIDE, delta=2)

    def test_a_box_outside_the_picture_is_clamped(self):
        self.check([-0.2, -0.1, 0.05, 0.3], self.FRONT)
        self.check([0.9, 0.9, 1.3, 1.4], self.YARD)


class Make(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def both(self, **more):
        return report(
            [track("p", "person", RED), track("c", "vehicle", GREEN)],
            [subject("sp", "person", "p"), subject("sc", "vehicle", "c")],
            **more,
        )

    def test_the_pictures_show_the_subject_and_the_video_is_only_read(self):
        folder, data = event(self.root, self.both())
        before = hashes(folder)
        record, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual(hashes(folder), before)
        self.assertEqual(
            sorted(p.name for p in (folder / thumbs.FOLDER).iterdir()),
            ["subject-1.jpg", "subject-2.jpg", "wide-1.jpg", "wide-2.jpg"],
        )
        self.assertEqual(
            {k: record[k] for k in ("shows", "subject", "label", "why", "moment", "from", "made")},
            {"shows": "subject", "subject": "sp", "label": "person", "why": "largest", "moment": "largest",
             "from": "clear", "made": thumbs.VERSION},
        )
        sizes = record["sizes"]
        self.assertEqual([sizes["subject"][k][:2] for k in ("1", "2")], [[320, 180], [640, 360]])
        # 32:9 stays 32:9 in the wide pictures.
        self.assertEqual([sizes["wide"][k][:2] for k in ("1", "2")], [[480, 135], [960, 270]])
        for kind, rows in sizes.items():
            for scale, (_, _, length) in rows.items():
                self.assertEqual((folder / thumbs.FOLDER / f"{kind}-{scale}.jpg").stat().st_size, length)
        # The red person is where `box` says, in both sizes, with black around it.
        for scale in ("1", "2"):
            path = folder / thumbs.FOLDER / f"subject-{scale}.jpg"
            red = colour(path, middle(record["box"]))
            self.assertTrue(red[0] > 180 and red[1] < 80, red)
            self.assertLess(max(colour(path, [0.0, 0.0, 0.2, 0.2])), 40)
        # In the wide picture the person is where `wide_box` says.
        red = colour(folder / thumbs.FOLDER / "wide-2.jpg", middle(record["wide_box"]))
        self.assertTrue(red[0] > 150 and red[1] < 100, red)
        # The crop keeps the picture's 16:9 shape and lies inside the frame.
        crop = record["crop"]
        self.assertTrue(all(0.0 <= v <= 1.0 for v in crop))
        self.assertAlmostEqual((crop[2] - crop[0]) * SIZE[0] / ((crop[3] - crop[1]) * SIZE[1]), 16 / 9, delta=0.05)

    def test_made_again_only_when_the_report_asks_for_another_picture(self):
        folder, data = event(self.root, self.both())
        record, _ = thumbs.make(folder, data)
        data["thumbs"] = record
        times = {p.name: p.stat().st_mtime_ns for p in (folder / thumbs.FOLDER).iterdir()}
        self.assertTrue(thumbs.current(folder, data))
        self.assertEqual(thumbs.make(folder, data), (record, False))
        # Forced, the same pictures are drawn and nothing is written.
        self.assertEqual(thumbs.make(folder, data, force=True), (record, False))
        self.assertEqual({p.name: p.stat().st_mtime_ns for p in (folder / thumbs.FOLDER).iterdir()}, times)
        # The verdict now rests on the car: another subject, another version.
        data["verdict"] = judged("sc")
        self.assertFalse(thumbs.current(folder, data))
        again, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual((again["subject"], again["label"], again["why"]), ("sc", "vehicle", "verdict"))
        self.assertNotEqual(again["v"], record["v"])
        self.assertNotEqual(again["basis"], record["basis"])
        green = colour(folder / thumbs.FOLDER / "subject-1.jpg", middle(again["box"]))
        self.assertTrue(green[1] > 180 and green[0] < 80, green)
        # Back to the person: the first version again, byte for byte.
        data["thumbs"] = again
        data["verdict"] = judged("sp")
        back, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual(back["v"], record["v"])
        self.assertEqual(back["why"], "verdict")

    def test_a_missing_or_changed_file_is_made_again(self):
        folder, data = event(self.root, self.both())
        data["thumbs"], _ = thumbs.make(folder, data)
        (folder / thumbs.FOLDER / "subject-2.jpg").unlink()
        self.assertFalse(thumbs.current(folder, data))
        record, changed = thumbs.make(folder, data)
        self.assertFalse(changed)  # the same pictures: the report is not rewritten
        self.assertTrue((folder / thumbs.FOLDER / "subject-2.jpg").is_file())
        self.assertTrue(thumbs.current(folder, data))
        # A report made by another version of the drawing is out of date.
        with mock.patch.object(thumbs, "VERSION", thumbs.VERSION + 1):
            self.assertFalse(thumbs.current(folder, data))

    def test_nothing_moving_gets_the_whole_view_from_the_first_picture(self):
        folder, data = event(self.root, {"id": NAME, "camera": "front", "state": "empty"}, clip=False)
        record, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual((record["shows"], record["from"]), ("wide", "thumb"))
        self.assertNotIn("subject", record)
        self.assertNotIn("error", record)
        self.assertEqual(sorted(p.name for p in (folder / thumbs.FOLDER).iterdir()), ["wide-1.jpg", "wide-2.jpg"])
        self.assertEqual(record["sizes"]["wide"]["1"][:2], [480, 135])
        data["thumbs"] = record
        self.assertEqual(thumbs.make(folder, data), (record, False))
        # The first picture itself is never touched.
        with Image.open(folder / "thumb.jpg") as first:
            self.assertEqual(first.size, (768, 216))

    def test_an_8_to_3_camera_keeps_its_shape(self):
        folder, data = event(self.root, {"id": NAME, "camera": "front", "state": "empty"}, clip=False, first=False)
        Image.new("RGB", (1536, 576), "#405060").save(folder / "thumb.jpg")
        record, _ = thumbs.make(folder, data)
        self.assertEqual([record["sizes"]["wide"][k][:2] for k in ("1", "2")], [[480, 180], [960, 360]])
        self.assertEqual(thumbs.brief(record), {"v": record["v"], "shows": "wide", "wide": [480, 180]})

    def test_a_subject_whose_video_is_gone_gets_the_whole_view_and_is_tried_again(self):
        folder, data = event(self.root, self.both(), clip=False)
        record, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual((record["shows"], record["from"]), ("wide", "thumb"))
        self.assertIn("no frame could be cut", record["error"])
        self.assertNotIn("subject", record)
        data["thumbs"] = record
        self.assertFalse(thumbs.current(folder, data))
        self.assertEqual(thumbs.make(folder, data), (record, False))
        # The video is back (the share returned): now the subject is shown,
        # and the subject pictures appear beside the wide ones.
        (folder / "clear").mkdir()
        video(folder / "clear" / "0.mp4")
        data["clear"] = {"segments": [{"file": "clear/0.mp4", "start": 0, "end": 1900, "size": list(SIZE)}]}
        again, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual(again["shows"], "subject")
        self.assertNotIn("error", again)

    def test_a_subject_that_stopped_moving_loses_its_subject_pictures(self):
        folder, data = event(self.root, self.both())
        data["thumbs"], _ = thumbs.make(folder, data)
        for row in data["analysis"]["subjects"]:
            row["static"] = True
        record, changed = thumbs.make(folder, data)
        self.assertTrue(changed)
        self.assertEqual(record["shows"], "wide")
        self.assertEqual(sorted(p.name for p in (folder / thumbs.FOLDER).iterdir()), ["wide-1.jpg", "wide-2.jpg"])

    def test_the_playback_copy_serves_when_the_original_is_gone(self):
        folder, data = event(self.root, self.both())
        (folder / "clear" / "0.mp4").rename(folder / "play.mp4")
        data["video"] = {"file": "play.mp4", "offset_ms": 0}
        record, _ = thumbs.make(folder, data)
        self.assertEqual((record["shows"], record["from"]), ("subject", "play"))

    def test_no_picture_at_all(self):
        folder, data = event(self.root, self.both(), clip=False, first=False)
        with self.assertRaises(FileNotFoundError):
            thumbs.make(folder, data)
        self.assertFalse((folder / thumbs.FOLDER).exists())

    def test_the_first_picture_of_an_open_event(self):
        folder = self.root / NAME
        folder.mkdir()
        first = Image.new("RGB", (1536, 432), "#304050")
        first.save(folder / "thumb.jpg")
        record = thumbs.at_start(folder, first)
        self.assertEqual((record["shows"], record["from"]), ("wide", "thumb"))
        # The analysis of an event in which nothing moved keeps these pictures.
        data = {"id": NAME, "state": "empty", "thumbs": record}
        self.assertTrue(thumbs.current(folder, data))
        self.assertEqual(thumbs.make(folder, data), (record, False))


class Rows(unittest.TestCase):
    RECORD = {
        "v": "0123456789abcdef", "made": 1, "basis": "b", "shows": "subject", "subject": "sp", "label": "person",
        "why": "verdict", "moment": "face", "t": 1250, "from": "clear", "crop": [0.1, 0.2, 0.5, 0.9],
        "box": [0.4, 0.25, 0.6, 0.75], "wide_box": [0.2, 0.3, 0.3, 0.7],
        "sizes": {"subject": {"1": [320, 180, 14000], "2": [640, 360, 41000]},
                  "wide": {"1": [480, 135, 13000], "2": [960, 270, 38000]}},
        "ms": 1500, "at": "2026-12-25T09:00:00-08:00",
    }
    WIDE = {"v": "fedcba9876543210", "made": 1, "basis": "w", "shows": "wide", "from": "thumb",
            "sizes": {"wide": {"1": [480, 180, 20000], "2": [960, 360, 70000]}}, "ms": 40, "at": "x"}

    def test_a_row_carries_the_version_and_what_is_shown(self):
        self.assertEqual(
            thumbs.brief(self.RECORD),
            {"v": "0123456789abcdef", "shows": "subject", "wide": [480, 135], "subject": "sp", "label": "person",
             "why": "verdict", "box": [0.4, 0.25, 0.6, 0.75], "wide_box": [0.2, 0.3, 0.3, 0.7]},
        )
        self.assertEqual(thumbs.brief(self.WIDE), {"v": "fedcba9876543210", "shows": "wide", "wide": [480, 180]})
        for nothing in (None, {}, {"shows": "wide"}, "x"):
            self.assertIsNone(thumbs.brief(nothing))

    def test_the_list_row_of_an_event(self):
        data = {"id": NAME, "state": "analysed", "analysis": {"tracks": []}, "thumbs": dict(self.RECORD)}
        row = summary(data, True)
        self.assertEqual(row["thumbs"], thumbs.brief(self.RECORD))
        self.assertEqual(data["thumbs"], self.RECORD)  # the report keeps all of it
        self.assertNotIn("thumbs", summary({"id": NAME, "state": "recording"}, False))

    def test_what_a_request_gets(self):
        for stored in (self.RECORD, thumbs.brief(self.RECORD)):  # a report, and a list row
            self.assertEqual(thumbs.served(stored, "subject", 1), ("subject-1.jpg", '"0123456789abcdef-s1"'))
            self.assertEqual(thumbs.served(stored, "subject", 2), ("subject-2.jpg", '"0123456789abcdef-s2"'))
            self.assertEqual(thumbs.served(stored, "wide", 2), ("wide-2.jpg", '"0123456789abcdef-w2"'))
            self.assertIsNone(thumbs.served(stored, "wide", 3))
            self.assertIsNone(thumbs.served(stored, "face", 1))
        for stored in (self.WIDE, thumbs.brief(self.WIDE)):
            # No subject picture: the wide one answers, under its own ETag.
            self.assertEqual(thumbs.served(stored, "subject", 1), ("wide-1.jpg", '"fedcba9876543210-s1"'))
            self.assertEqual(thumbs.served(stored, "wide", 1), ("wide-1.jpg", '"fedcba9876543210-w1"'))
        self.assertIsNone(thumbs.served(None, "subject", 1))
        self.assertIsNone(thumbs.served({}, "wide", 1))

    def test_cached_for_good_only_under_its_own_version(self):
        self.assertEqual(thumbs.cache_control(self.RECORD, "0123456789abcdef"), thumbs.CACHE_FOREVER)
        self.assertIn("immutable", thumbs.CACHE_FOREVER)
        self.assertIn("max-age=31536000", thumbs.CACHE_FOREVER)
        for asked in ("", "fedcba9876543210", "0123"):
            self.assertEqual(thumbs.cache_control(self.RECORD, asked), thumbs.CACHE_CHECK)
        self.assertEqual(thumbs.cache_control(None, "x"), thumbs.CACHE_CHECK)
        self.assertIn("no-cache", thumbs.CACHE_CHECK)

    def test_if_none_match(self):
        etag = '"0123456789abcdef-s1"'
        for header in (etag, "W/" + etag, f'"other", {etag}', "*", f"  {etag}  "):
            self.assertTrue(thumbs.not_modified(header, etag), header)
        for header in (None, "", '"0123456789abcdef-s2"', "0123456789abcdef-s1"):
            self.assertFalse(thumbs.not_modified(header, etag), header)
        self.assertFalse(thumbs.not_modified(etag, ""))

    def test_the_version_follows_the_pictures(self):
        files = {"wide-1.jpg": b"a", "wide-2.jpg": b"b"}
        self.assertEqual(thumbs.token(files), thumbs.token(dict(reversed(files.items()))))
        self.assertNotEqual(thumbs.token(files), thumbs.token({**files, "wide-2.jpg": b"c"}))
        self.assertNotEqual(thumbs.token(files), thumbs.token({**files, "subject-1.jpg": b"a"}))
        self.assertRegex(thumbs.token(files), r"^[0-9a-f]{16}$")


async def get(app, path, query="", headers=()):
    """One GET against the worker's API, with no server and no client library."""
    sent = []
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": query.encode(), "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        "server": ("test", 80), "client": ("test", 1),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    found = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
    return sent[0]["status"], found, b"".join(m.get("body", b"") for m in sent[1:])


class Worker(unittest.IsolatedAsyncioTestCase):
    """The worker makes the pictures, keeps them current and serves them."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        for name, value in (("EVENTS", self.root / "events"), ("MEDIA", self.root), ("THUMBS_PAUSE_S", 0)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.state = live.State()

    def both(self, **more):
        return report(
            [track("p", "person", RED), track("c", "vehicle", GREEN)],
            [subject("sp", "person", "p"), subject("sc", "vehicle", "c")],
            **more,
        )

    def stored(self, folder):
        return json.loads((folder / "event.json").read_text())

    async def test_made_once_then_left_alone_then_made_for_another_subject(self):
        folder, _ = event(live.EVENTS, self.both())
        before = hashes(folder)
        self.assertEqual(await live.picture_event(self.state, NAME), "made")
        first = self.stored(folder)["thumbs"]
        self.assertEqual((first["shows"], first["subject"]), ("subject", "sp"))
        report_time = (folder / "event.json").stat().st_mtime_ns
        self.assertEqual(await live.picture_event(self.state, NAME), "unchanged")
        self.assertEqual(await live.picture_event(self.state, NAME, force=True), "unchanged")
        self.assertEqual((folder / "event.json").stat().st_mtime_ns, report_time)
        data = self.stored(folder)
        data["verdict"] = judged("sc")
        (folder / "event.json").write_text(json.dumps(data))
        self.assertEqual(await live.picture_event(self.state, NAME), "made")
        second = self.stored(folder)["thumbs"]
        self.assertEqual((second["subject"], second["why"]), ("sc", "verdict"))
        self.assertNotEqual(second["v"], first["v"])
        self.assertEqual(self.stored(folder)["verdict"], judged("sc"))
        self.assertEqual(hashes(folder), before)  # the video and the first picture are as they were
        self.assertIsNone(self.state.tagging)
        self.assertEqual(self.state.counts["thumbs_made"], 2)

    async def test_results_for_events_that_cannot_be_pictured(self):
        self.assertEqual(await live.picture_event(self.state, NAME), "missing")
        folder, _ = event(live.EVENTS, self.both(), clip=False, first=False)
        self.assertEqual(await live.picture_event(self.state, NAME), "no_picture")
        self.assertNotIn("thumbs", self.stored(folder))
        data = self.stored(folder)
        data["state"] = "recorded"
        (folder / "event.json").write_text(json.dumps(data))
        self.assertEqual(await live.picture_event(self.state, NAME), "busy")
        self.state.job = NAME  # being analysed
        self.assertEqual(await live.picture_event(self.state, NAME), "busy")

    async def test_a_verdict_is_followed_by_its_pictures(self):
        folder, _ = event(live.EVENTS, self.both())
        with mock.patch.object(live, "_judge", mock.AsyncMock(return_value="judged")):
            self.assertEqual(await live.judge_event(self.state, NAME), "judged")
        self.assertEqual(self.stored(folder)["thumbs"]["subject"], "sp")
        # A failure to draw never costs the verdict its result.
        with mock.patch.object(live, "_judge", mock.AsyncMock(return_value="ruled")), \
                mock.patch.object(live, "picture_event", mock.AsyncMock(side_effect=RuntimeError("x"))):
            self.assertEqual(await live.judge_event(self.state, NAME), "ruled")
        # An event that could not be judged is not drawn either.
        with mock.patch.object(live, "_judge", mock.AsyncMock(return_value="unavailable")), \
                mock.patch.object(live, "picture_event", mock.AsyncMock()) as drawn:
            self.assertEqual(await live.judge_event(self.state, NAME), "unavailable")
            drawn.assert_not_awaited()

    async def test_the_job_can_be_run_again(self):
        folder, _ = event(live.EVENTS, self.both())
        other = "20261224-090000-front"
        event(live.EVENTS, {"id": other, "camera": "front", "state": "empty"}, clip=False)
        gone = "20261224-100000-front"
        for expected in ({"made": 2, "missing": 1}, {"unchanged": 2, "missing": 1}):
            self.state.picturing = {"running": True, "total": 3, "done": 0}
            await live.picture_many(self.state, [NAME, other, gone], False)
            info = self.state.picturing
            self.assertFalse(info["running"])
            self.assertEqual(info["done"], 3)
            self.assertEqual({k: info[k] for k in expected}, expected)
        self.assertEqual(self.stored(live.EVENTS / other)["thumbs"]["shows"], "wide")

    async def test_an_event_on_the_share_keeps_its_pictures_and_its_row_says_so(self):
        with tempfile.TemporaryDirectory(dir=SHM) as shm, mock.patch.object(Archive, "mounted", lambda self: True), \
                mock.patch.object(Archive, "on_share", lambda self, path: True):
            (Path(shm) / "share").mkdir()
            share = self.state.share = Archive(Path(shm) / "share", self.root / "archived", 10**12, lambda *a: None)
            share.down = False
            folder, _ = event(live.EVENTS, self.both())
            self.assertEqual(await live.picture_event(self.state, NAME), "made")
            local = self.stored(folder)["thumbs"]
            share.store(folder)  # the pictures move with the event
            self.assertFalse(folder.exists())
            moved = share.events / NAME / thumbs.FOLDER
            self.assertEqual(sorted(p.name for p in moved.iterdir()),
                             ["subject-1.jpg", "subject-2.jpg", "wide-1.jpg", "wide-2.jpg"])
            self.assertEqual(share.row(NAME)["thumbs"], thumbs.brief(local))
            self.assertEqual(await live.picture_event(self.state, NAME), "unchanged")
            # Judged again on the share: new pictures there and a new row here.
            path = share.events / NAME / "event.json"
            data = json.loads(path.read_text())
            data["verdict"] = judged("sc")
            path.write_text(json.dumps(data))
            before = hashes(share.events / NAME)
            self.assertEqual(await live.picture_event(self.state, NAME), "made")
            self.assertEqual(share.row(NAME)["thumbs"]["subject"], "sc")
            self.assertNotEqual(share.row(NAME)["thumbs"]["v"], local["v"])
            self.assertEqual(hashes(share.events / NAME), before)
            # A share that is away is skipped and nothing is written.
            share.down = True
            data["verdict"] = judged("sp")
            path.write_text(json.dumps(data))
            self.assertEqual(await live.picture_event(self.state, NAME), "unavailable")
            self.assertEqual(share.row(NAME)["thumbs"]["subject"], "sc")

    async def test_serving_versions_and_304(self):
        folder, _ = event(live.EVENTS, self.both())
        app = live.build_app(self.state)
        url = f"/events/{NAME}/thumb.jpg"
        # Before the small pictures exist every request gets the first picture.
        status, headers, first = await get(app, url, "kind=subject")
        self.assertEqual((status, headers["content-type"], first), (200, "image/jpeg", (folder / "thumb.jpg").read_bytes()))
        self.assertEqual(headers["cache-control"], thumbs.CACHE_CHECK)
        status, again, body = await get(app, url, "kind=subject", [("If-None-Match", headers["etag"])])
        self.assertEqual((status, body, again["etag"]), (304, b"", headers["etag"]))

        self.assertEqual(await live.picture_event(self.state, NAME), "made")
        record = self.stored(folder)["thumbs"]
        v = record["v"]
        seen = {}
        for kind, size in (("subject", 1), ("subject", 2), ("wide", 1), ("wide", 2)):
            status, headers, body = await get(app, url, f"kind={kind}&size={size}&v={v}")
            self.assertEqual((status, headers["content-type"]), (200, "image/jpeg"))
            self.assertEqual(body, (folder / thumbs.FOLDER / f"{kind}-{size}.jpg").read_bytes())
            self.assertEqual(headers["cache-control"], thumbs.CACHE_FOREVER)
            self.assertEqual(headers["etag"], f'"{v}-{kind[0]}{size}"')
            self.assertEqual(len(body), record["sizes"][kind][str(size)][2])
            seen[kind, size] = headers["etag"]
            status, headers, body = await get(app, url, f"kind={kind}&size={size}&v={v}", [("If-None-Match", seen[kind, size])])
            self.assertEqual((status, body), (304, b""))
            self.assertEqual((headers["etag"], headers["cache-control"]), (seen[kind, size], thumbs.CACHE_FOREVER))
        self.assertEqual(len(set(seen.values())), 4)
        # `size` defaults to 1. Without the version the picture must be checked each time.
        status, headers, body = await get(app, url, "kind=subject")
        self.assertEqual((status, headers["cache-control"], headers["etag"]), (200, thumbs.CACHE_CHECK, seen["subject", 1]))
        # A version from before is not cached under its old address.
        status, headers, _ = await get(app, url, "kind=subject&v=0000000000000000")
        self.assertEqual((status, headers["cache-control"]), (200, thumbs.CACHE_CHECK))
        # Without `kind` the first picture is served as before, now with an ETag.
        status, headers, body = await get(app, url)
        self.assertEqual((status, body), (200, first))
        self.assertNotIn(headers["etag"], seen.values())
        self.assertEqual((await get(app, url, "", [("If-None-Match", headers["etag"])]))[0], 304)
        for query in ("kind=face", "kind=subject&size=3", "kind=wide&size=0", "size=x"):
            self.assertEqual((await get(app, url, query))[0], 422, query)
        self.assertEqual((await get(app, "/events/20261224-000000-nowhere/thumb.jpg", "kind=wide"))[0], 404)
        self.assertEqual((await get(app, "/events/nonsense/thumb.jpg", "kind=wide"))[0], 404)

        # The verdict moves to the car: a new version, and the old ETag no longer matches.
        data = self.stored(folder)
        data["verdict"] = judged("sc")
        (folder / "event.json").write_text(json.dumps(data))
        self.assertEqual(await live.picture_event(self.state, NAME), "made")
        status, headers, body = await get(app, url, f"kind=subject&v={v}", [("If-None-Match", seen["subject", 1])])
        self.assertEqual((status, headers["cache-control"]), (200, thumbs.CACHE_CHECK))
        self.assertNotEqual(headers["etag"], seen["subject", 1])
        self.assertEqual(body, (folder / thumbs.FOLDER / "subject-1.jpg").read_bytes())
        rows = (await get(app, "/events"))[2]
        row = json.loads(rows)[0]["thumbs"]
        self.assertEqual((row["subject"], row["label"], row["shows"]), ("sc", "vehicle", "subject"))
        self.assertEqual(headers["etag"], f'"{row["v"]}-s1"')

    async def test_an_event_with_nothing_moving_answers_subject_with_its_wide_picture(self):
        folder, _ = event(live.EVENTS, {"id": NAME, "camera": "front", "state": "empty"}, clip=False)
        self.assertEqual(await live.picture_event(self.state, NAME), "made")
        app = live.build_app(self.state)
        url = f"/events/{NAME}/thumb.jpg"
        wide = (folder / thumbs.FOLDER / "wide-1.jpg").read_bytes()
        status, headers, body = await get(app, url, "kind=subject")
        self.assertEqual((status, body), (200, wide))
        self.assertEqual((await get(app, url, "kind=wide"))[2], wide)
        self.assertLess(len(wide), len((folder / "thumb.jpg").read_bytes()) + 1)
        row = json.loads((await get(app, "/events"))[2])[0]
        self.assertEqual(row["thumbs"], {"v": row["thumbs"]["v"], "shows": "wide", "wide": [480, 135]})

    async def test_an_archived_event_answers_304_while_the_share_is_away(self):
        with tempfile.TemporaryDirectory(dir=SHM) as shm, mock.patch.object(Archive, "mounted", lambda self: True), \
                mock.patch.object(Archive, "on_share", lambda self, path: True):
            (Path(shm) / "share").mkdir()
            share = self.state.share = Archive(Path(shm) / "share", self.root / "archived", 10**12, lambda *a: None)
            share.down = False
            folder, _ = event(live.EVENTS, self.both())
            self.assertEqual(await live.picture_event(self.state, NAME), "made")
            share.store(folder)
            app = live.build_app(self.state)
            url = f"/events/{NAME}/thumb.jpg"
            v = share.row(NAME)["thumbs"]["v"]
            status, headers, body = await get(app, url, f"kind=subject&size=2&v={v}")
            self.assertEqual((status, headers["cache-control"]), (200, thumbs.CACHE_FOREVER))
            self.assertEqual(body, (share.events / NAME / thumbs.FOLDER / "subject-2.jpg").read_bytes())
            share.down = True
            away = await get(app, url, f"kind=subject&size=2&v={v}", [("If-None-Match", headers["etag"])])
            self.assertEqual(away[0], 304)
            self.assertEqual((await get(app, url, f"kind=subject&size=2&v={v}"))[0], 503)
            self.assertEqual((await get(app, url))[0], 503)

    async def test_the_live_picture_answers_304_until_there_is_a_new_one(self):
        cam = mock.Mock()
        cam.latest = (64, 32, bytes(64 * 32 * 3), [], 1766600000.0)
        self.state.cams = {"front": cam}
        app = live.build_app(self.state)
        status, headers, body = await get(app, "/live.jpg")
        self.assertEqual((status, headers["cache-control"]), (200, "no-store"))
        self.assertTrue(body.startswith(b"\xff\xd8"))
        status, again, body = await get(app, "/live.jpg", "", [("If-None-Match", headers["etag"])])
        self.assertEqual((status, body, again["etag"]), (304, b"", headers["etag"]))
        self.assertIn("x-frame-age-ms", again)
        # The picture without boxes is another picture.
        self.assertEqual((await get(app, "/live.jpg", "boxes=false", [("If-None-Match", headers["etag"])]))[0], 200)
        cam.latest = (64, 32, bytes(64 * 32 * 3), [], 1766600001.0)
        self.assertEqual((await get(app, "/live.jpg", "", [("If-None-Match", headers["etag"])]))[0], 200)


class Opening(unittest.TestCase):
    def test_an_event_has_small_pictures_from_its_first_second(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(live, "EVENTS", Path(tmp) / "events"), \
                mock.patch.object(live.Event, "record", lambda self: None):
            import time
            from datetime import datetime, timezone

            cam = mock.Mock()
            cam.id, cam.pre_ms = "front", 30000
            cam.latest = (96, 27, bytes([40, 80, 120]) * (96 * 27), [], time.time())
            opened = live.Event(cam, 100000, datetime(2026, 12, 24, 16, 24, 42, tzinfo=timezone.utc), "sensors")
            folder = opened.dir
            self.assertTrue((folder / "thumb.jpg").is_file())
            self.assertEqual(sorted(p.name for p in (folder / thumbs.FOLDER).iterdir()), ["wide-1.jpg", "wide-2.jpg"])
            data = json.loads((folder / "event.json").read_text())
            self.assertEqual((data["state"], data["thumbs"]["shows"], data["thumbs"]["from"]), ("recording", "wide", "thumb"))
            self.assertEqual(summary(data, False)["thumbs"]["v"], data["thumbs"]["v"])
            # A later save of the open event keeps them.
            opened.save("recording")
            self.assertEqual(json.loads((folder / "event.json").read_text())["thumbs"], data["thumbs"])
            # No first picture, no small pictures.
            cam.latest = None
            bare = live.Event(cam, 100000, datetime(2026, 12, 24, 16, 30, 0, tzinfo=timezone.utc), "sensors")
            self.assertNotIn("thumbs", json.loads((bare.dir / "event.json").read_text()))
            self.assertFalse((bare.dir / thumbs.FOLDER).exists())


if __name__ == "__main__":
    unittest.main()
