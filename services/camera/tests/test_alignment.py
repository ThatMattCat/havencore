"""Offline paired timing, decoder coverage and anonymous report checks."""

import asyncio
import json
import subprocess
import sys
import tempfile
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from test_ingest import sample, stream
from test_ring import packet

from haven_camera.ingest import Buffer, Limits, Supervisor
from haven_camera.video import RingLimits, Timestamp, Timing

EXTRAS = all(find_spec(name) for name in ("av", "PIL", "lap", "numpy"))
if EXTRAS:
    import numpy as np

    from haven_camera import alignment_benchmark as bench
    from haven_camera import alignment_fixture as fixture
    from haven_camera.decoder import _rgb
    from haven_camera.domain import Detection
    from haven_camera.face_views import extract
    from haven_camera.faces import FaceSelector, _Sample
    from haven_camera.masking import Mask
    from haven_camera.video import Picture


class Planning(unittest.TestCase):
    def test_plan_includes_both_errors_and_age_even_with_packet_jitter(self):
        low = stream().model_copy(
            update={"timing": Timing(delay_ms=0, uncertainty_ms=9)}
        )
        high = stream(role="main").model_copy(
            update={
                "timing": Timing(delay_ms=0, uncertainty_ms=9),
                "ring": RingLimits(seconds=2, bytes=1024, packet_jitter_ms=75),
            }
        )
        source = Supervisor([low, high])
        sub = source.buffers[low.key] = Buffer(low, Limits(), 0)
        main = source.buffers[high.key] = Buffer(high, Limits(), 0)
        main.push(packet(100), 100)
        sub.push(sample(160), 160)
        frame = sub.take(160)
        with patch("haven_camera.ingest._now", return_value=160):
            self.assertEqual(source.aligned_time(frame), 100)
            target, plan = source.aligned_plan(frame, (2, 1))
            self.assertEqual(target, main.ring._packet(1).timestamp())
            self.assertEqual(plan, [(1, True)])
            with self.assertRaisesRegex(ValueError, "geometry"):
                source.aligned_plan(frame, (4, 2))
            for err in (11, None):
                self.assertIsNone(
                    source.aligned_time(replace(frame, uncertainty_ms=err))
                )
            main.reset("disconnected", 160)
            self.assertIsNone(source.aligned_time(frame))
            sub.reset("disconnected", 160)
            self.assertFalse(source.current(frame))


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class Measurements(unittest.TestCase):
    def test_independent_clocks_static_ambiguity_holes_and_drift(self):
        main = [(40 + t, t / 5) for t in range(0, 451, 50)]
        sub = [(t, t / 5) for t in range(0, 401, 100)]
        result = bench.estimate(sub, main)
        self.assertEqual(result["main_minus_sub_ms"], 40)
        delayed = [(t + i * 10, x) for i, (t, x) in enumerate(main)]
        later = bench.estimate(sub, delayed)
        self.assertGreater(later["main_minus_sub_ms"], 40)
        self.assertGreater(later["uncertainty_ms"], result["uncertainty_ms"])
        self.assertIsNone(bench.estimate([(t, 20) for t, _ in sub], main))
        self.assertIsNone(bench.estimate(sub, [*main, (540, 20)]))
        self.assertIsNone(bench.estimate(sub, main[::2]))
        self.assertIsNone(bench.estimate(sub[:2], main))
        row = np.zeros(1000)
        row[100:123] = 255
        self.assertEqual(fixture.marker(row), 111.5)
        row[200:223] = 255
        self.assertIsNone(fixture.marker(row))

    def test_equal_aspect_ratio_is_insufficient(self):
        plane = fixture.PLANE.model_copy(update={"sub": (768, 216)})
        with self.assertRaisesRegex(ValueError, "common view"):
            bench.timing({}, plane)
        with self.assertRaisesRegex(ValueError, "common view"):
            asyncio.run(bench.trial({}, plane, bench.SharedSelector))

    def test_shared_prefix_retains_only_selected_targets_in_decode_order(self):
        plane = fixture.PLANE
        low = stream(plane.camera).model_copy(
            update={"timing": Timing(delay_ms=0, uncertainty_ms=0), "detect_fps": 10}
        )
        high = stream(plane.camera, "main").model_copy(
            update={
                "timing": low.timing,
                "ring": RingLimits(seconds=2, bytes=1024),
            }
        )
        source = Supervisor([low, high])
        sub = source.buffers[low.key] = Buffer(low, Limits(), 0)
        main = source.buffers[high.key] = Buffer(high, Limits(), 0)
        key = object()
        samples = []
        for tick in range(0, 301, 50):
            item = packet(tick, key=tick == 0, duration=50)
            header = item.header.model_copy(
                update={"width": plane.main[0], "height": plane.main[1]}
            )
            main.push(replace(item, header=header), tick)
            if tick and tick % 100 == 0:
                sub.push(sample(tick), tick)
                samples.append(SimpleNamespace(sub=sub.take(tick), regions={key: None}))

        selector = bench.SharedSelector(plane, source, bench.Meter())
        selector._live[key] = None
        selector._pending.extend(samples)
        with (
            patch("haven_camera.ingest._now", return_value=300),
            patch("haven_camera.ingest.decode") as decode,
        ):
            asyncio.run(selector._collect(0, 0))
        decode.assert_awaited_once()
        self.assertEqual(
            decode.await_args.args[2],
            [(i, i in (3, 5, 7)) for i in range(1, 8)],
        )
        self.assertEqual(selector.counts["stale"], 3)

    def test_owned_code_mask_and_duplicate_delivery(self):
        plane = fixture.PLANE
        width, height = plane.main
        mask = Mask(fixture.MASKS)

        def crop(t):
            frame = fixture._paint(plane.main, t, "main")
            data = mask.apply(_rgb(frame, width * height * 3), width, height)
            image = Picture(
                ("panorama", "main"),
                1,
                1,
                t,
                None,
                None,
                1,
                object(),
                width,
                height,
                data,
            )
            x = 0.55 + t / 5000
            person = Detection("person", 1, (x - 0.0375, 0.25, x + 0.0375, 0.8))
            return extract(image, *plane.region(person))

        clear = crop(420)
        self.assertEqual(fixture.read_marker(clear), 8)
        self.assertIsNone(fixture.read_marker(replace(clear, owner=(0, 0, 10, 10))))
        hidden = crop(670)
        self.assertIsNone(fixture.read_marker(hidden))
        meter = bench.Meter()
        meter.expected = {id(clear): (8, 5, 0), id(hidden): (13, 7, 0)}
        asyncio.run(meter.match("private-canary", (clear, hidden, clear)))
        self.assertEqual(meter.codes, {8})
        self.assertEqual(meter.covered, {5})
        self.assertEqual(meter.unusable, 1)
        self.assertNotIn(clear, vars(meter).values())
        meter.expected[id(clear)] = (9, 6, 0)
        asyncio.run(meter.match("private-canary", (clear,)))
        self.assertEqual(meter.mismatches, 1)
        self.assertEqual(meter.covered, {5})

    def test_one_crop_per_distinct_live_region_per_main_frame(self):
        plane = fixture.PLANE
        selector = FaceSelector(plane, None, bench.Meter())
        selector._live = dict.fromkeys(("first", "second", "waiting"))
        left, right, extra = (0, 1, 2, 4), (4, 1, 8, 4), (9, 1, 10, 4)
        first = SimpleNamespace(
            regions={
                "first": (left, None),
                "second": (right, None),
                "exited": (extra, None),
                "waiting": (extra, None),
            }
        )
        second = SimpleNamespace(regions={"second": (right, None)})
        stamp = Timestamp(("panorama", "main"), 1, 2, 100, None, None, 0, object())
        requests = selector._regions(
            {stamp: [first, second]}, {"first": [], "second": [], "exited": []}
        )
        self.assertEqual(requests, {2: (left, right)})

    def test_first_view_prefers_short_prefix_for_each_person_then_all_views(self):
        selector = FaceSelector(fixture.PLANE, None, bench.Meter())
        selector._live = {"first": None, "second": object()}
        batches = {"first": [], "second": []}
        candidates = [
            (_Sample(None, {"first": 1, "second": 2}), 300, [1, 2, 3]),
            (_Sample(None, {"second": 3}), 200, [1]),
            (_Sample(None, {"second": 4}), 100, [1]),
        ]
        selected = selector._select(candidates, batches)
        self.assertEqual(
            [(s.regions, t) for s, t, _ in selected],
            [({"second": 3}, 200), ({"first": 1}, 300)],
        )
        self.assertEqual(selector.counts["superseded"], 1)
        selector._live["first"] = object()
        self.assertEqual(selector._select(candidates, batches), candidates)

    def test_generated_hevc_main_keeps_key_spacing_and_dimensions(self):
        import av

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "generated.mkv"
            fixture.generate(path, "main", (512, 144), hevc=True)
            with av.open(str(path), "r") as reader:
                video = reader.streams.video[0]
                self.assertEqual(video.codec_context.name, "hevc")
                self.assertEqual((video.width, video.height), (512, 144))
                keys = [
                    i for i, frame in enumerate(reader.decode(video)) if frame.key_frame
                ]
                self.assertEqual(keys, list(range(0, 80, 10)))

    def test_full_reference_cli_bounded_local_and_anonymous(self):
        with tempfile.TemporaryDirectory() as tmp:

            def cli(*args):
                return subprocess.run(
                    [
                        sys.executable,
                        "-B",
                        "-m",
                        "haven_camera.kit",
                        "alignment",
                        *args,
                    ],
                    env={
                        "OPENBLAS_NUM_THREADS": "1",
                        "TMPDIR": tmp,
                        "HAVEN_CAMERA_SETTINGS_DSN": "private-canary",
                    },
                    capture_output=True,
                    text=True,
                    timeout=65,
                    check=False,
                )

            refused = cli("--endpoints", "private-canary")
            self.assertEqual(refused.returncode, 2)
            self.assertNotIn("private-canary", refused.stdout + refused.stderr)
            run = cli()
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertEqual(list(Path(tmp).iterdir()), [])

        for value in (
            "private-canary",
            tmp,
            "rtsp:",
            '"panorama"',
            '"rgb"',
            '"box"',
            '"track_id"',
            '"person_id"',
            ".mkv",
        ):
            self.assertNotIn(value, run.stdout + run.stderr)
        report = json.loads(run.stdout)
        self.assertTrue(report["synthetic"])
        results = report["results"]
        self.assertEqual(results["main_codec"], "h264")
        self.assertEqual(
            (results["alignment_ms"], results["batch_deadline_ms"]), (80, 750)
        )
        self.assertEqual(results["sub"], [1536, 432])
        self.assertEqual(results["main"], [7680, 2160])
        first, second, pause, drift = [r["estimate"] for r in results["timing"]]
        for result in (first, second):
            self.assertLessEqual(
                abs(result["main_minus_sub_ms"] - 40), result["uncertainty_ms"]
            )
            self.assertLess(result["uncertainty_ms"], 25)
        self.assertIsNone(pause)
        self.assertGreater(drift["main_minus_sub_ms"], 80)
        self.assertGreater(drift["uncertainty_ms"], first["uncertainty_ms"])
        measured = report["measurements"]
        self.assertGreater(measured["largest_child_peak_rss_bytes"], 0)
        self.assertGreater(measured["process"]["peak_rss_bytes"], 0)
        for name in ("selector", "shared", "latest", "cropped", "prepared", "first"):
            with self.subTest(strategy=name):
                row = measured[name]
                self.assertEqual(row["epochs"], [2, 2])
                self.assertEqual((row["packet_gaps"], row["missing_key"]), (1, 6))
                self.assertGreater(row["split_focus"], 0)
                self.assertGreater(row["competing_matches"], 0)
                self.assertGreaterEqual(row["eligible_tracks"], 3)
                self.assertLessEqual(row["crop_ms"]["samples"], row["aligned"])
                self.assertEqual(row["decode_errors"], 0)
                self.assertGreater(row["batch_ms"]["samples"], 0)
                self.assertLessEqual(row["batch_ms"]["p50"], row["batch_ms"]["p95"])
                self.assertGreater(row["aligned"] + row["timeouts"], 0)
                self.assertLessEqual(row["unique_usable_crops"], row["aligned"])
                self.assertEqual(
                    row["arrival_to_crop_ms"]["samples"], row["unique_usable_crops"]
                )
                if name in ("cropped", "prepared", "first"):
                    self.assertGreater(row["received_rgb_bytes"], 0)
                    self.assertLess(
                        row["received_rgb_bytes"], row["full_picture_rgb_bytes"] // 20
                    )
                else:
                    self.assertEqual(
                        row["received_rgb_bytes"], row["full_picture_rgb_bytes"]
                    )
                views = row["useful_views_per_track"]
                self.assertEqual(len(views), row["eligible_tracks"])
                self.assertEqual(views.count(0), row["tracks_without_crop"])
                self.assertEqual(sum(views), row["unique_usable_crops"])
