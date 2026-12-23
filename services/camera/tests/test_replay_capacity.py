"""Accounting and admission checks for paced comparisons without weights."""

import asyncio
import io
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stderr
from dataclasses import replace
from hashlib import sha256
from importlib.util import find_spec
from io import BytesIO
from pathlib import Path
from threading import Event
from unittest.mock import AsyncMock, Mock, patch

EXTRAS = all(find_spec(name) for name in ("av", "lap", "numpy", "onnxruntime", "PIL"))
if EXTRAS:
    import overlap
    from coral_replay import SharedUSB
    from PIL import Image
    from replay_capacity import (
        MASKS,
        PLANE,
        ReadyWalk,
        Replay,
        Score,
        TrialPool,
        Usage,
        compare,
        timing,
        trial,
    )
    from replay_profile import OverlapProfile, account
    from replay_worker import (
        BANDS,
        BandedRGB,
        Lookahead,
        experiment,
        frame_codec,
        worker_env,
    )
    from test_detection import Recorded
    from test_ingest import stream
    from test_ring import packet

    from haven_camera import unpack
    from haven_camera.benchmark import camera
    from haven_camera.clear_replay import Chunk
    from haven_camera.coral import CoverageGap
    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.ingest import Buffer, Limits, Supervisor, _now
    from haven_camera.masking import Mask
    from haven_camera.settings import Region
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, START, box
    from haven_camera.video import RingLimits, Timestamp


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class CapacityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stamp = Timestamp(("test", "sub"), 1, 1, 0, START, START, 1, object())

    def test_overlap_rejects_implicit_or_incomplete_usb_before_fixtures(self):
        for options in (
            ["--usb"],
            ["--coral-model", "unused", "--coral-python", "unused"],
            ["--usb", "--coral-python", "unused"],
        ):
            with (
                patch("sys.argv", ["overlap", "--cpu-model", "unused", *options]),
                patch.object(
                    overlap, "ProcessPoolExecutor", side_effect=AssertionError
                ),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as error,
            ):
                overlap.main()
            self.assertEqual(error.exception.code, 2)

    async def test_hardware_comparison_keeps_four_monitored_cases_and_no_simulation(
        self,
    ):
        args = Mock(usb=True, case="sustained")
        scene = object()
        with (
            patch.object(overlap, "Simulated", side_effect=AssertionError),
            patch.object(overlap, "measure", return_value={}) as run,
            patch("builtins.print") as output,
        ):
            await overlap.compare(args, {"sustained": scene})
        self.assertEqual(output.call_count, 4)
        self.assertEqual(
            [call.args for call in run.await_args_list],
            [
                (args, scene, n, mode, True, None)
                for n in (1, 3)
                for mode in ("cpu", "usb")
            ],
        )

    def test_overlap_keeps_unconfirmed_passes_out_of_latency(self):
        score = {
            "samples": 3,
            "extra": {},
            "passes": {
                "outbound_0": {"visible": 2, "confirmed": 1},
                "return_0": {"visible": 1, "confirmed": 0},
            },
            "moving_bicycle": {"bicycle_0": {"visible": 1, "confirmed": 0}},
            "first_ms": {"outbound_0": 135, "bicycle_0": 900},
        }
        row = overlap.coverage(score)
        self.assertEqual(row["person_ms"]["samples"], 1)
        self.assertEqual(row["person_ms"]["p100"], 135)
        self.assertEqual(row["missed_passes"], ["return_0", "bicycle_0"])
        self.assertIsNone(overlap.coverage(None))

    async def test_usb_comparison_serializes_whole_scans_and_counts_by_role(self):
        detector = Recorded()
        submitted = []

        async def detect(image, deadline):
            submitted.append((image, deadline))
            await asyncio.sleep(0)
            return ()

        detector.detect = detect
        usb = SharedUSB(detector)
        main = replace(self.stamp, stream=("test", "main"))
        first, second = await asyncio.gather(
            usb.detect_frame(main, ("wide", "close"), lambda: True, 10),
            usb.detect_frame(self.stamp, ("live",), lambda: True, 11),
        )
        self.assertEqual(submitted, [("wide", 10), ("close", 10), ("live", 11)])
        self.assertEqual(usb.calls, {"main": 2, "sub": 1})
        self.assertEqual(first.producer, detector.manifest)
        self.assertEqual(second.producer, detector.manifest)

    async def test_usb_comparison_never_counts_partial_or_stale_work(self):
        detector = Recorded()
        detector.detect = AsyncMock(side_effect=[(), asyncio.TimeoutError])
        usb = SharedUSB(detector)
        with self.assertRaises(asyncio.TimeoutError):
            await usb.detect_frame(self.stamp, ("one", "two"), lambda: True, 10)
        with self.assertRaises(StaleFrame):
            await usb.detect_frame(self.stamp, ("stale",), lambda: False, 11)
        self.assertFalse(usb.calls)
        self.assertEqual(detector.detect.await_count, 2)

    def test_frame_threads_are_separate_and_keep_decoder_guards(self):
        for codec in ("hevc", "h264"):
            header = Mock(codec=codec, width=7680, height=2160)
            normal = unpack._codec(header, b"parameters")
            candidate = frame_codec(header, b"parameters")
            self.assertEqual(normal.thread_count, 1)
            self.assertEqual(candidate.thread_count, 4)
            self.assertEqual(candidate.thread_type.name, "FRAME")
            self.assertEqual(candidate.options, normal.options)
            self.assertEqual(candidate.extradata, normal.extradata)

    async def test_heap_policy_requires_bands_and_only_changes_child_environment(self):
        with self.assertRaisesRegex(ValueError, "banded resize"):
            async with experiment(True, heap=True):
                self.fail("unexpected child")
        with patch.dict(os.environ, {"PYTHONPATH": "tests", "OTHER": "ignored"}):
            control = {"PYTHONPATH": "tests", "OPENBLAS_NUM_THREADS": "1"}
            self.assertEqual(worker_env(), control)
            with patch("haven_camera.clear_worker.HEAP_SUPPORTED", True):
                self.assertEqual(
                    worker_env(True),
                    dict(
                        control,
                        MALLOC_MMAP_THRESHOLD_="67108864",
                        MALLOC_TRIM_THRESHOLD_="67108864",
                    ),
                )
            with (
                patch("haven_camera.clear_worker.HEAP_SUPPORTED", False),
                self.assertRaisesRegex(ValueError, "glibc"),
            ):
                worker_env(True)
            self.assertEqual(worker_env(), control)

    def test_faults_and_cpu_include_only_recovery_and_keep_last_sample(self):
        usage = Usage(threaded=True, profile=False, bands=True, heap=True)
        usage.children = {41: "haven_camera.decoder", 42: "haven_camera.unpack"}

        def stat(pid):
            # A name containing parentheses and spaces still occupies one field.
            fields = {10: pid * 100, 14: pid * 2, 15: pid, 20: pid - 30, 24: 20}
            return f"{pid} (test) child) S " + " ".join(
                str(fields.get(i, 0)) for i in range(4, 25)
            )

        with patch.object(
            Path, "read_text", side_effect=[stat(40), stat(41), stat(42)]
        ):
            usage.sample()
        usage.children.clear()
        with patch.object(Path, "read_text", return_value=stat(40)):
            usage.sample()
        self.assertEqual(usage.cpu, {42: (4200, 84, 42)})
        self.assertEqual(usage.peak, 60)
        self.assertEqual(usage.parent_threads, 10)

    def test_bands_keep_native_and_preview_mask_edges_across_every_join(self):
        import av
        import numpy as np

        # A diagonal exclusion crosses all three joins and cuts through the
        # 5 x 5 filter cells. The full-size crop must retain its native edge.
        masks = (Region(polygon=[[0, 0], [0.12, 0], [0.88, 1], [0, 1]]),)
        raw = np.random.default_rng(17).integers(1, 256, (80, 160, 3), dtype=np.uint8)
        native = Mask(masks).apply(raw.tobytes(), 160, 80)
        masked = unpack._masked

        def exchange():
            out = BytesIO()
            unpack._preview(
                BytesIO(b"[3, [[0, 0, 160, 80]]]\n"),
                out,
                3,
                av.VideoFrame.from_ndarray(raw),
                Mask(masks),
                Mask(masks),
                (32, 16),
            )
            out.seek(0)
            self.assertEqual(out.readline(), b"[3, [32, 16]]\n")
            small = out.read(32 * 16 * 3)
            self.assertEqual(Mask(masks).apply(small, 32, 16), small)
            self.assertTrue(any(small))
            self.assertEqual(out.readline(), b"[3, [[0, 0, 160, 80]]]\n")
            self.assertEqual(out.read(), native)
            return small

        def bands(frame, mask):
            rgb = masked(frame, mask)
            self.assertEqual(bytes(rgb.planes[0]), native)
            return BandedRGB(rgb, pool)

        expected = exchange()
        with (
            ThreadPoolExecutor(max_workers=BANDS) as pool,
            patch.object(unpack, "_masked", bands),
        ):
            self.assertEqual(exchange(), expected)

    def test_bands_reject_partial_rows_padded_planes_and_fractional_grids(self):
        import av

        for source, target in (
            ((160, 80), (32, 10)),
            ((155, 80), (31, 16)),
            ((160, 80), (31, 16)),
            ((160, 80), (32, 12)),
        ):
            frame = av.VideoFrame(*source, "rgb24")
            with (
                self.subTest(source=source, target=target),
                self.assertRaises(ValueError),
            ):
                BandedRGB(frame, None).reformat(
                    *target, format="rgb24", interpolation="AREA"
                )

    def test_lookahead_overlaps_one_preparation_and_orders_coverage_by_picture(self):
        import av

        preparing, deciding = Event(), Event()
        replies = BytesIO(b"[8, [[0,0,1,1]]]\n[6, []]\n")
        source, output = Mock(), BytesIO()

        def decide(limit):
            self.assertTrue(preparing.wait(2))
            deciding.set()
            return replies.readline(limit)

        def prepare(value, *_):
            if value == 6:
                preparing.set()
                self.assertTrue(deciding.wait(2))
            rgb = av.VideoFrame(2, 2, "rgb24")
            plane = rgb.planes[0]
            plane.update(bytes([value]) * plane.buffer_size)
            return rgb, bytes([value]) * 3

        source.readline.side_effect = decide
        with ThreadPoolExecutor(1) as pool:
            pipeline = Lookahead(pool)
            pipeline.prepare = prepare
            for seq, size in ((8, (1, 1)), (7, None), (6, (1, 1)), (9, None)):
                pipeline.preview(source, output, seq, seq, None, None, size)
            source.readline.assert_called_once_with(4096)
            self.assertEqual(
                output.getvalue(),
                b"[8, [1, 1]]\n"
                + bytes([8]) * 3
                + b"[8, [[0, 0, 1, 1]]]\n"
                + bytes([8]) * 3
                + b"[7, null]\n",
            )
            pipeline.finish()
            self.assertTrue(
                output.getvalue().endswith(
                    b"[6, [1, 1]]\n" + bytes([6]) * 3 + b"[6, []]\n[9, null]\n"
                )
            )
            self.assertIsNone(pipeline.pending)
            self.assertIsNone(pipeline.skipped)

    def test_lookahead_refuses_crop_reply_for_next_picture(self):
        import av

        source, output = BytesIO(b"[2, [[0,0,1,1]]]\n"), BytesIO()
        mask = Mask(())
        with ThreadPoolExecutor(1) as pool:
            pipeline = Lookahead(pool)

            def submit(seq):
                pipeline.preview(
                    source,
                    output,
                    seq,
                    av.VideoFrame(2, 2, "rgb24"),
                    mask,
                    mask,
                    (1, 1),
                )

            submit(1)
            with self.assertRaisesRegex(RuntimeError, "unexpected preview reply"):
                submit(2)
        self.assertEqual(len(output.getvalue()), len(b"[1, [1, 1]]\n") + 3)

    def test_lookahead_releases_decoder_at_each_flush(self):
        pipeline = Lookahead(None)
        decoder = Mock()
        decoder.decode.side_effect = [[3], [4, 5]]
        with patch("haven_camera.clear_worker.frame_codec", return_value=decoder):
            codec = pipeline.codec(None, b"")
            self.assertEqual(list(codec.decode(b"packet")), [3])
            self.assertEqual(list(codec.decode(None)), [4, 5])
            self.assertIsNone(pipeline.decoder)
            pipeline.pending = object()
            with self.assertRaisesRegex(RuntimeError, "unflushed"):
                pipeline.codec(None, b"")

    async def test_thread_comparison_reuses_packets_and_runs_fluent_once(self):
        scene = object()
        with (
            patch("replay_capacity.CpuDetector"),
            patch("replay_capacity.trial", return_value={}) as run,
            patch("builtins.print"),
        ):
            await compare(
                Path("unused"),
                {"sustained": scene},
                "hevc",
                (1,),
                10,
                compare_threads=True,
            )
        self.assertEqual(
            [
                (c.args[2], c.args[6], c.args[7], c.kwargs["threaded"])
                for c in run.await_args_list
            ],
            [
                (scene, "fluent", 10, False),
                (scene, "replay", 10, False),
                (scene, "replay", 10, True),
            ],
        )

    async def test_combined_replay_keeps_real_recovery_and_both_walk_policies(self):
        model = Path("unused")
        scene = (model, model, [])
        args = model, None, scene, "sustained", "hevc"
        for n, mode, fps, kwargs in (
            (3, "replay", 10, {}),
            (1, "replay", 5, {}),
            (1, "replay", 10, {"samples": []}),
            (1, "scan", 10, {}),
        ):
            with self.assertRaisesRegex(ValueError, "one full"):
                await trial(*args, n, mode, fps, combined=True, **kwargs)

        with (
            patch("replay_capacity.CpuDetector"),
            patch("replay_capacity.trial", return_value={}) as run,
            patch("replay_capacity.ReadyWalk") as ready,
            patch("builtins.print"),
        ):
            await compare(model, {"sustained": scene}, "hevc", (1,), 10, combined=True)
        ready.assert_not_called()
        self.assertEqual(
            [(c.args[6], c.kwargs["combined"]) for c in run.await_args_list],
            [("fluent", False), ("replay", True), ("search", True)],
        )
        self.assertTrue(all(c.args[2] is scene for c in run.await_args_list))

    async def test_combined_profiles_pair_both_policies_on_identical_packets(self):
        model = Path("unused")
        scene = (model, model, [])
        with self.assertRaisesRegex(ValueError, "one full"):
            await trial(
                model,
                None,
                scene,
                "busy",
                "hevc",
                1,
                "replay",
                combined=True,
                profile=True,
            )
        for codec, order in (("hevc", (False, True)), ("h264", (True, False))):
            with (
                patch("replay_capacity.CpuDetector"),
                patch("replay_capacity.trial", return_value={}) as run,
                patch("builtins.print"),
            ):
                await compare(
                    model,
                    {"sustained": scene},
                    codec,
                    (1,),
                    10,
                    combined=True,
                    profile=True,
                )
            self.assertEqual(
                [(c.args[6], c.kwargs["profile"]) for c in run.await_args_list],
                [("fluent", False)]
                + [(mode, p) for mode in ("replay", "search") for p in order],
            )
            for call in run.await_args_list:
                self.assertIs(call.args[2], scene)
                self.assertEqual(call.kwargs["combined"], call.args[6] != "fluent")

    async def test_call_comparison_reverses_order_and_keeps_one_fluent_control(self):
        model = Path("unused")
        scene = (model, model, [])
        with self.assertRaisesRegex(ValueError, "require combined"):
            await trial(model, None, scene, "busy", "hevc", 1, "replay", parallel=True)
        for codec, order in (("hevc", (False, True)), ("h264", (True, False))):
            with (
                patch("replay_capacity.CpuDetector"),
                patch("replay_capacity.trial", return_value={}) as run,
                patch("builtins.print"),
            ):
                await compare(
                    model,
                    {"sustained": scene, "stall": scene},
                    codec,
                    (1,),
                    10,
                    combined=True,
                    compare_calls=True,
                )
            self.assertEqual(
                [(c.args[6], c.kwargs["parallel"]) for c in run.await_args_list],
                [("fluent", False)]
                + [(m, p) for m in ("replay", "search", "replay") for p in order],
            )
            for call in run.await_args_list:
                self.assertIs(call.args[2], scene)
                self.assertFalse(call.kwargs["profile"])
                self.assertEqual(call.kwargs["combined"], call.args[6] != "fluent")

    async def test_worker_comparison_keeps_parallel_calls_on_both_sides(self):
        model = Path("unused")
        scene = (model, model, [])
        for options in ({"parallel": False}, {"parallel": True, "profile": True}):
            with self.assertRaisesRegex(ValueError, "unprofiled parallel"):
                await trial(
                    model,
                    None,
                    scene,
                    "sustained",
                    "hevc",
                    1,
                    "search",
                    combined=True,
                    reuse=True,
                    **options,
                )
        for codec, order in (("hevc", (False, True)), ("h264", (True, False))):
            with (
                patch("replay_capacity.CpuDetector"),
                patch("replay_capacity.trial", return_value={}) as run,
                patch("builtins.print"),
            ):
                await compare(
                    model,
                    {"sustained": scene, "stall": scene},
                    codec,
                    (1,),
                    10,
                    combined=True,
                    compare_workers=True,
                )
            self.assertEqual(
                [(c.args[6], c.kwargs["reuse"]) for c in run.await_args_list],
                [("fluent", False)]
                + [(m, p) for m in ("replay", "search", "replay") for p in order],
            )
            for call in run.await_args_list:
                self.assertIs(call.args[2], scene)
                self.assertEqual(call.kwargs["combined"], call.args[6] != "fluent")
                self.assertEqual(call.kwargs["parallel"], call.kwargs["combined"])

    def test_combined_profile_counts_flush_overlap_only_once(self):
        # The second preview starts before the prior search returns. Its
        # decode, ready wait and part of its transfer are already covered.
        child = {
            "launch": 40,
            "ready": 100,
            "done": 395,
            "reaped": 410,
            "decode": [(10, 20), (148, 155)],
            "prepare": [(20, 40, 50), (55, 110, 175)],
            "wait": [(8, 30, 55), (6, 155, 180)],
        }
        choices = [(8, 160, 240), (6, 290, 370)]
        receipts = [(8, 250, 285), (6, 380, 385)]
        scans = [(170, 230), (300, 360)]
        searches = [(252, 282)]
        wall, work = account(child, choices, receipts, scans, searches)
        self.assertEqual(
            wall,
            {
                "startup": 60,
                "cleanup": 15,
                "decode": 10,
                "wait": 25,
                "preview_pipe": 10,
                "crop_pipe": 20,
                "choose": 40,
                "receive": 10,
                "scan": 120,
                "search": 30,
            },
        )
        self.assertEqual(
            work,
            {
                "first_wait": 25,
                "decode": 17,
                "native": 75,
                "resize": 75,
                "during_scan": 60,
            },
        )
        profile = OverlapProfile()
        profile.chunks.append((wall, work))
        self.assertEqual(profile.report({"complete": False}), [])
        (row,) = profile.report({"complete": True, "service_ms": [0.4]})
        self.assertAlmostEqual(sum(row["wall_ms"].values()), 0.4)
        self.assertEqual(row["wall_ms"]["other"], 0.06)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            profile.report({"complete": True, "service_ms": [0.3]})
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            account(child, choices, receipts[::-1], scans, searches)
        with self.assertRaisesRegex(ValueError, "incomplete"):
            account(child, choices, receipts, scans[:-1], searches)

    def test_dropped_passes_and_delayed_first_match_count_from_visibility(self):
        target = box(0.5)
        scores = Score([{"outbound": target}] * 3 + [{}, {"return": target}])
        tracker = Tracker("test")
        with patch("replay_capacity._now", return_value=320):
            for i in (1, 2):
                stamp = replace(self.stamp, sequence=i + 1, observed_ms=100 * i)
                scores.add(
                    tracker.update(Scan(stamp, PRODUCER, "motion", 1, (target,))), 0
                )
        report = scores.report()
        self.assertEqual(report["first_ms"], {"outbound": 320})
        self.assertEqual(report["passes"]["outbound"]["first_ms"], 200)
        self.assertEqual(report["passes"]["outbound"]["skipped"], 1)
        self.assertEqual(report["passes"]["return"]["confirmed"], 0)
        self.assertEqual(report["passes"]["return"]["visible"], 1)
        self.assertEqual(scores.last, 200)
        self.assertEqual(report["first_track_ms"], 320)

    def test_parked_bicycle_matches_cannot_hide_a_missed_moving_pass(self):
        target = box(0.5)
        scores = Score([{"bicycle_0": target}] * 40)
        tracker = Tracker("test")
        for i in (19, 20):
            stamp = replace(self.stamp, sequence=i + 1, observed_ms=100 * i)
            scores.add(tracker.update(Scan(stamp, PRODUCER, "motion", 1, (target,))), 0)
        report = scores.report()
        self.assertEqual(report["passes"]["bicycle_0"]["confirmed"], 1)
        moving = report["moving_bicycle"]["bicycle_0"]
        self.assertEqual(
            (moving["visible"], moving["skipped"], moving["confirmed"]), (19, 19, 0)
        )

    def test_final_detail_uses_separate_clocks_and_never_invents_a_visit(self):
        result = timing(7000, 4000, 3600)
        self.assertEqual(result["by_seconds"], [False, True, True])
        self.assertEqual(result["from_last_ms"], 3400)
        self.assertEqual(result["from_close_ms"], -4600)
        self.assertIsNone(timing(7000, 4000, None)["from_close_ms"])
        self.assertIsNone(timing(None, 4000, 3600)["from_last_ms"])
        self.assertFalse(any(timing(None, 4000, 3600)["by_seconds"]))

    async def test_interrupted_decode_keeps_only_complete_chunk_coverage(self):
        tracks = Mock(complete=False, counts={"samples": 23, "decoded": 46})
        tracks.read = AsyncMock(
            side_effect=[Chunk(0, 2000, ()), CoverageGap("cpu_unavailable")]
        )
        with patch("replay_capacity.ClearTracks", return_value=tracks):
            replay = Replay(
                0,
                [{}] * 40,
                None,
                Mock(),
                None,
                replace(self.stamp, observed_ms=200),
                10,
                False,
            )
        replay.advance(3800, final=True)
        with patch("replay_capacity._now", side_effect=[7000, 10200]):
            await replay.drain()
        result = replay.report(3500)
        self.assertEqual(result["covered_ms"], 2000)
        self.assertEqual(result["oldest_ms"], 8200)
        self.assertEqual(result["waiting_ms"], 5000)
        self.assertEqual(result["peak_backlog_ms"], 4000)
        self.assertEqual(result["gaps"], ["cpu_unavailable"])
        self.assertIsNone(result["from_end_ms"])
        stage = replay.stage_report("prepare")
        self.assertEqual(stage["unprocessed"], 17)
        self.assertEqual(stage["covered_ms"], 2000)
        self.assertEqual(stage["covered_during_input_ms"], 0)
        self.assertIsNone(stage["under_load_fps"])
        self.assertFalse(stage["stage_complete"])
        self.assertIsNone(stage["drain_ms"])
        self.assertNotIn("complete", stage)
        self.assertNotIn("passes", stage)

    async def test_clear_waits_for_same_cpu_and_rechecks_retention(self):
        cpu = Mock(size=CpuDetector.size, manifest=CpuDetector.manifest)
        cpu.healthy.return_value = True
        entered, release = asyncio.Event(), asyncio.Event()

        async def detect(*args):
            entered.set()
            await release.wait()
            return ()

        cpu.detect = AsyncMock(side_effect=detect)
        deadline = asyncio.get_running_loop().time() + 1
        async with TrialPool(["test"], Path("unused"), cpu) as pool:
            live = asyncio.create_task(
                pool.detect_frame(self.stamp, (None,), lambda: True, deadline)
            )
            await asyncio.wait_for(entered.wait(), 1)
            main = replace(self.stamp, stream=("test", "main"))
            ready = Mock(return_value=True)
            cancelled = asyncio.create_task(
                pool.detect_frame(main, (None,), ready, deadline)
            )
            await asyncio.sleep(0)
            self.assertIn(main.stream, pool.queued)
            cancelled.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await cancelled
            self.assertNotIn(main.stream, pool.pending)
            self.assertFalse(pool.queued)
            self.assertFalse(live.done())
            replay = asyncio.create_task(
                pool.detect_frame(main, (None,), ready, deadline)
            )
            await asyncio.sleep(0)
            self.assertFalse(replay.done())
            ready.return_value = False
            release.set()
            await live
            with self.assertRaises(StaleFrame):
                await replay
            self.assertEqual(pool.calls, {"sub": 1})
            self.assertGreater(pool.clear_wait, 0)
            self.assertEqual(
                {k: len(v) for k, v in pool.waits.items()}, {"main": 2, "sub": 1}
            )
            self.assertFalse(pool.queued)
            cpu.detect.assert_awaited_once()

    async def test_dedicated_scan_never_queues_fluent_or_a_second_clear_frame(self):
        model = Path("unused")
        cpu = Mock(size=CpuDetector.size, manifest=CpuDetector.manifest)
        cpu.detect = AsyncMock(return_value=())
        extra = Mock(size=CpuDetector.size, manifest=CpuDetector.manifest)
        started, release = asyncio.Event(), asyncio.Event()

        async def detect(*args):
            started.set()
            await release.wait()
            return ()

        extra.detect = AsyncMock(side_effect=detect)

        async def visit(name, scene, live, clear, *args):
            sub = replace(self.stamp, stream=(name, "sub"))
            main = replace(self.stamp, stream=(name, "main"))
            deadline = asyncio.get_running_loop().time() + 2
            job = asyncio.create_task(
                clear.detect_frame(main, (None, None), lambda: True, deadline)
            )
            try:
                await asyncio.wait_for(started.wait(), 1)
                with self.assertRaisesRegex(CoverageGap, "busy"):
                    await clear.detect_frame(main, (None,), lambda: True, deadline)
                await asyncio.wait_for(
                    live.detect_frame(sub, (None,), lambda: True, deadline), 1
                )
                self.assertFalse(job.done())
                cpu.detect.assert_awaited_once()
            finally:
                release.set()
                await job
            self.assertFalse(clear.pending or clear.queued)
            return {"live": {"first_track_ms": None, "first_ms": {}}}

        with (
            patch("replay_capacity.CpuDetector", return_value=extra) as load,
            patch("replay_capacity.visit", visit),
        ):
            args = model, cpu, (model, model, []), "busy", "hevc"
            for n, mode, fps in ((3, "scan", 10), (1, "scan", 5), (1, "replay", 10)):
                with self.assertRaisesRegex(ValueError, "one ready walk"):
                    await trial(*args, n, mode, fps, dedicated=True)
            result = await trial(*args, 1, "scan", dedicated=True)
        load.assert_called_once_with(model)
        self.assertEqual(result["cpu_sessions"], 2)
        self.assertEqual(result["clear_pair_scans"], 1)
        self.assertLessEqual(result["clear_pair_s"], result["inference_s"]["main"])
        self.assertEqual(result["calls"], {"sub": 1, "main": 2})
        self.assertEqual(result["pool"], {"busy": 1, "cpu_frames": 2})
        for role in ("sub", "main"):
            self.assertEqual(result["wait_ms"][role]["samples"], 1)
            self.assertIn(role, result["inference_s"])


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class ParallelTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.model = Path("unused")
        self.stamp = Timestamp(("test", "main"), 1, 1, 0, START, START, 1, object())
        self.left, self.right = [
            Mock(size=CpuDetector.size, manifest=CpuDetector.manifest, _busy=False)
            for _ in range(2)
        ]
        with patch("replay_capacity.CpuDetector", return_value=self.right):
            self.pool = TrialPool(["test"], self.model, self.left, parallel=True)

    async def test_reverse_completion_one_deadline_and_single_search(self):
        started, release = asyncio.Event(), asyncio.Event()
        deadline = asyncio.get_running_loop().time() + 1

        async def first(image, end):
            await release.wait()
            return (image,)

        async def second(image, end):
            started.set()
            return (image,)

        self.left.detect = AsyncMock(side_effect=first)
        self.right.detect = AsyncMock(side_effect=second)
        async with self.pool as pool:
            job = asyncio.create_task(
                pool.detect_frame(self.stamp, (1, 2), lambda: True, deadline)
            )
            await asyncio.wait_for(started.wait(), 1)
            with self.assertRaisesRegex(CoverageGap, "busy"):
                await pool.detect_frame(self.stamp, (3,), lambda: True, deadline)
            self.assertFalse(job.done())
            release.set()
            self.assertEqual((await job).regions, ((1,), (2,)))
            self.left.detect.assert_awaited_once_with(1, deadline)
            search = await pool.detect_frame(self.stamp, (3,), lambda: True, deadline)
            self.assertEqual(search.regions, ((3,),))
            self.right.detect.assert_awaited_once_with(2, deadline)
            self.assertEqual(pool.calls, {"main": 3})
            self.assertEqual(len(pool.clear_pairs), 1)
            self.assertEqual(pool.counts["cpu_frames"], 2)

    async def test_failed_partner_cancels_sibling_and_discards_scan(self):
        started, stopped = asyncio.Event(), asyncio.Event()

        async def first(*args):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        async def second(*args):
            await started.wait()
            raise RuntimeError("native diagnostic")

        self.left.detect = first
        self.right.detect = second
        async with self.pool as pool:
            deadline = asyncio.get_running_loop().time() + 1
            with self.assertRaisesRegex(CoverageGap, "^cpu_unavailable$"):
                await pool.detect_frame(self.stamp, (1, 2), lambda: True, deadline)
            self.assertTrue(stopped.is_set())
            self.assertFalse(pool.pending or pool.calls or pool.clear_pairs)

    async def test_both_results_lost_on_expiry_or_stale_frame(self):
        loop = asyncio.get_running_loop()
        self.left.detect = AsyncMock(return_value=(1,))
        self.right.detect = AsyncMock(return_value=(2,))
        async with self.pool as pool:
            current = Mock(side_effect=[True, True, False])
            with self.assertRaises(StaleFrame):
                await pool.detect_frame(self.stamp, (1, 2), current, loop.time() + 1)

            async def late(image, end):
                await asyncio.sleep(max(0, end - loop.time()) + 0.001)
                return (image,)

            self.right.detect.side_effect = late
            with self.assertRaises(asyncio.TimeoutError):
                await pool.detect_frame(
                    self.stamp, (1, 2), lambda: True, loop.time() + 0.05
                )
            self.assertEqual(self.right.detect.await_count, 2)
            self.assertFalse(pool.pending or pool.calls or pool.clear_pairs)

    async def test_cancel_holds_both_slots_until_last_native_call_drains(self):
        # Exercise the real CPU adapter, including termination and late errors.
        path = Path(__file__)
        loop = asyncio.get_running_loop()
        started = [asyncio.Event(), asyncio.Event()]
        release = [Event(), Event()]
        options = []

        def block(index, run_options):
            options.append(run_options)
            loop.call_soon_threadsafe(started[index].set)
            release[index].wait(3)
            raise RuntimeError("late")

        with (
            patch(
                "haven_camera.cpu.MODEL_SHA256", sha256(path.read_bytes()).hexdigest()
            ),
            patch(
                "haven_camera.cpu.ort.InferenceSession", side_effect=[Mock(), Mock()]
            ),
        ):
            left = CpuDetector(path)
            pool = TrialPool(["test"], path, left, parallel=True)
        left._session.run.side_effect = lambda *args: block(0, args[-1])
        pool.partner._session.run.side_effect = lambda *args: block(1, args[-1])
        image = Image.new("RGB", (300, 300))
        async with pool:
            deadline = loop.time() + 2
            job = asyncio.create_task(
                pool.detect_frame(self.stamp, (image, image), lambda: True, deadline)
            )
            try:
                await asyncio.wait_for(asyncio.gather(*(s.wait() for s in started)), 1)
                job.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await job
                self.assertTrue(all(o.terminate for o in options))
                self.assertFalse(pool.pending or pool.calls or pool.clear_pairs)
                for i, cpu in enumerate((left, pool.partner)):
                    with self.assertRaisesRegex(CoverageGap, "busy"):
                        await pool.detect_frame(
                            self.stamp, (image,), lambda: True, deadline
                        )
                    release[i].set()
                    while cpu._busy and loop.time() < deadline:
                        await asyncio.sleep(0.005)
                    self.assertFalse(cpu._busy)
                    self.assertTrue(cpu.healthy())
                left.detect = AsyncMock(return_value=())
                await pool.detect_frame(self.stamp, (image,), lambda: True, deadline)
                self.assertEqual(pool.calls, {"main": 1})
            finally:
                for gate in release:
                    gate.set()


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class StageTests(unittest.IsolatedAsyncioTestCase):
    """Small clocked packets. No file reader, model or camera endpoint."""

    def setUp(self):
        plane = PLANE.model_copy(update={"sub": (32, 9), "main": (64, 18)})
        override = patch("replay_capacity.PLANE", plane)
        override.start()
        self.addCleanup(override.stop)
        self.path = Path("generated.ts")
        start = _now()
        self.start = start + 1000
        sub = stream(plane.camera).model_copy(
            update={"source": self.path, "masks": MASKS}
        )
        main = sub.model_copy(
            update={"role": "main", "ring": RingLimits(seconds=28, bytes=65536)}
        )
        self.capture = Supervisor([sub, main])
        for source in (sub, main):
            buf = Buffer(source, Limits(), start)
            self.capture.buffers[source.key] = buf
            w, h = getattr(plane, source.role)
            for i in range(140 if source is main else 1):
                t = start + i * 50 if source is main else self.start + 200
                sample = packet(t, key=i < 20 or (i - 20) % 40 == 0, duration=50)
                header = sample.header.model_copy(update={"width": w, "height": h})
                buf.push(replace(sample, header=header), t)
            if source is sub:
                self.trigger = buf.take(t)
        self.main = self.capture.buffers[main.key]
        self.profile = replace(camera(motion=False), masks=MASKS)
        self.detector = Recorded()
        mask = Mask(MASKS)
        self.samples = [
            mask.apply(bytes([i]) * (32 * 9 * 3), *plane.sub) for i in range(40)
        ]

    def replay(self, samples=None):
        return Replay(
            self.start,
            [{}] * 60,
            self.capture,
            self.profile,
            self.detector,
            self.trigger,
            10,
            False,
            samples,
        )

    async def test_empty_reply_caps_fixture_and_rejects_bad_walks(self):
        samples = []
        prep = self.replay(samples).tracks
        for i in range(60):
            picture = Mock(observed_ms=self.start + i * 100, rgb=self.samples[i % 40])
            self.assertEqual(await prep.choose(picture), ())
        self.assertEqual(samples, self.samples)
        self.assertEqual(prep.counts["samples"], 60)
        self.assertFalse(self.detector.inputs)
        for bad in (
            samples[:-1],
            samples + samples,
            [b"x"] * 40,
            [bytes([1]) * 864] * 40,
        ):
            with self.assertRaises(ValueError):
                ReadyWalk(self.path, bad)

    async def test_candidate_checks_control_then_every_repeated_picture(self):
        samples = [bytes(bytearray(rgb)) for rgb in self.samples]
        prep = self.replay(samples).tracks
        for i in range(41):
            picture = Mock(observed_ms=self.start + i * 100, rgb=self.samples[i % 40])
            if i in (0, 40):
                wrong = Mock(observed_ms=picture.observed_ms, rgb=self.samples[1])
                with self.assertRaisesRegex(ValueError, "control walk"):
                    await prep.choose(wrong)
            self.assertEqual(await prep.choose(picture), ())
        self.assertEqual(samples, self.samples)
        self.assertIs(samples[0], self.samples[0])
        self.assertEqual(prep.counts["samples"], 41)

    async def test_stage_comparisons_use_one_fixture_then_scan_candidate(self):
        for comparison, variants in (
            ("stages", [(False, False)]),
            ("resize", [(False, False), (True, False)]),
            ("heap", [(True, False), (True, True)]),
            ("detectors", [(True, False), (True, True)]),
        ):
            with self.subTest(comparison=comparison):
                await self.check_comparison(comparison, variants)

    async def check_comparison(self, comparison, variants):
        scene = self.path, self.path, [{}] * 40
        stage = {"covered_ms": 4000, "stage_complete": True}
        result = {"cameras": [{"stage": stage}]}
        with (
            patch("replay_capacity.CpuDetector"),
            patch("replay_capacity.trial", return_value=result) as trial,
            patch("replay_capacity.ReadyWalk") as ready,
            patch("builtins.print"),
        ):
            await compare(
                Path("unused"), {"busy": scene}, "h264", (1,), 10, comparison=comparison
            )
        calls = trial.await_args_list
        scans = [False, True] if comparison == "detectors" else [False]
        prep = calls[1 : -len(scans)]
        self.assertEqual(
            [c.args[6] for c in calls],
            ["fluent"] + ["prepare"] * len(variants) + ["scan"] * len(scans),
        )
        self.assertEqual([c.kwargs["dedicated"] for c in calls[-len(scans) :]], scans)
        self.assertEqual(
            [(c.kwargs["bands"], c.kwargs["heap"]) for c in prep], variants
        )
        self.assertTrue(all(c.args[2] is scene for c in calls))
        self.assertEqual(ready.call_count, len(scans))
        for call in prep:
            self.assertTrue(call.kwargs["threaded"])
            for fixture in ready.call_args_list:
                self.assertIs(call.kwargs["samples"], fixture.args[1])

    async def test_detector_comparison_refuses_partial_heap_preparation(self):
        stage = {"covered_ms": 4000, "stage_complete": False}
        with (
            patch("replay_capacity.CpuDetector"),
            patch(
                "replay_capacity.trial", return_value={"cameras": [{"stage": stage}]}
            ),
            patch("replay_capacity.ReadyWalk") as ready,
            patch("builtins.print"),
            self.assertRaisesRegex(ValueError, "complete heap"),
        ):
            await compare(
                Path("unused"),
                {"sustained": object()},
                "hevc",
                (1,),
                10,
                comparison="detectors",
            )
        ready.assert_not_called()

    def test_rate_excludes_waiting_for_input_and_work_finished_after_input(self):
        replay = self.replay([])
        replay.cursor = replay.end
        replay.chunks = [(2000, 4600), (4000, 5900), (6000, 7000)]
        replay.service_ms = [2200, 1000, 1100]
        replay.chunk_samples.update({2000: 20, 4000: 40, 6000: 60})
        report = replay.stage_report("prepare")
        self.assertEqual(report["covered_during_input_ms"], 4000)
        self.assertEqual(report["under_load_fps"], 12.5)
        replay.chunk_scans.update({2000: 19, 4000: 39, 6000: 59})
        report = replay.stage_report("scan")
        self.assertEqual(report["scans_during_input"], 39)
        self.assertEqual(report["under_load_scans_s"], 12.188)
        # Full replays measure actual samples, including at reduced rates.
        replay.chunk_samples[4000] = 20
        replay.chunk_scans[4000] = 16
        report = replay.report(None)
        self.assertEqual(report["under_load_fps"], 6.25)
        self.assertEqual(report["under_load_scans_s"], 5)

    async def test_ready_samples_use_fresh_stamps_across_chunks_and_loop(self):
        ready = ReadyWalk(self.path, self.samples)
        replay = self.replay()
        replay.advance(self.start + 5800, final=True)
        with patch("haven_camera.ingest.decode", ready.decode):
            await replay.drain()
        report = replay.stage_report("scan")
        self.assertTrue(report["stage_complete"])
        self.assertNotIn("complete", report)
        self.assertEqual(
            (report["packets"], report["samples"], report["scans"]), (120, 60, 60)
        )
        self.assertEqual(len(report["service_ms"]), 3)
        self.assertEqual(report["unprocessed"], 0)
        self.assertEqual(len(self.detector.inputs), 60)
        self.assertEqual(self.detector.inputs[:20], self.detector.inputs[40:])
        self.assertNotEqual(self.detector.inputs[0], self.detector.inputs[1])

    async def test_expiry_during_scan_stops_even_with_ready_pixels(self):
        ready = ReadyWalk(self.path, self.samples)
        replay = self.replay()
        replay.advance(self.start + 5800, final=True)
        self.detector.detect = AsyncMock(
            side_effect=lambda *_: self.main.ring.clear() or ()
        )
        with patch("haven_camera.ingest.decode", ready.decode):
            await replay.drain()
        report = replay.stage_report("scan")
        self.assertFalse(report["stage_complete"])
        self.assertEqual(report["gaps"], ["evicted"])
        self.assertEqual(report["unprocessed"], 60)
        self.assertEqual(report["covered_ms"], 0)

    async def ready_scan(self, detect):
        cpu = Mock(size=CpuDetector.size, manifest=CpuDetector.manifest, detect=detect)
        pool = TrialPool([PLANE.camera], Path("unused"), cpu)
        await pool.__aenter__()
        self.addAsyncCleanup(pool.__aexit__)
        self.profile = replace(camera(preferred="cpu", motion=False), masks=MASKS)
        self.detector = pool
        replay = self.replay()
        replay.advance(self.start + 5800, final=True)
        ready = ReadyWalk(self.path, self.samples)
        decode = patch("haven_camera.ingest.decode", ready.decode)
        decode.start()
        self.addCleanup(decode.stop)
        return pool, replay

    async def test_expiry_while_queued_prevents_clear_dispatch(self):
        detect = AsyncMock(return_value=())
        pool, replay = await self.ready_scan(detect)
        queued = asyncio.Event()
        admit = pool._admit

        async def wait_for_slot(*args):
            queued.set()
            return await admit(*args)

        with patch.object(pool, "_admit", wait_for_slot):
            async with pool._lock:
                job = asyncio.create_task(replay.drain())
                await asyncio.wait_for(queued.wait(), 1)
                self.assertIn(self.main.stream.key, pool.queued)
                self.main.ring.expire(self.start + 28000)
            await job
        detect.assert_not_awaited()
        self.assertEqual(replay.gaps, ["evicted"])
        self.assertFalse(pool.pending or pool.queued or self.capture._jobs)
        self.assertEqual(replay.frames.samples, 0)

    async def test_late_clear_reply_cannot_commit_or_extend_the_scan(self):
        async def late(*args):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return ()  # Simulate a detector that ignores its deadline.

        detect = AsyncMock(side_effect=late)
        pool, replay = await self.ready_scan(detect)
        await asyncio.wait_for(replay.drain(), 2)
        detect.assert_awaited_once()
        self.assertEqual(replay.gaps, ["scan_timeout"])
        self.assertFalse(pool.pending or pool.queued or self.capture._jobs)
        self.assertEqual(replay.frames.samples, 0)
        self.assertIsNone(replay.stage_report("scan")["under_load_scans_s"])

    async def test_cancel_clear_scan_discards_chunk_and_releases_admission(self):
        started, cancelled = asyncio.Event(), asyncio.Event()

        async def wait(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        pool, replay = await self.ready_scan(AsyncMock(side_effect=wait))
        job = asyncio.create_task(replay.drain())
        await asyncio.wait_for(started.wait(), 1)
        job.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await job
        self.assertTrue(cancelled.is_set())
        self.assertFalse(pool.pending or pool.queued or self.capture._jobs)
        self.assertFalse(replay.tracks.complete)
        self.assertIsNone(await replay.tracks.read(self.fail))
        self.assertFalse(pool.calls or replay.frames.samples or replay.chunks)
