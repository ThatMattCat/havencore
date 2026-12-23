"""Accounting and admission checks for paced comparisons without weights."""

import asyncio
import unittest
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

EXTRAS = all(find_spec(name) for name in ("av", "lap", "numpy", "onnxruntime", "PIL"))
if EXTRAS:
    from replay_capacity import Replay, Score, TrialPool, compare, timing
    from replay_worker import frame_codec

    from haven_camera import unpack
    from haven_camera.clear_replay import Chunk
    from haven_camera.coral import CoverageGap
    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, START, box
    from haven_camera.video import Timestamp


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class CapacityTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.stamp = Timestamp(("test", "sub"), 1, 1, 0, START, START, 1, object())

    def test_frame_threads_are_test_only_and_keep_decoder_guards(self):
        for codec in ("hevc", "h264"):
            header = Mock(codec=codec, width=7680, height=2160)
            normal = unpack._codec(header, b"parameters")
            candidate = frame_codec(header, b"parameters")
            self.assertEqual(normal.thread_count, 1)
            self.assertEqual(candidate.thread_count, 4)
            self.assertEqual(candidate.thread_type.name, "FRAME")
            self.assertEqual(candidate.options, normal.options)
            self.assertEqual(candidate.extradata, normal.extradata)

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

    def test_final_detail_uses_separate_clocks_and_never_invents_a_visit(self):
        result = timing(7000, 4000, 3600)
        self.assertEqual(result["by_seconds"], [False, True, True])
        self.assertEqual(result["from_last_ms"], 3400)
        self.assertEqual(result["from_close_ms"], -4600)
        self.assertIsNone(timing(7000, 4000, None)["from_close_ms"])
        self.assertIsNone(timing(None, 4000, 3600)["from_last_ms"])
        self.assertFalse(any(timing(None, 4000, 3600)["by_seconds"]))

    async def test_interrupted_decode_keeps_only_complete_chunk_coverage(self):
        tracks = Mock(complete=False, counts={"samples": 23})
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
            cpu.detect.assert_awaited_once()
