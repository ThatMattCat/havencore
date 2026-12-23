"""Video-only walk rehearsal. Every stream is generated locally."""

import asyncio
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from contextlib import asynccontextmanager, redirect_stderr
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml
from test_ingest import stream
from test_motion import CONFIG, MODEL
from test_rtsp import play

from haven_camera.ingest import Supervisor, _decoder, _read
from haven_camera.video import RingLimits, Stream, Timing

EXTRAS = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime", "lap", "av"))
if EXTRAS:
    from haven_camera import motion_trial as trial
    from haven_camera.alignment_fixture import (
        DELAY,
        FPS,
        MASKS,
        PHASE,
        PLANE,
        Shapes,
        generate,
    )
    from haven_camera.benchmark import camera
    from haven_camera.legacy import millis
    from haven_camera.walk import Walk
    from haven_camera.walk_timing import TimingProbe, edges, estimate


def private_inputs(root, calibrated=True):
    inventory = yaml.safe_load((CONFIG / "inventory.yaml").read_text())
    for role, delay in (("sub", 10), ("main", 50)):
        (root / role).write_text(f"rtsp://canary:private@127.0.0.1/{role}")
        if calibrated:
            inventory["sources"][0]["rtsp"][role]["timing"] = {
                "delay_ms": delay,
                "uncertainty_ms": 5,
            }
    (root / "inventory.yaml").write_text(yaml.safe_dump(inventory))
    (root / "settings.yaml").write_bytes((CONFIG / "settings.yaml").read_bytes())


def command(root, seconds, *options):
    return [
        sys.executable,
        "-B",
        "-m",
        "haven_camera.motion_trial",
        "--config",
        str(root),
        "--endpoints",
        str(root),
        "--model",
        MODEL or "unused-canary",
        "--seconds",
        str(seconds),
        *options,
    ]


VIEW = ("--verified-upright-view", "540", "320", "1080", "640")


@unittest.skipUnless(EXTRAS, "requires video and detection")
class Safeguards(unittest.TestCase):
    def test_private_inputs_masks_roles_and_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private_inputs(root)
            settings = root / "settings.yaml"
            settings.write_text(
                settings.read_text()
                + "    masks: [{polygon: [[0, 0], [0, 1], [1, 1]]}]\n"
            )
            config, streams = trial.inputs(root, root)
            self.assertTrue(config.masks)
            self.assertTrue(all(s.masks == config.masks for s in streams))
            self.assertNotIn("canary", str(streams))
            for url in (
                "rtsp://127.0.0.1:554/sub",
                "rtsp://127.0.0.2/main",
                "rtsp://203.0.113.8/main",
                "file:///canary",
            ):
                (root / "main").write_text(url)
                with self.assertRaises(ValueError):
                    trial.inputs(root, root)
            (root / "main").unlink()
            (root / "main").symlink_to(root / "sub")
            with self.assertRaises(ValueError):
                trial.inputs(root, root)
            initial = trial.revision(root)
            settings.write_text(settings.read_text() + "    enabled: false\n")
            self.assertNotEqual(initial, trial.revision(root))
            with (
                patch(
                    "haven_camera.motion_trial.bind_stream", side_effect=AssertionError
                ),
                self.assertRaises(ValueError),
            ):
                trial.inputs(root, root)

    def test_refuse_unverified_impossible_or_unbounded_crops_before_reading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private_inputs(root, calibrated=False)
            for seconds, options in [
                (1, ("--crops",)),
                (181, VIEW),
                (1, (*VIEW, "--crops")),
                (0, VIEW),
            ]:
                with (
                    redirect_stderr(StringIO()),
                    patch.object(sys, "argv", command(root, seconds, *options)[3:]),
                    patch.object(
                        trial, "CpuDetector", side_effect=AssertionError
                    ) as detector,
                ):
                    with self.assertRaises(SystemExit) as error:
                        trial.main()
                    self.assertNotEqual(error.exception.code, 0)
                    detector.assert_not_called()
            private_inputs(root)
            path = root / "inventory.yaml"
            path.write_text(
                path.read_text().replace("uncertainty_ms: 5", "uncertainty_ms: 50")
            )
            with (
                patch.object(trial, "CpuDetector") as detector,
                patch.object(sys, "argv", command(root, 1, *VIEW, "--crops")[3:]),
            ):
                with self.assertRaises(SystemExit):
                    trial.main()
                detector.assert_not_called()

    def test_validation_does_not_echo_secrets(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private_inputs(root)
            (root / "sub").write_text("rtsp://user:canary@203.0.113.8/secret")
            result = subprocess.run(
                command(root, 5, *VIEW), capture_output=True, timeout=8, check=False
            )
            self.assertNotEqual(result.returncode, 0)
            self.assertFalse(result.stdout)
            self.assertEqual(
                result.stderr, b"Video trial failed. Check private inputs and model.\n"
            )


@unittest.skipUnless(EXTRAS, "requires video and detection")
class TimingTests(unittest.TestCase):
    def test_features_must_move_and_have_unique_correspondence(self):
        def points(t):
            return {"a": t / 5, "b": 100 - t / 5}

        sub = [(t, points(t)) for t in range(0, 601, 100)]
        for delay in (-40, 40, 130):
            main = [(t + delay, points(t)) for t in (125, 225, 325)]
            offset, uncertainty, count = estimate(sub, main)
            self.assertEqual((offset, count), (delay, 6))
            self.assertGreater(uncertainty, 0)
        self.assertIsNone(estimate([(t, points(0)) for t, _ in sub], main))
        self.assertIsNone(estimate(sub, [(t, points(100)) for t, _ in main]))
        self.assertIsNone(estimate(sub[::2], main))
        self.assertIsNone(estimate(sub, [(t, {"a": p["a"]}) for t, p in main]))
        self.assertIsNone(estimate(sub[:5] + [(500, points(0))], main))

    def test_reject_equal_competitors_and_mask_borders(self):
        row = bytearray([50] * 200)
        row[4:10] = bytes([200] * 6)

        def measure():
            return edges([bytes(v for v in row for _ in range(3))] * 4, len(row))

        self.assertEqual(len(measure()), 8)
        row[20:26] = row[4:10]
        self.assertFalse(measure())
        row[4:26] = bytes(22)
        self.assertFalse(measure())

    def test_refuse_drift_reset_and_insufficient_evidence(self):
        probe = TimingProbe(PLANE, None)
        self.assertEqual(probe.summary(None)["status"], "insufficient")
        probe.estimates = [(40, 10, 9)]
        self.assertNotIn("main_minus_sub_ms", probe.summary(None))
        probe.estimates.append((43, 12, 6))
        self.assertEqual(probe.summary(None)["main_minus_sub_ms"], 41.5)
        self.assertEqual(probe.summary("reset")["reason"], "reset")
        probe.estimates.append((95, 10, 6))
        self.assertEqual(probe.summary(None)["reason"], "drift")
        probe.estimates = [(30, 85, 6), (30, 5, 6)]
        self.assertEqual(probe.summary(None)["reason"], "uncertain")


@unittest.skipUnless(EXTRAS, "requires video and detection")
class Lifetime(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        streams = [
            stream(PLANE.camera),
            stream(PLANE.camera, "main").model_copy(
                update={"ring": RingLimits(seconds=2, bytes=1024)}
            ),
        ]
        self.source = Supervisor(streams)

        async def stalled(buffer, origin):
            await asyncio.Future()

        self.source._run = stalled
        await self.source.__aenter__()
        self.addAsyncCleanup(self.source.stop)
        self.walk = Walk(PLANE, self.source, False)

    async def observe(self):
        reports = []
        ok = await trial.observe(
            camera(activity={}),
            self.source,
            Shapes(),
            2,
            reports.append,
            walk=self.walk,
        )
        self.assertFalse(ok)
        self.assertIsNone(reports[-1]["walk"]["crops"])
        return reports[-1]["walk"]["timing"]["reason"]

    async def test_reset_stops_the_trial(self):
        self.walk.main.reset("jump", millis())
        self.assertEqual(await self.observe(), "reset")

    async def test_timeout_does_not_count_as_inconclusive_motion(self):
        probe = self.walk.timing
        probe.counts["inconclusive"] = 1
        self.assertEqual(probe.summary(None)["reason"], "motion")

        async def stalled():
            probe.pending.popleft()
            await asyncio.Future()

        probe.pending.append((millis(), ()))
        with (
            patch.object(probe, "sample", stalled),
            patch("haven_camera.walk.FACE_BATCH_MS", 10),
        ):
            await self.walk.drain()
        result = probe.summary(None)
        self.assertEqual(
            (result["status"], result["reason"]), ("insufficient", "timeout")
        )
        self.assertEqual((result["timeouts"], result["inconclusive"]), (1, 1))
        self.assertEqual(probe.summary("reset")["reason"], "reset")
        probe.estimates = [(40, 10, 9), (42, 10, 9)]
        self.assertEqual(probe.summary(None)["status"], "measured")

    async def test_pause_without_frames_stops_early(self):
        self.walk.unchanged = lambda: False
        self.assertEqual(await self.observe(), "config_changed")

    async def test_same_aspect_wrong_size_refuses_before_recovery(self):
        self.walk.main._format = ("h264", "rgb", 3840, 1080)
        self.assertEqual(await self.observe(), "geometry")

    async def test_cancel_reaps_prepared_decoder_and_clears_work(self):
        self.walk.timing.pending.append((millis(), ()))
        self.walk.timing.preview.append((millis(), {}))
        ready = asyncio.Event()
        children = []

        from haven_camera.worker import worker

        @asynccontextmanager
        async def record(module):
            async with worker(module) as child:
                children.append(child)
                ready.set()
                yield child

        with patch("haven_camera.ingest.worker", record):
            self.walk.task = asyncio.create_task(
                self.source.recover_batch(
                    PLANE.camera,
                    asyncio.get_running_loop().time() + 30,
                    lambda: ([], {}),
                    None,
                    prepare=True,
                )
            )
            observing = asyncio.create_task(self.observe())
            await asyncio.wait_for(ready.wait(), 2)
            observing.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await observing
        self.assertIsNotNone(children[0].returncode)
        self.assertFalse(self.source._jobs)
        self.assertFalse(self.walk.timing.pending or self.walk.timing.preview)
        await self.source.stop()
        self.assertFalse(self.walk.main.ring or self.walk.sub.pending)


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires local SSD and synthetic loopback",
)
class Loopback(unittest.IsolatedAsyncioTestCase):
    async def test_bounded_command_with_offset_pause_and_actual_cpu(self):
        await self.rehearse(crops=True)

    async def test_timing_only_without_calibration(self):
        await self.rehearse(crops=False)

    async def test_one_login_walk_cues_once_on_the_checked_pair(self):
        await self.rehearse(crops=False, front=True)

    async def rehearse(self, *, crops, front=False):
        from test_rtsp_visit import sequence

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            private_inputs(root, calibrated=crops)
            positions = (
                [None] * 20 + list(range(108, 365, 8)) + [364] * 12 + [None] * 50
            )
            ready = asyncio.Event()
            connections = 0
            closed = asyncio.Event()

            async def serve(role, scale):
                pictures = sequence(positions, scale=scale, fps=10)

                async def start():
                    nonlocal connections
                    connections += 1
                    if connections == 2:
                        ready.set()
                    await ready.wait()
                    if role == "main":
                        await asyncio.sleep(0.04)

                async def send(reader, writer):
                    try:
                        await play(reader, writer, pictures, fps=10, start=start)
                    finally:
                        nonlocal connections
                        connections -= 1
                        if connections == 0:
                            closed.set()

                server = await asyncio.start_server(send, "127.0.0.1", 0)
                port = server.sockets[0].getsockname()[1]
                (root / role).write_text(f"rtsp://127.0.0.1:{port}/private-canary")
                return server

            async with await serve("sub", 1), await serve("main", 2):
                original = {p: p.read_bytes() for p in root.iterdir()}
                if front:
                    from haven_camera import front_walk

                    config, streams = trial.inputs(root, root)
                    plane = trial.Calibration(
                        camera=config.camera.id, sub=(540, 320), main=(1080, 640)
                    )
                    reports, cues = [], []
                    with patch.object(front_walk, "report", reports.append):
                        ok = await front_walk.measure(
                            config,
                            streams,
                            trial.CpuDetector(Path(MODEL)),
                            plane,
                            lambda: True,
                            lambda: cues.append(connections),
                            seconds=9,
                        )
                    self.assertTrue(ok, reports)
                    self.assertEqual(cues, [2])
                    self.assertEqual(reports[0]["sub_size"], plane.sub)
                    self.assertEqual(reports[0]["main_size"], plane.main)
                    self.assertGreater(reports[-3]["total"]["person_frames"], 0)
                    self.assertIsNone(reports[-2]["walk"]["crops"])
                    self.assertIsNone(reports[-1]["failure"])
                    for r in reports[-1]["readers"].values():
                        self.assertEqual(r["counts"]["opens"], 1)
                    await asyncio.wait_for(closed.wait(), 2)
                    self.assertEqual(connections, 0)
                    self.assertNotIn("canary", json.dumps(reports))
                    return
                process = await asyncio.create_subprocess_exec(
                    *command(root, 10, *VIEW, *(["--crops"] if crops else [])),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    stdout, stderr = await asyncio.wait_for(process.communicate(), 18)
                finally:
                    if process.returncode is None:
                        process.kill()
                        await process.wait()
                self.assertEqual(process.returncode, 0, (stdout, stderr))
                self.assertEqual({p: p.read_bytes() for p in root.iterdir()}, original)
                await asyncio.wait_for(closed.wait(), 2)
                self.assertEqual(connections, 0)
                for value in (
                    b"rtsp:",
                    b"127.0.0.1",
                    b"canary",
                    b"demo_stream",
                    b"track_id",
                    b"person_id",
                    b'"rgb"',
                ):
                    self.assertNotIn(value, stdout + stderr)
                *_, totals, result, resources = map(json.loads, stdout.splitlines())
                print(json.dumps({"loopback": result["walk"], **resources}), flush=True)
                self.assertGreaterEqual(totals["total"]["person_frames"], 5)
                row = result["walk"]
                self.assertEqual(row["timing"]["status"], "measured")
                self.assertAlmostEqual(row["timing"]["main_minus_sub_ms"], 40, delta=15)
                if crops:
                    self.assertTrue(row["crops"]["timing_agrees"])
                    self.assertGreater(row["crops"]["delivered"], 0)
                else:
                    self.assertIsNone(row["crops"])
                self.assertGreater(
                    resources["resources"]["largest_child_peak_rss_bytes"], 0
                )

    async def test_terminate_while_waiting_for_input(self):
        connected, disconnected = asyncio.Event(), asyncio.Event()
        active = 0

        async def idle(reader, writer):
            nonlocal active
            active += 1
            if active == 2:
                connected.set()
            try:
                await reader.read()
            finally:
                writer.close()
                active -= 1
                if not active:
                    disconnected.set()

        server = await asyncio.start_server(idle, "127.0.0.1", 0)
        async with server:
            with tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                private_inputs(root, calibrated=False)
                port = server.sockets[0].getsockname()[1]
                for role in ("sub", "main"):
                    (root / role).write_text(f"rtsp://127.0.0.1:{port}/{role}")
                process = await asyncio.create_subprocess_exec(
                    *command(root, 30, *VIEW),
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                try:
                    await asyncio.wait_for(connected.wait(), 6)
                    process.send_signal(signal.SIGTERM)
                    stdout, stderr = await asyncio.wait_for(process.communicate(), 3)
                    self.assertEqual(stderr, b"Video trial stopped.\n")
                    self.assertFalse(stdout)
                    await asyncio.wait_for(disconnected.wait(), 1)
                finally:
                    if process.returncode is None:
                        process.kill()
                        await process.wait()


class GeneratedPair(Supervisor):
    """Pace the real readers with a known transport delay and no common clock."""

    masked_samples = 0

    async def recover_batch(self, camera, ready, select, emit, *, prepare):
        def check(picture):
            # Inside the exclusion at the top sampled row. Inspect the masked
            # strips as well as any head regions that happen to cross it.
            x, y = int(picture.width * 0.68), picture.height * 3 // 8
            for (a, b, c, d), rgb in picture.regions.items():
                if a <= x < c and b <= y < d:
                    offset = 3 * ((y - b) * (c - a) + x - a)
                    if rgb[offset : offset + 3] != bytes(3):
                        raise AssertionError("unmasked sample")
                    self.masked_samples += 1
            return emit(picture)

        return await super().recover_batch(
            camera, ready, select, check, prepare=prepare
        )

    async def _run(self, buffer, origin):
        role = buffer.stream.role
        start = origin + 500
        async with _decoder(buffer.stream, start) as pipe:
            while (sample := await _read(pipe, buffer.stream)) is not None:
                h = sample.header
                due = h.presentation_ms + DELAY[role] + PHASE[role]
                await asyncio.sleep(max(0, due - millis()) / 1000)
                header = h.model_copy(
                    update={"presentation_ms": None, "arrival_ms": due}
                )
                if buffer.push(replace(sample, header=header), millis()):
                    self._ready.set()


@unittest.skipUnless(
    EXTRAS and os.getenv("HAVEN_CAMERA_TEST_WALK") == "1",
    "opt-in generated panorama and RAM-backed fixture directory",
)
class Panorama(unittest.TestCase):
    def test_masked_passing_and_paused_tracks_with_competing_vehicle(self):
        for codec in ("h264", "hevc"):
            with (
                self.subTest(codec=codec),
                tempfile.TemporaryDirectory(dir="/dev/shm") as root,
            ):
                streams = []
                for role in FPS:
                    path = Path(root) / (role + ".mkv")
                    generate(
                        path,
                        role,
                        getattr(PLANE, role),
                        hevc=role == "main" and codec == "hevc",
                        quiet_s=6,
                    )
                    streams.append(
                        Stream(
                            camera=PLANE.camera,
                            role=role,
                            source=path,
                            masks=MASKS,
                            timing=Timing(delay_ms=DELAY[role], uncertainty_ms=6),
                            detect_fps=10,
                            ring=RingLimits(seconds=10, bytes=8 << 20)
                            if role == "main"
                            else None,
                        )
                    )
                asyncio.run(self.rehearse(streams, codec))
            self.assertFalse(Path(root).exists())

    async def rehearse(self, streams, codec):
        reports = []
        config = replace(camera(activity={"focus": True}), masks=MASKS)
        async with GeneratedPair(streams) as source:
            walk = Walk(PLANE, source, True)
            ok = await trial.observe(
                config, source, Shapes(), 10, reports.append, walk=walk
            )
        self.assertGreaterEqual(source.masked_samples, 6)
        self.assertFalse(walk.main.ring or walk.sub.pending or source._jobs)
        self.assertFalse(walk.eligible or walk.sink.covered)
        self.assertTrue(all(task.done() for task in source._tasks.values()))
        self.assertFalse(
            walk.selector.pending or walk.sink.origins or walk.timing.preview
        )
        row = reports[-1]["walk"]
        print(json.dumps({"codec": codec, "walk": row}), flush=True)
        self.assertTrue(ok, row)
        self.assertAlmostEqual(row["timing"]["main_minus_sub_ms"], 40, delta=10)
        self.assertGreater(row["competing_matches"], 0)
        self.assertEqual(row["eligible_tracks"], 2)
        self.assertEqual(row["crops"]["tracks_without_crop"], 0)
        self.assertGreaterEqual(row["crops"]["delivered"], 2)
        self.assertNotIn(PLANE.camera, json.dumps(reports))
