"""Guarded replay admission and failures on synthetic streams and detector pipes."""

import asyncio
import fcntl
import os
import tempfile
import unittest
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from functools import partial
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_pilot import CAMERA, EXTRAS, PilotCase
from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence
from test_shadow import until
from test_stream_source import inputs, publisher

from haven_camera.settings import (
    Activity,
    Binding,
    Capture,
    Detector,
    Recognition,
    Settings,
    redacted_template,
    resolve,
)
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict


def opt_in(camera, *, recognize=False, scale=2):
    camera.clear_replay = True
    camera.capture = Capture(detect_fps=10, pre_roll_s=20, post_roll_s=8, ring_mib=64)
    camera.detector.motion = False
    camera.recognition = Recognition(
        enabled=recognize, sub=[WIDTH, HEIGHT], main=[WIDTH * scale, HEIGHT * scale]
    )


class ReplaySettings(unittest.TestCase):
    @unittest.skipUnless(EXTRAS and find_spec("paho"), "requires API and MQTT extras")
    def test_entry_point_omits_broker_for_both_history_modes(self):
        from haven_camera import service
        from haven_camera.pilot import Approval

        draft, host = inputs()
        draft.mode, draft.owner = "production", "pilot"
        camera = draft.cameras[0]
        camera.enabled = True
        pin = Approval(
            camera=camera.id, entity="camera.demo", catalog="a" * 32, revision=1
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "pilot.yaml").write_text(pin.model_dump_json())
            (root / "read").write_text("r" * 48)
            (root / "erase").write_text("e" * 48)
            for mode in ("paired", "clear_replay", "local_recording"):
                if mode == "clear_replay":
                    opt_in(camera)
                if mode == "local_recording":
                    camera.clear_replay = False
                    camera.local_recording = True
                    camera.masks.clear()
                    host.sources[0].masks.clear()
                    host.sources[0].allow_clips = True
                    camera.media.save_clips = True
                (root / "inventory.yaml").write_text(host.model_dump_json())
                (root / "settings.yaml").write_text(draft.model_dump_json())
                with (
                    self.subTest(mode=mode),
                    patch.object(service, "CONFIG", root),
                    patch.object(
                        service.Shadow, "supervise", return_value=nullcontext()
                    ),
                    patch("uvicorn.Server") as server,
                    patch("paho.mqtt.client.Client") as mqtt,
                ):
                    server.return_value.serve = AsyncMock()
                    self.assertEqual(asyncio.run(service.serve(pilot=True)), 0)
                    client = mqtt.return_value
                    for action in (
                        client.connect_async,
                        client.loop_start,
                        client.disconnect,
                        client.loop_stop,
                    ):
                        self.assertEqual(action.call_count, int(mode == "paired"))

    def test_v1_default_and_explicit_restrictions(self):
        draft, host = inputs()
        camera = draft.cameras[0]
        self.assertFalse(camera.clear_replay)
        self.assertNotIn("clear_replay", camera.model_dump())
        camera.enabled = True
        opt_in(camera)
        with self.assertRaises(SettingsError):
            resolve(draft, host)
        draft.mode, draft.owner = "production", "pilot"
        self.assertNotIn("clear_replay", redacted_template(draft)["cameras"][0])
        self.assertEqual(
            Settings.model_validate_json(draft.model_dump_json(exclude_unset=True)),
            draft,
        )
        pair = host.sources[0].rtsp
        pair.sub.timing = pair.main.timing = None
        resolve(draft, host)
        camera.recognition.enabled = True
        resolve(draft, host)  # Faces never transfer across streams.
        camera.detector.preferred = "coral_usb"
        resolve(draft, host)
        with (
            patch.object(draft, "cameras", [camera, camera.model_copy(deep=True)]),
            self.assertRaisesRegex(SettingsError, "one camera"),
        ):
            resolve(draft, host)
        host.sources[0].allow_stills = host.sources[0].allow_clips = True
        for obj, name, value in (
            (draft, "delivery", "agent"),
            (draft, "owner", "legacy"),
            (camera, "clear_replay", False),  # paired mode still requires timing
            (camera.detector, "preferred", "fixture"),
            (camera.media, "save_stills", True),
            (camera.media, "save_clips", True),
            (camera.audio, "enabled", True),
            (camera.capture, "detect_fps", 11),
            (camera.capture, "ring_mib", 32),
            (camera.capture, "post_roll_s", 9),
            (camera.recognition, "main", None),
            (camera.recognition, "main", [WIDTH, HEIGHT]),
        ):
            with (
                self.subTest(name=name),
                patch.object(obj, name, value),
                self.assertRaises(SettingsError),
            ):
                resolve(draft, host)


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires pinned CPU model and generated RTSP",
)
class ReplayFailure(PilotCase):
    def setUp(self):
        super().setUp()
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.publish(0)
        self.assertFalse(self.store.read(1).cameras[0].clear_replay)
        opt_in(self.camera)
        self.camera.detector.motion = True
        self.camera.detector.activity = Activity(focus=True)
        self.publish(1)
        self.store.initialize()
        self.assertTrue(self.store.read(2).cameras[0].clear_replay)
        positions = [None] * (3 * FPS) + list(range(154, 346, 6)) + [None] * (5 * FPS)
        self.low = sequence(positions)
        self.high = sequence(positions, scale=2)

    def check_fluent(self, worker):
        (summary,) = self.feed.visits(CAMERA)["items"]
        detail = self.feed.detail(summary["visit_id"])
        self.assertEqual(detail["report_stage"], "preliminary")
        self.assertFalse(detail["notice"] or detail["delivery_authorized"])
        self.assertEqual({o["source"] for o in detail["observations"]}, {"tracker"})
        self.assertGreaterEqual(len(detail["observations"]), 3)
        self.assertFalse(worker.faces or worker.recording)
        self.assertEqual(worker.counts["gap"], 0)
        self.assertGreater(worker.counts["motion_windows"], 0)
        stats = worker.load.read()["cameras"][CAMERA]
        self.assertGreater(stats["first_report_ms"]["samples"], 0)
        self.assertLessEqual(
            stats["first_report_ms"]["samples"], stats["motion_windows"]
        )
        self.assertEqual(worker.source.buffers[CAMERA, "sub"].counts["opens"], 1)
        self.client.publish.assert_not_called()
        self.assertFalse(list(self.media.rglob("*.blob")))

    def test_missing_binding_keeps_fluent_and_stale_approval_fails(self):
        async def run():
            with self.assertRaises(RevisionConflict):
                async with self.start(revision=1):
                    self.fail("old approval")
            async with (
                publisher(self.root / "low_feed", self.low, fps=FPS) as peers,
                self.start() as server,
            ):
                worker = server.cameras[CAMERA]
                self.assertIsNone(worker.replay)
                self.assertEqual(worker.counts["clear_unavailable"], 1)
                await until(lambda: worker.counts["observed"] >= 16, 10)
                self.check_fluent(worker)
                self.assertEqual(len(peers), 1)

        asyncio.run(run())

    def test_duplicate_endpoint_or_unavailable_clear_model_opens_only_fluent(self):
        async def run():
            async with publisher(self.root / "low_feed", self.low, fps=FPS) as low:
                high = self.root / "high_feed"
                high.write_bytes((self.root / "low_feed").read_bytes())
                with patch("haven_camera.shadow.ClearDetector") as detector:
                    async with self.start() as server:
                        worker = server.cameras[CAMERA]
                        self.assertIsNone(worker.replay)
                        await until(lambda: len(low) == 1)
                        detector.assert_not_called()
                async with publisher(high, self.high, fps=FPS) as main:
                    with patch(
                        "haven_camera.shadow.ClearDetector", side_effect=OSError
                    ):
                        async with self.start() as server:
                            worker = server.cameras[CAMERA]
                            self.assertIsNone(worker.replay)
                            self.assertEqual(server.health()["status"], "degraded")
                            await until(lambda: worker.counts["observed"] >= 16, 10)
                            self.check_fluent(worker)
                            self.assertEqual(len(low), 2)
                            self.assertFalse(main)

        asyncio.run(run())

    def test_restart_then_pause_during_recovery(self):
        asyncio.run(self.restart())

    async def restart(self):
        run = key = None
        for pause in (False, True):
            async with (
                self.paired_feeds(self.low, self.high) as (low, high),
                self.start() as server,
            ):
                worker = server.cameras[CAMERA]
                source, replay = worker.source, worker.replay
                if pause:
                    self.assertNotEqual(server.pilot.run_id, run)
                    self.assertEqual(self.feed.detail(key)["end_reason"], "restart")
                    self.assertEqual(
                        self.feed.detail(key)["report_stage"], "first_pass_only"
                    )
                await until(
                    lambda replay=replay: (
                        replay._busy and getattr(replay._busy._capture, "child", None)
                    ),
                    10,
                )
                child = replay._busy._capture.child
                run = server.pilot.run_id
                key = replay._busy.visit_id
                self.assertEqual((len(low), len(high)), (1, 1))
                if pause:
                    self.camera.enabled = False
                    await asyncio.to_thread(self.publish, 2)
                    await asyncio.wait_for(server.stopping.wait(), 3)
                with self.lock.open() as competing, self.assertRaises(BlockingIOError):
                    fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.assertIsNotNone(child.returncode)
            self.assertTrue(child.stdout.at_eof())
            self.assertTrue(replay._stopped)
            self.assertFalse(source._jobs or replay._queue or replay._ready)
            self.assertFalse(source.buffers[CAMERA, "main"].ring)
            self.assertTrue(
                all(t.done() for t in (*source._tasks.values(), *worker.tasks))
            )
            self.assertFalse(replay.counts["published"])
            with self.lock.open() as competing:
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
        async with self.start() as paused:
            self.assertFalse(paused.cameras or paused.pool)
            self.assertFalse((self.root / "legacy.sock").exists())
            self.assertEqual(self.feed.detail(key)["end_reason"], "restart")
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM camera_visit_streams").fetchone(),
                (0,),
            )
        self.assertEqual(len(self.feed.visits(CAMERA)["items"]), 2)
        self.client.publish.assert_not_called()

    def test_disconnect_clear_during_decode(self):
        asyncio.run(self.failure(disconnect=True))

    def test_clear_scan_timeout_does_not_hold_fluent(self):
        asyncio.run(self.failure(disconnect=False))

    async def failure(self, *, disconnect):
        async with (
            self.paired_feeds(self.low, self.high) as (low, high),
            self.start() as server,
        ):
            worker = server.cameras[CAMERA]
            source, replay = worker.source, worker.replay
            self.assertIsNone(replay.options["matcher"])
            self.assertIsNot(replay.backend.left, server.pool._cpu)
            self.assertIsNot(replay.backend.right, server.pool._cpu)
            entered = asyncio.Event()

            async def overload(*args):
                entered.set()
                await asyncio.Event().wait()

            if disconnect:
                await until(lambda: source._jobs, 10)
                self.assertEqual(len(high), 1)
                high[0].close()
                await until(lambda: source.buffers[CAMERA, "main"].epoch > 1, 5)
                await until(lambda: replay.counts["reset"])
            else:
                with patch.object(replay.backend, "detect_frame", overload):
                    await asyncio.wait_for(entered.wait(), 10)
                    await until(lambda: replay.counts["scan_timeout"])
            before = worker.counts["observed"]
            await until(lambda: worker.counts["observed"] >= before + 6)
            self.check_fluent(worker)
            self.assertEqual(len(low), 1)
            self.assertFalse(server.stopping.is_set() or source._jobs or replay._queue)
        self.assertTrue(replay._stopped)
        self.assertFalse(source.buffers[CAMERA, "main"].ring)
        self.assertTrue(all(t.done() for t in worker.tasks))


class SplitDetection(PilotCase):
    """Drive the guarded worker at exact source times, without reader processes."""

    def test_startup_loss_and_reconnect_in_one_visit(self):
        opt_in(self.camera)
        self.camera.detector = Detector(
            preferred="coral_usb", layout="tiles", periodic_ms=500
        )
        self.inventory.sources.append(
            Binding(camera="other", adapter="legacy", ref="other")
        )
        for name in ("low_feed", "high_feed"):
            (self.root / name).write_text(f"rtsp://127.0.0.1/{name}")
        self.publish(0)
        asyncio.run(self.switch())

    async def switch(self):
        from test_coral import Pipe, reply
        from test_detection import Recorded
        from test_shadow import Detector as FakeCpu

        from haven_camera.coral import CoralPool
        from haven_camera.cpu import CpuDetector
        from haven_camera.domain import Detection
        from haven_camera.tflite import TfliteDetector, WorkerError

        # The person is in the right tile. Lose that tile after a spurious
        # vehicle on the left. No part of the failed scan can reach history.
        person = (Detection("person", 0.75, (0.125, 0.25, 0.5, 0.75)),)
        cpu = Recorded((), (), (), (), *([(), person] * 3))
        cpu.size, cpu.manifest = CpuDetector.size, CpuDetector.manifest
        first = Pipe(
            reply(1),
            reply(2),
            reply(3),
            reply(4, 0),
            reply(5),
            reply(6, 0),
            reply(7, 2),
            b"",
        )
        second = Pipe(reply(1), reply(2, 0))
        attempts = iter([None, first, second])
        closed = []

        @asynccontextmanager
        async def connect(python, model):
            device = next(attempts)
            if device is None:
                raise WorkerError("initialization_failed")
            try:
                yield TfliteDetector(device, True)
            finally:
                closed.append(device)

        self.ms = 0
        with (
            patch("haven_camera.ingest.Supervisor._run", return_value=None),
            patch("haven_camera.ingest._now", lambda: self.ms),
            patch("haven_camera.shadow.millis", lambda: self.ms),
            patch(
                "haven_camera.shadow.CoralPool",
                partial(CoralPool, clock=lambda: self.ms / 1000),
            ),
            patch("haven_camera.shadow.CpuDetector", return_value=cpu),
            patch("haven_camera.clear_detector.CpuDetector", FakeCpu),
            patch("haven_camera.coral.tflite", connect),
        ):
            async with self.start() as server:
                worker = server.cameras[CAMERA]
                pool, replay = server.pool, worker.replay
                self.assertEqual(pool._cameras, {CAMERA})
                self.assertEqual(
                    (pool.active, pool.reason), ("cpu", "initialization_failed")
                )
                self.assertEqual(server.health()["status"], "degraded")
                async with worker.cycle:
                    await self.exercise(worker, pool)
                self.assertEqual(
                    len({cpu, replay.backend.left, replay.backend.right}), 3
                )
                self.assertEqual(closed, [first])
                self.assertEqual(pool.counts["starts"], 3)
                self.assertEqual(pool.counts["coral_frames"], 4)
                self.assertEqual(pool.counts["cpu_frames"], 5)
                stats = pool.load.read()["cameras"][CAMERA]
                self.assertEqual(stats["coral_calls"], 10)
                self.assertEqual(stats["cpu_calls"], 10)
                self.assertEqual(stats["fallback_scans"], 5)
                self.assertEqual(stats["wait_ms"]["samples"], 10)
                self.assertEqual(len(cpu.inputs), 10)
                self.assertEqual(worker.counts["gap"], 1)
                self.assertEqual(worker.counts["rate_limited"], 1)
                self.assertFalse(replay.counts["published"])
                self.client.publish.assert_not_called()
        self.assertEqual(closed, [first, second])
        self.assertEqual(pool.active, "closed")
        self.assertTrue(replay._stopped)
        self.assertFalse(worker.source.buffers[CAMERA, "main"].ring)

    async def exercise(self, worker, pool):
        from test_ingest import sample
        from test_ring import packet

        sub, main = (worker.source.buffers[CAMERA, r] for r in ("sub", "main"))

        async def frame(ms, level):
            self.ms = ms
            high = packet(ms)
            main.push(
                replace(
                    high,
                    header=high.header.model_copy(
                        update={"width": WIDTH * 2, "height": HEIGHT * 2}
                    ),
                ),
                ms,
            )
            low = sample(ms, width=WIDTH, data=bytes([level]) * (WIDTH * HEIGHT * 3))
            sub.push(
                replace(low, header=low.header.model_copy(update={"height": HEIGHT})),
                ms,
            )
            await worker.process(sub.take(ms))

        await frame(0, 0)
        await frame(1000, 0)  # Retry in the background while CPU scans.
        await frame(1500, 0)  # Periodic scan on a warm delegate.
        await frame(1600, 80)
        await frame(1700, 160)
        job = worker.replay._open
        writer = worker.store.path_config
        self.assertIs(job._camera, writer)
        self.assertEqual(writer.camera.detector.preferred, "coral_usb")
        profile = job._scanner._camera
        self.assertEqual(
            profile.camera.detector,
            writer.camera.detector.model_copy(update={"preferred": "cpu"}),
        )
        self.assertEqual(profile.mask_revision, writer.mask_revision)
        self.assertEqual(profile.objects, writer.objects)
        self.assertEqual(profile.min_score, writer.min_score)
        first = self.feed.detail(job.visit_id)
        self.assertEqual(first["report_stage"], "preliminary")
        await frame(1800, 80)  # Second tile fails. Retry both on CPU.
        self.assertEqual((pool.active, pool.reason), ("cpu", "worker_lost"))
        self.assertIs(worker.replay._open, job)
        await frame(1900, 160)  # A gap, never an empty scene or a safe replacement.
        self.assertIsNone(worker.replay._open)
        await frame(2200, 160)
        await frame(2800, 80)
        await frame(2900, 160)
        self.assertEqual((pool.active, pool.reason), ("coral_usb", None))
        (item,) = self.feed.visits(CAMERA)["items"]
        self.assertEqual(item["visit_id"], job.visit_id)
        after = self.feed.detail(job.visit_id)
        self.assertGreater(after["revision"], first["revision"])
        self.assertEqual(after["run_id"], first["run_id"])
        self.assertFalse(after["delivery_authorized"] or after["notice"])
        rows = after["observations"]
        self.assertTrue(any(o["kind"] == "gap" for o in rows))
        objects = [o for o in rows if o["kind"] == "object"]
        self.assertEqual({o["label"] for o in objects}, {"person"})
        self.assertEqual(
            [o["producer"]["adapter_id"] for o in objects],
            ["coral_usb", "cpu", "cpu", "cpu", "coral_usb"],
        )
