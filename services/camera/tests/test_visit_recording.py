"""Guarded original capture with synthetic media, disposable history and no delivery."""

import asyncio
import fcntl
import os
import tempfile
import threading
import unittest
from contextlib import asynccontextmanager, nullcontext
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from test_clear_replay import make_feeds
from test_event_recording import frames
from test_pilot import CAMERA, EXTRAS, PilotCase
from test_rtsp_visit import FPS, MODEL, sequence
from test_shadow import until
from test_stream_source import inputs

from haven_camera import recording, recording_store
from haven_camera.domain import Detection
from haven_camera.media_volume import StoragePressure
from haven_camera.recording import RecordingLimits
from haven_camera.settings import (
    Activity,
    Detector,
    Media,
    Settings,
    redacted_template,
    resolve,
)
from haven_camera.settings_io import SettingsError
from haven_camera.visit_feed import utcnow
from haven_camera.visits import VisitPolicy


def enable(camera, binding):
    camera.masks.clear()
    binding.masks.clear()
    binding.allow_clips = True
    camera.media = Media(save_clips=True)
    camera.local_recording = True
    camera.capture.detect_fps = 10
    binding.rtsp.sub.timing = binding.rtsp.main.timing = None


class RecordingSettings(unittest.TestCase):
    def test_explicit_guard_and_both_sources_of_masks(self):
        draft, inventory = inputs()
        camera = draft.cameras[0]
        binding = inventory.sources[0]
        self.assertFalse(camera.local_recording)
        self.assertNotIn("local_recording", camera.model_dump())
        exclusions = list(camera.masks)
        camera.enabled = True
        enable(camera, binding)
        with self.assertRaises(SettingsError):
            resolve(draft, inventory)
        draft.mode, draft.owner = "production", "pilot"
        resolve(draft, inventory)
        self.assertNotIn("local_recording", redacted_template(draft)["cameras"][0])
        self.assertEqual(
            Settings.model_validate_json(draft.model_dump_json(exclude_unset=True)),
            draft,
        )
        binding.allow_stills = True
        for obj, name, value in (
            (camera, "masks", exclusions),
            (binding, "masks", exclusions),
            (camera, "clear_replay", True),
            (camera, "ha_inputs", binding.ha_inputs),
            (camera.recognition, "enabled", True),
            (camera.audio, "enabled", True),
            (camera.capture, "pre_roll_s", 0),
            (camera.media, "save_stills", True),
            (camera.media, "save_clips", False),
            (binding, "allow_clips", False),
            (draft, "owner", "legacy"),
            (draft, "delivery", "agent"),
            (draft, "cameras", [camera, camera.model_copy(deep=True)]),
        ):
            with (
                self.subTest(name=name),
                patch.object(obj, name, value),
                self.assertRaises(SettingsError),
            ):
                resolve(draft, inventory)


class Originals(PilotCase):
    def setUp(self):
        super().setUp()
        enable(self.camera, self.inventory.sources[0])
        self.camera.capture.ring_mib = 64
        self.camera.detector.activity = Activity(focus=True)

    def read(self, server, visit):
        (key,) = self.db.execute(
            "SELECT id FROM camera_recordings WHERE visit_id=%s AND end_ms IS NOT NULL",
            (visit,),
        ).fetchone()
        return recording_store.read(server.evidence, CAMERA, visit, key)

    def fluent_only(self, worker):
        self.assertFalse(worker.faces or worker.replay or worker.recording)
        counts = worker.load.read()["cameras"][CAMERA]
        if not worker.deferred:
            self.assertEqual(
                (counts["clear_cpu_calls"], counts["clear_samples"]), (0, 0)
            )
        if not self.camera.recognition.enabled or not worker.deferred:
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM camera_visit_faces").fetchone(),
                (0,),
            )
        self.assertEqual(
            self.db.execute(
                "SELECT DISTINCT status FROM camera_visit_outbox"
            ).fetchall(),
            [("history",)],
        )
        self.client.publish.assert_not_called()
        self.assertFalse(list(self.media.rglob("*.blob")))


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "pinned CPU model and generated RTSP",
)
class Paced(Originals):
    quiet_s = 12

    def test_cpu_loopback(self):
        positions = (
            [None] * (3 * FPS)
            + list(range(154, 290, 6))
            + [None] * (self.quiet_s * FPS)
        )
        low, high = sequence(positions), sequence(positions, scale=2)

        async def run():
            async with self.paired_feeds(low, high) as (preview, main):
                await self.exercise("h264")
                self.assertEqual((len(preview), len(main)), (1, 1))

        asyncio.run(run())

    def test_simulated_coral_hevc_and_silent_tick(self):
        from test_visit_replay import full_feeds

        from haven_camera.cpu import CpuDetector
        from haven_camera.tflite import manifest

        @asynccontextmanager
        async def simulated(python, model):
            detector = await asyncio.to_thread(CpuDetector, Path(MODEL))
            detector.manifest = manifest(usb=True)
            yield detector

        self.camera.detector.preferred = "coral_usb"
        self.camera.detector.layout = "tiles"
        # This fixture repeats one identical person frame. Scan every sample
        # so duplicate suppression does not turn it into one tentative box.
        self.camera.detector.activity = None
        self.camera.detector.motion = False
        sub, main = full_feeds(self.root)
        paths = {"low_feed": sub, "high_feed": main}
        with (
            patch(
                "haven_camera.video.endpoint", side_effect=lambda root, ref: paths[ref]
            ),
            patch("haven_camera.coral.tflite", simulated),
        ):
            asyncio.run(self.exercise("hevc"))

    async def exercise(self, codec):
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.publish(0)
        with (
            patch("haven_camera.shadow.ClearDetector") as clear,
            patch("haven_camera.ingest.Supervisor._recovery") as decode,
            patch("haven_camera.face_socket.SocketMatcher.match") as match,
            patch("haven_camera.shadow.ReplayEvidence") as paired,
        ):
            async with self.start() as server:
                worker = server.cameras[CAMERA]
                await until(
                    lambda: (
                        worker.events
                        and (
                            worker.events.counts["started"]
                            or worker.events.counts["failed"]
                            or server.failure
                            or worker.status == "ended"
                        )
                    ),
                    12,
                )
                self.assertTrue(
                    worker.events.counts["started"],
                    (
                        server.failure,
                        worker.stream_metrics(),
                        worker.counts,
                        worker.events.health(),
                    ),
                )
                (row,) = self.feed.visits(CAMERA)["items"]
                visit = row["visit_id"]
                first = self.feed.detail(visit)
                self.assertEqual(first["report_stage"], "preliminary")
                self.assertFalse(first["notice"] or first["delivery_authorized"])
                self.assertEqual(
                    {o["producer"]["adapter_id"] for o in first["observations"]},
                    {self.camera.detector.preferred},
                )
                self.assertEqual(
                    self.db.execute("SELECT state FROM camera_evidence").fetchall(),
                    [("writing",)],
                )
                self.fluent_only(worker)
                await until(
                    lambda: (
                        worker.events.counts["published"]
                        or worker.events.counts["failed"]
                        or server.failure
                    ),
                    19,
                )
                self.assertFalse(server.failure)
                self.assertEqual(
                    worker.events.counts["published"], 1, worker.events.health()
                )
                after = self.feed.detail(visit)
                self.assertEqual(
                    (after["report_stage"], after["end_reason"]),
                    ("first_pass_only", "quiet"),
                )
                self.assertGreater(after["revision"], first["revision"])
                self.assertEqual((after["clips"], after["face_evidence"]), ([], []))
                self.assertEqual(
                    [b.counts["opens"] for b in worker.source.buffers.values()], [1, 1]
                )
                if self.camera.detector.motion:
                    self.assertGreater(worker.counts["motion_windows"], 0)
                    self.assertEqual(
                        worker.load.read()["cameras"][CAMERA]["first_report_ms"][
                            "samples"
                        ],
                        1,
                    )
                self.fluent_only(worker)
                with self.read(server, visit) as video:
                    self.assertTrue(video.segments, (video, worker.events.health()))
                    self.assertEqual(video.segments[0].codec, codec)
                    self.assertTrue(
                        await asyncio.to_thread(frames, video.segments[0].path)
                    )
                    self.assertFalse(video.dropped)
                    self.assertGreater(video.end_ms - video.start_ms, 4000)
                    self.assertEqual(
                        (first["started_at"] - video.review_at).total_seconds(), 3
                    )
                    self.assertLess(
                        sum(g.end_ms - g.start_ms for g in video.gaps), 3100
                    )
                    print(
                        codec,
                        worker.stream_metrics(),
                        worker.events.health(),
                        worker.load.read()["cameras"][CAMERA]["first_report_ms"],
                    )
                if worker.deferred:
                    await self.check_replay(worker, visit, after, video)
            for action in (clear, decode, match, paired):
                action.assert_not_called()


class Timeline(Originals):
    """Control both clocks while using the ordinary buffers, scanner, tracker and SQL."""

    ticks = 460

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name), ticks=cls.ticks, masks=())

    @asynccontextmanager
    async def session(self, codec="h264", *, missing=False, post=3, restart=False):
        from test_visit_replay import Tile

        self.ms = 0
        self.index = 0
        self.cpu = Tile()
        self.camera.detector = Detector(preferred="cpu", motion=False)
        self.camera.capture.post_roll_s = post
        if not restart:
            self.publish(0)
        (low, high), (self.high, self.low) = self.feeds[codec]
        paths = {
            "low_feed": low.source,
            "high_feed": low.source if missing else high.source,
        }

        async def hold(*args):
            await asyncio.Event().wait()

        with (
            patch(
                "haven_camera.video.endpoint", side_effect=lambda root, ref: paths[ref]
            ),
            patch("haven_camera.ingest.Supervisor._run", hold),
            patch("haven_camera.ingest._now", lambda: self.ms),
            patch("haven_camera.shadow.millis", lambda: self.ms),
            patch("haven_camera.shadow.CpuDetector", return_value=self.cpu),
            patch("haven_camera.shadow.ClearDetector") as clear,
            patch("haven_camera.ingest.Supervisor._recovery") as decode,
            (
                nullcontext()
                if self.camera.recognition.enabled
                else patch("haven_camera.face_socket.SocketMatcher.match")
            ) as match,
        ):
            async with self.start() as server:
                self.server = server
                worker = self.worker = server.cameras[CAMERA]
                await until(lambda: worker.events)
                self.events = worker.events
                self.sub = worker.source.buffers[CAMERA, "sub"]
                self.main = self.events.main
                start = utcnow()
                for buffer in worker.source.buffers.values():
                    buffer._fixture_utc = start
                worker.store.clock = worker.evidence.clock = lambda: (
                    start + timedelta(milliseconds=self.ms)
                )
                async with worker.cycle:
                    yield
                    self.fluent_only(worker)
            clear.assert_not_called()
            decode.assert_not_called()
            if match is not None:
                match.assert_not_called()
            self.assertTrue(
                all(t.done() for t in (*worker.tasks, *worker.source._tasks.values()))
            )
            self.assertFalse(self.events._windows)
            if self.main:
                self.assertIsNone(self.main.ring.recording)
                self.assertIsNone(self.main.ring.waiting)
            self.assertFalse(list(self.media.rglob("*.pending")))
            with self.lock.open() as competing:
                fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)

    async def scan(self, tick, label=None):
        self.ms = tick * 100
        while self.index <= tick:
            if self.main:
                sample = self.high[self.index]
                self.main.push(sample, sample.header.arrival_ms)
            sample = self.low[self.index]
            self.sub.push(sample, sample.header.arrival_ms)
            self.index += 1
        self.cpu.rows = [Detection(label, 0.92, (0.3, 0.4, 0.5, 0.6))] if label else []
        await asyncio.wait_for(self.worker.process(self.sub.take(self.ms)), 2)
        return self.worker.recorder._visit

    async def confirm(self):
        self.assertIsNone(await self.scan(34, "person"))
        self.assertFalse(self.events.counts["triggered"])
        self.assertFalse(self.feed.visits(CAMERA)["items"])
        visit = await self.scan(35, "person")
        self.assertTrue(visit)
        self.assertEqual(self.events.counts["triggered"], 1)
        self.assertEqual(self.feed.detail(visit)["report_stage"], "preliminary")
        return visit

    async def drained(self, expected=1):
        await until(lambda: not self.events._windows, 8)
        self.assertEqual(
            self.events.counts["published"], expected, self.events.health()
        )
        self.assertFalse(self.server.stopping.is_set())


class Timed(Timeline):
    def test_confirmed_arrivals_bridge_quiet_gaps_and_ring_eviction(self):
        asyncio.run(self.arrivals())

    async def arrivals(self):
        async with self.session("hevc"):
            visit = await self.confirm()
            await self.scan(70)
            self.assertEqual(self.feed.detail(visit)["state"], "settling")
            await self.scan(105, "animal")
            self.assertEqual(await self.scan(106, "animal"), visit)
            await self.scan(179, "vehicle")
            for tick in range(180, 351, 10):
                self.assertEqual(await self.scan(tick, "vehicle"), visit)
            await self.scan(352, "vehicle")  # Confirmed, between SQL heartbeats.
            self.assertFalse(self.worker.recorder.recorded)
            self.assertGreater(self.main.ring.oldest_ms, 25000)
            await self.scan(390)
            self.assertFalse(self.events.counts["published"])
            self.assertEqual(self.feed.detail(visit)["state"], "settling")
            self.assertIsNone(await self.scan(431))
            await self.drained()
            report = self.feed.detail(visit)
            self.assertEqual(report["report_stage"], "first_pass_only")
            self.assertEqual(
                {o["label"] for o in report["observations"]},
                {"person", "animal", "vehicle"},
            )
            with self.read(self.server, visit) as video:
                self.assertEqual(
                    (video.start_ms, video.end_ms, video.lead_in_ms), (500, 38200, 500)
                )
                self.assertFalse(video.dropped or video.gaps)
                (segment,) = video.segments
                self.assertEqual(len(frames(segment.path)), len(segment.packets))
                self.assertLessEqual(
                    len(segment.packets), 384
                )  # Allow reordered dependencies only.

    def test_overlapping_continuation_keeps_both_prefixes_and_tails(self):
        asyncio.run(self.continuation())

    async def continuation(self):
        async with self.session():
            self.worker.store.policy = VisitPolicy(maximum_s=10)
            first = await self.confirm()
            await until(lambda: self.events.counts["started"])
            for t in range(45, 135, 10):
                await self.scan(t, "person")
            second = await self.scan(135, "person")
            self.assertNotEqual(first, second)
            self.assertEqual(self.feed.detail(first)["end_reason"], "limit")
            self.assertEqual(
                self.db.execute(
                    "SELECT previous_id FROM camera_visits WHERE id=%s", (second,)
                ).fetchone(),
                (first,),
            )
            self.assertEqual(self.events.health()["in_flight"], 2)
            self.assertEqual(self.events.counts["started"], 1)
            await self.scan(145, "person")
            await self.scan(170)
            await self.scan(226)
            await self.drained(2)
            for key, start, end in [(first, 500, 15500), (second, 10500, 17500)]:
                with self.read(self.server, key) as video:
                    self.assertEqual((video.start_ms, video.end_ms), (start, end))
                    self.assertFalse(video.gaps or video.dropped)

    def test_long_tail_and_third_visit_under_pressure(self):
        asyncio.run(self.burst())

    async def burst(self):
        async with self.session(post=20):
            first = await self.confirm()
            await until(lambda: self.events.counts["started"])
            self.assertIsNone(await self.scan(116))
            self.assertEqual(self.feed.detail(first)["end_reason"], "quiet")
            self.assertFalse(self.events.counts["published"])
            await self.scan(120, "animal")
            second = await self.scan(121, "animal")
            await self.scan(210, "vehicle")
            third = await self.scan(211, "vehicle")
            self.assertEqual(self.events.health()["in_flight"], 2)
            self.assertEqual(self.events.counts["busy"], 1)
            await self.scan(340)
            await self.drained(2)
            for visit, end in ((first, 23500), (second, 32100)):
                with self.read(self.server, visit) as video:
                    self.assertEqual(video.end_ms, end)
                    self.assertFalse(video.gaps)
            self.assertEqual(self.feed.detail(third)["report_stage"], "first_pass_only")
            self.assertEqual(self.events.counts["failed"], 1)
            self.assertEqual(len(self.feed.visits(CAMERA)["items"]), 3)

    def test_low_space_never_retries_a_heartbeat(self):
        asyncio.run(self.unavailable())

    async def unavailable(self):
        with patch(
            "haven_camera.evidence.EvidenceStore._space", side_effect=StoragePressure
        ):
            async with self.session():
                key = await self.confirm()
                await self.drained(0)
                self.assertEqual(self.events.counts["storage_pressure"], 1)
                await self.after_failure(key)

    def test_duplicate_reader_declines_only_the_original(self):
        asyncio.run(self.duplicate())

    async def duplicate(self):
        async with self.session(missing=True):
            self.assertEqual(self.events.counts["unavailable"], 1)
            self.assertEqual(self.server.health()["status"], "degraded")
            await self.after_failure(await self.confirm())

    async def after_failure(self, key):
        revision = self.feed.detail(key)["revision"]
        for t in (45, 55, 65):
            self.assertEqual(await self.scan(t, "person"), key)
        await self.scan(150)
        await self.drained(0)
        self.assertEqual(self.events.counts["triggered"], 1)
        self.assertEqual(self.events.counts["failed"], 1)
        after = self.feed.detail(key)
        self.assertEqual(after["report_stage"], "first_pass_only")
        self.assertGreater(after["revision"], revision)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_recordings").fetchone(), (0,)
        )

    def test_bounded_stall_drops_until_key_without_stalling_reports(self):
        asyncio.run(self.slow_writer())

    async def slow_writer(self):
        gate = asyncio.Event()
        exchange = recording._exchange

        async def delay(*args, **kwargs):
            await gate.wait()
            return await exchange(*args, **kwargs)

        limits = RecordingLimits(queue_packets=64, queue_bytes=64 << 10)
        with (
            patch("haven_camera.recording._exchange", delay),
            patch("haven_camera.visit_recording.RecordingLimits", return_value=limits),
            patch("haven_camera.recording_store.RecordingLimits", return_value=limits),
        ):
            async with self.session():
                visit = await self.confirm()
                await until(lambda: self.events.counts["started"])
                first = self.feed.detail(visit)
                for i in range(36, 159):
                    await self.scan(i, "person")
                current = self.feed.detail(visit)
                self.assertGreater(current["revision"], first["revision"] + 10)
                counts = self.server.health()["cameras"][CAMERA]["counts"]
                self.assertEqual(counts["recording_pending_packets"], 64)
                self.assertLessEqual(
                    counts["recording_pending_bytes"], limits.queue_bytes
                )
                self.assertEqual(counts["recording_dropped"], 95)
                gate.set()
                await until(lambda: not self.main.ring.recording.pending_bytes)
                await self.scan(170, "person")
                await self.scan(201)
                await until(lambda: not self.main.ring.recording.queue.writable)
                await self.scan(251)
                await self.drained()
                with self.read(self.server, visit) as video:
                    self.assertEqual(video.dropped, 96)
                    self.assertEqual(len(video.segments), 2)
                    self.assertTrue(video.gaps)
                    self.assertEqual(video.segments[1].packets[0].observed_ms, 16000)
                    self.assertEqual(video.gaps[-1].end_ms, 16000)
                self.assertEqual(self.events.counts["peak_packets"], 64)

    def test_stalled_reservation_and_timed_out_writer_preserve_first_pass(self):
        asyncio.run(self.blocked())

    async def blocked(self):
        entered, release = threading.Event(), threading.Event()

        def slow_space(*args, **kwargs):
            entered.set()
            if not release.wait(4):
                raise AssertionError("Fluent blocked behind disk check")

        limits = RecordingLimits(write_ms=100)
        async with self.session():
            with (
                patch.object(self.worker.evidence, "_space", slow_space),
                patch(
                    "haven_camera.recording._exchange", side_effect=asyncio.TimeoutError
                ),
                patch(
                    "haven_camera.visit_recording.RecordingLimits", return_value=limits
                ),
                patch(
                    "haven_camera.recording_store.RecordingLimits", return_value=limits
                ),
            ):
                key = await self.confirm()
                try:
                    await until(entered.is_set)
                    self.assertEqual(await self.scan(40), key)
                finally:
                    release.set()
                await self.drained(0)
                self.assertEqual(self.events.counts["started"], 1)
                await self.after_failure(key)

    def test_guard_loss_while_sealing_prevents_publication(self):
        asyncio.run(self.lost_guard())

    async def lost_guard(self):
        from haven_camera import recording_files

        seal = recording_files.seal

        def withdraw(*args):
            result = seal(*args)
            self.guard.close()
            return result

        with patch.object(recording_files, "seal", side_effect=withdraw) as sealed:
            async with self.session():
                key = await self.confirm()
                await self.scan(116)
                await until(lambda: not self.events._windows)
                sealed.assert_called_once()
                self.assertEqual(self.events.counts["failed"], 1)
                self.assertEqual(
                    self.feed.detail(key)["report_stage"], "first_pass_only"
                )
                self.assertEqual(
                    self.db.execute("SELECT count(*) FROM camera_evidence").fetchone(),
                    (0,),
                )
                self.assertFalse(list(self.media.rglob("*.event")))
                await asyncio.wait_for(self.server.stopping.wait(), 3)

    def test_shutdown_during_write_drains_child_before_releasing_guard(self):
        asyncio.run(self.shutdown())

    async def shutdown(self):
        entered = asyncio.Event()
        children = []

        async def stall(child, *args, **kwargs):
            children.append(child)
            entered.set()
            await asyncio.Event().wait()

        with patch("haven_camera.recording._exchange", stall):
            async with self.session():
                visit = await self.confirm()
                await asyncio.wait_for(entered.wait(), 4)
                with self.lock.open() as competing, self.assertRaises(BlockingIOError):
                    fcntl.flock(competing, fcntl.LOCK_EX | fcntl.LOCK_NB)
                self.camera.enabled = False
                await asyncio.to_thread(self.publish, 1)
                await asyncio.wait_for(self.server.stopping.wait(), 3)
        (child,) = children
        self.assertIsNotNone(child.returncode)
        self.assertTrue(child.stdout.at_eof())
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_evidence").fetchone(), (0,)
        )
        async with self.start() as paused:
            self.assertFalse(paused.cameras)
            self.assertEqual(self.feed.detail(visit)["end_reason"], "restart")
