"""Generated video, scripted detections and disposable Fluent history only."""

import asyncio
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from test_clear_replay import MARGINS, MASKS, PLANE, Timeline, make_feeds
from test_replay_capacity import EXTRAS
from test_settings_store import PostgresCase

if EXTRAS:
    import av
    from PIL import Image, ImageDraw
    from replay_capacity import TrialPool, mux
    from replay_reuse import Reuse
    from replay_worker import experiment
    from stream_choice import PLANE as FULL
    from stream_choice import encoder
    from test_detection import Recorded

    from haven_camera.benchmark import camera
    from haven_camera.clear_replay import _Invalid
    from haven_camera.clear_worker import HEAP_SUPPORTED
    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scan, Scanner, StaleFrame
    from haven_camera.domain import Signal
    from haven_camera.ingest import Limits, Supervisor
    from haven_camera.panorama import person
    from haven_camera.settings import Inventory, Settings
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, START, box
    from haven_camera.video import RingLimits, Stream
    from haven_camera.visit_feed import VisitFeed
    from haven_camera.visit_replay import VisitReplay
    from haven_camera.visit_tracks import TrackRecorder
    from haven_camera.visits import DEFAULT_POLICY, VisitPolicy, VisitStore

    PERSON = box(0.28)
    OTHER = box(0.72)
    DOG = replace(box(0.72, "animal"), animal_type="dog")

    class Tile(Recorded):
        """Return fixed model outputs in the padded 144 x 72 tile coordinates."""

        manifest, size = CpuDetector.manifest, CpuDetector.size
        _busy = False

        async def detect(self, image, deadline):
            return self.rows

    class Script(TrialPool):
        def __init__(self, start, camera):
            self.start = start
            self.spans = []
            self.timeout = None
            with patch("replay_capacity.CpuDetector", return_value=Tile()):
                super().__init__([camera], Path("unused"), Tile(), parallel=True)

        async def detect_frame(self, source, images, current, deadline):
            tick = (source.observed_ms - self.start) // 100
            if tick == self.timeout:
                raise asyncio.TimeoutError
            for tile, offset in ((self._cpu, 0), (self.partner, 112)):
                tile.rows = []
                for left, right, row in self.spans:
                    x, y, u, v = row.box
                    if left <= tick < right and ((x + u) < 1) == (offset == 0):
                        rect = (
                            (x * 256 - offset) / 144,
                            0.25 + y / 2,
                            (u * 256 - offset) / 144,
                            0.25 + v / 2,
                        )
                        tile.rows.append(replace(row, box=rect))
            return await super().detect_frame(source, images, current, deadline)

    def full_feeds(root, marker=None, *, main_codec="hevc", repeat=False):
        # Repeat generated closed keyframes on both presentation clocks.
        # The optional longer appearance lets a Clear chunk start before exit.
        sub, main = root / "sub.ts", root / "main.ts"
        for path, fps, codec in ((sub, 10, "h264"), (main, 20, main_codec)):
            packets = []
            for visible in (False, True):
                image = Image.new("RGB", FULL.main, "#b9bec1")
                draw = ImageDraw.Draw(image)
                draw.rectangle((0, 700, 7680, 1399), fill="#648150")
                draw.rectangle((0, 1400, 7680, 2160), fill="#87877f")
                if visible:
                    person(draw, 3000, 800, 1030)
                    if marker and path == main:
                        marker(image)
                video = encoder(path == main, 28, codec=codec)
                picture = av.VideoFrame.from_image(image).reformat(
                    video.width, video.height, format="yuv420p"
                )
                picture.pts = 0
                packets.extend(video.encode(picture))
                packets.extend(video.encode(None))
            blank, visitor = packets
            scene = [blank] * (fps // 2)
            if repeat:
                scene += [visitor] * (4 * fps) + [blank] * (4 * fps)
            mux(path, codec, fps, scene + [visitor] * fps + [blank] * (3 * fps))
        return sub, main

    class Reused(VisitReplay):
        async def _drain(self, job):
            adapter = Reuse(self.capture)
            job._capture = adapter
            if reason := await adapter.run(job, job.wake, job.receive):
                raise _Invalid(reason)


class ReplayFixture:
    plane = PLANE

    def setUp(self):
        super().setUp()
        self.children = []
        self.feed = VisitFeed(self.db)

        @asynccontextmanager
        async def launch(module):
            self.assertEqual(module, "haven_camera.unpack")
            async with experiment(
                True, bands=True, heap=True, overlap=True, reuse=True
            ) as child:
                self.children.append(child)
                yield child

        mock = patch("haven_camera.recovery.worker", launch)
        mock.start()
        self.addCleanup(mock.stop)

    async def start(
        self, codec="h264", *, policy=None, drop=None, reuse=True, pilot=None
    ):
        clock = self.clock = Timeline(*self.feeds[codec], drop=drop)
        mock = patch("haven_camera.ingest._now", lambda: clock.now)
        mock.start()
        self.addCleanup(mock.stop)
        clock.capture._limits = Limits(decoders=1, decode_ms=10000)
        clock.main.ring.limits = RingLimits(
            seconds=28, bytes=64 << 20, packet_jitter_ms=25
        )
        for b in (clock.main, clock.sub):
            b._fixture_utc = START - timedelta(milliseconds=clock.start)
        self.now = START
        self.writer = VisitStore(
            self.db,
            self.plane.camera,
            1,
            pilot=pilot,
            inventory=self.inventory,
            policy=policy or DEFAULT_POLICY,
            clock=lambda: self.now,
        )
        self.writer.recover()
        self.recorder = TrackRecorder(self.writer)
        self.tracker = Tracker(self.plane.camera)
        self.pool = Script(clock.start, self.plane.camera)
        await self.pool.__aenter__()
        self.addAsyncCleanup(self.pool.__aexit__, None, None, None)
        self.queue = (Reused if reuse else VisitReplay)(
            self.recorder,
            clock.capture,
            self.plane,
            self.pool,
            recognize=pilot is not None,
            **MARGINS,
        )
        self.scan(5)

    def scan(self, tick, *rows, reason="always"):
        self.now = START + timedelta(milliseconds=100 * tick)
        frame = self.clock.until(100 * tick)
        source = frame.timestamp()
        update = (
            self.tracker.gap(source)
            if reason == "gap"
            else self.tracker.update(
                Scan(source, PRODUCER, reason, int(reason != "quiet"), rows)
            )
        )
        visit = self.recorder.observe(update)
        self.queue.observe(frame, update)
        return visit

    def burst(self, tick=10, *rows):
        subjects = rows or (PERSON,)
        self.scan(tick, *subjects)
        visit = self.scan(tick + 1, *subjects)
        self.scan(tick + 3, *subjects)
        self.scan(tick + 23)
        return visit

    def snapshot(self):
        return self.db.execute("""
            SELECT (SELECT jsonb_agg(v ORDER BY id) FROM camera_visits v),
                   (SELECT jsonb_agg(o ORDER BY id) FROM camera_observations o),
                   (SELECT jsonb_agg(m ORDER BY id) FROM camera_visit_members m),
                   (SELECT jsonb_agg(p ORDER BY member_id) FROM camera_member_paths p),
                   (SELECT jsonb_agg(r ORDER BY position) FROM camera_visit_outbox r),
                   (SELECT count(*) FROM camera_visit_faces),
                   (SELECT count(*) FROM camera_evidence)
        """).fetchone()

    async def process(self, reason="complete"):
        before = self.snapshot()
        staged = await asyncio.wait_for(self.queue.process(), 10)
        self.assertEqual(before, self.snapshot())
        self.assertEqual(before[-2:], (0, 0))
        self.assertFalse(self.clock.capture._jobs)
        self.assertTrue(all(c.returncode is not None for c in self.children))
        self.assertGreater(self.queue.counts[reason], 0, self.queue.counts)
        self.assertEqual(staged is not None, reason == "complete")
        return staged

    async def full_size(self, plane, *, pilot=None, marker=None, publish=None):
        model = Path(os.environ["HAVEN_CAMERA_TEST_MODEL"])
        with tempfile.TemporaryDirectory() as tmp:
            sub, main = await asyncio.to_thread(full_feeds, Path(tmp), marker)
            inputs = [
                Stream(
                    camera=plane.camera,
                    role="sub",
                    source=sub,
                    masks=MASKS,
                    detect_fps=10,
                ),
                Stream(
                    camera=plane.camera,
                    role="main",
                    source=main,
                    masks=MASKS,
                    ring=RingLimits(seconds=28, bytes=64 << 20),
                ),
            ]
            store = VisitStore(
                self.db, plane.camera, 1, inventory=self.inventory, pilot=pilot
            )
            store.recover()
            recorder = TrackRecorder(store)
            tracker = Tracker(plane.camera)
            scanner = Scanner(store.path_config, CpuDetector(model))
            async with (
                TrialPool(
                    [plane.camera], model, CpuDetector(model), parallel=True
                ) as pool,
                Supervisor(inputs, Limits(reconnect=False, decoders=1)) as capture,
            ):
                queue = Reused(
                    recorder,
                    capture,
                    plane,
                    pool,
                    recognize=pilot is not None,
                    **MARGINS,
                )
                while frame := await capture.next():
                    scan = await scanner.scan(
                        frame,
                        current=capture.current,
                        deadline=asyncio.get_running_loop().time() + 0.4,
                    )
                    update = tracker.update(scan)
                    recorder.observe(update)
                    queue.observe(frame, update)
                before = self.snapshot()
                staged = await asyncio.wait_for(queue.process(), 12)
                self.assertEqual(self.snapshot(), before)
                self.assertIsNotNone(staged, queue.counts)
                self.assertEqual(
                    staged.visit_id,
                    self.feed.visits(plane.camera)["items"][0]["visit_id"],
                )
                self.assertEqual(len(staged.members), 1)
                self.assertGreater(len(pool.clear_pairs), 10)
                self.assertEqual(
                    {r.sighting.detection.label for r in staged.observations},
                    {"person"},
                )
                if publish:
                    publish(queue, staged)
                return staged


@unittest.skipUnless(EXTRAS and HEAP_SUPPORTED, "requires CPU, video and glibc")
class VisitReplayCase(ReplayFixture, PostgresCase, unittest.IsolatedAsyncioTestCase):
    history = None

    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name), ticks=1000)

    def setUp(self):
        super().setUp()
        config = camera(preferred="cpu", motion=False, layout="tiles")
        config.camera.masks = list(MASKS)
        config.binding.main_stream = True
        self.draft = Settings(
            schema_version=1, mode="replay", delivery="dry_run", cameras=[config.camera]
        )
        self.inventory = Inventory(
            schema_version=1,
            sources=[config.binding],
            visit_history=self.history,
            reserve_bytes=8192,
        )
        self.publish(0)


class StagingTests(VisitReplayCase):
    async def test_left_before_decode_extra_animal_closed_visit_no_pixels_or_writes(
        self,
    ):
        await self.start("hevc")
        visit = self.burst()
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        self.now = START + timedelta(seconds=10)
        self.writer.tick()
        original = self.feed.detail(visit)
        self.assertEqual(original["end_reason"], "quiet")
        job = self.queue._queue[0]
        staged = await self.process()
        self.assertEqual(
            (staged.visit_id, staged.visit_revision), (visit, original["revision"])
        )
        self.assertFalse(staged.faces)
        self.assertEqual(job.counts["crops"], 0)
        self.assertEqual(staged.run_id, self.writer.run_id)
        self.assertEqual(staged.settings_revision, 1)
        self.assertEqual(staged.mask_revision, self.writer.path_mask_revision)
        t = self.clock.start
        self.assertEqual(
            (staged.trigger.observed_ms, staged.end_ms), (t + 1100, t + 1301)
        )
        self.assertEqual(
            (staged.covered_from_ms, staged.covered_to_ms), (t + 600, t + 1801)
        )
        self.assertIs(staged.trigger.session, self.clock.sub.session)
        self.assertEqual(len(staged.members), 1)
        self.assertEqual(len({r.track_id for r in staged.observations}), 2)
        self.assertEqual(
            {r.sighting.detection.label for r in staged.observations},
            {"person", "animal"},
        )
        for item in staged.observations:
            stamp = item.sighting.source
            self.assertIs(stamp.session, self.clock.main.session)
            self.assertEqual((stamp.stream, stamp.epoch), ((PLANE.camera, "main"), 1))
            self.assertFalse(hasattr(stamp, "rgb") or hasattr(stamp, "sample"))
        self.assertIsNone(await self.queue.process())

    async def test_long_overlap_during_replay_drains_past_ring_expiry(self):
        await self.start()
        self.pool.spans = [(10, 925, PERSON), (910, 925, DOG)]
        animal = replace(DOG, animal_type=None)
        self.scan(10, PERSON)
        visit = self.scan(11, PERSON)
        job = self.queue._open
        task = asyncio.create_task(self.queue.process())
        await asyncio.sleep(0)
        with self.assertRaises(RuntimeError):
            await self.queue.process()
        for tick in range(12, 925):
            self.assertEqual(
                self.scan(tick, PERSON, *([animal] if tick >= 910 else [])), visit
            )
            if tick % 50 == 0:
                # Simulate paced input without wall-clock waits for every frame.
                while (
                    job._cursor < self.clock.start + (tick - 23) * 100
                    and not task.done()
                ):
                    await asyncio.sleep(0.005)
                self.assertFalse(task.done(), self.queue.counts)
        self.assertEqual(len(self.feed.detail(visit)["members"]), 2)
        self.assertFalse(task.done())
        self.scan(945)
        before = self.snapshot()
        result = await asyncio.wait_for(task, 10)
        self.assertEqual(before, self.snapshot())
        self.assertIsNotNone(result, self.queue.counts)
        self.assertEqual(result.visit_id, visit)
        self.assertGreater(self.clock.main.ring.oldest_ms, result.covered_from_ms)
        self.assertEqual(len(self.children), 16)
        self.assertEqual(len({r.track_id for r in result.observations}), 2)
        self.assertEqual(
            sum(r.sighting.detection.label == "person" for r in result.observations),
            914,
        )
        self.assertEqual(
            sum(r.sighting.detection.label == "animal" for r in result.observations), 14
        )
        self.assertFalse(self.clock.capture._jobs)

        # Revisit all 928 measurements without exceeding the visit's 512
        # selected sightings. The last arrival now has species evidence.
        revision = self.queue.publish(result)
        self.assertEqual(revision, result.visit_revision + 1)
        detail = self.feed.detail(visit)
        self.assertEqual(len(detail["members"]), 2)
        self.assertLess(len(detail["observations"]), 100)
        self.assertTrue(all(row["source"] == "clear" for row in detail["observations"]))
        page = self.feed.paths(PLANE.camera, visit, revision)
        short, long = sorted(page["items"], key=lambda p: len(p["points"]))
        self.assertEqual(len(short["points"]), 14)
        self.assertTrue(long["simplified"])
        self.assertEqual(len(long["points"]), 128)
        self.assertEqual(long["points"][-1]["ms"], 91300)
        self.assertEqual(short["points"][-1]["ms"], 1300)
        recap = self.feed.recap(PLANE.camera, START, self.now, sound=False, clips=False)
        self.assertEqual(
            {r["animal_type"] for r in recap["items"] if r["label"] == "animal"},
            {"dog"},
        )

    async def test_two_visits_in_one_reader_epoch_never_share_a_child(self):
        await self.start()
        first = self.burst()
        second = self.burst(100, OTHER)
        self.assertNotEqual(first, second)
        self.pool.spans = [(10, 14, PERSON), (100, 104, OTHER)]
        a, b = await self.process(), await self.process()
        self.assertEqual((a.visit_id, b.visit_id), (first, second))
        self.assertTrue(a.members.isdisjoint(b.members))
        self.assertLess(a.covered_to_ms, b.covered_from_ms)
        self.assertLess(a.observations[0].sighting.foot[0], 0.5)
        self.assertGreater(b.observations[0].sighting.foot[0], 0.5)
        self.assertEqual(len(self.children), 2)

    async def test_two_resolved_intervals_leave_third_arrival_visible_on_full_queue(
        self,
    ):
        await self.start()
        first = self.burst()
        self.assertEqual(first, self.burst(40, DOG))
        self.assertEqual(first, self.burst(70, OTHER))
        self.assertEqual(self.queue.counts["full"], 1)
        self.pool.spans = [(10, 14, PERSON), (40, 44, DOG), (70, 74, OTHER)]
        a, b = await self.process(), await self.process()
        self.assertEqual(a.visit_id, b.visit_id)
        self.assertLess(a.covered_to_ms, b.covered_from_ms)
        self.assertTrue(a.members.isdisjoint(b.members))
        self.assertIsNone(await self.queue.process())
        self.assertEqual(len(self.feed.detail(first)["members"]), 3)

    async def test_visitor_enters_while_first_chunk_is_in_flight(self):
        await self.start()
        self.pool.spans = [(10, 42, PERSON), (34, 42, OTHER)]
        self.scan(10, PERSON)
        visit = self.scan(11, PERSON)
        self.scan(21, PERSON)
        self.scan(31, PERSON)
        job = self.queue._open
        receive = job.receive

        def during(frame):
            receive(frame)
            if frame.update.source.observed_ms == self.clock.start + 1500:
                self.scan(34, PERSON, OTHER)
                self.assertEqual(self.scan(35, PERSON, OTHER), visit)
                self.assertEqual(len(self.feed.detail(visit)["members"]), 2)
                self.scan(41, PERSON, OTHER)
                self.scan(61)

        job.receive = during
        staged = await self.queue.process()
        self.assertIsNotNone(staged, self.queue.counts)
        self.assertEqual(len(staged.members), 2)
        self.assertEqual(staged.covered_to_ms, self.clock.start + 4601)
        self.assertEqual(len(self.pool.clear_pairs), 41)
        self.assertEqual(len(self.children), 1)
        self.assertIsNone(await self.queue.process())

    async def test_continuation_in_the_middle_of_one_track_invalidates_both_sides(self):
        await self.start(policy=VisitPolicy(quiet_s=3, maximum_s=3))
        self.scan(10, PERSON)
        first = self.scan(11, PERSON)
        self.scan(21, PERSON)
        self.scan(31, PERSON)
        second = self.scan(41, PERSON)
        self.assertNotEqual(first, second)
        self.scan(42, PERSON)
        self.scan(62)
        await self.process("neighbor")
        self.assertFalse(self.children)

    async def test_quiet_or_failed_scan_cannot_resolve_a_boundary(self):
        await self.start()
        self.scan(10, PERSON)
        self.scan(11, PERSON)
        self.scan(32, reason="quiet")
        job = self.queue._open
        self.assertFalse(job._closed)
        task = asyncio.create_task(self.queue.process())
        await asyncio.sleep(0)
        self.assertFalse(task.done())
        self.scan(33, reason="gap")
        self.assertIsNone(await asyncio.wait_for(task, 1))
        self.assertFalse(self.children)
        self.assertEqual(self.queue.counts["conflict"], 1)
        self.scan(34, PERSON)
        self.scan(35, PERSON)
        self.scan(56)
        await self.process("boundary")

    async def test_missing_or_other_subject_cannot_cover_the_first_visit(self):
        for rows in ([], [(10, 14, OTHER)], [(10, 14, DOG)], [(10, 14, PERSON)]):
            with self.subTest(rows=rows):
                await self.start()
                if rows and rows[0][2] == PERSON:
                    self.burst(10, PERSON, OTHER)
                else:
                    self.burst()
                self.pool.spans = rows
                await self.process("missing_subject")

    async def test_a_single_clear_track_cannot_cover_two_fluent_members(self):
        await self.start()
        self.burst(10, box(0.24), box(0.32))
        self.pool.spans = [(10, 14, PERSON)]
        await self.process("conflict")

    async def test_last_match_between_heartbeats_still_requires_coverage(self):
        await self.start()
        self.scan(10, PERSON)
        visit = self.scan(11, PERSON)
        self.scan(19, PERSON)
        self.scan(39)
        self.assertEqual(len(self.feed.detail(visit)["observations"]), 1)
        self.pool.spans = [(10, 14, PERSON)]
        await self.process("missing_subject")

    async def test_late_neighbor_even_an_overlap_of_padding_vetoes_result(self):
        # The Clear window starts at 600 ms. A late event at 500 ms
        # conflicts through its own tail even though its timestamp is outside.
        for at in (500, 800):
            with self.subTest(at=at):
                await self.start()
                original = self.burst()
                self.pool.spans = [(10, 14, PERSON)]
                neighbor = self.writer.signal(
                    1,
                    Signal("ha", "motion", source_event_id="late_" + str(at)),
                    START + timedelta(milliseconds=at),
                    source="edge",
                    producer="fixture/v1",
                )
                self.assertNotEqual(neighbor, original)
                await self.process("neighbor")

    async def test_conflicted_or_cut_off_clear_tracks_stay_private(self):
        for spans, reason in (
            ([(6, 14, PERSON)], "boundary"),
            ([(10, 19, PERSON)], "boundary"),
            ([(10, 14, PERSON), (15, 18, DOG)], "boundary"),
            ([(10, 14, box(0.24)), (10, 14, box(0.32))], "conflict"),
        ):
            with self.subTest(spans=spans):
                await self.start()
                self.burst()
                self.pool.spans = spans
                await self.process(reason)

    async def test_late_packet_loss_or_scan_timeout_discards_completed_prefix(self):
        for drop, timeout, reason in (
            (35, None, "missing"),
            (None, 35, "scan_timeout"),
        ):
            with self.subTest(reason=reason):
                await self.start(drop=drop)
                self.pool.spans = [(10, 42, PERSON)]
                self.pool.timeout = timeout
                self.scan(10, PERSON)
                for tick in range(11, 42, 10):
                    self.scan(tick, PERSON)
                job = self.queue._open
                self.scan(61)
                await self.process(reason)
                self.assertGreaterEqual(job.counts["samples"], 20)
                self.assertFalse(job.rows or job.members)
                self.assertIsNone(await self.queue.process())

    async def test_idle_age_inflight_age_and_capacity_never_return_a_prefix(self):
        await self.start()
        self.burst()
        self.clock.now = self.queue._queue[0].expires
        await self.process("expired")
        self.assertFalse(self.children)
        await self.start()
        self.pool.spans = [(10, 14, PERSON)]
        self.burst()
        with patch("haven_camera.visit_replay.MAX_SIGHTINGS", 1):
            await self.process("capacity")
        await self.start()
        self.pool.spans = [(10, 14, PERSON)]
        self.burst()
        job = self.queue._queue[0]
        receive = job.receive

        def expire(frame):
            receive(frame)
            if job.rows:
                self.clock.now = job.expires

        job.receive = expire
        await self.process("expired")
        self.assertFalse(job.rows)

    async def test_capture_writer_and_settings_fences(self):
        for key, reason in (
            ("sub", "reset"),
            ("main", "reset"),
            ("session", "reset"),
            ("view", "view"),
            ("mask", "writer"),
            ("run", "writer"),
            ("settings", "writer"),
        ):
            with self.subTest(key=key):
                await self.start()
                self.burst()
                self.pool.spans = [(10, 14, PERSON)]
                if key in ("sub", "main"):
                    getattr(self.clock, key).reset("stall", self.clock.now)
                elif key == "session":
                    self.clock.sub.session = object()
                elif key == "view":
                    self.clock.main._format = ("test", "rgb24", 128, 72)
                elif key == "mask":
                    self.writer.path_config.masks[0].polygon[0][0] = 0.02
                elif key == "run":
                    VisitStore(
                        self.db, PLANE.camera, 1, inventory=self.inventory
                    ).recover()
                else:
                    self.publish(1)
                await self.process(reason)

    async def test_recognition_requires_a_guarded_writer(self):
        await self.start()
        with self.assertRaisesRegex(ValueError, "guarded recognition"):
            VisitReplay(
                self.recorder,
                self.clock.capture,
                PLANE,
                self.pool,
                recognize=True,
                **MARGINS,
            )

    async def test_stale_trigger_and_wrong_camera(self):
        await self.start()
        frame = self.clock.until(1000)
        update = self.tracker.update(
            Scan(frame.timestamp(), PRODUCER, "always", 1, (PERSON,))
        )
        with self.assertRaises(StaleFrame):
            self.queue.observe(frame, update)
        with self.assertRaises(ValueError):
            VisitReplay(
                self.recorder,
                self.clock.capture,
                PLANE.model_copy(update={"camera": "other"}),
                self.pool,
                **MARGINS,
            )
        self.assertIsNone(await self.queue.process())

    async def test_normal_library_reader_also_discards_partial_on_cancellation(self):
        await self.start(reuse=False)
        self.scan(10, PERSON)
        self.scan(11, PERSON)
        self.scan(21, PERSON)
        self.scan(31, PERSON)
        self.pool.spans = [(10, 32, PERSON)]
        job = self.queue._open
        task = asyncio.create_task(self.queue.process())
        while job._cursor == job.start and not task.done():
            await asyncio.sleep(0.01)
        self.assertTrue(job.rows)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(job.rows or self.clock.capture._jobs)
        self.assertIsNone(await self.queue.process())

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_MODEL"), "requires pinned CPU SSD"
    )
    async def test_full_size_generated_visit_with_independent_cpu_detectors(self):
        await self.full_size(FULL)
