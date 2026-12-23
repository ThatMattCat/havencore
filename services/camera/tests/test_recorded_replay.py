"""Post-closure analysis on generated, sealed originals. No face or delivery service."""

import asyncio
import unittest
from datetime import timedelta
from itertools import pairwise
from unittest.mock import AsyncMock, patch

import test_visit_recording as capture
from test_clear_replay import PLANE
from test_pilot import CAMERA
from test_shadow import until

from haven_camera.domain import Detection
from haven_camera.settings import Recognition, redacted_template, resolve
from haven_camera.settings_io import SettingsError


class SettingsTests(unittest.TestCase):
    def test_replay_requires_guarded_recording_and_calibrated_view(self):
        draft, inventory = capture.inputs()
        draft.mode, draft.owner = "production", "pilot"
        camera = draft.cameras[0]
        capture.enable(camera, inventory.sources[0])
        camera.enabled = True
        self.assertNotIn("recorded_replay", camera.model_dump())
        camera.recorded_replay = True
        with self.assertRaises(SettingsError):
            resolve(draft, inventory)
        camera.recognition = Recognition(sub=list(PLANE.sub), main=list(PLANE.main))
        resolve(draft, inventory)
        self.assertNotIn("recorded_replay", redacted_template(draft)["cameras"][0])
        for obj, name, value in (
            (camera, "local_recording", False),
            (camera.recognition, "enabled", True),
            (camera.recognition, "sub", list(PLANE.main)),
            (draft, "delivery", "agent"),
        ):
            with patch.object(obj, name, value), self.assertRaises(SettingsError):
                resolve(draft, inventory)


class Deferred(capture.Timeline):
    def setUp(self):
        from test_visit_replay import Tile

        super().setUp()
        self.camera.recorded_replay = True
        self.camera.recognition = Recognition(
            sub=list(PLANE.sub), main=list(PLANE.main)
        )
        self.detector = Tile()
        self.detector.rows = [Detection("person", 0.93, (0.3, 0.4, 0.5, 0.6))]
        self.detect = self.detector.detect = AsyncMock(wraps=self.detector.detect)
        backend = patch(
            "haven_camera.recorded_replay.ClearDetector", return_value=self.detector
        )
        self.create = backend.start()
        self.addCleanup(backend.stop)
        poll = patch("haven_camera.recorded_replay.POLL", 0.03)
        poll.start()
        self.addCleanup(poll.stop)

    def rows(self):
        return self.db.execute(
            """SELECT status,failures,samples,missing_ms FROM camera_recording_replays
               ORDER BY queued_at"""
        ).fetchall()

    async def done(self):
        replay = self.worker.deferred
        await until(lambda: replay.counts["drain_ms"], 12)
        self.assertFalse(replay.counts["unavailable"])
        self.assertFalse(self.server.failure)

    def test_hevc_multi_arrival_beyond_ring(self):
        asyncio.run(self.arrivals())

    async def arrivals(self):
        from haven_camera.detection import Inference

        async def detections(source, images, current, deadline):
            at = source.observed_ms
            rows = list(self.detector.rows)
            if 10000 <= at < 12000:
                rows.append(Detection("animal", 0.91, (0.06, 0.43, 0.18, 0.55)))
            if 18000 <= at < 35400:
                rows.append(Detection("vehicle", 0.92, (0.68, 0.42, 0.92, 0.58)))
            return Inference(self.detector.manifest, (tuple(rows),))

        self.detector.detect_frame = detections
        async with self.session("hevc"):
            replay = self.worker.deferred
            seen = []
            replay.receive = seen.append
            visit = await self.confirm()
            await self.scan(70)
            self.assertEqual(self.feed.detail(visit)["state"], "settling")
            await self.scan(105, "animal")
            self.assertEqual(await self.scan(106, "animal"), visit)
            await self.scan(179, "vehicle")
            for tick in range(180, 351, 10):
                self.assertEqual(await self.scan(tick, "vehicle"), visit)
            await self.scan(352, "vehicle")
            await self.scan(390)
            self.assertFalse(self.rows())
            self.assertFalse(seen)
            self.assertIsNone(await self.scan(431))
            await self.drained()
            before = self.feed.detail(visit)
            self.assertGreater(self.main.ring.oldest_ms, 25000)
            await self.done()
            self.assertEqual(self.rows(), [("complete", 0, 377, 0)], replay.counts)
            self.assertEqual(self.feed.detail(visit), before)
            self.assertEqual(
                [u.source.observed_ms for u in seen], list(range(500, 38200, 100))
            )
            with self.read(self.server, visit) as video:
                self.assertEqual(
                    [u.source.observed_at for u in seen],
                    [
                        video.review_at + timedelta(milliseconds=i * 100)
                        for i in range(377)
                    ],
                )
                self.assertTrue(all(u.source.session == video.id for u in seen))
            self.assertTrue(
                any(a.source.sequence > b.source.sequence for a, b in pairwise(seen))
            )
            confirmed = {
                a.track.track_id: a.detection.label
                for u in seen
                for a in u.associations
                if a.reason == "match"
            }
            self.assertCountEqual(confirmed.values(), ["person", "animal", "vehicle"])
            print("long", replay.counts)

    async def close_visit(self):
        visit = await self.confirm()
        await self.scan(116)
        await self.drained()
        return visit

    def test_changed_visit_cancels_at_commit(self):
        asyncio.run(self.change())

    async def change(self):
        async with self.session():
            replay = self.worker.deferred
            complete = replay._complete

            def changed(job, samples, missing):
                self.db.execute(
                    "UPDATE camera_visits SET revision=revision+1 WHERE id=%s",
                    (job.visit,),
                )
                complete(job, samples, missing)

            with patch.object(replay, "_complete", changed):
                visit = await self.close_visit()
                await self.done()
            self.assertEqual(self.rows(), [("cancelled", 0, None, None)])
            with self.read(self.server, visit) as video:
                self.assertTrue(video.segments)
            self.assertFalse(self.worker.load.cameras[CAMERA].finish.samples)

    def test_settings_change_cancels_queued_work(self):
        asyncio.run(self.cancel())

    async def cancel(self):
        with patch(
            "haven_camera.recorded_replay.RecordedReplay._pending", return_value=[]
        ):
            async with self.session():
                visit = await self.close_visit()
                self.assertEqual(self.rows(), [("pending", 0, None, None)])
        self.camera.recorded_replay = False
        self.publish(1)
        self.assertEqual(self.rows(), [("cancelled", 0, None, None)])
        self.assertEqual(self.feed.detail(visit)["report_stage"], "first_pass_only")
        self.detect.assert_not_called()

    def test_withdrawal_before_first_read_never_opens_media(self):
        asyncio.run(self.withdraw())

    async def withdraw(self):
        async with self.session():
            replay = self.worker.deferred
            with patch.object(replay, "_pending", return_value=[]):
                await self.close_visit()
                self.db.execute("UPDATE camera_evidence SET blocked=true")
            with patch("haven_camera.recording_store.read") as read:
                await self.done()
                read.assert_not_called()
            self.assertEqual(self.rows(), [("cancelled", 0, None, None)])
            self.detect.assert_not_called()

    def test_interrupted_job_resumes_on_new_writer_without_reader_history(self):
        asyncio.run(self.resume())

    def test_detector_setup_failure_preserves_recording_for_restart(self):
        asyncio.run(self.unavailable())

    async def unavailable(self):
        self.create.side_effect = RuntimeError
        async with self.session():
            visit = await self.close_visit()
            await until(lambda: self.worker.deferred.counts["pending"])
            self.assertEqual(self.server.health()["status"], "degraded")
            self.assertEqual(self.rows(), [("pending", 0, None, None)])
            with self.read(self.server, visit) as video:
                self.assertTrue(video.segments)
        self.create.side_effect = None
        async with self.session(restart=True):
            await self.done()
            self.assertEqual(self.rows(), [("complete", 0, 60, 0)])

    async def resume(self):
        async with self.session():
            replay = self.worker.deferred
            seen = []

            def stop(update):
                seen.append(update.source.observed_ms)
                if len(seen) == 3:
                    self.server.stopping.set()

            replay.receive = stop
            visit = await self.close_visit()
            await until(self.server.stopping.is_set)
            old = self.worker.store.run_id
            before = self.feed.detail(visit)
        self.assertEqual(self.rows(), [("pending", 0, None, None)])
        self.store.initialize()
        async with self.session(restart=True):
            self.assertNotEqual(old, self.worker.store.run_id)
            self.assertFalse(self.main.ring)
            await self.done()
            self.assertEqual(self.rows(), [("complete", 0, 60, 0)])
            self.assertEqual(self.feed.detail(visit), before)
            self.assertEqual(self.worker.deferred.counts["matches"], 59)
        self.detect.reset_mock()
        async with self.session(restart=True):
            await asyncio.sleep(0.1)
            self.detect.assert_not_called()

    def test_retry_and_exhaustion_leave_original_and_report(self):
        asyncio.run(self.retry())

    async def retry(self):
        detect = self.detector.detect
        failures = 0

        async def flaky(image, deadline):
            nonlocal failures
            if failures == 0 or self.ms > 12000:
                failures += 1
                raise asyncio.TimeoutError
            return await detect(image, deadline)

        self.detector.detect = flaky
        with patch("haven_camera.recorded_replay.backoff", return_value=0.1):
            async with self.session():
                first = await self.close_visit()
                before = self.feed.detail(first)
                await self.done()
                self.assertEqual(self.rows(), [("complete", 1, 60, 0)])
                self.assertEqual(self.feed.detail(first), before)
                await self.scan(120, "person")
                second = await self.scan(121, "person")
                await self.scan(205)
                await self.drained(2)
                await until(lambda: self.worker.deferred.counts["failed"])
                self.assertEqual(self.rows()[-1], ("failed", 3, None, None))
                self.assertEqual(failures, 4)
                with self.read(self.server, second) as video:
                    self.assertTrue(video.segments)
                self.assertEqual(
                    self.feed.detail(second)["report_stage"], "first_pass_only"
                )

    def test_erasure_during_replay_releases_descriptors_and_cascades(self):
        asyncio.run(self.erase())

    async def erase(self):
        async with self.session():
            replay = self.worker.deferred
            seen = []
            visit = await self.confirm()

            def erase(update):
                seen.append(update.source.observed_ms)
                self.server.evidence.erase_owner(visit)

            replay.receive = erase
            await self.scan(116)
            await self.drained()
            await self.done()
            self.assertEqual(seen, [500])
            self.assertEqual(replay.counts["cancelled"], 1)
            self.assertFalse(self.rows())
            self.assertFalse(list(self.media.rglob("*.event")))
            self.assertEqual(self.feed.detail(visit)["report_stage"], "first_pass_only")

    def test_gap_resets_tracker_without_inventing_samples(self):
        asyncio.run(self.gaps())

    async def gaps(self):
        async with self.session("hevc"):
            replay = self.worker.deferred
            seen = []
            replay.receive = seen.append
            push = self.main.push

            def drop(sample, now):
                if sample is not self.high[15]:
                    return push(sample, now)

            with patch.object(self.main, "push", drop):
                visit = await self.close_visit()
            await self.done()
            with self.read(self.server, visit) as saved:
                self.assertEqual(len(saved.segments), 2)
                self.assertEqual(
                    [(g.start_ms, g.end_ms) for g in saved.gaps],
                    [(1300, 1400), (1600, 2000)],
                )
            self.assertEqual(self.rows(), [("partial", 0, 55, 500)])
            rows = {u.source.observed_ms: u.tracks[0].track_id for u in seen}
            self.assertEqual(
                set(rows), set(range(500, 6500, 100)) - {1300, 1600, 1700, 1800, 1900}
            )
            self.assertEqual(len(set(rows.values())), 3)
            self.assertEqual(rows[1400], rows[1500])

    def test_empty_original_with_full_gap(self):
        asyncio.run(self.empty())

    async def empty(self):
        async with self.session():
            with patch.object(self.main, "push"):
                await self.close_visit()
            await self.done()
            self.assertEqual(self.rows(), [("partial", 0, 0, 6000)])
            self.detect.assert_not_called()

    def test_closed_visit_still_waits_for_tail_and_seal(self):
        asyncio.run(self.tail())

    async def tail(self):
        async with self.session(post=20):
            visit = await self.confirm()
            await self.scan(116)
            self.assertEqual(self.feed.detail(visit)["state"], "closed")
            await until(lambda: self.events.counts["started"])
            await asyncio.sleep(0.1)
            self.assertFalse(self.rows())
            self.detect.assert_not_called()
            await self.scan(250)
            await self.drained()
            await self.done()
            self.assertEqual(self.rows(), [("complete", 0, 230, 0)])

    def test_capture_preempts_replay_and_full_backlog_keeps_original(self):
        asyncio.run(self.burst())

    async def burst(self):
        from haven_camera import recorded_replay

        blocked, release = asyncio.Event(), asyncio.Event()
        exchange = recorded_replay._exchange

        async def pause(child, offset=None, size=0):
            if size and not blocked.is_set():
                blocked.set()
                await release.wait()
            return await exchange(child, offset, size)

        with (
            patch("haven_camera.recording_store.MAX_PENDING", 2),
            patch.object(recorded_replay, "_exchange", pause),
        ):
            async with self.session():
                replay = self.worker.deferred
                first = await self.close_visit()
                await until(blocked.is_set)
                with self.read(self.server, first) as video:
                    self.assertTrue(video.segments)
                await self.scan(120, "person")
                second = await self.scan(121, "person")
                release.set()
                await until(lambda: replay.counts["yields"])
                await self.scan(200)
                await self.scan(210, "vehicle")
                third = await self.scan(211, "vehicle")
                await until(lambda: self.events.counts["published"] == 2)
                await until(lambda: replay.counts["pending"] == 2)
                self.assertFalse(replay.counts["matches"])
                self.assertEqual(self.feed.detail(third)["state"], "active")
                await self.scan(295)
                await self.drained(3)
                await self.done()
                self.assertEqual(
                    self.rows(),
                    [
                        ("complete", 0, 60, 0),
                        ("complete", 0, 60, 0),
                        ("skipped", 0, None, None),
                    ],
                )
                for visit in first, second, third:
                    with self.read(self.server, visit) as saved:
                        self.assertFalse(saved.gaps or saved.dropped)
                self.assertGreater(replay.counts["peak_age_ms"], 0)
                self.assertEqual(replay.counts["peak_pending"], 2)
                self.assertEqual(replay.counts["pending"], 0)
                self.assertEqual(self.events.counts["replay_skipped"], 1)
                print("burst", replay.counts, self.events.health())


class PacedReplay(capture.Paced):
    quiet_s = 48  # Keep both readers connected until deferred CPU work drains.

    async def exercise(self, codec):
        import resource

        from test_rtsp_visit import HEIGHT, WIDTH
        from test_visit_replay import FULL

        from haven_camera.recorded_replay import RecordedReplay

        def seconds(who):
            usage = resource.getrusage(who)
            return usage.ru_utime + usage.ru_stime

        process = RecordedReplay._process

        async def measure(replay, job):
            parent = seconds(resource.RUSAGE_SELF)
            children = seconds(resource.RUSAGE_CHILDREN)
            await process(replay, job)
            print(
                codec,
                "CPU seconds",
                seconds(resource.RUSAGE_SELF) - parent,
                seconds(resource.RUSAGE_CHILDREN) - children,
            )

        self.camera.recorded_replay = True
        self.camera.recognition = (
            Recognition(sub=list(FULL.sub), main=list(FULL.main))
            if codec == "hevc"
            else Recognition(sub=[WIDTH, HEIGHT], main=[2 * WIDTH, 2 * HEIGHT])
        )
        with patch.object(RecordedReplay, "_process", measure):
            await super().exercise(codec)

    async def check_replay(self, worker, visit, after, video):
        replay = worker.deferred
        await until(lambda: replay.counts["drain_ms"], 35)
        for buffer in worker.source.buffers.values():
            self.assertEqual(buffer.counts["opens"], 1, buffer.counts)
            self.assertFalse(buffer.counts["stall"])
        counts = worker.load.read()["cameras"][CAMERA]
        print(
            video.segments[0].codec,
            "replay",
            replay.counts,
            counts,
            "bytes",
            self.db.execute("SELECT size_bytes FROM camera_evidence").fetchone()[0],
        )
        self.assertGreater(counts["clear_samples"], 0)
        self.assertGreater(replay.counts["matches"], 0)
        self.assertGreaterEqual(counts["clear_cpu_calls"], counts["clear_samples"])
        self.assertEqual(
            replay.counts["missing_ms"], sum(g.end_ms - g.start_ms for g in video.gaps)
        )
        self.assertFalse(replay.counts["retries"])
        self.assertEqual(self.feed.detail(visit), after)
        self.fluent_only(worker)
