"""One isolated catalog through failure, a late arrival, restart and switchback."""

import asyncio
import io
import json
import os
import shutil
from contextlib import nullcontext
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock, patch

from test_pilot import CAMERA
from test_recorded_replay import ReplayCase
from test_shadow import until

from haven_camera import playback, visit_history
from haven_camera.domain import Detection
from haven_camera.evidence import Cleanup, EvidenceStore
from haven_camera.media_volume import MissingMedia, StoragePressure
from haven_camera.visit_feed import utcnow


class Review(ReplayCase):
    ticks = 1040

    def test_review_through_recovery(self):
        self.camera.recognition.enabled = True
        asyncio.run(self.exercise())

    def original(self, visit):
        with self.read(self.server, visit) as video:
            self.assertFalse(video.dropped or video.gaps)
            return [sha256(s.path.read_bytes()).digest() for s in video.segments]

    def open_part(self, visit, part):
        import av

        detail = self.feed.detail(visit)
        ref = detail["recording"]
        args = (
            self.feed,
            self.media,
            CAMERA,
            visit,
            detail["revision"],
            ref["recording_id"],
        )
        index = playback.read(*args, annotations=True)
        self.assertFalse(index["gaps"])
        media = playback.read(*args, part=part)
        start, end = index["parts"][part]
        with av.open(io.BytesIO(media)) as movie:
            (stream,) = movie.streams
            self.assertEqual(stream.name, "h264")
            self.assertEqual(
                [f.pts * f.time_base * 1000 + start for f in movie.decode(stream)],
                list(range(start, end, 100)),
            )
        return detail, index, media

    async def exercise(self):
        with patch("haven_camera.recorded_replay.backoff", return_value=0.01):
            async with self.session():
                self.detect.side_effect = asyncio.TimeoutError
                with patch.object(self.worker.deferred, "_pending", return_value=[]):
                    short = await self.close_visit()
                    digest = self.original(short)
                    waiting = self.open_part(short, 0)
                await until(lambda: self.worker.deferred.counts["failed"])
                self.assertEqual(self.rows(), [("failed", 3, None, None)])
                self.assertEqual(self.original(short), digest)
                self.assertEqual(self.open_part(short, 0), waiting)
                self.assertEqual(waiting[0]["report_stage"], "first_pass_only")
                self.assertFalse(waiting[1]["strokes"])
                # A later reservation failure must not evict this clip.
                with patch.object(
                    self.worker.evidence, "_space", side_effect=StoragePressure
                ):
                    await self.scan(120, "person")
                    lost = await self.scan(121, "person")
                    await self.scan(205)
                    await self.drained(1)
                self.assertEqual(self.events.counts["storage_pressure"], 1)
                self.assertNotIn("recording", self.feed.detail(lost))
                self.assertEqual(self.open_part(short, 0), waiting)

        self.detect.side_effect = None
        with patch(
            "test_visit_recording.utcnow", return_value=utcnow() + timedelta(seconds=30)
        ):
            await self.late_arrival(short, waiting)

    async def late_arrival(self, short, waiting):
        async with self.session("hevc", restart=True):
            replay = self.worker.deferred
            with patch.object(replay, "_pending", return_value=[]):
                self.assertIsNone(await self.scan(34, "person"))
                long = await self.scan(35, "person")
                self.assertTrue(long)
                for tick in range(55, 926, 5):
                    await self.scan(tick, "vehicle")
                await self.scan(935, "animal")  # 90 seconds after confirmation
                self.assertEqual(await self.scan(936, "animal"), long)
                self.assertEqual(self.rows(), [("failed", 3, None, None)])
                self.assertIsNone(await self.scan(1017))
                await self.drained()
                self.assertGreater(self.main.ring.oldest_ms, 90000)
                original = self.original(long)
                before, clean, tail = self.open_part(long, 18)
                self.assertFalse(clean["strokes"])
                self.assertEqual(clean["parts"][18], [90000, 95000])
                self.assertEqual(self.rows()[-1], ("pending", 0, None, None))
                self.assertEqual(self.events.counts["published"], 1)

        from haven_camera.detection import Inference
        from haven_camera.face_views import MatchReply, Reply, Revisions

        async def detections(source, images, current, deadline):
            ms = source.observed_ms
            label = "person" if ms < 5000 else "vehicle" if ms < 93000 else "animal"
            row = Detection(
                label,
                0.94,
                (0.3, 0.4, 0.5, 0.6),
                animal_type="dog" if label == "animal" else None,
            )
            return Inference(self.detector.manifest, ((row,),))

        self.detector.detect_frame = detections
        turned = MatchReply(
            revisions=Revisions(model="a" * 64, gallery="b" * 64),
            result=Reply(outcome="no_face", reason="turned"),
        )
        self.store.initialize()
        with (
            patch(
                "haven_camera.face_socket.SocketMatcher.match",
                new=AsyncMock(return_value=turned),
            ) as match,
            patch(
                "haven_camera.face_socket.SocketMatcher.hold",
                return_value=nullcontext(),
            ),
        ):
            async with self.session("hevc", restart=True):
                self.assertFalse(self.main.ring)
                await until(lambda: self.worker.deferred.counts["drain_ms"], 40)
                self.assertEqual(self.rows()[-1], ("complete", 0, 961, 0))
                match.assert_awaited()
                self.improved(long, before)
                self.assertEqual(self.original(long), original)
                after, index, video = self.open_part(long, 18)
                self.assertEqual(video, tail)
                self.assertEqual(after["recording"], before["recording"])
                self.assertEqual(index["parts"], clean["parts"])
                self.assertEqual(
                    {s["label"] for s in index["strokes"]},
                    {"person", "vehicle", "animal"},
                )
                (dog,) = [s for s in index["strokes"] if s["label"] == "animal"]
                self.assertEqual(dog["samples"][0]["ms"], 92600)
                self.assertEqual(dog["samples"][0]["detail"], "dog")
                self.assertEqual(
                    {
                        o["decision"]["outcome"]
                        for o in after["observations"]
                        if o["decision"]
                    },
                    {"no_face"},
                )
                self.assertEqual(self.open_part(short, 0), waiting)
                print("late arrival", self.worker.deferred.counts)

        self.camera.recorded_replay = self.camera.local_recording = False
        self.camera.recognition.enabled = False
        self.draft.owner = "legacy"
        self.publish(1)
        async with self.start() as legacy:
            self.assertFalse(legacy.cameras or legacy.pool)
            self.assertTrue(await self.ticket())
            self.assertEqual(self.open_part(long, 18), (after, index, tail))
            self.assertEqual(self.open_part(short, 0), waiting)
            self.client.publish.assert_not_called()
        if destination := os.getenv("HAVEN_CAMERA_TEST_REVIEW"):
            from fastapi.encoders import jsonable_encoder

            folder = Path(destination)
            (folder / "late-0.mp4").write_bytes(self.open_part(long, 0)[2])
            for name, part, (detail, coverage, data) in (
                ("failed", 0, waiting),
                ("late", 18, (after, index, video)),
            ):
                (folder / f"{name}.json").write_text(
                    json.dumps(jsonable_encoder([detail, coverage]))
                )
                (folder / f"{name}-{part}.mp4").write_bytes(data)
        self.recover(short, long, waiting, after)

    def recover(self, short, long, waiting, after):
        """Put older media and its catalog rows back under a newer checkpoint."""
        backup = self.root / "backup"
        point = self.root / "latest.gz"
        files = EvidenceStore(self.db, self.media, self.inventory, 2)
        shutil.copytree(self.media, backup)
        self.db.execute("""
            CREATE TEMP TABLE old_media AS TABLE camera_evidence;
            CREATE TEMP TABLE old_recordings AS TABLE camera_recordings;
            CREATE TEMP TABLE old_jobs AS TABLE camera_recording_replays;
            CREATE TEMP TABLE old_paths AS TABLE camera_member_paths;
            CREATE TEMP TABLE old_boxes AS TABLE camera_recording_boxes
        """)
        self.assertEqual(files.erase_owner(long), Cleanup(1))
        visit_history.checkpoint(self.db, point)
        self.db.execute("""
            DELETE FROM camera_evidence_erased;
            DELETE FROM camera_evidence;
            INSERT INTO camera_evidence TABLE old_media;
            INSERT INTO camera_recordings TABLE old_recordings;
            INSERT INTO camera_recording_replays TABLE old_jobs;
            INSERT INTO camera_member_paths TABLE old_paths ON CONFLICT DO NOTHING;
            INSERT INTO camera_recording_boxes TABLE old_boxes
        """)
        shutil.copytree(backup, self.media, dirs_exist_ok=True)
        self.assertTrue(self.series())
        for removed in (1, 0):
            self.store.initialize()
            self.assertEqual(files.restore_history(point), Cleanup(removed))
            self.assertEqual(self.open_part(short, 0), waiting)
            self.assertNotIn("recording", self.feed.detail(long))
            with self.assertRaises(MissingMedia):
                playback.read(
                    self.feed,
                    self.media,
                    CAMERA,
                    long,
                    after["revision"],
                    after["recording"]["recording_id"],
                    part=18,
                )
            self.assertEqual(self.rows(), [("failed", 3, None, None)])
            self.assertFalse(self.series())
        files.clock = lambda: waiting[0]["recording"]["expires_at"]
        self.assertEqual(files.sweep(), Cleanup(1))
        self.assertFalse(self.rows() or list(self.media.rglob("*.event")))
