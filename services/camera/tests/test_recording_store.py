"""Original video, real visit revisions and isolated recovery. Generated inputs only."""

import errno
import json
import os
import shutil
import tempfile
import unittest
from contextlib import contextmanager
from dataclasses import replace
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import UUID, uuid4

import psycopg
from test_clear_replay import MASKS, PLANE, make_feeds
from test_event_recording import frames
from test_settings_store import PostgresCase
from test_visit_replay import EXTRAS, ReplayFixture

from haven_camera import recording_store, visit_history
from haven_camera.evidence import Cleanup, EvidenceStore, Unavailable
from haven_camera.media_volume import MissingMedia, StoragePressure, Volume
from haven_camera.recording import RecordingLimits
from haven_camera.settings import Inventory, Media, Settings, VisitHistory
from haven_camera.settings_store import RevisionConflict
from haven_camera.video import Gap

if EXTRAS:
    from test_visit_replay import DOG, HEAP_SUPPORTED, PERSON, START, VisitStore, camera

LIMITS = RecordingLimits(file_bytes=1 << 20, segments=4)
CAMERA = PLANE.camera


@unittest.skipUnless(EXTRAS and HEAP_SUPPORTED, "requires CPU, video and glibc")
class Recordings(ReplayFixture, PostgresCase, unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.feeds = make_feeds(Path(tmp.name), ticks=250, masks=())

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        config = camera(preferred="cpu", motion=False, layout="tiles")
        config.camera.capture.pre_roll_s = 20
        config.binding.main_stream = config.binding.allow_clips = True
        self.media = config.camera.media = Media(save_clips=True)
        self.draft = Settings(
            schema_version=1, mode="replay", delivery="dry_run", cameras=[config.camera]
        )
        self.inventory = Inventory(
            schema_version=1, sources=[config.binding], reserve_bytes=8192
        )

    def reopen(self, revision=1, db=None):
        return EvidenceStore(
            db or self.db,
            self.root,
            self.inventory,
            revision,
            visit_run=self.writer.run_id,
            clock=lambda: self.now,
        )

    async def confirm(self, codec="h264", *, drop=None):
        self.publish(0)
        await self.start(codec, drop=drop)
        self.files = self.reopen()
        self.visit, self.trigger = self.arrival(10)
        self.start_ms = self.clock.start + 500

    def arrival(self, tick):
        self.scan(tick, PERSON)
        visit = self.scan(tick + 1, PERSON)
        self.assertTrue(self.recorder.recorded)
        return visit, self.recorder._last

    def reserve(self, **overrides):
        params = {
            "store": self.files,
            "visit": self.visit,
            "trigger": self.trigger,
            "start_ms": self.start_ms,
            "limits": LIMITS,
        }
        return recording_store.reserve(**(params | overrides))

    async def stage(self, slot, tick=10):
        job = slot.record(self.clock.capture)
        self.addAsyncCleanup(job.cancel)
        self.scan(tick + 3, PERSON)
        self.scan(tick + 23)
        return await job.finish(self.clock.start + (tick + 22) * 100)

    async def save(self):
        with self.reserve() as slot:
            video = await self.stage(slot)
            return slot.publish(video)

    def read(self, key, **options):
        return recording_store.read(
            self.files, CAMERA, options.get("visit", self.visit), key
        )

    def empty(self):
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_evidence").fetchone(), (0,)
        )
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_recordings").fetchone(), (0,)
        )
        self.assertFalse(list(self.files._root.iterdir()))

    async def test_original_survives_actual_track_replacement_and_restart(self):
        await self.confirm()
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        with self.reserve() as slot:
            video = await self.stage(slot)
            self.scan(100)
            before = self.feed.detail(self.visit)
            self.assertEqual(before["state"], "closed")
            candidate = await self.queue.process()
            self.assertTrue(candidate)
            with self.assertRaises(Unavailable), self.read(slot.id):
                pass
            reference = frames(video.segments[0].path)
            key = slot.publish(video)
        published = self.feed.detail(self.visit)
        self.assertEqual(published.pop("recording")["recording_id"], key)
        self.assertEqual(published, before)
        self.assertTrue(self.queue.publish(candidate))
        after = self.feed.detail(self.visit)
        self.assertTrue(
            candidate.members.isdisjoint(m["member_id"] for m in after["members"])
        )
        self.assertEqual(after["revision"], before["revision"] + 1)
        self.assertEqual((after["clips"], after["face_evidence"]), ([], []))
        self.assertFalse(
            any(
                row["preview"]
                for row in self.feed.recap(
                    CAMERA, START, self.now, sound=False, clips=True
                )["items"]
            )
        )
        self.store.initialize()
        VisitStore(self.db, CAMERA, 1, inventory=self.inventory).recover()
        self.files = self.reopen()
        self.assertEqual(self.files.reconcile(), Cleanup(0))
        with self.read(key) as saved:
            (segment,) = saved.segments
            self.assertEqual((saved.id, saved.visit_id), (key, self.visit))
            self.assertEqual(saved.review_at, START + timedelta(milliseconds=500))
            self.assertEqual(UUID(hex=segment.path.name).version, 4)
            self.assertEqual(segment, replace(video.segments[0], path=segment.path))
            self.assertEqual(frames(segment.path), reference)
            self.assertEqual(saved.lead_in_ms, 500)
            self.assertEqual(saved.gaps, [])
            self.assertNotIn(str(self.root), repr(saved))
            self.assertEqual(segment.path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(saved.directory.stat().st_mode & 0o777, 0o700)
        row = self.db.execute(
            """SELECT review_at,start_at,end_at,size_bytes,track_id,owners FROM camera_recordings
               JOIN camera_evidence USING(id) WHERE id=%s""",
            (key,),
        ).fetchone()
        self.assertEqual(
            row[:3],
            (
                START + timedelta(milliseconds=500),
                START,
                START + timedelta(milliseconds=3200),
            ),
        )
        self.assertEqual(
            row[3:],
            (
                sum(p.stat().st_size for p in saved.directory.iterdir()),
                None,
                [self.visit],
            ),
        )
        self.files.erase_owner(after["members"][0]["track_id"])
        self.empty()
        self.assertIsNotNone(self.feed.detail(self.visit))

    @unittest.skipUnless(find_spec("httpx") and find_spec("fastapi"), "api,test extras")
    async def test_active_visit_has_no_recording_or_generic_evidence_route(self):
        import httpx

        from haven_camera.api import create_app

        await self.confirm()
        key = await self.save()
        with self.read(key) as video:
            segment = UUID(hex=video.segments[0].path.name)
        app = create_app(authorized_feed=lambda: self.feed, media_root=self.root)
        url = f"/v1/visits/{self.visit}"
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            detail = await client.get(url)
            self.assertEqual(detail.status_code, 200)
            for private in (key, segment):
                with self.assertRaises(Unavailable):
                    self.files.read(private, camera=CAMERA, owner=self.visit)
                self.assertNotIn(private.hex, detail.text)
                self.assertNotIn(str(private), detail.text)
                response = await client.get(
                    f"{url}/evidence/{private}",
                    params={"camera": CAMERA, "revision": detail.json()["revision"]},
                )
                self.assertEqual(response.status_code, 404)
                self.assertNotIn(str(self.root), response.text)

    async def test_hevc_gap_exact_packet_times_and_damage_withdraws_whole_set(self):
        await self.confirm("hevc", drop=15)
        with self.reserve() as slot:
            video = await self.stage(slot)
            reference = [frames(s.path) for s in video.segments]
            key = slot.publish(video)
        with self.read(key) as saved:
            self.assertEqual(len(saved.segments), 2)
            self.assertTrue(saved.gaps)
            self.assertEqual(saved.gaps, video.gaps)
            self.assertEqual([frames(s.path) for s in saved.segments], reference)
            for original, segment in zip(video.segments, saved.segments, strict=True):
                self.assertEqual(original.codec, "hevc")
                self.assertEqual(segment, replace(original, path=segment.path))
            index = json.loads((saved.directory / "index").read_bytes())

            # Losing the 1300 ms B-frame also breaks the decode chain after
            # two later pictures already arrived. Do not hide either hole.
            def spans(*pairs):
                return [[self.clock.start + t for t in pair] for pair in pairs]

            self.assertEqual(index["missing"], spans((1300, 1400), (1600, 2000)))
            self.assertEqual(
                index["covered"], spans((500, 1300), (1400, 1600), (2000, 3200))
            )
        with segment.path.open("r+b") as file:
            file.write(b"broken")
        with self.assertRaises(Unavailable), self.read(key):
            pass
        self.assertEqual(self.reopen().reconcile(), Cleanup(1, damaged=1))
        self.empty()

    async def test_empty_recording_keeps_the_whole_gap(self):
        await self.confirm()
        self.clock.main.ring.clear()
        with self.reserve() as slot:
            end = self.trigger.observed_ms + 1
            video = await slot.record(self.clock.capture).finish(end)
            key = slot.publish(video)
        with self.read(key) as saved:
            self.assertFalse(saved.segments)
            self.assertEqual(saved.gaps, [Gap("missing", self.start_ms, end)])

    async def test_overlapping_review_windows_keep_independent_owners(self):
        await self.confirm()
        with self.reserve() as first:
            a = await self.stage(first)
            self.scan(100)
            visit, trigger = self.arrival(110)
            self.assertNotEqual(self.visit, visit)
            self.assertEqual(self.files.sweep(), Cleanup(0))
            with self.reserve(
                visit=visit, trigger=trigger, start_ms=self.clock.start + 2500
            ) as second:
                b = await self.stage(second, 110)
                self.assertLess(b.start_ms, a.end_ms)
                with self.assertRaises(Unavailable):
                    first.publish(b)
                other = second.publish(b)
            key = first.publish(a)
        with self.assertRaises(Unavailable), self.read(other):
            pass
        with self.assertRaises(Unavailable), self.reserve(visit=visit):
            pass
        self.files.erase_owner(self.visit)
        with self.assertRaises(Unavailable), self.read(key):
            pass
        with self.read(other, visit=visit) as saved:
            self.assertTrue(saved.segments)
        self.files.erase(other)
        self.empty()

    async def test_reserve_and_quota_before_staging_and_after_sync(self):
        self.inventory.media_bytes = 4 << 20
        self.media.max_bytes = 3 << 20
        self.media.clip = self.media.clip.model_copy(update={"max_bytes": 2 << 20})
        await self.confirm()
        for cap, reason in ((4, "volume"), (3, "camera"), (2, "media kind")):
            limits = RecordingLimits(file_bytes=(cap << 20) + 1)
            with (
                self.assertRaisesRegex(StoragePressure, reason),
                self.reserve(limits=limits),
            ):
                pass
            self.empty()
        floor = SimpleNamespace(f_frsize=4096, f_bavail=2)
        with (
            patch("os.fstatvfs", return_value=floor),
            self.assertRaises(StoragePressure),
            self.reserve(),
        ):
            pass
        self.empty()
        with self.assertRaises(StoragePressure), self.reserve() as slot:
            staged = await self.stage(slot)
            with patch("os.fstatvfs", return_value=floor):
                slot.publish(staged)
        self.empty()
        self.assertIsNotNone(self.feed.detail(self.visit))

    async def test_pending_reservation_charged_across_connections(self):
        self.inventory.media_bytes = 2 * LIMITS.file_bytes - 1
        await self.confirm()
        with (
            self.reserve() as first,
            psycopg.connect(self.dsn, autocommit=True) as other,
        ):
            a = await self.stage(first)
            self.scan(100)
            second, trigger = self.arrival(110)
            store = self.reopen(db=other)
            args = {
                "store": store,
                "visit": second,
                "trigger": trigger,
                "start_ms": trigger.observed_ms,
            }
            self.assertEqual(store.reconcile(), Cleanup(0))
            with (
                self.assertRaisesRegex(StoragePressure, "volume quota"),
                self.reserve(**args),
            ):
                pass
            # Free space for one writer cannot be promised to two.
            disk = SimpleNamespace(f_frsize=4096, f_bavail=390)
            with (
                patch("os.fstatvfs", return_value=disk),
                self.assertRaisesRegex(StoragePressure, "free space"),
                self.reserve(**args, limits=None),
            ):
                pass
            first.publish(a)
            with self.reserve(**args, limits=None) as remaining:
                used = self.files.preview(CAMERA, self.media).held_bytes
                self.assertEqual(
                    remaining.limits.file_bytes, self.inventory.media_bytes - used
                )

    async def test_short_segment_and_enospc_never_publish(self):
        await self.confirm()
        with self.assertRaises(MissingMedia), self.reserve() as slot:
            video = await self.stage(slot)
            os.truncate(video.segments[0].path, video.segments[0].size - 1)
            slot.publish(video)
        self.empty()
        with self.assertRaises(StoragePressure), self.reserve() as slot:
            video = await slot.record(self.clock.capture).finish(self.clock.now)
            with patch("os.fsync", side_effect=OSError(errno.ENOSPC, "synthetic")):
                slot.publish(video)
        self.empty()

    async def test_disconnect_after_atomic_rename_recovers_unpublished_files(self):
        await self.confirm("hevc")
        with psycopg.connect(self.dsn, autocommit=True) as db:
            writer = self.reopen(db=db)
            with (
                self.assertRaises(psycopg.OperationalError),
                self.reserve(store=writer) as slot,
            ):
                video = await self.stage(slot)

                def disconnect(*args, **kwargs):
                    self.assertTrue(
                        (
                            self.files._root / (slot.id.hex + ".event") / "index"
                        ).is_file()
                    )
                    self.assertEqual(
                        self.db.execute(
                            "SELECT state FROM camera_evidence WHERE id=%s", (slot.id,)
                        ).fetchone(),
                        ("writing",),
                    )
                    db.close()

                with patch.object(writer, "_space", disconnect):
                    slot.publish(video)
        with self.assertRaises(Unavailable), self.read(slot.id):
            pass
        orphan = self.files._root / (uuid4().hex + ".pending")
        orphan.mkdir(mode=0o700)
        (orphan / "partial").write_bytes(b"incomplete")
        self.assertEqual(self.reopen().reconcile(), Cleanup(1, orphans=1))
        self.empty()

    async def test_erasure_while_pending_and_failed_unlink_never_releases_video(self):
        await self.confirm()
        with self.reserve() as slot:
            video = await self.stage(slot)
            self.files.erase_owner(self.visit)
            with self.assertRaises(Unavailable):
                slot.publish(video)
        self.empty()
        with self.assertRaises(Unavailable), self.reserve():
            pass
        self.scan(100)
        self.visit, self.trigger = self.arrival(110)
        with self.reserve() as slot:
            key = slot.publish(await self.stage(slot, 110))
        with (
            patch.object(Volume, "remove", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            self.files.erase(key)
        with self.assertRaises(Unavailable), self.read(key):
            pass
        self.assertEqual(self.reopen().sweep(), Cleanup(1))
        self.empty()

    async def test_older_media_restore_obeys_later_delete_and_earlier_deadline(self):
        await self.confirm()
        key = await self.save()
        self.scan(100)
        second, trigger = self.arrival(110)
        with self.reserve(
            visit=second, trigger=trigger, start_ms=trigger.observed_ms
        ) as slot:
            retained = slot.publish(await self.stage(slot, 110))
        backup = self.root / "backup"
        point = self.root / "latest.gz"
        shutil.copytree(self.files._root, backup)
        self.db.execute("""
            CREATE TEMP TABLE old_media AS TABLE camera_evidence;
            CREATE TEMP TABLE old_recordings AS TABLE camera_recordings
        """)
        self.files.erase(key)
        self.media.clip = self.media.clip.model_copy(update={"seconds": 60})
        self.publish(1)
        visit_history.checkpoint(self.db, point)
        # The restored catalog and bytes both predate erasure and the shorter policy.
        self.db.execute("""
            DELETE FROM camera_evidence_erased;
            DELETE FROM camera_evidence;
            INSERT INTO camera_evidence TABLE old_media;
            INSERT INTO camera_recordings TABLE old_recordings
        """)
        shutil.copytree(backup, self.files._root, dirs_exist_ok=True)
        self.files = self.reopen(2)
        self.assertEqual(self.files.restore_history(point), Cleanup(1))
        with self.assertRaises(Unavailable), self.read(key):
            pass
        with self.read(retained, visit=second) as video:
            self.assertTrue(video.segments)
        self.now = START + timedelta(seconds=70)
        with self.assertRaises(Unavailable), self.read(retained, visit=second):
            pass
        self.assertEqual(self.files.sweep(), Cleanup(1))
        self.empty()

    async def test_history_retention_releases_video_before_its_longer_expiry(self):
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=5, changes=8
        )
        self.media.clip = self.media.clip.model_copy(update={"seconds": 2 * 86400})
        await self.confirm()
        await self.save()
        self.scan(100)
        self.now += timedelta(days=1)
        self.assertEqual(self.files.sweep(), Cleanup(1))
        self.empty()
        self.assertIsNone(self.feed.detail(self.visit))

    async def test_stale_sessions_wrong_visits_and_replacement_writer(self):
        await self.confirm()
        with self.assertRaises(Unavailable), self.reserve(visit=uuid4()):
            pass
        with (
            self.assertRaises(Unavailable),
            self.reserve(
                trigger=replace(self.trigger, observed_ms=self.trigger.observed_ms + 1)
            ),
        ):
            pass
        with (
            self.reserve(trigger=replace(self.trigger, session=object())) as slot,
            self.assertRaises(Unavailable),
        ):
            slot.record(self.clock.capture)
        with self.reserve() as slot:
            video = await self.stage(slot)
            VisitStore(self.db, CAMERA, 1, inventory=self.inventory).recover()
            with self.assertRaises(Unavailable):
                slot.publish(video)
        self.empty()

    async def test_mask_change_blocks_and_does_not_revive_original(self):
        await self.confirm()
        key = await self.save()
        self.inventory.sources[0].masks = list(MASKS)
        self.publish(1)
        with self.assertRaises(RevisionConflict), self.read(key):
            pass
        with self.assertRaises(Unavailable), self.reserve(store=self.reopen(2)):
            pass
        self.inventory.sources[0].masks = []
        self.publish(2)
        self.files = self.reopen(3)
        with self.assertRaises(Unavailable), self.read(key):
            pass
        self.assertEqual(self.files.sweep(), Cleanup(1))
        self.empty()

    async def test_unacknowledged_commit_keeps_one_complete_recording(self):
        await self.confirm()
        active = self.files._active

        @contextmanager
        def lose_reply(*args, **kwargs):
            with active(*args, **kwargs):
                yield
            raise ConnectionError("lost reply")

        with self.assertRaises(ConnectionError), self.reserve() as slot:
            video = await self.stage(slot)
            with patch.object(self.files, "_active", lose_reply):
                slot.publish(video)
        self.assertEqual(self.reopen().reconcile(), Cleanup(0))
        with self.read(slot.id) as saved:
            self.assertTrue(saved.segments)
        with self.assertRaises(Unavailable), self.reserve():
            pass

    async def test_cancel_then_interrupted_staging_and_orphan_symlink(self):
        await self.confirm()
        with self.reserve() as slot:
            await slot.record(self.clock.capture).cancel()
        self.empty()
        with (
            psycopg.connect(self.dsn, autocommit=True) as db,
            self.assertRaises(psycopg.OperationalError),
            self.reserve(store=self.reopen(db=db)) as slot,
        ):
            video = await self.stage(slot)
            os.truncate(video.segments[0].path, 1)
            db.close()
        outside = self.root / "outside"
        outside.mkdir()
        marker = outside / "keep"
        marker.touch()
        (self.files._root / (uuid4().hex + ".event")).symlink_to(outside)
        self.assertEqual(self.reopen().reconcile(), Cleanup(1, orphans=1))
        self.assertTrue(marker.exists())
        self.empty()

    async def test_expiry_includes_earlier_key_and_preserves_first_report(self):
        self.media.clip = self.media.clip.model_copy(update={"seconds": 4})
        await self.confirm()
        with self.assertRaises(Unavailable), self.reserve() as slot:
            video = await self.stage(slot)
            self.now = START + timedelta(seconds=4)
            slot.publish(video)
        self.empty()
        self.assertIsNotNone(self.feed.detail(self.visit))

    async def test_manual_split_cannot_transfer_original_to_another_visit(self):
        await self.confirm()
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        key = await self.save()
        self.scan(100)
        self.assertTrue(self.queue.publish(await self.queue.process()))
        detail = self.feed.detail(self.visit)
        second = self.writer.move(
            detail["members"][0]["member_id"],
            source=self.visit,
            expected=detail["revision"],
        )
        for visit in self.visit, second:
            with self.assertRaises(Unavailable), self.read(key, visit=visit):
                pass
        self.assertEqual(self.files.sweep(), Cleanup(1))
        self.empty()
