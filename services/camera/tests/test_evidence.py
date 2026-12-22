"""Synthetic main pictures, temporary private storage and disposable PostgreSQL."""

import asyncio
import errno
import io
import os
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor, wait
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import psycopg
from test_recovery import drain, numbered
from test_settings_store import PostgresCase

from haven_camera import encoding
from haven_camera.evidence import Cleanup, EvidenceStore, StoragePressure, Unavailable
from haven_camera.ingest import Supervisor
from haven_camera.media_volume import Volume
from haven_camera.settings import Media, Region, Retention, redacted_template, resolve
from haven_camera.settings_store import RevisionConflict, SettingsError
from haven_camera.video import Picture, fixture_streams

ENTRY = "demo_entry"
DRIVE = "demo_drive"


def fresh(_):
    return True


def decode(data):
    import av

    with av.open(io.BytesIO(data)) as source:
        if len(source.streams) != 1 or source.streams[0].type != "video":
            raise AssertionError("expected just one video stream")
        return [frame.reformat(format="rgb24") for frame in source.decode(video=0)]


def pixel(frame, x, y):
    plane = frame.planes[0]
    start = y * plane.line_size + x * 3
    return bytes(plane)[start : start + 3]


@unittest.skipUnless(find_spec("av"), "requires video extra")
class EvidenceTests(PostgresCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.now = datetime(2030, 1, 2, tzinfo=timezone.utc)
        self.owner = uuid4()
        self.live = Picture(
            (ENTRY, "main"),
            2,
            5,
            100,
            self.now,
            self.now,
            1,
            object(),
            320,
            160,
            bytes([210, 45, 60]) * 320 * 160,
            100,
        )
        self.second = replace(
            self.live,
            observed_ms=200,
            sequence=6,
            observed_at=self.now + timedelta(milliseconds=100),
        )
        self.media = Media(save_stills=True, save_clips=True)
        self.draft.cameras[0].media = self.media
        self.inventory.sources[0].allow_stills = True
        self.inventory.sources[0].allow_clips = True
        self.inventory.reserve_bytes = 8192

    def open(self, db=None):
        return EvidenceStore(
            db or self.db,
            self.root,
            self.inventory,
            self.revision,
            clock=lambda: self.now,
        )

    def activate(self):
        self.revision = self.publish(self.store.status().active).active
        self.files = self.open()

    def save(self, **kwargs):
        return self.files.save_still(self.live, (self.owner,), current=fresh, **kwargs)

    def read(self, key):
        return self.files.read(key, camera=ENTRY, owner=self.owner)

    def path(self, key):
        return self.files._root / (key.hex + ".blob")

    def count(self):
        return self.db.execute("SELECT count(*) FROM camera_evidence").fetchone()[0]

    def test_independent_consents_stock_settings_export_and_restore(self):
        self.draft.cameras[0].media = Media()
        self.activate()
        with self.assertRaises(Unavailable):
            self.save()
        with self.assertRaises(Unavailable):
            self.files.save_clip([self.live, self.second], (self.owner,), current=fresh)
        self.assertFalse(list(self.files._root.iterdir()))
        self.draft.cameras[0].media = Media(save_clips=True)
        self.activate()
        self.store.mark_good(self.revision)
        with self.assertRaises(Unavailable):
            self.save()
        self.files.save_clip([self.live, self.second], (self.owner,), current=fresh)
        self.draft.cameras[0].media = Media(save_stills=True)
        self.activate()
        self.save()
        with self.assertRaises(Unavailable):
            self.files.save_clip([self.live, self.second], (self.owner,), current=fresh)
        with self.assertRaises(SettingsError):
            self.store.restore(self.revision, self.inventory, {})
        self.assertNotIn("media", redacted_template(self.draft)["cameras"][0])

    def test_both_masks_before_crop_thumbnail_and_lossless_silent_clip(self):
        import av

        self.activate()
        track = uuid4()
        crop = (0, 0, 319, 155)
        saved = self.save(track_id=track, crop=crop, thumbnail=True)
        clip = self.files.save_clip(
            iter([self.live, self.second]), (self.owner,), current=fresh, track_id=track
        )
        (still,) = decode(self.read(saved.id))
        (thumb,) = decode(self.read(saved.thumbnail))
        encoded = self.read(clip.id)
        with av.open(io.BytesIO(encoded)) as source:
            codec = source.streams.video[0].codec_context
            self.assertEqual(
                (
                    codec.color_primaries,
                    codec.color_trc,
                    codec.colorspace,
                    codec.color_range,
                ),
                (1, 13, 0, 2),
            )
        video = decode(encoded)
        self.assertEqual([round(f.time * 1000) for f in video], [0, 100])
        self.assertEqual((still.width, still.height), (319, 155))
        self.assertEqual(thumb.width, 256)
        for frame in [still, thumb, *video]:
            self.assertEqual(pixel(frame, 0, 0), bytes(3))
            self.assertEqual(pixel(frame, frame.width - 1, 0), bytes(3))
            self.assertEqual(pixel(frame, 120, 60), self.live.rgb[:3])
        self.assertEqual(pixel(video[0], 48, 0), bytes(3))
        self.assertEqual(pixel(video[0], 49, 0), self.live.rgb[:3])
        self.assertEqual(self.path(saved.id).stat().st_mode & 0o777, 0o600)
        self.assertEqual(self.files._root.stat().st_mode & 0o777, 0o700)
        self.assertNotIn(str(self.root), repr(saved))
        fields = self.db.execute(
            """SELECT revision,epoch,track_id,crop,start_at,end_at,kind,length(mask_revision)
               FROM camera_evidence WHERE id=%s""",
            (saved.id,),
        ).fetchone()
        self.assertEqual(
            fields, (1, 2, track, list(crop), self.now, self.now, "unidentified", 64)
        )
        self.assertEqual(
            self.db.execute(
                "SELECT end_at-start_at FROM camera_evidence WHERE id=%s", (clip.id,)
            ).fetchone()[0],
            timedelta(milliseconds=200),
        )
        for camera, owner in [(ENTRY, uuid4()), (DRIVE, self.owner)]:
            with self.assertRaises(Unavailable):
                self.files.read(saved.id, camera=camera, owner=owner)

    def test_real_recovery_to_storage_stop_and_timing(self):
        self.draft.cameras[1].enabled = False
        self.activate()
        path = self.root / "pair.mkv"
        numbered(path, 128, 7)
        streams = fixture_streams(
            self.draft,
            self.inventory,
            {("two_arrivals", role): path for role in ("main", "sub")},
        )

        async def run():
            async with Supervisor(streams) as capture:
                start = capture.buffers[ENTRY, "main"].start_ms
                await drain(capture)
                pictures = []
                gaps = await capture.recover(ENTRY, start, start + 700, pictures.append)
                self.assertFalse(gaps)
                self.now = pictures[-1].observed_at
                loop = asyncio.get_running_loop()

                async def current(frame):
                    return capture.current(frame)

                def check(frame):
                    return asyncio.run_coroutine_threadsafe(
                        current(frame), loop
                    ).result(3)

                saved = await asyncio.to_thread(
                    self.files.save_clip, pictures, (self.owner,), current=check
                )
                await capture.stop(ENTRY)
                with self.assertRaises(Unavailable):
                    self.files.save_still(
                        pictures[0], (self.owner,), current=capture.current
                    )
                return saved

        frames = decode(self.read(asyncio.run(run()).id))
        self.assertEqual(
            [round(f.time * 1000) for f in frames], list(range(0, 700, 100))
        )
        self.assertTrue(all(pixel(f, 0, 0) == bytes(3) for f in frames))
        self.assertGreater(pixel(frames[-1], 60, 30), pixel(frames[0], 60, 30))

    def test_refuse_gaps_mixed_inputs_bad_crops_and_stale_results(self):
        self.activate()
        for change in [
            {"observed_ms": 201},
            {"observed_ms": 90},
            {"epoch": 3},
            {"session": object()},
            {"stream": (DRIVE, "main")},
            {"duration_ms": 0},
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.files.save_clip(
                    [self.live, replace(self.second, **change)],
                    (self.owner,),
                    current=fresh,
                )
        for crop in [(0, 0, 321, 160), (0, -1, 5, 6), (10, 10, 0, 0)]:
            with self.assertRaises(ValueError):
                self.save(crop=crop)
        with self.assertRaises(ValueError):
            self.files.save_still(b"not pixels", (self.owner,), current=fresh)
        checks = iter([True, True, False])
        with self.assertRaises(Unavailable):
            self.files.save_still(
                self.live, (self.owner,), current=lambda _: next(checks)
            )
        self.assertEqual(self.count(), 0)
        self.assertFalse(list(self.files._root.iterdir()))

    def test_per_kind_expiry_shared_release_and_derivative_fencing(self):
        self.media.known = Retention(seconds=1)
        self.media.clip = Retention(seconds=2)
        self.media.unidentified = Retention(seconds=3)
        self.activate()
        other = uuid4()
        shared = self.files.save_still(
            self.live, (self.owner, other), current=fresh, thumbnail=True
        )
        known = self.save(known=True, thumbnail=True)
        clip = self.files.save_clip(
            [self.live, self.second], (self.owner,), current=fresh
        )
        self.now += timedelta(seconds=1)
        for key in [known.id, known.thumbnail]:
            with self.assertRaises(Unavailable):
                self.read(key)
        self.assertEqual(self.files.sweep(), Cleanup(2))
        self.assertTrue(self.read(clip.id))
        self.now += timedelta(seconds=1)
        self.assertEqual(self.files.sweep(), Cleanup(1))
        self.assertEqual(self.files.erase_owner(self.owner), Cleanup(0))
        for key in [shared.id, shared.thumbnail]:
            with self.assertRaises(Unavailable):
                self.read(key)
            self.assertTrue(self.files.read(key, camera=ENTRY, owner=other))
        with self.assertRaises(Unavailable):
            self.save()
        self.now += timedelta(seconds=1)
        self.assertEqual(self.files.sweep(), Cleanup(2))
        self.assertEqual(self.files.sweep(), Cleanup(0))
        self.assertFalse(list(self.files._root.iterdir()))

    def test_erase_last_owner_or_primary_removes_thumbnail_and_restore_replays_ledger(
        self,
    ):
        self.activate()
        first = self.save(thumbnail=True)
        self.assertEqual(self.files.erase(first.id), Cleanup(2))
        self.assertEqual(self.files.erase(first.id), Cleanup(0))
        self.save(thumbnail=True)
        self.assertEqual(self.files.erase_owner(self.owner), Cleanup(2))
        # Simulate restoring older rows and then importing a newer erasure ledger.
        self.owner = uuid4()
        shared = self.save(thumbnail=True)
        self.db.execute(
            "INSERT INTO camera_evidence_erased(scope,id) VALUES ('owner',%s)",
            (self.owner,),
        )
        with self.assertRaises(Unavailable):
            self.read(shared.id)
        self.assertEqual(self.files.reconcile(), Cleanup(2))
        self.assertFalse(self.path(shared.id).exists())
        self.assertEqual(self.count(), 0)

    def test_preview_includes_dependents_and_honors_stricter_retention_on_restore(self):
        self.activate()
        self.store.mark_good(self.revision)
        primary = self.save(thumbnail=True)
        known = self.save(known=True)
        self.now += timedelta(seconds=5)
        self.media.unidentified = Retention(seconds=2)
        proposal = self.files.preview(ENTRY, self.media)
        self.assertEqual(proposal.shortened_files, 2)
        self.assertEqual(
            proposal.newly_due_bytes,
            len(self.read(primary.id)) + len(self.read(primary.thumbnail)),
        )
        self.assertEqual(
            proposal.held_bytes, proposal.newly_due_bytes + len(self.read(known.id))
        )
        self.assertEqual(proposal.proposed_cap_bytes, self.media.max_bytes)
        self.activate()
        with self.assertRaises(SettingsError):
            self.store.restore(self.revision, self.inventory, {})
        self.assertEqual(self.files.sweep(), Cleanup(2))
        self.assertTrue(self.read(known.id))

    def test_stricter_mask_source_inventory_and_deadline_survive_later_relaxation(self):
        self.activate()
        saved = self.save(thumbnail=True)
        original = self.files
        self.inventory.sources[0].masks.clear()
        with self.assertRaises(RevisionConflict):
            self.open()
        self.media.unidentified = Retention(seconds=2)
        self.activate()
        with self.assertRaises(RevisionConflict):
            original.read(saved.id, camera=ENTRY, owner=self.owner)
        for key in [saved.id, saved.thumbnail]:
            with self.assertRaises(Unavailable):
                self.read(key)
        current = self.save()
        self.media.unidentified = Retention(seconds=60)
        self.activate()
        self.assertTrue(self.read(current.id))
        self.now += timedelta(seconds=2)
        self.assertEqual(self.files.sweep(), Cleanup(3))

    def test_mask_publication_during_slow_io_blocks_old_reads_and_queued_writes(self):
        self.activate()
        saved = self.save()
        original = Volume.read

        def revoke(volume, *args):
            data = original(volume, *args)
            self.draft.cameras[0].masks.append(self.inventory.sources[0].masks[0])
            self.publish(self.revision)
            return data

        with patch.object(Volume, "read", revoke), self.assertRaises(RevisionConflict):
            self.read(saved.id)
        with self.assertRaises(RevisionConflict):
            self.save()
        self.activate()
        with self.assertRaises(Unavailable):
            self.read(saved.id)

    def test_reload_during_encode_cannot_publish_old_pixels_under_a_new_mask(self):
        self.activate()
        saved = self.save(thumbnail=True)
        clip = self.files.save_clip(
            [self.live, self.second], (self.owner,), current=fresh
        )
        original = encoding.still

        def change_mask(*args):
            data = original(*args)
            self.draft.cameras[0].masks.append(
                Region(id="private", polygon=[[0.3, 0], [0.6, 0], [0.6, 1], [0.3, 1]])
            )
            self.revision = self.publish(self.revision).active
            self.files.reload(self.revision, resolve(self.draft, self.inventory))
            return data

        with (
            patch.object(encoding, "still", change_mask),
            self.assertRaises(RevisionConflict),
        ):
            self.save(thumbnail=True)
        self.assertEqual(self.count(), 3)
        for key in (saved.id, saved.thumbnail, clip.id):
            with self.assertRaises(Unavailable):
                self.read(key)
        (new,) = decode(self.read(self.save().id))
        self.assertEqual(pixel(new, 120, 60), bytes(3))
        self.draft.cameras[0].masks.pop()
        self.activate()
        for key in (saved.id, saved.thumbnail, clip.id):
            with self.assertRaises(Unavailable):
                self.read(key)
        self.assertEqual(self.files.sweep(), Cleanup(0))
        self.now += timedelta(days=1)
        self.assertEqual(self.files.sweep(), Cleanup(4))

    def test_supervisor_reload_during_read_still_fences_the_old_revision(self):
        self.activate()
        saved = self.save(thumbnail=True)
        original = Volume.read

        def reload_before_release(volume, *args):
            data = original(volume, *args)
            self.draft.cameras[0].masks.append(self.inventory.sources[0].masks[0])
            self.revision = self.publish(self.revision).active
            self.files.reload(self.revision, resolve(self.draft, self.inventory))
            return data

        with (
            patch.object(Volume, "read", reload_before_release),
            self.assertRaises(RevisionConflict),
        ):
            self.read(saved.thumbnail)
        with self.assertRaises(Unavailable):
            self.read(saved.thumbnail)

    def test_camera_kind_host_caps_and_no_eviction(self):
        self.activate()
        first = self.save()
        size = len(self.read(first.id))
        self.media.unidentified = Retention(max_bytes=size)
        self.activate()
        with self.assertRaisesRegex(StoragePressure, "kind"):
            self.save()
        self.media.max_bytes = size
        self.activate()
        with self.assertRaisesRegex(StoragePressure, "camera"):
            self.save(known=True)
        self.inventory.media_bytes = size
        self.activate()
        with self.assertRaisesRegex(StoragePressure, "volume"):
            self.save()
        self.assertTrue(self.read(first.id))
        self.files.erase(first.id)
        self.save()
        self.assertEqual(self.count(), 1)

    def test_disable_during_write_does_not_publish_or_revive_on_reenable(self):
        self.activate()
        prior = self.save()
        write = Volume.write

        def disable(volume, key, data):
            write(volume, key, data)
            self.media.save_stills = False
            self.publish(self.revision)

        with (
            patch.object(Volume, "write", disable),
            self.assertRaises(RevisionConflict),
        ):
            self.save()
        self.assertEqual(self.count(), 1)
        self.assertEqual(list(self.files._root.iterdir()), [self.path(prior.id)])
        self.media.save_stills = True
        self.activate()
        with self.assertRaises(Unavailable):
            self.read(prior.id)

    def test_reserve_rounding_including_thumbnail_and_full_disk_during_write(self):
        self.activate()

        def disk(blocks):
            return SimpleNamespace(f_bavail=blocks, f_frsize=4096)

        for blocks in (0, 2, 3, 4, 6):
            with (
                patch("os.fstatvfs", return_value=disk(blocks)),
                patch.object(Volume, "write", side_effect=AssertionError),
                self.assertRaisesRegex(StoragePressure, "reserve"),
            ):
                self.save(thumbnail=True)
        with (
            patch("os.fstatvfs", side_effect=[disk(7), disk(2)]),
            self.assertRaisesRegex(StoragePressure, "reserve"),
        ):
            self.save(thumbnail=True)
        with (
            patch("os.replace", side_effect=OSError(errno.ENOSPC, "synthetic")),
            self.assertRaisesRegex(StoragePressure, "full"),
        ):
            self.save()
        self.assertEqual(self.count(), 0)
        self.assertFalse(list(self.files._root.iterdir()))
        with patch("os.fstatvfs", side_effect=[disk(7), disk(3)]):
            self.save(thumbnail=True)

    def test_interrupt_write_before_and_after_rename_cleanup_retries_and_orphans(self):
        self.activate()
        with (
            patch("os.replace", side_effect=KeyboardInterrupt),
            self.assertRaises(KeyboardInterrupt),
        ):
            self.save()
        write = Volume.write

        def crash(volume, key, data):
            write(volume, key, data)
            raise KeyboardInterrupt

        with patch.object(Volume, "write", crash), self.assertRaises(KeyboardInterrupt):
            self.save()
        self.assertEqual(self.count(), 2)
        root = self.files._root
        self.assertEqual(len(list(root.glob("*.part"))), 1)
        self.assertEqual(len(list(root.glob("*.blob"))), 1)
        (root / (uuid4().hex + ".part")).touch()
        (root / (uuid4().hex + ".blob")).touch()
        unrelated = root / "leave.txt"
        unrelated.touch()
        self.assertEqual(self.open().reconcile(), Cleanup(2, 2))
        self.assertEqual(list(root.iterdir()), [unrelated])
        saved = self.save(thumbnail=True)
        with (
            patch.object(Volume, "remove", side_effect=PermissionError),
            self.assertRaises(PermissionError),
        ):
            self.files.erase(saved.id)
        self.assertTrue(self.path(saved.id).exists())
        with self.assertRaises(Unavailable):
            self.read(saved.id)
        self.assertEqual(self.open().reconcile(), Cleanup(2))
        self.assertEqual(self.open().reconcile(), Cleanup(0))

    def test_missing_corrupt_and_symlinked_files_never_read_or_followed(self):
        self.activate()
        gone = self.save(thumbnail=True)
        bad = self.save()
        linked = self.save()
        self.path(gone.id).unlink()
        self.path(bad.id).write_bytes(bytes(self.path(bad.id).stat().st_size))
        target = self.root / "target"
        self.path(linked.id).rename(target)
        self.path(linked.id).symlink_to(target)
        for key in [gone.id, bad.id, linked.id]:
            with self.assertRaises(Unavailable):
                self.read(key)
        self.assertEqual(self.files.reconcile(), Cleanup(4, 0, 3))
        self.assertTrue(target.is_file())
        os.chmod(self.root, 0o755)
        with self.assertRaises(PermissionError):
            self.open()

    def test_concurrent_writers_share_quota_and_reader_precedes_unlink(self):
        self.activate()
        first = self.save()
        self.inventory.media_bytes = len(self.read(first.id))
        self.files.erase(first.id)
        self.activate()
        barrier = threading.Barrier(2)

        def save(_):
            with psycopg.connect(self.dsn, autocommit=True) as db:
                store = self.open(db)
                barrier.wait(5)
                try:
                    return store.save_still(self.live, (self.owner,), current=fresh)
                except StoragePressure:
                    return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            (saved,) = [s for s in pool.map(save, range(2)) if s]
            entered = threading.Event()
            proceed = threading.Event()
            read = Volume.read

            def slow(volume, *args):
                entered.set()
                self.assertTrue(proceed.wait(5))
                return read(volume, *args)

            with (
                psycopg.connect(self.dsn, autocommit=True) as db,
                patch.object(Volume, "read", slow),
            ):
                other = self.open(db)
                result = pool.submit(self.read, saved.id)
                self.assertTrue(entered.wait(5))
                erased = pool.submit(other.erase, saved.id)
                self.assertFalse(wait([erased], timeout=0.1).done)
                proceed.set()
                self.assertTrue(result.result(timeout=5))
                self.assertEqual(erased.result(timeout=5), Cleanup(1))
        with self.assertRaises(Unavailable):
            self.read(saved.id)
