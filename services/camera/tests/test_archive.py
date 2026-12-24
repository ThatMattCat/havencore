"""The share archive with temporary folders. No camera, network or real share.

/dev/shm stands in for the mounted share because it is a real mount point.
"""

import json
import os
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from haven_camera.archive import Archive, Unavailable, tree

SHM = Path("/dev/shm")


def event(directory: Path, name: str, state="analysed", size=1000):
    path = directory / name
    (path / "clear").mkdir(parents=True)
    (path / "faces").mkdir()
    tracks = [{"static": False, "name": "Ann", "faces": [{"file": "a1"}]}, {"static": True}]
    (path / "event.json").write_text(
        json.dumps({"id": name, "state": state, "fluent": {"samples": []}, "analysis": {"tracks": tracks}})
    )
    (path / "thumb.jpg").write_bytes(b"t" * 10)
    (path / "play.mp4").write_bytes(b"p" * size)
    (path / "clear" / "0.mp4").write_bytes(b"c" * size)
    (path / "faces" / "a1.jpg").write_bytes(b"f" * 10)
    return path


class NotMounted(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.local = self.tmp / "events"
        self.root = self.tmp / "share"
        self.root.mkdir()
        self.archive = Archive(self.root, self.tmp / "archived", 10**9, log=lambda *a: None)

    def test_plain_folder_is_never_written(self):
        source = event(self.local, "20260101-000000-front")
        self.assertFalse(self.archive.mounted())
        self.assertFalse(self.archive.probe())
        self.assertTrue(self.archive.down)
        self.assertFalse(self.archive.mounted_now)
        with self.assertRaises(Unavailable):
            self.archive.store(source)
        with self.assertRaises(Unavailable):
            self.archive.reconcile()
        with self.assertRaises(Unavailable):
            self.archive.call(lambda: 1)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertTrue((source / "play.mp4").is_file())
        self.assertFalse(self.archive.has(source.name))

    def test_a_folder_that_only_claims_to_be_mounted_is_refused(self):
        """If the mount goes away after the first check, nothing stays behind."""
        source = event(self.local, "20260101-000000-front")
        with patch.object(Archive, "mounted", side_effect=[True, False, False]):
            with self.assertRaises(Unavailable):
                self.archive.store(source)
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertTrue((source / "play.mp4").is_file())

    def test_unmounted_call_fails_inside_the_thread(self):
        self.archive.down = False
        with self.assertRaises(Unavailable):
            self.archive.call(lambda: 1)


@unittest.skipUnless(os.path.ismount(SHM) and not (SHM / "events").exists(), "needs an empty /dev/shm mount")
class Mounted(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.addCleanup(shutil.rmtree, SHM / "events", True)
        self.local = self.tmp / "events"
        self.logged = []
        self.archive = Archive(SHM, self.tmp / "archived", 10**9, log=lambda *a: self.logged.append(a))

    def test_probe(self):
        self.assertTrue(self.archive.mounted())
        self.assertTrue(self.archive.down)
        self.assertTrue(self.archive.probe())
        self.assertFalse(self.archive.down)
        self.assertTrue(self.archive.mounted_now)
        self.assertGreater(self.archive.total, 0)
        self.assertEqual(self.archive.call(lambda: 7), 7)

    def test_move(self):
        source = event(self.local, "20260101-000000-front")
        want = tree(source)
        self.assertEqual(self.archive.store(source), sum(want.values()))
        final = SHM / "events" / source.name
        self.assertEqual(tree(final), want)
        self.assertEqual((final / "clear" / "0.mp4").read_bytes(), b"c" * 1000)
        self.assertFalse(source.exists())
        self.assertEqual([p.name for p in (SHM / "events").iterdir()], [source.name])
        row = self.archive.row(source.name)
        self.assertEqual(
            (row["names"], row["tracks"], row["faces"], row["has_video"], row["bytes"]),
            (["Ann"], 1, 1, True, sum(want.values())),
        )
        self.assertNotIn("fluent", row)
        self.assertEqual(self.archive.used(), sum(want.values()))
        # A second archive object finds the row again.
        again = Archive(SHM, self.tmp / "archived", 10**9)
        self.assertEqual(again.names(), [source.name])

    def test_bad_copy_keeps_the_local_event(self):
        source = event(self.local, "20260101-000000-front")

        def short(source, target):
            Path(target).write_bytes(b"x")

        with patch("haven_camera.archive.copy", short):
            with self.assertRaises(OSError):
                self.archive.store(source)
        self.assertTrue((source / "play.mp4").is_file())
        self.assertEqual(list((SHM / "events").iterdir()), [])
        self.assertFalse(self.archive.has(source.name))

    def test_interrupted_moves_finish(self):
        """A stale temporary copy is replaced and a finished one is not copied again."""
        source = event(self.local, "20260101-000000-front")
        want = tree(source)
        stale = SHM / "events" / ".tmp-20260101-000000-front"
        stale.mkdir(parents=True)
        (stale / "play.mp4").write_bytes(b"half")
        shutil.copytree(source, self.tmp / "copy")
        self.archive.store(source)
        self.assertFalse(stale.exists())
        # The local copy came back, as after a stop between rename and delete.
        shutil.copytree(self.tmp / "copy", source)
        with patch("haven_camera.archive.copy", side_effect=AssertionError("copied again")):
            self.archive.store(source)
        self.assertFalse(source.exists())
        self.assertEqual(tree(SHM / "events" / source.name), want)
        # A changed local copy replaces the archived one.
        shutil.copytree(self.tmp / "copy", source)
        (source / "play.mp4").write_bytes(b"new")
        self.archive.store(source)
        self.assertEqual((SHM / "events" / source.name / "play.mp4").read_bytes(), b"new")

    def test_prune_remove_and_reconcile(self):
        names = [f"2026010{i}-000000-front" for i in (1, 2, 3)]
        for name in names:
            self.archive.store(event(self.local, name))
        each = self.archive.used() // 3
        self.archive.max_bytes = each * 2
        self.archive.prune(keep={names[0]})
        self.assertEqual(self.archive.names(), [names[0], names[2]])
        self.assertFalse((SHM / "events" / names[1]).exists())
        self.archive.prune()
        self.assertEqual(self.archive.names(), [names[0], names[2]])
        self.archive.remove(names[0])
        self.assertEqual(self.archive.names(), [names[2]])
        # Rows are rebuilt from the share and stale ones dropped.
        (self.tmp / "archived" / f"{names[2]}.json").unlink()
        (SHM / "events" / ".tmp-x").mkdir()
        fresh = Archive(SHM, self.tmp / "archived", 10**9)
        fresh.remember("20250101-000000-front", {"state": "analysed"}, {"a": 1})
        fresh.reconcile()
        self.assertEqual(fresh.names(), [names[2]])
        self.assertEqual(fresh.row(names[2])["state"], "analysed")
        self.assertFalse((SHM / "events" / ".tmp-x").exists())

    def test_hung_share_times_out(self):
        self.assertTrue(self.archive.probe())
        release = threading.Event()
        self.addCleanup(release.set)
        started = time.monotonic()
        with self.assertRaises(Unavailable):
            self.archive.call(release.wait, timeout=0.2)
        self.assertLess(time.monotonic() - started, 2)
        self.assertTrue(self.archive.down)
        started = time.monotonic()
        with self.assertRaises(Unavailable):
            self.archive.call(lambda: 1)
        self.assertLess(time.monotonic() - started, 0.1)
        release.set()
        self.assertTrue(self.archive.probe())
        self.assertEqual(self.archive.call(lambda: 1), 1)

    def test_hung_probe_is_not_repeated(self):
        release = threading.Event()
        self.addCleanup(release.set)
        with patch.object(Archive, "mounted", side_effect=lambda: release.wait() or True):
            self.assertFalse(self.archive.probe(timeout=0.2))
            self.assertTrue(self.archive.probing)
            self.assertFalse(self.archive.probe(timeout=0.2))
            self.assertEqual(self.archive.calls, 1)
            release.set()
            time.sleep(0.2)
        self.assertTrue(self.archive.probe())


if __name__ == "__main__":
    unittest.main()
