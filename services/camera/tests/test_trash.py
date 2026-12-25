"""Recently deleted, with temporary folders and invented reports. No camera, video or real share.

/dev/shm stands in for the mounted share because it is a real mount point.
"""

import asyncio
import hashlib
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from asgi import call
from haven_camera import live
from haven_camera.archive import Archive, Unavailable
from haven_camera import index as listing
from haven_camera import trash as trashing
from haven_camera.trash import LOCAL, SHARE, Busy, Refused, Trash
from test_index import local, report

SHM = Path("/dev/shm")
A, B, C, D = ("20270112-032110-front", "20270112-081500-front", "20270112-090000-yard", "20270111-120000-front")


def hashes(folder: Path) -> dict:
    return {str(p.relative_to(folder)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(folder.rglob("*")) if p.is_file()}


class Clock:
    def __init__(self, now=1_800_000_000.0):
        self.now = now

    def __call__(self):
        return self.now


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name in ("events", "trash"):
            self.addCleanup(shutil.rmtree, SHM / name, True)
            shutil.rmtree(SHM / name, True)
        self.events = self.tmp / "events"
        self.events.mkdir()
        self.clock = Clock()
        self.logged = []
        self.share = Archive(SHM, self.tmp / "archived", 10**9, log=lambda *a: None)
        self.share.probe()

    def trash(self, hours=24.0, share=True):
        return Trash(self.tmp, self.events, self.share if share else None, hours,
                     log=lambda *a: self.logged.append(a), clock=self.clock)

    def archived(self, name, **more):
        folder = local(self.events, report(name, **more))
        self.share.store(folder)
        return self.share.events / name


class Local(Base):
    def test_a_delete_is_one_move_and_a_restore_puts_every_byte_back(self):
        folder = local(self.events, report(A, people=[{"who": "unknown"}], level="notable"))
        before = hashes(folder)
        trash = self.trash()
        note = trash.put_local(A)
        self.assertFalse(folder.exists())
        self.assertEqual(hashes(self.tmp / "trash" / "events" / A), before)
        self.assertEqual((note["where"], note["bytes"]), (LOCAL, sum(len((self.tmp / "trash" / "events" / A / f).read_bytes()) for f in before)))
        shown = trash.shown(A)
        self.assertEqual((shown["id"], shown["stored"], shown["verdict"]["level"]), (A, LOCAL, "notable"))
        self.assertNotIn("context", shown)
        self.assertEqual((trash.names(), trash.used(), trash.used(LOCAL), trash.used(SHARE)), ([A], note["bytes"], note["bytes"], 0))
        trash.restore(A)
        self.assertEqual(hashes(folder), before)
        self.assertEqual((trash.names(), trash.used(), list((self.tmp / "trash" / "events").iterdir())), ([], 0, []))
        self.assertFalse((self.tmp / "trash" / f"{A}.json").exists())

    def test_refusals_leave_the_event_where_it_is(self):
        folder = local(self.events, report(A))
        trash = self.trash()
        with self.assertRaises(FileNotFoundError):
            trash.put_local(B)
        (self.tmp / "trash" / "events" / A).mkdir()
        with self.assertRaises(Refused):
            trash.put_local(A)
        self.assertTrue((folder / "play.mp4").is_file())
        (self.tmp / "trash" / "events" / A).rmdir()
        trash.put_local(A)
        local(self.events, report(A))  # the same name exists again
        with self.assertRaises(Refused):
            trash.restore(A)
        self.assertTrue((self.tmp / "trash" / "events" / A / "play.mp4").is_file())
        self.assertEqual(trash.names(), [A])
        with self.assertRaises(FileNotFoundError):
            trash.restore(B)

    def test_another_disk_is_refused_not_copied(self):
        folder = local(self.events, report(A))
        trash = self.trash()
        with mock.patch("os.rename", side_effect=OSError(18, "Invalid cross-device link")):
            with self.assertRaises(Refused):
                trash.put_local(A)
        self.assertTrue((folder / "play.mp4").is_file())
        self.assertEqual(trash.names(), [])

    def test_only_what_is_past_its_time_is_due(self):
        trash = self.trash(hours=24)
        for name in (A, B, C):
            local(self.events, report(name))
        size = trash.put_local(A)["bytes"]
        self.clock.now += 23 * 3600
        trash.put_local(B)
        self.assertEqual(trash.due(), [])
        self.clock.now += 3600  # A is 24 h old to the second, B one hour
        self.assertEqual(trash.due(), [A])
        self.assertEqual(trash.purge(A), size)
        self.assertEqual((trash.names(), trash.due()), ([B], []))
        self.assertFalse((self.tmp / "trash" / "events" / A).exists())
        self.assertTrue((self.tmp / "trash" / "events" / B / "play.mp4").is_file())
        self.assertTrue((self.events / C / "play.mp4").is_file())  # never deleted, never touched
        self.clock.now -= 5 * 86400  # a clock set back removes nothing
        self.assertEqual(trash.due(), [])
        self.assertEqual(trash.purge(C), 0)  # not in the trash: nothing happens
        self.assertTrue((self.events / C / "play.mp4").is_file())

    def test_zero_hours_makes_everything_due(self):
        local(self.events, report(A))
        trash = self.trash(hours=0)
        trash.put_local(A)
        self.assertEqual(trash.due(), [A])

    def test_after_a_restart_the_notes_are_as_they_were(self):
        for name in (A, B):
            local(self.events, report(name))
        trash = self.trash()
        trash.put_local(A)
        self.clock.now += 100
        trash.put_local(B)
        again = self.trash()
        self.assertEqual(again.rows(), trash.rows())
        self.assertEqual([row["id"] for row in again.rows()], [B, A])  # the last deleted first
        self.assertEqual(again.state()["events"], 2)

    def test_a_folder_without_a_note_is_kept_from_now(self):
        """The worker stopped between the move and the note."""
        folder = local(self.events, report(A, level="concern"))
        os.makedirs(self.tmp / "trash" / "events")
        os.rename(folder, self.tmp / "trash" / "events" / A)
        self.clock.now += 10 * 86400
        trash = self.trash()
        self.assertEqual(trash.names(), [A])
        self.assertEqual(trash.due(), [])  # the full time from now, never removed early
        self.assertEqual(trash.shown(A)["verdict"]["level"], "concern")
        self.clock.now += 24 * 3600
        self.assertEqual(trash.due(), [A])

    def test_a_note_without_a_folder_is_dropped(self):
        local(self.events, report(A))
        trash = self.trash()
        trash.put_local(A)
        shutil.rmtree(self.tmp / "trash" / "events" / A)
        self.assertEqual(self.trash().names(), [])
        self.assertFalse((self.tmp / "trash" / f"{A}.json").exists())

    def test_release_frees_the_oldest_deletes_first_and_no_more_than_asked(self):
        trash = self.trash()
        size = {}
        for name in (A, B, C):
            local(self.events, report(name))
            size[name] = trash.put_local(name)["bytes"]
            self.clock.now += 60
        self.assertEqual(trash.release(LOCAL, 1), size[A])
        self.assertEqual(trash.names(), [B, C])
        self.assertEqual(trash.release(SHARE, 10**9), 0)
        self.assertEqual(trash.release(LOCAL, size[B] + 1), size[B] + size[C])
        self.assertEqual(trash.names(), [])


class OneMoveAtATime(Base):
    """What an independent review of this code asked for."""

    def test_a_restore_never_runs_into_a_removal_of_the_same_event(self):
        folder = local(self.events, report(A))
        before = hashes(folder)
        trash = self.trash()
        trash.put_local(A)
        with trash.claim(A):  # a removal, a restore or a delete of A is under way in another thread
            for work in (trash.restore, trash.purge, trash.expire, trash.put_local):
                with self.assertRaises(Busy):
                    work(A)
            self.assertEqual(trash.release(LOCAL, 10**9), 0)  # the budget leaves it for the next time
        self.assertEqual(hashes(self.tmp / "trash" / "events" / A), before)
        trash.restore(A)
        self.assertEqual(hashes(folder), before)

    def test_restored_and_deleted_again_gets_its_full_time(self):
        local(self.events, report(A))
        trash = self.trash(hours=24)
        trash.put_local(A)
        self.clock.now += 25 * 3600
        due = trash.due()  # the sweep's list, taken before the owner acts
        trash.restore(A)
        trash.put_local(A)
        self.assertEqual(due, [A])
        self.assertIsNone(trash.expire(A))  # looked at again: not due
        self.assertTrue((self.tmp / "trash" / "events" / A / "play.mp4").is_file())
        self.assertIsNone(trash.expire(B))  # not in the trash
        self.clock.now += 24 * 3600
        self.assertGreater(trash.expire(A), 0)
        self.assertEqual(trash.names(), [])

    def test_a_note_that_cannot_be_written_puts_the_event_back(self):
        folder = local(self.events, report(A))
        before = hashes(folder)
        archived = self.archived(B)
        kept = hashes(archived)
        trash = self.trash()
        with mock.patch.object(trashing, "write_json", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(OSError):
                trash.put_local(A)
            with self.assertRaises(OSError):
                trash.put_share(B)
        self.assertEqual((hashes(folder), hashes(archived)), (before, kept))
        self.assertEqual((trash.names(), self.share.has(B), list((self.tmp / "trash" / "events").iterdir())), ([], True, []))
        self.assertEqual(list((SHM / "trash").iterdir()), [])

    def test_one_folder_that_cannot_be_removed_does_not_hold_up_the_rest(self):
        trash = self.trash()
        for name in (A, B):
            local(self.events, report(name))
            trash.put_local(name)
            self.clock.now += 60
        real = shutil.rmtree

        def stuck(path, *more, **kw):
            if Path(path).name == A:
                raise PermissionError(13, "busy")
            return real(path, *more, **kw)

        with mock.patch.object(trashing.shutil, "rmtree", stuck):
            self.assertGreater(trash.release(LOCAL, 10**9), 0)
        self.assertEqual(trash.names(), [A])  # still there, with its note, for the next time
        self.assertTrue((self.tmp / "trash" / "events" / A / "play.mp4").is_file())

    def test_a_note_is_named_by_its_file_and_a_broken_one_is_not_believed(self):
        local(self.events, report(A))
        trash = self.trash()
        trash.put_local(A)
        path = self.tmp / "trash" / f"{A}.json"
        note = json.loads(path.read_text())
        path.write_text(json.dumps({**note, "id": "../../etc", "bytes": "many"}))
        again = self.trash()
        self.assertEqual((again.names(), again.used()), ([A], 0))
        path.write_text(json.dumps({**note, "deleted_at": "yesterday"}))
        self.clock.now += 90 * 86400
        again = self.trash()
        self.assertEqual((again.names(), again.due()), ([A], []))  # dated now, never removed early

    def test_the_share_check_leaves_a_move_under_way_alone(self):
        self.archived(A)
        self.archived(B)
        trash = self.trash()
        trash.put_share(A)
        # B is on its way to the trash: renamed, its note not written yet.
        (SHM / "events" / B).rename(SHM / "trash" / B)
        with trash.claim(B):
            trash.reconcile_share()
            self.assertEqual((trash.names(), self.share.has(B)), ([A], True))
        (SHM / "trash" / B).rename(SHM / "events" / B)
        # A is on its way back: renamed, its note not forgotten yet.
        (SHM / "trash" / A).rename(SHM / "events" / A)
        with trash.claim(A):
            trash.reconcile_share()
            self.assertEqual(trash.names(), [A])
        trash.reconcile_share()
        self.assertEqual(trash.names(), [])

    def test_the_share_budget_asks_again_before_every_removal(self):
        for name in (D, A, B):
            self.archived(name)
        trash = self.trash()
        trash.put_share(D)
        asked = []

        def held():
            asked.append(len(self.share.names()))
            return trash.used(SHARE)

        self.share.max_bytes = self.share.used() + trash.used(SHARE) - 1
        self.share.prune((), held)
        self.assertEqual((self.share.names(), asked), ([B], [2, 1]))

    def test_a_filter_must_be_understood_word_for_word(self):
        self.assertEqual(listing.Filter.problems({"level": "none", "has": ["person"], "look": 1, "quiet": "0", "q": "van", "from": "20270105", "to": "2027-01-06"}), [])
        self.assertEqual(listing.Filter.problems({}), [])
        for wrong in ({"levels": ["none"]}, {"from": "2027-1-5"}, {"to": "tomorrow"}, {"level": 3}, {"has": [1]}, {"look": "yes"}, {"q": 5}, "level=none", None):
            self.assertTrue(listing.Filter.problems(wrong), wrong)


class OnTheShare(Base):
    def test_an_archived_event_moves_within_the_share_and_back(self):
        folder = self.archived(A, people=[{"who": "unknown"}], level="notable")
        before = hashes(folder)
        row = self.share.row(A)
        trash = self.trash()
        note = trash.put_share(A)
        self.assertFalse(folder.exists())
        self.assertEqual(hashes(SHM / "trash" / A), before)
        self.assertFalse(self.share.has(A))
        self.assertFalse((self.tmp / "archived" / f"{A}.json").exists())
        self.assertEqual((note["where"], note["bytes"], trash.used(SHARE)), (SHARE, row["bytes"], row["bytes"]))
        self.assertEqual(list((self.tmp / "trash" / "events").iterdir()), [])  # nothing was copied to this disk
        trash.restore(A)
        self.assertEqual(hashes(folder), before)
        self.assertTrue(self.share.has(A))
        self.assertEqual({k: v for k, v in self.share.row(A).items()}, row)
        self.assertEqual((trash.names(), list((SHM / "trash").iterdir())), ([], []))

    def test_a_share_that_is_away_refuses_and_nothing_moves(self):
        folder = self.archived(A)
        before = hashes(folder)
        trash = self.trash()
        with mock.patch.object(Archive, "mounted", lambda self: False):
            with self.assertRaises(Unavailable):
                trash.put_share(A)
        self.share.down = True
        with self.assertRaises(Unavailable):
            self.share.call(lambda: trash.put_share(A))
        self.share.down = False
        self.assertEqual(hashes(folder), before)
        self.assertTrue(self.share.has(A))
        self.assertEqual(trash.names(), [])
        self.assertFalse((SHM / "trash").exists())
        # In the trash while the share goes away: it stays, and cannot be restored or removed.
        trash.put_share(A)
        with mock.patch.object(Archive, "mounted", lambda self: False):
            for work in (trash.restore, trash.purge):
                with self.assertRaises(Unavailable):
                    work(A)
        self.assertEqual(hashes(SHM / "trash" / A), before)
        self.assertEqual(trash.names(SHARE), [A])

    def test_a_trash_folder_that_is_not_on_the_share_is_never_used(self):
        """The share went away and the plain folder underneath is what answers."""
        self.archived(A)
        trash = self.trash()
        with mock.patch.object(Archive, "on_share", lambda self, path: False):
            with self.assertRaises(Unavailable):
                trash.put_share(A)
        self.assertTrue(self.share.has(A))
        self.assertFalse((SHM / "trash").exists())

    def test_removed_for_good_and_the_share_list_agrees(self):
        self.archived(A)
        keep = self.archived(B)
        kept = hashes(keep)
        trash = self.trash()
        size = trash.put_share(A)["bytes"]
        self.assertEqual(trash.purge(A), size)
        self.assertFalse((SHM / "trash" / A).exists())
        self.assertEqual((trash.names(), self.share.names()), ([], [B]))
        self.assertEqual(hashes(keep), kept)
        self.share.reconcile()  # the trash folder is no event: the list stays as it is
        self.assertEqual(self.share.names(), [B])

    def test_the_share_list_never_brings_a_deleted_event_back(self):
        self.archived(A)
        self.archived(B)
        trash = self.trash()
        trash.put_share(A)
        self.share.reconcile()
        trash.reconcile_share()
        self.assertEqual((self.share.names(), trash.names()), ([B], [A]))
        again = Archive(SHM, self.tmp / "archived", 10**9, log=lambda *a: None)
        again.probe()
        again.reconcile()
        self.assertEqual(again.names(), [B])

    def test_found_on_the_share_without_a_note(self):
        """The share hung, or the worker stopped, right after the move."""
        folder = self.archived(A, level="concern")
        (SHM / "trash").mkdir()
        os.rename(folder, SHM / "trash" / A)
        self.clock.now += 9 * 86400
        trash = self.trash()
        self.assertEqual(trash.names(), [])
        trash.reconcile_share()
        self.assertEqual((trash.names(), trash.due(), self.share.has(A)), ([A], [], False))
        self.assertEqual(trash.shown(A)["verdict"]["level"], "concern")
        # And a note whose folder left the share is dropped.
        shutil.rmtree(SHM / "trash" / A)
        trash.reconcile_share()
        self.assertEqual(trash.names(), [])

    def test_the_share_budget_empties_the_trash_before_stored_events(self):
        for name in (D, A, B, C):
            self.archived(name)
        trash = self.trash()
        size = trash.put_share(D)["bytes"]
        self.share.max_bytes = self.share.used() + size - 1  # three stored and one deleted: a byte too much
        over = self.share.used() + trash.used(SHARE) - self.share.max_bytes
        self.assertEqual(trash.release(SHARE, over), size)
        self.share.prune((), trash.used(SHARE))
        self.assertEqual((trash.names(), self.share.names()), ([], [A, B, C]))  # the deleted one was enough
        # A deleted event that is still kept counts: the oldest stored one goes when that is not enough.
        trash.put_share(A)
        self.share.max_bytes = self.share.used() + trash.used(SHARE) - 1
        self.share.prune((), trash.used(SHARE))
        self.assertEqual((trash.names(), self.share.names()), ([A], [C]))


class Worker(unittest.IsolatedAsyncioTestCase):
    """The worker's routes: delete, the list, restore, remove for good."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, True)
        for name in ("events", "trash"):
            self.addCleanup(shutil.rmtree, SHM / name, True)
            shutil.rmtree(SHM / name, True)
        for name, value in (("EVENTS", self.tmp / "events"), ("MEDIA", self.tmp), ("VERDICT", False), ("TRASH_HOURS", 24.0)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        live.EVENTS.mkdir()
        self.state = live.State()
        self.state.share = Archive(SHM, self.tmp / "archived", 10**9, log=lambda *a: None)
        self.state.share.probe()
        local(live.EVENTS, report(A, people=[{"who": "unknown", "next": B}], level="notable"))
        local(live.EVENTS, report(B, people=[{"previous": A}]))
        self.state.share.store(local(live.EVENTS, report(C, vehicles=1)))
        self.app = live.build_app(self.state)

    async def ask(self, method, path, body=None, query=""):
        status, _, found = await call(self.app, method, path, query, body)
        return status, found

    async def ids(self):
        return [row["id"] for row in (await self.ask("GET", "/events"))[1]]

    async def test_delete_restore_delete_and_remove_for_good(self):
        before = {A: hashes(live.EVENTS / A), C: hashes(SHM / "events" / C)}
        self.assertEqual(await self.ids(), [C, B, A])
        self.assertEqual((await self.ask("GET", "/events", query="limit=1"))[1][0]["id"], C)
        for name in (A, C):
            status, found = await self.ask("DELETE", f"/events/{name}")
            self.assertEqual((status, found["deleted"], found["trashed"]), (200, name, True))
            self.assertTrue(found["purge_at"])
        # Gone from every list, count and route that a page or a phone reads.
        self.assertEqual(await self.ids(), [B])
        page = (await self.ask("GET", "/events/page", query="counts=1"))[1]
        self.assertEqual(([r["id"] for r in page["events"]], page["total"], page["counts"]["matched"]), ([B], 1, 1))
        self.assertNotIn("linked", page["events"][0])  # its link to a deleted event is not shown
        for path in (f"/events/{A}", f"/events/{A}/thumb.jpg", f"/events/{A}/video.mp4", f"/events/{C}", f"/events/{C}/video.mp4"):
            self.assertEqual((await self.ask("GET", path))[0], 404, path)
        self.assertEqual((await self.ask("POST", f"/events/{A}/verdict"))[0], 409)  # verdicts are off here; never a judge
        self.assertEqual((await self.ask("PUT", f"/events/{A}/feedback", {"right": True}))[0], 404)
        self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 404)
        self.assertEqual(live.events_of(self.state, "front"), [B])
        self.assertEqual(live.around(self.state, B, {"from": 0, "to": 2**60}), [])
        # In Recently deleted, with their bytes still counted.
        status, kept = await self.ask("GET", "/trash")
        self.assertEqual(([r["id"] for r in kept["rows"]], kept["events"], kept["hours"]), ([C, A], 2, 24.0))
        self.assertEqual((kept["rows"][0]["stored"], kept["rows"][1]["stored"]), ("share", "local"))
        self.assertTrue(all(r["deleted_at"] and r["purge_at"] for r in kept["rows"]))
        health = (await self.ask("GET", "/health"))[1]
        self.assertEqual((health["trash"]["events"], health["index"]["events"]), (2, 1))
        self.assertEqual((await self.ask("GET", f"/trash/{A}"))[1]["verdict"]["level"], "notable")
        self.assertEqual((await self.ask("GET", f"/trash/{B}"))[0], 404)
        # Back, byte for byte, and listed again.
        for name in (A, C):
            self.assertEqual(await self.ask("POST", f"/trash/{name}/restore"), (200, {"restored": name}))
        self.assertEqual(await self.ids(), [C, B, A])
        self.assertEqual({A: hashes(live.EVENTS / A), C: hashes(SHM / "events" / C)}, before)
        self.assertEqual((await self.ask("GET", "/trash"))[1]["rows"], [])
        self.assertEqual((await self.ask("POST", f"/trash/{A}/restore"))[0], 404)
        # Deleted again and removed for good: only these two, and B is as it was.
        kept_b = hashes(live.EVENTS / B)
        for name in (A, C):
            self.assertEqual((await self.ask("DELETE", f"/events/{name}"))[0], 200)
            self.assertEqual(await self.ask("DELETE", f"/trash/{name}"), (200, {"removed": name}))
        self.assertEqual((await self.ask("DELETE", f"/trash/{B}"))[0], 404)
        self.assertEqual((await self.ids(), hashes(live.EVENTS / B)), ([B], kept_b))
        self.assertFalse((SHM / "trash" / C).exists() or (self.tmp / "trash" / "events" / A).exists())
        self.assertEqual((await self.ask("GET", "/health"))[1]["trash"]["events"], 0)

    async def test_what_cannot_be_deleted_now_says_why_and_stays(self):
        self.state.jobs.put_nowait(A)  # waiting for its analysis
        status, found = await self.ask("DELETE", f"/events/{A}")
        self.assertEqual((status, "analysis" in found["detail"]), (409, True))
        self.state.jobs.get_nowait()
        self.state.archiving = B
        self.assertEqual((await self.ask("DELETE", f"/events/{B}"))[0], 409)
        self.state.archiving = None
        self.state.tagging = B
        self.assertEqual((await self.ask("DELETE", f"/events/{B}"))[0], 409)
        self.state.tagging = None
        self.state.share.down = True  # the share is away
        status, found = await self.ask("DELETE", f"/events/{C}")
        self.assertEqual((status, found["detail"]), (503, "The recordings share is unavailable."))
        self.state.share.down = False
        self.assertEqual(await self.ids(), [C, B, A])
        self.assertTrue((SHM / "events" / C / "play.mp4").is_file())
        self.assertEqual((await self.ask("GET", "/trash"))[1]["rows"], [])
        self.assertEqual((await self.ask("DELETE", "/events/20270101-000000-nope"))[0], 404)
        self.assertEqual((await self.ask("DELETE", "/events/..%2F..%2Fetc"))[0], 404)

    async def test_an_event_whose_recording_is_being_saved_cannot_be_deleted(self):
        """Between the end of a recording and its place in the queue no camera holds the event."""
        self.state.sealing.add(A)
        status, found = await self.ask("DELETE", f"/events/{A}")
        self.assertEqual((status, found["detail"]), (409, "This event is still being recorded."))
        self.assertTrue(self.state.busy(A))
        self.assertTrue((live.EVENTS / A / "play.mp4").is_file())
        self.state.sealing.discard(A)
        self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 200)

    async def test_close_marks_the_event_until_its_video_is_saved(self):
        gate = asyncio.Event()

        class Event:
            id, rec = A, None

            async def finish(self, end_ms, reason):
                await gate.wait()

        cam = mock.Mock(state=self.state, event=Event(), finishing=set(), clear_end=None)
        live.close(cam, 1000, "quiet")
        self.assertIsNone(cam.event)
        self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 409)
        gate.set()
        await asyncio.gather(*cam.finishing)
        await asyncio.sleep(0)
        self.assertEqual((self.state.sealing, (await self.ask("DELETE", f"/events/{A}"))[0]), (set(), 200))

    async def test_two_moves_of_one_event_answer_busy(self):
        self.assertEqual((await self.ask("DELETE", f"/events/{C}"))[0], 200)
        with self.state.trash.claim(C):
            for method, path in (("POST", f"/trash/{C}/restore"), ("DELETE", f"/trash/{C}")):
                status, found = await self.ask(method, path)
                self.assertEqual((status, "moved just now" in found["detail"]), (409, True))
        with self.state.trash.claim(A):
            self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 409)
        self.assertTrue((SHM / "trash" / C / "play.mp4").is_file() and (live.EVENTS / A / "play.mp4").is_file())

    async def test_zero_hours_removes_an_archived_event_at_once(self):
        with mock.patch.object(live, "TRASH_HOURS", 0.0):
            status, found = await self.ask("DELETE", f"/events/{C}")
        self.assertEqual((status, found["trashed"]), (200, False))
        self.assertFalse((SHM / "events" / C).exists() or (SHM / "trash" / C).exists())
        self.assertEqual((await self.ids(), self.state.trash.names()), ([B, A], []))

    async def test_an_event_deleted_while_the_budget_is_counted_counts_once(self):
        size = sum(f.stat().st_size for f in (live.EVENTS / A).rglob("*") if f.is_file())
        self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 200)
        local(live.EVENTS, report(A, people=[{"who": "unknown", "next": B}], level="notable"))  # seen in both places
        both = sum(f.stat().st_size for d in (A, B) for f in (live.EVENTS / d).rglob("*") if f.is_file())
        self.assertGreater(self.state.trash.used(LOCAL), 0)
        self.assertEqual(self.state.trash.used(LOCAL, {A}), 0)
        with mock.patch.object(live, "MAX_GB", (both + size // 2) / 2**30):  # room for both stored events, not for a third
            live.prune(self.state.trash)
        self.assertTrue((live.EVENTS / A / "play.mp4").is_file() and (live.EVENTS / B / "play.mp4").is_file())
        self.assertEqual(self.state.trash.names(), [A])

    async def test_the_sweep_goes_on_past_an_event_it_cannot_remove(self):
        clock = Clock()
        self.state.trash.clock = clock
        for name in (A, B):
            self.assertEqual((await self.ask("DELETE", f"/events/{name}"))[0], 200)
        clock.now += 25 * 3600
        real = shutil.rmtree

        def stuck(path, *more, **kw):
            if Path(path).name == A:
                raise PermissionError(13, "busy")
            return real(path, *more, **kw)

        with mock.patch.object(live, "TRASH_SETTLE_S", 0), mock.patch.object(live, "TRASH_EVERY_S", 0.01), \
                mock.patch.object(trashing.shutil, "rmtree", stuck):
            task = asyncio.create_task(live.trash_forever(self.state))
            await asyncio.sleep(0.2)
            task.cancel()
        self.assertEqual(self.state.trash.names(), [A])

    async def test_a_filter_that_is_not_understood_selects_nothing(self):
        for body in ({"filter": {"levels": ["none"]}}, {"filter": {"from": "2027-1-5"}}, {"filter": {"level": "none", "camera": "front"}}):
            status, found = await self.ask("POST", "/events/selection", body)
            self.assertEqual(status, 422, body)
            self.assertEqual((await self.ask("POST", "/jobs", {"action": "delete", **body}))[0], 422)
        self.assertEqual((await self.ask("POST", "/events/selection", {"filter": {"level": "none"}}))[1]["events"], 2)
        self.assertEqual(await self.ids(), [C, B, A])

    async def test_a_restore_while_the_share_is_away_is_refused(self):
        self.assertEqual((await self.ask("DELETE", f"/events/{C}"))[0], 200)
        self.state.share.down = True
        for method, path in (("POST", f"/trash/{C}/restore"), ("DELETE", f"/trash/{C}")):
            self.assertEqual((await self.ask(method, path))[0], 503)
        self.state.share.down = False
        self.assertTrue((SHM / "trash" / C / "play.mp4").is_file())
        self.assertEqual((await self.ask("POST", f"/trash/{C}/restore"))[0], 200)

    async def test_zero_hours_removes_at_once(self):
        with mock.patch.object(live, "TRASH_HOURS", 0.0):
            status, found = await self.ask("DELETE", f"/events/{A}")
        self.assertEqual((status, found["trashed"], found["purge_at"]), (200, False, None))
        self.assertFalse((live.EVENTS / A).exists())
        self.assertEqual((await self.ask("GET", "/trash"))[1]["rows"], [])

    async def test_a_copy_on_both_disks_leaves_one_event_in_the_trash(self):
        """The archiver had stored the event and not yet removed the local copy."""
        local(live.EVENTS, report(C, vehicles=1))
        self.assertEqual((await self.ask("DELETE", f"/events/{C}"))[0], 200)
        self.assertFalse((live.EVENTS / C).exists() or (SHM / "events" / C).exists())
        self.assertTrue((SHM / "trash" / C / "play.mp4").is_file())
        self.assertEqual(await self.ids(), [B, A])

    async def test_the_local_budget_empties_the_trash_first(self):
        self.assertEqual((await self.ask("DELETE", f"/events/{A}"))[0], 200)
        size = self.state.trash.used(LOCAL)
        with mock.patch.object(live, "MAX_GB", (size + 10) / 2**30):  # room for one event
            live.prune(self.state.trash)
        self.assertEqual(self.state.trash.names(), [])
        self.assertTrue((live.EVENTS / B / "play.mp4").is_file())  # the stored event stayed

    async def test_the_sweep_removes_only_what_is_past_its_time(self):
        clock = Clock()
        self.state.trash.clock = clock
        for name in (A, C):
            self.assertEqual((await self.ask("DELETE", f"/events/{name}"))[0], 200)
            clock.now += 3600
        clock.now += 22 * 3600 + 1  # A: 24 h and a second. C: 23 h and a second.
        with mock.patch.object(live, "TRASH_SETTLE_S", 0), mock.patch.object(live, "TRASH_EVERY_S", 0.01):
            task = asyncio.create_task(live.trash_forever(self.state))
            await asyncio.sleep(0.2)
            self.assertEqual(self.state.trash.names(), [C])
            self.assertTrue((SHM / "trash" / C / "play.mp4").is_file())
            self.state.share.down = True  # due, but the share is away: it waits
            clock.now += 3600
            await asyncio.sleep(0.1)
            self.assertEqual(self.state.trash.names(), [C])
            self.state.share.down = False
            await asyncio.sleep(0.2)
            task.cancel()
        self.assertEqual(self.state.trash.names(), [])
        self.assertFalse((SHM / "trash" / C).exists())
        self.assertEqual(await self.ids(), [B])
        self.assertTrue((live.EVENTS / B / "play.mp4").is_file())


if __name__ == "__main__":
    unittest.main()
