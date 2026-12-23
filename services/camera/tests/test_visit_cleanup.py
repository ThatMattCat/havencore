"""Cleanup races on generated Fluent and Clear visits, no live inputs."""

import asyncio
import tempfile
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from test_visit_replay import EXTRAS, VisitReplayCase

from haven_camera import visit_history
from haven_camera.evidence import EvidenceStore
from haven_camera.settings import VisitHistory
from haven_camera.settings_store import RevisionConflict

if EXTRAS:
    from test_visit_replay import DOG, PERSON, PLANE, VisitStore


class CleanupTests(VisitReplayCase):
    history = VisitHistory(days=1, visits_per_camera=5, changes=8)

    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.files = EvidenceStore(
            self.db, self.root, self.inventory, 1, clock=lambda: self.now
        )

    async def two_intervals(self):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG), (40, 44, PERSON)]
        visit = self.burst(10, PERSON, DOG)
        self.assertEqual(self.burst(40), visit)
        self.scan(130)
        self.writer.tick()
        self.assertEqual(self.feed.detail(visit)["end_reason"], "quiet")
        first, pending = await self.process(), await self.process()
        self.assertTrue(self.queue.publish(first))
        return visit, pending

    def paths(self):
        return self.db.execute("""
            SELECT o.label,m.superseded_revision IS NOT NULL FROM camera_member_paths p
            JOIN camera_visit_members m ON m.id=p.member_id
            JOIN camera_observations o ON o.id=p.anchor_id
            ORDER BY 1,2
        """).fetchall()

    def rejected(self, pending):
        job = self.queue._ready[pending]
        before = self.snapshot()
        current = self.feed.detail(pending.visit_id)
        self.assertIsNone(
            self.queue.publish(
                pending, expected_revision=current["revision"] if current else None
            )
        )
        self.assertFalse(self.queue._ready)
        self.assertIsNone(job.report)
        self.assertEqual(self.snapshot(), before)

    async def test_expiry_removes_both_passes_and_rejects_delayed_publication(self):
        visit, pending = await self.two_intervals()
        self.assertEqual(len(self.paths()), 5)
        self.now += timedelta(days=1)
        self.files.sweep()
        self.assertIsNone(self.feed.detail(visit))
        self.rejected(pending)
        self.assertEqual(self.snapshot(), (None, None, None, None, None, 0, 0))

    async def test_older_catalog_reconciles_archived_paths_after_profile_erasure(self):
        visit, pending = await self.two_intervals()
        # Simulate an older writer that had already removed a person's
        # current path before any interval metadata was available.
        self.db.execute("""
            ALTER TABLE camera_visit_members DROP COLUMN replay_id;
            INSERT INTO camera_evidence_erased(scope,id)
                SELECT DISTINCT 'owner',member_id FROM camera_observations
                WHERE source='clear' AND label='person';
            DELETE FROM camera_member_paths WHERE member_id IN
                (SELECT id FROM camera_evidence_erased)
        """)
        self.assertIn(("person", True), self.paths())
        self.store.initialize()
        self.store.initialize()
        self.files.reconcile()
        self.assertEqual(
            self.paths(), [("animal", False), ("animal", True), ("person", False)]
        )
        self.assertEqual(len(self.feed.detail(visit)["members"]), 3)
        self.assertTrue(
            self.queue.publish(
                pending, expected_revision=self.feed.detail(visit)["revision"]
            )
        )

    async def test_missing_inventory_or_mismatched_path_mask_fences_the_write(self):
        _, pending = await self.two_intervals()
        self.db.execute(
            "UPDATE camera_member_paths SET mask_revision='obsolete' WHERE member_id=%s",
            (next(iter(pending.members)),),
        )
        self.rejected(pending)
        await self.start()
        self.pool.spans = [(10, 14, PERSON)]
        self.burst()
        current = await self.queue.process()
        self.assertIsNotNone(current)
        self.db.execute("UPDATE camera_settings_state SET media_inventory=NULL")
        self.rejected(current)

    async def test_visit_erasure_and_pending_tail_survive_regrouping(self):
        visit, pending = await self.two_intervals()
        self.files.erase_owner(visit)
        self.assertFalse(self.paths())
        self.rejected(pending)
        detail = self.feed.detail(visit)
        split = self.writer.move(
            next(iter(pending.members)), source=visit, expected=detail["revision"]
        )
        self.files.reconcile()
        self.assertFalse(self.paths())
        self.assertEqual(len(self.feed.detail(split)["members"]), 1)

    async def test_split_then_track_erasure_withdraws_only_matching_archived_class(
        self,
    ):
        visit, pending = await self.two_intervals()
        detail = self.feed.detail(visit)
        old = self.db.execute(
            "SELECT id FROM camera_visit_members WHERE superseded_revision IS NOT NULL LIMIT 1"
        ).fetchone()[0]
        with self.assertRaises(ValueError):
            self.writer.move(old, source=visit, expected=detail["revision"])
        member = next(
            o["member_id"]
            for o in detail["observations"]
            if o["source"] == "clear" and o["label"] == "person"
        )
        split = self.writer.move(member, source=visit, expected=detail["revision"])
        self.rejected(pending)
        (subject,) = self.feed.detail(split)["members"]
        self.files.erase_owner(subject["track_id"])
        self.assertEqual(
            self.paths(), [("animal", False), ("animal", True), ("person", False)]
        )
        self.writer.move(
            None,
            source=split,
            expected=1,
            target=visit,
            target_revision=detail["revision"] + 1,
        )
        self.assertEqual(len(self.feed.detail(visit)["members"]), 3)
        self.assertEqual(len(self.paths()), 3)

    async def test_pause_withdraws_both_passes(self):
        await self.revoke_and_restore(pause=True)

    async def test_changed_mask_withdraws_both_passes(self):
        await self.revoke_and_restore(pause=False)

    async def revoke_and_restore(self, *, pause):
        visit, pending = await self.two_intervals()
        self.db.execute("CREATE TEMP TABLE saved_paths AS TABLE camera_member_paths")
        original = self.draft.model_copy(deep=True)
        if pause:
            self.draft.cameras[0].enabled = False
        else:
            self.draft.cameras[0].masks.pop()
        self.publish(1)
        self.assertFalse(self.paths())
        self.rejected(pending)
        self.draft = original
        self.publish(2)
        point = self.root / "point"
        visit_history.checkpoint(self.db, point)
        self.db.execute("INSERT INTO camera_member_paths TABLE saved_paths")
        self.assertTrue(self.paths())
        EvidenceStore(
            self.db, self.root, self.inventory, 3, clock=lambda: self.now
        ).restore_history(point)
        self.assertFalse(self.paths())
        self.assertIsNotNone(self.feed.detail(visit))
        with self.assertRaises(RevisionConflict):
            self.writer.tick()

    async def test_restore_fences_pending_result_even_at_same_visit_revision(self):
        visit, pending = await self.two_intervals()
        point = self.root / "point"
        visit_history.checkpoint(self.db, point)
        before = self.feed.detail(visit)
        self.files.restore_history(point)
        self.rejected(pending)
        self.assertEqual(self.feed.detail(visit), before)
        self.assertEqual(len(self.paths()), 5)
        self.assertFalse(self.feed.changes()["items"])

    async def test_replacement_writer_purges_idle_and_queued_work(self):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
        self.burst()
        self.burst(40)
        candidate = await self.process()
        ready = self.queue._ready[candidate]
        waiting = self.queue._queue[0]
        VisitStore(self.db, PLANE.camera, 1, inventory=self.inventory).recover()
        self.queue.expire()
        self.assertFalse(self.queue._ready or self.queue._queue)
        for job in (ready, waiting):
            self.assertFalse(job.report or job.members or job.rows or job.faces)
        self.assertIsNone(self.queue.publish(candidate))

    async def test_erasure_during_decode_and_after_staging(self):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
        self.burst()
        job = self.queue._queue[0]
        receive = job.receive

        def erase(frame):
            receive(frame)
            if len(job.rows) == 1:
                self.files.erase_owner(next(iter(job.members)))

        with patch.object(job, "receive", erase):
            self.assertIsNone(await self.queue.process())
        self.assertEqual(self.queue.counts["erased"], 1)
        self.assertFalse(job.report or job.rows or self.paths())
        self.burst(40)
        candidate = await self.process()
        self.files.erase_owner(next(iter(candidate.members)))
        self.rejected(candidate)

    async def test_stop_during_decode_drops_report_and_reaps_child(self):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
        self.burst()
        self.burst(40)
        candidate = await self.process()
        job = self.queue._queue[0]
        original = job.receive

        def stop(frame):
            original(frame)
            if job.rows:
                self.queue.stop()

        with patch.object(job, "receive", stop):
            self.assertIsNone(await asyncio.wait_for(self.queue.process(), 5))
        self.assertFalse(
            self.queue._ready or self.queue._queue or job.report or job.rows
        )
        self.assertTrue(all(child.returncode is not None for child in self.children))
        self.assertIsNone(self.queue.publish(candidate))
        self.assertIsNone(await self.queue.process())
