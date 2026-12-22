"""Bound private history and rehearse restoration in disposable schemas only."""

import asyncio
import gzip
import json
import tempfile
import unittest
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock
from uuid import uuid4

import psycopg
import yaml
from test_settings import cli
from test_visits import DRIVE, ENTRY, START, VisitCase

from haven_camera import visit_history
from haven_camera.evidence import EvidenceStore
from haven_camera.settings import VisitHistory
from haven_camera.settings_store import RevisionConflict, SettingsError
from haven_camera.visits import VisitPolicy, VisitStore

DAY = 86400000


class VisitHistoryTests(VisitCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.point = self.root / "checkpoint"

    def enable(self, *, days=1, keep=3, changes=4):
        self.inventory.visit_history = VisitHistory(
            days=days, visits_per_camera=keep, changes=changes
        )
        self.publish(1)
        self.writer = self.open_writer(ENTRY)
        return self.files(2)

    def files(self, revision):
        return EvidenceStore(
            self.db, self.root, self.inventory, revision, clock=self.now
        )

    def open_writer(self, camera):
        writer = VisitStore(self.db, camera, 2, clock=self.now)
        writer.recover()
        return writer

    def count(self, table):
        return self.db.execute(f"SELECT count(*) FROM camera_{table}").fetchone()[0]

    def test_opt_in_age_live_fence_and_delayed_edge(self):
        for key, value in [("changes", False), ("days", 0), ("visits_per_camera", -1)]:
            with self.assertRaises(ValueError):
                VisitHistory(
                    **({"days": 1, "visits_per_camera": 3, "changes": 3} | {key: value})
                )
        old = self.signal("old")
        self.at(DAY)
        self.writer.tick()
        default = self.files(1)
        default.sweep()
        self.assertIsNotNone(self.feed.detail(old))
        files = self.enable()
        with self.assertRaises(RevisionConflict):
            default.sweep()
        live = self.signal("live")
        self.at(2 * DAY)
        self.assertEqual(
            visit_history.preview(self.db, self.inventory.visit_history, self.now()), 1
        )
        files.reconcile()
        self.assertIsNone(self.feed.detail(old))
        self.assertEqual(self.feed.detail(live)["state"], "active")
        self.assertIsNone(self.signal("old", observed=START))
        self.writer.tick()
        files.sweep()
        self.assertEqual(self.count("visits"), 0)
        self.assertEqual(self.count("visit_outbox"), 0)
        # Pausing a camera removes its writer, but must never undo expiry.
        self.db.execute("DELETE FROM camera_visit_streams")
        self.writer.recover()
        self.assertIsNone(self.signal("late", observed=START + timedelta(days=1)))
        self.assertIsNotNone(self.signal("fresh"))

    def test_long_run_two_independent_cameras_and_paging(self):
        files = self.enable(keep=7, changes=5)
        peer = self.open_writer(DRIVE)
        latest = {}
        for i in range(1440):
            self.at(i * 600000)
            writer = self.writer if i % 3 else peer
            latest[writer.camera] = self.signal(f"start{i}", writer=writer)
            self.signal(f"also{i}", label="person", writer=writer)
            self.at(i * 600000 + 9000)
            writer.tick()
            if i % 32 == 31:
                files.sweep()
                self.assertEqual(self.count("visits"), 14)
                self.assertEqual(self.count("observations"), 28)
                self.assertLessEqual(self.count("visit_outbox"), 33)
        self.store.initialize()
        self.assertEqual(self.count("visit_members"), 28)
        self.assertEqual(self.count("evidence_erased"), 0)
        for camera, key in latest.items():
            first = self.feed.visits(camera, limit=3)
            self.assertEqual(first["items"][0]["visit_id"], key)
            page = self.feed.activity(camera, True, first["next"])
            self.assertEqual(len(page["items"]), 4)
            with self.assertRaises(ValueError):
                self.feed.changes(first["next"])
        self.assertEqual(len(self.feed.changes()["items"]), 5)
        self.assertEqual(
            self.db.execute("SELECT position FROM camera_visit_cursor").fetchone(),
            (4320,),
        )

    def test_batch_limit_and_upgrade_keep_active_continuation(self):
        files = self.enable(keep=1)
        for i in range(130):
            self.at(i * 10000)
            self.signal(f"visit{i}")
        self.writer.policy = VisitPolicy(maximum_s=10)
        self.at(1300000)
        parent = self.signal("start")
        self.at(1306000)
        self.signal("middle")
        self.at(1310000)
        current = self.signal("end")
        self.assertEqual(self.feed.detail(current)["previous_id"], parent)
        self.db.execute("""
            ALTER TABLE camera_visit_cursor DROP COLUMN discarded_through;
            DROP TABLE camera_visit_erased;
            ALTER TABLE camera_route_passages DROP COLUMN incomplete
        """)
        self.store.initialize()
        self.at(DAY * 2)
        files.sweep()
        self.assertEqual(self.count("visits"), 132 - visit_history.BATCH)
        self.store.initialize()
        files.sweep()
        self.assertEqual(self.count("visits"), 1)
        self.assertIsNone(self.feed.detail(current)["previous_id"])
        self.assertEqual(self.feed.detail(current)["state"], "active")

    def test_interrupted_sweep_rolls_back_deletions_and_cursor(self):
        files = self.enable(keep=1, changes=1)
        first = self.signal("old")
        self.at(10000)
        self.signal("second")
        self.at(320000)
        self.writer.tick()
        before = self.feed.changes()
        self.db.execute("""ALTER TABLE camera_visit_cursor ADD CONSTRAINT fail_sweep
                           CHECK (discarded_through=0)""")
        with self.assertRaises(psycopg.errors.CheckViolation):
            files.sweep()
        self.assertEqual(self.count("visit_erased"), 0)
        self.assertIsNotNone(self.feed.detail(first))
        self.assertEqual(self.feed.changes(), before)
        self.db.execute("ALTER TABLE camera_visit_cursor DROP CONSTRAINT fail_sweep")
        files.sweep()
        self.assertIsNone(self.feed.detail(first))
        self.assertEqual(len(self.feed.changes()["items"]), 1)

    def test_moves_stay_with_current_members_and_trim_to_visible_history(self):
        files = self.enable(keep=1)
        first = self.signal("leave")
        self.signal("move")
        self.at(10000)
        second = self.signal("arrive")
        self.at(20000)
        self.writer.tick()
        member = next(
            o["member_id"]
            for o in self.feed.detail(first)["observations"]
            if o["source_event_id"] == "move"
        )
        for i in range(105):
            self.writer.move(
                member,
                source=first if i % 2 == 0 else second,
                target=second if i % 2 == 0 else first,
                expected=i + (3 if i % 2 == 0 else 2),
                target_revision=i + (2 if i % 2 == 0 else 3),
            )
        before = self.feed.detail(second)
        files.sweep()
        self.assertEqual(self.count("visit_moves"), 100)
        self.assertEqual(before, self.feed.detail(second))
        self.at(320000)
        files.sweep()
        self.assertIsNone(self.feed.detail(first))
        self.assertEqual(self.count("visit_moves"), 0)
        self.assertEqual(
            self.feed.detail(second)["observations"], before["observations"]
        )

    @unittest.skipUnless(find_spec("fastapi") and find_spec("httpx"), "requires API")
    def test_expired_http_cursors_restart_at_retained_tail(self):
        import httpx

        from haven_camera.service import reads

        files = self.enable(keep=2, changes=2)
        first = self.signal("first")
        self.at(10000)
        self.signal("second")
        self.at(20000)
        self.signal("third")
        page = self.feed.visits(ENTRY, limit=1)
        older = self.feed.visits(ENTRY, limit=2)["next"]
        change = self.feed.changes(limit=1)["next"]
        self.at(330000)
        self.writer.tick()
        files.sweep()
        self.assertIsNone(self.feed.detail(first))
        self.assertEqual(len(self.feed.activity(ENTRY, True, page["next"])["items"]), 1)
        self.signal("fourth")
        self.at(660000)
        self.writer.tick()
        files.sweep()

        async def verify():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=reads(self.dsn, "x" * 48)),
                base_url="http://test/v1/",
                headers={"authorization": "Bearer " + "x" * 48},
            ) as api:
                for route, key in [
                    ("changes?", change),
                    ("visits?camera=demo_entry&", older),
                    ("activity?camera=demo_entry&sound=true&", older),
                ]:
                    response = await api.get(route + f"after={key}")
                    self.assertEqual(response.status_code, 400)
                self.assertEqual((await api.get(f"visits/{first}")).status_code, 404)
                tail = (await api.get("changes?limit=1")).json()
                last = (await api.get("changes?after=" + tail["next"])).json()
                self.assertEqual(last["items"][0]["revision"], 2)
                self.assertIsNone(last["next"])

        asyncio.run(verify())

    def test_protect_pending_and_sent_until_expiry(self):
        files = self.enable(keep=1, changes=1)
        visit = self.signal("first")
        self.at(9000)
        self.writer.tick()
        self.signal("second")
        self.signal("further")
        files.sweep()
        broker = Mock(return_value=True)
        self.assertTrue(self.feed.publish_one(broker))
        payload = broker.call_args.args[1]
        files.sweep()
        self.assertEqual(self.feed.resolve(payload)["visit_id"], visit)
        self.assertEqual(len(self.feed.changes()["items"]), 3)
        self.at(300000)
        files.sweep()
        self.assertIsNone(self.feed.resolve(payload))
        self.assertEqual(len(self.feed.changes()["items"]), 1)
        self.assertFalse(self.feed.publish_one(broker))

    def test_restore_same_catalog_fences_even_fresh_closed_claim_and_unions_erasures(
        self,
    ):
        files = self.enable()
        old = self.signal("old")
        self.at(9000)
        self.writer.tick()
        failed = Mock(return_value=False)
        with self.assertRaises(OSError):
            self.feed.publish_one(failed)
        payload = failed.call_args.args[1]
        checkpoint = self.feed.changes()["items"][-1]["event_id"]
        owner, other = uuid4(), uuid4()
        files.erase_owner(owner)
        visit_history.checkpoint(self.db, self.point)
        self.assertEqual(self.point.stat().st_mode & 0o777, 0o600)
        self.assertNotIn(b"demo_entry", gzip.decompress(self.point.read_bytes()))
        self.db.execute("DELETE FROM camera_evidence_erased")
        files.erase(other)
        files.restore_history(self.point)
        files.restore_history(self.point)
        self.assertIsNotNone(self.feed.detail(old))
        self.assertEqual(self.count("evidence_erased"), 2)
        self.assertIsNone(self.feed.resolve(payload))
        self.at(15000)
        self.assertFalse(self.feed.publish_one(Mock()))
        self.assertEqual(self.feed.changes()["items"], [])
        with self.assertRaises(ValueError):
            self.feed.changes(checkpoint)
        with self.assertRaises(RevisionConflict):
            self.signal("stale")
        self.writer.recover()
        self.signal("new")
        self.assertTrue(self.feed.publish_one(Mock(return_value=True)))
        with self.assertRaises(SettingsError):
            files.restore_history(self.point)

    def test_restore_before_split_does_not_revive_moved_and_erased_fact(self):
        files = self.enable(keep=1)
        original = self.signal("purged")
        self.at(500)
        self.signal("kept")
        self.at(10000)
        self.writer.tick()
        moved = self.feed.detail(original)["observations"][0]["member_id"]
        # Take an isolated copy of the rows that predate a split.
        tables = (
            "visit_streams",
            "visit_cursor",
            "visits",
            "visit_members",
            "observations",
            "visit_outbox",
        )
        for table in tables:
            self.db.execute(f"CREATE TEMP TABLE backup_{table} AS TABLE camera_{table}")
        split = self.writer.move(moved, source=original, expected=3)
        self.at(310000)
        files.sweep()
        self.assertIsNone(self.feed.detail(split))
        self.assertEqual(len(self.feed.detail(original)["observations"]), 1)
        visit_history.checkpoint(self.db, self.point)
        self.db.execute("DELETE FROM camera_visit_erased")
        for table in reversed(tables):
            self.db.execute(f"DELETE FROM camera_{table}")
        for table in tables:
            self.db.execute(f"INSERT INTO camera_{table} TABLE backup_{table}")
        self.assertEqual(len(self.feed.detail(original)["observations"]), 2)
        files.restore_history(self.point)
        self.assertIsNone(self.feed.detail(original))
        self.assertEqual(self.count("observations"), 0)
        self.assertEqual(
            self.db.execute("SELECT position FROM camera_visit_cursor").fetchone(), (5,)
        )
        self.writer.recover()
        self.assertIsNone(self.signal("purged", observed=START))

    def test_restore_drops_records_aged_out_since_checkpoint(self):
        files = self.enable()
        old = self.signal("snapshot")
        self.at(10000)
        self.writer.tick()
        visit_history.checkpoint(self.db, self.point)
        self.at(DAY)
        files.restore_history(self.point)
        self.assertIsNone(self.feed.detail(old))
        self.assertEqual(self.count("visit_outbox"), 0)

    def test_cli_checkpoint_preview_and_restore_reject_damage_and_other_volume(self):
        files = self.enable()
        key = self.signal("current")
        host = self.root / "host.yaml"
        host.write_text(yaml.safe_dump(self.inventory.model_dump()))

        def run(*args):
            return cli(*args, env={"HAVEN_CAMERA_SETTINGS_DSN": self.dsn})

        result = run("history-preview", "--inventory", host)
        self.assertEqual(json.loads(result.stdout), {"enabled": True, "due": 0})
        self.assertEqual(run("history-checkpoint", self.point).returncode, 0)
        self.assertNotEqual(run("history-checkpoint", self.point).returncode, 0)
        broken = self.root / "broken"
        broken.write_bytes(self.point.read_bytes()[:-1])
        with self.assertRaises(EOFError):
            files.restore_history(broken)
        self.assertIsNotNone(self.feed.detail(key)["notice"])
        volume = self.db.execute(
            "SELECT media_volume FROM camera_settings_state"
        ).fetchone()[0]
        self.db.execute(
            "UPDATE camera_settings_state SET media_volume=gen_random_uuid()"
        )
        with self.assertRaises(SettingsError):
            self.files(2).restore_history(self.point)
        self.db.execute("UPDATE camera_settings_state SET media_volume=%s", (volume,))
        with psycopg.connect(self.dsn, autocommit=True) as other:
            other.execute("SELECT pg_advisory_lock(714265,1)")
            with self.assertRaises(SettingsError):
                files.restore_history(self.point)
        result = run(
            "history-restore",
            self.point,
            "--inventory",
            host,
            "--media-root",
            self.root,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIsNone(self.feed.detail(key)["notice"])
