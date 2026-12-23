"""Measured positions from synthetic tracker scans and disposable private history."""

import asyncio
import gzip
import tempfile
import unittest
from importlib.util import find_spec
from itertools import pairwise
from pathlib import Path
from uuid import uuid4

import psycopg
from test_settings_store import PostgresCase
from test_spatial import configure, scan
from test_visits import DRIVE, ENTRY, EXTRAS, START

from haven_camera import visit_history
from haven_camera.evidence import EvidenceStore
from haven_camera.object_paths import MAX_POINTS, PAGE_SIZE, Sample, _simplify
from haven_camera.replay import FakeClock
from haven_camera.settings import Region, VisitHistory
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import box, cases
    from haven_camera.visit_tracks import TrackRecorder


def strip(left, right):
    return Region(polygon=[[left, 0.7], [right, 0.7], [right, 1], [left, 1]])


class SimplificationTests(unittest.TestCase):
    def test_preserves_a_reversal_even_without_a_spatial_rule(self):
        points = tuple(
            Sample(i * 200, (x, 0.5), i == 0, False)
            for i, x in enumerate([0.1, 0.2, 0.3, 0.2, 0.1])
        )
        compact = _simplify(_simplify(points, ()), ())
        self.assertEqual([p.ms for p in compact], [0, 400, 800])

    def test_no_shortcut_through_mask_or_across_discontinuity(self):
        mask = strip(0.45, 0.55)
        points = (
            Sample(0, (0.4, 0.8), True, False),
            Sample(100, (0.5, 0.5), False, False),
            Sample(200, (0.6, 0.8), False, False),
            Sample(300, (0.6, 0.8), True, False),
        )
        for a, b in pairwise(points):
            self.assertFalse(mask.touches(a.foot, b.foot))
        self.assertTrue(mask.touches(points[0].foot, points[2].foot))
        compact = _simplify(points, (mask,))
        self.assertEqual([p.ms for p in compact], [0, 200, 300])
        self.assertTrue(all(p.start for p in compact))


@unittest.skipUnless(EXTRAS, "requires detection extra")
class PathTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.clock = FakeClock(START)
        self.feed = VisitFeed(self.db, clock=self.clock.now)
        self.tracker = Tracker(ENTRY)
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def start(self, *, inventory=True):
        self.publish(0)
        self.writer = VisitStore(
            self.db,
            ENTRY,
            1,
            clock=self.clock.now,
            inventory=self.inventory if inventory else None,
        )
        self.writer.recover()
        self.record = TrackRecorder(self.writer)

    def files(self, revision=1):
        return EvidenceStore(
            self.db, self.root, self.inventory, revision, clock=self.clock.now
        )

    def observe(self, ms, *detections, **options):
        self.clock.advance_to(ms)
        self.update = scan(self.tracker, ms, *detections, **options)
        return self.record.observe(self.update)

    def paths(self, visit):
        revision = self.feed.detail(visit)["revision"]
        return self.feed.paths(ENTRY, visit, revision)["items"]

    def test_long_activity_turn_crossing_late_arrival_and_continuation(self):
        configure(self.draft)
        self.start()
        turn = [0.4, 0.4, 0.43, 0.48, 0.53, 0.57, 0.57, 0.55, 0.51, 0.48, 0.44]
        for ms in range(0, 301001, 200):
            x = turn[ms // 200] if ms < len(turn) * 200 else 0.43
            dog = [box(0.75, "animal")] if 90200 <= ms <= 92000 else []
            visit = self.observe(ms, box(x), *dog)
            if ms == 200:
                first = visit
            if ms == 92000:
                self.assertEqual(visit, first)
                self.assertEqual(len(self.paths(first)), 2)
        self.assertNotEqual(first, visit)
        self.writer.finish_replay()
        old = self.feed.detail(first)
        new = self.feed.detail(visit)
        self.assertEqual(old["end_reason"], "limit")
        self.assertEqual(new["previous_id"], first)
        self.assertLess(len(old["observations"]), 320)
        self.assertLess(old["revision"], 320)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_member_paths").fetchone(), (3,)
        )
        person, dog = sorted(self.paths(first), key=lambda p: -len(p["points"]))
        self.assertEqual(len(person["points"]), MAX_POINTS)
        self.assertTrue(person["simplified"])
        self.assertFalse(dog["simplified"])
        self.assertEqual(dog["points"][-1]["ms"], 1600)
        samples = {p["ms"] + 200: p for p in person["points"]}
        self.assertEqual(len(samples), MAX_POINTS)
        self.assertEqual(max(samples), 300000)
        for ms in (200, 600, 800, 1000, 1200, 1600, 1800, 2000):
            self.assertAlmostEqual(samples[ms]["x"], turn[ms // 200])
        self.assertEqual(sum(s["start"] for s in samples.values()), 1)
        self.assertEqual(
            sum(
                f["kind"] == "crossing"
                for o in old["observations"]
                for f in o["spatial"]
            ),
            2,
        )
        (continued,) = self.paths(visit)
        self.assertNotEqual(continued["member_id"], person["member_id"])
        self.assertEqual(continued["anchor_id"], new["observations"][0]["id"])
        self.assertTrue(continued["points"][0]["start"])
        self.assertEqual(
            [p["ms"] for p in continued["points"]], [0, 200, 400, 600, 800]
        )

    def test_unreliable_missing_quiet_gap_and_epoch_reset(self):
        self.start()
        car = box(0.4, "vehicle")
        self.assertIsNone(self.observe(0, car))
        visit = self.observe(200, car)
        self.observe(400, car)
        self.observe(600, box(0.4, "vehicle", score=0.53))
        self.assertEqual(self.update.associations[0].reason, "weak")
        self.observe(800, car)
        self.observe(1000)
        self.observe(1200, car)
        self.observe(1400, coverage="gap")
        self.observe(1600, car)
        self.observe(1800, coverage="quiet")
        self.observe(2000, car)
        self.observe(3400, car)
        self.observe(3600, car)
        self.observe(3800, car, epoch=2)
        fresh = self.observe(4000, car, epoch=2)
        self.assertNotEqual(visit, fresh)
        (path,) = self.paths(visit)
        self.assertEqual(
            [(p["ms"], p["start"]) for p in path["points"]],
            [
                (0, True),
                (200, False),
                (600, True),
                (1000, True),
                (1400, True),
                (1800, False),
                (3200, True),
                (3400, False),
            ],
        )
        self.assertEqual(
            self.paths(fresh)[0]["points"],
            [{"x": 0.4, "y": 0.8, "ms": 0, "start": True}],
        )

    def test_full_visit_flushes_old_tail_and_reanchors_all_current_tracks(self):
        self.start()
        car = box(0.4, "vehicle")
        self.observe(0, car)
        first = self.observe(200, car)
        # Simulate a busy visit at its 512-observation boundary. A second
        # subject becomes reliable before the vehicle's next heartbeat.
        self.db.execute(
            """INSERT INTO camera_observations
               (id,member_id,camera,epoch,source,observed_at,received_at,kind,label,producer,validity)
               SELECT gen_random_uuid(),member_id,camera,epoch,'fixture',observed_at,received_at,
                      kind,label,producer,validity FROM camera_observations
                      CROSS JOIN generate_series(1,511)"""
        )
        self.observe(400, car, box(0.7))
        second = self.observe(600, car, box(0.7))
        self.assertNotEqual(first, second)
        self.assertEqual(self.feed.detail(second)["previous_id"], first)
        (original,) = self.paths(first)
        self.assertEqual([p["ms"] for p in original["points"]], [0, 200])
        paths = self.paths(second)
        self.assertEqual(len(paths), 2)
        for item in paths:
            self.assertNotEqual(item["anchor_id"], original["anchor_id"])
            (point,) = item["points"]
            self.assertTrue(point["start"])
            self.assertEqual(point["ms"], 0)

    def test_masks_apply_without_zones_and_end_flushes_subsecond_turns(self):
        self.inventory.sources[0].masks.append(strip(0.44, 0.47))
        self.draft.cameras[0].masks.append(strip(0.54, 0.55))
        self.start()
        for i, x in enumerate([0.4, 0.4, 0.44, 0.46, 0.49, 0.52, 0.57, 0.58, 0.56]):
            visit = self.observe(100 * i, box(x, "vehicle"))
        self.assertEqual(self.feed.detail(visit)["revision"], 1)
        self.assertEqual(len(self.paths(visit)[0]["points"]), 1)
        self.record.end(self.tracker.stop()[0])
        (path,) = self.paths(visit)
        self.assertEqual(
            [p["ms"] for p in path["points"]], [0, 300, 400, 500, 600, 700]
        )
        self.assertEqual([p["ms"] for p in path["points"] if p["start"]], [0, 300, 500])
        self.assertFalse(self.writer.object_paths)

    def test_ambiguous_merge_ends_tracks_and_never_rejoins(self):
        self.start()
        merged = dict(cases())["merged"]
        for ms, boxes in merged:
            visit = self.observe(ms, *boxes.values())
        members = self.feed.detail(visit)["members"]
        self.assertCountEqual(
            [m["end_reason"] for m in members], ["ambiguous"] * 2 + [None] * 2
        )
        self.writer.finish_replay()
        self.assertEqual(len(self.paths(visit)), 4)
        for item in self.paths(visit):
            self.assertTrue(item["points"][0]["start"])
            self.assertFalse(any(p["x"] == 0.5 for p in item["points"]))

    def test_rollback_retry_and_restart_keep_only_committed_points(self):
        self.start()
        for i in range(6):
            visit = self.observe(i * 200, box(0.4))
        self.db.execute(
            "ALTER TABLE camera_visit_outbox ADD CONSTRAINT fail CHECK (revision < 2)"
        )
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.observe(1200, box(0.4))
        self.assertEqual(len(self.paths(visit)[0]["points"]), 1)
        self.db.execute("ALTER TABLE camera_visit_outbox DROP CONSTRAINT fail")
        for _ in range(2):
            self.assertEqual(self.record.observe(self.update), visit)
        before = self.paths(visit)
        self.assertEqual(
            [p["ms"] for p in before[0]["points"]], list(range(0, 1001, 200))
        )
        self.observe(1400, box(0.4))
        self.store.initialize()
        replacement = VisitStore(
            self.db, ENTRY, 1, inventory=self.inventory, clock=self.clock.now
        )
        replacement.recover()
        with self.assertRaises(RevisionConflict):
            self.observe(1600, box(0.4))
        self.assertEqual(self.paths(visit), before)
        self.assertEqual(self.feed.detail(visit)["end_reason"], "restart")

    def test_move_retention_and_offline_restore(self):
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=4, changes=8
        )
        self.start()
        for ms in range(0, 1001, 200):
            visit = self.observe(ms, box(0.45), box(0.67, "vehicle"))
        self.clock.advance_to(9500)
        self.writer.tick()
        before = self.paths(visit)
        self.assertEqual(len(before), 2)
        item, other = before
        revision = self.feed.detail(visit)["revision"]
        split = self.writer.move(item["member_id"], source=visit, expected=revision)
        self.assertIsNone(self.feed.paths(ENTRY, visit, revision))
        self.assertEqual(self.paths(visit), [other])
        self.assertEqual(self.paths(split), [item])
        self.writer.move(
            None, source=split, expected=1, target=visit, target_revision=revision + 1
        )
        self.assertFalse(self.paths(split))
        point = self.root / "recovery.gz"
        visit_history.checkpoint(self.db, point)
        self.assertNotIn(b'"points"', gzip.decompress(point.read_bytes()))
        files = self.files()
        files.restore_history(point)
        self.assertEqual(self.paths(visit), before)
        self.clock.advance_to(86410000)
        files.sweep()
        self.assertIsNone(self.feed.detail(visit))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_member_paths").fetchone(), (0,)
        )

    def test_owner_erasure_fences_pending_tail_mask_change_survives_restore(self):
        self.start()
        for ms in range(0, 1001, 200):
            visit = self.observe(ms, box(0.4), box(0.7))
        item, other = self.paths(visit)
        self.files().erase_owner(item["member_id"])
        self.observe(1200, box(0.4), box(0.7))
        self.writer.finish_replay()
        self.assertEqual(
            [p["member_id"] for p in self.paths(visit)], [other["member_id"]]
        )
        self.db.execute("CREATE TEMP TABLE saved AS TABLE camera_member_paths")
        self.inventory.sources[0].masks.append(strip(0.3, 0.75))
        self.publish(1)
        self.assertFalse(self.paths(visit))
        self.inventory.sources[0].masks.pop()
        self.publish(2)
        point = self.root / "recovery.gz"
        visit_history.checkpoint(self.db, point)
        self.db.execute("INSERT INTO camera_member_paths TABLE saved")
        self.files(3).restore_history(point)
        self.assertFalse(self.paths(visit))

    def test_old_members_missing_inventory_and_legacy_schema(self):
        self.start(inventory=False)
        self.observe(0, box(0.4))
        visit = self.observe(200, box(0.4))
        self.writer.finish_replay()
        detail = self.feed.detail(visit)
        self.assertEqual(len(detail["observations"]), 1)
        self.db.execute("DROP TABLE camera_recording_boxes")
        self.db.execute("DROP TABLE camera_member_paths")
        self.db.execute("DROP VIEW camera_current_members")
        self.db.execute(
            "ALTER TABLE camera_visit_members DROP COLUMN superseded_revision"
        )
        self.store.initialize()
        self.store.initialize()
        self.assertEqual(detail, self.feed.detail(visit))
        self.assertEqual(self.paths(visit), [])

    @unittest.skipUnless(
        find_spec("httpx") and find_spec("fastapi") and find_spec("av"),
        "requires API and video",
    )
    def test_private_paging_checks_member_camera_revision_and_authority(self):
        import httpx

        from haven_camera.service import reads

        self.start()
        for i in range(PAGE_SIZE + 1):
            self.observe(400 * i, box(0.4))
            visit = self.observe(400 * i + 200, box(0.4))
            self.record.end(self.tracker.exit(self.update.tracks[0].track_id))
        self.writer.finish_replay()
        detail = self.feed.detail(visit)
        self.assertNotIn("points", str(detail))
        self.assertNotIn("points", str(self.feed.changes()))

        async def check():
            params = {"camera": ENTRY, "revision": detail["revision"]}
            url = f"/v1/visits/{visit}/paths"
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=reads(self.dsn, "r" * 48)),
                base_url="http://test",
            ) as client:
                self.assertEqual(
                    (await client.get(url, params=params)).status_code, 401
                )
                client.headers["Authorization"] = "Bearer " + "r" * 48
                response = await client.get(url, params=params)
                self.assertEqual(response.headers["Cache-Control"], "no-store")
                page = response.json()
                self.assertEqual(len(page["items"]), PAGE_SIZE)
                for row in page["items"]:
                    self.assertEqual(
                        set(row), {"member_id", "anchor_id", "simplified", "points"}
                    )
                    self.assertEqual(
                        row["points"], [{"ms": 0, "x": 0.4, "y": 0.8, "start": True}]
                    )
                tail = (
                    await client.get(url, params=dict(params, after=page["next"]))
                ).json()
                self.assertEqual(len(tail["items"]), 1)
                self.assertIsNone(tail["next"])
                self.assertNotIn(tail["items"][0], page["items"])
                for change in (
                    {"after": str(uuid4())},
                    {"camera": DRIVE},
                    {"revision": 1},
                ):
                    self.assertEqual(
                        (await client.get(url, params=params | change)).status_code, 404
                    )

        asyncio.run(check())
