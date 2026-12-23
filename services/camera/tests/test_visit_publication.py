"""Atomic publication on generated inputs and disposable PostgreSQL only."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import timedelta
from threading import Event
from unittest.mock import Mock, patch
from uuid import uuid4

import psycopg
from test_visit_replay import EXTRAS, VisitReplayCase

if EXTRAS:
    from test_visit_replay import (
        DOG,
        MARGINS,
        OTHER,
        PERSON,
        PLANE,
        START,
        Reused,
        Signal,
        VisitFeed,
        VisitStore,
    )


class PublicationTests(VisitReplayCase):
    async def stage(self, *, closed=False):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        visit = self.burst()
        if closed:
            self.scan(100)
        return visit, await self.process()

    def current(self, visit):
        report = self.feed.detail(visit)
        paths = self.feed.paths(PLANE.camera, visit, report["revision"])
        return report, paths

    async def test_original_kept_but_only_one_current_report_and_no_second_notice(self):
        visit, staged = await self.stage(closed=True)
        old, old_paths = self.current(visit)
        broker = Mock(return_value=True)
        self.assertTrue(self.feed.publish_one(broker))
        notice = broker.call_args.args[1]
        self.assertIsNotNone(self.feed.resolve(notice))
        revision = self.queue.publish(staged)
        self.assertEqual(revision, old["revision"] + 1)
        current, page = self.current(visit)
        for field in (
            "visit_id",
            "started_at",
            "last_at",
            "state",
            "end_reason",
            "previous_id",
        ):
            self.assertEqual(current[field], old[field])
        self.assertEqual(current["end_reason"], "quiet")
        self.assertNotIn("report_stage", old)  # Ordinary offline writer.
        self.assertEqual(current["report_stage"], "complete")
        self.assertEqual(
            current["object_bounds"],
            {"first": old["started_at"], "last": old["last_at"]},
        )
        self.assertIsNone(current["notice"])
        self.assertIsNone(self.feed.resolve(notice))
        self.assertFalse(self.feed.publish_one(broker))
        broker.assert_called_once()
        self.assertIsNone(self.feed.paths(PLANE.camera, visit, old["revision"]))
        self.assertEqual(len(self.feed.visits(PLANE.camera)["items"]), 1)
        (entry,) = self.feed.activity(PLANE.camera, False, label="animal")["items"]
        self.assertEqual(entry["labels"], ["animal", "person"])
        self.assertEqual(entry["visit_id"], visit)
        for field in ("started_at", "last_at"):
            self.assertEqual(entry[field], old[field])
        self.assertEqual(entry["revision"], revision)
        self.assertEqual(entry["report_stage"], "complete")
        members = {m["member_id"]: m["track_id"] for m in current["members"]}
        self.assertEqual(len(members), 2)
        self.assertTrue(staged.members.isdisjoint(members))
        self.assertEqual(
            set(members.values()), {r.track_id for r in staged.observations}
        )
        self.assertEqual(set(members), {p["member_id"] for p in page["items"]})
        observations = {row["id"]: row for row in current["observations"]}
        for path in page["items"]:
            anchor = observations[path["anchor_id"]]
            self.assertEqual(anchor["member_id"], path["member_id"])
            self.assertEqual(anchor["source"], "clear")
            self.assertEqual([p["ms"] for p in path["points"]], [0, 100, 200])
            self.assertAlmostEqual(
                path["points"][0]["x"], 0.28 if anchor["label"] == "person" else 0.72
            )
        (original,) = old["observations"]
        (archived,) = self.db.execute(
            """SELECT p.points FROM camera_visit_members m JOIN camera_observations o ON o.member_id=m.id
               JOIN camera_member_paths p ON p.member_id=m.id
               WHERE m.visit_id=%s AND m.superseded_revision=%s AND o.id=%s""",
            (visit, revision, original["id"]),
        ).fetchone()
        self.assertEqual(archived, old_paths["items"][0]["points"])
        recap = self.feed.recap(PLANE.camera, START, self.now, sound=True, clips=False)
        self.assertEqual({r["id"] for r in recap["items"]}, observations.keys())
        snapshot = self.snapshot()
        self.assertIsNone(self.queue.publish(staged, expected_revision=revision))
        self.assertEqual(self.snapshot(), snapshot)
        self.assertEqual(
            [n["change"] for n in self.feed.changes()["items"]].count("amended"), 1
        )

    async def test_reverse_completion_retry_keeps_later_live_arrival_signal_and_gap(
        self,
    ):
        await self.start()
        self.pool.spans = [(10, 14, PERSON), (40, 44, DOG)]
        visit = self.burst()
        self.assertEqual(self.burst(40, DOG), visit)
        first, second = await self.process(), await self.process()
        self.assertEqual(first.visit_revision, second.visit_revision)
        revision = self.queue.publish(second)
        self.assertEqual(revision, first.visit_revision + 1)
        self.scan(65, reason="gap")
        self.scan(70, OTHER)
        self.assertEqual(self.scan(71, OTHER), visit)
        self.assertEqual(
            self.writer.signal(
                1,
                Signal("ha", "motion", source_event_id="edge"),
                self.now,
                source="sensor",
                producer="fixture/v1",
            ),
            visit,
        )
        before, paths = self.current(visit)
        self.assertIsNone(self.queue.publish(first))
        self.assertEqual(self.current(visit), (before, paths))
        revision = self.queue.publish(first, expected_revision=before["revision"])
        self.assertEqual(revision, before["revision"] + 1)
        after, page = self.current(visit)
        self.assertEqual(after["report_stage"], "improved")
        for key in ("started_at", "last_at", "state"):
            self.assertEqual(after[key], before[key])
        for key in ("members", "observations"):
            for row in before[key]:
                if row["member_id"] not in first.members:
                    self.assertIn(row, after[key])
        self.assertCountEqual(
            [m["state"] for m in after["members"]],
            ["ended", "ended", "active", None, None],
        )
        self.assertEqual(len(page["items"]), 3)
        self.assertEqual(
            {r["kind"] for r in after["observations"]}, {"object", "ha", "gap"}
        )
        self.assertEqual(self.scan(81, OTHER), visit)
        continued, paths = self.current(visit)
        self.assertEqual(len(paths["items"]), 3)
        self.assertEqual(len(continued["members"]), 5)
        self.assertEqual(continued["last_at"], self.now)
        self.scan(170)
        self.assertEqual(self.feed.detail(visit)["report_stage"], "mixed")
        self.assertEqual(
            self.feed.activity(PLANE.camera, False)["items"][0]["report_stage"], "mixed"
        )
        self.assertEqual(
            self.db.execute(
                "SELECT count(*) FROM camera_visit_outbox WHERE change='amended' AND status='history'"
            ).fetchone(),
            (2,),
        )

    async def test_writer_failure_after_outbox_rolls_back_and_retry_publishes_once(
        self,
    ):
        visit, staged = await self.stage()
        before = self.snapshot()
        position = self.db.execute(
            "SELECT position FROM camera_visit_cursor"
        ).fetchone()
        emit = self.writer._emit

        def fail(*args, **kwargs):
            emit(*args, **kwargs)
            raise OSError("simulated failure before commit")

        with patch.object(self.writer, "_emit", fail), self.assertRaises(OSError):
            self.queue.publish(staged)
        self.assertEqual(self.snapshot(), before)
        self.assertEqual(
            self.db.execute("SELECT position FROM camera_visit_cursor").fetchone(),
            position,
        )
        self.assertEqual(self.queue.publish(staged), staged.visit_revision + 1)
        self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(len(self.feed.detail(visit)["members"]), 2)

    async def test_concurrent_reads_during_write_and_across_commit(self):
        visit, staged = await self.stage()
        before, old_paths = self.current(visit)
        emit = self.writer._emit
        reading, resume = Event(), Event()
        with (
            psycopg.connect(self.dsn, autocommit=True) as reader,
            psycopg.connect(self.dsn, autocommit=True) as other,
        ):

            def overlap(*args, **kwargs):
                emit(*args, **kwargs)
                feed = VisitFeed(other)
                self.assertEqual(feed.detail(visit), before)
                self.assertEqual(
                    feed.paths(PLANE.camera, visit, before["revision"]), old_paths
                )
                self.assertIsNone(
                    feed.paths(PLANE.camera, visit, before["revision"] + 1)
                )

            # Pause a repeatable-read detail request after it has seen the old
            # visit header. Its later selects must still read the old members.
            class Pause(psycopg.Cursor):
                def execute(self, query, *args, **kwargs):
                    result = super().execute(query, *args, **kwargs)
                    if "FROM camera_visits v WHERE id=" in query:
                        reading.set()
                        if not resume.wait(5):
                            raise TimeoutError
                    return result

            reader.cursor_factory = Pause
            with (
                ThreadPoolExecutor(1) as pool,
                patch.object(self.writer, "_emit", overlap),
            ):
                request = pool.submit(VisitFeed(reader).detail, visit)
                try:
                    self.assertTrue(reading.wait(5))
                    self.assertEqual(
                        self.queue.publish(staged), staged.visit_revision + 1
                    )
                finally:
                    resume.set()
                self.assertEqual(request.result(timeout=5), before)
            self.assertEqual(len(VisitFeed(reader).detail(visit)["members"]), 2)

    async def test_no_partial_copy_no_regression_no_gain(self):
        _visit, staged = await self.stage()
        original = self.snapshot()
        for invalid in (
            replace(staged, observations=staged.observations[:-1]),
            replace(staged, members=frozenset()),
            replace(staged),
        ):
            self.assertIsNone(self.queue.publish(invalid))
        self.assertEqual(original, self.snapshot())
        self.assertIsNotNone(self.queue.publish(staged))
        # One Clear point cannot displace two Fluent measurements, even
        # with a new animal. Equal coverage alone also adds no information.
        for stop, extra in ((12, True), (13, False)):
            with self.subTest(stop=stop):
                await self.start()
                self.burst()
                self.pool.spans = [(10, stop, PERSON)] + (
                    [(10, 14, DOG)] if extra else []
                )
                candidate = await self.process()
                before = self.snapshot()
                self.assertIsNone(self.queue.publish(candidate))
                self.assertEqual(self.snapshot(), before)

    async def test_two_decodes_of_same_interval_cannot_supersede_each_other(self):
        await self.start()
        duplicate = Reused(
            self.recorder, self.clock.capture, PLANE, self.pool, **MARGINS
        )
        observe = self.queue.observe

        def both(video, update):
            observe(video, update)
            duplicate.observe(video, update)

        with patch.object(self.queue, "observe", both):
            self.scan(6)
            visit = self.burst()
        self.pool.spans = [(10, 14, PERSON)]
        earlier = await self.process()
        self.pool.spans.append((10, 14, DOG))
        better = await duplicate.process()
        self.assertEqual(earlier.members, better.members)
        revision = duplicate.publish(better)
        self.assertEqual(revision, earlier.visit_revision + 1)
        published = self.snapshot()
        self.assertIsNone(self.queue.publish(earlier))
        self.assertIsNone(self.queue.publish(earlier, expected_revision=revision))
        self.assertEqual(published, self.snapshot())
        self.assertEqual(len(self.feed.detail(visit)["members"]), 2)

    async def test_extra_points_cannot_make_up_for_missing_mid_path(self):
        await self.start()
        for tick in (10, 11, 19, 27, 28):
            self.scan(tick, PERSON)
        self.scan(48)
        self.pool.spans = [(10, 15, PERSON), (24, 29, PERSON)]
        staged = await self.process()
        self.assertGreater(len(staged.observations), 4)
        before = self.snapshot()
        self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(self.snapshot(), before)

    async def test_capacity_and_expiry_during_write_keep_source_unchanged(self):
        visit, staged = await self.stage()
        before = self.snapshot()
        with patch("haven_camera.visit_publication.MAX_OBSERVATIONS", 3):
            self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(self.snapshot(), before)
        emit = self.writer._emit

        def expire(*args, **kwargs):
            emit(*args, **kwargs)
            self.clock.now = staged.expires_ms

        with patch.object(self.writer, "_emit", expire):
            self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(self.snapshot(), before)
        self.queue.expire()
        self.assertFalse(self.queue._ready)
        self.assertEqual(self.feed.detail(visit)["revision"], staged.visit_revision)

    async def test_previous_owner_decision_remains_visible(self):
        await self.start()
        visit = self.burst()
        self.scan(100)
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        # A retained correction from earlier processing, with no surviving
        # media. Replay cannot supersede the observation backing that edit.
        person = uuid4()
        self.db.execute(
            """
            WITH face AS (
                INSERT INTO camera_visit_faces
                    (id,observation_id,model_revision,gallery_revision,main_timing,result)
                SELECT gen_random_uuid(),id,'fixture','fixture',timing,
                       jsonb_build_object('outcome','identified','person_id',gen_random_uuid())
                FROM camera_observations WHERE label='person' RETURNING id
            )
            INSERT INTO camera_visit_reviews
                (decision_id,revision,request_id,request_hash,action,person_id)
            SELECT id,1,gen_random_uuid(),sha256(id::text::bytea),'correct',%s FROM face""",
            (person,),
        )
        before = self.feed.detail(visit)
        staged = await self.queue.process()
        self.assertIsNotNone(staged)
        self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(self.feed.detail(visit), before)
        (row,) = before["observations"]
        self.assertEqual(row["decision"]["person_id"], str(person))
        self.assertEqual(row["decision"]["reason"], "owner_label")

    async def test_group_edit_and_late_neighbor_cannot_be_overridden(self):
        visit, staged = await self.stage(closed=True)
        self.writer.signal(
            1,
            Signal("ha", "motion", source_event_id="late"),
            START + timedelta(milliseconds=500),
            source="sensor",
            producer="fixture/v1",
        )
        before = self.snapshot()
        self.assertIsNone(self.queue.publish(staged))
        self.assertEqual(self.snapshot(), before)
        await self.start()
        visit = self.burst(10, PERSON, DOG)
        self.pool.spans = [(10, 14, PERSON), (10, 14, DOG)]
        self.scan(100)
        stage = await self.process()
        split = self.writer.move(
            next(iter(stage.members)), source=visit, expected=stage.visit_revision
        )
        after = self.snapshot()
        self.assertIsNone(
            self.queue.publish(stage, expected_revision=stage.visit_revision + 1)
        )
        self.assertEqual(self.snapshot(), after)
        for key in (visit, split):
            self.assertEqual(len(self.feed.detail(key)["members"]), 1)

    async def test_expiry_reset_mask_change_and_writer_fences_at_commit(self):
        for reason in ("timeout", "reader", "mask", "writer", "settings"):
            with self.subTest(reason=reason):
                _visit, staged = await self.stage()
                if reason == "timeout":
                    self.clock.now = staged.expires_ms
                elif reason == "reader":
                    self.clock.main.reset("stall", self.clock.now)
                elif reason == "mask":
                    self.writer.path_config.masks[0].polygon[0][0] = 0.02
                elif reason == "writer":
                    VisitStore(
                        self.db, PLANE.camera, 1, inventory=self.inventory
                    ).recover()
                else:
                    self.publish(1)
                before = self.snapshot()
                self.assertIsNone(self.queue.publish(staged))
                self.assertEqual(self.snapshot(), before)
