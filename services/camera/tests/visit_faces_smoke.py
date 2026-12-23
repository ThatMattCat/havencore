"""Generated Clear pictures through the real guard and synthetic face fixture."""

import asyncio
import unittest
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from threading import Event
from unittest.mock import patch
from uuid import UUID, uuid4

import av
import psycopg
from face_pilot_smoke import (
    GUEST,
    KNOWN,
    TIE,
    TINY,
    TURNED,
    WEAK,
    GuardedPilot,
    checker,
)
from PIL import Image
from test_clear_replay import MARGINS, MASKS, make_feeds
from test_pilot import CAMERA
from test_recorded_replay import ReplayCase
from test_visit_replay import DOG, FULL, OTHER, PERSON, ReplayFixture

from haven_camera import visit_history, visit_review
from haven_camera.evidence import EvidenceStore, Unavailable
from haven_camera.face_views import Calibration
from haven_camera.settings import Media, Recognition, Retention
from haven_camera.settings_store import RevisionConflict
from haven_camera.shadow import claim
from haven_camera.tracking_replay import box
from haven_camera.visit_feed import VisitFeed
from haven_camera.visit_replay import VisitReplay
from haven_camera.worker import worker


def paint(frame, markers):
    """Only Clear gets checkerboards. Each tag fits wholly in one native head."""
    image = Image.new("RGB", (frame.width, frame.height), "#888888")
    for x, y, code in markers:
        checker(image, x, y, code)
    tagged = av.VideoFrame.from_image(image).reformat(format="yuv420p")
    for dest, src in zip(frame.planes, tagged.planes, strict=True):
        dest.update(src)


class GuardedReplay(ReplayFixture, GuardedPilot, unittest.IsolatedAsyncioTestCase):
    plane = Calibration(camera=CAMERA, sub=(256, 72), main=(1024, 288))

    @asynccontextmanager
    async def guarded(self, plane, masks=MASKS):
        self.camera.capture.detect_fps = 10
        self.camera.capture.pre_roll_s = 28
        self.camera.capture.ring_mib = 64
        self.camera.detector.motion = False
        self.camera.detector.layout = "tiles"
        self.camera.masks = list(masks)
        self.inventory.sources[0].masks.clear()
        self.camera.recognition = Recognition(
            enabled=True, sub=list(plane.sub), main=list(plane.main)
        )
        self.publish(0)
        server = self.server = self.supervisor()
        async with self.listener():
            with ExitStack() as stack:
                _, settings = claim(self.db, self.draft, self.inventory, False)
                pilot = server.pilot
                self.assertTrue(pilot.claim(stack, self.db, settings, server.stopping))
                self.assertFalse((await self.command("legacy"))["legacy"])
                yield pilot

    @asynccontextmanager
    async def replay(self, tags, *, codec="h264", ticks=50, masks=MASKS):
        def mark(frame, tick):
            if tick in tags:
                paint(frame, tags[tick])

        self.feeds = await asyncio.to_thread(
            make_feeds, self.root, mark, ticks=ticks, plane=self.plane, masks=masks
        )
        async with self.guarded(self.plane, masks) as pilot:
            await self.start(codec, pilot=pilot)
            yield


class ClearFaces(GuardedReplay):
    def check_face(self, staged, face, tick, outcome):
        self.assertEqual(face.result.outcome, outcome)
        self.assertEqual(face.revisions.model, self.initial["model"])
        self.assertEqual(face.revisions.gallery, self.initial["gallery"])
        row = face.observation
        self.assertTrue(any(r is row for r in staged.observations))
        self.assertEqual(row.sighting.detection.label, "person")
        self.assertIsNotNone(row.segment)
        fluent_tracks = self.db.execute(
            "SELECT track_id FROM camera_visit_members WHERE visit_id=%s",
            (staged.visit_id,),
        ).fetchall()
        self.assertNotIn((row.track_id,), fluent_tracks)
        stamp = row.sighting.source
        self.assertEqual(stamp.stream, (CAMERA, "main"))
        self.assertIs(stamp.session, self.clock.main.session)
        self.assertEqual(stamp.observed_ms, self.clock.start + tick * 100)
        self.assertEqual(
            stamp, self.clock.main.ring._packet(stamp.sequence).timestamp()
        )
        if outcome == "identified":
            self.assertEqual(face.result.person_id, UUID(self.person))
        else:
            self.assertIsNone(face.result.person_id)
        if outcome in ("no_face", "uncertain"):
            self.assertIsNone(face.crop)
            self.assertFalse(face.result.passes_review_floor)

    def check_crop(self, face, x, y):
        # Compression can move the median of the blue tag by a pixel.
        # The crop must still project the exact returned box on this frame.
        region, _ = self.plane.region(face.observation.sighting.detection)
        expected = tuple(
            a + b for a, b in zip(region[:2] * 2, face.result.box, strict=True)
        )
        self.assertEqual(face.crop, expected)
        a, b, c, d = face.crop
        self.assertEqual((c - a, d - b), (64, 64))
        self.assertAlmostEqual(a + 32, x, delta=1)
        self.assertAlmostEqual(b + 32, y, delta=1)

    def check_publication(self, queue, staged):
        revision = queue.publish(staged)
        self.assertEqual(revision, staged.visit_revision + 1)
        detail = self.feed.detail(staged.visit_id)
        self.assertEqual(detail["revision"], revision)
        self.assertFalse(detail["notice"] or detail["face_evidence"] or detail["clips"])
        owners = {m["track_id"]: m["member_id"] for m in detail["members"]}
        self.assertEqual(owners.keys(), {r.track_id for r in staged.observations})
        self.assertTrue(staged.members.isdisjoint(owners.values()))
        page = self.feed.paths(CAMERA, staged.visit_id, revision)
        self.assertEqual({p["member_id"] for p in page["items"]}, set(owners.values()))
        decisions = [r for r in detail["observations"] if r["decision_id"]]
        self.assertEqual(len(decisions), len(staged.faces))
        for face in staged.faces:
            row = face.observation
            timing = row.sighting.source.timing()
            (saved,) = [
                o
                for o in decisions
                if o["member_id"] == owners[row.track_id]
                and o["segment"] == row.segment
            ]
            self.assertEqual(saved["source"], "clear")
            self.assertEqual(saved["timing"], timing)
            self.assertEqual(saved["main_timing"], timing)
            self.assertEqual(saved["crop"], list(face.crop) if face.crop else None)
            self.assertEqual(
                saved["decision"],
                face.result.model_dump(mode="json", exclude_none=True),
            )
            self.assertEqual(saved["model_revision"], face.revisions.model)
            self.assertEqual(saved["gallery_revision"], face.revisions.gallery)
        self.assertIsNone(queue.publish(staged, expected_revision=revision))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_visit_reviews").fetchone(),
            (0,),
        )

    async def test_brief_first_face_after_exit_only_person_can_request(self):
        car = box(0.5, "vehicle")
        tags = {11: [(286, 96, KNOWN), (512, 96, KNOWN), (738, 96, KNOWN)]}
        async with self.replay(tags, codec="hevc", ticks=110):
            visit = self.burst(10, PERSON, DOG, car)
            job = self.queue._queue[0]
            masked = replace(PERSON, box=(0.01, 0.2, 0.11, 0.8))
            self.pool.spans = [(10, 14, row) for row in (PERSON, DOG, car, masked)]
            self.scan(100)
            self.writer.tick()
            self.assertEqual(self.feed.detail(visit)["end_reason"], "quiet")
            self.assertFalse(self.recorder._eligible)
            staged = await self.process()
            self.assertEqual(staged.visit_id, visit)
            self.assertEqual(len(staged.members), 3)
            self.assertEqual(job.counts["crops"], 1)
            self.assertEqual(len({r.track_id for r in staged.observations}), 3)
            (face,) = staged.faces
            self.check_face(staged, face, 11, "identified")
            self.check_crop(face, 286, 96)
            self.check_publication(self.queue, staged)
            self.assertEqual((await self.command("status"))["queries"], 1)

    async def test_fluent_exits_while_earlier_clear_match_is_in_flight(self):
        async with self.replay({11: [(286, 96, KNOWN)]}):
            self.pool.spans = [(10, 29, PERSON)]
            for tick in (10, 11, 21, 28):
                visit = self.scan(tick, PERSON)
            self.assertTrue(self.recorder._eligible)
            await self.command("hold")
            task = asyncio.create_task(self.queue.process())
            try:
                await self.command("pending")
                self.assertFalse(task.done())
                self.scan(48)
                self.assertFalse(self.recorder._eligible)
                before = self.snapshot()
            finally:
                await self.command("release")
            staged = await asyncio.wait_for(task, 10)
            self.assertEqual(self.snapshot(), before)
            self.assertIsNotNone(staged, self.queue.counts)
            self.assertEqual(staged.visit_id, visit)
            (face,) = staged.faces
            self.check_face(staged, face, 11, "identified")
            self.assertEqual((await self.command("status"))["queries"], 1)

    async def test_later_view_across_chunks_and_best_unknown(self):
        tags = {
            11: [(286, 96, TINY), (738, 96, WEAK)],
            15: [(286, 96, TURNED)],
            26: [(286, 96, KNOWN), (738, 96, GUEST)],
            27: [(738, 96, WEAK)],
        }
        async with self.replay(tags, ticks=60):
            self.pool.spans = [(10, 29, PERSON), (10, 29, OTHER)]
            for tick in (10, 11, 21, 28):
                self.scan(tick, PERSON, OTHER)
            job = self.queue._open
            self.scan(48)
            staged = await self.process()
            self.assertEqual(len(self.children), 1)
            self.assertEqual(job.counts["crops"], 16 + 18)
            known, guest = sorted(staged.faces, key=lambda face: face.crop)
            self.check_face(staged, known, 26, "identified")
            self.check_face(staged, guest, 26, "unmatched")
            self.assertTrue(guest.result.passes_review_floor)
            self.check_crop(guest, 738, 96)
            self.check_publication(self.queue, staged)
            self.assertEqual((await self.command("status"))["queries"], 4)

    async def test_crossing_withholds_overlap_then_identifies_on_opposite_side(self):
        tags, steps = {}, {}
        for tick in range(10, 21):
            x = (tick - 5) / 20
            east = replace(PERSON, box=(x - 0.06, 0.05, x + 0.06, 0.65))
            west = replace(PERSON, box=(0.94 - x, 0.35, 1.06 - x, 0.95))
            steps[tick] = sorted((east, west), key=lambda row: row.box[0])
            # A tie during overlap would finish a segment as uncertain if sent.
            code = TIE if 14 <= tick <= 16 else TINY
            tags[tick] = [
                (round(x * 512) * 2, 58, KNOWN if tick == 20 else code),
                (round((1 - x) * 512) * 2, 144, GUEST if tick == 20 else code),
            ]
        async with self.replay(tags):
            for tick, rows in steps.items():
                self.scan(tick, *rows)
                self.pool.spans.extend((tick, tick + 1, row) for row in rows)
            job = self.queue._open
            self.scan(40)
            staged = await self.process()
            self.assertEqual(job.counts["ambiguous"], 6)
            guest, known = sorted(staged.faces, key=lambda face: face.crop)
            self.check_face(staged, guest, 20, "unmatched")
            self.check_face(staged, known, 20, "identified")
            left, right = sorted(staged.observations[:2], key=lambda r: r.sighting.foot)
            for before, face in ((left, known), (right, guest)):
                self.assertEqual(before.track_id, face.observation.track_id)
                self.assertEqual(before.segment, face.observation.segment)
            self.check_crop(known, 768, 58)
            self.check_crop(guest, 256, 144)
            self.assertEqual((await self.command("status"))["queries"], 2)

    async def test_weak_bystander_no_face_tie_and_disagreement(self):
        tags = {
            11: [(286, 96, KNOWN)],
            41: [(286, 96, TIE), (738, 96, GUEST)],
            42: [(286, 96, KNOWN), (738, 96, KNOWN)],
        }
        async with self.replay(tags, ticks=70):
            self.pool.spans = [
                (10, 14, PERSON),
                (10, 14, OTHER),
                (11, 14, box(0.4, score=0.51)),
                (40, 44, PERSON),
                (40, 44, OTHER),
            ]
            self.burst(10, PERSON, OTHER)
            job = self.queue._queue[0]
            first = await self.process()
            self.assertEqual(job.counts["ambiguous"], 3)
            self.assertEqual(len(first.members), 2)
            (poor,) = first.faces
            self.assertGreater(poor.observation.sighting.foot[0], 0.5)
            self.assertEqual(poor.result.outcome, "no_face")
            self.assertFalse(poor.result.passes_review_floor or poor.crop)
            self.assertEqual((await self.command("status"))["queries"], 0)
            self.burst(40, PERSON, OTHER)
            second = await self.process()
            tie, conflict = second.faces
            self.check_face(second, tie, 41, "uncertain")
            self.check_face(second, conflict, 42, "uncertain")
            self.assertEqual(tie.result.reason, "ambiguous_identity")
            self.assertEqual(conflict.result.reason, "conflicting_views")
            self.assertEqual((await self.command("status"))["queries"], 3)

    async def test_weak_match_starts_a_new_segment_without_a_name(self):
        tags = {11: [(286, 96, KNOWN)], 13: [(286, 96, KNOWN)]}
        async with self.replay(tags):
            self.pool.spans = [
                (10, 12, PERSON),
                (12, 13, replace(PERSON, score=0.55)),
                (13, 15, PERSON),
            ]
            self.burst()
            staged = await self.process()
            old, new = staged.faces
            self.check_face(staged, old, 11, "identified")
            self.check_face(staged, new, 14, "no_face")
            self.assertEqual(old.observation.track_id, new.observation.track_id)
            self.assertNotEqual(old.observation.segment, new.observation.segment)
            self.assertEqual((await self.command("status"))["queries"], 1)

    async def test_wrong_frame_swapped_tracks_and_outside_face_center_fail_closed(self):
        tags = {tick: [(286, 96, KNOWN)] for tick in (11, 41, 71)}
        async with self.replay(tags, ticks=100):
            with self.assertRaisesRegex(ValueError, "guarded recognition"):
                VisitReplay(
                    self.recorder,
                    self.clock.capture,
                    self.plane.model_copy(update={"main": (2048, 576)}),
                    self.pool,
                    recognize=True,
                    **MARGINS,
                )
            for start in (10, 40, 70):
                self.burst(start, PERSON, OTHER)
                self.pool.spans = [(start, start + 4, row) for row in (PERSON, OTHER)]
                job = self.queue._queue[0]
                receive = job.receive
                if start == 70:
                    match = job.matcher.match

                    async def outside(camera, heads, match=match):
                        reply = await match(camera, heads)
                        result = reply.result.model_copy(update={"box": (0, 0, 4, 4)})
                        return reply.model_copy(update={"result": result})

                    with patch.object(job.matcher, "match", outside):
                        await self.process("face_unavailable")
                    continue

                def corrupt(frame, start=start, job=job, receive=receive):
                    if frame.views:
                        first, other = frame.views
                        if start == 10:
                            first = replace(first, source=job._trigger)
                        else:
                            first = replace(first, key=other.key)
                        frame = replace(frame, views=(first, other))
                    return receive(frame)

                job.receive = corrupt
                await self.process("face_owner")
                self.assertEqual((await self.command("status"))["queries"], 0)
            self.assertEqual((await self.command("status"))["queries"], 1)

    async def test_gallery_edit_between_views_discards_earlier_identity(self):
        tags = {11: [(286, 96, KNOWN), (738, 96, GUEST)]}
        async with self.replay(tags):
            self.burst(10, PERSON, OTHER)
            self.pool.spans = [(10, 14, row) for row in (PERSON, OTHER)]
            job = self.queue._queue[0]
            match = job.matcher.match

            async def edit(camera, heads):
                if job.faces:
                    self.assertEqual(len(job.faces), 1)
                    changed = await self.command("edit")
                    self.assertNotEqual(changed["gallery"], self.initial["gallery"])
                return await match(camera, heads)

            with patch.object(job.matcher, "match", edit):
                await self.process("face_revision")
            self.assertFalse(job.rows or job.faces)
            self.assertEqual((await self.command("status"))["queries"], 2)

    async def test_held_match_timeout_and_reset_withhold_the_whole_result(self):
        tags = {tick: [(286, 96, KNOWN)] for tick in (12, 42)}
        async with self.replay(tags, ticks=70):
            for start, reason in ((10, "face_timeout"), (40, "reset")):
                self.burst(start)
                self.pool.spans = [(start, start + 4, PERSON)]
                job = self.queue._queue[0]
                await self.command("hold")
                task = asyncio.create_task(self.process(reason))
                try:
                    await self.command("pending")
                    self.assertEqual(len(job.faces), 1)
                    self.assertEqual(
                        next(iter(job.faces.values())).result.outcome, "no_face"
                    )
                    if reason == "reset":
                        self.clock.main.reset("stall", self.clock.now)
                    else:
                        await task
                finally:
                    await self.command("release")
                await task
                self.assertFalse(job.rows or job.faces)

    async def test_full_size_generated_visit(self):
        plane = FULL.model_copy(update={"camera": CAMERA})
        async with self.guarded(plane) as pilot:
            staged = await self.full_size(
                plane,
                pilot=pilot,
                marker=lambda image: checker(image, 3192, 912, KNOWN),
                publish=self.check_publication,
            )
            (face,) = staged.faces
            self.assertIs(face.observation, staged.observations[0])
            self.assertEqual(face.result.person_id, UUID(self.person))
            self.assertEqual(face.crop, (3160, 880, 3224, 944))
            self.assertEqual((await self.command("status"))["queries"], 1)


class ClearReview(GuardedReplay):
    """Opt in to a disposable volume only for the explicit evidence checks."""

    @asynccontextmanager
    async def recording(self, tags):
        self.camera.media = Media(save_stills=True)
        self.inventory.sources[0].allow_stills = True
        async with self.replay(tags, ticks=140):
            self.feed = VisitFeed(self.db, clock=lambda: self.now)
            self.files = EvidenceStore(
                self.db,
                self.media,
                self.inventory,
                1,
                clock=lambda: self.now,
                visit_run=self.writer.run_id,
                pilot=self.writer.pilot,
            )
            yield

    def available(self, visit):
        return visit_review.offers(
            self.feed, self.media, CAMERA, visit, self.feed.detail(visit)["revision"]
        )

    def apply(self, visit, item, action, person=None):
        command = visit_review.Command(
            camera=CAMERA,
            request_id=uuid4(),
            action=action,
            person_id=person,
            evidence_id=item["proof"],
            expected_revision=item["revision"],
        )
        with psycopg.connect(self.dsn, autocommit=True) as db:
            return visit_review.apply(
                VisitFeed(db, clock=lambda: self.now),
                self.media,
                visit,
                item["evidence_id"],
                command,
            )

    async def attach(self, staged, face):
        # Use the ordinary exact-packet decoder and media writer. Publication
        # itself does not retain pixels or schedule a photo.
        stamp = face.observation.sighting.source
        at = stamp.observed_ms
        pictures = []
        capture = self.clock.capture
        with patch("haven_camera.recovery.worker", worker):
            self.assertFalse(await capture.recover(CAMERA, at, at + 1, pictures.append))
        (picture,) = pictures
        self.assertEqual(picture.timestamp(), stamp)
        (owner,) = [
            row["decision_id"]
            for row in self.feed.detail(staged.visit_id)["observations"]
            if row["main_timing"] == stamp.timing() and row["crop"] == list(face.crop)
        ]
        return self.files.save_still(
            picture,
            (owner,),
            current=capture.current,
            track_id=face.observation.track_id,
            crop=face.crop,
            known=bool(face.result.person_id),
            thumbnail=True,
        )

    def close_visit(self):
        self.scan(130)
        self.writer.tick()

    async def during_write(self, staged, change):
        entered, release = Event(), Event()
        emit = self.writer._emit

        def pause(*args, **kwargs):
            emit(*args, **kwargs)
            entered.set()
            if not release.wait(5):
                raise TimeoutError

        with patch.object(self.writer, "_emit", pause):
            task = asyncio.create_task(asyncio.to_thread(self.queue.publish, staged))
            try:
                self.assertTrue(await asyncio.to_thread(entered.wait, 5))
                await change()
            finally:
                release.set()
            return await task

    async def test_gallery_changes_after_sql_inserts_rollback_all_rows(self):
        async with self.replay({11: [(286, 96, KNOWN)]}):
            self.pool.spans = [(10, 14, PERSON)]
            self.burst()
            staged = await self.process()
            before = self.snapshot()

            async def edit():
                changed = await self.command("edit")
                self.assertNotEqual(
                    changed["gallery"], staged.faces[0].revisions.gallery
                )

            self.assertIsNone(await self.during_write(staged, edit))
            self.assertEqual(self.snapshot(), before)
            self.assertFalse(self.queue._ready)
            self.assertIsNone(self.queue.publish(staged))

    async def test_guard_loss_after_inserts_discards_both_results(self):
        async with self.replay(
            {11: [(286, 96, KNOWN)], 41: [(286, 96, GUEST)]}, ticks=80
        ):
            self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
            self.burst()
            self.burst(40)
            first, second = await self.process(), await self.process()
            before = self.snapshot()

            async def lose_guard():
                (self.guard_root / "guard.lock").rename(self.guard_root / "lost")

            self.assertIsNone(await self.during_write(first, lose_guard))
            self.assertNotIn(first, self.queue._ready)
            self.queue.expire()
            self.assertFalse(self.queue._ready)
            self.assertIsNone(self.queue.publish(second))
            self.assertEqual(self.snapshot(), before)

    async def test_profile_erased_during_lookup_cannot_leave_staged_name(self):
        async with self.recording({11: [(286, 96, KNOWN)]}):
            self.pool.spans = [(10, 14, PERSON)]
            self.burst()
            job = self.queue._queue[0]
            await self.command("hold")
            task = asyncio.create_task(self.queue.process())
            try:
                await self.command("pending")
                # The camera erasure must fence even a reply from the old
                # gallery before the face service commits the SQL deletion.
                self.files.erase_profile(UUID(self.person))
            finally:
                await self.command("release")
            self.assertIsNone(await asyncio.wait_for(task, 5))
            self.assertEqual(self.queue.counts["erased"], 1)
            self.assertFalse(job.report or job.faces or job.rows or self.queue._ready)
            self.assertEqual(self.snapshot()[-2:], (0, 0))

    async def test_matcher_offline_after_staging_drops_unknown(self):
        async with self.replay({11: [(286, 96, GUEST)]}):
            self.pool.spans = [(10, 14, PERSON)]
            self.burst()
            staged = await self.process()
            before = self.snapshot()
            self.assertTrue((await self.command("missing"))["offline"])
            self.assertIsNone(self.queue.publish(staged))
            self.assertFalse(self.queue._ready)
            self.assertEqual(self.snapshot(), before)

    async def test_switchback_while_matching_revokes_both_intervals(self):
        async with self.replay(
            {11: [(286, 96, KNOWN)], 41: [(286, 96, KNOWN)]}, masks=(), ticks=80
        ):
            self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
            self.burst()
            self.burst(40)
            first = await self.process()
            job = self.queue._queue[0]
            await self.command("hold")
            task = asyncio.create_task(self.queue.process())
            try:
                await self.command("pending")
                self.draft.owner = "legacy"
                self.publish(1)
                self.queue.expire()
                self.assertFalse(job.report or job.rows or self.queue._ready)
            finally:
                await self.command("release")
            self.assertIsNone(await asyncio.wait_for(task, 5))
            self.assertIsNone(self.queue.publish(first))
            self.assertFalse(self.queue._queue or self.clock.capture._jobs)
            self.assertEqual(self.snapshot()[-2:], (0, 0))
            self.assertFalse((await self.command("legacy"))["legacy"])

    async def test_concurrent_review_waits_for_publication_then_rechecks_proof(self):
        async with self.recording({11: [(286, 96, GUEST)], 41: [(286, 96, KNOWN)]}):
            self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
            visit = self.burst()
            self.burst(40)
            self.close_visit()
            first = await self.process()
            self.assertTrue(self.queue.publish(first))
            await self.attach(first, first.faces[0])
            (item,) = self.available(visit)
            pending = await self.queue.process()
            entered = Event()
            review = None

            class Contender(psycopg.Cursor):
                def execute(self, query, *args, **kwargs):
                    if "camera_settings_state FOR UPDATE" in query:
                        entered.set()
                    return super().execute(query, *args, **kwargs)

            with psycopg.connect(self.dsn, autocommit=True) as db:
                db.cursor_factory = Contender

                async def compete():
                    nonlocal review
                    command = visit_review.Command(
                        camera=CAMERA,
                        request_id=uuid4(),
                        action="dismiss",
                        evidence_id=item["proof"],
                        expected_revision=0,
                    )
                    review = asyncio.create_task(
                        asyncio.to_thread(
                            visit_review.apply,
                            VisitFeed(db, clock=lambda: self.now),
                            self.media,
                            visit,
                            item["evidence_id"],
                            command,
                        )
                    )
                    self.assertTrue(await asyncio.to_thread(entered.wait, 3))
                    self.assertFalse(review.done())

                self.assertTrue(await self.during_write(pending, compete))
                with self.assertRaises(RevisionConflict):
                    await review
            (new,) = self.available(visit)
            self.assertNotEqual(new["proof"], item["proof"])
            self.apply(visit, new, "dismiss")
            self.assertFalse(self.available(visit))

    async def test_one_best_unmatched_only_after_close_and_exact_media(self):
        tags = {11: [(286, 96, GUEST), (738, 96, WEAK)], 14: [(286, 96, GUEST)]}
        async with self.recording(tags):
            self.pool.spans = [
                (10, 12, PERSON),
                (12, 13, replace(PERSON, score=0.55)),
                (13, 15, PERSON),
                (10, 15, OTHER),
            ]
            visit = self.burst(10, PERSON, OTHER)
            self.assertFalse(self.available(visit))
            staged = await self.process()
            self.assertFalse(self.available(visit))
            self.assertTrue(self.queue.publish(staged))
            self.assertEqual(len(staged.faces), 3)
            photos = {}
            for face in staged.faces:
                photos[face] = await self.attach(staged, face)
            self.assertFalse(self.available(visit))
            self.close_visit()
            good = [f for f in staged.faces if f.result.passes_review_floor]
            self.assertEqual(len(good), 2)
            self.assertEqual(good[0].observation.track_id, good[1].observation.track_id)
            (item,) = self.available(visit)
            best = max(good, key=lambda f: f.result.quality)
            self.assertEqual(item["evidence_id"], photos[best].id)
            self.files.erase(item["evidence_id"])
            with self.assertRaises(RevisionConflict):
                self.apply(visit, item, "label", UUID(self.person))
            (fallback,) = self.available(visit)
            self.assertIn(
                fallback["evidence_id"], {photos[f].id for f in good if f != best}
            )
            self.apply(visit, fallback, "dismiss")
            self.assertFalse(self.available(visit))
            self.assertIn("dismissed", str(self.feed.detail(visit)))
            self.files.erase_owner(visit)
            self.assertFalse(list(self.media.rglob("*.blob")))
            with self.assertRaises(Unavailable):
                await self.attach(staged, best)
            self.assertFalse(
                self.db.execute("SELECT 1 FROM camera_evidence").fetchone()
            )

    async def test_correction_during_second_replay_survives_retry_and_regroup(self):
        async with self.recording({11: [(286, 96, KNOWN)], 41: [(286, 96, GUEST)]}):
            self.pool.spans = [(10, 14, PERSON), (40, 44, PERSON)]
            visit = self.burst()
            self.assertEqual(self.burst(40), visit)
            self.close_visit()
            first = await self.process()
            self.assertTrue(self.queue.publish(first))
            self.assertFalse(self.available(visit))
            await self.attach(first, first.faces[0])
            (item,) = self.available(visit)
            # The second interval stages against the original visit revision.
            pending = await self.queue.process()
            other = uuid4()
            self.apply(visit, item, "correct", other)
            self.assertIsNone(self.queue.publish(pending))
            current = self.feed.detail(visit)
            self.assertTrue(
                self.queue.publish(pending, expected_revision=current["revision"])
            )
            current = self.feed.detail(visit)
            (owner,) = [
                o
                for o in current["observations"]
                if o["decision"] and o["decision"].get("person_id") == str(other)
            ]
            self.assertEqual(owner["decision"]["reason"], "owner_label")
            (old,) = self.available(visit)
            moved = self.writer.move(
                owner["member_id"], source=visit, expected=current["revision"]
            )
            with self.assertRaises(RevisionConflict):
                self.apply(visit, old, "dismiss")
            self.assertFalse(self.available(visit))
            self.assertEqual(self.available(moved)[0]["revision"], 1)
            await self.delete_profile()
            self.assertIn(str(other), str(self.feed.detail(moved)))
            self.files.erase_profile(other)
            self.assertFalse(self.available(moved))
            self.assertFalse(list(self.media.rglob("*.blob")))
            self.assertNotIn(str(other), str(self.feed.detail(moved)))
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM camera_member_paths").fetchone(),
                (2,),
            )
            self.assertFalse(
                self.db.execute("SELECT 1 FROM camera_visit_reviews").fetchone()
            )

    async def test_profile_hook_drops_pending_name_and_keeps_unrelated_current_review(
        self,
    ):
        tags = {11: [(286, 96, KNOWN), (738, 96, GUEST)], 41: [(286, 96, KNOWN)]}
        async with self.recording(tags):
            self.pool.spans = [(10, 14, PERSON), (10, 14, OTHER), (40, 44, PERSON)]
            visit = self.burst(10, PERSON, OTHER)
            self.burst(40)
            self.close_visit()
            first, pending = await self.process(), await self.process()
            self.assertTrue(self.queue.publish(first))
            for face in first.faces:
                await self.attach(first, face)
            self.assertEqual(len(self.available(visit)), 2)
            await self.delete_profile()
            detail = self.feed.detail(visit)
            self.assertNotIn(self.person, str(detail))
            self.assertIn("identity_removed", str(detail))
            self.assertEqual(len(self.available(visit)), 1)
            self.assertEqual(len(list(self.media.rglob("*.blob"))), 2)
            self.assertEqual(
                self.db.execute("""
                SELECT count(*),count(m.superseded_revision) FROM camera_member_paths p
                JOIN camera_visit_members m ON m.id=p.member_id""").fetchone(),
                (2, 0),
            )
            self.assertIsNone(
                self.queue.publish(pending, expected_revision=detail["revision"])
            )
            self.assertFalse(self.queue._ready)
            self.assertEqual(self.feed.detail(visit), detail)

    async def test_review_rechecks_mask_and_expiry_even_on_same_visit_revision(self):
        async with self.recording({11: [(286, 96, GUEST)]}):
            self.pool.spans = [(10, 14, PERSON)]
            visit = self.burst()
            self.close_visit()
            staged = await self.process()
            self.assertTrue(self.queue.publish(staged))
            saved = await self.attach(staged, staged.faces[0])
            (item,) = self.available(visit)
            revision = self.feed.detail(visit)["revision"]
            self.db.execute("CREATE TEMP TABLE old_media AS TABLE camera_evidence")
            self.db.execute("CREATE TEMP TABLE old_paths AS TABLE camera_member_paths")
            self.camera.media.unidentified = Retention(seconds=30)
            self.publish(1)
            short = self.root / "short"
            visit_history.checkpoint(self.db, short)
            self.camera.masks.pop()
            self.publish(2)
            self.assertFalse(self.available(visit))
            with self.assertRaises(RevisionConflict):
                self.apply(visit, item, "label", UUID(self.person))
            revoked = self.root / "revoked"
            visit_history.checkpoint(self.db, revoked)
            self.assertEqual(self.feed.detail(visit)["revision"], revision)
        # Restore only after the guard is down, with the original (less
        # restrictive) settings and bytes. No visit edit distinguishes these.
        self.db.execute("SELECT pg_advisory_unlock(714265,1)")
        self.db.execute("""
            UPDATE camera_settings_state SET active=1;
            DELETE FROM camera_evidence;
            INSERT INTO camera_evidence TABLE old_media;
            INSERT INTO camera_member_paths TABLE old_paths
        """)
        self.files.restore_history(short)
        self.assertEqual(self.available(visit), [item])
        self.assertEqual(
            self.db.execute(
                "SELECT expires_at-start_at FROM camera_evidence WHERE id=%s",
                (saved.id,),
            ).fetchone(),
            (timedelta(seconds=30),),
        )
        self.now += timedelta(seconds=30)
        self.assertFalse(self.available(visit))
        with self.assertRaises(RevisionConflict):
            self.apply(visit, item, "dismiss")
        self.now -= timedelta(seconds=30)
        self.files.restore_history(revoked)
        self.assertFalse(self.available(visit))
        self.assertFalse(self.feed.detail(visit)["face_evidence"])
        self.assertFalse(
            self.db.execute("SELECT 1 FROM camera_member_paths").fetchone()
        )
        with self.assertRaises(Unavailable):
            self.files.read(
                saved.id,
                camera=CAMERA,
                owner=next(
                    o["decision_id"]
                    for o in self.feed.detail(visit)["observations"]
                    if o["decision_id"]
                ),
            )


class RecordedFaces(ReplayCase, GuardedPilot):
    """Only the recorded main stream carries tags. The real socket checks the guard."""

    plane = GuardedReplay.plane

    @classmethod
    def setUpClass(cls):
        # Each test prepares its own markers instead of the default gray sequence.
        pass

    def arm_guard(self):
        super().arm_guard()
        self.lock = self.guard_root / "capture.lock"

    def prepare(self, codes):
        def mark(frame, tick):
            if tick in codes:
                paint(frame, [(410, 80, codes[tick])])

        self.feeds = make_feeds(self.root, mark, plane=self.plane, masks=(), ticks=130)
        self.camera.recognition = Recognition(
            enabled=True, sub=list(self.plane.sub), main=list(self.plane.main)
        )

    def test_hevc_later_clear_face_on_exact_box_then_profile_erasure(self):
        self.prepare({33: TURNED, 34: TINY, 37: KNOWN})
        asyncio.run(self.identified())

    async def identified(self):
        async with self.listener(), self.session("hevc"):
            matcher = self.worker.deferred.matcher
            self.assertTrue(self.worker.policy_facts()["recognition"])
            with patch.object(matcher, "match", wraps=matcher.match) as match:
                visit = await self.confirm()
                await self.scan(44, "person")
                await self.scan(80)
                match.assert_not_called()
                self.assertFalse(self.rows())
                await self.scan(126)
                await self.drained()
                before = self.feed.detail(visit)
                self.assertEqual(before["report_stage"], "first_pass_only")
                await self.done()
                self.assertGreater(match.await_count, 1)
            after = self.improved(visit, before)
            (known,) = [o for o in after["observations"] if o["decision"]]
            self.assertEqual(known["decision"]["person_id"], self.person)
            self.assertEqual(known["gallery_revision"], self.initial["gallery"])
            self.assertEqual(known["model_revision"], self.initial["model"])
            self.assertEqual(known["timing"], known["main_timing"])
            self.assertEqual(known["timing"]["observed_ms"], 3700)
            x, y, u, v = known["crop"]
            self.assertAlmostEqual((x + u) / 2, 410, delta=1)
            self.assertAlmostEqual((y + v) / 2, 80, delta=1)
            ((key, member, revision, label, samples),) = self.series()
            self.assertEqual(
                (member, revision, label),
                (known["member_id"], after["revision"], "person"),
            )
            self.assertNotIn(self.person, str(samples))
            (box,) = [s for s in samples if s[1] == known["sequence"]]
            self.assertEqual(
                (box[0], box[2], box[4], box[5]),
                (3200, known["segment"], known["box"], known["score"]),
            )
            with self.read(self.server, visit) as video:
                self.assertEqual(video.id, key)
                self.assertEqual(
                    video.segments[0].packets[box[1] - 1].observed_ms, 3700
                )
            self.assertEqual((await self.command("status"))["queries"], 1)
            self.server.evidence.erase_profile(UUID(self.person))
            self.assertFalse(self.rows() or self.series())
            self.assertFalse(
                self.db.execute("SELECT 1 FROM camera_member_paths").fetchone()
            )
            self.assertNotIn(self.person, str(self.feed.detail(visit)))
            self.assertFalse(list(self.media.rglob("*.event")))

    def test_h264_conflicting_usable_views_stay_anonymous(self):
        self.prepare({34: GUEST, 35: KNOWN})
        asyncio.run(self.uncertain())

    async def uncertain(self):
        async with self.listener(), self.session():
            visit = await self.close_visit()
            before = self.feed.detail(visit)
            await self.done()
            after = self.improved(visit, before)
            (decision,) = [
                o["decision"] for o in after["observations"] if o["decision"]
            ]
            self.assertEqual(decision["reason"], "conflicting_views")
            self.assertNotIn("person_id", decision)
            self.assertEqual((await self.command("status"))["queries"], 2)
            self.assertTrue(self.series())
            with self.read(self.server, visit) as video:
                self.assertEqual(video.segments[0].codec, "h264")


if __name__ == "__main__":
    unittest.main()
