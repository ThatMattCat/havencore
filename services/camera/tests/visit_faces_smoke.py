"""Generated Clear pictures through the real guard and synthetic face fixture."""

import asyncio
import unittest
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from unittest.mock import patch
from uuid import UUID

import av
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
from test_visit_replay import DOG, FULL, OTHER, PERSON, ReplayFixture

from haven_camera.face_views import Calibration
from haven_camera.settings import Recognition
from haven_camera.shadow import claim
from haven_camera.tracking_replay import box
from haven_camera.visit_replay import VisitReplay


def paint(frame, markers):
    """Only Clear gets checkerboards. Each tag fits wholly in one native head."""
    image = Image.new("RGB", (frame.width, frame.height), "#888888")
    for x, y, code in markers:
        checker(image, x, y, code)
    tagged = av.VideoFrame.from_image(image).reformat(format="yuv420p")
    for dest, src in zip(frame.planes, tagged.planes, strict=True):
        dest.update(src)


class ClearFaces(ReplayFixture, GuardedPilot, unittest.IsolatedAsyncioTestCase):
    plane = Calibration(camera=CAMERA, sub=(256, 72), main=(1024, 288))

    @asynccontextmanager
    async def guarded(self, plane):
        self.camera.capture.detect_fps = 10
        self.camera.capture.pre_roll_s = 28
        self.camera.capture.ring_mib = 64
        self.camera.detector.motion = False
        self.camera.detector.layout = "tiles"
        self.camera.masks = list(MASKS)
        self.inventory.sources[0].masks.clear()
        self.camera.recognition = Recognition(
            enabled=True, sub=list(plane.sub), main=list(plane.main)
        )
        self.publish(0)
        server = self.supervisor()
        async with self.listener():
            with ExitStack() as stack:
                _, settings = claim(self.db, self.draft, self.inventory, False)
                pilot = server.pilot
                self.assertTrue(pilot.claim(stack, self.db, settings, server.stopping))
                self.assertFalse((await self.command("legacy"))["legacy"])
                yield pilot

    @asynccontextmanager
    async def replay(self, tags, *, codec="h264", ticks=50):
        def mark(frame, tick):
            if tick in tags:
                paint(frame, tags[tick])

        self.feeds = await asyncio.to_thread(
            make_feeds, self.root, mark, ticks=ticks, plane=self.plane
        )
        async with self.guarded(self.plane) as pilot:
            await self.start(codec, pilot=pilot)
            yield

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


if __name__ == "__main__":
    unittest.main()
