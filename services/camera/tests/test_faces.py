"""Synthetic tracker updates, masked paired streams and a controllable matcher."""

import asyncio
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import UUID

from haven_camera.domain import Detection
from haven_camera.face_views import Calibration, CroppedPicture, extract
from haven_camera.ingest import Limits, Supervisor
from haven_camera.settings import Region
from haven_camera.video import Picture, RingLimits, Stream

TRACKING = all(find_spec(name) for name in ("lap", "numpy", "PIL"))
if TRACKING:
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.faces import FaceSelector
    from haven_camera.panorama import scene
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER

PLANE = Calibration(camera="panorama", sub=(960, 320), main=(1920, 640))
SEAM = Detection("person", 0.9, (0.4375, 0.125, 0.5625, 0.875))
RIGHT = Detection("person", 0.9, (0.75, 0.125, 0.875, 0.875))
PERSON = UUID(int=17)
KNOWN = {
    "outcome": "identified",
    "person_id": PERSON,
    "similarity": 0.88,
    "index": 0,
    "quality": 0.8,
    "box": (100, 80, 200, 180),
}
MISS = {
    "outcome": "unmatched",
    "index": 0,
    "quality": 0.7,
    "box": (100, 80, 200, 180),
    "passes_review_floor": True,
}


def deadline(seconds=2):
    return asyncio.get_running_loop().time() + seconds


class Matcher:
    interface_version = 1
    available = True

    def __init__(self):
        self.match = AsyncMock(return_value=KNOWN)

    def healthy(self):
        return self.available


class GeneratedViews:
    """Give the real selector one synthetic keyframe per preview."""

    def aligned_plan(self, sub, dimensions):
        main = self.picture_for(sub)
        if (main.width, main.height) != dimensions:
            raise ValueError("wrong main size")
        self.planned[main.sequence] = sub, main
        return main.timestamp(), [(main.sequence, True)]

    async def recover_batch(self, camera, ready, select, emit, *, prepare):
        await asyncio.sleep(max(0, ready - asyncio.get_running_loop().time()))
        self.planned = {}
        try:
            plan, regions = select()
            for seq, wanted in reversed(plan):
                sub, main = self.planned[seq]
                self.calls.append(sub.sequence)
                pixels = {r: extract(main, r, r).rgb for r in regions[seq]}
                emit(
                    CroppedPicture(
                        **vars(main.timestamp()),
                        width=main.width,
                        height=main.height,
                        regions=pixels,
                    )
                )
        finally:
            self.planned.clear()


class Capture(GeneratedViews):
    def __init__(self):
        self.session = object()
        self.calls = []
        self.expired = set()
        self.override = {}

    def current(self, frame):
        return (frame.stream[1], frame.sequence) not in self.expired

    async def aligned(self, sub, *, tolerance_ms):
        return self.picture_for(sub)

    def picture_for(self, sub):
        # Three vertical bands. The seam splits the first two down the middle.
        row = (
            bytes([sub.sequence, 0, 0]) * 960
            + bytes([0, 7, 0]) * 320
            + bytes([0, 0, 9]) * 640
        )
        main = Picture(
            ("panorama", "main"),
            3,
            sub.sequence + 50,
            sub.observed_ms + 75,
            sub.observed_at + timedelta(milliseconds=75),
            sub.received_at,
            3,
            self.session,
            1920,
            640,
            row * 640,
        )
        return replace(main, **self.override)


@unittest.skipUnless(TRACKING, "requires detection extra")
class SelectorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.capture = Capture()
        self.matcher = Matcher()
        self.selector = FaceSelector(PLANE, self.capture, self.matcher)
        self.tracker = Tracker("panorama")
        self.base, _ = scene(0, object())
        self.sequence = 0

    def step(self, *people, reason="motion", epoch=1, wrong=None):
        self.sequence += 1
        ms = self.sequence * 200
        sub = replace(
            self.base,
            epoch=epoch,
            sequence=self.sequence,
            observed_ms=ms,
            observed_at=self.base.observed_at + timedelta(milliseconds=ms),
            uncertainty_ms=2,
        )
        if reason == "gap":
            update = self.tracker.gap(sub)
        else:
            scan = Scan(
                sub.timestamp(), PRODUCER, reason, int(reason != "quiet"), people
            )
            update = self.tracker.update(scan)
        self.selector.observe(update, wrong or sub)
        return update

    async def resolve(self):
        return await self.selector.resolve(deadline=deadline())

    async def test_late_clear_best_of_three_then_reuse_until_a_gap(self):
        self.step(SEAM)
        self.assertFalse(await self.resolve())
        self.step(SEAM)
        self.matcher.match.return_value = {
            "outcome": "no_face",
            "reason": "low_sharpness",
        }
        (poor,) = await self.resolve()
        self.assertIsNone(poor.crop)
        self.assertFalse(poor.result.passes_review_floor)
        for _ in range(5):
            update = self.step(SEAM)
        self.matcher.match.return_value = {**KNOWN, "index": 1}
        (best,) = await self.resolve()
        self.assertEqual(best.key, update.associations[0].identity_key)
        self.assertEqual(best.key, poor.key)
        self.assertEqual((best.sub.sequence, best.main.sequence), (6, 56))
        self.assertEqual(self.capture.calls, [2, 7, 6, 5])
        self.assertFalse(hasattr(best.main, "rgb") or hasattr(best.sub, "sample"))
        self.step(reason="quiet")
        self.step(SEAM)
        self.assertFalse(await self.resolve())
        self.assertEqual(self.selector.decisions, {best.key: best})
        self.assertEqual(self.matcher.match.await_count, 2)
        self.step(reason="gap")
        self.assertFalse(self.selector.decisions)
        self.step(SEAM)
        self.assertFalse(await self.resolve())
        self.step(SEAM)
        self.matcher.match.return_value = MISS
        (guest,) = await self.resolve()
        self.assertEqual(guest.key[0], best.key[0])
        self.assertNotEqual(guest.key, best.key)
        self.assertIsNone(guest.result.person_id)
        self.selector.exit(self.tracker.exit(guest.key[0]).track_id)
        self.assertFalse(self.selector.decisions)

    async def test_one_first_picture_distinct_people_and_exact_crops(self):
        self.step(SEAM, RIGHT)
        update = self.step(SEAM, RIGHT)
        self.step(RIGHT, SEAM)
        self.matcher.match.side_effect = [KNOWN, MISS]
        known, guest = await self.resolve()
        self.assertEqual(
            [known.key, guest.key], [a.identity_key for a in update.associations]
        )
        self.assertEqual(self.capture.calls, [3])
        self.assertEqual(
            (known.result.person_id, guest.result.person_id), (PERSON, None)
        )
        self.assertTrue(guest.result.passes_review_floor)
        self.assertEqual(known.crop, (910, 112, 1010, 212))
        self.assertEqual(guest.crop, (1510, 112, 1610, 212))
        first, second = [c.args[1] for c in self.matcher.match.await_args_list]
        for i, head in enumerate(first):
            self.assertEqual((head.width, head.height), (300, 288))
            row = bytes([3 - i, 0, 0]) * 150 + bytes([0, 7, 0]) * 150
            self.assertEqual(head.rgb, row * 288)
            self.assertEqual(second[i].rgb, bytes([0, 0, 9]) * 300 * 288)
            self.assertNotIn("rgb=", repr(head))
        self.step(SEAM, RIGHT)
        self.matcher.match.side_effect = [{**MISS, "quality": 0.6}]
        self.assertFalse(await self.resolve())
        self.assertEqual(self.selector.decisions[guest.key], guest)
        self.step(SEAM, RIGHT)
        self.matcher.match.side_effect = [KNOWN]
        (conflict,) = await self.resolve()
        self.assertEqual(conflict.result.reason, "conflicting_views")
        self.assertIsNone(conflict.result.person_id)
        self.assertEqual(self.selector.decisions[known.key], known)

    async def test_weak_neighbor_blocks_head_and_non_people_never_request_faces(self):
        other = replace(SEAM, label="vehicle")
        weak = replace(SEAM, box=(0.56, 0.125, 0.685, 0.875), score=0.51)
        self.step(SEAM, other)
        update = self.step(SEAM, other, weak)
        self.assertIsNotNone(update.associations[0].identity_key)
        self.assertEqual(update.associations[2].reason, "below_start")
        self.assertEqual(self.selector.counts["ambiguous"], 1)
        self.assertFalse(await self.resolve())
        self.step(other)
        self.step(other)
        self.assertFalse(await self.resolve())
        self.assertFalse(self.capture.calls)

    async def test_missing_alignment_wrong_frame_geometry_and_uncertainty_budget(self):
        self.step(SEAM)
        self.step(SEAM, wrong=self.base)
        self.assertFalse(await self.resolve())
        self.assertFalse(self.capture.calls)
        for override in (
            {"uncertainty_ms": 4},
            {"uncertainty_ms": None},
            {"width": 1919},
            {"stream": ("other", "main")},
        ):
            self.capture.override = override
            self.step(SEAM)
            self.assertFalse(await self.resolve())
        self.capture.aligned_plan = Mock(return_value=None)
        self.step(SEAM)
        self.assertFalse(await self.resolve())
        self.matcher.match.assert_not_called()
        self.assertEqual(self.selector.counts["geometry"], 1)
        self.assertEqual(self.selector.counts["unaligned"], 4)

    async def test_stale_updates_and_old_epoch_decisions(self):
        self.step(SEAM)
        old = self.step(SEAM)
        await self.resolve()
        self.step(SEAM, epoch=2)
        self.assertFalse(self.selector.decisions)
        with self.assertRaises(StaleFrame):
            self.selector.observe(old, self.base)
        self.step(SEAM, epoch=2)
        (new,) = await self.resolve()
        self.assertNotEqual(old.associations[0].identity_key, new.key)
        self.selector.stop()
        self.assertFalse(self.selector.decisions)
        with self.assertRaises(StaleFrame):
            self.step(SEAM, epoch=2)

    async def test_recheck_all_views_after_match_including_unselected_one(self):
        self.step(SEAM)
        self.step(SEAM)
        self.matcher.match.return_value = {"outcome": "no_face", "reason": "poor"}
        (prior,) = await self.resolve()
        for role, offset in (("main", 50), ("sub", 0)):
            self.step(SEAM)
            older = self.sequence
            self.step(SEAM)

            def expire(*_, expired=(role, older + offset)):
                self.capture.expired.add(expired)
                return KNOWN

            self.matcher.match.side_effect = expire
            self.assertFalse(await self.resolve())
            self.assertEqual(self.selector.decisions, {prior.key: prior})
            self.assertEqual(len(self.matcher.match.await_args.args[1]), 2)
        self.assertEqual(self.selector.counts["stale"], 2)

    async def test_busy_timeout_disconnect_bad_response_and_fresh_recovery(self):
        self.step(SEAM)
        self.step(SEAM)
        self.matcher.available = False
        self.assertFalse(await self.resolve())
        self.assertFalse(self.capture.calls)
        self.matcher.available = True
        self.matcher.match.side_effect = [
            BlockingIOError(),
            ConnectionError(),
            {**KNOWN, "index": 2},
            {**KNOWN, "box": (0, 0, 12, 15)},
            {**KNOWN, "person_id": None},
        ]
        for _ in range(5):
            self.step(SEAM)
            self.assertFalse(await self.resolve())
        self.assertFalse(self.selector.decisions)

        async def blocked(*_):
            await asyncio.Event().wait()

        self.step(SEAM)
        self.matcher.match.side_effect = blocked
        self.assertFalse(await self.selector.resolve(deadline=deadline(0.03)))
        self.assertEqual(self.selector.counts["timeout"], 1)
        self.assertEqual(self.selector.counts["busy"], 1)
        self.assertFalse(self.selector.decisions)
        self.matcher.match.side_effect = None
        self.step(SEAM)
        (current,) = await self.resolve()
        self.assertEqual(current.sub.sequence, self.sequence)
        self.assertEqual(len(self.matcher.match.await_args.args[1]), 1)

    async def blocked(self):
        self.step(SEAM)
        self.step(SEAM)
        started = asyncio.Event()
        release = asyncio.Event()

        async def slow(*_):
            started.set()
            await release.wait()
            return KNOWN

        self.matcher.match.side_effect = slow
        task = asyncio.create_task(self.resolve())
        await asyncio.wait_for(started.wait(), 1)
        return task, release

    async def test_gap_during_gpu_work_cannot_label_a_resumed_track(self):
        task, release = await self.blocked()
        self.step(reason="gap")
        self.step(SEAM)
        self.step(SEAM)
        self.assertFalse(await self.resolve())
        release.set()
        self.assertFalse(await task)
        self.assertFalse(self.selector.decisions)
        self.assertEqual(self.selector.counts["busy"], 1)
        (current,) = await self.resolve()
        self.assertEqual(current.key[1], 4)

    async def test_continuation_discards_inflight_views_even_with_the_same_key(self):
        task, release = await self.blocked()
        self.selector.reset()
        update = self.step(SEAM)
        release.set()
        self.assertFalse(await task)
        self.assertFalse(self.selector.decisions)
        self.matcher.match.side_effect = None
        self.matcher.match.return_value = MISS
        (current,) = await self.resolve()
        self.assertEqual(current.key, update.associations[0].identity_key)
        self.assertEqual(current.key[1], 1)
        self.assertIsNone(current.result.person_id)

    async def test_stop_during_gpu_work_cancels_and_discards_pending_frames(self):
        task, _ = await self.blocked()
        self.step(SEAM)
        self.selector.stop()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertFalse(self.selector.decisions)
        self.assertFalse(await self.resolve())

    async def test_newer_frames_during_identification_do_not_start_duplicate_match(
        self,
    ):
        task, release = await self.blocked()
        for _ in range(6):
            self.step(SEAM)
        release.set()
        self.assertTrue(await task)
        self.assertFalse(await self.resolve())
        self.matcher.match.assert_awaited_once()

    async def test_keep_second_arrival_while_pruning_a_finished_match(self):
        task, release = await self.blocked()
        self.step(SEAM, RIGHT)
        update = self.step(SEAM, RIGHT)
        release.set()
        self.assertTrue(await task)
        self.matcher.match.side_effect = None
        self.matcher.match.return_value = MISS
        (other,) = await self.resolve()
        self.assertEqual(other.key, update.associations[1].identity_key)
        self.assertEqual(other.crop, (1510, 112, 1610, 212))
        self.assertEqual(len(self.selector.decisions), 2)

    async def test_crowded_frames_bound_and_rotate_face_work(self):
        people = tuple(
            replace(SEAM, box=(i / 5 + 0.04, 0.125, i / 5 + 0.16, 0.875))
            for i in range(5)
        )
        self.step(*people)
        update = self.step(*people)
        self.matcher.match.return_value = {
            "outcome": "no_face",
            "reason": "not_detected",
        }
        self.assertEqual(len(await self.resolve()), 4)
        self.assertEqual(self.selector.counts["capacity"], 1)
        self.step(*people)
        next_batch = await self.resolve()
        self.assertEqual(next_batch[0].key, update.associations[-1].identity_key)
        self.assertEqual(len(self.selector.decisions), 5)

    async def test_recheck_first_match_after_waiting_for_second(self):
        self.step(SEAM, RIGHT)
        update = self.step(SEAM, RIGHT)

        def match(_, views):
            if views[0].rgb[2] == 9:
                self.selector.exit(update.associations[0].track.track_id)
                return MISS
            return KNOWN

        self.matcher.match.side_effect = match
        (other,) = await self.resolve()
        self.assertEqual(other.key, update.associations[1].identity_key)
        self.assertEqual(self.selector.decisions, {other.key: other})

    async def test_wait_collects_newest_and_reset_keeps_only_continuation(self):
        self.step(SEAM)
        self.step(SEAM)
        self.matcher.match.return_value = {"outcome": "no_face", "reason": "poor"}
        task = asyncio.create_task(
            self.selector.resolve(ready=deadline(0.05), deadline=deadline())
        )
        await asyncio.sleep(0)
        self.step(SEAM)
        (first,) = await task
        self.assertEqual(first.sub.sequence, 3)
        self.assertEqual(self.capture.calls, [3])

        self.step(SEAM)
        task = asyncio.create_task(
            self.selector.resolve(ready=deadline(0.05), deadline=deadline())
        )
        await asyncio.sleep(0)
        self.selector.reset()
        self.step(SEAM)
        self.assertFalse(await task)
        (current,) = await self.resolve()
        self.assertEqual(current.sub.sequence, 5)
        self.assertEqual(self.capture.calls, [3, 5])

    async def test_wrong_packet_expired_preview_and_exit_during_transfer(self):
        self.step(SEAM)
        recover = self.capture.recover_batch

        async def substitute(camera, ready, select, emit, *, prepare):
            def intercept(picture):
                if action == "packet":
                    # Same PTS and pixels, wrong packet sequence.
                    picture = replace(picture, sequence=picture.sequence + 1)
                elif action == "preview":
                    self.capture.expired.add(("sub", self.sequence))
                else:
                    self.selector.exit(update.associations[0].track.track_id)
                emit(picture)

            await recover(camera, ready, select, intercept, prepare=prepare)

        with patch.object(self.capture, "recover_batch", substitute):
            for action in ("packet", "preview", "exit"):
                update = self.step(SEAM)
                self.assertFalse(await self.resolve())
                self.matcher.match.assert_not_called()
        self.assertFalse(self.selector.decisions)
        self.assertEqual(self.selector.counts["decode_error"], 1)
        self.step(SEAM)
        self.assertTrue(await self.resolve())

    async def test_deadline_includes_preparation_and_writer_lock(self):
        self.step(SEAM)
        self.step(SEAM)
        save = AsyncMock(return_value=True)
        self.assertFalse(
            await self.selector.resolve(
                ready=deadline(1), deadline=deadline(0.04), save=save
            )
        )
        self.assertFalse(self.selector.pending)
        self.matcher.match.assert_not_called()
        self.step(SEAM)
        cycle = asyncio.Lock()
        async with cycle:
            self.assertFalse(
                await asyncio.wait_for(
                    self.selector.resolve(
                        deadline=deadline(0.1), cycle=cycle, save=save
                    ),
                    1,
                )
            )
        self.matcher.match.assert_awaited_once()
        save.assert_not_called()
        self.assertFalse(self.selector.decisions)
        self.assertEqual(self.selector.counts["timeout"], 2)

    async def test_writer_wait_rechecks_track_and_packet_before_delivery(self):
        self.step(SEAM)
        cycle = asyncio.Lock()
        save = AsyncMock(return_value=True)
        for action in ("main", "sub", "track"):
            update = self.step(SEAM)
            matched = asyncio.Event()

            def match(*_, matched=matched):
                matched.set()
                return KNOWN

            self.matcher.match.side_effect = match
            async with cycle:
                task = asyncio.create_task(
                    self.selector.resolve(deadline=deadline(), cycle=cycle, save=save)
                )
                await asyncio.wait_for(matched.wait(), 1)
                if action == "track":
                    self.selector.exit(update.associations[0].track.track_id)
                else:
                    self.capture.expired.add(
                        (action, self.sequence + (50 if action == "main" else 0))
                    )
            self.assertFalse(await task)
            save.assert_not_called()
        self.assertFalse(self.selector.decisions)

    @unittest.skipUnless(find_spec("av"), "requires video extra")
    async def test_real_aligned_masked_recovery_and_main_epoch_reset(self):
        from test_recovery import drain, numbered

        with tempfile.TemporaryDirectory() as tmp:
            streams = []
            masks = (Region(polygon=[[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]]),)
            for role, width in (("sub", 128), ("main", 256)):
                path = Path(tmp) / (role + ".mkv")
                numbered(path, width, 8)
                streams.append(
                    Stream(
                        camera="panorama",
                        role=role,
                        source=path,
                        masks=masks,
                        ring=RingLimits(bytes=65536, seconds=8)
                        if role == "main"
                        else None,
                    )
                )
            async with Supervisor(streams, Limits(max_age_ms=5000)) as sup:
                frames = await drain(sup)
                selector = FaceSelector(
                    Calibration(camera="panorama", sub=(128, 64), main=(256, 128)),
                    sup,
                    self.matcher,
                )
                for sub in frames:
                    update = self.tracker.update(
                        Scan(sub.timestamp(), PRODUCER, "motion", 1, (SEAM,))
                    )
                    selector.observe(update, sub)
                free_at_match = []

                def match(*_):
                    free_at_match.append(not sup._jobs)
                    return {**KNOWN, "box": (22, 14, 34, 29)}

                self.matcher.match.side_effect = match
                with patch.object(
                    sup, "recover", side_effect=AssertionError("whole picture")
                ):
                    (result,) = await selector.resolve(deadline=deadline(4))
                self.assertEqual(free_at_match, [True])
                self.assertEqual(result.main.observed_ms, result.sub.observed_ms)
                self.assertTrue(sup.current(result.main))
                self.assertFalse(sup.current(replace(result.main, observed_ms=0)))
                self.assertFalse(sup.current(result.sub))
                head = self.matcher.match.await_args.args[1][0]
                self.assertEqual(head.rgb[: 21 * 3], bytes(21 * 3))
                self.assertGreater(head.rgb[-1], 0)
                self.assertEqual(result.crop, (130, 20, 142, 35))
                pictures = []
                at = result.main.observed_ms
                self.assertEqual(
                    await sup.recover("panorama", at, at + 1, pictures.append), []
                )
                self.assertEqual(pictures[0].timestamp(), result.main)
                self.assertEqual(
                    extract(pictures[0], *selector._plane.region(SEAM)), head
                )
                sup.buffers["panorama", "main"].reset("format", result.main.observed_ms)
                self.assertFalse(sup.current(result.main))
