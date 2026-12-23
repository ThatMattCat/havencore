"""Real readers, CPU inference and private guard with generated video and gallery."""

import asyncio
import unittest
from pathlib import Path
from unittest.mock import patch

from face_pilot_smoke import KNOWN, GuardedPilot, checker, decisions
from test_pilot import CAMERA
from test_rtsp_visit import FPS, MODEL, sequence
from test_shadow import until
from test_two_pass import opt_in
from test_visit_replay import FULL, MASKS, full_feeds

from haven_camera.settings import Recognition


class TwoPass(GuardedPilot):
    def setUp(self):
        super().setUp()
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.masks.clear()
        binding = self.inventory.sources[0]
        binding.masks.clear()
        binding.rtsp.sub.timing = binding.rtsp.main.timing = None
        opt_in(self.camera, recognize=True, scale=4)

    def test_rtsp_history_and_switchback(self):
        self.publish(0)
        positions = [None] * (FPS * 3) + list(range(154, 298, 6)) + [None] * (FPS * 7)

        def mark(image, tick, x, y):
            if tick == 21:
                checker(image, x, y, KNOWN)

        low, high = sequence(positions), sequence(positions, scale=4, marker=mark)
        asyncio.run(self.loopback(low, high))

    async def loopback(self, low, high):
        async with self.listener():
            async with self.paired_feeds(low, high) as peers:
                key = await self.rehearse()
                self.assertEqual([len(p) for p in peers], [1, 1])
            self.assertFalse((await self.command("legacy"))["legacy"])
            self.camera.clear_replay = False
            self.draft.owner = "legacy"
            self.publish(1)
            async with self.start() as legacy:
                self.assertFalse(legacy.cameras or legacy.pool)
                self.assertTrue((await self.command("legacy"))["legacy"])
                closed = self.feed.detail(key)
                self.assertEqual(closed["state"], "closed")
                self.assertIsNone(closed["notice"])
                self.assertEqual(
                    decisions(closed)[0]["decision"]["person_id"], self.person
                )

    def test_full_size_hevc(self):
        self.camera.detector.layout = "tiles"
        self.camera.masks = list(MASKS)
        self.camera.recognition = Recognition(
            enabled=True, sub=list(FULL.sub), main=list(FULL.main)
        )
        self.publish(0)
        low, high = full_feeds(
            self.root, lambda image: checker(image, 3192, 912, KNOWN)
        )

        async def run():
            async with self.listener():
                await self.rehearse()

        # Replace only private inputs. Keep pacing, both reader processes and the
        # production replay child. The two files share a presentation clock.
        paths = {"low_feed": low, "high_feed": high}
        with patch(
            "haven_camera.video.endpoint", side_effect=lambda root, ref: paths[ref]
        ):
            asyncio.run(run())

    async def rehearse(self):
        self.client.is_connected.return_value = True
        async with self.start() as server:
            (worker,) = server.cameras.values()
            source, queue = worker.source, worker.replay
            await until(lambda: self.feed.visits(CAMERA)["items"], 10)
            initial_drops = worker.stream_metrics()["overwritten"]
            (item,) = self.feed.visits(CAMERA)["items"]
            key = item["visit_id"]
            first = self.feed.detail(key)
            self.assertFalse(first["notice"] or first["delivery_authorized"])
            self.assertFalse(decisions(first))
            self.assertEqual({o["source"] for o in first["observations"]}, {"tracker"})
            self.assertFalse((await self.command("legacy"))["legacy"])
            self.assertIsNone(worker.faces)
            with self.assertRaisesRegex(RuntimeError, "already running"):
                async with self.start():
                    self.fail("duplicate writer")
            await until(
                lambda: (
                    queue.counts["published"]
                    or queue.counts["unchanged"]
                    or server.failure
                ),
                12,
            )
            self.assertIsNone(server.failure)
            self.assertEqual(queue.counts["published"], 1, queue.counts)
            after = self.feed.detail(key)
            self.assertGreater(after["revision"], first["revision"])
            self.assertEqual(after["started_at"], first["started_at"])
            self.assertEqual(after["run_id"], first["run_id"])
            self.assertEqual({o["source"] for o in after["observations"]}, {"clear"})
            (face,) = decisions(after)
            self.assertEqual(face["decision"]["person_id"], self.person)
            self.assertEqual(face["timing"], face["main_timing"])
            self.assertEqual((await self.command("status"))["queries"], 1)
            (member,) = after["members"]
            self.assertNotEqual(member["track_id"], first["members"][0]["track_id"])
            (path,) = self.feed.paths(CAMERA, key, after["revision"])["items"]
            self.assertEqual(path["member_id"], face["member_id"])
            self.assertTrue(path["points"])
            self.assertEqual(len(self.feed.visits(CAMERA)["items"]), 1)
            self.assertFalse(after["notice"] or after["delivery_authorized"])
            self.assertFalse(after["face_evidence"] or after["clips"])
            self.assertFalse(list(self.media.rglob("*.blob")))
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM camera_evidence").fetchone(), (0,)
            )
            self.assertEqual(
                self.db.execute(
                    "SELECT DISTINCT status FROM camera_visit_outbox"
                ).fetchall(),
                [("history",)],
            )
            self.assertEqual(
                self.db.execute(
                    "SELECT count(*) FROM camera_visit_outbox WHERE change='amended'"
                ).fetchone(),
                (1,),
            )
            self.assertEqual(
                self.db.execute("SELECT count(*) FROM camera_visit_streams").fetchone(),
                (1,),
            )
            self.assertEqual(
                [b.counts["opens"] for b in source.buffers.values()], [1, 1]
            )
            counts = (await server.checked_health())["cameras"][CAMERA]["counts"]
            self.assertEqual(counts["clear_published"], 1)
            self.assertNotIn(self.person, str(counts))
            self.assertEqual(worker.counts["gap"], 0)
            self.client.publish.assert_not_called()
            print(
                f"Fluent scans={worker.counts['scans']} gaps={worker.counts['gap']} "
                f"overwrites by first report={initial_drops} "
                f"later={worker.stream_metrics()['overwritten'] - initial_drops} "
                f"Clear path points={len(path['points'])}"
            )
        self.assertTrue(queue._stopped)
        self.assertFalse(source._jobs or queue._queue or queue._ready)
        self.assertFalse(source.buffers[CAMERA, "main"].ring)
        return key


if __name__ == "__main__":
    unittest.main()
