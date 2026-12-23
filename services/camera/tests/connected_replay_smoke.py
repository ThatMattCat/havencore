"""Rehearse a failed and a successful Clear interval on one guarded visit."""

import asyncio
import json
import unittest
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

from connected_smoke import agent
from face_pilot_smoke import KNOWN, GuardedPilot, checker, decisions
from test_pilot import CAMERA
from test_rtsp_visit import MODEL
from test_shadow import until
from test_two_pass import opt_in
from test_visit_replay import FULL, full_feeds
from two_pass_smoke import simulated_coral

from haven_camera.settings import Recognition, VisitHistory
from haven_camera.tflite import WorkerError


class ConnectedReplay(GuardedPilot):
    def test_h264(self):
        self.exercise("h264")

    def test_hevc(self):
        self.exercise("hevc")

    def exercise(self, codec):
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.masks.clear()
        binding = self.inventory.sources[0]
        binding.masks.clear()
        binding.rtsp.sub.timing = binding.rtsp.main.timing = None
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=5, changes=100
        )
        opt_in(self.camera)
        self.camera.detector.preferred = "coral_usb"
        self.camera.detector.layout = "tiles"
        self.camera.recognition = Recognition(
            enabled=True, sub=list(FULL.sub), main=list(FULL.main)
        )
        self.publish(0)
        low, high = full_feeds(
            self.root,
            lambda image: checker(image, 3192, 912, KNOWN),
            main_codec=codec,
            repeat=True,
        )
        paths = {"low_feed": low, "high_feed": high}
        self.lost = False
        with (
            patch(
                "haven_camera.video.endpoint", side_effect=lambda root, ref: paths[ref]
            ),
            patch("haven_camera.coral.tflite", self.delegate),
        ):
            asyncio.run(asyncio.wait_for(self.rehearse(codec), 100))

    @asynccontextmanager
    async def delegate(self, python, model):
        detector = next(self.delegates)
        detect = detector.detect
        calls = 0

        async def tile(image, deadline):
            nonlocal calls
            calls += 1
            # Lose the second tile only after the independent Clear child
            # has supplied real frames to the CPU scanner.
            job = self.worker.replay._busy
            if not self.lost and calls % 2 == 0 and job and job.counts["samples"]:
                self.assertIsNotNone(job._capture.child)
                self.lost = True
                raise WorkerError("worker_lost")
            return await detect(image, deadline)

        with patch.object(detector, "detect", tile):
            yield detector

    async def read(self, check, stage):
        (item,) = self.feed.visits(CAMERA)["items"]
        self.assertEqual(item["visit_id"], self.key)
        data = await self.visit()
        self.assertEqual(data["run_id"], self.run_id)
        self.assertFalse(data["notice"] or data["face_evidence"] or data["clips"])
        self.assertFalse(await self.offers(data))
        paths = await self.paths(data)
        self.assertTrue(paths and all(paths.values()))
        named = []
        if stage in ("improved", "mixed"):
            (row,) = decisions(data)
            self.assertEqual(row["source"], "clear")
            self.assertEqual(row["producer"]["adapter_id"], "cpu")
            self.assertEqual(row["decision"]["person_id"], self.person)
            self.assertEqual(row["timing"], row["main_timing"])
            named.append(row["member_id"])
            self.assertTrue(self.original.isdisjoint(named))
        else:
            self.assertNotIn(self.person, str(data))
        self.assertEqual(set(paths), self.original.union(named))
        result = await check(
            visit=self.key, stage=stage, paths=list(paths), named=named
        )
        self.assertEqual(result, {"checked": stage})
        return data

    async def expire(self, legacy, check):
        # Move only the disposable cleanup clock. Check both sides of the cutoff.
        due = self.feed.detail(self.key)["last_at"] + timedelta(days=1)
        async with legacy.changes:
            for at in (due - timedelta(milliseconds=1), due):
                with patch.object(legacy.evidence, "clock", return_value=at):
                    await asyncio.to_thread(legacy.evidence.sweep)
                self.assertEqual(self.feed.detail(self.key) is None, at == due)
        self.assertEqual(
            await check(visit=self.key, stage="expired"), {"checked": "expired"}
        )
        counts = self.db.execute(
            """SELECT (SELECT count(*) FROM camera_visit_members),
                      (SELECT count(*) FROM camera_observations),
                      (SELECT count(*) FROM camera_member_paths),
                      (SELECT count(*) FROM camera_evidence)"""
        ).fetchone()
        self.assertEqual(counts, (0, 0, 0, 0))

    async def passes(self, codec, check):
        worker, server = self.worker, self.server
        pool, replay = server.pool, worker.replay
        # Read during the quiet stretch between appearances.
        sub = worker.source.buffers[CAMERA, "sub"]
        await until(
            lambda: sub.counts["received"] >= 80 or server.stopping.is_set(),
            12,
        )
        self.assertIsNone(server.failure)
        for buffer in worker.source.buffers.values():
            self.assertEqual(buffer.counts["opens"], 1, buffer.counts)
        self.assertTrue(self.lost)
        self.assertEqual(pool.active, "coral_usb")
        self.assertEqual(pool.counts["starts"], 2)
        self.assertGreater(pool.counts["cpu_frames"], 0)
        self.assertGreater(worker.counts["gap"], 0)
        self.assertEqual(replay.counts["conflict"], 1)
        self.assertFalse(replay.counts["published"])
        (item,) = self.feed.visits(CAMERA)["items"]
        self.key = item["visit_id"]
        first = await self.visit()
        self.assertFalse(decisions(first))
        objects = [o for o in first["observations"] if o["kind"] == "object"]
        self.assertEqual({o["source"] for o in objects}, {"tracker"})
        self.assertEqual(
            {o["producer"]["adapter_id"] for o in objects},
            {"coral_usb", "cpu"},
        )
        self.original = {o["member_id"] for o in objects}
        await self.read(check, "preliminary")
        await until(lambda: replay.counts["published"] or server.failure, 12)
        self.assertIsNone(server.failure)
        improved = await self.read(check, "improved")
        self.assertEqual(improved["started_at"], first["started_at"])
        self.assertEqual(replay.counts["published"], 1)
        self.assertEqual(worker.counts["gap"], pool.counts["rate_limited"])
        self.assertEqual(pool.counts["worker_lost"], 1)
        self.assertEqual(len(self.original), 1)
        self.assertGreater(replay.backend.calls["cpu"], 0)
        # The later arrival had its own Fluent member after reconnect.
        # Only that member could have been replaced by Clear.
        ((late, producer),) = self.db.execute(
            """SELECT DISTINCT m.id,o.producer->>'adapter_id'
               FROM camera_visit_members m
               JOIN camera_observations o ON o.member_id=m.id
               WHERE m.visit_id=%s AND m.superseded_revision IS NOT NULL""",
            (self.key,),
        ).fetchall()
        self.assertEqual(producer, "coral_usb")
        self.assertNotIn(str(late), str(improved))
        print(
            json.dumps(
                {
                    "codec": codec,
                    "fluent": dict(pool.counts),
                    "gaps": worker.counts["gap"],
                    "replay": dict(replay.counts),
                    "overwrites": worker.stream_metrics()["overwritten"],
                    "fluent_paths": len(self.original),
                }
            ),
            flush=True,
        )

    async def rehearse(self, codec):
        reader = self.root / "reader"
        socket = reader / "camera.sock"
        # ONNX session creation can block the interpreter for seconds even
        # on a thread. Real delegate startup is in a separate process. Prepare
        # both substitutes before the file clock starts. Keep the pool backoff.
        async with (
            simulated_coral(None, None) as first_delegate,
            simulated_coral(None, None) as second_delegate,
            self.listener(),
            agent(reader, self.db.info.host) as check,
        ):
            self.delegates = iter((first_delegate, second_delegate))
            self.assertEqual(await check(ready=True), {"ready": True})
            async with self.start() as server, self.api(server) as self.http:
                self.server = server
                self.run_id = str(server.pilot.run_id)
                self.worker = worker = server.cameras[CAMERA]
                replay = worker.replay
                self.assertFalse(worker.faces or worker.recording)
                self.assertFalse((await self.command("legacy"))["legacy"])
                async with self.serve_private(socket):
                    await self.passes(codec, check)
            self.assertTrue(replay._stopped)
            self.assertFalse(worker.source._jobs or replay._queue or replay._ready)
            self.assertFalse(worker.source.buffers[CAMERA, "main"].ring)
            self.assertFalse((await self.command("legacy"))["legacy"])
            self.camera.clear_replay = False
            self.draft.owner = "legacy"
            self.publish(1)
            async with self.start() as legacy, self.api(legacy) as self.http:
                self.server = legacy
                self.assertFalse(legacy.cameras or legacy.pool)
                self.assertTrue((await self.command("legacy"))["legacy"])
                async with self.serve_private(socket):
                    await self.read(check, "mixed")
                    await self.delete_profile()
                    await self.read(check, "erased")
                    self.assertEqual(
                        self.db.execute(
                            "SELECT DISTINCT status FROM camera_visit_outbox"
                        ).fetchall(),
                        [("history",)],
                    )
                    await self.expire(legacy, check)
            self.assertFalse(list(self.media.rglob("*.blob")))


if __name__ == "__main__":
    unittest.main()
