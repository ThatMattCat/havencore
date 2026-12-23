"""Real readers, CPU inference and private guard with generated video and gallery."""

import asyncio
import json
import os
import shutil
import subprocess
import unittest
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import UUID

import psycopg
from face_pilot_smoke import KNOWN, GuardedPilot, checker, decisions
from fastapi.encoders import jsonable_encoder
from psycopg.conninfo import make_conninfo
from test_pilot import CAMERA
from test_rtsp_visit import FPS, MODEL, sequence
from test_settings import cli
from test_shadow import until
from test_two_pass import opt_in
from test_visit_replay import FULL, MASKS, full_feeds

from haven_camera.evidence import EvidenceStore
from haven_camera.settings import Recognition
from haven_camera.visit_feed import VisitFeed


@asynccontextmanager
async def simulated_coral(python, model):
    """Use synthetic video and a private ONNX session in place of the delegate."""
    from haven_camera.cpu import CpuDetector
    from haven_camera.tflite import manifest

    detector = await asyncio.to_thread(CpuDetector, Path(MODEL))
    detector.manifest = manifest(usb=True)
    yield detector


class TwoPass(GuardedPilot):
    def setUp(self):
        super().setUp()
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.masks.clear()
        binding = self.inventory.sources[0]
        binding.masks.clear()
        binding.rtsp.sub.timing = binding.rtsp.main.timing = None
        opt_in(self.camera, recognize=True, scale=4)
        self.reports = []

    def snapshot(self, detail, stage):
        """Capture the same committed page, detail, paths and recap for agent tests."""
        self.assertEqual(detail["report_stage"], stage)
        key = detail["visit_id"]
        page = self.feed.activity(CAMERA, False)
        (row,) = page["items"]
        self.assertEqual(
            (row["report_stage"], row["revision"]), (stage, detail["revision"])
        )
        paths = self.feed.paths(CAMERA, key, detail["revision"])
        until = detail["last_at"] + timedelta(minutes=1)
        recap = self.feed.recap(
            CAMERA, until - timedelta(days=1), until, sound=False, clips=False
        )
        matches = self.feed.activity(
            CAMERA, True, person_id=self.person, outcome="identified"
        )
        self.assertEqual(bool(matches["items"]), stage != "preliminary")
        self.reports.append(
            {
                "detail": detail,
                "page": page,
                "paths": paths,
                "recap": recap,
                "matches": matches,
            }
        )

    def test_rtsp_history_and_switchback(self):
        self.rtsp_history()
        if pg := os.getenv("HAVEN_CAMERA_TEST_PG"):
            self.restore_after_erasure(pg)
        if output := os.getenv("HAVEN_CAMERA_TEST_REPORTS"):
            with Path(output).open("x") as file:
                json.dump(jsonable_encoder(self.reports), file)

    def restore_after_erasure(self, pg):
        """Apply a newer checkpoint to the stopped pilot's older camera copy."""

        # test-face-pilot.sh supplies its own disposable PostgreSQL container.
        # Only copy this test schema. The synthetic gallery is a separate store.
        def postgres(*args, data=b""):
            return subprocess.run(
                ["docker", "exec", "-iu", "postgres", pg, *args],
                input=data,
                stdout=subprocess.PIPE,
                timeout=30,
                check=True,
            ).stdout

        def settings(dsn, *args):
            result = cli(*args, env={"HAVEN_CAMERA_SETTINGS_DSN": dsn})
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

        closed = self.reports[-1]["detail"]
        key = closed["visit_id"]
        schema = self.db.execute("SELECT current_schema()").fetchone()[0]
        backup = postgres(
            "pg_dump",
            "-Fc",
            "-n",
            schema,
            "--exclude-table=*.people",
            "--exclude-table=*.face_*",
            "--exclude-table=*.cameras",
            "cam_test",
        )
        copy = self.root / "copy"
        shutil.copytree(self.media, copy)
        inventory = self.root / "inventory.yaml"
        inventory.write_text(self.inventory.model_dump_json())
        point = self.root / "latest.history.gz"
        active = self.store.status().active
        files = EvidenceStore(self.db, self.media, self.inventory, active)
        files.erase_profile(UUID(self.person))
        erased = self.feed.detail(key)
        self.assertGreater(erased["revision"], closed["revision"])
        self.assertNotIn(self.person, str(erased))
        self.assertEqual(
            settings(self.dsn, "history-checkpoint", point), {"saved": True}
        )

        postgres("createdb", "-T", "template0", "recovered")
        postgres("pg_restore", "--exit-on-error", "-d", "recovered", data=backup)
        dsn = make_conninfo(self.dsn, dbname="recovered")
        with psycopg.connect(dsn, autocommit=True) as db:
            # The old copy still has both paths and the synthetic identity.
            paths = db.execute("""
                SELECT count(*), count(m.superseded_revision)
                FROM camera_member_paths p JOIN camera_visit_members m ON m.id=p.member_id
            """).fetchone()
            self.assertEqual(paths, (2, 1))
            self.assertEqual(
                db.execute(
                    "SELECT result->>'person_id' FROM camera_visit_faces"
                ).fetchall(),
                [(self.person,)],
            )
            feed = VisitFeed(db)
            for _ in range(2):
                self.assertEqual(settings(dsn, "init")["active"], active)
                result = settings(
                    dsn,
                    "history-restore",
                    point,
                    "--inventory",
                    inventory,
                    "--media-root",
                    copy,
                )
                self.assertEqual(result, {"removed": 0, "orphans": 0, "damaged": 0})
                self.assertIsNone(feed.detail(key))
                self.assertFalse(feed.changes()["items"])
                counts = db.execute("""
                    SELECT (SELECT count(*) FROM camera_erased_profiles),
                           (SELECT count(*) FROM camera_visit_faces),
                           (SELECT count(*) FROM camera_member_paths),
                           (SELECT count(*) FROM camera_visit_members),
                           (SELECT count(*) FROM camera_observations),
                           (SELECT count(*) FROM camera_visit_outbox)
                """).fetchone()
                self.assertEqual(counts, (1, 0, 0, 0, 0, 0))
        print(
            "Applied newer erasure twice to an older two-pass copy. No stale visit or paths."
        )

    def test_simulated_coral_history_and_switchback(self):
        self.camera.detector.preferred = "coral_usb"
        with patch("haven_camera.coral.tflite", side_effect=simulated_coral) as start:
            self.rtsp_history()
        start.assert_called_once()

    def rtsp_history(self):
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
                self.snapshot(closed, "complete")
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
            self.snapshot(first, "preliminary")
            self.assertEqual({o["source"] for o in first["observations"]}, {"tracker"})
            self.assertEqual(
                {o["producer"]["adapter_id"] for o in first["observations"]},
                {self.camera.detector.preferred},
            )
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
            self.snapshot(after, "improved")
            self.assertGreater(after["revision"], first["revision"])
            self.assertEqual(after["started_at"], first["started_at"])
            self.assertEqual(after["run_id"], first["run_id"])
            self.assertEqual({o["source"] for o in after["observations"]}, {"clear"})
            self.assertEqual(
                {o["producer"]["adapter_id"] for o in after["observations"]}, {"cpu"}
            )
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
            stats = server.pool.load.read()["cameras"][CAMERA]
            self.assertGreater(stats["clear_cpu_calls"], 0)
            self.assertGreater(stats["clear_samples"], 0)
            self.assertGreater(stats["clear_samples_s"], 0)
            self.assertGreater(stats["clear_peak_backlog_ms"], 0)
            self.assertEqual(stats["clear_finish_ms"]["samples"], 1)
            self.assertGreater(stats["clear_finish_ms"]["max"], 0)
            self.assertNotIn("clear_samples_s", str(self.reports))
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
