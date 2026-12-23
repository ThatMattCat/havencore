"""Cross-service checks. Run test-face-pilot.sh with cached images and CPU model."""

import asyncio
import json
import os
import unittest
from contextlib import ExitStack, asynccontextmanager
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import numpy as np
import uvicorn
from PIL import Image
from test_face_replay import ScanSeries
from test_faces import SEAM, Capture
from test_pilot import CAMERA, ENTITY, ERASE, REVIEW, PilotCase
from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence
from test_shadow import READ, Detector, auth, until

from haven_camera.cpu import MODEL_SHA256
from haven_camera.face_socket import SocketMatcher
from haven_camera.replay import FakeClock
from haven_camera.service import pilot_application
from haven_camera.settings import Activity, Media, Recognition
from haven_camera.shadow import CameraWorker, claim
from haven_camera.sound_context import SoundGroups
from haven_camera.tracking_replay import START, cases
from haven_camera.visits import VisitStore

FACE = Path(__file__).resolve().parents[2] / "face-recognition" / "app"
TINY, TURNED, KNOWN, GUEST, TIE, WEAK = range(6)


def checker(image, x, y, code):
    # Recognizable after H.264 compression. No marker on the preview.
    rows, cols = np.indices((64, 64))
    gray = 87 + 80 * ((cols // 2 + rows // 2) % 2)
    patch = Image.fromarray(gray.astype("uint8")).convert("RGB")
    patch.paste((0, 40 * code, 255), (0, 0, 12, 12))
    image.paste(patch, (x - 32, y - 32))


def decisions(visit):
    return [o for o in visit["observations"] if o["decision"]]


class TaggedCapture(Capture):
    def __init__(self):
        super().__init__()
        self.tags = {}

    def picture_for(self, sub):
        picture = super().picture_for(sub)
        image = Image.new("RGB", (picture.width, picture.height))
        for box, code in self.tags[sub.sequence]:
            left, _, right, _ = box.box
            checker(image, round((left + right) * picture.width / 2), 160, code)
        return replace(picture, stream=(CAMERA, "main"), rgb=image.tobytes())


class GuardedPilot(PilotCase):
    def arm_guard(self):
        self.guard_root = self.root / "guard"
        self.guard_root.mkdir(mode=0o700)
        (self.guard_root / "erase").write_text(ERASE)

    @asynccontextmanager
    async def listener(self):
        # Same UID, no network, no device, model, endpoint or media mounts.
        self.client.is_connected.return_value = False
        (schema,) = self.db.execute("SELECT current_schema()").fetchone()
        self.face = await asyncio.create_subprocess_exec(
            "docker",
            "run",
            "--pull",
            "never",
            "--rm",
            "-i",
            "--network",
            "none",
            "--user",
            f"{os.getuid()}:{os.getgid()}",
            "-v",
            f"{FACE}:/app:ro",
            "-v",
            f"{self.db.info.host}:/var/run/postgresql:ro",
            "-v",
            f"{self.guard_root}:/run/haven-face",
            "-e",
            "HOME=/tmp",
            "-e",
            "NO_ALBUMENTATIONS_UPDATE=1",
            "-e",
            "FACE_REC_MQTT_ENABLED=0",
            "-e",
            "HAVEN_VISIT_ERASURE_TOKEN_FILE=/run/haven-face/erase",
            "-e",
            f"FACE_REC_PILOT={CAMERA} {ENTITY} {self.catalog}",
            "-e",
            "FACE_REC_TRACK_PROFILES=" + json.dumps({CAMERA: ENTITY}),
            "face-recognition:latest",
            "-B",
            "-m",
            "tests.pilot_gallery",
            schema,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
        )
        try:
            self.initial = await self.command("status", timeout=30)
            self.person = self.initial["person"]
            yield
        finally:
            self.face.stdin.close()
            self.assertEqual(await asyncio.wait_for(self.face.wait(), 12), 0)
            self.client.publish.assert_not_called()

    async def command(self, command, timeout=5):
        self.face.stdin.write(command.encode() + b"\n")
        line = await asyncio.wait_for(self.face.stdout.readline(), timeout)
        self.assertTrue(line, "face fixture ended unexpectedly")
        return json.loads(line)

    @asynccontextmanager
    async def walk(self, codes, *, stills=False):
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.detector.activity = Activity(focus=True)
        self.camera.capture.detect_fps = 10
        self.camera.capture.pre_roll_s = 8
        self.camera.recognition = Recognition(
            enabled=True, sub=[WIDTH, HEIGHT], main=[WIDTH * 2, HEIGHT * 2]
        )
        if stills:
            self.camera.media = Media(save_stills=True)
            self.inventory.sources[0].allow_stills = True
        self.publish(0)
        start = FPS * 3
        walk = range(154, 340, 6)
        positions = [None] * start + list(walk) + [None] * (FPS * 12)

        def mark(image, tick, x, y):
            checker(image, x, y, codes[(tick - start) * len(codes) // len(walk)])

        low, high = sequence(positions), sequence(positions, scale=2, marker=mark)
        async with (
            self.paired_feeds(low, high),
            self.start() as server,
            self.api(server) as api,
        ):
            self.server, self.http = server, api
            self.worker = server.cameras[CAMERA]
            await until(lambda: self.feed.visits(CAMERA)["items"], 10)
            (summary,) = self.feed.visits(CAMERA)["items"]
            self.key = summary["visit_id"]
            yield

    async def visit(self):
        detail = (await self.http.get(f"visits/{self.key}")).json()
        self.assertFalse(detail["delivery_authorized"])
        self.assertEqual(detail["camera"], CAMERA)
        return detail

    async def paths(self, visit):
        response = await self.http.get(
            f"visits/{self.key}/paths",
            params={"camera": CAMERA, "revision": visit["revision"]},
        )
        self.assertEqual(response.status_code, 200)
        return {row["member_id"]: row["points"] for row in response.json()["items"]}

    async def offers(self, visit):
        response = await self.http.get(
            f"visits/{self.key}/reviews",
            headers=auth(REVIEW),
            params={"camera": CAMERA, "revision": visit["revision"]},
        )
        self.assertEqual(response.status_code, 200)
        return response.json()

    async def counts(self):
        health = (await self.http.get("health")).json()
        self.assertEqual(health["broker"], "offline")
        self.assertEqual(health["status"], "degraded")
        self.assertEqual(health["storage"], "ok")
        self.assertIsNone(health["failure"])
        worker = health["cameras"][CAMERA]
        self.assertEqual(worker["status"], "running")
        self.assertEqual(worker["run_id"], str(self.server.pilot.run_id))
        self.assertFalse(worker["delivery_authorized"])
        counts = worker["counts"]
        self.assertTrue(all(type(n) is int for n in counts.values()))
        for private in (
            self.person,
            self.initial["gallery"],
            self.initial["model"],
            "low_feed",
            "fixture.jpg",
        ):
            self.assertNotIn(private, str(health))
        return counts

    async def rejected(self, camera, run):
        # Bypass the camera client's own checks to test the real listener.
        reader, writer = await asyncio.open_unix_connection(
            self.guard_root / "matcher.sock"
        )
        try:
            request = {
                "schema_version": 1,
                "request_id": str(uuid4()),
                "camera": camera,
                "run_id": run,
                "views": [{"width": 1, "height": 1, "owner": [0, 0, 1, 1]}],
            }
            writer.write(json.dumps(request).encode() + b"\n" + bytes(3))
            writer.write_eof()
            self.assertEqual(await asyncio.wait_for(reader.read(), 2), b"")
        finally:
            writer.close()

    @asynccontextmanager
    async def serve_private(self, socket):
        server = uvicorn.Server(
            uvicorn.Config(
                pilot_application(self.server, READ, REVIEW),
                uds=str(socket),
                ws="none",
                log_level="error",
            )
        )
        task = asyncio.create_task(server.serve())
        try:
            await until(lambda: server.started)
            yield
        finally:
            server.should_exit = True
            await task

    async def delete_profile(self):
        # Exercise the face service deletion hook against the real pilot route.
        async with self.serve_private(self.guard_root / "erase.sock"):
            deleted = await self.command("delete")
            self.assertNotEqual(deleted["gallery"], self.initial["gallery"])


class ConnectedPilot(GuardedPilot):
    def test_history_only_walk_and_switchback(self):
        asyncio.run(self.history())

    async def history(self):
        # This generated binding has no privacy exclusions and can switch back.
        self.camera.masks.clear()
        self.inventory.sources[0].masks.clear()
        async with self.listener():
            async with self.walk([TINY, TURNED, KNOWN]):
                self.assertFalse((await self.command("legacy"))["legacy"])
                await until(lambda: self.worker.faces.counts["identified"], 10)
                visit = await self.visit()
                counts = await self.counts()
                self.assertEqual(visit["run_id"], str(self.server.pilot.run_id))
                self.assertEqual(visit["config_revision"], 1)
                await self.rejected("other", visit["run_id"])
                await self.rejected(CAMERA, None)
                await self.rejected(CAMERA, str(uuid4()))
                for key in (
                    "motion_windows",
                    "person_frames",
                    "face_eligible",
                    "face_queued",
                    "face_aligned",
                    "face_requests",
                ):
                    self.assertGreater(counts[key], 0, key)
                self.assertEqual(counts["face_no_face"], 2)
                self.assertEqual(counts["face_identified"], 1)
                self.assertGreaterEqual(counts["face_views"], counts["face_requests"])
                self.assertEqual((await self.command("status"))["queries"], 1)
                rows = decisions(visit)
                self.assertEqual(
                    [o["decision"].get("reason") for o in rows],
                    ["small_crop", "large_pose_angle", None],
                )
                self.assertEqual(len({(o["member_id"], o["segment"]) for o in rows}), 1)
                for row in rows:
                    self.assertEqual(row["producer"]["model_checksum"], MODEL_SHA256)
                    self.assertEqual(row["gallery_revision"], self.initial["gallery"])
                    self.assertEqual(row["model_revision"], self.initial["model"])
                    self.assertEqual(row["label"], "person")
                self.assertIsNotNone(rows[-1]["segment"])
                for poor in rows[:2]:
                    self.assertEqual(poor["decision"]["outcome"], "no_face")
                    self.assertNotIn("person_id", poor["decision"])
                    self.assertIsNone(poor["crop"])
                self.assertEqual(rows[-1]["decision"]["person_id"], self.person)
                self.assertGreater(rows[-1]["sequence"], rows[1]["sequence"])
                self.assertFalse(visit["clips"] or visit["face_evidence"])
                self.assertFalse(list(self.media.rglob("*.blob")))
            self.assertFalse((await self.command("legacy"))["legacy"])
            self.draft.owner = "legacy"
            self.publish(1)
            async with self.start() as legacy, self.api(legacy) as self.http:
                self.assertFalse(legacy.cameras)
                await self.rejected(CAMERA, visit["run_id"])
                self.assertTrue((await self.command("legacy"))["legacy"])
                closed = await self.visit()
                self.assertEqual(closed["state"], "closed")
                self.assertIsNone(closed["notice"])
                self.assertEqual(decisions(closed), rows)
                path = (await self.paths(closed))[rows[-1]["member_id"]]
                self.assertGreater(path[-1]["x"], path[0]["x"])
                self.assertEqual(await self.offers(closed), [])
                await self.erase()

    def test_best_unmatched_review_and_erasure(self):
        asyncio.run(self.review())

    async def review(self):
        async with self.listener(), self.walk([TURNED, WEAK, GUEST], stills=True):
            await until(lambda: self.worker.recording.counts["stills"] >= 2, 10)
            current = await self.visit()
            self.assertNotEqual(current["state"], "closed")
            self.assertEqual(await self.offers(current), [])
            await until(lambda: self.feed.detail(self.key)["state"] == "closed", 14)
            closed = await self.visit()
            rows = decisions(closed)
            self.assertIn(rows[0]["member_id"], await self.paths(closed))
            self.assertEqual(rows[0]["decision"]["reason"], "large_pose_angle")
            self.assertIsNone(rows[0]["crop"])
            misses = rows[1:]
            self.assertEqual({o["decision"]["outcome"] for o in misses}, {"unmatched"})
            self.assertFalse(misses[0]["decision"]["passes_review_floor"])
            best = max(misses, key=lambda o: o["decision"]["quality"])
            self.assertTrue(best["decision"]["passes_review_floor"])
            self.assertEqual(len({o["member_id"] for o in rows}), 1)
            self.assertEqual((await self.counts())["face_unmatched"], len(misses))
            self.assertNotIn(
                rows[0]["decision_id"],
                {e["decision_id"] for e in closed["face_evidence"]},
            )
            (offer,) = await self.offers(closed)
            (still,) = [
                e
                for e in closed["face_evidence"]
                if e["evidence_id"] == offer["evidence_id"]
            ]
            self.assertEqual(still["decision_id"], best["decision_id"])
            command = {
                "camera": CAMERA,
                "expected_revision": 0,
                "request_id": str(uuid4()),
                "action": "label",
                "person_id": self.person,
                "evidence_id": offer["proof"],
            }
            path = f"visits/{self.key}/reviews/{offer['evidence_id']}"
            saved = await self.http.post(path, headers=auth(REVIEW), json=command)
            self.assertEqual(saved.status_code, 200)
            self.assertIn(self.person, str(await self.visit()))
            self.assertEqual(
                (await self.command("status"))["gallery"], self.initial["gallery"]
            )
            await self.delete_profile()
            await self.check_erased()
            stale = await self.http.post(path, headers=auth(REVIEW), json=command)
            self.assertEqual(stale.status_code, 409)

    def test_slow_then_missing_matcher_retains_the_person_visit(self):
        asyncio.run(self.outage())

    async def outage(self):
        async with self.listener():
            await self.command("hold")
            async with self.walk([KNOWN]):
                await self.command("pending")
                await until(lambda: self.worker.faces.counts["timeout"])
                await until(lambda: self.worker.faces.counts["busy"])
                self.assertTrue((await self.command("missing"))["offline"])
                scans = self.worker.counts["person_frames"]
                await until(
                    lambda: (
                        self.worker.faces.counts["unavailable"]
                        and self.worker.counts["person_frames"] > scans
                    )
                )
                counts = await self.counts()
                self.assertTrue(
                    counts["face_timeout"]
                    and counts["face_busy"]
                    and counts["face_unavailable"]
                )
                visit = await self.visit()
                self.assertEqual(
                    {o["label"] for o in visit["observations"]}, {"person"}
                )
                self.assertFalse(decisions(visit) or await self.offers(visit))

    def test_replaced_writer_rejects_in_flight_match(self):
        asyncio.run(self.replace_writer())

    async def replace_writer(self):
        async with self.listener():
            await self.command("hold")
            async with self.walk([KNOWN]):
                await self.command("pending")
                self.db.execute(
                    "UPDATE camera_visit_streams SET run_id=%s WHERE camera=%s",
                    (uuid4(), CAMERA),
                )
                await self.command("release")
                await asyncio.wait_for(self.server.stopping.wait(), 2)
                await asyncio.gather(*self.worker.tasks)
                self.assertEqual((await self.http.get("health")).status_code, 503)
                self.assertFalse((await self.command("legacy"))["legacy"])
                visit = await self.visit()
                self.assertIsNone(visit["notice"])
                self.assertFalse(decisions(visit))
                self.assertGreater(len(visit["observations"]), 0)

    @asynccontextmanager
    async def controlled(self):
        # Inject scan times and positions for exact segments and in-flight races.
        self.camera.recognition = Recognition(
            enabled=True, sub=[960, 320], main=[1920, 640]
        )
        self.publish(0)
        server = self.supervisor()
        pilot = server.pilot
        clock = FakeClock(START)
        async with self.listener(), self.api(server) as self.http:
            with ExitStack() as stack:
                revision, settings = claim(self.db, self.draft, self.inventory, False)
                self.assertTrue(pilot.claim(stack, self.db, settings, server.stopping))
                store = VisitStore(
                    self.db,
                    CAMERA,
                    revision,
                    inventory=self.inventory,
                    pilot=pilot,
                    clock=clock.now,
                )
                store.recover()
                capture = TaggedCapture()
                worker = CameraWorker(
                    store.face_config,
                    capture,
                    Detector(None),
                    store,
                    SoundGroups(),
                    [],
                    matcher=SocketMatcher(self.guard_root, pilot=pilot),
                )
                series = ScanSeries(worker, clock)

                async def scan(ms, *subjects):
                    capture.tags[series.sequence + 1] = subjects
                    await series.step(ms, *(box for box, _ in subjects))

                try:
                    yield worker, scan
                finally:
                    worker.faces.stop()
                    if worker._face_job:
                        await asyncio.gather(worker._face_job, return_exceptions=True)

    def test_crossing_withholds_overlap_and_preserves_owners(self):
        asyncio.run(self.crossing())

    async def crossing(self):
        async with self.controlled() as (worker, scan):
            _, crossing = next(cases())
            for ms, boxes in crossing:
                tags = (
                    {"a": KNOWN, "b": GUEST} if ms == 1000 else {"a": TINY, "b": TINY}
                )
                await scan(ms, *((box, tags[name]) for name, box in boxes.items()))
                if worker._face_job:
                    await worker._face_job
            counts = worker.faces.counts
            self.assertEqual(counts["ambiguous"], 4)
            self.assertEqual(counts["requests"], 4)
            self.assertEqual((await self.command("status"))["queries"], 2)
            (summary,) = self.feed.visits(CAMERA)["items"]
            self.key = summary["visit_id"]
            visit = await self.visit()
            rows = decisions(visit)
            self.assertEqual([r["sequence"] for r in rows], [2, 2, 5, 5])
            left, right = sorted(rows[:2], key=lambda r: r["box"][0])
            guest, known = sorted(rows[2:], key=lambda r: r["box"][0])
            self.assertNotEqual(left["member_id"], right["member_id"])
            for before, after in ((left, known), (right, guest)):
                for key in ("member_id", "segment"):
                    self.assertEqual(before[key], after[key])
            self.assertEqual(known["decision"]["person_id"], self.person)
            self.assertEqual(guest["decision"]["outcome"], "unmatched")
            self.assertNotIn("person_id", guest["decision"])
            paths = await self.paths(visit)
            self.assertEqual(set(paths), {known["member_id"], guest["member_id"]})
            for before, after in ((left, known), (right, guest)):
                points = paths[before["member_id"]]
                self.assertEqual([p["ms"] for p in points], [0, 800])
                for point, row in zip(points, (before, after), strict=True):
                    self.assertTrue(point["start"])
                    x, _, u, y = row["box"]
                    self.assertAlmostEqual(point["x"], (x + u) / 2)
                    self.assertAlmostEqual(point["y"], y)

    def test_revisions_segment_change_and_erasure(self):
        asyncio.run(self.revisions())

    async def revisions(self):
        async with self.controlled() as (worker, scan):
            await self.command("hold")
            await scan(0, (SEAM, TINY))
            await scan(200, (SEAM, KNOWN))
            await self.command("pending")
            changed = await self.command("edit")
            await self.command("release")
            await worker._face_job
            (summary,) = self.feed.visits(CAMERA)["items"]
            self.key = summary["visit_id"]
            self.assertNotEqual(changed["gallery"], self.initial["gallery"])
            self.assertEqual(changed["model"], self.initial["model"])
            self.assertEqual(worker.faces.counts["unavailable"], 1)
            self.assertFalse(decisions(await self.visit()))

            # A gap retires the owner of the delayed decision.
            await self.command("hold")
            await scan(400, (SEAM, KNOWN))
            await self.command("pending")
            await scan(600)
            await scan(800, (SEAM, TINY))
            await self.command("release")
            await worker._face_job
            self.assertEqual(worker.faces.counts["stale"], 1)
            self.assertNotIn(self.person, str(await self.visit()))

            # First get a poor view on the new segment. The next batch
            # has three views and only the middle crop is usable.
            await scan(1000, (SEAM, TURNED))
            await worker._face_job
            (early,) = decisions(await self.visit())
            self.assertEqual(early["decision"]["reason"], "large_pose_angle")
            self.assertIsNone(early["crop"])
            for ms, code in ((1100, TURNED), (1200, KNOWN), (1400, TINY)):
                await scan(ms, (SEAM, code))
            await worker._face_job
            (known,) = [r for r in decisions(await self.visit()) if r["crop"]]
            self.assertEqual(known["gallery_revision"], changed["gallery"])
            self.assertEqual(known["decision"]["person_id"], self.person)
            self.assertEqual(known["decision"]["index"], 1)
            self.assertEqual(known["member_id"], early["member_id"])
            self.assertEqual(known["segment"], early["segment"])
            self.assertEqual((known["segment"], known["sequence"]), (5, 8))
            self.assertEqual(known["main_timing"]["sequence"], 58)
            self.assertEqual(known["crop"], [928, 128, 992, 192])

            await scan(1600)
            await scan(1800, (SEAM, TIE))
            await scan(2000, (SEAM, TIE))
            await worker._face_job
            tie = decisions(await self.visit())[-1]
            self.assertEqual(tie["decision"]["reason"], "ambiguous_identity")
            self.assertNotIn("person_id", tie["decision"])
            self.assertIsNone(tie["crop"])
            self.assertEqual(worker.faces.counts["uncertain"], 1)
            self.assertNotEqual(tie["segment"], known["segment"])

            await self.command("hold")
            await scan(2200)
            await scan(2400, (SEAM, KNOWN))
            await scan(2600, (SEAM, KNOWN))
            await self.command("pending")
            await self.erase()
            await self.command("release")
            await worker._face_job
            self.assertEqual(worker.faces.counts["stale"], 2)
            self.assertNotIn(self.person, str(await self.visit()))

    async def erase(self):
        response = await self.http.post(
            "erase-profile", headers=auth(ERASE), json={"person_id": self.person}
        )
        self.assertEqual(response.json(), {"erased": self.person})
        await self.check_erased()

    async def check_erased(self):
        erased = await self.visit()
        self.assertNotIn(self.person, str(erased))
        self.assertEqual(
            {r["decision"]["reason"] for r in decisions(erased)}, {"identity_removed"}
        )
        self.assertEqual(await self.offers(erased), [])
        self.assertFalse(await self.paths(erased))
        self.assertFalse(erased["face_evidence"] or list(self.media.rglob("*.blob")))


if __name__ == "__main__":
    unittest.main()
