"""Generated heads across a Unix socket into a disposable camera schema."""

import asyncio
import json
import os
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

from test_settings_store import PostgresCase
from test_shadow import EXTRAS
from test_visits import ENTRY, START

from haven_camera.face_socket import SocketMatcher
from haven_camera.face_views import Head
from haven_camera.replay import FakeClock
from haven_camera.settings import Detector, Recognition, Region, resolve
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    import av
    from PIL import Image, ImageDraw
    from test_faces import KNOWN, MISS, PERSON, SEAM, Capture

    from haven_camera.cpu import CpuDetector
    from haven_camera.detection import Scan, StaleFrame
    from haven_camera.face_replay import replay
    from haven_camera.panorama import person, scene
    from haven_camera.shadow import CameraWorker
    from haven_camera.sound_context import SoundGroups
    from haven_camera.tracking_replay import PRODUCER, cases

MODEL = os.getenv("HAVEN_CAMERA_TEST_MODEL")
REVISIONS = {"model": "a" * 64, "gallery": "b" * 64}


class Peer:
    """Scripted face replies. Only the wire request is visible here."""

    def __init__(self, directory):
        self.client = SocketMatcher(directory)
        self.requests = []
        self.replies = []
        self.started = asyncio.Event()
        self.resume = asyncio.Event()
        self.resume.set()

    async def start(self):
        server = await asyncio.start_unix_server(self.accept, self.client.path)
        self.client.path.chmod(0o600)
        return server

    async def accept(self, reader, writer):
        header = json.loads(await reader.readline())
        pixels = await reader.read()
        self.requests.append((header, pixels))
        self.started.set()
        await self.resume.wait()
        response = {
            "schema_version": 1,
            "request_id": header["request_id"],
            "revisions": REVISIONS,
            **self.replies.pop(0),
        }
        writer.write(json.dumps(response, default=str).encode() + b"\n")
        writer.close()


class ProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_mismatched_requests_bad_revisions_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as root:
            peer = Peer(Path(root))
            async with await peer.start():
                for bad in (
                    {"request_id": str(uuid4())},
                    {"schema_version": 2},
                    {"revisions": {"model": "a" * 64}},
                    {"revisions": dict(REVISIONS, gallery="")},
                    {"name": "example"},
                ):
                    peer.replies.append(
                        {
                            "result": {"outcome": "no_face", "reason": "small_crop"},
                            **bad,
                        }
                    )
                    with self.assertRaises(ValueError):
                        await peer.client.match(
                            ENTRY, (Head(1, 1, (0, 0, 1, 1), bytes(3)),)
                        )
                peer.client.path.chmod(0o660)
                self.assertFalse(peer.client.healthy())


@unittest.skipUnless(EXTRAS, "requires camera extras")
class FaceReplayTests(PostgresCase):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.peer = Peer(self.root)
        self.clock = FakeClock(START)
        self.feed = VisitFeed(self.db, clock=self.clock.now)
        self.camera = self.draft.cameras[0]
        self.camera.detector = Detector(preferred="cpu", motion=False)
        self.camera.recognition = Recognition(
            enabled=True, sub=[960, 320], main=[1920, 640]
        )
        self.base, _ = scene(0, object())
        self.sequence = 0

    def worker(self):
        self.publish(0)
        store = VisitStore(
            self.db, ENTRY, 1, inventory=self.inventory, clock=self.clock.now
        )
        store.recover()
        capture = Capture()
        capture.override["stream"] = (ENTRY, "main")
        detector = Mock(manifest=CpuDetector.manifest, size=300)
        self.worker_ = CameraWorker(
            store.face_config,
            capture,
            detector,
            store,
            SoundGroups(),
            [],
            matcher=self.peer.client,
        )
        return self.worker_

    async def step(self, ms, *boxes):
        self.clock.advance_to(ms)
        self.sequence += 1
        sub = replace(
            self.base,
            stream=(ENTRY, "sub"),
            sequence=self.sequence,
            epoch=1,
            observed_at=self.clock.now(),
            received_at=self.clock.now(),
            observed_ms=ms,
            uncertainty_ms=2,
        )
        self.worker_.scanner.scan = AsyncMock(
            return_value=Scan(sub.timestamp(), PRODUCER, "motion", 1, boxes),
            side_effect=None if boxes else asyncio.TimeoutError,
        )
        async with self.worker_.cycle:
            await self.worker_.process(sub)

    def detail(self):
        (visit,) = self.feed.visits(ENTRY)["items"]
        return self.feed.detail(visit["visit_id"])

    def test_late_clarity_exact_selected_sighting_and_no_duplicate(self):
        async def run():
            worker = self.worker()
            self.peer.replies = [
                {"result": {"outcome": "no_face", "reason": reason}}
                for reason in ("small_crop", "large_pose_angle")
            ] + [{"result": dict(KNOWN, index=1)}]
            async with await self.peer.start():
                await self.step(0, SEAM)
                for ms in (200, 400):
                    await self.step(ms, SEAM)
                    await worker._face_job
                for ms in (600, 800, 1000):
                    await self.step(ms, SEAM)
                await worker._face_job
                await self.step(1200, SEAM)
                self.assertFalse(worker.faces.pending)

        asyncio.run(run())
        rows = [o for o in self.detail()["observations"] if o["decision"]]
        self.assertEqual([r["sequence"] for r in rows], [2, 3, 5])
        self.assertEqual(
            [r["decision"].get("reason") for r in rows],
            ["small_crop", "large_pose_angle", None],
        )
        self.assertEqual(len({(r["member_id"], r["segment"]) for r in rows}), 1)
        self.assertEqual(rows[-1]["decision"]["person_id"], str(PERSON))
        self.assertEqual(rows[-1]["main_timing"]["sequence"], 55)
        self.assertEqual(rows[-1]["crop"], [910, 112, 1010, 212])
        self.assertEqual(len(self.peer.requests), 3)
        header, data = self.peer.requests[-1]
        self.assertEqual(
            set(header), {"request_id", "schema_version", "camera", "views"}
        )
        self.assertEqual(header["camera"], ENTRY)
        self.assertEqual(len(header["views"]), 3)
        self.assertEqual(len(data), 3 * 300 * 288 * 3)
        self.assertEqual(data[:: 300 * 288 * 3], bytes([6, 5, 4]))
        for row in rows:
            self.assertEqual(row["model_revision"], REVISIONS["model"])
            self.assertEqual(row["gallery_revision"], REVISIONS["gallery"])
            self.assertIsNotNone(row["decision_id"])
        self.assertFalse(self.detail()["face_evidence"])

    def test_crossing_withholds_overlap_and_never_copies_identity(self):
        async def run():
            worker = self.worker()
            _, crossing = next(cases())
            poor = {"result": {"outcome": "no_face", "reason": "small_crop"}}
            self.peer.replies = [poor, poor, {"result": KNOWN}, {"result": MISS}]
            async with await self.peer.start():
                for ms, boxes in crossing:
                    await self.step(ms, *boxes.values())
                    if worker._face_job:
                        await worker._face_job
            self.assertEqual(worker.faces.counts["ambiguous"], 4)

        asyncio.run(run())
        rows = [o for o in self.detail()["observations"] if o["decision"]]
        self.assertEqual([r["sequence"] for r in rows], [2, 2, 5, 5])
        left, right = sorted(rows[:2], key=lambda row: row["box"][0])
        guest, known = sorted(rows[2:], key=lambda row: row["box"][0])
        self.assertEqual(known["member_id"], left["member_id"])
        self.assertEqual(guest["member_id"], right["member_id"])
        self.assertNotEqual(known["member_id"], guest["member_id"])
        self.assertNotIn("person_id", guest["decision"])
        self.assertEqual(known["decision"]["person_id"], str(PERSON))
        self.assertEqual(len(self.peer.requests), 4)

    def test_scan_loss_while_matching_rejects_stale_reply_on_resumed_track(self):
        async def run():
            worker = self.worker()
            self.peer.replies = [{"result": KNOWN}, {"result": MISS}]
            self.peer.resume.clear()
            async with await self.peer.start():
                await self.step(0, SEAM)
                await self.step(200, SEAM)
                await asyncio.wait_for(self.peer.started.wait(), 2)
                await self.step(400)
                await self.step(600, SEAM)
                await self.step(800, SEAM)
                self.peer.resume.set()
                await worker._face_job
            self.assertEqual(worker.faces.counts["stale"], 1)

        asyncio.run(run())
        detail = self.detail()
        self.assertNotIn(str(PERSON), str(detail))
        (miss,) = [o for o in detail["observations"] if o["decision"]]
        self.assertEqual((miss["segment"], miss["sequence"]), (4, 5))
        self.assertEqual(miss["decision"]["outcome"], "unmatched")

    def test_shadow_refuses_matching_and_writes(self):
        self.draft.mode = "shadow"
        self.draft.cameras.pop()
        with self.assertRaisesRegex(SettingsError, "paired replay video"):
            self.publish(0)
        self.camera.recognition = Recognition()
        self.publish(0)
        store = VisitStore(self.db, ENTRY, 1)
        store.recover()
        config = resolve(self.draft, self.inventory)[ENTRY]
        args = (
            config,
            Capture(),
            Mock(manifest=CpuDetector.manifest, size=300),
            store,
            SoundGroups(),
            [],
        )
        with self.assertRaises(ValueError):
            CameraWorker(*args, matcher=self.peer.client)
        worker = CameraWorker(*args)
        self.assertIsNone(worker.faces)
        with self.assertRaises(StaleFrame):
            worker.recorder.face(Mock(), model_revision="demo", gallery_revision="demo")
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_visit_faces").fetchone()[0], 0
        )

    def test_explicit_calibration_masks_and_restore(self):
        self.camera.recognition.sub = [1921, 320]
        with self.assertRaises(SettingsError):
            self.publish(0)
        self.camera.recognition.sub = [960, 320]
        self.publish(0)
        self.store.mark_good(1)
        self.inventory.sources[0].masks.clear()
        with self.assertRaises(RevisionConflict):
            VisitStore(self.db, ENTRY, 1, inventory=self.inventory)
        self.camera.recognition = Recognition()
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_generated_h264_cpu_replay_sends_only_masked_heads(self):
        width, height = 540, 320
        self.camera.recognition = Recognition(
            enabled=True, sub=[width, height], main=[width * 2, height * 2]
        )
        self.inventory.sources[0].masks.append(
            Region(polygon=[[0, 0], [1, 0], [1, 0.41], [0, 0.41]])
        )
        self.publish(0)
        image = Image.new("RGB", (width, height), "#b9bec1")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 99, width, 202), fill="#648150")
        draw.rectangle((0, 202, width, height), fill="#87877f")
        person(draw, 216, 141, 150)
        for role, scale in (("sub", 1), ("main", 2)):
            path = self.root / f"two_arrivals.{role}.mkv"
            with av.open(str(path), "w") as output:
                stream = output.add_stream("libx264", rate=5)
                stream.width, stream.height = width * scale, height * scale
                stream.options = {"bf": "0", "g": "5"}
                for t in range(15):
                    frame = av.VideoFrame.from_image(
                        image.resize((stream.width, stream.height))
                    )
                    frame.pts = t
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode(None):
                    output.mux(packet)

        async def run():
            self.peer.replies = [
                {"result": {"outcome": "no_face", "reason": "not_detected"}}
            ] * 15
            async with await self.peer.start():
                return await replay(
                    self.db, ENTRY, self.inventory, self.root, Path(MODEL), self.root
                )

        report = asyncio.run(run())
        self.assertEqual(report["faces"].get("no_face"), 1, report)
        header, data = self.peer.requests[0]
        view = header["views"][0]
        self.assertLess(view["width"], width)
        self.assertLess(view["height"], height)
        self.assertEqual(data[: view["width"] * 3], bytes(view["width"] * 3))
        self.assertTrue(any(data))
        (record,) = [r for r in self.detail()["observations"] if r["decision"]]
        self.assertEqual(record["decision"]["outcome"], "no_face")
        self.assertEqual(
            record["main_timing"]["observed_ms"], record["timing"]["observed_ms"]
        )
