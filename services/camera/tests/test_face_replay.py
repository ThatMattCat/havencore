"""Generated heads across a Unix socket into a disposable camera schema."""

import asyncio
import json
import os
import sys
import tempfile
import unittest
from dataclasses import replace
from datetime import timedelta
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

import psycopg
from test_settings_store import PostgresCase
from test_shadow import EXTRAS
from test_visits import ENTRY, START

from haven_camera.evidence import EvidenceStore
from haven_camera.face_socket import SocketMatcher
from haven_camera.face_views import Head
from haven_camera.replay import FakeClock
from haven_camera.settings import (
    Detector,
    Media,
    Recognition,
    Region,
    Retention,
    VisitHistory,
    resolve,
)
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


class ScanSeries:
    """Inject timed detections or a scan timeout into a real camera worker."""

    def __init__(self, worker, clock):
        self.worker = worker
        self.clock = clock
        self.base, _ = scene(0, object())
        self.sequence = 0

    async def step(self, ms, *boxes):
        self.clock.advance_to(ms)
        self.sequence += 1
        sub = replace(
            self.base,
            stream=(self.worker.store.camera, "sub"),
            sequence=self.sequence,
            epoch=1,
            observed_at=self.clock.now(),
            received_at=self.clock.now(),
            observed_ms=ms,
            uncertainty_ms=2,
        )
        self.worker.scanner.scan = AsyncMock(
            return_value=Scan(sub.timestamp(), PRODUCER, "motion", 1, boxes),
            side_effect=None if boxes else asyncio.TimeoutError,
        )
        async with self.worker.cycle:
            await self.worker.process(sub)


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

    def worker(self):
        self.publish(0)
        store = VisitStore(
            self.db, ENTRY, 1, inventory=self.inventory, clock=self.clock.now
        )
        store.recover()
        capture = Capture()
        capture.override["stream"] = (ENTRY, "main")
        detector = Mock(manifest=CpuDetector.manifest, size=300)
        worker = CameraWorker(
            store.face_config,
            capture,
            detector,
            store,
            SoundGroups(),
            [],
            matcher=self.peer.client,
        )
        self.step = ScanSeries(worker, self.clock).step
        return worker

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
        visit = self.detail()
        page = self.feed.paths(ENTRY, visit["visit_id"], visit["revision"])
        paths = {item["member_id"]: item["points"] for item in page["items"]}
        self.assertEqual(set(paths), {known["member_id"], guest["member_id"]})
        for row, xs in ((known, (0.32, 0.68)), (guest, (0.68, 0.32))):
            points = paths[row["member_id"]]
            self.assertEqual([p["ms"] for p in points], [0, 800])
            self.assertTrue(all(p["start"] for p in points))
            for point, x in zip(points, xs, strict=True):
                self.assertAlmostEqual(point["x"], x)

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
        with self.assertRaises(ValueError):
            CameraWorker(*args, evidence=Mock())
        worker = CameraWorker(*args)
        self.assertIsNone(worker.faces)
        self.assertIsNone(worker.recording)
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

    def generated(self, *, gap=False):
        width, height = 540, 320
        self.camera.recognition = Recognition(
            enabled=True, sub=[width, height], main=[width * 2, height * 2]
        )
        self.inventory.sources[0].masks.append(
            Region(polygon=[[0, 0], [1, 0], [1, 0.41], [0, 0.41]])
        )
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
                    if gap and role == "main" and t == 9:
                        continue
                    frame = av.VideoFrame.from_image(
                        image.resize((stream.width, stream.height))
                    )
                    frame.pts = t
                    for packet in stream.encode(frame):
                        output.mux(packet)
                for packet in stream.encode(None):
                    output.mux(packet)

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_failed_start_and_stalled_decoders_keep_person_visit_and_scanning(self):
        self.generated()
        self.publish(0)
        spawn = asyncio.create_subprocess_exec
        failed = False
        children = []

        async def fail_unpack(*args, **kwargs):
            nonlocal failed
            if args[-1] != "haven_camera.unpack":
                return await spawn(*args, **kwargs)
            if not failed:
                failed = True
                raise OSError("synthetic startup failure")
            # The selector deadline must reap a real stalled child long
            # before the supervisor's ten-second media limit.
            child = await spawn(
                sys.executable, "-c", "import time; time.sleep(30)", **kwargs
            )
            children.append(child)
            return child

        async def run():
            async with await self.peer.start():
                with patch("asyncio.create_subprocess_exec", fail_unpack):
                    return await asyncio.wait_for(
                        replay(
                            self.db,
                            ENTRY,
                            self.inventory,
                            self.root,
                            Path(MODEL),
                            self.root,
                        ),
                        20,  # Includes CPU model startup and every batch.
                    )

        report = asyncio.run(run())
        self.assertEqual(report["faces"]["decode_error"], 1)
        self.assertGreater(len(children), 1)
        self.assertEqual(report["faces"]["timeout"], len(children))
        self.assertTrue(all(child.returncode is not None for child in children))
        self.assertFalse(report["capture"].get("gap"))
        self.assertFalse(self.peer.requests)
        rows = self.detail()["observations"]
        self.assertGreaterEqual(
            len([row for row in rows if row["label"] == "person"]), 2
        )
        self.assertFalse(any(row["decision"] for row in rows))

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_generated_h264_cpu_replay_sends_only_masked_heads(self):
        self.generated()
        self.camera.media = Media(save_stills=True, save_clips=True)
        self.inventory.sources[0].allow_clips = True
        self.inventory.sources[0].allow_stills = True
        self.publish(0)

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
        width, height = self.camera.recognition.sub
        self.assertLess(view["width"], width)
        self.assertLess(view["height"], height)
        self.assertEqual(data[: view["width"] * 3], bytes(view["width"] * 3))
        self.assertTrue(any(data))
        (record,) = [r for r in self.detail()["observations"] if r["decision"]]
        self.assertEqual(record["decision"]["outcome"], "no_face")
        self.assertEqual(
            record["main_timing"]["observed_ms"], record["timing"]["observed_ms"]
        )
        self.assertNotIn("evidence", report)
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_evidence").fetchone()[0], 0
        )

    def recorded_replay(
        self, *, clips=True, stills=True, gap=False, quota=None, unmatched=False
    ):
        self.generated(gap=gap)
        if not stills:
            self.camera.recognition = Recognition()
        self.camera.media = Media(
            save_stills=stills, save_clips=clips, clip=Retention(seconds=172800)
        )
        if quota:
            self.camera.media.max_bytes = quota
        self.inventory.sources[0].allow_stills = stills
        self.inventory.sources[0].allow_clips = clips
        self.inventory.reserve_bytes = 8192
        self.inventory.visit_history = VisitHistory(
            days=1, visits_per_camera=1, changes=1
        )
        self.publish(0)
        self.media = self.root / "media"
        self.media.mkdir(mode=0o700)
        self.feed = VisitFeed(self.db)

        async def run():
            result = dict(MISS if unmatched else KNOWN, box=(12, 15, 42, 45))
            self.peer.replies = [{"result": result}] * 15
            async with await self.peer.start():
                with psycopg.connect(self.dsn, autocommit=True) as db:
                    return await replay(
                        self.db,
                        ENTRY,
                        self.inventory,
                        self.root,
                        Path(MODEL),
                        self.root if stills else None,
                        media_root=self.media,
                        media_db=db,
                    )

        return asyncio.run(run())

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_unmatched_still_only_belongs_to_one_decision(self):
        report = self.recorded_replay(clips=False, unmatched=True)
        self.assertEqual(report["evidence"].get("stills"), 1, report)
        visit = self.detail()
        self.assertFalse(visit["clips"])
        (face,) = [o for o in visit["observations"] if o["decision"]]
        self.assertEqual(face["decision"]["outcome"], "unmatched")
        self.assertNotIn("person_id", face["decision"])
        refs = visit["face_evidence"]
        self.assertEqual({r["kind"] for r in refs}, {"unidentified", "thumbnail"})
        self.assertEqual({r["decision_id"] for r in refs}, {face["decision_id"]})
        self.assertEqual(len(list(self.media.rglob("*.blob"))), 2)
        from haven_camera import visit_review

        (item,) = visit_review.offers(
            self.feed, self.media, ENTRY, visit["visit_id"], visit["revision"]
        )
        self.assertEqual(
            item["evidence_id"],
            next(r["evidence_id"] for r in refs if r["kind"] == "unidentified"),
        )
        self.assertEqual(item["revision"], 0)

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_replay_evidence_private_reads_mask_change_and_erasure(self):
        import httpx
        from test_evidence import decode, pixel

        from haven_camera.service import reads

        report = self.recorded_replay(gap=True)
        self.assertEqual(report["evidence"].get("stills"), 1, report)
        self.assertEqual(report["evidence"].get("clips"), 2, report)
        self.assertGreaterEqual(report["evidence"]["gaps"], 1)
        visit = self.detail()
        self.assertEqual(visit["state"], "closed")
        (face,) = [o for o in visit["observations"] if o["decision"]]
        refs = visit["face_evidence"]
        self.assertEqual({r["kind"] for r in refs}, {"known", "thumbnail"})
        self.assertEqual({r["decision_id"] for r in refs}, {face["decision_id"]})
        a, b = visit["clips"]
        self.assertEqual(a["member_id"], face["member_id"])
        self.assertEqual(b["member_id"], face["member_id"])
        self.assertLess(a["end_at"], b["start_at"])
        self.assertEqual(b["start_at"] - a["end_at"], timedelta(milliseconds=400))
        self.assertIn(b["start_at"], [o["observed_at"] for o in visit["observations"]])
        files = EvidenceStore(self.db, self.media, self.inventory, 1)
        self.assertEqual(len(list(self.media.rglob("*.blob"))), 4)

        async def check():
            transport = httpx.ASGITransport(
                app=reads(self.dsn, "a" * 48, media_root=self.media)
            )
            async with httpx.AsyncClient(
                transport=transport, base_url="http://test"
            ) as client:
                client.headers["Authorization"] = "Bearer " + "a" * 48

                async def fetch(ref, expected=200):
                    response = await client.get(
                        f"/v1/visits/{visit['visit_id']}/evidence/{ref['evidence_id']}",
                        params={"camera": ENTRY, "revision": visit["revision"]},
                    )
                    self.assertEqual(response.status_code, expected)
                    self.assertEqual(response.headers["cache-control"], "no-store")
                    return response.content

                for ref in refs:
                    (picture,) = decode(await fetch(ref))
                    self.assertEqual((picture.width, picture.height), (30, 30))
                for ref, count in ((a, 9), (b, 4)):
                    frames = decode(await fetch(ref))
                    self.assertEqual(
                        [round(f.time * 1000) for f in frames],
                        list(range(0, count * 200, 200)),
                    )
                    for f in frames:
                        self.assertEqual(pixel(f, 0, 0), bytes(3))
                        self.assertEqual(pixel(f, f.width - 1, 0), bytes(3))
                        self.assertNotEqual(pixel(f, 500, 400), bytes(3))
                files.erase_owner(face["decision_id"])
                for ref in refs:
                    await fetch(ref, 404)
                self.assertFalse(self.detail()["face_evidence"])
                await fetch(a)
                files.erase(a["evidence_id"])
                await fetch(a, 404)
                await fetch(b)
                self.camera.masks.append(Region(polygon=[[0, 0], [0.5, 0], [0.5, 1]]))
                self.publish(1)
                await fetch(b, 404)
                self.camera.masks.pop()
                self.publish(2)
                await fetch(b, 404)
                self.assertFalse(self.detail()["clips"])

        asyncio.run(check())

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_replay_evidence_clip_only_and_visit_expiry(self):
        report = self.recorded_replay(stills=False)
        self.assertFalse(self.peer.requests)
        self.assertEqual(report["evidence"].get("clips"), 1, report)
        visit = self.detail()
        self.assertFalse(visit["face_evidence"])
        after = visit["last_at"] + timedelta(days=1, seconds=1)
        files = EvidenceStore(
            self.db, self.media, self.inventory, 1, clock=lambda: after
        )
        self.assertEqual(files.sweep().removed, 1)
        self.assertIsNone(self.feed.detail(visit["visit_id"]))
        self.assertFalse(list(self.media.rglob("*.blob")))

    @unittest.skipUnless(MODEL, "requires pinned SSD")
    def test_replay_evidence_quota_skips_writes_only(self):
        report = self.recorded_replay(quota=1)
        self.assertEqual(report["evidence"].get("storage_pressure"), 2, report)
        visit = self.detail()
        self.assertEqual(visit["state"], "closed")
        self.assertTrue(any(o["decision_id"] for o in visit["observations"]))
        self.assertFalse(visit["face_evidence"] or visit["clips"])
        self.assertFalse(list(self.media.rglob("*.blob")))
