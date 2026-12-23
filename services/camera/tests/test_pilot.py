"""Synthetic single-host pilot. No configured services or outbound recipients."""

import asyncio
import fcntl
import hashlib
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from test_face_replay import Peer
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, READ, Detector, auth, until
from test_stream_source import inputs, publisher

from haven_camera.pilot import Approval, Pilot
from haven_camera.settings import Activity, Media, Recognition, Timing, resolve
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    import httpx
    from test_faces import KNOWN, MISS, PERSON
    from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence

    from haven_camera.service import application, pilot_application
    from haven_camera.shadow import Shadow

CAMERA = "entry"
ENTITY = "camera.demo"
ERASE = "e" * 48
REVIEW = "v" * 48


class ApprovalTests(unittest.TestCase):
    def test_active_recognition_requires_usable_timing_before_capture(self):
        draft, host = inputs()
        draft.mode, draft.owner = "production", "pilot"
        camera = draft.cameras[0]
        camera.enabled = True
        pair = host.sources[0].rtsp
        pair.sub.timing = pair.main.timing = None
        resolve(draft, host)  # Tracking alone needs no cross-stream alignment.
        camera.recognition = Recognition(enabled=True, sub=[640, 360], main=[1280, 720])
        for reverse in (False, True):
            camera.reverse_streams = reverse
            for role in (pair.main, pair.sub):
                role.timing = None
                with self.assertRaisesRegex(SettingsError, "measured timing"):
                    resolve(draft, host)
                role.timing = Timing(delay_ms=10, uncertainty_ms=39)
            resolve(draft, host)  # 39 + 39 plus one rounding ms per stream.
            pair.main.timing = Timing(delay_ms=10, uncertainty_ms=40)
            with self.assertRaisesRegex(SettingsError, "alignment budget"):
                resolve(draft, host)
            pair.main.timing = Timing(delay_ms=1000, uncertainty_ms=1)
            with self.assertRaisesRegex(SettingsError, "frame age"):
                resolve(draft, host)
        camera.enabled = False
        resolve(draft, host)  # An emergency pause must remain publishable.

    def test_only_one_explicit_production_owner(self):
        draft, host = inputs()
        draft.delivery = "agent"
        with self.assertRaises(SettingsError):
            resolve(draft, host)
        draft.mode = "production"
        with self.assertRaises(SettingsError):
            resolve(draft, host)
        draft.owner = "pilot"
        with self.assertRaises(SettingsError):
            resolve(draft, host)  # paused
        draft.cameras[0].enabled = True
        resolve(draft, host)
        draft.owner = "legacy"
        draft.delivery = "dry_run"
        for masks in [draft.cameras[0].masks, host.sources[0].masks]:
            with self.assertRaisesRegex(SettingsError, "legacy capture"):
                resolve(draft, host)
            masks.clear()
        resolve(draft, host)


@unittest.skipUnless(EXTRAS, "requires camera extras")
class PilotCase(PostgresCase):
    def setUp(self):
        super().setUp()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.media = self.root / "media"
        self.media.mkdir(mode=0o700)
        self.draft, self.inventory = inputs()
        self.draft.mode = "production"
        self.draft.owner = "pilot"
        self.camera = self.draft.cameras[0]
        self.camera.enabled = True
        self.camera.id = self.inventory.sources[0].camera = CAMERA
        self.inventory.reserve_bytes = 8192
        self.catalog = (
            self.db.execute("SELECT media_volume FROM camera_settings_state")
            .fetchone()[0]
            .hex
        )
        self.guard_root = self.root
        self.arm_guard()
        self.client = Mock()
        self.client.is_connected.return_value = True
        self.client.publish.return_value.rc = 0
        self.client.publish.return_value.is_published.return_value = True
        self.feed = VisitFeed(self.db)

    def arm_guard(self):
        self.guard = (self.guard_root / "guard.lock").open("wb")
        self.addCleanup(self.guard.close)
        fcntl.flock(self.guard, fcntl.LOCK_EX)
        self.instance = uuid4().hex
        self.guard.write(
            f"{CAMERA} {ENTITY} {self.catalog} {hashlib.sha256(ERASE.encode()).hexdigest()} {self.instance}".encode()
        )
        self.guard.flush()
        self.lock = self.guard_root / "capture.lock"
        self.lock.touch()

    def supervisor(self, **changes):
        fields = {
            "camera": CAMERA,
            "entity": ENTITY,
            "revision": self.store.status().active,
            "catalog": self.catalog,
        }
        pilot = Pilot(Approval(**(fields | changes)), self.guard_root, ERASE)
        return Shadow(
            self.dsn,
            self.draft,
            self.inventory,
            self.media,
            endpoints=self.root,
            pilot=pilot,
        )

    def start(self, **changes):
        return self.supervisor(**changes).supervise(self.root, self.root, self.client)

    async def ticket(self):
        reader, writer = await asyncio.open_unix_connection(
            self.guard_root / "legacy.sock"
        )
        try:
            return (await reader.readline()).decode().split()
        finally:
            writer.close()

    @asynccontextmanager
    async def paired_feeds(self, low, high):
        ready = asyncio.Event()
        waiting = 0

        async def together():
            nonlocal waiting
            waiting += 1
            if waiting == 2:
                ready.set()
            await ready.wait()

        async with (
            publisher(self.root / "low_feed", low, fps=FPS, start=together) as preview,
            publisher(self.root / "high_feed", high, fps=FPS, start=together) as main,
        ):
            yield preview, main

    def api(self, supervisor):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=pilot_application(supervisor, READ, REVIEW)
            ),
            base_url="http://test/v1/",
            headers=auth(READ),
        )


class PilotTests(PilotCase):
    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_MODEL")
        and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
        "pinned SSD and loopback RTSP",
    )
    def test_motion_to_known_person_without_a_sensor_or_saved_images(self):
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.detector.activity = Activity(focus=True)
        self.camera.capture.detect_fps = 10
        self.camera.capture.pre_roll_s = 8
        self.camera.recognition = Recognition(
            enabled=True, sub=[WIDTH, HEIGHT], main=[WIDTH * 2, HEIGHT * 2]
        )
        self.publish(0)
        asyncio.run(self.local_motion())

    async def local_motion(self):
        peer = Peer(self.root)
        peer.replies = [
            {"result": {"outcome": "no_face", "reason": "large_pose_angle"}},
            *[{"result": dict(KNOWN, box=(30, 40, 55, 68))}] * 20,
        ]
        positions = [None] * (FPS * 3) + list(range(154, 340, 6)) + [None] * (FPS * 4)
        low, high = sequence(positions), sequence(positions, scale=2)
        async with (
            await peer.start(),
            self.paired_feeds(low, high),
            self.start() as server,
            self.api(server) as api,
        ):
            worker = server.cameras[CAMERA]
            await until(lambda: worker.faces.counts["identified"], timeout=12)
            (summary,) = self.feed.visits(CAMERA)["items"]
            visit = (await api.get(f"visits/{summary['visit_id']}")).json()
            counts = (await api.get("health")).json()["cameras"][CAMERA]["counts"]
            self.assertGreater(counts["motion_windows"], 0)
            for key in (
                "person_frames",
                "face_eligible",
                "face_queued",
                "face_aligned",
                "face_requests",
                "face_views",
                "face_no_face",
                "face_identified",
            ):
                self.assertGreater(counts[key], 0, key)
            self.assertNotIn(str(PERSON), str(counts))
            self.assertFalse(visit["delivery_authorized"])
            self.assertFalse(visit["clips"] or visit["face_evidence"])
            self.assertFalse(list(self.media.rglob("*.blob")))
            decisions = [o for o in visit["observations"] if o["decision"]]
            poor, match = decisions[:2]
            self.assertEqual(poor["decision"]["outcome"], "no_face")
            self.assertNotIn("person_id", poor["decision"])
            self.assertEqual(match["decision"]["outcome"], "identified")
            self.assertEqual(match["decision"]["person_id"], str(PERSON))
            self.assertEqual(match["member_id"], poor["member_id"])
            self.assertEqual(match["segment"], poor["segment"])
            self.assertGreater(match["sequence"], poor["sequence"])
            self.assertTrue(all(o["label"] == "person" for o in decisions))
            self.assertNotIn("unmatched", str(decisions))
            for header, pixels in peer.requests:
                self.assertEqual(header["run_id"], visit["run_id"])
                self.assertEqual(header["camera"], CAMERA)
                self.assertLessEqual(len(header["views"]), 3)
                self.assertLess(len(pixels), WIDTH * HEIGHT * 3)
                # Cyan appears only in the main-stream head. A resized
                # preview, stale blank or unrelated crop cannot satisfy this.
                self.assertTrue(
                    any(
                        r < 50 and g > 200 and b > 200
                        for r, g, b in zip(
                            pixels[::3], pixels[1::3], pixels[2::3], strict=True
                        )
                    )
                )

    def test_no_implicit_or_competing_lease(self):
        self.publish(0)
        with self.assertRaises(RevisionConflict):
            VisitStore(self.db, CAMERA, 1, inventory=self.inventory)
        with self.assertRaises(ValueError):
            application(self.supervisor(), READ, REVIEW)
        with self.assertRaises(ValueError):
            pilot_application(self.supervisor(), READ, ERASE)

        async def run():
            for changes in (
                {"revision": 2},
                {"entity": "camera.peer"},
                {"catalog": uuid4().hex},
            ):
                with self.assertRaises(RevisionConflict):
                    async with self.start(**changes):
                        self.fail("approval did not match")
            with self.lock.open() as burst:
                fcntl.flock(burst, fcntl.LOCK_EX)
                with self.assertRaises(BlockingIOError):
                    async with self.start():
                        self.fail("legacy still capturing")
            self.guard.close()
            with self.assertRaises(RevisionConflict):
                async with self.start():
                    self.fail("missing guard")

        asyncio.run(run())

    def test_pause_and_legacy_do_not_start_readers(self):
        self.camera.enabled = False
        self.publish(0)

        async def run():
            async with self.start() as paused:
                self.assertEqual((await paused.checked_health())["paused"], [CAMERA])
                self.assertFalse(paused.cameras)
                self.assertNotIn(
                    "/v1/visits/{visit_id}/reviews",
                    pilot_application(paused, READ, None).openapi()["paths"],
                )
                self.assertFalse((self.root / "legacy.sock").exists())
            self.camera.enabled = True
            self.camera.masks.clear()
            self.inventory.sources[0].masks.clear()
            self.draft.owner = "legacy"
            with self.assertRaisesRegex(SettingsError, "switchback"):
                self.publish(1)
            self.draft.owner = "pilot"
            self.publish(1)
            self.draft.owner = "legacy"
            self.publish(2)
            async with self.start() as legacy:
                self.assertFalse(legacy.cameras)
                self.assertIsNone(legacy.pool)
                ticket = await self.ticket()
                self.assertEqual(ticket[0], self.instance)
                self.camera.enabled = False
                self.publish(3)
                self.assertFalse(await self.ticket())

        asyncio.run(run())

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1", "loopback RTSP"
    )
    def test_restart_revision_and_guard_loss(self):
        from test_stream_source import feed

        self.camera.capture.pre_roll_s = 0
        self.publish(0)

        async def run():
            async with feed(self.root / "low_feed", 96):
                async with self.start() as first:
                    with self.assertRaisesRegex(RuntimeError, "already running"):
                        async with self.start():
                            self.fail("duplicate supervisor")
                    store = first.cameras[CAMERA].store
                    self.assertFalse(
                        (await first.checked_health())["cameras"][CAMERA][
                            "delivery_authorized"
                        ]
                    )
                    await until(lambda: self.feed.visits(CAMERA)["items"], 8)
                    visit = self.feed.visits(CAMERA)["items"][0]["visit_id"]
                async with self.start() as second:
                    old = self.feed.detail(visit)
                    self.assertFalse(old["delivery_authorized"])
                    self.assertEqual(old["run_id"], store.run_id)
                    self.assertNotEqual(old["run_id"], second.pilot.run_id)
                    self.assertIsNone(old["notice"])
                    self.publish(1)
                    with self.assertRaises(RevisionConflict):
                        second.cameras[CAMERA].store.tick()
                    health = await second.checked_health()
                    self.assertNotIn("delivery_authorized", health["cameras"][CAMERA])
                    self.assertTrue(second.stopping.is_set())
                async with self.start() as third:
                    self.guard.close()
                    self.assertEqual(
                        (await third.checked_health())["status"], "stopped"
                    )
                    with self.assertRaises(RevisionConflict):
                        third.cameras[CAMERA].store.tick()

        with patch("haven_camera.shadow.CpuDetector", Detector):
            asyncio.run(run())

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_MODEL")
        and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
        "pinned SSD and loopback RTSP",
    )
    def test_pause_discards_queued_matching_and_recording(self):
        self.generated(pause=True)

    @unittest.skipUnless(
        os.getenv("HAVEN_CAMERA_TEST_MODEL")
        and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
        "pinned SSD and loopback RTSP",
    )
    def test_generated_visit_review_switchback_and_erase(self):
        self.generated(pause=False)

    def generated(self, *, pause):
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.draft.delivery = "agent"
        self.camera.detector.motion = False
        self.camera.capture.pre_roll_s = 8
        self.camera.recognition = Recognition(
            enabled=True, sub=[WIDTH, HEIGHT], main=[WIDTH, HEIGHT]
        )
        self.camera.media = Media(save_clips=True, save_stills=True)
        self.inventory.sources[0].allow_stills = self.inventory.sources[
            0
        ].allow_clips = True
        # This synthetic source has no privacy exclusions. A masked source
        # cannot switch to unmasked HA capture (see ApprovalTests).
        self.camera.masks.clear()
        self.inventory.sources[0].masks.clear()
        self.publish(0)
        asyncio.run(self.exercise(pause))

    async def exercise(self, pause):
        peer = Peer(self.root)
        if pause:
            peer.resume.clear()
        peer.replies = [{"result": dict(MISS, box=(11, 16, 32, 39))}] * 32
        blank = sequence([None] * FPS)
        frames = blank * 3 + sequence([244] * (FPS * 3)) + blank * 13
        async with (
            await peer.start(),
            self.paired_feeds(frames, frames) as (low, high),
            self.start() as server,
            self.api(server) as api,
        ):
            await until(lambda: self.feed.visits(CAMERA)["items"], 10)
            (row,) = self.feed.visits(CAMERA)["items"]
            key = row["visit_id"]
            if pause:
                await asyncio.wait_for(peer.started.wait(), 6)
                self.camera.enabled = False
                self.draft.delivery = "dry_run"
                self.publish(1)
                peer.resume.set()
                await asyncio.wait_for(server.stopping.wait(), 2)
                await asyncio.gather(*server.cameras[CAMERA].tasks)
                self.assertFalse(
                    self.db.execute("SELECT 1 FROM camera_visit_faces").fetchone()
                )
                self.assertFalse(
                    self.db.execute("SELECT 1 FROM camera_evidence").fetchone()
                )
                self.assertFalse(list(self.media.rglob("*.blob")))
                self.assertIsNone(self.feed.detail(key)["notice"])
                return
            await until(lambda: self.feed.detail(key)["state"] == "closed", 16)
            path = f"visits/{key}"
            visit = (await api.get(path)).json()
            health = (await api.get("health")).json()
            self.assertEqual(health["status"], "ok", health)
            worker = health["cameras"][CAMERA]
            self.assertEqual(worker["status"], "running")
            self.assertEqual(len(low), 1)
            self.assertEqual(len(high), 1)
            self.assertEqual(visit["mode"], health["mode"])
            self.assertEqual(visit["config_revision"], health["revision"])
            for field in ("producer", "delivery_authorized", "run_id"):
                self.assertEqual(visit[field], worker[field])
            self.assertTrue(visit["delivery_authorized"])
            self.assertTrue(visit["notice"])
            self.assertTrue(peer.requests)
            self.assertEqual({h["run_id"] for h, _ in peer.requests}, {visit["run_id"]})
            self.assertTrue(visit["clips"])
            self.assertEqual(len(visit["face_evidence"]), 2)
            self.assertIn(visit["notice"], (await api.get("changes")).json()["items"])
            params = {"camera": CAMERA, "revision": visit["revision"]}
            reviews = path + "/reviews"
            self.assertEqual((await api.get(reviews, params=params)).status_code, 401)
            (offer,) = (
                await api.get(reviews, params=params, headers=auth(REVIEW))
            ).json()
            person = str(uuid4())
            command = {
                "camera": CAMERA,
                "expected_revision": 0,
                "request_id": str(uuid4()),
                "action": "label",
                "person_id": person,
                "evidence_id": offer["proof"],
            }
            response = await api.post(
                reviews + "/" + offer["evidence_id"], headers=auth(REVIEW), json=command
            )
            self.assertEqual(response.status_code, 200)
        self.draft.owner, self.draft.delivery = "legacy", "dry_run"
        self.publish(1)
        async with self.start() as legacy, self.api(legacy) as api:
            self.assertFalse((await api.get("health")).json()["cameras"])
            self.assertTrue(await self.ticket())
            corrected = (await api.get(path)).json()
            self.assertIn(person, str(corrected))
            self.assertEqual(corrected["run_id"], visit["run_id"])
            self.assertIsNone(corrected["notice"])
            response = await api.post(
                "erase-profile", headers=auth(ERASE), json={"person_id": person}
            )
            self.assertEqual(response.json(), {"erased": person})
            erased = (await api.get(path)).json()
            self.assertNotIn(person, str(erased))
            self.assertFalse(erased["clips"] or erased["face_evidence"])
            self.assertFalse(list(self.media.rglob("*.blob")))
