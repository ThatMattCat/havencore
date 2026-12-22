"""Synthetic single-host pilot. No configured services or outbound recipients."""

import asyncio
import fcntl
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from test_face_replay import Peer
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, READ, Detector, auth, until
from test_stream_source import inputs, publisher

from haven_camera.pilot import Approval, Pilot
from haven_camera.settings import Media, Recognition, resolve
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitStore

if EXTRAS:
    import httpx
    from test_faces import MISS
    from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence

    from haven_camera.service import application, pilot_application
    from haven_camera.shadow import Shadow

CAMERA = "entry"
ENTITY = "camera.demo"
ERASE = "e" * 48
REVIEW = "v" * 48


class ApprovalTests(unittest.TestCase):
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
        self.guard = (self.root / "guard.lock").open("wb")
        self.addCleanup(self.guard.close)
        fcntl.flock(self.guard, fcntl.LOCK_EX)
        self.instance = uuid4().hex
        self.guard.write(
            f"{CAMERA} {ENTITY} {self.catalog} {hashlib.sha256(ERASE.encode()).hexdigest()} {self.instance}".encode()
        )
        self.guard.flush()
        self.lock = self.root / "capture.lock"
        self.lock.touch()
        self.client = Mock()
        self.client.is_connected.return_value = True
        self.client.publish.return_value.rc = 0
        self.client.publish.return_value.is_published.return_value = True
        self.feed = VisitFeed(self.db)

    def supervisor(self, **changes):
        fields = {
            "camera": CAMERA,
            "entity": ENTITY,
            "revision": self.store.status().active,
            "catalog": self.catalog,
        }
        pilot = Pilot(Approval(**(fields | changes)), self.root, ERASE)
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
        reader, writer = await asyncio.open_unix_connection(self.root / "legacy.sock")
        try:
            return (await reader.readline()).decode().split()
        finally:
            writer.close()

    def api(self, supervisor):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=pilot_application(supervisor, READ, REVIEW)
            ),
            base_url="http://test/v1/",
            headers=auth(READ),
        )


class PilotTests(PilotCase):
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
        ready = asyncio.Event()
        waiting = 0

        async def together():
            nonlocal waiting
            waiting += 1
            if waiting == 2:
                ready.set()
            await ready.wait()

        async with (
            await peer.start(),
            publisher(self.root / "low_feed", frames, fps=FPS, start=together) as low,
            publisher(self.root / "high_feed", frames, fps=FPS, start=together) as high,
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
