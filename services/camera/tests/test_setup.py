"""Exercise setup through the private HTTP surface with a disposable supervisor."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_ingest import generate
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, Detector, auth, config, until

from haven_camera.domain import Signal
from haven_camera.settings import Binding, HAInput
from haven_camera.settings_store import RevisionConflict
from haven_camera.visit_feed import VisitFeed, utcnow

if EXTRAS:
    import httpx

    from haven_camera.service import application
    from haven_camera.shadow import Shadow

TOKEN = "S" * 48
KEY = "demo_entry"
BASE = {"schema_version": 1, "camera": KEY, "expected": 1}
PATH = "/v1/setup"


@unittest.skipUnless(EXTRAS, "requires api, video, detection and test")
class SetupTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.draft, self.inventory = config()
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.client = Mock()
        self.client.is_connected.return_value = False
        stub = patch("haven_camera.shadow.CpuDetector", Detector)
        stub.start()
        self.addCleanup(stub.stop)

    def start(self):
        return Shadow(
            self.dsn, self.draft, self.inventory, self.root, managed=True
        ).supervise(self.root, self.root, self.client)

    def api(self, s, token=TOKEN):
        return httpx.AsyncClient(
            transport=httpx.ASGITransport(
                app=application(s, READ, MIRROR, setup_token=token)
            ),
            base_url="http://test",
            headers=auth(TOKEN),
        )

    def test_credential_isolation_preview_and_single_publish(self):
        self.inventory.sources[0].microphone = "private_mic"
        self.inventory.sources[0].sounds = ["knock", "impact"]
        self.inventory.sources[0].ha_inputs = [
            HAInput(id="low", label="sub"),
            HAInput(id="high", label="main"),
            HAInput(id="bell", label="doorbell"),
        ]
        asyncio.run(self.edit())

    async def edit(self):
        async with self.start() as s, self.api(s, None) as disabled, self.api(s) as api:
            self.assertEqual((await disabled.get(PATH)).status_code, 404)
            with self.assertRaises(ValueError):
                self.api(s, READ)
            for token in (READ, MIRROR):
                self.assertEqual(
                    (await api.get(PATH, headers=auth(token))).status_code, 401
                )
            response = await api.get(PATH)
            self.assertEqual(response.headers["cache-control"], "no-store")
            for forbidden in ("entry_burst", "private_mic", "polygon", TOKEN):
                self.assertNotIn(forbidden, response.text)
            draft = response.json()["cameras"][0]["draft"]
            draft.update(
                profile="driveway",
                min_score=0.8,
                capture={"pre_roll_s": 0},
                save_profile="daylight",
                max_bytes=1048576,
                ha_inputs=[
                    {"id": "high", "label": "sub"},
                    {"id": "low", "label": "main"},
                ],
            )
            body = dict(BASE, action="preview", draft=draft, name="trial")
            for change in (
                {"sounds": ["bark"]},
                {"listen": True},
                {"capture": {"detect_fps": 31}},
                {"max_bytes": 1 << 39},
                {"profile": "unknown"},
                {"save_profile": "entry"},
                {"ha_inputs": [{"id": "bell", "label": "main"}]},
                {"source": {"ref": "untrusted"}},
            ):
                result = await api.post(PATH, json=body | {"draft": draft | change})
                self.assertEqual(result.status_code, 422, change)
                self.assertNotIn("untrusted", result.text)
            source = s.cameras[KEY].source
            preview = (await api.post(PATH, json=body)).json()
            self.assertTrue(preview["keep_readers"])
            self.assertEqual(preview["after"]["origins"]["min_score"], "profile")
            self.assertEqual(preview["after"]["post_roll_s"], 12)
            self.assertEqual(preview["after"]["max_bytes"], 1048576)
            self.assertNotEqual(preview["examples"], preview["previous_examples"])
            self.assertEqual(self.store.status().active, 1)
            save = body | {"action": "publish", "review": preview["review"]}
            altered = await api.post(PATH, json=save | {"name": "changed"})
            self.assertEqual(altered.status_code, 409)
            with patch.object(s, "_worker", side_effect=ValueError):
                self.assertEqual((await api.post(PATH, json=save)).status_code, 422)
            self.assertEqual(self.store.status().active, 1)
            results = await asyncio.gather(
                *(api.post(PATH, json=save) for _ in range(2))
            )
            self.assertEqual(sorted(r.status_code for r in results), [200, 409])
            self.assertIs(source, s.cameras[KEY].source)
            self.assertEqual(s.cameras[KEY].config.min_score, 0.8)
            self.assertEqual(s.cameras[KEY].ha.labels, {"high": "sub", "low": "main"})
            self.assertEqual(s.cameras[KEY].ha.inlet["high"], "main")
            self.assertFalse(self.store.read(2).cameras[0].capture.model_fields_set)
            restore = dict(BASE, expected=2, action="preview", restore=1, name="back")
            comparison = (await api.post(PATH, json=restore)).json()
            self.assertEqual(comparison["after"]["profile"], "panoramic_yard")
            result = await api.post(
                PATH,
                json=restore | {"action": "publish", "review": comparison["review"]},
            )
            self.assertEqual(result.json()["revision"], 3)
            self.assertEqual(self.store.read(3).cameras[0].profile, "panoramic_yard")
            self.assertEqual(
                self.db.execute(
                    "SELECT restored_from FROM camera_settings_revisions WHERE revision=3"
                ).fetchone(),
                (1,),
            )
            self.assertEqual(len(self.store.read(3).profiles), 1)

    def test_pause_is_local_and_survives_restart(self):
        self.inventory.sources.append(
            Binding(camera="peer", ref="peer_burst", adapter="legacy")
        )
        camera = self.draft.cameras[0].model_copy(deep=True)
        camera.id, camera.source.ref = "peer", "peer_burst"
        self.draft.cameras.append(camera)
        asyncio.run(self.pause())

    async def pause(self):
        async with self.start() as s, self.api(s) as api:
            peer = s.cameras["peer"]
            first = s.cameras[KEY]
            feed = VisitFeed(self.db)
            visit = peer.store.signal(
                1, Signal("ha", "person"), utcnow(), source="gate", producer="ha/v1"
            )
            stopped = first.store.signal(
                1, Signal("ha", "animal"), utcnow(), source="gate", producer="ha/v1"
            )
            ticket = first.source.begin()
            result = await api.post(PATH, json=dict(BASE, action="pause"))
            self.assertEqual(result.json()["revision"], 2)
            self.assertIsNotNone(feed.detail(visit)["notice"])
            self.assertIsNone(feed.detail(stopped)["notice"])
            self.assertTrue(feed.publish_one(lambda *args, **kwargs: True))
            self.assertFalse(first.source.accepts(ticket))
            self.assertTrue(first.store.db.closed)
            self.assertNotIn(KEY, s.cameras)
            self.assertIs(peer, s.cameras["peer"])
            self.assertIsNotNone(peer.source.begin())
            await asyncio.to_thread(peer.store.tick)
            self.assertFalse(s.failure)
            restore = dict(BASE, expected=2, action="preview", restore=1, name="back")
            self.assertIsNone((await api.post(PATH, json=restore)).json()["review"])
            result = await api.post(
                PATH, json=dict(BASE, camera="peer", expected=2, action="pause")
            )
            self.assertEqual(result.json()["revision"], 3)
        async with self.start() as s, self.api(s) as api:
            self.assertFalse(s.cameras)
            draft = (await api.get(PATH)).json()["cameras"][0]["draft"]
            body = dict(BASE, expected=3, action="preview", draft=draft, name="resume")
            review = (await api.post(PATH, json=body)).json()["review"]
            result = await api.post(
                PATH, json=body | {"action": "publish", "review": review}
            )
            self.assertEqual(result.json()["revision"], 4)
            self.assertEqual(list(s.cameras), [KEY])
        self.draft.cameras[0].profile = "driveway"
        with self.assertRaises(RevisionConflict):
            async with self.start():
                self.fail("mismatched operator seed")

    def test_add_local_files_probe_both_roles_stop_and_clear(self):
        self.inventory.sources.append(
            Binding(camera="yard", ref="private", adapter="fixture", main_stream=True)
        )
        generate(self.root / "private.sub.mkv", [(64, range(12))])
        asyncio.run(self.local())

    async def local(self):
        async with self.start() as s, self.api(s) as api:
            draft = (await api.get(PATH)).json()["cameras"][1]["draft"]
            draft.update(reverse_streams=True, capture={"pre_roll_s": 1})
            body = dict(
                BASE, camera="yard", draft=draft, action="preview", name="paired"
            )
            review = (await api.post(PATH, json=body)).json()["review"]
            save = body | {"action": "publish", "review": review}
            self.assertEqual((await api.post(PATH, json=save)).status_code, 422)
            self.assertEqual(s.revision, 1)
            generate(self.root / "private.main.mkv", [(96, range(12))])
            for role, width in (("main", 64), ("sub", 96)):
                result = await api.post(
                    PATH, json=body | {"action": "test", "role": role}
                )
                self.assertEqual(result.json()["width"], width)
                self.assertNotIn("private", result.text)
            self.assertEqual((await api.post(PATH, json=save)).status_code, 200)
            worker = s.cameras["yard"]
            await until(
                lambda: worker.source.buffers["yard", "main"].counts["received"]
            )
            source = worker.source
            body.update(expected=2, name="threshold")
            draft["min_score"] = 0.61
            preview = (await api.post(PATH, json=body)).json()
            self.assertTrue(preview["keep_readers"])
            result = await api.post(
                PATH, json=body | {"action": "publish", "review": preview["review"]}
            )
            self.assertEqual(result.status_code, 200)
            self.assertIs(source, s.cameras["yard"].source)
            self.assertEqual(source.buffers["yard", "main"].counts["opens"], 1)
            result = await api.post(
                PATH, json=dict(BASE, expected=3, camera="yard", action="pause")
            )
            self.assertEqual(result.status_code, 200)
            for buffer in worker.source.buffers.values():
                self.assertFalse(buffer.pending)
                self.assertEqual(buffer.counts["stopped"], 1)

    @unittest.skipUnless(
        os.environ.get("HAVEN_CAMERA_TEST_YAMNET"), "requires pinned sound model"
    )
    def test_select_sound_then_pause_discards_pending_work(self):
        from synthetic_sound import generate as tone

        self.inventory.sources[0].microphone = "sample"
        self.inventory.sources[0].sounds = ["alarm", "impact"]
        tone(str(self.root / "sample.audio.mkv"))
        asyncio.run(self.sound())

    async def sound(self):
        async with self.start() as s, self.api(s) as api:
            draft = (await api.get(PATH)).json()["cameras"][0]["draft"]
            draft.update(listen=True, sounds=["alarm"])
            body = dict(BASE, action="preview", draft=draft, name="listen")
            review = (await api.post(PATH, json=body)).json()["review"]
            save = body | {"action": "publish", "review": review}
            self.assertEqual((await api.post(PATH, json=save)).status_code, 422)
            self.assertEqual(s.cameras[KEY].microphone.status, "off")
            (self.root / "yamnet.onnx").symlink_to(
                os.environ["HAVEN_CAMERA_TEST_YAMNET"]
            )
            self.assertEqual((await api.post(PATH, json=save)).status_code, 200)
            microphone = s.cameras[KEY].microphone
            await until(lambda: microphone.windows)
            self.assertEqual(microphone.audio.classes, ["alarm"])
            self.assertEqual(
                (
                    await api.post(PATH, json=dict(BASE, expected=2, action="pause"))
                ).status_code,
                200,
            )
            self.assertIsNone(microphone.process)
            self.assertFalse(microphone.pending)
            self.assertEqual(microphone.status, "stopped")
