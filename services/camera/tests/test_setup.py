"""Exercise setup through the private HTTP surface with a disposable supervisor."""

import asyncio
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_ingest import generate
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, Detector, auth, config, until

from haven_camera.domain import Signal
from haven_camera.legacy import millis
from haven_camera.settings import (
    Binding,
    HAInput,
    Region,
    Spatial,
    Zone,
    redacted_template,
)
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

    def test_geometry_review_invalidates_burst_and_notice_but_not_host_masks(self):
        asyncio.run(self.geometry())

    async def geometry(self):
        async with self.start() as s, self.api(s) as api:
            row = (await api.get(PATH)).json()["cameras"][0]
            self.assertEqual(
                row["host_masks"], [self.inventory.sources[0].masks[0].polygon]
            )
            draft = row["draft"]
            geometry = draft["geometry"]
            self.assertFalse(geometry["masks"])
            zone = {
                "id": "path",
                "polygon": [[0.3, 0.2], [0.7, 0.2], [0.7, 0.8], [0.3, 0.8]],
            }
            line = {"id": "gate", "points": [[0.4, 0.1], [0.4, 0.9]]}
            mask = {"id": "window", "polygon": [[0.8, 0], [1, 0], [1, 1], [0.8, 1]]}
            geometry.update(zones=[zone], lines=[line], masks=[mask])
            body = dict(BASE, draft=draft, action="preview", name="boundary")
            for changes in (
                {"zones": [zone, zone]},
                {"lines": [line, line]},
                {"masks": [mask, mask]},
                {"masks": [dict(mask, polygon=[[0, 0], [1, 1], [0, 1], [1, 0]])]},
                {"zones": [dict(zone, polygon=[[0, 0], [1, 0], [2, 1]])]},
                {"lines": [dict(line, points=[[0.5, 0.5], [0.5, 0.5]])]},
                {"host_masks": []},
                {"projection": []},
            ):
                bad = body | {"draft": draft | {"geometry": geometry | changes}}
                result = await api.post(PATH, json=bad)
                self.assertEqual(result.status_code, 422, changes)
                self.assertNotIn("window", result.text)
            preview = (await api.post(PATH, json=body)).json()
            self.assertTrue(preview["mask_changed"])
            self.assertFalse(preview["may_uncover"])
            self.assertFalse(preview["keep_readers"])
            replay = preview["replay"]
            self.assertFalse(replay["before"]["facts"])
            self.assertEqual(replay["after"]["masked"], 9)
            events = replay["after"]["facts"]
            self.assertEqual(
                [e["kind"] for e in events], ["entry", "crossing", "stop", "exit"]
            )
            self.assertEqual(events[1]["direction"], "positive_to_negative")
            reverse = body | {"replay": {"reverse": True}}
            trial = (await api.post(PATH, json=reverse)).json()
            events = trial["replay"]["after"]["facts"]
            self.assertEqual(
                [e["kind"] for e in events], ["entry", "stop", "crossing", "exit"]
            )
            self.assertEqual(events[2]["direction"], "negative_to_positive")
            high = (
                await api.post(PATH, json=body | {"replay": {"offset": 0.15}})
            ).json()
            self.assertEqual(high["replay"]["before"]["masked"], 7)
            save = body | {"action": "publish", "review": preview["review"]}
            for change in (
                {"replay": {"reverse": True}},
                {"draft": draft | {"geometry": geometry | {"masks": []}}},
            ):
                self.assertEqual(
                    (await api.post(PATH, json=save | change)).status_code, 409
                )

            worker = s.cameras[KEY]
            ticket = worker.source.begin()
            feed = VisitFeed(self.db)
            visit = worker.store.signal(
                1, Signal("ha", "animal"), utcnow(), source="gate", producer="ha/v1"
            )
            self.assertIsNotNone(feed.detail(visit)["notice"])
            # Hold the worker at the publication boundary. A burst arriving
            # now can be taken by next(), but must never reach either scanner.
            publishing, release = threading.Event(), threading.Event()
            publish = s._publish_camera

            def delayed(*args):
                publishing.set()
                if not release.wait(5):
                    raise TimeoutError
                return publish(*args)

            with (
                patch.object(s, "_publish_camera", delayed),
                patch.object(worker, "process") as process,
            ):
                request = asyncio.create_task(api.post(PATH, json=save))
                try:
                    await until(publishing.is_set)
                    self.assertTrue(
                        worker.source.offer(ticket, millis(), 1, 1, bytes(3))
                    )
                    frame = worker.source._pending
                    self.assertTrue(worker.source.current(frame))
                    await asyncio.sleep(0)
                finally:
                    release.set()
                self.assertEqual((await request).status_code, 200)
                process.assert_not_called()
            self.assertFalse(worker.source.current(frame))
            self.assertFalse(s.cameras[KEY].source.current(frame))
            self.assertTrue(worker.retired)
            self.assertFalse(worker.source.accepts(ticket))
            self.assertFalse(
                s.cameras[KEY].source.offer(ticket, millis(), 1, 1, bytes(3))
            )
            self.assertIsNone(feed.detail(visit)["notice"])
            self.assertFalse(
                feed.publish_one(lambda *a, **k: self.fail("stale notice"))
            )
            self.assertEqual(len(s.cameras[KEY].config.masks), 2)
            self.assertTrue(s.cameras[KEY].store.spatial_config)
            self.assertNotIn("window", str(redacted_template(self.store.read(2))))
            original = (await api.get(PATH)).json()["cameras"][0]["draft"]["geometry"]
            self.assertEqual(original, geometry)

            # The current privacy choices survive restoring a previous profile.
            restore = dict(
                BASE, expected=2, action="preview", restore=1, name="restore"
            )
            comparison = (await api.post(PATH, json=restore)).json()
            self.assertFalse(comparison["mask_changed"])
            restore.update(action="publish", review=comparison["review"])
            self.assertEqual((await api.post(PATH, json=restore)).status_code, 200)
            self.assertEqual(self.store.read(3).cameras[0].masks[0].id, "window")

            body.update(expected=3)
            geometry["masks"] = []
            danger = (await api.post(PATH, json=body)).json()
            self.assertTrue(danger["may_uncover"])
            self.assertEqual(danger["replay"]["after"]["masked"], 0)
            self.assertEqual(self.store.status().active, 3)
        async with self.start() as s, self.api(s) as api:
            self.assertEqual(
                (await api.get(PATH)).json()["cameras"][0]["draft"]["geometry"],
                original,
            )

    def test_projected_plane_preserves_thresholds_and_source_exclusions(self):
        camera = self.draft.cameras[0]
        camera.spatial = Spatial(projection=[1, 0, 0, 0, 1, 0.3, 0, 0], stop_s=2)
        camera.zones = [
            Zone(
                id="gate",
                polygon=[[0.2, 0.7], [0.8, 0.7], [0.8, 0.9], [0.2, 0.9]],
                min_score=0.8,
            )
        ]
        camera.masks = [
            Region(polygon=[[0.45, 0.75], [0.55, 0.75], [0.55, 0.85], [0.45, 0.85]])
        ]
        asyncio.run(self.projected())

    async def projected(self):
        async with self.start() as s, self.api(s) as api:
            row = (await api.get(PATH)).json()["cameras"][0]
            self.assertTrue(row["projected"])
            draft = row["draft"]
            draft["geometry"]["masks"][0]["id"] = "corner"
            draft["geometry"]["zones"][0]["polygon"][0][0] = 0.25
            body = dict(BASE, draft=draft, action="preview", name="calibrated")
            preview = (await api.post(PATH, json=body)).json()
            self.assertFalse(preview["mask_changed"])
            self.assertTrue(preview["keep_readers"])
            self.assertEqual(preview["replay"]["after"]["masked"], 0)
            self.assertEqual(preview["replay"]["after"]["facts"][1]["threshold_s"], 2)
            body.update(action="publish", review=preview["review"])
            self.assertEqual((await api.post(PATH, json=body)).status_code, 200)
            camera = self.store.read(2).cameras[0]
            self.assertEqual(camera.spatial, self.draft.cameras[0].spatial)
            self.assertEqual(camera.zones[0].min_score, 0.8)
            self.assertEqual(camera.masks[0].id, "corner")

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
            ring = source.buffers["yard", "main"].ring
            await until(lambda: len(ring))
            body.update(expected=3, name="mask")
            draft["geometry"]["masks"] = [
                {"id": "window", "polygon": [[0, 0], [0.4, 0], [0.4, 0.4], [0, 0.4]]}
            ]
            trial = (await api.post(PATH, json=body)).json()
            self.assertFalse(trial["keep_readers"])
            result = await api.post(
                PATH, json=body | {"action": "publish", "review": trial["review"]}
            )
            self.assertEqual(result.status_code, 200)
            self.assertEqual(ring.size, 0)
            replacement = s.cameras["yard"].source
            self.assertIsNot(source, replacement)
            for key, buffer in replacement.buffers.items():
                self.assertEqual(buffer.stream.masks[0].id, "window")
                self.assertFalse(source.buffers[key].pending)
                self.assertEqual(source.buffers[key].counts["stopped"], 1)
            result = await api.post(
                PATH, json=dict(BASE, expected=4, camera="yard", action="pause")
            )
            self.assertEqual(result.status_code, 200)
            for buffer in replacement.buffers.values():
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
