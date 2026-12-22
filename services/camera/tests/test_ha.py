"""Synthetic agent reports through the private supervisor, with no camera attached."""

import asyncio
import json
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from test_settings import ROOT
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, Detector, auth, config, until

from haven_camera.ha import CAPACITY, EXPIRE, HAInbox, Report
from haven_camera.settings import Camera, Settings, redacted_template, resolve
from haven_camera.settings_io import SettingsError, load
from haven_camera.visit_feed import VisitFeed, utcnow

if EXTRAS:
    import httpx

    from haven_camera.service import application
    from haven_camera.shadow import Shadow

TOKEN = "H" * 48
CAMERA = "demo_entry"
PATH = "/v1/ha/" + CAMERA
KEY = "001700000000.003400"
DRAFT = ROOT / "fixtures/shadow-ha.yaml"


def message(source=None, state="on", key=KEY):
    now = utcnow().isoformat()
    payload = {
        "schema_version": 1,
        "sent_at": now,
        "inputs": [dict(item.model_dump(), status="available") for item in BINDINGS],
    }
    if source:
        payload["event"] = {
            "source": source,
            "observed_at": now,
            "source_event_id": key,
            "state": state,
        }
    return payload


BINDINGS = load(Settings, DRAFT).cameras[0].ha_inputs


class InputTests(unittest.TestCase):
    def test_logical_bindings_only(self):
        draft = load(Settings, DRAFT)
        resolve(draft, config()[1])
        self.assertNotIn("ha_inputs", redacted_template(draft)["cameras"][0])
        camera = draft.cameras[0].model_dump()
        for bad in (
            {"id": "walk", "label": "animal"},
            {"id": "other", "label": "main"},
            {"id": "other", "label": "unknown"},
            {"id": "other", "label": "person", "entity": "binary_sensor.any"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                Camera(**(camera | {"ha_inputs": camera["ha_inputs"] + [bad]}))

    def test_no_heartbeat_activity_expiration_and_bounded_input(self):
        inbox = HAInbox(BINDINGS)
        report = Report.model_validate_json

        first = report(json.dumps(message()))
        self.assertTrue(inbox.accept(first, 1))
        self.assertFalse(inbox.pending)
        with self.assertRaises(ValueError):
            inbox.accept(first, 1)
        for index in range(CAPACITY + 1):
            item = report(json.dumps(message("drive", key=str(index))))
            self.assertEqual(inbox.accept(item, 1), index < CAPACITY)
        self.assertEqual(inbox.dropped, 1)
        self.assertEqual(len(inbox.pending), CAPACITY)
        for offset, status in ((0, "available"), (EXPIRE.seconds, "disconnected")):
            now = inbox.last_report + timedelta(seconds=offset)
            self.assertEqual(
                {i["status"] for i in inbox.health(now)["inputs"]}, {status}
            )
        writer = Mock()
        with patch("haven_camera.ha.utcnow", return_value=now):
            asyncio.run(inbox.drain(writer))
        self.assertEqual(inbox.dropped, 9)
        writer.signal.assert_not_called()


@unittest.skipUnless(EXTRAS, "requires api, test, detection, video")
class SensorTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.draft = load(Settings, DRAFT)
        self.inventory = config()[1]

    def test_no_restore_of_removed_sensor(self):
        self.publish(0)
        self.store.mark_good(1)
        self.draft.cameras[0].ha_inputs.pop()
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})

    def test_without_video(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("haven_camera.shadow.CpuDetector", Detector),
        ):
            asyncio.run(self.rehearse(Path(tmp)))

    def test_sensor_only_without_a_model_or_video_producer(self):
        self.draft.cameras[0].source.adapter = self.inventory.sources[0].adapter = "ha"
        camera = self.draft.cameras[0].model_dump(exclude_unset=True)
        del camera["detector"]
        self.draft.cameras[0] = Camera(**camera)
        self.assertFalse(resolve(self.draft, self.inventory)[CAMERA].objects)
        with tempfile.TemporaryDirectory() as tmp:
            asyncio.run(self.sensors(Path(tmp)))

    async def sensors(self, root):
        shadow = Shadow(self.dsn, self.draft, self.inventory, root)
        client = Mock()
        client.is_connected.return_value = False
        feed = VisitFeed(self.db)
        async with shadow.supervise(root, root, client):
            self.assertIsNone(shadow.pool)
            self.assertFalse(shadow.sources)
            worker = shadow.cameras[CAMERA]
            self.assertEqual(shadow.health()["backend"], "sensor_only")
            self.assertEqual(worker.status, "sensor_only")
            data = message("drive")
            data["inputs"][0]["status"] = "unavailable"
            report = Report.model_validate_json(json.dumps(data))
            worker.ha.accept(report, worker.epoch)
            await until(lambda: feed.visits(CAMERA)["items"])
            (visit,) = feed.visits(CAMERA)["items"]
            (observation,) = feed.detail(visit["visit_id"])["observations"]
            self.assertEqual(observation["label"], "vehicle")
            self.assertIsNone(observation["box"])
            await until(lambda: feed.visits(CAMERA)["items"][0]["state"] == "settling")
        self.assertFalse(shadow.failure)

    async def rehearse(self, root):
        shadow = Shadow(self.dsn, self.draft, self.inventory, root)
        client = Mock()
        client.is_connected.return_value = False
        feed = VisitFeed(self.db)
        for token in (READ, MIRROR, "weak"):
            with self.assertRaises(ValueError):
                application(shadow, READ, MIRROR, token)
        async with (
            shadow.supervise(root, root, client),
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=application(shadow, READ, MIRROR, TOKEN)
                ),
                base_url="http://test",
            ) as api,
        ):
            worker = shadow.cameras[CAMERA]
            for headers in ({}, auth(READ), auth(MIRROR)):
                self.assertEqual(
                    (await api.post(PATH, headers=headers)).status_code, 401
                )
            api.headers.update(auth(TOKEN))
            self.assertEqual((await api.get("/v1/health")).status_code, 401)
            self.assertEqual(
                (await api.post("/v1/legacy/entry_burst/begin")).status_code, 401
            )
            self.assertEqual((await api.post("/v1/ha/other")).status_code, 404)
            self.assertEqual(
                (await api.post(PATH, content=bytes(8193))).status_code, 400
            )
            stale = (utcnow() - timedelta(seconds=10)).isoformat()
            bad = message("walk")
            bad["event"]["observed_at"] = stale
            disabled = message("walk")
            disabled["inputs"][2]["status"] = "disabled"
            wrong = message("walk")
            wrong["inputs"][2]["label"] = "animal"
            for item in (
                bad,
                disabled,
                wrong,
                message("walk", "off"),
                message("primary"),
                message("bell"),
                message("not_bound"),
                message("walk", key="bad\nkey"),
                message() | {"inputs": []},
                message() | {"secret": "sensitive"},
            ):
                result = await api.post(PATH, json=item)
                self.assertEqual(result.status_code, 400)
                self.assertNotIn("sensitive", result.text)

            async def submit(*args):
                result = await api.post(PATH, json=message(*args))
                self.assertEqual(result.status_code, 202)

            await submit()
            self.assertFalse(feed.visits(CAMERA)["items"])
            for source in ("general", "walk", "drive", "pet", "walk", "gate"):
                await submit(source)
            await submit("gate", "off", "close")
            await submit("bell", "ring")
            await until(lambda: len(feed.changes()["items"]) == 7)
            (visit,) = feed.visits(CAMERA)["items"]
            observations = feed.detail(visit["visit_id"])["observations"]
            self.assertEqual(
                [(o["label"], o["ha_state"]) for o in observations],
                [
                    ("motion", "on"),
                    ("person", "on"),
                    ("vehicle", "on"),
                    ("animal", "on"),
                    ("contact", "on"),
                    ("contact", "off"),
                    ("doorbell", "ring"),
                ],
            )
            self.assertTrue(
                all(
                    o["kind"] == "ha"
                    and o["box"] is None
                    and o["score"] is None
                    and o["decision"] is None
                    and o["observed_at"] <= o["received_at"]
                    for o in observations
                )
            )
            self.assertEqual(sum(o["source_event_id"] == KEY for o in observations), 6)
            self.assertNotIn(KEY, str(shadow.health()))
            self.assertEqual(worker.status, "waiting")
            self.assertFalse(worker.source.counts)
            self.assertFalse(shadow.pool._cpu.calls)
            client.publish.assert_not_called()
            # A disconnect changes health only. Legacy activity still has no class.
            lost = message()
            for binding in lost["inputs"]:
                binding["status"] = "disconnected"
            self.assertEqual((await api.post(PATH, json=lost)).status_code, 202)
            self.assertEqual(
                worker.ha.health(utcnow())["inputs"][0]["status"], "disconnected"
            )
            ticket = worker.source.begin()
            self.assertTrue(worker.source.finish(ticket, "no_frames"))
            self.assertEqual(len(feed.changes()["items"]), 7)
            shadow.stopping.set()
            self.assertEqual((await api.post(PATH, json=message())).status_code, 404)
