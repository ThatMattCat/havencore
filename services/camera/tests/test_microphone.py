"""Isolated audio inlet and shadow writer. All waveforms are generated here."""

import asyncio
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import Mock, patch

from test_settings import ROOT
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, Detector, until
from test_sound import YAMNET

from haven_camera.domain import Signal
from haven_camera.legacy import millis
from haven_camera.microphone import Microphone, Window
from haven_camera.settings import Audio, Inventory, Settings, redacted_template, resolve
from haven_camera.settings_io import SettingsError, load
from haven_camera.visit_feed import Notice, VisitFeed, utcnow

if EXTRAS:
    from synthetic_sound import generate
    from test_ingest import generate as video

    from haven_camera.shadow import Shadow

CAMERA = "demo_entry"


def config():
    return (
        load(Settings, ROOT / "fixtures/shadow-sound.yaml"),
        load(Inventory, ROOT / "fixtures/sound-inventory.yaml"),
    )


class InputTests(unittest.TestCase):
    def test_local_binding_and_selection_required(self):
        draft, inventory = config()
        self.assertFalse(resolve(draft, inventory)[CAMERA].objects)
        exported = redacted_template(draft)["cameras"][0]["audio"]
        self.assertFalse(exported["enabled"])
        self.assertNotIn("microphone", exported)
        for changes in (
            {"microphone": None},
            {"microphone": "other"},
            {"classes": []},
            {"classes": ["alarm", "alarm"]},
        ):
            draft, inventory = config()
            draft.cameras[0].audio = draft.cameras[0].audio.model_copy(update=changes)
            with self.assertRaises(SettingsError):
                resolve(draft, inventory)
        draft, inventory = config()
        inventory.sources[0].sounds = ["knock"]
        with self.assertRaises(SettingsError):
            resolve(draft, inventory)
        with self.assertRaises(ValueError):
            Inventory(
                schema_version=1,
                sources=inventory.sources
                + [
                    inventory.sources[0].model_copy(
                        update={"camera": "other", "ref": "other"}
                    )
                ],
            )
        for fields in (
            {"classes": ["speech"]},
            {"microphone": "../private"},
            {"enabled": 1},
            {"duration_ms": 0},
            {"persistence": 0},
            {"cooldown_s": 0},
            {"min_score": float("nan")},
            {"rise_db": -1},
            {"loud_hours_utc": [24]},
        ):
            with self.assertRaises(ValueError):
                Audio(**fields)

    def test_reject_payload_wrong_class_and_stale_windows(self):
        mic = Microphone(config()[0].cameras[0].audio)
        with self.assertRaises(ValueError):
            Window(end_ms=millis(), flag="clear", scores={}, samples=[0])
        for flag, label, age in (
            ("echo", "knock", 0),
            ("clear", "bark", 0),
            ("clear", "alarm", 2000),
        ):
            with self.assertRaises(ValueError):
                mic._accept(
                    Window(end_ms=millis() - age, flag=flag, scores={label: 0.9}), 1
                )
        self.assertFalse(mic.pending)

    def test_expiry_loud_hours_and_stop(self):
        at = utcnow().replace(hour=12, minute=30)
        window = Window(end_ms=millis(), flag="clear", scores={"loud_change": 0.7})
        mic = Microphone(
            Audio(
                enabled=True,
                microphone="test",
                classes=["loud_change"],
                loud_hours_utc=[23],
            )
        )
        with patch("haven_camera.microphone.utcnow", return_value=at):
            mic._accept(window, 1)
        self.assertFalse(mic.pending)
        with patch("haven_camera.microphone.utcnow", return_value=at.replace(hour=23)):
            for _ in range(17):
                mic._accept(window, 1)
        self.assertEqual((len(mic.pending), mic.dropped), (16, 1))
        writer = Mock()
        with patch(
            "haven_camera.microphone.utcnow", return_value=at + timedelta(days=1)
        ):
            asyncio.run(mic.drain(writer))
        self.assertEqual(mic.dropped, 9)
        mic.stop()
        self.assertFalse(mic.pending)
        with self.assertRaises(ValueError):
            mic._accept(window, 1)
        asyncio.run(mic.drain(writer))
        writer.signal.assert_not_called()


@unittest.skipUnless(EXTRAS, "requires api, detection, video and test extras")
class MicrophoneTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.draft, self.inventory = config()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "entry_mic.audio.mkv"
        self.client = Mock()
        self.client.is_connected.return_value = False

    def start(self):
        shadow = Shadow(self.dsn, self.draft, self.inventory, self.root / "media")
        (self.root / "media").mkdir(mode=0o700, exist_ok=True)
        return shadow.supervise(self.root, self.root, self.client)

    def test_opt_out_opens_nothing_and_restore_cannot_rebind(self):
        self.publish(0)
        self.store.mark_good(1)
        self.draft.cameras[0].audio.microphone = "replacement"
        self.inventory.sources[0].microphone = "replacement"
        self.publish(1)
        self.inventory.sources[0].microphone = "entry_mic"
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})
        self.draft = self.store.read(1)
        self.draft.cameras[0].audio.enabled = False
        self.publish(2)
        with patch("haven_camera.microphone.worker") as worker:
            asyncio.run(self.disabled())
            worker.assert_not_called()

    async def disabled(self):
        async with self.start() as shadow:
            await asyncio.sleep(0.05)
            self.assertEqual(
                shadow.health()["cameras"][CAMERA]["audio"]["status"], "off"
            )
            store = shadow.cameras[CAMERA].store
            with self.assertRaisesRegex(ValueError, "sound unavailable"):
                store.signal(
                    1,
                    Signal("sound", "alarm", 0.8),
                    utcnow(),
                    source="entry_mic",
                    producer="test",
                )

    def test_bad_model_degrades_audio_without_stopping_camera(self):
        self.source.touch()
        (self.root / "yamnet.onnx").write_bytes(b"wrong")
        asyncio.run(self.degraded())

    def test_restore_cannot_widen_loud_change_hours(self):
        audio = self.draft.cameras[0].audio
        audio.classes = ["loud_change"]
        self.publish(0)
        self.store.mark_good(1)
        audio.loud_hours_utc = [22, 23]
        self.publish(1)
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(2, self.inventory, {})

    async def degraded(self):
        async with self.start() as shadow:
            mic = shadow.cameras[CAMERA].microphone
            await until(lambda: mic.status == "unavailable")
            self.assertFalse(shadow.stopping.is_set())
            self.assertFalse(mic.pending)
            self.assertFalse(VisitFeed(self.db).visits(CAMERA)["items"])

    @unittest.skipUnless(YAMNET, "set HAVEN_CAMERA_TEST_YAMNET")
    def test_generated_stereo_matroska_to_private_sound_only_visit(self):
        (self.root / "yamnet.onnx").symlink_to(YAMNET)
        generate(str(self.source))
        asyncio.run(self.visit("alarm", "yamnet/v1"))

    @unittest.skipUnless(YAMNET, "set HAVEN_CAMERA_TEST_YAMNET")
    def test_level_only_does_not_report_the_unselected_alarm(self):
        self.draft.cameras[0].audio.classes = ["loud_change"]
        (self.root / "yamnet.onnx").symlink_to(YAMNET)
        generate(str(self.source))
        asyncio.run(self.visit("loud_change", "level/v1"))

    async def visit(self, label, producer):
        feed = VisitFeed(self.db)
        async with self.start() as shadow:
            self.assertIsNone(shadow.pool)
            camera = shadow.cameras[CAMERA]
            with self.assertRaisesRegex(ValueError, "sound unavailable"):
                camera.store.signal(
                    1,
                    Signal("sound", label, 0.8),
                    utcnow(),
                    source="unbound",
                    producer="test",
                )
            await until(lambda: camera.microphone.status in ("ended", "unavailable"))
            self.assertEqual(camera.microphone.status, "ended")
            await until(lambda: feed.visits(CAMERA)["items"])
            (visit,) = feed.visits(CAMERA)["items"]
            detail = feed.detail(visit["visit_id"])
            (row,) = detail["observations"]
            self.assertEqual(
                (row["source"], row["kind"], row["label"]),
                ("sound/entry_mic", "sound", label),
            )
            self.assertEqual(row["producer"], {"revision": producer})
            self.assertGreater(row["score"], 0.5)
            self.assertIsNone(row["box"])
            self.assertEqual(row["timing"]["placement_ms"], 487.5)
            self.assertIsNone(row["timing"]["upstream_delay_ms"])
            self.assertFalse(row["timing"]["shared_playback"])
            self.assertIsNotNone(row["sound_group_id"])
            self.assertEqual(detail["sound_context"][0]["status"], "sound_only")
            self.assertIsNone(row["source_event_id"])
            self.assertIsNone(detail["members"][0]["track_id"])
            self.assertFalse(detail["face_evidence"])
            self.assertFalse(any(p.is_file() for p in (self.root / "media").rglob("*")))
            for notice in feed.changes()["items"]:
                Notice.model_validate(notice)
                self.assertNotIn(label, str(notice))
            self.assertEqual(camera.microphone.windows, 4)
            self.client.publish.assert_not_called()
        self.assertIsNone(camera.microphone.process)

    @unittest.skipUnless(YAMNET, "set HAVEN_CAMERA_TEST_YAMNET")
    def test_two_microphones_one_group_separate_visits_and_local_video_only(self):
        (self.root / "yamnet.onnx").symlink_to(YAMNET)
        generate(str(self.source))
        generate(str(self.root / "side_mic.audio.mkv"))
        first = self.draft.cameras[0]
        first.audio.area = "porch"
        other = first.model_copy(deep=True)
        binding = self.inventory.sources[0].model_copy(deep=True)
        binding.camera = other.id = "demo_side"
        binding.ref = other.source.ref = "side_view"
        binding.adapter = other.source.adapter = "fixture"
        binding.microphone = other.audio.microphone = "side_mic"
        other.detector = other.detector.model_copy(
            update={"preferred": "cpu", "motion": False}
        )
        self.draft.cameras.append(other)
        self.inventory.sources.append(binding)
        video(self.root / "side_view.sub.mkv", [(96, range(28))])
        with patch("haven_camera.shadow.CpuDetector", Detector):
            asyncio.run(self.paired())

    async def paired(self):
        feed = VisitFeed(self.db)
        async with self.start() as shadow:
            await until(
                lambda: all(
                    c.microphone.status == "ended" and not c.microphone.pending
                    for c in shadow.cameras.values()
                )
            )
            self.assertEqual(len(shadow.cameras), 2)
            self.assertIsNone(shadow.failure)
        self.assertFalse(shadow.sound_groups.recent)

        def detail(camera):
            (visit,) = feed.visits(camera)["items"]
            return feed.detail(visit["visit_id"])

        entry = detail(CAMERA)
        side = detail("demo_side")
        (left,) = entry["observations"]
        (right,) = [o for o in side["observations"] if o["kind"] == "sound"]
        self.assertEqual((left["label"], right["label"]), ("alarm", "alarm"))
        self.assertNotEqual(left["id"], right["id"])
        self.assertNotEqual(left["source"], right["source"])
        self.assertIsNotNone(left["sound_group_id"])
        self.assertEqual(left["sound_group_id"], right["sound_group_id"])
        self.assertEqual(entry["sound_context"][0]["status"], "sound_only")
        self.assertNotIn("demo_side", repr(entry))
        (context,) = side["sound_context"]
        self.assertEqual(context["status"], "nearby")
        self.assertIn(
            context["sighting_id"],
            {o["id"] for o in side["observations"] if o["kind"] == "object"},
        )
        self.assertNotIn(str(left["sound_group_id"]), repr(feed.changes()))
        self.assertFalse(any(p.is_file() for p in (self.root / "media").rglob("*")))
        self.client.publish.assert_not_called()

    @unittest.skipUnless(YAMNET, "set HAVEN_CAMERA_TEST_YAMNET")
    def test_revision_change_stops_a_blocked_reader_before_supervisor_exit(self):
        (self.root / "yamnet.onnx").symlink_to(YAMNET)
        os.mkfifo(self.source)
        with patch("haven_camera.shadow.TICK_S", 0.05):
            asyncio.run(self.revoke())

    async def revoke(self):
        async with self.start() as shadow:
            mic = shadow.cameras[CAMERA].microphone
            await until(lambda: mic.process is not None)
            process = mic.process
            await asyncio.sleep(0.6)
            self.assertIsNone(process.returncode)
            self.draft.cameras[0].audio.enabled = False
            self.publish(1)
            await asyncio.wait_for(shadow.stopping.wait(), 1)
            await asyncio.wait_for(process.wait(), 1)
            self.assertEqual(mic.status, "stopped")
            self.assertFalse(mic.pending)
            self.assertFalse(VisitFeed(self.db).visits(CAMERA)["items"])
