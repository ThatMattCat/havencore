"""Generated interleaved RTSP audio and video. No device or external services."""

import asyncio
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from test_pilot import CAMERA, PilotCase
from test_rtsp import SDP
from test_shadow import EXTRAS, until
from test_sound import YAMNET
from test_stream_source import inputs, publisher

from haven_camera.microphone import Microphone, Window
from haven_camera.settings import Audio, Endpoint, Inventory, redacted_template, resolve
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict

if EXTRAS:
    import numpy as np
    from test_rtsp_visit import FPS, MODEL, WALK, sequence

AUDIO = {
    "sdp": SDP.split("m=video")[0]
    + "m=audio 0 RTP/AVP 96\r\na=rtpmap:96 L16/16000/1\r\na=control:trackID=0\r\n",
    "fps": 50,
    "rate": 16000,
}


def packets(*, knock=True):
    # 20 ms of signed big-endian mono PCM per RTP packet, generated in memory.
    t = np.arange(16000 * 12) / 16000
    wave = np.zeros_like(t)
    if knock:
        phase = (t - 1.9) % 0.7
        angle = 2 * np.pi * 240 * phase
        wave = (
            (t >= 1.9)
            * (t < 5.5)
            * 0.4
            * np.exp(-100 * phase)
            * (
                np.sin(angle)
                + 0.5 * np.sin(1.7 * angle)
                + np.random.default_rng(1).normal(0, 0.15, t.size)
            )
        )
    return [
        (chunk.tobytes(),) for chunk in (wave * 32768).astype(">i2").reshape(-1, 320)
    ]


def enable(camera, binding):
    camera.audio = Audio(
        enabled=True, microphone="entry_mic", classes=["knock"], area="porch"
    )
    binding.microphone = "entry_mic"
    binding.sounds = ["knock"]
    binding.rtsp.audio = Endpoint(endpoint_ref="mic_feed")


class ConsentTests(unittest.TestCase):
    def test_independent_clock_cannot_join_a_shared_sound_or_repeat_on_reconnect(self):
        audio = Audio(enabled=True, microphone="entry", area="porch", classes=["knock"])
        mic = Microphone(audio)
        peer = audio.model_copy(update={"microphone": "other"})
        group = mic.groups.assign(peer, "knock", 5000)
        with patch("haven_camera.microphone.millis", return_value=5500):
            for end in (5000, 5480):
                mic._accept(
                    Window(end_ms=end, flag="clear", scores={"knock": 0.7}),
                    1,
                    video_start_ms=1000,
                    live=True,
                )
        (onset,) = mic.pending
        self.assertFalse(onset[-1].shared_playback)
        self.assertNotEqual(onset[-1].group_id, group)

    def test_separate_inventory_and_revision_opt_in(self):
        draft, host = inputs()
        draft.mode, draft.owner = "production", "pilot"
        camera, binding = draft.cameras[0], host.sources[0]
        camera.enabled = True
        enable(camera, binding)
        with patch("os.open", side_effect=AssertionError):
            resolve(draft, host)
        self.assertNotIn("mic_feed", repr(host) + draft.model_dump_json())
        exported = redacted_template(draft)["cameras"][0]["audio"]
        self.assertFalse(exported["enabled"])
        self.assertNotIn("microphone", exported)
        for ref in ("low_feed", "high_feed", "../mic", "rtsp://127.0.0.1"):
            data = host.model_dump()
            data["sources"][0]["rtsp"]["audio"]["endpoint_ref"] = ref
            with self.assertRaises(ValueError):
                Inventory.model_validate(data)
        with self.assertRaises(ValueError):
            Endpoint(endpoint_ref="mic", timing={"delay_ms": 0, "uncertainty_ms": 0})
        for bad in (None, "other"):
            camera.audio.microphone = bad
            with self.assertRaises(SettingsError):
                resolve(draft, host)
        camera.audio.microphone = "entry_mic"
        camera.audio.classes = ["bark"]
        with self.assertRaises(SettingsError):
            resolve(draft, host)
        camera.audio.classes = ["knock"]
        draft.owner = "legacy"
        with self.assertRaisesRegex(SettingsError, "pilot"):
            resolve(draft, host)
        draft.owner = "pilot"
        digest = host.media_revision
        binding.rtsp.audio = None
        self.assertNotEqual(host.media_revision, digest)
        with self.assertRaisesRegex(SettingsError, "private RTSP audio"):
            resolve(draft, host)


@unittest.skipUnless(
    EXTRAS and MODEL and YAMNET and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires both pinned models and loopback RTSP",
)
class PilotSoundTests(PilotCase):
    def setUp(self):
        super().setUp()
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        (self.root / "yamnet.onnx").symlink_to(Path(YAMNET).resolve())
        self.camera.capture.pre_roll_s = 0
        self.camera.detector.motion = False
        enable(self.camera, self.inventory.sources[0])
        self.publish(0)
        self.low = self.root / "low_feed"
        self.mic = self.root / "mic_feed"
        self.blank = sequence([None] * FPS)

    def rows(self, kind):
        return [
            row
            for item in self.feed.visits(CAMERA)["items"]
            for row in self.feed.detail(item["visit_id"])["observations"]
            if row["kind"] == kind
        ]

    def test_offscreen_knock(self):
        asyncio.run(self.visit(knock=True))

    def test_silent_approach(self):
        asyncio.run(self.visit(knock=False))

    async def visit(self, knock):
        frames = (
            self.blank * 12
            if knock
            else self.blank * 3 + sequence(WALK) + self.blank * 6
        )
        async with (
            publisher(self.low, frames, fps=FPS) as video,
            publisher(self.mic, packets(knock=knock), **AUDIO) as audio,
            self.start() as server,
            self.api(server) as api,
        ):
            worker = server.cameras[CAMERA]
            mic = worker.microphone
            await until(lambda: mic.windows >= 9 or mic.status == "unavailable", 9)
            self.assertEqual(mic.status, "running", mic.health())
            await until(lambda: self.feed.visits(CAMERA)["items"], 3)
            self.assertEqual((len(video), len(audio)), (1, 1))
            (item,) = self.feed.visits(CAMERA)["items"]
            detail = (await api.get(f"visits/{item['visit_id']}")).json()
            health = (await api.get("health")).json()
            self.assertEqual(health["cameras"][CAMERA]["status"], "running")
            self.assertEqual(detail["run_id"], str(server.pilot.run_id))
            self.assertFalse(detail["delivery_authorized"])
            self.assertFalse(detail["clips"] or detail["face_evidence"])
            self.assertFalse(any(p.is_file() for p in self.media.rglob("*")))
            for sentinel in ("never_echo", "mic_feed", "rtsp://"):
                self.assertNotIn(sentinel, repr((health, detail, self.feed.changes())))
            if knock:
                (row,) = detail["observations"]
                self.assertEqual(
                    (row["source"], row["label"]), ("sound/entry_mic", "knock")
                )
                self.assertEqual(row["producer"], {"revision": "yamnet/v1"})
                self.assertGreater(row["score"], 0.5)
                self.assertEqual(row["timing"]["placement_ms"], 487.5)
                self.assertIsNone(row["timing"]["upstream_delay_ms"])
                self.assertFalse(row["timing"]["shared_playback"])
                self.assertEqual(detail["sound_context"][0]["status"], "sound_only")
                self.assertFalse(self.feed.activity(CAMERA, sound=False)["items"])
                self.assertNotIn("knock", repr(self.client.publish.call_args_list))
            else:
                self.assertEqual(
                    {o["label"] for o in detail["observations"]}, {"person"}
                )
                self.assertEqual(mic.flag, "silence")
                self.assertFalse(detail["sound_context"])
        self.assertIsNone(mic.process)

    def test_conflicting_clock_reconnects_without_resetting_video(self):
        asyncio.run(self.recover_audio())

    async def recover_audio(self):
        # The shortened block makes the next RTP timestamp disagree with
        # elapsed samples by 10 ms. Restore it for the second connection.
        frames = packets()
        block = frames[90]
        frames[90] = (block[0][:320],)
        async with (
            publisher(self.low, sequence([244] * FPS) * 18, fps=FPS) as video,
            publisher(self.mic, frames, **AUDIO) as audio,
            self.start() as server,
        ):
            camera = server.cameras[CAMERA]
            mic = camera.microphone
            await until(lambda: mic.windows > 0, 6)
            first = mic.process
            self.mic.write_text("invalid replacement")
            await until(lambda: mic.status == "unavailable")
            self.assertIsNotNone(first.returncode)
            self.assertFalse(mic.pending)
            self.assertFalse(self.rows("sound"))
            frames[90] = block
            await until(lambda: len(audio) == 2, 5)
            await until(lambda: self.rows("sound"), 8)
            self.assertEqual(mic.status, "running")
            self.assertEqual((len(video), camera.epoch), (1, 1))
            self.assertTrue(self.rows("object"))
            (visit,) = self.feed.visits(CAMERA)["items"]
            detail = self.feed.detail(visit["visit_id"])
            (context,) = detail["sound_context"]
            self.assertEqual(context["status"], "uncertain")
            self.assertIsNone(context["sighting_id"])
            self.assertIsNone(context["offset_ms"])
            self.assertEqual(detail["run_id"], server.pilot.run_id)
            self.assertFalse(server.failure)

    def test_queued_knock_discarded_on_opt_out(self):
        asyncio.run(self.revoke())

    async def revoke(self):
        async with (
            publisher(self.low, self.blank * 15, fps=FPS),
            publisher(self.mic, packets(), **AUDIO) as audio,
        ):
            async with self.start() as server:
                camera = server.cameras[CAMERA]
                mic = camera.microphone
                async with camera.cycle:
                    await until(lambda: mic.pending, 9)
                    process = mic.process
                    epoch, signal, at, received, stamp = mic.pending[0]
                    self.assertEqual(signal.label, "knock")
                    self.camera.audio.enabled = False
                    self.publish(1)
                    with self.assertRaises(RevisionConflict):
                        camera.store.signal(
                            epoch,
                            signal,
                            at,
                            received_at=received,
                            source="entry_mic",
                            producer="yamnet/v1",
                            sound_stamp=stamp,
                        )
                    await asyncio.wait_for(server.stopping.wait(), 2)
                    await asyncio.wait_for(process.wait(), 2)
                    self.assertFalse(mic.pending)
                    self.assertFalse(server.sound_groups.recent)
                    self.assertEqual(mic.status, "stopped")
            self.assertFalse(self.feed.visits(CAMERA)["items"])
            with patch("haven_camera.microphone.endpoint") as lookup:
                async with self.start() as video_only:
                    worker = video_only.cameras[CAMERA]
                    await until(lambda: worker.counts["scans"])
                    self.assertEqual(worker.microphone.status, "off")
                    self.assertEqual(len(audio), 1)
                lookup.assert_not_called()

    def test_missing_source_never_uses_fixture_or_another_binding(self):
        asyncio.run(self.unavailable())

    def test_guard_loss_stops_a_blocked_reader(self):
        asyncio.run(self.lose_guard())

    async def lose_guard(self):
        async with (
            publisher(self.low, self.blank * 8, fps=FPS),
            publisher(self.mic, [], **AUDIO) as audio,
            self.start() as server,
        ):
            mic = server.cameras[CAMERA].microphone
            await until(lambda: audio)
            process = mic.process
            self.guard.close()
            self.assertEqual((await server.checked_health())["status"], "stopped")
            await asyncio.wait_for(process.wait(), 2)
            self.assertEqual(mic.status, "stopped")
            self.assertFalse(self.feed.visits(CAMERA)["items"])

    async def unavailable(self):
        async with publisher(self.low, self.blank * 8, fps=FPS):
            self.mic.symlink_to(self.low)
            with patch("haven_camera.microphone.worker") as reader:
                async with self.start() as server:
                    camera = server.cameras[CAMERA]
                    await until(lambda: camera.counts["scans"])
                    self.assertEqual(camera.microphone.status, "unavailable")
                    self.assertFalse(server.failure)
                reader.assert_not_called()
            self.inventory.sources[0].rtsp.audio.endpoint_ref = "replacement"
            with self.assertRaises(RevisionConflict):
                async with self.start():
                    self.fail("inventory changed without publication")
