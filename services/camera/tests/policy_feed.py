"""Opt-in bridge to the isolated agent tests. Only generated inputs and metadata."""

import asyncio
import json
import os
from contextlib import AsyncExitStack
from pathlib import Path

from test_face_replay import Peer
from test_faces import KNOWN
from test_pilot import CAMERA, PilotCase
from test_pilot_sound import AUDIO, YAMNET, enable, packets
from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence
from test_shadow import until
from test_stream_source import publisher

from haven_camera.settings import Audio, Recognition, Spatial, Zone


class PolicyFeed(PilotCase):
    def test_generate(self):
        self.assertEqual(os.environ["HAVEN_CAMERA_TEST_LOOPBACK"], "1")
        output = Path(os.environ["HAVEN_CAMERA_TEST_FEED"])
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        (self.root / "yamnet.onnx").symlink_to(Path(YAMNET).resolve())
        self.draft.delivery = "agent"
        self.camera.detector.motion = False
        self.camera.capture.pre_roll_s = 8
        self.camera.recognition = Recognition(
            enabled=True, sub=[WIDTH, HEIGHT], main=[WIDTH, HEIGHT]
        )
        self.camera.masks.clear()
        self.inventory.sources[0].masks.clear()
        self.camera.spatial = Spatial(dwell_s=3)
        self.camera.zones = [
            Zone(id="path", polygon=[[0.35, 0.6], [0.65, 0.6], [0.65, 1], [0.35, 1]])
        ]
        self.publish(0)
        result = asyncio.run(self.exercise())
        with output.open("x") as file:
            json.dump(result, file)

    async def exercise(self):
        healthy = await self.visit()
        self.camera.recognition = Recognition()
        self.camera.capture.pre_roll_s = 0
        enable(self.camera, self.inventory.sources[0])
        self.publish(1)
        degraded = await self.visit()
        self.camera.audio = Audio()
        self.draft.owner, self.draft.delivery = "legacy", "dry_run"
        self.publish(2)
        async with self.start() as legacy, self.api(legacy) as api:
            self.assertTrue(await self.ticket())
            switched = (await api.get("health")).json()
            self.assertFalse(switched["cameras"])
            for run in (healthy, degraded):
                path = "visits/" + run["detail"]["visit_id"]
                self.assertIsNone((await api.get(path)).json()["notice"])
        return {"healthy": healthy, "degraded": degraded, "legacy": switched}

    async def visit(self):
        peer = Peer(self.root)
        peer.replies = [{"result": dict(KNOWN, box=(11, 16, 32, 39))}] * 32
        blank = sequence([None] * FPS)
        frames = blank * 3 + sequence([244] * (FPS * 6)) + blank * 5
        paired = self.camera.recognition.enabled
        ready = asyncio.Event()
        waiting = 0

        async def together():
            nonlocal waiting
            waiting += 1
            if waiting == (2 if paired else 1):
                ready.set()
            await ready.wait()

        async with AsyncExitStack() as stack:
            if paired:
                await stack.enter_async_context(await peer.start())
            for name in ("low_feed", "high_feed") if paired else ("low_feed",):
                await stack.enter_async_context(
                    publisher(self.root / name, frames, fps=FPS, start=together)
                )
            if self.camera.audio.enabled:
                await stack.enter_async_context(
                    publisher(self.root / "mic_feed", packets(knock=False), **AUDIO)
                )
            server = await stack.enter_async_context(self.start())
            api = await stack.enter_async_context(self.api(server))

            def complete():
                for item in self.feed.visits(CAMERA)["items"]:
                    visit = self.feed.detail(item["visit_id"])
                    if visit["run_id"] != server.pilot.run_id:
                        continue
                    rows = visit["observations"]
                    return any(
                        f["kind"] == "dwell" and f["threshold_s"] == 3
                        for row in rows
                        for f in row["spatial"]
                    ) and (
                        not paired
                        or any(
                            (row["decision"] or {}).get("outcome") == "identified"
                            for row in rows
                        )
                    )

            await until(complete, 12)
            # Read once the person has left so changes and detail describe one revision.
            await until(
                lambda: server.cameras[CAMERA].stream_metrics()["samples"] >= 50, 6
            )
            changes = (await api.get("changes", params={"limit": 100})).json()
            path = "visits/" + changes["items"][-1]["visit_id"]
            detail = (await api.get(path)).json()
            self.assertIn(detail["notice"], changes["items"])
            health = (await api.get("health")).json()
            worker = health["cameras"][CAMERA]
            self.assertEqual(worker["status"], "running")
            self.assertTrue(worker["delivery_authorized"])
            self.assertEqual(worker["policy_facts"]["zones"]["path"]["person"], [3])
            if self.camera.audio.enabled:
                self.assertEqual(worker["audio"]["flag"], "silence")
                self.assertEqual(health["status"], "degraded")
            else:
                self.assertEqual(health["status"], "ok")
            return {"changes": changes, "detail": detail, "health": health}
