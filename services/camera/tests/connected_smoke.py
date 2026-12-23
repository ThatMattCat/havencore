"""One disposable pilot, gallery, visit catalog and offline agent. See test-face-pilot.sh."""

import asyncio
import json
import os
import resource
import time
import unittest
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import timedelta
from math import ceil
from pathlib import Path
from unittest.mock import patch

from face_pilot_smoke import KNOWN, TURNED, GuardedPilot, checker, decisions
from PIL import Image, ImageDraw
from test_faces import GeneratedViews
from test_ha import TOKEN, message
from test_pilot import CAMERA
from test_pilot_sound import enable
from test_shadow import READ, Detector, auth

from haven_camera.cpu import CpuDetector
from haven_camera.domain import Detection
from haven_camera.ingest import Supervisor
from haven_camera.microphone import Microphone, Window
from haven_camera.replay import FakeClock
from haven_camera.settings import Audio, Line, Media, Recognition, Spatial, Zone
from haven_camera.settings_io import SettingsError
from haven_camera.settings_store import RevisionConflict
from haven_camera.video import Header, Picture, Sample, Video
from haven_camera.visit_feed import utcnow

STEP = 500
END = 112_000
HERE = Path(__file__).resolve().parent


def paint(ms, *, main=False):
    """One color channel per class. Both people follow the same route, 88 s apart."""
    image = Image.new("RGB", (300, 180))
    draw = ImageDraw.Draw(image)
    tick = ms // STEP
    if 2 <= tick <= 203:
        x = min(210, 36 + tick * 12)
        draw.rectangle((x - 36, 18, x + 35, 54), fill="lime")
    if 188 <= tick <= 202:
        x = 106 - (tick - 188) * 4
        draw.rectangle((x - 15, 98, x + 14, 123), fill="blue")
    step = tick - (176 if tick >= 176 else 0)
    if 3 <= step <= 23:
        x = 50 + step * 8
        draw.rectangle((x - 20, 65, x + 19, 169), fill="red")
        if main:
            image = image.resize((600, 360))
            checker(image, x * 2, 168, KNOWN if 12 <= tick <= 23 else TURNED)
            if ms == 5000:
                # One 500 ms action at the first clear step inside the path.
                ImageDraw.Draw(image).rectangle((300, 230, 320, 250), fill="yellow")
            return image
    return image.resize((600, 360)) if main else image


class Colors(Detector):
    """Locate painted pixels after the scanner's actual masking and letterboxing."""

    def __init__(self, path):
        self.manifest = replace(CpuDetector.manifest, model_checksum=None)

    async def detect(self, image, deadline):
        result = []
        for channel, label in zip(
            image.split(), ("person", "vehicle", "animal"), strict=True
        ):
            box = channel.point(lambda p: 255 if p > 200 else 0).getbbox()
            if box:
                result.append(
                    Detection(
                        label,
                        0.95,
                        tuple(x / self.size for x in box),
                        "dog" if label == "animal" else None,
                    )
                )
        return tuple(result)


class Generated(GeneratedViews, Supervisor):
    """Virtual decoded frames. Regenerate the main frame on demand, never open a URL."""

    async def _run(self, buffer, origin):
        self.calls = []
        await asyncio.Event().wait()

    def stamp(self, role, ms):
        at = self.clock.start + timedelta(milliseconds=ms)
        buffer = self.buffers[CAMERA, role]
        return (
            buffer.stream.key,
            buffer.epoch,
            ms // STEP + 1,
            ms,
            at,
            at,
            2,
            buffer.session,
        )

    def preview(self, ms):
        self.clock.advance_to(ms)
        for buffer in self.buffers.values():
            buffer.last_ms = ms
        image = paint(ms)
        rgb = image.tobytes()
        header = Header(
            codec="synthetic",
            pixel_format="rgb24",
            width=image.width,
            height=image.height,
            numerator=1,
            denominator=1000,
            pts=ms,
            dts=None,
            keyframe=True,
            arrival_ms=ms,
            duration_ms=STEP,
            size=len(rgb),
            parameters_size=0,
        )
        return Video(*self.stamp("sub", ms), Sample(header, b"", rgb))

    def picture(self, ms):
        image = paint(ms, main=True)
        return Picture(*self.stamp("main", ms), *image.size, image.tobytes(), STEP)

    def current(self, frame):
        if isinstance(frame, Video):
            return super().current(frame)
        buffer = self.buffers[CAMERA, "main"]
        return (
            not self._stopped
            and frame.session is buffer.session
            and frame.epoch == buffer.epoch
            and frame.observed_ms <= self.clock.monotonic_ms()
        )

    def picture_for(self, sub):
        return self.picture(sub.observed_ms)

    async def recover(self, camera, start_ms, end_ms, emit):
        assert (
            camera == CAMERA and 0 <= start_ms < end_ms <= self.clock.monotonic_ms() + 1
        )
        for ms in range(ceil(start_ms / STEP) * STEP, end_ms, STEP):
            result = emit(self.picture(ms))
            if result is not None:
                await result
        return []


@asynccontextmanager
async def agent(directory, database):
    """The agent gets a read socket, never the matcher directory or erasure secret."""
    directory.mkdir()
    (directory / "read").write_text(READ)
    process = await asyncio.create_subprocess_exec(
        "docker",
        "run",
        "--pull",
        "never",
        "--rm",
        "-i",
        "--network",
        "none",
        "--read-only",
        "--user",
        f"{os.getuid()}:{os.getgid()}",
        "-v",
        f"{HERE.parents[1] / 'agent' / 'selene_agent'}:/app/selene_agent:ro",
        "-v",
        f"{HERE / 'connected_agent_smoke.py'}:/app/check.py:ro",
        "-v",
        f"{directory}:/run/camera-visits:ro",
        "-v",
        f"{database}:/var/run/postgresql:ro",
        "-e",
        "AUTONOMY_CAMERA_ALERTS={}",
        "-w",
        "/app",
        "--entrypoint",
        "python",
        os.environ["HAVEN_CAMERA_TEST_AGENT_IMAGE"],
        "-B",
        "check.py",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
    )

    async def check(**request):
        process.stdin.write(json.dumps(request, default=str).encode() + b"\n")
        reply = await asyncio.wait_for(process.stdout.readline(), 45)
        if not reply:
            raise RuntimeError("offline agent check failed")
        return json.loads(reply)

    try:
        yield check
    finally:
        process.stdin.close()
        if await asyncio.wait_for(process.wait(), 10):
            raise RuntimeError("offline agent failed")


class Rehearsal(GuardedPilot):
    def test_connected(self):
        asyncio.run(asyncio.wait_for(self.exercise(), 180))

    async def exercise(self):
        started, cpu = time.monotonic(), time.process_time()
        # The generated binding has no exclusions and is eligible for switchback.
        binding = self.inventory.sources[0]
        self.camera.masks.clear()
        binding.masks.clear()
        binding.allow_stills = binding.allow_clips = True
        enable(self.camera, binding)
        audio, self.camera.audio = self.camera.audio, Audio()
        self.camera.capture.pre_roll_s = 8
        self.camera.capture.post_roll_s = 4
        self.camera.capture.detect_fps = 2
        for name in ("low_feed", "high_feed"):
            (self.root / name).write_text("rtsp://127.0.0.1:1/generated")
        self.publish(0)
        self.store.mark_good(1)
        directory = self.root / "reader"
        self.runs = set()
        with (
            patch("haven_camera.shadow.Supervisor", Generated),
            patch("haven_camera.shadow.CpuDetector", Colors),
            patch("haven_camera.shadow.FACE_WAIT_MS", 0),
            patch.object(Microphone, "run") as microphone,
        ):
            async with self.listener(), agent(directory, self.db.info.host) as check:
                for off in (
                    "media",
                    "stills",
                    "clips",
                    "sound",
                    "recognition",
                    "zones",
                    "all_on",
                ):
                    with self.subTest(disabled=off):
                        microphone.reset_mock()
                        self.configure(off, audio)
                        await self.replay(off, directory, check)
                        self.assertEqual(microphone.await_count, int(off != "sound"))
                await self.rollback()
        print(
            json.dumps(
                {
                    "runs": len(self.runs),
                    "peak_camera_kib": resource.getrusage(
                        resource.RUSAGE_SELF
                    ).ru_maxrss,
                    "camera_cpu_s": round(time.process_time() - cpu, 2),
                    "elapsed_s": round(time.monotonic() - started, 2),
                }
            )
        )

    def configure(self, off, audio):
        self.camera.audio = Audio() if off == "sound" else audio
        self.camera.media = Media(
            save_stills=off not in ("media", "stills"),
            save_clips=off not in ("media", "clips"),
        )
        self.camera.recognition = (
            Recognition()
            if off == "recognition"
            else Recognition(enabled=True, sub=[300, 180], main=[600, 360])
        )
        self.camera.zones = [
            Zone(
                id="path",
                polygon=[[0.4, 0.7], [0.7, 0.7], [0.7, 1], [0.4, 1]],
            ),
            Zone(
                id="drive",
                polygon=[[0.5, 0], [1, 0], [1, 0.4], [0.5, 0.4]],
            ),
        ]
        self.camera.spatial = (
            None
            if off == "zones"
            else Spatial(
                dwell_s=2,
                lines=[Line(id="gate", points=[[0.5, 0.7], [0.5, 1]])],
            )
        )
        self.publish(self.store.status().active)

    async def exclusive(self, server):
        self.assertEqual(list(server.cameras), [CAMERA])
        server.pilot.current()
        self.assertNotIn(server.pilot.run_id, self.runs)
        self.runs.add(server.pilot.run_id)
        self.assertFalse((await self.command("legacy"))["legacy"])
        with self.assertRaisesRegex(RuntimeError, "already running"):
            async with self.start():
                self.fail("competing owner")

    async def replay(self, off, directory, check):
        before = {v["visit_id"] for v in self.feed.visits(CAMERA)["items"]}
        clock = FakeClock(utcnow() - timedelta(milliseconds=END))
        with (
            patch("haven_camera.ingest._now", clock.monotonic_ms),
            patch("haven_camera.shadow.millis", clock.monotonic_ms),
            patch("haven_camera.microphone.millis", clock.monotonic_ms),
            patch("haven_camera.microphone.utcnow", clock.now),
        ):
            async with self.start() as server, self.api(server) as self.http:
                self.server = server
                await self.exclusive(server)
                worker = server.cameras[CAMERA]
                worker.store.clock = clock.now
                worker.source.clock = clock
                for ms in range(0, END + 1, STEP):
                    async with worker.cycle:
                        frame = worker.source.preview(ms)
                        await worker.process(frame)
                        if ms in (5000, 5500) and off != "sound":
                            worker.microphone._accept(
                                Window(end_ms=ms, flag="clear", scores={"knock": 0.9}),
                                worker.epoch,
                                live=True,
                            )
                            await worker.microphone.drain(worker.store)
                    if worker._face_job:
                        await worker._face_job
                    if ms == 5000:
                        # This inlet belongs exclusively to shadow.
                        report = message("bell", "ring")
                        for _ in range(2):
                            response = await self.http.post(
                                f"ha/{CAMERA}", json=report, headers=auth(TOKEN)
                            )
                            self.assertEqual(response.status_code, 404)
                if worker.recording:
                    await worker.recording.finish()
                else:
                    self.assertEqual(off, "media")
                    self.assertFalse(list(self.media.rglob("*.blob")))
                after = {v["visit_id"] for v in self.feed.visits(CAMERA)["items"]}
                (self.key,) = after - before
                visit = await self.visit()
                self.assertEqual(visit["run_id"], str(server.pilot.run_id))
                self.assertEqual(visit["end_reason"], "quiet")
                if visit["notice"]:
                    self.assertEqual(visit["notice"]["revision"], visit["revision"])
                metrics = await self.inspect_visit(off, worker, visit)
                async with self.serve_private(directory / "camera.sock"):
                    report = await check(visit=self.key, off=off)
                    print(json.dumps({"case": off, **metrics, **report}), flush=True)
                    if off == "all_on":
                        await self.delete_profile()
                        self.assertEqual(await check(erased=True), {"erased": True})
                        erased = await self.visit()
                        self.assertNotIn(self.person, str(decisions(erased)))
                        self.assertFalse(await self.offers(erased))
                self.assertIsNone(server.failure)

    async def inspect_visit(self, off, worker, visit):
        rows = visit["observations"]
        members = {r["member_id"]: r["label"] for r in rows if r["kind"] == "object"}
        self.assertEqual(
            Counter(members.values()), {"person": 2, "vehicle": 1, "animal": 1}
        )
        self.assertEqual(set(await self.paths(visit)), set(members))
        self.assertFalse(any(r["kind"] in ("gap", "ha") for r in rows))
        passes = []
        for start in (1500, 89500):
            seen = {
                r["member_id"]
                for r in rows
                if r["label"] == "person"
                and start <= r["timing"]["observed_ms"] <= start + 10000
            }
            self.assertLessEqual(len(seen), 1)
            passes.extend(seen)
        missed = 2 - len(set(passes))
        self.assertEqual(missed, 0)
        dog = next(r for r in rows if r["label"] == "animal")
        self.assertEqual(
            self.db.execute(
                "SELECT animal_type FROM camera_observations WHERE id=%s", (dog["id"],)
            ).fetchone(),
            ("dog",),
        )
        self.assertGreater(
            dog["timing"]["observed_ms"] - rows[0]["timing"]["observed_ms"], 90000
        )
        self.assertEqual(len(visit["sound_context"]), int(off != "sound"))
        for sound in visit["sound_context"]:
            self.assertEqual(sound["status"], "uncertain")
            self.assertIsNone(sound["sighting_id"])
        self.assertEqual(bool(visit["clips"]), off not in ("media", "clips"))
        self.assertEqual(
            bool(visit["face_evidence"]), off not in ("media", "stills", "recognition")
        )
        # A known still can be corrected. No view warrants an unknown review.
        known = [
            e["evidence_id"] for e in visit["face_evidence"] if e["kind"] == "known"
        ]
        offered = [offer["evidence_id"] for offer in await self.offers(visit)]
        false_reviews = len(set(offered) - set(known))
        self.assertEqual(offered, known)
        if off == "recognition":
            self.assertFalse(decisions(visit))
        else:
            first, second = passes
            for member, expected in (
                (first, {"no_face", "identified"}),
                (second, {"no_face"}),
            ):
                outcomes = [
                    r["decision"]["outcome"]
                    for r in decisions(visit)
                    if r["member_id"] == member
                ]
                self.assertEqual(set(outcomes), expected)
                self.assertEqual(outcomes[0], "no_face")
            self.assertEqual(
                [
                    r["decision"]["person_id"]
                    for r in decisions(visit)
                    if "person_id" in r["decision"]
                ],
                [self.person],
            )
        stale = worker.counts["expired"] + (
            worker.faces.counts["stale"] if worker.faces else 0
        )
        self.assertEqual(stale, 0)
        self.assertEqual(worker.counts["gap"], 0)
        self.assertFalse(worker.recording and worker.recording.counts["busy"])
        return {
            "scans": worker.counts["scans"],
            "missed_passes": missed,
            "false_reviews": false_reviews,
            "stale": stale,
            "gaps": worker.counts["gap"],
            "clips": len(visit["clips"]),
            "media_bytes": sum(p.stat().st_size for p in self.media.rglob("*.blob")),
        }

    async def rollback(self):
        self.assertFalse((await self.command("legacy"))["legacy"])
        async with self.start() as restarted, self.api(restarted) as self.http:
            await self.exclusive(restarted)
            self.assertNotIn(self.person, str(await self.visit()))
            self.assertFalse((await self.visit())["face_evidence"])
        revision = self.store.status().active
        self.camera.enabled = False
        self.camera.audio = Audio()
        self.publish(revision)
        async with self.start() as paused:
            self.assertFalse(paused.cameras)
            self.assertEqual((await paused.checked_health())["paused"], [CAMERA])
            self.assertFalse((await self.command("legacy"))["legacy"])
        with self.assertRaisesRegex(SettingsError, "explicit review"):
            self.store.restore(revision + 1, self.inventory, {})
        self.draft = self.store.read(1)
        self.draft.owner = "legacy"
        with self.assertRaisesRegex(SettingsError, "switchback"):
            self.publish(revision + 1)
        self.draft.owner = "pilot"
        self.publish(revision + 1)
        with self.assertRaises(RevisionConflict):
            async with self.start(revision=revision):
                self.fail("stale pin")
        async with self.start() as rollback:
            await self.exclusive(rollback)
            worker = rollback.cameras[CAMERA]
            self.assertFalse(
                worker.faces or worker.evidence or worker.microphone.audio.enabled
            )
        self.draft.owner = "legacy"
        self.publish(revision + 2)
        async with self.start() as legacy, self.api(legacy) as self.http:
            self.assertFalse(legacy.cameras)
            self.assertTrue((await self.command("legacy"))["legacy"])
            self.assertNotIn(self.person, str(await self.visit()))
        self.assertFalse((await self.command("legacy"))["legacy"])


if __name__ == "__main__":
    unittest.main()
