"""Generated panorama through the guarded writer. Run test-face-pilot.sh --panorama."""

import asyncio
import json
import resource
import time
import unittest
from collections import Counter, defaultdict
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

import av
import numpy as np
from face_pilot_smoke import (
    GUEST,
    KNOWN,
    TINY,
    TURNED,
    GuardedPilot,
    checker,
    decisions,
)
from PIL import Image
from test_pilot import CAMERA
from test_shadow import Detector, until

from haven_camera import alignment_fixture as fixture
from haven_camera.alignment_benchmark import percentiles
from haven_camera.cpu import CpuDetector
from haven_camera.domain import Detection
from haven_camera.faces import FaceSelector
from haven_camera.ingest import Supervisor
from haven_camera.replay_evidence import ReplayEvidence
from haven_camera.settings import Activity, Media, Recognition
from haven_camera.settings_store import RevisionConflict
from haven_camera.shadow import FACE_BATCH_MS, FACE_WAIT_MS
from haven_camera.video import Gap

END = 7000
WIDTH, HEIGHT = fixture.PLANE.main
ORDER = ("pass", "pause", "guest")


def people(ms):
    # At the crossing the padded heads intersect, but the two feet remain distinct.
    if 500 <= ms < 1600:
        yield "pass", 0.28 + (ms - 500) / 6000, 0.12, KNOWN
    if 2000 <= ms < 6500:
        dx = min(ms - 2000, 3000) / 7500
        yield "pause", 0.30 + dx, 0.12, TURNED if ms < 4300 else KNOWN
        yield "guest", 0.70 - dx, 0.34, TINY if ms < 4300 else GUEST


def paint(size, t, role):
    # The standard file readers share a presentation clock. Unlike the
    # alignment comparison, both streams here sample the same instant.
    ms = t - fixture.PHASE[role]
    w, h = fixture.PLANE.sub
    rgb = np.zeros((h, w, 3), np.uint8)
    x = round(w * (0.08 + 0.0001 * abs(ms % 1500 - 750)))
    if ms >= 700:  # The first clip belongs to the short pass.
        rgb[200:370, x - 100 : x + 100, 2] = 180
    for name, x, y, _ in people(ms):
        rgb[
            round(y * h) : round((y + 0.5) * h),
            round((x - 0.04) * w) : round((x + 0.04) * w),
            int(name == "guest"),
        ] = 210
    frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(
        *size, format="yuv420p"
    )
    if role == "main":
        for _, x, y, code in people(ms):
            tag = Image.new("RGB", (64, 64))
            checker(tag, 32, 32, code)
            patch_frame = av.VideoFrame.from_image(tag).reformat(format="yuv420p")
            for dest, src in zip(frame.planes, patch_frame.planes, strict=True):
                # Snap the luma origin to an even pixel and halve it for UV.
                scale = WIDTH // dest.width
                left = (round(x * WIDTH / 2) * 2 - 32) // scale
                top = (round((y + 0.10) * HEIGHT / 2) * 2 - 32) // scale
                plane = np.frombuffer(dest, np.uint8).reshape(dest.height, -1)
                data = np.frombuffer(src, np.uint8).reshape(src.height, -1)
                plane[top : top + src.height, left : left + src.width] = data[
                    :, : src.width
                ]
    return frame


class Colors(Detector):
    def __init__(self, path):
        self.manifest = replace(CpuDetector.manifest, model_checksum=None)

    async def detect(self, image, deadline):
        result = []
        for label, channel in zip(
            ("person", "person", "vehicle"), image.split(), strict=True
        ):
            bounds = channel.point(lambda c: 255 if c > 135 else 0).getbbox()
            if bounds:
                result.append(
                    Detection(label, 0.95, tuple(v / self.size for v in bounds))
                )
        return tuple(result)


def now():
    return asyncio.get_running_loop().time()


def cpu_seconds():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return time.process_time() + children.ru_utime + children.ru_stime


@asynccontextmanager
async def measure():
    """Sample the camera process only. Charge CPU for its reaped children too."""
    peak = 0

    async def sample():
        nonlocal peak
        while True:
            for line in Path("/proc/self/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    peak = max(peak, int(line.split()[1]))
            await asyncio.sleep(0.05)

    metrics = {}
    start, cpu = now(), cpu_seconds()
    monitor = asyncio.create_task(sample())
    try:
        yield metrics
    finally:
        monitor.cancel()
        await asyncio.gather(monitor, return_exceptions=True)
        metrics.update(
            elapsed_s=round(now() - start, 2),
            cpu_s=round(cpu_seconds() - cpu, 2),
            camera_peak_kib=peak,
        )
        print(json.dumps(metrics), flush=True)


class TimedSelector(FaceSelector):
    """Record scalar timings and packet ownership. Keep the socket and writer intact."""

    def __init__(self, plane, capture, matcher):
        super().__init__(plane, capture, matcher)
        self.samples = defaultdict(list)
        self.views = []
        self._send = matcher.match
        matcher.match = self.send

    async def resolve(self, *, ready, deadline, cycle, save):
        async def write(decision):
            start = now()
            self.samples["before_write"].append(1000 * (deadline - start))
            saved = await save(decision)
            end = now()
            self.samples["write"].append(1000 * (end - start))
            self.samples["after_write"].append(1000 * (deadline - end))
            if saved:
                self.samples["preview_to_write"].append(
                    1000 * end - decision.sub.observed_ms
                )
            return saved

        self.deadline = deadline
        try:
            return await super().resolve(
                ready=ready, deadline=deadline, cycle=cycle, save=write
            )
        finally:
            self.samples["batch"].append(1000 * max(0, now() - ready))

    async def _collect(self, ready, generation):
        batches = await super()._collect(ready, generation)
        self.tags = {
            id(v.head): (str(track), segment, v.sub.sequence, v.main.sequence, v.region)
            for (track, segment), group in batches.items()
            for v in group
        }
        return batches

    async def send(self, camera, views):
        start = now()
        self.samples["before_match"].append(1000 * (self.deadline - start))
        try:
            response = await self._send(camera, views)
        finally:
            self.samples["socket"].append(1000 * (now() - start))
        for view in views:
            track, segment, sub, main, region = self.tags[id(view)]
            # Read the checker tag independently from the service. An overlap,
            # wrong main packet or owner must not count as another person's view.
            x, y, _, _ = region
            tags = []
            for name, cx, top, code in people((main - 1) * 50):
                u, v = round(cx * WIDTH) - x, round((top + 0.1) * HEIGHT) - y
                if view.owns((u - 32, v - 32, u + 32, v + 32)):
                    offset = ((v - 26) * view.width + u - 26) * 3
                    r, g, b = view.rgb[offset : offset + 3]
                    if r < 45 and b > 215 and round(g / 40) == code:
                        tags.append((name, code))
            self.views.append((track, segment, sub, main, tags))
        return response

    def timings(self):
        return {
            key + "_ms": {**percentiles(data), "min": round(min(data), 2)}
            for key, data in self.samples.items()
        }


class TimedEvidence(ReplayEvidence):
    """Time asynchronous recovery and publication separately from decision SQL."""

    def __init__(self, *args):
        super().__init__(*args)
        self.queued = {}
        self.still_ms = []
        self.clip_ms = []
        self.requested_ms = []

    def face(self, owner, decision):
        if self.media.save_stills and decision.crop:
            self.queued[owner] = now()
        super().face(owner, decision)

    async def _still(self, owner, decision):
        start = self.queued[owner]
        try:
            await super()._still(owner, decision)
            self.still_ms.append(1000 * (now() - start))
        finally:
            del self.queued[owner]

    async def _clip(self, window):
        start = now()
        await super()._clip(window)
        self.requested_ms.append(window.end - window.start)
        self.clip_ms.append(1000 * (now() - start))


class SlicedSupervisor(Supervisor):
    """Benchmark only. Yield one decoder between 200 ms pieces of the same clip."""

    def __init__(self, *args):
        super().__init__(*args)
        self.turn = asyncio.Lock()
        self.interruptions = 0

    async def recover_batch(self, *args, **kwargs):
        if self.turn.locked():
            self.interruptions += 1
        async with self.turn:
            return await super().recover_batch(*args, **kwargs)

    async def recover(self, camera, start_ms, end_ms, emit):
        if end_ms == start_ms + 1:  # Stills retain normal admission.
            return await super().recover(camera, start_ms, end_ms, emit)
        deadline = now() + self._limits.decode_ms / 1000
        covered = start_ms

        async def forward(frame):
            nonlocal covered
            await emit(frame)
            covered = frame.observed_ms + frame.duration_ms

        async def piece(start, end):
            async with self.turn:
                return await super(SlicedSupervisor, self).recover(
                    camera, start, end, forward
                )

        gaps = []
        for start in range(start_ms, end_ms, 200):
            try:
                gaps.extend(
                    await asyncio.wait_for(
                        piece(start, min(start + 200, end_ms)), deadline - now()
                    )
                )
            except asyncio.TimeoutError:
                if covered < end_ms:
                    gaps.append(Gap("decode_error", covered, end_ms))
                break
        return gaps


class Panorama(GuardedPilot):
    def test_h264(self):
        asyncio.run(asyncio.wait_for(self.exercise("h264"), 180))

    def test_hevc(self):
        asyncio.run(asyncio.wait_for(self.exercise("hevc"), 180))

    async def exercise(self, codec):
        binding = self.inventory.sources[0]
        binding.allow_stills = binding.allow_clips = True
        self.camera.masks.clear()
        binding.masks.clear()
        self.camera.capture.detect_fps = fixture.FPS["sub"]
        self.camera.capture.pre_roll_s = 10
        self.camera.detector.activity = Activity()
        self.camera.recognition = Recognition(
            enabled=True, sub=list(fixture.PLANE.sub), main=[WIDTH, HEIGHT]
        )
        paths = {}
        with (
            patch.object(fixture, "END_MS", END),
            patch.object(fixture, "_paint", paint),
        ):
            for role in fixture.FPS:
                path = self.root / (role + ".mkv")
                fixture.generate(
                    path,
                    role,
                    getattr(fixture.PLANE, role),
                    hevc=role == "main" and codec == "hevc",
                )
                paths[getattr(binding.rtsp, role).endpoint_ref] = path

        self.runs = set()
        self.visits = {}
        with (
            patch(
                "haven_camera.video.endpoint", side_effect=lambda root, ref: paths[ref]
            ),
            patch("haven_camera.shadow.CpuDetector", Colors),
            patch("haven_camera.shadow.FaceSelector", TimedSelector),
            patch("haven_camera.shadow.ReplayEvidence", TimedEvidence),
        ):
            async with self.listener():
                for mode in ("history", "stills", "clips", "sliced"):
                    self.camera.media = Media(
                        save_stills=mode != "history",
                        save_clips=mode in ("clips", "sliced"),
                    )
                    self.publish(self.store.status().active)
                    with patch(
                        "haven_camera.shadow.Supervisor",
                        SlicedSupervisor if mode == "sliced" else Supervisor,
                    ):
                        async with measure() as report:
                            report.update(codec=codec, mode=mode)
                            await self.replay(mode, report)
                await self.change_revision()
                await self.switchback()
                await self.outage()

    async def exclusive(self, server):
        self.server = server
        server.pilot.current()
        self.assertNotIn(server.pilot.run_id, self.runs)
        self.runs.add(server.pilot.run_id)
        self.assertFalse((await self.command("legacy"))["legacy"])
        with self.assertRaisesRegex(RuntimeError, "already running"):
            async with self.start():
                self.fail("duplicate writer")
        return server.cameras[CAMERA]

    async def replay(self, mode, report):
        clips = self.camera.media.save_clips
        before = {v["visit_id"] for v in self.feed.visits(CAMERA)["items"]}
        async with self.start() as server, self.api(server) as self.http:
            worker = await self.exclusive(server)
            await until(
                lambda: worker.status == "ended" or server.stopping.is_set(), 12
            )
            self.assertIsNone(server.failure)
            if clips:
                # Wait for the first full interval to finish or hit its decoder
                # limit, then exercise normal stop with more windows queued.
                await until(
                    lambda: worker.recording.clip_ms or server.stopping.is_set(), 12
                )
            else:
                await asyncio.wait_for(asyncio.gather(*worker.tasks), 6)
            self.assertIsNone(server.failure)
            (self.key,) = {
                v["visit_id"] for v in self.feed.visits(CAMERA)["items"]
            } - before
            visit = await self.visit()
            self.assertEqual(visit["run_id"], str(server.pilot.run_id))
            self.assertEqual(visit["config_revision"], server.revision)
            self.assertFalse(await self.offers(visit))
            self.assertEqual(worker.counts["gap"], 0)
            self.assertGreater(worker.counts["vehicle_match"], 0)
            self.assertGreater(worker.faces.counts["ambiguous"], 0)
            self.assertEqual(worker.faces.counts["decode_error"], 0)
            owners = await self.owners(visit)
            self.visits[mode] = self.key, owners
            metrics = self.check_views(worker.faces, visit, owners)
            report.update(
                {
                    "wait_ms": FACE_WAIT_MS,
                    "deadline_ms": FACE_BATCH_MS,
                    "scans": worker.counts["scans"],
                    "gaps": worker.counts["gap"],
                    "face": dict(worker.faces.counts),
                    "media": {
                        **worker.recording.counts,
                        "still_ms": percentiles(worker.recording.still_ms),
                        "clip_ms": percentiles(worker.recording.clip_ms),
                    }
                    if worker.recording
                    else {},
                    **metrics,
                    **worker.faces.timings(),
                }
            )
            if not clips:
                self.assertEqual(metrics["without_usable"], 0)
                self.assertEqual(worker.faces.counts["identified"], 2)
                self.assertEqual(worker.faces.counts["no_face"], 2)
                self.assertGreaterEqual(worker.faces.counts["unmatched"], 1)
                for name in ("pause", "guest"):
                    rows = [
                        r for r in decisions(visit) if r["member_id"] == owners[name]
                    ]
                    self.assertEqual(rows[0]["decision"]["outcome"], "no_face")
                    self.assertIsNotNone(rows[-1]["crop"])
                    self.assertEqual(rows[0]["segment"], rows[-1]["segment"])
            if mode == "history":
                self.assertFalse(
                    visit["face_evidence"]
                    or visit["clips"]
                    or list(self.media.rglob("*.blob"))
                )
            else:
                self.assertTrue(visit["face_evidence"])
            if mode == "stills":
                self.assertGreaterEqual(worker.recording.counts["stills"], 3)
            if clips:
                requested = worker.recording.requested_ms[0]
                saved = 0
                for clip in visit["clips"]:
                    self.assertEqual(clip["member_id"], owners["pass"])
                    start, end = (
                        datetime.fromisoformat(clip[k].replace("Z", "+00:00"))
                        for k in ("start_at", "end_at")
                    )
                    saved += round((end - start).total_seconds() * 1000)
                self.assertLessEqual(saved, requested + 50)
                report.update(
                    requested_ms=requested,
                    saved_ms=saved,
                    stills_waiting=len(worker.recording.queued),
                )
                if mode == "clips":
                    self.assertGreater(worker.faces.counts["busy"], 0)
                    self.assertTrue(visit["clips"])
                else:
                    report["interruptions"] = worker.source.interruptions
                    self.assertGreater(worker.source.interruptions, 0)
                    if not visit["clips"]:
                        # Expired pre-roll must not leave a clip or a partial file.
                        self.assertGreater(worker.recording.counts["unavailable"], 0)
                        self.assertFalse(worker.recording.counts["clips"])
        self.assertIsNone(server.failure)
        self.assertFalse(worker.source._jobs)
        self.assertTrue(all(t.done() for t in worker.source._tasks.values()))
        if worker.recording:
            self.assertTrue(worker.recording.task.done())
        self.assertFalse((await self.command("legacy"))["legacy"])

    async def owners(self, visit):
        paths = await self.paths(visit)
        self.assertEqual(len(paths), 4)
        owners = {}
        for row in visit["observations"]:
            mid = row["member_id"]
            self.assertIn(mid, paths)
            if row["label"] == "vehicle":
                self.assertIsNone(row["decision"])
                continue
            self.assertEqual(row["label"], "person")
            ms = (row["sequence"] - 1) * 100
            a, b, c, _ = row["box"]
            (name,) = [
                name
                for name, x, y, _ in people(ms)
                if abs(x - (a + c) / 2) < 0.01 and abs(y - b) < 0.02
            ]
            self.assertEqual(owners.setdefault(name, mid), mid)
        self.assertEqual(set(owners), set(ORDER))
        self.assertEqual(len(set(owners.values())), 3)
        for name, mid in owners.items():
            points = paths[mid]
            if name != "pass":
                self.assertTrue(any(p["start"] for p in points[1:]))
                self.assertGreaterEqual(points[-1]["ms"], 3000)
            first = min(
                o["sequence"] for o in visit["observations"] if o["member_id"] == mid
            )
            for point in points:
                ms = (first - 1) * 100 + point["ms"]
                self.assertFalse(3200 <= ms <= 3800)
                (position,) = [
                    (x, y + 0.5) for key, x, y, _ in people(ms) if key == name
                ]
                self.assertAlmostEqual(point["x"], position[0], delta=0.01)
                self.assertAlmostEqual(point["y"], position[1], delta=0.02)
        return owners

    def check_views(self, selector, visit, owners):
        tracks = {m["track_id"]: m["member_id"] for m in visit["members"]}
        views, usable = Counter(), Counter()
        sent = {}
        for track, segment, sub, main, tags in selector.views:
            self.assertEqual(main, 2 * sub - 1)
            self.assertFalse(3200 <= (sub - 1) * 100 <= 3800)
            self.assertEqual(len(tags), 1)
            ((name, code),) = tags
            self.assertEqual(owners[name], tracks[track])
            views[name] += 1
            usable[name] += int(code in (KNOWN, GUEST))
            sent[owners[name], segment, sub, main] = code
        for row in decisions(visit):
            self.assertEqual(row["gallery_revision"], self.initial["gallery"])
            self.assertEqual(row["model_revision"], self.initial["model"])
            code = sent[
                row["member_id"],
                row["segment"],
                row["sequence"],
                row["main_timing"]["sequence"],
            ]
            decision = row["decision"]
            if code in (KNOWN, GUEST):
                self.assertEqual(
                    decision["outcome"], "identified" if code == KNOWN else "unmatched"
                )
                self.assertEqual(
                    decision.get("person_id"), self.person if code == KNOWN else None
                )
                ms = (row["sequence"] - 1) * 100
                ((x, y),) = [(x, y) for _, x, y, marker in people(ms) if marker == code]
                a, b, c, d = row["crop"]
                self.assertAlmostEqual((a + c) / 2, x * WIDTH, delta=2)
                self.assertAlmostEqual((b + d) / 2, (y + 0.1) * HEIGHT, delta=2)
            else:
                self.assertEqual(decision["outcome"], "no_face")
                self.assertEqual(
                    decision["reason"],
                    "small_crop" if code == TINY else "large_pose_angle",
                )
                self.assertIsNone(row["crop"])
        return {
            "views": [views[k] for k in ORDER],
            "usable": [usable[k] for k in ORDER],
            "without_usable": sum(not usable[k] for k in ORDER),
        }

    async def change_revision(self):
        # Change the gallery with a native query outstanding, then invalidate
        # the settings pin before a retry can commit.
        await self.command("hold")
        async with self.start() as server, self.api(server) as self.http:
            worker = await self.exclusive(server)
            await self.command("pending")
            changed = await self.command("edit")
            self.assertNotEqual(changed["gallery"], self.initial["gallery"])
            await self.command("release")
            await until(lambda: worker.faces.counts["unavailable"])
            self.publish(server.revision)
            await asyncio.wait_for(server.stopping.wait(), 2)
            self.key = self.feed.visits(CAMERA)["items"][0]["visit_id"]
            visit = await self.visit()
            self.assertEqual(visit["run_id"], str(server.pilot.run_id))
            self.assertFalse(
                decisions(visit) or visit["face_evidence"] or visit["notice"]
            )
        with self.assertRaises(RevisionConflict):
            async with self.start(revision=server.revision):
                self.fail("stale approval")

    async def switchback(self):
        self.draft.owner = "legacy"
        self.publish(self.store.status().active)
        async with self.start() as legacy, self.api(legacy) as self.http:
            self.server = legacy
            self.assertFalse(legacy.cameras)
            self.assertTrue((await self.command("legacy"))["legacy"])
            self.removed = {}
            for mode, (key, owners) in self.visits.items():
                self.key = key
                visit = await self.visit()
                self.assertEqual(visit["state"], "closed")
                self.assertIsNone(visit["notice"])
                await self.check_media(mode, visit, owners)
            await self.delete_profile()
            await self.check_removal()

    async def evidence(self, visit, key):
        return await self.http.get(
            f"visits/{self.key}/evidence/{key}",
            params={"camera": CAMERA, "revision": visit["revision"]},
        )

    async def check_media(self, mode, visit, owners):
        rows = {o["decision_id"]: o for o in decisions(visit)}
        media = {item["evidence_id"]: item for item in visit["face_evidence"]}
        removed = self.removed[mode] = set()
        for clip in visit["clips"]:
            if clip["member_id"] == owners["pass"]:
                key = clip["evidence_id"]
                reply = await self.evidence(visit, key)
                self.assertEqual(reply.status_code, 200)
                with av.open(BytesIO(reply.content)) as video:
                    self.assertFalse(video.streams.audio)
                    (stream,) = video.streams.video
                    self.assertEqual((stream.width, stream.height), (WIDTH, HEIGHT))
                removed.add(key)
        for item in media.values():
            row = rows[item["decision_id"]]
            self.assertTrue(row["crop"])
            known = row["decision"]["outcome"] == "identified"
            self.assertIn(
                item["kind"], ["thumbnail", "known" if known else "unidentified"]
            )
            if known:
                removed.add(item["evidence_id"])
            reply = await self.evidence(visit, item["evidence_id"])
            self.assertEqual(reply.status_code, 200)
            with Image.open(BytesIO(reply.content)) as picture:
                self.assertEqual(picture.size, (64, 64))
                self.assertEqual(
                    round(picture.getpixel((6, 6))[1] / 40), KNOWN if known else GUEST
                )
        offered = [media[o["evidence_id"]] for o in await self.offers(visit)]
        guests = [o for o in offered if o["kind"] == "unidentified"]
        self.assertEqual(
            len(guests), int(any(o["kind"] == "unidentified" for o in media.values()))
        )
        if mode == "stills":
            self.assertEqual(
                {e["kind"] for e in media.values()},
                {"thumbnail", "known", "unidentified"},
            )
            self.assertEqual(len(guests), 1)
            self.assertEqual(
                rows[guests[0]["decision_id"]]["member_id"], owners["guest"]
            )
        if mode == "clips":
            self.assertTrue(visit["clips"])

    async def check_removal(self):
        for mode, (visit_id, owners) in self.visits.items():
            self.key = visit_id
            visit = await self.visit()
            self.assertNotIn(self.person, str(visit))
            for key in self.removed[mode]:
                self.assertEqual((await self.evidence(visit, key)).status_code, 404)
                self.assertFalse(
                    (
                        self.media / self.catalog / (key.replace("-", "") + ".blob")
                    ).exists()
                )
            paths = await self.paths(visit)
            self.assertIn(owners["guest"], paths)
            removed = {
                o["member_id"]
                for o in decisions(visit)
                if o["decision"].get("reason") == "identity_removed"
            }
            self.assertIn(owners["pass"], removed)
            if mode not in ("clips", "sliced"):
                self.assertIn(owners["pause"], removed)
            self.assertFalse(removed.intersection(paths))
            self.assertFalse(
                removed.intersection(c["member_id"] for c in visit["clips"])
            )
            allowed = {
                o["decision_id"]
                for o in decisions(visit)
                if o["member_id"] == owners["guest"]
            }
            self.assertTrue(
                all(e["decision_id"] in allowed for e in visit["face_evidence"])
            )
            if mode == "stills":
                self.assertEqual(len(await self.offers(visit)), 1)

    async def outage(self):
        self.assertFalse((await self.command("legacy"))["legacy"])
        self.draft.owner = "pilot"
        self.camera.media = Media(save_stills=True)
        self.publish(self.store.status().active)
        await self.command("hold")
        async with self.start() as server, self.api(server) as self.http:
            worker = await self.exclusive(server)
            await self.command("pending")
            await until(lambda: worker.faces.counts["timeout"])
            await until(lambda: worker.faces.counts["busy"])
            self.assertTrue((await self.command("missing"))["offline"])
            scans = worker.counts["person_frames"]
            await until(
                lambda: (
                    worker.faces.counts["unavailable"]
                    and worker.counts["person_frames"] > scans
                )
            )
            self.assertFalse(server.stopping.is_set())
            await self.check_removal()
            # Drop the real guard while frames are still coming in.
            self.face.stdin.close()
            await asyncio.wait_for(server.stopping.wait(), 3)
            await asyncio.gather(*worker.tasks)
            self.assertEqual((await self.http.get("health")).status_code, 503)
            self.key = self.feed.visits(CAMERA)["items"][0]["visit_id"]
            visit = await self.visit()
            self.assertEqual(visit["run_id"], str(server.pilot.run_id))
            self.assertFalse(
                decisions(visit) or visit["face_evidence"] or await self.offers(visit)
            )
            self.assertTrue(await self.paths(visit))
        self.assertFalse(worker.source._jobs)


if __name__ == "__main__":
    unittest.main()
