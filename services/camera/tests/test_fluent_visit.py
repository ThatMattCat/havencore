"""Generated Fluent through the shadow RTSP reader, CPU SSD and private SQL writer."""

import asyncio
import os
import tempfile
import unittest
from collections import defaultdict
from contextlib import ExitStack
from functools import cache
from itertools import pairwise
from pathlib import Path
from unittest.mock import Mock, patch

from test_rtsp import rtp_units
from test_settings import ROOT
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, auth, until
from test_stream_source import BASE, KEY, PATH, TOKEN, publisher

from haven_camera.settings import Inventory, Line, Region, Settings, Spatial, Zone
from haven_camera.settings_io import load
from haven_camera.visit_feed import VisitFeed
from haven_camera.visits import VisitPolicy

if EXTRAS:
    import httpx
    from focus_comparison import held_out
    from stream_choice import generate

    from haven_camera import video
    from haven_camera.alignment_fixture import MASKS
    from haven_camera.cpu import MODEL_SHA256
    from haven_camera.ingest import Supervisor
    from haven_camera.service import application
    from haven_camera.shadow import Shadow
    from haven_camera.walk_timing import TimingProbe

MODEL = os.getenv("HAVEN_CAMERA_TEST_MODEL")
LABELS = ["animal", "person", "vehicle"]
GATE = Region(polygon=[[0.495, 0.78], [0.505, 0.78], [0.505, 1], [0.495, 1]])
# Leave some CPU headroom for the paced path assertions. The reader still
# accepts up to 10 fps and the continuation test uses the original rate.
FPS = 8


@cache
def scene():
    # Same encoded previews as the competing return and held-out cat/bicycle.
    # Repeat an empty keyframe for startup, settling and eventual quiet closure.
    walk, _ = generate(6)
    animals, _ = held_out("animal")
    blank = animals[:1] * FPS
    return [rtp_units(p) for p in blank * 2 + walk + blank * 3 + animals + blank * 10]


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires camera extras, pinned CPU model and loopback RTSP",
)
class FluentTests(PostgresCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        self.media = self.root / "media"
        self.media.mkdir(mode=0o700)
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.feed = VisitFeed(self.db)
        self.client = Mock()
        self.client.is_connected.return_value = False
        root = ROOT / "fixtures/motion"
        self.settings = load(Settings, root / "settings.yaml")
        self.inventory = load(Inventory, root / "inventory.yaml")
        self.camera = self.settings.cameras[0]
        self.camera.capture.pre_roll_s = 0
        self.camera.masks = list(MASKS)
        self.camera.spatial = Spatial(
            lines=[Line(id="gate", points=[[0.5, 0.6], [0.5, 1]])]
        )
        self.camera.zones = [
            Zone(id="path", polygon=[[0.46, 0.6], [0.55, 0.6], [0.55, 1], [0.46, 1]])
        ]
        # Inventory advertises both roles. Only the preview endpoint exists.
        self.lookup = stack.enter_context(
            patch.object(video, "endpoint", wraps=video.endpoint)
        )
        for cls, method in (
            (Supervisor, "aligned_time"),
            (Supervisor, "recover"),
            (Supervisor, "recover_batch"),
            (TimingProbe, "observe"),
        ):
            guard = stack.enter_context(
                patch.object(cls, method, side_effect=AssertionError)
            )
            self.addCleanup(guard.assert_not_called)

    def start(self):
        shadow = Shadow(
            self.dsn,
            self.settings,
            self.inventory,
            self.media,
            managed=True,
            endpoints=self.root,
        )
        return shadow.supervise(self.root, self.root, self.client)

    def tearDown(self):
        self.assertEqual({c.args[1] for c in self.lookup.call_args_list}, {"sub"})
        self.client.publish.assert_not_called()
        self.assertFalse(any(p.is_file() for p in self.media.rglob("*")))
        self.assertEqual(
            self.db.execute(
                """SELECT (SELECT count(*) FROM camera_evidence),
                          (SELECT count(*) FROM camera_visit_faces),
                          (SELECT count(*) FROM camera_visits WHERE origin IS NOT NULL)"""
            ).fetchone(),
            (0, 0, 0),
        )

    def check_worker(self, shadow):
        self.assertEqual(shadow.settings.delivery, "dry_run")
        (worker,) = shadow.cameras.values()
        self.assertEqual(list(worker.source.buffers), [(KEY, "sub")])
        buffer = worker.source.buffers[KEY, "sub"]
        self.assertIsNone(buffer.ring)
        self.assertIsNone(buffer.stream.timing)
        self.assertIsNone(worker.faces)
        self.assertIsNone(worker.recording)
        self.assertEqual(
            self.db.execute(
                "SELECT camera,run_id FROM camera_visit_streams"
            ).fetchall(),
            [(KEY, worker.store.run_id)],
        )
        return worker

    def test_competing_return_and_later_animal_share_one_visit(self):
        detail = asyncio.run(self.play(LABELS))
        changes = [r["change"] for r in self.feed.changes(limit=100)["items"]]
        self.assertEqual(
            [c for c in changes if c != "updated"],
            ["opened", "settling", "settling", "closed"],
        )
        facts = [f for o in detail["observations"] for f in o["spatial"]]
        self.assertEqual([f["kind"] for f in facts], ["entry", "crossing", "exit"])
        entry, gate, exit_ = facts
        self.assertEqual((entry["zone"], exit_["zone"]), ("path", "path"))
        self.assertEqual(
            (gate["line"], gate["direction"]), ("gate", "positive_to_negative")
        )
        self.assertIsNone(gate["uncertainty_ms"])
        self.assertLess(entry["at_ms"], gate["at_ms"])
        self.assertLess(gate["at_ms"], exit_["at_ms"])
        self.assertGreater(exit_["duration_ms"], 0)
        (hit,) = self.feed.activity(KEY, False, zone="path")["items"]
        self.assertEqual(hit["visit_id"], detail["visit_id"])

    def test_person_only_with_masked_gate(self):
        self.camera.masks = [*MASKS, GATE]
        detail = asyncio.run(self.play(["person"]))
        for row in detail["observations"]:
            self.assertFalse(any(f["kind"] == "crossing" for f in row["spatial"]))

    def test_animal_only_ignores_the_whole_walk(self):
        detail = asyncio.run(self.play(["animal"]))
        self.assertFalse(any(o["spatial"] for o in detail["observations"]))
        self.assertFalse(self.feed.activity(KEY, False, zone="path")["items"])

    async def play(self, labels):
        self.inventory.sources[0].objects = labels
        measurements = defaultdict(list)
        async with (
            publisher(self.root / "sub", scene(), fps=FPS) as peers,
            self.start() as shadow,
        ):
            worker = self.check_worker(shadow)
            update = worker.tracker.update

            def measure(scan):
                result = update(scan)
                for a in result.associations:
                    if a.reason == "match":
                        track = a.track
                        measurements[track.track_id].append((track.last, track.segment))
                return result

            # Observe the actual tracker output before the recorder filters it.
            with patch.object(worker.tracker, "update", measure):
                await until(lambda: worker.counts["quiet"] >= 4, timeout=6)
                self.assertFalse(self.feed.visits(KEY)["items"])
                await until(lambda: self.feed.visits(KEY)["items"], timeout=15)
                (visit,) = self.feed.visits(KEY)["items"]
                key = visit["visit_id"]
                await until(
                    lambda: self.feed.visits(KEY)["items"][0]["state"] == "closed",
                    timeout=24,
                )

            self.assertEqual(len(peers), 1)
            self.lookup.assert_called_once_with(self.root, "sub")
            self.check_health(await shadow.checked_health(), labels)

        (visit,) = self.feed.visits(KEY)["items"]
        self.assertEqual((visit["visit_id"], visit["end_reason"]), (key, "quiet"))
        detail = self.feed.detail(key)
        self.assertNotIn("delivery_authorized", detail)
        self.assertFalse(detail["face_evidence"] or detail["clips"])
        rows = detail["observations"]
        self.assertEqual({o["kind"] for o in rows}, {"object"})
        self.assertEqual(
            {o["producer"]["model_checksum"] for o in rows}, {MODEL_SHA256}
        )
        self.assertEqual(sorted({o["label"] for o in rows}), labels)
        for label in LABELS:
            matches = self.feed.activity(KEY, False, label=label)["items"]
            self.assertEqual(
                [v["visit_id"] for v in matches], [key] if label in labels else []
            )
        self.check_paths(detail, measurements)
        return detail

    def check_health(self, health, labels):
        self.assertEqual((health["mode"], health["backend"]), ("shadow", "cpu"))
        self.assertEqual((health["status"], health["broker"]), ("degraded", "offline"))
        self.assertIsNone(health["failure"])
        camera = health["cameras"][KEY]
        self.assertEqual(camera["status"], "running")
        self.assertEqual(camera["stream"]["gaps"], 0)
        self.assertEqual(camera["policy_facts"]["lines"], ["gate"])
        self.assertEqual(sorted(camera["policy_facts"]["zones"]["path"]), labels)
        self.assertEqual(camera["policy_facts"]["objects"], labels)
        self.assertFalse(camera["policy_facts"]["recognition"])
        self.assertFalse(camera["ha"]["inputs"])
        self.assertIsNone(camera["ha"]["last_report"])
        self.assertNotIn("delivery_authorized", camera)
        self.assertGreater(camera["counts"]["split_focus"], 0)
        for label in LABELS:
            self.assertEqual(
                camera["counts"].get(label + "_match", 0) > 0, label in labels
            )

    def check_paths(self, detail, measurements):
        paths = self.feed.paths(KEY, detail["visit_id"], detail["revision"])["items"]
        members = {m["member_id"]: m["track_id"] for m in detail["members"]}
        self.assertEqual({p["member_id"] for p in paths}, set(members))
        rows = {o["id"]: o for o in detail["observations"]}
        masked = GATE in self.camera.masks
        self.assertEqual(set(measurements), set(members.values()))
        cut = False
        returned = False
        for path in paths:
            anchor = rows[path["anchor_id"]]
            self.assertEqual(path["member_id"], anchor["member_id"])
            origin = anchor["timing"]["observed_ms"]
            expected = []
            previous = None
            for sighting, segment in measurements[members[path["member_id"]]]:
                left, _, right, y = sighting.detection.box
                x = (left + right) / 2
                self.assertEqual(sighting.detection.label, anchor["label"])
                if masked and GATE.contains(x, y, boundary=True):
                    previous = None
                    continue
                start = segment != previous or (
                    masked
                    and GATE.touches((expected[-1]["x"], expected[-1]["y"]), (x, y))
                )
                expected.append(
                    {
                        "ms": sighting.source.observed_ms - origin,
                        "x": x,
                        "y": y,
                        "start": start,
                    }
                )
                previous = segment
            self.assertEqual(expected[0]["ms"], 0)
            self.assertEqual(path["points"], expected)
            if anchor["label"] == "person":
                for a, b in pairwise(path["points"]):
                    if a["x"] < 0.5 < b["x"] and masked:
                        self.assertTrue(b["start"])
                        cut = True
                    if a["x"] > 0.5 > b["x"]:
                        self.assertTrue(b["start"])
                        returned = True
        if masked:
            self.assertTrue(cut)
        elif "person" in {o["label"] for o in rows.values()}:
            # The two moving segments straddle the gate. Extra matches while
            # paused may stay on this track or start a new one.
            self.assertTrue(returned)

    def test_vehicle_only_continuation_restart_and_pause(self):
        # No second role even in inventory. A walker passes a parked car.
        binding = self.inventory.sources[0]
        binding.main_stream = False
        binding.rtsp.main = None
        binding.objects = ["vehicle"]
        packets, _ = held_out("parked")
        frames = [rtp_units(p) for p in packets] * 8
        asyncio.run(self.restart(frames))

    async def restart(self, frames):
        async with publisher(self.root / "sub", frames, fps=10) as peers:
            async with self.start() as shadow:
                worker = self.check_worker(shadow)
                # Exercise the normal continuation boundary without a five-minute wait.
                worker.store.policy = VisitPolicy(quiet_s=4, maximum_s=4)
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    async with self.start():
                        self.fail("second writer admitted")
                await until(
                    lambda: len(self.feed.visits(KEY)["items"]) == 2, timeout=10
                )
                self.assertEqual(len(peers), 1)
                new, old = self.feed.visits(KEY)["items"]
                first, second = old["visit_id"], new["visit_id"]
                before = self.feed.detail(first)
                after = self.feed.detail(second)
                self.assertEqual(before["end_reason"], "limit")
                self.assertEqual(after["previous_id"], first)
                self.assertEqual(
                    before["members"][0]["track_id"], after["members"][0]["track_id"]
                )
                for detail in (before, after):
                    self.assertEqual(
                        {o["label"] for o in detail["observations"]}, {"vehicle"}
                    )
                    (path,) = self.feed.paths(
                        KEY, detail["visit_id"], detail["revision"]
                    )["items"]
                    self.assertEqual(path["anchor_id"], detail["observations"][0]["id"])
                    self.assertTrue(path["points"][0]["start"])
                    self.assertEqual(path["points"][0]["ms"], 0)
            self.assertFalse(worker.source.healthy())
            async with self.start() as restarted:
                fresh = self.check_worker(restarted)
                self.assertNotEqual(fresh.store.run_id, worker.store.run_id)
                closed = self.feed.detail(second)
                self.assertEqual(closed["end_reason"], "restart")
                self.assertIsNone(closed["notice"])
                await until(lambda: len(self.feed.visits(KEY)["items"]) == 3, timeout=6)
                current = self.feed.visits(KEY)["items"][0]["visit_id"]
                self.assertIsNone(self.feed.detail(current)["previous_id"])
                app = application(restarted, READ, MIRROR, setup_token=TOKEN)
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as api:
                    response = await api.post(
                        PATH, json=dict(BASE, action="pause"), headers=auth(TOKEN)
                    )
                    self.assertEqual(response.json()["revision"], 2)
                    health = (await api.get("/v1/health", headers=auth(READ))).json()
                    self.assertEqual(health["paused"], [KEY])
                    self.assertFalse(health["cameras"])
                self.assertTrue(fresh.store.db.closed)
                self.assertTrue(all(t.done() for t in fresh.tasks))
                self.assertFalse(fresh.source.healthy())
                self.assertFalse(fresh.source.buffers[KEY, "sub"].pending)
                self.assertFalse(
                    self.db.execute("SELECT 1 FROM camera_visit_streams").fetchall()
                )
                paused = self.feed.detail(current)
                self.assertEqual(paused["end_reason"], "restart")
                self.assertIsNone(paused["notice"])
                self.assertFalse(
                    self.feed.paths(KEY, first, before["revision"])["items"]
                )
            async with self.start() as stopped:
                self.assertEqual(stopped.health()["paused"], [KEY])
                self.assertFalse(stopped.cameras)
                self.assertIsNone(stopped.pool)
                self.assertEqual(len(peers), 2)
                self.assertEqual(self.lookup.call_count, 2)
                self.assertEqual(self.feed.detail(current), paused)
