"""A generated walk through the shadow supervisor and disposable visit history."""

import asyncio
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_ha import BINDINGS, TOKEN, message
from test_rtsp import encode, rtp_units
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, auth, until
from test_stream_source import KEY, inputs, publisher

from haven_camera.settings import (
    Binding,
    Camera,
    Inventory,
    Line,
    Settings,
    Spatial,
    Zone,
)
from haven_camera.settings_io import load
from haven_camera.visit_feed import VisitFeed, utcnow

if EXTRAS:
    import httpx

    from haven_camera.cpu import MODEL_SHA256
    from haven_camera.service import application
    from haven_camera.shadow import Shadow

MODEL = os.getenv("HAVEN_CAMERA_TEST_MODEL")
FPS = 5
WIDTH, HEIGHT = 540, 320
WALK = range(148, 389, 12)


def sequence(positions, *, scale=1, marker=None, fps=FPS):
    import av
    from PIL import Image, ImageDraw

    from haven_camera.panorama import person

    def frames():
        for tick, x in enumerate(positions):
            image = Image.new("RGB", (WIDTH, HEIGHT), "#b9bec1")
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 99, WIDTH, 202), fill="#648150")
            draw.rectangle((0, 202, WIDTH, HEIGHT), fill="#87877f")
            if x is not None:
                person(draw, x - 28, 141, 150)
            if scale != 1:
                image = image.resize((WIDTH * scale, HEIGHT * scale))
                if x is not None and marker:
                    marker(image, tick, x * scale, 160 * scale)
                elif x is not None:
                    # Only the larger feed carries this color in the head region.
                    ImageDraw.Draw(image).rectangle(
                        ((x - 6) * scale, 151 * scale, (x + 6) * scale, 161 * scale),
                        fill="#00ffff",
                    )
            yield av.VideoFrame.from_image(image)

    return list(encode(frames(), WIDTH * scale, HEIGHT * scale, fps))


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires camera extras, pinned CPU model and loopback RTSP",
)
class VisitTests(PostgresCase):
    def setUp(self):
        super().setUp()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.feed = VisitFeed(self.db)
        self.settings, self.host = inputs()
        self.camera = self.settings.cameras[0]
        self.camera.enabled = True
        self.camera.spatial = Spatial(
            lines=[Line(id="gate", points=[[0.5, 0.6], [0.5, 1]])]
        )
        self.camera.zones = [
            Zone(id="path", polygon=[[0.38, 0.6], [0.62, 0.6], [0.62, 1], [0.38, 1]])
        ]

    def start(self):
        client = Mock()
        client.is_connected.return_value = False
        shadow = Shadow(
            self.dsn, self.settings, self.host, self.root, endpoints=self.root
        )
        return shadow.supervise(self.root, self.root, client)

    def test_walk(self):
        self.camera.capture.pre_roll_s = 10
        self.camera.ha_inputs = self.host.sources[0].ha_inputs = BINDINGS
        blank = sequence([None] * FPS)
        walk = sequence(WALK)
        asyncio.run(self.walk(blank * 4 + walk + blank * 11))

    def test_short_local_walk_creates_a_visit_without_any_sensor(self):
        root = Path(__file__).resolve().parents[1] / "fixtures" / "motion"
        self.settings = load(Settings, root / "settings.yaml")
        self.host = load(Inventory, root / "inventory.yaml")
        asyncio.run(self.local_walk())

    async def local_walk(self):
        frames = sequence([None] * 15 + [148, 154, 160, 166, 172, 178] + [None] * 23)
        async with (
            publisher(self.root / "sub", frames, fps=FPS),
            publisher(self.root / "main", frames, fps=FPS),
            self.start() as shadow,
        ):
            worker = shadow.cameras[KEY]
            await until(lambda: self.feed.visits(KEY)["items"], timeout=9)
            (visit,) = self.feed.visits(KEY)["items"]
            rows = self.feed.detail(visit["visit_id"])["observations"]
            self.assertTrue(rows)
            self.assertEqual(
                {(o["kind"], o["label"]) for o in rows}, {("object", "person")}
            )
            self.assertEqual(worker.counts["motion_windows"], 1)
            self.assertGreater(worker.counts["person_frames"], 0)
            self.assertIsNone(worker.faces)
            self.assertIsNone(worker.recording)

    async def walk(self, frames):
        ready = asyncio.Event()
        count = 0

        async def together():
            nonlocal count
            count += 1
            if count == 2:
                ready.set()
            await ready.wait()

        async with (
            publisher(self.root / "low_feed", frames, fps=FPS, start=together),
            publisher(self.root / "high_feed", frames, fps=FPS, start=together),
            self.start() as shadow,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=application(shadow, READ, MIRROR, ha_token=TOKEN)
                ),
                base_url="http://test",
            ) as api,
        ):
            worker = shadow.cameras[KEY]
            await until(lambda: self.feed.visits(KEY)["items"], timeout=9)
            (visit,) = self.feed.visits(KEY)["items"]
            key = visit["visit_id"]
            report = message("bell", "ring")
            for _ in range(2):
                report["sent_at"] = utcnow().isoformat()
                result = await api.post(
                    "/v1/ha/" + KEY, json=report, headers=auth(TOKEN)
                )
                self.assertEqual(result.status_code, 202)
            await until(lambda: self.feed.detail(key)["state"] == "settling", timeout=9)
            rows = self.feed.detail(key)["observations"]
            (bell,) = [o for o in rows if o["kind"] == "ha"]
            self.assertEqual((bell["label"], bell["ha_state"]), ("doorbell", "ring"))
            self.assertEqual(
                bell["source_event_id"], report["event"]["source_event_id"]
            )
            self.assertEqual(worker.ha.dropped, 0)
            self.assertFalse(worker.ha.pending)
            sightings = [o for o in rows if o["kind"] == "object"]
            self.assertEqual(len(sightings), len(rows) - 1)
            self.assertEqual({o["label"] for o in sightings}, {"person"})
            self.assertEqual(
                {o["producer"]["model_checksum"] for o in sightings}, {MODEL_SHA256}
            )
            self.assertEqual(len({o["segment"] for o in sightings}), 1)
            self.assertIsNotNone(sightings[0]["segment"])
            self.assertLess(sum(sightings[0]["box"][::2]) / 2, 0.38)
            self.assertGreater(sum(sightings[-1]["box"][::2]) / 2, 0.62)
            await self.check_timing(worker.source, sightings)

            await until(lambda: self.feed.detail(key)["state"] == "closed", timeout=8)
            (summary,) = self.feed.visits(KEY)["items"]
            self.assertEqual(summary["end_reason"], "quiet")
            self.assertEqual(summary["started_at"], sightings[0]["observed_at"])
            self.assertEqual(summary["last_at"], sightings[-1]["observed_at"])
            detail = self.feed.detail(key)
            (track,) = [m for m in detail["members"] if m["track_id"]]
            self.assertEqual(
                (track["state"], track["end_reason"]), ("ended", "timeout")
            )
            self.assertEqual({o["member_id"] for o in sightings}, {track["member_id"]})
            self.assertEqual(detail["observations"], rows)
            # Track timeout can update the member during settling.
            changes = [r["change"] for r in self.feed.changes()["items"]]
            self.assertEqual(
                [c for c in changes if c != "updated"], ["opened", "settling", "closed"]
            )
            self.assertGreater(worker.counts["quiet"], 0)
            self.assertGreater(worker.counts["empty"], 0)
            self.assertIsNone(shadow.failure)

    async def check_timing(self, source, sightings):
        facts = [f for o in sightings for f in o["spatial"]]
        self.assertEqual([f["kind"] for f in facts], ["entry", "crossing", "exit"])
        entry, crossing, exit_ = facts
        self.assertEqual(entry["zone"], exit_["zone"])
        self.assertEqual(entry["zone"], "path")
        self.assertEqual(crossing["line"], "gate")
        self.assertEqual(crossing["direction"], "positive_to_negative")
        self.assertLess(entry["at_ms"], crossing["at_ms"])
        self.assertLess(crossing["at_ms"], exit_["at_ms"])
        self.assertGreater(exit_["duration_ms"], 0)
        for row in sightings:
            stamp = row["timing"]
            for fact in row["spatial"]:
                self.assertLess(fact["at_ms"], stamp["observed_ms"])
            self.assertEqual(stamp["sequence"], row["sequence"])
            lag = (row["received_at"] - row["observed_at"]).total_seconds() * 1000
            self.assertAlmostEqual(lag, 15, delta=stamp["uncertainty_ms"])

        # Use the persisted preview clock, not the main reader's packet index.
        # Find the drawn shirt on a scanline independently of SSD's boxes.
        frames = []

        def inspect(picture):
            self.assertEqual(picture.rgb[:3] + picture.rgb[-3:], bytes(6))
            offset = 190 * WIDTH * 3
            line = picture.rgb[offset : offset + WIDTH * 3]
            red = [i // 3 for i in range(0, len(line), 3) if line[i] > line[i + 1] + 60]
            center = (red[0] + red[-1]) / 2 if red else None
            frames.append((picture.timestamp(), center))

        first = sightings[0]["timing"]["observed_ms"]
        last = sightings[-1]["timing"]["observed_ms"]
        start = first - 1200
        gaps = await source.recover(KEY, start, last + 1500, inspect)
        # A partial leading frame and one millisecond of clock slew are possible.
        for gap in gaps:
            self.assertLessEqual(
                gap.end_ms - gap.start_ms, 200 if gap.start_ms == start else 1
            )
        self.assertIsNone(frames[0][1])
        self.assertIsNone(frames[-1][1])
        visible = [(stamp, x) for stamp, x in frames if x is not None]
        self.assertEqual(len(visible), len(WALK))
        for (stamp, x), expected in zip(visible, WALK, strict=True):
            self.assertAlmostEqual(x, expected, delta=3)
            lag = (stamp.received_at - stamp.observed_at).total_seconds() * 1000
            self.assertAlmostEqual(lag, 30, delta=stamp.uncertainty_ms)
        before = max(s.observed_ms for s, x in visible if x < WIDTH / 2)
        after = min(s.observed_ms for s, x in visible if x >= WIDTH / 2)
        self.assertLessEqual(before, crossing["at_ms"] + crossing["uncertainty_ms"])
        self.assertGreaterEqual(after, crossing["at_ms"] - crossing["uncertainty_ms"])
        for row in sightings:
            ms = row["timing"]["observed_ms"]
            stamp, x = min(visible, key=lambda pair: abs(pair[0].observed_ms - ms))
            self.assertLessEqual(
                abs(stamp.observed_ms - ms)
                + stamp.uncertainty_ms
                + row["timing"]["uncertainty_ms"],
                100,
            )
            self.assertTrue(row["box"][0] < x / WIDTH < row["box"][2])

    def test_scan_timeouts_then_silent_reader_with_healthy_peer(self):
        from focus_comparison import held_out

        self.camera.capture.pre_roll_s = 0
        self.camera.detector.motion = False
        self.camera.masks = []
        self.host.sources[0] = Binding(
            camera=KEY,
            adapter="rtsp",
            ref=self.camera.source.ref,
            rtsp={"sub": {"endpoint_ref": "low_feed"}},
        )
        peer = Camera(
            id="peer",
            profile="entry",
            source={"adapter": "rtsp", "ref": "other"},
            detector={"preferred": "cpu", "motion": False},
            capture={"pre_roll_s": 0},
        )
        self.settings.cameras.append(peer)
        self.host.sources.append(
            Binding(
                camera="peer",
                adapter="rtsp",
                ref="other",
                rtsp={"sub": {"endpoint_ref": "peer_feed"}},
            )
        )
        # Hold the second Fluent keyframe so only the injected failures
        # interrupt association. Neither camera has a main or HA binding.
        packets, _ = held_out("dusk")
        self.assertTrue(packets[10].is_keyframe)
        asyncio.run(self.interrupt([rtp_units(packets[10])] * FPS))

    async def interrupt(self, frames):
        resume = asyncio.Event()

        async def hold_reconnect():
            if len(peers) > 1:
                await resume.wait()

        async with (
            publisher(
                self.root / "low_feed", frames * 5, fps=FPS, start=hold_reconnect
            ) as peers,
            publisher(self.root / "peer_feed", frames * 20, fps=FPS),
            self.start() as shadow,
        ):
            worker, peer = shadow.cameras[KEY], shadow.cameras["peer"]
            await until(
                lambda: all(w.counts["observed"] >= 3 for w in (worker, peer)),
                timeout=6,
            )
            (visit,) = self.feed.visits(KEY)["items"]
            (other,) = self.feed.visits("peer")["items"]
            key = visit["visit_id"]

            # Fail only inference on the next two previews. The reader stays up.
            detect = shadow.pool.detect_frame
            failed = []

            async def fault(stamp, *args):
                if stamp.stream[0] == KEY and len(failed) < 2:
                    failed.append(stamp.sequence)
                    raise asyncio.TimeoutError
                return await detect(stamp, *args)

            with patch.object(shadow.pool, "detect_frame", fault):
                await until(lambda: worker.counts["timeouts"] == 2)
            self.assertEqual(worker.health(utcnow())["status"], "running")

            def segments():
                rows = self.feed.detail(key)["observations"]
                return {r["segment"] for r in rows if r["segment"]}

            await until(lambda: len(segments()) == 2)
            self.assertEqual(worker.epoch, 1)
            scans = peer.counts["scans"]
            await until(lambda: worker.epoch > 1, timeout=9)
            await until(lambda: self.feed.detail(key)["state"] == "closed")
            health = shadow.health()["cameras"]
            self.assertEqual(health[KEY]["status"], "stalled")
            self.assertEqual(health[KEY]["stream"]["gaps"], 2)
            self.assertEqual(health["peer"]["status"], "running")
            self.assertGreater(peer.counts["scans"], scans)

            closed = self.feed.detail(key)
            self.assertEqual(closed["end_reason"], "reset")
            self.assertIsNone(closed["notice"])
            (old,) = [m for m in closed["members"] if m["track_id"]]
            self.assertEqual(old["end_reason"], "reset")
            scan, reader = [o for o in closed["observations"] if o["kind"] == "gap"]
            self.assertEqual((scan["source"], scan["sequence"]), ("tracker", failed[0]))
            self.assertEqual(scan["timing"]["epoch"], 1)
            self.assertEqual(reader["source"], "reader")
            self.assertIsNone(reader["sequence"])
            self.assertIsNone(reader["timing"])
            self.assertGreater(reader["observed_at"], closed["last_at"])
            self.assertFalse(any(o["spatial"] for o in closed["observations"]))
            (path,) = self.feed.paths(KEY, key, closed["revision"])["items"]
            self.assertEqual(path["member_id"], old["member_id"])
            first, resumed = [p for p in path["points"] if p["start"]]
            origin = closed["observations"][0]["timing"]["observed_ms"]
            gap_ms = scan["timing"]["observed_ms"] - origin
            self.assertLess(first["ms"], gap_ms)
            self.assertGreater(resumed["ms"], gap_ms)
            self.assertFalse(
                any(gap_ms <= p["ms"] < resumed["ms"] for p in path["points"])
            )

            progress = self.feed.detail(other["visit_id"])["revision"]
            await until(
                lambda: self.feed.detail(other["visit_id"])["revision"] > progress
            )
            resume.set()
            await until(lambda: len(self.feed.visits(KEY)["items"]) == 2, timeout=6)
            new, _ = self.feed.visits(KEY)["items"]
            fresh = self.feed.detail(new["visit_id"])
            self.assertEqual(fresh["epoch"], 2)
            self.assertNotIn(old["track_id"], {m["track_id"] for m in fresh["members"]})
            self.assertEqual(self.feed.detail(key), closed)
            self.assertEqual(worker.health(utcnow())["status"], "running")
            (unchanged,) = self.feed.visits("peer")["items"]
            self.assertEqual(unchanged["visit_id"], other["visit_id"])
            self.assertEqual(peer.epoch, 1)
            self.assertEqual(peer.counts["gap"], 0)
            self.assertIsNone(shadow.failure)
