"""Private shadow binding from a reviewed draft to generated RTSP peers."""

import asyncio
import os
import tempfile
import unittest
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import Mock, patch

from test_ingest import sample, stream
from test_rtsp import pictures, play
from test_settings import ROOT
from test_settings_store import PostgresCase
from test_shadow import EXTRAS, MIRROR, READ, Detector, auth, config, until

from haven_camera.domain import Signal
from haven_camera.ingest import Buffer, Limits, probe
from haven_camera.settings import (
    HAInput,
    Inventory,
    Settings,
    redacted_template,
    resolve,
)
from haven_camera.settings_io import SettingsError, load
from haven_camera.video import bind_stream
from haven_camera.visit_feed import VisitFeed, utcnow
from haven_camera.visits import VisitStore

if EXTRAS:
    import httpx

    from haven_camera.service import application
    from haven_camera.shadow import CameraWorker, Shadow

KEY = "demo_stream"
PATH = "/v1/setup"
TOKEN = "S" * 48
BASE = {"schema_version": 1, "camera": KEY, "expected": 1}
CANARIES = (
    "stream_pair",
    "low_feed",
    "high_feed",
    "never_echo",
    "rtsp://",
    "127.0.0.1",
)


def inputs():
    return (
        load(Settings, ROOT / "fixtures/shadow-rtsp.yaml"),
        load(Inventory, ROOT / "fixtures/rtsp-inventory.yaml"),
    )


class BindingTests(unittest.TestCase):
    def test_offline_policy_and_replay(self):
        settings, inventory = inputs()
        with patch("os.open", side_effect=AssertionError):
            self.assertFalse(resolve(settings, inventory)[KEY].camera.enabled)
            self.assertNotIn("stream_pair", str(redacted_template(settings)))
            settings.mode = "replay"
            with self.assertRaises(SettingsError):
                resolve(settings, inventory)
        row = inventory.sources[0].model_dump()
        streams = row["rtsp"]
        sub = streams["sub"]
        for change in (
            {"adapter": "legacy"},
            {"adapter": "ha"},
            {"rtsp": None},
            {"secret_ref": "HAVEN_CAMERA_SOURCE_CONFLICT"},
            {"main_stream": False},
            {"rtsp": {"sub": sub}},
            {"rtsp": {**streams, "main": sub}},
            {"rtsp": {**streams, "sub": {"endpoint_ref": "../secret"}}},
            {"rtsp": {**streams, "sub": {"endpoint_ref": "rtsp://127.0.0.1"}}},
            {
                "rtsp": {
                    **streams,
                    "sub": {**sub, "timing": {"delay_ms": -1, "uncertainty_ms": 0}},
                }
            },
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                Inventory(schema_version=1, sources=[row | change])

    def test_sub_only_never_needs_main_and_stale_input_cannot_renew(self):
        settings, inventory = inputs()
        camera = settings.cameras[0]
        camera.enabled = True
        camera.capture.pre_roll_s = 0
        c = resolve(settings, inventory)[KEY]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def bind():
                return bind_stream(
                    c.binding,
                    "sub",
                    reverse=False,
                    capture=c.capture,
                    masks=c.masks,
                    paths={},
                    endpoints=root,
                )

            low = root / "low_feed"
            low.symlink_to(root / "high_feed")
            (root / "high_feed").write_text("rtsp://127.0.0.1/never_echo")
            with self.assertRaises(SettingsError):
                bind()
            low.unlink()
            (root / "high_feed").unlink()
            for value in (
                "rtsp://never_echo@8.8.8.8",
                "rtsp://127.0.0.1/never_echo\nsecond",
                "http://127.0.0.1/never_echo",
                "rtsp://127.0.0.1/" + "x" * 2049,
            ):
                low.write_text(value)
                with self.assertRaises(ValueError) as error:
                    bind()
                self.assertNotIn("never_echo", str(error.exception))
            low.write_text("rtsp://127.0.0.1/never_echo\n")
            stream = bind()
            self.assertNotIn("never_echo", repr(stream) + stream.model_dump_json())
            buf = Buffer(stream, Limits(max_age_ms=50), 0)
            self.assertFalse(buf.push(sample(100), 140))
            self.assertIsNone(buf.last_ms)
            self.assertEqual(buf.counts["stale"], 1)
            self.assertTrue(buf.push(sample(200), 200))
            self.assertEqual(buf.take(201).observed_ms, 185)


class ReaderResetTests(PostgresCase):
    def test_edge_after_preview_reset_precedes_tick(self):
        self.draft, self.inventory = inputs()
        camera = self.draft.cameras[0]
        camera.enabled = True
        camera.ha_inputs = [HAInput(id="motion", label="motion")]
        self.inventory.sources[0].ha_inputs = camera.ha_inputs
        self.publish(0)
        store = VisitStore(self.db, KEY, 1)
        store.recover()
        feed = VisitFeed(self.db)

        def edge(epoch, key):
            return store.signal(
                epoch,
                Signal("ha", "motion", source_event_id=key),
                utcnow(),
                source="motion",
                producer="ha/v1",
            )

        store.tick(preview_epoch=2)
        self.assertFalse(feed.visits(KEY)["items"])
        before = edge(2, "first")
        after = edge(3, "second")
        self.assertEqual(before, edge(3, "first"))
        store.tick(preview_epoch=3)
        closed = feed.detail(before)
        self.assertEqual((closed["revision"], closed["end_reason"]), (2, "reset"))
        self.assertIsNone(closed["notice"])
        trigger, gap = closed["observations"]
        self.assertEqual(trigger["observed_at"], closed["last_at"])
        self.assertEqual((gap["source"], gap["epoch"]), ("reader", 2))
        self.assertEqual(feed.detail(after)["revision"], 1)

        # Lack of space for a marker must not prevent the reset or start a visit.
        with patch("haven_camera.visits.MAX_OBSERVATIONS", 1):
            store.tick(preview_epoch=4)
        full = feed.detail(after)
        self.assertEqual(full["end_reason"], "reset")
        self.assertEqual(len(full["observations"]), 1)
        self.assertEqual(len(feed.visits(KEY)["items"]), 2)


class ProbeTests(unittest.IsolatedAsyncioTestCase):
    async def test_stale_duplicate_and_reset_clocks_fail_the_probe(self):
        @asynccontextmanager
        async def decoder(*args):
            yield None

        for second in (
            sample(99),
            sample(100, 4000),
            sample(100, 0),
            sample(100, 9000),
        ):
            with (
                self.subTest(second=second),
                patch("haven_camera.ingest._now", return_value=100),
                patch("haven_camera.ingest._decoder", decoder),
                patch(
                    "haven_camera.ingest._read", side_effect=[sample(100, 4000), second]
                ),
                self.assertRaises(ValueError),
            ):
                await probe(stream())


def feed(path, width):
    return publisher(path, list(pictures(width)) * 4)


@asynccontextmanager
async def publisher(path, frames, **options):
    peers = []

    async def connect(reader, writer):
        peers.append(writer)
        await play(reader, writer, frames, **options)

    server = await asyncio.start_server(connect, "127.0.0.1", 0)
    async with server:
        port = server.sockets[0].getsockname()[1]
        path.write_text(f"rtsp://test:never_echo@127.0.0.1:{port}/synthetic\n")
        yield peers


@unittest.skipUnless(
    EXTRAS and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires camera extras and generated RTSP",
)
class StreamTests(PostgresCase):
    def test_review_probe_publish_reconnect_and_local_pause(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("haven_camera.shadow.CpuDetector", Detector),
        ):
            asyncio.run(self.exercise(Path(tmp)))

    def test_direct_start_only_opens_preview_with_zero_pre_roll(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch("haven_camera.shadow.CpuDetector", Detector),
        ):
            asyncio.run(self.preview_only(Path(tmp)))

    async def preview_only(self, root):
        settings, inventory = inputs()
        camera = settings.cameras[0]
        camera.enabled = True
        camera.capture.pre_roll_s = 0
        client = Mock()
        client.is_connected.return_value = False
        shadow = Shadow(self.dsn, settings, inventory, root, endpoints=root)
        async with (
            feed(root / "low_feed", 96) as peers,
            shadow.supervise(root, root, client),
        ):
            worker = shadow.cameras[KEY]
            await until(lambda: worker.counts["scans"])
            self.assertEqual(list(worker.source.buffers), [(KEY, "sub")])
            self.assertEqual(len(peers), 1)
        self.assertFalse(worker.source.healthy())

    def redacted(self, data, *, revision=False):
        for sentinel in CANARIES:
            if revision and sentinel == "stream_pair":
                continue
            self.assertNotIn(sentinel, data)

    async def exercise(self, root):
        settings, inventory = inputs()
        legacy, host = config()
        settings.cameras.extend(legacy.cameras)
        inventory.sources.extend(host.sources)
        client = Mock()
        client.is_connected.return_value = False

        def start():
            return Shadow(
                self.dsn, settings, inventory, root, managed=True, endpoints=root
            ).supervise(root, root, client)

        async with (
            start() as shadow,
            httpx.AsyncClient(
                transport=httpx.ASGITransport(
                    app=application(shadow, READ, MIRROR, setup_token=TOKEN)
                ),
                base_url="http://test",
                headers=auth(TOKEN),
            ) as api,
        ):
            legacy = shadow.sources["entry_burst"]
            result = await api.get(PATH)
            self.redacted(result.text)
            row = result.json()["cameras"][0]
            self.assertEqual(
                (row["adapter"], row["video"], row["main"]), ("rtsp", True, True)
            )
            draft = row["draft"]
            draft.update(
                reverse_streams=True, ha_inputs=[{"id": "indicator", "label": "sub"}]
            )
            body = dict(BASE, draft=draft, name="trial", action="preview")
            preview = await api.post(PATH, json=body)
            self.redacted(preview.text)
            save = dict(body, action="publish", review=preview.json()["review"])
            probe = dict(body, action="test", role="sub")
            for invalid in (
                dict(probe, endpoint_ref="never_echo"),
                dict(probe, draft=dict(draft, rtsp="never_echo")),
            ):
                result = await api.post(PATH, json=invalid)
                self.assertEqual(result.status_code, 422)
                self.redacted(result.text)
            (root / "high_feed").write_text("rtsp://never_echo@8.8.8.8/")
            for request in (probe, save):
                result = await api.post(PATH, json=request)
                self.assertEqual(result.status_code, 422)
                self.redacted(result.text)
            self.assertEqual(shadow.revision, 1)

            async with (
                feed(root / "high_feed", 128) as high,
                feed(root / "low_feed", 96) as low,
            ):
                for role, width in (("sub", 128), ("main", 96)):
                    response = await api.post(PATH, json=dict(probe, role=role))
                    self.assertEqual(
                        response.json(),
                        {
                            "schema_version": 1,
                            "role": role,
                            "width": width,
                            "height": 64,
                        },
                    )
                    self.assertNotIn(KEY, shadow.cameras)
                self.assertEqual((len(high), len(low)), (1, 1))
                frames = []
                process = CameraWorker.process

                async def inspect(worker, frame):
                    if worker.store.camera == KEY and (
                        not frames or frames[-1].epoch != frame.epoch
                    ):
                        frames.append(frame)
                    await process(worker, frame)

                with patch.object(CameraWorker, "process", inspect):
                    response = await api.post(PATH, json=save)
                    self.assertEqual(
                        response.json(), {"schema_version": 1, "revision": 2}
                    )
                    worker = shadow.cameras[KEY]
                    self.assertIsNone(worker.video_start_ms)
                    source = worker.source
                    sub, main = (source.buffers[KEY, r] for r in ("sub", "main"))
                    self.assertEqual(
                        (sub.stream.timing.delay_ms, main.stream.timing.delay_ms),
                        (30, 15),
                    )
                    self.assertEqual(main.ring.limits.seconds, 4)
                    self.assertEqual(len(main.stream.masks), 2)
                    await until(
                        lambda: frames and len(main.ring) and worker.counts["scans"]
                    )
                    self.assertEqual(frames[0].sample.header.width, 128)
                    self.assertGreaterEqual(frames[0].uncertainty_ms, 8)

                    def masked(data):
                        self.assertEqual(data[:3] + data[-3:], bytes(6))
                        self.assertTrue(any(data))

                    masked(frames[0].sample.data)
                    stamp = next(iter(main.ring._packets.values())).timestamp()
                    recovered = []
                    gaps = await source.recover(
                        KEY, stamp.observed_ms, stamp.observed_ms + 1, recovered.append
                    )
                    self.assertFalse(gaps)
                    masked(recovered[0].rgb)
                    result = await api.get("/v1/health", headers=auth(READ))
                    self.redacted(result.text)
                    health = result.json()["cameras"][KEY]
                    self.assertEqual(health["status"], "running")
                    self.assertEqual(
                        health["ha"]["inputs"][0]["status"], "disconnected"
                    )
                    # SQL retains the logical source ID, never its private roles.
                    saved = self.store.read(2).model_dump_json()
                    self.assertIn("stream_pair", saved)
                    self.redacted(saved, revision=True)
                    low[-1].close()
                    await until(lambda: main.epoch > stamp.epoch)
                    self.assertFalse(source.current(stamp))
                    self.assertEqual(
                        shadow.health()["cameras"][KEY]["status"], "stalled"
                    )
                    high[-1].close()
                    await until(lambda: len(frames) > 1 and source.healthy())
                    self.assertFalse(source.current(frames[0]))
                    self.assertEqual(
                        shadow.health()["cameras"][KEY]["status"], "running"
                    )
                    (root / "low_feed").unlink()
                    (root / "high_feed").unlink()
                    pause = dict(BASE, expected=2, action="pause")
                    self.assertEqual(
                        (await api.post(PATH, json=pause)).json()["revision"], 3
                    )
                    self.assertFalse(source.current(frames[-1]))
                    self.assertTrue(all(t.done() for t in source._tasks.values()))
                    self.assertFalse(main.ring or sub.pending)
                    self.assertIs(shadow.sources["entry_burst"], legacy)
                    self.assertIsNotNone(legacy.begin())
                    self.assertFalse(shadow.failure)
        async with start() as restarted:
            self.assertNotIn(KEY, restarted.cameras)
            self.assertIn("entry_burst", restarted.sources)
