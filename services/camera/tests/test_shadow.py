"""Passive burst / generated replay through the same isolated supervision path."""

import asyncio
import tempfile
import unittest
from contextlib import asynccontextmanager
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock, patch
from uuid import uuid4

from test_ingest import generate
from test_settings import ROOT
from test_settings_store import PostgresCase

from haven_camera.domain import Detection
from haven_camera.legacy import LegacySource, millis
from haven_camera.settings import Inventory, Settings, resolve
from haven_camera.settings_io import SettingsError, load
from haven_camera.settings_store import RevisionConflict

EXTRAS = all(
    find_spec(name) for name in ("httpx", "fastapi", "av", "lap", "PIL", "onnxruntime")
)
if EXTRAS:
    import httpx

    from haven_camera.coral import CoverageGap
    from haven_camera.cpu import CpuDetector
    from haven_camera.service import application, reads
    from haven_camera.shadow import Shadow
    from haven_camera.tflite import WorkerError

READ = "R" * 48
MIRROR = "M" * 48
INPUT = "/v1/legacy/entry_burst/"
RGB = bytes([255]) * (96 * 32 * 3)


def config():
    return (
        load(Settings, ROOT / "fixtures/shadow.yaml"),
        load(Inventory, ROOT / "fixtures/shadow-inventory.yaml"),
    )


def auth(token):
    return {"Authorization": "Bearer " + token}


class SourceTests(unittest.TestCase):
    def test_limits_and_opt_in(self):
        for bad in ("mode", "recording", "audio", "pre_roll", "fixture", "credential"):
            draft, inventory = config()
            c = draft.cameras[0]
            if bad == "mode":
                draft.mode = "replay"
            if bad == "recording":
                c.media.save_stills = True
            if bad == "audio":
                c.audio.enabled = True
                c.audio.classes = inventory.sources[0].sounds = ["knock"]
            if bad == "pre_roll":
                c.capture.pre_roll_s = 1
                inventory.sources[0].main_stream = True
            if bad == "fixture":
                c.detector.preferred = "fixture"
            if bad == "credential":
                inventory.sources[0].secret_ref = "HAVEN_CAMERA_SOURCE_FORBIDDEN"
            with self.subTest(bad=bad), self.assertRaises(SettingsError):
                resolve(draft, inventory)

    def test_duplicate_reordered_expired_and_stopped(self):
        source = LegacySource("demo", 5)
        with patch("haven_camera.legacy.millis", return_value=5000) as clock:
            ticket = source.begin()
            self.assertIsNone(source.begin())

            def offer(at):
                return source.offer(ticket, at, 96, 32, RGB)

            self.assertFalse(offer(5001))
            self.assertTrue(offer(5000))
            clock.return_value += 1000
            self.assertFalse(offer(5000))
            self.assertTrue(offer(5500))
            self.assertTrue(offer(5750))
            self.assertEqual(source.counts["overwritten"], 2)
            self.assertFalse(offer(5600))
            clock.return_value += 16000
            self.assertFalse(source.finish(ticket, "identified"))
            self.assertNotEqual(source.begin(), ticket)
            self.assertFalse(offer(clock.return_value))
            asyncio.run(source.stop())
            self.assertIsNone(source.begin())
            self.assertIsNone(asyncio.run(source.next()))


class Detector:
    size = 300

    def __init__(self, path):
        self.manifest = CpuDetector.manifest
        self.calls = []

    def healthy(self):
        return True

    async def detect(self, image, deadline):
        remaining = deadline - asyncio.get_running_loop().time()
        self.calls.append((remaining, image.getpixel((2, 80))))
        await asyncio.sleep(0.005)
        return (Detection("person", 0.97, (0.2, 0.3, 0.5, 0.7)),)


@asynccontextmanager
async def unplugged(*args):
    raise WorkerError("worker_unavailable")
    yield


async def until(condition, timeout=4):
    async def check():
        while not condition():
            await asyncio.sleep(0.02)

    await asyncio.wait_for(check(), timeout)


@unittest.skipUnless(EXTRAS, "requires api, test, detection, video")
class ShadowTests(PostgresCase):
    def setUp(self):
        super().setUp()
        self.draft, self.inventory = config()
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.client = Mock()
        self.client.is_connected.return_value = False
        for stub in (
            patch("haven_camera.shadow.CpuDetector", Detector),
            patch("haven_camera.coral.tflite", unplugged),
            patch("haven_camera.shadow.SWEEP_S", 0.1),
            patch("haven_camera.shadow.TICK_S", 0.05),
        ):
            stub.start()
            self.addCleanup(stub.stop)

    def start(self):
        return Shadow(self.dsn, self.draft, self.inventory, self.root).supervise(
            self.root, self.root, self.client
        )

    def test_shadow_reads_comparison_drain_and_restart(self):
        self.draft.cameras[0].detector.motion = False
        asyncio.run(self.compare())

    async def compare(self):
        async with self.start() as shadow:
            first = shadow.cameras["demo_entry"].store
            with self.assertRaisesRegex(RuntimeError, "already running"):
                async with self.start():
                    self.fail("second producer")
            for tokens in ((READ, READ), ("", MIRROR), ("weak", MIRROR)):
                with self.assertRaises(ValueError):
                    application(shadow, *tokens)
            app = application(shadow, READ, MIRROR)
            replica = reads(self.dsn, READ)
            async with (
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as api,
                httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=replica),
                    base_url="http://test",
                    headers=auth(READ),
                ) as reader,
            ):
                for path in (
                    "/v1/changes",
                    "/v1/health",
                    "/v1/health?load=1",
                    "/v1/visits?camera=demo_entry",
                    "/v1/visits/" + str(uuid4()),
                ):
                    for headers in (
                        {},
                        auth(MIRROR),
                        auth("bogus"),
                        [("authorization", "Bearer " + READ)] * 2,
                    ):
                        response = await api.get(path, headers=headers)
                        self.assertEqual(response.status_code, 401)
                        self.assertEqual(response.headers["cache-control"], "no-store")
                self.assertEqual((await reader.post(INPUT + "begin")).status_code, 404)
                self.assertEqual(
                    (await api.post(INPUT + "begin", headers=auth(READ))).status_code,
                    401,
                )
                api.headers.update(auth(MIRROR))
                self.assertEqual(
                    (await api.post("/v1/legacy/other/begin")).status_code, 404
                )
                ticket = (await api.post(INPUT + "begin")).json()["ticket"]
                self.assertEqual((await api.post(INPUT + "begin")).status_code, 409)
                headers = {"x-burst": ticket, "x-width": "96", "x-height": "32"}
                self.assertEqual(
                    (
                        await api.post(INPUT + "frame", headers=headers, content=b"x")
                    ).status_code,
                    400,
                )
                for i in range(2):
                    headers["x-sample-ms"] = str(millis())
                    response = await api.post(
                        INPUT + "frame", headers=headers, content=RGB
                    )
                    self.assertEqual(response.status_code, 204)
                    if i == 0:
                        await asyncio.sleep(0.24)
                headers["x-outcome"] = "unknown"
                headers["x-rejection"] = "private"
                self.assertEqual(
                    (await api.post(INPUT + "finish", headers=headers)).status_code, 400
                )
                headers["x-rejection"] = "below_review"
                self.assertEqual(
                    (await api.post(INPUT + "finish", headers=headers)).status_code, 204
                )
                self.assertEqual(
                    (await api.post(INPUT + "finish", headers=headers)).status_code, 409
                )
                await until(
                    lambda: shadow.sources["entry_burst"].counts["unknown/person"]
                )
                health = (await api.get("/v1/health", headers=auth(READ))).json()
                self.assertNotIn("load", health)
                measured = (
                    await api.get("/v1/health?load=1", headers=auth(READ))
                ).json()
                stats = measured["load"]["cameras"]["demo_entry"]
                self.assertEqual(stats["cpu_calls"], 4)
                self.assertEqual(stats["fallback_scans"], 0)
                self.assertEqual(stats["wait_ms"]["samples"], 2)
                self.assertEqual(stats["motion_windows"], 0)
                self.assertEqual(stats["first_report_ms"]["samples"], 0)
                self.assertNotIn(ticket, str(measured))
                self.assertEqual(
                    (health["backend"], health["reason"]), ("cpu", "cpu_selected")
                )
                self.assertEqual(health["broker"], "offline")
                self.assertGreaterEqual(health["sweeps"], 1)
                self.assertNotIn(ticket, str(health))
                self.assertNotIn("private", str(health))
                row = health["cameras"]["demo_entry"]
                self.assertEqual(row["recognition"]["unknown"], 1)
                self.assertEqual(row["recognition"]["rejections"], {"below_review": 1})
                stream = row["stream"]
                self.assertEqual(stream["samples"], 2)
                self.assertEqual(stream["scans"], 2)
                self.assertEqual(stream["repeated"], 1)
                self.assertEqual(stream["pending"], 0)
                self.assertGreaterEqual(stream["lag_ms"], 0)
                self.assertGreaterEqual(stream["mean_scan_ms"], 0)
                calls = shadow.pool._cpu.calls
                self.assertEqual(len(calls), 4)
                self.assertTrue(all(0 < seconds <= 0.4 for seconds, _ in calls))
                self.assertEqual(calls[0][1], (0, 0, 0))
                (visit,) = (await reader.get("/v1/visits?camera=demo_entry")).json()[
                    "items"
                ]
                detail = (await reader.get("/v1/visits/" + visit["visit_id"])).json()
                self.assertNotIn("load", detail)
                self.assertNotIn("first_report_ms", str(detail))
                self.assertTrue(detail["observations"])
                self.assertTrue(
                    all(row["decision"] is None for row in detail["observations"])
                )
                self.assertFalse(detail["face_evidence"])
                self.assertEqual(
                    self.db.execute("SELECT count(*) FROM camera_evidence").fetchone(),
                    (0,),
                )
                self.assertEqual(
                    len((await reader.get("/v1/changes")).json()["items"]), 1
                )
                self.assertEqual(
                    self.db.execute(
                        "SELECT run_id FROM camera_visit_streams"
                    ).fetchone(),
                    (first.run_id,),
                )
                self.client.publish.assert_not_called()
        self.assertTrue(all(task.done() for task in shadow.tasks))
        self.assertEqual(shadow.health()["status"], "stopped")
        async with self.start() as new:
            self.assertEqual(new.pool.load.read()["outstanding"]["peak"], 0)
            with self.assertRaises(RevisionConflict):
                # The old run ID cannot write through a fresh database session.
                first.db = self.db
                first.tick()
            self.assertFalse(new.sources["entry_burst"].accepts(ticket))
            self.assertEqual(
                self.db.execute(
                    "SELECT state,end_reason FROM camera_visits"
                ).fetchone(),
                ("closed", "restart"),
            )

    def test_pressure_and_missing_scans_are_camera_local(self):
        asyncio.run(self.pressure())

    async def pressure(self):
        async with self.start() as shadow:
            worker = shadow.cameras["demo_entry"]
            source = worker.source
            ticket = source.begin()
            with patch.object(
                worker.scanner,
                "scan",
                side_effect=[asyncio.TimeoutError(), CoverageGap("rate_limited")],
            ):
                now = millis()
                self.assertTrue(source.offer(ticket, now, 96, 32, RGB))
                self.assertEqual(worker.stream_metrics()["pending"], 1)
                await until(lambda: worker.counts["gap"] == 1)
                await asyncio.sleep(0.23)
                self.assertTrue(source.offer(ticket, millis(), 96, 32, RGB))
                self.assertTrue(source.finish(ticket, "no_frames"))
                await until(lambda: source.counts["no_frames/gap"] == 1)
            row = shadow.health()["cameras"]["demo_entry"]
            self.assertEqual(row["recognition"]["no_frames"], 1)
            self.assertEqual(row["recognition"]["rejections"], {})
            self.assertIsNone(row["last_scan"])
            self.assertIsNone(row["stream"]["mean_scan_ms"])
            self.assertEqual(row["stream"]["scans"], 0)
            self.assertEqual(row["stream"]["timeouts"], 1)
            self.assertEqual(row["stream"]["rate_limited"], 1)
            self.assertEqual(row["stream"]["gaps"], 2)

    def test_fallback_three_tiled_sources_tick_sweep_and_revision_stop(self):
        for i in (1, 2):
            other = self.draft.cameras[0].model_copy(deep=True)
            binding = self.inventory.sources[0].model_copy(deep=True)
            binding.camera = other.id = f"other_{i}"
            binding.ref = other.source.ref = f"mirror_{i}"
            self.inventory.sources.append(binding)
            self.draft.cameras.append(other)
        for camera in self.draft.cameras:
            camera.detector.preferred = "coral_usb"
            camera.detector.motion = False
        self.inventory.reserve_bytes = 1 << 50
        asyncio.run(self.fallback())

    async def fallback(self):
        async with self.start() as shadow:
            sources = list(shadow.sources.values())
            tickets = [source.begin() for source in sources]
            for i in range(2):
                at = millis()
                for source, ticket in zip(sources, tickets):
                    self.assertTrue(source.offer(ticket, at, 96, 32, RGB))
                await until(
                    lambda i=i: all(
                        w.counts["observed"] == i + 1 for w in shadow.cameras.values()
                    )
                )
                if i == 0:
                    await asyncio.sleep(0.41)
            health = shadow.health()
            self.assertEqual(
                (health["backend"], health["reason"]), ("cpu", "worker_unavailable")
            )
            self.assertEqual(health["storage"], "low_space")
            for row in health["cameras"].values():
                self.assertEqual(row["stream"]["preferred"], "coral_usb")
                self.assertEqual(row["stream"]["samples"], 2)
            self.assertEqual(shadow.pool.counts["cpu_frames"], 6)
            self.assertEqual(len(shadow.pool._cpu.calls), 12)
            await until(
                lambda: (
                    self.db.execute("SELECT count(*) FROM camera_visits").fetchone()
                    == (3,)
                )
            )
            self.db.execute(
                "UPDATE camera_visits SET started_at=started_at-interval '10s',last_at=last_at-interval '10s'"
            )
            await until(
                lambda: (
                    self.db.execute(
                        "SELECT count(*) FROM camera_visits WHERE state='closed'"
                    ).fetchone()
                    == (3,)
                )
            )
            self.draft.cameras[0].enabled = False
            self.publish(1)
            await asyncio.wait_for(shadow.stopping.wait(), 2)
        self.assertEqual(shadow.failure, "supervisor_failed")
        async with self.start() as new:
            self.assertNotIn("entry_burst", new.sources)
            self.assertEqual(len(new.sources), 2)

    def test_one_reader_no_mirror_for_local_file(self):
        self.inventory.sources[0].adapter = self.draft.cameras[0].source.adapter = (
            "fixture"
        )
        generate(self.root / "entry_burst.sub.mkv", [(64, range(9))])
        asyncio.run(self.replay())

    def test_budget_is_capped_by_remaining_age_and_shutdown_cancels_inference(self):
        asyncio.run(self.inference_stop())

    async def inference_stop(self):
        started = asyncio.Event()
        cancelled = asyncio.Event()
        budgets = []

        async def blocked(image, deadline):
            budgets.append(deadline - asyncio.get_running_loop().time())
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        async with self.start() as shadow:
            shadow.pool._cpu.detect = blocked
            source = shadow.sources["entry_burst"]
            at = millis()
            with patch("haven_camera.legacy.millis", return_value=at - 750):
                ticket = source.begin()
            self.assertTrue(source.offer(ticket, at - 750, 96, 32, RGB))
            await asyncio.wait_for(started.wait(), 2)
        self.assertTrue(cancelled.is_set())
        self.assertTrue(0 < budgets[0] <= 0.25)
        self.assertFalse(source.accepts(ticket))
        self.assertEqual(
            self.db.execute("SELECT count(*) FROM camera_visits").fetchone(), (0,)
        )

    async def replay(self):
        async with self.start() as shadow:
            worker = shadow.cameras["demo_entry"]
            await until(lambda: worker.status == "ended")
            self.assertFalse(shadow.sources)
            self.assertEqual(
                worker.source.buffers["demo_entry", "sub"].counts["opens"], 1
            )
            self.assertGreater(worker.counts["observed"], 1)
