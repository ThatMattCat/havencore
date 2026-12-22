"""Exclusive shadow supervisor. Nothing in the API factory starts this loop."""

import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from pathlib import Path

import psycopg

from .coral import CoralPool
from .cpu import CpuDetector
from .detection import Scanner, StaleFrame
from .evidence import EvidenceStore
from .ingest import Supervisor
from .legacy import MAX_AGE_MS, LegacySource, millis
from .media_volume import StoragePressure, locked_volume
from .settings import Inventory, Settings, resolve
from .settings_store import RevisionConflict, SettingsStore
from .tracking import Tracker
from .video import fixture_streams
from .visit_feed import VisitFeed, mqtt_publisher, utcnow
from .visit_tracks import TrackRecorder
from .visits import VisitStore

SCAN_MS = 400
TICK_S = 0.5
SWEEP_S = 60


def connect(dsn, *, readonly=False):
    db = psycopg.connect(dsn, autocommit=True, connect_timeout=3)
    db.execute("SET statement_timeout=3000; SET lock_timeout=1500")
    if readonly:
        db.execute("SET default_transaction_read_only=on")
    return db


def claim(db, settings, inventory):
    # Held by a dedicated session until every worker and reader has drained.
    if not db.execute("SELECT pg_try_advisory_lock(714265, 1)").fetchone()[0]:
        raise RuntimeError("shadow supervisor already running")
    store = SettingsStore(db)
    store.initialize()
    revision = store.status().active
    if not revision:
        return store.publish(0, "shadow", settings, inventory, {}).active
    # A stale container restart must never undo a stop or a stronger mask.
    active = store.read(revision)
    if active.model_dump(exclude_unset=True) != settings.model_dump(exclude_unset=True):
        raise RevisionConflict("shadow settings changed")
    return revision


def maintain(evidence, root, reserve, *, startup=False):
    result = evidence.reconcile() if startup else evidence.sweep()
    try:
        with locked_volume(root, shared=True) as volume:
            volume.check_space([], reserve)
    except StoragePressure:
        return "low_space"
    return "damaged" if result.damaged else "ok"


class CameraWorker:
    """One serialized scanner, tracker and SQL writer. Ticks continue in silence."""

    def __init__(self, config, source, pool, store):
        self.source, self.store = source, store
        self.scanner = Scanner(config, pool)
        self.tracker = Tracker(store.camera)
        self.recorder = TrackRecorder(store)
        self.counts = Counter()
        self.status = "waiting"
        self.last_sample = self.last_scan = None

    async def process(self, frame):
        self.last_sample = frame.received_at
        start = millis()
        remaining = MAX_AGE_MS - (
            start - min(frame.observed_ms, frame.sample.header.arrival_ms)
        )
        deadline = asyncio.get_running_loop().time() + min(SCAN_MS, remaining) / 1000
        try:
            scan = await self.scanner.scan(
                frame, current=self.source.current, deadline=deadline
            )
        except (StaleFrame, asyncio.TimeoutError, RuntimeError, ValueError):
            update = self.tracker.gap(frame.timestamp())
        else:
            update = self.tracker.update(scan)
            if scan.calls:
                self.last_scan = utcnow()
                self.counts["tiles"] += scan.calls
                self.counts["scan_ms"] += millis() - start
        self.counts[update.coverage] += 1
        try:
            await asyncio.to_thread(self.recorder.observe, update)
        except StaleFrame:
            self.counts["expired"] += 1
        if isinstance(self.source, LegacySource):
            self.source.complete(update)

    async def run(self, stopping):
        loop = asyncio.get_running_loop()
        tick = loop.time() + TICK_S
        ended = False
        while not stopping.is_set():
            if loop.time() >= tick:
                await asyncio.to_thread(self.store.tick)
                tick = loop.time() + TICK_S
            if ended:
                await asyncio.sleep(TICK_S)
                continue
            try:
                frame = await asyncio.wait_for(self.source.next(), tick - loop.time())
            except asyncio.TimeoutError:
                continue
            if frame is None:
                ended = True
                self.status = "ended"
                continue
            self.status = "running"
            try:
                await self.process(frame)
            except asyncio.CancelledError:
                if not stopping.is_set():
                    raise
                break
            del frame
        for track in self.tracker.stop():
            await asyncio.to_thread(self.recorder.end, track)

    def health(self, now):
        legacy = isinstance(self.source, LegacySource)
        status = self.status
        if status == "running" and self.last_sample + timedelta(seconds=3) < now:
            status = "idle" if legacy else "stalled"
        if (
            not legacy
            and status == "waiting"
            and any(b.gaps for b in self.source.buffers.values())
        ):
            status = "stalled"
        return {
            "producer": "legacy" if legacy else "fixture",
            "status": status,
            "last_sample": self.last_sample,
            "last_scan": self.last_scan,
            "counts": dict(self.counts),
            "comparison": dict(self.source.counts) if legacy else {},
        }


class Shadow:
    def __init__(self, dsn, settings: Settings, inventory: Inventory, root: Path):
        self.dsn, self.settings, self.inventory, self.root = (
            dsn,
            settings,
            inventory,
            root,
        )
        self.stopping = asyncio.Event()
        self.cameras = {}
        self.sources = {}
        self.tasks = []
        self.failure = None
        self.broker = "offline"
        self.storage = "pending"
        self.sweeps = 0

    def health(self):
        now = utcnow()
        cameras = {key: worker.health(now) for key, worker in self.cameras.items()}
        degraded = (
            not self.pool.healthy()
            or self.broker != "connected"
            or self.storage != "ok"
            or any(c["status"] == "stalled" for c in cameras.values())
        )
        return {
            "schema_version": 1,
            "mode": "shadow",
            "revision": self.revision,
            "status": "stopped"
            if self.stopping.is_set()
            else "degraded"
            if degraded
            else "ok",
            "failure": self.failure,
            "observed_at": now,
            "expires_at": now + timedelta(seconds=5),
            "backend": self.pool.active,
            "reason": self.pool.reason,
            "pool_counts": dict(self.pool.counts),
            "broker": self.broker,
            "storage": self.storage,
            "sweeps": self.sweeps,
            "cameras": cameras,
        }

    async def _guard(self, operation):
        try:
            await operation
        except Exception:  # noqa: BLE001 - protect service diagnostics
            # Never log native, SQL or endpoint diagnostics. Relinquish all
            # producers on a lost lease, revision fence or failed writer.
            self.failure = "supervisor_failed"
            self.stopping.set()

    async def _watch(self, leader, evidence):
        loop = asyncio.get_running_loop()
        sweep = loop.time() + SWEEP_S
        while not self.stopping.is_set():
            state = await asyncio.to_thread(SettingsStore(leader).status)
            if state.active != self.revision:
                raise RevisionConflict("shadow revision changed")
            if loop.time() >= sweep:
                self.storage = await asyncio.to_thread(
                    maintain, evidence, self.root, self.inventory.reserve_bytes
                )
                self.sweeps += 1
                sweep = loop.time() + SWEEP_S
            await asyncio.sleep(TICK_S)

    async def _publish(self, feed, client):
        publish = mqtt_publisher(client)
        while not self.stopping.is_set():
            if client.is_connected():
                try:
                    sent = await asyncio.to_thread(feed.publish_one, publish)
                except (OSError, RuntimeError, ValueError):
                    self.broker = "unacknowledged"
                else:
                    self.broker = "connected"
                    if sent:
                        continue
            else:
                self.broker = "offline"
            await asyncio.sleep(0.2)

    @asynccontextmanager
    async def supervise(self, models: Path, fixtures: Path, client):
        configs = {
            k: v
            for k, v in resolve(self.settings, self.inventory).items()
            if v.camera.enabled
        }
        backends = {c.camera.detector.preferred for c in configs.values()}
        if self.settings.mode != "shadow" or len(backends) != 1 or self.tasks:
            raise ValueError("expected enabled shadow cameras sharing one pool")
        paths = {
            (c.binding.ref, role): fixtures / f"{c.binding.ref}.{role}.mkv"
            for c in configs.values()
            for role in ("sub", "main")
        }
        streams = fixture_streams(self.settings, self.inventory, paths)
        async with AsyncExitStack() as stack:

            async def database():
                db = await asyncio.to_thread(connect, self.dsn)
                stack.callback(db.close)
                return db

            leader = await database()
            self.revision = await asyncio.to_thread(
                claim, leader, self.settings, self.inventory
            )
            evidence = await asyncio.to_thread(
                EvidenceStore,
                await database(),
                self.root,
                self.inventory,
                self.revision,
            )
            self.storage = await asyncio.to_thread(
                maintain,
                evidence,
                self.root,
                self.inventory.reserve_bytes,
                startup=True,
            )
            feed = VisitFeed(await database())
            cpu = await asyncio.to_thread(
                CpuDetector, models / "ssd_mobilenet_v1_12.onnx"
            )
            self.pool = await stack.enter_async_context(
                CoralPool(
                    configs,
                    Path("/opt/coral/bin/python") if "coral_usb" in backends else None,
                    models / "ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite",
                    cpu,
                )
            )
            for key, config in configs.items():
                writer = await asyncio.to_thread(
                    VisitStore, await database(), key, self.revision
                )
                await asyncio.to_thread(writer.recover)
                if config.binding.adapter == "legacy":
                    source = LegacySource(key, config.capture.detect_fps)
                    self.sources[config.binding.ref] = source
                else:
                    source = Supervisor([s for s in streams if s.camera == key])
                self.cameras[key] = CameraWorker(config, source, self.pool, writer)

            for camera in self.cameras.values():
                if isinstance(camera.source, Supervisor):
                    await stack.enter_async_context(camera.source)

            operations = [self._watch(leader, evidence), self._publish(feed, client)]
            operations.extend(c.run(self.stopping) for c in self.cameras.values())
            self.tasks = [asyncio.create_task(self._guard(op)) for op in operations]
            try:
                yield self
            finally:
                self.stopping.set()
                for camera in self.cameras.values():
                    camera.scanner.stop()
                await asyncio.gather(
                    *(c.source.stop() for c in self.cameras.values()),
                    return_exceptions=True,
                )
                await asyncio.gather(*self.tasks, return_exceptions=True)
