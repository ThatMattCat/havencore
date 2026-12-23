"""Exclusive shadow or single-camera pilot supervisor. Nothing in the API factory starts this loop."""

import asyncio
from collections import Counter
from contextlib import AsyncExitStack, asynccontextmanager
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import psycopg
from psycopg.rows import dict_row

from .clear_detector import ClearDetector
from .coral import CoralPool, CoverageGap
from .cpu import CpuDetector
from .detection import SCAN_MS, Scanner, StaleFrame
from .evidence import EvidenceStore
from .face_socket import SocketMatcher
from .faces import FACE_BATCH_MS, FaceSelector
from .ha import HAInbox
from .ingest import Limits, Supervisor, probe
from .legacy import LegacySource, millis
from .media_volume import StoragePressure, locked_volume
from .microphone import Microphone
from .pilot import Pilot
from .recorded_replay import RecordedReplay
from .replay_evidence import ReplayEvidence
from .settings import FRAME_MAX_AGE_MS, Inventory, Settings, resolve
from .settings_io import SettingsError
from .settings_store import RevisionConflict, SettingsStore
from .sound_context import SoundGroups
from .tracking import Tracker
from .video import bind_stream
from .visit_feed import VisitFeed, mqtt_publisher, utcnow
from .visit_recording import VisitRecording
from .visit_replay import PilotReplay
from .visit_tracks import TrackRecorder
from .visits import VisitStore

FACE_WAIT_MS = 220
TICK_S = 0.5
SWEEP_S = 60


def connect(dsn, *, readonly=False):
    db = psycopg.connect(dsn, autocommit=True, connect_timeout=3)
    db.execute("SET statement_timeout=3000; SET lock_timeout=1500")
    if readonly:
        db.execute("SET default_transaction_read_only=on")
    return db


def claim(db, settings, inventory, managed):
    # Held by a dedicated session until every worker and reader has drained.
    if not db.execute("SELECT pg_try_advisory_lock(714265, 1)").fetchone()[0]:
        raise RuntimeError("shadow supervisor already running")
    store = SettingsStore(db)
    store.initialize()
    revision = store.status().active
    if not revision:
        if settings.mode != "shadow":
            raise RevisionConflict("publish pilot settings first")
        return store.publish(0, "shadow", settings, inventory, {}).active, settings
    # A stale container restart must never undo a stop or a stronger mask.
    active = store.read(revision)
    if active.model_dump(exclude_unset=True) != settings.model_dump(exclude_unset=True):
        base, digest = db.execute(
            "SELECT setup_base, media_inventory FROM camera_settings_state"
        ).fetchone()
        if (
            not managed
            or not base
            or digest != inventory.media_revision
            or (
                store.read(base).model_dump(exclude_unset=True)
                != settings.model_dump(exclude_unset=True)
            )
        ):
            raise RevisionConflict("shadow settings changed")
    return revision, active


def maintain(evidence, root, reserve, *, startup=False):
    result = evidence.reconcile() if startup else evidence.sweep()
    try:
        with locked_volume(root, shared=True) as volume:
            volume.check_space([], reserve)
    except StoragePressure:
        return "low_space"
    return "damaged" if result.damaged else "ok"


async def analyze(frame, current, scanner, tracker, counts, start, lag_ms):
    """Shared analysis for the service and the no-writer stream trial."""
    remaining = FRAME_MAX_AGE_MS - lag_ms
    deadline = asyncio.get_running_loop().time() + min(SCAN_MS, remaining) / 1000
    try:
        scan = await scanner.scan(frame, current=current, deadline=deadline)
    except (StaleFrame, asyncio.TimeoutError, RuntimeError, ValueError) as error:
        if isinstance(error, asyncio.TimeoutError):
            counts["timeouts"] += 1
        elif isinstance(error, CoverageGap) and str(error) == "rate_limited":
            counts["rate_limited"] += 1
        update = tracker.gap(frame.timestamp())
    else:
        update = tracker.update(scan)
        if scanner.activity and scan.reason == "followup":
            counts["followup"] += 1
        if scan.repeated:
            counts["repeated"] += 1
        if scan.calls:
            counts["scans"] += 1
            counts["tiles"] += scan.calls
            counts["scan_ms"] += millis() - start
    counts[update.coverage] += 1
    if scanner.activity:
        counts.update(scanner.activity.counts)
        scanner.activity.counts.clear()
        for association in update.associations:
            counts[association.detection.label + "_" + association.reason] += 1
        if any(
            a.detection.label == "person" and a.reason == "match"
            for a in update.associations
        ):
            counts["person_frames"] += 1
            counts["person_latency_ms"] += millis() - frame.sample.header.arrival_ms
    return update


class CameraWorker:
    """One serialized scanner, tracker and SQL writer. Ticks continue in silence."""

    def __init__(
        self,
        config,
        source,
        pool,
        store,
        sound_groups,
        inlet,
        *,
        matcher=None,
        clear=None,
        evidence=None,
        load=None,
    ):
        self.config = config
        self.load = load
        self.cycle = asyncio.Lock()
        self.retired = False
        self.tasks = []
        self.source, self.store = source, store
        self.ref = config.binding.ref
        self.producer = config.binding.adapter
        self.replay = None
        self.faces = self._face_job = self._face_visit = None
        plane = None
        private = (store.mode == "replay" and self.producer == "fixture") or (
            store.pilot and self.producer == "rtsp"
        )
        if config.camera.clear_replay and (
            not store.pilot
            or config != store.path_config
            or not store.clear_replay
            or matcher is not None
            or evidence is not None
            or not isinstance(source, Supervisor)
        ):
            raise ValueError("Clear replay requires a private history-only supervisor")
        if config.camera.local_recording and (
            not store.pilot
            or config != store.path_config
            or config.masks
            or not store.history_only
            or evidence is None
            or matcher is not None
            or clear is not None
            or not isinstance(source, Supervisor)
        ):
            raise ValueError("local recording requires an unmasked private pilot")
        if matcher is not None:
            if (
                not private
                or (store.pilot and matcher.pilot is not store.pilot)
                or config != store.face_config
                or source is None
            ):
                raise ValueError("face matching requires an opted-in private writer")
            plane = config.camera.recognition.calibration(store.camera)
            self.faces = FaceSelector(plane, source, matcher)
        if source is not None:
            self.scanner = Scanner(config, pool, load=load)
            self.tracker = Tracker(store.camera)
            self.recorder = TrackRecorder(store, plane)
        if clear is not None:
            self.replay = PilotReplay(
                self.recorder,
                source,
                clear,
                self.cycle,
                load=load.cameras[store.camera] if load else None,
            )
        self.ha = (
            HAInbox(config.camera.ha_inputs, inlet)
            if store.mode == "shadow"
            else HAInbox([])
        )
        self.microphone = Microphone(config.camera.audio, sound_groups)
        self.counts = Counter()
        if config.camera.clear_replay and not self.replay:
            self.counts["clear_unavailable"] += 1
        self.status = "waiting" if source is not None else "sensor_only"
        self.started_at = utcnow()
        self.last_sample = self.last_scan = self.lag_ms = None
        self.recording = None
        self.events = None
        self.deferred = None
        self.evidence = evidence
        if evidence is not None and (
            not private
            or store.pilot is not evidence.pilot
            or source is None
            or not (config.camera.media.save_stills or config.camera.media.save_clips)
            or not store.run_id
            or store.run_id != evidence.visit_run
            or config != evidence.recording_config(store.camera, store.revision)
        ):
            raise ValueError("evidence requires an opted-in private writer")

    def retune(self, replacement):
        """Between frames, install fresh analysis under the new writer fence."""
        self.store.db.close()
        self.config, self.store = replacement.config, replacement.store
        self.ha.pending.clear()
        self.ha = replacement.ha
        self.microphone.pending.clear()
        if self.source:
            self.scanner.stop()
            self.scanner = replacement.scanner
            self.tracker = replacement.tracker
            self.recorder = replacement.recorder

    @property
    def video_start_ms(self):
        if self.producer == "fixture":
            return self.source.buffers[self.store.camera, "sub"].start_ms
        return None

    @property
    def epoch(self):
        if self.source is None:
            return 1
        if isinstance(self.source, LegacySource):
            return self.source.epoch
        return self.source.buffers[self.store.camera, "sub"].epoch

    async def process(self, frame):
        self.status = "running"
        self.last_sample = frame.received_at
        start = millis()
        self.lag_ms = start - min(frame.observed_ms, frame.sample.header.arrival_ms)
        update = await analyze(
            frame,
            self.source.current,
            self.scanner,
            self.tracker,
            self.counts,
            start,
            self.lag_ms,
        )
        if update.coverage in ("empty", "observed"):
            self.last_scan = utcnow()
        try:
            visit = await asyncio.to_thread(self.recorder.observe, update)
        except StaleFrame:
            self.counts["expired"] += 1
            if self.replay:
                self.replay.interrupt()
            if self.faces:
                self.faces.reset()
        else:
            if self.load and self.recorder.recorded:
                self.load.reported(self.store.camera)
            if self.replay:
                self.replay.observe(frame, update)
            if self.events:
                self.events.observe(visit, update, self.recorder.recorded, millis())
            if self.recording:
                self.recording.observe(visit, update, self.recorder.recorded)
            if self.faces:
                if visit != self._face_visit:
                    self.faces.reset()
                    self._face_visit = visit
                self.faces.observe(update, frame)
                if self._face_job and self._face_job.done():
                    self._face_job.result()
                    self._face_job = None
                if self.faces.pending and self._face_job is None:
                    self._face_job = asyncio.create_task(self._resolve_faces())
        if isinstance(self.source, LegacySource):
            self.source.complete(update)

    async def _save_face(self, decision):
        revisions = decision.revisions
        if not revisions or self.retired:
            return False
        try:
            owner = await asyncio.to_thread(
                self.recorder.face,
                decision,
                model_revision=revisions.model,
                gallery_revision=revisions.gallery,
            )
            if owner and self.recording:
                self.recording.face(owner, decision)
            return bool(owner)
        except StaleFrame:
            return False

    async def _resolve_faces(self):
        while self.faces.pending:
            # Prepare under supervisor admission while more packets arrive.
            ready = asyncio.get_running_loop().time() + FACE_WAIT_MS / 1000
            if self.recording:
                await self.recording.before_prepare(ready)
            await self.faces.resolve(
                ready=ready,
                deadline=ready + FACE_BATCH_MS / 1000,
                cycle=self.cycle,
                save=self._save_face,
            )

    async def run(self, stopping):
        replay_task = None
        if self.config.camera.local_recording:
            self.events = VisitRecording(
                self.source, self.evidence, self.config, stopping
            )
            if self.deferred:
                replay_task = asyncio.create_task(self.deferred.run(self.events))
        elif self.evidence is not None:
            self.recording = ReplayEvidence(
                self.source, self.evidence, self.config, stopping
            )
        try:
            await self._scan_loop(stopping)
        except BaseException:
            if self.recording or self.events:
                stopping.set()
            raise
        finally:
            if self.load and self.source is not None:
                self.load.observe(self.store.camera, None, 0)
            if self.replay:
                async with self.cycle:
                    self.replay.stop()
            if self.faces:
                self.faces.stop()
                if self._face_job:
                    await asyncio.gather(self._face_job, return_exceptions=True)
            if self.recording:
                await self.recording.finish()
            if self.events:
                await self.events.finish()
            if replay_task:
                await replay_task
        self.ha.pending.clear()
        if self.source is not None and not self.retired and not self.store.pilot:
            for track in self.tracker.stop():
                await asyncio.to_thread(self.recorder.end, track)

    async def _scan_loop(self, stopping):
        loop = asyncio.get_running_loop()
        tick = loop.time() + TICK_S
        ended = self.source is None
        while not stopping.is_set():
            async with self.cycle:
                if self.retired:
                    return
                await self.ha.drain(self.store)
                if stopping.is_set():
                    break
                await self.microphone.drain(self.store)
                if not stopping.is_set() and loop.time() >= tick:
                    preview = self.epoch if self.producer == "rtsp" else None
                    live = await asyncio.to_thread(
                        self.store.tick, preview_epoch=preview
                    )
                    if self.events:
                        self.events.tick(live, millis())
                    if self.replay:
                        await self.replay.check_pending()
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
                if self.faces or self.recording:
                    # Finite replay. Flush the last views before ending the tracks.
                    if self._face_job:
                        await self._face_job
                    break
                continue
            try:
                async with self.cycle:
                    if self.retired:
                        return
                    await self.process(frame)
            except asyncio.CancelledError:
                if not stopping.is_set():
                    raise
                break
            del frame

    def stream_metrics(self):
        if self.source is None:
            return None
        if isinstance(self.source, LegacySource):
            pending, reader = self.source.pending, self.source.counts
        else:
            buffer = self.source.buffers[self.store.camera, "sub"]
            pending, reader = len(buffer.pending), buffer.counts
        c = self.counts
        return {
            "target_fps": self.config.capture.detect_fps,
            "preferred": self.config.camera.detector.preferred,
            "lag_ms": self.lag_ms,
            "samples": sum(c[k] for k in ("empty", "observed", "quiet", "gap")),
            "repeated": c["repeated"],
            "scans": c["scans"],
            "mean_scan_ms": round(c["scan_ms"] / c["scans"]) if c["scans"] else None,
            "gaps": c["gap"],
            "timeouts": c["timeouts"],
            "rate_limited": c["rate_limited"],
            "pending": pending,
            "overwritten": reader["overwritten"],
        }

    def policy_facts(self):
        """Describe the installed evaluators, including the exact dwell timers."""
        spatial = self.recorder.spatial if self.source is not None else None
        audio = self.microphone.audio
        return {
            "objects": sorted(self.config.objects),
            "sounds": sorted(audio.classes) if audio.enabled else [],
            "ha": sorted(set(self.ha.labels.values()) - {"main", "sub"}),
            "recognition": self.faces is not None
            or bool((self.replay or self.deferred) and self.store.face_config),
            "zones": spatial.thresholds if spatial else {},
            "lines": sorted(line.id for line in spatial.options.lines)
            if spatial
            else [],
        }

    def health(self, now):
        legacy = isinstance(self.source, LegacySource)
        status = self.status
        if status == "running" and self.last_sample + timedelta(seconds=3) < now:
            status = "idle" if legacy else "stalled"
        # Neither an HA heartbeat nor a good preview vouches for main.
        if (
            self.producer == "rtsp"
            and status == "running"
            and not self.source.healthy()
        ):
            status = "waiting"
        if (
            isinstance(self.source, Supervisor)
            and status == "waiting"
            and any(b.gaps for b in self.source.buffers.values())
        ):
            status = "stalled"
        counts = dict(self.counts)
        if self.events:
            counts.update(
                {f"recording_{key}": n for key, n in self.events.health().items()}
            )
        if self.deferred:
            counts.update(
                {f"replay_{key}": n for key, n in self.deferred.counts.items()}
            )
        if self.replay:
            counts.update({f"clear_{key}": n for key, n in self.replay.counts.items()})
        if self.faces:
            # Private counters only. Do not expose keys, geometry or matcher replies.
            counts.update({f"face_{key}": n for key, n in self.faces.counts.items()})
        return {
            "producer": self.producer,
            "started_at": self.started_at,
            "stream": self.stream_metrics(),
            "recognition": self.source.recognition() if legacy else None,
            "status": status,
            "last_sample": self.last_sample,
            "last_scan": self.last_scan,
            "counts": counts,
            "comparison": dict(self.source.counts) if legacy else {},
            "ha": self.ha.health(now),
            "audio": self.microphone.health(),
        }


class Shadow:
    def __init__(
        self,
        dsn,
        settings: Settings,
        inventory: Inventory,
        root: Path,
        *,
        managed=False,
        endpoints: Path | None = None,
        pilot: Pilot | None = None,
    ):
        self.pilot = pilot
        self.managed = managed
        self.endpoints = endpoints
        self.seed = settings
        self.changes = asyncio.Lock()
        self.dsn, self.settings, self.inventory, self.root = (
            dsn,
            settings,
            inventory,
            root,
        )
        self.stopping = asyncio.Event()
        self.cameras = {}
        self.sound_groups = SoundGroups()
        self.sources = {}
        self.tasks = []
        self.failure = None
        self.history_only = any(c.history_only for c in settings.cameras)
        self.broker = "offline"
        self.storage = "pending"
        self.sweeps = 0

    async def checked_health(self):
        result = self.health()
        # Only the authenticated read API needs this. Keep setup and public
        # health projections independent of private policy capabilities.
        for key, worker in self.cameras.items():
            result["cameras"][key]["policy_facts"] = worker.policy_facts()
        if self.pilot and self.cameras and not self.stopping.is_set():
            try:
                await asyncio.to_thread(self.pilot.current)
            except (RevisionConflict, OSError, psycopg.Error):
                self.stopping.set()
            if self.stopping.is_set():
                result["status"] = "stopped"
            else:
                key = self.pilot.pin.camera
                writer = self.cameras[key].store
                result["cameras"][key].update(
                    run_id=writer.run_id,
                    delivery_authorized=writer.origin["delivery_authorized"],
                )
        return result

    def health(self):
        now = utcnow()
        cameras = {key: worker.health(now) for key, worker in self.cameras.items()}
        degraded = (
            (self.pool is not None and not self.pool.healthy())
            or (not self.history_only and self.broker != "connected")
            or any(
                worker.config.camera.clear_replay
                and (not worker.replay or not worker.replay.backend.healthy())
                for worker in self.cameras.values()
            )
            or any(
                worker.deferred
                and (
                    not worker.deferred.backend or not worker.deferred.backend.healthy()
                )
                for worker in self.cameras.values()
            )
            or any(
                worker.events and worker.events.main is None
                for worker in self.cameras.values()
            )
            or self.storage != "ok"
            or any(c["status"] == "stalled" for c in cameras.values())
            or any(
                c["audio"]["status"] == "unavailable"
                or c["audio"]["flag"] in ("silence", "clipping")
                for c in cameras.values()
            )
            or any(
                item["status"] != "available"
                for c in cameras.values()
                for item in c["ha"]["inputs"]
            )
        )
        return {
            "schema_version": 1,
            "mode": self.settings.mode,
            "revision": self.revision,
            "status": "stopped"
            if self.stopping.is_set()
            else "degraded"
            if degraded
            else "ok",
            "failure": self.failure,
            "observed_at": now,
            "expires_at": now + timedelta(seconds=5),
            "backend": self.pool.active if self.pool else "sensor_only",
            "reason": self.pool.reason if self.pool else "no_video_configured",
            "paused": [c.id for c in self.settings.cameras if not c.enabled],
            "pool_counts": dict(self.pool.counts) if self.pool else {},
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

    async def _watch(self, leader):
        loop = asyncio.get_running_loop()
        sweep = loop.time() + SWEEP_S
        while not self.stopping.is_set():
            self.sound_groups.expire(millis())
            async with self.changes:
                state = await asyncio.to_thread(SettingsStore(leader).status)
                if state.active != self.revision:
                    raise RevisionConflict("shadow revision changed")
                if self.pilot:
                    if self.cameras:
                        await asyncio.to_thread(self.pilot.current)
                    else:
                        self.pilot.check_guard()
                if loop.time() >= sweep:
                    self.storage = await asyncio.to_thread(
                        maintain, self.evidence, self.root, self.inventory.reserve_bytes
                    )
                    for camera in self.cameras.values():
                        if camera.replay:
                            async with camera.cycle:
                                await camera.replay.check_pending()
                    self.sweeps += 1
                    sweep = loop.time() + SWEEP_S
            await asyncio.sleep(TICK_S)

    async def _stop_microphones(self):
        # Do not wait for HTTP shutdown, video readers or visit ticks to drain.
        await self.stopping.wait()
        for camera in self.cameras.values():
            camera.microphone.stop()
        self.sound_groups.recent.clear()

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

    def inlet(self, binding):
        return binding.ha_inputs or next(
            (c.ha_inputs for c in self.seed.cameras if c.id == binding.camera), []
        )

    def stream(self, binding, role, reverse, capture, masks):
        return bind_stream(
            binding,
            role,
            reverse=reverse,
            capture=capture,
            masks=masks,
            paths={
                (binding.ref, r): self.fixtures / f"{binding.ref}.{r}.mkv"
                for r in ("sub", "main")
            },
            endpoints=self.endpoints,
        )

    def streams(self, config):
        # Only open the selected camera. A missing peer must never block pause.
        if not config.camera.enabled or config.binding.adapter not in (
            "fixture",
            "rtsp",
        ):
            return []

        def bind(role):
            return self.stream(
                config.binding,
                role,
                config.camera.reverse_streams,
                config.capture,
                config.masks,
            )

        streams = [bind("sub")]
        if config.capture.pre_roll_s:
            try:
                main = bind("main")
            except SettingsError:
                if not config.camera.history_only:
                    raise
            else:
                if not config.camera.history_only or main.source != streams[0].source:
                    streams.append(main)
        return streams

    async def _ensure_pool(self, backend):
        if self.pool is not None:
            if self.pool.manifest.adapter_id != backend:
                raise SettingsError("detector must match the shared pool")
            return
        cpu = await asyncio.to_thread(
            CpuDetector, self.models / "ssd_mobilenet_v1_12.onnx"
        )
        self.pool = await self.stack.enter_async_context(
            CoralPool(
                [self.pilot.pin.camera]
                if self.pilot
                else [s.camera for s in self.inventory.sources if s.video],
                Path("/opt/coral/bin/python") if backend == "coral_usb" else None,
                self.models / "ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite",
                cpu,
                monitor=True,
            )
        )

    def keep_readers(self, config):
        worker = self.cameras.get(config.camera.id)
        return bool(
            worker
            and config.camera.enabled
            and worker.config.camera.source == config.camera.source
            and worker.config.mask_revision == config.mask_revision
            and worker.config.capture.detect_fps == config.capture.detect_fps
            and (
                worker.config.capture == config.capture
                or not (worker.config.capture.pre_roll_s or config.capture.pre_roll_s)
            )
            and worker.config.camera.audio == config.camera.audio
        )

    def _worker(self, config, streams, writer, evidence=None, *, clear=None):
        if streams is None:
            source = self.cameras[writer.camera].source
        elif not config.binding.video:
            source = None
        elif config.binding.adapter == "legacy":
            source = LegacySource(writer.camera, config.capture.detect_fps)
        else:
            source = Supervisor(
                streams,
                Limits(decoders=1, wait_for_keyframe=True)
                if writer.history_only
                else None,
            )
        return CameraWorker(
            config,
            source,
            self.pool,
            writer,
            self.sound_groups,
            self.inlet(config.binding),
            matcher=SocketMatcher(self.pilot.directory, pilot=self.pilot)
            if self.pilot and writer.face_config and not writer.history_only
            else None,
            evidence=evidence,
            clear=clear,
            load=self.pool.load if self.pool and source is not None else None,
        )

    async def _start(self, worker):
        if isinstance(worker.source, Supervisor):
            await worker.source.__aenter__()
        elif isinstance(worker.source, LegacySource):
            self.sources[worker.ref] = worker.source
        self.cameras[worker.store.camera] = worker
        operations = [worker.run(self.stopping)]
        if worker.replay:
            operations.append(worker.replay.run())
        if worker.microphone.audio.enabled and not self.stopping.is_set():
            operations.append(
                worker.microphone.run(
                    self.models, self.fixtures, worker, endpoints=self.endpoints
                )
            )
        worker.tasks = [asyncio.create_task(self._guard(op)) for op in operations]

    def _publish_camera(self, db, draft, config, streams, name, restore):
        """Fence old work and construct the replacement before the pointer commits."""
        key = config.camera.id
        store = SettingsStore(db)
        with db.transaction(), db.cursor(row_factory=dict_row) as cur:
            state = store._claim(self.revision)
            (base,) = db.execute(
                "SELECT setup_base FROM camera_settings_state"
            ).fetchone()
            state = store._activate(state, name, draft, self.inventory, {}, restore)
            db.execute(
                "UPDATE camera_settings_state SET setup_base=%s",
                (base or self.revision,),
            )
            if config.camera.enabled:
                writer = VisitStore(db, key, state.active, inventory=self.inventory)
                writer.recover_locked(cur, self.session_id)
                return self._worker(config, streams, writer)
            if previous := self.cameras.get(key):
                if visit := previous.store._live(cur):
                    previous.store._close(cur, visit, "restart")
                cur.execute("DELETE FROM camera_visit_streams WHERE camera=%s", (key,))
            return None

    async def apply(self, draft, key, name, restore=None):
        """Called under changes. Quiesce writers at frame boundaries, leaving peer readers up."""
        if self.pilot or draft.mode != "shadow":
            raise RevisionConflict("pilot changes require offline approval")
        configs = resolve(draft, self.inventory)
        config = configs[key]
        streams = []
        if self.keep_readers(config):
            streams = None
        elif config.camera.enabled and config.binding.video:
            streams = self.streams(config)
            # Probe exactly the inputs we will install, within a single open
            # deadline. Drain both children on failure before releasing changes.
            results = await asyncio.gather(
                *(probe(s) for s in streams), return_exceptions=True
            )
            for result in results:
                if isinstance(result, BaseException):
                    raise result
            await self._ensure_pool(config.camera.detector.preferred)
        db = await asyncio.to_thread(connect, self.dsn)
        try:
            async with AsyncExitStack() as locks:
                for worker in self.cameras.values():
                    await locks.enter_async_context(worker.cycle)
                if self.stopping.is_set():
                    raise RevisionConflict("stopping")
                replacement = await asyncio.to_thread(
                    self._publish_camera, db, draft, config, streams, name, restore
                )
                self.revision += 1
                self.settings = draft
                self.evidence.reload(self.revision, configs)
                for other, peer in self.cameras.items():
                    if other != key:
                        peer.store.revision = self.revision
                if streams is None:
                    self.cameras[key].retune(replacement)
                    db = None
                    return
                previous = self.cameras.pop(key, None)
                if previous:
                    previous.retired = True
                    previous.microphone.stop()
                    previous.ha.pending.clear()
                    self.sources.pop(config.binding.ref, None)
                    if previous.source:
                        previous.scanner.stop()
                        await previous.source.stop()
                    mic = config.binding.microphone
                    self.sound_groups.recent = [
                        g for g in self.sound_groups.recent if mic not in g.microphones
                    ]
            if previous:
                await asyncio.gather(*previous.tasks)
                previous.store.db.close()
            if replacement:
                await self._start(replacement)
                db = None  # the new writer owns this connection
        finally:
            if db is not None:
                db.close()

    @asynccontextmanager
    async def supervise(self, models: Path, fixtures: Path, client):
        if (
            self.settings.mode != ("production" if self.pilot else "shadow")
            or self.tasks
            or (self.pilot and self.managed)
            or (
                not self.pilot
                and not self.managed
                and not any(c.enabled for c in self.settings.cameras)
            )
        ):
            raise ValueError("expected unused supervisor with matching mode")
        self.models, self.fixtures = models, fixtures
        self.pool = None
        self.session_id = uuid4()
        async with AsyncExitStack() as stack:
            self.stack = stack

            async def database():
                db = await asyncio.to_thread(connect, self.dsn)
                stack.callback(db.close)
                return db

            leader = await database()
            self.revision, self.settings = await asyncio.to_thread(
                claim, leader, self.settings, self.inventory, self.managed
            )
            configs = {
                k: c
                for k, c in resolve(self.settings, self.inventory).items()
                if c.camera.enabled
            }
            if self.pilot and not await asyncio.to_thread(
                self.pilot.claim, stack, leader, self.settings, self.stopping
            ):
                configs.clear()
                await asyncio.to_thread(
                    VisitStore.retire, leader, self.pilot.pin.camera, self.revision
                )
            backends = {
                c.camera.detector.preferred for c in configs.values() if c.binding.video
            }
            if len(backends) > 1 or (
                not configs and not self.managed and not self.pilot
            ):
                raise ValueError("expected enabled shadow cameras sharing one pool")
            self.evidence = await asyncio.to_thread(
                EvidenceStore,
                await database(),
                self.root,
                self.inventory,
                self.revision,
            )
            self.storage = await asyncio.to_thread(
                maintain,
                self.evidence,
                self.root,
                self.inventory.reserve_bytes,
                startup=True,
            )
            feed = None if self.history_only else VisitFeed(await database())
            if backends:
                await self._ensure_pool(next(iter(backends)))
            workers = []
            for key, config in configs.items():
                writer = await asyncio.to_thread(
                    VisitStore,
                    await database(),
                    key,
                    self.revision,
                    inventory=self.inventory,
                    pilot=self.pilot,
                )
                await asyncio.to_thread(writer.recover, session_id=self.session_id)
                evidence = None
                if self.pilot and writer.media_config:
                    evidence = await asyncio.to_thread(
                        EvidenceStore,
                        await database(),
                        self.root,
                        self.inventory,
                        self.revision,
                        visit_run=writer.run_id,
                        pilot=self.pilot,
                    )
                streams = self.streams(config)
                clear = None
                if writer.clear_replay and len(streams) == 2:
                    try:
                        clear = await asyncio.to_thread(
                            ClearDetector,
                            key,
                            self.models / "ssd_mobilenet_v1_12.onnx",
                            calls=self.pool.load.cameras[key].clear_calls,
                        )
                    except Exception:  # noqa: BLE001 - native session errors stay private
                        # The independent Fluent model is already loaded.
                        streams = streams[:1]
                camera = self._worker(config, streams, writer, evidence, clear=clear)
                if config.camera.recorded_replay:
                    files = await asyncio.to_thread(
                        EvidenceStore,
                        await database(),
                        self.root,
                        self.inventory,
                        self.revision,
                        visit_run=writer.run_id,
                        pilot=self.pilot,
                    )
                    camera.deferred = await asyncio.to_thread(
                        RecordedReplay,
                        files,
                        writer,
                        config,
                        self.models / "ssd_mobilenet_v1_12.onnx",
                        self.pool.load.cameras[key],
                    )
                workers.append(camera)
            operations = [
                self._watch(leader),
                self._stop_microphones(),
            ]
            if feed:
                operations.append(self._publish(feed, client))
            self.tasks = [asyncio.create_task(self._guard(op)) for op in operations]
            try:
                for camera in workers:
                    if self.pilot:
                        await asyncio.to_thread(self.pilot.current)
                    await self._start(camera)
                workers.clear()
                if (
                    self.pilot
                    and self.settings.owner == "legacy"
                    and self.settings.cameras[0].enabled
                ):
                    await self.pilot.switchback(stack)
                yield self
            finally:
                self.stopping.set()
                async with self.changes:
                    producers = [c for c in self.cameras.values() if c.source]
                    for camera in producers:
                        camera.scanner.stop()
                    await asyncio.gather(
                        *(c.source.stop() for c in producers), return_exceptions=True
                    )
                    for camera in self.cameras.values():
                        await asyncio.gather(*camera.tasks, return_exceptions=True)
                        camera.store.db.close()
                await asyncio.gather(*self.tasks, return_exceptions=True)
