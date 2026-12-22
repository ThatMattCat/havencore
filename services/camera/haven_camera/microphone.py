"""One disposable decoder/classifier per explicitly bound microphone."""

import asyncio
import json
from collections import deque
from contextlib import suppress
from datetime import timedelta
from typing import Literal
from uuid import uuid4

from .domain import Signal
from .legacy import millis
from .scenario import SoundClass
from .settings import Audio, Model, Unit
from .settings_store import RevisionConflict
from .sound_context import MAX_REPORT_LAG_MS, WINDOW_MS, SoundGroups, SoundStamp
from .video import endpoint
from .visit_feed import utcnow
from .visits import DEFAULT_POLICY
from .worker import backoff, worker

HOP_MS = 480
MAX_AGE = timedelta(seconds=DEFAULT_POLICY.reorder_s)


class Window(Model):
    end_ms: int
    flag: Literal["clear", "warming", "wind", "rain", "echo", "silence", "clipping"]
    scores: dict[SoundClass, Unit]


class Microphone:
    """The supervisor sees only selected onsets and bounded health metadata."""

    def __init__(self, audio: Audio, groups: SoundGroups | None = None):
        self.audio = audio.model_copy(deep=True)
        self.groups = groups or SoundGroups()
        self.status = "starting" if audio.enabled else "off"
        self.flag = self.process = None
        self.windows = self.dropped = 0
        self.pending = deque(maxlen=16)
        self._stopped = asyncio.Event()
        self._ready_ms = {}

    def health(self):
        return {
            "status": self.status,
            "flag": self.flag,
            "windows": self.windows,
            "pending": len(self.pending),
            "dropped": self.dropped,
        }

    def stop(self):
        if self.status == "off":
            return
        self.status = "stopped"
        self._stopped.set()
        self._ready_ms.clear()
        self.pending.clear()
        self.flag = None
        # Revoke even during a blocked native read, resample or inference.
        if self.process and self.process.returncode is None:
            with suppress(ProcessLookupError):
                self.process.kill()

    async def run(self, models, fixtures, camera, *, endpoints=None):
        if self.status != "starting" or not self.audio.microphone:
            return
        pilot = camera.store.pilot
        if pilot:
            config = camera.store.audio_config
            if (
                not config
                or config != camera.config
                or self.audio != config.camera.audio
            ):
                raise RevisionConflict("unapproved microphone")
            # Pin one private binding for this run. Never substitute fixture
            # audio, or pick up a changed endpoint during a reconnect.
            try:
                if endpoints is None:
                    raise ValueError("missing stream directory")
                source = endpoint(endpoints, config.binding.rtsp.audio.endpoint_ref)
            except ValueError:
                self.status = "unavailable"
                return
            origin = None
        else:
            source = fixtures / f"{self.audio.microphone}.audio.mkv"
            origin = camera.video_start_ms or millis()

        failures = 0
        while not self._stopped.is_set():
            before = self.windows
            try:
                async with worker("haven_camera.audio_reader") as process:
                    self.process = process
                    if self._stopped.is_set():
                        return
                    if pilot:
                        # Recheck even after a long retry sleep or process launch.
                        await asyncio.to_thread(pilot.current)
                    if self._stopped.is_set():
                        return
                    request = {
                        "model": str(models / "yamnet.onnx"),
                        "source": source.get_secret_value() if pilot else str(source),
                        "audio": self.audio.model_dump(exclude={"area", "zone"}),
                        "origin": origin,
                    }
                    process.stdin.write(json.dumps(request).encode())
                    process.stdin.close()
                    await self._read(process.stdout, camera, origin)
                    return
            except RevisionConflict:
                raise
            except (ValueError, OSError, asyncio.TimeoutError):
                if self._stopped.is_set():
                    return
                self.status, self.flag = "unavailable", None
                self.dropped += len(self.pending)
                self.pending.clear()
            finally:
                self.process = None
            if not pilot:
                return
            if self.windows - before >= 20:
                failures = 0
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._stopped.wait(), backoff(failures))
            failures += 1

    async def _read(self, pipe, camera, origin):
        # Count windows per decoder. Health totals survive reconnects.
        started = millis()
        expected = None if origin is None else origin + WINDOW_MS
        count = 0
        while not self._stopped.is_set():
            line = await asyncio.wait_for(pipe.readline(), 3 if count else 8)
            if self._stopped.is_set():
                return
            if line == b"end\n" and count and origin is not None:
                self.status = "ended"
                return
            window = Window.model_validate_json(line)
            if expected is None:
                # The live decoder anchors its first sample to local arrival.
                if window.end_ms - WINDOW_MS < started or window.scores:
                    raise ValueError("invalid first microphone window")
            elif window.end_ms != expected:
                raise ValueError("invalid microphone clock")
            self._accept(
                window, camera.epoch, camera.video_start_ms, live=origin is None
            )
            expected = window.end_ms + HOP_MS
            count += 1

    def _accept(self, window, epoch, video_start_ms=None, *, live=False):
        age = millis() - window.end_ms
        if (
            self._stopped.is_set()
            or self.status in ("off", "ended")
            or not 0 <= age <= MAX_REPORT_LAG_MS
            or not window.scores.keys() <= set(self.audio.classes)
            or (window.flag != "clear" and window.scores)
        ):
            raise ValueError("invalid microphone result")
        self.status, self.flag = "running", window.flag
        self.windows += 1
        received = utcnow()
        observed = received - timedelta(milliseconds=age + WINDOW_MS / 2)
        for label, score in window.scores.items():
            hours = self.audio.loud_hours_utc
            if label == "loud_change" and hours and observed.hour not in hours:
                continue
            # Preserve per-class cooldown when a live decoder restarts.
            if live:
                if window.end_ms < self._ready_ms.get(label, 0):
                    continue
                self._ready_ms[label] = window.end_ms + 1000 * self.audio.cooldown_s
            if len(self.pending) == self.pending.maxlen:
                self.dropped += 1
            stamp = SoundStamp(
                end_ms=window.end_ms,
                # A shared area cannot synchronize independent RTSP clocks.
                group_id=uuid4()
                if live
                else self.groups.assign(self.audio, label, window.end_ms),
                shared_playback=not live
                and video_start_ms is not None
                and window.end_ms - WINDOW_MS >= video_start_ms,
            )
            self.pending.append(
                (epoch, Signal("sound", label, score), observed, received, stamp)
            )

    async def drain(self, store):
        # Only the camera's serialized writer calls this. A stop invalidates
        # the remaining queue even if a preceding write is still in flight.
        for _ in range(8):
            if not self.pending:
                break
            epoch, signal, observed, received, stamp = self.pending.popleft()
            now = utcnow()
            if received > now or now - observed > MAX_AGE:
                self.dropped += 1
                continue
            await asyncio.to_thread(
                store.signal,
                epoch,
                signal,
                observed,
                received_at=received,
                sound_stamp=stamp,
                source=self.audio.microphone,
                producer="level/v1" if signal.label == "loud_change" else "yamnet/v1",
            )
