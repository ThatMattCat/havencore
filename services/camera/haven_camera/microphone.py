"""One disposable decoder/classifier per explicitly bound microphone."""

import asyncio
import json
from collections import deque
from contextlib import suppress
from datetime import timedelta
from typing import Literal

from .domain import Signal
from .legacy import millis
from .scenario import SoundClass
from .settings import Audio, Model, Unit
from .sound_context import MAX_REPORT_LAG_MS, WINDOW_MS, SoundGroups, SoundStamp
from .visit_feed import utcnow
from .visits import DEFAULT_POLICY
from .worker import worker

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
        self.pending.clear()
        self.flag = None
        # Revoke even during a blocked native read, resample or inference.
        if self.process and self.process.returncode is None:
            with suppress(ProcessLookupError):
                self.process.kill()

    async def run(self, models, fixtures, camera, origin):
        if self.status != "starting" or not self.audio.microphone:
            return
        request = {
            "model": str(models / "yamnet.onnx"),
            "source": str(fixtures / f"{self.audio.microphone}.audio.mkv"),
            "audio": self.audio.model_dump(exclude={"area", "zone"}),
            "origin": origin,
        }
        try:
            async with worker("haven_camera.audio_reader") as process:
                if self.status == "stopped":
                    return
                self.process = process
                process.stdin.write(json.dumps(request).encode())
                process.stdin.close()
                while self.status != "stopped":
                    line = await asyncio.wait_for(
                        process.stdout.readline(), 3 if self.windows else 8
                    )
                    if self.status == "stopped":
                        return
                    if line == b"end\n" and self.windows:
                        self.status = "ended"
                        return
                    window = Window.model_validate_json(line)
                    if window.end_ms != origin + WINDOW_MS + self.windows * HOP_MS:
                        raise ValueError("invalid microphone clock")
                    self._accept(window, camera.epoch, camera.video_start_ms)
        except (ValueError, OSError, asyncio.TimeoutError):
            if self.status != "stopped":
                self.status = "unavailable"
                self.pending.clear()
        finally:
            self.process = None

    def _accept(self, window, epoch, video_start_ms=None):
        age = millis() - window.end_ms
        if (
            self.status not in ("starting", "running")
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
            if len(self.pending) == self.pending.maxlen:
                self.dropped += 1
            stamp = SoundStamp(
                end_ms=window.end_ms,
                group_id=self.groups.assign(self.audio, label, window.end_ms),
                shared_playback=video_start_ms is not None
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
