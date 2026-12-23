"""Disposable walk measurements. No matcher service, visit store or media sink."""

import asyncio
import math
from collections import Counter

from .faces import FaceSelector
from .legacy import millis
from .shadow import FACE_BATCH_MS, FACE_WAIT_MS
from .walk_timing import TimingProbe


def percentiles(samples):
    values = sorted(samples)
    return {
        "samples": len(values),
        **{
            f"p{p}": round(values[math.ceil(p * len(values) / 100) - 1], 2)
            if values
            else None
            for p in (50, 95, 100)
        },
    }


class Discard:
    """Local end of the selector's delivery path. Never inspect or keep a head."""

    interface_version = 1

    def __init__(self):
        self.origins = {}
        self.covered = set()
        self.tracks = 0
        self.bytes = 0
        self.latency = []

    def healthy(self):
        return True

    async def match(self, camera, views):
        for head in views:
            track, arrival = self.origins[id(head)]
            if track not in self.covered:
                self.covered.add(track)
                self.tracks += 1
            self.bytes += len(head.rgb)
            self.latency.append(millis() - arrival)
        # Allow later views on this track. No face operation or decision writer.
        return {"outcome": "no_face", "reason": "diagnostic"}


class CropProbe(FaceSelector):
    def _append(self, sample, main, batches):
        super()._append(sample, main, batches)
        for key, group in batches.items():
            if group and group[-1].sub is sample.sub:
                self._matcher.origins[id(group[-1].head)] = (
                    key[0],
                    sample.sub.sample.header.arrival_ms,
                )


class TrackingWalk:
    """Measure anonymous preview tracks without opening another stream."""

    mode = "fluent"

    def __init__(self, sub, size, *, unchanged=None):
        self.unchanged = unchanged
        self.sub = sub
        self.readers = {"sub": sub}
        self.sizes = {"sub": size}
        self.eligible = set()
        self.tracks = 0
        self.failure = None
        self.stopped = False

    def check(self):
        if self.unchanged and not self.unchanged():
            self.failure = "config_changed"
        for role, buffer in self.readers.items():
            if buffer.epoch != 1:
                self.failure = "reset"
            elif buffer.dimensions and buffer.dimensions != self.sizes[role]:
                self.failure = "geometry"
        return not self.stopped and self.failure is None

    def observe(self, update, frame, active):
        if not self.check():
            return False
        for track in update.ended:
            self.eligible.discard(track.track_id)
        for a in update.associations:
            if a.identity_key and a.identity_key[0] not in self.eligible:
                self.eligible.add(a.identity_key[0])
                self.tracks += 1
        return True

    async def stop(self):
        self.stopped = True
        self.eligible.clear()

    def summary(self, counts: Counter):
        return {
            "mode": self.mode,
            "eligible_tracks": self.tracks,
            "person_frames": counts["person_frames"],
            "competing_matches": counts["vehicle_match"],
            "preview_overwrites": counts["preview_overwrites"],
            "scan_gaps": counts["gap"],
        }

    def successful(self, result):
        return self.failure is None


class Walk(TrackingWalk):
    """Paired timing with optional supervised crop measurements."""

    mode = "paired"

    def __init__(self, plane, source, crops, *, unchanged=None):
        super().__init__(
            source.buffers[plane.camera, "sub"], plane.sub, unchanged=unchanged
        )
        self.main = self.readers["main"] = source.buffers[plane.camera, "main"]
        self.sizes["main"] = plane.main
        if crops and (
            self.sub.stream.timing is None or self.main.stream.timing is None
        ):
            raise ValueError("missing timing")
        self.timing = TimingProbe(plane, source)
        self.sink = Discard()
        self.selector = CropProbe(plane, source, self.sink) if crops else None
        self.batches = []
        self.task = None

    def check(self):
        if self.task and self.task.done():
            self.task.result()
            self.task = None
        return super().check()

    def observe(self, update, frame, active):
        if not super().observe(update, frame, active):
            return
        self.timing.observe(frame, active)
        for track in update.ended:
            self.sink.covered.discard(track.track_id)
        if self.selector:
            self.selector.observe(update, frame)
        if not self.task and (
            self.timing.pending or self.selector and self.selector.pending
        ):
            self.task = asyncio.create_task(self.drain())

    async def drain(self):
        loop = asyncio.get_running_loop()
        while not self.stopped and self.sub.epoch == self.main.epoch == 1:
            if self.selector and self.selector.pending:
                ready = loop.time() + FACE_WAIT_MS / 1000
                self.sink.origins.clear()
                try:
                    await self.selector.resolve(
                        ready=ready, deadline=ready + FACE_BATCH_MS / 1000
                    )
                except asyncio.CancelledError:
                    self.selector.counts["cancelled"] += 1
                    raise
                self.batches.append(max(0, loop.time() - ready) * 1000)
            elif self.timing.pending:
                try:
                    await asyncio.wait_for(self.timing.sample(), FACE_BATCH_MS / 1000)
                except asyncio.TimeoutError:
                    self.timing.counts["timeouts"] += 1
                except asyncio.CancelledError:
                    self.timing.counts["cancelled"] += 1
                    raise
            else:
                break

    async def stop(self):
        await super().stop()
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None
        if self.selector:
            if self.selector.pending:
                self.selector.counts["pending_at_stop"] += 1
            self.selector.stop()
        self.timing.counts["pending"] = len(self.timing.pending)
        self.timing.pending.clear()
        self.timing.preview.clear()
        self.sink.origins.clear()
        self.sink.covered.clear()

    def summary(self, counts: Counter):
        ring = self.main.ring
        timing = self.timing.summary(self.failure)
        result = super().summary(counts) | {
            "timing": timing,
            "packet_gaps": ring.counts["gap"],
            "crops": None,
        }
        if self.selector:
            sub, main = self.sub.stream.timing, self.main.stream.timing
            agrees = None
            if timing["status"] == "measured":
                difference = timing["main_minus_sub_ms"] - (
                    main.delay_ms - sub.delay_ms
                )
                budget = timing["uncertainty_ms"] + sub.error_ms(0) + main.error_ms(0)
                agrees = abs(difference) <= budget
            result["crops"] = {
                "timing_agrees": agrees,
                "selector": {
                    k: n
                    for k, n in self.selector.counts.items()
                    if k not in ("no_face", "requests", "views")
                },
                "tracks_without_crop": self.tracks - self.sink.tracks,
                "delivered": len(self.sink.latency),
                "rgb_bytes": self.sink.bytes,
                "arrival_to_crop_ms": percentiles(self.sink.latency),
                "batch_ms": percentiles(self.batches),
            }
        return result

    def successful(self, result):
        return result["timing"]["status"] == "measured" and (
            not self.selector
            or (
                bool(result["crops"]["delivered"])
                and not result["crops"]["tracks_without_crop"]
                and result["crops"]["timing_agrees"]
            )
        )
