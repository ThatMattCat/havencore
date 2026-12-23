"""Private, event-loop-local load counters. No samples, identities or event log."""

from collections import Counter
from dataclasses import dataclass, field


@dataclass
class Latency:
    samples: int = 0
    total: float = 0
    peak: float = 0

    def add(self, ms):
        self.samples += 1
        self.total += ms
        self.peak = max(self.peak, ms)

    def read(self):
        return {
            "samples": self.samples,
            "mean": round(self.total / self.samples, 3) if self.samples else None,
            "max": round(self.peak, 3) if self.samples else None,
        }


class Occupancy:
    """Disjoint duration bands. A 2 -> 3 -> 2 transition is one overlap."""

    def __init__(self):
        self.level = self.peak = self.since = self.overlaps = 0
        self.entries = [0] * 4
        self.elapsed = [0.0] * 4

    def change(self, delta, now):
        before = self.level
        self.level += delta
        self.peak = max(self.peak, self.level)
        if before == 1 and self.level == 2:
            self.overlaps += 1
        if min(3, before) != min(3, self.level):
            if before:
                self.elapsed[min(3, before)] += now - self.since
            self.since = now
            if self.level:
                self.entries[min(3, self.level)] += 1

    def read(self, now):
        elapsed = self.elapsed.copy()
        if self.level:
            elapsed[min(3, self.level)] += now - self.since
        return {
            "current": self.level,
            "peak": self.peak,
            "overlaps": self.overlaps,
            "overlap_ms": round(sum(elapsed[2:]), 3),
            "bands": {
                name: {"entries": self.entries[i], "ms": round(elapsed[i], 3)}
                for i, name in enumerate(("one", "two", "three_plus"), 1)
            },
        }


@dataclass
class CameraLoad:
    waits: Latency = field(default_factory=Latency)
    reports: Latency = field(default_factory=Latency)
    calls: Counter = field(default_factory=Counter)
    clear_calls: Counter = field(default_factory=Counter)
    fallback: int = 0
    windows: int = 0
    onset: int | None = None
    clear_samples: int = 0
    clear_seconds: float = 0
    backlog_ms: int = 0
    finish: Latency = field(default_factory=Latency)

    def chunk(self, samples, seconds, backlog_ms):
        self.clear_samples += samples
        self.clear_seconds += seconds
        self.backlog_ms = max(self.backlog_ms, backlog_ms)

    def read(self):
        return {
            "wait_ms": self.waits.read(),
            "motion_windows": self.windows,
            "first_report_ms": self.reports.read(),
            "cpu_calls": self.calls["cpu"],
            "coral_calls": self.calls["coral_usb"],
            "fallback_scans": self.fallback,
            "clear_cpu_calls": self.clear_calls["cpu"],
            "clear_samples": self.clear_samples,
            "clear_samples_s": round(self.clear_samples / self.clear_seconds, 3)
            if self.clear_seconds
            else None,
            "clear_peak_backlog_ms": self.backlog_ms,
            "clear_finish_ms": self.finish.read(),
        }


class Load:
    """One lifetime per detector pool, bounded by its configured camera set."""

    def __init__(self, cameras, clock):
        self.clock = clock
        self.cameras = {name: CameraLoad() for name in cameras}
        self.motion = Occupancy()
        self.outstanding = Occupancy()
        self._until = {}

    def _expire(self, now):
        # Lazy expiry handles silence and polls after several different cutoffs.
        while self._until:
            name = min(self._until, key=self._until.get)
            if self._until[name] > now:
                break
            self.motion.change(-1, self._until.pop(name))
            self.cameras[name].onset = None

    def observe(self, name, started_ms, until_ms):
        now = self.clock() * 1000
        self._expire(now)
        camera = self.cameras[name]
        if started_ms is None or until_ms <= now:
            if name in self._until:
                self.motion.change(-1, now)
                del self._until[name]
                camera.onset = None
            return
        if name not in self._until:
            self.motion.change(1, now)
            camera.windows += 1
            camera.onset = started_ms
        self._until[name] = until_ms

    def reported(self, name):
        camera = self.cameras[name]
        if camera.onset is not None:
            now = self.clock() * 1000
            if now < self._until[name]:
                camera.reports.add(max(0, now - camera.onset))
            camera.onset = None

    def read(self, active=None):
        now = self.clock() * 1000
        self._expire(now)
        return {
            "motion": self.motion.read(now),
            "outstanding": self.outstanding.read(now),
            "cameras": {
                k: v.read()
                for k, v in self.cameras.items()
                if active is None or k in active
            },
        }
