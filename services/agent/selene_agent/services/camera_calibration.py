"""Synthetic camera calibration. No HA transport, credentials or household inputs."""

from dataclasses import dataclass, replace
from typing import Literal

Mode = Literal["normal", "conflict", "timeout", "mismatch", "offline"]


class Conflict(Exception):
    """The reviewed state no longer applies."""


@dataclass(frozen=True)
class Setting:
    camera: str
    entity: str
    control: Literal["sensitivity", "delay"]
    value: int
    minimum: int
    maximum: int
    step: int
    automations: tuple[str, ...]
    revision: int = 1
    writable: bool = True

    def allows(self, target: int) -> bool:
        return (
            self.writable
            and self.step > 0
            and self.minimum <= self.value <= self.maximum
            and (self.value - self.minimum) % self.step == 0
            and self.minimum <= target <= self.maximum
            and abs(target - self.value) == self.step
        )


@dataclass(frozen=True)
class Score:
    detected: int
    visitors: int
    false_triggers: int
    distractions: int

    def improves(self, old):
        return (
            self.detected >= old.detected
            and self.false_triggers <= old.false_triggers
            and self != old
        )


@dataclass(frozen=True)
class Example:
    setting: Setting
    # Independent labels, including missed visitors. Each sample gives the
    # minimum sensitivity needed to fire, or its visible duration in ms.
    visitors: tuple[int, ...]
    distractions: tuple[int, ...]

    def replay(self, value: int) -> Score:
        def triggers(sample):
            if self.setting.control == "delay":
                return sample >= value
            return sample <= value

        return Score(
            sum(map(triggers, self.visitors)),
            len(self.visitors),
            sum(map(triggers, self.distractions)),
            len(self.distractions),
        )


EXAMPLES = {
    "entry": Example(
        Setting(
            "demo_entry",
            "number.demo_entry_sensitivity",
            "sensitivity",
            60,
            10,
            90,
            5,
            ("Entry light", "Arrival alert"),
        ),
        (20, 30, 45, 55, 62, 65),
        (70, 75, 80, 90),
    ),
    "garden": Example(
        Setting(
            "demo_garden",
            "number.demo_garden_sensitivity",
            "sensitivity",
            70,
            10,
            90,
            5,
            ("Garden recording",),
        ),
        (20, 40, 60, 65),
        (66, 68, 70, 81, 87),
    ),
    "path": Example(
        Setting(
            "demo_path",
            "number.demo_path_delay",
            "delay",
            750,
            0,
            3000,
            250,
            ("Path light", "Gate alert"),
        ),
        (500, 650, 930, 1400, 1900),
        (100, 160, 230, 410),
    ),
    "drive": Example(
        Setting(
            "demo_drive",
            "number.demo_drive_delay",
            "delay",
            500,
            0,
            2000,
            250,
            ("Driveway recording",),
        ),
        (800, 1500, 2000, 2300),
        (300, 500, 680, 720),
    ),
    "gate": Example(
        Setting(
            "demo_gate",
            "number.demo_gate_sensitivity",
            "sensitivity",
            80,
            10,
            80,
            5,
            ("Gate light",),
        ),
        (30, 70, 80, 85),
        (90, 95),
    ),
}


class FakeHA:
    """One isolated number entity. Faults affect the next simulated write only."""

    def __init__(self, setting):
        self.state = setting
        self.offline = False

    def read(self):
        if self.offline:
            self.offline = False
            raise TimeoutError
        return self.state

    def write(self, expected: Setting, target: int, mode: Mode):
        if mode == "conflict":
            # Another editor changed the device and put the value back.
            self.state = replace(self.state, revision=self.state.revision + 2)
        if expected != self.state or not self.state.allows(target):
            raise Conflict
        self.state = replace(
            expected,
            revision=expected.revision + 1,
            value=expected.value if mode == "mismatch" else target,
        )
        if mode == "offline":
            self.offline = True
        if mode == "timeout":
            raise TimeoutError


@dataclass(frozen=True)
class Change:
    operation: Literal["apply", "restore"]
    target: int
    projected: Score


@dataclass(frozen=True)
class Preview:
    current: Setting
    baseline: Score
    change: Change | None


class Simulation:
    def __init__(self, example: Example):
        self.example = example
        self.ha = FakeHA(example.setting)
        self.verified = example.setting
        self.previous: int | None = None
        self.pending: Preview | None = None
        self.status = "ready"
        self.timed_out = False

    def _suggest(self, current, baseline):
        if self.previous is not None:
            if current.allows(self.previous):
                return Change("restore", self.previous, self.example.replay(self.previous))
            return None
        for target in (current.value - current.step, current.value + current.step):
            if current.allows(target):
                projected = self.example.replay(target)
                if projected.improves(baseline):
                    return Change("apply", target, projected)
        return None

    def read(self) -> Preview | None:
        try:
            current = self.ha.read()
        except TimeoutError:
            return None

        # Reconcile the last write, including a lost acknowledgement, before
        # allowing another review. A matching number alone is insufficient.
        if self.pending:
            before, change = self.pending.current, self.pending.change
            self.pending = None
            expected = replace(before, value=change.target, revision=before.revision + 1)
            if current != expected:
                self.status = "mismatch"
            else:
                self.verified = current
                self.previous = before.value if change.operation == "apply" else None
                self.status = "applied" if self.previous is not None else "restored"

        if current != self.verified and self.status != "mismatch":
            self.status = "conflict"
        baseline = self.example.replay(current.value)
        blocked = self.status in ("conflict", "mismatch")
        return Preview(current, baseline, None if blocked else self._suggest(current, baseline))

    def confirm(self, reviewed: Preview, mode: Mode):
        if self.pending or not reviewed.change or self.read() != reviewed:
            raise Conflict
        self.timed_out = False
        try:
            self.ha.write(reviewed.current, reviewed.change.target, mode)
        except TimeoutError:
            self.timed_out = True
        self.pending = reviewed
        return self.read()
