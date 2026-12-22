"""Offline logic replay. No live backends or data stores are registered here."""

import argparse
import json
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from heapq import merge
from itertools import count, zip_longest
from operator import itemgetter
from pathlib import Path

from .domain import CameraService, Detection, Frame, Manifest, Packet, Source
from .scenario import (
    HA_CLASSES,
    OBJECTS,
    SOUNDS,
    Scenario,
    ScenarioError,
    load_scenario,
)


@dataclass
class FakeClock:
    """UTC and elapsed milliseconds move together without waiting."""

    start: datetime
    _ms: int = field(default=0, init=False)

    def advance_to(self, at_ms: int) -> None:
        """Advance in arrival order, including simultaneous packets."""
        if type(at_ms) is not int or at_ms < self._ms:
            raise ValueError("invalid clock advance")
        self._ms = at_ms

    def monotonic_ms(self) -> int:
        """Return elapsed time since replay began."""
        return self._ms

    def now(self) -> datetime:
        """Return the current synthetic UTC timestamp."""
        return self.start + timedelta(milliseconds=self._ms)


@dataclass
class FixtureAdapter:
    """A scheduled source and recorded detector sharing one frame namespace."""

    scenario: Scenario
    clock: FakeClock
    manifest = Manifest(
        adapter_id="fixture",
        interface_version=1,
        classes=tuple(dict.fromkeys(OBJECTS + HA_CLASSES + SOUNDS)),
        input_format="normalized_xyxy",
        configuration_schema="scenario/v1",
    )

    def healthy(self) -> bool:
        """The scenario is validated before construction."""
        return bool(self.scenario.streams)

    def packets(self) -> Iterator[Packet]:
        """Break arrival ties by declared stream order, then event order."""
        for at_ms, packet in merge(*self.scenario.streams, key=itemgetter(0)):
            self.clock.advance_to(at_ms)
            yield packet

    def detect(self, frame: Frame) -> tuple[Detection, ...]:
        """Resolve only references from the in-memory fixture."""
        return self.scenario.boxes[frame.ref]


def _trace(
    source: Source, service: CameraService, seed: int
) -> tuple[list[dict], dict]:
    # A fixture visit groups observations in one camera epoch. Production
    # tracking, expiry and grouping will have their own lifecycle.
    visits: dict[tuple[str, int], str] = {}
    revisions: dict[str, int] = {}
    trace = []
    frames = resets = packets = 0
    for packet in source.packets():
        at_ms = service.clock.monotonic_ms()
        packets += 1
        frames += isinstance(packet.payload, Frame)
        resets += packet.payload == "reset"
        for observation in service.observe(packet):
            key = observation.camera, observation.epoch
            if key not in visits:
                visits[key] = f"replay-{seed}-visit-{len(visits) + 1}"
            visit = visits[key]
            revisions[visit] = revisions.get(visit, 0) + 1
            finding = observation.finding
            row = {
                "at_ms": at_ms,
                "camera": observation.camera,
                "epoch": observation.epoch,
                "revision": revisions[visit],
                "kind": "object" if isinstance(finding, Detection) else finding.kind,
                "label": finding.label,
                "score": finding.score,
                "observation_id": observation.observation_id,
                "visit_id": visit,
                "observed_at": observation.observed_at.isoformat(),
                "received_at": observation.received_at.isoformat(),
            }
            if isinstance(finding, Detection):
                row["box"] = list(finding.box)
            trace.append(row)

    return trace, {
        "elapsed_ms": service.clock.monotonic_ms(),
        "packets": packets,
        "frames": frames,
        "resets": resets,
        "observations": len(trace),
        "fixture_visits": len(visits),
    }


def compare(trace: list[dict], expected: list[dict]) -> dict:
    """Score the ordered projection and report positions without input values."""
    mismatches = [
        index
        for index, (actual, wanted) in enumerate(zip_longest(trace, expected))
        if actual is None
        or wanted is None
        or any(actual[k] != v for k, v in wanted.items())
    ]
    return {
        "passed": not mismatches,
        "expected_rows": len(expected),
        "actual_rows": len(trace),
        "mismatch_indices": mismatches,
    }


def replay(scenario: Scenario) -> dict:
    """Create fresh state per run, even when replaying the same scenario object."""
    clock = FakeClock(scenario.start)
    fixture = FixtureAdapter(scenario, clock)
    sequence = count(1)
    service = CameraService(
        clock, lambda: f"replay-{scenario.seed}-obs-{next(sequence)}", fixture
    )
    trace, resources = _trace(fixture, service, scenario.seed)
    return {
        "schema_version": 1,
        "backend": fixture.manifest.adapter_id,
        "seed": scenario.seed,
        "config_revision": scenario.config_revision,
        "visit_trace": trace,
        "resources": resources,
        "comparison": compare(trace, scenario.expected),
    }


def main() -> int:
    """Write one JSON report. Exit 1 for a mismatch and 2 for invalid input."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scenario", type=Path)
    args = parser.parse_args()
    try:
        scenario = load_scenario(args.scenario)
    except ScenarioError as exc:
        parser.error(str(exc))
    except (OSError, ValueError, OverflowError, RecursionError):
        parser.error("invalid or unreadable camera scenario")
    report = replay(scenario)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report["comparison"]["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
