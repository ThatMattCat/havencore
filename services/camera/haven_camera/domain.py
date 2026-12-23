"""Version 1 camera inputs and observation pipeline. No I/O or runtime bindings."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol


class Clock(Protocol):
    """Provide UTC timestamps and a monotonic time base for deadlines."""

    def now(self) -> datetime: ...
    def monotonic_ms(self) -> int: ...


@dataclass(frozen=True)
class Manifest:
    """Describe a built-in adapter without loading models or devices."""

    adapter_id: str
    interface_version: int
    classes: tuple[str, ...]
    input_format: str
    configuration_schema: str
    model_checksum: str | None = None
    required_devices: tuple[str, ...] = ()
    fallback: str | None = None


class Adapter(Protocol):
    """Metadata and readiness shared by installed adapters."""

    manifest: Manifest

    def healthy(self) -> bool: ...


@dataclass(frozen=True)
class Frame:
    """Opaque reference to a masked frame in the camera reference plane."""

    ref: str


@dataclass(frozen=True)
class Detection:
    """One scored object with normalized left, top, right and bottom edges."""

    label: str
    score: float
    box: tuple[float, float, float, float]
    animal_type: str | None = None
    vehicle_type: str | None = None


@dataclass(frozen=True)
class Signal:
    """An HA edge or a sound classification. Never carries raw samples."""

    kind: Literal["ha", "sound"]
    label: str
    score: float | None = None
    source_event_id: str | None = None
    ha_state: Literal["on", "off", "ring"] | None = None


Payload = Frame | Signal | Literal["reset"]


@dataclass(frozen=True)
class Packet:
    """One source input. A reset starts a new epoch without an observation."""

    camera: str
    epoch: int
    observed_at: datetime
    payload: Payload


class Source(Adapter, Protocol):
    """Yield packets in arrival order, which can differ from capture order."""

    def packets(self) -> Iterator[Packet]: ...


class Detector(Adapter, Protocol):
    """Return independent detections for one frame."""

    def detect(self, frame: Frame) -> tuple[Detection, ...]: ...


@dataclass(frozen=True)
class Observation:
    """An immutable finding, independent of identity, policy and delivery."""

    observation_id: str
    camera: str
    epoch: int
    observed_at: datetime
    received_at: datetime
    finding: Detection | Signal


@dataclass
class CameraService:
    """Normalize detector and sensor results with an injected clock and IDs."""

    clock: Clock
    next_id: Callable[[], str]
    detector: Detector

    def observe(self, packet: Packet) -> tuple[Observation, ...]:
        """Timestamp arrival before inference and preserve source timing."""
        received_at = self.clock.now()
        payload = packet.payload
        if payload == "reset":
            return ()
        findings = (
            self.detector.detect(payload) if isinstance(payload, Frame) else (payload,)
        )
        return tuple(
            Observation(
                self.next_id(),
                packet.camera,
                packet.epoch,
                packet.observed_at,
                received_at,
                finding,
            )
            for finding in findings
        )
