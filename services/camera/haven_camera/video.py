"""Private compressed packets and masked video. No reader starts at import time."""

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator

from .settings import (
    Binding,
    Capture,
    Id,
    Inventory,
    Model,
    Region,
    Settings,
    Timing,
    resolve,
)
from .settings_io import SettingsError

Role = Literal["sub", "main"]
StreamKey = tuple[str, Role]
MAX_PAYLOAD = 8 * 1024 * 1024
MAX_PARAMETERS = 64 * 1024
MAX_PIXELS = 8192 * 4320
LOCAL_NETWORKS = tuple(
    IPv4Network(network)
    for network in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


def preview_bytes(size: tuple[int, int] | list[int], width: int, height: int) -> int:
    """Bound both ends of the replay pipe before resizing or reading RGB."""
    w, h = size
    if not (
        type(w) is int
        and type(h) is int
        and 0 < w <= width
        and 0 < h <= height
        and (w, h) != (width, height)
        and w * h * 3 <= MAX_PAYLOAD
    ):
        raise ValueError("invalid preview dimensions")
    return w * h * 3


class RingLimits(Model, frozen=True):
    seconds: int = Field(ge=1, le=120)
    bytes: int = Field(ge=1, le=256 * 1024 * 1024)
    packet_jitter_ms: int = Field(2, ge=2, le=100)


class Stream(Model, frozen=True):
    """One explicitly requested stream. Only operator code may bind an endpoint."""

    camera: Id
    role: Role
    source: Path | SecretStr = Field(repr=False, exclude=True)
    detect_fps: int = Field(5, ge=1, le=30)
    timing: Timing | None = None
    ring: RingLimits | None = None
    masks: tuple[Region, ...] = Field((), max_length=32, repr=False)
    # Decode only key frames of a sub stream: a cheap live picture.
    keyframes: bool = False
    # Longer than the default for a stream that is quiet between key frames.
    stall_ms: int | None = Field(None, ge=100, le=60000)

    @property
    def key(self) -> StreamKey:
        return self.camera, self.role

    @model_validator(mode="after")
    def local_source(self):
        if self.role != "main" and self.ring:
            raise ValueError("only compressed video can be buffered")
        if self.role == "main" and self.masks and self.ring is None:
            raise ValueError("raw packet delivery cannot apply masks")
        if isinstance(self.source, Path):
            if not self.source.is_file() or self.source.suffix not in {".mkv", ".ts"}:
                raise ValueError("expected a local video fixture")
            return self
        private_rtsp(self.source)
        return self


def private_rtsp(source: SecretStr) -> SecretStr:
    value = source.get_secret_value()
    try:
        url = urlsplit(value)
        address = IPv4Address(url.hostname)
        if (
            len(value) <= 2048
            and value.isascii()
            and all(32 < ord(c) < 127 for c in value)
            and url.scheme == "rtsp"
            and "#" not in value
            and "\\" not in value
            and url.netloc.rsplit("@", 1)[-1]
            == (str(address) if url.port is None else f"{address}:{url.port}")
            and url.port != 0
            and url.netloc.count("@") <= 1
            and any(address in network for network in LOCAL_NETWORKS)
        ):
            return source
    except ValueError:
        pass
    raise ValueError("expected a local RTSP endpoint")


def endpoint(root: Path, ref: str) -> SecretStr:
    # Never follow links or block on a pipe. Only the operator sets the basename.
    try:
        fd = os.open(root / ref, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as file:
            if stat.S_ISREG(os.fstat(fd).st_mode):
                raw = file.read(2051).removesuffix(b"\n").removesuffix(b"\r")
                return private_rtsp(SecretStr(raw.decode("ascii")))
    except (OSError, ValueError):
        pass
    raise SettingsError("private stream unavailable")


def bind_stream(
    binding: Binding,
    role: Role,
    *,
    reverse: bool,
    capture: Capture,
    masks: tuple[Region, ...],
    paths: Mapping[StreamKey, Path],
    endpoints: Path | None = None,
) -> Stream:
    """Resolve one physical input and its calibration together, including probes."""
    if (reverse or role == "main") and not binding.main_stream:
        raise SettingsError("paired streams unavailable")
    physical = ("main" if role == "sub" else "sub") if reverse else role
    timing = None
    jitter = 2
    if binding.adapter == "fixture":
        source = paths.get((binding.ref, physical))
        if not isinstance(source, Path):
            raise TypeError("missing local fixture binding")
    elif binding.adapter == "rtsp" and binding.rtsp and endpoints is not None:
        inlet = binding.rtsp.sub if physical == "sub" else binding.rtsp.main
        source = endpoint(endpoints, inlet.endpoint_ref)
        timing = inlet.timing
        jitter = inlet.packet_jitter_ms
    else:
        raise SettingsError("stream unavailable")
    return Stream(
        camera=binding.camera,
        role=role,
        source=source,
        timing=timing,
        detect_fps=capture.detect_fps,
        masks=masks,
        ring=RingLimits(
            seconds=capture.pre_roll_s + capture.post_roll_s,
            bytes=capture.ring_mib * 1024 * 1024,
            packet_jitter_ms=jitter,
        )
        if role == "main"
        else None,
    )


def fixture_streams(
    settings: Settings, inventory: Inventory, paths: Mapping[StreamKey, Path]
) -> list[Stream]:
    """Bind enabled replay inputs to operator-supplied files by reference and role."""
    return [
        bind_stream(
            c.binding,
            role,
            reverse=c.camera.reverse_streams,
            capture=c.capture,
            masks=c.masks,
            paths=paths,
        )
        for c in resolve(settings, inventory).values()
        if c.camera.enabled and c.binding.adapter == "fixture"
        for role in ("sub", "main")
        if role == "sub" or c.capture.pre_roll_s
    ]


class Header(Model, frozen=True):
    """Bound each decoder message before reading its two binary fields."""

    codec: str = Field(min_length=1, max_length=64)
    pixel_format: str = Field(max_length=64)
    width: int = Field(ge=1, le=16384)
    height: int = Field(ge=1, le=16384)
    numerator: int = Field(ge=1, le=2**31)
    denominator: int = Field(ge=1, le=2**31)
    pts: int
    dts: int | None
    keyframe: bool
    arrival_ms: int
    duration_ms: int = Field(0, ge=0, le=10000)
    # The review clock rounds to ms. Remuxing needs the original clock ticks.
    duration_ticks: int = Field(0, ge=0, le=2**63 - 1)
    # Replay has a shared origin even when the two files have different DTS.
    presentation_ms: int | None = None
    size: int = Field(ge=1, le=MAX_PAYLOAD)
    parameters_size: int = Field(ge=0, le=MAX_PARAMETERS)

    def millis(self, ticks: int) -> int:
        return ticks * self.numerator * 1000 // self.denominator


@dataclass(frozen=True)
class Sample:
    """Packed RGB24 substream or original video packet, in decode order for main."""

    header: Header
    parameters: bytes = field(repr=False)
    data: bytes = field(repr=False)

    @property
    def format(self) -> tuple:
        h = self.header
        return (
            h.codec,
            h.pixel_format,
            h.width,
            h.height,
            h.numerator,
            h.denominator,
            self.parameters,
        )

    def changed_fields(self, previous: tuple) -> tuple[str, ...]:
        """Report format changes without exposing codec headers or values."""
        names = (
            "codec",
            "pixel_format",
            "width",
            "height",
            "numerator",
            "denominator",
            "parameters",
        )
        return tuple(
            name
            for name, old, new in zip(names, previous, self.format, strict=True)
            if old != new
        )


@dataclass(frozen=True)
class Timestamp:
    stream: StreamKey
    epoch: int
    sequence: int
    observed_ms: int
    observed_at: datetime
    received_at: datetime
    uncertainty_ms: int | None
    session: object = field(repr=False)

    def timing(self):
        return {
            "epoch": self.epoch,
            "sequence": self.sequence,
            "observed_ms": self.observed_ms,
            "observed_at": self.observed_at.isoformat(),
            "received_at": self.received_at.isoformat(),
            "uncertainty_ms": self.uncertainty_ms,
        }

    def timestamp(self) -> "Timestamp":
        """Detach timing from any video or picture payload."""
        return Timestamp(
            self.stream,
            self.epoch,
            self.sequence,
            self.observed_ms,
            self.observed_at,
            self.received_at,
            self.uncertainty_ms,
            self.session,
        )


@dataclass(frozen=True)
class Video(Timestamp):
    sample: Sample

    @property
    def size(self) -> int:
        return len(self.sample.data) + len(self.sample.parameters)


@dataclass(frozen=True)
class Picture(Timestamp):
    """One recovered, masked RGB24 image. No reference back to private packets."""

    width: int
    height: int
    rgb: bytes = field(repr=False)
    duration_ms: int = 0


@dataclass(frozen=True)
class Gap:
    reason: str
    start_ms: int
    end_ms: int | None = None
