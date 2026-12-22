"""Internal, pre-mask video contract. No reader starts at import time."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv4Network
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import Field, SecretStr, model_validator

from .settings import Id, Inventory, Model, Settings, resolve

Role = Literal["sub", "main"]
StreamKey = tuple[str, Role]
MAX_PAYLOAD = 8 * 1024 * 1024
MAX_PARAMETERS = 64 * 1024
LOCAL_NETWORKS = tuple(
    IPv4Network(network)
    for network in ("127.0.0.0/8", "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
)


class Stream(Model, frozen=True):
    """One explicitly requested stream. Only operator code may bind an endpoint."""

    camera: Id
    role: Role
    source: Path | SecretStr = Field(repr=False, exclude=True)
    detect_fps: int = Field(5, ge=1, le=30)

    @property
    def key(self) -> StreamKey:
        return self.camera, self.role

    @model_validator(mode="after")
    def local_source(self):
        if isinstance(self.source, Path):
            if not self.source.is_file() or self.source.suffix not in {".mkv", ".ts"}:
                raise ValueError("expected a local video fixture")
            return self
        value = self.source.get_secret_value()
        try:
            url = urlsplit(value)
            address = IPv4Address(url.hostname)
            if (
                len(value) <= 2048
                and value.isascii()
                and all(32 < ord(c) < 127 for c in value)
                and url.scheme == "rtsp"
                and not url.fragment
                and url.port != 0
                and url.netloc.count("@") <= 1
                and any(address in network for network in LOCAL_NETWORKS)
            ):
                return self
        except ValueError:
            pass
        raise ValueError("expected a local RTSP endpoint")


def fixture_streams(
    settings: Settings, inventory: Inventory, paths: Mapping[tuple[str, Role], Path]
) -> list[Stream]:
    """Bind enabled replay inputs to operator-supplied files by reference and role."""
    streams = []
    for effective in resolve(settings, inventory).values():
        camera = effective.camera
        if not camera.enabled:
            continue
        for role in ("sub", "main"):
            if role == "main" and not effective.capture.pre_roll_s:
                continue
            path = paths.get((camera.source.ref, role))
            if not isinstance(path, Path):
                raise TypeError("missing local fixture binding")
            streams.append(
                Stream(
                    camera=camera.id,
                    role=role,
                    source=path,
                    detect_fps=effective.capture.detect_fps,
                )
            )
    return streams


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
