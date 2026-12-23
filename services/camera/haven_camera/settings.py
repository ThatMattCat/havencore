"""Camera settings v1. Offline validation never instantiates a source or a worker."""

from collections.abc import Mapping
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
from math import dist, isclose
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from .scenario import HA_CLASSES, OBJECTS, SOUNDS, HAClass, ObjectClass, SoundClass
from .settings_io import SettingsError

Id = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_]{0,47}$")]
Version = Annotated[int, Field(ge=1, le=1)]
Unit = Annotated[float, Field(ge=0, le=1)]
Point = Annotated[list[Unit], Field(min_length=2, max_length=2)]
Mode = Literal["home", "away", "sleeping"]
Preset = Literal["entry", "driveway", "panoramic_yard"]
FACE_ALIGNMENT_MS = 80
FRAME_MAX_AGE_MS = 1000


class Model(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", allow_inf_nan=False, hide_input_in_errors=True
    )


def _turn(a: Point, b: Point, c: Point) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _intersects(a: Point, b: Point, c: Point, d: Point) -> bool:
    for axis in (0, 1):
        if max(a[axis], b[axis]) < min(c[axis], d[axis]) or max(c[axis], d[axis]) < min(
            a[axis], b[axis]
        ):
            return False
    return _turn(a, b, c) * _turn(a, b, d) <= 0 and _turn(c, d, a) * _turn(c, d, b) <= 0


class Region(Model):
    polygon: list[Point] = Field(min_length=3, max_length=32)
    # Old exclusions are unnamed. Keep their inventory serialization stable.
    id: Id | None = Field(None, exclude_if=lambda value: value is None)

    def touches(self, start, end) -> bool:
        """Include edge and vertex contact, including a zero-length path."""
        return any(
            _intersects(start, end, self.polygon[i - 1], vertex)
            for i, vertex in enumerate(self.polygon)
        )

    def contains(self, x: float, y: float, *, boundary: bool = False) -> bool:
        """Ray crossing in normalized coordinates. Include edges for masks only."""
        inside = False
        tolerance = 1e-10 if boundary else 0
        for i, (u, v) in enumerate(self.polygon):
            a, b = self.polygon[i - 1]
            if (
                min(a, u) - tolerance <= x <= max(a, u) + tolerance
                and min(b, v) - tolerance <= y <= max(b, v) + tolerance
                and isclose((x - a) * (v - b), (y - b) * (u - a), abs_tol=1e-10)
            ):
                return boundary
            if (b > y) != (v > y) and x < a + (y - b) * (u - a) / (v - b):
                inside = not inside
        return inside

    @field_validator("polygon")
    @classmethod
    def simple_polygon(cls, points):
        size = len(points)
        for i in range(size):
            if isclose(
                _turn(points[i - 2], points[i - 1], points[i]), 0, abs_tol=1e-10
            ):
                raise ValueError("duplicate or collinear vertices")
        for i, j in combinations(range(size), 2):
            if j - i not in (1, size - 1) and _intersects(
                points[i - 1], points[i], points[j - 1], points[j]
            ):
                raise ValueError("self-intersection")
        return points


class Capture(Model):
    detect_fps: int = Field(5, ge=1, le=30, description="Samples/s, hot")
    pre_roll_s: int = Field(20, ge=0, le=60, description="Seconds, reader restart")
    post_roll_s: int = Field(8, ge=0, le=60, description="Seconds, hot")
    ring_mib: int = Field(32, ge=1, le=256, description="MiB, reader restart")


# Presets and implicit defaults are part of v1. Preserve these when adding a reader.
PROFILES = {
    "entry": Capture(pre_roll_s=10),
    "driveway": Capture(post_roll_s=12),
    "panoramic_yard": Capture(ring_mib=64),
}


class Profile(Model):
    """A reusable override of one built-in preset in the same revision."""

    id: Id
    base: Preset
    capture: Capture = Field(default_factory=Capture)
    min_score: Unit | None = None


class Source(Model):
    adapter: Literal["fixture", "legacy", "ha", "microphone", "rtsp"]
    ref: Id

    @property
    def video(self) -> bool:
        return self.adapter in ("fixture", "legacy", "rtsp")


class HAInput(Model):
    """Logical binding only. Physical device and registry IDs stay in the agent."""

    id: Id
    label: HAClass | Literal["main", "sub"]


def _unique_inputs(inputs):
    roles = [i.label for i in inputs if i.label in ("main", "sub")]
    if len(set(roles)) != len(roles) or len({i.id for i in inputs}) != len(inputs):
        raise ValueError("duplicate HA input or stream role")
    return inputs


def check_inputs(inputs, allowed):
    labels = {i.id: i.label for i in allowed}
    for item in inputs:
        original = labels.get(item.id)
        if item.label != original and not {item.label, original} <= {"main", "sub"}:
            raise SettingsError("ha_inputs unbound or mismatched")


class Timing(Model, frozen=True):
    """Operator calibration of this role's delay relative to its decode clock."""

    delay_ms: int = Field(ge=0, le=10000)
    uncertainty_ms: int = Field(ge=0, le=10000)

    def error_ms(self, residual: int) -> int:
        """Include arrival jitter and one millisecond of timestamp rounding."""
        return self.uncertainty_ms + abs(residual) + 1


class Endpoint(Model):
    endpoint_ref: Id = Field(repr=False)


class StreamInput(Endpoint):
    timing: Timing | None = None
    packet_jitter_ms: int = Field(2, ge=2, le=100, exclude_if=lambda v: v == 2)


class RTSPInputs(Model):
    sub: StreamInput
    main: StreamInput | None = None
    # A separate audio session has no shared video clock. Preserve older digests.
    audio: Endpoint | None = Field(None, exclude_if=lambda v: v is None)

    def check_face_timing(self, path: str) -> None:
        """Reject impossible pairs before opening a live reader or claiming capture."""
        sub = self.sub.timing
        main = self.main.timing if self.main else None
        if sub is None or main is None:
            raise SettingsError(f"{path} requires measured timing on both RTSP streams")
        if sub.error_ms(0) + main.error_ms(0) > FACE_ALIGNMENT_MS:
            raise SettingsError(f"{path} exceeds the face alignment budget")
        if max(sub.delay_ms, main.delay_ms) >= FRAME_MAX_AGE_MS:
            raise SettingsError(f"{path} exceeds the live frame age budget")


class Binding(Source):
    """Operator-owned inventory. A reference can only address camera secrets."""

    camera: Id
    secret_ref: (
        Annotated[str, Field(pattern=r"^HAVEN_CAMERA_SOURCE_[A-Z0-9_]{1,48}$")] | None
    ) = Field(None, repr=False)
    max_detect_fps: int = Field(30, ge=1, le=30)
    main_stream: bool = False
    rtsp: RTSPInputs | None = Field(None, repr=False, exclude_if=lambda v: v is None)
    # Optional full logical inlet. Older installations use the seed settings.
    ha_inputs: list[HAInput] = Field(
        default_factory=list, max_length=32, exclude_if=lambda v: not v
    )
    allow_stills: bool = False
    allow_clips: bool = False
    objects: list[ObjectClass] = Field(
        default_factory=lambda: list(OBJECTS), max_length=len(OBJECTS)
    )
    sounds: list[SoundClass] = Field(default_factory=list, max_length=len(SOUNDS))
    # Preserve the inventory digest for existing installations without a mic.
    microphone: Id | None = Field(None, exclude_if=lambda value: value is None)
    masks: list[Region] = Field(default_factory=list, max_length=16)

    @model_validator(mode="after")
    def stream_roles(self):
        if (self.adapter == "rtsp") != bool(self.rtsp):
            raise ValueError("RTSP requires private stream bindings")
        if self.rtsp and (self.secret_ref or bool(self.rtsp.main) != self.main_stream):
            raise ValueError("expected matching RTSP capabilities")
        if self.rtsp and self.rtsp.audio and not self.microphone:
            raise ValueError("RTSP audio requires a microphone binding")
        return self

    @field_validator("ha_inputs")
    @classmethod
    def unique_inputs(cls, inputs):
        return _unique_inputs(inputs)

    @field_validator("objects", "sounds")
    @classmethod
    def unique_classes(cls, values):
        if len(set(values)) != len(values):
            raise ValueError("duplicate class")
        return values

    def secret(self, environment: Mapping[str, str]) -> SecretStr | None:
        if self.secret_ref is None:
            return None
        value = environment.get(self.secret_ref)
        if not value or not value.strip():
            raise SettingsError("source.secret_ref is unavailable")
        return SecretStr(value)


class VisitHistory(Model, frozen=True):
    """Explicit host opt-in. No dashboard or settings rollback can enable it."""

    days: int = Field(ge=1, le=3650)
    visits_per_camera: int = Field(ge=1, le=100000)
    changes: int = Field(ge=1, le=1000000)


class Inventory(Model):
    schema_version: Version
    max_total_fps: int = Field(60, ge=1, le=240)
    max_total_ring_mib: int = Field(256, ge=1, le=1024)
    media_bytes: int = Field(4 << 30, ge=1, le=1 << 50)
    reserve_bytes: int = Field(2 << 30, ge=1, le=1 << 50)
    visit_history: VisitHistory | None = Field(None, exclude_if=lambda v: v is None)
    sources: list[Binding] = Field(min_length=1, max_length=32)

    @property
    def media_revision(self) -> str:
        # Workers must use the host policy checked at publication. No secrets.
        policy = self.model_dump_json(exclude={"sources": {"__all__": {"secret_ref"}}})
        return sha256(policy.encode()).hexdigest()

    @field_validator("sources")
    @classmethod
    def unique_sources(cls, sources):
        endpoints = [
            role.endpoint_ref
            for source in sources
            if source.rtsp
            for role in (source.rtsp.sub, source.rtsp.main, source.rtsp.audio)
            if role
        ]
        if len(set(endpoints)) != len(endpoints):
            raise ValueError("duplicate stream reference")
        microphones = [s.microphone for s in sources if s.microphone]
        if len(set(microphones)) != len(microphones):
            raise ValueError("duplicate microphone")
        if len({s.ref for s in sources}) != len(sources) or len(
            {s.camera for s in sources}
        ) != len(sources):
            raise ValueError("duplicate binding")
        return sources


class Audio(Model):
    enabled: bool = False
    microphone: Id | None = None
    area: Id | None = Field(
        None, description="Shared listening area across microphones"
    )
    zone: Id | None = Field(None, description="Local video zone for nearby sightings")
    classes: list[SoundClass] = Field(default_factory=list, max_length=len(SOUNDS))
    min_score: float = Field(0.5, gt=0, le=1)
    rise_db: int = Field(6, ge=3, le=60, description="Minimum rise over ambient RMS")
    loud_db: int = Field(18, ge=3, le=60, description="Independent loud_change rise")
    duration_ms: int = Field(20, ge=5, le=975, multiple_of=5)
    persistence: int = Field(1, ge=1, le=8, description="Consecutive windows")
    cooldown_s: int = Field(5, ge=1, le=3600, description="Per sound type")
    loud_hours_utc: list[Annotated[int, Field(ge=0, le=23)]] | None = Field(
        None, min_length=1, max_length=24, description="Optional loud_change hours"
    )


def _disabled(value: bool) -> bool:
    if value:
        raise ValueError("unavailable in dry run")
    return value


Disabled = Annotated[
    bool, AfterValidator(_disabled), Field(json_schema_extra={"const": False})
]


MediaKind = Literal["unidentified", "known", "thumbnail", "clip"]


class Retention(Model):
    seconds: int = Field(86400, ge=1, le=365 * 86400)
    max_bytes: int = Field(256 << 20, ge=1, le=1 << 40)


class Media(Model):
    save_stills: bool = False
    save_clips: bool = False
    save_audio: Disabled = False
    max_bytes: int = Field(1 << 30, ge=1, le=1 << 40)
    unidentified: Retention = Field(default_factory=Retention)
    known: Retention = Field(default_factory=Retention)
    thumbnail: Retention = Field(default_factory=Retention)
    clip: Retention = Field(default_factory=Retention)

    def permits(self, kind: MediaKind) -> bool:
        return self.save_clips if kind == "clip" else self.save_stills


class Recognition(Model):
    enabled: bool = False
    automatic_enrollment: Disabled = False
    sub: list[int] | None = Field(None, min_length=2, max_length=2)
    main: list[int] | None = Field(None, min_length=2, max_length=2)

    def calibration(self, camera: str):
        return self.view(camera) if self.enabled else None

    def view(self, camera: str):
        """Both passes need the common field of view, even without matching."""
        from .face_views import Calibration

        if not self.sub or not self.main:
            raise ValueError("missing calibrated dimensions")
        return Calibration(camera=camera, sub=tuple(self.sub), main=tuple(self.main))


SSD_CLASSES = ("person", "animal", "vehicle")


class Activity(Model):
    """Local motion on the masked preview and a renewable full-rate scan window."""

    focus: bool = False
    local_pixels: int = Field(12, ge=4, le=100, description="Changed pixels per 10x10")
    quiet_ms: int = Field(8000, ge=200, le=30000)
    segment_s: int = Field(60, ge=10, le=300)


class Detector(Model):
    preferred: Literal["fixture", "cpu", "coral_usb"] = "fixture"
    layout: Literal["whole", "tiles"] = "whole"
    motion: bool = True
    activity: Activity | None = Field(None, exclude_if=lambda v: v is None)
    delta: int = Field(20, ge=1, le=255, description="Minimum luma change")
    fraction: float = Field(0.005, gt=0, le=1, description="Changed area fraction")
    periodic_ms: int = Field(
        1000, ge=100, le=30000, description="Full coverage interval in ms"
    )

    @model_validator(mode="after")
    def motion_required(self):
        if self.activity and not self.motion:
            raise ValueError("activity requires motion filtering")
        if self.activity and self.activity.focus and self.layout != "whole":
            raise ValueError("motion focus requires whole-frame coverage")
        return self


class NamedRegion(Region):
    id: Id


class Zone(NamedRegion):
    min_score: Unit | None = None


class Line(Model):
    id: Id
    points: list[Point] = Field(min_length=2, max_length=2)

    @field_validator("points")
    @classmethod
    def distinct(cls, points):
        if dist(*points) < 1e-6:
            raise ValueError("line endpoints must be distinct")
        return points


class Spatial(Model):
    """Distances in the normalized zone plane. Change with a new camera session."""

    lines: list[Line] = Field(default_factory=list, max_length=16)
    projection: list[Annotated[float, Field(ge=-1000, le=1000)]] | None = Field(
        None,
        min_length=8,
        max_length=8,
        description="Row-major source-to-zone homography, final 1 omitted",
    )
    entry_margin: float = Field(0.01, gt=0, le=0.25)
    exit_margin: float = Field(0.015, gt=0, le=0.25)
    persistence: int = Field(2, ge=2, le=10, description="Consecutive matches")
    max_gap_ms: int = Field(1250, ge=1, le=2000)
    dwell_s: int = Field(30, ge=1, le=3600)
    stop_s: int = Field(3, ge=1, le=3600)
    stop_radius: float = Field(0.01, gt=0, le=0.25)

    @field_validator("projection")
    @classmethod
    def valid_plane(cls, matrix):
        if matrix is not None:
            a, b, c, d, e, f, g, h = matrix
            det = a * (e - f * h) - b * (d - f * g) + c * (d * h - e * g)
            # The denominator is linear. Check its minimum over the whole image.
            if abs(det) < 1e-8 or 1 + min(g, 0) + min(h, 0) < 1e-6:
                raise ValueError("invalid projection")
        return matrix

    def project(self, x: float, y: float) -> tuple[float, float] | None:
        if self.projection:
            a, b, c, d, e, f, g, h = self.projection
            scale = g * x + h * y + 1
            x, y = (a * x + b * y + c) / scale, (d * x + e * y + f) / scale
        return (x, y) if 0 <= x <= 1 and 0 <= y <= 1 else None


class ModeOverride(Model):
    mode: Mode
    min_score: Unit


class Camera(Model):
    id: Id
    profile: Id
    source: Source
    enabled: bool = True
    reverse_streams: bool = Field(False, exclude_if=lambda v: not v)
    ha_inputs: list[HAInput] = Field(default_factory=list, max_length=32)
    capture: Capture = Field(default_factory=Capture)
    detector: Detector = Field(default_factory=Detector)
    audio: Audio = Field(default_factory=Audio)
    media: Media = Field(default_factory=Media)
    recognition: Recognition = Field(default_factory=Recognition)
    clear_replay: bool = Field(False, exclude_if=lambda value: not value)
    local_recording: bool = Field(False, exclude_if=lambda value: not value)
    recorded_replay: bool = Field(False, exclude_if=lambda value: not value)
    min_score: Unit = Field(0.5, description="Object score fraction, hot")
    modes: list[ModeOverride] = Field(default_factory=list, max_length=3)
    zones: list[Zone] = Field(default_factory=list, max_length=16)
    spatial: Spatial | None = None
    masks: list[Region] = Field(default_factory=list, max_length=16)

    @property
    def history_only(self):
        return self.clear_replay or self.local_recording

    @field_validator("ha_inputs")
    @classmethod
    def unique_inputs(cls, inputs):
        return _unique_inputs(inputs)


class Condition(Model):
    label: ObjectClass = Field(alias="class")
    dwell_s: int = Field(ge=1, le=3600)
    modes: list[Mode] = Field(min_length=1, max_length=3)


class Action(Model):
    kind: Literal["ignore", "history", "digest", "notify"]
    priority: Literal["normal", "high"] = "normal"


class Rule(Model):
    id: Id
    camera: Id
    zone: Id
    when: Condition
    action: Action


class Crossing(Model):
    camera: Id
    line: Id
    direction: Literal["negative_to_positive", "positive_to_negative"]


class Route(Model):
    """One directed journey. The reverse requires its own orientation and bounds."""

    id: Id
    departure: Crossing
    arrival: Crossing
    min_ms: int = Field(ge=1, le=120000)
    max_ms: int = Field(ge=1, le=120000)
    arrival_input: Id | None = Field(
        None,
        description="Local HA corroboration. Otherwise require independent face matches.",
    )


class Settings(Model):
    schema_version: Version
    mode: Literal["replay", "shadow", "production"]
    delivery: Literal["dry_run", "agent"]
    owner: Literal["pilot", "legacy"] | None = None
    profiles: list[Profile] = Field(default_factory=list, max_length=32)
    cameras: list[Camera] = Field(min_length=1, max_length=32)
    rules: list[Rule] = Field(default_factory=list, max_length=128)
    routes: list[Route] = Field(default_factory=list, max_length=64)


@dataclass(frozen=True)
class EffectiveCamera:
    camera: Camera
    binding: Binding
    capture: Capture
    origins: dict[str, str]
    masks: tuple[Region, ...]
    min_score: float
    score_origin: str

    @property
    def objects(self) -> tuple[str, ...]:
        if not self.binding.video:
            return ()
        available = (
            OBJECTS if self.camera.detector.preferred == "fixture" else SSD_CLASSES
        )
        return tuple(label for label in self.binding.objects if label in available)

    @property
    def mask_revision(self) -> str:
        # Include the binding so a replacement cannot inherit earlier evidence.
        parts = [
            self.camera.source.ref,
            *(r.model_dump_json(include={"polygon"}) for r in self.masks),
        ]
        if self.camera.reverse_streams:
            parts.append("reversed")
        return sha256("\n".join(parts).encode()).hexdigest()

    def score_threshold(self, zone: Zone | None, mode: Mode) -> tuple[float, str]:
        for override in self.camera.modes:
            if override.mode == mode:
                return override.min_score, "mode"
        if zone is not None and zone.min_score is not None:
            return zone.min_score, "zone"
        return self.min_score, self.score_origin


def _camera(
    camera: Camera, binding: Binding, preset: Profile, path: str
) -> EffectiveCamera:
    profile = PROFILES[preset.base].model_dump(exclude_unset=True)
    profile.update(preset.capture.model_dump(exclude_unset=True))
    score, origin = camera.min_score, "default"
    if "min_score" in camera.model_fields_set:
        origin = "camera"
    elif preset.min_score is not None:
        score, origin = preset.min_score, "profile"
    explicit = camera.capture.model_dump(exclude_unset=True)
    capture = Capture(**(profile | explicit))
    origins = {
        key: "camera" if key in explicit else "profile" if key in profile else "default"
        for key in Capture.model_fields
    }
    if binding.ha_inputs:
        check_inputs(camera.ha_inputs, binding.ha_inputs)
    if camera.reverse_streams and (
        binding.adapter not in ("fixture", "rtsp") or not binding.main_stream
    ):
        raise SettingsError(f"{path}.reverse_streams requires paired streams")
    if not binding.video:
        if (
            (
                binding.adapter == "ha"
                and not any(i.label in HA_CLASSES for i in camera.ha_inputs)
            )
            or (binding.adapter == "microphone" and not binding.microphone)
            or capture.pre_roll_s
            or binding.main_stream
            or camera.detector != Detector()
        ):
            raise SettingsError(f"{path} expected sensors without video")
    elif capture.detect_fps > binding.max_detect_fps:
        raise SettingsError(f"{path}.capture.detect_fps exceeds source capability")
    if capture.pre_roll_s and not binding.main_stream:
        raise SettingsError(f"{path}.capture.pre_roll_s requires main stream")
    media = camera.media
    if media.save_stills and not binding.allow_stills:
        raise SettingsError(f"{path}.media.save_stills unavailable")
    if media.save_clips and not binding.allow_clips:
        raise SettingsError(f"{path}.media.save_clips unavailable")
    if (media.save_stills or media.save_clips) and not capture.pre_roll_s:
        raise SettingsError(f"{path}.media requires buffered main video")
    classes = camera.audio.classes
    if (
        (camera.audio.enabled and not classes)
        or len(set(classes)) != len(classes)
        or not set(classes) <= set(binding.sounds)
    ):
        raise SettingsError(f"{path}.audio.classes missing, duplicate or unavailable")
    if len({z.id for z in camera.zones}) != len(camera.zones):
        raise SettingsError(f"{path}.zones duplicate id")
    mask_ids = [m.id for m in camera.masks if m.id]
    if len(set(mask_ids)) != len(mask_ids):
        raise SettingsError(f"{path}.masks duplicate id")
    if spatial := camera.spatial:
        if not binding.video or not (camera.zones or spatial.lines):
            raise SettingsError(f"{path}.spatial requires video and a zone or line")
        if len({line.id for line in spatial.lines}) != len(spatial.lines):
            raise SettingsError(f"{path}.spatial.lines duplicate id")
    if camera.audio.zone and (
        not binding.video or camera.audio.zone not in {z.id for z in camera.zones}
    ):
        raise SettingsError(f"{path}.audio.zone requires a local video zone")
    if len({m.mode for m in camera.modes}) != len(camera.modes):
        raise SettingsError(f"{path}.modes duplicate mode")
    return EffectiveCamera(
        camera,
        binding,
        capture,
        origins,
        (*binding.masks, *camera.masks),
        score,
        origin,
    )


def resolve(settings: Settings, inventory: Inventory) -> dict[str, EffectiveCamera]:
    """Enforce host restrictions after inheritance, before any secret lookup."""
    production = settings.mode == "production"
    if production:
        if not settings.owner or len(settings.cameras) != 1:
            raise SettingsError("production requires one camera and an explicit owner")
    elif settings.owner or settings.delivery != "dry_run":
        raise SettingsError("ownership and delivery require production")
    profiles = {name: Profile(id=name, base=name) for name in PROFILES}
    for i, profile in enumerate(settings.profiles):
        if profile.id in profiles:
            raise SettingsError(f"profiles.{i}.id duplicate or reserved profile")
        profiles[profile.id] = profile
    sources = {s.ref: s for s in inventory.sources}
    result = {}
    for i, camera in enumerate(settings.cameras):
        path = f"cameras.{i}"
        if camera.id in result:
            raise SettingsError(f"{path}.id duplicate camera")
        binding = sources.get(camera.source.ref)
        if (
            not binding
            or binding.camera != camera.id
            or binding.adapter != camera.source.adapter
        ):
            raise SettingsError(f"{path}.source unbound or mismatched")
        if camera.profile not in profiles:
            raise SettingsError(f"{path}.profile unknown profile")
        result[camera.id] = _camera(camera, binding, profiles[camera.profile], path)
        if settings.mode == "replay" and binding.adapter != "fixture":
            raise SettingsError(f"{path}.source replay requires fixtures")
        if production:
            if (
                binding.adapter != "rtsp"
                or camera.detector.preferred == "fixture"
                or camera.ha_inputs
            ):
                raise SettingsError(f"{path} production requires RTSP video without HA")
            if camera.audio.enabled and (
                settings.owner != "pilot" or not binding.rtsp.audio
            ):
                raise SettingsError(
                    f"{path} sound requires pilot and private RTSP audio"
                )
            if settings.owner == "legacy" and result[camera.id].masks:
                raise SettingsError(f"{path} legacy capture cannot apply masks")
            if settings.delivery == "agent" and (
                settings.owner != "pilot" or not camera.enabled
            ):
                raise SettingsError("delivery requires an enabled pilot")
        if camera.local_recording and (
            not production
            or settings.owner != "pilot"
            or settings.delivery != "dry_run"
            or not camera.media.save_clips
            or camera.media.save_stills
            or result[camera.id].masks
            or camera.audio.enabled
            or (camera.recognition.enabled and not camera.recorded_replay)
            or camera.clear_replay
        ):
            raise SettingsError(
                f"{path}.local_recording requires an unmasked dry-run pilot with clips alone"
            )
        if camera.recorded_replay and not camera.local_recording:
            raise SettingsError(f"{path}.recorded_replay requires local recording")
        if camera.clear_replay:
            capture = result[camera.id].capture
            if (
                not production
                or settings.owner != "pilot"
                or settings.delivery != "dry_run"
                or camera.audio.enabled
                or camera.media.save_stills
                or camera.media.save_clips
            ):
                raise SettingsError(
                    f"{path}.clear_replay requires a history-only pilot"
                )
            if (
                not capture.pre_roll_s
                or capture.pre_roll_s + capture.post_roll_s != 28
                or capture.ring_mib != 64
                or capture.detect_fps > 10
            ):
                raise SettingsError(
                    f"{path}.clear_replay requires a 28 s, 64 MiB ring and at most 10 fps"
                )
        if camera.clear_replay or camera.recorded_replay:
            from .video import preview_bytes

            try:
                plane = camera.recognition.view(camera.id)
                preview_bytes(plane.sub, *plane.main)
            except ValueError:
                option = "recorded_replay" if camera.recorded_replay else "clear_replay"
                raise SettingsError(
                    f"{path}.{option} requires calibrated preview and main sizes"
                ) from None
        if camera.recognition.enabled:
            if (
                settings.mode == "shadow"
                or not result[camera.id].capture.pre_roll_s
                or "person" not in result[camera.id].objects
            ):
                raise SettingsError(
                    f"{path}.recognition requires paired replay video or paired production video"
                )
            try:
                camera.recognition.calibration(camera.id)
            except ValueError:
                raise SettingsError(
                    f"{path}.recognition requires calibrated sizes"
                ) from None
            if (
                production
                and settings.owner == "pilot"
                and camera.enabled
                and not camera.history_only
            ):
                binding.rtsp.check_face_timing(f"{path}.recognition")
        # Fixture routes can refer to synthetic HA labels. Only the shadow
        # supervisor exposes an inlet for actual reports.
        if settings.mode != "replay" and (
            camera.audio.enabled
            and (
                not camera.audio.microphone
                or camera.audio.microphone != binding.microphone
            )
        ):
            raise SettingsError(f"{path}.audio.microphone unbound or mismatched")
        if settings.mode == "shadow" and (
            camera.media.save_stills
            or camera.media.save_clips
            or binding.secret_ref
            or (binding.video and camera.detector.preferred == "fixture")
            or (binding.adapter == "legacy" and result[camera.id].capture.pre_roll_s)
        ):
            raise SettingsError(f"{path} unsupported shadow capability")
    video = [c for c in result.values() if c.binding.video]
    if sum(c.capture.detect_fps for c in video) > inventory.max_total_fps:
        raise SettingsError("capture.detect_fps exceeds host budget")
    if (
        sum(c.capture.ring_mib for c in result.values() if c.capture.pre_roll_s)
        > inventory.max_total_ring_mib
    ):
        raise SettingsError("capture.ring_mib exceeds host budget")
    seen = set()
    for i, rule in enumerate(settings.rules):
        path = f"rules.{i}"
        if rule.id in seen:
            raise SettingsError(f"{path}.id duplicate rule")
        seen.add(rule.id)
        target = result.get(rule.camera)
        if not target or rule.zone not in {z.id for z in target.camera.zones}:
            raise SettingsError(f"{path}.zone unknown camera or zone")
        if rule.when.label not in target.objects:
            raise SettingsError(f"{path}.when.class unavailable")
        if len(set(rule.when.modes)) != len(rule.when.modes):
            raise SettingsError(f"{path}.when.modes duplicate mode")
    _validate_routes(settings.routes, result)
    return result


def _validate_routes(routes: list[Route], cameras: dict[str, EffectiveCamera]):
    names, paths = set(), set()
    for i, route in enumerate(routes):
        path = f"routes.{i}"
        start, end = route.departure, route.arrival
        key = (
            start.camera,
            start.line,
            start.direction,
            end.camera,
            end.line,
            end.direction,
        )
        if route.id in names or key in paths:
            raise SettingsError(f"{path} duplicate route")
        names.add(route.id)
        paths.add(key)
        if start.camera == end.camera or route.min_ms >= route.max_ms:
            raise SettingsError(f"{path} invalid endpoints or travel times")
        for endpoint in (start, end):
            target = cameras.get(endpoint.camera)
            if (
                not target
                or not target.camera.spatial
                or not any(
                    line.id == endpoint.line for line in target.camera.spatial.lines
                )
            ):
                raise SettingsError(f"{path} unknown camera or line")
        origin, destination = cameras[start.camera], cameras[end.camera]
        common = set(origin.objects).intersection(destination.objects)
        if route.arrival_input:
            label = next(
                (
                    b.label
                    for b in destination.camera.ha_inputs
                    if b.id == route.arrival_input
                ),
                None,
            )
            if not common or label not in common | {"contact", "doorbell"}:
                raise SettingsError(f"{path}.arrival_input unavailable or incompatible")
        elif "person" not in common:
            raise SettingsError(f"{path} requires person detection or an arrival input")


def redacted_template(settings: Settings) -> dict:
    """Portable tuning only. Force a new local binding and redraw every region."""
    aliases = {name: name for name in PROFILES}
    profiles = []
    for i, profile in enumerate(settings.profiles, 1):
        aliases[profile.id] = f"profile_{i}"
        item = profile.model_dump(
            include={"base", "capture", "min_score"}, exclude_unset=True
        )
        profiles.append({"id": aliases[profile.id], **item})
    cameras = []
    names = {}
    zones = {}
    for i, camera in enumerate(settings.cameras, 1):
        name = names[camera.id] = f"camera_{i}"
        item = camera.model_dump(
            include={"capture", "min_score", "modes", "detector"},
            exclude_unset=True,
        )
        item.update(
            id=name,
            profile=aliases[camera.profile],
            source={"adapter": camera.source.adapter, "ref": None},
            enabled=False,
            audio={"enabled": False, "classes": camera.audio.classes},
            masks=[{"polygon": None} for _ in camera.masks],
            zones=[],
        )
        for j, zone in enumerate(camera.zones, 1):
            alias = zones[camera.id, zone.id] = f"zone_{j}"
            item["zones"].append(
                {"id": alias, "polygon": None, "min_score": zone.min_score}
            )
        cameras.append(item)
    rules = [
        {
            "id": f"rule_{i}",
            "camera": names[rule.camera],
            "zone": zones[rule.camera, rule.zone],
            "when": rule.when.model_dump(by_alias=True),
            "action": rule.action.model_dump(),
        }
        for i, rule in enumerate(settings.rules, 1)
    ]
    return {
        "schema_version": 1,
        "mode": settings.mode,
        "delivery": "dry_run",
        "profiles": profiles,
        "cameras": cameras,
        "rules": rules,
    }
