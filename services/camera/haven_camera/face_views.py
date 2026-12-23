"""Private face matcher v1. Keep the track, timing and full picture on this side."""

from dataclasses import dataclass, field
from math import ceil, floor
from typing import Annotated, Literal, Protocol
from uuid import UUID

from pydantic import Field, model_validator

from .domain import Detection
from .encoding import Crop
from .settings import Id, Model
from .video import MAX_PIXELS, Picture, Timestamp

MAX_VIEWS = 3
MAX_PEOPLE = 4
MAX_HEAD_PIXELS = 2 << 20


@dataclass(frozen=True)
class Head:
    """Masked packed RGB24 and the expected face-center region in these pixels."""

    width: int
    height: int
    owner: Crop
    rgb: bytes = field(repr=False)

    def owns(self, box: Crop) -> bool:
        x, y, u, v = box
        a, b, c, d = self.owner
        return (
            0 <= x < u <= self.width
            and 0 <= y < v <= self.height
            and a <= (x + u) / 2 < c
            and b <= (y + v) / 2 < d
        )


class Matcher(Protocol):
    interface_version: int

    def healthy(self) -> bool: ...
    async def match(
        self, camera: str, views: tuple[Head, ...]
    ) -> "dict | MatchReply": ...


class Reply(Model, frozen=True):
    """Only scalar evidence, a crop-local box and an optional gallery link."""

    outcome: Literal["no_face", "uncertain", "unmatched", "identified"]
    reason: str | None = Field(None, pattern=r"^[a-z_]{1,64}$")
    person_id: UUID | None = None
    similarity: float | None = Field(None, ge=-1, le=1)
    quality: float | None = Field(None, ge=0, le=1)
    index: int | None = Field(None, ge=0, lt=MAX_VIEWS)
    box: Crop | None = None
    passes_review_floor: bool = False

    @property
    def final(self) -> bool:
        return self.outcome in ("identified", "uncertain")

    def validate_for(self, views: tuple[Head, ...]) -> None:
        if self.index is not None and self.index >= len(views):
            raise ValueError("unverified face region")
        self.validate_selected(views[self.index] if self.index is not None else None)

    def validate_selected(self, view: Head | None) -> None:
        """Validate the selected region again when only geometry remains."""
        named = self.outcome == "identified"
        usable = self.outcome in ("identified", "unmatched")
        if (
            named != (self.person_id is not None)
            or (named and self.similarity is None)
            or usable == (self.reason is not None)
            or (self.passes_review_floor and self.outcome != "unmatched")
        ):
            raise ValueError("inconsistent face decision")
        if usable:
            if (
                self.quality is None
                or self.index is None
                or self.box is None
                or view is None
                or not view.owns(self.box)
            ):
                raise ValueError("unverified face region")
        elif any(
            v is not None for v in (self.index, self.box, self.quality, self.similarity)
        ):
            raise ValueError("unexpected face evidence")


Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class Revisions(Model, frozen=True):
    model: Digest
    gallery: Digest


class MatchReply(Model, frozen=True):
    revisions: Revisions
    result: Reply


class Calibration(Model, frozen=True):
    """Explicit attestation of the same upright, stitched field at both sizes."""

    camera: Id
    sub: tuple[int, int]
    main: tuple[int, int]

    @model_validator(mode="after")
    def sizes(self):
        if not (
            0 < self.sub[0] <= self.main[0] <= 16384
            and 0 < self.sub[1] <= self.main[1] <= 16384
            and self.main[0] * self.main[1] <= MAX_PIXELS
        ):
            raise ValueError("invalid calibrated stream dimensions")
        return self

    def region(self, person: Detection) -> tuple[Crop, Crop]:
        # Scanner already undid letterboxing and tile offsets. Cross the
        # optical seam once in the full panorama, without stretching a tile.
        width, height = self.main
        x, y, u, v = person.box
        left, top = floor(width * x), floor(height * y)
        right, bottom = ceil(width * u), ceil(height * v)
        w, h = right - left, bottom - top
        a, b = max(0, left - ceil(w / 8)), max(0, top - ceil(h / 10))
        c, d = min(width, right + ceil(w / 8)), top + ceil(h / 2)
        owner = left - a, top - b, right - a, top + ceil(h * 0.4) - b
        return (a, b, c, d), owner


def intersects(a: Crop, b: Crop) -> bool:
    return max(a[0], b[0]) < min(a[2], b[2]) and max(a[1], b[1]) < min(a[3], b[3])


def head_bytes(region: Crop, w: int, h: int) -> int:
    """Validate against the original main picture on both sides of the pipe."""
    x, y, u, v = region
    if not (
        all(type(n) is int for n in region)
        and 0 <= x < u <= w
        and 0 <= y < v <= h
        and w * h <= MAX_PIXELS
        and (u - x) * (v - y) <= MAX_HEAD_PIXELS
    ):
        raise ValueError("invalid head geometry")
    return (u - x) * (v - y) * 3


@dataclass(frozen=True)
class CroppedPicture(Timestamp):
    """Exact main stamp and geometry with only the requested masked regions."""

    width: int
    height: int
    regions: dict[Crop, bytes] = field(repr=False)


def extract(picture: Picture | CroppedPicture, region: Crop, owner: Crop) -> Head:
    """Return only the padded head at native resolution. No resize or JPEG."""
    w, h = picture.width, picture.height
    size = head_bytes(region, w, h)
    x, y, u, v = region
    if isinstance(picture, CroppedPicture):
        data = picture.regions.get(region)
        if data is None or len(data) != size:
            raise ValueError("missing or incomplete head region")
        return Head(u - x, v - y, owner, data)
    if len(picture.rgb) != w * h * 3:
        raise ValueError("invalid head geometry")
    pixels = memoryview(picture.rgb)
    data = b"".join(pixels[3 * (i * w + x) : 3 * (i * w + u)] for i in range(y, v))
    return Head(u - x, v - y, owner, data)
