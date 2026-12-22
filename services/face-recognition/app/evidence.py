"""Private provenance for a single face in a full-frame JPEG."""

from dataclasses import dataclass
import hashlib
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

import config
from quality import source_box
from quality_gates import lighting_condition


class Conditions(BaseModel):
    """Descriptive coverage only. Never use these tags to identify someone."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)
    angle: Literal["front", "left", "right"] | None = None
    lighting: Literal["day", "ir"] | None = None
    outdoor: bool | None = None
    hat: bool | None = None

    @classmethod
    def measure(cls, frame, face, camera, hat=None):
        pose = np.asarray(getattr(face, "pose", None))
        angle = None
        if pose.shape == (3,) and pose.dtype.kind in "iuf" and np.isfinite(pose).all():
            yaw = float(pose[1])
            if abs(yaw) <= 90:
                angle = "left" if yaw < -12 else "right" if yaw > 12 else "front"
        profile = config.QUALITY_PROFILES.get(camera)
        return cls(angle=angle, lighting=lighting_condition(frame) if camera else None,
                   outdoor=profile.outdoor if profile else None, hat=hat)


class Subject(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    camera: str | None
    fov: Literal["standard", "panoramic_dual_lens"]
    frame_index: int | None = Field(ge=0)
    width: int
    height: int
    # Full-frame source pixels, exclusive right/bottom, as scored by quality.
    box: tuple[int, int, int, int]
    sha256: str = Field(pattern=r"^[a-f0-9]{64}$")

    @model_validator(mode="after")
    def valid_region(self):
        x1, y1, x2, y2 = self.box
        if not (0 <= x1 < x2 <= self.width and 0 <= y1 < y2 <= self.height):
            raise ValueError("invalid subject region")
        return self

    @classmethod
    def verify(cls, row, photo: bytes):
        """Only SQL NULL denotes a legacy image. Corruption must fail closed."""
        raw = row.get("subject")
        if raw is None:
            return None
        subject = cls.model_validate_json(raw)
        if (subject.sha256 != hashlib.sha256(photo).hexdigest()
                or row.get("camera", subject.camera) != subject.camera):
            raise ValueError("subject evidence changed")
        return subject


def encode(frame: np.ndarray) -> bytes:
    ok, jpeg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
    if not ok:
        raise RuntimeError("could not encode face image")
    return jpeg.tobytes()


@dataclass(frozen=True)
class Evidence:
    photo: bytes
    subject: Subject
    conditions: Conditions = Conditions()

    @classmethod
    def capture(cls, frame, face, camera, fov, frame_index, *, photo=None, hat=None):
        if photo is None:
            photo = encode(frame)
        h, w = frame.shape[:2]
        return cls(photo, Subject(
            camera=camera, fov=fov, frame_index=frame_index, width=w, height=h,
            box=source_box(face.bbox, w, h),
            sha256=hashlib.sha256(photo).hexdigest(),
        ), Conditions.measure(frame, face, camera, hat))
