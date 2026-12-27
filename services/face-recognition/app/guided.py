"""One voluntary HA still. Only an explicit approval may persist the selected frame."""

import asyncio
import base64
from dataclasses import dataclass
import secrets
import time
from typing import Annotated, Literal
from uuid import UUID

import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictBool

import gallery
import ha_snapshot
import pipeline
from db import db
from evidence import Evidence, encode


class Command(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Sample(Command):
    sample_id: UUID
    camera: str = Field(pattern=r"^camera\.[a-z0-9_]+$", max_length=255)


class Capture(Sample):
    action: Literal["capture"]
    hat: StrictBool


class Discard(Sample):
    action: Literal["discard"]


class Save(Sample):
    action: Literal["save_reference"]
    proof: str = Field(pattern="^[a-f0-9]{64}$")


Change = Annotated[Capture | Discard | Save, Field(discriminator="action")]


@dataclass(frozen=True)
class Preview:
    proof: str
    evidence: Evidence
    quality: float
    expires: float


# Owned by the single face-service event loop. A pending slot also fences a
# late capture after cancellation. Timers retain only IDs, never the photo.
TTL = 60
MAX_PENDING = 8
# Longest side of the preview crop.
CROP_SIZE = 512
_pending: dict[tuple, Preview | object] = {}


def conflict():
    raise HTTPException(409, "Review changed or unavailable. Refresh before continuing.")


def _crop(evidence):
    frame = cv2.imdecode(np.frombuffer(evidence.photo, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (evidence.subject.height, evidence.subject.width):
        conflict()
    left, top, right, bottom = evidence.subject.box
    crop = frame[top:bottom, left:right]
    if max(crop.shape[:2]) > CROP_SIZE:
        scale = CROP_SIZE / max(crop.shape[:2])
        width, height = (max(1, round(value * scale)) for value in crop.shape[:2][::-1])
        crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    return base64.b64encode(encode(crop)).decode("ascii")


def _expire(key, marker):
    current = _pending.get(key)
    if current is marker or isinstance(current, Preview) and current.proof == marker:
        _pending.pop(key, None)


def forget(person):
    for key in list(_pending):
        if key[0] == person:
            del _pending[key]


async def _access(conn, person, phone, camera, *, lock=False):
    if phone and not await conn.fetchval("""
        SELECT people_access='review' AND people_enroll AND $2=ANY(cameras)
        FROM paired_devices WHERE pairing_id=$1 AND NOT display AND revoked_at IS NULL
    """ + (" FOR SHARE" if lock else ""), phone, camera):
        raise HTTPException(403, "Guided enrollment unavailable")
    if not await conn.fetchval("SELECT 1 FROM people WHERE id=$1", person):
        raise HTTPException(404, "Profile unavailable")


async def _capture(person, phone, change, key):
    if key in _pending or len(_pending) >= MAX_PENDING:
        conflict()
    marker = object()
    _pending[key] = marker
    loop = asyncio.get_running_loop()
    try:
        camera = change.camera
        await _access(db.pool, person, phone, camera)
        if _pending.get(key) is not marker:
            conflict()
        frames = await ha_snapshot.capture_burst(camera=camera, n=1, interval_ms=0)
        fov = await pipeline.resolve_fov_type(camera)
        best = await asyncio.to_thread(pipeline.select_best_face, frames, fov, camera, for_learning=True)
        if best.face is None:
            raise HTTPException(422, "Show just one clear face")
        evidence = await asyncio.to_thread(
            Evidence.capture, frames[best.frame_idx], best.face, camera, fov, best.frame_idx,
            hat=change.hat,
        )
        if len(evidence.photo) > 8 * 1024 * 1024 or await gallery.duplicate(db.pool, person, evidence):
            conflict()
        crop = await asyncio.to_thread(_crop, evidence)
        await _access(db.pool, person, phone, camera)
        if _pending.get(key) is not marker:
            conflict()
        proof = secrets.token_hex(32)
        _pending[key] = Preview(proof, evidence, best.quality, time.monotonic() + TTL)
        loop.call_later(TTL, _expire, key, proof)
        return dict(proof=proof, crop_jpeg=crop, conditions=evidence.conditions, ttl_seconds=TTL)
    except (ha_snapshot.HASnapshotError, TimeoutError):
        raise HTTPException(502, "Camera unavailable") from None
    finally:
        _expire(key, marker)


async def _save(person, phone, change, key, directory):
    sample = _pending.get(key)
    if (not isinstance(sample, Preview) or sample.proof != change.proof
            or time.monotonic() >= sample.expires):
        conflict()
    await _access(db.pool, person, phone, change.camera)
    # Check the precise reviewed JPEG again, including the original region
    # and both learning floors. Never capture a replacement on approval.
    original = sample.evidence
    best, evidence = await pipeline.select_saved_face(
        {"subject": original.subject.model_dump_json(), "camera": change.camera},
        original.photo, for_learning=True,
    )
    if not evidence or not best.can_learn_from_snapshot(sample.quality):
        conflict()
    async with gallery.write() as conn:
        await _access(conn, person, phone, change.camera, lock=True)
        if _pending.get(key) is not sample or time.monotonic() >= sample.expires:
            conflict()
        del _pending[key]
        saved = await gallery.persist(
            conn=conn, directory=directory, person_id=person, evidence=original,
            embedding=best.face.normed_embedding, quality_score=best.quality,
            source="guided", is_primary=False,
        )
    return dict(reference_id=saved["row"]["id"])


async def apply(person, phone, change, directory):
    key = (person, phone, change.camera, change.sample_id)
    if isinstance(change, Capture):
        result = await _capture(person, phone, change, key)
    elif isinstance(change, Discard):
        _pending.pop(key, None)
        result = {}
    else:
        try:
            result = await _save(person, phone, change, key, directory)
        finally:
            # Consume the matching proof even on revocation or failed inference.
            _expire(key, change.proof)
    return dict(action=change.action, person_id=person, camera=change.camera,
                sample_id=change.sample_id, **result)
