"""Versioned human reviews. Only an explicit add_reference writes a new vector."""

import asyncio
import base64
import hashlib
from typing import Literal
from uuid import UUID

import asyncpg
import cv2
import numpy as np
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import gallery
import pipeline
import snapshots
from api.people import _persist_enrollment
from db import db
from evidence import encode


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    request_id: UUID
    expected_revision: int = Field(strict=True, ge=0)
    action: Literal["label", "correct", "dismiss", "add_reference", "undo"]
    evidence_id: str | None = Field(None, pattern=r"^[0-9a-f]{64}$")
    person_id: UUID | None = None
    name: str | None = Field(None, min_length=1, max_length=200, pattern=r"^[^\x00-\x1f\x7f]+$")
    undo_request_id: UUID | None = None

    @model_validator(mode="after")
    def check_action(self):
        if self.action == "undo":
            if self.undo_request_id is None or self.evidence_id is not None:
                raise ValueError("Identify the review to undo")
        elif not self.evidence_id or self.undo_request_id is not None:
            raise ValueError("Review the current evidence first")
        target = self.action in ("label", "correct", "add_reference")
        if ((self.person_id is not None) + (self.name is not None) != int(target)
                or (self.action == "add_reference" and not self.person_id)):
            raise ValueError("Invalid review target")
        return self


def conflict():
    raise HTTPException(409, "Review changed or unavailable. Refresh before continuing.")


async def check_phone(conn, phone_id):
    # The agent authenticates the phone. Fence revocation in the same
    # transaction as the write, after potentially slow inference.
    if phone_id and not await conn.fetchval("""
        SELECT people_access='review' FROM paired_devices WHERE pairing_id=$1
          AND NOT display AND revoked_at IS NULL FOR SHARE
    """, phone_id):
        raise HTTPException(403, "Review unavailable")


async def verified(row):
    if not row:
        raise HTTPException(404, "Detection not found")
    if not row["snapshot_available"]:
        raise HTTPException(410, "Snapshot unavailable")
    if not row["review_eligible"] and not (
        row["person_id"] and row["review_state"] != "rejected"
        and (row["outcome"] == "identified" or
             (row["outcome"] == "unknown" and row["review_state"] == "confirmed"))
    ):
        conflict()
    photo = await asyncio.to_thread(snapshots.read, row)
    if not photo:
        raise HTTPException(410, "Snapshot unavailable")
    try:
        best, evidence = await pipeline.select_saved_face(row, photo)
    except ValueError:
        conflict()
    if not evidence:
        conflict()
    digest = hashlib.sha256(row["id"].bytes)
    digest.update(evidence.subject.model_dump_json().encode())
    actions = ["dismiss"]
    if row["review_eligible"]:
        actions.append("label")
    else:
        actions.append("correct")
        if not row["embedding_contributed"] and best.can_learn_from_snapshot(row["quality_score"]):
            actions.append("add_reference")
    return best, evidence, digest.hexdigest(), actions


def _crop(evidence, size=512):
    frame = cv2.imdecode(np.frombuffer(evidence.photo, np.uint8), cv2.IMREAD_COLOR)
    if frame is None or frame.shape[:2] != (evidence.subject.height, evidence.subject.width):
        conflict()
    left, top, right, bottom = evidence.subject.box
    crop = frame[top:bottom, left:right]
    if max(crop.shape[:2]) > size:
        scale = size / max(crop.shape[:2])
        width, height = (max(1, round(value * scale)) for value in crop.shape[:2][::-1])
        crop = cv2.resize(crop, (width, height), interpolation=cv2.INTER_AREA)
    return base64.b64encode(encode(crop)).decode("ascii")


async def _last(conn, row):
    return await conn.fetchrow("""
        SELECT r.*, p.name AS previous_name FROM face_reviews r
        LEFT JOIN people p ON p.id=r.previous_person
        WHERE detection_id=$1 AND revision=$2 AND action <> 'undo'
    """, row["id"], row["revision"])


async def preview(event):
    row = await db.get_detection(event)
    if not row:
        raise HTTPException(404, "Detection not found")
    last = await _last(db.pool, row)
    result = dict(id=event, revision=row["revision"], review_state=row["review_state"],
                  person_id=row["person_id"], person_name=row["person_name"],
                  embedding_contributed=row["embedding_contributed"], actions=[],
                  crop_jpeg=None, evidence_id=None, undo=None)
    if last:
        result.update(undo=dict(request_id=last["request_id"], action=last["action"],
                                person_id=last["previous_person"], person_name=last["previous_name"],
                                review_state=last["previous_state"]))
    try:
        _, evidence, token, actions = await verified(row)
        crop = await asyncio.to_thread(_crop, evidence)
        if await asyncio.to_thread(snapshots.read, row) != evidence.photo:
            conflict()
        result.update(actions=actions, evidence_id=token, crop_jpeg=crop)
    except HTTPException:
        if not last:
            raise
    if last:
        result["actions"].append("undo")
    if not await db.pool.fetchval("SELECT 1 FROM face_detections WHERE id=$1 AND revision=$2",
                                  event, row["revision"]):
        conflict()
    return result


async def _receipt(conn, event, command, phone_id):
    saved = await conn.fetchrow("""
        SELECT r.*, d.revision AS current_revision, d.person_id AS current_person,
               d.review_state AS current_state, d.embedding_contributed, p.name,
               i.id AS image_id, i.person_id AS owner
          FROM face_reviews r JOIN face_detections d ON d.id=r.detection_id
          LEFT JOIN people p ON p.id=d.person_id
          LEFT JOIN face_images i ON i.detection_id=d.id
         WHERE r.request_id=$1
    """, command.request_id)
    if not saved:
        return None
    if (saved["detection_id"] != event or saved["phone_id"] != phone_id
            or saved["request_hash"] != _fingerprint(command)
            or saved["revision"] != saved["current_revision"]
            or saved["person_id"] != saved["current_person"]
            or saved["review_state"] != saved["current_state"]
            or saved["reference_id"] != saved["image_id"]
            or saved["embedding_contributed"] != (saved["reference_id"] is not None)
            or (saved["reference_id"] and saved["owner"] != saved["person_id"])):
        conflict()
    return dict(id=event, request_id=command.request_id, action=saved["action"],
                revision=saved["revision"], person_id=saved["person_id"], person_name=saved["name"],
                review_state=saved["review_state"], embedding_contributed=saved["embedding_contributed"],
                reference_id=saved["reference_id"], removed=saved["removed"],
                undo_request_id=saved["undo_request_id"])


def _fingerprint(command):
    return hashlib.sha256(command.model_dump_json().encode()).digest()


async def _retract(conn, row, reference_id=None):
    """Remove only owned derivatives. Invalidate dependent automatic matches
    transitively, before any query can trust one of their gallery additions.
    """
    images = await conn.fetch("SELECT * FROM face_images WHERE detection_id=$1 FOR UPDATE", row["id"])
    if (len(images) != int(bool(row["embedding_contributed"]))
            or (reference_id and (not images or images[0]["id"] != reference_id))):
        # A pre-provenance contribution cannot be safely attributed.
        conflict()
    removed = 0
    while images:
        ids = []
        for image in images:
            if image["is_primary"] or (not removed and image["person_id"] != row["person_id"]):
                conflict()
            ids.append(image["id"])
        await conn.execute("DELETE FROM face_images WHERE id=ANY($1::uuid[])", ids)
        removed += len(ids)
        dependents = await conn.fetch("""
            WITH changed AS (
                UPDATE face_detections SET person_id=NULL, matched_images=NULL,
                    review_state='pending', embedding_contributed=false
                WHERE matched_images && $1::uuid[] AND id<>$2
                RETURNING id, revision
            )
            INSERT INTO face_rechecks (detection_id, revision) SELECT id, revision FROM changed
            ON CONFLICT (detection_id) DO UPDATE SET revision=EXCLUDED.revision
            RETURNING detection_id
        """, ids, row["id"])
        images = await conn.fetch("""
            SELECT * FROM face_images WHERE detection_id=ANY($1::uuid[])
              AND source='detection_auto' FOR UPDATE
        """, [item["detection_id"] for item in dependents])
    return removed


async def _change(conn, row, command, phone_id, verified_subject):
    event, action = row["id"], command.action
    person, state = row["person_id"], row["review_state"]
    reference, subject, removed = None, None, 0
    if action == "undo":
        last = await _last(conn, row)
        if (not last or last["request_id"] != command.undo_request_id
                or row["person_id"] != last["person_id"] or row["review_state"] != last["review_state"]
                or row["embedding_contributed"] != bool(last["reference_id"])):
            conflict()
        # Undo restores the label only. Never silently train again or
        # recreate a deleted profile, photo or vector.
        person, state = last["previous_person"], last["previous_state"]
        if last["reference_id"]:
            removed = await _retract(conn, row, last["reference_id"])
    else:
        best, evidence, token, actions = verified_subject
        if command.evidence_id != token or action not in actions:
            conflict()
        if await asyncio.to_thread(snapshots.read, row) != evidence.photo:
            raise HTTPException(410, "Snapshot unavailable")
        subject = evidence.subject.model_dump_json()
        if action == "add_reference":
            if person != command.person_id or await conn.fetchval(
                "SELECT 1 FROM face_images WHERE detection_id=$1", event,
            ):
                conflict()
            saved = await _persist_enrollment(
                conn=conn, person_id=person, detection_id=event, evidence=evidence,
                embedding=best.face.normed_embedding, quality_score=best.quality,
                source="detection_confirmed", is_primary=False,
            )
            reference = saved["row"]["id"]
        else:
            removed = await _retract(conn, row)
            if action == "dismiss":
                person, state = None, "rejected"
            else:
                target = await db.review_person(conn, command.person_id, command.name, create_only=True)
                if not target or target["id"] == person:
                    conflict()
                person, state = target["id"], "confirmed"
        if await asyncio.to_thread(snapshots.read, row) != evidence.photo:
            raise HTTPException(410, "Snapshot unavailable")

    revision = await conn.fetchval("""
        UPDATE face_detections SET person_id=$2, review_state=$3, embedding_contributed=$4,
            subject=coalesce(subject,$5::jsonb), matched_images=NULL WHERE id=$1 RETURNING revision
    """, event, person, state, reference is not None, subject)
    await conn.execute("""
        INSERT INTO face_reviews (request_id, detection_id, revision, action, phone_id, request_hash,
            previous_state, previous_person, review_state, person_id, reference_id, removed, undo_request_id)
        VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13)
    """, command.request_id, event, revision, action, phone_id, _fingerprint(command),
        row["review_state"], row["person_id"], state, person, reference, removed, command.undo_request_id)


async def apply(event: UUID, command: Action, phone_id: UUID | None):
    # A retry after a lost reply must not require live inference or even
    # an unexpired snapshot. Verify the committed state before returning it.
    await check_phone(db.pool, phone_id)
    prior = await _receipt(db.pool, event, command, phone_id)
    if prior:
        return prior
    evidence = None
    if command.action != "undo":
        row = await db.get_detection(event)
        if row and row["revision"] == command.expected_revision:
            evidence = await verified(row)
        # If another writer just committed, check for our exact request
        # once more under the row lock before reporting a conflict.
    try:
        async with gallery.write() as conn:
            row = await db.lock_detection(conn, event)
            await check_phone(conn, phone_id)
            prior = await _receipt(conn, event, command, phone_id)
            if prior:
                return prior
            if (not row or row["revision"] != command.expected_revision
                    or (command.action != "undo" and evidence is None)):
                conflict()
            await _change(conn, row, command, phone_id, evidence)
            receipt = await _receipt(conn, event, command, phone_id)
            if not receipt:
                conflict()
            return receipt
    except (asyncpg.UniqueViolationError, asyncpg.ForeignKeyViolationError):
        conflict()
