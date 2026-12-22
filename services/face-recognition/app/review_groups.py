"""Temporary review suggestions. Never store crops or embeddings in a ticket."""

import asyncio
import hashlib
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Literal
from uuid import UUID, uuid4

import asyncpg
from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, model_validator

import gallery
import matching
import review
import snapshots
from db import db
from evidence import Evidence, Subject

# Only an uninterrupted track or the very same saved region can collapse
# rows in the inbox. Similarity is reserved for explicit suggestions.
_OPEN = """
    WITH eligible AS (
        SELECT id, camera, captured_at, revision, quality_score,
               CASE WHEN subject IS NULL THEN id::text
                    WHEN review_track IS NOT NULL THEN 'track:' || review_track
                    ELSE 'crop:' || (subject->>'sha256') || ':' || (subject->>'box')
               END AS subject_key
        FROM face_detections d WHERE review_eligible AND captured_at IS NOT NULL
          AND NOT EXISTS (
              SELECT 1 FROM face_detections resolved
               WHERE resolved.camera=d.camera AND resolved.review_track=d.review_track
                 AND resolved.outcome='identified' AND resolved.person_id IS NOT NULL
                 AND resolved.review_state <> 'rejected'
          )
    ), groups AS (
        SELECT camera, subject_key, max(captured_at) AS latest,
               encode(sha256(convert_to(string_agg(id::text || ':' || revision, ',' ORDER BY id),
                                         'UTF8')), 'hex') AS group_revision
          FROM eligible GROUP BY camera, subject_key
    ), candidates AS (
        SELECT e.*, g.latest, g.group_revision FROM eligible e JOIN groups g USING(camera,subject_key)
    )
"""


def _thumbnail(row):
    if not row["subject"]:
        return None  # Legacy photos require fresh single-subject inference at review.
    photo = snapshots.read(row)
    if not photo:
        return None
    try:
        return review._crop(Evidence(photo, Subject.verify(row, photo)), 128)
    except HTTPException:
        return None


async def inbox(limit):
    events = []
    async with db.pool.acquire() as conn, conn.transaction():
        cursor = await conn.cursor(_OPEN + """
            SELECT d.*, c.group_revision FROM candidates c JOIN face_detections d USING(id)
            ORDER BY c.latest DESC, c.group_revision, c.quality_score DESC, c.captured_at DESC, c.id
        """)
        while batch := await cursor.fetch(64):
            for row in await snapshots.with_availability(batch):
                if not row["review_eligible"]:
                    continue
                if events and events[-1]["group_revision"] == row["group_revision"]:
                    events[-1]["appearances"] += 1
                    continue
                if len(events) == limit:
                    return events
                item = {key: row[key] for key in (
                    "id", "camera", "captured_at", "confidence", "quality_score", "review_state",
                    "outcome", "quality_reason", "review_eligible", "snapshot_available",
                    "revision", "group_revision",
                )}
                thumb = await asyncio.to_thread(_thumbnail, row)
                if row["subject"] and not thumb:
                    continue
                events.append(dict(item, appearances=1, thumb_jpeg=thumb))
    return events


@dataclass
class Ticket:
    expires: float
    phone: UUID | None
    anchor: UUID
    # Included and excluded suggestions must still have their original evidence.
    versions: dict
    applied: dict | None = None


_tickets = OrderedDict()
TTL = 120


def _remember(cache, value):
    now = time.monotonic()
    while cache and (len(cache) >= 128 or next(iter(cache.values())).expires <= now):
        cache.popitem(last=False)
    token = uuid4()
    cache[token] = value
    return token


async def _verified(event):
    row = await db.get_detection(event)
    if not row or not row["review_eligible"]:
        review.conflict()
    return row, await review.verified(row)


async def related(event, group_revision, phone):
    await review.check_phone(db.pool, phone)
    candidates = await db.pool.fetch(_OPEN + """
        SELECT c.* FROM candidates c JOIN candidates anchor ON anchor.id=$1
        WHERE anchor.group_revision=$2 AND c.camera=anchor.camera
        ORDER BY (c.id=$1) DESC, (c.group_revision=$2) DESC,
                 abs(extract(epoch FROM c.captured_at-anchor.captured_at)), c.id LIMIT 16
    """, event, group_revision)
    if not candidates:
        review.conflict()
    items, versions = [], {}
    anchor = None
    for candidate in candidates:
        key = candidate["id"]
        try:
            row, (best, evidence, evidence_id, _) = await _verified(key)
        except HTTPException:
            if key == event:
                raise
            continue
        if row["revision"] != candidate["revision"]:
            review.conflict()
        if key == event:
            anchor = best.face
        elif not matching.consistent(anchor, best.face):
            continue
        versions[key] = (row["revision"], evidence_id, candidate["group_revision"])
        items.append(dict(id=key, camera=row["camera"], captured_at=row["captured_at"],
                          revision=row["revision"], review_state=row["review_state"],
                          evidence_id=evidence_id, crop_jpeg=await asyncio.to_thread(review._crop, evidence, 256)))
        if len(items) == 8:
            break
    await _current(db.pool, versions)
    await review.check_phone(db.pool, phone)
    token = _remember(_tickets, Ticket(time.monotonic() + TTL, phone, event, versions))
    return dict(token=token, items=items)


async def _current(conn, versions):
    rows = await conn.fetch(_OPEN + """
        SELECT id, group_revision FROM candidates WHERE id=ANY($1::uuid[])
    """, list(versions))
    if {r["id"]: r["group_revision"] for r in rows} != {k: v[2] for k, v in versions.items()}:
        review.conflict()


class Item(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: UUID
    command: review.Action


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    token: UUID
    items: list[Item] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def validate_items(self):
        first = self.items[0].command
        if (first.action not in ("label", "dismiss", "undo")
                or len({i.id for i in self.items}) != len(self.items)
                or len({i.command.request_id for i in self.items}) != len(self.items)
                or any(i.command.name or i.command.action != first.action
                       or i.command.person_id != first.person_id for i in self.items)):
            raise ValueError("Choose one existing profile, dismissal or undo")
        return self


def _ticket(event, batch, phone):
    ticket = _tickets.get(batch.token)
    if (not ticket or ticket.expires <= time.monotonic() or ticket.phone != phone
            or ticket.anchor != event):
        review.conflict()
    for item in batch.items:
        version = ticket.versions.get(item.id)
        cmd = item.command
        if not version:
            review.conflict()
        if cmd.action == "undo":
            if (not ticket.applied or ticket.applied.get(item.id) != cmd.undo_request_id
                    or cmd.expected_revision != version[0] + 1):
                review.conflict()
        elif (cmd.expected_revision, cmd.evidence_id) != version[:2]:
            review.conflict()
    return ticket


async def _receipts(conn, batch, phone):
    rows = [await review._receipt(conn, i.id, i.command, phone) for i in batch.items]
    if any(rows) and not all(rows):
        review.conflict()
    return rows if all(rows) else None


async def apply(event, batch, phone):
    await review.check_phone(db.pool, phone)
    ticket = _ticket(event, batch, phone)
    prior = await _receipts(db.pool, batch, phone)
    if prior:
        return prior
    undo = batch.items[0].command.action == "undo"
    evidence = {}
    if not undo:
        for key, (revision, expected, _) in ticket.versions.items():
            row, verified = await _verified(key)
            if row["revision"] != revision or verified[2] != expected:
                review.conflict()
            if key != event and not matching.consistent(evidence[event][0].face, verified[0].face):
                review.conflict()
            evidence[key] = verified
    try:
        async with gallery.write() as conn:
            rows = {key: await db.lock_detection(conn, key) for key in sorted(ticket.versions)}
            await review.check_phone(conn, phone)
            _ticket(event, batch, phone)
            prior = await _receipts(conn, batch, phone)
            if prior:
                return prior
            if not undo:
                await _current(conn, ticket.versions)
                for key, verified in evidence.items():
                    if await asyncio.to_thread(snapshots.read, rows[key]) != verified[1].photo:
                        review.conflict()
            for item in batch.items:
                row = rows[item.id]
                if (not row or row["revision"] != item.command.expected_revision
                        or row["embedding_contributed"] or (not undo and not row["review_eligible"])):
                    review.conflict()
                await review._change(conn, row, item.command, phone, evidence.get(item.id))
            receipts = await _receipts(conn, batch, phone)
            _ticket(event, batch, phone)
            if not receipts or any(r["removed"] or r["embedding_contributed"] for r in receipts):
                review.conflict()
        if not undo:
            ticket.applied = {i.id: i.command.request_id for i in batch.items}
        return receipts
    except (asyncpg.UniqueViolationError, asyncpg.ForeignKeyViolationError):
        review.conflict()


class Scope(BaseModel):
    model_config = ConfigDict(extra="forbid")
    scope: Literal["rejected", "all_unknowns"]
    camera: str | None = Field(None, min_length=1, max_length=255)


class Delete(Scope):
    token: UUID


@dataclass
class Cleanup:
    expires: float
    scope: Scope
    digest: bytes


_cleanups = OrderedDict()


async def _scope(conn, scope, *, lock=False):
    rows = await conn.fetch("""
        SELECT id, revision, review_state, outcome, snapshot_path FROM face_detections
        WHERE person_id IS NULL AND ($1::text IS NULL OR camera=$1)
          AND (NOT $2 OR review_state='rejected') ORDER BY id
    """ + (" FOR UPDATE" if lock else ""), scope.camera, scope.scope == "rejected")
    digest = hashlib.sha256()
    for row in rows:
        digest.update(row["id"].bytes + row["revision"].to_bytes(8, "big"))
    return rows, digest.digest()


async def cleanup_preview(scope, phone):
    await review.check_phone(db.pool, phone)
    rows, digest = await _scope(db.pool, scope)
    await review.check_phone(db.pool, phone)
    result = dict(**scope.model_dump(), events=len(rows),
                  ignored=sum(r["review_state"] == "rejected" for r in rows),
                  no_face=sum(r["outcome"] == "no_face" for r in rows),
                  snapshots=len({r["snapshot_path"] for r in rows if r["snapshot_path"].strip()}))
    if not phone and rows:
        result["token"] = _remember(_cleanups, Cleanup(time.monotonic() + TTL, scope, digest))
    return result


async def purge(command):
    preview = _cleanups.get(command.token)
    if not preview or preview.scope != Scope(scope=command.scope, camera=command.camera):
        review.conflict()
    async with gallery.lock:
        async with db.pool.acquire() as conn, conn.transaction():
            rows, digest = await _scope(conn, command, lock=True)
            if preview.expires <= time.monotonic() or preview.digest != digest:
                review.conflict()
            deleted = await gallery.queue_removal(conn, rows)
            if len(deleted) != len(rows):
                review.conflict()
        _cleanups.pop(command.token, None)
        files = await gallery.cleanup([r["id"] for r in deleted])
    return dict(scope=command.scope, camera=command.camera, rows_deleted=len(rows), files_unlinked=files)
