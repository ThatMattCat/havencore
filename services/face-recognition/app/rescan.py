"""Historical matching only. No live capture, event publication or alerts."""

import asyncio
import hashlib
import json
import logging
import math
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

import cv2
import numpy as np

import config
import pipeline
import snapshots
from db import db
from face_qdrant import vector_store


logger = logging.getLogger("face-recognition.rescan")
BATCH = 200
MAX_ERROR_SAMPLES = 20


async def save(conn, job):
    await conn.execute("""
        INSERT INTO face_rescan (job) VALUES ($1::jsonb)
        ON CONFLICT (singleton) DO UPDATE SET job = EXCLUDED.job
    """, json.dumps(job))


async def restore():
    """An interrupted run needs explicit resume, even after a clean restart."""
    raw = await db.pool.fetchval("SELECT job FROM face_rescan")
    if not raw:
        return None
    job = json.loads(raw)
    if job["status"] == "running":
        job.update(status="cancelled", phase="interrupted", finished_at=time.time())
        await save(db.pool, job)
    return job


async def prepare(*, dry_run=False, preview=None):
    """Number one SQL snapshot, including ties. A late, backdated insert can't
    enter it. xmin invalidates a candidate on *any* concurrent row update.
    Only the latest run retains a work list. Applying reuses its proposals.
    """
    job = {
        "job_id": str(uuid4()), "type": "rescan_unknowns",
        "dry_run": dry_run, "preview_id": preview["job_id"] if preview else None,
        "status": "running", "phase": "scanning", "started_at": time.time(),
        "finished_at": None, "elapsed_ms": 0, "cursor": 0,
        "totals": dict(processed=0, examined=0, matched=0, no_match=0,
                       contributed=0, skipped_missing_snapshot=0, conflicts=0, errors=0),
        "errors": [], "error_counts": {},
    }
    async with db.pool.acquire() as conn, conn.transaction():
        if preview is None:
            await conn.execute("DELETE FROM face_rescan_items")
            await conn.execute("""
                INSERT INTO face_rescan_items (position, detection_id, detection_version)
                SELECT row_number() OVER (ORDER BY captured_at DESC, id DESC), id, xmin::text
                FROM face_detections
                WHERE review_eligible AND captured_at IS NOT NULL
                  AND ($1::int <= 0 OR captured_at >= now() - make_interval(days => $1))
            """, config.RETENTION_UNKNOWN_DAYS)
        else:
            saved = await conn.fetchval("SELECT job FROM face_rescan FOR UPDATE")
            if not saved or json.loads(saved)["job_id"] != preview["job_id"]:
                raise ValueError("Preview replaced")
        job["total"], job["high_water"] = await conn.fetchrow(
            "SELECT count(*), coalesce(max(position), 0) FROM face_rescan_items"
        )
        await save(conn, job)
    return job


async def page(job):
    # Preserve positions for deleted, changed or newly ineligible rows.
    return await db.pool.fetch("""
        SELECT i.*, d.id, d.camera, d.snapshot_path, d.captured_at, d.person_id, d.quality_score
        FROM face_rescan_items i LEFT JOIN face_detections d
          ON d.id = i.detection_id AND d.xmin::text = i.detection_version AND d.review_eligible
        WHERE i.position > $1 AND i.position <= $2
        ORDER BY i.position LIMIT $3
    """, job["cursor"], job["high_water"], BATCH)


@dataclass
class Result:
    reason: str
    person: UUID | None = None
    digest: bytes | None = None
    best: pipeline.BestFace | None = None
    frame: np.ndarray | None = None
    confidence: float = 0.


def _read_photo(row):
    if not snapshots.available(row):
        return None
    try:
        return snapshots.resolve(row["snapshot_path"]).read_bytes()
    except OSError:
        return None


async def match(row) -> Result:
    if row["id"] is None:
        return Result("conflicts")
    try:
        photo = await asyncio.to_thread(_read_photo, row)
        if not photo:
            return Result("skipped_missing_snapshot")
        frame = await asyncio.to_thread(cv2.imdecode, np.frombuffer(photo, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return Result("decode_or_inference_failed")
        camera = row["camera"]
        fov = await pipeline.resolve_fov_type(camera)
        best = await asyncio.to_thread(pipeline.select_best_face, [frame], fov, camera)
    except Exception:
        return Result("decode_or_inference_failed")
    if best.face is None:
        return Result("no_match")
    try:
        hits = await asyncio.to_thread(vector_store.query, best.face.normed_embedding, 3)
    except Exception:
        return Result("qdrant_query_failed")
    if not hits:
        return Result("no_match")
    try:
        score = float(hits[0].score)
    except (AttributeError, TypeError, ValueError):
        return Result("invalid_score")
    if not math.isfinite(score) or not -1 <= score <= 1:
        return Result("invalid_score")
    if score <= config.MATCH_THRESHOLD:
        return Result("no_match")
    try:
        person = UUID(str((hits[0].payload or {}).get("person_id")))
    except (AttributeError, ValueError):
        return Result("invalid_person_id_in_payload")
    # Bind a proposal to the exact bytes and person without retaining a
    # second identity link after a profile is erased.
    digest = hashlib.sha256(person.bytes)
    digest.update(photo)
    proposal = digest.digest()
    if row["proposal_digest"] is not None and proposal != row["proposal_digest"]:
        return Result("conflicts")
    # Retention or replacement can race slow inference even at the same path.
    current = await asyncio.to_thread(_read_photo, row)
    if not current:
        return Result("skipped_missing_snapshot")
    if current != photo:
        return Result("conflicts")
    return Result("matched", person, proposal, best, frame, score)


async def _claim(conn, row, result, dry_run):
    # A stale vector or profile deletion is a conflict, not a fatal FK error.
    if not await conn.fetchval("SELECT 1 FROM people WHERE id=$1 FOR KEY SHARE", result.person):
        return False
    if dry_run:
        # Store proposal metadata only, never claim the detection or train.
        return await conn.fetchval("""
            UPDATE face_rescan_items i SET proposal_digest = $2
            FROM face_detections d
            WHERE i.position = $1 AND d.id = i.detection_id
              AND d.xmin::text = i.detection_version AND d.review_eligible
              AND ($3::int <= 0 OR d.captured_at >= statement_timestamp() - make_interval(days => $3))
            RETURNING i.position
        """, row["position"], result.digest, config.RETENTION_UNKNOWN_DAYS)
    return await db.confirm_detection(
        detection_id=row["id"], person_id=result.person, embedding_contributed=False,
        snapshot_path=row["snapshot_path"], expected_version=row["detection_version"], conn=conn,
    )


def _error(progress, row, reason):
    progress["totals"]["errors"] += 1
    counts = progress["error_counts"]
    counts[reason] = counts.get(reason, 0) + 1
    if len(progress["errors"]) < MAX_ERROR_SAMPLES:
        progress["errors"].append({"detection_id": str(row["detection_id"]), "reason": reason})


async def checkpoint(job, row, result):
    # Commit the decision and cursor together. Never publish tentative totals
    # to polling clients, and don't overwrite a concurrent cancellation request.
    totals = job["totals"].copy()
    progress = dict(job, totals=totals, errors=job["errors"].copy(),
                    error_counts=job["error_counts"].copy(), cursor=row["position"])
    reason = result.reason
    async with db.pool.acquire() as conn, conn.transaction():
        if reason == "matched" and not await _claim(conn, row, result, job["dry_run"]):
            reason = "conflicts"
        totals["processed"] += 1
        if reason != "skipped_missing_snapshot":
            totals["examined"] += 1
        if reason in ("matched", "no_match", "skipped_missing_snapshot", "conflicts"):
            totals[reason] += 1
        else:
            _error(progress, row, reason)
        await save(conn, progress)
    job.update(cursor=progress["cursor"], totals=totals, errors=progress["errors"],
               error_counts=progress["error_counts"])

    # Only the legacy direct run may improve the gallery. Commit the claim
    # first so an interruption can never replay a reference addition.
    if (reason == "matched" and not job["dry_run"] and not job["preview_id"]
            and result.best.can_learn_from_snapshot(row["quality_score"])):
        try:
            if await pipeline.contribute_embedding_for_detection(
                person_id=result.person, detection_id=row["id"], face=result.best.face,
                frame=result.frame, limits=result.best.limits, quality=result.best.quality,
                confidence=result.confidence,
            ):
                totals["contributed"] += 1
        except Exception:
            _error(job, row, "contribute_failed")
        await save(db.pool, job)


async def run(job):
    try:
        while job["cursor"] < job["high_water"] and job["phase"] == "scanning":
            rows = await page(job)
            if not rows:
                raise RuntimeError("Incomplete rescan work list")
            for row in rows:
                if job["phase"] != "scanning":
                    break
                result = await match(row)
                if job["phase"] != "scanning":
                    break
                await checkpoint(job, row, result)
                del result
        status = "done" if job["cursor"] == job["high_water"] else "cancelled"
        finished = time.time()
        final = dict(job, status=status, phase=status, finished_at=finished,
                     elapsed_ms=int((finished - job["started_at"]) * 1000))
        async with db.pool.acquire() as conn, conn.transaction():
            if status == "done":
                await conn.execute("DELETE FROM face_rescan_items WHERE NOT $1 OR proposal_digest IS NULL",
                                   job["dry_run"])
            await save(conn, final)
        job.update(final)
    except Exception:
        # The last committed checkpoint remains resumable even if SQL is down.
        logger.exception("Rescan %s interrupted", job["job_id"])
        job.update(status="error", phase="error", finished_at=time.time())
