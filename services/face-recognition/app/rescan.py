"""Historical matching only. No live capture, event publication or alerts."""

import asyncio
import hashlib
import json
import logging
import time
from dataclasses import dataclass
from uuid import UUID, uuid4

import config
import matching
import pipeline
import snapshots
from db import db
from evidence import Evidence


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
        SELECT i.*, d.id, d.camera, d.snapshot_path, d.captured_at, d.person_id, d.quality_score, d.subject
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
    evidence: Evidence | None = None
    confidence: float = 0.
    gallery_match: matching.Match | None = None
    revision: int | None = None


async def match(row) -> Result:
    if row["id"] is None:
        return Result("conflicts")
    try:
        photo = await asyncio.to_thread(snapshots.read, row)
        if not photo:
            return Result("skipped_missing_snapshot")
        best, evidence = await pipeline.select_saved_face(row, photo)
    except Exception:
        return Result("decode_or_inference_failed")
    if best.face is None:
        return Result("no_match")
    try:
        result = await asyncio.to_thread(matching.match_views, best.views)
    except Exception:
        return Result("qdrant_query_failed")
    if result.reason and result.reason != "ambiguous_identity":
        return Result(result.reason)
    if result.person is None:
        return Result("no_match")
    # Bind even a legacy preview to the exact re-detected box, FOV and
    # photo digest. Never apply a pre-upgrade proposal to a different face.
    person = result.person
    digest = hashlib.sha256(person.bytes)
    digest.update(evidence.subject.model_dump_json().encode())
    proposal = digest.digest()
    if row["proposal_digest"] is not None and proposal != row["proposal_digest"]:
        return Result("conflicts")
    # Retention or replacement can race slow inference even at the same path.
    current = await asyncio.to_thread(snapshots.read, row)
    if not current:
        return Result("skipped_missing_snapshot")
    if current != photo:
        return Result("conflicts")
    return Result("matched", person, proposal, best, evidence, result.score, result)


async def _claim(conn, row, result, dry_run):
    # A stale vector or profile deletion is a conflict, not a fatal FK error.
    if not await conn.fetchval("SELECT 1 FROM people WHERE id=$1 FOR KEY SHARE", result.person):
        return False
    images = await db.resolve_match(result.gallery_match, conn=conn)
    if images is None:
        return False
    if await asyncio.to_thread(snapshots.read, row) != result.evidence.photo:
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
    claimed = await db.confirm_detection(
        detection_id=row["id"], person_id=result.person, embedding_contributed=False,
        snapshot_path=row["snapshot_path"], expected_version=row["detection_version"], conn=conn,
        subject=result.evidence.subject.model_dump_json(), matched_images=images,
    )
    if claimed:
        result.revision = claimed["revision"]
    return claimed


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
                evidence=result.evidence, limits=result.best.limits, quality=result.best.quality,
                confidence=result.confidence, expected_revision=result.revision,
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


async def recheck_dependents():
    """Only automatic decisions invalidated by a withdrawn reference.
    Never call live capture, train, send alerts or overwrite a human edit.
    """
    # Even a stale runner-up can force an ambiguous result. Wait for
    # committed vector withdrawals before finalizing a fresh decision.
    if await db.pool.fetchval("SELECT 1 FROM face_cleanup WHERE point_id IS NOT NULL LIMIT 1"):
        return
    work = await db.pool.fetch("""
        WITH batch AS (
            UPDATE face_rechecks SET queued_at=now() WHERE detection_id IN (
                SELECT detection_id FROM face_rechecks ORDER BY queued_at, detection_id LIMIT 50
            ) RETURNING detection_id, revision
        )
        SELECT d.*, q.revision AS queued, NULL::bytea AS proposal_digest
          FROM batch q JOIN face_detections d ON d.id=q.detection_id
    """)
    for row in work:
        revision = row["queued"]
        result = None
        if revision == row["revision"]:
            result = await match(row)
            if result.reason not in ("matched", "no_match", "skipped_missing_snapshot"):
                continue
        async with db.pool.acquire() as conn, conn.transaction():
            current = await db.lock_detection(conn, row["id"])
            if current and revision == current["revision"] and result and result.person:
                images = await db.resolve_match(result.gallery_match, conn=conn)
                if images is None:
                    continue
                if await asyncio.to_thread(snapshots.read, current) == result.evidence.photo:
                    await conn.execute("""
                        UPDATE face_detections SET person_id=$2, review_state='confirmed',
                            matched_images=$3 WHERE id=$1
                    """, row["id"], result.person, images or None)
            await conn.execute("DELETE FROM face_rechecks WHERE detection_id=$1 AND revision=$2",
                               row["id"], revision)
