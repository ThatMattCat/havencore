"""Coordinate file and vector side effects with the face service's SQL writes."""

import asyncio
from contextlib import asynccontextmanager
import logging
from pathlib import Path
from uuid import uuid4

from fastapi import HTTPException

import config
from db import db
from face_qdrant import vector_store

logger = logging.getLogger("face-recognition.gallery")
# One service process, as for the admin job registry. Never let a rebuild
# scan for orphans or a cleanup worker run through an in-flight addition.
lock = asyncio.Lock()


@asynccontextmanager
async def write():
    async with lock:
        started = None
        try:
            async with db.pool.acquire() as conn, conn.transaction():
                started = await conn.fetchval("SELECT now()")
                yield conn
        finally:
            # Always consult committed SQL, even after a lost COMMIT reply.
            # A long retry backlog belongs to the background worker.
            if started:
                await cleanup(since=started)


async def cleanup(ids=None, *, since=None):
    """Called under lock. Cleanup failures must never undo a committed review."""
    unlinked = 0
    try:
        if ids is None:
            rows = await db.pool.fetch("""
                SELECT * FROM face_cleanup WHERE $1::timestamptz IS NULL OR created_at >= $1
                ORDER BY created_at LIMIT 100
            """, since)
        else:
            rows = await db.pool.fetch("SELECT * FROM face_cleanup WHERE id=ANY($1::uuid[])", ids)
        root = Path(config.SNAPSHOT_DIR).resolve()
        for row in rows:
            try:
                # A blocked unlink must not leave a withdrawn vector in
                # search. Both operations are safe to retry after a crash.
                vector_pending = False
                if row["point_id"]:
                    try:
                        await asyncio.to_thread(vector_store.delete_point, str(row["point_id"]))
                    except Exception:
                        vector_pending = True
                    else:
                        await db.pool.execute("UPDATE face_cleanup SET point_id=NULL WHERE id=$1", row["id"])
                path = (root / row["path"]).resolve()
                if not path.is_relative_to(root):
                    raise ValueError("invalid gallery path")
                # An old absolute path and the newer relative form may coexist.
                shared = await db.pool.fetchval("""
                    SELECT EXISTS (SELECT FROM face_images WHERE path=ANY($1::text[]))
                        OR EXISTS (SELECT FROM face_detections WHERE snapshot_path=ANY($1::text[]))
                """, [str(path), str(path.relative_to(root)), row["path"]])
                if not shared and path.is_file():
                    path.unlink()
                    unlinked += 1
                if vector_pending:
                    raise RuntimeError("Index deletion pending")
                await db.pool.execute("DELETE FROM face_cleanup WHERE id=$1", row["id"])
            except Exception:
                logger.warning("Gallery cleanup deferred for %s", row["id"])
                await db.pool.execute("UPDATE face_cleanup SET created_at=now() WHERE id=$1", row["id"])
    except Exception:
        logger.warning("Gallery cleanup unavailable, will retry")
    return unlinked


async def queue_removal(conn, rows):
    return await conn.fetch("""
        WITH removed AS (
            DELETE FROM face_detections d
            USING unnest($1::uuid[], $2::bigint[]) AS old(id, revision)
            WHERE d.id=old.id AND d.revision=old.revision
            RETURNING snapshot_path
        )
        INSERT INTO face_cleanup (path) SELECT snapshot_path FROM removed RETURNING id
    """, [r["id"] for r in rows], [r["revision"] for r in rows])


async def remove_detections(rows):
    """A reviewed or relabeled row must not inherit an earlier purge decision."""
    if not rows:
        return 0, 0
    async with lock:
        deleted = await queue_removal(db.pool, rows)
        return len(deleted), await cleanup([item["id"] for item in deleted])


async def duplicate(conn, person_id, evidence):
    return await conn.fetchval("""
        SELECT EXISTS (SELECT FROM face_images
            WHERE person_id=$1 AND subject->>'sha256'=$2)
    """, person_id, evidence.subject.sha256)


async def persist(*, conn, directory, person_id, evidence, embedding, quality_score,
                  is_primary, source, detection_id=None, basis_images=()):
    """Stage cleanup independently before touching either external store.

    The reference and cancellation of its cleanup commit together. The
    pool has a spare connection for this single serialized writer.
    """
    if await duplicate(conn, person_id, evidence):
        raise HTTPException(409, "This photo is already in the gallery")
    image, point = uuid4(), uuid4()
    path = directory / str(person_id) / f"{image}.jpg"
    relative = str(path.relative_to(config.SNAPSHOT_DIR))
    await db.pool.execute("INSERT INTO face_cleanup (path,point_id) VALUES ($1,$2)", relative, point)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as target:
            target.write(evidence.photo)
        vector_store.upsert_point(
            point_id=str(point), vector=embedding.tolist(),
            payload={"person_id": str(person_id), "face_image_id": str(image), "source": source},
        )
    except Exception:
        raise HTTPException(503, "Reference storage unavailable") from None
    row = await db.insert_face_image(
        face_image_id=image, person_id=person_id, path=relative, qdrant_point_id=point,
        source=source, quality_score=quality_score, is_primary=is_primary,
        subject=evidence.subject.model_dump_json(), detection_id=detection_id, conn=conn,
        conditions=evidence.conditions.model_dump_json(), basis_images=basis_images,
    )
    await conn.execute("DELETE FROM face_cleanup WHERE point_id=$1", point)
    return {"row": row, "qdrant_point_id": point}


async def withdraw(conn, images, person, origin):
    """Retract an explicit reference and all automatic descendants.

    Deleting a source detection for retention may have severed its FK.
    Follow both the surviving gallery ancestry and older detection links.
    An explicit human review clears matched_images and stands on its own.
    """
    removed = 0
    while images:
        if any(image["is_primary"] or image["person_id"] != person for image in images):
            raise HTTPException(409, "Check ownership and choose another primary before removal")
        ids = [image["id"] for image in images]
        await conn.execute("DELETE FROM face_images WHERE id=ANY($1::uuid[])", ids)
        removed += len(ids)
        dependents = await conn.fetch("""
            WITH changed AS (
                UPDATE face_detections SET person_id=NULL, matched_images=NULL,
                    review_state='pending', embedding_contributed=false
                WHERE matched_images && $1::uuid[] AND id IS DISTINCT FROM $2 AND person_id=$3
                RETURNING id, revision
            )
            INSERT INTO face_rechecks (detection_id, revision) SELECT id, revision FROM changed
            ON CONFLICT (detection_id) DO UPDATE SET revision=EXCLUDED.revision
            RETURNING detection_id
        """, ids, origin, person)
        images = await conn.fetch("""
            SELECT * FROM face_images WHERE source='detection_auto'
              AND (basis_images && $1::uuid[] OR detection_id=ANY($2::uuid[])) FOR UPDATE
        """, ids, [item["detection_id"] for item in dependents])
    return removed
