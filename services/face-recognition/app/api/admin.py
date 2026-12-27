"""Admin / operator endpoints.

Trigger maintenance jobs out-of-band:
  - rebuild-embeddings — full re-embed of every face_images row from disk;
    recovers from drift after a model swap, an interrupted enrollment, or
    any divergence between Postgres and Qdrant
"""

import asyncio
import logging
import time
import uuid as _uuid
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException

import config
import gallery
import pipeline
from db import db
from face_qdrant import vector_store


logger = logging.getLogger("face-recognition.api.admin")

router = APIRouter(prefix="/api/admin", tags=["admin"])


SNAPSHOT_DIR = Path(config.SNAPSHOT_DIR)
# One face-service process. Reserve maintenance work before scheduling it.
_jobs: Dict[str, Dict[str, Any]] = {}
_rebuild_lock = asyncio.Lock()


def _check_idle():
    for job in _jobs.values():
        if job["status"] == "running":
            raise HTTPException(409, {"error": "maintenance in progress", "job_id": job["job_id"]})


def _resolve(path: str) -> Path:
    """Same resolver as api/people.py — tolerate absolute + relative paths."""
    p = Path(path)
    if p.is_absolute():
        return p
    return SNAPSHOT_DIR / p


@router.post("/rebuild-embeddings")
async def start_rebuild_embeddings():
    """Kick off a full re-embed of every face_images row.

    Use cases:
      - A model bump changed embedding shape or distribution; the Qdrant
        index needs to match the model now in use.
      - Enrollment failed mid-way and orphan Qdrant points were left.
      - Routine sanity check that on-disk JPEGs still embed the way the
        DB thinks they do.

    Returns immediately with a job_id. Poll GET /api/admin/jobs/{job_id}
    for status. Only one rebuild can run at a time per process; a second
    request while one is in flight returns 409.
    """
    _check_idle()
    return _schedule_rebuild()


def _schedule_rebuild():
    job_id = str(_uuid.uuid4())
    _jobs[job_id] = {
        "job_id": job_id,
        "type": "rebuild_embeddings",
        "status": "running",
        "phase": "pending",
        "started_at": time.time(),
        "finished_at": None,
        "elapsed_ms": 0,
        "totals": {
            "images": 0,
            "re_embedded": 0,
            "missing_files": 0,
            "no_face": 0,
            "embed_failed": 0,
            "orphan_points_removed": 0,
        },
        "errors": [],
    }
    asyncio.create_task(_run_rebuild(job_id))
    return {"job_id": job_id, "status": "running"}


@router.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="job not found")
    if job["status"] == "running":
        job["elapsed_ms"] = int((time.time() - job["started_at"]) * 1000)
    return job


@router.get("/jobs")
async def list_jobs(limit: int = 20):
    """Most-recent jobs first; capped to keep the response small."""
    items = sorted(_jobs.values(), key=lambda j: j["started_at"], reverse=True)
    return {"jobs": items[:limit]}


async def _run_rebuild(job_id: str) -> None:
    """The actual worker. All errors are captured into the job record so
    the caller can see them via the poll endpoint instead of digging in
    server logs.
    """
    job = _jobs[job_id]
    async with _rebuild_lock:
        try:
            job["phase"] = "loading"
            rows = await db.list_all_face_images()
            job["totals"]["images"] = len(rows)

            job["phase"] = "embedding"
            for row in rows:
                fi_id: _uuid.UUID = row["id"]
                qd_id: _uuid.UUID = row["qdrant_point_id"]
                person_id: _uuid.UUID = row["person_id"]
                rel_or_abs = row["path"]
                source = row["source"]

                abs_path = _resolve(rel_or_abs)
                if not abs_path.exists():
                    job["totals"]["missing_files"] += 1
                    job["errors"].append({
                        "face_image_id": str(fi_id),
                        "reason": "file_missing",
                        "path": str(abs_path),
                    })
                    continue

                # Only explicit legacy uploads have known standard framing.
                # Even agent_enroll could be a URL or a tiled camera.
                if row["subject"] is None and source != "upload":
                    job["totals"]["embed_failed"] += 1
                    job["errors"].append({
                        "face_image_id": str(fi_id), "reason": "missing_provenance",
                    })
                    continue
                try:
                    photo = await asyncio.to_thread(abs_path.read_bytes)
                    best, evidence = await pipeline.select_saved_face(row, photo, for_learning=True)
                    if await asyncio.to_thread(abs_path.read_bytes) != photo:
                        raise ValueError("reference changed")
                except Exception:
                    job["totals"]["embed_failed"] += 1
                    job["errors"].append({
                        "face_image_id": str(fi_id),
                        "reason": "evidence_or_inference_failed",
                    })
                    continue

                if best.face is None:
                    job["totals"]["no_face"] += 1
                    job["errors"].append({
                        "face_image_id": str(fi_id),
                        "reason": best.rejection,
                    })
                    continue

                try:
                    # Inference ran outside the gallery lock. A delete
                    # may have withdrawn this exact reference.
                    async with gallery.lock:
                        if not await db.references_current(person_id, [fi_id]):
                            raise ValueError("reference removed")
                        # Same point id → in-place replace (Qdrant upsert semantics).
                        vector_store.upsert_point(
                            point_id=str(qd_id),
                            vector=best.face.normed_embedding.tolist(),
                            payload={
                                "person_id": str(person_id),
                                "face_image_id": str(fi_id),
                                "source": source,
                            },
                        )
                        await db.record_rebuild(fi_id, best.quality, evidence.subject.model_dump_json(),
                                                evidence.conditions.model_dump_json())
                        job["totals"]["re_embedded"] += 1
                except Exception as e:
                    job["totals"]["embed_failed"] += 1
                    job["errors"].append({
                        "face_image_id": str(fi_id),
                        "reason": "qdrant_or_db_write_failed",
                        "detail": str(e)[:200],
                    })

            job["phase"] = "cleaning_orphans"
            try:
                async with gallery.lock:
                    # Include additions committed during the rebuild.
                    committed = {str(r["qdrant_point_id"]): (str(r["id"]), str(r["person_id"]))
                                 for r in await db.pool.fetch(
                                     "SELECT id, person_id, qdrant_point_id FROM face_images")}
                    pairs = await asyncio.to_thread(vector_store.scroll_all_payload)
                    orphan_ids: List[str] = []
                    for point_id, payload in pairs:
                        # A duplicate point may claim a real image ID. Only
                        # the committed point belongs in this namespace.
                        if point_id not in committed:
                            orphan_ids.append(point_id)
                        else:
                            image, person = committed[point_id]
                            if (payload.get("face_image_id", image) != image
                                    or payload.get("person_id") != person):
                                job["errors"].append({"face_image_id": image,
                                                      "reason": "point_payload_mismatch"})
                    if orphan_ids:
                        removed = await asyncio.to_thread(
                            vector_store.delete_points, orphan_ids,
                        )
                        job["totals"]["orphan_points_removed"] = int(removed)
            except Exception as e:
                job["errors"].append({
                    "face_image_id": None,
                    "reason": "orphan_scan_failed",
                    "detail": str(e)[:200],
                })

            job["status"] = "done"
            job["phase"] = "done"
        except Exception as e:
            logger.exception("Rebuild job %s crashed: %s", job_id, e)
            job["status"] = "error"
            job["phase"] = "error"
            job["errors"].append({
                "face_image_id": None,
                "reason": "fatal",
                "detail": str(e)[:500],
            })
        finally:
            job["finished_at"] = time.time()
            job["elapsed_ms"] = int((job["finished_at"] - job["started_at"]) * 1000)
