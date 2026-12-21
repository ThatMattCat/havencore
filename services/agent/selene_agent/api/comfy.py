"""ComfyUI proxy — fire-and-poll image generation for the dashboard."""
import asyncio
import time
import uuid
from typing import Any, Dict, Optional

import aiohttp
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel

from selene_agent.api import image_enhance, image_jobs
from selene_agent.modules.mcp_general_tools.comfyui_tools import DEFAULT_WORKFLOW, SimpleComfyUI
from selene_agent.modules.mcp_general_tools.image_sizes import AspectRatio, DEFAULT_RATIO, PRESETS, SIZES
from selene_agent.utils import logger as custom_logger

logger = custom_logger.get_logger('loki')

router = APIRouter()
router.include_router(image_jobs.router)
router.include_router(image_enhance.router)

COMFY_BASE = "http://text-to-image:8188"

_jobs: Dict[str, Dict[str, Any]] = {}
_JOBS_MAX = 200


def _evict_old_jobs() -> None:
    """Bound the in-memory job registry so it can't grow without limit over a
    long-running process (keep the most recent _JOBS_MAX by start time)."""
    if len(_jobs) <= _JOBS_MAX:
        return
    stale = sorted(_jobs, key=lambda j: _jobs[j].get("started_at", 0))[: len(_jobs) - _JOBS_MAX]
    for jid in stale:
        _jobs.pop(jid, None)


class GenerateRequest(BaseModel):
    prompt: str
    aspect_ratio: AspectRatio = DEFAULT_RATIO
    # Older dashboards still send this. Qwen-Image runs at CFG 1.
    negative_prompt: Optional[str] = None
    seed: Optional[int] = None
    steps: Optional[int] = None
    workflow: Optional[str] = None


async def _run_job(job_id: str, req: GenerateRequest) -> None:
    job = _jobs[job_id]
    try:
        async with SimpleComfyUI("text-to-image:8188") as comfy:
            width, height = SIZES[req.aspect_ratio]
            result = await comfy.text_to_image(
                prompt=req.prompt, seed=req.seed, steps=req.steps,
                width=width, height=height,
            )
        images = [
            {"filename": img["filename"], "url": f"/outputs/{img['filename']}"}
            for img in result.get("images", [])
        ]
        job["status"] = "done"
        job["images"] = images
        job["prompt_id"] = result.get("prompt_id")
        job["finished_at"] = time.time()
    except Exception as e:
        logger.error(f"ComfyUI job {job_id} failed: {e}")
        job["status"] = "error"
        job["error"] = str(e)
        job["finished_at"] = time.time()


@router.post("/comfy/generate")
async def generate(req: GenerateRequest):
    if not req.prompt.strip():
        raise HTTPException(status_code=400, detail="prompt is required")
    if req.workflow and req.workflow not in ("default", DEFAULT_WORKFLOW):
        raise HTTPException(status_code=422, detail="Unsupported image workflow")
    job_id = str(uuid.uuid4())
    _jobs[job_id] = {
        "status": "pending",
        "started_at": time.time(),
        "images": [],
    }
    _evict_old_jobs()
    asyncio.create_task(_run_job(job_id, req))
    return {"job_id": job_id, "status": "pending"}


@router.get("/comfy/status/{job_id}")
async def status(job_id: str):
    job = _jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="job not found")
    elapsed_ms = int(((job.get("finished_at") or time.time()) - job["started_at"]) * 1000)
    return {
        "job_id": job_id,
        "status": job["status"],
        "elapsed_ms": elapsed_ms,
        "images": job.get("images", []),
        "error": job.get("error"),
    }


@router.get("/comfy/health")
async def health(request: Request):
    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(
                f"{COMFY_BASE}/system_stats",
                timeout=aiohttp.ClientTimeout(total=3),
            ) as resp:
                if resp.status >= 400:
                    return JSONResponse(status_code=resp.status, content={"status": "unhealthy"})
                return {
                    "status": "healthy", "job_grants": request.scope["scheme"] == "https",
                    "aspect_ratios": PRESETS, "enhance": image_enhance.available(request),
                }
    except Exception as e:
        return JSONResponse(status_code=502, content={"status": "unhealthy", "error": str(e)})
