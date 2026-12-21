"""Short-lived HTTPS grants for individual phone-generated images.

These jobs never enter the dashboard job registry or the agent's static
outputs mount. A grant confers no access to other jobs or device APIs.
"""
import asyncio
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import secrets
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.modules.mcp_general_tools.comfyui_tools import SimpleComfyUI
from selene_agent.modules.mcp_general_tools.image_sizes import AspectRatio, DEFAULT_RATIO, SIZES

_NO_STORE = {"Cache-Control": "no-store"}
_TTL = 3600
_LIMIT = 32


async def _https(request: Request):
    if request.scope["scheme"] != "https":
        raise HTTPException(403, "HTTPS required", headers=_NO_STORE)


router = APIRouter(prefix="/comfy/jobs", dependencies=[Depends(_https)])


class Prompt(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    prompt: str = Field(min_length=1, max_length=4000)
    aspect_ratio: AspectRatio = DEFAULT_RATIO
    # Accepted from older companions. Qwen-Image runs at CFG 1.
    negative_prompt: str | None = Field(default=None, max_length=2000)
    seed: int | None = Field(default=None, ge=0, lt=2**63)
    steps: int | None = Field(default=None, ge=1, le=100)


@dataclass
class Job:
    digest: bytes = field(repr=False)
    started: float = field(default_factory=time.monotonic)
    finished: float | None = None
    status: str = "pending"
    files: list[Path] = field(default_factory=list)
    directory: TemporaryDirectory = field(default_factory=TemporaryDirectory)


_jobs: dict[str, Job] = {}
_tasks: set[asyncio.Task] = set()


def _drop(job_id: str):
    job = _jobs.pop(job_id, None)
    if job is not None and job.finished is not None:
        job.directory.cleanup()


async def _generate(job_id: str, job: Job, body: Prompt):
    directory = Path(job.directory.name)
    try:
        async with SimpleComfyUI("text-to-image:8188") as comfy:
            comfy.config.output_dir = directory
            width, height = SIZES[body.aspect_ratio]
            result = await comfy.text_to_image(
                prompt=body.prompt, seed=body.seed, steps=body.steps,
                width=width, height=height,
                filename_prefix="mobile_" + job_id,
            )
        files = [Path(image["path"]) for image in result["images"]]
        if not 1 <= len(files) <= 12 or not all(
            p.resolve().parent == directory and p.suffix.lower() == ".png"
            and 0 < p.stat().st_size <= 24 * 1024 * 1024 for p in files
        ):
            raise ValueError("Invalid image output")
        job.files = files
        job.status = "done"
    except Exception:
        # Provider errors can contain prompt fragments and filesystem paths.
        job.status = "error"
    finally:
        job.finished = time.monotonic()
        if job_id not in _jobs or job.status != "done":
            job.directory.cleanup()


@router.post("")
async def submit(body: Prompt):
    if len(_tasks) >= _LIMIT:
        raise HTTPException(503, "Queue full", headers=_NO_STORE)
    if len(_jobs) >= _LIMIT:
        _drop(next(iter(_jobs)))
    job_id = str(uuid4())
    token = secrets.token_urlsafe(32)
    job = Job(hashlib.sha256(token.encode()).digest())
    _jobs[job_id] = job
    asyncio.get_running_loop().call_later(_TTL, _drop, job_id)
    task = asyncio.create_task(_generate(job_id, job, body))
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return JSONResponse({"job_id": job_id, "status": "pending", "access_token": token},
                        headers=_NO_STORE, status_code=202)


def _authorized(request: Request, job_id: str) -> Job:
    job = _jobs.get(job_id)
    if not job or time.monotonic() - job.started >= _TTL:
        _drop(job_id)
        raise HTTPException(404, "Job unavailable", headers=_NO_STORE)
    auth = request.headers.getlist("authorization")
    scheme, _, value = auth[0].partition(" ") if len(auth) == 1 else ("", "", "")
    if scheme.lower() != "bearer" or not secrets.compare_digest(
        hashlib.sha256(value.encode()).digest(), job.digest
    ):
        raise HTTPException(401, "Job grant required", headers=_NO_STORE)
    return job


@router.get("/{job_id}")
async def status(request: Request, job_id: str):
    job = _authorized(request, job_id)
    elapsed = (job.finished or time.monotonic()) - job.started
    return JSONResponse({
        "job_id": job_id, "status": job.status, "elapsed_ms": int(elapsed * 1000),
        "images": [{"url": f"/api/comfy/jobs/{job_id}/outputs/{i}"} for i in range(len(job.files))],
    }, headers=_NO_STORE)


@router.get("/{job_id}/outputs/{index}")
async def output(request: Request, job_id: str, index: int):
    job = _authorized(request, job_id)
    if not 0 <= index < len(job.files):
        raise HTTPException(404, "Image unavailable", headers=_NO_STORE)
    return FileResponse(job.files[index], media_type="image/png", headers=_NO_STORE)


@router.delete("/{job_id}", status_code=204)
async def release(request: Request, job_id: str):
    """Revoke access. This cannot interrupt an already queued ComfyUI job."""
    _authorized(request, job_id)
    _drop(job_id)
    return Response(status_code=204, headers=_NO_STORE)
