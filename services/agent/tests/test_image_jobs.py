"""Synthetic companion jobs. No GPU, database or running agent required."""
import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx
import pytest
from fastapi import FastAPI

from selene_agent.api import comfy, image_jobs


@pytest.fixture
async def client(monkeypatch):
    app = FastAPI()
    app.include_router(comfy.router, prefix="/api")
    fake = MagicMock()
    fake.return_value.__aenter__.return_value = fake
    fake.config = SimpleNamespace()
    monkeypatch.setattr(image_jobs, "SimpleComfyUI", fake)

    gate = asyncio.Event()
    async def generate(**params):
        if params["prompt"] == "wait":
            await gate.wait()
        if params["prompt"] == "fail":
            raise ValueError("private provider details")
        assert params["workflow_name"] == "default"
        assert params["9"]["filename_prefix"].startswith("mobile_")
        assert params["seed"] == 0 and params["3"]["steps"] == 20
        directory = fake.config.output_dir
        assert "outputs" not in directory.parts
        images = []
        for i in range(2):
            path = directory / f"test{i}.png"
            path.write_bytes(f"sample{i}".encode())
            images.append({"path": str(path)})
        return {"images": images}

    fake.text_to_image = generate
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="https://test") as http:
        http.gate = gate
        yield http
    for key in list(image_jobs._jobs):
        image_jobs._drop(key)


JOBS = "/api/comfy/jobs"
PROMPT = {"prompt": "day", "seed": 0, "steps": 20}


async def submit(client, body=PROMPT):
    response = await client.post(JOBS, json=body)
    assert response.status_code == 202
    assert response.headers["cache-control"] == "no-store"
    data = response.json()
    await asyncio.sleep(0)
    return JOBS + "/" + data["job_id"], {"Authorization": "Bearer " + data["access_token"]}


async def test_isolated_outputs(client):
    path, auth = await submit(client)
    _, other = await submit(client)
    status = await client.get(path, headers=auth)
    assert status.json()["status"] == "done"
    assert "access_token" not in status.text
    assert (await client.get("/api/comfy/status/" + status.json()["job_id"])).status_code == 404
    image = status.json()["images"][1]["url"]
    for url in [path, image]:
        for headers in [{}, other, list(auth.items()) * 2]:
            assert (await client.get(url, headers=headers)).status_code == 401
        assert (await client.get("http://test" + url, headers=auth)).status_code == 403
    result = await client.get(image, headers=auth)
    assert result.headers["cache-control"] == "no-store"
    assert result.content == b"sample1"
    assert (await client.get(path + "/outputs/-1", headers=auth)).status_code == 404
    assert (await client.delete(path, headers=other)).status_code == 401
    folder = Path(image_jobs._jobs[status.json()["job_id"]].directory.name)
    assert (await client.delete(path, headers=auth)).status_code == 204
    assert not folder.exists()
    assert (await client.get(image, headers=auth)).status_code == 404


async def test_transport_limits_and_expiry(client, monkeypatch):
    assert (await client.post("http://test" + JOBS, json=PROMPT,
                              headers={"X-Forwarded-Proto": "https"})).status_code == 403
    for bad in [{"prompt": "  "}, {"steps": 0}, {"seed": -1}, {"workflow": "other"}]:
        assert (await client.post(JOBS, json=PROMPT | bad)).status_code == 422
    path, auth = await submit(client, {"prompt": "fail"})
    response = await client.get(path, headers=auth)
    assert response.json()["status"] == "error" and "private provider" not in response.text
    monkeypatch.setattr(image_jobs, "_TTL", 0)
    assert (await client.get(path, headers=auth)).status_code == 404


async def test_releasing_pending_job_does_not_publish(client):
    result = (await client.post(JOBS, json=PROMPT | {"prompt": "wait"})).json()
    path = JOBS + "/" + result["job_id"]
    grant = {"Authorization": "Bearer " + result["access_token"]}
    job = image_jobs._jobs[result["job_id"]]
    assert (await client.get(path, headers=grant)).json()["status"] == "pending"
    assert (await client.delete(path, headers=grant)).status_code == 204
    client.gate.set()
    await asyncio.gather(*image_jobs._tasks)
    assert not Path(job.directory.name).exists()
    assert (await client.get(path, headers=grant)).status_code == 404


async def test_health_negotiates_job_grants(client, monkeypatch):
    session = MagicMock()
    session.return_value.__aenter__.return_value.get = MagicMock()
    session.return_value.__aenter__.return_value.get.return_value.__aenter__.return_value.status = 200
    monkeypatch.setattr(comfy.aiohttp, "ClientSession", session)
    for scheme in ["http", "https"]:
        result = await client.get(f"{scheme}://test/api/comfy/health")
        assert result.json() == {"status": "healthy", "job_grants": scheme == "https"}


async def test_default_workflow_writes_only_to_job_directory(monkeypatch):
    from selene_agent.modules.mcp_general_tools.comfyui_tools import ComfyUIClient

    async def queue(self, workflow):
        assert workflow["3"]["inputs"]["steps"] == 20
        assert workflow["3"]["inputs"]["seed"] == 0
        assert workflow["6"]["inputs"]["text"] == "day"
        assert workflow["7"]["inputs"]["text"] == "haze"
        assert workflow["9"]["inputs"]["filename_prefix"] == "mobile_example"
        return "local"

    async def completed(self, prompt_id):
        return {"outputs": {"9": {"images": [{"filename": "result.png"}]}}}

    async def download(self, *args):
        return b"synthetic"

    monkeypatch.setattr(ComfyUIClient, "queue_prompt", queue)
    monkeypatch.setattr(ComfyUIClient, "wait_for_completion", completed)
    monkeypatch.setattr(ComfyUIClient, "download_image", download)
    job = image_jobs.Job(b"test")
    image_jobs._jobs["example"] = job
    try:
        await image_jobs._generate("example", job, image_jobs.Prompt(**PROMPT, negative_prompt="haze"))
        assert job.status == "done"
        assert job.files == [Path(job.directory.name) / "result.png"]
        assert job.files[0].read_bytes() == b"synthetic"
    finally:
        image_jobs._drop("example")
