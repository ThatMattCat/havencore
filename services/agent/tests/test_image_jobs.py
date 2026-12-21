"""Synthetic image jobs. No GPU, database or running agent required."""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import FastAPI

from selene_agent.api import comfy, image_enhance, image_jobs
from selene_agent.modules.mcp_general_tools.comfyui_tools import ComfyUIClient


RATIOS = {
    "1:1": (1024, 1024), "4:3": (1152, 864), "3:4": (864, 1152),
    "3:2": (1248, 832), "2:3": (832, 1248), "16:9": (1536, 864), "9:16": (864, 1536),
}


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
        assert params["filename_prefix"].startswith("mobile_")
        assert params["seed"] == 0 and params["steps"] == 20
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
        assert result.json() == {
            "status": "healthy", "job_grants": scheme == "https", "enhance": False,
            "aspect_ratios": [{"ratio": k, "width": w, "height": h} for k, (w, h) in RATIOS.items()],
        }


def check_qwen(workflow, *, steps=25, size=(1024, 1024)):
    nodes = {node["class_type"]: node["inputs"] for node in workflow.values()}
    assert nodes["UNETLoader"]["unet_name"] == "qwen_image_2.1_bf16.safetensors"
    assert nodes["TextEncodeQwenImage21"]["prompt"] == "day"
    assert nodes["TextEncodeQwenImage21"]["negative_prompt"] == ""
    assert nodes["KSampler"]["steps"] == steps
    assert nodes["KSampler"]["cfg"] == 1
    assert "steps" not in nodes["VAELoader"]
    latent = nodes["EmptyLatentImage"]
    assert (latent["width"], latent["height"]) == size
    return nodes


@pytest.fixture
def generate_graph(monkeypatch):
    generate = AsyncMock(return_value={"prompt_id": "local", "images": [{"filename": "test.png"}]})
    monkeypatch.setattr(ComfyUIClient, "generate", generate)
    return generate


@pytest.mark.parametrize("options", [
    *({"aspect_ratio": ratio} for ratio in RATIOS),
    {}, {"workflow": None}, {"workflow": "default", "negative_prompt": "haze", "steps": 20, "seed": 0},
    {"workflow": "qwen_image_2.1", "steps": 30, "seed": 123},
])
async def test_dashboard_uses_qwen(client, generate_graph, options):
    response = await client.post("/api/comfy/generate", json={"prompt": "day", **options})
    job_id = response.json()["job_id"]
    try:
        async with asyncio.timeout(5):
            while comfy._jobs[job_id]["status"] == "pending":
                await asyncio.sleep(0.01)
        status = (await client.get("/api/comfy/status/" + job_id)).json()
        assert status["status"] == "done"
        assert status["images"][0]["url"] == "/outputs/test.png"
        nodes = check_qwen(generate_graph.await_args.args[0], steps=options.get("steps", 25),
                           size=RATIOS[options.get("aspect_ratio", "1:1")])
        if "seed" in options:
            assert nodes["KSampler"]["seed"] == options["seed"]
        assert nodes["SaveImage"]["filename_prefix"] == "selene"
    finally:
        comfy._jobs.pop(job_id)


async def test_dashboard_rejects_unknown_workflow(client, generate_graph):
    response = await client.post("/api/comfy/generate", json={"prompt": "day", "workflow": "other"})
    assert response.status_code == 422
    generate_graph.assert_not_awaited()


@pytest.mark.parametrize("ratio, size", [
    *RATIOS.items(), (None, (1024, 1024)), ("square", (1024, 1024)), ("landscape", (1216, 832)),
    ("portrait", (832, 1216)), ("wide", (1344, 768)), ("tall", (768, 1344)),
])
async def test_chat_uses_qwen_and_preserves_aspect_ratio(generate_graph, ratio, size):
    from selene_agent.modules.mcp_general_tools.mcp_server import GeneralToolsServer

    result = await GeneralToolsServer().mcp.call_tool("generate_image", {"prompt": "day", "aspect_ratio": ratio})
    assert not result.is_error
    check_qwen(generate_graph.await_args.args[0], size=size)


async def test_chat_defaults_to_square(generate_graph):
    from selene_agent.modules.mcp_general_tools.mcp_server import GeneralToolsServer

    result = await GeneralToolsServer().mcp.call_tool("generate_image", {"prompt": "day"})
    assert not result.is_error
    check_qwen(generate_graph.await_args.args[0])


async def test_default_workflow_alias_is_qwen():
    async with ComfyUIClient() as client:
        assert await client.load_workflow("default") == await client.load_workflow("qwen_image_2.1")


@pytest.mark.parametrize("options", [
    *({"aspect_ratio": ratio} for ratio in RATIOS), {}, {"seed": 0, "steps": 20, "negative_prompt": "haze"},
])
async def test_mobile_qwen_writes_only_to_job_directory(monkeypatch, options):
    queue = AsyncMock(return_value="local")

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
        await image_jobs._generate("example", job, image_jobs.Prompt(prompt="day", **options))
        assert job.status == "done"
        nodes = check_qwen(queue.await_args.args[0], steps=options.get("steps", 25),
                          size=RATIOS[options.get("aspect_ratio", "1:1")])
        if "seed" in options:
            assert nodes["KSampler"]["seed"] == options["seed"]
        assert nodes["SaveImage"]["filename_prefix"] == "mobile_example"
        assert job.files == [Path(job.directory.name) / "result.png"]
        assert job.files[0].read_bytes() == b"synthetic"
    finally:
        image_jobs._drop("example")


async def test_reject_bad_ratios_before_queueing(client, generate_graph):
    from mcp.server.mcpserver.exceptions import ToolError
    from selene_agent.modules.mcp_general_tools.mcp_server import GeneralToolsServer

    args = {"prompt": "test", "aspect_ratio": "100:1"}
    for path in [JOBS, "/api/comfy/generate", "/api/comfy/enhance"]:
        assert (await client.post(path, json=args)).status_code == 422
    with pytest.raises(ToolError, match="aspect_ratio"):
        await GeneralToolsServer().mcp.call_tool("generate_image", args)
    generate_graph.assert_not_awaited()


@pytest.fixture
def local_model(client, monkeypatch):
    # The switchable provider is intentionally unusable.
    app = client._transport.app
    app.state.provider = object()
    app.state.model_name = "local-test"
    monkeypatch.setattr(image_enhance.config, "LLM_API_BASE", "http://vllm:8000/v1")
    session = MagicMock()
    monkeypatch.setattr(image_enhance.aiohttp, "ClientSession", session)
    post = session.return_value.__aenter__.return_value.post = MagicMock()
    response = post.return_value.__aenter__.return_value
    response.status = 200
    response.json = AsyncMock()
    return post, response


ENHANCE = "/api/comfy/enhance"


async def test_enhance_local_preview_only(client, local_model, generate_graph):
    post, response = local_model
    brief = {"prompt": 'Poster “夜  7!” and "A&B" twice "A&B"', "aspect_ratio": "9:16"}
    suggestion = 'A vertical poster reads “夜  7!” above "A&B" and "A&B" in blue.'
    response.json.return_value = {"choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps({"prompt": suggestion}), "reasoning": "hidden"}
    }]}
    reply = await client.post(ENHANCE, json=brief)
    assert reply.status_code == 200
    assert reply.json() == {"prompt": 'A vertical poster reads "夜  7!" above "A&B" and "A&B" in blue.'}
    assert reply.headers["cache-control"] == "no-store"
    post.assert_called_once()
    assert post.call_args.args == ("http://vllm:8000/v1/chat/completions",)
    assert post.call_args.kwargs["allow_redirects"] is False
    body = post.call_args.kwargs["json"]
    assert body["model"] == "local-test" and "tools" not in body
    assert "chat_template_kwargs" not in body and "response_format" not in body
    example = next(line for line in body["messages"][0]["content"].splitlines() if line.startswith("{"))
    assert '"OPEN"' in json.loads(example)["prompt"]
    assert [m["role"] for m in body["messages"]] == ["system", "user"]
    assert json.loads(body["messages"][1]["content"]) == {
        "prompt": 'Poster "夜  7!" and "A&B" twice "A&B"', "aspect_ratio": "9:16",
    }
    generate_graph.assert_not_awaited()


@pytest.mark.parametrize("first", [
    {"finish_reason": "length"},
    {"finish_reason": "stop", "message": {"content": "unwrapped private answer"}},
    {"finish_reason": "stop", "message": {"content": '{"prompt":"Missing lettering"}'}},
    {"finish_reason": "stop", "message": {"content": None}},
])
async def test_enhance_retries_only_the_preview(client, local_model, generate_graph, first):
    post, response = local_model
    brief = {"prompt": 'Kite with "UP" and "UP"', "aspect_ratio": "4:3"}
    valid = {"prompt": 'Watercolor of a kite with "UP" and "UP" on flags.'}
    response.json.side_effect = [
        {"choices": [first]},
        {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(valid)}}]},
    ]
    result = await client.post(ENHANCE, json=brief)
    assert result.status_code == 200 and result.json() == valid
    assert post.call_count == 2
    original, retry = [c.kwargs["json"] for c in post.call_args_list]
    assert retry["messages"][0]["content"] == original["messages"][0]["content"] + image_enhance._RETRY
    for body in (original, retry):
        assert body["model"] == "local-test" and "tools" not in body
        assert "chat_template_kwargs" not in body and "response_format" not in body
        assert [m["role"] for m in body["messages"]] == ["system", "user"]
        assert json.loads(body["messages"][1]["content"]) == brief
    generate_graph.assert_not_awaited()


async def test_enhance_server_error_is_not_retried(client, local_model):
    post, response = local_model
    response.status = 503
    assert (await client.post(ENHANCE, json={"prompt": "day"})).status_code == 502
    post.assert_called_once()


def test_quotes_preserve_apostrophes():
    assert image_enhance._quotes("A fox's sign: 'Winter's Rest', ‘Pine’s’, 「夜」") == [
        "Winter's Rest", "Pine’s", "夜",
    ]


def test_enhance_normalizes_only_delimiters():
    text = "A fox's sign: 'Winter's Rest', «Au revoir!», 「夜  7!」"
    assert image_enhance._straight_quotes(text) == 'A fox\'s sign: "Winter\'s Rest", "Au revoir!", "夜  7!"'
    assert image_enhance._quotes(image_enhance._straight_quotes(text)) == image_enhance._quotes(text)


async def test_enhance_defaults_to_square_and_advertises_support(client, local_model):
    post, response = local_model
    session = image_enhance.aiohttp.ClientSession.return_value.__aenter__.return_value
    session.get = MagicMock()
    session.get.return_value.__aenter__.return_value.status = 200
    assert (await client.get("/api/comfy/health")).json()["enhance"] is True
    response.json.return_value = {"choices": [{
        "finish_reason": "stop", "message": {"content": '{"prompt":"A square watercolor."}'},
    }]}
    assert (await client.post(ENHANCE, json={"prompt": "Watercolor"})).status_code == 200
    assert json.loads(post.call_args.kwargs["json"]["messages"][1]["content"])["aspect_ratio"] == "1:1"


@pytest.mark.parametrize("bad", [
    'No lettering', 'Sign "夜 7!"', 'Sign "夜  7!" and "extra"', 'Sign "夜  7!" "夜  7!"',
    "   ", "x" * 4001, None,
])
async def test_enhance_rejects_invalid_or_changed_text(client, local_model, bad):
    post, response = local_model
    response.json.return_value = {"choices": [{
        "finish_reason": "stop", "message": {"content": json.dumps({"prompt": bad})},
    }]}
    reply = await client.post(ENHANCE, json={"prompt": 'Sign "夜  7!"'})
    assert reply.status_code == 502 and "夜" not in reply.text
    assert post.call_count == 2


async def test_enhance_errors_and_local_only(client, local_model, monkeypatch):
    post, response = local_model
    for bad in [{"prompt": " "}, {"prompt": "x" * 4001}, {"prompt": "day", "tools": []}]:
        assert (await client.post(ENHANCE, json=bad)).status_code == 422
    post.assert_not_called()
    for payload in [{}, {"choices": [{"finish_reason": "length"}]},
                    {"choices": [{"finish_reason": "stop", "message": {"content": "private"}}]}]:
        response.json.return_value = payload
        result = await client.post(ENHANCE, json={"prompt": "private"})
        assert result.status_code == 502 and "private" not in result.text
    post.reset_mock()
    response.json.side_effect = asyncio.TimeoutError("private")
    assert (await client.post(ENHANCE, json={"prompt": "day"})).status_code == 502
    post.assert_called_once()
    post.reset_mock()
    monkeypatch.setattr(image_enhance.config, "LLM_API_BASE", "https://external.invalid/v1")
    assert (await client.post(ENHANCE, json={"prompt": "day"})).status_code == 503
    post.assert_not_called()
