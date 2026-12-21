"""Tests for /api/system/llm-provider — persistence + hot-swap semantics."""
from __future__ import annotations

from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def client():
    from selene_agent.api.agent import router
    app = FastAPI()
    app.include_router(router, prefix="/api")
    return TestClient(app)


def test_get_returns_current_provider_and_valid_list(client):
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    with patch(
        "selene_agent.api.agent.agent_state.get_llm_provider_name",
        AsyncMock(return_value="vllm"),
    ), patch(
        "selene_agent.api.agent.agent_state.get_state",
        AsyncMock(return_value=("vllm", now)),
    ), patch(
        "selene_agent.selene_agent.app", SimpleNamespace(state=SimpleNamespace(
            provider=SimpleNamespace(name="vllm", model="meta-models/Muse-Glimmer-1.5-30B")
        ))
    ):
        r = client.get("/api/system/llm-provider")

    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "vllm"
    assert body["model"] == "meta-models/Muse-Glimmer-1.5-30B"
    assert set(body["valid"]) == {"vllm", "anthropic", "openai"}
    assert body["since"].startswith("2026-04-20")


def test_post_invalid_provider_returns_400(client):
    r = client.post(
        "/api/system/llm-provider",
        json={"provider": "mystery-llm"},
    )
    assert r.status_code == 400
    assert "invalid provider" in r.json()["detail"]


def test_post_persists_and_hotswaps(client):
    now = datetime(2026, 4, 20, 12, 0, tzinfo=timezone.utc)
    fake_state = SimpleNamespace(
        provider=SimpleNamespace(name="vllm", model="meta-models/Muse-Glimmer-1.5-30B"),
        model_name="meta-models/Muse-Glimmer-1.5-30B",
    )
    new_provider = SimpleNamespace(name="anthropic", model="claude-opus-4-7")

    with patch(
        "selene_agent.api.agent.agent_state.set_llm_provider_name",
        AsyncMock(return_value=now),
    ) as set_mock, patch(
        "selene_agent.selene_agent.app", SimpleNamespace(state=fake_state)
    ), patch(
        "selene_agent.providers.build_provider", return_value=new_provider
    ) as build_mock:
        r = client.post(
            "/api/system/llm-provider",
            json={"provider": "anthropic"},
        )

    assert r.status_code == 200
    body = r.json()
    assert body["provider"] == "anthropic"
    assert body["model"] == "claude-opus-4-7"
    # Persisted exactly once with the new value.
    set_mock.assert_awaited_once_with("anthropic")
    # Factory was asked to build the new provider with the known vLLM model id.
    build_mock.assert_called_once()
    assert build_mock.call_args.kwargs["vllm_model"] == "meta-models/Muse-Glimmer-1.5-30B"
    # And the hot-swap landed on app.state.
    assert fake_state.provider is new_provider


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("error", [False, True])
def test_local_model_identity_survives_client_alias_and_redetection(monkeypatch, stream, error):
    import json
    from selene_agent import selene_agent as api

    model = "meta-models/Muse-Glimmer-1.5-30B"
    state = api.app.state
    monkeypatch.setattr(state, "client", object(), raising=False)
    monkeypatch.setattr(state, "model_name", "previous-model", raising=False)
    monkeypatch.setattr(state, "provider", SimpleNamespace(model="another-provider"), raising=False)

    async def run(prompt):
        # Simulate the local provider re-detecting its ID on a 404.
        state.model_name = model
        if error:
            yield SimpleNamespace(type=api.EventType.ERROR, data={"error": "failed"})
        else:
            yield SimpleNamespace(type=api.EventType.DONE, data={"content": "hello"})

    monkeypatch.setattr(api, "_build_ephemeral_orchestrator", AsyncMock(return_value=SimpleNamespace(run=run)))
    http = TestClient(api.app)
    result = http.post("/v1/chat/completions", json={
        "model": "legacy-client-name", "messages": [{"role": "user", "content": "hello"}], "stream": stream,
    })
    assert result.status_code == 200
    if stream:
        chunks = [json.loads(line[6:]) for line in result.text.splitlines() if line.startswith("data: {")]
        assert [chunk["model"] for chunk in chunks] == [model] * (1 if error else 2)
    else:
        assert result.json()["model"] == model
    assert [m["id"] for m in http.get("/v1/models").json()["data"]] == [model]


def test_detection_fallback_uses_configured_model_id(monkeypatch):
    from selene_agent import selene_agent as api

    monkeypatch.setattr(api.config, "LLM_MODEL_FALLBACK", "test-local-model")
    assert api._detect_model("http://unreachable.invalid", max_retries=0) == "test-local-model"
