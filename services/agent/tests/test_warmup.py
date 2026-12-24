"""Compare warmup with a fresh chat at the vLLM request boundary."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from openai.types.chat import ChatCompletionMessage
from selene_agent.autonomy.handlers import warmup
from selene_agent.orchestrator import AgentOrchestrator, EventType
from selene_agent.utils import agent_state, config, l4_context, retrieval


@pytest.mark.parametrize("phase", ["learning", "operating"])
@pytest.mark.parametrize("tts", ["kokoro", "chatterbox"])
@pytest.mark.parametrize(
    "l4",
    ["", "<persistent_memories>\n- Example\n</persistent_memories>"],
    ids=["without-l4", "with-l4"],
)
async def test_warmup_matches_first_chat_request(monkeypatch, phase, tts, l4):
    monkeypatch.setattr(config, "SYSTEM_PROMPT", "Test assistant")
    monkeypatch.setattr(config, "CURRENT_TIMEZONE", "UTC")
    monkeypatch.setattr(config, "TTS_PROVIDER", tts)
    monkeypatch.setattr(agent_state, "get_agent_phase", AsyncMock(return_value=phase))
    monkeypatch.setattr(l4_context, "build_l4_block", AsyncMock(return_value=l4))
    retrieved = "<retrieved_memories>Turn only</retrieved_memories>"
    monkeypatch.setattr(
        retrieval, "build_retrieval_block", AsyncMock(return_value=retrieved)
    )

    # Discovery order matters to Muse, including when it differs from name order.
    tools = [
        {
            "type": "function",
            "function": {
                "name": name,
                "description": name,
                "parameters": {"type": "object"},
            },
        }
        for name in ("zulu", "alpha")
    ]
    expected_tools = json.dumps(tools)
    client = MagicMock()
    message = ChatCompletionMessage(role="assistant", content="Hello")
    create = client.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=None
        )
    )
    orch = AgentOrchestrator(client, MagicMock(), "test-model", tools)
    result = await warmup.handle(
        {},
        client=client,
        mcp_manager=orch.mcp_manager,
        model_name=orch.model_name,
        base_tools=tools,
        provider_getter=orch.provider_getter,
    )
    assert result["status"] == "ok"
    await orch.initialize()
    events = [event async for event in orch.run("Hello")]
    assert events[-1].type == EventType.DONE

    ping, chat = [call.kwargs for call in create.await_args_list]
    assert ping["max_tokens"] == 1
    assert ping["model"] == chat["model"] == "test-model"
    assert ping["tool_choice"] == chat["tool_choice"] == "auto"
    assert json.dumps(ping["tools"]) == json.dumps(chat["tools"]) == expected_tools
    assert ping["messages"] == [
        chat["messages"][0],
        {"role": "user", "content": "ping"},
    ]
    assert chat["messages"][1] == {"role": "user", "content": retrieved}

    system = chat["messages"][0]
    assert system["role"] == "system"
    prompt = system["content"]
    assert prompt.startswith((l4 + "\n\n" if l4 else "") + config.SYSTEM_PROMPT)
    assert (config.SYSTEM_PROMPT_LEARNING_ADDENDUM in prompt) == (phase == "learning")
    assert (config.SYSTEM_PROMPT_OPERATING_ADDENDUM in prompt) == (phase == "operating")
    assert (config.SYSTEM_PROMPT_PARALINGUISTIC_ADDENDUM in prompt) == (
        tts == "chatterbox"
    )
    assert config.SYSTEM_PROMPT_EXPRESSION_ADDENDUM in prompt
