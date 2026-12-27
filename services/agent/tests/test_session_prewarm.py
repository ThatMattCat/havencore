"""Pre-warming a resumed session's history before its first turn."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from openai.types.chat import ChatCompletionMessage

from selene_agent.orchestrator import AgentOrchestrator, EventType
from selene_agent.utils import l4_context, retrieval
from selene_agent.utils.session_pool import SessionOrchestratorPool

HISTORY = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "earlier question"},
    {"role": "assistant", "content": "earlier answer", "tool_calls": None},
]


def _client(delay: float = 0.0):
    client = MagicMock()
    message = ChatCompletionMessage(role="assistant", content="Hello")

    async def create(**kwargs):
        if delay:
            await asyncio.sleep(delay)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=None,
        )

    client.chat.completions.create = AsyncMock(side_effect=create)
    return client


def _orch(client, messages):
    orch = AgentOrchestrator(client, MagicMock(), "test-model", [], session_id="s1")
    orch.messages = [dict(m) for m in messages]
    orch._l4_pending = False
    return orch


def _pool(client, orch):
    pool = SessionOrchestratorPool(
        client=client, mcp_manager=MagicMock(), model_name="test-model",
        tools=[], max_size=8,
    )
    pool._sessions[orch.session_id] = orch
    return pool


async def test_prewarm_shares_the_next_turns_prefix(monkeypatch):
    monkeypatch.setattr(l4_context, "build_l4_block", AsyncMock(return_value=""))
    monkeypatch.setattr(
        retrieval, "build_retrieval_block", AsyncMock(return_value="<retrieved/>")
    )
    client = _client()
    orch = _orch(client, HISTORY)
    before = [dict(m) for m in orch.messages]
    last_query = orch.last_query_time

    assert await orch.prewarm() is not None
    assert orch.messages == before
    assert orch.last_query_time == last_query

    async for event in orch.run("hello"):
        if event.type in (EventType.DONE, EventType.ERROR):
            break

    warm, turn = (c.kwargs for c in client.chat.completions.create.call_args_list[:2])
    assert warm["max_tokens"] == 1
    assert warm["messages"][-1] == {"role": "user", "content": "ping"}
    # Everything before the ping is, message for message, what the turn sends
    # before its own retrieval block and user message.
    shared = warm["messages"][:-1]
    assert len(shared) == len(HISTORY)
    assert turn["messages"][: len(shared)] == shared
    assert warm.get("tools") == turn.get("tools")


async def test_prewarm_skips_a_session_without_history():
    client = _client()
    orch = _orch(client, HISTORY[:1])
    assert await orch.prewarm() is None
    assert _pool(client, orch).schedule_prewarm("s1") is None
    client.chat.completions.create.assert_not_called()


async def test_a_turn_waits_for_the_prewarm():
    client = _client(delay=0.05)
    orch = _orch(client, HISTORY)
    pool = _pool(client, orch)

    task = pool.schedule_prewarm("s1")
    await asyncio.sleep(0)  # let the task take the session lock
    assert pool.lock_for("s1").locked()
    async with pool.lock_for("s1"):
        assert client.chat.completions.create.await_count == 1
    await task


async def test_a_failed_prewarm_is_swallowed():
    client = MagicMock()
    client.chat.completions.create = AsyncMock(side_effect=RuntimeError("down"))
    orch = _orch(client, HISTORY)
    pool = _pool(client, orch)
    await pool.schedule_prewarm("s1")
    assert not pool.lock_for("s1").locked()
    assert pool.schedule_prewarm("unknown") is None
