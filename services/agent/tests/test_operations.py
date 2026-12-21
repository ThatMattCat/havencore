"""Synthetic metrics and live provider with real isolated PostgreSQL grants."""
from argparse import Namespace
from datetime import timedelta
from unittest.mock import AsyncMock

from selene_agent.api import status
from selene_agent.devices import run
from selene_agent.utils import agent_state
from selene_agent.utils.device_registry import device_registry
from selene_agent.utils.metrics_db import metrics_db
from tests.test_device_registry import pool  # noqa: F401
from tests.test_rooms import client, pair, ME  # noqa: F401

BASE = "/api/companion/pairing/operations"
REPORT = BASE + "/metrics"
PROVIDER = BASE + "/provider"


async def grant(uid, access="read"):
    return await run(Namespace(command="operations", access=access, pairing_id=uid))


async def test_separate_grant_and_revocation(client, pool):
    uid, headers = await pair(client)
    _, tablet = await pair(client)
    for path in (REPORT, PROVIDER):
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers=headers)).status_code == 403
        assert (await client.get("http://agent" + path, headers=headers)).status_code == 403
    assert await grant(uid) == 0
    assert "operations_read" in (await client.get(ME, headers=headers)).json()["scopes"]
    assert (await client.get(REPORT, headers=tablet)).status_code == 403
    assert (await client.post(PROVIDER, headers=headers)).status_code == 405
    assert await grant(uid, "off") == 0
    assert (await client.get(REPORT, headers=headers)).status_code == 403
    assert await device_registry.revoke(uid)
    assert await grant(uid) == 1
    assert (await client.get(REPORT, headers=headers)).status_code == 401


async def test_activity_limits_and_projection(client, pool):
    uid, headers = await pair(client)
    await grant(uid)
    await metrics_db.ensure_schema()
    empty = (await client.get(REPORT, headers=headers)).json()
    assert empty["summary"]["cache_hit_rate"] is None
    assert empty["tools"] == empty["turns"] == []
    today = await pool.fetchval("SELECT CURRENT_DATE")
    await pool.execute("""
        INSERT INTO turn_metrics(created_at, llm_ms, total_ms, tool_ms_total, iterations)
        VALUES (CURRENT_DATE - 14, 1, 2, 1, 1), (CURRENT_DATE - 13, 1, 2, 1, 1)
    """)
    for i in range(52):
        await metrics_db.record_turn("private", {
            "llm_ms": 10, "total_ms": 50, "tool_ms_total": 20, "iterations": 2,
            "tool_calls": [{"name": f"lamp{i % 12}", "ms": 20, "arguments": "private"}],
            "cache_creation_tokens": 1,
        }, device_name="Den" if i % 2 else None)
    response = await client.get(REPORT + "?limit=99", headers=headers)
    assert response.headers["cache-control"] == "no-store"
    assert "private" not in response.text and "session_id" not in response.text
    report = response.json()
    assert len(report["turns"]) == 50
    assert {t["device_name"] for t in report["turns"]} == {None, "Den"}
    assert len(report["tools"]) == 10
    assert report["tools"][0]["count"] == 5 and report["tools"][0]["avg_ms"] == 20
    summary = report["summary"]
    assert summary["cache_hit_rate"] == 0 and summary["p95_total_ms"] == 50
    assert summary["turns"] == 52
    assert summary["per_day"][0] == {"day": str(today - timedelta(days=13)), "turns": 1}
    assert [d["turns"] for d in summary["per_day"]] == [1] + [0] * 12 + [52]


async def test_partial_failure_and_grant_lost_during_read(client, pool, monkeypatch):
    uid, headers = await pair(client)
    await grant(uid)
    assert (await client.get(REPORT, headers=headers)).status_code == 503
    await metrics_db.ensure_schema()
    monkeypatch.setattr(metrics_db, "top_tools", AsyncMock(side_effect=ValueError("private")))
    response = await client.get(REPORT, headers=headers)
    assert response.json()["tools"] is None and response.json()["turns"] == []
    assert "private" not in response.text

    async def revoke(**kwargs):
        await grant(uid, "off")
        return []
    monkeypatch.setattr(metrics_db, "top_tools", revoke)
    assert (await client.get(REPORT, headers=headers)).status_code == 403


async def test_live_provider_fallback(client, pool):
    uid, headers = await pair(client)
    await grant(uid)
    await agent_state.ensure_schema()
    assert (await client.get(PROVIDER, headers=headers)).status_code == 503
    state = client._transport.app.app.state
    state.provider = Namespace(name="vllm", model="local", key="private")
    await agent_state.set_state("llm_provider", "anthropic")
    result = await client.get(PROVIDER, headers=headers)
    assert result.json() == {"provider": "vllm", "model": "local", "since": None}
    state.provider = Namespace(name="anthropic", model="cloud")
    assert (await client.get(PROVIDER, headers=headers)).json()["since"]


async def test_model_failure_category(monkeypatch):
    def timeout(*args, **kwargs):
        raise status.http_requests.Timeout("private")
    monkeypatch.setattr(status.http_requests, "get", timeout)
    result = await status.get_system_status(Namespace(app=Namespace(state=Namespace(mcp_manager=None))))
    assert result["llm"]["reason"] == "timeout"
