"""Read-only projections for personal devices with an operations grant."""
import asyncio
from datetime import date, timedelta

from fastapi import HTTPException

from selene_agent.utils import agent_state
from selene_agent.utils.metrics_db import metrics_db


def unavailable():
    return HTTPException(503, "Report unavailable", headers={"Cache-Control": "no-store"})


async def provider(state):
    # Configuration can disagree with the live provider after a startup fallback.
    row = await agent_state.get_state("llm_provider")
    active = getattr(state, "provider", None)
    if active is None:
        raise unavailable()
    since = row[1] if row and row[0] == active.name else None
    return {"provider": active.name, "model": active.model, "since": since}


async def _summary():
    data = await metrics_db.summary(days=7)
    today = date.fromisoformat(data["server_day"])
    counts = {item["day"]: item["turns"] for item in data["per_day"]}
    # Use complete calendar buckets in the database time zone. The rolling
    # 14-day query can include a partial fifteenth day at the beginning.
    dates = [(today - timedelta(days=i)).isoformat() for i in reversed(range(14))]
    return {
        **{key: data[key] for key in (
            "turns", "avg_total_ms", "avg_llm_ms", "p95_total_ms",
            "cache_read_total", "cache_create_total", "cache_hit_rate",
        )},
        "per_day": [{"day": day, "turns": counts.get(day, 0)} for day in dates],
    }


async def _recent():
    # Never send session IDs, arguments, results or any future trace fields.
    return [
        {
            **{key: turn[key] for key in (
                "created_at", "device_name", "total_ms", "llm_ms", "tool_ms_total",
                "iterations", "cache_read_tokens", "cache_creation_tokens",
            )},
            "tool_calls": [{"name": c["name"], "ms": c["ms"]} for c in turn["tool_calls"]],
        }
        for turn in await metrics_db.fetch_recent_turns(limit=50)
    ]


async def performance():
    # Null means a failed query, [] means a successful empty sample.
    results = await asyncio.gather(
        _summary(), metrics_db.top_tools(days=7, limit=10), _recent(),
        return_exceptions=True,
    )
    report = {key: None if isinstance(value, BaseException) else value
              for key, value in zip(("summary", "tools", "turns"), results)}
    if all(value is None for value in report.values()):
        raise unavailable()
    return report
