"""Refresh the vLLM chat prefix between user turns with a one-token ping.

Muse renders tools after the system instructions. Even a missing addendum
prevents reuse of the entire tool list, so use the chat prompt builder and
pass the ordered chat tools through unchanged. Calling the provider directly
keeps the ping out of user sessions and never executes tools.
"""
from __future__ import annotations

import time
from typing import Any, Dict, List

from selene_agent.orchestrator import build_system_prompt
from selene_agent.utils import logger as custom_logger

logger = custom_logger.get_logger('loki')


async def handle(
    item: Dict[str, Any],
    *,
    client,
    mcp_manager,
    model_name: str,
    base_tools: List[Dict[str, Any]],
    provider_getter=None,
) -> Dict[str, Any]:
    if provider_getter is None:
        return {
            "status": "error",
            "summary": "warmup skipped — no provider_getter",
            "error": "provider_getter is None",
            "severity": "none",
            "signature_hash": None,
            "messages": [],
            "metrics": {},
        }

    messages = [
        {"role": "system", "content": await build_system_prompt()},
        {"role": "user", "content": "ping"},
    ]

    provider = provider_getter()
    started = time.perf_counter()
    try:
        response = await provider.chat_completion(
            messages=messages,
            tools=base_tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=1,
        )
    except Exception as e:
        latency_ms = int((time.perf_counter() - started) * 1000)
        logger.warning(f"[warmup] LLM call failed after {latency_ms}ms: {e}")
        return {
            "status": "error",
            "summary": "warmup ping failed",
            "error": f"{type(e).__name__}: {e}",
            "severity": "none",
            "signature_hash": None,
            "messages": [],
            "metrics": {"latency_ms": latency_ms},
        }
    latency_ms = int((time.perf_counter() - started) * 1000)

    cache_read = 0
    prompt_tokens = 0
    try:
        cache_stats = provider.pop_last_cache_stats()
        cache_read = int(cache_stats.get("read", 0) or 0)
    except AttributeError:
        pass
    try:
        usage = response.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
    except AttributeError:
        pass

    # Latency is the reliable signal here. vLLM 0.19 doesn't populate
    # ``usage.prompt_tokens_details.cached_tokens`` on the OpenAI-compat
    # endpoint even though prefix caching is active — the per-request
    # field is reported as null. The wiring above stays in place so a
    # future vLLM upgrade (or the Anthropic provider) starts surfacing
    # real numbers without a code change. Until then: a 12k-token prefix
    # prefilled cold takes seconds; a warm hit lands in ~100 ms.
    hit_pct = (
        round(100.0 * cache_read / prompt_tokens, 1)
        if prompt_tokens > 0 else 0.0
    )
    if cache_read > 0:
        summary = (
            f"warmup ok ({latency_ms}ms, prefix cache "
            f"{cache_read}/{prompt_tokens} = {hit_pct}%)"
        )
    else:
        # Infer cold/warm from latency since vLLM didn't tell us.
        state = "warm" if latency_ms < 1000 else "cold"
        summary = (
            f"warmup ok ({latency_ms}ms, {prompt_tokens}-tok prefix, "
            f"inferred {state})"
        )
    logger.info(f"[warmup] {summary}")
    return {
        "status": "ok",
        "summary": summary,
        "severity": "none",
        "signature_hash": None,
        "messages": [],
        "metrics": {
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "cache_read_tokens": cache_read,
            "cache_creation_tokens": max(0, prompt_tokens - cache_read),
            "hit_pct": hit_pct,
        },
    }
