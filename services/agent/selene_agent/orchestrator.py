"""
Agent Orchestrator - Event-based agent loop for streaming and tool visibility.

Separates the LLM interaction loop from the FastAPI server, yielding typed events
that can be consumed by both non-streaming (collect all) and streaming (SSE/WebSocket) endpoints.
"""

import asyncio
import contextvars
import json
import os
import re
import time
import traceback
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional
from zoneinfo import ZoneInfo

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageToolCall
from openai.types.chat.chat_completion_message_tool_call import Function

from selene_agent.providers import LLMProvider
from selene_agent.utils import config
from selene_agent.utils import logger as custom_logger
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.mcp_client_manager import MCPClientManager
from selene_agent.utils.tokens import (
    estimate_messages_tokens,
    resolve_context_limit_tokens,
)

logger = custom_logger.get_logger('loki')

TOOL_RESULT_MAX_CHARS = config.TOOL_RESULT_MAX_CHARS
MAX_TOOL_ITERATIONS = 20


class EventType(str, Enum):
    """Types of events emitted by the orchestrator"""
    THINKING = "thinking"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    RESPONSE_CHUNK = "response_chunk"
    METRIC = "metric"
    DONE = "done"
    ERROR = "error"
    SUMMARY_RESET = "summary_reset"
    # Dashboard-only chain-of-thought surfaced from reasoning-capable models
    # (e.g. GLM-4.5 via vLLM's --reasoning-parser). Deliberately not consumed
    # by /api/chat, /v1/chat/completions, satellites, conversation_db, or
    # turn_metrics — see api/chat.py REST filter and orchestrator.run() where
    # this event is yielded but never appended to self.messages.
    REASONING = "reasoning"
    # Companion-app side-channel: emitted in addition to the normal
    # tool_call/tool_result pair when the LLM invokes a device-targeted tool
    # (see DEVICE_ACTION_TOOLS). The companion app fires the corresponding
    # platform intent (e.g. AlarmClock.ACTION_SET_ALARM); older app builds
    # without device_action support drop the event silently.
    DEVICE_ACTION = "device_action"
    # Live2D facial-expression cue. Emitted once per turn, right before
    # DONE, when the final assistant message carried an <<EXPRESSION:...>>
    # sentinel. The /ws/chat consumer forwards it verbatim as
    # {"type":"avatar_state","expression":"..."}. Like DEVICE_ACTION this
    # is a companion-app side-channel — clients without avatar support see
    # an unknown frame and drop it.
    AVATAR_STATE = "avatar_state"


# Tools whose execution should fan out a DEVICE_ACTION event to the device
# that owns the session. Adding a new device-side action is one new entry
# here plus the matching MCP tool definition.
DEVICE_ACTION_TOOLS = frozenset({
    "set_alarm",
    "take_photo",
    "identify_object_in_photo",
    "read_text_from_image",
    "who_is_in_view",
})

# Subset of DEVICE_ACTION_TOOLS whose ``device_action`` event must be emitted
# *before* the tool body runs. Camera-style tools fall in this bucket: their
# server-side handler awaits an upload from the phone, which can't arrive
# unless the wire event has already gone out. ``set_alarm`` stays on the
# original post-result emission (the LLM-visible result is the trigger; no
# round trip is needed).
PRE_EXECUTE_DEVICE_ACTION_TOOLS = frozenset({
    "take_photo",
    "identify_object_in_photo",
    "read_text_from_image",
    "who_is_in_view",
})

# Subset of DEVICE_ACTION_TOOLS whose result is filled by the companion-app
# upload future, not by an MCP call. The orchestrator routes these through
# the local pending_uploads registry instead of ``mcp_manager.execute_tool``.
COMPANION_UPLOAD_TOOLS = frozenset({
    "take_photo",
    "identify_object_in_photo",
    "read_text_from_image",
    "who_is_in_view",
})

# Camera tools that, after the upload future resolves, POST the captured
# JPEG to the face-recognition service for identity matching. Disjoint
# from VISION_CHAINED_TOOLS — the chains target different sibling services
# (vllm-vision in-process vs. face-recognition over HTTP).
FACE_IDENTIFY_TOOLS = frozenset({"who_is_in_view"})

# Vision-chained camera tools: after the upload future resolves, post the
# image_url to the in-process vision pipeline with the prompt the tool implies
# and surface the vision response to the LLM as the tool result. Mapping is
# tool name -> (prompt-builder(args) -> str, max_tokens, temperature). Prompts
# duplicated from ``mcp_vision_tools.server.DEFAULT_IDENTIFY_PROMPT`` /
# ``DEFAULT_OCR_PROMPT`` rather than imported because that module's import
# spins up an MCP stdio server as a side effect.
_DEFAULT_IDENTIFY_PROMPT = (
    "Identify the primary subject of this image. Give a concise name and a "
    "one-sentence description (material, model, species — whatever is most "
    "salient). If you cannot identify it confidently, say so and offer the "
    "closest plausible match."
)
_DEFAULT_OCR_PROMPT = (
    "Transcribe all visible text in this image. Preserve line breaks and "
    "rough layout where it carries meaning (receipts, forms, tables, code). "
    "If a region is illegible, mark it [illegible]. Do not paraphrase."
)


def _build_identify_prompt(args: Dict[str, Any]) -> str:
    base = _DEFAULT_IDENTIFY_PROMPT
    hint = (args.get("hint") or "").strip() if isinstance(args, dict) else ""
    if hint:
        base = f"{base}\n\nHint from the user about what this might be: {hint}"
    return base


def _build_ocr_prompt(_args: Dict[str, Any]) -> str:
    return _DEFAULT_OCR_PROMPT


VISION_CHAINED_TOOLS: Dict[str, Dict[str, Any]] = {
    "identify_object_in_photo": {
        "prompt": _build_identify_prompt,
        "max_tokens": 300,
        "temperature": 0.7,
        "result_key": "identification",
    },
    "read_text_from_image": {
        "prompt": _build_ocr_prompt,
        "max_tokens": 1024,
        "temperature": 0.1,
        "result_key": "text",
    },
}

# ContextVar carrying the in-flight tool_call_id for the duration of a single
# tool invocation. Set in the orchestrator loop right before _execute_tool_call
# so any in-process helper that looks it up (e.g. companion-upload waiter)
# can correlate without threading the id through every layer. Out-of-process
# MCP subprocess handlers cannot read this — they would receive the id via
# tool arguments instead.
current_tool_call_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "current_tool_call_id", default=None
)


@dataclass
class AgentEvent:
    """An event emitted during agent processing"""
    type: EventType
    data: Dict[str, Any] = field(default_factory=dict)


def truncate_tool_result(result: str, max_chars: int = TOOL_RESULT_MAX_CHARS) -> str:
    """Truncate a tool result to prevent unbounded context growth."""
    if len(result) <= max_chars:
        return result
    omitted = len(result) - max_chars
    return result[:max_chars] + f"\n[...truncated, {omitted} chars omitted]"


_THINK_BLOCK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)


def strip_think_blocks(text: str) -> tuple[str, Optional[str]]:
    """Pull ``<think>…</think>`` blocks out of raw model content.

    Returns ``(clean_text, extracted_reasoning)``. ``extracted_reasoning`` is
    ``None`` when no blocks were present. Multiple blocks are concatenated
    with a blank line between them. Belt-and-suspenders for when vLLM's
    reasoning parser is unavailable or misses an edge case.
    """
    if not text or "<think>" not in text.lower():
        return text, None
    captured = [m.group(1).strip() for m in _THINK_BLOCK_RE.finditer(text)]
    captured = [c for c in captured if c]
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    reasoning = "\n\n".join(captured) if captured else None
    return cleaned, reasoning


# Fixed Live2D expression enum taught to the model in
# SYSTEM_PROMPT_EXPRESSION_ADDENDUM. Anything outside this set — or a
# missing sentinel — resolves to "neutral" so a forgetful or inventive
# model can never drive the avatar into an undefined pose.
AVATAR_EXPRESSIONS = frozenset({
    "neutral", "happy", "sad", "surprised", "thinking", "concerned", "playful",
})
DEFAULT_AVATAR_EXPRESSION = "neutral"

# Inline expression sentinel: <<EXPRESSION:value>>. Accepted anywhere in
# the reply, not just trailing — GLM-4.5-Air does not reliably place it.
# Case-insensitive on the keyword and the value; surrounding whitespace is
# consumed so stripping a mid-sentence sentinel doesn't leave a gap behind.
_EXPRESSION_RE = re.compile(
    r"\s*<<\s*EXPRESSION\s*:\s*([A-Za-z]+)\s*>>\s*", re.IGNORECASE
)


def extract_expression(text: str) -> tuple[str, Optional[str]]:
    """Pull the ``<<EXPRESSION:value>>`` sentinel out of model content.

    Returns ``(clean_text, expression)``. ``expression`` is ``None`` when
    no sentinel was present, otherwise a value from ``AVATAR_EXPRESSIONS``
    (an unrecognized value still strips, but maps to ``"neutral"``). When
    the model emits more than one sentinel the last one wins. Every
    sentinel is removed from ``clean_text`` so it can never reach TTS or
    be persisted in conversation history.
    """
    if not text or "<<" not in text:
        return text, None
    matches = _EXPRESSION_RE.findall(text)
    if not matches:
        return text, None
    raw = matches[-1].strip().lower()
    expression = raw if raw in AVATAR_EXPRESSIONS else DEFAULT_AVATAR_EXPRESSION
    cleaned = _EXPRESSION_RE.sub(" ", text)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned).strip()
    return cleaned, expression


async def build_system_prompt() -> str:
    """Assemble the agent's system prompt from current config and state.

    Base ``SYSTEM_PROMPT`` + the phase-specific addendum + (the paralinguistic
    addendum only when Chatterbox is active) + the engine-agnostic
    expression-cue addendum, with the L4 persistent-memory block prepended
    when present.

    The result is fully config/state-derived — nothing session-specific lives
    in messages[0] — so it is safe to (re)build for a fresh session, a phase
    change, or a cold-resumed session whose persisted snapshot predates a
    prompt change. Single source of truth for ``initialize()``, the pool's
    ``rebuild_system_prompts()``, cold-resume and prefix-cache warmup.
    """
    system_prompt = config.SYSTEM_PROMPT

    # Phase-specific guidance so memory behavior shifts with the operational
    # phase (learning encourages aggressive memory creation).
    try:
        from selene_agent.utils.agent_state import get_agent_phase
        phase = await get_agent_phase()
        if phase == "learning":
            system_prompt = system_prompt + "\n" + config.SYSTEM_PROMPT_LEARNING_ADDENDUM
        else:
            system_prompt = system_prompt + "\n" + config.SYSTEM_PROMPT_OPERATING_ADDENDUM
    except Exception as e:
        logger.warning(f"phase addendum lookup failed: {e}")

    # Only teach the LLM about the inline paralinguistic tags when the active
    # TTS engine actually renders them. Chatterbox-Turbo speaks [laugh]/[sigh]
    # as reactions; Kokoro (the default) would read the brackets aloud, so the
    # addendum is gated on the engine supporting it.
    if config.TTS_PROVIDER == "chatterbox":
        system_prompt = system_prompt + "\n" + config.SYSTEM_PROMPT_PARALINGUISTIC_ADDENDUM

    # Expression-cue guidance is engine-agnostic — the Live2D avatar
    # consumes it whichever TTS engine is active — so unlike the
    # paralinguistic block it is appended unconditionally.
    system_prompt = system_prompt + "\n" + config.SYSTEM_PROMPT_EXPRESSION_ADDENDUM

    try:
        from selene_agent.utils.l4_context import build_l4_block
        block = await build_l4_block()
        if block:
            system_prompt = block + "\n\n" + system_prompt
    except Exception as e:
        logger.warning(f"L4 block build failed during system prompt build: {e}")

    return system_prompt


class AgentOrchestrator:
    """
    Orchestrates the agent query loop, yielding events for each step.

    This separates the agent logic from transport (HTTP/WebSocket),
    enabling both streaming and non-streaming consumption.
    """

    def __init__(
        self,
        client: AsyncOpenAI,
        mcp_manager: MCPClientManager,
        model_name: str,
        tools: List[Dict[str, Any]],
        session_id: Optional[str] = None,
        provider_getter: Optional[Callable[[], LLMProvider]] = None,
    ):
        self.client = client
        self.mcp_manager = mcp_manager
        self.model_name = model_name
        self.tools = tools
        # Every chat-completion call goes through ``provider_getter()`` so a
        # mid-session provider flip (set via /api/system/llm-provider) lands on
        # the next turn without a session rebuild. If no getter was supplied
        # (stateless /v1 compat path, tests with a mock client), wrap the given
        # ``client`` directly so the caller's AsyncOpenAI — real or mocked — is
        # what actually receives the call.
        if provider_getter is None:
            from selene_agent.providers.vllm import VLLMProvider
            _fallback = VLLMProvider.from_client(client=client, model=model_name)
            provider_getter = lambda: _fallback
        self.provider_getter: Callable[[], LLMProvider] = provider_getter

        self.messages: List[Dict[str, Any]] = []
        self.last_query_time: float = time.time()
        self.agent_name = config.AGENT_NAME
        self.session_id: str = session_id or str(uuid.uuid4())
        self._session_id_pinned: bool = session_id is not None

        self.temperature = 0.3
        self.top_p = 1.0
        self.max_tokens = getattr(config, "LLM_MAX_TOKENS", 4096)
        self._l4_pending = True

        self.idle_timeout_override: Optional[int] = None
        self.device_name: Optional[str] = None
        self._user_turn_since_reset: bool = False

        # Stash for a summary produced by _check_session_timeout or
        # _check_context_size at turn start; run() reads and clears this to
        # yield a SUMMARY_RESET event before the first thinking frame so the
        # client sees the compaction inline. Tuple is (reason, summary) so the
        # event carries the right reason for both idle and size triggers.
        self._pending_summary_reset: Optional[tuple[str, str]] = None

        # Per-turn retrieval injection. Session-pool sessions enable it; the
        # stateless /v1/chat/completions path overrides this to False.
        self.retrieval_enabled: bool = True

        # Context-size summarization gate. Pool-managed sessions leave this on;
        # autonomy turns flip it off so a one-shot orchestrator can never
        # trigger a summarize-and-reset on its tiny scratch state.
        self.context_size_check_enabled: bool = True

    def effective_timeout(self) -> int:
        """Idle window in seconds — per-session override or global default.

        Returns -1 as a sentinel meaning "never auto-summarize". Callers that
        schedule off this value (e.g. SessionOrchestratorPool.idle_sweep) must
        guard on `> 0` before comparing against elapsed time.
        """
        return int(self.idle_timeout_override or config.CONVERSATION_TIMEOUT)

    async def initialize(self):
        """Initialize with system prompt (prepends L4 persistent-memory block
        when present; appends phase-specific addendum)."""
        self.messages = [{"role": "system", "content": await build_system_prompt()}]
        self._l4_pending = False
        if not getattr(self, "_session_id_pinned", False):
            self.session_id = str(uuid.uuid4())

    async def _check_session_timeout(self):
        """Route into summarize-and-reset if the session has been idle past its window.

        A non-positive timeout is the "never auto-summarize" sentinel — skip.
        """
        timeout = self.effective_timeout()
        if timeout <= 0:
            return
        if self.last_query_time and time.time() - self.last_query_time > timeout:
            summary = await self._summarize_and_reset(reason="idle_timeout_summarize")
            if summary:
                self._pending_summary_reset = ("idle_timeout_summarize", summary)

    async def _check_context_size(self):
        """Route into summarize-and-reset when message bytes exceed the budget.

        Threshold tracks the active provider's max_model_len (see
        ``utils.tokens.resolve_context_limit_tokens``) so a ``--max-model-len``
        bump in compose flows through automatically. ``idle_timeout=-1`` is
        unaffected — size is a separate axis from idle. Skipped on autonomy
        orchestrators (``context_size_check_enabled = False``).
        """
        if not self.context_size_check_enabled:
            return
        if not self.messages or len(self.messages) <= 1:
            return
        try:
            provider = self.provider_getter()
        except Exception as e:
            logger.warning(f"context-size check provider lookup failed: {e}")
            return
        threshold = await resolve_context_limit_tokens(provider)
        if threshold is None:
            return
        size = estimate_messages_tokens(self.messages)
        if size <= threshold:
            return
        logger.info(
            "context_size_threshold_exceeded",
            extra={
                "event": "context_size_threshold_exceeded",
                "session_id": self.session_id,
                "estimated_tokens": size,
                "threshold_tokens": threshold,
            },
        )
        summary = await self._summarize_and_reset(reason="context_size_summarize")
        if summary:
            self._pending_summary_reset = ("context_size_summarize", summary)

    async def _summarize_and_reset(self, reason: str) -> Optional[str]:
        """Persist full history, then reset `messages` to [system, summary, last N exchanges].

        Falls back to keep-tail-only if the summary LLM call fails or times out.
        Preserves `session_id` (pool orchestrators are always pinned).

        Returns the rolling summary string when one was produced (i.e. a real
        compaction happened), otherwise ``None``. Callers use the return value
        to emit a user-visible summary_reset event.
        """
        msgs = list(self.messages or [])
        msg_count = len(msgs)
        timeout = self.effective_timeout()
        idle = int(time.time() - self.last_query_time) if self.last_query_time else 0

        # No-op for fresh/empty sessions (system prompt only or less).
        if msg_count <= 1:
            await self.initialize()
            self.last_query_time = time.time()
            self._user_turn_since_reset = False
            return None

        # Count real user/assistant exchanges excluding the leading system msg.
        real_turns = [m for m in msgs[1:] if m.get("role") in ("user", "assistant")]
        if not real_turns:
            await self.initialize()
            self.last_query_time = time.time()
            self._user_turn_since_reset = False
            return None

        summary = await self._build_session_summary(msgs)
        summary_ok = summary is not None
        tail = self._tail_exchanges(msgs, config.SESSION_SUMMARY_TAIL_EXCHANGES)

        # Persist full pre-reset history with summary and override in metadata.
        try:
            metadata = {
                "reset_reason": reason,
                "message_count": msg_count,
                "last_query_time": self.last_query_time,
                "agent_name": self.agent_name,
                "idle_timeout_override": self.idle_timeout_override,
                "device_name": self.device_name,
                "idle_seconds": idle,
                "timeout_seconds": timeout,
                "rolling_summary": summary,
                "tail_exchanges_kept": len(tail),
            }
            await conversation_db.store_conversation_history(
                messages=msgs,
                session_id=self.session_id,
                metadata=metadata,
            )
        except Exception as e:
            logger.error(f"Failed to persist history during summarize-reset ({self.session_id}): {e}")

        # Rebuild messages: system prompt (+ L4) + summary + tail.
        await self.initialize()
        if summary:
            self.messages.append({
                "role": "system",
                "content": f"[Prior conversation summary]\n{summary}",
            })
        self.messages.extend(tail)
        self.last_query_time = time.time()
        self._user_turn_since_reset = False

        logger.info(
            "session_summarize_reset",
            extra={
                "event": "session_summarize_reset",
                "session_id": self.session_id,
                "reason": reason,
                "prev_msg_count": msg_count,
                "idle_seconds": idle,
                "timeout_seconds": timeout,
                "summary_ok": summary_ok,
                "tail_kept": len(tail),
            },
        )
        return summary

    async def _build_session_summary(self, msgs: List[Dict[str, Any]]) -> Optional[str]:
        """One-shot LLM call that condenses `msgs` to a compact recap. Returns None on failure."""
        transcript_lines: List[str] = []
        for m in msgs[1:]:  # skip system prompt
            role = m.get("role", "")
            if role not in ("user", "assistant", "tool"):
                continue
            content = m.get("content") or ""
            if not isinstance(content, str):
                continue
            if role == "tool":
                tool_name = m.get("name") or "tool"
                transcript_lines.append(f"[{tool_name}]: {content}")
            else:
                transcript_lines.append(f"{role}: {content}")
        transcript = "\n".join(transcript_lines)[:16000]
        if not transcript.strip():
            return None

        system_prompt = (
            f"You are summarizing a conversation between a user and an assistant named "
            f"{self.agent_name}. Produce a compact recap (<= {config.SESSION_SUMMARY_MAX_TOKENS} "
            "tokens) covering: (1) user intents and questions, (2) any side effects the "
            "assistant caused (device changes, media playback, memory writes, messages sent), "
            "(3) unresolved threads or open questions. Do NOT include pleasantries, role "
            "labels, or step-by-step tool traces. Plain text only, no markdown, no emojis."
        )

        try:
            resp = await asyncio.wait_for(
                self.provider_getter().chat_completion(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": transcript},
                    ],
                    max_tokens=config.SESSION_SUMMARY_MAX_TOKENS,
                    temperature=0.2,
                ),
                timeout=config.SESSION_SUMMARY_LLM_TIMEOUT_SEC,
            )
            text = (resp.choices[0].message.content or "").strip()
            return text or None
        except asyncio.TimeoutError:
            logger.warning(f"Session summary timed out for session {self.session_id}")
            return None
        except Exception as e:
            logger.warning(f"Session summary LLM call failed for session {self.session_id}: {e}")
            return None

    def _tail_exchanges(self, msgs: List[Dict[str, Any]], n: int) -> List[Dict[str, Any]]:
        """Return up to the last `n` complete user→assistant exchanges (including
        associated tool_call / tool messages). Drops orphaned tool messages at the
        boundary to keep OpenAI schema valid.
        """
        if n <= 0 or len(msgs) <= 1:
            return []

        body = msgs[1:]  # drop system prompt
        # Find indices of each 'user' message.
        user_idxs = [i for i, m in enumerate(body) if m.get("role") == "user"]
        if not user_idxs:
            return []

        start = user_idxs[-n] if n <= len(user_idxs) else user_idxs[0]
        tail = body[start:]

        # Drop any trailing assistant message that declared tool_calls whose
        # tool responses aren't in the tail (or vice-versa) — iterate from the
        # end and trim dangling tool messages with no matching assistant.
        # Strategy: walk forward, keep only assistant tool_calls whose ids are
        # fully satisfied by subsequent tool messages.
        cleaned: List[Dict[str, Any]] = []
        pending_tool_ids: set = set()
        for m in tail:
            role = m.get("role")
            if role == "tool":
                # Only keep if we have a pending matching id from an assistant
                # we've already included; otherwise drop as orphan.
                tcid = m.get("tool_call_id")
                if tcid and tcid in pending_tool_ids:
                    cleaned.append(m)
                    pending_tool_ids.discard(tcid)
                continue
            if role == "assistant" and m.get("tool_calls"):
                pending_tool_ids.update(
                    tc.get("id") for tc in (m.get("tool_calls") or []) if tc.get("id")
                )
            cleaned.append(m)

        # Drop any trailing assistant whose tool_calls are still unsatisfied —
        # the model would otherwise expect tool responses that aren't here.
        while cleaned and cleaned[-1].get("role") == "assistant" and cleaned[-1].get("tool_calls"):
            ids = {tc.get("id") for tc in (cleaned[-1].get("tool_calls") or [])}
            if ids & pending_tool_ids:
                cleaned.pop()
                pending_tool_ids -= ids
                continue
            break

        return cleaned

    async def _build_retrieval_block(self, user_message: str) -> Optional[str]:
        """Fetch top-K L2/L3 for this user turn. Returns None when disabled or empty."""
        if not self.retrieval_enabled:
            return None
        try:
            from selene_agent.utils.retrieval import build_retrieval_block
            from selene_agent.utils.agent_state import get_agent_phase
            phase = await get_agent_phase()
            return await build_retrieval_block(user_message, phase=phase)
        except Exception as e:
            logger.warning(f"retrieval block build failed: {e}")
            return None

    def _messages_for_llm(self, retrieval_block: Optional[str]) -> List[Dict[str, Any]]:
        """Return self.messages shaped for the provider: the retrieval block
        inserted before the most recent user message, any system message past
        index 0 re-tagged as a user message, and None-valued keys dropped.
        Some chat templates (e.g. Qwen3.8's) raise unless the only system
        message is the first one; the mid-history blocks (retrieval, summary
        recap, MCP-failure note — including ones replayed from stored history)
        are self-describing, so re-tagging loses nothing. The None-stripping
        is for vLLM's request schema, which rejects explicit
        ``"tool_calls": null`` on assistant messages (older builds tolerated
        it) — model_dump() emits exactly that shape, and already-persisted
        histories carry it. ``content`` stays even when None, which the
        schema accepts. Does not mutate self.messages.
        """
        msgs = list(self.messages)
        if retrieval_block:
            # Insert the retrieval block right before the last user message.
            for i in range(len(msgs) - 1, -1, -1):
                if msgs[i].get("role") == "user":
                    msgs.insert(i, {"role": "system", "content": retrieval_block})
                    break
        for i, m in enumerate(msgs):
            cleaned = {k: v for k, v in m.items() if v is not None or k == "content"}
            if i > 0 and cleaned.get("role") == "system":
                cleaned["role"] = "user"
            msgs[i] = cleaned
        return msgs

    async def prewarm(self) -> Optional[int]:
        """Put this session's history into the vLLM prefix cache.

        Sends the request the next turn will send, with "ping" in place of
        the user's words and a one-token reply. The next turn then only
        reads its own new message. Changes nothing in the session. Returns
        the milliseconds taken, or None when there is no history to warm
        (the periodic warmup already covers the system prompt and tools).
        Call it while holding the session lock.
        """
        await self.prepare()
        if len(self.messages) <= 1:
            return None
        messages = self._messages_for_llm(None)
        messages.append({"role": "user", "content": "ping"})
        provider = self.provider_getter()
        started = time.perf_counter()
        await provider.chat_completion(
            messages=messages,
            tools=self.tools,
            tool_choice="auto",
            temperature=0.0,
            max_tokens=1,
        )
        try:
            provider.pop_last_cache_stats()
        except AttributeError:
            pass
        return int((time.perf_counter() - started) * 1000)

    async def prepare(self) -> None:
        """Lazily prepend L4 block if the orchestrator was set up without initialize()."""
        if not getattr(self, "_l4_pending", True):
            return
        try:
            from selene_agent.utils.l4_context import build_l4_block
            block = await build_l4_block()
            if block and self.messages and self.messages[0].get("role") == "system":
                self.messages[0]["content"] = block + "\n\n" + self.messages[0]["content"]
        except Exception as e:
            logger.warning(f"L4 block build failed during prepare: {e}")
        self._l4_pending = False

    async def run(self, user_message: str) -> AsyncGenerator[AgentEvent, None]:
        """
        Process a user message, yielding events as the agent works.

        Events:
        - THINKING: Agent is calling the LLM
        - TOOL_CALL: Agent is calling a tool
        - TOOL_RESULT: Tool returned a result
        - RESPONSE_CHUNK: Part of the final response (for streaming)
        - AVATAR_STATE: Facial-expression cue, fired just before DONE
        - DONE: Final response complete
        - ERROR: An error occurred
        """
        await self.prepare()
        wrapped_message = f"""
### System Context
- Current date and time: {datetime.now(ZoneInfo(config.CURRENT_TIMEZONE)).strftime('%A, %Y-%m-%d %H:%M:%S %Z')}

### User Message
{user_message}
"""
        unique_id = f"query_{int(time.time())}"

        await self._check_session_timeout()
        await self._check_context_size()
        if self._pending_summary_reset:
            reason, summary_text = self._pending_summary_reset
            yield AgentEvent(
                type=EventType.SUMMARY_RESET,
                data={
                    "reason": reason,
                    "summary": summary_text,
                },
            )
            self._pending_summary_reset = None
        self.last_query_time = time.time()
        self._user_turn_since_reset = True

        turn_start = time.perf_counter()
        llm_ms_total = 0.0
        tool_calls_timing: List[Dict[str, Any]] = []
        cache_read_total = 0
        cache_create_total = 0
        # Latest expression cue parsed off an assistant message this turn.
        # Drives the AVATAR_STATE event emitted just before DONE.
        turn_expression: Optional[str] = None

        # Per-turn ephemeral retrieval block. Built once at turn start from the
        # raw user message; passed to the LLM on every iteration; never stored
        # in self.messages, so it can't compound across turns or survive into
        # a cold-resumed session.
        retrieval_block = await self._build_retrieval_block(user_message)

        try:
            # Heal history poisoned before this fix (or by a cold resume from a
            # conversation_db row flushed mid-turn) so the very first turn on a
            # recovered session isn't rejected by the provider.
            inherited = self._repair_dangling_tool_calls()
            if inherited:
                logger.warning(
                    f"Session {self.session_id} carried {inherited} unanswered "
                    "tool_call(s) into this turn; synthesized placeholder results"
                )
            self.messages.append({"role": "user", "content": wrapped_message})
            logger.info(f"Query: {user_message}")

            iteration = 0
            degenerate_finish_reason: Optional[str] = None

            while iteration < MAX_TOOL_ITERATIONS:
                iteration += 1
                logger.debug(f"Iteration {iteration} of tool calling loop")

                yield AgentEvent(type=EventType.THINKING, data={"iteration": iteration})

                llm_start = time.perf_counter()
                provider = self.provider_getter()
                response = await provider.chat_completion(
                    messages=self._messages_for_llm(retrieval_block),
                    tools=self.tools,
                    tool_choice="auto",
                    temperature=self.temperature,
                    top_p=self.top_p,
                    max_tokens=self.max_tokens,
                )
                llm_ms_total += (time.perf_counter() - llm_start) * 1000
                try:
                    cache_stats = provider.pop_last_cache_stats()
                    cache_read_total += int(cache_stats.get("read", 0) or 0)
                    cache_create_total += int(cache_stats.get("create", 0) or 0)
                except AttributeError:
                    # Provider predates the protocol extension — skip silently.
                    pass

                assistant_message = response.choices[0].message
                logger.debug(f"Assistant response: {assistant_message}")

                # Reasoning capture (dashboard-only). Pulls from two sources:
                #   1. Provider's reasoning_content hook — populated when vLLM's
                #      --reasoning-parser split <think>…</think> server-side.
                #   2. Defensive strip of the raw content — catches cases where
                #      the parser missed or isn't available (wrong vLLM version,
                #      different model). Both sources are combined so no CoT is
                #      lost. Neither is appended to self.messages — after this
                #      block, assistant_message.content is the cleaned answer.
                try:
                    provider_reasoning = provider.pop_last_reasoning()
                except AttributeError:
                    provider_reasoning = None
                stripped_reasoning: Optional[str] = None
                if assistant_message.content:
                    cleaned, stripped_reasoning = strip_think_blocks(
                        assistant_message.content
                    )
                    if stripped_reasoning is not None:
                        assistant_message.content = cleaned
                reasoning_parts = [r for r in (provider_reasoning, stripped_reasoning) if r]
                if reasoning_parts:
                    yield AgentEvent(
                        type=EventType.REASONING,
                        data={
                            "content": "\n\n".join(reasoning_parts),
                            "iteration": iteration,
                        },
                    )

                # Expression cue: detect the <<EXPRESSION:...>> sentinel. It
                # is deliberately *kept* in assistant_message.content — and so
                # in self.messages — so that on the next turn the model sees
                # its own prior cue and keeps emitting one. Stripping it from
                # history made the model drift silent after the first turn of
                # a conversation: it pattern-matches its own sentinel-free
                # replies over the system-prompt instruction. The sentinel is
                # stripped only at the one place it would do harm — the DONE
                # event content that feeds TTS (see the final-response block).
                # Run every iteration so the most recent value wins when a
                # turn spans multiple tool-calling iterations.
                if assistant_message.content:
                    _, parsed_expression = extract_expression(
                        assistant_message.content
                    )
                    if parsed_expression is not None:
                        turn_expression = parsed_expression

                # Handle models that embed tool calls in content tags
                if assistant_message.content and not assistant_message.tool_calls:
                    tool_calls_extracted = self._extract_tool_calls_from_content(
                        assistant_message.content
                    )
                    if tool_calls_extracted:
                        logger.debug(f"Extracted {len(tool_calls_extracted)} tool calls from content")
                        formatted_tool_calls = []
                        for idx, tool_data in enumerate(tool_calls_extracted):
                            tool_call = ChatCompletionMessageToolCall(
                                id=f"call_{unique_id}_{iteration}_{idx}",
                                type="function",
                                function=Function(
                                    name=tool_data["name"],
                                    arguments=json.dumps(tool_data["arguments"]),
                                ),
                            )
                            formatted_tool_calls.append(tool_call)
                        assistant_message.tool_calls = formatted_tool_calls
                        assistant_message.content = None

                if hasattr(assistant_message, 'tool_calls') and assistant_message.tool_calls == []:
                    assistant_message.tool_calls = None
                dumped_message = assistant_message.model_dump()
                # Normalize reasoning into the single field GLM-4.5-Air's
                # chat_template.jinja reads (``reasoning_content``). vLLM's
                # glm45 parser writes the legacy alias ``reasoning``; drop it.
                # The template renders <think>…</think> only for assistant
                # messages newer than the most recent user message — i.e. the
                # in-progress agentic tool-call loop, where the model expects
                # to see its own prior reasoning before the next call. For
                # already-completed turns it auto-emits empty <think></think>
                # regardless of what's stored, so retaining the field across
                # turns is harmless.
                dumped_message.pop("reasoning", None)
                combined_reasoning = "\n\n".join(
                    p.strip() for p in reasoning_parts if p and p.strip()
                )
                if combined_reasoning:
                    dumped_message["reasoning_content"] = combined_reasoning
                else:
                    dumped_message.pop("reasoning_content", None)
                self.messages.append(dumped_message)

                # Execute tool calls
                if assistant_message.tool_calls:
                    logger.debug(f"Model requested {len(assistant_message.tool_calls)} tool calls")

                    for tool_call in assistant_message.tool_calls:
                        function_name = tool_call.function.name
                        try:
                            function_args = json.loads(tool_call.function.arguments)
                        except (json.JSONDecodeError, TypeError) as parse_err:
                            # Malformed/truncated arguments (e.g. the response was
                            # cut off at max_tokens mid-tool-call). Do NOT let this
                            # crash the turn: the assistant message with its
                            # tool_calls is already in self.messages, so we must
                            # append a matching tool response for every tool_call
                            # or the next turn on this session sends an invalid
                            # message sequence (assistant tool_calls not followed
                            # by tool results) that the provider rejects.
                            logger.warning(
                                "Malformed tool-call arguments for "
                                f"{function_name} (id={tool_call.id}): {parse_err}. "
                                f"Raw={tool_call.function.arguments!r}"
                            )
                            err_result = json.dumps({
                                "error": "invalid_tool_arguments",
                                "detail": (
                                    "Arguments were not valid JSON "
                                    f"({parse_err}); the call was skipped. "
                                    "Retry with well-formed arguments."
                                ),
                            })
                            yield AgentEvent(
                                type=EventType.TOOL_RESULT,
                                data={
                                    "tool": function_name,
                                    "result": err_result,
                                    "id": tool_call.id,
                                    "ms": 0,
                                },
                            )
                            self.messages.append({
                                "role": "tool",
                                "tool_call_id": tool_call.id,
                                "content": err_result,
                            })
                            continue

                        yield AgentEvent(
                            type=EventType.TOOL_CALL,
                            data={"tool": function_name, "args": function_args, "id": tool_call.id},
                        )

                        # Pre-execute device_action: camera tools need the
                        # phone to act before their handler can return, so
                        # the wire event has to ship before _execute_tool_call.
                        if function_name in PRE_EXECUTE_DEVICE_ACTION_TOOLS:
                            yield AgentEvent(
                                type=EventType.DEVICE_ACTION,
                                data={
                                    "action": function_name,
                                    "args": function_args,
                                    "id": tool_call.id,
                                    "device_id": self.device_name,
                                },
                            )

                        tool_start = time.perf_counter()
                        token = current_tool_call_id.set(tool_call.id)
                        try:
                            result = await self._execute_tool_call(tool_call)
                        finally:
                            current_tool_call_id.reset(token)
                        tool_ms = (time.perf_counter() - tool_start) * 1000
                        tool_calls_timing.append({"name": function_name, "ms": int(tool_ms)})

                        yield AgentEvent(
                            type=EventType.TOOL_RESULT,
                            data={
                                "tool": function_name,
                                "result": result,
                                "id": tool_call.id,
                                "ms": int(tool_ms),
                            },
                        )

                        # Post-result device_action: pre-execute tools already
                        # emitted theirs above, skip the duplicate.
                        if (
                            function_name in DEVICE_ACTION_TOOLS
                            and function_name not in PRE_EXECUTE_DEVICE_ACTION_TOOLS
                        ):
                            yield AgentEvent(
                                type=EventType.DEVICE_ACTION,
                                data={
                                    "action": function_name,
                                    "args": function_args,
                                    "id": tool_call.id,
                                    "device_id": self.device_name,
                                },
                            )

                        self.messages.append({
                            "role": "tool",
                            "tool_call_id": tool_call.id,
                            "content": result,
                        })

                    continue

                # Final text response
                if assistant_message.content:
                    logger.info(f"Got final response after {iteration} iteration(s)")
                    total_ms = (time.perf_counter() - turn_start) * 1000
                    tool_ms_total = sum(tc["ms"] for tc in tool_calls_timing)
                    metric_payload = {
                        "llm_ms": int(llm_ms_total),
                        "tool_ms_total": int(tool_ms_total),
                        "total_ms": int(total_ms),
                        "iterations": iteration,
                        "tool_calls": tool_calls_timing,
                        "cache_read_tokens": cache_read_total,
                        "cache_creation_tokens": cache_create_total,
                    }
                    yield AgentEvent(type=EventType.METRIC, data=metric_payload)
                    # Strip the <<EXPRESSION:...>> sentinel from the answer
                    # that reaches the client and TTS. It is kept verbatim in
                    # self.messages (see the detect block above) so the model
                    # stays primed turn over turn, but must never be spoken.
                    final_content, _ = extract_expression(assistant_message.content)
                    # Pose the avatar before audio starts — fire the cue just
                    # before DONE so a client can switch expression while it
                    # kicks off TTS on the cleaned text.
                    if turn_expression is not None:
                        yield AgentEvent(
                            type=EventType.AVATAR_STATE,
                            data={"expression": turn_expression},
                        )
                    yield AgentEvent(
                        type=EventType.DONE,
                        data={"content": final_content},
                    )
                    return

                # Degenerate response: no answer channel at all. With a
                # reasoning model this is typically the completion budget
                # exhausted inside the think block (finish_reason=length,
                # the whole response under ``reasoning``). The dumped
                # assistant message carries nothing the model needs to see
                # again — pop it so the session history stays clean for a
                # retry instead of poisoning every later turn.
                degenerate_finish_reason = getattr(
                    response.choices[0], "finish_reason", None
                )
                logger.warning(
                    "Response had neither tool calls nor content "
                    f"(finish_reason={degenerate_finish_reason})"
                )
                if self.messages and self.messages[-1] is dumped_message:
                    self.messages.pop()
                break

            if iteration >= MAX_TOOL_ITERATIONS:
                error_msg = (
                    f"ERROR: Maximum tool calling iterations ({MAX_TOOL_ITERATIONS}) "
                    "reached. The model may be stuck in a loop."
                )
                logger.error(
                    f"Hit maximum iterations ({MAX_TOOL_ITERATIONS}) in tool "
                    f"calling loop (session_id={self.session_id})"
                )
                yield AgentEvent(
                    type=EventType.ERROR,
                    data={"error": error_msg, "iterations": iteration},
                )
                return

            if degenerate_finish_reason == "length":
                error_text = (
                    "ERROR: The model spent its entire completion budget "
                    f"({self.max_tokens} tokens) reasoning and produced no "
                    "answer. Raise LLM_MAX_TOKENS if this recurs."
                )
            else:
                error_text = "ERROR: No valid response generated"
            yield AgentEvent(type=EventType.ERROR, data={"error": error_text})

        except Exception as e:
            logger.error(f"Error in query: {e}\n{traceback.format_exc()}")
            yield AgentEvent(type=EventType.ERROR, data={"error": f"ERROR: {str(e)}"})
        finally:
            # Runs on the normal path, on error, and on GeneratorExit /
            # CancelledError (client disconnect mid-turn) — see
            # _repair_dangling_tool_calls. Must stay await-free: a `finally`
            # in an async generator cannot suspend while it's being closed.
            repaired = self._repair_dangling_tool_calls()
            if repaired:
                logger.warning(
                    f"Turn abandoned mid tool-loop (session_id={self.session_id}); "
                    f"synthesized {repaired} placeholder tool result(s) to keep "
                    "the message history valid"
                )

    def _repair_dangling_tool_calls(self) -> int:
        """Answer any assistant tool_calls in self.messages left without a result.

        run() appends the assistant message carrying `tool_calls` *before* it
        yields TOOL_CALL/TOOL_RESULT and appends the matching `role=tool`
        replies. A turn abandoned in that window (WS client disconnect, REST
        request cancellation) leaves an assistant entry whose tool_calls have
        no responses — an invalid sequence the provider rejects, wedging every
        later turn on the session and poisoning the conversation_db flush.

        Fill each gap with a synthetic tool result, inserted immediately after
        that assistant message's existing tool replies. Returns how many were
        synthesized (0 = history was already well-formed, nothing mutated).
        """
        repaired: List[Dict[str, Any]] = []
        pending: List[str] = []
        synthesized = 0

        def _flush() -> int:
            n = len(pending)
            for tcid in pending:
                repaired.append({
                    "role": "tool",
                    "tool_call_id": tcid,
                    "content": json.dumps({
                        "error": "tool_call_abandoned",
                        "detail": (
                            "The turn ended before this tool call completed "
                            "(client disconnected). No result is available."
                        ),
                    }),
                })
            pending.clear()
            return n

        for m in self.messages:
            role = m.get("role")
            if role == "tool":
                tcid = m.get("tool_call_id")
                if tcid in pending:
                    pending.remove(tcid)
                repaired.append(m)
                continue
            # Any non-tool message ends this assistant's run of tool replies.
            synthesized += _flush()
            if role == "assistant":
                for tc in (m.get("tool_calls") or []):
                    tcid = tc.get("id") if isinstance(tc, dict) else getattr(tc, "id", None)
                    if tcid:
                        pending.append(tcid)
            repaired.append(m)
        synthesized += _flush()

        if synthesized:
            self.messages[:] = repaired
        return synthesized

    async def _execute_tool_call(self, tool_call) -> str:
        """Execute a single tool call via MCP (or the companion-upload path)."""
        try:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)

            logger.debug(f"Executing tool: {function_name} with args: {function_args}")

            if function_name in COMPANION_UPLOAD_TOOLS:
                return await self._handle_companion_camera(
                    function_name, tool_call.id, function_args
                )

            result = await self.mcp_manager.execute_tool(function_name, function_args)
            return truncate_tool_result(str(result))

        except Exception as e:
            logger.error(f"Error executing tool {tool_call.function.name}: {e}")
            return f"ERROR executing tool: {str(e)}"

    async def _handle_companion_camera(
        self,
        function_name: str,
        tool_call_id: str,
        function_args: Dict[str, Any],
    ) -> str:
        """End-to-end driver for companion-app camera tools.

        Awaits the upload future, then optionally chains: vision-chained
        tools (identify / OCR) call the in-process vllm-vision pipeline;
        face-identify tools POST the JPEG to the face-recognition sibling
        service; bare ``take_photo`` returns the upload metadata as-is.
        Returns the JSON string the LLM will see as the tool result.
        """
        payload = await self._await_companion_upload_payload(
            function_name, tool_call_id
        )
        if isinstance(payload, str):
            # Already a structured error JSON string — bail before chaining.
            return payload

        captured_at_iso = self._unix_to_iso(payload.get("captured_at"))

        if function_name in VISION_CHAINED_TOOLS:
            spec = VISION_CHAINED_TOOLS[function_name]
            prompt = spec["prompt"](function_args or {})
            try:
                vision_text = await self._ask_vision(
                    image_url=payload.get("image_url"),
                    prompt=prompt,
                    max_tokens=spec["max_tokens"],
                    temperature=spec["temperature"],
                )
            except Exception as e:
                logger.warning(
                    f"vision chain failed: tool={function_name} "
                    f"tool_call_id={tool_call_id}: {e}"
                )
                return json.dumps({
                    "status": "vision_error",
                    "error": str(e),
                    "image_url": payload.get("image_url"),
                    "captured_at": captured_at_iso,
                })
            result_key = spec["result_key"]
            return json.dumps({
                "status": "captured_and_analyzed",
                "image_url": payload.get("image_url"),
                "captured_at": captured_at_iso,
                result_key: vision_text,
            })

        if function_name in FACE_IDENTIFY_TOOLS:
            try:
                identity = await self._chain_face_identify(payload)
            except Exception as e:
                logger.warning(
                    f"face-identify chain failed: tool={function_name} "
                    f"tool_call_id={tool_call_id}: {e}"
                )
                return json.dumps({
                    "status": "face_identify_error",
                    "error": str(e),
                    "image_url": payload.get("image_url"),
                    "captured_at": captured_at_iso,
                })
            return json.dumps({
                "status": "captured_and_recognized",
                "image_url": payload.get("image_url"),
                "captured_at": captured_at_iso,
                **identity,
            })

        return json.dumps({
            "status": "captured",
            "image_url": payload.get("image_url"),
            "mime": payload.get("mime"),
            "captured_at": captured_at_iso,
            "device_id": payload.get("device_id"),
        })

    async def _await_companion_upload_payload(
        self,
        function_name: str,
        tool_call_id: str,
    ):
        """Wait for the companion-app upload future. Returns the dict payload
        on success, or a JSON-string error envelope on timeout (caller can
        return that directly to the LLM)."""
        # Local import — the api package depends on selene_agent at startup,
        # so an import-time pull would cycle.
        from selene_agent.api.companion import (
            register_pending_upload,
            pop_pending_upload,
        )

        timeout = float(getattr(config, "COMPANION_PHOTO_UPLOAD_TIMEOUT_SEC", 25))
        fut = register_pending_upload(tool_call_id)
        try:
            payload = await asyncio.wait_for(fut, timeout=timeout)
            return payload
        except asyncio.TimeoutError:
            pop_pending_upload(tool_call_id)
            logger.warning(
                f"companion upload timeout: tool={function_name} "
                f"tool_call_id={tool_call_id} timeout={timeout}s"
            )
            return json.dumps({
                "status": "timeout",
                "error": (
                    f"No upload received within {int(timeout)}s. The companion "
                    "app may be offline, the user may have cancelled the "
                    "capture, or the camera permission may be denied."
                ),
            })
        except asyncio.CancelledError:
            pop_pending_upload(tool_call_id)
            raise
        finally:
            # Clear on success too — payload already consumed.
            pop_pending_upload(tool_call_id)

    @staticmethod
    def _unix_to_iso(unix_ts) -> str:
        ts = float(unix_ts) if unix_ts is not None else time.time()
        return (
            datetime.fromtimestamp(ts, tz=timezone.utc)
            .isoformat()
            .replace("+00:00", "Z")
        )

    async def _chain_face_identify(
        self,
        upload_payload: Dict[str, Any],
    ) -> Dict[str, Any]:
        """POST the captured JPEG to the face-recognition service.

        Reads the bytes directly from the in-process BlobStore — the
        ``image_url`` in the payload points back at this same agent
        process, so a self-HTTP fetch would just be a round trip. Returns
        the face-recognition payload (``found`` / ``name`` / etc.) for the
        caller to merge into the LLM-facing tool result. Raises on
        transport / HTTP errors so ``_handle_companion_camera`` can wrap
        them in a structured error envelope.
        """
        # Local import — keeps companion module out of orchestrator's
        # import-time graph and matches the upload-future pattern above.
        import aiohttp
        from selene_agent.api.companion import get_blob_store

        blob_token = upload_payload.get("blob_token")
        mime = upload_payload.get("mime") or "image/jpeg"

        data: Optional[bytes] = None
        if blob_token:
            blob = get_blob_store().get(blob_token)
            if blob is not None:
                data = blob.data

        if data is None:
            # Blob already evicted / TTL fired between upload and chain.
            # Surface as a chain error rather than fall back to self-HTTP
            # so the failure mode is visible in logs.
            raise RuntimeError(
                "blob unavailable for face-identify chain "
                "(evicted or token missing)"
            )

        base = os.getenv(
            "FACE_REC_API_BASE", "http://face-recognition:6006"
        ).rstrip("/")
        url = f"{base}/api/identify"

        timeout = aiohttp.ClientTimeout(total=15)
        form = aiohttp.FormData()
        form.add_field(
            "file",
            data,
            filename="capture.jpg",
            content_type=mime,
        )

        async with aiohttp.ClientSession(timeout=timeout) as session:
            async with session.post(url, data=form) as resp:
                body = await resp.json(content_type=None)
                if resp.status >= 400:
                    detail = (
                        body.get("detail") if isinstance(body, dict) else None
                    ) or str(body)
                    raise RuntimeError(
                        f"face-recognition /api/identify "
                        f"returned {resp.status}: {detail}"
                    )
        logger.info(
            f"face-identify chain ok: bytes={len(data)} "
            f"found={body.get('found') if isinstance(body, dict) else None}"
        )
        return body if isinstance(body, dict) else {"found": False}

    async def _ask_vision(
        self,
        image_url: Optional[str],
        prompt: str,
        max_tokens: int,
        temperature: float,
    ) -> str:
        """Direct in-process call to the vllm-vision pipeline. Reuses the
        same ``_call_vision`` helper that powers ``/api/vision/ask_url`` so
        the chokepoint shape (model, message format) stays in one place."""
        if not image_url:
            raise ValueError("vision chain requires image_url")
        from selene_agent.api.vision import _call_vision  # local import — see _await
        messages = [{
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": image_url}},
            ],
        }]
        content, latency_ms, _usage = await _call_vision(
            messages, max_tokens=max_tokens, temperature=temperature
        )
        logger.info(
            f"vision chain ok: image_url={image_url} latency_ms={latency_ms} "
            f"prompt_chars={len(prompt)} response_chars={len(content)}"
        )
        return content

    @staticmethod
    def _extract_tool_calls_from_content(content: str) -> Optional[list]:
        """Extract tool calls from content wrapped in <tool_call> tags."""
        if not content:
            return None

        pattern = r'<tool_call>\s*(.*?)\s*</tool_call>'
        matches = re.findall(pattern, content, re.DOTALL)

        if not matches:
            return None

        tool_calls = []
        for match in matches:
            try:
                tool_data = json.loads(match.strip())
                if "name" in tool_data and "arguments" in tool_data:
                    tool_calls.append(tool_data)
                else:
                    logger.warning(f"Invalid tool call structure: {tool_data}")
            except json.JSONDecodeError as e:
                logger.error(f"Failed to parse tool call JSON: {e}\nContent: {match}")
                continue

        return tool_calls if tool_calls else None


async def collect_response(orchestrator: AgentOrchestrator, user_message: str) -> str:
    """
    Helper to run the orchestrator and collect the final text response.
    Used by non-streaming endpoints for backward compatibility.
    """
    final_content = ""
    async for event in orchestrator.run(user_message):
        if event.type == EventType.DONE:
            final_content = event.data.get("content", "")
        elif event.type == EventType.ERROR:
            final_content = event.data.get("error", "ERROR: Unknown error")
    return final_content
