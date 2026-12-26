"""
Selene Agent — FastAPI application entry point.

Handles startup/shutdown lifecycle, OpenAI-compatible API endpoints,
and registers API routers for the dashboard.
"""

import asyncio
import json
import time
from typing import List, Optional
from contextlib import asynccontextmanager

import requests
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
import os
from pydantic import BaseModel
from openai import AsyncOpenAI
import uvicorn

from selene_agent.utils import config
from selene_agent.utils.mcp_client_manager import MCPClientManager, MCPServerConfig
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils import logger as custom_logger
from selene_agent.orchestrator import AgentOrchestrator, EventType, collect_response
from selene_agent.providers import build_provider
from selene_agent.providers.vllm import VLLMProvider
from selene_agent.utils.session_pool import SessionOrchestratorPool
from selene_agent.utils.origins import install_origin_policy

# API routers
from selene_agent.api.chat import router as chat_router, ws_router as chat_ws_router
from selene_agent.api.conversations import router as conversations_router
from selene_agent.api.status import router as status_router
from selene_agent.api.homeassistant import router as ha_router
from selene_agent.api.metrics import router as metrics_router
from selene_agent.api.tts import router as tts_router
from selene_agent.api.tts_audio import router as tts_audio_router
from selene_agent.api.stt import router as stt_router
from selene_agent.api.companion import router as companion_router, get_blob_store
from selene_agent.api.vision import router as vision_router
from selene_agent.api.comfy import router as comfy_router
from selene_agent.api.autonomy import router as autonomy_router, ws_router as autonomy_ws_router
from selene_agent.api.memory import router as memory_router
from selene_agent.api.face import router as face_router
from selene_agent.api.cameras import router as cameras_router
from selene_agent.api.camera_overview import router as camera_overview_router
from selene_agent.api.camera_events import router as camera_events_router
from selene_agent.api.camera_notify import router as camera_notify_router
from selene_agent.api.agent import router as agent_router
from selene_agent.api.logs import ws_router as logs_ws_router
from selene_agent.api.pairing import router as pairing_router
from selene_agent.api.permissions import router as permissions_router
from selene_agent.api.push import router as push_router
from selene_agent.utils import log_stream
from selene_agent.utils.metrics_db import metrics_db
from selene_agent.autonomy.engine import AutonomyEngine

logger = custom_logger.get_logger('loki')

# Quiet third-party libraries that log every HTTP call at INFO. The OpenAI
# SDK + qdrant client both route through httpx for every request; uvicorn's
# access logger fires on every Docker /health poll (every 30s). Both drown
# out the lines we actually care about. Apply after get_logger() so the
# dictConfig in the custom logger module doesn't override these.
import logging as _logging
for _noisy in ("httpx", "httpcore", "openai", "urllib3"):
    _logging.getLogger(_noisy).setLevel(_logging.WARNING)


class _AccessLogFilter(_logging.Filter):
    def filter(self, record: _logging.LogRecord) -> bool:
        msg = record.getMessage()
        # Pairing URLs include temporary speaker links and private record IDs.
        return not any(path in msg for path in ("/health", "/api/companion/pairing/", "/api/cameras/"))


_logging.getLogger("uvicorn.access").addFilter(_AccessLogFilter())


# --- Pydantic models for OpenAI-compatible API ---

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatCompletionRequest(BaseModel):
    # Accept existing client IDs. The local provider decides what runs.
    model: Optional[str] = None
    messages: List[ChatMessage]
    temperature: Optional[float] = 0
    max_tokens: Optional[int] = 1024
    stream: Optional[bool] = False

class ChatCompletionChoice(BaseModel):
    index: int
    message: ChatMessage
    finish_reason: str

class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int

class ChatCompletionResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    created: int
    model: str
    choices: List[ChatCompletionChoice]
    usage: ChatCompletionUsage


# --- Startup helpers ---

def _load_mcp_server_configs(mcp_manager: MCPClientManager):
    """Load MCP server configurations from environment.

    One entry shape in the MCP_SERVERS JSON list (Streamable HTTP):
    {"name": ..., "url": "http://mcp-tools:6010/mcp/<name>",
     "token_env": "MCP_TOKEN_<NAME>", "enabled": true} — the bearer token is
    resolved from the named env var at connect time, never inlined. The
    legacy stdio shape ({"name", "command", "args"}) was retired with the
    Streamable HTTP migration and now fails loudly per entry.
    """
    if hasattr(config, 'MCP_SERVERS'):
        try:
            servers_config = json.loads(config.MCP_SERVERS)
            for server_cfg in servers_config:
                name = server_cfg.get('name')
                url = server_cfg.get('url')
                if 'command' in server_cfg and not url:
                    logger.error(
                        f"MCP server entry '{name or server_cfg}' uses the "
                        f"retired stdio 'command' shape; the stdio MCP client "
                        f"has been removed. Reconfigure it as a Streamable "
                        f'HTTP entry {{"name", "url", "token_env"}} pointing '
                        f"at the mcp-tools service."
                    )
                    continue
                if not name or not url:
                    logger.warning(
                        f"Skipping MCP server entry without a name and url: "
                        f"{server_cfg}"
                    )
                    continue
                mcp_config = MCPServerConfig(
                    name=name,
                    url=url,
                    token_env=server_cfg.get('token_env'),
                    enabled=server_cfg.get('enabled', True),
                )
                mcp_manager.add_server(mcp_config)
                logger.info(
                    f"Loaded MCP server config: {mcp_config.name} "
                    f"({mcp_config.url})"
                )
        except Exception as e:
            logger.warning(f"Could not parse MCP_SERVERS JSON: {e}")


def _detect_model(base_url: str, max_retries: int = 30, retry_interval: int = 30) -> str:
    """Auto-detect the loaded model from the API, retrying until the LLM backend is ready."""
    for attempt in range(1, max_retries + 1):
        try:
            models_url = f"{base_url.rstrip('/')}/models"
            # vLLM enforces --api-key on /v1/*; harmless extra header if it doesn't.
            response = requests.get(
                models_url,
                headers={"Authorization": f"Bearer {config.LLM_API_KEY}"},
                timeout=5,
            )
            response.raise_for_status()
            data = response.json()
            if 'data' in data and data['data']:
                return data['data'][0]['id']
            elif 'models' in data and data['models']:
                return data['models'][0]['name']
        except Exception as e:
            logger.debug(f"Model detection failed (attempt {attempt}/{max_retries}): {e}")

        if attempt < max_retries:
            logger.info(f"LLM backend not ready, retrying in {retry_interval}s (attempt {attempt}/{max_retries})")
            time.sleep(retry_interval)

    fallback = config.LLM_MODEL_FALLBACK
    logger.error(
        "Could not detect model after all retries — LLM backend may be down. "
        f"Falling back to LLM_MODEL_FALLBACK={fallback!r}; the vLLM provider "
        "re-detects from /v1/models on the first 404."
    )
    return fallback


# --- Application lifecycle ---

@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan handler for startup/shutdown"""
    logger.info("Starting Selene Agent")

    # Install in-process log ring buffer for the /ws/logs stream
    log_stream.install()

    # Initialize MCP
    mcp_manager = MCPClientManager()
    _load_mcp_server_configs(mcp_manager)

    # Initialize database
    try:
        await conversation_db.initialize()
        logger.info("Database connection initialized successfully")
        await metrics_db.ensure_schema()
        from selene_agent.utils import agent_state
        await agent_state.ensure_schema()
        if not config.AUTONOMY_ENABLED:
            # Locations also work on a fresh install without the autonomy engine.
            from selene_agent.autonomy.db import CAMERA_ZONES_SQL
            await conversation_db.pool.execute(CAMERA_ZONES_SQL)
        from selene_agent.utils.push_db import push_db
        await push_db.ensure_schema()
        from selene_agent.utils.device_registry import device_registry
        await device_registry.ensure_schema()
        from selene_agent.camera_notify import store as camera_notify_store
        await camera_notify_store.ensure_schema()
    except Exception as e:
        logger.error(f"Failed to initialize database connection: {e}")

    # Initialize MCP connections
    try:
        await mcp_manager.initialize()
        logger.info("MCP manager initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize MCP manager: {e}")

    # Collect tools
    tools = []
    for tool in mcp_manager.get_all_mcp_tools():
        logger.info(f"Registering tool: {tool.name}")
        tools.append(tool.to_openai_format())

    if not tools:
        logger.warning("No tools registered.")

    # Detect model and create client
    api_base = config.LLM_API_BASE
    api_key = config.LLM_API_KEY or "dummy-key"
    model_name = _detect_model(api_base)
    logger.info(f"Using model: {model_name}")

    client = AsyncOpenAI(base_url=api_base, api_key=api_key)

    # Pluggable agent-LLM provider. Default seeds from LLM_PROVIDER env; the
    # persisted value in `agent_state` takes precedence once the DB is up.
    # Build a dedicated vLLM provider for the stateless /v1 compat endpoint so
    # it stays pinned to the local backend regardless of the runtime toggle.
    try:
        from selene_agent.utils.agent_state import get_llm_provider_name
        provider_name = await get_llm_provider_name()
    except Exception as e:
        logger.warning(
            f"get_llm_provider_name failed ({e}); seeding from LLM_PROVIDER env"
        )
        provider_name = getattr(config, "LLM_PROVIDER_DEFAULT", "vllm")
    app.state.provider = build_provider(provider_name, vllm_model=model_name)
    app.state.vllm_provider = VLLMProvider(
        base_url=api_base, api_key=api_key, model=model_name
    )

    # If startup detection fell back (backend wasn't up yet) and the served
    # name turns out to differ, the vLLM provider re-detects on its first
    # 404. Propagate that to every holder of the singleton model name so
    # direct ``client.chat.completions.create(model=...)`` callers (autonomy
    # memory/reminder jobs) don't keep using the stale id.
    def _sync_model_name(new_model: str) -> None:
        app.state.model_name = new_model
        for prov in (app.state.provider, app.state.vllm_provider):
            if isinstance(prov, VLLMProvider):
                prov.model = new_model
        pool = getattr(app.state, "session_pool", None)
        if pool is not None:
            pool.set_model_name(new_model)
        engine = getattr(app.state, "autonomy_engine", None)
        if engine is not None:
            engine.model_name = new_model
        logger.info(f"Model name re-detected from /v1/models: {new_model}")

    for prov in (app.state.provider, app.state.vllm_provider):
        if isinstance(prov, VLLMProvider):
            prov.on_model_change = _sync_model_name
    logger.info(
        f"Agent LLM provider: {app.state.provider.name} ({app.state.provider.model})"
    )

    def _get_provider():
        return app.state.provider

    # Surface MCP failures via a system note prepended to each new session.
    mcp_failure_note: Optional[str] = None
    if mcp_manager.failed_servers:
        failed_names = ", ".join(mcp_manager.failed_servers.keys())
        logger.warning(f"MCP servers failed to connect: {failed_names}")
        mcp_failure_note = (
            f"Note: The following tool servers failed to connect: {failed_names}. "
            "Some capabilities may be unavailable."
        )

    # Per-session orchestrator pool. Each client session gets its own
    # AgentOrchestrator; singletons (client, mcp_manager, model, tools) shared.
    session_pool = SessionOrchestratorPool(
        client=client,
        mcp_manager=mcp_manager,
        model_name=model_name,
        tools=tools,
        max_size=64,
        mcp_failure_note=mcp_failure_note,
        provider_getter=_get_provider,
    )
    await session_pool.start_idle_sweep(interval_sec=30)

    # Companion-app blob store: started here so its sweep loop runs on the
    # FastAPI event loop and is torn down cleanly on shutdown.
    await get_blob_store().start()

    # Store shared state on app for routers to access via request.app.state
    app.state.session_pool = session_pool
    app.state.client = client
    app.state.model_name = model_name
    app.state.base_tools = tools
    app.state.mcp_manager = mcp_manager

    # Autonomy engine — proactive behaviors (briefings, anomaly sweeps).
    autonomy_engine = AutonomyEngine(
        client=client,
        mcp_manager=mcp_manager,
        model_name=model_name,
        base_tools=tools,
        provider_getter=_get_provider,
    )
    app.state.autonomy_engine = autonomy_engine
    if config.AUTONOMY_ENABLED:
        try:
            await autonomy_engine.start()
        except Exception as e:
            logger.error(f"Failed to start AutonomyEngine: {e}")
    else:
        logger.info("AutonomyEngine disabled via AUTONOMY_ENABLED=false")

    # Camera notifications. The follower always runs. With its master switch
    # off (the default, stored in the database) it records decisions and
    # sends nothing.
    from selene_agent.camera_notify.follower import Follower
    camera_notifier = Follower(mcp_manager=mcp_manager)
    app.state.camera_notifier = camera_notifier
    try:
        await camera_notifier.start()
    except Exception as e:
        logger.error(f"Failed to start the camera notifier: {e}")

    logger.info("Selene Agent initialized successfully")

    yield

    logger.info("Shutting down Selene Agent")
    try:
        await camera_notifier.stop()
    except Exception as e:
        logger.error(f"Error stopping the camera notifier: {e}")
    try:
        await autonomy_engine.stop()
    except Exception as e:
        logger.error(f"Error stopping AutonomyEngine: {e}")
    try:
        await session_pool.stop_idle_sweep()
        await session_pool.flush_all()
    except Exception as e:
        logger.error(f"Error during session pool shutdown: {e}")
    try:
        await get_blob_store().stop()
    except Exception as e:
        logger.error(f"Error stopping companion blob store: {e}")
    if mcp_manager:
        await mcp_manager.cleanup()
    await conversation_db.close()


# --- FastAPI app ---

app = FastAPI(title="Selene Agent API", version="1.0.0", lifespan=lifespan)

# Mount static files directory for generated images
outputs_dir = "/app/selene_agent/outputs"
if os.path.exists(outputs_dir):
    app.mount("/outputs", StaticFiles(directory=outputs_dir), name="outputs")
    logger.info(f"Mounted static files from {outputs_dir} at /outputs")
else:
    logger.warning(f"Outputs directory {outputs_dir} does not exist")

# Cross-origin policy. Most routes lack an auth gate, so the
# browser's origin checks are the only thing stopping a random web page a
# household member opens from driving the tool-calling loop. This installs BOTH
# the HTTP CORS allowlist and a WebSocket handshake origin guard — CORS does not
# apply to WS at all, so /ws/chat would otherwise stay wide open. Allowlist
# defaults to HOST_IP_ADDRESS-derived origins; override with AGENT_CORS_ORIGINS.
# See selene_agent/utils/origins.py.
_cors_origins = install_origin_policy(app)
logger.info(f"Origin allowlist (HTTP CORS + WS handshake): {', '.join(_cors_origins)}")

# Register API routers
app.include_router(chat_router, prefix="/api")
app.include_router(conversations_router, prefix="/api")
app.include_router(status_router, prefix="/api")
app.include_router(ha_router, prefix="/api")
app.include_router(metrics_router, prefix="/api")
app.include_router(tts_router, prefix="/api")
app.include_router(tts_audio_router, prefix="/api")
app.include_router(stt_router, prefix="/api")
app.include_router(companion_router, prefix="/api")
app.include_router(vision_router, prefix="/api")
app.include_router(comfy_router, prefix="/api")
app.include_router(autonomy_router, prefix="/api")
app.include_router(memory_router, prefix="/api")
app.include_router(face_router, prefix="/api")
app.include_router(cameras_router, prefix="/api")
app.include_router(camera_overview_router, prefix="/api")
app.include_router(camera_notify_router, prefix="/api")
app.include_router(camera_events_router, prefix="/api")
app.include_router(agent_router, prefix="/api")
app.include_router(pairing_router, prefix="/api")
app.include_router(permissions_router, prefix="/api")
app.include_router(push_router, prefix="/api")
app.include_router(chat_ws_router, prefix="/ws")
app.include_router(logs_ws_router, prefix="/ws")
app.include_router(autonomy_ws_router, prefix="/ws")


# --- OpenAI-compatible endpoints (kept on /v1/* for voice pipeline backward compat) ---

async def _stream_sse(orchestrator: AgentOrchestrator, user_content: str):
    """Generate SSE events in OpenAI streaming format"""
    completion_id = f"chatcmpl-{int(time.time())}"
    created = int(time.time())

    async for event in orchestrator.run(user_content):
        # The provider can re-detect the served ID during this very turn.
        model = app.state.model_name
        if event.type == EventType.DONE:
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {"role": "assistant", "content": event.data.get("content", "")},
                    "finish_reason": None,
                }],
            }
            yield f"data: {json.dumps(chunk)}\n\n"

            finish_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {},
                    "finish_reason": "stop",
                }],
            }
            yield f"data: {json.dumps(finish_chunk)}\n\n"
            yield "data: [DONE]\n\n"

        elif event.type == EventType.ERROR:
            error_chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model,
                "choices": [{
                    "index": 0,
                    "delta": {"content": event.data.get("error", "")},
                    "finish_reason": "stop",
                }],
            }
            yield f"data: {json.dumps(error_chunk)}\n\n"
            yield "data: [DONE]\n\n"


async def _build_ephemeral_orchestrator() -> AgentOrchestrator:
    """Build a single-use orchestrator for stateless /v1/chat/completions.

    Never touches the session pool, never writes conversation_db/metrics_db.
    The caller (OpenAI-compat client) keeps its own history.

    Pinned to the local vLLM provider regardless of the runtime
    ``LLM_PROVIDER`` toggle — /v1/chat/completions is an external OpenAI-compat
    surface, so swapping its backend would change what third-party clients get
    without their knowledge.
    """
    vllm_provider = app.state.vllm_provider
    orch = AgentOrchestrator(
        client=app.state.client,
        mcp_manager=app.state.mcp_manager,
        model_name=app.state.model_name,
        tools=app.state.base_tools,
        provider_getter=lambda: vllm_provider,
    )
    # Stateless callers already manage their own context; per-turn retrieval
    # injection would silently mutate what they sent.
    orch.retrieval_enabled = False
    await orch.initialize()
    return orch


@app.post("/v1/chat/completions")
async def chat_completions(request: ChatCompletionRequest):
    """OpenAI-compatible chat completions endpoint (stateless; no pool, no persistence)."""
    try:
        if not getattr(app.state, "client", None):
            raise HTTPException(status_code=503, detail="Agent not initialized")

        user_content = None
        for msg in reversed(request.messages):
            if msg.role == "user" and msg.content:
                user_content = msg.content
                break

        if not user_content:
            raise HTTPException(status_code=400, detail="No user message found in request")

        logger.info(f"API Query: {user_content}")

        orchestrator = await _build_ephemeral_orchestrator()

        if request.stream:
            return StreamingResponse(
                _stream_sse(orchestrator, user_content),
                media_type="text/event-stream",
            )

        response_content = await collect_response(orchestrator, user_content)

        return ChatCompletionResponse(
            id=f"chatcmpl-{int(time.time())}",
            created=int(time.time()),
            model=app.state.model_name,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=response_content),
                    finish_reason="stop"
                )
            ],
            usage=ChatCompletionUsage(
                prompt_tokens=len(str(request.messages)),
                completion_tokens=len(response_content),
                total_tokens=len(str(request.messages)) + len(response_content)
            )
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error in chat completions: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/v1/models")
async def list_models():
    """List available models"""
    return {
        "object": "list",
        "data": [{
            "id": app.state.model_name,
            "object": "model",
            "created": int(time.time()),
            "owned_by": "selene-agent",
        }]
    }


@app.get("/health")
async def health_check():
    """Health check endpoint"""
    payload = {"status": "healthy", "agent": "selene"}
    engine = getattr(app.state, "autonomy_engine", None)
    if engine is not None:
        try:
            listener = getattr(engine, "_mqtt_listener", None)
            from datetime import datetime, timedelta, timezone
            from selene_agent.autonomy import db as autonomy_db  # local import
            from selene_agent.utils import config as _cfg
            since_24h = datetime.now(timezone.utc) - timedelta(hours=24)
            payload["autonomy"] = {
                "running": engine.is_running(),
                "paused": engine.is_paused(),
                "last_dispatch_at": engine.last_dispatch_at.isoformat() if engine.last_dispatch_at else None,
                "mqtt_connected": bool(listener and listener.is_connected()),
                "subscribed_topics": len(listener.subscribed_topics()) if listener else 0,
                "deferred_runs_pending": await autonomy_db.count_deferred_runs(),
                "act_enabled": bool(getattr(_cfg, "AUTONOMY_ACT_ENABLED", False)),
                "awaiting_confirmation": await autonomy_db.count_awaiting_confirmation(),
                "confirmation_timeouts_last_24h": await autonomy_db.count_confirmation_timeouts_since(since_24h),
                "speaker_default_device": getattr(_cfg, "AUTONOMY_SPEAKER_DEFAULT_DEVICE", "") or None,
            }
        except Exception as e:
            payload["autonomy"] = {"error": str(e)}
    try:
        from qdrant_client.models import Filter, FieldCondition, MatchValue
        from selene_agent.api.memory import _qdrant_client, _collection

        def _memory_stats():
            # Blocking Qdrant I/O — run off the event loop and always close the
            # client so /health polling neither stalls the loop nor leaks pools.
            qc = _qdrant_client()
            try:
                def _c(flt):
                    return qc.count(collection_name=_collection(), count_filter=flt, exact=True).count
                return {
                    "l2": _c(Filter(must=[FieldCondition(key="tier", match=MatchValue(value="L2"))])),
                    "l3": _c(Filter(must=[FieldCondition(key="tier", match=MatchValue(value="L3"))])),
                    "l4": _c(Filter(must=[
                        FieldCondition(key="tier", match=MatchValue(value="L4")),
                        FieldCondition(key="pending_l4_approval", match=MatchValue(value=False)),
                    ])),
                    "pending": _c(Filter(must=[
                        FieldCondition(key="tier", match=MatchValue(value="L3")),
                        FieldCondition(key="pending_l4_approval", match=MatchValue(value=True)),
                    ])),
                }
            finally:
                try:
                    qc.close()
                except Exception:
                    pass

        payload["memory_stats"] = await asyncio.get_running_loop().run_in_executor(
            None, _memory_stats
        )
    except Exception:
        payload["memory_stats"] = {"error": "unavailable"}
    return payload


# Legacy endpoint — kept for backward compatibility, delegates to status router
@app.get("/mcp/status")
async def get_mcp_status():
    """Get status of MCP connections (legacy — use /api/mcp/status)"""
    mcp_mgr = app.state.mcp_manager
    if not mcp_mgr:
        return {"error": "MCP not enabled or not initialized"}
    return mcp_mgr.get_server_status()


# --- Mount SvelteKit static frontend (MUST be after all route definitions) ---

_static_dir = "/srv/agent-static"
if not os.path.isdir(_static_dir):
    _static_dir = os.path.join(os.path.dirname(__file__), "..", "frontend", "build")
if os.path.isdir(_static_dir):
    import mimetypes

    from fastapi.responses import FileResponse

    # The runtime image lacks system MIME entries for these dashboard assets.
    mimetypes.add_type("image/webp", ".webp")
    mimetypes.add_type("font/woff2", ".woff2")

    # Serve static assets (JS, CSS, etc.) under /_app/
    app.mount("/_app", StaticFiles(directory=os.path.join(_static_dir, "_app")), name="frontend_assets")

    _static_root = os.path.realpath(_static_dir)

    # SPA catch-all: any non-API route serves index.html for client-side routing
    @app.get("/{full_path:path}")
    async def serve_spa(full_path: str):
        # Serve actual files if they exist (e.g. favicon.ico), but only when
        # the resolved path stays inside the static root — otherwise a crafted
        # ../-laden path would let the catch-all read arbitrary files.
        if full_path:
            candidate = os.path.realpath(os.path.join(_static_root, full_path))
            if (
                candidate == _static_root
                or candidate.startswith(_static_root + os.sep)
            ) and os.path.isfile(candidate):
                return FileResponse(candidate)
        return FileResponse(os.path.join(_static_root, "index.html"))

    logger.info(f"Mounted SvelteKit frontend from {_static_dir}")


# --- Entry point ---

def main():
    """Main entry point"""
    import argparse

    parser = argparse.ArgumentParser(description='Run Selene Agent with auto-detected model')
    parser.add_argument('--api-base', type=str, default=None, help='Override API base URL')
    parser.add_argument('--api-key', type=str, default=None, help='Override API key')

    args = parser.parse_args()
    if args.api_base:
        config.LLM_API_BASE = args.api_base
    if args.api_key:
        config.LLM_API_KEY = args.api_key

    # log_config=None: the app already owns logging via custom_logger's
    # _configure_once() (console + async Loki QueueListener). Letting uvicorn run
    # its own dictConfig at startup calls logging.shutdown()/_clearExistingHandlers
    # while the Loki background thread is mid-emit() -> requests.post -> urllib3 ->
    # logging.debug. That crosses the global logging lock and the Loki handler lock
    # in opposite orders, deadlocking startup so uvicorn never binds port 6002
    # (agent stays unhealthy, nginx never comes up). Keep uvicorn out of logging.
    uvicorn.run(app, host="0.0.0.0", port=6002, log_level="info", log_config=None)


if __name__ == "__main__":
    main()
