# Agent Service

The core AI agent — Python + FastAPI + a built-in SvelteKit dashboard, all served from a single port (6002). Handles conversation, tool calling, conversation history, per-turn metrics, OpenAI-compatible endpoints for the voice pipeline, and proxies to sibling services for the dashboard playgrounds.

## Subtopics

- [Web dashboard](../../../services/agent/frontend/README.md) — shortcuts, chat, devices, activity charts and browser tests.
- [Android Companion and Kiosk](../../integrations/companion-app.md) — phone and display setup, [owner grants](../../companion-pairing.md) and [API reference](../../api-reference.md#paired-companion-api).
- [Tools (MCP servers)](tools/README.md) — the agent's tool inventory: 12 modules (general, homeassistant, plex, music_assistant, face, camera, vision, device_action, github, qdrant, reminder, mqtt) plus a tool-development guide.
- [Conversation history](conversation-history.md) — how timed-out conversations get persisted to Postgres.
- [Autonomy engine](autonomy/README.md) — proactive background behaviors that wake on a schedule or in response to live MQTT/webhook events, run a tier-filtered autonomous turn, and notify via Signal, HA push, speaker, or [companion-app push](../../integrations/companion-app.md) (UnifiedPush + ntfy). Includes scheduled briefing + anomaly sweep, user-programmable reminders / watches / routines, the supervised act tier, and the [camera/sensor event pipeline](autonomy/cameras.md) that wires face-recognition (and future vehicle/motion/doorbell sources) through `watch_llm` for proactive notifications.

## Responsibilities

- Core AI conversation engine
- Tool calling and function execution
- Session and conversation management
- Integration orchestration with sibling services

## Architecture

```
Request → FastAPI → Selene Agent → Tool Registry → External APIs
    ↓         ↓           ↓             ↓              ↓
Response ← JSON ← Agent Logic ← Tool Results ← API Responses
```

## Key components

- `selene_agent/selene_agent.py` — FastAPI app with lifespan, serves the SvelteKit SPA + `/api/*` + `/ws/*` + OpenAI-compat endpoints; mounts routers from `selene_agent/api/`.
- `selene_agent/orchestrator.py` — event-based agent loop (THINKING / TOOL_CALL / TOOL_RESULT / REASONING / METRIC / SUMMARY_RESET / DEVICE_ACTION / AVATAR_STATE / DONE / ERROR). `DEVICE_ACTION` is a companion-app side-channel emitted whenever the executed tool is in the `DEVICE_ACTION_TOOLS` allowlist (`set_alarm`, `take_photo`, `identify_object_in_photo`, `read_text_from_image`, `who_is_in_view`). Tools in `PRE_EXECUTE_DEVICE_ACTION_TOOLS` (the camera tools) ship the frame *before* the body runs because the handler awaits an upload; `set_alarm` ships after `tool_result`. Tools in `COMPANION_UPLOAD_TOOLS` route through `_handle_companion_camera()` instead of `mcp_manager.execute_tool` — the upload future + blob store live in the agent process and are unreachable from the mcp-tools server process. Tools in `VISION_CHAINED_TOOLS` additionally call `api/vision._call_vision()` in-process after the upload arrives, returning `{status: "captured_and_analyzed", identification|text}` to the LLM. Tools in `FACE_IDENTIFY_TOOLS` (just `who_is_in_view`) instead POST the captured JPEG bytes (read from the in-process BlobStore — no self-HTTP) to the face-recognition service's `/api/identify` and return `{status: "captured_and_recognized", found, name?, confidence?, ...}`. The companion app fires the matching platform intent (set_alarm) or launches the camera capture flow (camera tools); older app builds drop the frame silently — see [tools/device-action.md](tools/device-action.md). `REASONING` is chain-of-thought surfaced from reasoning-capable models (e.g. Muse via vLLM's `--reasoning-parser muse_glimmer`); the WS-frame form is available to WebSocket chat clients (yielded on `/ws/chat`, filtered out of `/api/chat`'s `events[]`, naturally absent from `/v1/chat/completions`). The same CoT is also normalized onto the assistant message as `reasoning_content` and appended to `self.messages` for the next tool iteration. `AVATAR_STATE` is another companion-app side-channel: when the final assistant message carries an `<<EXPRESSION:...>>` sentinel, the loop fires one `AVATAR_STATE` event just before `DONE` (forwarded on `/ws/chat` as `{"type":"avatar_state","expression":"..."}`) to drive the Live2D avatar's facial expression; the per-turn marker is kept in conversation history so the model keeps emitting it, and is stripped only from the `DONE`/TTS content. The loop also records per-turn model and tool timings. Each conversation session owns its own `AgentOrchestrator` instance (messages, `session_id`, `last_query_time`); singletons (OpenAI client, MCP manager, model, tools) are shared across all sessions. `SUMMARY_RESET` is yielded at turn start when either the idle-timeout check (`_check_session_timeout`) or the context-size check (`_check_context_size`, which summarizes-and-resets when estimated message tokens exceed the active provider's context budget) compacted the session just before the incoming turn — the background idle sweep likewise resets on either axis (idle OR size). The client renders an inline "Conversation summarized" marker above the next assistant reply.
- `selene_agent/utils/session_pool.py` — `SessionOrchestratorPool` keyed by `session_id`, with per-session `asyncio.Lock`, LRU cap (64), 30s background idle sweep, cold-resume from `conversation_db`, and shutdown flush. `/api/chat` and `/ws/chat` route through the pool; `/v1/chat/completions` builds an ephemeral orchestrator per request and never touches the pool. The autonomy engine also bypasses the pool (it already builds its own ephemeral orchestrators per task in `autonomy/turn.py`). The pool also exposes a per-session pub/sub surface (`subscribe(sid) → asyncio.Queue`, `unsubscribe`, `publish`) so background tasks can reach connected WS clients out-of-band — the idle sweep uses it to push `summary_reset` frames when a session is compacted between turns.
- `selene_agent/providers/` — pluggable LLM provider seam (`vllm`, `anthropic`, `openai` stub). Personal chat and autonomy use `provider_getter() -> LLMProvider`, a closure over `app.state.provider` that resolves live on each turn so the dashboard System-page toggle takes effect without a session rebuild. `/v1/chat/completions` and Kiosk voice stay on vLLM. See [LLM provider toggle](#llm-provider-toggle) below.
- `selene_agent/utils/mcp_client_manager.py` — MCP client that discovers and executes tools from MCP servers, with a `UnifiedTool` abstraction.
- `selene_agent/utils/conversation_db.py` — PostgreSQL conversation persistence. See [Conversation history](conversation-history.md).
- `selene_agent/devices.py` and `utils/device_registry.py` — local owner commands, invitations, identity, grants and revocation. `api/pairing.py` handles authenticated requests for phones and shared displays.
- `selene_agent/api/display_conversation.py` — [Ask Selene on shared tablets](../../companion-pairing.md#ask-selene-conversations). Uses the paired display selection and returns speech or proposed changes for confirmation.
- `selene_agent/utils/reminders.py` — private occurrences, recipient pickup and redacted dashboard outcomes. A push registration alone gives no access to these tasks.
- `selene_agent/api/image_jobs.py` — temporary mobile image jobs with independent access tokens.
- `selene_agent/utils/push_db.py` — `push_devices` table (UnifiedPush endpoints registered by the [companion app](../../integrations/companion-app.md)). Read by `NtfyFanoutNotifier` at autonomy send-time so the agent can deliver general notifications to registered devices without a long-lived WebSocket. Same asyncpg pool as `conversation_db`; schema initialized in lifespan. CRUD surface at `/api/push/register`.

### Session identity on the wire

| Surface | Client → server | Server → client |
|---|---|---|
| `POST /api/chat` | `X-Session-Id` request header (optional); `X-Idle-Timeout: <seconds>` (optional, per-session); `X-Device-Name: <label>` (optional, satellite/client label) | `X-Session-Id` response header |
| `WS /ws/chat` | First frame `{"type":"session","session_id":"...","idle_timeout":N,"device_name":"..."}` (all fields optional; `idle_timeout` and `device_name` may also be sent on later session frames mid-stream) | First frame `{"type":"session","session_id":"..."}` |
| `POST /v1/chat/completions` | — (ignored; stateless, no device-name attribution) | — |

Missing/unknown `session_id` → the pool mints a new UUID and returns it. Known `session_id` that isn't in memory → the pool cold-resumes from `conversation_db`, restores the conversation body, and rebuilds the system prompt (`messages[0]`) from current config via `build_system_prompt()` so a resumed session never runs on a stale prompt snapshot. `device_name` rides with every flushed history row and is denormalized onto every `turn_metrics` row so the dashboard can render human-readable labels instead of opaque session ids — see [Conversation history → Device attribution](conversation-history.md#device-attribution).

## API endpoints

All endpoints live on a single port (6002). The SvelteKit dashboard is built into the image and served as static files by FastAPI — there is no Gradio.

| Endpoint | Method | Purpose |
|----------|--------|---------|
| `/` | GET | SvelteKit dashboard SPA (Dashboard, Chat, Playgrounds, Metrics, Devices, People, Cameras, Memory, Autonomy, History, Permissions, System) |
| `/api/permissions` and subroutes | GET/POST/PUT/DELETE | [Trusted dashboard administration](../../api-reference.md#dashboard-permissions) with no login |
| `/api/chat` | POST | Send a message, get full response + tool event log |
| `/api/status` | GET | Health: agent, MCP servers, DB, vLLM |
| `/api/tools` | GET | Registered tools grouped by MCP server |
| `/api/conversations` | GET | Paginated conversation history |
| `/api/conversations/{session_id}/resume` | POST | Hydrate a stored session into the live pool so `/chat` can continue it |
| `/api/ha/*` | GET | Home Assistant entities, automations, scenes |
| `/api/metrics/*` | GET | Per-turn timings, daily aggregates, top tools |
| `/api/tts/*` | POST/GET | Proxies to text-to-speech |
| `/api/stt/*` | POST/GET | Proxies to speech-to-text |
| `/api/vision/*` | POST/GET | Proxies to the vision-capable vLLM at `VISION_API_BASE` (the multimodal chat model by default; the shelved `vllm-vision` service if pointed there). `POST /api/vision/ask` is multipart and accepts both image and short-video uploads (used by the dashboard playground); `POST /api/vision/ask_url` is JSON, image-only (used by the `query_multimodal_api` MCP tool — single chokepoint for image-URL inputs). Both responses include the served-model name. `GET /api/vision/health` proxies `/v1/models`. |
| `/api/comfy/*` | POST/GET/DELETE | [Enhance previews](../../api-reference.md#image-options-and-prompt-enhancement), dashboard generation and [mobile image jobs](../../api-reference.md#mobile-image-jobs) |
| `/api/companion/pairing/*` | GET/HEAD/POST/DELETE | [HTTPS device and speaker routes](../../api-reference.md#paired-companion-api) |
| `/api/push/register` | GET/POST | General UnifiedPush registration and listing. DELETE uses the device ID suffix. |
| `/api/autonomy/reminders` | GET | Private task summaries. POST to the task ID suffix for Done or Snooze. |
| `/api/autonomy/status` | GET | Autonomy engine state (running/paused, last dispatch, next-due) |
| `/api/autonomy/pause` | POST | Runtime kill switch — stop dispatch without restart |
| `/api/autonomy/resume` | POST | Clear runtime kill switch |
| `/api/autonomy/items` | GET | List agenda items (scheduled autonomous behaviors) |
| `/api/autonomy/runs` | GET | Recent run history; `include_messages=1` for full traces |
| `/api/autonomy/trigger/{id}` | POST | Fire an agenda item immediately, bypassing schedule + rate limit |
| `/api/memory/*` | GET/POST/PATCH/DELETE | Tiered memory (L2/L3/L4): stats, L2/L3/L4 browse, L4 CRUD, proposal approve/reject, L3 source drill-down, semantic search, run history + manual trigger, `admin/purge` hygiene endpoint. See [autonomy/memory/README.md](autonomy/memory/README.md). |
| `/api/face/*` | GET/POST/PATCH/DELETE | Pass-through proxy to the [face-recognition service](../face-recognition/README.md) (port 6006). Mirrors the people and gallery part of the upstream `/api/*` surface — only the path prefix changes. Backs the SvelteKit `/people` routes (people grid + detail) and streams face-image bytes so the dashboard never sees on-disk paths. Reads `FACE_REC_API_BASE`. See [API Reference → Face recognition (agent proxy)](../../api-reference.md#face-recognition-agent-proxy). |
| `/api/cameras` | GET | Discovered HA cameras (proxied from face-rec) left-joined with the autonomy `camera_zones` table. Backs the `/cameras` dashboard page where the operator maps each camera to a zone slug (`front_door`, `backyard`, `driveway`, …). Zones are what the autonomy LLM reasons about, not raw entity_ids. |
| `/api/cameras/{entity}/zone` | PUT/DELETE | Upsert or clear a zone assignment. Updates fan out via Postgres `LISTEN/NOTIFY` so the autonomy engine's in-memory zone cache refreshes without a restart. See [autonomy/cameras.md](autonomy/cameras.md). |
| `/api/agent/phase` | GET/POST | Read or set the agent's operational phase (`learning` \| `operating`). Writes to the `agent_state` Postgres table and refreshes active sessions' system prompts. |
| `/api/system/llm-provider` | GET/POST | Read or switch the active LLM provider (`vllm` \| `anthropic`; `openai` is stubbed). Writes to the `agent_state` table and hot-swaps `app.state.provider`. See [LLM provider toggle](#llm-provider-toggle). |
| `/ws/chat` | WS | Streaming chat with tool visibility + metric events |
| `/ws/chat` session frame | WS | Binding a session also [pre-warms its history](../vllm/README.md#session-history-pre-warm) in the model's cache before the first message. |
| `/ws/autonomy/runs` | WS | Up to 25 recent runs followed by new runs. Warmup entries are omitted. |
| `/ws/logs` | WS | Live server log tail |
| `/v1/chat/completions` | POST | OpenAI-compatible chat — **stateless**: each request builds an ephemeral orchestrator; no pool, no history persistence, no metrics. The caller owns its own history. |
| `/v1/models` | GET | Lists the detected local model ID |
| `/health` | GET | Service health check |
| `/api/mcp/status` | GET | MCP connection status (bare `/mcp/status` is a legacy alias on port 6002 only — through the nginx gateway, `/mcp/` routes to the `mcp-tools` service instead) |

See [API Reference](../../api-reference.md) for full request/response schemas.

## Configuration

Agent-specific environment variables (full list in [Configuration](../../configuration.md)):

```bash
AGENT_NAME="Selene"
LLM_API_KEY="your_api_key"
CURRENT_LOCATION="San Francisco, CA"
CURRENT_TIMEZONE="America/Los_Angeles"
```

## Available tools

Tools are grouped into MCP servers. Each server has its own reference doc under [tools/](tools/README.md):

| MCP server | Tools | Doc |
|------------|-------|-----|
| Home Assistant | 20 — domain state / service calls, opinionated light & climate control, scenes, scripts, automations, notifications, areas, presence, timers, Jinja templates, history, calendar (read + create), media transport | [tools/home-assistant.md](tools/home-assistant.md) |
| Plex | 5 — `plex_search`, `plex_list_recent`, `plex_list_on_deck`, `plex_list_clients`, `plex_play` | [tools/plex.md](tools/plex.md) |
| Music Assistant | 7 — audio-only playback router for speakers, Chromecasts, and Google Homes (search / players / queue / play / announcement / transport). | [tools/music-assistant.md](tools/music-assistant.md) |
| General Tools | Up to 8 (credential-gated) — `generate_image`, `send_signal_message`, `query_multimodal_api`, `wolfram_alpha`, `get_weather_forecast`, `brave_search`, `fetch_webpage`, `search_wikipedia` | [tools/general.md](tools/general.md) |
| Qdrant | 3 — `create_memory`, `search_memories`, `delete_memory` | [tools/qdrant.md](tools/qdrant.md) |
| MQTT / Cameras | 1 — `get_camera_snapshots` (returns an error result, rather than disappearing, while the broker is unreachable) | [tools/mqtt.md](tools/mqtt.md) |
| GitHub | 7 — repo code search / read / list / pull-latest + list/get/create GitHub Issues (untrusted issue text is enclosed in per-response `UNTRUSTED_USER_TEXT_<id>` blocks) | [tools/github.md](tools/github.md) |
| Device Actions | 5 — `set_alarm` on the user's phone (intent-fire); `take_photo` / `identify_object_in_photo` / `read_text_from_image` / `who_is_in_view` round-trip a JPEG through `/api/companion/upload`. The vision-chained variants forward the captured `image_url` to the vision pipeline; `who_is_in_view` POSTs the JPEG to face-recognition's `/api/identify` for identity matching against the enrolled gallery | [tools/device-action.md](tools/device-action.md) |
| Vision | 5 — `describe_image`, `describe_camera_snapshot`, `identify_object`, `read_text_in_image`, `compare_snapshots` (proxied to the vision-capable vLLM — the chat model by default) | [tools/vision.md](tools/vision.md) |
| Face | 3 — `face_enroll_person`, `face_list_known_people`, `face_set_access_level` (calls the face-recognition service) | [tools/face.md](tools/face.md) |
| Reminder | 3 — `schedule_reminder`, `list_reminders`, `cancel_reminder` (one-shot or recurring reminders, including delivery to a single paired phone) | [tools/reminder.md](tools/reminder.md) |

See [Media Control](../../integrations/media-control.md) for the split between Plex and Home Assistant on TV playback, required TV setup, and the optional wake/launch mapping.

## Development and debugging

```bash
# View agent logs
docker compose logs -f agent

# Access Python console
docker compose exec agent python

# Test tool registry
curl http://localhost:6002/api/tools

# Check MCP status
curl http://localhost:6002/api/mcp/status
```

## LLM provider toggle

The agent's text-to-text LLM calls are routed through a pluggable provider
abstraction in `selene_agent/providers/`. STT/TTS always stay local.

| Provider | Default model | Notes |
|---|---|---|
| `vllm` | `meta-models/Muse-Glimmer-1.5-30B` | Default. Direct `AsyncOpenAI` wrapper — zero translation overhead. Captures `reasoning` / `reasoning_content` extras from vLLM's reasoning-parser output, surfaces them as `REASONING` events (available to WebSocket chat clients on the wire), and normalizes them onto the assistant message as `reasoning_content` for the next tool iteration. The legacy `reasoning` alias (used by some vLLM reasoning parsers) is dropped on append. Defensively pulls `<think>…</think>` blocks out of raw content too, folding them into the same `reasoning_content` field. |
| `anthropic` | `claude-opus-4-7` | Uses the official `AsyncAnthropic` SDK. Translates OpenAI-shaped messages ↔ Anthropic `tool_use`/`tool_result` blocks; strips `temperature`/`top_p` for Opus 4.7 (rejected by the API), forwards them for older Anthropic models. |
| `openai` | — | Stubbed; falls back to vLLM with a warning. |

Under **System → Model provider**, choose **vLLM (local)** or **Anthropic**.
Review the effect on all users and select **Switch provider** to confirm.
Anthropic receives prompts and context outside the home network and may
charge for usage. The next chat turn or autonomy run uses the new provider.
The `llm_provider` key in `agent_state` persists across restarts.
`LLM_PROVIDER` sets the first-boot default.

Voice satellites using `/v1/chat/completions` and [Kiosk voice](../../integrations/companion-app.md#talk-to-selene-on-a-shared-tablet)
always use the local model. The tablet owner can enable public
information lookups independently.

**Prompt caching (Anthropic only)**: when the Anthropic provider is
active, three ephemeral `cache_control` breakpoints are attached to
every request — the last tool entry (caches the tools array), the system
block (caches tools + system), and the last conversation message (caches
the accumulated history). 5-minute TTL, refreshed on each hit. Cache
hits and writes are logged at INFO, e.g.
`[anthropic] cache read=12963 create=79 input=5 output=76`.

The same counters are also plumbed through to `turn_metrics`: the
`LLMProvider` protocol exposes `pop_last_cache_stats() -> {"read", "create"}`
(stash-and-reset semantics — the Anthropic provider captures the usage
fields on each call, vLLM and the OpenAI stub return zeros). The
orchestrator sums these across a turn's LLM iterations and writes them
to the new `cache_read_tokens` / `cache_creation_tokens` columns, which
the Metrics dashboard renders as a "Cache hit rate (7d)" tile
(`read / (read + create)`).

## Performance tuning

- **Memory management**: conversation history cleanup
- **Tool optimization**: parallel tool execution
- **Response caching**: repeated query optimization
- **GPU utilization**: efficient model inference
