# API Reference

HavenCore exposes three surfaces:

1. **OpenAI-compatible APIs** — `/v1/chat/completions`, `/v1/audio/speech`, `/v1/audio/transcriptions`, `/v1/models`. These ride through the Nginx gateway at `http://localhost` and are used by the voice pipeline (edge devices, external integrations).
2. **Dashboard and Android APIs** — `/api/*` and `/ws/*`, served by the agent on port 6002 (also available through Nginx). Used by the SvelteKit dashboard at `http://localhost:6002/` for chat, metrics, service playgrounds, Home Assistant state, and live logs.
3. **MCP tool mounts** — `/mcp/<name>`, MCP Streamable HTTP endpoints served by the `mcp-tools` service (port 6010 on the host IP; also proxied by the gateway). Consumed by the agent's own MCP client and by external MCP clients holding a mount's bearer token. See [MCP tool mounts (Streamable HTTP)](#mcp-tool-mounts-streamable-http).

## Authentication

`LLM_API_KEY` (configured in `.env`) is used internally by the agent when it calls vLLM. The gateway does **not** enforce it on external callers of the agent-, TTS-, or STT-backed `/v1` paths (`/v1/chat/completions` → agent, `/v1/audio/speech` → TTS, `/v1/audio/transcriptions` → STT). Those handlers ignore the `Authorization` header entirely — the agent's `chat_completions` handler performs no Bearer validation. The key is only relevant for the vLLM-direct routes that nginx proxies straight through (`/v1/models` and the two direct completion routes under `/v2/`):

```bash
LLM_API_KEY="your_secret_key"
curl -H "Authorization: Bearer your_secret_key" http://localhost/v1/models
```

Keep the dashboard, chat, push registration, uploads and port 6002 on a trusted network. Pairing adds authorization to specific routes. It leaves those legacy surfaces accessible. Use the trusted HTTPS gateway for the [paired companion API](#paired-companion-api) and [mobile image jobs](#mobile-image-jobs). Device credentials, job grants and MCP tokens have different uses.

For `/mcp/<name>` tool mounts, every request must carry `Authorization: Bearer <token>` matching that module's `MCP_TOKEN_<NAME>` env var, and a wrong or missing token gets a 401. See [MCP tool mounts (Streamable HTTP)](#mcp-tool-mounts-streamable-http).

The [browser origin allowlist](configuration.md#browser-origin-allowlist-agent_cors_origins)
controls cross-origin browser access. WebSockets reject mismatched origins
with code 1008. Native clients can connect without an Origin header.
Individual routes still enforce their own requirements, including the
dashboard origin checks for private reminder changes and [Permissions](#dashboard-permissions).

## Chat Completions API

### POST /v1/chat/completions

OpenAI-compatible chat completions endpoint for conversational AI. **Stateless**: each request builds an ephemeral orchestrator for the one call, runs the agent loop, and discards it. The endpoint never touches the session pool, the conversation-history DB, or the `turn_metrics` table. Callers must supply their full message history in the request body — the server remembers nothing between calls. For a pool-backed, history-tracked chat surface, use `/api/chat` or `/ws/chat` instead.

**Endpoint**: `POST http://localhost/v1/chat/completions`

#### Request Headers
```
Content-Type: application/json
Authorization: Bearer your_api_key
```

#### Request Body
```json
{
  "model": "meta-models/Muse-Glimmer-1.5-30B",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful AI assistant."
    },
    {
      "role": "user", 
      "content": "Hello! How are you today?"
    }
  ],
  "temperature": 0.7,
  "max_tokens": 1024,
  "stream": false
}
```

#### Request Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model` | string | No | Detected | The agent accepts legacy values. Replies and SSE chunks always report the local model ID. |
| `messages` | array | Yes | - | Array of message objects |
| `temperature` | number | No | 0 | Randomness (0.0-2.0) |
| `max_tokens` | number | No | — | Accepted for OpenAI compatibility but not forwarded; the agent loop uses the server-side `LLM_MAX_TOKENS` budget (default 4096) |
| `stream` | boolean | No | false | Enable streaming responses |

#### Message Object
```json
{
  "role": "user|assistant|system",
  "content": "Message content"
}
```

#### Response
```json
{
  "id": "chatcmpl-7QyqpwdfhqwajicIEznoc6Q47XAyW",
  "object": "chat.completion",
  "created": 1677652288,
  "model": "meta-models/Muse-Glimmer-1.5-30B",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "Hello! I'm doing well, thank you for asking. How can I help you today?"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 56,
    "completion_tokens": 31,
    "total_tokens": 87
  }
}
```

> **Note:** On this stateless endpoint the `usage` counts are approximate placeholders derived from Python character/string lengths (`prompt_tokens = len(str(messages))`, `completion_tokens = len(response_content)`), **not** real tokenization. Do not rely on them for billing or limits.

#### Tool Calling

HavenCore supports tool calling for external integrations:

```json
{
  "model": "meta-models/Muse-Glimmer-1.5-30B",
  "messages": [
    {
      "role": "user",
      "content": "What's the weather like in San Francisco?"
    }
  ],
  "tools": [
    {
      "type": "function",
      "function": {
        "name": "get_weather_forecast",
        "description": "Get weather forecast for a location",
        "parameters": {
          "type": "object",
          "properties": {
            "location": {
              "type": "string",
              "description": "City name or coordinates"
            }
          },
          "required": ["location"]
        }
      }
    }
  ]
}
```

#### Available Tools

Tools are grouped into MCP servers. Each server has its own reference
doc with the full tool list, arguments, config, and troubleshooting.

- **Home Assistant** — 20 tools (domain state / services, light & climate
  helpers, scenes, scripts, automations, notifications, areas, presence,
  timers, Jinja templates, history, calendar (read + create), media
  transport). See
  [MCP Home Assistant](services/agent/tools/home-assistant.md).
- **Plex** — library search + cloud-relay playback
  (`plex_search`, `plex_list_recent`, `plex_list_on_deck`,
  `plex_list_clients`, `plex_play`). See
  [MCP Plex](services/agent/tools/plex.md) and [Media Control](integrations/media-control.md).
- **Music Assistant** — audio-only playback router for speakers,
  Chromecasts, and Google Homes. See
  [MCP Music Assistant](services/agent/tools/music-assistant.md).
- **General Tools** — `get_weather_forecast`, `brave_search`,
  `fetch_webpage`, `search_wikipedia`, `wolfram_alpha`, `generate_image`,
  `send_signal_message`, `query_multimodal_api`.
  See [MCP General](services/agent/tools/general.md).
- **Qdrant** — semantic memory (`create_memory`, `search_memories`,
  `delete_memory`). See
  [MCP Qdrant](services/agent/tools/qdrant.md).
- **MQTT / Cameras** — `get_camera_snapshots`. See [MCP MQTT](services/agent/tools/mqtt.md).
- **Device Actions** — `set_alarm` on the user's phone (intent-fire); plus the camera round-trip family `take_photo`, `identify_object_in_photo`, `read_text_from_image`, `who_is_in_view`. All five dispatch to the companion app via the `device_action` `/ws/chat` event; the camera tools additionally round-trip a JPEG through `/api/companion/upload`. The vision-chained variants chain to the vision pipeline server-side; `who_is_in_view` POSTs the JPEG to face-recognition's `/api/identify` for identity matching. See [MCP Device Actions](services/agent/tools/device-action.md).
- **Face recognition** — `face_who_is_at`, `face_recent_visitors`,
  `face_list_known_people`, `face_enroll_person`, `face_set_access_level`.
  See [MCP Face](services/agent/tools/face.md).
- **GitHub self-inspection** — `github_search_code`, `github_read_file`,
  `github_list_dir`, `github_pull_latest`, `github_list_issues`,
  `github_get_issue`, `github_create_issue`. See
  [MCP GitHub](services/agent/tools/github.md).
- **Vision** — `describe_image`, `describe_camera_snapshot`,
  `compare_snapshots`, `identify_object`, `read_text_in_image`. See
  [MCP Vision](services/agent/tools/vision.md).
- **Reminders** — `schedule_reminder`, `list_reminders`,
  `cancel_reminder`. See [MCP Reminders](services/agent/tools/reminder.md).

This is a highlight, not the authoritative set — query `GET /api/tools`
for the full registry (11 MCP modules, 69 tools).

#### Example Request
```bash
curl -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_api_key" \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B",
    "messages": [
      {"role": "user", "content": "Turn on the living room lights"}
    ]
  }'
```

## Audio APIs

### Speech Synthesis (Text-to-Speech)

#### POST /v1/audio/speech

Convert text to spoken audio. The active engine is selected by `TTS_PROVIDER`
— **Kokoro** (default: small, fast, fixed model voices) or **Chatterbox-Turbo**
(opt-in: expressive, zero-shot cloning, paralinguistic tags). See
[Text-to-Speech](services/text-to-speech/README.md). The agent's
`/api/tts/speak` proxy and the external nginx-fronted `/v1/audio/speech`
endpoint both reach whichever engine is active (shared `text-to-speech` alias).

**Streaming alternative**: `POST /api/tts/speak/stream` returns an NDJSON
stream of per-sentence `audio` + `visemes` events instead of a single audio
blob. Under Chatterbox first audio reaches the client in ~1 s (vs ~5 s buffered
for a 3-sentence reply) and the viseme timeline rides the response body so
there's no header-size ceiling. Kokoro has no upstream streaming, so the agent
transparently returns the **same NDJSON shape as a single buffered chunk** —
clients need no special-casing. See the entry in the
[dashboard REST table](#rest-api) and
[Text-to-Speech → Streaming](services/text-to-speech/README.md#streaming-post-v1audiospeechstream)
for the event schema.

**Endpoint**: `POST http://localhost/v1/audio/speech`

#### Request Body
```json
{
  "input": "Hello, this is a test of the text to speech system.",
  "model": "tts-1",
  "voice": "alloy",
  "response_format": "mp3",
  "speed": 1.0
}
```

#### Request Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `input` | string | Yes | - | Text to convert to speech |
| `model` | string | No | "tts-1" | TTS model (any value accepted) |
| `voice` | string | No | engine default | Chatterbox: a voice-registry clip name (`Olivia`, `Cora`, `Adrian`, … bundled or uploaded clone). Kokoro: a fixed model-voice name (`af_heart`, `am_adam`, …). Either engine also accepts an OpenAI alias (`alloy`, `echo`, `fable`, `onyx`, `nova`, `shimmer`). |
| `response_format` | string | No | "mp3" | Audio format (mp3, wav, opus, aac, flac, pcm) |
| `speed` | number | No | 1.0 | Honored by Kokoro; accepted but ignored by Chatterbox-Turbo (no speed knob). |

**Voice resolution**: Known voice names pass through. OpenAI aliases resolve to the configured default. Unknown names fall back to the engine default with a warning log. A runtime-override default voice persisted in `agent_state.tts_default_voice` (set via `POST /api/tts/voices/default`) takes precedence over the engine's configured default (`CHATTERBOX_VOICE` / `TTS_VOICE`). `GET /v1/voices` returns the accepted catalog.

**Output format**: `wav`, `flac`, `ogg`, `opus`, `pcm` encode directly. `mp3` and `aac` fall back to WAV in both engines (libsndfile can't encode them without extra codec libs). Content-Type reflects the actual bytes.

#### Response
Returns raw audio binary data with appropriate Content-Type header.

**Optional response header**: `X-Visemes: <base64 JSON>` carries a
Rhubarb Lip Sync viseme timeline (Preston-Blair 9-shape phonemes)
aligned to the audio body, for avatar lip-sync. Decoded JSON shape:
`{"metadata":{"duration":<sec>}, "mouthCues":[{"start":<sec>,"end":<sec>,"value":"X|A..H"}, ...]}`.
Soft dependency — if the `rhubarb` binary is missing or errors, the
header is omitted and the audio body is unchanged. The agent's
`/api/tts/speak` proxy (below) forwards this header unchanged. See
`docs/services/text-to-speech/README.md` for the full contract and a
curl smoke test.

#### Example Request
```bash
curl -X POST http://localhost/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "input": "Hello, HavenCore is working perfectly!",
    "model": "tts-1",
    "voice": "alloy"
  }' \
  --output speech.wav
```

### Speech Recognition (Speech-to-Text)

#### POST /v1/audio/transcriptions

Transcribe audio to text using Whisper models.

**Endpoint**: `POST http://localhost/v1/audio/transcriptions`

#### Request Format
Multipart form data with audio file:

```bash
curl -X POST http://localhost/v1/audio/transcriptions \
  -H "Content-Type: multipart/form-data" \
  -F "file=@audio.wav" \
  -F "model=whisper-1" \
  -F "language=en"
```

#### Request Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `file` | file | Yes | - | Audio file to transcribe |
| `model` | string | No | "whisper-1" | Model identifier |
| `language` | string | No | auto | Language code (en, es, fr, etc.) |
| `prompt` | string | No | - | Optional prompt to guide transcription |
| `response_format` | string | No | "json" | Response format (json, text, srt, vtt) |
| `temperature` | number | No | 0 | Sampling temperature |

#### Supported Audio Formats
- WAV
- MP3
- MP4
- MPEG
- MPGA
- M4A
- WEBM

#### Response
```json
{
  "text": "Hello, this is a transcription of the audio file."
}
```

## Model Management API

### GET /v1/models

List available models in the system.

**Endpoint**: `GET http://localhost/v1/models`

#### Response

Through the gateway, nginx routes `/v1/models` straight to vLLM, so the response enumerates only vLLM's single served chat model (named `meta-models/Muse-Glimmer-1.5-30B` per the compose config) with vLLM's own `owned_by` string. It does **not** enumerate the STT or TTS services — those are separate hosts and are not represented here.

```json
{
  "object": "list",
  "data": [
    {
      "id": "meta-models/Muse-Glimmer-1.5-30B",
      "object": "model",
      "created": 1677610602,
      "owned_by": "vllm"
    }
  ]
}
```

The agent on port 6002 lists the same detected ID with `owned_by: "selene-agent"`. Direct vLLM requests on port 8000 must use the served ID.
The gateway forwards `POST /v2/chat/completions` and `POST /v2/completions`
to the corresponding vLLM `/v1` paths. These routes bypass the agent,
require the same real ID and use the backend’s authentication settings.

## System Management APIs

### Health Check Endpoints

#### GET /health
Gateway liveness check. Returns a plain-text `200` — not JSON, and not a per-service aggregate.

```bash
curl http://localhost/health
```

**Response** (`Content-Type: text/plain`):
```
AI Gateway healthy
```

For a JSON health payload, hit the agent's own `/health` on port 6002. It has no top-level `services` map either; its real shape is:
```json
{
  "status": "healthy",
  "agent": "selene",
  "autonomy": { ... },
  "memory_stats": { ... }
}
```

#### Individual Service Health Checks

| Service | Endpoint | Description |
|---------|----------|-------------|
| Agent | `GET http://localhost:6002/health` | Agent service status |
| TTS | `GET http://localhost/api/tts/health` | Agent proxy for the active engine. Direct host ports are 6015 for Kokoro and 6005 for Chatterbox. |
| STT | `GET http://localhost:6001/health` | Speech-to-text service |
| LLM | `GET http://localhost:8000/health` | LLM backend status |

### Satellite OTA firmware

Static blobs served straight from disk by nginx (not the agent), on the
same gateway as the rest of the API. Both HTTP and HTTPS serve these files without a login. Keep them on the LAN. In the current flow,
the satellite firmware's "Pull" button GETs `satellite.bin` and streams
it into `esp_https_ota`.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET` | `/firmware/satellite.bin` | Whole-file firmware image (`application/octet-stream`). Whole-file GETs only — no range support needed. |
| `GET` | `/firmware/satellite.json` | Optional version sidecar (`application/json`): `{"version", "size", "sha256"}`. Satellite ignores this today; reserved for future version-skip logic. |

Bare `/firmware/` returns 403 (autoindex disabled). Upload path and the
build-host scp/rsync recommendation are documented in
[`services/nginx/README.md`](services/nginx/README.md#satellite-ota-firmware-firmware).

### MCP Management APIs

#### GET /mcp/status
Get status of MCP (Model Context Protocol) connections.

**Endpoint**: `GET http://localhost:6002/api/mcp/status` (the bare `/mcp/status` is a legacy alias for the same handler — on port 6002 only, since the gateway routes `/mcp/` to the `mcp-tools` service)

#### Response
```json
{
  "configured_servers": ["general_tools", "mcp_server_qdrant", "homeassistant", "..."],
  "connected_servers": ["general_tools", "mcp_server_qdrant", "homeassistant", "..."],
  "disconnected_servers": {},
  "reconnecting_servers": [],
  "failed_servers": {},
  "total_mcp_tools": 69,
  "tools_by_server": {
    "homeassistant": 20,
    "general_tools": 8
  }
}
```

`connected_servers` reflects real transport health. If an MCP server's transport
dies mid-uptime (OOM kill, crash), the server drops out of `connected_servers`
and appears in `disconnected_servers` (name → failure reason) while a bounded
reconnect runs — `reconnecting_servers` lists the in-flight attempts. After
`MCP_RECONNECT_MAX_ATTEMPTS` failed tries the server moves to `failed_servers`;
a later tool call can re-arm one fresh reconnect cycle once
`MCP_RECONNECT_REARM_COOLDOWN_SECONDS` has elapsed.

### MCP tool mounts (Streamable HTTP)

The [`mcp-tools` service](services/mcp-tools/README.md) serves the
agent's 11 tool modules as MCP Streamable HTTP endpoints, one mount per
module:

```
/mcp/general_tools    /mcp/mcp_server_qdrant   /mcp/homeassistant
/mcp/mqtt             /mcp/plex                /mcp/music_assistant
/mcp/github           /mcp/face                /mcp/vision
/mcp/reminder         /mcp/device_action
```

Two ways in:

- **Through the gateway** — `http://<host>/mcp/<name>` (nginx proxies
  `/mcp/` with buffering off and long read timeouts for the SSE
  streams).
- **Direct** — `http://<HOST_IP_ADDRESS>:6010/mcp/<name>` (the port is
  published on the host IP only).

**Auth**: every mount requires `Authorization: Bearer <token>`, the
value of that module's `MCP_TOKEN_<NAME>` env var. Wrong or missing →
401. Each mount uses its own token independently of Android credentials.

**Protocol**: standard MCP Streamable HTTP — JSON-RPC over POST with
`Accept: application/json, text/event-stream`, responses delivered as
SSE events, stateful sessions keyed by the `Mcp-Session-Id` response
header (echo it on subsequent requests). A `421` means the Host header
failed the DNS-rebinding allowlist — add the hostname to
`MCP_HTTP_ALLOWED_HOSTS`. A `403` "Invalid Origin header" means the
Origin failed it — browser-extension clients (e.g. Island's connector,
`chrome-extension://…`) need their full origin in
`MCP_HTTP_ALLOWED_ORIGINS`.

**External MCP clients** (custom connectors, IDE integrations): point
the client's connector at the mount URL and supply the module's bearer
token — no other configuration is needed. Example for a connector UI:
URL `https://<host>/mcp/homeassistant`, auth "Bearer token" with the
value of `MCP_TOKEN_HOMEASSISTANT`.

`GET http://<HOST_IP_ADDRESS>:6010/health` (direct port only, no auth)
reports which modules mounted and which failed:

```json
{"status": "ok", "mounted": ["face", "general_tools", "..."], "failed": {}}
```

## Agent Dashboard APIs

The agent service at `http://localhost:6002` serves both the SvelteKit dashboard SPA and a set of JSON/WebSocket endpoints under `/api/*` and `/ws/*`. Full endpoint detail lives in [`services/agent/README.md`](services/agent/README.md); this section is a quick reference.

### REST (`/api/*`)

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/chat` | One-shot message with tool event log. Accepts `X-Session-Id` request header (optional); echoes the active `X-Session-Id` response header. Accepts `X-Idle-Timeout: <seconds>` (optional) to set the per-session idle window for summarize-and-reset; value is clamped to `[CONVERSATION_TIMEOUT_MIN, CONVERSATION_TIMEOUT_MAX]` and bad values are log-and-ignored. The sentinel `-1` means "never auto-summarize" and bypasses the clamp — used by the dashboard on every WS open. Accepts `X-Device-Name` (optional, e.g. `Kitchen Speaker`) — a human-readable label for the satellite/client driving the session; persists with every flush and rides each `turn_metrics` row. Trimmed, ASCII control chars stripped, capped at 64 chars; empty/whitespace values are no-ops (won't clobber a previously set name). |
| `GET`  | `/api/status` | Agent, MCP, DB, vLLM health. Includes `agent.sessions` = `{active_sessions, max_size, sweep_running}` for the session pool. |
| `GET`  | `/api/tools` | Registered tools grouped by MCP server |
| `GET`  | `/api/conversations` | Paginated conversation history. Each row carries its primary-key `id` (addresses a specific stored flush) alongside `session_id`, `created_at`, `message_count`, and `metadata` (which includes a `device_name` key — the label of the device that wrote that flush, captured per-flush so renames are preserved historically). |
| `GET`  | `/api/conversations/{session_id}` | Stored conversation snapshots for a session. Without query args, returns every flush for that `session_id` newest-first. With `?id=<flush_id>` (the `id` from a list row), returns only that single flush; mismatched `session_id`/`id` pairs 404. Each returned record includes its `id`, `messages`, `created_at`, and `metadata`. |
| `POST` | `/api/conversations/{session_id}/resume` | Hydrate a stored session into the live pool. Returns `{session_id, resumed, message_count, messages}` where `messages` is the post-hydrate orchestrator buffer with the leading base system prompt filtered out (any `[Prior conversation summary]` system message is preserved). The dashboard's "Resume" button on `/history` consumes this payload directly to pre-populate the chat transcript before navigating to `/chat`, so the user lands on what the model will actually see on the next turn. |
| `DELETE` | `/api/conversations/{session_id}?id=<flush_id>` | Delete a single stored flush row. The `id` query parameter is required and the `(session_id, id)` pair must match — a mismatched pair 404s. Returns `{"deleted": 1}` on success. Granularity is per-flush because `/history` lists one row per flush; bulk session deletion is not exposed. If the session is currently live in the pool, the in-memory orchestrator is untouched — the next flush will create a new row. The dashboard's `/history` page exposes this via a per-row delete button (with a browser-native confirm prompt). |
| `DELETE` | `/api/conversations` | Delete every stored conversation flush. Irreversible. Returns `{"deleted": N}`; a no-op against an already-empty table is a 200 with `deleted: 0`. Live pool sessions are untouched — their next flush creates fresh rows. The dashboard exposes this through a "Delete all" button at the top of `/history`, gated by an explicit confirmation prompt. |
| `GET`  | `/api/ha/entities` | HA entities (optionally `?domain=light`) |
| `GET`  | `/api/ha/entities/summary` | Entity counts per domain |
| `GET`  | `/api/ha/automations` | HA automations |
| `GET`  | `/api/ha/scenes` | HA scenes |
| `GET`  | `/api/metrics/turns` | Recent per-turn timings. Each turn row carries `device_name` (string or `null`) — denormalized from the orchestrator at write time so the dashboard can label rows by room/device without joining `conversation_histories`. Rows also carry `cache_read_tokens` and `cache_creation_tokens` (Anthropic prompt-cache counters summed across the turn's LLM calls; `0` for vLLM turns and legacy rows). |
| `GET`  | `/api/metrics/summary` | Daily aggregates, p95. Also exposes `cache_read_total` / `cache_create_total` (sums of the per-turn cache counters over the window) and a derived `cache_hit_rate = read / (read + create)`, guarded against zero. |
| `GET`  | `/api/metrics/top-tools` | Tool invocation counts + avg latency |
| `POST` | `/api/tts/speak` | Synthesize speech (returns audio binary) via the active TTS engine (Kokoro or Chatterbox-Turbo). When `voice` is omitted in the body the agent applies the runtime-override default (see `POST /api/tts/voices/default`) before forwarding upstream. Also forwards the upstream `X-Visemes` response header (base64-JSON Rhubarb viseme timeline) for client-side avatar lip-sync. See `/v1/audio/speech` above for the contract. The agent's aiohttp client to the upstream uses `max_field_size=65536` (vs the 8190-byte default) so the `X-Visemes` header doesn't overflow on long utterances. |
| `POST` | `/api/tts/speak/stream` | NDJSON streaming synthesis. Same request body as `/api/tts/speak` (`text`, `voice`, `format`, `speed`, `force_voice`), with the same runtime-override voice resolution. Response is `application/x-ndjson`: one JSON event per line, ending with `done` (or `error`). Audio chunks are base64-encoded self-contained WAV files keyed by `seq` and `offset_ms`; visemes ship inline as JSON cue arrays instead of an HTTP header. Under `TTS_PROVIDER=chatterbox` events are per-sentence; under Kokoro (no upstream streaming) the agent emits the same schema as a single buffered chunk. See [Text-to-Speech → Streaming](services/text-to-speech/README.md#streaming-post-v1audiospeechstream) for the full event schema and rationale. |
| `GET`  | `/api/tts/voices` | Voice catalog + dashboard metadata. Returns `{voices, formats, default, default_override, user_voices, bundled_voices, fallback, capabilities}`. A true `fallback` marks a synthetic list. `capabilities` reports `provider`, `speed`, `streaming`, `cloning` and `preview_formats`. Each entry in `voices` carries `{id, label, kind: "user"\|"bundled", deletable}`. `default_override` is the persisted runtime default (or `null`). |
| `POST` | `/api/tts/voices/upload` | Multipart upload of a reference clip to clone. **Chatterbox-only — returns 501 under `TTS_PROVIDER=kokoro`** (Kokoro has fixed model voices). Form fields: `name` (1-40 chars, `[A-Za-z0-9_-]`) and `file` (WAV/FLAC/OGG, 3-120 s, 10-30 s recommended). Saved under the TTS service's `/app/voices/` (volume-mounted, persisted). Returns `{name, path, duration_sec, original_sample_rate, stored_sample_rate}`. |
| `DELETE` | `/api/tts/voices/{name}` | Delete an uploaded clone. **Chatterbox-only — 501 under Kokoro.** Bundled voices 403. If the deleted voice was the runtime-override default, the override is cleared automatically. |
| `POST` | `/api/tts/voices/default` | Set or clear the runtime-override default voice. Body `{"voice": "<name>"}` to set, `{"voice": null}` to clear. Override is persisted in `agent_state.tts_default_voice` and applied by both `/api/tts/speak` and the autonomy speaker channel. Single source of truth for the assistant's voice across chat, autonomy announcements, companion app, and satellites. |
| `POST` | `/api/stt/transcribe` | Multipart transcription proxy |
| `POST` | `/api/vision/ask` | Multipart `file` (image OR short video) + `prompt` to the vision-capable vLLM at `VISION_API_BASE` (the multimodal chat model by default). MIME branches the upload to an `image_url` vs `video_url` chat-completion content part; unknown MIME → 415. The legacy `image` field name is still accepted. Returns `{response, latency_ms, usage, model, media_type}`. Used by the dashboard playground. nginx cap on `/api/` is 100 MB. |
| `POST` | `/api/vision/ask_url` | JSON `{text, image_url, max_tokens?, temperature?}` for image-URL inputs (the vision service fetches the URL itself). Used by the `query_multimodal_api` MCP tool — single chokepoint for logging/metrics. Returns `{response, latency_ms, usage, model}`. Image-only by design; for video, the multipart `/api/vision/ask` endpoint or the `mcp_vision_tools` server are the right entry points. |
| `POST` | `/api/comfy/enhance` | [Preview a rewrite](#image-options-and-prompt-enhancement) using local vLLM. Returns an editable `prompt`. |
| `POST` | `/api/comfy/generate` | Queue Qwen-Image 2.1 with `prompt` and optional [`aspect_ratio`](#image-options-and-prompt-enhancement), `seed` and `steps`. Omit `workflow` or use `default` or `qwen_image_2.1`. Other names return 422. Returns a locally minted `job_id`. |
| `GET`  | `/api/comfy/status/{job_id}` | Poll generation status. Completed images are fetched as static files from the `/outputs/{filename}` URL returned in the status payload |
| `GET`  | `/api/{tts,stt,vision,comfy}/health` | Per-service health proxies |
| `GET` | `/api/autonomy/reminders` | Trusted dashboard summaries of private occurrences with timing and status |
| `POST` | `/api/autonomy/reminders/{task_id}` | [Done or Snooze](companion-pairing.md#done-and-snooze-hc-05) from the dashboard. Requires an accepted browser origin and rejects Authorization headers |
| `GET`  | `/api/autonomy/status` | Autonomy engine state (running/paused, last dispatch, next-due) |
| `POST` | `/api/autonomy/pause` | Runtime kill switch — stop dispatch without restart |
| `POST` | `/api/autonomy/resume` | Clear runtime kill switch |
| `GET`  | `/api/autonomy/items` | List agenda items (scheduled autonomous behaviors) |
| `GET`  | `/api/autonomy/runs` | Recent run history; `?include_messages=1` for full traces |
| `POST` | `/api/autonomy/trigger/{id}` | Fire an agenda item immediately (bypasses schedule + rate limit) |
| `GET`  | `/api/memory/stats` | Per-tier counts (L2/L3/L4), pending proposals, estimated L4 prompt tokens |
| `GET`  | `/api/memory/l4` | List approved L4 entries (persistent context injected into every prompt) |
| `POST` | `/api/memory/l4` | Create an L4 entry directly (`{text, importance, tags}`) |
| `PATCH`| `/api/memory/l4/{id}` | Update an L4 entry's text, importance, or tags |
| `DELETE`| `/api/memory/l4/{id}` | Demote an L4 entry to L3 (the underlying memory is preserved) |
| `GET`  | `/api/memory/l4/proposals` | L3 entries flagged `pending_l4_approval` by the nightly job |
| `POST` | `/api/memory/l4/proposals/{id}/approve` | Promote a proposal to L4 |
| `POST` | `/api/memory/l4/proposals/{id}/reject` | Clear the pending flag, leave entry at L3 |
| `GET`  | `/api/memory/l2?limit=&offset=` | Browse L2 episodic entries with paging |
| `DELETE`| `/api/memory/l2/{id}` | Hard-delete an L2 entry |
| `GET`  | `/api/memory/l3?limit=&offset=` | Browse consolidated L3 summaries with paging |
| `GET`  | `/api/memory/l3/{id}/sources` | Resolve an L3 entry's sources — returns `source_texts` from the payload when present (post-absorption), falls back to `retrieve(source_ids)` for legacy L3s |
| `DELETE`| `/api/memory/l3/{id}` | Hard-delete an L3 entry |
| `POST` | `/api/memory/search` | Semantic search across selected tiers (`{q, tiers:[L2,L3,L4], limit}`) |
| `POST` | `/api/memory/admin/purge` | Hygiene delete: body `{tier: "L2"\|"L3"\|"all", source: "<tag>"}` or `{ids: [...]}`. Requires `source` or `ids` to avoid wildcard wipes. Returns `{deleted_ids, count}` |
| `GET`  | `/api/memory/runs?limit=` | History of `memory_review` consolidation runs |
| `POST` | `/api/memory/runs/trigger` | Run the consolidation pipeline now (delegates to autonomy engine) |
| `GET`  | `/api/agent/phase` | Current operational phase: `{phase: "learning"\|"operating", since: "<iso>"}` |
| `POST` | `/api/agent/phase` | Set the phase (body `{phase}`); refreshes active sessions' system prompts on return |
| `GET`  | `/api/system/llm-provider` | Active LLM provider: `{provider: "vllm"\|"anthropic"\|"openai", model, valid: [...], since}` |
| `POST` | `/api/system/llm-provider` | Switch provider (body `{provider}`); hot-swaps `app.state.provider`. `/v1/chat/completions` stays pinned to vLLM regardless |

### Face recognition (agent proxy)

The agent's `/api/face/*` is a thin pass-through to the
[face-recognition service](services/face-recognition/README.md) at
`FACE_REC_API_BASE` (default `http://face-recognition:6006`). The proxy
preserves shapes and status codes on the mirrored routes (agent
`/api/face/*` ↔ face-recognition `/api/*`). The SvelteKit `/people` UI uses it.
[Guided enrollment](#guided-enrollment) adds a validated projection and
checks saved results against the shared database.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET`  | `/api/face/people` | List enrolled people with `image_count` |
| `POST` | `/api/face/people` | Create — `{name, access_level?, notes?}` |
| `GET`  | `/api/face/people/{id}` | Detail with the image gallery |
| `GET`, `POST` | `/api/face/people/{id}/gallery/v1` | [Coverage, suggestions and guided enrollment](#guided-enrollment) |
| `PATCH`| `/api/face/people/{id}` | Partial update of `access_level` and/or `notes` |
| `DELETE`| `/api/face/people/{id}` | Cascade delete (rows + files + Qdrant points) |
| `POST` | `/api/face/people/{id}/images` | Multipart upload with optional `hat` flag. Requires one clear face or returns 422. Identical photo returns 409. |
| `POST` | `/api/face/people/{id}/enroll-from-camera` | HA burst with `{camera, is_primary?, hat?}`. Requires one consistent subject or returns 422. Identical photo returns 409. |
| `DELETE`| `/api/face/people/{id}/images/{img_id}` | Withdraw the image and dependent automatic references. A primary in the set blocks removal with 409. |
| `POST` | `/api/face/people/{id}/images/{img_id}/set-primary` | Atomic primary swap |
| `GET`  | `/api/face/face_images/{id}/bytes` | Stream a face_image JPEG |
| `GET`  | `/api/face/detections` | Full activity by default. Supports `camera`, `person_id`, `since_seconds_ago`, `review_state`, `unknowns_only` for reviews, `visitors_only` for sightings and `limit` (1–200). |
| `GET`  | `/api/face/detections/{id}/snapshot` | Stream a detection snapshot JPEG |
| `GET`, `POST` | `/api/face/detections/{id}/review/v2` | [Selected crop, actions and receipts](services/face-recognition/README.md#versioned-detection-review). Label and correction never enroll a face. |
| `POST` | `/api/face/detections/{id}/confirm` | Legacy confirmation may enroll a reference. Body `{person_id}` or `{name}` (exactly one). Check `embedding_contributed` separately from the saved label. |
| `POST` | `/api/face/detections/{id}/reject` | Marks `rejected` so it leaves Needs review and remains in Face events |
| `GET` | `/api/face/detections?grouped=true&unknowns_only=true&limit=100` | [Best available face per unresolved subject](services/face-recognition/README.md#grouped-reviews), independently of Face events filters. |
| `GET`, `POST` | `/api/face/detections/{id}/related/v1` | Short-lived suggestion preview, selected labels or dismissals and undo. |
| `POST` | `/api/face/detections/cleanup/v1`, `/api/face/detections/cleanup/v1/apply` | Preview by scope and optional exact camera. Only the dashboard can apply the unchanged preview. Replaces unpreviewed bulk deletion. |
| `POST` | `/api/face/admin/rescan-unknowns/preview` | Start a dry run across all cameras. Returns `job_id`, `status` and `dry_run`. |
| `GET` | `/api/face/admin/rescan-unknowns` | Recover the latest rescan as `{job}` or `{job: null}`. |
| `GET` | `/api/face/admin/jobs/{id}` | Poll a rescan or rebuild. [Rescan progress](services/face-recognition/README.md#managing-the-review-queue) includes the fixed total, cursor, high-water mark, result counts and error samples. |
| `POST` | `/api/face/admin/jobs/{id}/cancel` | Request a stop. Poll until cancelled or complete. |
| `POST` | `/api/face/admin/jobs/{id}/resume` | Continue the latest stopped or failed rescan with its original ID and mode. |
| `POST` | `/api/face/admin/jobs/{id}/apply` | Start a new job to recheck the completed preview's proposed matches and confirm those still valid. No gallery changes. |
| `POST` | `/api/face/admin/rescan-unknowns` | Legacy direct run. Without `dry_run=true` this **writes** matches and may add gallery references. Use the dedicated preview route for safe version skew. |
| `GET`  | `/api/face/cameras` | Discovery (HA person-sensor → camera entity mapping) |
| `GET`  | `/api/face/health` | Upstream `/health` (model providers, db, qdrant, mqtt, retention) |

The dashboard and phone use v2 for interactive review. Each write needs
a fresh preview, the expected revision and its own request UUID. The
clients verify the action, identity and reference change in the receipt.
Within v2 only `add_reference` adds a gallery photo. The legacy confirm route may
train immediately and must never substitute for a v2 label.

Dashboard gallery requests, detection writes, v2 previews and maintenance jobs require
trusted LAN access. The proxy rejects
cross-site browser requests and Authorization headers. No paired grant
permits rescans. A 409 indicates an active job or an invalid transition.
After an uncertain reply, read status before considering another write.

Both dashboard and paired detection history include [capture outcomes](services/face-recognition/README.md#detection-outcomes-and-review-eligibility),
`quality_reason`, `snapshot_available` and `review_eligible`. The current
person and review state can change after capture. The dashboard returns
409 for closed reviews or an unverifiable subject and 410 for unavailable
photos, including a changed JPEG. [Ambiguous recognition](services/face-recognition/README.md#matching-one-subject)
stays in Face events with outcome `uncertain`. Paired reviews
require a separate [phone grant](companion-pairing.md#private-images-and-review)
and report stale evidence as 409 on the legacy route. V2 distinguishes
unavailable photos with 410. Legacy receipt fields are unchanged.
With [camera quality profiles](services/face-recognition/README.md#camera-quality-profiles),
`quality_reason` can identify a failed check. An unmatched face below
the review floor has `review_eligible=false`. A confirmation below the
learning floor saves the label with `embedding_contributed=false`.

Other operator endpoints — `POST /api/admin/retention/sweep`, `POST
/api/admin/rebuild-embeddings`, `GET /api/admin/jobs?limit=` — are
intentionally **not** proxied (not part of the dashboard surface). Hit
them directly on port 6006. See
[Face Recognition Service](services/face-recognition/README.md#admin--operator)
for shapes.

### Guided enrollment

Use `/api/face/people/{id}/gallery/v1` on the trusted dashboard or
`/api/companion/pairing/people/{id}/gallery/v1` on a paired HTTPS phone.
Never send credentials to the dashboard. Responses are private and
uncached. No display access. No new enrollment or identity scopes.

**GET** returns [gallery evidence](services/face-recognition/README.md#gallery-coverage-and-suggestions)
plus `can_review` and `capture_cameras`. People read includes historical
sources for the household. Suggestions require review. The phone list
contains exact HA still grants only with review and `people_enroll`.
The dashboard instead discovers cameras via `GET /api/face/cameras`.

**POST** accepts one JSON action. For guided samples include a fresh
client UUID `sample_id` on capture and repeat it and the exact `camera`
on each subsequent action. A sample belongs to one profile and one
pairing or the dashboard. [Storage and expiry](services/face-recognition/README.md#guided-enrollment)
are enforced in the face service.

| Action | Additional input | Result |
|---|---|---|
| `capture` | Boolean `hat` | One HA still. Returns a base64 `crop_jpeg` up to 512 px per side, `conditions`, opaque single-use `proof` and `ttl_seconds` up to 60. |
| `discard` | None | Release the pending sample, including a capture still being processed. |
| `save_reference` | Preview `proof` after explicit consent | Save the reviewed frame and return a new `reference_id`. |
| `skip` | Suggestion `detection_id` and `expected_revision` | Remove this suggestion only. Return `action`, `person_id` and `detection_id`. |
| `approve` | Suggestion `detection_id` and nested v2 `command` | Check a current proposal, apply only `add_reference` for the route profile and return the verified v2 receipt. |

Sample responses echo `action`, `person_id`, `sample_id` and `camera`.
Check these before displaying a crop or accepting a receipt. Suggestions
need a fresh [v2 preview](services/face-recognition/README.md#versioned-detection-review)
matching the event, revision, profile and review state. Use its evidence
ID and a new request UUID. Skipping and approving require review. All
sample actions additionally require guided enrollment and that exact
camera on phones. Refresh after denial, conflict, expiry or an uncertain
result. Never retry a write automatically.

### Private camera visits

The opt-in [shadow service](../services/camera/README.md#shadow-service)
listens on port 6070 on its private Compose network. The gateway, dashboard
and paired APIs expose none of these routes. Requests require exactly one
`Authorization: Bearer <token>` header. Use the read credential for GET.
Missing or wrong credentials return 401. Responses use `Cache-Control: no-store`.
The default app mounts no routes. `service.reads` injects a request-scoped
read-only connection through `create_app(authorized_feed=...)` and can
serve metadata without starting workers. For evidence bytes it also
needs the correct private `media_root`. Only the agent can use the optional
[read integration](../services/camera/README.md#agent-visit-reads) to
project [authorized activity](#authorized-camera-visits).

| Camera service GET | Version 1 result |
|---|---|
| `/v1/health` | Supervisor only. Mode, status, revision, observed and expiry times, active backend and reason, pool counters, storage and broker state, paused camera IDs, per-camera producer, timestamps, counts, comparison totals and [health metrics](#camera-health). |
| `/v1/health?load=1` | Camera 0.35.18. Same read credential. Adds [private load counters](../services/camera/README.md#private-load-counters) under `load`, null without a pool. No change to the agent, dashboard or phone response. |
| `/v1/visits?camera={id}` | Visit IDs, revisions, state, source time range and end reason for one camera, newest creation first. Merged empty entries are omitted. |
| `/v1/visits/{visit_id}` | Current revision and settings revision, previous segment, members, ordered observations with spatial facts, sound context, direct links, decisions with timing and crop, available face evidence IDs, latest 100 moves and nullable current notice. Unknown IDs return 404. |
| `/v1/visits/{visit_id}/paths?camera={id}&revision={n}` | Camera 0.35.0. [Measured object paths](../services/camera/README.md#measured-object-paths) for one exact visit revision. Up to 16 members per page. Unknown visit, mismatched camera, stale revision or unavailable cursor returns 404. |
| `/v1/cameras` | Configured and historical camera service IDs in `cameras`. Version 0.18.0 adds `edit_cameras` for active writers with editing enabled. No source bindings. |
| `/v1/activity?camera={id}&sound={bool}` | Visit page with distinct labels. Echoes the requested `sound` flag. Filters sound before computing intervals and pagination. Omits empty and gap-only entries. Version 0.18.0 also accepts the [dashboard filters](#dashboard-activity) and sets `filtered` when any are applied. |
| `/v1/recap?camera={id}&since={time}&until={time}&sound={bool}&clips={bool}` | Camera 0.21.0. One observation window up to 24 hours, inclusive start and exclusive end with offsets. Echoes scope and times. Returns up to 4,096 current sightings and gaps, newest first, in `items` with a `partial` flag. Filters sound before limiting. Includes private stream, member and observation IDs, optional detector `animal_type` and score, plus a candidate clip flag only with `clips`. No face joins or media. |
| `/v1/visits/{visit_id}/evidence/{evidence_id}?camera={id}&revision={n}` | Full PNG or silent MP4 for a single exact visit owner. Returns 404 on stale revision or unavailable media. |
| `/v1/visits/{visit_id}/recordings/{recording_id}?camera={id}&revision={n}` | Camera 0.35.24. Verified [recording coverage](#recorded-visit-playback) for this closed visit. Optional `annotations=true` adds measured strokes with private `segment` numbers. Returns the visit `revision` in place of `path_version`. No identities. |
| `/v1/visits/{visit_id}/recordings/{recording_id}/parts/{part}?camera={id}&revision={n}` | Complete silent H.264 MP4 for one zero-based part. Requires the same read credential, current recording and private volume. A withdrawn or stale recording returns 404. Busy or timed out playback returns 503. |
| `/v1/changes` | [Revision notices](services/camera/design.md#transport-and-recovery) in commit order across cameras, including history-only changes. |

The paths response has `schema_version: 1`, `camera`, `visit_id`, `revision`,
`items` and a nullable `next`. Pass `next` as `after` with the same camera,
visit and revision. The page size is fixed. Each item contains `member_id`,
`anchor_id` (an object observation in that member), `simplified` (boolean)
and 1–128 ordered `points`. Each point has `ms` (nonnegative integer
offset from the anchor's preview time), normalized bottom-center `x`
and `y` in [0, 1] from the top left, and a boolean `start`. Begin a
separate stroke at every true value, including the first point. A stroke
can be a single sighting. Never connect gaps, members or continuations.
The initial offset can be positive if the anchor was obscured.
Pre-upgrade visits, erased paths and visits without eligible measurements
return an empty list. Mask changes can withdraw paths without a visit
revision change. Read again before use and discard unavailable data.
Paths do not change the notice schema. The agent exposes a
separate [authorized projection](#measured-path-playback).

Camera 0.35.16 adds optional [report stages](#two-pass-visit-reports)
to private activity rows and detail. For Clear replacements before
regrouping, detail also carries private `object_bounds` with `first` and
`last` timestamps from the original object observations. The reader
combines these with visible non-object times. Using the unrestricted
visit interval could reveal a hidden microphone event. The recorded
settings revision determines whether a Fluent report belongs to the
two-pass worker, even after switchback.

Other paged reads return `{schema_version, items, next}`. Supply `limit` (1–100,
default 50) and pass the opaque `next` UUID as `after` with the same
query. An unknown or expired cursor returns 400. Restart the query
without `after`. Camera 0.27.0 can [limit private history](../services/camera/README.md#bound-visit-history).
The change window can expire before the matching visit list cursor.
Catch-up contains retained changes only and omits deleted visits.
Rebuild cached lists on recovery. An offline history restore invalidates
all previous change checkpoints. When caught up, checkpoint the
last processed change's `event_id` to continue polling. Validate any MQTT
hint against the detail response's current `notice` before use. A null
notice or mismatch rules it out. Private history can include identity
and sound metadata. Never forward this projection directly to clients.

In private detail, a `gap` with `source=tracker` carries the first
unscanned preview's sequence and timing. Camera 0.26.0 can also record
`source=reader` at an [RTSP preview reset](../services/camera/README.md#generated-rtsp-visit).
Its observation time is when the writer detected the reset. Both
`sequence` and `timing` are null. Both gap sources use the existing
`coverage` label. Neither is a sighting or renews the visit clock.

Camera 0.28.0 [private face replay](../services/camera/README.md#private-face-replay)
can populate the existing `decision_id`, `decision`, `model_revision`,
`gallery_revision`, `main_timing` and nullable `crop` on the exact
person observation. Scope a decision to its member and uninterrupted
`segment`. A missing decision, `no_face`, `uncertain` and `unmatched`
have different meanings. The [matcher socket](services/face-recognition/README.md#private-track-matcher)
adds no HTTP endpoint or paired fields. Shadow cannot write face decisions.

The default shadow supervisor reports `mode=shadow`. The separate
[0.31.0 pilot](../services/camera/README.md#single-camera-pilot)
uses the same private reads and adds erasure and optional review.
It mounts no setup, grouping, HA or mirror routes. Only an active
pilot can report a production RTSP writer. Private health adds
`run_id` (UUIDv4) and `delivery_authorized` (boolean) to its camera.
Check the top-level `mode`, `revision`, expiry, status and `paused` too.
A lost writer returns 503. Paused and legacy runs have no pilot writer.

Camera 0.33.0 adds `cameras[id].policy_facts` on private health. Its
`objects`, `sounds`, `ha` and `lines` arrays list configured labels or IDs.
`recognition` is a boolean. `zones[zone][object]` lists the exact positive
integer dwell timers in seconds. A zone supports entry, exit and stop.
The public and paired health projections omit this inventory. It carries
no geometry, media, identity, source address or authority.

Pilot visit detail adds the original `mode`, `producer`, `run_id`
and `delivery_authorized` alongside `config_revision`. A history-only
pilot records false. Older visits lack the binding. A restart can
leave a true historical value with no valid notice or matching writer.
The [agent checks both responses](services/camera/design.md#deliver-camera-alerts).
These private fields leave the [paired inbox](#camera-alert-pickup)
unchanged.

Only the supervisor with a [distinct edit credential](../services/camera/README.md#dashboard-visit-edits)
mounts `POST /v1/visits/{visit_id}/move`. Use the [dashboard edit body](#dashboard-activity)
and receipt below. The agent replaces dashboard headers with the private
edit bearer. Read, mirror and HA bearers cannot move members.

Health responses expire after five seconds. Treat an expired or unreachable
supervisor as unavailable. A degraded supervisor can still serve reads.
Stopped returns 503. A legacy camera waiting for a trigger says nothing
about camera connectivity. In `comparison`, keys like `no_face/person`
count the legacy outcome alongside a reliable shadow person track.
`other` means at least one scan completed without a confirmed person track
in the burst. `gap` means none completed. These are process-local counters.

An opted-in recognition pilot adds aggregate fields to the private
per-camera `counts` map. Omitted counters have not incremented.
`face_eligible` counts reliable person associations with an identity key,
`face_queued` counts accepted regions and `face_aligned` counts previews
paired with a decoded main picture after alignment, geometry and freshness
checks. Several previews can use one packet. `face_superseded` includes
previews displaced by newer samples or by [first-view selection](../services/camera/README.md#face-selection).
`face_busy` includes decoder contention. `face_decode_error` includes
startup and transfer failures. `face_requests` counts matcher attempts
and `face_views` counts the crops in those attempts. Multiple subjects
may share a picture and several views may share a request.
`face_unaligned`, `face_geometry`, `face_ambiguous`,
`face_stale`, `face_timeout` and `face_unavailable` describe
lost opportunities. `face_no_face`, `face_uncertain`, `face_unmatched`
and `face_identified` count committed decisions. The aggregate counters
contain no person IDs or crop coordinates. They are separate from
legacy `recognition` burst totals and the paired health projection.

The [passive adapter](../services/face-recognition/app/camera_shadow.py)
uses a separate mirror credential for `POST /v1/legacy/{ref}/{action}`.
An enabled binding accepts `begin` with an empty body and returns a random
`ticket`. Supply it in `X-Burst` for `frame` and `finish`. The ticket
expires after 15 seconds without an accepted sample or on finish or stop.
An inactive binding returns 404, a competing or expired burst 409 and an
invalid sample 400. A frame is packed RGB24 with `Content-Length`,
`X-Width`, `X-Height` (up to 960 × 540) and `X-Sample-Ms` (host monotonic
milliseconds at proxy receipt). Finish takes an empty body and `X-Outcome`
of `identified`, `unknown`, `no_face`, `no_frames` or `failed`.
Camera 0.22.0 accepts an optional `X-Rejection` on finish. Use `none`
or a [rejection category](#camera-health). Count a reported reason only
on a completed `unknown` or `no_face` comparison. Earlier senders can
omit the header. Other values return 400.
Frame and finish return 204 on acceptance. No response requests capture or delivery.

The agent's [HA observer](../services/camera/README.md#home-assistant-inputs)
uses a third, write-only service credential for `POST /v1/ha/{camera}`.
The supervisor mounts this inlet only when HA inputs are enabled. Send
at most 8192 bytes of JSON. A minimal synthetic report follows.

```json
{
  "schema_version": 1,
  "sent_at": "2030-01-01T12:00:00.100Z",
  "inputs": [{"id": "gate", "label": "contact", "status": "available"}],
  "event": {
    "source": "gate", "state": "on",
    "observed_at": "2030-01-01T12:00:00Z",
    "source_event_id": "001893499200.000000"
  }
}
```

Supply the full configured set of logical inputs on every report. Each
status is `available`, `missing`, `disabled`, `mismatch`, `unavailable` or
`disconnected`. Omit `event` or send null for health alone. A single event
must refer to an available input. Accept `on` for person, animal, vehicle
and motion, `on` or `off` for contact and `ring` for doorbell. Visit detail
preserves `ha_state` (otherwise null) and the opaque 1–128 printable
character key. Deduplication is per camera and logical input. All times
must have offsets. Require increasing send times, observation no later
than send time, neither in the future and both at most two seconds old.
Return 202 for accepted reports including queued events, 400 for invalid
reports, 404 for inactive inputs and 429 for a full queue. Acceptance
does not guarantee persistence. Never retry old activity.

Per-camera health includes `ha` with `inputs`, `last_report`, `pending`
and the supervisor's `dropped` count. The agent sends a heartbeat after
three quiet seconds. After ten seconds without a report all mapped
inputs show `disconnected`. Any unavailable input degrades health.
The `ha` producer runs without video and reports `sensor_only`.

[Local sound](../services/camera/README.md#local-sound) adds per-camera
`audio` health with `status` (off, starting, running, ended, unavailable
or stopped), the latest nullable `flag` (warming, clear, silence, clipping,
wind, rain or echo), `windows`, `pending` and `dropped`. Unavailability,
silence and clipping degrade supervisor health. The `microphone` producer
also runs without video. The top-level backend describes video only.

Private observations with `kind: sound` identify `source` as
`sound/<microphone>`. For `producer.revision` of `yamnet/v1`, `score`
is the selected class score. For `level/v1`, the label is `loud_change`
and the score is a normalized rise over ambient. The observation time
estimates the window midpoint. The receiver supplies `received_at`.
Revision notices and media carry no sound. The agent can expose selected
sound metadata with [separate access](#authorized-camera-visits).
Existing playback grants confer no analysis rights.

From camera 0.14.0, local sound observations include an opaque
`sound_group_id` UUID and `timing`. Both can be null on older rows.
Equal group IDs mark a possible repeated observation across opted-in
microphones. Count the group once and keep each source row. Never use
this key to grant access or infer a shared visit. Timing includes
`observed_ms` on the host monotonic clock, `placement_ms` (487.5),
`upstream_delay_ms` (null for unknown) and `shared_playback` (whether
the entire window shares the video fixture's playback clock and epoch).
With [pilot sound](../services/camera/README.md#pilot-sound) the camera
producer remains `rtsp`. The independent microphone reports
`shared_playback: false`, unknown upstream delay and a distinct group
ID per onset. The existing `audio.windows` counter spans reconnects
within a writer run. No new route or paired field is required.

Visit detail includes a `sound_context` array with one entry per sound.
Each entry names the observation by `sound_id`. Only `status: nearby`
includes a non-null local `sighting_id` and signed `offset_ms` (video
sample minus window midpoint). Other statuses are `sound_only` for no
eligible sighting, `uncertain` for inadequate timing, `gap` for lost
coverage and `ambiguous` for multiple plausible tracks. The
[timing rules](../services/camera/README.md#sound-and-video-timing)
describe coincidence only. These references and group IDs are private
sound metadata. No other camera's observations appear in the response.

From camera 0.15.0 each observation has a `spatial` array, empty on
older rows and on observations without confirmed facts. Only an object
sighting can carry [spatial facts](../services/camera/README.md#spatial-rules).
Use the sighting's member, class, camera and epoch. Within a sighting
facts are ordered by `at_ms` on the same clock as `timing.observed_ms`.
Confirmation can come later. Never compare these values across restarts
or treat the interpolated times as exact capture times.

| `kind` | Additional fields | Meaning of `at_ms` |
|---|---|---|
| `entry`, `exit` | `zone`, plus `duration_ms` of observed occupancy on exit | First clear sample on the newly confirmed side |
| `crossing` | `line` and `direction` of `negative_to_positive` or `positive_to_negative` | Estimated intersection with the finite line. Sign comes from the cross product of the directed line and the vector from its start to the projected foot. |
| `dwell`, `stop` | `zone`, `threshold_s`, measured `duration_ms` | Sighting confirming the threshold |

Facts follow their observation through a split or merge. They are absent
from MQTT notices and confer no identity, permission or delivery decision.

From camera 0.16.0 new crossings include `uncertainty_ms`. Missing or null
means unknown. Visit detail adds `links`, empty by default. Each entry
describes one [possible route](../services/camera/README.md#cross-camera-links)
between observations. Both endpoint visits show the same direction.

| Field | Meaning |
|---|---|
| `route_id` | Directed adjacency in the saved settings revision |
| `departure`, `arrival` | Each contains `camera`, `visit_id`, confirming `observation_id`, `line` and `direction` |
| `travel_ms`, `uncertainty_ms` | Estimated time between crossings and the sum of the two error radii |
| `corroboration` | `kind` is `arrival_input` with a local HA `observation_id`, or `independent_matches` with no person data |
| `enabled` | False marks a dismissed suggestion. Exclude it from related activity. |

Links are derived at read time. A peer update can change them without
changing the requested visit's own revision. Reread both ends before
use. Manual dismissal or restoration requires both closed revisions and
produces two history-only `amended` changes. No new MQTT fields or HTTP
writes. Keep these references private. Any onward projection needs
authorization for both cameras and all contributing evidence, including
people access for identity-derived links. A link cannot identify a
subject, group other members or authorize a further hop.

From camera 0.17.0 detail adds `clips` with `evidence_id`, `kind`,
`member_id`, `start_at`, `end_at` and `expires_at`. The two evidence lists
share a 512-file limit. Camera 0.29.0 [private replay](../services/camera/README.md#record-replay-evidence)
can populate both lists. The decision owns the crop and thumbnail.
A clip belongs to one object member. A coverage gap can yield several
clips. File availability can change without a visit revision change.
See [ownership checks](../services/camera/README.md#agent-visit-reads).

### Authorized camera visits

CAM-08a adds agent reads with the same version 1 data types and
separate entry points. Both use `Cache-Control: private, no-store`. Keep the
dashboard on a trusted network. Anyone with dashboard access can read all
visits and available evidence when this integration is enabled.

- A personal phone uses `/api/companion/pairing/visits` with its own HTTPS
  bearer. The [phone grants](companion-pairing.md#visit-history-and-evidence-cam-08a)
  are independent of HA snapshots and kiosk playback. Displays have no access.
  The [Android reader](../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a)
  uses full GETs for in-memory playback and checks both ends of a link.
- The dashboard uses `/api/camera-visits` with
  `X-HavenCore-Dashboard: camera-visits` and same-origin requests. It has
  no login. The agent rejects Authorization headers. Fetch protected media
  with the same header and release any temporary object URLs.

| GET relative to either prefix | Result |
|---|---|
| `/access` | `schema_version`, `visit_cameras`, `clip_cameras`, `sound_cameras` (exact service ID arrays) and `people` (boolean). Phone grants can be read while the camera service is offline. |
| `?camera={id}` | `{schema_version, items, next}`. Newest creation first. Use `limit` 1–100 (default 50) and opaque `next` UUID as `after` for the same camera. Null ends the list. Restart paging on access changes. |
| `/health?camera={id}` | [Camera health](#camera-health) for one service ID. Requires visit access. People and sound grants control their own metric groups. |
| `/recap?camera={id}` | [Activity totals and wildlife gallery](#wildlife-and-activity-recap). Optionally supply an offset timestamp as `until`. |
| `/{visit_id}/wildlife/{observation_id}?camera={id}` | One masked frame at the animal sighting. Requires current history and clip access. |
| `/{visit_id}?camera={id}` | Summary plus `schema_version`, ordered `observations`, `links` and `evidence`. Empty arrays are valid. Null detail fields are omitted. |
| `/{visit_id}/paths?camera={id}&version={path_version}` | [Measured paths](#measured-path-playback) for the current detail. Use `next` as optional `after`. Requires visit history on this camera. |
| `/{visit_id}/recordings/{recording_id}?camera={id}&version={path_version}` | [Recording coverage](#recorded-visit-playback) and, with `annotations=true`, current timed measurements. Requires clip and history grants. |
| `/{visit_id}/recordings/{recording_id}/parts/{part}?camera={id}&version={path_version}` | Silent MP4. Same grants and single byte range handling as evidence below. |
| `/{visit_id}/evidence/{evidence_id}?camera={id}` | PNG face or thumbnail, or silent MP4 clip. A full GET returns 200. A single `Range: bytes=…` supports closed, open and suffix intervals with 206 and `Content-Range`. Invalid or multiple ranges return 416 after authorization. No validators, so If-Range gets a full response. |

Visit detail has no alert decision field. The personal phone can show
a current [inbox outcome](#camera-alert-pickup) matching both camera
and visit ID. Only `posted: true` indicates that the phone reported
posting a notification. An absent item gives no delivery or suppression
result.

Summaries contain `camera`, `visit_id`, `started_at`, `last_at` and distinct
`labels` from visible observations. They can also include a
[report stage](#two-pass-visit-reports). Times are ISO 8601 with offset. Only
the dashboard receives `revision`, `state` and `end_reason` values. Phone
list rows have nulls for these fields. Sound-only visits require sound
access. The [typed projection](../services/agent/selene_agent/api/visit_models.py)
includes the following fields.

- Observations have `id`, `member_id`, `observed_at`, `kind` (object, ha,
  gap or sound), `label`, `validity`, optional `ha_state` and `score` and
  the [spatial facts](#private-camera-visits) in `spatial`. People access
  adds an optional `face` with `outcome`, optional `person_id`, `reason`,
  `similarity` and `quality`. No microphone IDs, sound groups or sound context.
- Links include `route_id`, `departure`, `arrival`, `travel_ms` and
  `uncertainty_ms` as defined above. Only enabled suggestions with both
  cameras authorized appear. Independent matches also require people access.
  A peer can change without a local revision change. Fetch detail anew.
- Each evidence reference has `evidence_id`, `member_id`, `expires_at`
  and `kind`. A `face` or `thumbnail` adds `observation_id` and needs
  people access. A `clip` adds `start_at` and `end_at` and needs clip
  access for that camera. Require a sighting for that member in the
  half-open interval from `start_at` through just before `end_at`.
  A reference alone grants nothing. The phone checks the reference
  again after transfer and while the file is open.

Missing or revoked phone credentials return 401. Denied access or an
in-flight grant change returns 403. Missing, hidden or stale records
return 404. A stale cursor returns 400, malformed parameters 422 and
service failures 502 or 503. Always clear stale content. Never fall back
to the dashboard after a paired denial.

### Two-pass visit reports

CAM-26a adds optional `report_stage` to list items and detail on both
[visit prefixes](#authorized-camera-visits). Schema version 1 and grants
are unchanged. Treat an absent, null or unfamiliar stage as unspecified.
Earlier clients can ignore it. The field describes the committed objects
in this revision. It carries no identity, media or delivery permission.
The [phone reader](../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a)
uses the same paired reads for automatic and manual refresh.

| Stage | Current report |
|---|---|
| `preliminary` | Open visit with Fluent objects only |
| `improved` | Open visit with at least one finished Clear interval. Later Fluent arrivals can coexist. |
| `complete` | Closed visit with Clear results for all current objects |
| `mixed` | Closed visit with both Clear and retained Fluent objects |
| `first_pass_only` | Closed visit with only Fluent objects so far |

Closure describes activity. A pending interval can still improve a closed
visit. No stage promises another update or proves uninterrupted coverage.
Refresh by camera and `visit_id`. Replace the report together, including
observations, links, review offers and evidence. Members and anchors can
change completely. Never carry a name or a path across by position or time.
Use [path_version](#measured-path-playback) from fresh detail for all pages.
The stage alone cannot identify a revision.

Clear padding can put observations outside the original visible
`started_at` and `last_at`. Regrouping recalculates the interval from
current members. The list cursor still follows creation order. Refresh
from the first page to see changes to previously read visits or filters.
Search and recaps use current observations only. An amendment cannot
trigger an alert. The [guarded worker](../services/camera/README.md#guarded-two-pass-worker)
keeps both passes in history with no recording or review media.

### Measured path playback

CAM-21e adds optional `path_version` to detail containing object sightings.
This opaque 64-character lowercase hex value binds the exact visit revision,
camera, reader and visit grants. It grants no access and expires on agent
restart. Never use it for authorization, editing or caching. Older agents
can omit it. Older clients can ignore it. A stale version returns 409.
Refresh detail before trying again.

Both [visit prefixes](#authorized-camera-visits) support the paths GET.
Use either the dashboard marker or the personal HTTPS credential.
The agent checks the current visit, visible object anchors and grants.
It returns `schema_version: 1`, `camera`, `visit_id`, `path_version`,
`items` and nullable `next`. The [private page limits and point format](#private-camera-visits)
apply. The response omits the private counter, face decisions and media.
The first page can be empty on an older worker. A missing visit or invalid
path cursor returns 404. A revision change during a cursor read can also
return 409. Discard all pages and refresh detail in either case.
A malformed upstream response fails closed.

Match each `member_id` and `anchor_id` to one object in the same detail.
Draw measured steps only within strokes. Use the anchor's `observed_at`
plus `ms` for approximate clip seeking, restricted to the same member and
the half-open recording interval. Require separate clip access and a
current recording. Recheck paths before playing and while visible.
Mask updates and erasure can remove a path without changing its version.
Discard stale geometry, including on a failed recheck.

### Recorded visit playback

CAM-29a adds an optional `recording` on closed visit detail, including
the [private read](#private-camera-visits). Both [agent prefixes](#authorized-camera-visits)
require history and clip access for this camera. Use the same credentials
or dashboard marker for every read and range. The personal phone never
receives the private revision. A shared display cannot read recordings.

The reference contains `recording_id` (UUID of this finalized original),
`review_at` (offset timestamp), positive `duration_ms` and `expires_at`.
The visit owns the recording across track replacement. Keep the existing
member-owned `evidence` array separate. Older clients ignore the new
field. Older servers omit it. Neither a report stage nor a successful
analysis is required. A recording can appear or expire without a visit edit.

**Coverage and seeking.** Use the recording ID and [path_version](#measured-path-playback)
from the same fresh detail. The index returns schema version 1, `camera`,
`visit_id`, `path_version`, the four reference fields at top level and
ordered `parts` and `gaps` arrays. Both use half-open `[start_ms,end_ms]`
pairs from `review_at`. Together they cover exactly `[0,duration_ms)`.
An empty part list leaves a full gap. The first part can start after zero.

- For a target millisecond, fetch the part whose interval contains it.
  Use its **zero-based array index** as `part`. Seek to the target minus
  the part start. Add the part start to player position for overlays.
  Byte ranges apply to this MP4 alone. A gap has no picture. Keep the
  original clock across adjacent parts and across missing intervals.
- Each part is independently decodable silent H.264 Baseline, YUV 4:2:0,
  at most 1280 × 720. Draw within the displayed image after fitting it
  into the player. A new part may have different dimensions. A paused
  decoded frame from this same authorized part can serve as a path still.
  No local pathname, original file, audio, names or drawings enter the MP4.

**Annotations.** Omit `annotations` for clean coverage. With
`annotations=true` the index adds `strokes`. An empty list means no
current measurements. Keep clean playback and the text sequence available.
A separate [paths read](#measured-path-playback) still needs only history.

| Stroke field | Meaning |
|---|---|
| `member_id`, `anchor_id`, `anchor_ms`, `label` | Match the current Clear member and path anchor. Add each path point's `ms` to `anchor_ms` to seek. Only matched paths belong on the recording. Labels are `person`, `animal` or `vehicle`. |
| `samples` | Ordered measurements, at most 8,192 across the recording. Draw only for `ms <= position < end_ms`, both on the recording clock. Each `box` is normalized `[left,top,right,bottom]` from the top left of the full frame. Never extrapolate, bridge strokes or reuse Fluent geometry. |
| `samples[].score`, optional `samples[].detail` | Class confidence from 0 to 1. A supported tentative animal or vehicle type can accompany it. Neither measures identity confidence. |
| Optional `identity_observation_id` and `person_name` | People access only. Both come from one current identified Clear observation and an existing profile on this reliable segment. Match the observation ID to the same member's `face` in detail. Never carry a name to another stroke. |

Refresh detail and the index before playback, on a seek and at least
every ten seconds while visible. Check expiry locally. Each request
rechecks the camera, revision, ownership, grants and retention. The
agent checks again after transfer. A stale version returns 409. Discard
old parts, names and geometry on changes, expiry, loss of access or a
failed recheck. Fetch fresh detail before resuming. A path or recording
can disappear at an unchanged version. Keep responses in memory only.
The [Android reader](../../havencore-companion-app/docs/wire-protocol.md#recorded-visit-playback)
uses a full GET for each selected part and adds the part start to
Media3 picture timestamps. Compare the [phone](services/camera/verification.md#phone-recording-review)
and [dashboard](services/camera/verification.md#dashboard-recording-review) checks.

### Private visit analysis

CAM-14g2 adds `GET /api/companion/pairing/visits/{visit_id}/analysis?camera={id}`.
Use the [personal phone credential](#authorized-camera-visits) and the exact
history grant. No dashboard marker, shared display or additional query
fields. Only a closed visit matching an [enabled profile](../services/camera/README.md#selected-visit-analysis)
qualifies. The Android app makes no such request today. Ordinary visit
reads never schedule this work.

The version 1 response contains `schema_version`, `camera`, `visit_id` and
the fields below. Times include an offset. Both lists may be empty.

| Field | Contents |
|---|---|
| `movement` | Ordered findings with `kind`, `at`, `observation_ids` and `text`. Includes confirmed spatial events, interpretations such as possible arrival, contact edges and coverage gaps. |
| `description` | Optional local appearance hint with `observation_id`, `evidence_id`, exact sample time `at`, `text` and `expires_at`. |
| `doorstep` | Comparisons on this visit with `kind`, `text`, `evidence_id`, sample times `before` and `after` and the earliest contributing clip expiry in `expires_at`. A delivery or removal remains tentative. |

Only clip access permits the last two analyses. A busy queue, timeout or
missing file can leave just the movement findings. Never infer identity
or authorize an action from a hint. The [visit errors](#authorized-camera-visits)
apply. A missing, invalid or stale profile or a changed target returns
404. Discard results on denial, expiry, lock or grant change. Honor
`private, no-store` and fetch anew before reuse. Private revisions, face
data, peer links, sound, reference visits and notices stay out of the reply.

### Visit face review

CAM-14e2 uses [optional camera 0.30.0 review](../services/camera/README.md#review-generated-visits).
Both [visit prefixes](#authorized-camera-visits) accept
`POST /{visit_id}/reviews/{evidence_id}?camera={id}`. Keep the dashboard
marker and same-origin check separate from phone HTTPS credentials.
A phone needs that camera's history and household people review. Display,
people read, clip, setup and enrollment permissions alone cannot review.

1. `GET /access` can include `review: true` for a reviewer. This indicates
   authority only. In fresh detail, look for `review` on a full `face`
   evidence item. It contains an integer `revision` starting at zero and
   a 64-character lowercase hex `proof`. Absence means no action. Display
   that exact PNG using the normal evidence GET. The URL uses its UUID.
2. Reuse the face v2 action body. Send a fresh UUID `request_id`,
   `expected_revision` from the offer, `evidence_id` set to its **proof**
   and `action`. Send one existing `person_id` for `label` on an unmatched
   sighting or `correct` on a named sighting. Omit it for `dismiss`.
   No new name, reference or undo. Check grants and the current profile
   under lock. Camera verifies the current offer and stored bytes again.
3. Expect a version 1 JSON receipt with `id` equal to the crop UUID,
   `request_id`, `action`, incremented `revision`, `person_id`, `person_name`
   and `review_state` (`confirmed`, or `rejected` with both identity fields
   null for dismissal). `embedding_contributed` is false, `removed` is zero
   and `reference_id` and `undo_request_id` are null. Verify the receipt
   and reload the visit. A label yields `identified` with reason
   `owner_label` and no matcher similarity. Dismissal and erasure yield
   `uncertain` with reason `dismissed` or `identity_removed`. A human
   decision cannot independently corroborate a route.
4. Identical current retries from the same actor are idempotent. Conflicts,
   stale evidence or removed targets return 409. On an unconfirmed write,
   refresh before another action. The clients never retry automatically.

Private `review_api` mounts use a separate review bearer for
`GET /v1/visits/{visit_id}/reviews?camera={id}&revision={visit_revision}`
and `POST /v1/visits/{visit_id}/reviews/{evidence_id}`. The agent adds
`camera` and the verified phone pairing UUID as `phone` for paired writes.
Only the independent erasure bearer can call `POST /v1/erase-profile`
with a `person_id`. Expect `erased` with the same UUID. The normal shadow
application has none of these mounts.

### Camera health

CAM-12a uses the [two visit prefixes](#authorized-camera-visits) and
their existing read credentials. `GET /health?camera={id}` returns a
version 1 JSON snapshot for one exact camera. The agent [projects the
supervisor response](../services/agent/selene_agent/api/camera_health.py)
and checks phone grants again after the read. Dashboard headers cannot
be combined with a phone bearer. A service without the supervisor can
return an unavailable response. Handle the error without reusing prior
readings.

- `schema_version`, `camera` and `status` are required. `observed_at` and
  `expires_at` bound freshness to at most five seconds, exclusive at the
  end. Future or expired reports give `stale`. Missing timestamps or
  missing worker data give `missing`. Neither carries metrics. `paused`
  and `stopped` are also status only. Discard a report already expired
  on arrival. Mark a report that ages on screen as historical.
- A worker can be `waiting`, `running`, `idle` between legacy bursts,
  `stalled`, `ended` or `sensor_only`. After three seconds without a
  sample, running becomes idle for legacy or stalled for continuous
  video. With RTSP, a stalled main reader can also cause `stalled`
  while preview scanning continues. HA availability has its own counters.
  Check `started_at`, `last_sample` and `last_scan` separately.
  All stamps include a UTC offset. Missing fields are unavailable.
  Only a reported zero means zero.
- Video has `backend` and optional `reason` plus `stream` with
  `preferred`, `target_fps`, latest input `lag_ms`, `samples`, `repeated`,
  `scans`, `mean_scan_ms`, `gaps`, `timeouts`, `rate_limited`, `pending`
  and `overwritten`. CPU with preferred `coral_usb` means reduced-rate
  fallback. `cpu_selected` indicates planned CPU use. A sensor-only
  backend on a video source means unavailable detection.
- `sensor_inputs`, `sensor_offline` and `sensor_dropped` omit HA
  identifiers. Only sound access for this camera adds `audio` with
  `status`, optional `flag` and `dropped`. Only the dashboard gets
  shared `storage` and `broker` status. No pool totals or peer metrics.
- People access adds `recognition` if the legacy mirror reports it.
  Totals use the five finish outcomes above. `unknown` covers unmatched
  usable faces. `no_face` includes ambiguous results. `no_frames` and
  `failed` represent missing observations. The sparse `rejections` map
  counts `not_detected`, `ambiguous`, `too_small`, `partial`, `pose`,
  `lighting`, `blur`, `low_contrast`, `low_quality`, `below_review`
  and `other`. Reasons may be absent on older copies. Counts measure
  completed comparisons and cannot establish recognition accuracy.

### Wildlife and activity recap

CAM-11d adds two read-only operations under both [visit prefixes](#authorized-camera-visits).
Use the camera history grant. Neither operation sends an alert. Both
return version 1 JSON and recheck access after processing.

- `/recap` returns `camera`, `since`, `until`, `partial`, `visits`, `by_label`,
  `gaps` and newest-first `encounters`. The default is the 24 hours before
  the request. The start is inclusive and the end exclusive. Request the
  preceding window with `until` set to the returned `since`. For a busy
  window `partial` is true and `since` is the oldest included instant.
  Each window stands alone. Visits can span a boundary. Counts are
  distinct visits with current activity, once per visible label. Labels
  can overlap. Gaps count interruptions separately. Sound requires its
  own grant and late observations and closing edges stay in the timeline.
- An encounter has `started_at`, `last_at`, `sightings` (observations),
  `sources` (one `visit_id` and first `observed_at` per visit), `assessment`,
  nullable `species` and nullable `preview`. Only `possible` has a suggested
  detector label. `sensor_only`, `insufficient` and `conflicting` keep the
  species uncertain. See [grouping and limits](services/camera/design.md#wildlife-encounters).
- A candidate `preview` has `visit_id`, `observation_id` and `observed_at`.
  On request, the wildlife frame route returns these fields, `camera`,
  `expires_at` and `png` (base64 PNG, longest side at most 640 pixels).
  Discard it on expiry or leaving the view. If the reference disappears
  or the decoder is unavailable, the visit can still be read separately.
  Face crops and live snapshots never substitute for a missing clip.

### Private camera history questions

CAM-11e adds a read-only `POST /api/companion/pairing/visits/ask` for a
personal phone with [visit history](#authorized-camera-visits). Use the
HTTPS bearer, no dashboard header or query string, and an
`application/json` body of at most 4 KiB. For example, send

```json
{
  "schema_version": 1,
  "camera": "demo_entry",
  "question": "Show people yesterday between noon and 4 PM",
  "zone": "path"
}
```

Use one exact camera ID and a question of 1–256 characters. Optional
`zone` selects a service zone ID. Optional `person_id` selects a profile
UUID and requires people access. Only a direct identified decision for
that observation can match. No names, chat IDs or speaker identification.
Unknown fields and duplicate keys return 422. Oversize bodies return 413.
The [visit errors](#authorized-camera-visits) apply, including 403 for a
sound question without sound access. Responses use private, no-store.

The [English parser](../services/agent/selene_agent/api/visit_question.py)
supports “What happened today?”, “Did anyone stop by in the last hour?”,
“What animals visited overnight?” and “Show deliveries in the porch zone
yesterday from 12:00 to 16:00”. Other subjects include vehicles, motion,
doorbell, contact, knocks, barking, impacts, alarms, horns, breaking glass
and loud sounds. Use a single subject and one time interval.

- Use today, yesterday, an ISO date, the last 1–1440 minutes or 1–24
  hours, or overnight (yesterday at 18:00 to today at 06:00). A clock
  range defaults to today. Intervals use `CURRENT_TIMEZONE` (UTC if
  unset), include the start and exclude the end, capped at the present.
- Use AM or PM, noon, midnight or a 24 hour clock. For a repeated hour,
  include the offset on each ambiguous time, such as `01:15-04:00`.
  Unclear, missing, skipped or future-only times, unsupported wording
  and first-person identity questions return a clarification.

Both outcomes return 200 with `schema_version: 1`, `camera`, `timezone`,
`status`, plain `text`, `partial`, `gaps` and `sources`. A `clarify` reply
has empty arrays and performs no camera read. An `answer` adds `since`,
`until` and any resolved `zone` and `label`. All timestamps include offsets.

- `sources` lists up to eight matching visits, newest match first. Use
  `visit_id` with the response camera to open fresh detail. Each source
  gives `observation_id`, `observed_at`, `label`, `kind` (object, ha or
  sound) and `evidence`. A zone match adds `zone_event` (entry, exit,
  dwell or stop) and `event_at`. A tentative `possible_species` may be
  present. Package reports alone cannot establish a delivery.
- Evidence references have `evidence_id`, `kind` and `expires_at` under
  the existing people and clip grants. Fetch media separately after
  checking the visit. The question response contains no media.
- `gaps` lists up to 16 interruption times for the camera, independent of
  the subject. `partial` flags a [search limit](services/camera/design.md#answer-history-questions).
  Narrow the interval when set. Even a complete search without recorded
  gaps cannot prove continuous coverage or absence.

### Dashboard Activity

The dashboard labels this page **Camera visits**. CAM-08b adds these
capabilities only to `/api/camera-visits`. Grouping edits remain
dashboard-only. Use the same dashboard header and origin checks
as for reads. Writes also require a matching `Origin` and a separate
server credential. The dashboard has no login.

- `GET /access` adds `edit_cameras`. Missing or empty means read-only.
- `GET ?camera={id}` also accepts `since` (inclusive) and `until` (exclusive)
  on the first visible observation. Send offset timestamps. Optional
  `label` includes objects, sensor labels, sounds and `coverage`. Use an
  exact `zone` ID and crossing `direction` from the spatial facts. Each
  condition must occur in the visit. If both `person_id` and `outcome`
  are set they must match the same face decision. Results retain all
  visible observations. Apply filters before paging and reset the cursor
  when changing them. An older service ignoring filters causes a 502.
- `GET /{visit_id}?camera={id}` adds up to 100 recent membership changes in
  `moves`, each with `member_id`, `from_id`, `to_id` and `moved_at`.
- `POST /{visit_id}/move` takes JSON with `schema_version: 1`, `camera`,
  `expected` (current source revision) and one of the following actions.

| Action | Other fields | Effect |
|---|---|---|
| `split` | `member_id` | Move one whole track or signal into a new closed visit. Both visits must retain activity. |
| `merge` | `target` (visit UUID), `target_revision` | Move all members, including gap markers, into the target. Omit the empty source from history lists. |

Success returns 200 with `{schema_version: 1, visit_id}` naming the destination.
Both revisions and the move history change atomically. The visits must be
closed and compatible in camera, capture run, epoch and configuration.
Return 403 for denied edits, 409 for changed, active or unavailable visits
and 422 for invalid input, duplicate tracks or incompatible groups.
After an edit, conflict or lost reply, discard any open media and reload
history. Never resubmit a write automatically.

### Camera calibration simulator

CAM-12b adds `POST /api/camera-calibration` to the trusted dashboard.
The [agent](../services/agent/selene_agent/api/camera_calibration.py)
creates a separate fake Home Assistant number entity for each run. The
simulator has no HA connection, device selection, setup credential or
paired equivalent. Keep it separate from [camera health](#camera-health)
and [profile edits](#dashboard-camera-setup).

Send `X-HavenCore-Dashboard: camera-calibration`, matching Origin and
no Authorization header. Use at most 2 KiB of JSON with `schema_version: 1`
and one `action`. Keep run and review tokens in memory and out of URLs.
Replies are private and never cached.

| Action | Additional fields | Result |
|---|---|---|
| `start` | `example` from `entry`, `garden`, `path`, `drive` or `gate` | New run with advice for one synthetic camera. No write. |
| `read` | `run` | Cancel any review and read the setting again. Reconcile an uncertain write. |
| `review` | `run`, `expected` revision, proposed `operation` (`apply` or `restore`) and `mode` | Fresh preview and one-use `review` bound to the complete setting, change and simulated response. Valid for up to 90 seconds. |
| `confirm` | `run`, `review`, `approved: true` | Consume the review, recheck the setting and attempt one step. Verify the value and revision by reading back. |

Every successful response includes `schema_version: 1`, `simulation: true`,
`run`, `status`, `timed_out` and `preview`. The preview contains `current`
(camera, entity, control, value, minimum, maximum, step, revision,
writable and affected automations), `baseline` and nullable `change`
(operation, target and projected counts). Delay uses milliseconds.
Sensitivity uses device levels. Compare `detected` out of `visitors`
and `false_triggers` out of `distractions` on the same synthetic samples.
Clients cannot supply control values, entities or automation IDs.

- In `normal` mode, status starts at `ready`. Only verified `applied`
  changes offer a restore. A restore requires a new review against
  that revision and returns `restored` after verification.
- `timeout` loses the acknowledgement. The agent sets `timed_out` and
  checks the device once. `offline` loses the first readback and returns
  `unavailable` with a null preview. After a lost reply, use `read` only.
- `conflict` simulates a competing edit before the write. `mismatch`
  simulates a different readback. Either status blocks further changes
  to this example. Start a new run to rehearse again.

A read, a new review or a confirmation invalidates the previous review.
Return 403 for dashboard violations, 413 for oversized bodies and 422
for invalid commands. On 409 discard the review and read again. On
410 restart the example. Each process keeps up to 128 runs in memory.
A run expires after 15 minutes or earlier on eviction or restart.

### Dashboard camera overview

[All cameras](services/camera/runbook.md#first-run) uses the existing HA
connection and agent database. Use a restricted admin network. This
dashboard has no login. These three routes require
`X-HavenCore-Dashboard: cameras`, no Authorization and the same browser
origin checks as [setup](#dashboard-camera-setup). PUT requires Origin.
Replies are private and uncached. No paired or display grants are involved.

| Request | Behavior |
|---|---|
| `GET /api/cameras/overview` | Union of HA camera states, camera registry entries and previously configured locations or still permissions. Deduplicates by exact HA entity. Returns `cameras`, `zones`, `states_available`, `registry_available` and `settings_available`. No media or writes. |
| `PUT /api/cameras/{entity}/preview` | Send `{"enabled":true,"source_revision":"…"}` with this row's revision or `{"enabled":false}` to withdraw access even during an HA outage. Returns `camera_entity` and `preview_enabled`. Each permission starts off and persists in `agent_state`. No image request. |
| `GET /api/cameras/{entity}/snapshot` | Recheck the saved choice, identity and availability. Fetch one HA proxy JPEG up to 8 MiB without redirects. Recheck the choice after download. No URL, worker masks, storage or automatic refresh. |

Each row contains `camera_entity`, `name`, `status`, optional
`sensor_entity`, `zone`, `zone_label`, `preview_enabled`, `preview_changed`
and an opaque `source_revision`. Availability reflects HA metadata only.
Other states are `off`, `disabled`, `unavailable`, `missing` and
`unverified`. Missing registry access can hide disabled entities.
A legacy person sensor is a hint only. Discovery never infers a stream
role or publishes a worker configuration.

The revision checks the entity and any registry and device IDs seen
at discovery. Without registry identity only the entity name is available.
Withdraw access before replacing or reusing IDs. If identity changes,
verify the camera, disable stills and enable again. Denials return 403,
changed or unavailable sources can return 409, invalid requests 422 and
service failures 502 or 503. Refresh after an uncertain save.
[Location changes](#cameras-zone-mapping) remain independent.

### Dashboard camera setup

Use [dashboard overview](#dashboard-camera-overview) even when shadow is off.
CAM-08e adds `GET /api/camera-setup` and `POST /api/camera-setup`. Keep
these on the trusted dashboard network. Send `X-HavenCore-Dashboard: camera-setup`
without Authorization. Only same-origin browser requests are accepted.
POST requires a matching Origin. Replies use private no-store caching.
The agent calls `GET` or `POST /v1/setup` with the [dedicated setup
credential](../services/camera/README.md#dashboard-camera-setup).
Only the supervisor mounts those private handlers. Authorize phones
separately through [paired camera setup](#paired-camera-setup).
[Camera locations](#cameras-zone-mapping) and the face service stay independent.

GET returns `schema_version: 1`, active `revision`, the latest 50 revision
numbers and names in `history`, `profiles`, host `limits`, `backend`, `storage`
and `cameras`. Each camera has an ID, adapter, logical input choices,
capabilities, mask count, editable `draft`, active `effective` values with
origins and worker `health`. An unused binding has no effective settings.
A paused camera has no worker. The agent adds `devices`, up to 64 HA
device groups of up to 128 camera, sensor, event and setting entities
with availability and any logical mappings. Null indicates unavailable
discovery. The response omits endpoints, registry IDs, arbitrary state
attributes, credentials, raw samples and microphone references.

POST takes at most 64 KiB of JSON. Send `schema_version: 1`, the current
`expected` revision, exact service `camera` and an `action`.

| Action | Additional fields and result |
|---|---|
| `test` | Send `role` (`sub` or `main`) and the draft to honor its role swap. Check one approved file or briefly open one private RTSP feed, even if paused. Returns role, width and height only. |
| `preview` | Send a lowercase revision `name` and either `draft` or an earlier `restore` revision. Returns `before`, `after`, `previous_examples`, `examples`, aggregate `fps` and `ring_mib`, retention `usage`, `keep_readers` and a `review` proof. A blocked restore returns a reason and no proof. No inputs start. |
| `publish` | Repeat the reviewed request with the new action and returned `review`. The proof binds the supervisor, camera, revision, name, restore target and validated result. Recheck capabilities, then advance the active pointer. A draft starts or resumes the selected camera. A restore preserves the saved enabled state subject to current restrictions. |
| `pause` | No draft or proof. Immediately publish a disabled camera, stop its shadow inputs and clear temporary buffers. Both writes return the new `revision`. |

Start from the returned draft. Choose a `profile`, optional new reusable
`save_profile`, explicit `capture` overrides and nullable `min_score`.
Omit individual overrides or set the score to null to inherit.
Use `ha_inputs` with approved logical IDs and labels, `reverse_streams`
for paired files or RTSP feeds, `listen` and selected `sounds` for local analysis,
`max_bytes` for the camera allowance and `retention` seconds for each
of `known`, `unidentified`, `thumbnail` and `clip`. See the
[settings schema](../services/camera/haven_camera/settings.py) for bounds.
New profile and revision names use 1–48 lowercase letters, digits or
underscores, starting with a letter. Keep names free of private data.

For [private RTSP](../services/camera/README.md#private-rtsp-inputs),
`adapter` is `rtsp` and `video` is true. `main` means a second input is
bound. Positive pre-roll requests it. Swap both roles and their timing
with `reverse_streams`. HA labels `main` and `sub` only report availability.
No client supplies a URL, file reference or calibration. A probe needs two
fresh ordered samples in one epoch within the reader deadline. Publication
probes changed readers before switching. A failed probe returns 422 and
leaves the active revision unchanged.

#### Camera geometry and replay

CAM-08f adds `draft.geometry` for video cameras. Omit the entire field to
preserve geometry. Send all three lists to replace it, up to 16 shapes
per type. Each shape needs a unique ID within that type using the revision
name format. The following fragment uses normalized X and Y coordinates.

```json
{
  "zones": [{"id":"porch","polygon":[[0.3,0.2],[0.7,0.2],[0.7,0.8],[0.3,0.8]]}],
  "masks": [{"id":"window","polygon":[[0.8,0],[1,0],[1,0.4],[0.8,0.4]]}],
  "lines": [{"id":"gate","points":[[0.4,0.1],[0.4,0.9]]}]
}
```

Keep any zone `min_score`. Polygons take 3–32 ordered vertices and lines
take two distinct endpoints. Camera-level `host_masks` contains read-only
arrays of exclusion vertices. Both exclusion lists apply in source
coordinates. When `projected` is true, zones and lines use a separate
calibrated plane. Setup leaves that calibration in place. The snapshot's
`spatial` flag indicates whether spatial analysis is enabled. Restoring
setup leaves all current shapes intact.

Optionally send a top-level `replay` object on preview and publish. Its
defaults are `{"axis":"x","offset":0.5,"reverse":false}`. The walk moves
along `x` or `y`, holding the other source coordinate at `offset` (0–1).
The review proof binds these choices and the validated settings.
Video previews return `replay.before` and `replay.after`, each null for
an inactive camera or an object with `samples`, `masked`, `outside` and
ordered [spatial facts](../services/camera/README.md#spatial-rules)
in `facts`. Times start at zero in milliseconds. `mask_changed` flags
invalidation of the previous media policy. `may_uncover` warns when an
old exclusion polygon no longer appears unchanged. Review both warnings
before publishing. The preview uses no camera frames or stored visits.

A 422 indicates invalid settings or failed preparation. On 409, missing
reply or service failure, refresh and inspect history before starting a
new preview. Never automatically repeat a write.

### Paired camera setup

CAM-08g adds the following HTTPS routes under
`/api/companion/pairing/camera-setup`. Send the personal phone bearer,
omit the dashboard marker and use `schema_version: 1`. Responses are
private and non-cacheable. Shared displays are denied. Grant
[Camera setup](companion-pairing.md#phone-camera-setup) independently
of visits, people, sound, snapshots and live streams. The `/me` scope
list is unchanged.

| Request | Projection |
|---|---|
| `GET /access` | `config_cameras` lists granted camera service IDs even when the supervisor is offline. Empty access returns 403. |
| `GET ?camera={id}` | Active `revision`, earlier revision numbers in `history` from the latest 50 entries, `profiles` containing built-in and current IDs, and one `camera` with its draft, effective values, approved input choices, video and sound capabilities, projection flag and fixed masks. No HA discovery, health, storage totals, other cameras or revision names. |
| `POST` | Use the [dashboard action fields](#dashboard-camera-setup) and [geometry](#camera-geometry-and-replay) with the exact `camera` ID and `expected` revision. Maximum 64 KiB. Each result includes that camera ID. |

For `fixture` and `rtsp`, `test` returns role and dimensions only.
An explicit test can open the selected input even while paused. A named `preview` compares
either a draft or a single-camera restore. Choose a listed profile as
the base. A new `save_profile` creates a reusable profile without editing
an existing one. Preview returns `before` (null for an unused binding),
`after`, sample lists, reader and mask flags, replay, a boolean `blocked`
and an opaque `review`. No aggregate costs or evidence counts. A blocked
restore has no proof. The agent holds one review per phone for up to
120 seconds in memory. It binds the exact body except action and proof
to the private supervisor review. A restart or worker change requires
a fresh preview.

Repeat the reviewed body with action `publish` and the returned proof
once. A confirmed `pause` uses just version, camera, expected revision
and action. The agent rechecks grants after loading the setup catalog,
before dispatch and after the supervisor replies. Both writes return
the new `revision`. Re-read that revision and verify the effective
settings and geometry. On 401 or 403 discard private state. On 409,
interruption or uncertain outcome, reload before a new review. Never
retry a write automatically. A 422 indicates invalid settings or failed
preparation. Older servers may lack these routes. Do not fall back to
the dashboard.

### Camera rules and recipients

CAM-10b stores one [dry-run policy](services/camera/design.md#configure-camera-rules)
per camera service ID in the agent. No camera, notification or automation
operation follows a save. The policy revision is independent of setup.

| Route | Authorization and result |
|---|---|
| `GET /api/camera-rules?camera={id}` | Trusted dashboard only. Use the [setup](#dashboard-camera-setup) origin checks with `X-HavenCore-Dashboard: camera-rules` and no bearer. Requires the setup catalog. Returns `schema_version:1`, `camera`, `revision` (0 for an empty policy), `settings` and eligible `options`. |
| `POST /api/camera-rules` | Same marker and matching Origin. Preview or save a policy with the complete selected `targets` array. An empty list removes all recipients and phone editors. |
| `GET /api/companion/pairing/camera-rules/access` | Personal phone bearer over HTTPS only, no dashboard marker. Returns `schema_version:1` and separate `edit` and `receive` camera ID lists. Both can be empty. No changes to `/me`. |
| `GET /api/companion/pairing/camera-rules?camera={id}` | Same bearer. Returns version, camera and revision. Only editors get `settings`. Only invited recipients get their own `opted_in` boolean. No device list. |
| `POST /api/companion/pairing/camera-rules` | Editors may preview and save without `targets`. An invited phone may separately set its own consent. No shared display access. |

Every option has a display `label`, optional room `area`, `selected`,
`opted_in` and a `target` with `pairing_id`, `kind` and `assignment`.
Copy only the target when selecting. Kinds are `editor` (per-camera setup),
`phone` (visit history) or `room` (assigned display with room alert
authority). Only the room target has a non-null assignment UUID. Choose
up to 128 distinct targets. The [owner guide](companion-pairing.md#camera-rules)
explains what each choice permits.

Example dashboard preview for an unconfigured policy with no recipients.

```json
{
  "schema_version": 1, "action": "preview", "camera": "entry", "expected": 0,
  "settings": {
    "schema_version": 1, "delivery": "dry_run", "timezone": "UTC",
    "quiet_hours": {"start": "22:00", "end": "07:00"},
    "rules": [{
      "id": "porch_wait", "camera": "entry", "zone": "porch",
      "when": {"class": "person", "modes": ["away", "sleeping"], "dwell_s": 30},
      "action": {"kind": "notify", "priority": "high"}
    }]
  },
  "sample": {"at": "2030-01-10T23:00:00Z", "rule": "porch_wait"},
  "targets": []
}
```

Use the [v1 policy fields](services/camera/design.md#replay-household-rules)
plus optional `quiet_hours` in the same format as `sleep`. All rules must
name the same camera. Supply an offset-aware sample time and an optional
draft rule ID. Without one, compare a lone unresolved person. The response
includes version, camera, revision, a short-lived `review` and six `cases`.
Each contains `case`, `before` and `after`. Each side includes household
context, facts, winning rule if any, outcome, ordered checks, active
`quiet` flag and `effective` outcome. Quiet hours include the autonomy
default and the policy window. CAM-14h adds two read-only checks.

- Top-level `unsupported` maps each affected proposed rule ID to its first
  unavailable condition (`object`, `sound`, `sensor`, `contact`, `identity`,
  `zone`, `dwell` or `line`). An empty object means all rule inputs are
  configured. Null means no current capability report. Older responses
  can omit the field. Never infer delivery from a successful check.
- Each result includes `facts_blocked`. When the sample or that policy
  needs unavailable inputs, or the check is unavailable, it is true.
  Either this flag or quiet hours reduces a synthetic notification,
  priority or digest to effective history. The raw `outcome` remains
  visible for explanation.

A save rechecks the capabilities bound to the proof. Changes return
409. Unverified and unsupported saves can retain targets and preferences
but require a new successful comparison and save before activation.
No client sends the check results back.

For `save`, repeat the reviewed fields with the changed action and the
returned proof within five minutes. For phone consent send only
`schema_version:1`, `camera`, `expected`, `action:"consent"` and boolean
`opted_in`. Both writes return version, camera and the next revision.
Read back before reporting success. If a reply is lost, refresh without
retrying the write. A 409 requires fresh state and review. Missing or
revoked credentials return 401, denied grants 403, unknown catalog
cameras 404, bodies over 256 KiB 413 and invalid fields 422. Do not cache.

### Camera alert pickup

CAM-10c and CAM-10d provide two separate inboxes under `/api/companion/pairing`.
Use the matching HTTPS bearer, no dashboard marker and no cache. They
start empty. [Operator activation](companion-pairing.md#camera-alerts)
is independent of saving a policy and of registering a hint endpoint.

| Route | Result |
|---|---|
| `POST /camera-alerts` | Personal bearer. Send `{"endpoint":"https://ntfy.example.invalid/topic"}` for a single topic on the configured trusted origin, or `{"endpoint":null}` to unregister. A non-null endpoint requires at least one accepted invitation with current visit access. Returns 204. |
| `GET /camera-alerts` | Personal bearer. Current alerts for this phone, including posted receipts. A phone needs its own accepted invitation and exact visit grant. A sound trigger requires sound access. An identity condition requires people access. |
| `DELETE /camera-alerts/{delivery_id}` | Record that this phone posted the notification. Returns 204, including repeated, expired, unknown and superseded IDs. The alert stays in the snapshot until expiry or withdrawal. |
| `GET /display/{assignment}/camera-alerts` | Display bearer. Only the selected room assignment with current alert authority. Returns undismissed public messages. Separate from HA automation alerts. |
| `GET /display/{assignment}/camera-alerts/{delivery_id}/frame` | One no-store JPEG from the separately approved public HA camera. Requires a live, undismissed delivery for this display and assignment. Returns 410 if the preview is unavailable. |
| `DELETE /display/{assignment}/camera-alerts/{delivery_id}` | Dismiss that public occurrence on that assignment. Idempotent 204. |

GET returns `schema_version:1`, `pairing_id` and `items`. The room also
receives its `assignment`. Each item contains UUIDs `id` and `delivery_id`,
`observed_at` and `expires_at`. Timestamps include a UTC offset. Use `id`
for replacement. A priority escalation issues a new delivery ID. An old
receipt cannot acknowledge its replacement.

- The phone envelope adds `can_register`. True means the phone has at
  least one accepted invitation with current visit access. This permits
  registering an endpoint even before operator activation. Older agents
  may omit the flag. Treat absence as false.
- Phone items also include `camera`, `visit_id`, `label`, `outcome` (`notify`,
  `priority` or `digest`), integer `count` and boolean `posted`. Count is
  one for an immediate alert. Each hourly digest counts matching subjects
  and points to the latest included visit. Immediate items expire five
  minutes after observation and digests 15 minutes after the hour.
  Fetch [current visit details](#authorized-camera-visits) separately.
- Rooms receive the common fields and `message` set to “Camera activity”.
  Lifetime is 45 seconds from observation. No digest, urgency, camera ID
  or visit reference. Only a separately approved event adds `preview: true`.
  The frame handler rechecks current pairing, assignment, rule revision,
  role, owner mapping, expiry, pause and dismissal after downloading.
  The paired `GET /display` adds two independent capability flags
  `camera_alerts` and `camera_previews`. Both default to false. Neither
  changes the older automation flags `alerts` and `alert_camera`.
- The optional ntfy payload is exactly `{"type":"camera_hint"}`. It
  carries no address, topic override, content or identifiers. Reconcile
  over HTTPS on resume and after a lost reply. A hint conveys no authority.

Missing or invalid bearer returns 401, wrong role, marker, transport or
disallowed endpoint 403, changed assignment 409 and paused pickup 503.
Refresh the complete snapshot to reconcile grants and receipts. No new
`/me` scopes. [Android handoff](../../havencore-companion-app/docs/wire-protocol.md#camera-alerts).

### Cameras (zone mapping)

`/api/cameras/*` manages the camera-to-zone map the autonomy engine reads
when triaging camera/sensor events. Zones are free-text slugs
(`front_door`, `backyard`, `driveway`, `side_yard`, …) — the LLM reasons
about zones, not raw HA camera entity_ids, so the same notification
logic generalizes across deployments. Backed by the `camera_zones`
Postgres table; updates fan out via `LISTEN/NOTIFY` so the autonomy
engine's in-memory zone cache refreshes without a restart. Backs the
`/cameras` SvelteKit page. See
[autonomy/cameras.md](services/agent/autonomy/cameras.md) for the
end-to-end flow.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `GET`    | `/api/cameras` | Returns `{cameras: [...], zones: [...]}`. `cameras[]` is the legacy person-sensor list (proxied from face-rec's `/api/cameras`) left-joined with `camera_zones` — each row is `{camera_entity, sensor_entity, camera_exists, current_state, zone, zone_label, notes, updated_at}`. Orphan rows whose entity_id is no longer reported by face-rec are still included so they can be cleaned up. `zones[]` is the distinct list of in-use zone slugs for autocomplete |
| `PUT`    | `/api/cameras/{entity}/zone` | Upsert with `{zone: string, zone_label?: string, notes?: string}`. Omit notes to preserve them or send null to clear. `entity` is the HA camera entity_id (e.g. `camera.front_duo_3_clear`); the path uses FastAPI's `:path` converter so `.` is preserved |
| `DELETE` | `/api/cameras/{entity}/zone` | Clear the assignment. Returns `{camera_entity, deleted: bool}` |

### Dashboard permissions

The [Permissions page](companion-pairing.md#dashboard-permissions) uses
`/api/permissions`. It has **no login**. Require a trusted network.
The dashboard sends `X-HavenCore-Dashboard: permissions`. Writes require
a matching browser origin. The agent rejects cross-site browser requests
and requests carrying an Authorization header. These checks do not
authenticate a person. Keep the API behind the same boundary as the UI.

| Request relative to `/api/permissions` | Result |
|---|---|
| `GET` | Device IDs, active grants, roles, dependencies and current revision |
| `GET /catalog` | Home Assistant areas and eligible target metadata |
| `POST /invite` | One-use invitation with expiry |
| `PUT /devices/{id}` | Replace access for one pairing, including individual targets and explicit new stream confirmations |
| `POST /devices/{id}/revoke`, `DELETE /devices/{id}/editor` | Revoke a pairing or end a kiosk editor session |
| `POST /roles`, `PUT /roles/{id}`, `DELETE /roles/{id}` | Create, update all assignments atomically or detach and delete |

For every mutation except invitation issuance, include the inventory
`revision` in the JSON body. On a stale revision (409), reload the inventory
and review changes again. Phone and kiosk credentials keep the existing
paired API below. The permission inventory omits bearer tokens, invitation
codes, push endpoints and private reminder contents.

### Paired companion API

All paths in this table are relative to `/api/companion/pairing`. Use
[trusted HTTPS](companion-pairing.md#https-prerequisite). Send one
`Authorization: Bearer` header with the invitation for enrollment and
the returned device credential for subsequent app requests. Speaker
downloads use their own short-lived URL and source address check.
Keep credentials, playback paths and payloads out of logs.

| Requests | Access and behavior |
|---|---|
| `POST /enroll`, `GET /me` | [Owner invitation](companion-pairing.md#dashboard-permissions), one-time credential disclosure and current identity |
| `GET /reminders`, `POST /reminders`, `DELETE /reminders/{delivery_id}`, `POST /reminders/{task_id}` | [Recipient history, pickup, posting receipt and task outcome](companion-pairing.md#done-and-snooze-hc-05) |
| `GET /home`, `POST /home` | [Household inventory and exact authorized controls](companion-pairing.md#room-access-hc-12) |
| `GET /speakers`, `POST /speakers/wake`, `POST /speakers/{play_id}`, `GET /speakers/{play_id}`, `POST /speakers/{play_id}/stop`, `GET /audio/{key}`, `HEAD /audio/{key}` | [Direct HA speaker playback and media fetch](companion-pairing.md#speaker-playback-hc-13) |
| `POST /memory`, `POST /memory/sources`, `GET /memory/count`, `POST /memory/change` | [Search, sources, counts and reviewed changes](companion-pairing.md#memory-access-hc-14) |
| `GET /automations`, `GET /automations/runs`, `POST /automations/forecast`, `POST /automations/change` | [Schedules, traces, management and household pause](companion-pairing.md#automation-access-hc-15) |
| `POST /automations/runs/{run_id}/review`, `POST /automations/runs/{run_id}/decide` | [Time-limited review proof and one decision](companion-pairing.md#paired-requests) |
| `GET /visits/access`, `GET /visits`, `GET /visits/{visit_id}`, `GET /visits/{visit_id}/paths`, `GET /visits/{visit_id}/evidence/{evidence_id}` | [Scoped history, paths and evidence](#authorized-camera-visits) for personal phones |
| `POST /visits/ask` | [Private camera history questions](#private-camera-history-questions) for one authorized camera |
| `GET /visits/{visit_id}/analysis` | [Optional movement and evidence analysis](#private-visit-analysis) for one closed visit |
| `GET /camera-alerts`, `POST /camera-alerts`, `DELETE /camera-alerts/{delivery_id}` | [Private camera alerts](#camera-alert-pickup), optional endpoint and posting receipt |
| `GET /display/{assignment}/camera-alerts`, `DELETE /display/{assignment}/camera-alerts/{delivery_id}`, `GET /display/{assignment}/camera-alerts/{delivery_id}/frame` | [Assignment-bound camera messages](#camera-alert-pickup), dismissal and optional public JPEG |
| `GET /camera-rules/access`, `GET /camera-rules`, `POST /camera-rules` | [Camera policies and private opt-ins](#camera-rules-and-recipients) for selected personal phones |
| `GET /camera-setup/access`, `GET /camera-setup`, `POST /camera-setup` | [Camera setup](#paired-camera-setup) for individually authorized personal phones |
| `GET /cameras`, `GET /cameras/{entity}/snapshot` | [Owner-selected cameras](companion-pairing.md#camera-and-people-access-hc-16) |
| `GET /people`, `GET /people/{person_id}`, `GET /people/{person_id}/images/{image_id}`, `GET /detections`, `GET /detections/{event}/snapshot`, `POST /detections/{event}/review` | [Household profiles and detections with separate review permission](companion-pairing.md#private-images-and-review) |
| `GET /detections?unknowns=true&grouped=true&limit=100` | [Grouped history](companion-pairing.md#private-images-and-review) uses household people read. No camera or state filters in this mode. |
| `GET /detections/{event}/related/v1`, `POST /detections/{event}/related/v1`, `POST /detections/cleanup/v1` | [Suggestions, selected reviews, undo and cleanup counts](services/face-recognition/README.md#grouped-reviews) require `people_review`. No paired deletion. |
| `GET /people/{person_id}/gallery/v1`, `POST /people/{person_id}/gallery/v1` | [Coverage and guided enrollment](#guided-enrollment) for personal phones. Separate review and capture grants. |
| `GET /detections/{event}/review/v2`, `POST /detections/{event}/review/v2` | [Versioned review](services/face-recognition/README.md#versioned-detection-review) requires `people_review` on a personal phone. |
| `GET /operations/provider`, `GET /operations/metrics` | [Read-only provider and household metrics](companion-pairing.md#operations-access-hc-17) |
| `POST /display/dashboard` | [Revision-checked publication and initial assignment](companion-pairing.md#dashboard-publication-hc-28) |
| `POST /display/editor`, `DELETE /display/editor` | [Open or close this display’s editor](companion-pairing.md#kiosk-editor-hc-27). HC-38 sends an empty POST with the display bearer after local PIN unlock. DELETE uses the bearer and matching `X-Display-Editor` and returns 204. |
| `POST /display/catalog` | [Restricted owner inventory](companion-pairing.md#kiosk-editor-hc-27) with the display bearer and active `X-Display-Editor` |
| `GET /display`, `POST /display` | [Assigned room](companion-pairing.md#shared-display-access-hc-19) or [published selection](companion-pairing.md#dashboard-publication-hc-28) with [revision-checked power, brightness, fan speed and thermostat controls](companion-pairing.md#display-controls-hc-33) and [area checks for kiosk requests](companion-pairing.md#published-kiosk-requests-hc-34). Camera rows can include [`stream_since_revision`](companion-pairing.md#live-kiosk-cameras-hc-35) to check local consent after missed revisions. |
| `POST /display/conversation` | [Ask Selene](#kiosk-conversations) on an assigned display with `voice_chat: true`. Returns speech or proposals for tap review. Device writes still require `POST /display`. |
| `GET /receivers`, `POST /receivers/receive`, `POST /receivers/{play_id}/fetch`, `POST /receivers/{play_id}`, `GET /receivers/{play_id}`, `POST /receivers/{play_id}/stop` | [Android audio, receiver heartbeat and room context](companion-pairing.md#android-receivers-and-room-requests-hc-21) |
| `GET /display/{assignment}/alerts`, `POST /display/{assignment}/alerts/{event_id}/dismiss`, `GET /display/{assignment}/alerts/{event_id}/frame` | [Room alerts and event-bound camera previews](companion-pairing.md#household-alerts-hc-24) |
| `POST /display/catalog` with `cameras_only:true`, `POST /display/cameras/select` | [Stage one live camera](companion-pairing.md#live-kiosk-cameras-hc-35) with the display editor before publishing |
| `POST /display/streams`, `GET /display/streams/{stream_id}/{resource}`, `DELETE /display/streams/{stream_id}` | [HLS video with optional multiplexed AAC-LC](companion-pairing.md#live-kiosk-cameras-hc-35) for one published camera. Require the display bearer for every playlist, initialization file, segment and key. |
| `POST /display/report`, `GET /displays`, `POST /displays/{target}` | [Local consent, owner phone reports and appearance edits](companion-pairing.md#remote-display-management-hc-25). A 202 means queued. Verify the next report. |

### Kiosk conversations

Send `POST /api/companion/pairing/display/conversation` only when
`GET /display` advertises `voice_chat: true`. Use the display bearer
over HTTPS. Omit dashboard and editor headers. Each request stands alone.

| JSON field | Contract |
|---|---|
| `assignment`, `revision` | Current assignment UUID and integer dashboard revision. Legacy assignments use revision zero. |
| `selection` | Up to 64 selected entity IDs. The agent intersects these with a fresh authorized display read and excludes cameras. |
| `question` | Nonblank text up to 1,000 characters. |
| `history` | Optional array of up to six objects with `question` and `answer`, oldest first. Answers are limited to 480 characters. |
| `online` | Optional boolean, default false. Allows one configured public information lookup. |

Verify `pairing_id`, `assignment` and `revision` in the reply. Expect
either an `answer` or proposed `commands`. When `together` is true, review
the power changes as a group. Otherwise present the choices individually.
Only a confirmed command goes to `POST /display`. Never execute text
from the answer. A stale assignment or revision returns 409. Refresh
the display and discard pending choices. A model failure can return
503. Do not automatically replay a turn. See the [Android contract](../../havencore-companion-app/docs/wire-protocol.md#kiosk-voice).

### Image options and prompt enhancement

Healthy `GET /api/comfy/health` responses include `aspect_ratios`, an ordered
array of objects such as `{"ratio":"4:3","width":1152,"height":864}`, and
`enhance`, a boolean indicating local rewrite support. The health check
probes ComfyUI and checks local configuration. It does not call the LLM.

The dashboard, mobile job and enhancement endpoints accept the optional
`aspect_ratio` string. Use `1:1` (default), `4:3`, `3:4`, `3:2`, `2:3`, `16:9`
or `9:16`. The [server selects the dimensions](services/text-to-image/README.md#aspect-ratios).
An unknown ratio returns 422 before generation. Omit the field for older agents.

`POST /api/comfy/enhance` accepts JSON with a nonblank `prompt` (up to
4,000 characters) and optional `aspect_ratio`. It returns `{"prompt":"…"}`
for review. No image, chat turn or job grant is created. The caller sends
the accepted text in a separate generation request. This trusted-network
endpoint needs no credentials. Android requires HTTPS. A 503 indicates
missing local configuration. A 502 indicates a timeout, provider error or
invalid suggestion, including a mismatch in quoted text. Keep the original
draft and allow generation without enhancement.

The server makes one fresh attempt after an invalid or truncated completion.
Both attempts use the same local model and share a 45-second deadline.
Transport errors, HTTP failures and timeouts end the request. Only a
valid preview reaches the caller. The original brief remains editable.

### Mobile image jobs

A healthy `GET /api/comfy/health` response reports `job_grants: true`
over HTTPS. Creation is open to callers on the trusted network over HTTPS. The
returned bearer token grants access to one job's temporary agent copies.
Keep ComfyUI, dashboard jobs and static outputs private. The agent stores
up to 32 jobs in memory for at most one hour from submission. Eviction or
restart can end access sooner.

Mobile jobs and the dashboard use the same [Qwen-Image 2.1 workflow](services/text-to-image/README.md)
as Selene. Both default to 1024 × 1024, 25 steps and a random seed.
Seed zero is valid. Both endpoints accept `negative_prompt` from older
clients and ignore it. Mobile jobs do not accept a workflow selector.

| Method | Endpoint | Result |
|---|---|---|
| POST | `/api/comfy/jobs` | Send `prompt` and optional `aspect_ratio`, `seed` and `steps` (1–100). Returns 202 with `job_id`, `status` and `access_token`. A full queue returns 503. |
| GET | `/api/comfy/jobs/{job_id}` | With job bearer, read `pending`, `done` or `error`, elapsed time and image URLs |
| GET | `/api/comfy/jobs/{job_id}/outputs/{index}` | Send the same bearer to retrieve one PNG |
| DELETE | `/api/comfy/jobs/{job_id}` | With job bearer, revoke access (204). ComfyUI can still finish queued work. |

### Push registration (companion-app)

`/api/push/register` is the agent's inbound registration surface for
[UnifiedPush](https://unifiedpush.org/) endpoints — used by the
[`havencore-companion-app`](https://github.com/ThatMattCat/havencore-companion-app)
to deliver general alerts and ad-hoc agent
messages to a phone without keeping a WebSocket open. Endpoints are
self-contained URLs produced by the user's distributor (typically the
ntfy Android app). General fan-out uses these URLs directly.
[Private reminder hints](companion-pairing.md#private-reminders-hc-04) use a separate origin setting. See the
[companion-app integration](integrations/companion-app.md) walkthrough
for the end-to-end flow and setup checklist.

These legacy routes rely on trusted network access. They do not use paired credentials. Backed by the `push_devices` Postgres table.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/push/register` | Upsert a device. Body: `{device_id: <uuid>, device_label: string, endpoint: string, platform?: "android"}`. `endpoint` must be `http(s)://...`. Always upserts on `device_id` — re-registering with a rotated endpoint replaces the prior row. Returns `{"ok": true}`. 400s on malformed `device_id` (must be UUID) or non-`http(s)` endpoint |
| `DELETE` | `/api/push/register/{device_id}` | Remove a registered device. Returns `{"ok": true}` on success or 404 `{"detail": "device not registered"}` if the row doesn't exist (companion app treats 404 as success) |
| `GET`  | `/api/push/register` | List all registered devices: `{devices: [{device_id, device_label, endpoint, platform, registered_at, last_seen_at}, ...]}`. Debug endpoint; no dashboard UI |

When the autonomy engine fires with `_notify_channel = "ntfy"`, the
`NtfyFanoutNotifier` reads this table at send-time and POSTs the
[wire-format envelope](integrations/companion-app.md#wire-format) to
every registered endpoint. Devices added between dispatches are picked
up on the next fire without an engine restart.

### Companion-app uploads

`/api/companion/upload` is the inbound endpoint for the companion
app's camera round-trip flow: when the LLM calls `take_photo` /
`identify_object_in_photo` / `read_text_from_image` / `who_is_in_view`,
the orchestrator emits a `device_action` frame on `/ws/chat`, the
phone captures a photo, and POSTs the JPEG back here. The agent
stashes the bytes in an in-memory `BlobStore` (10 MiB cap, 10-minute
TTL by default) and resolves a `tool_call_id`-keyed `asyncio.Future`
so the orchestrator's awaiting `_handle_companion_camera()` can
return a structured tool result (or chain to vision / face
recognition) for the LLM. See
[device-action.md → Camera tools](services/agent/tools/device-action.md#camera-tools)
for the end-to-end flow and
[configuration.md → Companion-app camera tools](configuration.md#companion-app-camera-tools)
for the env vars (`COMPANION_PHOTO_UPLOAD_TIMEOUT_SEC`,
`COMPANION_BLOB_TTL_SEC`, `COMPANION_BLOB_MAX_BYTES`).

These legacy routes rely on trusted network access. They do not use paired credentials.

| Method | Endpoint | Purpose |
|--------|----------|---------|
| `POST` | `/api/companion/upload` | Multipart upload from the companion app. Required form fields: `tool_call_id` (must match an `id` the agent emitted in a `device_action` frame and is currently awaiting), `file` (the JPEG, ≤ `COMPANION_BLOB_MAX_BYTES`). Optional: `device_id` (mirror of the WS `device_name` for logging). Returns `{ok: true, image_url, expires_at}`. **410** when no orchestrator is currently awaiting `tool_call_id` (the per-tool timeout already fired or the LLM never asked for a photo). **413** if the file exceeds the cap. **400** on empty file |
| `GET` | `/api/companion/blob/{token}` | Streams a previously-uploaded blob back to the caller. Used by the in-process vision pipeline to fetch the captured image. The face-identify chain (`who_is_in_view`) reads the same bytes directly from the `BlobStore` in-process — it does not hit this endpoint. **404** when the token is unknown or expired. The token is opaque (`secrets.token_urlsafe(24)`), minted by the upload endpoint and embedded in `image_url` |

Tool-result shape returned to the LLM after a successful upload (and
optional vision chain) is documented in the
[device-action tool reference](services/agent/tools/device-action.md#tool-inventory).

### WebSockets

| URL | Direction | Purpose |
|-----|-----------|---------|
| `/ws/chat` | bidirectional | Streaming chat with `thinking`, `tool_call`, `tool_result`, `reasoning`, `metric`, `done`, `error`, `summary_reset`, `device_action`, and `avatar_state` events. `device_action` frames (`{"type":"device_action","action":"set_alarm","args":{...},"id":"<tool_call_id>","device_id":"<session device name or null>"}`) are a companion-app side-channel: emitted in addition to the normal `tool_call`/`tool_result` pair whenever the executed tool name is in `orchestrator.DEVICE_ACTION_TOOLS` (`set_alarm`, `take_photo`, `identify_object_in_photo`, `read_text_from_image`, `who_is_in_view`). For tools in `PRE_EXECUTE_DEVICE_ACTION_TOOLS` (the camera tools) the frame ships *before* the tool body runs — the handler awaits an upload future that depends on the phone seeing the frame; for `set_alarm` it ships right after `tool_result`. The companion app's `DeviceActionDispatcher` fires the matching platform intent (`AlarmClock.ACTION_SET_ALARM`) or launches the camera capture flow; older app builds without `device_action` support drop the frame silently via the existing `ParsedFrame.Unknown` path. The frame is not persisted (no `conversation_histories` row, no `turn_metrics`) and not surfaced to `/api/chat` or `/v1/chat/completions`. See [tools/device-action.md](services/agent/tools/device-action.md) for the wire-protocol contract, the camera round-trip pattern, and how to extend the action set. `avatar_state` frames (`{"type":"avatar_state","expression":"happy"}`) are a companion-app side-channel for the Live2D avatar: emitted at most once per turn, immediately before `done`, when the final assistant message carried an inline `<<EXPRESSION:...>>` sentinel. `expression` is one of a fixed enum — `neutral`, `happy`, `sad`, `surprised`, `thinking`, `concerned`, `playful` — with an unrecognized value collapsed to `neutral` server-side. The sentinel is parsed (`orchestrator.extract_expression`) and stripped from the `done` event content before it reaches TTS, so it is never spoken. It is deliberately *retained* in the assistant message stored in `conversation_histories` and in the live `messages` list: on later turns the model sees its own prior cue and keeps emitting one — stripping it from history made the model drift silent after the first turn. The cue is taught to the model by `SYSTEM_PROMPT_EXPRESSION_ADDENDUM`, appended to the system prompt unconditionally (engine-agnostic, unlike the Chatterbox-only paralinguistic tags). Clients without avatar support drop the unknown frame. `reasoning` frames (`{"type":"reasoning","content":"...","iteration":N}`) carry chain-of-thought from reasoning-capable models (e.g. Muse via vLLM's `--reasoning-parser muse_glimmer`) — they arrive before the `done` of the iteration that produced them and are **available to WebSocket chat clients**: `/api/chat` filters them out of its returned `events[]`, `/v1/chat/completions` naturally drops them, and they're not recorded as a separate event stream. The same CoT is, however, normalized onto the corresponding assistant message as `reasoning_content` and persisted with the rest of the conversation, so the template can use it during the tool loop. `turn_metrics` does not record reasoning content. Session handshake: clients MAY send `{"type":"session","session_id":"...","idle_timeout":90,"device_name":"Kitchen Speaker"}` as the first frame to resume/bind a session, set a per-session idle window, and/or label the device; all fields optional. A later `{"type":"session", ...}` mid-stream may update `idle_timeout` or `device_name` on the active session (omitted fields are left untouched; `session_id` is honored only on the first frame). The server responds once with `{"type":"session","session_id":"..."}` before any turn events. `summary_reset` frames (`{"type":"summary_reset","reason":"idle_timeout_summarize","summary":"..."}`) may arrive in two flavors: inline at turn start when `run()` detects a pre-turn compaction, or pushed between turns when the background pool sweep compacts a session (per-session pub/sub on the pool) — both carry the same shape and the Chat pane renders them as a "Conversation summarized" marker. The `reason` field is `idle_timeout_summarize` when the session crossed its idle window, or `context_size_summarize` when its serialized message bytes crossed the provider-derived token budget (see `CONVERSATION_CONTEXT_LIMIT_FRACTION` / `CONVERSATION_CONTEXT_LIMIT_TOKENS` in [`configuration.md`](configuration.md#agent-runtime-tuning)). Idle and size are independent axes — a session pinned to `idle_timeout=-1` will still receive a `context_size_summarize` frame if it grows past the size threshold. |
| `/ws/autonomy/runs` | server → client | Up to 25 recent runs followed by new runs. Warmup entries are omitted. |
| `/ws/logs` | server → client | Live tail of the agent's in-process log ring buffer |

## Error Handling

### Common Error Responses

#### 400 Bad Request
```json
{
  "error": {
    "message": "Missing required parameter 'input'",
    "type": "invalid_request_error",
    "param": "input",
    "code": "missing_parameter"
  }
}
```

#### 401 Unauthorized
```json
{
  "error": {
    "message": "Invalid API key provided",
    "type": "authentication_error"
  }
}
```

#### 500 Internal Server Error
```json
{
  "error": {
    "message": "Internal server error",
    "type": "internal_error"
  }
}
```

### Error Codes

| Code | Description | Resolution |
|------|-------------|------------|
| `missing_parameter` | Required parameter not provided | Check request body |
| `invalid_parameter` | Parameter value is invalid | Verify parameter format |
| `authentication_error` | API key invalid or missing | Check Authorization header |
| `internal_error` | Server-side error | Check service logs |

## SDK Examples

### Python
```python
import requests

# Chat completion
response = requests.post(
    "http://localhost/v1/chat/completions",
    headers={
        "Authorization": "Bearer your_api_key",
        "Content-Type": "application/json"
    },
    json={
        "model": "meta-models/Muse-Glimmer-1.5-30B",
        "messages": [
            {"role": "user", "content": "Hello!"}
        ]
    }
)

print(response.json())
```

### JavaScript
```javascript
// Using fetch API
const response = await fetch('http://localhost/v1/chat/completions', {
  method: 'POST',
  headers: {
    'Authorization': 'Bearer your_api_key',
    'Content-Type': 'application/json'
  },
  body: JSON.stringify({
    model: 'meta-models/Muse-Glimmer-1.5-30B',
    messages: [
      { role: 'user', content: 'Hello!' }
    ]
  })
});

const data = await response.json();
console.log(data);
```

### cURL
```bash
# Chat completion
curl -X POST http://localhost/v1/chat/completions \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "meta-models/Muse-Glimmer-1.5-30B",
    "messages": [{"role": "user", "content": "Hello!"}]
  }'

# Text-to-speech
curl -X POST http://localhost/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"input": "Hello world", "voice": "alloy"}' \
  --output audio.wav

# Speech-to-text
curl -X POST http://localhost/v1/audio/transcriptions \
  -F "file=@audio.wav" \
  -F "model=whisper-1"
```

## WebSocket APIs

The agent dashboard already uses WebSockets for real-time features:

- **`/ws/chat`** — streaming conversation with inline tool-call visibility, per-turn timing metrics, and thinking indicators. See the Agent Dashboard APIs section above and `services/agent/README.md` for the event schema.
- **`/ws/autonomy/runs`** streams recent and incoming automation runs to the dashboard.
- **`/ws/logs`** — one-way stream of structured log records from the agent's in-process ring buffer (the last 500 records are replayed on connect).

---

**Next Steps**:
- [Tool Development](services/agent/tools/development.md) - Creating custom tools
- [Integration Guides](integrations/home-assistant.md) - External service setup
- [Troubleshooting](troubleshooting.md) - API debugging and issues
