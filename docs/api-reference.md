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
for the full registry (11 MCP modules, 70 tools).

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
  "total_mcp_tools": 70,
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
| `POST` | `/api/tts/announce` | Speak `text` on `device` now (`voice`, `volume` 0.0-1.0 optional). A Music Assistant player first, then a paired display with the [Assistant announcements](companion-pairing.md#assistant-announcements) grant. Returns `{ok, device, via}` where `via` is `speaker` or `display`; 502 with the refusal reason when nothing played. Used by the dashboard and the `speaker_announce` tool. |
| `GET`  | `/api/tts/players` | Music Assistant players plus announcement-only displays, for the dashboard dropdown. |
| `GET`  | `/api/tts/displays` | Paired displays that take assistant announcements: `[{name, area, state}]`, `state` one of `available`, `busy`, `quiet`, `offline`. No pairing IDs. |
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
| `POST` | `/api/face/people/bulk/v1/access` | [Set one access level on up to 100 selected profiles](#explicit-selections). Body `{ids, access_level}`. |
| `DELETE`| `/api/face/people/{id}` | Cascade delete (rows + files + Qdrant points) |
| `POST` | `/api/face/people/{id}/images` | Multipart upload with optional `hat` flag. Requires one clear face or returns 422. Identical photo returns 409. |
| `POST` | `/api/face/people/{id}/enroll-from-camera` | HA burst with `{camera, is_primary?, hat?}`. Requires one consistent subject or returns 422. Identical photo returns 409. |
| `DELETE`| `/api/face/people/{id}/images/{img_id}` | Withdraw the image and dependent automatic references. A primary in the set blocks removal with 409. |
| `POST` | `/api/face/people/{id}/images/bulk/v1/delete` | [Withdraw up to 100 selected references](#explicit-selections), each through the single delete. Body `{ids}`. |
| `POST` | `/api/face/people/{id}/images/{img_id}/set-primary` | Atomic primary swap |
| `GET`  | `/api/face/face_images/{id}/bytes` | Stream a face_image JPEG |
| `GET`  | `/api/face/detections` | Full activity by default. Supports `camera`, `person_id`, `since_seconds_ago`, `review_state`, `unknowns_only` for reviews, `visitors_only` for sightings and `limit` (1–200). The full activity also takes `linked`, `outcome`, `captured_after`, `captured_before`, `min_quality`, `below_quality` and `cursor`, and returns [`X-Total-Count` and `X-Next-Cursor`](#explicit-selections). |
| `GET`  | `/api/face/detections/matching/v1` | [IDs and revisions of every event the same filters match](#explicit-selections), up to 5000, for "select all matching" |
| `GET`  | `/api/face/detections/facets/v1` | [Counts of the matching events](#explicit-selections) by camera, outcome, review state and profile |
| `GET`  | `/api/face/detections/{id}/snapshot` | Stream a detection snapshot JPEG |
| `GET`, `POST` | `/api/face/detections/{id}/review/v2` | [Selected crop, actions and receipts](services/face-recognition/README.md#versioned-detection-review). Label and correction never enroll a face. |
| `POST` | `/api/face/detections/{id}/confirm` | Legacy confirmation may enroll a reference. Body `{person_id}` or `{name}` (exactly one). Check `embedding_contributed` separately from the saved label. |
| `POST` | `/api/face/detections/{id}/reject` | Marks `rejected` so it leaves Needs review and remains in Face events |
| `GET` | `/api/face/detections?grouped=true&unknowns_only=true&limit=100` | [Best available face per unresolved subject](services/face-recognition/README.md#grouped-reviews), independently of Face events filters. |
| `GET`, `POST` | `/api/face/detections/{id}/related/v1` | Short-lived suggestion preview, selected labels or dismissals and undo. |
| `POST` | `/api/face/detections/cleanup/v1`, `/api/face/detections/cleanup/v1/apply` | Preview by scope and optional exact camera. Only the dashboard can apply the unchanged preview. Replaces unpreviewed bulk deletion. |
| `POST` | `/api/face/detections/bulk/v1/delete` | [Delete up to 200 selected events that have no profile](#explicit-selections). Body `{items:[{id, revision}]}`. |
| `POST` | `/api/face/detections/bulk/v1/preview` | [The v2 preview of up to 25 selected events](#explicit-selections). Body `{ids}`. |
| `POST` | `/api/face/detections/bulk/v1/review` | [Up to 25 label, dismiss or undo commands](#explicit-selections). Body `{items:[{id, command}]}`. |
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

### Explicit selections

A client sends a selection as one request per chunk. The face
service does the loop and answers for every item, so one refused item
never hides or undoes the others. The
[face service](services/face-recognition/README.md#explicit-selections)
defines the bodies, limits and rules. The agent repeats the limits and
adds these checks:

- The `matching/v1` and `facets/v1` reads and all five `bulk/v1` writes
  require trusted LAN access like the cleanup routes. The proxy rejects
  cross-site browser requests and Authorization headers. No paired grant
  permits them and no companion route mirrors them.
- A reply must name exactly the requested items in request order with
  only the documented fields. Anything else is a 502 for the whole
  request. Upstream error text is never relayed.
- A reported change is relayed only after it shows in the shared
  database. A deletion or access change that SQL does not confirm has
  the status `unconfirmed`. A review receipt must pass the
  [single review's receipt check](#face-recognition-agent-proxy). If it
  does not, that item reports 409 or 502 and carries no receipt. The
  other items keep their results.
- A per-item preview or review status is 200, 404, 409, 410, 422, 502
  or 503. Any upstream status outside that list becomes 502 for that
  item. A preview that fails the single preview's checks is 502 without
  a crop.

`GET /api/face/detections` relays only `X-Total-Count` and
`X-Next-Cursor` from upstream. Their absence means an older face
service that ignores the newer filters and sends no `revision`. A
client must then offer neither those filters nor a selection.

A delete removes only events without a profile that are unchanged since
the listed `revision`. Partial failure is normal: the response still has
status 200 and each result says `deleted`, `missing`, `changed`, `linked`
or `unconfirmed`. After a timeout or a 5xx reply the outcome of that
chunk is unknown. Read the list again before sending anything else.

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

### Camera events

`/api/camera-events/*` relays the dashboard to the always-on
[camera worker](services/camera/README.md) on `camera:6020`. The agent
passes the path, the query and any `Range`, `If-None-Match` and
`If-Modified-Since` header through unchanged and returns the worker's
status and body. `Cache-Control` passes for every reply, and `ETag` and
`Last-Modified` for pictures, so the worker's 304 reaches the browser
(see [event pictures](#event-pictures)). `PUT` and `POST` carry a body, of at
most 1 MiB. It answers 503
(`Camera worker unavailable`) when the worker cannot be reached. The
worker itself answers 503 for an event on a recordings share that is away. These
routes are for the dashboard only. Paired phones read events through the
separate [paired camera events](#paired-camera-events) routes. Shared
displays have no access.

| Request relative to `/api/camera-events` | Result |
|---|---|
| `GET /health` | Worker state. `cameras` has one row per camera with its sensors and `trigger`. `home_assistant` reports the sensor link. `archive` reports the [recordings share](../services/camera/README.md#share-storage). `verdict` has `enabled`, `pictures` (true when verdicts and the picture second look are both on), `model`, `queued` and `unanswered`. `index` has the number of stored `events`, how many are `local`, and a `token` that changes whenever any list row does. `trash` reports [Recently deleted](#the-event-list-recently-deleted-and-jobs): `hours`, `events`, `local_events`, `share_events`, `local_gb`, `share_gb` and `next_purge_at`. `jobs` has the `running` job, the number `waiting` and the `last` one finished. `corrections` lists what the owner can correct on an event (`should`, `identity`, `species`) and `animals` what an animal can be said to be |
| `GET /cameras` | The watched cameras and the Home Assistant link |
| `GET /cameras/available` | Home Assistant's camera devices with their sensors, `usable`, a `reason` when not, and `added` (the camera id here, or null) |
| `POST /cameras?device=<id>` | Watch a Home Assistant camera. 422 when it lacks sensors or the saved login cannot open its streams, 409 when already added |
| `DELETE /cameras/<id>` | Stop watching a camera. Its events stay |
| `GET /cameras/<id>/zones` | The shapes drawn on this camera's picture: `revision`, `updated_at`, `areas` (`id`, `name`, `kind`, `points`), `lines` (`id`, `name`, `kind` of `boundary`, `doorway` or `passage`, `inside` of `left` or `right`, `points`), the allowed `kinds` of area, the allowed `line_kinds`, `words` (the sentences a verdict is told for each kind: `areas.<kind>`, `lines.<kind>.onto` and `.off`, with `<name>` for the shape's name, and `tags.<tag>` for the short words of the four line tags) and the camera's `events` count. Points are `[x, y]` from 0 to 1. A camera with none has revision 0 |
| `PUT /cameras/<id>/zones` | Replace the shapes with `{"areas": [...], "lines": [...]}`. An optional `revision` must be the stored one, or 409. 422 with the reason for a bad shape: 3 to 40 points an area, 2 to 20 a line, names of 1 to 40 characters, a kind of `property`, `street`, `driveway`, `door`, `other` or `ignore`, a line `kind` of `boundary`, `doorway` or `passage` (a line sent without one is a boundary), at most 24 areas and 12 lines. Returns the stored shapes with the new revision. Stored events keep their old tags until re-tagged |
| `POST /cameras/<id>/retag` | Start re-applying the shapes to every stored event of this camera, in the background and without reading video. Returns the job. 409 while one runs |
| `GET /retag` | The last re-tag job: `running`, `camera`, `revision`, `total`, `done`, `seconds` and counts of `tagged`, `unchanged`, `skipped`, `busy`, `unavailable` (on a share that is away), `missing` and `failed` |
| `POST /events/<id>/retag` | Re-tag one event now. Returns `result`: `tagged`, `unchanged`, `skipped` or `busy`. 503 when it is on a share that is away |
| `POST /events/<id>/verdict` | Judge one event again from its stored report. Stored video is read only to cut one crop for an animal's species or two pictures for a `notable` or `concern` verdict. Returns `result`: `ruled`, `judged`, `unchanged`, `no_verdict`, `skipped` or `busy`. Without `?force=true` an event whose facts, notes and prompt are unchanged keeps its verdict. The owner's `should` is never changed by it. `?dry=true` stores nothing and returns `verdict` (what the event would get now, text only), `stored` and `told` (the lines about the owner's corrections the model read); `&lessons=false` leaves those corrections out. 409 when `CAMERA_VERDICT` is off, 503 when the event is on a share that is away |
| `POST /cameras/<id>/verdict`, `POST /verdict` | Start judging every stored event of one camera, or of all, in the background. `?force=true` asks the model again for unchanged events. Returns the job. 409 while one runs |
| `GET /verdict` | The last such job: `running`, `camera` (null for all), `force`, `notes_revision`, `total`, `done`, `seconds`, counts per result and `stopped` when the model stopped answering |
| (verdict in a report) | `verdict` in `GET /events/<id>`: `level` (`none`, `notable`, `concern` or null), `reason` (one plain sentence), `by` (`rule:<name>` or `model:<id>`), `at`, `facts` (`camera`, `time`, `dark`, `zones`, `zones_revision`, `moving`, `subject` and `subjects` with `id`, `kind`, `who`, `from`, `seconds`, `areas`, `crossings`), `basis`, `notes_revision`, `ms`, `retried` (why a first answer was refused) and `error` when there is no level. `facts` also has `unexplained` (the ids of the people who are not recognised, not linked to a recognised person and not just passing in a street area: with one, a `none` is only accepted from the household notes or from pictures that show no person), `recent` (the recent events the model was told about), `recent_names` (whether people recognised in them were told, which is only so for a vehicle) and `visits`, and per subject `stayed_put`, `species`, `carried`, `earlier` and `later` where they apply. After a second look with pictures (first level `notable` or `concern`): `text` (the text verdict's `level`, `reason`, `ms`), `picture` (`subject`, `t`, `from` of `clear` or `play`, `cut_ms`, `level`, `reason`, `seen`, `shows` (what the red box holds: `person`, `animal`, `vehicle`, `object` or `unclear`), `ms`, `retried`, or `error` with an optional `retry`) and `stands` (`picture` or `text`: whose `level` and `reason` the verdict carries). `/events` rows carry `level`, `reason`, `by`, `at` and `error`, and `pictures: true` with `seen` when the picture verdict stands. A verdict is information only. Nothing is notified |
| `GET /notes` | The household notes used for verdicts: `revision`, `updated_at`, `global`, `cameras` (camera id to text), `max` characters, `enabled` and `camera_ids`. Revision 0 means none were written |
| `PUT /notes` | Replace the notes with `{"global": "...", "cameras": {"<id>": "..."}}`. An optional `revision` must be the stored one, or 409. 422 for text over 1000 characters or a bad camera id. Stored verdicts change only when events are judged again |
| `PUT /events/<id>/feedback` | Store the owner's answer to "was this right?", whole: `{"right": true, false or null, "note": "up to 300 characters", "should": "none", "notable" or "concern"}`. `should` goes with `"right": false` and says what the level should have been. Returns the stored `feedback` (`right`, `note`, `at`, `level`, `verdict_at`, and with `should` also `should` and `about`) and `verdict`, the row's verdict as it now shows: with `should` its `level` is the owner's, `owner` is true and `model` is the level the verdict gave. The stored verdict is not changed and nothing is judged again. `right: null` with an empty note removes the answer. 409 with the reason while the event is recorded, analysed or moved |
| `POST /events/<id>/subjects/<sid>/identity` | The owner's word on the name a person shows, recognised or carried over: `{"confirm": true}` for "yes, this is them", `{"name": null}` (or `{"confirm": false}`) for "not them". Returns `correction` (`what`, `subject`, `said`: `is` or `not`, `name`, `source`, `at`), `corrected` (the subject's mark, with `was`), `should` and `judging` (whether a new verdict was queued: not when the owner said `should`). No face is enrolled. 422 with the reason for a body that cannot be said or a person who shows no name, 404 for no such subject, 409 while the event is in use, 503 while its share is away |
| `PUT /events/<id>/subjects/<sid>/species` | The owner's word on an animal: `{"wrong": true}` for "not a cat", with `"species"` when known: one of `animals` in `/health`, or `"none"` for not an animal. `{"species": ...}` alone names an animal that shows none. Same answer and refusals as `identity` |
| `DELETE /events/<id>/subjects/<sid>/identity`, `DELETE /events/<id>/subjects/<sid>/species` | Remove that correction: the subject says again what the analysis found. Also for one that is `unattached`, by the subject id it had. 404 when there is none |
| `GET /live.jpg?camera=<id>` | Latest Fluent key frame of one camera (the first when omitted). `X-Frame-Age-Ms` gives its age. It is `no-store` and has an `ETag` that changes with each new picture: a request with that value in `If-None-Match` gets 304 with no body until there is a new one |
| `GET /events?limit=<n>` | The newest events, newest first, 500 at most: the list as it was before paging, kept for the [paired phone routes](#paired-camera-events) and older callers. The dashboard reads [`/events/page`](#the-event-list-recently-deleted-and-jobs). Each row counts moving subjects as `tracks` (one person in several joined tracks counts once), saved `faces` and the subjects' `names`, and has `stored` (`local` or `share`). Rows on the share also have `available`. Events analysed before 2026-12-25 count tracks. The `context` summary kept in stored list rows is not returned. A row with small pictures has `thumbs`, see [event pictures](#event-pictures) |
| `GET /events/<id>` | One event report (`event.json`). `analysis.tracks` are the tracks as tracked. `analysis.subjects` groups them: `id`, `label`, `type`, `tracks` (ids in time order), `static`, `start`, `end`, `joins` (`from`, `to`, `kind` of `hole`, `hidden`, `still` or `returned`, `gap_ms`, `strength`, `evidence`, `why`) and, for a person, the pooled `name`, `confidence`, `face_result` and `faces` (file names). `analysis.apart` lists refused joins. See the [join rule](../services/camera/README.md#live-worker). An animal subject has `species`: `name` (or null), `sure` (`high`, `medium`, `low`), `source` (`detector`, `model`, `detector+model`), `votes`, `samples`, `detector`, `share` and, when the chat model was asked, `model` (`t`, `by`, `answer` or `error`, `from`, `ms`, `at`). A person or animal subject linked to the neighbouring event on the same camera has `continues_from` and/or `continues_in`: `event`, `subject`, `strength`, `gap_ms`, `distance`, `evidence`, `why` and the other subject's `who` and `name`. A person subject with no name of its own that reaches a recognised person over links has `carried`: `event`, `subject`, `name`, `hops`, `direction` (`earlier` or `later`), `strength`, `at`, and `unknown_between: true` when the name was only reached past a subject whose usable face matched nobody. It is never a recognition in this event. Each track has `types` (the detector's votes, `{kind: [detections, summed score]}`). A person track has `face_sure` and `face_span_ms`, and `standing: true` when it never moved and was kept as a person on face proof |
| (zones in a report) | With shapes on the camera, each subject and track in `GET /events/<id>` has `zones`: `stays` (`area`, `name`, `kind`, `from`, `to`, `ms`, optional `unseen_ms`), `crossings` (`line`, `name`, `t`, `direction` of `onto` or `off`, `kind` when the line is a `doorway` or `passage`, `began_inside` when a path began behind a doorway line and came out over it, and `inferred` with `unseen` when it fell between two joined tracks), `tags` (`at_door`, `on_property`, `on_driveway`, `crossed_onto`, `crossed_off`, `went_in`, `came_out`, `came_into_view`, `went_out_of_view`, `on_street`, `in_other`, `outside`) and `summary`. `onto` ends on the line's inside: the property for a boundary, the house for a doorway, this camera's view for a passage. `ignored: true` marks one that stayed inside ignore areas. `analysis.zones` has the shapes' `revision`. Each `GET /events` row has `zones` with `revision`, `tags` and `ignored`, and leaves ignored subjects out of `tracks` |
| `GET /events/<id>/thumb.jpg` | One picture of the event, see [event pictures](#event-pictures). `?kind=subject` is the small crop around the subject that matters, `?kind=wide` the small whole view, each with `&size=1` or `2` and `&v=<version>`. Without `kind` it is the first picture as saved (1536 wide, 108 to 322 KB) |
| `POST /events/<id>/thumbs` | Make this event's small pictures again if its report asks for others. `?force=true` draws them again regardless. Returns `result`: `made`, `unchanged` or `no_picture`. 409 while the event is busy, 503 when it is on a share that is away |
| `POST /thumbs`, `GET /thumbs` | Start making the small pictures of every stored event (`?camera=<id>` for one camera, `?force=true` to draw all again), in the background and one at a time, and follow it: `running`, `camera`, `force`, `version`, `total`, `done`, `seconds` and counts of `made`, `unchanged`, `no_picture`, `busy`, `unavailable` (on a share that is away), `missing` and `failed`. Events that already have the right pictures are left alone, so it can be run again at any time. 409 while one runs. `/health` has the same job under `thumbs` |
| `GET /events/<id>/faces/<file>.jpg` | A saved face picture |
| `GET /events/<id>/video.mp4` | Playback video. `Range` requests are supported for seeking |
| `GET /events/<id>/clear/<n>.mp4` | One original Clear recording file |
| `POST /record?seconds=15&camera=<id>` | Record a manual event on one camera (the first when omitted) |
| `POST /events/<id>/analyse` | Analyse the event again. An `empty` event cannot be re-analysed |
| `POST /events/<id>/faces/<file>/enrol?person=<id>` | Add a saved face to a person's gallery after the face service's checks. `?check=true` without a person runs the checks only and stores nothing |
| `DELETE /events/<id>` | Move one event to [Recently deleted](#the-event-list-recently-deleted-and-jobs). Returns `deleted`, `trashed` and `purge_at`. With `CAMERA_TRASH_HOURS=0` it is removed at once (`trashed: false`). 409 with the reason while it is being recorded or its recording is being saved, analysed, moved to the share, edited, or moved by another request, 503 when it is on a share that is away. A refused event stays where it is |
| `GET /events/page`, `GET /events/counts`, `GET /events/changes`, `POST /events/selection` | The list for the dashboard, see [below](#the-event-list-recently-deleted-and-jobs) |
| `GET /trash`, `GET /trash/<id>`, `POST /trash/<id>/restore`, `DELETE /trash/<id>` | Recently deleted: the list, one row, bring one back, remove one for good now |
| `POST /jobs`, `GET /jobs`, `GET /jobs/<id>`, `POST /jobs/<id>/stop` | Jobs over many events |

The [live worker notes](../services/camera/README.md#live-worker) describe
the event files and the fields in each report.

#### The event list, Recently deleted and jobs

The worker keeps one row per stored event in memory, local and archived.
It is built at start from the local disk alone (reports of local events,
row files of archived ones), so a share that is away never delays a list.
A row is that of `GET /events` plus `kinds` (`person`, `vehicle`, `animal`
counts), `who` (the first of `recognised`, `carried`, `unknown`, `noface`
that applies, or empty), `whos` (all that apply), `carried` (names carried
over a link), `linked` (`previous` and `next` event ids on the same camera,
only those still stored), `night` and `bytes`. An event the owner corrected
has `corrected`: `what` (any of `should`, `identity`, `species`),
`unattached` (corrections a new analysis could not put on a subject, when
any) and `lesson` (what later verdicts hear of a `should`). With `should`
the row's `verdict.level` is the owner's, `verdict.owner` is true and
`verdict.model` is the level the verdict gave. `night` is what the verdict
or the analysis found in the picture; an event that cannot say gets the
home clock, 21:00 to 06:00.

Filters are query parameters, the same for every route here: `level`,
`has`, `who`, `tag`, `cam` (comma lists; "or" within one, "and" between
them), `look=1` (worth a look), `quiet=1` or `0` (no concern and no answer
from the owner), `still=1` or `0` (nothing moved), `corrected=1` or `0`
(the owner corrected something on it), `q` (words that must all
appear in the names, the camera or the verdict's sentence) and `from`,
`to` (days as `YYYYMMDD`). `level` takes `concern`, `notable`, `none`,
`unknown`; `has` takes `person`, `vehicle`, `animal`; `who` takes the four
words above or `is:<name>`; `tag` takes a zone tag; `cam` a camera id.

| Request relative to `/api/camera-events` | Result |
|---|---|
| `GET /events/page` | One page, newest first: `events`, `next` (pass as `before` for the next older page, null at the end), `total` (stored events) and `token`. `limit` is 50 by default and 500 at most. `days=1` extends the page to the end of its last day. `counts=1` adds `counts`. `ids=<a,b>` returns those events instead, whatever the filters (200 at most) |
| `GET /events/counts` | For the filters given: `total`, `matched`, `worth`, `look`, `corrected` (what `corrected=1` would show with the other filters as they are), `bytes`, `groups` (per group, the count each choice would show with the other groups as they are), `days` (`day`, `events`, `worth`), `people` and `cameras` (the names and ids found in stored events) and `token` |
| `GET /events/changes?since=<token>` | What changed since a token, for a page that holds the list: `{token, total}` when nothing did, else also `changed` (rows that match and are at or after `oldest`), `gone` (ids) and `counts`. `{reset: true}` for a token from before a restart or too old: read the list again |
| `POST /events/selection` | What a selection holds, for a confirmation. Body `{"ids": [...]}` or `{"filter": {...}, "except": [...]}`. Returns `events`, `bytes`, `none`, `flagged`, `people`, `recording`, `unavailable`, `judged` and `right`. `list: true` adds the ids. It changes nothing |
| `GET /trash` | Recently deleted: `hours`, the counts and sizes of `/health`, and `rows`, the last deleted first. A row is the event's list row with `deleted_at` and `purge_at` |
| `GET /trash/<id>` | One such row. 404 when the event is not in Recently deleted |
| `POST /trash/<id>/restore` | Put the event back where it was, with every file. It is listed again and its verdict is checked against its neighbours. 503 when it is on a share that is away, 409 when an event of that name exists again |
| `DELETE /trash/<id>` | Remove one deleted event for good, now |
| `POST /jobs` | Start a job. `{"action": "delete" \| "judge" \| "right", "ids": [...]}` or `{"action": ..., "filter": {...}, "except": [...]}` works on stored events; `{"action": "restore" \| "purge", "ids": [...]}`, `{..., "job": "<id of a delete job>"}` or `{..., "all": true}` works on Recently deleted. `force: false` lets `judge` keep unchanged verdicts. Returns the job. 409 when five jobs are already running or waiting, or for `judge` when verdicts are off. 422 for a `filter` with a key or a value that is not understood: a filter never widens by mistake (the same holds for `POST /events/selection`). `"filter": {}` means every stored event |
| `GET /jobs/<id>` | The job: `action`, `state` (`waiting`, `running`, `done`, `stopped`), `running`, `total`, `done`, `ok`, `left`, `results` (count per result word), `skipped` (count per reason: `recording`, `busy`, `unavailable`, `missing`, `no_verdict`, `already_right`), `failures`, `failed` (`id`, `result`, `reason`; the first 200), `stopped` (why it ended early), times and `seconds`. 404 after a worker restart: jobs are kept in memory |
| `GET /jobs` | The running job, the number waiting, and the last 20 or so, newest first |
| `POST /jobs/<id>/stop` | Stop a job after the event in hand. What it did stays done |

A deleted event is moved, never copied: one rename on the disk it is on,
into `volumes/camera/media/trash/events/<id>/` or `<share>/trash/<id>/`,
with a note in `volumes/camera/media/trash/<id>.json`. It leaves every
list, count, verdict context, link and the paired phone routes at once,
and its files answer 404. It still counts toward `CAMERA_MAX_GB` or
`CAMERA_ARCHIVE_MAX_GB`; when a limit is passed, deleted events go first,
the longest deleted first. After `CAMERA_TRASH_HOURS` (24) it is removed
for good. Events on a share that is away wait for it. One job runs at a
time and goes on when the page that started it is closed.

#### Event pictures

`GET /events/<id>/thumb.jpg` serves three pictures of one event.

| Query | Picture | Pixels | Size on the stored events |
|---|---|---|---|
| `kind=subject` | A 16:9 crop around the subject that matters, cut from the stored video at a good moment for it | 320×180 (`size=1`, the default) and 640×360 (`size=2`) | 6 to 20 KB and 15 to 63 KB |
| `kind=wide` | The whole view in the camera's own shape: the frame the crop was cut from, or the first picture when nothing moved | 480 wide (`size=1`) and 960 wide (`size=2`): 480×135 for a 32:9 camera, 480×180 for 8:3 | 13 to 23 KB and 34 to 75 KB |
| none | The first picture as it was saved when the event opened. Kept for the infrared check and for old pages | 1536 wide | 108 to 322 KB |

- **An event without a subject picture** (nothing moved, or no video is
  left) answers `kind=subject` with its wide picture. `thumbs.shows` in
  the row says which it is. Before an event has small pictures at all,
  every `kind` answers with the first picture, so a request always gets a
  JPEG or 404.
- **Caching.** Every answer has an `ETag`, and a request whose
  `If-None-Match` names it gets 304 with no body. With `v` equal to the
  event's `thumbs.v` the answer carries
  `Cache-Control: private, max-age=31536000, immutable`: the address
  names one version of the picture for good. With no `v`, an older `v`
  or the first picture it carries `private, no-cache` and the browser
  asks each time (304 when unchanged). A 304 for an archived event does
  not touch the recordings share.
- **`thumbs` in a `GET /events` row:**

  | Field | Meaning |
  |---|---|
  | `v` | The version: 16 hex characters that change whenever any of the event's small pictures changes (another subject after a new verdict, a re-analysis). Put it in the address as `&v=` |
  | `shows` | `subject`: `kind=subject` is a crop around one subject. `wide`: there is no subject picture and `kind=subject` answers with the whole view |
  | `wide` | `[width, height]` of the wide picture at `size=1`, which gives the camera's shape |
  | `subject`, `label` | With `shows: subject`: the id of the subject shown (as in the report's `analysis.subjects`, or a track id in reports from before subjects) and its kind |
  | `why` | `verdict`: the subject the verdict rests on. `largest`: the most significant moving one, because the verdict names none |
  | `box` | `[left, top, right, bottom]` of the subject inside the subject picture, from 0 to 1, for drawing its box |
  | `wide_box` | The same inside the wide picture |

  A row has no `thumbs` until the pictures exist. That is only so for an
  event that opened with no live picture, and for stored events until
  the backfill reached them.
- **`thumbs` in `GET /events/<id>`** has the same fields except `wide`,
  and adds `made` (the drawing's version), `basis`, `moment` (`face`: the
  subject's best saved face view, `largest`: where it was large, whole
  and slow), `t` (the frame's clip time in ms), `from` (`clear`, `play`
  or `thumb`), `crop` (the crop inside the frame, 0 to 1), `sizes`
  (`{kind: {size: [width, height, bytes]}}`), `ms`, `at` and, when a
  subject was wanted but no frame could be cut, `error`.
- **Addresses for the dashboard:**
  `/api/camera-events/events/<id>/thumb.jpg?kind=subject&size=1&v=<thumbs.v>`
  for a list row, `size=2` on a screen of two or more device pixels per
  CSS pixel.

### Camera notifications

The dashboard's Cameras → Settings → Notifications section uses
`/api/camera-notify`. See [how notifications work](../services/camera/README.md#notifications).
They are **off by default**. Like [Permissions](#dashboard-permissions)
it has **no login**: the page sends `X-HavenCore-Dashboard: camera-notify`,
and the agent refuses cross-site browser requests and requests that
carry an Authorization header. Answers are `no-store`.

| Request relative to `/api/camera-notify` | Result |
|---|---|
| `GET` | `settings`, `defaults`, `mode` (`shadow` while off, `live` while on), `follower` (`running`, `last_poll`, `worker`), `home` (`zone`, `time`), `fresh_minutes`, `cameras`, `phones` that hold the permission (`label`, `cameras`, `push`), `displays` that take announcements (`name`, `state`), `hints_ready`, the last `replay` and `max_replay_days`. No pairing id, endpoint or token |
| `PUT /settings` | Replace the settings. The body is the whole `settings` object with the `revision` it was read at. 422 with the field and the reason; 409 when the revision is stale |
| `GET /decisions?limit=&before=&everything=&replay=` | `decisions`, newest first, and `days` (counts per home-clock day, channel and reason). Without `everything=true` an event whose level simply does not notify is counted and not listed. `replay=true` lists the last replay instead |
| `GET /events?ids=a,b` | What was decided for up to 200 events, per channel: the mark beside an event's verdict. The newest `shadow` or `live` decision, else the last replay's (`mode` `replay`) |
| `POST /replay` | Body `{"days": 1..60}`. Decides the stored events of those days again in shadow and returns the numbers. Sends nothing. 503 while the worker does not answer |
| `POST /test` | Body `{"channel": "phone"}` or `{"channel": "speaker"}`. Sends one labelled test now, also while notifications are off. Answers `sent`, `results` per target and a `problem` sentence when there is nobody to send to |

`settings`:

```json
{
  "enabled": false,
  "cameras": {"back_yard": false},
  "phone": {
    "enabled": true, "levels": ["concern"], "max_per_hour": 4,
    "quiet": {"concern": {"on": false, "start": "22:00", "end": "07:00"},
              "notable": {"on": true, "start": "22:00", "end": "07:00"}}
  },
  "speaker": {
    "enabled": false, "levels": ["concern"], "max_per_hour": 2,
    "quiet": {"concern": {"on": true, "start": "22:00", "end": "07:00"},
              "notable": {"on": true, "start": "22:00", "end": "07:00"}},
    "mode": "speak", "targets": [], "say_names": false, "volume": null
  },
  "revision": 0
}
```

`enabled` is the master switch. `cameras` lists only cameras turned
off or on by hand; an unlisted camera notifies. `levels` holds
`concern`, `notable` or both. Quiet hours are `HH:MM` on the home's
clock and may pass midnight; equal times mean the whole day.
`max_per_hour` is 1 to 30. `mode` is `speak` or `chime`, `targets` at
most 8 speaker or display names, `volume` 1 to 100 or null for the
speaker's own. Unknown fields are refused.

One decision: `id`, `event`, `visit`, `camera`, `level`, `mode`
(`shadow`, `live`, `replay` or `test`), `at`, `gone` (the event was
deleted since) and `channels`, with `phone` and `speaker` each holding
`send`, `reason`, `note`, `devices` (labels), `text` (what was or would
have been said), `previous_level`, `more` and `delivery` (per target,
once tried).
`reason` is `first`, `escalation` or `test` when `send` is true, else
one of `no_verdict`, `channel_off`, `camera_off`, `below_level`,
`owner_lowered`, `visit_told`, `quiet_hours`, `no_device`,
`rate_limit`, `missed`, `late`. Decisions are kept for 30 days.

### Dashboard camera overview

The dashboard's **Cameras → Settings → Stills and locations** list uses the existing HA
connection and agent database. Use a restricted admin network. This
dashboard has no login. These three routes require
`X-HavenCore-Dashboard: cameras`, no Authorization and the same browser
origin as the dashboard. PUT requires an `Origin` header.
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

### Removed paired camera routes

<a id="authorized-camera-visits"></a><a id="camera-rules-and-recipients"></a><a id="camera-alert-pickup"></a><a id="paired-camera-setup"></a>
The shadow, pilot and visit camera work was removed on 2026-12-24 in
favour of the [live worker](services/camera/README.md). The paired routes
it left behind were removed the same day, together with the matching
Android screens. Under `/api/companion/pairing` these are no longer
registered. A write gets 404 or 405 and a `GET` falls through to the
dashboard page instead of JSON:

- `/visits/*` (access, list, health, recap, detail, wildlife, paths,
  recordings, reviews, evidence, analysis and ask)
- `/camera-rules/access` and `/camera-rules`
- `/camera-alerts`, `/camera-alerts/{delivery_id}` and
  `/display/{assignment}/camera-alerts*`
- `/camera-setup/access` and `/camera-setup`

The dashboard routes `/api/camera-visits/*`, `/api/camera-setup`,
`/api/camera-rules` and `/api/camera-calibration` are gone as well.
Phone playback was rebuilt on 2026-12-25 as
[paired camera events](#paired-camera-events). Rules and notifications
are not rebuilt.
[Household display alerts](companion-pairing.md#household-alerts-hc-24)
are separate and still work.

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
| `GET /cameras`, `GET /cameras/{entity}/snapshot` | [Owner-selected cameras](companion-pairing.md#camera-and-people-access-hc-16) |
| `GET /camera-events`, `GET /camera-events/{event}`, `GET /camera-events/{event}/thumb.jpg`, `GET /camera-events/{event}/video.mp4`, `GET /camera-events/{event}/faces/{name}.jpg`, `GET /camera-events/{event}/overlay` | [Recorded events, clips, face pictures and drawing data](#paired-camera-events) from owner-selected cameras. Read-only. |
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

### Paired camera events

A personal phone reads recorded events from the
[camera worker](../services/camera/README.md#live-worker) through six
read-only routes. They need the **Camera events** permission with at
least one camera chosen for that phone. See
[camera events on a phone](companion-pairing.md#camera-events-on-a-phone).
Shared displays and phones without the permission get 403. The dashboard
relay under [`/api/camera-events`](#camera-events) is not involved and
stays dashboard-only.

| Request relative to `/api/companion/pairing` | Result |
|---|---|
| `GET /camera-events` | One page of events, newest first, from this phone's cameras only |
| `GET /camera-events/{event}` | One event, trimmed to what the phone shows |
| `GET /camera-events/{event}/thumb.jpg` | One picture of the event. JPEG of at most 4 MiB. With `?kind=subject` or `?kind=wide` a [small picture](#small-pictures-on-a-phone), else the first picture as saved (1536 wide, 108 to 322 KB) |
| `GET /camera-events/{event}/video.mp4` | The playback video, with `Range` for seeking |
| `GET /camera-events/{event}/faces/{name}.jpg` | One saved face picture. JPEG of at most 1 MiB |
| `GET /camera-events/{event}/overlay` | [What to draw over the clip](#paired-event-overlay): boxes, paths and zone shapes |

`{event}` is the worker's event id, `YYYYMMDD-HHMMSS-<camera id>`. The
agent reads the camera from the id and checks it against the phone's
cameras before it asks the worker. An id on another camera gets 403
whether or not the event exists. The agent checks the phone again after
the worker answers, and about every two seconds while a video is sent.
After the owner withdraws a camera or revokes the phone, the next
request gets 403 or 401 and a video that is being sent is cut short.

The owner's [corrections](../services/camera/README.md#corrections) are
made on the dashboard only. These routes cannot make or remove one, and
they return what the owner said: `verdict.level` is the owner's level
where one was given (in the list, its filter and the event), a subject's
`name`, `face_result`, `carried`, `species` and `label` are the corrected
ones (`label` is `object` for something the owner said is no animal),
and `labels` and `names` count accordingly. They do not say that a
value is the owner's.

The list takes these query parameters. Any other parameter gets 422.

| Parameter | Meaning |
|---|---|
| `camera` | One camera id. 403 when this phone does not have it |
| `kind` | `person`, `vehicle` or `animal`. Matches the confirmed subjects once an event is analysed, and the camera's own labels before that |
| `level` | `concern`, `notable`, `none`, or `unknown` for events without a verdict |
| `quiet` | `false` leaves out events in which nothing moved, except one the owner corrected. Default `true` |
| `before` | An event id. Only older events are returned |
| `limit` | 1 to 100, default 30 |

The reply has `events`, `cameras` (the `id` and `name` of every camera
this phone has), `next` (the `before` value for the next page, or null
at the end) and `truncated`. The worker lists its newest 500 events.
`truncated` is true when a list ends there and older events exist only
on the dashboard.

| Event field | Meaning |
|---|---|
| `id`, `camera`, `started_at`, `duration_ms` | The event, its camera id, the start as an ISO 8601 time with offset, and the length. The time inside `id` is the server's local time |
| `state` | `recording`, `recorded`, `analysed`, `empty`, `fluent_only` or `analysis_failed` |
| `labels` | Count per kind, as used by `kind` |
| `names` | People recognised by face |
| `tags` | Zone tags such as `at_door` or `on_property`. Since 2026-12-26 also `went_in`, `came_out` (a doorway line of the house), `came_into_view` and `went_out_of_view` (a line where a way from another part of the property reaches the picture) |
| `verdict` | Null until judged. Else `level` (`concern`, `notable`, `none` or null), `reason`, `by` (`rule` or `model`), `at`, `pictures` (the chat model also checked pictures) and `seen` (what they showed) |
| `thumbs` | Null until the event has small pictures. Else `v`, `shows`, `subject`, `label`, `why`, `box`, `wide_box` and `wide`, see [small pictures](#small-pictures-on-a-phone) |
| `has_video` | False when no clip was kept |
| `available` | False while the event's recordings share is away. Its detail and media then get 503 |
| `quiet` | Nothing moved, as counted by `quiet=false`. Never true for an event the owner corrected |

The detail drops `tags`, `available` and `quiet` and adds `camera_name`,
`stored` (`local` or `share`), `video` (`width`, `height` and `bytes`, or
null without a clip) and `subjects`. Moving subjects come first, then
ignored ones, then still ones.

| Subject field | Meaning |
|---|---|
| `id`, `label`, `type` | The subject, its kind and the detector's type |
| `species` | For an animal: `name` (null while not settled) and `sure` (`low`, `medium` or `high`). Use it instead of `type` |
| `name`, `confidence` | A person recognised by face in this event |
| `face_result`, `face_frames`, `faces` | The face outcome, the frames examined and the picture names for the face route |
| `carried` | `name` and `event`: probably this person, carried over from a neighbouring event. Not recognised in this one |
| `continues_from`, `continues_in` | `event` and `gap_ms` of the event on the same camera this subject carries on from or into |
| `static`, `ignored` | A still object, or one that stayed inside an ignore area |
| `start_ms`, `end_ms` | First and last sighting on the playback video's clock |
| `seen_ms`, `pieces` | Time in view and the number of joined tracks |
| `summary`, `tags` | The zone sentence and tags |
| `joins` | One sentence per join between tracks |

<a id="paired-event-overlay"></a>
The detail has no boxes. `GET /camera-events/{event}/overlay` returns
what a phone draws over the clip. It is a separate request so that the
detail stays small and a failed overlay never blocks the clip. On the 88
events stored on 2026-12-25 the reply was at most 16 kB (4.7 kB with
gzip), with a median of 2.9 kB. It is sent with `Content-Encoding: gzip`
when the request accepts gzip and the body is 1 kB or more.

| Overlay field | Meaning |
|---|---|
| `id`, `camera` | The event and its camera id |
| `state` | `ready`, `none` (nothing was analysed or no clip was kept) or `too_large` (more moved than the point limit allows; only still subjects are listed) |
| `subjects` | One row per subject of the detail that has a box, in the detail's order |
| `zones` | `state`, `areas` and `lines` |

| Overlay subject field | Meaning |
|---|---|
| `id` | The subject's `id` in the detail. Its label and name are read there |
| `order` | The subject's place in the detail's `subjects`, from 0. It picks the subject's colour |
| `static` | A still subject. It has `box` and no `pieces` |
| `start_ms`, `end_ms` | First and last box on the playback video's clock |
| `box` | For a still subject, its one box `[x0, y0, x1, y1]`. Else null |
| `pieces` | For a moving subject, its path in time order. Each piece has `gap` and `points` |

Each point is `[t, x0, y0, x1, y1]`: milliseconds on the playback
video's clock, then the box's left, top, right and bottom as shares of
the picture from 0 to 1. Between two points of one piece the box moves
in a straight line. The worker samples about five boxes a second. A
point is left out while every box it stands for stays within 0.002 of
the picture of that line, and no two neighbours are more than two
seconds apart. A piece's `gap` says what came before it: null for the
first piece, `joined` when another track of the same subject was joined
on after time out of view, and `lapse` when the detector lost the same
track for more than a second. No box exists between two pieces.

An event may have at most 2,500 points. Above that the fit loosens in
steps to 0.016, and past the last step the reply has `state`
`too_large` with the still subjects only. At most 200 subjects and 48
pieces a subject are listed.

`zones.state` is `current` when the camera's shapes are the ones the
event was tagged with. `areas` then have `name`, `kind` (`property`,
`street`, `driveway`, `door`, `other` or `ignore`) and `points`, and
`lines` have `name`, `kind` (`boundary`, `doorway` or `passage`; added
on 2026-12-26, and a client that does not know it may draw every line as
before), `inside` (`left` or `right` of the walk from the first point to
the last: the property side of a boundary, the house side of a doorway,
this camera's side of a passage) and `points`, each point `[x, y]` from
0 to 1.
The worker keeps only a camera's current shapes. For an event tagged
with earlier ones the state is `changed` and no shape is sent. It is
`none` for an event that was never tagged and `unavailable` when the
shapes could not be read. Detector scores, track ids, join evidence,
area ids and the shapes' edit times are not sent.

<a id="small-pictures-on-a-phone"></a>**Small pictures.**
`GET /camera-events/{event}/thumb.jpg` takes three query parameters. Any
other parameter, or a value outside these, gets 422 without a worker
request.

| Parameter | Meaning |
|---|---|
| `kind` | `subject`: a 16:9 crop around the subject that matters. `wide`: the whole view in the camera's own shape. Omitted: the first picture as saved, as before |
| `size` | `1` (default): 320×180 for `subject`, 480 wide for `wide`. `2`: 640×360 and 960 wide. Ignored without `kind` |
| `v` | Optional, 8 to 32 hex characters: the event's `thumbs.v`, so the address changes when the picture does. It is not sent to the worker and does not change the answer |

An event with no subject picture answers `kind=subject` with its wide
picture. The same grant and the same checks apply as for the first
picture: the camera is checked before and after the worker answers, the
body must be a JPEG, and the reply is `private, no-store`. The worker's
`ETag` and its long cache lifetime are for the dashboard only. They are
not passed on, and `If-None-Match` from the phone is not sent to the
worker, so every request gets 200 with the picture.

| `thumbs` field | Meaning |
|---|---|
| `v` | The version, 16 hex characters. It changes whenever any small picture of the event changes. Use it as the key of the app's picture cache |
| `shows` | `subject`: `kind=subject` is a crop around one subject. `wide`: nothing moved or no video is left, and `kind=subject` answers with the whole view |
| `subject`, `label` | With `shows: subject`: the subject's `id` as in the detail's `subjects`, and its kind. Else null |
| `why` | `verdict` (the subject the verdict rests on) or `largest` (the most significant moving one). Else null |
| `box`, `wide_box` | `[left, top, right, bottom]` of the subject in the subject picture and in the wide one, from 0 to 1. Else null |
| `wide` | `[width, height]` of the wide picture at `size=1`, or null. The subject picture is always 16:9 |

The video route passes one `Range` header (`bytes=a-b`, `bytes=a-` or
`bytes=-n`) to the worker and returns its 200 or 206 with
`Content-Length`, `Content-Range` and `Accept-Ranges: bytes`. A
malformed, reversed or multiple range gets 416 without a worker request.
A range past the end gets 416 with the clip's size in `Content-Range`.
The clips are H.264 without audio, 3840 pixels wide, with the index at
the front.

Replies and the errors below carry `Cache-Control: private, no-store`
and `X-Content-Type-Options: nosniff`. The shared 401 and the HTTPS 403
carry `Cache-Control: no-store`.

| Status | `detail` | Meaning |
|---|---|---|
| 401 | `Invalid or missing credential` | Missing, unknown or revoked credential |
| 403 | `HTTPS required` | The request did not arrive over the trusted HTTPS gateway |
| 403 | `event_access_required` | A shared display, a phone without event cameras, or a camera this phone does not have |
| 404 | `not_found` | Unknown event, malformed id or picture name, or no clip. An event in which nothing moved keeps its report and thumbnail only |
| 416 | `range_not_satisfiable` | Bad or unsatisfiable byte range |
| 422 | validation list | Unknown or malformed list or picture parameter |
| 502 | `camera_error` | The worker answered with something unexpected |
| 503 | `storage_unavailable` | The event is on the recordings share and the share is away |
| 503 | `camera_unavailable` | The worker cannot be reached |

The agent asks the worker for seven fixed paths only: `/events`,
`/cameras`, `/events/<id>`, that event's `thumb.jpg`, `video.mp4` and
`faces/<name>.jpg`, and `/cameras/<id>/zones` for the overlay. The only
query it adds is `kind` and `size` on `thumb.jpg`, each from the closed
set above. It follows no redirects and forwards none of the
phone's headers except `Range`. Replies are built from a list of allowed
fields. They never contain the worker's address, a camera login, the
share's location, Home Assistant entity ids, detector output or the
worker's error text. Boxes leave only through the overlay, thinned and
without scores. Request lines stay out of the agent and
gateway access logs, like every other paired route. Nothing is written.
Delete, enrol, analyse again, judge again, feedback, notes and zones
remain [dashboard actions](#camera-events).

### Paired camera notifications

A personal phone reads its own camera notifications through four
routes. They need **Camera notifications** for that phone, which
requires [Camera events](#paired-camera-events) with at least one
camera. Both are off by default. See
[camera notifications](companion-pairing.md#camera-notifications) for
the whole contract: the hint, the order of calls, collapsing and expiry.

| Request relative to `/api/companion/pairing` | Result |
|---|---|
| `POST /camera-notifications` | Body `{"endpoint": "<UnifiedPush URL>"}` or `{"endpoint": null}`. Stores where this phone's hints go and returns `{"notifications": [...], "push": bool}`: every notification not yet seen and not yet expired, newest first, at most 100. `push` says whether the endpoint was accepted |
| `GET /camera-notifications?limit=50&unseen=false` | `{"notifications": [...]}`, newest first, the last 7 days. `limit` 1 to 100. `unseen=true` gives only those not seen and not expired |
| `GET /camera-notifications/{id}` | One notification by the `id` a hint carried |
| `POST /camera-notifications/seen` | Body `{"ids": ["<uuid>", ...]}`, 1 to 100. Returns `{"seen": n}`, the number newly marked. Ids of other phones and unknown ids count as 0 |

One notification:

```json
{
  "id": "0d6a6a3e-7f0e-4d0b-9a55-3f2d1c9b8e11",
  "kind": "first",
  "visit": "20270112-032110-porch",
  "event": "20270112-032110-porch",
  "camera": "porch",
  "camera_name": "Front porch",
  "started_at": "2027-01-12T03:21:10-08:00",
  "level": "concern",
  "current_level": "concern",
  "previous_level": null,
  "sentence": "An unknown person stood at the door for two minutes.",
  "more": 0,
  "thumb": "/api/companion/pairing/camera-events/20270112-032110-porch/thumb.jpg?kind=subject&size=1&v=3",
  "created_at": "2027-01-12T03:25:02-08:00",
  "expires_at": "2027-01-13T03:25:02-08:00",
  "seen_at": null
}
```

- `id` is the dedupe key. It never changes and is what a hint carries.
- `kind` is `first`, `escalation` (the visit was told before at
  `previous_level` and has risen to `level`) or `test`.
- `visit` is the collapse key: notifications with the same `visit`
  are one visit, and the newest replaces the earlier on the phone.
- `level` is the level it was told at. `current_level` is the event's
  level now, which the owner may have corrected since.
- `sentence` is the verdict's sentence as it stands now, or null.
- `more` counts events the hourly limit held back since this phone's
  channel last sent: show "3 more events since".
- `thumb` is a path on the same origin, the paired
  [small picture](#small-pictures-on-a-phone), or null.
- Times are ISO 8601 on the home's clock with its offset.
- A `test` has null `visit`, `event`, `camera`, `camera_name`,
  `started_at`, `level`, `current_level` and `thumb`, and a fixed
  `sentence` that says it is a test.

Every answer carries `Cache-Control: private, no-store` and
`X-Content-Type-Options: nosniff`. The permission is checked before the
worker is asked and again after it answers. A notification whose event
was deleted, or is in Recently deleted, is left out of lists and is 404
by id. So is one on a camera withdrawn from the phone since.

| Status | `detail` | Meaning |
|---|---|---|
| 401 | | No or unknown paired credential, or the pairing was revoked |
| 403 | `HTTPS required` | Not through the trusted HTTPS gateway |
| 403 | `notify_access_required` | A display, a phone without Camera notifications or without an event camera, or the permission was withdrawn while the worker answered |
| 404 | `not_found` | Unknown id, another phone's, older than 7 days, or its event is gone |
| 422 | | A malformed body, id or query |
| 502 | `camera_error` | The worker answered with something else than a list |
| 503 | `camera_unavailable` | The worker did not answer. Try again later; nothing is lost |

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
