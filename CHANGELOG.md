# Changelog

All notable changes to HavenCore are tracked here.

The format is loosely based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- The [web dashboard](services/agent/frontend/README.md) now includes
  page search, a phone menu, quick chat, interactive activity charts
  and links to saved conversations and device types. Chat keeps the
  composer visible on small screens. System asks for confirmation before
  changing the model provider for everyone.
- Local inference uses Muse Glimmer 1.5 30B with DFlash, low reasoning
  effort and a 262,144-token context. [Cache both snapshots](docs/services/vllm/README.md)
  before startup. Direct completions use the model ID advertised by vLLM.
- Qwen-Image 2.1 supports seven aspect ratios and editable local Enhance
  previews on the dashboard and Android.

- **Per-session orchestrator pool.** Replaced the singleton
  `AgentOrchestrator` with a `SessionOrchestratorPool` keyed by
  `session_id`. Each conversation gets its own orchestrator, messages,
  and per-session `asyncio.Lock` (turns on one session serialize, turns
  across sessions run concurrently). Expensive singletons (OpenAI
  client, MCP manager, model, tool list) stay shared. Pool runs a 30s
  idle sweep (flush timed-out sessions), an LRU cap at 64 (evict +
  flush), and a shutdown flush (nothing lost on restart). Cold-resume
  from `conversation_histories` rehydrates a stored session on demand.
- **`/api/chat` + `/ws/chat` are now session-scoped.** `/api/chat`
  accepts an optional `X-Session-Id` request header and echoes the
  active one back. `/ws/chat` accepts an optional first frame
  `{"type":"session","session_id":"..."}`; the server always announces
  the active session via its own `{"type":"session"}` frame before turn
  events.
- **`/v1/chat/completions` is now stateless.** Builds an ephemeral
  orchestrator per request — no pool, no history persistence, no
  `turn_metrics` writes. Callers own their own history.

### Added

- [Companion and Kiosk support through HC-38](docs/havencore-project.md).
  Owners can issue and revoke device credentials, grant phone access
  and assign separate shared displays behind the HTTPS gateway.
- [Dashboard Permissions](docs/companion-pairing.md#dashboard-permissions)
  for invitations, reusable roles, exact targets and revocation.
- Configurable tablet grids with cross-room selection, drag and resize,
  per-action grants and live camera tiles with optional muted-by-default
  audio. One local PIN unlock covers the editing session.
- Private reminders with per-occurrence Done and Snooze, paired room
  controls, speaker playback, memory, automation review, cameras,
  visitor review and metrics. Mobile image jobs use separate grants.
- Room dashboards, Android audio receivers, household alerts, temporary
  camera previews and display reports with opt-in phone management.
  See the [setup and upgrade instructions](docs/companion-pairing.md).

- **`POST /api/conversations/{session_id}/resume`** — hydrate a stored
  conversation back into the live pool. Powers the dashboard's new
  **Resume** button on `/history`.
- **`/api/status` session block** — `agent.sessions` now includes
  `{active_sessions, max_size, sweep_running}` for the pool.
- **Dashboard `/chat` session badge + New Chat button.** The chat page
  shows the active `session_id` and lets you mint a fresh one without
  losing the tab. `sessionStorage` key: `haven.chat.session_id`.

## [1.0.0] — 2026-04-16

First tagged release. HavenCore is a self-hosted, voice-capable AI smart-home
assistant running as a docker-compose stack on a Linux host with NVIDIA GPUs.
The v1 milestone covers the full agent loop (STT → LLM + tool calls → TTS),
a SvelteKit dashboard, semantic memory with nightly consolidation, an
autonomy engine that can speak and act with confirmations, and integrations
with Home Assistant, Plex, Music Assistant, and Signal.

### Added

- **Portfolio-framed README.** Rewritten as a tour of what the system does,
  the stack, and the notable engineering decisions behind it.
- **Dashboard chat: push-to-talk mic + auto-speak TTS.** The chat page now
  records straight from the browser, transcribes via the STT service, and
  speaks assistant turns back with Kokoro.
- **Kokoro native voices.** Voice playground and autonomy speaker exposes
  the full Kokoro voice set (not just the OpenAI-aliased subset).
- **Home Assistant entity suggestions.** When a tool call references an
  unknown entity_id, the agent now surfaces near-matches from the live HA
  entity registry instead of failing silently.
- **Autonomy v3 reactive triggers.** Webhook + MQTT event intake, quiet
  hours, per-item rate limits.
- **Autonomy v4 speak + act.** SpeakerNotifier runs Kokoro TTS through
  Music Assistant for room-scoped announcements; the `act` tier can run
  scripted changes behind explicit user confirmation.
- **Memory v2.** L1–L4 retrieval tiers with importance decay, nightly
  HDBSCAN clustering into L3 summaries, and an L4 persistent-memory block
  injected into the system prompt. Dashboard `/memory` page exposes
  browse, edit, proposal queue, and run history.
- **Music Assistant MCP module.** Audio-only playback routing to
  speakers, Chromecasts, and Google Homes, alongside the existing Plex
  video-oriented module.
- **Signal notifications.** Outbound messaging via `signal-cli-rest-api`
  for autonomy briefings, anomaly alerts, and act-confirmation links
  (replacing earlier email-based path).
- **Per-turn metrics persistence.** Orchestrator emits a METRIC event per
  turn; timings land in a `turn_metrics` Postgres table and render on
  the `/metrics` dashboard page.
- **Dashboard connection-state banner.** Dropped WebSocket connections
  surface a persistent reconnecting banner with a "Retry now" button
  instead of a silent red status dot.
- **Dashboard tool-failure card.** Assistant turns that end in an error
  render as a distinct error card instead of an empty bubble.

### Changed

- **Orchestrator is fully event-based.** THINKING / TOOL_CALL /
  TOOL_RESULT / METRIC / DONE / ERROR events flow through one generator,
  consumed by both the streaming WebSocket and the non-streaming REST
  endpoints.
- **Agent service is a single port.** Port 6002 now serves the SvelteKit
  SPA, `/api/*`, `/ws/*`, and the OpenAI-compatible `/v1/*` endpoints —
  no extra gateway needed for the dashboard.
- **MCP-first tool surface.** Tools are declared by MCP servers living
  under `services/agent/selene_agent/modules/` (`mcp_general_tools`,
  `mcp_homeassistant_tools`, `mcp_qdrant_tools`, `mcp_mqtt_tools`,
  `mcp_plex_tools`, `mcp_music_assistant_tools`). `UnifiedTool` abstracts
  both legacy and MCP sources through a single OpenAI function-calling
  schema.

### Fixed

- **MCP tool calls now have a hard timeout.** A wedged MCP server no
  longer blocks the orchestrator indefinitely; `MCP_TOOL_TIMEOUT_SECONDS`
  (default 120s) wraps every `call_tool()` with `asyncio.wait_for`, and a
  timeout returns a structured, recoverable error to the LLM.
- **Bare `except:` clauses replaced.** MCP schema parse and Wikipedia
  fallback now log typed exceptions with context.
- **Session-timeout resets are logged at INFO** with idle time,
  message count, and session id — previously silent at DEBUG.
- **Metrics activity bars render bottom-up** so recent activity reads
  naturally from left to right.
- **History pagination boundary.** "Next" correctly disables on the exact
  boundary where the last page has precisely `limit` items.
- **Documentation drift.** CLAUDE.md now lists the full MCP module set
  and points at the correct `frontend/` path; `.env.tmpl` uses
  consistent `python -m` invocations; MCP server tables mention Music
  Assistant.

[1.0.0]: https://github.com/ThatMattCat/havencore/releases/tag/v1.0.0
