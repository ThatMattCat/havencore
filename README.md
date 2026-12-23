<div align="center">

# HavenCore

### A self-hosted, GPU-accelerated AI that actually lives in your house.

Voice in, voice out. Your own LLM. Your own tools. Local inference, with integrations you choose.

[![License: LGPL v2.1](https://img.shields.io/badge/license-LGPL_v2.1-blue.svg)](./LICENSE)
[![Docker Compose](https://img.shields.io/badge/deploy-docker_compose-2496ED?logo=docker&logoColor=white)](./compose.yaml)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-downloads)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](./services/agent/pyproject.toml)
[![SvelteKit](https://img.shields.io/badge/SvelteKit-dashboard-FF3E00?logo=svelte&logoColor=white)](./services/agent/frontend)
[![FastAPI](https://img.shields.io/badge/FastAPI-agent-009688?logo=fastapi&logoColor=white)](./services/agent)

![HavenCore dashboard](docs/images/dashboard.png)

[Phone view](docs/images/dashboard-mobile.png) · [Dashboard controls and browser tests](services/agent/frontend/README.md)

</div>

---

## What this is

**HavenCore** is a production-grade personal AI assistant I built to run on my own hardware. The default models run locally. Optional providers and tools such as web search and Signal can send data outside the home. It hears you through a wake-word device, transcribes with Whisper, reasons with a local LLM (Muse Glimmer 1.5 30B with DFlash on vLLM), calls tools over MCP (Home Assistant, Plex, web search, image gen, etc.), speaks back with Kokoro TTS, and runs proactively on its own schedule when you're not looking.

Docker Compose runs the server. Use the web dashboard, the Android app or a voice satellite to reach Selene.

> The assistant's name is **Selene**. She lives on five RTX 3090s in my shed.

> **Hardware you'll need:** Linux host, recent NVIDIA driver + container toolkit, Docker Compose v2, and GPU VRAM for your chosen LLM. The default Muse Glimmer 1.5 30B with DFlash stack wants **4× 24 GB cards to itself** (unquantized BF16, `-tp 4`, ~22 GB in use per card) plus a fifth card for the helper services; fewer/smaller GPUs work if you swap in a smaller model (e.g. Qwen2.5-72B-AWQ on 2× 24 GB, or Qwen2.5-14B on a single card). Plan on ~150 GB of disk for images and volumes, plus 61 GiB for the chat and draft weights.

---

## Android phones and shared tablets

The [Android app](https://github.com/ThatMattCat/havencore-companion-app) has two roles.

- **Companion** opens Home with Today and recent chats. Create transcribes audio, generates speech and images, and analyzes media you select. Pair a personal phone for private reminders, room controls, memory, routines, camera review and metrics. New phone pairings include reminders. The owner grants additional access separately.
- **Kiosk** gives a shared tablet its own pairing, room and PIN-protected settings. Unlock once to select devices across rooms, arrange and resize tiles, and grant specific actions. [Ask Selene](docs/companion-pairing.md#ask-selene-conversations) supports everyday conversation and follow-up questions. Selene can suggest changes to selected devices for tap confirmation. The room also supports a dim clock, optional moon avatar, household alerts and individual live camera tiles. Streams start muted and require local consent. A designated phone can check display health and adjust screen settings after local opt-in.

**Create** uses Qwen-Image 2.1 on Android and the web. Pick one of seven ratios, optionally review a local Enhance suggestion, then generate. Each mobile job has its own HTTPS grant.

Open [Permissions](docs/companion-pairing.md#dashboard-permissions) to invite a device, edit roles or revoke access. Match the full pairing ID before saving. **Anyone who can reach the dashboard can change access.** Keep the gateway and direct service ports on a trusted network.

Start with [Android setup](docs/integrations/companion-app.md) and the [owner commands](docs/companion-pairing.md#owner-commands). Use a trusted HTTPS gateway for pairing and mobile image jobs. Keep chat, the dashboard and general push registration on a trusted network.

The [HC plan](docs/havencore-project.md) records implementation and deployment through HC-38. The [device checks](docs/havencore-project.md#device-checks) track the extended tablet trial and live phone checks separately.

---

## Demo

The screenshots use synthetic data. Press **Ctrl K** or **⌘ K** to find a page.
On a phone, tap the search icon in the top bar.

<table>
<tr>
<td width="50%">

**Chat with tool visibility**
Every tool call is rendered inline — arguments, results, and per-turn timings (LLM / tools / total / iterations) so you can actually *see* the agent think.

</td>
<td width="50%">

![Chat](docs/images/chat-live.png)

</td>
</tr>
<tr>
<td width="50%">

![Devices](docs/images/devices.png)

</td>
<td width="50%">

**Live Home Assistant state**
Real entity counts, automations, scenes — pulled straight from HA and grouped by domain. Selene controls all of it via MCP tool calls.

</td>
</tr>
<tr>
<td width="50%">

**Per-turn metrics, persisted**
Every LLM call, every tool invocation, every latency. Stored in Postgres. Charted over 14 days. p95 turn time, top tools, avg LLM latency — all queryable.

</td>
<td width="50%">

![Metrics](docs/images/metrics.png)

</td>
</tr>
<tr>
<td width="50%">

![Autonomy](docs/images/autonomy.png)

</td>
<td width="50%">

**Autonomous agenda**
Selene isn't purely reactive. A background engine fires scheduled briefings, anomaly sweeps over HA state, user-programmed reminders/watches/routines, and a nightly memory-consolidation pass. With a kill switch, rate limits, tier-gated tools, and quiet hours.

</td>
</tr>
<tr>
<td width="50%">

**Tiered semantic memory (L2 → L3 → L4)**
Qdrant-backed episodic store that a nightly LLM pass consolidates into summaries, promotes the important stuff into persistent context, and bounds the whole thing to a fixed token budget injected into every prompt.

</td>
<td width="50%">

![Memory](docs/images/memory.png)

</td>
</tr>
<tr>
<td width="50%">

![System](docs/images/system.png)

</td>
<td width="50%">

**System health & MCP fleet**
Every MCP tool server, every registered tool, live log stream, vLLM model info, DB status. The boring operator plane — but it's there.

</td>
</tr>
</table>

<details>
<summary><b>More screenshots</b> — conversation history, service playgrounds</summary>

| Conversation history | Service playgrounds |
|---|---|
| ![History](docs/images/history.png) | ![Playgrounds](docs/images/playgrounds.png) |

Built-in playgrounds for TTS, STT, the vision model, and ComfyUI image generation — each proxied through the agent so there's zero CORS / network setup to test a model.

</details>

---

## Engineering highlights

This is the part that's worth scrolling for.

### Single-process, event-driven agent orchestrator
The core loop ([`orchestrator.py`](services/agent/selene_agent/orchestrator.py)) is a typed async generator that emits `THINKING` / `TOOL_CALL` / `TOOL_RESULT` / `METRIC` / `DONE` / `ERROR` events. The WebSocket handler streams them straight to the dashboard; the OpenAI-compatible endpoint assembles them into SSE. **Same code path, three surfaces.**

### Per-session orchestrator pool with cold-resume
Concurrent users don't share state. A [`SessionOrchestratorPool`](services/agent/selene_agent/utils/session_pool.py) keyed by `session_id` gives each conversation its own orchestrator, its own messages, its own `asyncio.Lock` — so two dashboard tabs or a dashboard plus a voice puck never race on each other's turns. The pool runs a 30-second idle sweep (flush timed-out sessions to Postgres, reinitialize in place), an LRU cap at 64 (evict + persist), and a shutdown flush (nothing lost on restart). A stored `session_id` can be cold-resumed from the DB via `POST /api/conversations/{id}/resume` — the `/history` page's **Resume** button hydrates a past conversation straight into `/chat` and keeps going. `/v1/chat/completions` deliberately bypasses all of this: it's stateless by design, ephemeral orchestrator per request, caller owns the history.

### MCP all the way down
The [MCP client manager](services/agent/selene_agent/utils/mcp_client_manager.py) discovers tools over Streamable HTTP from the [mcp-tools service](docs/services/mcp-tools/README.md). Each module has its own bearer token. The agent translates tool schemas into OpenAI function calls. Android talks to the agent and never needs MCP credentials.

**11 MCP servers, 69 tools** with all integrations configured. The inventory includes Home Assistant (20), General — web/Wolfram/Wikipedia/Brave/weather/webpage-fetch/image-gen/Signal/multimodal (8), Music Assistant (7), GitHub self-inspection — code search/read + Issues (7), Plex (5), Vision — describe/identify/OCR/compare camera snapshots (5), Face — who's at the door, recent visitors, enrollment, access levels (5), Companion-app device actions — phone camera, alarms (5), Qdrant memory (3), Reminders (3), MQTT camera snapshots (1).

### Autonomy engine with actual guardrails
Selene runs an asyncio dispatcher in the same process that fires `briefing`, `anomaly_sweep`, user-defined `reminder` / `watch` / `routine` / `memory_review` kinds. Each run:
- keeps automated turns separate from user chat sessions
- is tool-gated by tier (`observe` / `notify` / `speak` / `act`) with a hard deny-list on top
- honors a global hourly rate limit, per-signature cooldowns, and quiet hours
- emits a full audit trail (messages, tool calls, metrics) into `autonomy_runs`
- can be killed at runtime via `POST /api/autonomy/pause`

The `act` tier checks a per-item allowlist. Confirmation is on by default. [Phone approvals](docs/companion-pairing.md#automation-access-hc-15) need a fresh review proof and permission for each targeted light.

### Tiered memory with nightly consolidation
Not RAG-over-everything. A four-tier scheme:
- **L1** — current conversation (session scope)
- **L2** — episodic, per-turn, Qdrant embeddings
- **L3** — consolidated summaries produced by a nightly LLM pass, with importance decay and rank boosts
- **L4** — persistent facts promoted through a gated review process, injected into every system prompt within a bounded token budget

Search at query time blends tiers; the `/memory` page lets you inspect and edit each level.

### Per-turn metrics you can actually query
Each dashboard or companion chat turn records timings in the `turn_metrics` Postgres table: LLM latency, per-tool latencies, total, iteration count, tool list. The dashboard renders p95s, top tools, 14-day activity — out of the same pool the orchestrator uses, no separate metrics service.

### Single-port FastAPI serving SPA + REST + WebSocket + OpenAI-compat
Port 6002 serves:
- the static SvelteKit dashboard build (mounted from `/srv/agent-static` — outside `/app` so the dev volume mount doesn't shadow it)
- `/api/*` REST, `/ws/*` WebSocket, `/v1/*` OpenAI-compatible chat completions (streaming SSE supported)
- service proxies (`/api/{tts,stt,vision,comfy}/*`) so the playground UIs work same-origin with zero CORS config

Nginx terminates TLS and forwards REST traffic over a private network. The agent trusts the forwarded scheme and client address only from the configured proxy.

### The voice satellite is a separate repo
Wake-word + mic + speaker runs on an ESP32-S3-BOX-3 and talks to HavenCore over the OpenAI-compat API — on-device "Hey Selene" wake, touch-to-talk fallback, per-device `X-Device-Name` / `X-Session-Id` so the server can label rooms and keep room-scoped history. See [ThatMattCat/havencore-satellite-firmware](https://github.com/ThatMattCat/havencore-satellite-firmware).

---

## Stack

<table>
<tr>
<td>

**AI / ML**
- vLLM (Muse Glimmer 1.5 30B with DFlash, unquantized BF16, 4× tensor-parallel, 262k context)
- Faster-Whisper (STT)
- Kokoro TTS
- Vision via the same Muse Glimmer 1.5 30B with DFlash model (multimodal; the optional Qwen3-VL `vllm-vision` service is shelved behind a compose profile)
- ComfyUI (image gen)
- BGE-large embeddings (TEI)
- Qdrant (vectors)

</td>
<td>

**Backend**
- Python 3.11, FastAPI, uvicorn
- Model Context Protocol (MCP)
- OpenAI SDK (as vLLM client)
- PostgreSQL (conversations, metrics, schedules, pairings and reminder state)
- Mosquitto (MQTT)
- Nginx (gateway)

</td>
<td>

**Frontend**
- SvelteKit 2 / Svelte 5 runes
- TypeScript
- Static adapter, SPA fallback
- WebSocket client with reconnection
- Live log stream

</td>
<td>

**Infra**
- Docker Compose with optional profiles
- NVIDIA Container Toolkit
- 5× RTX 3090 dev box
- Optional Grafana Loki push
- Health-checked services
- Volume-mounted dev workflow

</td>
</tr>
</table>

---

## Architecture at a glance

```
┌──────────────────────────────────────────────────────────────────┐
│   Android Companion or Kiosk         ESP32 voice satellite        │
│            │ HTTPS                           │ /v1/              │
│            ▼                                 ▼                   │
│  ┌──────────────── nginx (80/443) ──────────────┐                │
│  │                                              │                │
│  │   agent (6002) ─┬─ orchestrator (events) ───────► vLLM (8000) │
│  │    FastAPI +    │                                             │
│  │    SvelteKit    ├─ MCP client manager ─► general / homeassist │
│  │                 │                       plex / music_assistant│
│  │                 │                       face / vision         │
│  │                 │                       device_action / mqtt  │
│  │                 │                       github / qdrant       │
│  │                 │                       reminder              │
│  │                 │                                             │
│  │                 ├─ conversation_db ───► postgres              │
│  │                 ├─ metrics_db (turn_metrics)                  │
│  │                 └─ autonomy engine (asyncio)                  │
│  │                                                               │
│  │   stt (6001)  tts (6005)  comfy (8188)  [vllm-vision: opt]    │
│  │   face-rec (6006)  ntfy (8585)  embeddings (3000)             │
│  │   qdrant (6333)  mosquitto (1883)  signal-api (127.0.0.1:8080)│
│  └───────────────────────────────────────────────────────────────┘
```

Full diagrams and per-service docs: [docs/architecture.md](docs/architecture.md).

---

## Running it

Use a Linux host with NVIDIA GPUs, the container toolkit and Docker Compose v2. Configure [GPU placement](docs/configuration.md#gpu-settings), replace the MCP token placeholders, and install the [image model files](docs/services/text-to-image/README.md#default-model-qwen-image-21) for generation. Before starting nginx, follow the [certificate setup](docs/services/nginx/README.md) for your hostname.

```bash
git clone https://github.com/ThatMattCat/havencore.git
cd havencore
cp .env.example .env     # configure host, HA, model and MCP credentials
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c
docker compose up -d     # first build: 60–90 min
                         # chat model cold start: about five minutes
curl -fsS http://localhost/health  # gateway only
```

Full walkthrough, hardware requirements (TL;DR: one 24 GB GPU works with a smaller model; the default Muse Glimmer 1.5 30B with DFlash wants 4× 24 GB cards to itself), NVIDIA driver pinning, and troubleshooting: [**docs/getting-started.md**](docs/getting-started.md).

### Things worth knowing
- **Agent changes** require a fresh process. Use `docker compose up -d --build agent mcp-tools` for image or dependency changes. The production dashboard is baked into the agent image.
- **Hot reload for the dashboard:** `cd services/agent/frontend && npm run dev` — proxies to `:6002`.
- **MCP testing** is covered in the [tool development guide](docs/services/agent/tools/development.md).

---

## Repo layout

```
havencore/
├── compose.yaml              # 18 service definitions including profiles and a one-shot installer
├── .env.example              # configuration template
├── services/
│   ├── agent/                # FastAPI + SvelteKit + MCP servers
│   │   ├── selene_agent/     #   Python package: orchestrator, autonomy, api routers
│   │   │   ├── modules/      #     11 MCP tool servers (general, homeassistant, plex, music_assistant,
│   │   │   │                 #       face, vision, device_action, github, qdrant, reminder, mqtt)
│   │   │   └── autonomy/     #     background engine (schedule, turn, tool gating, notifiers)
│   │   └── frontend/         #   SvelteKit dashboard (static adapter)
│   ├── speech-to-text/       # Faster-Whisper
│   ├── text-to-speech-kokoro/ # Default voice engine
│   ├── text-to-speech/       # Optional Chatterbox-Turbo
│   ├── vllm/  vllm-vision/   # LLM backends (chat model also serves vision; vllm-vision shelved)
│   ├── text-to-image/        # ComfyUI
│   ├── face-recognition/     # InsightFace buffalo_l
│   ├── postgres/ qdrant/         # Embeddings uses an upstream image
│   ├── nginx/ mosquitto/
├── shared/                   # shared_config.py, logger, trace_id
└── docs/                     # deep-dive docs, per-service READMEs, integration guides
```

---

## Documentation

| | |
|---|---|
| [Next steps](docs/next-steps.md) | Active coding queue and separately authorized camera rollout |
| [Shared HC plan](docs/havencore-project.md) | Milestones, verification and open decisions |
| [HavenCore camera plan](docs/camera-plan.md) | Local camera service, recognition, audio triggers and rollout |
| [Android coverage](https://github.com/ThatMattCat/havencore-companion-app/blob/main/docs/mobile-coverage.md) | Phone actions, dashboard administration and gaps |
| [Companion pairing](docs/companion-pairing.md) | Phone grants, room displays, alerts, playback and management |
| [Architecture](docs/architecture.md) | System diagrams, data flow, scaling notes |
| [Getting started](docs/getting-started.md) | Install, GPU setup, first-run walkthrough |
| [Configuration](docs/configuration.md) | Environment and service settings |
| [API reference](docs/api-reference.md) | REST, WebSocket, OpenAI-compat |
| [Agent internals](docs/services/agent/README.md) | Orchestrator, MCP manager, DB layer |
| [Autonomy engine](docs/services/agent/autonomy/README.md) | Background dispatcher, agenda kinds, tier-gated tools, guardrails |
| [Memory tiers](docs/services/agent/autonomy/memory/README.md) | L2/L3/L4 consolidation |
| [Tool development](docs/services/agent/tools/development.md) | Adding an MCP server |
| [Home Assistant integration](docs/integrations/home-assistant.md) | HA setup + tool reference |
| [Media control](docs/integrations/media-control.md) | Plex / Music Assistant / TV wake |
| [Troubleshooting](docs/troubleshooting.md) | Common failures + fixes |

---

## Status & goals

This is a real thing I use every day — not a weekend demo. It's also unapologetically bespoke: it runs on *my* hardware, against *my* Home Assistant, with *my* Signal account as the notification channel. The repo is public and the code is readable, but config portability is an ongoing effort and there are rough edges you'd hit trying to run it cold.

**Tour the interesting bits:**
- [`services/agent/selene_agent/orchestrator.py`](services/agent/selene_agent/orchestrator.py) — event-driven agent loop with per-turn metrics, safety limits, and session timeout handling.
- [`services/agent/selene_agent/autonomy/`](services/agent/selene_agent/autonomy/) — autonomy engine: tier-gated tools, per-signature cooldowns, fresh-session invariant, full audit trail.
- [`services/agent/selene_agent/utils/mcp_client_manager.py`](services/agent/selene_agent/utils/mcp_client_manager.py) — MCP connections and schema translation for MCP tool servers.
- [`services/agent/frontend/`](services/agent/frontend/) — SvelteKit dashboard, WebSocket chat store, streaming tool-call cards.
- [`compose.yaml`](compose.yaml) — service topology, GPU device assignments, health checks.

## Companion projects

- [**havencore-satellite-firmware**](https://github.com/ThatMattCat/havencore-satellite-firmware) — ESP32-S3-BOX-3 voice satellite firmware (wake-word, mic, speaker, on-device "Hey Selene").
- [**havencore-companion-app**](https://github.com/ThatMattCat/havencore-companion-app) — native Android Companion and Kiosk modes, voice assist, device actions and UnifiedPush.

## License

[LGPL v2.1](./LICENSE). Do what you want, share improvements back.

## Acknowledgments

Standing on the shoulders of [vLLM](https://github.com/vllm-project/vllm), [Kokoro](https://github.com/hexgrad/kokoro), [Faster-Whisper](https://github.com/SYSTRAN/faster-whisper), [Home Assistant](https://www.home-assistant.io/), [Qdrant](https://qdrant.tech/), [ComfyUI](https://github.com/comfyanonymous/ComfyUI), [MCP](https://modelcontextprotocol.io/), and the Svelte team.

<div align="center">

**Built by [Matt](https://github.com/ThatMattCat).**

</div>
