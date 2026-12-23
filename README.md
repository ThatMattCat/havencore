<div align="center">

# HavenCore

### A self-hosted, GPU-accelerated AI that actually lives in your house.

Local voice and vision, Home Assistant controls and camera visits in one web dashboard.

[![License: LGPL v2.1](https://img.shields.io/badge/license-LGPL_v2.1-blue.svg)](./LICENSE)
[![Docker Compose](https://img.shields.io/badge/deploy-docker_compose-2496ED?logo=docker&logoColor=white)](./compose.yaml)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-downloads)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](./services/agent/pyproject.toml)
[![SvelteKit](https://img.shields.io/badge/SvelteKit-dashboard-FF3E00?logo=svelte&logoColor=white)](./services/agent/frontend)
[![FastAPI](https://img.shields.io/badge/FastAPI-agent-009688?logo=fastapi&logoColor=white)](./services/agent)

[**Cameras**](#cameras) · [**Web UI**](#web-ui) · [Android](#android-phones-and-shared-tablets) · [Getting started](#running-it) · [Documentation](#documentation)

![HavenCore dashboard at dusk with Ask Selene, home activity, a two-week chart and service health](docs/images/dashboard.png)

[Mobile browser view](docs/images/dashboard-mobile.png) · [Dashboard guide](services/agent/frontend/README.md)

<sub>All screenshots show the web dashboard with synthetic data. The garden scene is AI-generated.</sub>

</div>

## What this is

I built **HavenCore** to run my own AI assistant, **Selene**, on five RTX 3090s in my shed. I can ask her what's on the garden path, check which lights are on and pick up the conversation later. She also runs scheduled briefings, watches for changes around the house and delivers reminders.

Use the web dashboard, the Android app or a voice satellite. Docker Compose runs the server. Whisper transcribes speech, Muse Glimmer 1.5 30B with DFlash runs on vLLM, and Kokoro reads replies aloud. The default models run locally. Optional providers and tools such as web search and Signal can send data outside the home.

You can [run a smaller model](#running-it) on a single 24 GB card.

## Cameras

Open **Cameras → All cameras** to see the cameras Home Assistant already knows about. Search by name, entity ID or location. Assign a location for routines, or enable stills on one camera and choose **Show still**. [Discovery](docs/services/camera/runbook.md#first-run) works without a person sensor, an RTSP URL or a camera worker.

> **Keep the dashboard on a trusted network.** It has no login. Anyone who can reach it can administer access, request enabled stills and see available visit evidence. Home Assistant stills can bypass camera worker masks. Enabling stills leaves recording, analysis, alerts and paired access unchanged.

![All cameras showing a requested still of a ginger cat on a garden path at dusk](docs/images/cameras.png)

### Ask Selene about the view

Ask “What’s on the garden path right now?” and Selene can [describe a fresh frame](docs/services/agent/tools/vision.md). Chat uses a separate [Home Assistant script](docs/services/agent/tools/mqtt.md#required-ha-side) that captures snapshots from multiple cameras and publishes their URLs over MQTT. Selene selects the requested view.

Follow up with “Are the garden lights on?” and she checks Home Assistant. In **Chat**, expand a tool call to inspect its arguments or open the result. **Turn details** shows how much time the model and tools took.

![Chat showing the garden camera request, Selene’s description of the cat and a follow-up light check with timings](docs/images/chat-live.png)

For people at the door, the [face service](docs/services/face-recognition/README.md#pipeline-per-trigger-event) checks a burst of frames. Ask about [recent visitors](docs/services/agent/tools/face.md), or open **People → Face events** to see why a view was inconclusive. In **Needs review**, check related appearances together. You can correct a name, undo a review or rescan older sightings. [Adding a reference photo](docs/services/face-recognition/README.md#guided-enrollment) for future matches is a separate choice.

### Follow a visit

The [optional camera service](services/camera/README.md) groups related observations into visits. In this twelve-second visit, the cat crosses the path, pauses by the steps and leaves. Open **Camera visits → Wildlife and activity recap** to find the encounter in the last 24 hours. Choose **Open visit → Show object paths** to follow it point by point.

| Wildlife and activity recap | Measured path playback |
|---|---|
| ![Daily activity counts and three possible animal encounters with a clip frame open for the cat](docs/images/camera-wildlife.png) | ![A twelve-second visit with six events beside the animal’s plotted path and playback controls](docs/images/camera-paths.png) |

- **Find a visit** by time, activity, zone, crossing direction, person or face outcome. Check for gaps and possible routes between cameras. With [grouping edits](services/camera/README.md#dashboard-visit-edits) enabled, split or merge closed visits on the same camera.
- **Replay a path** with the slider, arrow keys or [text timeline](docs/api-reference.md#measured-path-playback). Gaps break the line. Paths work without saved video. Open an available silent clip to seek to the approximate time of a sample.
- **Check the evidence** when recording is enabled. Review an eligible face crop or request a frame from a retained clip in the [wildlife gallery](docs/api-reference.md#wildlife-and-activity-recap). Animal labels are tentative.

<details>
<summary><b>Camera controls in pictures</b> · Filters, zones, calibration and health</summary>

| Search visit history | Draw zones, exclusions and crossing lines |
|---|---|
| ![Visit filters open with the steps zone entered above the garden timeline](docs/images/camera-visits.png) | ![Porch zone with four editable corners, a crossing line, a masked area and a simulated walk](docs/images/camera-zones.png) |

**Setup & profiles** lets you test an approved source for shadow processing, compare capture and storage settings, and restore a previous revision. [Replay a simulated walk](services/camera/README.md#edit-zones-exclusions-and-lines) before saving a shape. In [Rules and recipients](docs/companion-pairing.md#camera-rules), compare what would happen during quiet hours and who would receive an alert. Saving the rule sends nothing.

| Try a sensitivity change | Inspect a camera worker |
|---|---|
| ![Calibration simulator comparing detected visitors and false triggers at two sensitivity settings](docs/images/camera-calibration.png) | ![Camera health showing stream lag, detector load, recognition outcomes and input status](docs/images/camera-health.png) |

[Calibration](docs/api-reference.md#camera-calibration-simulator) uses labeled examples and a simulated Home Assistant device. You can try it without a camera. [Health](docs/api-reference.md#camera-health) uses a running service's reports to show missed scans, processing load and reasons a face was rejected.

</details>

### What runs today

[Home Assistant camera discovery](docs/services/camera/verification.md#live-dashboard-release) is live on my dashboard. The existing face service and [camera routines](docs/services/agent/autonomy/cameras.md) handle everyday events. **Frigate still records.** Continuous recording in HavenCore is [planned](docs/camera-plan.md#continuous-recording-plan).

**Direct video processing is experimental and off by default.** A [temporary camera trial](docs/services/camera/verification.md#live-one-login-walk) tracked a person on both walks past the camera. Timing between streams remains unverified. The trial ran without face matching or saving visits. The [end-to-end rehearsal](docs/services/camera/verification.md#connected-system-rehearsal) used generated inputs. Keep new camera alerts disabled with `AUTONOMY_CAMERA_ALERTS={}` outside isolated tests.

In [two-pass tests](docs/camera-integration.md#cam-26), the lower-resolution feed produced the first report. Buffered high-resolution video then added detail to the same visit. The [CPU candidate](docs/services/camera/verification.md#two-pass-release-rehearsal) passed isolated upgrade and recovery checks. Live comparison and calibration still need separate approval.

The [next camera phase](docs/camera-integration.md#local-event-recording) will save original-quality event video locally, then add detailed paths and recognition to the same visit after it closes. The [private recorder](docs/services/camera/verification.md#visit-recording-recovery) has saved and recovered silent H.264 and HEVC recordings for generated visits only. The worker stays off.

---

## Web UI

Start a [conversation](#ask-selene-about-the-view) from the dashboard, jump to a device type from **Home overview**, or press **Ctrl K** or **⌘ K** to search for a page. On a phone, tap Search in the top bar.

**Playgrounds** lets you try all four services from the browser. Listen to a voice, transcribe a recording, ask about an image or short video, or refine a prompt and generate an image with Qwen-Image 2.1.

![Playgrounds with illustrated cards for text to speech, speech to text, vision and image generation](docs/images/playgrounds.png)

| Devices | Autonomy |
|---|---|
| ![Home Assistant lights with entity IDs, current states and last change times](docs/images/devices.png) | ![Autonomy with a speaker announcement draft, scheduled briefings, reminders and routines](docs/images/autonomy.png) |
| Filter Home Assistant entities by type, search by state or show only active devices. | Review the agenda, check the hourly limit or pause the dispatcher. |

<details>
<summary><b>More of the dashboard</b> · History, memory, metrics and system health</summary>

| History | Memory |
|---|---|
| ![Saved conversations by device with a kitchen conversation open and Resume controls](docs/images/history.png) | ![Memory counts, semantic search and saved preferences in persistent context](docs/images/memory.png) |
| Open a saved exchange and resume the session in Chat. | Search by meaning and decide which facts Selene keeps. |

| Metrics | System |
|---|---|
| ![Seven days of agent activity, response times, top tools and usage by device](docs/images/metrics.png) | ![System health with the active model provider, connected MCP servers and searchable tool inventory](docs/images/system.png) |
| Compare response times, tool use and activity by device. | Inspect service health, the model provider, registered tools and live logs. |

</details>

---

## Android phones and shared tablets

The [Android app](https://github.com/ThatMattCat/havencore-companion-app) has two roles.

- **Companion** opens Home with Today and recent chats. Create transcribes audio, generates speech and images, and analyzes media you select. Pair a personal phone for private reminders, room controls, memory, routines, camera review and metrics. New phone pairings include reminders. The owner grants additional access separately.
- **Kiosk** gives a shared tablet its own pairing, room and PIN-protected settings. Unlock once to select devices across rooms, arrange and resize tiles, and grant specific actions. [Ask Selene](docs/companion-pairing.md#ask-selene-conversations) supports everyday conversation and follow-up questions. Selene can suggest changes to selected devices for tap confirmation. The room also supports a dim clock, optional moon avatar, household alerts and individual live camera tiles. Streams start muted and require local consent. A designated phone can check display health and adjust screen settings after local opt-in.

**Create** uses Qwen-Image 2.1 on Android and the web. Pick one of seven ratios, optionally review a local Enhance suggestion, then generate. Each mobile job has its own HTTPS grant.

**Camera access** is per device. A personal phone needs separate [grants for visit history, silent clips and sound labels](docs/companion-pairing.md#visit-history-and-evidence-cam-08a). Shared displays have their own live view permissions and cannot browse visit history. [Private alerts](docs/companion-pairing.md#camera-alerts) require phone consent and separate server activation.

Open [Permissions](docs/companion-pairing.md#dashboard-permissions) to invite a device, edit roles or revoke access. Match the full pairing ID before saving. **Anyone who can reach the dashboard can change access.** Keep the gateway and direct service ports on a trusted network.

Start with [Android setup](docs/integrations/companion-app.md) and the [owner commands](docs/companion-pairing.md#owner-commands). Use a trusted HTTPS gateway for pairing and mobile image jobs. Keep chat, the dashboard and general push registration on a trusted network.

The [HC plan](docs/havencore-project.md) records implementation and deployment through HC-38. The [device checks](docs/havencore-project.md#device-checks) track the extended tablet trial and live phone checks separately.

---

## Engineering highlights

### Local video and sound processing

The [camera worker](services/camera/README.md) can detect motion directly in RTSP video, track people, vehicles and animals, and record zone entries, dwell times and line crossings. It buffers compressed video in memory to recover earlier views. Detection runs on the CPU by default. An experimental [USB Coral worker](services/camera/README.md#usb-coral-worker) supports reduced-rate CPU fallback.

- **Shadow mode** compares tracks with existing camera events. The optional `camera-shadow` Compose profile has its own PostgreSQL database and MQTT broker. It can use [Home Assistant inputs](services/camera/README.md#home-assistant-inputs) alongside video or on their own. It cannot record media or send alerts.
- **The [single-camera pilot](services/camera/README.md#single-camera-pilot)** runs separately. It can select masked face crops for a read-only match and retain [private event evidence](services/camera/README.md#private-event-evidence) under explicit storage and expiry limits. Recording defaults off. Opt in separately to [sound detection](services/camera/README.md#pilot-sound) to log events such as knocks and barks with timestamps, without saving audio.
- **Private APIs** let a paired phone [ask about recorded visits](docs/api-reference.md#private-camera-history-questions) and request [movement and doorstep analysis](docs/api-reference.md#private-visit-analysis). These features are separate from ordinary chat. Analysis requires an enabled profile and has no app UI yet.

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
- InsightFace for recognition, optional ONNX detection for camera visits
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
│   Web UI / Companion / Kiosk         ESP32 voice satellite       │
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
│  │                 ├─ cameras ──► Home Assistant / face-rec      │
│  │                 ├─ visits ───► optional camera service        │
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

The default Muse Glimmer 1.5 30B with DFlash stack uses **four 24 GB cards** for the model (unquantized BF16, `-tp 4`, about 22 GB per card) plus a fifth for the helper services. Smaller setups can use Qwen2.5-72B-AWQ on two 24 GB cards or Qwen2.5-14B on a single card. Plan on about 150 GB of disk for images and volumes, plus 61 GiB for the default chat and draft weights.

Use a Linux host with NVIDIA GPUs, a recent NVIDIA driver, the container toolkit and Docker Compose v2. Configure [GPU placement](docs/configuration.md#gpu-settings), replace the MCP token placeholders, and install the [image model files](docs/services/text-to-image/README.md#default-model-qwen-image-21) for generation. Before starting nginx, follow the [certificate setup](docs/services/nginx/README.md) for your hostname.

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

See the [installation guide](docs/getting-started.md) for driver pinning, first-run checks and troubleshooting. With Home Assistant connected, [open All cameras](docs/services/camera/runbook.md#first-run) in the dashboard. Leave the camera processing profile and overlays off for discovery.

### Things worth knowing
- **Agent changes** require a fresh process. Use `docker compose up -d --build agent mcp-tools` for image or dependency changes. The production dashboard is baked into the agent image.
- **Hot reload for the dashboard:** `cd services/agent/frontend && npm run dev` — proxies to `:6002`.
- **MCP testing** is covered in the [tool development guide](docs/services/agent/tools/development.md).

---

## Repo layout

```
havencore/
├── compose.yaml              # Core services, optional profiles and a one-shot installer
├── compose.camera-*.yaml     # Optional camera integrations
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
│   ├── camera/               # Local tracking, visit history, evidence and replay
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
| [Camera quick start](docs/services/camera/runbook.md) | Discover Home Assistant cameras, set locations and request stills |
| [Camera service](services/camera/README.md) | Local video, tracking, sound, visits and offline replay |
| [Face recognition](docs/services/face-recognition/README.md) | Recognition, review, gallery references and retention |
| [Camera progress](docs/camera-integration.md) and [roadmap](docs/camera-plan.md) | Trial results, remaining work and rollout |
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
