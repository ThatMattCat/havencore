<div align="center">

# HavenCore

### A self-hosted, GPU-accelerated AI that actually lives in your house.

Local voice and vision, Home Assistant controls and recorded camera events with a verdict, in one web dashboard.

[![License: LGPL v2.1](https://img.shields.io/badge/license-LGPL_v2.1-blue.svg)](./LICENSE)
[![Docker Compose](https://img.shields.io/badge/deploy-docker_compose-2496ED?logo=docker&logoColor=white)](./compose.yaml)
[![CUDA](https://img.shields.io/badge/CUDA-12.9%2B-76B900?logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-downloads)
[![Python](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)](./services/agent/pyproject.toml)
[![SvelteKit](https://img.shields.io/badge/SvelteKit-dashboard-FF3E00?logo=svelte&logoColor=white)](./services/agent/frontend)
[![FastAPI](https://img.shields.io/badge/FastAPI-agent-009688?logo=fastapi&logoColor=white)](./services/agent)

[**Cameras**](#cameras) · [**Web UI**](#web-ui) · [Android](#android-phones-and-shared-tablets) · [Getting started](#running-it) · [Documentation](#documentation)

![HavenCore dashboard at dusk with Ask Selene, home activity, a two-week chart and service health](docs/images/dashboard.png)

[Mobile browser view](docs/images/dashboard-mobile.png) · [Dashboard guide](services/agent/frontend/README.md)

<sub>All screenshots show the web dashboard with invented data. The camera views are [drawn by a script](services/agent/frontend/README.md#readme-pictures), not recorded. The dashboard banner is AI-generated.</sub>

</div>

## What this is

I built **HavenCore** to run my own AI assistant, **Selene**, on five RTX 3090s in my shed. I can ask her what's on the garden path, check which lights are on and pick up the conversation later. She also runs scheduled briefings, watches for changes around the house and delivers reminders.

Use the web dashboard, the Android app or a voice satellite. Docker Compose runs the server. Whisper transcribes speech, Muse Glimmer 1.5 30B with DFlash runs on vLLM, and Kokoro reads replies aloud. The default models run locally. Optional providers and tools such as web search and Signal can send data outside the home.

You can [run a smaller model](#running-it) on a single 24 GB card.

## Cameras

HavenCore records what happens outside the house, works out what each recording shows and says whether it is worth your attention. Three panoramic cameras are watched: one at the front and two over the back yard. Everything runs on the server in the shed. No video leaves the house. **Notifications are off by default: nothing is sent for an event until the owner turns them on**, and until then you read the results on the dashboard when you choose to. What exists, switched off: a hint with no content to chosen phones and a spoken sentence or chime on chosen speakers, once per visit, for the levels, hours and cameras set under Cameras → Settings → Notifications. While off, that page lists what would have been sent and why not.

![Cameras with the day's events listed on the left and, on the right, an open event judged Notable: a drawn courier at a front door with boxes, a path and zone outlines over the picture](docs/images/cameras.png)

> **Keep the dashboard on a trusted network.** It has no login. Anyone who can reach it can administer access, request enabled stills, watch or delete recorded camera events and change zones, notes and watched cameras.

### From a sensor to a verdict

The always-on [camera worker](docs/services/camera/README.md) does the work in five steps.

1. **The camera's own sensors open the event.** Each camera's person, vehicle and animal sensors are read from Home Assistant. One of them turning on opens an event and 15 seconds of quiet closes it. The low-resolution stream only feeds the live picture. If Home Assistant is away for five minutes, a small detector on that stream takes over until it returns.
2. **Full resolution, from before the trigger.** The last 60 seconds of the full-resolution stream stay in memory, so a recording starts up to 30 seconds before the sensor fired. Nothing is written to disk until an event opens.
3. **Analysis afterwards.** Each clip is decoded once. Pieces of one person or animal are joined into a single subject when a track breaks behind a tree or a dropped frame. Every face found for a subject goes into one vote, so views that disagree name nobody. An animal gets a species.
4. **Where it happened.** Draw areas (property, street, driveway, door) and lines on each camera's picture. Every subject then carries where it went, such as "crossed onto the property at 0:09". Zones only tag. They never hide or delete video.
5. **Is this a concern?** Every finished event gets a verdict of **No concern**, **Notable** or **Concern** with one plain sentence. Rules settle the easy cases, such as traffic on the street. Everything else is one short text question to the local chat model, with your household notes, the previous ten minutes and any linked events. A Notable or Concern answer gets a second look with two pictures from the clip.

Finished events move from a local buffer to a network share. The oldest are deleted first when the share fills. A deleted event waits in **Recently deleted** for 24 hours before it is removed.

### Review an event

**Events** groups recordings by day, with a timeline of each camera above the list. Filter by verdict, kind, person, place or camera. Each filter shows its count. Search names, cameras and reasons, or fold the quiet events away.

![An open garden event: the verdict sentence and the facts behind it, a three-event visit, the panoramic player with boxes, paths and zone outlines over a drawn person and dog, and the subject card with Yes and Not buttons](docs/images/camera-event.png)

Open an event to read the verdict and **Why?**, the facts the verdict was given. The player follows a subject across the panorama, zooms, shows a minimap of the whole view and goes full screen. Boxes, paths and zones are separate overlays. A **Visit** links events that continue one another on the same camera, so a name recognised in the first carries into the next as "Probably".

Each subject has a card with its best pictures, where it went and how long it stayed. **Who is this?** adds a saved face to a person after the face service's checks. If the verdict, a name or an animal is wrong, say so. Your answer is kept with the event, shown in the list, and given to later verdicts as context.

| Select and act | Live |
|---|---|
| ![The events list filtered to people with four events selected and a bar offering Judge again, Right and Delete](docs/images/cameras-select.png) | ![Live pictures of three drawn camera views with sensor chips, one camera marked as recording](docs/images/cameras-live.png) |
| Select events one by one, by day or all that match, then judge them again, confirm them or delete them. | A fresh picture from each camera about once a second, the sensors that are on, and a button to record 15 seconds now. |

| Zones | Settings |
|---|---|
| ![The zone editor on a drawn front view with street, garden, driveway and porch areas and a property line](docs/images/cameras-zones.png) | ![Camera settings: three watched cameras, household notes for the verdict, storage on the share and local buffer, and Recently deleted](docs/images/cameras-settings.png) |
| Draw areas and lines on the live picture or on a stored event, then apply them to stored events without reading video again. | Add cameras from the Home Assistant list, write the household notes and watch storage. |

**Stills and locations**, under Settings, lists every camera Home Assistant knows, watched or not. Assign a location for routines, or enable stills on one camera. That choice leaves recording, analysis and paired access unchanged.

### People

The [face service](docs/services/face-recognition/README.md#pipeline-per-trigger-event) keeps its own record of faces at the door. Ask Selene about [recent visitors](docs/services/agent/tools/face.md), or open **People → Face events** to see why a view was inconclusive. Filter by state, outcome, camera or person, select several and label, ignore or delete them together. In **Needs review**, check related appearances together. You can correct a name, undo a review or rescan older sightings. [Adding a reference photo](docs/services/face-recognition/README.md#guided-enrollment) for future matches is a separate choice.

![Face events with filter chips and counts, drawn snapshots of recognised and unmatched figures, three selected, and a bar offering Label, Ignore and Delete](docs/images/people-face-events.png)

### Ask Selene about the view

Ask “What’s on the garden path right now?” and Selene can [describe a fresh frame](docs/services/agent/tools/vision.md). Chat uses a separate [Home Assistant script](docs/services/agent/tools/mqtt.md#required-ha-side) that captures snapshots from multiple cameras and publishes their URLs over MQTT. Selene selects the requested view.

Follow up with “Are the garden lights on?” and she checks Home Assistant. In **Chat**, expand a tool call to inspect its arguments or open the result. **Turn details** shows how much time the model and tools took.

![Chat showing the garden camera request, Selene’s description of the cat and a follow-up light check with timings](docs/images/chat-live.png)

### On a phone

The Cameras pages work at phone width in a browser. The list becomes one column and an open event takes the whole screen.

<p align="center">
<img src="docs/images/cameras-mobile.png" width="320" alt="The events list at phone width with a day timeline and rows with small drawn pictures">
&nbsp;&nbsp;
<img src="docs/images/camera-event-mobile.png" width="320" alt="An open event at phone width: a drawn cat on a garden path with its box, path and zone outlines in the player">
</p>

The Android app has its own read-only [Camera events](#android-phones-and-shared-tablets) screen for paired phones.

### What has run for real, and what has not

All three cameras record and are analysed today. Real events have been opened by the cameras' sensors, recorded from before the trigger and joined into one person per event. Stored real events have been judged and re-tagged on the share. The deployed pages were opened in a headless browser with real events.

Still unverified on real video or real devices:

- **Two different people in one event.** Every recorded person event so far shows a single person. Only unit tests cover keeping two apart. Nothing is joined across cameras.
- **Enrolling from a recording.** Nobody has been enrolled through **Who is this?** yet, so the name appearing afterwards is untested.
- **Zones on the back yards.** The front camera has real shapes, and real events there are tagged on the property, at the door and crossing the line. The two back-yard cameras have none yet, so nothing there is tagged.
- **Whether the verdicts are right.** Stored real events carry all three levels, but nobody has gone through the Concern and Notable ones to say how many deserve it. No known stranger or unlikely animal has been recorded.
- **Corrections.** Only a corrected verdict level was tried on the real system. Correcting a real person or animal is still to come.
- **The rebuilt pages in everyday use.** The owner played clips and drew the front camera's zones on the earlier pages, on a desktop and a phone browser. The rebuilt event view, player and zone editor have so far run only in headless Chromium against real events.
- **Overlays on a phone.** The Android Camera events screen is installed on a phone and a tablet and plays real clips. Its boxes, paths and zones, and the small subject pictures in its list, have not been checked against real clips on a device.

The pictures above are drawn, not recorded. See [camera goals and status](docs/next-steps.md#camera-goals-and-status) and the [open items](docs/todo.md).

The existing face service and [camera routines](docs/services/agent/autonomy/cameras.md) still handle everyday events, and **Frigate still records** continuously as the independent recorder. The earlier shadow, pilot and visit work was removed on 2026-12-24.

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

**Camera access** is per device. A personal phone needs a [grant for each Home Assistant camera](docs/companion-pairing.md#camera-and-people-access-hc-16) and a separate one for people and detections. Shared displays have their own live view permissions.

[**Camera events**](https://github.com/ThatMattCat/havencore-companion-app#camera-events) is a read-only screen for a paired phone that has the per-camera [Camera events permission](docs/companion-pairing.md#camera-events-on-a-phone), which is off by default. It lists recorded events with a small picture of the subject that mattered, the verdict and its sentence, and plays the clip with boxes, paths and zone shapes drawn over it. Nothing can be changed or deleted from the phone. The app does not show event notifications yet: the server side [is built and switched off](docs/companion-pairing.md#camera-notifications). It is installed on a phone and a tablet and plays real clips; the overlays have not yet been checked against real clips on a device. The app's earlier Camera visits, rules, alerts and setup screens [are gone](docs/companion-pairing.md#phone-camera-setup).

Open [Permissions](docs/companion-pairing.md#dashboard-permissions) to invite a device, edit roles or revoke access. Match the full pairing ID before saving. **Anyone who can reach the dashboard can change access.** Keep the gateway and direct service ports on a trusted network.

Start with [Android setup](docs/integrations/companion-app.md) and the [owner commands](docs/companion-pairing.md#owner-commands). Use a trusted HTTPS gateway for pairing and mobile image jobs. Keep chat, the dashboard and general push registration on a trusted network.

The [HC plan](docs/havencore-project.md) records implementation and deployment through HC-38. The [device checks](docs/havencore-project.md#device-checks) track the extended tablet trial and live phone checks separately.

---

## Engineering highlights

### Local camera recording and analysis

The [camera worker](services/camera/README.md#live-worker) reads two RTSP streams from each of three cameras. Each camera's own person, vehicle and animal sensors, read from Home Assistant over a read-only websocket, open and close events. The full-resolution stream, 7680 × 2160 on the front camera, stays in a 60 second memory ring, so an event includes video from before its trigger. Nothing is written until an event opens.

- **Analysis afterwards.** Each recording is decoded once in its own process, one clip at a time. YOLOX-L runs on a shared GPU with a memory cap and falls back to the CPU when the GPU is full.
- **One subject per person.** Broken tracks are joined by time, position, clothing colour and the face vote. The tracks themselves are kept as tracked.
- **Faces.** Every full-resolution frame of a person track is measured by the face service. The best three views are matched. Views that disagree name nobody.
- **Zones.** Areas and lines are applied to stored tracks, so changed shapes re-tag old events without reading video.
- **Verdict.** Rules first, then one text question to the chat model, then a second look with two pictures for anything notable. The answer is checked before it is stored. The worker never notifies; the agent's [notifications](services/camera/README.md#notifications) read the stored level and are off until the owner turns them on.
- **Storage.** Recordings with nothing moving keep only a report and a thumbnail. Finished events move from a 50 GB local buffer to a network share, and the oldest are deleted past a size limit.

### Single-process, event-driven agent orchestrator
The core loop ([`orchestrator.py`](services/agent/selene_agent/orchestrator.py)) is a typed async generator that emits `THINKING` / `TOOL_CALL` / `TOOL_RESULT` / `METRIC` / `DONE` / `ERROR` events. The WebSocket handler streams them straight to the dashboard; the OpenAI-compatible endpoint assembles them into SSE. **Same code path, three surfaces.**

### Per-session orchestrator pool with cold-resume
Concurrent users don't share state. A [`SessionOrchestratorPool`](services/agent/selene_agent/utils/session_pool.py) keyed by `session_id` gives each conversation its own orchestrator, its own messages, its own `asyncio.Lock` — so two dashboard tabs or a dashboard plus a voice puck never race on each other's turns. The pool runs a 30-second idle sweep (flush timed-out sessions to Postgres, reinitialize in place), an LRU cap at 64 (evict + persist), and a shutdown flush (nothing lost on restart). A stored `session_id` can be cold-resumed from the DB via `POST /api/conversations/{id}/resume` — the `/history` page's **Resume** button hydrates a past conversation straight into `/chat` and keeps going. `/v1/chat/completions` deliberately bypasses all of this: it's stateless by design, ephemeral orchestrator per request, caller owns the history.

### MCP all the way down
The [MCP client manager](services/agent/selene_agent/utils/mcp_client_manager.py) discovers tools over Streamable HTTP from the [mcp-tools service](docs/services/mcp-tools/README.md). Each module has its own bearer token. The agent translates tool schemas into OpenAI function calls. Android talks to the agent and never needs MCP credentials.

**11 MCP servers, 70 tools** with all integrations configured. The inventory includes Home Assistant (20), General — web/Wolfram/Wikipedia/Brave/weather/webpage-fetch/image-gen/Signal/multimodal (8), Music Assistant (8), GitHub self-inspection — code search/read + Issues (7), Plex (5), Vision — describe/identify/OCR/compare camera snapshots (5), Face — who's at the door, recent visitors, enrollment, access levels (5), Companion-app device actions — phone camera, alarms (5), Qdrant memory (3), Reminders (3), MQTT camera snapshots (1).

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
- InsightFace for recognition, ONNX detectors (YOLOX-L on GPU) for camera events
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
│  │                 ├─ camera-events ─► camera worker (6020)      │
│  │                 │     3 cameras · HA sensors · verdict        │
│  │                 └─ autonomy engine (asyncio)                  │
│  │                                                               │
│  │   stt (6001)  tts (6015)  comfy (8188)  [vllm-vision: opt]    │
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

See the [installation guide](docs/getting-started.md) for driver pinning, first-run checks and troubleshooting. With Home Assistant connected, open **Cameras → Settings** in the dashboard and add cameras from the Home Assistant list. The [camera worker](docs/services/camera/README.md) needs a saved login from `scripts/cam` before it can start.

### Things worth knowing
- **Agent changes** require a fresh process. Use `docker compose up -d --build agent mcp-tools` for image or dependency changes. The production dashboard is baked into the agent image.
- **Hot reload for the dashboard:** `cd services/agent/frontend && npm run dev` — proxies to `:6002`.
- **MCP testing** is covered in the [tool development guide](docs/services/agent/tools/development.md).

---

## Repo layout

```
havencore/
├── compose.yaml              # Core services, optional profiles and a one-shot installer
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
│   ├── camera/               # Always-on camera worker: recording, analysis, zones, verdict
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
| [Goals and status](docs/next-steps.md) | Camera results and shared work queue |
| [Shared HC plan](docs/havencore-project.md) | Milestones, verification and open decisions |
| [Camera service](docs/services/camera/README.md) | Sensors, recording, analysis, zones, verdict and review |
| [Cameras pages design](docs/design/cameras-ui/README.md) | The four Cameras pages as built, step by step |
| [Open items](docs/todo.md) | What is unverified or not built yet |
| [Live worker notes](services/camera/README.md#live-worker) | Settings, file formats and measurements |
| [Face recognition](docs/services/face-recognition/README.md) | Recognition, review, gallery references and retention |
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
