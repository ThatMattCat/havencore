# Architecture Overview

HavenCore is built as a distributed microservices architecture using Docker containers. This design provides scalability, maintainability, and flexibility for different deployment scenarios.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Client Applications                     │
├─────────────────────────────────────────────────────────────────┤
│ Dashboard │ Android phone or Kiosk │ Voice and API clients      │
└─────────────────┬───────────────┬─────────────┬─────────────────┘
                  │               │             │
┌─────────────────┴───────────────┴─────────────┴─────────────────┐
│                    Nginx Gateway (80/443)                      │
├─────────────────────────────────────────────────────────────────┤
│                    Reverse Proxy & Router                      │
└─────┬─────────┬─────────────┬─────────────┬───────────────────┘
      │         │             │             │
┌─────▼─────┐ ┌─▼───────┐ ┌───▼─────┐ ┌─────▼─────┐
│   Agent   │ │   STT   │ │   TTS   │ │   Data    │
│  (6002)   │ │ (6001)  │ │ (6005)  │ │ Services  │
└─────┬─────┘ └─────────┘ └─────────┘ └─────┬─────┘
      │                                     │
┌─────▼─────────────────────────────────────▼─────┐
│              Backend Services                   │
├─────────────────────────────────────────────────┤
│ vLLM (8000) │ PostgreSQL │ Qdrant              │
└─────────────────────────────────────────────────┘
```

## Core Services

### 1. Nginx Gateway (Ports 80/443)
**Purpose**: API Gateway and Reverse Proxy
- Routes external requests to appropriate services
- Terminates TLS for `selene.renman.wtf` on 443 — Let's Encrypt cert kept fresh by a `certbot` sidecar service via Cloudflare DNS-01 (see the [nginx service doc](services/nginx/README.md)); port 80 stays plain HTTP for LAN clients (rate limiting is not configured by default)
- Handles CORS and request preprocessing
- Provides a common entry point for dashboard, phone, Kiosk and voice clients

**Key Features**:
- OpenAI-compatible API routing
- Health check aggregation
- Request/response transformation
- Static file serving

### 2. Agent Service (Port 6002)
**Purpose**: Main AI logic, tool calling engine, and dashboard UI
- Orchestrates conversation flow and context management
- Executes function/tool calling for external integrations via MCP
- Manages conversation history and user sessions
- Serves a custom SvelteKit dashboard (static SPA) with chat, metrics, service playgrounds, Home Assistant views, and live logs

**Key Components**:
- **Session Orchestrator Pool**: per-session `AgentOrchestrator` instances keyed by `session_id`, with per-session locks, a 30s background sweep that summarizes-and-resets sessions on either idle window or token-budget overrun (the budget tracks the active provider's `max_model_len`), LRU cap (64 sessions) with oversized-buffer summarization on eviction, cold-resume from the history DB, and shutdown flush. `/api/chat` and `/ws/chat` route through the pool; `/v1/chat/completions` bypasses it with an ephemeral orchestrator for stateless OpenAI-compat calls.
- **Orchestrator**: Event-based agent loop with per-turn metrics
- **MCP Client Manager**: Tool discovery and lifecycle across MCP servers (Streamable HTTP sessions to the `mcp-tools` service)
- **Conversation Database**: PostgreSQL session and history management — rows keyed by externally-stable `session_id` (dashboard tab UUID, Selene-puck mac-hash) so a single logical device accumulates turns across restarts
- **Metrics Database**: `turn_metrics` table with LLM/tool/total timings
- **Service Proxies**: `/api/{tts,stt,vision,comfy}/*` forward to sibling containers for the playground UIs

**Architecture Pattern**: Single-port async FastAPI (uvicorn) serving static SPA + REST + WebSocket + OpenAI-compatible endpoints; tools are executed by the separate [`mcp-tools` service](services/mcp-tools/README.md) over MCP Streamable HTTP. Port 6006 hosts the [face-recognition service](services/face-recognition/README.md).

### 3. Speech-to-Text Service (Port 6001)
**Purpose**: Audio Transcription and Processing
- Converts spoken audio to text using Whisper models
- Handles multiple audio formats and preprocessing
- Provides OpenAI-compatible transcription API (`POST /v1/audio/transcriptions`)

**Model Pipeline**:
```
Audio Input → Preprocessing → Whisper Model → Text Output
     ↓              ↓             ↓            ↓
  Format Detection  Normalization  GPU Inference  Post-processing
```

### 4. Text-to-Speech Service (Port 6005)
**Purpose**: Audio Generation and Voice Synthesis
- Two mutually-exclusive engines, selected by `COMPOSE_PROFILES` + `TTS_PROVIDER`: **Kokoro** (`text-to-speech-kokoro`, default — small/fast, fixed voices) and **Chatterbox-Turbo** (`text-to-speech`, opt-in — expressive zero-shot cloning, streaming, paralinguistic tags).
- Both expose an OpenAI-compatible `/v1/audio/speech` surface and an `X-Visemes` Rhubarb header for avatar lip-sync. The NDJSON per-sentence `/v1/audio/speech/stream` endpoint is Chatterbox-only; under Kokoro the agent degrades streaming to a single-shot buffered stream.
- Both answer at the `text-to-speech` network alias, so the agent's TTS client + `/api/tts/*` proxy and nginx reach whichever engine is active at `text-to-speech:6005`.
- For an interactive UI, use the agent dashboard's TTS playground at `/playgrounds/tts` (proxies through the agent service) — synthesis, voice cloning (Chatterbox), and runtime-default voice management.

### 5. PostgreSQL Database (Port 5432)
**Purpose**: Persistent Data Storage
- Conversation history and session management
- User preferences and configuration
- Tool execution logs and analytics
- System metrics and monitoring data
- [Device credentials, grants and reminder outcomes](services/postgres/README.md#companion-state)

**Schema Design**:
```sql
conversation_histories (
    id, session_id, conversation_data,
    created_at, metadata
)
```

### 6. LLM Backend Services (Port 8000; optionally 8001)
**Purpose**: Large Language Model Inference

#### vLLM Chat Backend (Port 8000)
- High-performance inference server
- Optimized for throughput and latency
- Supports quantized (compressed-tensors/AWQ/GPTQ) and full-precision models
- Serves `meta-models/Muse-Glimmer-1.5-30B` with DFlash, BF16 weights, low reasoning effort and 262k context
- Owns GPUs 0-3 outright (`-tp 4`); every other GPU service is pinned to GPU 4
- Vision and chat share the same KV cache. The server accepts two images and one video per request, with a 32-frame cap on video profiling and decoding.

#### vLLM Vision Backend (Port 8001) — optional, shelved
- Optional dedicated Qwen3-VL model, served under its repository ID
- Profile-gated (`profiles: ["vllm-vision"]`) and off by default since the chat model became multimodal; re-enable via `COMPOSE_PROFILES` and point `VISION_API_BASE` / `VISION_SERVED_NAME` back at it when vision load should not compete with chat for KV cache
- When enabled, pinned to GPU 4 via `CUDA_VISIBLE_DEVICES`, sharing it with the STT/TTS/embeddings/face/ComfyUI helpers (~10.5 GiB at the shared-card config)
- Service tunables exposed via `VISION_MODEL` / `VISION_MAX_MODEL_LEN` / `VISION_MAX_NUM_SEQS` / `VISION_GPU_MEM_UTIL`

### 7. Vector Database (Qdrant - Port 6333)
**Purpose**: Embeddings and Semantic Search
- Document embedding storage
- Semantic search capabilities
- RAG (Retrieval Augmented Generation) support
- Context enhancement for conversations

### 8. Embeddings Service (Port 3000)
**Purpose**: Text Embedding Generation
- Converts text to vector representations
- Supports multiple embedding models
- Integration with vector database
- Semantic similarity computation

### 9. Face Recognition Service (Port 6006)
**Purpose**: Identity for Home Assistant cameras — knows *who* a camera is seeing
- InsightFace `buffalo_l` (RetinaFace + ArcFace, 512-d) on a dedicated GPU
- Subscribes to `haven/face/trigger/{camera}` (HA fires it on person-detected)
- Bursts frames via HA `camera_proxy`, checks for one consistent subject and [compares distinct views and identities](services/face-recognition/README.md#matching-one-subject) in the Qdrant `faces` collection
- Persists detections + snapshots to Postgres / disk; publishes results to MQTT
- Log-only: detections are recorded and published; access-control enforcement is out of scope

Uses the existing Postgres + Qdrant + Mosquitto + HA primitives rather than introducing new infrastructure. See [Face Recognition](services/face-recognition/README.md) for full reference.

### 10. ntfy (UnifiedPush — Port 8585)
**Purpose**: Inbound push delivery to the companion Android app
- `binwiederhier/ntfy` server, no auth, LAN-only
- The phone-side ntfy app holds a long-lived WebSocket and acts as the user's UnifiedPush distributor
- The agent's `NtfyFanoutNotifier` (autonomy engine) POSTs payloads to per-device endpoint URLs registered via `/api/push/register`
- Memorability redirect: `http://<host>/ntfy` → `http://<host>:8585` via nginx (ntfy refuses sub-path hosting, so this is a 301, not a reverse proxy)

See [Companion App integration](integrations/companion-app.md) for the wire format, registration flow, and setup checklist.

## Data Flow Architecture

### Android clients

Android initiates all connections. The phone uses the existing chat,
history and playground APIs. Authenticated requests follow a separate
path through the agent.

```text
Phone or Kiosk → HTTPS nginx → api-agent:6002 → device registry in PostgreSQL
                                             → authorized feature handler
                                             → HA, scheduler, memory or media
```

- The [device registry](companion-pairing.md) separates personal phones
  from shared displays. Owners manage invitations, reusable roles
  and individual targets through [Permissions](companion-pairing.md#dashboard-permissions).
  The tablet editor uses one local PIN unlock. Published selections
  can span rooms. Touch and room voice share the same action limits.
  Each [live camera](companion-pairing.md#live-kiosk-cameras-hc-35)
  requires individual permission and local consent.
- [Ask Selene](companion-pairing.md#ask-selene-conversations) uses the
  display bearer for the conversation route. The local model sees the
  current selection, permitted actions and up to six recent exchanges.
  The tablet confirms proposals through the existing display controls.
  Speech recognition and synthesis use the same trusted origin without
  a display bearer. No personal chat session or memory is opened.
- General push fans out to registered endpoints. A private reminder
  creates one durable occurrence and can hint one phone. The recipient
  fetches details over HTTPS. Delivery, snooze and completion are distinct.
- Android receivers poll while active. HA speakers fetch a short-lived
  URL from their assigned IP. Display alerts follow HA events. A manager
  phone checks the latest tablet report to confirm screen changes.
- Use a single agent process for in-memory audio sessions and
  [mobile image jobs](api-reference.md#mobile-image-jobs). PostgreSQL
  preserves pairings and reminder outcomes across agent restarts.

### 1. Voice Interaction Flow
```
Voice Input → STT Service → Agent Service → LLM Backend
     ↓              ↓           ↓            ↓
Audio Processing  Transcription  Tool Calls  Text Generation
     ↓              ↓           ↓            ↓
TTS Service ← Response Text ← Tool Results ← LLM Response
     ↓
Audio Output
```

### 2. API Request Flow
```
Client Request → Nginx Gateway → Target Service
       ↓              ↓             ↓
   Authentication   Routing      Processing
       ↓              ↓             ↓
   Rate Limiting   Load Balance   Response
       ↓              ↓             ↓
Client Response ← Response ← Service Result
```

### 3. Tool Execution Flow
```
User Query → Agent → MCP Client Manager → mcp-tools Module
     ↓         ↓          ↓                    ↓
  Intent     Tool     Streamable HTTP      External API
Recognition  Selection  (bearer auth)      (HA/Search/etc)
     ↓         ↓          ↓                    ↓
  Response ← Result ← Tool Response ← API Response
```

## Integration Architecture

### Home Assistant Integration
- **Direct API Connection**: RESTful API calls to Home Assistant
- **Entity State Management**: Real-time device status monitoring
- **Service Execution**: Command and control capabilities
- **Event Streaming**: Real-time updates and notifications

### External Service Integration
- **Web Search**: Brave Search API integration
- **Computational**: WolframAlpha API for complex queries
- **Weather**: WeatherAPI for location-based forecasts
- **Knowledge**: Wikipedia and other knowledge sources

### MCP (Model Context Protocol) Support
- **`mcp-tools` service**: one Starlette app serving all 11 bundled tool modules over MCP Streamable HTTP (port 6010), one mount per module at `/mcp/<name>` with a per-mount static bearer token (`MCP_TOKEN_*`)
- **HTTP client**: the agent's `MCPClientManager` connects to each mount per the `MCP_SERVERS` JSON, discovers tools at startup, and converts them to OpenAI function-calling format via the `UnifiedTool` abstraction
- **Self-healing**: transport failures trigger a bounded background reconnect; after an `mcp-tools` restart, sessions heal lazily on the next tool call
- **External clients**: the nginx gateway proxies `/mcp/`, so any external MCP client can consume the mounts with the module's bearer token

## Deployment Architecture

### Container Orchestration
```yaml
services:
  - nginx (reverse proxy, TLS termination)
  - certbot (Let's Encrypt renewal sidecar)
  - agent (core logic)
  - mcp-tools (MCP tool host — Streamable HTTP)
  - speech-to-text (STT)
  - text-to-speech-kokoro (default TTS profile, host 6015)
  - text-to-speech (optional Chatterbox profile, host 6005)
  - postgres (database)
  - vllm (chat LLM inference)
  - vllm-vision (optional dedicated vision LLM — profile-gated, off by default)
  - text-to-image (ComfyUI with Qwen-Image 2.1)
  - comfyui-manager-installer (one-shot setup)
  - face-recognition (InsightFace)
  - qdrant (vector DB)
  - embeddings (text vectors)
  - mosquitto (MQTT broker)
  - signal-api (signal-cli REST bridge)
  - ntfy (UnifiedPush server)
```

### Network Architecture
- **Internal Network**: Services communicate via Docker internal networking
- **Host ports** — Compose publishes several services directly. Restrict access to trusted clients.
- **Service Discovery**: Docker Compose DNS resolution
- **Health Checks**: Automated service health monitoring

### Storage Architecture
- **Persistent Volumes**: Database and model storage
- **Shared Volumes**: Configuration and temporary files
- **Model Cache**: Efficient model loading and caching
- **Audio Storage**: Temporary audio file management

## Scalability Considerations

### Horizontal Scaling
*Potential scaling directions, not the default single-instance deployment — none of the following are configured out of the box.*
- **Load Balancing**: Nginx could distribute requests across replicated service instances (single-target reverse proxy today)
- **Service Replication**: Multiple instances of compute-heavy services
- **Database Clustering**: PostgreSQL read replicas for scaling reads

### Vertical Scaling
- **GPU Optimization**: Efficient GPU memory utilization
- **Model Optimization**: Quantization and optimization techniques
- **Resource Allocation**: Dynamic resource allocation per service
- **Memory Management**: Efficient model loading and unloading

## Security Architecture

### Authentication and network access

- nginx terminates TLS on 443. Legacy HTTP remains available on 80.
  Only the fixed nginx address on `api_proxy` can attest the scheme
  and client address for agent REST requests.
- [Paired routes](api-reference.md#paired-companion-api) check device
  credentials and feature grants. A separate bearer protects each image
  job after creation. MCP mounts have individual server tokens.
- The dashboard and `/api/permissions` have no login. Network access
  permits administrative changes, including role updates and revocation.
- Keep chat, legacy REST routes, general push registration and
  direct service ports private. Browser origin checks cannot authorize
  native clients. Avoid logging secrets, media paths and request bodies.

## Monitoring & Observability

### Logging Architecture
- **Centralized Logging**: Loki aggregation
- **Structured Logs**: JSON format with trace IDs
- **Log Levels**: Configurable verbosity per service
- **Correlation**: Request tracing across services

### Metrics Collection
- **Health Checks**: Service availability monitoring
- **Performance Metrics**: Response times and throughput
- **Resource Usage**: CPU, memory, and GPU utilization
- **Business Metrics**: Conversation counts and user interactions

### Debugging & Troubleshooting
- **Trace IDs**: Request correlation across services
- **Debug Endpoints**: Service status and configuration
- **Container Logs**: Centralized log aggregation
- **Health Dashboards**: Real-time system status

## Technology Stack

### Core Technologies
- **Containerization**: Docker & Docker Compose
- **Languages**: Python (services), JavaScript/TypeScript (SvelteKit dashboard)
- **Databases**: PostgreSQL (relational, including `turn_metrics`), Qdrant (vector)
- **Web Framework**: FastAPI (agent + API surface), SvelteKit (agent dashboard), uvicorn (ASGI)
- **Proxy**: Nginx (reverse proxy, load balancer)

### AI/ML Stack
- **Chat LLM** — `meta-models/Muse-Glimmer-1.5-30B` with DFlash at low reasoning effort
- **Vision LLM** — same Muse server for images and video. The optional `vllm-vision` profile stays off.
- **Speech-to-Text**: Faster-Whisper
- **Text-to-Speech**: Kokoro (default) or Chatterbox-Turbo (Resemble AI) — selectable
- **Embeddings**: text-embeddings-inference serving `BAAI/bge-large-en-v1.5`
- **Face detect+embed**: InsightFace `buffalo_l` (RetinaFace + ArcFace R100)
- **Image generation**: ComfyUI
- **GPU Compute**: CUDA, NVIDIA Container Toolkit

---

**Next Steps**: 
- [Service Documentation](services/README.md) - Detailed service specifications
- [API Reference](api-reference.md) - Complete API documentation