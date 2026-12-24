# Services

HavenCore is a collection of containerized services orchestrated via Docker Compose. [Compose](../../compose.yaml) defines 18 services including two alternative speech engines, optional dedicated vision and a one-shot ComfyUI installer. With only the Kokoro profile enabled, 15 services stay running after setup.

## Service overview

| Service | Ports | Purpose | Technology |
|---------|-------|---------|------------|
| [Nginx Gateway](nginx/README.md) | 80, 443 | API gateway / reverse proxy / TLS termination | Nginx Alpine |
| [Certbot](nginx/README.md#tls-termination-selenerenmanwtf) | — | Let's Encrypt cert issuance/renewal (Cloudflare DNS-01) for the gateway | certbot/dns-cloudflare |
| [Agent Service](agent/README.md) | 6002 | Agent, dashboard and paired Android API | Python, FastAPI, SvelteKit |
| [MCP Tools](mcp-tools/README.md) | 6010 (host IP only) | MCP Streamable HTTP tool host — serves the agent's 11 tool modules at `/mcp/<name>` behind per-mount bearer tokens | Python, Starlette, mcp SDK (reuses the agent image) |
| [Speech-to-Text](speech-to-text/README.md) | 6001 | Audio transcription | Python, Faster Whisper, CUDA |
| [Text-to-Speech](text-to-speech/README.md) | 6015 (Kokoro) or 6005 (Chatterbox) | Speech synthesis — selectable engine: Kokoro (default, fast) or Chatterbox-Turbo (cloning + streaming) | Python, Kokoro / Chatterbox-TTS, CUDA |
| [vLLM Vision](vllm-vision/README.md) | 8001 | Optional second vLLM for a dedicated Qwen3-VL model — shelved behind the `vllm-vision` compose profile; vision is served by the chat model by default | vLLM, CUDA |
| [Text-to-Image](text-to-image/README.md) | 8188 | Qwen-Image 2.1 generation | ComfyUI |
| comfyui-manager-installer | — | Install ComfyUI Manager when absent | Alpine, Git |
| [Signal API](agent/tools/general.md#signal-one-time-setup) | 8080 on loopback | Signal messages and attachments | signal-cli REST bridge |
| [vLLM](vllm/README.md) | 8000 | Primary LLM inference — chat and vision (the Muse Glimmer 1.5 30B with DFlash chat model is multimodal) | vLLM, CUDA |
| [LlamaCPP](llamacpp/README.md) | 8000 | Alternative LLM backend (inactive — compose stanza commented out) | llama.cpp |
| [PostgreSQL](postgres/README.md) | 5432 | Conversations, metrics, schedules, device grants and tasks | PostgreSQL 15 Alpine |
| [Qdrant](qdrant/README.md) | 6333, 6334 | Vector DB for semantic memory | Qdrant |
| [Embeddings](embeddings/README.md) | 3000 | Text embeddings | HuggingFace TEI |
| [ntfy](../integrations/companion-app.md) | 8585 | General UnifiedPush fan-out and optional private reminder hints | ntfy |
| [Mosquitto](mosquitto/README.md) | 1883, 9001 | MQTT broker | Eclipse Mosquitto |
| [Camera](camera/README.md) | 6020 on loopback | Always-on front camera worker: events, recording, analysis | Python, PyAV, ONNXRuntime-GPU |
| [Face Recognition](face-recognition/README.md) | 6006 | Identity for HA cameras | Python, InsightFace `buffalo_l`, ONNXRuntime-GPU |

## Service communication

### Internal network

Services reach each other over the Docker Compose network:

```
agent → postgres:5432
agent → LLM_API_BASE           (host port 8000 by default)
agent → qdrant:6333
agent → embeddings:3000
agent → mcp-tools:6010          (MCP Streamable HTTP tool sessions)
agent → text-to-speech:6005     (TTS — Kokoro or Chatterbox, active engine)
agent → speech-to-text:6001     (STT playground proxy)
agent → VISION_API_BASE        (same model by default, optional host port 8001)
agent → text-to-image:8188      (ComfyUI playground proxy)
agent → face-recognition:6006   (/people dashboard proxy)
mcp-tools → agent:6002          (reminder module → autonomy API; vision tools → /api/vision/ask_url)
mcp-tools → qdrant:6333, embeddings:3000, mosquitto:1883,
            face-recognition:6006, text-to-image:8188, signal-api:8080
face-recognition → postgres:5432
face-recognition → qdrant:6333
face-recognition → mosquitto:1883
nginx → api-agent:6002          (/api/ via private api_proxy network)
nginx → agent:6002              (dashboard, WebSockets, chat completions)
nginx → mcp-tools:6010          (/mcp/ for external MCP clients)
nginx → text-to-speech:6005
nginx → speech-to-text:6001
```

### Startup dependencies

Compose waits for healthy PostgreSQL and MCP services before starting
the agent. The agent probes `/v1/models` during startup and has a 900-second
health check grace period. nginx waits for a healthy agent and a started
speech-to-text service. nginx looks up the active TTS alias at request time.

The gateway's `/health` returns static text. Check `docker compose ps`,
the agent's `/api/status` and the individual service probes separately.

## See also

- [Architecture](../architecture.md) — how the services compose into the full system
- [Configuration](../configuration.md) — environment variables and `.env`
- [Troubleshooting](../troubleshooting.md) — service-level debugging
- [Development](../development.md) — editing and testing services locally
