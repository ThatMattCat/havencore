# HavenCore Documentation

Welcome to the docs for **HavenCore** — a self-hosted AI smart home assistant with voice control.

## Top-level guides

- [Getting Started](getting-started.md) — install and run HavenCore
- [Architecture](architecture.md) — system design and how the services fit together
- [Configuration](configuration.md) — environment variables and `.env` reference
- [API Reference](api-reference.md) — OpenAI-compatible APIs and agent dashboard APIs
- [Development](development.md) — contributing and local development workflow
- [Next steps](next-steps.md) — active coding queue, handoffs and camera rollout stages
- [Camera progress and remaining work](camera-integration.md) — current evidence, estimates and the path to daily use
- [HavenCore camera plan](camera-plan.md) — single-server video, sound, visits and facial recognition
- [Troubleshooting](troubleshooting.md) — common issues and fixes
- [FAQ](faq.md)
- [TODO](todo.md) — forward-looking items not yet scheduled
- [Stretch goals](stretch-goals.md) — speculative / longer-horizon ideas
- [Archive](archive/README.md) — historical design docs from completed work

## Android Companion and Kiosk

- [Connect a phone or tablet](integrations/companion-app.md) and choose a role.
- [Set up Ask Selene](integrations/companion-app.md#talk-to-selene-on-a-shared-tablet) for natural conversation and device requests.
- [Pair and manage devices](companion-pairing.md#dashboard-permissions) using Permissions or local owner commands.
- [Look up paired routes](api-reference.md#paired-companion-api), [image jobs](api-reference.md#mobile-image-jobs) and [Enhance](api-reference.md#image-options-and-prompt-enhancement).
- [Compare Android and web coverage](../../havencore-companion-app/docs/mobile-coverage.md) in the sibling checkout.
- [Follow the shared HC plan](havencore-project.md) for verified milestones, device trials and open decisions.

## Services

Each service has its own folder under [`services/`](services/README.md):

- [Agent](services/agent/README.md) — core AI agent, dashboard, and MCP tool servers
  - [Agent tools (MCP servers)](services/agent/tools/README.md)
- [MCP Tools](services/mcp-tools/README.md) — Streamable HTTP host serving the agent's 11 MCP tool modules
- [vLLM](services/vllm/README.md) — primary LLM backend (chat + vision — the Muse Glimmer 1.5 30B with DFlash chat model is multimodal)
- [LlamaCPP](services/llamacpp/README.md) — alternative LLM backend
- [Speech-to-Text](services/speech-to-text/README.md) — Faster Whisper STT
- [Text-to-Speech](services/text-to-speech/README.md) — selectable: Kokoro (default, fast) or Chatterbox-Turbo (expressive, cloning, streaming)
- [vLLM Vision](services/vllm-vision/README.md) — optional second vLLM for a dedicated Qwen3-VL model; shelved behind the `vllm-vision` compose profile now that the chat model serves vision
- [Text-to-Image](services/text-to-image/README.md) — ComfyUI image generation
- [Face Recognition](services/face-recognition/README.md) — InsightFace identity for HA cameras
- [Postgres](services/postgres/README.md) — conversations, metrics, automation and device state
- [Qdrant](services/qdrant/README.md) — vector DB for semantic memory
- [Embeddings](services/embeddings/README.md) — text-embeddings-inference
- [Nginx](services/nginx/README.md) — API gateway
- [Mosquitto](services/mosquitto/README.md) — MQTT broker
- ntfy — UnifiedPush server for companion-app push notifications. No dedicated service README; the [companion-app integration](integrations/companion-app.md) doc covers setup, ports, and the redirect convenience at `/ntfy` → `:8585`

## Integrations

- [Home Assistant](integrations/home-assistant.md) — end-user setup and voice examples
- [Media Control](integrations/media-control.md) — Plex, Music Assistant, and Home Assistant for TV/speaker playback
- [Android push](integrations/companion-app.md#setup-walkthrough) — UnifiedPush and ntfy setup for general notifications

## Related repositories

HavenCore's clients live in their own repos so they can ship and version
independently from the agent stack:

- [`havencore-satellite-firmware`](https://github.com/ThatMattCat/havencore-satellite-firmware) — ESP-IDF firmware for ESP32-S3-BOX-3 voice satellites (wake-word, mic capture, OTA via nginx at `/firmware/`).
- [`havencore-companion-app`](https://github.com/ThatMattCat/havencore-companion-app) — native Kotlin app for personal phones and shared room displays. Its README covers installation, Settings and device permissions.

## Project overview

HavenCore is a fully containerized, self-hosted AI assistant system:

- Voice activation with wake-word detection
- Natural-language conversation backed by a local LLM
- Home Assistant integration for smart-home control
- Text-to-speech (Kokoro or Chatterbox-Turbo) and speech-to-text (Whisper)
- OpenAI-compatible APIs for external integrations
- Web search, computation, and image generation tools
- Docker Compose deployment with GPU support

## Getting help

- **Something broken?** See [Troubleshooting](troubleshooting.md).
- **Bug reports:** GitHub Issues on the [main repository](https://github.com/ThatMattCat/havencore).
- **Contributing:** see [Development](development.md).
