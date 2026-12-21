# Getting Started with HavenCore

This guide will help you get HavenCore up and running quickly. For detailed configuration options, see the [Configuration Guide](configuration.md).

## Prerequisites

Before starting, ensure you have:

### Hardware Requirements
- **NVIDIA GPU(s)**: Required for AI model inference. The default vLLM
  model (Muse Glimmer with DFlash, BF16) needs 16.5 GiB of
  VRAM per card for weights plus KV cache, sharded across 4× 24 GB
  cards via `-tp 4` — and it needs those four cards **to itself**. STT,
  TTS, embeddings, face-recognition and image-gen share a fifth
  card (pin them with the `*_GPU` / `STT_DEVICE` vars) — a 5-GPU host
  is the target. Fewer-GPU configurations work if you swap in a smaller
  model (e.g. Qwen2.5-72B-AWQ on 2× 24 GB), in which case the helpers
  can share the LLM's cards again.
- **RAM**: 32-64 GB. The default chat model has no special host RAM
  requirement.
- **Storage**: At least 150GB free space for container images and
  Docker volumes, plus the model weights (Muse and its assistant
  occupy about 61 GiB on disk).
- **CPU**: Modern multi-core processor (Intel/AMD)

### Software Requirements
- **Docker**: Version 20.10+ with Docker Compose V2
- **NVIDIA Container Toolkit**: For GPU access in containers
- **Git**: For cloning the repository

### Optional Dependencies
- **Home Assistant**: For smart home integration
- **API Keys**: For enhanced functionality (weather, search, etc.)

## Quick Start

### 1. Verify GPU Access

First, ensure your NVIDIA GPU is accessible:

```bash
# Test GPU visibility
nvidia-smi

# Test Docker GPU access
docker run --rm --runtime=nvidia --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi
```

If either command fails, install the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html).

### 2. Clone and Configure

```bash
# Clone the repository
git clone https://github.com/ThatMattCat/havencore.git
cd havencore

# Copy environment template
cp .env.example .env
```

### 3. Essential Configuration

Edit the `.env` file with these **required** settings:

```bash
# Your Docker host IP address (find with: ip route get 1.1.1.1 | awk '{print $7}')
HOST_IP_ADDRESS="192.168.1.100"
LLM_API_BASE="http://192.168.1.100:8000/v1"
VISION_API_BASE="http://192.168.1.100:8000/v1"

# API access key (set to anything; the agent sends it to vLLM as a bearer
# token — enforced only if you add --api-key to vLLM's compose command)
LLM_API_KEY="your_secret_key_here"

# TTS engine (REQUIRED — both engines are profile-gated; if unset, no TTS starts)
COMPOSE_PROFILES="kokoro"   # kokoro (default, fast) | chatterbox
TTS_PROVIDER="kokoro"       # keep in sync with COMPOSE_PROFILES

# GPU configuration — with the default chat model, point ALL of these at
# the card vLLM does not use (GPU 4 on a 5-GPU host); GPUs 0-3 are its.
TTS_KOKORO_GPU="4"          # host GPU index for Kokoro TTS (default engine)
CHATTERBOX_GPU="4"          # host GPU index for Chatterbox TTS (used when COMPOSE_PROFILES=chatterbox)
STT_DEVICE="4"              # GPU for speech-to-text
EMBEDDINGS_GPU="4"          # GPU for text-embeddings-inference
FACE_RECOGNITION_GPU="4"    # GPU for face-recognition
TEXT_TO_IMAGE_GPU="4"       # GPU for ComfyUI
```

Use your host address in all three settings. Replace each `MCP_TOKEN_*`
placeholder with a distinct secret and check the [MCP host settings](services/mcp-tools/README.md).
For image generation install the [Qwen-Image model files](services/text-to-image/README.md#default-model-qwen-image-21).
The download commands below require the Hugging Face CLI and model access.

### 4. Start the System

> **TLS note**: nginx terminates TLS on 443 and will not start until its
> certificate exists. Either run the one-off certbot issuance first (see
> the [nginx service doc](services/nginx/README.md)) or, if you don't
> want TLS, comment out the `listen 443 ssl` / `http2` / `ssl_*` lines
> in `services/nginx/nginx.conf` and the `"443:443"` port in
> `compose.yaml`. HTTP alone cannot support Android pairing, shared
> displays or mobile image jobs.

```bash
# Cache both pinned snapshots before the offline server starts.
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c

# Validate configuration
docker compose config --quiet

# Build and start all services (this takes 60-90 minutes on first run)
docker compose up -d

# Monitor startup progress
docker compose logs -f
```

⚠️ **Important**: The first build takes 60-90 minutes as it downloads AI models and builds containers. Do not cancel the process.

### 5. Verify Installation

Once startup completes (10-15 minutes), verify everything is working:

```bash
# Check service health
curl http://localhost/health

# Test text-to-speech
curl -X POST http://localhost/v1/audio/speech \
  -H "Content-Type: application/json" \
  --output test.wav -d '{"input": "Hello, HavenCore is working!", "model": "tts-1", "voice": "alloy"}'

# Test chat completion
curl -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-models/Muse-Glimmer-1.5-30B", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Web Interface Access

Open the [HavenCore dashboard](../services/agent/frontend/README.md)
at http://localhost on the server or use your trusted HTTPS gateway.
Press **Ctrl K** or **⌘ K** to find a page. On a phone, use the menu or
search icon in the top bar. Send a question from Dashboard or open
**Chat** to start with an editable suggestion.

Anyone who can reach the dashboard can administer pairings. Keep it on
a trusted network. Check http://localhost/health for gateway availability
and **System** for agent, database and model health.

## Connect Android

Install the [companion app](https://github.com/ThatMattCat/havencore-companion-app)
and use the HTTPS hostname trusted by the device. Test the saved URL
before pairing. A phone can chat without pairing. Use a separate
invitation for each personal phone or shared tablet.

1. [Verify the proxy](companion-pairing.md#https-prerequisite).
2. Open [Permissions → Devices → Pair device](companion-pairing.md#dashboard-permissions), enroll and match the full ID.
3. Choose a role or individual grants and select exact targets. For Kiosk,
   [set up the room and tiles](companion-pairing.md#kiosk-upgrade-and-recovery). Start with read-only access and review what is visible.
4. Configure [notification delivery](integrations/companion-app.md#choose-a-notification-path)
   if needed. Keep the dashboard, chat and push registration private.

## Next Steps

### Basic Configuration
1. **Home Assistant Integration**: Configure `HAOS_URL` and `HAOS_TOKEN` in `.env`
2. **API Keys**: Add weather, search, and computational service keys
3. **Location Settings**: Set your timezone, location, and zip code

### Advanced Setup
1. **Custom Models**: Configure different LLM backends
2. **Voice Activation**: Set up wake-word detection
3. **Security**: Configure proper authentication and access controls

### Troubleshooting First Startup

#### Services Won't Start
```bash
# Check Docker configuration
docker compose config --quiet

# Check specific service logs
docker compose logs [service_name]

# Check all service status
docker compose ps
```

#### Out of Memory Errors
- Reduce model size in `compose.yaml`
- Adjust `--gpu-memory-utilization` parameter
- Check available system resources: `nvidia-smi`

#### Build Failures
```bash
# Clean Docker cache
docker system prune -f

# Check disk space
df -h

# Retry build with verbose output
docker compose build --no-cache --progress=plain
```

#### Model Download Issues
```bash
# Restore the two pinned snapshots
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c

# Check network connectivity
curl -I https://huggingface.co
```

## Configuration Deep Dive

For detailed configuration options, see:
- [Configuration Guide](configuration.md) - Complete environment variable reference
- [Home Assistant Integration](integrations/home-assistant.md) - Smart home setup
- [Media Control](integrations/media-control.md) - Plex + HA TV/media playback

## Architecture Overview

HavenCore consists of these core services:
- **nginx**: API gateway and load balancer
- **agent**: Main AI logic and tool calling
- **mcp-tools**: MCP tool host — serves the agent's tool modules over Streamable HTTP
- **speech-to-text**: Audio transcription service
- **text-to-speech-kokoro** or **text-to-speech** for speech generation
- **postgres**: Database for conversation storage
- **vLLM** for local chat, vision and prompt enhancement

For detailed architecture information, see [Architecture Overview](architecture.md).

## Development Setup

If you plan to contribute or modify HavenCore:

1. **Fork the repository** on GitHub
2. **Clone your fork** locally
3. **Set up development environment**: See [Development Guide](development.md)
4. **Restart the affected process** after editing mounted Python files
5. **Test your changes** using the provided validation commands

## Getting Help

- **Configuration Issues**: [Configuration Guide](configuration.md)
- **Service Problems**: [Troubleshooting Guide](troubleshooting.md)
- **API Questions**: [API Reference](api-reference.md)
- **Development Help**: [Development Guide](development.md)

---

**Next**: Once you have HavenCore running, explore the [Configuration Guide](configuration.md) to customize your setup, or check out [Home Assistant Integration](integrations/home-assistant.md) to connect your smart home devices.