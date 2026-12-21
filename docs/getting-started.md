# Getting Started with HavenCore

This guide will help you get HavenCore up and running quickly. For detailed configuration options, see the [Configuration Guide](configuration.md).

## Prerequisites

Before starting, ensure you have:

### Hardware Requirements
- **NVIDIA GPU(s)**: Required for AI model inference. The default vLLM
  model (Qwen3.8-27B, dense, unquantized BF16) needs ~13 GB of
  VRAM per card for weights plus KV cache, sharded across 4× 24 GB
  cards via `-tp 4` — and it needs those four cards **to itself**. STT,
  TTS, vision, embeddings, face-recognition and image-gen share a fifth
  card (pin them with the `*_GPU` / `STT_DEVICE` vars) — a 5-GPU host
  is the target. Fewer-GPU configurations work if you swap in a smaller
  model (e.g. Qwen2.5-72B-AWQ on 2× 24 GB), in which case the helpers
  can share the LLM's cards again.
- **RAM**: 32-64 GB. The default chat model has no special host RAM
  requirement.
- **Storage**: At least 150GB free space for container images and
  Docker volumes, plus the model weights (the default chat model alone
  is ~56GB on disk).
- **CPU**: Modern multi-core processor (Intel/AMD)

### Software Requirements
- **Docker**: Version 20.10+ with Docker Compose V2
- **NVIDIA Container Toolkit**: For GPU access in containers
- **Git**: For cloning the repository

### Optional Dependencies
- **Home Assistant**: For smart home integration
- **API Keys**: For enhanced functionality (weather, search, etc.)

## Quick Start (5 Minutes)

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

# API access key (set to anything; the agent sends it to vLLM as a bearer
# token — enforced only if you add --api-key to vLLM's compose command)
LLM_API_KEY="your_secret_key_here"

# TTS engine (REQUIRED — both engines are profile-gated; if unset, no TTS starts)
COMPOSE_PROFILES="kokoro"   # kokoro (default, fast) | chatterbox
TTS_PROVIDER="kokoro"       # keep in sync with COMPOSE_PROFILES

# GPU configuration — with the default chat model, point ALL of these at
# the card vLLM does not use (GPU 4 on a 5-GPU host); GPUs 0-3 are its.
TTS_KOKORO_GPU="0"          # host GPU index for Kokoro TTS (default engine)
CHATTERBOX_GPU="0"          # host GPU index for Chatterbox TTS (used when COMPOSE_PROFILES=chatterbox)
STT_DEVICE="0"              # GPU for speech-to-text
EMBEDDINGS_GPU="0"          # GPU for text-embeddings-inference
FACE_RECOGNITION_GPU="3"    # GPU for face-recognition
TEXT_TO_IMAGE_GPU="3"       # GPU for ComfyUI
```

### 4. Start the System

> **TLS note**: nginx terminates TLS on 443 and will not start until its
> certificate exists. Either run the one-off certbot issuance first (see
> the [nginx service doc](services/nginx/README.md)) or, if you don't
> want TLS, comment out the `listen 443 ssl` / `http2` / `ssl_*` lines
> in `services/nginx/nginx.conf` and the `"443:443"` port in
> `compose.yaml`. HTTP alone cannot support Android pairing, shared
> displays or mobile image jobs.

```bash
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
  -d '{"input": "Hello, HavenCore is working!", "model": "tts-1", "voice": "alloy"}'

# Test chat completion
curl -X POST http://localhost/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer your_secret_key_here" \
  -d '{"model": "gpt-3.5-turbo", "messages": [{"role": "user", "content": "Hello!"}]}'
```

## Web Interface Access

After successful startup, access these interfaces:

- **Agent Dashboard**: http://localhost (SvelteKit SPA — chat, devices, history, metrics, service playgrounds)
- **System Gateway Health**: http://localhost/health

## Connect Android

Install the [companion app](https://github.com/ThatMattCat/havencore-companion-app)
and use the HTTPS hostname trusted by the device. Test the saved URL
before pairing. A phone can chat without pairing. Use a separate
invitation for each personal phone or shared tablet.

1. [Verify the proxy](companion-pairing.md#https-prerequisite).
2. [Invite the device and match its ID](companion-pairing.md#choose-a-role).
3. Grant phone features individually or [assign a room](companion-pairing.md#shared-display-access-hc-19)
   to Kiosk. Start with read-only access and review what is visible.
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
# Pre-download models manually (~56 GB). If you pass --revision, also
# write the snapshot sha to the model's refs/main in the HF cache or
# vLLM (HF_HUB_OFFLINE=1) will crash-loop — see the vLLM service doc.
hf download Qwen/Qwen3.8-27B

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
- **text-to-speech**: Audio generation service
- **postgres**: Database for conversation storage
- **vLLM/LlamaCPP**: LLM inference backend

For detailed architecture information, see [Architecture Overview](architecture.md).

## Development Setup

If you plan to contribute or modify HavenCore:

1. **Fork the repository** on GitHub
2. **Clone your fork** locally
3. **Set up development environment**: See [Development Guide](development.md)
4. **Make changes** to Python files (live reload with mounted volumes)
5. **Test your changes** using the provided validation commands

## Getting Help

- **Configuration Issues**: [Configuration Guide](configuration.md)
- **Service Problems**: [Troubleshooting Guide](troubleshooting.md)
- **API Questions**: [API Reference](api-reference.md)
- **Development Help**: [Development Guide](development.md)

---

**Next**: Once you have HavenCore running, explore the [Configuration Guide](configuration.md) to customize your setup, or check out [Home Assistant Integration](integrations/home-assistant.md) to connect your smart home devices.