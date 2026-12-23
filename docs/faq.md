# Frequently Asked Questions (FAQ)

This document answers common questions about HavenCore setup, usage, and troubleshooting.

## Android phones and tablets

### Do I need to pair for chat?

Personal chat works on a trusted network without enrollment. [Pair the
phone](companion-pairing.md#choose-a-role) for private reminders and
owner-granted controls. Wireless ADB is only for development and installation.
For a shared room use a dedicated Kiosk pairing. Legacy personal wall
mode can show History. The Kiosk PIN protects app settings only.

### Does Ask Selene need exact commands?

No. On an updated [shared tablet](integrations/companion-app.md#talk-to-selene-on-a-shared-tablet)
you can talk about everyday topics and ask follow-up questions. Selene
uses the display’s selected devices and available actions. Confirm
changes on the tablet. For typing, use **Room request**, which still
recognizes a limited set of phrases.

### Where do I change permissions or the tablet layout?

Use [Permissions](companion-pairing.md#dashboard-permissions) on the
trusted dashboard to manage invitations, roles, targets and revocation.
Anyone with dashboard access can do this. On the tablet, unlock Owner
settings once to choose devices from multiple rooms, arrange tiles and
save. The phone can manage opted-in screen settings separately.

### Does pairing enable every feature?

New phone pairings have identity and reminder access. The owner grants
additional permissions separately. A Kiosk needs a room assignment.
Receiving room audio, seeing alerts and accepting screen changes also
require local choices. See [troubleshooting](troubleshooting.md#android-companion-and-kiosk).

## General Questions

### What is HavenCore?

HavenCore is a self-hosted AI smart home assistant that provides:
- Voice-activated control with natural language processing
- Integration with Home Assistant and other smart home platforms
- OpenAI-compatible APIs for chat, speech-to-text, and text-to-speech
- Fully containerized architecture that runs on your own hardware

**Key Benefits**:
- **Privacy**: Local inference by default, with optional external providers and tools
- **Customization**: Fully open-source and extensible
- **Integration**: Works with existing smart home setups
- **Performance**: Optimized for local inference and low latency

### How is HavenCore different from Alexa, Google Assistant, or Siri?

| Feature | HavenCore | Commercial Assistants |
|---------|-----------|----------------------|
| **Privacy** | Local by default, with optional external providers | Cloud-based, data collected |
| **Customization** | Fully customizable and extensible | Limited customization |
| **Ownership** | You own and control everything | Controlled by corporation |
| **Integration** | Direct API access, unlimited integrations | Limited to approved partnerships |
| **Voice Data** | Local transcription and speech synthesis by default | Sent to cloud for processing |
| **Wake Words** | Configurable on the satellite firmware | Fixed wake words |
| **Responses** | Fully customizable AI responses | Predetermined responses |

### What hardware do I need to run HavenCore?

**Minimum Requirements**:
- **CPU**: Modern multi-core processor (Intel i5/AMD Ryzen 5 or better)
- **RAM**: 32GB (64GB recommended); the default chat model has no special host RAM requirement
- **Storage**: 150GB free space for container images and Docker volumes, plus the model weights (Muse and its assistant occupy about 61 GiB)
- **GPU**: NVIDIA GPU(s) with enough VRAM for the default Muse Glimmer 1.5 30B with DFlash model (unquantized BF16, 16.5 GiB of weights per card plus KV cache, sharded `-tp 4` across 4× 24GB cards that it needs **to itself**), plus a fifth card shared by STT, TTS, embeddings, face-recognition and ComfyUI (vision rides on the multimodal chat model, so no second LLM card is needed)
- **Network**: Reliable internet for initial setup and external services

### Can I run HavenCore without a GPU?

The supplied stack requires NVIDIA GPUs. The commented [llama.cpp
example](services/llamacpp/README.md) also uses CUDA. A CPU deployment
would need a different inference configuration and changes to the
GPU-backed helper services. For a smaller GPU setup, check [model
placement](configuration.md#gpu-settings) before starting.

## Installation and Setup

### The build process seems stuck - is this normal?

The first build can take 60–90 minutes. Download the [two pinned
snapshots](services/vllm/README.md#downloading-the-weights) before
startup. The offline server expects those files in the mounted cache.
After startup use `docker compose ps` and `docker compose logs vllm agent`
to distinguish model loading from image builds. The agent waits for
model discovery and nginx waits for a healthy agent.

### Why do I need so many environment variables?

The environment variables configure:
- **Core System**: API keys, host IP, debug settings
- **AI Models**: GPU allocation, model selection, performance tuning
- **External Services**: Home Assistant, weather, search APIs
- **Database**: PostgreSQL connection and credentials
- **Security**: Authentication tokens and access control

Start with [essential configuration](getting-started.md#3-essential-configuration).
Set the host address, both model URLs, helper GPUs, speech profile and
provider, credentials and MCP tokens. Set up the gateway certificate
before starting nginx.

### Can I use my own AI models?

Yes. The [vLLM configuration](services/vllm/README.md) pins model and
draft snapshots, parsers, multimedia limits and the served ID. Keep
these compatible when switching models. Check chat, tool calls, vision
and Enhance independently. See the [manual rollback](services/vllm/README.md#rollback)
for the tested Qwen alternative.

Whisper uses `WHISPER_MODEL` in `services/speech-to-text/app/config.py`.
For speech output select [Kokoro or Chatterbox](services/text-to-speech/README.md#engine-selection).
Image rendering uses [ComfyUI](services/text-to-image/README.md).

### How do I update HavenCore?

**For stable updates**:
```bash
# Stop services
docker compose down

# Pull latest code
git pull origin main

# Rebuild containers
docker compose build

# Start updated services
docker compose up -d
```

**For development/testing**:
```bash
# Create backup first
docker compose exec postgres pg_dump -U havencore havencore > backup.sql

# Follow update process above
# If issues occur, restore backup
```

## Usage and Features

### What voice commands does HavenCore understand?

HavenCore understands natural language commands for:

**Home Automation**:
- "Turn on the living room lights"
- "Set the thermostat to 72 degrees"
- "Close the bedroom blinds"
- "Start the robot vacuum"

**Media Control**:
- "Play music in the kitchen"
- "Pause the TV"
- "Next song please"
- "Set volume to 50%"

**Information Queries**:
- "What's the weather like today?"
- "How many calories are in an apple?"
- "What time is it in Tokyo?"
- "Search for news about technology"

**System Commands**:
- "Show me all the lights"
- "What sensors are available?"
- "Check the system status"

**The AI understands context and variations** - you don't need exact phrases.

### Can I control HavenCore with text instead of voice?

**Absolutely!** HavenCore provides multiple interfaces:

**Web Interface** (http://localhost:6002):
- Chat-based interface for text conversations
- Real-time responses and tool execution
- Session history and management

**API Access**:
```bash
curl -X POST http://localhost/v1/chat/completions \
  -H "Authorization: Bearer your_api_key" \
  -H "Content-Type: application/json" \
  -d '{"model": "meta-models/Muse-Glimmer-1.5-30B", "messages": [{"role": "user", "content": "Turn on the lights"}]}'
```

**Mobile Apps** (using the API):
- Any app that supports OpenAI-compatible APIs
- Custom mobile apps using the REST API

### How accurate is the speech recognition?

**Speech-to-text accuracy depends on**:
- **Model size**: larger = more accurate but slower
- **Audio quality**: clear audio with minimal background noise
- **Language/accent**: optimized for English by default
- **Context**: smart home commands vs complex conversations

**Improving accuracy**:
- Use clear, consistent device names
- Speak clearly and at normal pace
- Minimize background noise
- Use larger Whisper models (medium, large)

### Can HavenCore learn my preferences?

**Capabilities**:
- **Conversation history**: Stores conversations in PostgreSQL for context and resume
- **Semantic memory**: Qdrant-backed memory store with tiered retrieval (L2 episodic, L3 consolidated summaries, L4 always-on persistent context). The agent can store, search, and delete memories via the `mcp_qdrant_tools` MCP server.
- **Per-turn retrieval injection**: The agent injects top-K relevant memories into pool-backed chats automatically (`MEMORY_RETRIEVAL_*` knobs in [`configuration.md`](configuration.md#memory-retrieval--agent-phase))
- **Nightly consolidation**: A scheduled `memory_review` job promotes recurring L2 entries into L3 summaries and proposes L4 promotions for operator review
- **Phase-aware system prompts**: `learning` vs `operating` phase changes the volume of retrieved context; flip live from the dashboard or `POST /api/agent/phase`

### How does HavenCore handle privacy?

The default speech and language models run locally. The server stores
personal chat history in PostgreSQL and semantic memory in Qdrant.
[Kiosk conversations](companion-pairing.md#ask-selene-conversations)
stay out of both. The tablet keeps up to six exchanges in memory while
the panel is open.
Optional providers and tools can send content outside your network,
including search queries, messages and notification payloads.

General push sends the body to every registered endpoint. [Private
reminders](companion-pairing.md#private-reminders-hc-04) send a
content-free hint and restrict pickup to the paired recipient. The
original chat, tool arguments and backups can still contain private
information. Choose only household-safe content for shared displays.

## Troubleshooting Common Issues

### Services won't start after installation

**Check these common issues**:

1. **GPU driver problems**:
```bash
nvidia-smi  # Should show GPU information
docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi
```

2. **Port conflicts**:
```bash
sudo netstat -tlnp | grep :80  # Check what's using port 80
sudo netstat -tlnp | grep :6002  # Check agent port
```

3. **Environment configuration**:
```bash
grep -E "HOST_IP_ADDRESS|LLM_API_KEY" .env  # Verify required vars
docker compose config --quiet  # Validate compose file
```

4. **Disk space**:
```bash
df -h  # Check available disk space
docker system df  # Check Docker space usage
```

### API calls return 401 Unauthorized

Identify the [API surface](api-reference.md#authentication) first.
A phone credential, image job token and MCP mount token serve different
routes. `LLM_API_KEY` configures model access. Never send it to a device
pairing endpoint.

### Home Assistant integration not working

**Verify connection**:
```bash
# Test HA connection from container
docker compose exec agent curl -H "Authorization: Bearer YOUR_HA_TOKEN" \
  "https://homeassistant.local:8123/api/"

# Check environment variables
docker compose exec agent python -c 'import os; print({k: bool(os.getenv(k)) for k in ("HAOS_URL", "HAOS_TOKEN")})'
```

**Common fixes**:
- `HAOS_URL` may or may not include a trailing `/api`; both are accepted.
- Regenerate long-lived access token in Home Assistant
- Check network connectivity between HavenCore and HA
- Verify Home Assistant is accessible from HavenCore's network

### Voice commands work but responses are slow

**Performance optimization**:

1. **Check GPU utilization**:
```bash
nvidia-smi  # Should show GPU usage during inference
```

2. **Reduce model size**:
```yaml
# Use smaller/faster model
vllm:
  command: ["--model", "microsoft/Phi-3-mini-4k-instruct"]
```

3. **Optimize memory**:
```yaml
# Reduce context length for faster responses
vllm:
  command: [
    "--model", "your-model",
    "--max-model-len", "8192"  # Reduce from the default 16384
  ]
```

4. **Check system resources**:
```bash
docker stats  # Monitor container resource usage
free -h       # Check system memory
```

### Audio quality is poor

**Text-to-speech improvements**:
- Check TTS service logs: `docker compose logs text-to-speech`
- Test with simple text first
- Verify audio output format compatibility
- Check volume and audio device settings

**Speech-to-text improvements**:
- Use higher quality audio input (16kHz+, mono)
- Minimize background noise
- Use larger Whisper model if needed
- Test with simple commands first

## Advanced Configuration

### Can I run multiple instances of HavenCore?

**Yes, but consider**:
- **Port conflicts**: Each instance needs different ports
- **Resource usage**: Multiple GPU-intensive services
- **Database isolation**: Separate PostgreSQL instances
- **Configuration management**: Different .env files

**Multi-instance setup**:
```bash
# Instance 1 (default ports)
cp .env .env.instance1
docker compose -f compose.yaml --env-file .env.instance1 up -d

# Instance 2 (different ports)
cp .env .env.instance2
# Edit .env.instance2 to change HOST_IP_ADDRESS and ports
docker compose -f compose.instance2.yaml --env-file .env.instance2 up -d
```

### How do I backup my HavenCore configuration?

**Essential backup items**:
```bash
# Configuration files
tar -czf havencore_config_backup.tar.gz .env compose.yaml services/nginx/nginx.conf

# Database backup
docker compose exec postgres pg_dump -U havencore havencore > conversations_backup.sql

# Custom models (if any)
cp -r models/ models_backup/

# Service customizations
tar -czf services_backup.tar.gz services/
```

**Automated backup script**:
```bash
#!/bin/bash
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
BACKUP_DIR="backups/${TIMESTAMP}"

mkdir -p "$BACKUP_DIR"
cp .env "$BACKUP_DIR/"
cp compose.yaml "$BACKUP_DIR/"
docker compose exec postgres pg_dump -U havencore havencore > "$BACKUP_DIR/database.sql"
tar -czf "$BACKUP_DIR/services.tar.gz" services/

echo "Backup created in $BACKUP_DIR"
```

### Can I integrate HavenCore with other systems?

**Yes! HavenCore provides OpenAI-compatible APIs** that work with:

**Home Automation**:
- Node-RED flows
- OpenHAB integrations
- Custom automation scripts

**Development Platforms**:
- Any application that supports OpenAI API
- Custom mobile applications
- Web dashboards and interfaces

**Voice Assistants**:
- Integration with existing voice platforms
- Custom wake-word detection systems
- Multi-modal interface development

**Example integrations**:
```python
# Python integration
import openai

client = openai.OpenAI(
    api_key="your_havencore_api_key",
    base_url="http://localhost/v1"
)

response = client.chat.completions.create(
    model="meta-models/Muse-Glimmer-1.5-30B",
    messages=[{"role": "user", "content": "Turn on the lights"}]
)
```

## Performance and Scaling

### How many concurrent users can HavenCore handle?

**Performance depends on**:
- **Hardware specifications**: GPU memory, CPU cores, RAM
- **Model size**: Larger models = slower inference but better quality
- **Request complexity**: Simple commands vs complex conversations
- **Resource allocation**: Container memory and CPU limits

**Typical performance**:
- **Single user**: Near real-time responses (1-3 seconds)
- **2-3 concurrent users**: Good performance with adequate hardware
- **5+ users**: May need horizontal scaling or resource optimization

**Scaling strategies**:
- **Vertical scaling**: More powerful hardware
- **Horizontal scaling**: Multiple HavenCore instances
- **Model optimization**: Smaller/quantized models
- **Load balancing**: Nginx load balancing across instances

### What's the maximum conversation history?

**Default limits**:
- **Active conversation**: No hard limit (in-memory, bounded by session length)
- **Database storage**: Unlimited (bounded by disk space)
- **Auto-flush**: the `SessionOrchestratorPool` flushes a session to
  Postgres on one of three triggers — idle timeout (default
  `CONVERSATION_TIMEOUT=90` seconds, swept every 30s), LRU eviction when
  the pool hits its 64-session cap, or shutdown flush on agent
  restart/stop.
- **Summarize and continue**: on idle expiration the agent does *not*
  hard-wipe the conversation. It runs a one-shot summary LLM call,
  persists the full prior history with a `rolling_summary` in metadata,
  then resets `messages` to `[system prompt, summary, last 2 exchanges]`
  — the `session_id` is preserved, so the thread continues with a
  compact recap of what came before.

**Configuration options**:
```bash
# .env — default idle window (seconds) before summarize-and-reset
CONVERSATION_TIMEOUT=90

# Per-session override (clamped to [CONVERSATION_TIMEOUT_MIN=10,
# CONVERSATION_TIMEOUT_MAX=3600]):
#   REST:  POST /api/chat  -H "X-Idle-Timeout: 45"
#   WS:    {"type":"session","session_id":"...","idle_timeout":45}
# Sentinel -1 = "never auto-summarize" (bypasses clamp; dashboard uses this).
```

```sql
-- Database retention policy (run periodically)
DELETE FROM conversation_histories
WHERE created_at < NOW() - INTERVAL '30 days';
```

---

**Need more help?**
- Check the [Troubleshooting Guide](troubleshooting.md) for detailed solutions
- Review the [Configuration Guide](configuration.md) for advanced settings
- Visit the [Development Guide](development.md) for customization options
- Join the community discussions on GitHub