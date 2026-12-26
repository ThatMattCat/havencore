# Configuration Guide

This guide covers all configuration options for HavenCore, including environment variables, service settings, and integration parameters.

## Overview

HavenCore configuration is managed through:
1. **Environment Variables** (`.env` file) - Primary configuration
2. **Docker Compose** (`compose.yaml`) - Service orchestration
3. **Service Configs** - Individual service settings
4. **Runtime Configuration** - Dynamic settings via API

## Environment Variables Reference

### Core System Configuration

#### Host and Network Settings
```bash
# Required: Docker host IP address
HOST_IP_ADDRESS="192.168.1.100"  # Find with: ip route get 1.1.1.1 | awk '{print $7}'

# Match the address above when using the published vLLM port.
LLM_API_BASE="http://192.168.1.100:8000/v1"
VISION_API_BASE="http://192.168.1.100:8000/v1"

# The agent sends this key on chat requests. vLLM only enforces it if --api-key is present in its compose
# command (currently absent — see services/vllm/README.md#authentication).
LLM_API_KEY="your_secret_key"

# Debug and logging
DEBUG_LOGGING=0  # 0 = INFO, 1 = DEBUG
LOKI_URL="http://localhost:3100/loki/api/v1/push"  # Loki logging endpoint

# Optional: browser origins allowed to call the agent (comma-separated).
# Empty (default) => derived from HOST_IP_ADDRESS, see below.
AGENT_CORS_ORIGINS=""
```

#### Browser origin allowlist (`AGENT_CORS_ORIGINS`)

Legacy chat, dashboard and voice routes rely on a trusted network.
Browser origin checks limit cross-site access. They cannot authenticate a
native client. [Paired Android routes](api-reference.md#paired-companion-api)
and [mobile image jobs](api-reference.md#mobile-image-jobs) have their own
HTTPS and credential rules. [Permissions](api-reference.md#dashboard-permissions)
uses additional same-host checks and rejects Authorization headers.
The general browser checks cover HTTP and WebSockets.

- **HTTP** — `CORSMiddleware` with explicit origins, methods and headers, and
  `allow_credentials=false` (nothing here is cookie-authenticated).
- **WebSockets** — CORS does not apply to WS handshakes at all, so `/ws/chat`,
  `/ws/logs` and `/ws/autonomy/runs` additionally validate the `Origin` header
  on the handshake and close mismatches with code `1008`.

Leave `AGENT_CORS_ORIGINS` empty and the default set is derived from
`HOST_IP_ADDRESS` — no `.env` edit needed for a stock install:

| Origin | Why |
|---|---|
| `http://<HOST_IP_ADDRESS>:6002` | agent's published port (dashboard, `/api/*`, `/ws/*`, `/v1/*`) |
| `http://<HOST_IP_ADDRESS>` | nginx on `:80` for legacy dashboard and voice clients |
| `http://localhost:6002`, `http://localhost` | browsing from the Docker host itself |
| `http://127.0.0.1:6002`, `http://127.0.0.1` | same, by IP |

**Same-host auto-allow.** In addition to the allowlist, the WebSocket
guard and the autonomy confirm gate accept any `Origin` whose host:port
equals the request's own `Host` header — that page was served by this
very deployment, so a TLS or hostname reverse-proxy front
(`https://havencore.example.com`) works with **no** `AGENT_CORS_ORIGINS`
entry. The match is port-exact on purpose: a page served by a sibling
service on the same Docker host (ComfyUI on `:8188`, ntfy on `:8585`)
does not inherit access; a portless `Host` (browsers omit default ports)
matches origin ports 80/443 only. Proxies must forward the client's
`Host` — the shipped `nginx.conf` does (`proxy_set_header Host $host`).

Set `AGENT_CORS_ORIGINS` explicitly only for the genuinely cross-origin
case — a page on one host calling an agent on a *different* host:

```bash
AGENT_CORS_ORIGINS="http://havencore.lan,https://havencore.example.com"
```

`AGENT_CORS_ORIGINS="*"` restores the old allow-everything behavior. Don't —
it re-opens the drive-by vector described above.

Native clients such as the Android app can omit `Origin` on a chat
connection. Individual endpoints still check authorization. For example,
the [dashboard reminder action](companion-pairing.md#done-and-snooze-hc-05)
requires an accepted origin. The phone uses the paired HTTPS action.

#### Agent Configuration
```bash
# Agent identity
AGENT_NAME="Selene"  # AI assistant name

# Location and timezone
CURRENT_LOCATION="San Francisco, CA, USA"
CURRENT_TIMEZONE="America/Los_Angeles" 
CURRENT_ZIPCODE="94102"

# Language settings
SRC_LAN="en"  # Source language code

# Agent LLM provider (seed value — dashboard toggle wins at runtime)
LLM_PROVIDER="vllm"                # vllm | anthropic
ANTHROPIC_API_KEY=""               # required when LLM_PROVIDER=anthropic
ANTHROPIC_MODEL="claude-opus-4-7"  # default Anthropic model
```

### AI Model Configuration

#### GPU Settings
```bash
# Host GPU index per helper service
STT_DEVICE="4"             # speech-to-text (Faster Whisper)
EMBEDDINGS_GPU="4"         # text-embeddings-inference
FACE_RECOGNITION_GPU="4"   # InsightFace face-recognition
TEXT_TO_IMAGE_GPU="4"      # ComfyUI (isolated at the Docker level via device_ids)
```

The text-to-speech GPU depends on the active engine — `TTS_KOKORO_GPU`
(default) or `CHATTERBOX_GPU` — see [TTS engine selection](#tts-engine-selection)
below. The optional `vllm-vision` service (off by default — see
[Vision Backend Configuration](#vision-backend-configuration)) is pinned
in `compose.yaml` (`CUDA_VISIBLE_DEVICES=4`).

Override the example GPU indices for the reference host. Muse Glimmer with DFlash needs GPUs 0–3 **to itself** because vLLM claims 90% of
each card, and any helper holding VRAM on those cards comes straight out
of its KV cache (or stops it starting at all). On the reference 5-GPU
host every one of these vars — `STT_DEVICE`, `EMBEDDINGS_GPU`,
`FACE_RECOGNITION_GPU`, `TEXT_TO_IMAGE_GPU`, `TTS_KOKORO_GPU` /
`CHATTERBOX_GPU` — is set to `4`. Nothing LLM-sized lives on GPU 4 by default — vision is served by
the chat model on GPUs 0-3. See
[vLLM → GPU layout and sizing](services/vllm/README.md#gpu-layout-and-sizing).

ComfyUI is the odd one out: it still opened a CUDA context on GPU 0 when
pinned by `CUDA_VISIBLE_DEVICES` alone, so `TEXT_TO_IMAGE_GPU` feeds
Docker `device_ids` instead and the container sees exactly one device
(the image's hardcoded `--default-device 3` is overridden to `0` via a
compose `command`).

The camera worker's Clear detector also uses Docker `device_ids`. `CAMERA_GPU`
defaults to `FACE_RECOGNITION_GPU`. `CAMERA_GPU_LIMIT_MIB` (default 2048)
caps its memory, and a full GPU sends that clip to the CPU.

Finished events can move to a network share mounted on the host. Compose
binds `CAMERA_ARCHIVE_PARENT` at `/archive` with `rslave` propagation, so
give it the folder above the mount point and set `CAMERA_ARCHIVE` to the
share below `/archive`. The worker starts without the share and only
writes to it while it is a mount point. See
[share storage](../services/camera/README.md#share-storage).

Every finished event gets an "is this a concern" verdict. Rules decide
the clear cases. The rest is one short text question to the chat model
at `CAMERA_VERDICT_URL`, one at a time. It must accept images for the
second look and the species question. The verdict is stored and shown
on the dashboard. The worker notifies nobody. `CAMERA_VERDICT=0` turns it off.
When the model does not answer within `CAMERA_VERDICT_TIMEOUT_S`, the
event stores "no verdict" with the reason and is otherwise unchanged.
A `notable` or `concern` verdict gets a second look with two pictures
cut from the stored video. `CAMERA_VERDICT_PICTURES=0` keeps verdicts to
text. When the second look takes longer than
`CAMERA_VERDICT_PICTURE_TIMEOUT_S`, the text verdict stands. The same
endpoint is asked for an animal's species when the detector cannot
settle it. After changing these variables run
`docker compose up -d --no-deps camera`.
See the [worker notes](../services/camera/README.md#live-worker).

[Camera notifications](../services/camera/README.md#notifications) have
no environment variable. The master switch (off by default), levels,
quiet hours, cameras and speakers are set on the dashboard under
Cameras → Settings → Notifications and stored in the agent's database.
Quiet hours follow `CURRENT_TIMEZONE`. A hint to a phone needs
`REMINDER_NTFY_ORIGIN`.

```bash
# Camera worker (compose `camera` service). All optional.
#CAMERA_GPU="4"               # Host GPU index for the Clear detector. Default FACE_RECOGNITION_GPU
#CAMERA_GPU_LIMIT_MIB="2048"  # Most GPU memory the Clear detector may take before using the CPU
#CAMERA_MAX_GB="50"           # Local event storage limit. The oldest local events are deleted past it
#CAMERA_ARCHIVE_PARENT="/mnt" # Host folder that contains the recordings share's mount point
#CAMERA_ARCHIVE="/archive/cameras"  # The share inside the container. Empty keeps every event local
#CAMERA_ARCHIVE_MAX_GB="1800" # Limit on the share. The oldest archived events are deleted past it
#CAMERA_TRASH_HOURS="24"      # Hours a deleted event stays in Recently deleted and can be restored. 0 removes it at once
#CAMERA_QUIET_MS="15000"      # Quiet time before an open event closes
#CAMERA_HA_FALLBACK_S="300"   # Seconds without Home Assistant before the Fluent detector becomes the trigger
#CAMERA_KEEP_EMPTY="0"        # 1 keeps the video of events with nothing moving
#CAMERA_VERDICT="1"           # Verdict per finished event, stored and shown only. 0 turns it off
#CAMERA_VERDICT_URL="http://vllm:8000/v1"  # OpenAI-compatible chat endpoint asked when no rule decides
#CAMERA_VERDICT_TIMEOUT_S="30"  # Longest wait for the model per event
#CAMERA_VERDICT_MODEL=""      # Model id. Empty asks the endpoint's /models
#CAMERA_VERDICT_PICTURES="1"  # Second look with two pictures for notable and concern verdicts. 0 keeps verdicts to text
#CAMERA_VERDICT_PICTURE_TIMEOUT_S="45"  # Longest wait for the model on the second look
```

The worker reads the cameras' own sensors from Home Assistant with
`HAOS_URL` and `HAOS_TOKEN`. It only reads. The camera login is not an
environment variable. `scripts/cam` saves it to
`~/.havencore-camera/login` and every camera uses it. Cameras are added
on the dashboard, and their addresses come from Home Assistant. See the [camera service](services/camera/README.md)
and the [live worker notes](../services/camera/README.md#live-worker).

#### Pronunciation Tuning

Both speech services have optional knobs for handling the assistant's proper
name (or any other word that one side gets wrong). All are opt-in — defaults
are populated from `AGENT_NAME` and only activate if you set the name or hit a
homophone case like Selene/Celine.

```bash
# STT — bias Whisper toward the correct spelling.
# initial_prompt is a short context string the decoder is conditioned on.
# Default repeats AGENT_NAME in several varied sentences.
STT_INITIAL_PROMPT="My name is Selene. Hey Selene. Hi Selene, how are you? Selene is your AI assistant. Thanks, Selene."

# Extra prompt-context tokens prepended per segment (helps once a name has
# appeared earlier in the same turn). Default = AGENT_NAME.
STT_HOTWORDS="Selene"

# Post-transcription substitutions for homophones Whisper can't pick the
# correct spelling for via prompt biasing alone. JSON object, word-boundary,
# case-preserving regex sub. Default fixes the Selene/Celine homophone.
STT_TRANSCRIPT_SUBSTITUTIONS='{"Celine":"Selene"}'
```

The TTS side has its own optional overrides — `TTS_PRONUNCIATIONS` (Chatterbox,
whole-word text substitution) or `TTS_AGENT_NAME_PHONEMES` (Kokoro, misaki IPA)
— covered under [TTS engine selection](#tts-engine-selection) below.

See `docs/services/speech-to-text/README.md` and
`docs/services/text-to-speech/README.md` for the rationale behind each layer
and how to extend them to other names.

#### Lip-sync (Rhubarb)

The TTS service shells out to [Rhubarb Lip Sync](https://github.com/DanielSWolf/rhubarb-lip-sync)
after synthesis, attaches the resulting viseme timeline as an `X-Visemes`
response header (base64-encoded JSON), and the agent's `/api/tts/speak`
proxy forwards it unchanged. The companion app's Live2D avatar overlay
drives mouth shapes against this timeline. Soft dependency — if `rhubarb`
is unavailable or errors, the header is omitted and the audio body is
unchanged.

#### TTS engine selection

The TTS service ([text-to-speech](services/text-to-speech/README.md)) ships two
**mutually-exclusive** engines. Exactly one runs at a time, selected by two vars
that must agree:

```bash
# REQUIRED: which TTS container docker compose starts. Both engines are
# profile-gated, so if this is unset NO TTS container starts at all.
COMPOSE_PROFILES="kokoro"          # kokoro | chatterbox

# Which engine the agent assumes is live. Gates streaming, voice cloning, and
# the [laugh]/[sigh] paralinguistic prompt tags. Keep in sync with the profile.
TTS_PROVIDER="kokoro"

# Where the agent reaches TTS. Both engines answer at the `text-to-speech`
# alias, so this default works for either — only set for a non-standard layout.
#TTS_BASE_URL="http://text-to-speech:6005"
```

To switch engines, set **both** vars to the same value and rebuild:
`docker compose down && docker compose up -d --build`.

**Kokoro (default)** — hexgrad/Kokoro-82M. Small, fast, fixed model voices; no
streaming or cloning (the agent transparently degrades streaming to buffered).

```bash
TTS_KOKORO_GPU="4"      # host GPU index for the Kokoro container
TTS_DEVICE="cuda:0"     # in-container device Kokoro loads on ("cpu" also works)
TTS_LANGUAGE="a"        # Kokoro language code (a=American English, b=British, ...)
TTS_VOICE="af_heart"    # default Kokoro voice, matched to TTS_LANGUAGE
#TTS_AGENT_NAME_PHONEMES="səˈlin"   # IPA override for the agent name (misaki G2P)
```

**Chatterbox-Turbo (opt-in)** — expressive zero-shot cloning + per-sentence
streaming + inline paralinguistic tags. Only used when the profile/provider is
`chatterbox`.

```bash
# GPU pinning. Chatterbox has no tensor-parallel support — runs on a
# single GPU. CHATTERBOX_GPU sets CUDA_VISIBLE_DEVICES on the container;
# inside the container the model always sees the chosen card as cuda:0.
CHATTERBOX_GPU="4"
CHATTERBOX_DEVICE="cuda:0"

# Default voice. Must match a clip name in /app/voices/ (uploads) or
# /opt/chatterbox-voices/ (bundled). The runtime-override set via the
# voice-cloning UI (/playgrounds/tts → Voices card) takes precedence
# when present and is persisted in postgres (agent_state.tts_default_voice).
CHATTERBOX_VOICE="Olivia"

# Optional text substitutions applied before synthesis. Chatterbox has no
# lexicon-injection hook upstream, so the workaround is to rewrite the
# input spelling (plain pseudo-phonetic English). Empty by default;
# Chatterbox handles most proper nouns reasonably without help.
#TTS_PRONUNCIATIONS='{"Selene":"Suh-leen"}'
```

#### Paralinguistic tags

Chatterbox-Turbo natively renders these inline reaction tags when they
appear in the input text:

```
[laugh] [chuckle] [sigh] [gasp] [groan] [cough] [sniff] [clear throat] [shush]
```

The agent's system prompt is extended with guidance teaching the LLM to use
these sparingly (see
`selene_agent/utils/config.py:SYSTEM_PROMPT_PARALINGUISTIC_ADDENDUM`) — but
**only when `TTS_PROVIDER=chatterbox`**. Under Kokoro the addendum is skipped,
since Kokoro would speak the brackets aloud instead of rendering them.

```bash
# Binary location (path or PATH-resolvable name).
# The Dockerfile installs the upstream Linux release to /usr/local/bin/rhubarb.
RHUBARB_BIN="rhubarb"

# Subprocess timeout in seconds. Generation is typically 50-200ms for a
# few-second clip; the timeout is a safety net against hangs.
RHUBARB_TIMEOUT_SEC="10"

# Recognizer mode: "phonetic" (fast, language-agnostic) or "pocketSphinx"
# (slower, English-only, slightly more accurate consonant timing).
RHUBARB_RECOGNIZER="phonetic"
```

See `docs/services/text-to-speech/README.md` for the wire-protocol
contract and a curl smoke test.

#### Model Tokens
```bash
# Hugging Face access token
HF_HUB_TOKEN="hf_your_token_here"  # For model downloads
HUGGING_FACE_HUB_TOKEN="${HF_HUB_TOKEN}"  # Alternative name
```

### Database Configuration

#### PostgreSQL Settings
```bash
POSTGRES_HOST="postgres"           # Service name in Docker network
POSTGRES_PORT=5432                 # Database port
POSTGRES_DB="havencore"           # Database name
POSTGRES_USER="havencore"         # Database user
POSTGRES_PASSWORD="havencore_password"  # Database password
```

#### Database Usage
- **Conversation History**: Automatic storage after timeouts
- **User Sessions**: Session state persistence
- **Configuration**: Runtime settings storage
- **Analytics**: Usage metrics and logs

### External Service Integration

#### Home Assistant
```bash
# Home Assistant API configuration
HAOS_URL="https://homeassistant.local:8123"  # Your HA URL (with or without trailing /api)
HAOS_TOKEN="eyJ0eXAiOiJKV1QiLCJ..."          # Long-lived access token
```

**Getting Home Assistant Token**:
1. Go to Home Assistant → Profile → Long-Lived Access Tokens
2. Click "Create Token"
3. Copy the token and set as `HAOS_TOKEN`

#### Plex (video / TV playback)
```bash
# Plex server (reached via plexapi cloud relay — LAN URL is fine)
PLEX_URL="http://10.0.50.110:32400"
PLEX_TOKEN="xxxxxxxxxxxxxxxxxxxx"

# Optional: wake/launch mapping per Plex client — JSON object keyed by Plex client name.
# See docs/integrations/media-control.md for the full schema.
PLEX_CLIENT_HA_MAP='{
  "BRAVIA 4K VH21": {
    "state_entity": "media_player.living_room_tv_bravia_4k_vh21",
    "adb_entity":   "media_player.living_room_bravia_adb"
  }
}'
```

#### Music Assistant (audio / speaker playback)
```bash
# Music Assistant WebSocket endpoint — LAN URL of the MA server / HA add-on
MASS_URL="http://10.0.50.101:8095"

# Long-lived access token from MA web UI > Settings > Users > Create long-lived token.
# MA schema v28+ requires authenticated WS connections.
MASS_TOKEN="eyJhbGciOi..."
```

If `MASS_URL` / `MASS_TOKEN` are unset, the Music Assistant MCP server
starts in degraded mode and every `mass_*` tool returns a structured
"not configured" error — the rest of the agent stays healthy.

#### External APIs
```bash
# Weather service (weatherapi.com)
WEATHER_API_KEY="your_weather_api_key"

# Web search (Brave Search API)
BRAVE_SEARCH_API_KEY="your_brave_api_key"

# Computational queries (WolframAlpha)
WOLFRAM_ALPHA_API_KEY="your_wolfram_api_key"
```

Each key is credential-gated: tools that need a missing key simply don't
register, so the agent stays healthy without them.

**API Key Setup**:
- **Weather**: Register at [weatherapi.com](https://www.weatherapi.com/)
- **Brave Search**: Get key from [Brave Search API](https://api.search.brave.com/)
- **WolframAlpha**: Register at [Wolfram Developer Portal](https://developer.wolframalpha.com/)

### Face recognition

Identity for Home Assistant cameras. Full service reference:
[`services/face-recognition/README.md`](services/face-recognition/README.md).

```bash
# Master switch — set false to skip the entire startup (model load, DB,
# Qdrant collection bootstrap, MQTT bridge, sweeper). HTTP /health still
# responds.
FACE_REC_ENABLED=true

# Where new triggers come from. ha_person_detected is the only mode in
# active use; polling and both are available but not currently exercised.
FACE_REC_TRIGGER_MODE=ha_person_detected     # ha_person_detected | polling | both
FACE_REC_POLL_CAMERAS=                       # CSV; only used when mode includes polling
FACE_REC_POLL_INTERVAL_SEC=10

# Cosine similarity must exceed this for each view and across usable views.
FACE_REC_MATCH_THRESHOLD=0.50
# Minimum lead over the next distinct person. Calibrate before rollout.
FACE_REC_MATCH_MARGIN=0.05

# Continuous improvement gates — applied on top of MATCH_THRESHOLD only
# when an event was identified. The improvement threshold is intentionally
# stricter than the match threshold so we only learn from confident hits.
FACE_REC_IMPROVEMENT_THRESHOLD=0.65
FACE_REC_QUALITY_FLOOR=0.40
FACE_REC_QUALITY_PROFILES='{}'             # automatic learning and suggestions off by default
FACE_REC_IMPROVEMENT_QUALITY_FLOOR=0.65   # tune via the per-face quality logs (area/sharp/pose/bright breakdown)
FACE_REC_MAX_EMBEDDINGS_PER_PERSON=50     # cap for automatic additions, preserves approved photos

# Detector input size — InsightFace resizes the longest edge to this value
# before RetinaFace runs. 1280 (vs buffalo_l's 640 default) gives ~3x the
# per-face pixels post-resize on high-res `_clear` Reolink streams and
# panoramic tiles. Lower to 640 if running on a smaller GPU; raise for
# higher accuracy at the cost of VRAM.
FACE_REC_DET_SIZE=1280

# Burst-capture from HA per trigger
FACE_REC_BURST_FRAMES=6
FACE_REC_BURST_INTERVAL_MS=500

# GPU label (informational only; the actual placement is via
# FACE_RECOGNITION_GPU -> CUDA_VISIBLE_DEVICES on the compose service)
FACE_REC_GPU_DEVICE=3

# Snapshot retention sweeper. Set INTERVAL_MIN=0 to disable the periodic
# loop entirely; the startup sweep can be skipped independently.
# Unknowns are kept longer because they're the review-queue source of truth.
FACE_SNAPSHOT_RETENTION_UNKNOWN_DAYS=30
FACE_SNAPSHOT_RETENTION_KNOWN_DAYS=7
FACE_REC_RETENTION_SWEEP_INTERVAL_MIN=60
FACE_REC_RETENTION_SWEEP_ON_STARTUP=true

# MQTT bridge — defaults match the compose service. Set MQTT_ENABLED=false
# to run as HTTP-only (manual /api/trigger still works; HA triggers won't).
FACE_REC_MQTT_ENABLED=true
FACE_REC_MQTT_CLIENT_ID=havencore-face-recognition
FACE_REC_MQTT_RECONNECT_MAX_SEC=60
```

See [camera quality profiles](services/face-recognition/README.md#camera-quality-profiles)
for the independent review and learning floors, replay and rollback.

The agent's MCP shim and frontend proxy both use:

```bash
# Face-recognition base URL the agent reaches it at. Default works for
# the compose-internal network; override only if you've moved the service.
FACE_REC_API_BASE="http://face-recognition:6006"
```

The face-recognition service also reads the existing `HAOS_URL` /
`HAOS_TOKEN` (camera_proxy snapshots — see
[Home Assistant](#home-assistant) above) and the existing `MQTT_BROKER` /
`MQTT_PORT` (default `mosquitto:1883` matches the compose service — same
vars `mcp_mqtt_tools` consumes; see
[`docs/services/agent/tools/mqtt.md`](services/agent/tools/mqtt.md)).

### Semantic memory (Qdrant + embeddings)

```bash
# Qdrant vector DB (service on the compose network)
QDRANT_HOST="qdrant"
QDRANT_PORT=6333

# Text embeddings service (HuggingFace TEI)
EMBEDDINGS_URL="http://embeddings:3000"
EMBEDDING_DIM=1024   # Match the model: bge-large-en-v1.5 = 1024, MiniLM-L6 = 384, mpnet = 768
```

### Agent runtime tuning

```bash
# Per-turn completion budget for chat turns (max_tokens on each LLM call).
# Reasoning models such as Muse spend their reasoning
# block from this same budget before any visible answer, so keep it well
# above the length of the answer alone — the old hardcoded 1024 let a meaty
# question exhaust the budget mid-think and yield no content at all.
LLM_MAX_TOKENS=4096

# Seconds of inactivity before the session pool summarizes the conversation
# and resets it in place (same session_id, compact recap preserved as a
# system message, last 2 user/assistant exchanges kept verbatim).
CONVERSATION_TIMEOUT=90

# Bounds for the per-session override (see below). Values outside this range
# are clamped rather than rejected.
CONVERSATION_TIMEOUT_MIN=10
CONVERSATION_TIMEOUT_MAX=3600

# Tuning for the summarize-on-timeout LLM call.
SESSION_SUMMARY_MAX_TOKENS=400       # cap on the recap length
SESSION_SUMMARY_TAIL_EXCHANGES=2     # raw user/assistant pairs kept after reset
SESSION_SUMMARY_LLM_TIMEOUT_SEC=15   # fall back to tail-only if the call hangs

# Context-size summarization: in addition to the idle sweep, the pool runs
# summarize-and-reset whenever a session's serialized message bytes exceed
# the active provider's context budget. Threshold = max_model_len * fraction
# (vLLM reports max_model_len via /v1/models; Anthropic uses a static map).
# Bumping --max-model-len in compose flows through automatically.
CONVERSATION_CONTEXT_LIMIT_FRACTION=0.75
# Optional absolute override in tokens (0 = unset, fraction-of-max wins).
# Set > 0 to pin a specific ceiling regardless of provider — useful for
# benchmarking across providers with very different windows or for forcing
# an earlier compaction than the fraction would.
CONVERSATION_CONTEXT_LIMIT_TOKENS=0

# Cap on tool-result text before it's summarized back to the LLM
TOOL_RESULT_MAX_CHARS=8000
```

#### Android pairing and playback

Use the [HTTPS gateway](companion-pairing.md#https-prerequisite) for both
Companion and Kiosk. Compose sets `FORWARDED_ALLOW_IPS` on the agent to
nginx's fixed address on the private `api_proxy` network. If its subnet
conflicts with a local network, change the subnet, both service addresses
and the trusted proxy address together. Recreate the affected containers.

| Agent setting | Default | When to set it |
|---|---|---|
| `REMINDER_NTFY_ORIGIN` | Empty | Exact trusted ntfy origin, including any port, for content-free [private reminder hints](companion-pairing.md#private-reminders-hc-04) and [camera notification hints](companion-pairing.md#camera-notifications). The topic must accept an unauthenticated POST. Without hints, open the app with push enabled for pickup. |
| `SPEAKER_AUDIO_ORIGIN` | Empty | HTTPS origin accessible to [direct HA speakers](companion-pairing.md#speaker-playback-hc-13). Android receivers use the paired gateway independently. |

Recreate the agent after editing `.env`. Issue invitations and grant access
with [Permissions](companion-pairing.md#dashboard-permissions) or [local commands](companion-pairing.md#owner-commands). Keep
invitation codes and device credentials out of configuration files.

#### Companion-app camera tools

Tunes the round-trip flow for `take_photo`,
`identify_object_in_photo`, `read_text_from_image`, and
`who_is_in_view` (see
[device-action tool reference → Camera tools](services/agent/tools/device-action.md#camera-tools)).
The agent stashes uploaded JPEGs in an in-memory `BlobStore` and
serves them at `/api/companion/blob/<token>` for the in-process
vision pipeline. The face-identify chain (`who_is_in_view`) reads
the same bytes directly from the `BlobStore` and POSTs them to
face-recognition's `/api/identify`.

```bash
# How long the orchestrator blocks waiting for the companion app to
# POST the captured photo before returning a structured timeout result
# to the LLM. 25s comfortably covers camera launch + capture + LAN
# multipart upload on a phone-grade JPEG (~3 MB).
COMPANION_PHOTO_UPLOAD_TIMEOUT_SEC=25

# How long an uploaded blob remains fetchable via
# /api/companion/blob/<token>. Vision pipelines fetch within
# seconds; the rest of the TTL absorbs retries and dashboard previews.
COMPANION_BLOB_TTL_SEC=600

# Total in-memory cap for the BlobStore. Oldest entries evicted first
# when breached. Same value caps individual upload size — POSTs above
# this are rejected 413. 10 MiB ≈ ~5 phone-grade JPEGs.
COMPANION_BLOB_MAX_BYTES=10485760
```

Per-session override: clients can pass `X-Idle-Timeout: <seconds>` on
`POST /api/chat`, or include an `idle_timeout` field on any
`{"type":"session", ...}` WebSocket frame (first frame or mid-stream), to
widen or tighten the idle window for that session. The value sticks for
the session's life (or until another turn sends a new value) and is
persisted alongside the conversation for cold resume. Passing `-1` is a
sentinel meaning "never auto-summarize" — the idle sweep and the
turn-start check both skip the session. The dashboard sends `-1` on every
WS open so interactive tabs live until the user hits "New Chat"; pucks
and satellites omit the field and inherit the global default. The same surfaces
also accept an optional `X-Device-Name` header (REST) or `device_name`
field (WS) carrying a human-readable satellite/client label (e.g.
`"Kitchen Speaker"`); see
[services/agent/conversation-history.md](services/agent/conversation-history.md#device-attribution)
for validation rules and persistence behavior.

### Autonomy engine

Proactive background behaviors — morning briefings, ambient anomaly sweeps.
Full reference: [services/agent/autonomy/README.md](services/agent/autonomy/README.md).

```bash
# Master switch (set false to disable dispatch at startup)
AUTONOMY_ENABLED=true

# Dispatcher tick interval (seconds) — how often the engine checks for due items
AUTONOMY_DISPATCH_INTERVAL_SECONDS=30

# Cron schedules (interpreted in CURRENT_TIMEZONE, stored as UTC)
AUTONOMY_BRIEFING_CRON="0 8 * * *"
AUTONOMY_ANOMALY_CRON="*/15 * * * *"

# A one-token ping refreshes the vLLM prefix cache using the current
# chat system prompt and tool schemas in chat order. A changed prefix
# or eviction can make the next ping or chat pay for a cold prefill.
# Disable the warmup row in /autonomy to stop the pings.
AUTONOMY_WARMUP_CRON="*/5 * * * *"

# Anomaly-sweep cooldown: minutes before re-notifying on the same signature
AUTONOMY_ANOMALY_COOLDOWN_MIN=30

# Global ceiling on scheduled dispatches per rolling hour. The `warmup`
# kind is exempt — it's a maintenance ping, not a budgeted run.
AUTONOMY_MAX_RUNS_PER_HOUR=20

# Per-turn hard timeout (seconds)
AUTONOMY_TURN_TIMEOUT_SEC=60

# Notification targets
AUTONOMY_BRIEFING_NOTIFY_TO=""          # Signal recipient for the morning briefing
AUTONOMY_HA_NOTIFY_TARGET=""            # e.g. notify.mobile_app_pixel_8
NTFY_PUBLISH_TOKEN=""                   # optional bearer token for self-hosted ntfy with auth (companion-app push)

# Handler inputs
AUTONOMY_BRIEFING_CAMERA_ENTITIES=""    # comma-separated camera entity_ids

AUTONOMY_ANOMALY_WATCH_DOMAINS="binary_sensor,lock,cover"

# Optional event-driven dispatch surfaces (off by default — the cron
# dispatcher above is what fires the bundled briefings/anomaly sweeps).
AUTONOMY_WEBHOOK_ENABLED=false
AUTONOMY_MQTT_ENABLED=false
AUTONOMY_MQTT_CLIENT_ID=selene-autonomy
AUTONOMY_MQTT_RECONNECT_MAX_SEC=60

# Per-agenda-item defaults applied when an item doesn't specify its own.
# Quiet hours suppress dispatch; policy is "defer" (queue for after) or
# "drop". Rate limit is "<count>/<unit>" (e.g. 10/min, 60/hour).
AUTONOMY_DEFAULT_QUIET_START=""
AUTONOMY_DEFAULT_QUIET_END=""
AUTONOMY_DEFAULT_QUIET_POLICY=defer
AUTONOMY_DEFAULT_EVENT_RATE_LIMIT=10/min

# Speaker-channel notifier defaults (HA media_player target + voice).
AUTONOMY_SPEAKER_DEFAULT_DEVICE=""
AUTONOMY_SPEAKER_DEFAULT_VOICE=Olivia
AUTONOMY_SPEAKER_DEFAULT_VOLUME=0.5
AUTONOMY_TTS_AUDIO_TTL_SEC=600

# Act gate — when true, autonomy turns may execute side-effecting tools
# (instead of message-only). Confirmation timeout governs how long the
# engine waits for an in-app confirm before aborting.
AUTONOMY_ACT_ENABLED=false
AUTONOMY_ACT_DEFAULT_CONFIRMATION_TIMEOUT_SEC=300

# Internal base URLs the autonomy engine uses when calling back into the
# agent. INTERNAL_BASE_URL is the compose-internal hostname; BASE_URL is
# optional and only set when notifier links should resolve from the LAN.
AGENT_BASE_URL=""
AGENT_INTERNAL_BASE_URL=http://agent:6002
```

Notes:
- `send_signal_message` sends via the `signal-api` container (signal-cli-rest-api).
  Recipient precedence: per-notification `to` → `AUTONOMY_BRIEFING_NOTIFY_TO` →
  `SIGNAL_DEFAULT_RECIPIENT` → `SIGNAL_PHONE_NUMBER` (Note to Self). See
  `docs/services/agent/tools/general.md` for the one-time QR-link setup.
- `AUTONOMY_HA_NOTIFY_TARGET` accepts `notify.mobile_app_<device>` or
  `mobile_app_<device>`; the leading `notify.` is stripped.
- `NTFY_PUBLISH_TOKEN` is the **bearer token the agent presents** when
  POSTing to a registered ntfy/UnifiedPush endpoint. Empty (default) is
  correct for self-hosted ntfy with no auth — the most common LAN setup.
  Set it only if your ntfy server requires bearer auth on publish; the
  user's *distributor* (the ntfy Android app) handles its own server-side
  auth separately. See the
  [companion-app integration](integrations/companion-app.md) walkthrough.

### Memory retrieval & agent phase

Per-turn retrieval injection and phase-aware system prompts. Full
reference: [services/agent/autonomy/memory/README.md](services/agent/autonomy/memory/README.md).

```bash
# Master switch for per-turn retrieval injection into pool-backed chats
MEMORY_RETRIEVAL_ENABLED=true

# Top-K memories injected per user turn; switches on the current agent phase
MEMORY_RETRIEVAL_TOPK_LEARNING=5
MEMORY_RETRIEVAL_TOPK_OPERATING=3

# Hits below this cosine score are dropped (0.0–1.0)
MEMORY_RETRIEVAL_MIN_SCORE=0.3

# Seed phase on fresh installs (ignored once the agent_state row exists)
AGENT_PHASE_DEFAULT="learning"

# Nightly memory consolidation job (runs via the autonomy dispatcher).
# Cron is interpreted in CURRENT_TIMEZONE.
AUTONOMY_MEMORY_REVIEW_CRON="0 3 * * *"
AUTONOMY_MEMORY_MAX_SCAN=5000      # cap on L2 rows pulled per run
AUTONOMY_MEMORY_LLM_CALL_CAP=20    # cap on summary/promotion LLM calls per run

# Memory scoring + clustering knobs used during consolidation
MEMORY_HALF_LIFE_DAYS=60           # exponential decay for recency scoring
MEMORY_ACCESS_COEF=0.5             # weight applied to access count
MEMORY_HDBSCAN_MIN_CLUSTER_SIZE=5  # HDBSCAN clusters below this don't promote
MEMORY_HDBSCAN_MIN_SAMPLES=3       # HDBSCAN min_samples
```

Notes:
- Retrieval injection runs on `/api/chat` + `/ws/chat`. `/v1/chat/completions`
  and the autonomy engine skip it — they manage their own context.
- Phase is persisted in Postgres (`agent_state` table) and can be flipped
  at runtime via the `/memory` dashboard toggle or `POST /api/agent/phase`.

### MCP (Model Context Protocol) Configuration

The agent's tool surface is delivered by the 11 MCP tool modules bundled
in the agent image (general, Home Assistant, MQTT, Plex, Music Assistant,
Qdrant, GitHub, face, vision, reminder, device-action). They are served by
the [`mcp-tools` compose service](services/mcp-tools/README.md) over MCP
Streamable HTTP — one mount per module at `/mcp/<name>`, each requiring
its own bearer token from the matching `MCP_TOKEN_*` env var (a module
whose token var is unset is not mounted at all). The agent connects as an
HTTP client; the retired stdio shape (`{"name", "command", "args"}`) is
rejected with a config error.

```bash
# JSON array of MCP server definitions to connect to (see .env.example for
# the full 11-entry list; token_env names the env var holding the bearer token)
MCP_SERVERS='[
  {"name": "homeassistant", "url": "http://mcp-tools:6010/mcp/homeassistant", "token_env": "MCP_TOKEN_HOMEASSISTANT", "enabled": true},
  {"name": "reminder",      "url": "http://mcp-tools:6010/mcp/reminder",      "token_env": "MCP_TOKEN_REMINDER",      "enabled": true}
]'

# Per-mount static bearer tokens, one per module — generate real values
# with `openssl rand -hex 24`. The full set: MCP_TOKEN_GENERAL_TOOLS,
# MCP_TOKEN_QDRANT, MCP_TOKEN_HOMEASSISTANT, MCP_TOKEN_MQTT,
# MCP_TOKEN_PLEX, MCP_TOKEN_MUSIC_ASSISTANT, MCP_TOKEN_GITHUB,
# MCP_TOKEN_FACE, MCP_TOKEN_VISION, MCP_TOKEN_REMINDER,
# MCP_TOKEN_DEVICE_ACTION.
MCP_TOKEN_HOMEASSISTANT="replace-with-openssl-rand-hex-24"

# Extra Host-header values mcp-tools' DNS-rebinding protection accepts,
# comma-separated. mcp-tools, localhost, 127.0.0.1, and HOST_IP_ADDRESS
# are always allowed; add any DNS name used to reach nginx (otherwise
# requests via that name are rejected with 421).
MCP_HTTP_ALLOWED_HOSTS=""

# Full Origin-header values accepted verbatim, comma-separated. Origins
# are normally derived from the host allowlist (http:// and https:// per
# host), which never matches a browser-extension MCP client — e.g.
# Island's connector sends "Origin: chrome-extension://<extension-id>"
# and is rejected with 403 unless that origin is listed here.
MCP_HTTP_ALLOWED_ORIGINS=""
```

Client-side tuning (read by the agent):

```bash
MCP_TOOL_TIMEOUT_SECONDS=120              # hard cap per tool call
MCP_RECONNECT_MAX_ATTEMPTS=3              # bounded reconnect cycle per outage
MCP_RECONNECT_BACKOFF_SECONDS=2           # exponential backoff seed
MCP_RECONNECT_TIMEOUT_SECONDS=30          # per-attempt connect timeout
MCP_RECONNECT_REARM_COOLDOWN_SECONDS=60   # after an abandoned cycle, a later
                                          # tool call may re-arm one fresh
                                          # cycle once this has elapsed
```

The `mcp-tools` service additionally gets `AGENT_API_BASE=http://agent:6002`
(set in `compose.yaml`, not `.env`) so the reminder module can reach the
agent's autonomy REST API from its own container.

### GitHub (self-inspection + issue filing)

Grants the agent read-only access to its own source (via a
container-managed local clone) and the ability to list / read / file
GitHub Issues. Full reference:
[services/agent/tools/github.md](services/agent/tools/github.md).

```bash
# Fine-grained PAT scoped to the target repo. Scopes required:
#   Contents: Read       (for git clone / fetch)
#   Issues:   Read&write  (for list / get / create)
GITHUB_TOKEN=""

# owner/name of the repo Selene reads and files issues against
GITHUB_REPO="thatmattcat/havencore"

# Container path where the local clone lives. Backed by the named
# volume github_repo_clone declared in compose.yaml.
GITHUB_CLONE_PATH="/var/cache/havencore/repo_clone"

# Sliding-window per-hour cap on github_create_issue calls. Guards
# against runaway loops. Deliberately low — raise only after observing
# responsible behavior.
GITHUB_MAX_ISSUES_PER_HOUR=5
```

Issue bodies and comments returned by `github_list_issues` /
`github_get_issue` are enclosed in per-call `<UNTRUSTED_USER_TEXT_<nonce>
author="...">` markers (random nonce per call, so untrusted text cannot
close the block early) — the system prompt tells the model to treat text
inside those blocks as data rather than instructions. Do not strip the
markers.

`git` and `ripgrep` are installed into the agent image for this
module's code-search path.

Per-server reference docs live under
[`services/agent/tools/`](services/agent/tools/README.md).

## Service-Specific Configuration

### LLM Backend Configuration

#### vLLM Configuration (Default)

[Compose](../compose.yaml) runs `meta-models/Muse-Glimmer-1.5-30B` in
BF16 with a DFlash assistant on GPUs 0–3. Both checkpoints stay loaded.
The server uses low reasoning effort, four sequence slots, a 262,144-token
limit and `muse_glimmer` for both parsers. See [vLLM setup](services/vllm/README.md)
for the pinned downloads, GPU budget and manual Qwen rollback.

The agent detects the served ID through `/v1/models`. Set
`LLM_MODEL_FALLBACK="meta-models/Muse-Glimmer-1.5-30B"` for startup when
the server takes longer than 15 minutes. The fallback supplies an ID only.
It never loads another model. The agent caches the context limit, so
restart it after changing `--max-model-len`.

#### LlamaCPP Configuration (Alternative)
Commented out in `compose.yaml`. Uncomment the `llamacpp` service block to
swap it in for vLLM. It uses `ghcr.io/ggml-org/llama.cpp:server-cuda` and
reads a GGUF model mounted at `/models/`.

#### Hosted Anthropic Claude (Alternative)
The agent can route its text-to-text LLM calls to Anthropic Claude instead
of the local vLLM, for benchmarking the agent harness against a frontier
model. STT and TTS stay local. The external OpenAI-compatible endpoint
(`/v1/chat/completions`) and [Ask Selene on Kiosk](companion-pairing.md#ask-selene-conversations)
always use vLLM. Public lookups on a shared tablet require a separate
local opt-in.

Set:
```bash
LLM_PROVIDER=anthropic                # seed only; dashboard toggle wins at runtime
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-opus-4-7       # default
```

In **System → Model provider**, choose **vLLM (local)** or **Anthropic**,
then confirm with **Switch provider**. Selecting Anthropic sends prompts
and context outside your network and may incur charges. The change applies
to future chat turns and autonomy runs for everyone. **Cancel** keeps the
current selection.

HavenCore saves the choice in `agent_state` across restarts. It uses
`LLM_PROVIDER` only to set the initial choice on first boot.

Server-side prompt caching is applied automatically when the Anthropic
provider is active (system block, tools array, and last conversation
message get `cache_control: ephemeral` breakpoints). Cache hits/writes
are logged at INFO: `[anthropic] cache read=N create=N input=N output=N`.

### Vision Backend Configuration

Muse handles up to two images and one video with 32 sampled frames.
Set the same model ID for the agent and the MCP tool host.

```bash
VISION_API_BASE="http://10.0.0.1:8000/v1"
VISION_API_KEY="1234"
VISION_SERVED_NAME="meta-models/Muse-Glimmer-1.5-30B"
VISION_CHAT_TEMPLATE_KWARGS=""
```

Empty template settings inherit low effort. The optional override takes a
JSON object. Invalid JSON produces a warning and the agent omits the field.
Reasoning and visible output share the completion budget. Both vision paths
report an error if the response has no content.

`VISION_API_BASE` must be reachable **from inside the agent container** —
typically the same host LAN IP `LLM_API_BASE` uses. A hostname that only
resolves outside the docker network will fail with `Cannot connect to
host` even though DNS resolves. After changing the value, recreate the
agent and MCP tool host to pick up the new values.

```bash
docker compose up -d --force-recreate --no-deps mcp-tools agent
```

Used by `POST /api/vision/ask` (multipart — accepts both image AND
short-video uploads, used by the dashboard playground), `POST
/api/vision/ask_url` (JSON, image-only, the `query_multimodal_api`
MCP tool and most `mcp_vision_tools` tools), and `GET /api/vision/health`.
Both `ask` endpoints return the served-model name in the response so
clients can show which tier of the fallback ladder is active. The five
purpose-built tools (`describe_image`, `describe_camera_snapshot`,
`compare_snapshots`, `identify_object`, `read_text_in_image`) live in
the [Vision Tools MCP server](services/agent/tools/vision.md).
**Tradeoff.** Image tokens now consume the chat model's KV cache on
GPUs 0-3. Occasional camera snapshots and playground uploads are fine; a
steady stream of frames is not. The escape hatch is the shelved
`vllm-vision` service — a second vLLM instance on GPU 4 serving a
dedicated Qwen3-VL model, kept behind the `vllm-vision` compose profile.
To re-enable it:

```bash
COMPOSE_PROFILES="kokoro,vllm-vision"       # add the profile beside the TTS engine's
VISION_API_BASE="http://10.0.0.1:8001/v1"   # its host port
VISION_SERVED_NAME="QuantTrio/Qwen3-VL-32B-Instruct-AWQ"  # Match VISION_MODEL
```

then `docker compose down && docker compose up -d`. Its service-side
flags (`VISION_MODEL`, `VISION_MAX_MODEL_LEN`, `VISION_MAX_NUM_SEQS`,
`VISION_GPU_MEM_UTIL`) are read from `.env` by `compose.yaml` and only
apply while that profile is active; the
[vllm-vision service doc](services/vllm-vision/README.md) covers the
model ladder and the values the shared-GPU layout requires. Leaving it
off frees ~10.5 GiB on GPU 4 for the helpers and ComfyUI.

### Nginx Gateway Configuration

[nginx.conf](../services/nginx/nginx.conf) resolves the active TTS engine
as `text-to-speech:6005`. REST calls use `api-agent:6002` on the private
proxy network. Dashboard and WebSocket traffic uses `agent:6002`.
Keep both the proxy and published service ports on a trusted network.

TLS termination for `selene.renman.wtf` is built in — the cert lives in
`./volumes/letsencrypt/` and is issued/renewed by the `certbot` compose
service (Cloudflare DNS-01, token in `volumes/letsencrypt/cloudflare.ini`).
See the [nginx service doc](services/nginx/README.md) for the full setup.

**Customization Options**:
- Load balancing algorithms
- Rate limiting rules
- CORS policies

### Speech Services Configuration

#### Speech-to-Text
The Whisper model is pinned in `services/speech-to-text/app/config.py`
(currently `distil-large-v3`); it is not driven by `.env`. Set the GPU
via `STT_DEVICE` and the source language via `SRC_LAN` above.

#### Text-to-Speech
The engine is selectable — Kokoro (default) or Chatterbox-Turbo — via
`COMPOSE_PROFILES` + `TTS_PROVIDER` (see [TTS engine selection](#tts-engine-selection)
above). Kokoro uses fixed model voices (`TTS_VOICE`, default `af_heart`) on
`TTS_KOKORO_GPU`; Chatterbox uses reference-WAV clips (`CHATTERBOX_VOICE`,
bundled + uploadable) on `CHATTERBOX_GPU`. Either model is pulled from Hugging
Face on first start.

## Advanced Configuration

### Resource Allocation

The [Compose file](../compose.yaml) defines GPU reservations per service.
The agent runs without GPU access. See [GPU settings](#gpu-settings)
before changing the helper assignments.

### Health Check Configuration

#### Service Health Checks
```yaml
healthcheck:
  test: ["CMD", "curl", "-f", "http://localhost:6002/health"]
  interval: 15s
  timeout: 5s
  retries: 3
  start_period: 900s
```

#### Custom Health Check Endpoints
- **Agent**: `GET /health`
- **TTS**: `GET /health` 
- **STT**: `GET /health`
- **vLLM**: `GET /health` for readiness and `GET /v1/models` for discovery

### Network Configuration

#### Internal Networks
```yaml
networks:
  api_proxy:
    internal: true
    ipam:
      config:
        - subnet: 172.31.253.0/29
```

#### Port Mapping
```yaml
ports:
  - "80:80"          # Nginx gateway (plain HTTP, LAN)
  - "443:443"        # Nginx gateway (TLS, selene.renman.wtf)
  - "6002:6002"      # Agent web interface
  - "8000:8000"      # LLM API (optional external access)
```

### Volume Configuration

Compose declares `postgres_data` for PostgreSQL and `github_repo_clone`
for the tool's independent checkout. Both agent services bind
`./services/agent/` at `/app`. Restart the affected process after Python
changes. The dashboard is built into the image at `/srv/agent-static`.
vLLM reads both model snapshots under `~/.cache/huggingface`.

## Environment Profiles

Compose reads `.env` for interpolation and multiple services explicitly
load that filename through `env_file`. Selecting another interpolation
file alone can leave containers using the original values. Use a separate
checkout and isolated data for testing. Keep `COMPOSE_PROFILES` and
`TTS_PROVIDER` aligned and recreate affected containers after edits.

## Configuration Validation

### Validation Commands
```bash
# Validate Docker Compose configuration
docker compose config --quiet

# Test database connection
docker compose exec postgres psql -U havencore -d havencore -c "SELECT 1;"

# Test GPU access
docker compose exec vllm nvidia-smi

# Check the gateway and model separately
curl -fsS http://localhost/health
curl -fsS http://localhost:8000/v1/models
```

### Common Configuration Issues

#### GPU Not Available
```bash
# Check NVIDIA drivers
nvidia-smi

# Check Docker GPU support
docker run --rm --gpus all nvidia/cuda:11.0.3-base-ubuntu20.04 nvidia-smi

# Install NVIDIA Container Toolkit if needed
```

#### Network Connectivity Issues
```bash
# Check internal service connectivity
docker compose exec agent curl http://postgres:5432
docker compose exec agent curl http://text-to-speech:6005/health

# Check external API connectivity
docker compose exec agent curl https://api.weatherapi.com
```

#### Model Download Failures
```bash
# Pre-download both snapshots for offline inference.
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c

# Check disk space
df -h
```

## Security Configuration

### API Security

The dashboard, including [Permissions](companion-pairing.md#dashboard-permissions),
has no login. `LLM_API_KEY` configures model requests. It does not restrict
dashboard access. See [authentication](api-reference.md#authentication)
for device, image job and MCP credentials.

### Network Security

Restrict access to nginx and direct host ports. Binding the gateway alone
to loopback still leaves other published ports accessible. Keep the
private `api_proxy` network limited to nginx and the agent.

### Secret Management

Use distinct values for the `MCP_TOKEN_*` variables. Protect `.env`,
TLS files and backups. The supplied services read environment variables.
Mounting Docker secrets would require adapting how the services read them.

## Backup and Recovery Configuration

### Database Backup
```bash
# One-time dump using the example database and user
docker compose exec -T postgres pg_dump -U havencore havencore > backup.sql

# Scheduled backup script
#!/bin/bash
docker compose exec -T postgres pg_dump -U havencore havencore | gzip > "backup_$(date +%Y%m%d_%H%M%S).sql.gz"
```

### Configuration Backup
```bash
# Backup essential configurations
tar -czf havencore_config_backup.tar.gz .env compose.yaml services/nginx/nginx.conf
```

---

**Next Steps**:
- [API Reference](api-reference.md) - Complete API documentation
- [Troubleshooting](troubleshooting.md) - Common configuration issues
- [Home Assistant Integration](integrations/home-assistant.md) - Smart home setup
