# vLLM Backend

HavenCore uses `meta-models/Muse-Glimmer-1.5-30B` for chat, tools, autonomy,
vision and Enhance. One server keeps Muse and its BF16 DFlash assistant
loaded together. The assistant proposes tokens and Muse verifies them.
Only Muse appears in the model list. Image rendering still uses Qwen-Image
2.1 in ComfyUI.

## Configuration

[Compose](../../../compose.yaml) pins the vLLM image by digest and loads
both snapshots from the local Hugging Face cache. The model ID exposed
by `--served-model-name` is the actual repository name. The client can
discover it with `GET /v1/models`. The agent accepts a legacy client ID
but returns the detected ID on completions and streaming chunks. Direct
vLLM clients on port 8000 must send the real ID.

### Downloading the weights

Allow about 61 GiB for both snapshots on this host. Download them with
access to the model repositories before starting the offline service.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c
docker compose up -d --no-deps --wait vllm
curl -fsS http://localhost:8000/v1/models
```

The service mounts `~/.cache/huggingface` and uses full snapshot paths.
It runs with `HF_HUB_OFFLINE=1` and `init: true`. The health check uses
`/health`. Allow about five minutes for a cold start.

### GPU layout and sizing

Muse and the assistant use tensor parallelism across GPUs 0–3. Leave GPU 4
for [helper services and image generation](../../configuration.md#gpu-settings).
The separate vision profile stays off. The server reserves 90% of each
card, allows four active sequences and limits a request to 262,144 tokens.
After a context change restart the agent to refresh its cached limit.

| Measured on four 24 GiB RTX 3090s | Value |
|---|---:|
| Weights including the assistant per GPU | 16.50 GiB |
| KV cache per GPU | 2.83 GiB |
| Pooled capacity across all requests | 310,960 tokens |
| DFlash draft limit per step | 15 tokens |

A request can include two images and one video of up to 128 sampled
frames. See [video frames](#video-frames), [video sampling and timing](glimmer-trial.md#how-much-video-fits-in-32-frames)
and [the reasoning comparison](reasoning-comparison.md).

### Video frames

The model samples video at 2 frames per second and spends at most 256
tokens on each pair of frames, about 129 tokens per frame with the
timestamps. Two flags limit it:

- `--limit-mm-per-prompt` `video.num_frames` (32) sizes the startup
  memory test, which runs four videos through the vision encoder at
  once. At 64 the test left 1.04 GiB of KV memory per card and the
  server refused to start, because the 262,144-token window needs
  1.82 GiB. At 32 it leaves 2.83 GiB.
- `--media-io-kwargs` `video.num_frames` (128) caps how many frames a
  request decodes. A clip of up to 64 seconds is seen at the full 2
  frames per second, and a longer one is sampled evenly.

Measured on 2026-12-27 with a real 158-second back yard event, shrunk to
1280 x 480 at 4 frames per second, asking for a timed description of 500
tokens:

| Frames | Prompt tokens | Seconds | Peak memory per card |
|---:|---:|---:|---:|
| 32 | 3,119 | 28.8 | 20.7 GiB |
| 64 | 6,063 | 51.0 | 21.2 GiB |
| 128 | 11,951 | 119.4 | 22.1 GiB |
| 256 | 23,727 | 181.0 | 22.9 GiB |
| 320 | | failed | out of memory, the server restarted |

The answers were cut at 500 tokens and only their openings were compared.
Those agreed on the order of events at 32 to 256 frames.

At the 128-frame setting, with answers of 60 tokens:

| Request | Prompt tokens | Seconds | Peak memory per card |
|---|---:|---:|---:|
| 60 s clip at its full 3840 x 1080 | 15,303 | 126.0 | 22.4 GiB |
| 158 s clip at its full 3840 x 1440 | 15,663 | 147.3 | 23.0 GiB |
| Four videos at once, two of them full size | 8,715 to 15,663 | 136 | 22.0 GiB |

A card has 23.6 GiB, so the largest clip leaves about 0.6 GiB. A short
chat question sent 15 seconds into a 128-frame video waited 74 seconds:
chat stalls while a long video loads. Send the shortest clip that covers
the question. A shrunk copy is faster but carries less detail (11,951
tokens against 15,663 for the same clip).

`VLLM_MAX_MEDIA_REQUEST_DECODE_BYTES` is raised to 2.5 GB. The default of
716 MB refuses 128 frames of a full-size recording, which decode to 2.1
GB of system memory.

### Thinking level

The server sets `reasoning_effort` to `low` through
`--default-chat-template-kwargs`. All HavenCore requests inherit it.
Keep `VISION_CHAT_TEMPLATE_KWARGS` empty. Point both base URLs at the
same local endpoint on port 8000. Set `LLM_MODEL_FALLBACK` and
`VISION_SERVED_NAME` to `meta-models/Muse-Glimmer-1.5-30B`. Recreate
`agent` and `mcp-tools` after changing their environment.

### Chat prefix warmup

The [scheduled warmup](../agent/autonomy/README.md#agenda-kinds) and fresh
chat sessions call `orchestrator.build_system_prompt()`. Both include
approved L4 memories, the current phase, Chatterbox-only voice guidance
and avatar instructions for either TTS engine. Muse renders the tool
definitions **after** these instructions. A missing addendum prevents
reuse of all the tool definitions that follow it. Keep the shared tool
list in discovery order. History, per-turn retrieval and the timestamped
user message follow the tools and can differ from the warmup ping.

Muse also puts the current date near the start of the prompt. A new day,
changed instructions or tool order, or cache eviction can require another
prefill. An existing session can retain an earlier L4 snapshot.

To verify reuse, compare the rendered prompt token IDs and check deltas
of `vllm:prefix_cache_hits_total` and `vllm:prefix_cache_queries_total`
on `/metrics`. These counters cover the whole server. Check that each
sample covers one request and that the query delta matches its prompt
length. The OpenAI-compatible `cached_tokens` field can be empty on a hit.

On 2026-12-24, one-token probes with 69 tools, learning mode and Kokoro
shared 14,675 tokens, up from 957. Using a fresh `cache_salt` for the
pair isolated the test from existing cache entries. Warmup took 20.256 s
with zero hits. The first synthetic chat took 0.238 s with 14,592 of
14,712 tokens cached. These timings cover the local model request only.

### Session history pre-warm

The warmup ping covers the instructions and tools, not a conversation.
On these cards Muse reads uncached prompt at about 500 to 600 tokens a
second, so a resumed session pays for its whole history on the first
turn. On 2026-12-27 a phone resumed a 24-message session and waited
6.1 s for a greeting, about 3,100 uncached tokens. Synthetic probes on
a warm 15k prefix gave 1.0 s to the first token with 430 new tokens,
3.1 s with 1,700 and 5.9 s with 3,400. Generation took under a second
each time.

When a `/ws/chat` client binds with a `{"type":"session"}` frame, the
pool therefore sends that session's history with a one-token `ping`
(`SessionOrchestratorPool.schedule_prewarm`, `AgentOrchestrator.prewarm`).
It runs in the background under the session lock. A message that arrives
first waits for it and then finds the cache warm, which costs no more
than reading the history itself. A session with no history is skipped,
and a failure or a 120 second timeout is only logged, as `[prewarm]`.
`/api/chat` and a WebSocket whose first frame is a message are not
pre-warmed.

### Parsers and chat-template quirks

The server uses `muse_glimmer` for tool calls and reasoning. Reasoning
counts toward the completion limit. The agent keeps it separate from
spoken content and preserves the field for subsequent tool iterations.

The pinned parser can [skip JSON constraints](glimmer-trial.md#why-enhance-failed).
Enhance requests ordinary text with a JSON example and validates the
result locally. The agent retries an invalid completion once with the
same model, inside the original 45-second deadline. See the
[preview contract](../../api-reference.md#image-options-and-prompt-enhancement).

On 2026-12-21 the first preview checks passed 11/12. Muse wrapped
French quotation marks inside another pair of quotes, changing the
lettering. The final implementation normalizes the outer delimiters in
the model input and validates against the original. Eight synthetic briefs
ran twice each. Fourteen previews passed immediately, two passed on the
retry at 10.15 and 10.43 seconds. Both French examples passed immediately.
These samples do not guarantee that future previews will succeed.

### Rollback

[compose.qwen.yaml](../../../compose.qwen.yaml) is a manual override
for the previous Qwen3.8-27B image, medium reasoning and vision settings.
It keeps the same port and context limit and advertises `Qwen/Qwen3.8-27B`.
Keep the [previous image and offline cache](glimmer-trial.md#recovery).
For Qwen, `~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/refs/main`
must identify the cached revision because the backend uses a repo ID.

To roll back a running stack, run the commands below from the repository
root. Run only the first two commands if only vLLM is running.
Reload a running nginx so it resolves the recreated vLLM container.

```bash
docker compose -f compose.yaml -f compose.qwen.yaml up -d --no-deps --wait vllm
curl -fsS http://localhost:8000/v1/models
docker compose -f compose.yaml -f compose.qwen.yaml up -d --no-deps --wait mcp-tools
docker compose -f compose.yaml -f compose.qwen.yaml up -d --no-deps --wait agent
docker compose exec -T nginx nginx -s reload
```

Use both files on subsequent Compose operations while testing Qwen.
Omit the override on each command to restore Muse. Neither configuration
switches models automatically. The older alternatives below are historical.

#### Qwen3.8-Flash-Next (W4A16)

`VnimanieAI/Qwen3.8-Flash-Next-W4A16` on the
`qwen38-flash-next-x86_64-cu130` vendor digest
(`sha256:0aea30240f3e3d9ffae8526643950e170eb5fa07fc427016a9dd90892afa2aa3`)
— the vLLM dev build with `qwen4_exp` support, including the PLE
n-gram-table CPU offload. It is an INT4 quant (compressed-tensors,
W4A16, group size 128) of a **MoE** model: 512 experts / 10 active, a
~125B backbone plus 51B of "PLE" n-gram lookup tables, 168 GB on disk
(`hf download VnimanieAI/Qwen3.8-Flash-Next-W4A16`, ~180 GB) and
~18.2 GiB of GPU-resident weights per card at `-tp 4`. It is multimodal
too, using the same parsers and vision limits as Qwen3.8-27B.

It is faster (~84 tok/s decode on a short prompt, ~92 tok/s at 31k
context, prefill ~1.7k tok/s, warm TTFT ~0.3 s) but was dropped as the
default for answer quality: the quant is uncalibrated RTN with INT4
attention, and it made false "this word is misspelled" claims and was
unreliable in longer agent loops.

Flags that differed from Qwen3.8-27B at the time of the trial

```
--model VnimanieAI/Qwen3.8-Flash-Next-W4A16
--enable-expert-parallel
--max-model-len 98304
--max-num-seqs 64
--gpu-memory-utilization 0.94
--compilation-config '{"mode": 0, "cudagraph_mode": "FULL_DECODE_ONLY"}'
--trust-remote-code
```

- `--enable-expert-parallel` is **mandatory**: `moe_intermediate_size`
  is 640, which does not divide into 128-wide quant groups under plain
  tensor parallelism.
- `--compilation-config` mode 0 — inductor compile of this architecture
  hangs on Ampere, so compilation is off, but decode CUDA graphs are
  kept (they do not need inductor).
- `--max-model-len 98304` / `--max-num-seqs 64` — 4× 24 GB fits weights
  plus ~98k of context *or* weights plus the MTP draft head, not both,
  so MTP stays off. fp8 KV cache is rejected by the model ("QSA requires
  a BF16 main KV cache").
- `--gpu-memory-utilization 0.94` — KV cost is ~14.7 KB/token/GPU and
  does **not** shrink with tensor parallelism (the model has 2 KV heads,
  which replicate once there is less than one head per rank), so a
  single 98k request needs 1.24 GiB of KV per GPU. 0.92 left only
  1.06 GiB; 0.94 measured 121,048 tokens of KV (1.23x concurrency at
  98k) at ~22.6 GB per card. Every step below 0.94 comes straight out of
  KV.
- `--trust-remote-code` — required for the `qwen4_exp` architecture.

Service settings that must be added back, all load-bearing on this
host:

- `VLLM_PLE_CPU_OFFLOAD=1` keeps the ~102 GB BF16 PLE tables in host RAM
  instead of VRAM. Needs at least 110 GB of free host RAM (this host has
  251 GB).
- `VLLM_USE_V2_MODEL_RUNNER=0` — with the default v2 model runner every
  boot deadlocked right after CUDA-graph capture (all TP workers at 100%
  CPU, GPUs idle; with `torch.compile` disabled it surfaced as
  `queue.Full` in `PleOffloadConnector._launch`). The v2 runner stages
  PLE inputs from CUDA tensors through a device-to-host copy that waits
  on an event recorded on the model stream, and that handoff races here.
  The v1 runner feeds the offload worker from its CPU input mirrors and
  boots cleanly. `CUDA_LAUNCH_BLOCKING=1` also cures it, but at ~40% of
  the decode speed.
- `TORCH_COMPILE_DISABLE=1` — the TP>1 vocab-masking helper is
  `torch.compile`-decorated regardless of `--compilation-config`, and
  its inductor kernel load hung. Disabling dynamo globally is what
  actually keeps `torch.compile` out of the way.
- `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
- `cap_add: SYS_PTRACE` + `security_opt: seccomp=unconfined` — the PLE
  offload worker hands GPU buffers between processes with the
  `pidfd_getfd` syscall, which Docker's default seccomp profile blocks.

Cold start is ~5 min (~90 s model load + ~60 s PLE table load). The
agent caches `max_model_len`, so restart it after the swap.

#### GLM-4.5-Air

vLLM v0.19.0
(`sha256:d9a5c1c1614c959fde8d2a4d68449db184572528a6055afdd0caf1e66fb51504`)
serving `QuantTrio/GLM-4.5-Air-AWQ-FP16Mix` (MoE, ~106B total / ~12B
active) with `--enable-expert-parallel --max-model-len 46080
--max-num-seqs 2 --gpu-memory-utilization 0.79 --tool-call-parser glm45
--reasoning-parser glm45 --trust-remote-code`. It is text-only as
configured, so vision has to move back to the shelved
[vllm-vision](../vllm-vision/README.md) service.

## Authentication

The endpoint currently runs **open** — `--api-key` is deliberately
absent from the command while a client app that mishandles auth is in
use. To enforce the key, add `--api-key ${LLM_API_KEY:-changeme}` to the
command block (interpolated from `.env`, so it stays in lockstep with
the bearer token the agent sends) and recreate the container; clients
then must send `Authorization: Bearer <key>` on every `/v1/*` call.
`/health` stays open in both states, which is why the container
healthcheck and the agent's probes are auth-proof either way.

## Command-line options

| Parameter | Description | Default |
|-----------|-------------|---------|
| `--model` | HuggingFace model path | Required |
| `--gpu-memory-utilization` | GPU memory usage (0.0-1.0) | 0.9 |
| `--max-model-len` | Maximum sequence length | 4096 |
| `--dtype` | Data type (auto, float16, bfloat16) | auto |
| `--tensor-parallel-size` | Number of GPUs | 1 |
| `--api-key` | API authentication key | None |

## Supported models

- **Full precision** — unquantized models (current default; high VRAM)
- **compressed-tensors / W4A16** — INT4 weight-only quants
- **AWQ quantized** — optimized inference models
- **GPTQ** — alternative quantization format

Popular model options:

```yaml
# Default with a separate DFlash assistant and low reasoning effort
"meta-models/Muse-Glimmer-1.5-30B"

# Manual rollback, unquantized BF16, multimodal
"Qwen/Qwen3.8-27B"

# Prior default — MoE (512 experts / 10 active), INT4 W4A16, -tp 4 +
# --enable-expert-parallel; PLE tables offloaded to host RAM (same
# qwen3 / qwen3_coder parsers; faster, lower answer quality)
"VnimanieAI/Qwen3.8-Flash-Next-W4A16"

# Earlier default — MoE reasoning model (~106B total / ~12B active); needs
# --enable-expert-parallel, --trust-remote-code and the glm45 parsers
"QuantTrio/GLM-4.5-Air-AWQ-FP16Mix"

# Smaller non-reasoning alternatives (drop --reasoning-parser / --tool-call-parser)
"Qwen/Qwen2.5-72B-Instruct-AWQ"        # 2× 24 GB via -tp 2
"Qwen/Qwen2.5-14B-Instruct-AWQ"
"microsoft/Phi-3-medium-4k-instruct"
```

## Performance tuning

```yaml
# Multi-GPU setup
command: [
  "--model", "your-model",
  "--tensor-parallel-size", "2",  # Use 2 GPUs
  "--gpu-memory-utilization", "0.8"
]

# Memory optimization
command: [
  "--model", "your-model",
  "--max-model-len", "16384",    # Reduce context length
  "--gpu-memory-utilization", "0.7"
]
```

## API endpoints

- `GET /v1/models` — list available models
- `POST /v1/chat/completions` — chat API
- `POST /v1/completions` — text completion
- `GET /health` — service health

## Monitoring

```bash
# Check model loading
docker compose logs -f vllm

# Test API directly (source .env first, or paste the key)
curl -H "Authorization: Bearer ${LLM_API_KEY}" http://localhost:8000/v1/models

# Monitor GPU usage
nvidia-smi -l 1

# Check memory usage
docker compose exec vllm nvidia-smi
```
