# vLLM

HavenCore runs `meta-models/Muse-Glimmer-1.5-30B` with DFlash at low
reasoning effort. Chat, tool use, vision, autonomy and Enhance share
one 262,144-token vLLM server on GPUs 0–3. GPU 4 stays available for
other services. The model ID is the same for discovery and completions.

| Check | Command |
|---|---|
| Health | `curl -fsS http://localhost:8000/health` |
| Model | `curl -fsS http://localhost:8000/v1/models` |
| Draft activity | `curl -fsS http://localhost:8000/metrics \| grep spec_decode` |

[Cache both pinned snapshots](../../docs/services/vllm/README.md#downloading-the-weights)
before starting the offline service. The image digest and arguments live
in `compose.yaml`. The [Qwen fallback](../../docs/services/vllm/README.md#rollback)
requires an explicit Compose override.

## More

- Deep dive: [../../docs/services/vllm/README.md](../../docs/services/vllm/README.md)
- Troubleshooting CUDA OOM / slow first load:
  [../../docs/troubleshooting.md](../../docs/troubleshooting.md#gpu-and-model-loading-issues)
- Swapping to a smaller model or to llama.cpp: see compose.yaml
  (the `llamacpp` service is present as a commented-out alternative).

This directory contains runtime bits (`app/` templates), not a build
context — the image is pulled from upstream.
