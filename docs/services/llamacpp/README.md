# LlamaCPP Backend

Alternative LLM backend using llama.cpp with GGUF models. The commented example in `compose.yaml` uses multiple CUDA devices. The current deployment runs [vLLM](../vllm/README.md).

## Purpose

- Configurable CPU and GPU offload
- Lower memory requirements
- GGUF model support
- Alternative to [vLLM](../vllm/README.md)

## Configuration

Treat the commented stanza as a starting point. It shares port 8000
with vLLM. Update the static `vllm_service` upstream in nginx or provide
the matching network alias, check model IDs and configure a compatible
vision endpoint. Validate tool calls and Enhance after switching.
The example reads GGUF weights from `./services/llamacpp/models`.

```yaml
llamacpp:
  image: ghcr.io/ggml-org/llama.cpp:server-cuda-backup-20250816
  volumes:
    - ./services/llamacpp/models:/models
  ports:
    - "8000:8000"
  command: >
    -m /models/Qwen2.5-72B-Instruct-Q6_K/Qwen2.5-72B-Instruct-Q6_K-00001-of-00002.gguf
    -dev CUDA0,CUDA1,CUDA2
    --alias Qwen2.5-72B-Instruct-Q6_K
    -md /models/Qwen2.5-7B-Instruct-Q6_K_L.gguf
    -devd CUDA3
    --draft-max 64
    --batch-size 2048
    --ubatch-size 512
    -fa
    -sm layer
```

`--alias Qwen2.5-72B-Instruct-Q6_K` is the llama.cpp-server equivalent of vLLM's
`--served-model-name`. Match the identifier to the loaded GGUF.

## Model format

Uses GGUF files under `./services/llamacpp/models/`. Example download:

```bash
huggingface-cli download Qwen/Qwen2.5-72B-Instruct-GGUF \
  Qwen2.5-72B-Instruct-Q6_K-00001-of-00002.gguf \
  --local-dir ./services/llamacpp/models/Qwen2.5-72B-Instruct-Q6_K/
```

## When to use LlamaCPP

- **Limited GPU memory** — less than 8 GB VRAM
- **CPU inference** — no GPU available
- **GGUF models** — specific model-format requirements
- **Resource constraints** — lower memory usage needed
