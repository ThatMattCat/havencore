# Muse Glimmer 1.5 30B trial

The [trial runner](../../../scripts/vllm-trial/run.py) starts one disposable
vLLM server at a time on GPUs 0–3. It never changes Compose or the production
model weights. GPU 4 stays available for helpers and Qwen-Image.

**Keep Qwen3.8-27B as the default.** Muse with DFlash at 262k is the
strongest voice candidate. It answered three short questions in a
median 0.83 s. Qwen handled vision faster and passed both original
Enhance cases. Muse failed the [schema control](#why-enhance-failed).
Keep the production prompt and validators until a fixed parser passes
the control and a wider set of previews. No deployment, installation,
device operation or notification was performed.

For a separate comparison of general reasoning, home automation and
simulated device actions, see [Qwen and Muse on 30 scenarios](reasoning-comparison.md).

## Hardware trial on 2026-12-21 UTC

The stack was stopped. All five 24 GiB RTX 3090s were idle on driver
580.196.07. The agent's provider, orchestrator, prompt configuration,
vision clients and Enhance source matched the checkout. SHA-256 checks
matched the local cache blob IDs for all 12 Glimmer and 18 Qwen shards
and the Glimmer assistant weights.

Glimmer ran on vLLM `0.36.0rc1.dev265+g07131eeac.cu130`. Both models
use BF16, tensor parallelism across four GPUs, a 0.90 GPU memory budget,
four sequence slots and the `gpt-3.5-turbo` alias. The initial comparison
uses medium reasoning and Glimmer's native generation config without a drafter.

The initial Glimmer load used 14.54 GiB per card. Profiling the default
600 frames took nearly seven minutes. The memory estimate for the KV cache
was negative by 1.79 GiB per card and the engine exited before inference.
The retry caps both `--limit-mm-per-prompt` video profiling and
`--media-io-kwargs` video loading at 32 frames. A CPU check of the pinned
vLLM processor found that setting only `num_frames` in
`--mm-processor-kwargs` still profiled 600 frames. The two explicit limits
keep image pairs and one video available. Long clips may lose brief events.

### How much video fits in 32 frames?

At the loader's target of 2 samples per second, 32 samples cover 16
seconds. The loader spreads the samples across longer clips. In the
synthetic 30 fps MP4s, it included both the first and last frames.
The spacing below is approximate because the samples land on source frames.

| Clip duration | Frames selected | Mean gap |
|---|---:|---:|
| 4 s | 8 | 0.57 s |
| 16 s | 32 | 0.52 s |
| 30 s | 32 | 0.97 s |
| 60 s | 32 | 1.93 s |
| 120 s | 32 | 3.87 s |

Only the four-second color-order fixture went through model inference.
The longer clips tested sampling alone. Trim to the relevant interval
when brief events matter.

### Results

With the frame limit, Glimmer profiled video in 87 seconds. vLLM reported
4.83 GiB available for KV per card and an estimated pool of 699,847 tokens
at a 262,144-token sequence limit. A short request queued during a full
prefill timed out after 240 seconds. Cache capacity alone does not ensure
responsive chat.

The first automatic Qwen recovery after the failed boot was healthy in
323.8 seconds. It passed the 13 timed functional checks and a full window
in 454.40 seconds. One separate warmup failed the combined correctness,
length and ASCII check. Later runs report those failures separately.

| Isolated measurement | Qwen recovery after failed startup | Glimmer at medium effort |
|---|---:|---:|
| Seconds to healthy | 323.8 | 246.8 |
| Three short questions, seconds | 1.69, 1.16, 1.01 | 3.94, no direct answer at 5.62, 4.25 |
| Correct tool selections | 5/5 | 5/5 |
| Two calls and a final answer | 7.14 s | 8.11 s |
| Two-image comparison | 0.75 s | 8.46 s |
| Video order | 1.04 s | 12.57 s |
| Enhance, single and repeated lettering | 4.88 s, 4.82 s | 26.84 s, 28.23 s |
| Full 262,144-token request | 454.40 s | 453.39 s |

These are single samples, including any first-use costs. The initial
vision prompts allowed explanations and the checker rejected a correct
pair repeated in prose. Both models were scored with the clarified
two-word format. The [Glimmer template](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa/chat_template.jinja)
accepts reasoning levels and ignores the `enable_thinking=false` that
HavenCore uses for vision and Enhance.

### Low reasoning and speculative decoding

The [BF16 Muse assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant)
drafted up to 15 tokens per step using `dflash` with
`draft_tensor_parallel_size=4`. Muse Glimmer verified the drafts.
Qwen3.8-27B ran separately as the baseline and recovery model. Both
servers expose the same alias. Check the root in `/v1/models` to tell
them apart.

| Isolated measurement | Qwen after medium Muse | Plain Muse low | DFlash low, auto | DFlash low, fixed |
|---|---:|---:|---:|---:|
| Seconds to healthy | 323.9 | 252.0 | 287.8 | 288.0 |
| Reported context limit | 262,144 | 524,288 | 316,672 | 262,144 |
| Three short questions, seconds | 1.68, 1.63, 1.18 | 1.11, 1.40, 1.05 | 0.82, 1.02, 0.73 | 0.86, 0.83, 0.73 |
| Correct tool selections | 5/5 | 5/5 | 5/5 | 5/5 |
| Two calls and a final answer | 7.13 s | 7.87 s | 2.53 s | 2.83 s |
| Two-image comparison | 0.75 s | 3.22 s | 1.63 s | 1.72 s |
| Video order | 1.03 s | 8.55 s | 6.88 s | 6.27 s |
| Enhance, single and repeated lettering | 5.04 s, 5.00 s | rejected at 9.89 s, 8.97 s | rejected at 6.04 s, 4.44 s | rejected at 7.03 s, 6.02 s |
| Prose, completion tokens/s | 44.3 | 40.9 | 99.7 | 61.8 median |
| Counting, completion tokens/s | 44.5 | 41.0 | 257.2 | 244.1 median |

The generation tests request exactly 256 completion tokens and include
prompt processing. The drafter improved throughput by 2.44× on prose
and 6.27× on the predictable list. Across the whole first DFlash run,
Muse accepted 2,471 of 10,065 proposed tokens (24.6%). The median time
to complete a short voice answer dropped from 1.11 to 0.82 seconds.
These are small samples with different window sizes. Only the long
window used a custom prefill scheduling threshold. They do not predict
latency under sustained concurrent use.

The second Qwen recovery passed all 13 timed functional checks. Its
separate warmup included a non-ASCII character. On six extra repeats
of the second voice question, plain Muse answered directly 3/3 times
at low effort and 2/3 times at medium, requesting a tool once. Muse
with DFlash answered directly 3/3 times at each level. No tools ran.

Fixed-window DFlash requested an unexpected tool during warmup. On the
extra repeats it answered directly 3/3 times at low effort and 2/3 at
medium, requesting a tool once. It accepted 9,926 of 44,850 draft tokens
(22.1%) through the capacity test. Including follow-up probes, the total
was 16,575 of 79,305 (20.9%). Prose rates were 58.1, 67.6 and 61.8
tokens/s, and counting rates were 268.3, 244.1 and 243.1. The medians
were 1.51× and 5.95× plain Muse. Treat 99.7 as a single result on auto.

### Why Enhance failed

The dashboard and phone submit a brief and aspect ratio for a preview.
The [agent](../../../services/agent/selene_agent/api/image_enhance.py)
sends a system instruction and the JSON-encoded brief directly to local
vLLM. No chat, memories or tools enter that request. Verified the actual
request fields, including the repeated quotes and ratio, and matched
the source to the test image. The agent requires a complete JSON object
with one string field, then checks length and exact lettering in order.

Plain Muse at low effort often wrote the description without the JSON
object. In two instrumented failures the responses ended normally,
contained 140 and 137 words and retained the red kite and lettering.
Neither contained an opening brace. A brief without lettering also
failed. The initial automatic DFlash run logged two validation failures
without the specific error codes. Failed timings measure time to rejection.

Two checks explain why requesting a schema did not guarantee JSON.

- **Prompt rendering.** On the repeated-lettering brief the pinned
  server's `/tokenize` returned identical 389-token sequences for the
  current request, a strict top-level schema and no format field. Passing
  the same schema through `chat_template_kwargs.response_format` as well
  rendered 466 tokens. Dropping `enable_thinking=false` changed nothing.
  Explicit medium effort changed the tokens as expected.
- **Constrained decoding.** vLLM waits for a reasoning-end signal to
  activate its grammar. A CPU test with the pinned tokenizer and
  `MuseGlimmerReasoningParser` found that both direct and post-reasoning
  user answers left the signal false. A tool header set it true.
  [vLLM issue 75779](https://github.com/vllm-project/vllm/issues/75779)
  describes the same failure. The [proposed fix](https://github.com/vllm-project/vllm/pull/75803)
  was open on the trial date. Recheck a build containing a verified fix
  before relying on schema enforcement.

The image, native generation config, parsers and draft settings follow
the [serving recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B).
The four-GPU layout, sequence limits and video cap fit this host. Enhance
requests temperature 0.5. Both original briefs failed with
[native sampling](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B)
(temperature 1, top-p 0.95, top-k 64) and again at temperature zero.
Plain Muse reproduced the failure with speculation disabled.

The extended plain-Muse checks added an unlettered poster and a brief
with non-English lettering, punctuation and repeated spaces. The current
prompt and a rewrite with explicit JSON escaping each passed one of
the four. Both original briefs failed with a strict schema alone and
with the schema also sent to the template. Adding an example object
to the original system prompt passed 9/10 over repeated checks of these
four briefs. A separate example in the user message passed 2/2. These
small samples show that wording helps but can still fail. Keep the
validator and original draft intact.

The fixed-window DFlash tests used the same four briefs. A separate
one-word question asked for a JSON object only through the API's
strict schema. Muse returned no object even without any Enhance prompt.

| DFlash setting | Valid previews | Result |
|---|---:|---|
| Original prompt and `json_object` | 0/4 | All four omitted the object |
| Strict schema only | 1/2 | Repeated lettering case failed |
| Strict schema also sent to template | 0/2 | Both omitted the object |
| Clearer instructions and escaping | 1/4 | Only repeated lettering passed |
| Original request with medium reasoning | 4/4 | 8.51, 10.59, 9.71 and 6.99 s |
| Text mode, original prompt | 1/4 | Only single lettering passed |
| Format example and `json_object` | 6/8 | Median 4.80 s for valid previews |
| Format example in text mode | 7/8 | Median 5.04 s for valid previews |

The example passed an initial 4/4 with `json_object`. The last two rows
are a separate paired comparison with the same example in both arms.
Each brief ran twice per arm in opposite orders. Text mode removed only
`response_format`. The second non-English example failed in both arms,
and repeated lettering failed once with JSON mode. One additional pass
does not establish a reliable difference. These were independent samples
with temperature 0.5. No failed response was repaired or accepted.

### Memory and context

The window limits one request, including its output. The key/value (KV)
cache holds attention state across all active requests, including image
and video tokens. Four sequence slots share that cache. vLLM estimates
the capacity at startup for each configuration.

| Muse configuration | Model GiB/GPU | Available KV GiB/GPU | Estimated pooled tokens | Window per request |
|---|---:|---:|---:|---:|
| Plain medium | 14.54 | 4.83 | 699,847 | 262,144 |
| Plain low | 14.54 | 4.83 | 723,854 | 524,288 |
| DFlash low, automatic | 16.50 | 2.83 | 316,788 | 316,672 |
| DFlash low, fixed | 16.50 | 2.83 | 310,960 | 262,144 |

Spare memory can fund speculation by loading the assistant alongside Muse
at startup. DFlash added about 1.96 GiB of model memory per GPU and also
needs cache for its own work. A smaller window alone does not enable it.
The automatic DFlash setting left almost no headroom for another request
at the limit. Only short probes ran at that setting. The fixed 262k setting
left about 49k estimated tokens beyond one full request. The pinned Muse
text config lists 1,048,576 positions, beyond even the plain model's
measured cache budget on this host.

Fixed-window DFlash completed 262,143 input tokens plus one output token
in 455.78 seconds. The gain on short answers did not extend to this long
prompt, where most of the work was reading the input.

Plain Muse processed 524,287 input tokens and generated one token in
983.44 seconds (16 min 23 s). A voice question sent 20 seconds into
prefill passed in 19.67 seconds with no preemptions. The earlier client
reported 19.33 seconds but lost the final verdict when its driver exited.
Server counters confirmed the long request finished. Repeated the check
with different token IDs on the same isolated server, then removed it.
The overlap was still far slower than a standalone voice turn. The
262k and 524k runs changed both effort and scheduling, so they cannot
isolate the effect of the prefill threshold.

The pinned vLLM build allows a draft tensor parallel size of one or the
target parallel size. There is no separate GPU 4 placement in this setup.
The [previous image-generation measurement](../../havencore-project.md#image-generation)
reached 24,097 of 24,576 MiB on GPU 4, leaving 479 MiB. The BF16 assistant
weights alone are about 5.5 GB. No live coexistence test was attempted.

## Reproduce the comparison

Run from the server checkout with Docker, Compose, NVIDIA Container Toolkit,
Python 3.10+ and idle GPUs 0–3. The runner checks for both local vLLM
images, the agent image `agent:enhance-e07d360079e9` and both snapshots
under `~/.cache/huggingface/hub`. Keep the recovery assets below.

The [vLLM recipe](https://recipes.vllm.ai/meta-models/Muse-Glimmer-1.5-30B)
specifies the `muse-glimmer-15` image and `muse_glimmer` for both parsers.
The [BF16 checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/tree/4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa)
has 12 weight shards. Fetch the pinned assets once if absent.

```bash
docker pull vllm/vllm-openai@sha256:fe4b7680937b391c393e30c72324cb7cf16e1c2e8955d1989d52c5aee1aaa92f
hf download meta-models/Muse-Glimmer-1.5-30B --revision 4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa --max-workers 4
python3 -m unittest discover -s scripts/vllm-trial
python3 scripts/vllm-trial/run.py check
python3 scripts/vllm-trial/run.py trial --capacity
python3 scripts/vllm-trial/run.py trial --glimmer-context 524288 --glimmer-effort low --capacity
```

For speculative decoding, also cache the pinned assistant. The first command
after the download checks the files without loading a model.

```bash
hf download meta-models/Muse-Glimmer-1.5-30B-assistant --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c
python3 scripts/vllm-trial/run.py check --dflash
python3 scripts/vllm-trial/run.py trial --dflash --glimmer-effort low
python3 scripts/vllm-trial/run.py trial --dflash --glimmer-effort low --glimmer-context 262144 --capacity
```

The server uses read-only mounts of the required model directories, offline
mode, a private shared-memory segment and Docker's `none` network. The
[probe](../../../scripts/vllm-trial/probe.py) runs in the agent image
sharing only that network namespace. There are no published ports,
production environment files, agent lifespan, databases or MCP connections.
The runner reports startup memory estimates, case names, pass/fail and
elapsed times. A failed case makes the command exit unsuccessfully even
if recovery passes.

The probes use the operating prompt without memories, a fixed UTC timestamp,
the 69 saved tool schemas and the agent's vLLM provider. Tool requests are
decoded and checked locally. The two-step lamp case feeds canned results
back by call ID and checks the final answer. No tools execute. Voice timing
covers complete nonstreaming replies after one warmup. It excludes STT,
TTS and device transport. Two solid-color PNGs exercise the comparison
client. A four-second synthetic MP4 exercises the video upload handler.
Two Enhance previews use the actual rewrite and validation path, including
repeated lettering. They never render an image. The Muse diagnostics
compare schema delivery, clearer wording, a format example, ordinary
text mode and a per-request medium reasoning override. They leave the
agent's 45-second timeout, 1,200-token limit and validators in place. Both models also
get a separate control request where only the API schema specifies JSON.

With `--capacity`, the first server also receives a `/v1/completions`
request with one fewer synthetic token ID than its context limit and a
one-token completion. Both counts must match the server's usage report.
This measures whether one sequence fits. It takes minutes and cannot
measure long-range recall. The 524,288-token variant sets
`--long-prefill-token-threshold 128` to share processing time when
another request arrives. It sends a short voice prompt 20 seconds into
the capacity check.

## Recovery

**Verified after fixed-window DFlash, 2026-12-21 UTC.** The isolated
Qwen container's image digest and arguments matched Compose. Health
passed after 323.9 seconds. The API reported the Qwen3.8-27B root,
expected alias and 262,144 limit. Startup reported 13.11 GiB of model
memory and 7.52 GiB for KV per card, with 482,775 pooled tokens.

Warmup, all 13 functional checks, generation and the strict schema
control passed. The three voice turns took 2.10, 2.02 and 1.01 seconds.
The chain took 6.61 s, image comparison 0.74 s, video 1.04 s and Enhance
4.29 and 5.12 s. Prose and counting measured 44.3 and 44.4 tokens/s.
The overall command exited 1 because of the earlier Muse failures.
The earlier 524k driver's exit skipped its automatic recovery. The final
run verified recovery after both trials. Docker had no running containers
and all five GPUs reported 1 MiB used and 0% utilization after cleanup.

`trial` attempts a fresh Qwen boot and the same probes after Glimmer,
including after a startup or probe failure. Each server is stopped and
removed by its own container ID. Interrupting with Ctrl+C skips any
remaining runs. If the runner is killed abruptly, inspect the printed
container ID and stop and remove only the trial container. To test Qwen
independently, run the following command.

```bash
python3 scripts/vllm-trial/run.py qwen --capacity
```

The runner reads the image digest and complete vLLM command from
`compose.yaml` at Git revision `1473d6355b17d3a760d567b45df46c2f6b52861f`.
Keep this commit locally, the pinned image
`vllm/vllm-openai@sha256:3879c346b0866fe8e1894243bb4fcdfc38f8dfcdb8a710a3b1d456ce4e799999`,
and all 18 shards of `Qwen/Qwen3.8-27B`. Its offline `refs/main` must still
point to `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. See
[offline resolution](README.md#downloading-the-weights).

For any separately authorized future switch, retain the old service
definition and vision settings. To revert, restore only those settings,
recreate only vLLM, check health, alias, context and synthetic calls, then
refresh the agent if its cached context or settings changed. Leave the
rest of the stack untouched. The isolated runner never performs a rollout.
