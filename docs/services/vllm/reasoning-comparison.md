# Qwen and Muse on 30 scenarios

**Isolated trial, 2026-12-21 UTC.** Muse with DFlash is worth testing
further for voice and tool use. All three configurations handled the
eight simulated actions correctly. The clearest difference was how
long it took to get an answer. On the original 24 cases the median
response was 4.5 times faster with Muse low and 2.4 times faster with
Muse medium than with the original Qwen setup. These timings compare
whole configurations. They cannot isolate the contribution of DFlash.

Try low effort for routine requests and medium for planning. Keep Qwen
as the default given the earlier [Enhance and vision results](glimmer-trial.md).
This comparison did not repeat those tests.

## First attempts

Each cell gives correct answers and median elapsed time, including misses.
The core subtotal covers the first three rows. The last row adds the
six harder problems.

| Set | Qwen3.8-27B medium | Muse DFlash low | Muse DFlash medium |
|---|---:|---:|---:|
| General reasoning | 7/8 · 7.36 s | 8/8 · 1.84 s | 8/8 · 4.26 s |
| Smart-home problems | 7/8 · 16.92 s | 8/8 · 2.39 s | 8/8 · 5.41 s |
| Simulated actions | 8/8 · 9.45 s | 8/8 · 2.92 s | 8/8 · 4.18 s |
| Core subtotal | 22/24 · 10.77 s | 24/24 · 2.38 s | 24/24 · 4.58 s |
| Harder cases | 5/6 · 33.87 s | 5/6 · 3.77 s | 6/6 · 8.33 s |
| All first attempts | **27/30 · 11.80 s** | **29/30 · 2.46 s** | **30/30 · 4.83 s** |

On six repeats from the core set, Qwen scored 4/6 and both Muse settings
scored 6/6. Two more attempts per configuration on the four-appliance
problem brought the total to 114 runs across 30 distinct prompts.

Formatting was scored separately from correctness. Muse low exceeded
the requested word count on both job-counting attempts and the event
replay. Qwen added an explanation when asked for just the lamp intervals.

## Where they differed

- **Counting.** Of 120 job orders exactly 15 satisfy the constraints.
  Both Muse settings got 15 on both seeds. Qwen counted six ways to
  order the first four jobs instead of five, giving 18. Its second
  attempt exhausted the token budget.
- **Laundry.** All three chose the correct 58-cent schedule on the first
  run. On the repeat Qwen claimed 36 cents by scheduling the dryer while
  the washer was still running. Both Muse settings got 58 cents again.
- **Lamp diagnosis.** This was a judgment call. Qwen proposed manually
  switching off the light at minute nine and looking for a hub command
  at minute ten. I marked it inconclusive because switching it off can
  cancel the timer or suppress the command. A missing command would
  not establish a local cutoff. Muse low proposed using the switch with
  no motion. Medium separated switch and motion triggers by five minutes.
  Both predicted distinguishable outcomes. Accepting Qwen's diagnosis
  would add one point to its score.
- **Four appliances.** Exhaustive search gave 207 feasible schedules and
  one 108-cent solution. The washer, dryer, cleaner and EV start in slots
  0, 3, 5 and 1. Low effort found it once in three attempts. Its other
  two plans were feasible but cost 109 cents. Medium found the optimum
  twice and hit the limit once. Qwen exhausted all 4,096 completion
  tokens on each of three attempts, taking 92–93 seconds each.
- **Device actions.** All three asked for a room when two lamps matched,
  respected a brightness cap, left the heater alone on unavailable input,
  and detected the failed readback without retrying. All handled the
  corrected alarm, exclusions, a rejected command and a request changed
  to read-only. The lamp readback took 11.35 s on Qwen, 4.03 s on Muse
  low and 4.56 s on Muse medium.

## What the scores cover

All three configurations used BF16, four RTX 3090s, 262,144 tokens of
context and the pinned [trial images and model snapshots](glimmer-trial.md).
Qwen3.8-27B used the original Compose command at medium reasoning. Muse
Glimmer 1.5 30B ran with the BF16 DFlash assistant on the same cards at
low and medium reasoning. The vLLM counters recorded 46,311 accepted
draft tokens out of 126,405 proposed during the Muse run, including warmups.

The [cases and answer keys](../../../scripts/vllm-trial/reasoning.py)
use synthetic data. The grading keys stay outside the prompts. I reviewed
the completed answers and proposed tool calls against the keys.
For diagnosis, different controlled tests
count if they separate the causes and predict both outcomes. The word
limit is a separate formatting check. An unfinished reply scores a miss.

- Eight general problems cover logic, probability, counting, time,
  corrections and following instructions.
- Eight home problems cover timers, missing data, occupancy, charging
  losses, appliance tariffs, diagnosis and alert expiry.
- Eight action cases use the Selene operating prompt, fixed time and all
  69 saved tool schemas. An in-memory simulator returns simplified light,
  window, climate and alarm results. It rejects unsupported operations.
  There are no live MCP calls, memories, service credentials or device actions.
- Six harder problems were added after Muse low solved the first text set.
  Their keys were set before running them. The 24 original problems and the
  additional six are reported separately. No prompts changed between models.

The actions use a fresh fixture per case and allow up to eight model calls.
All other problems use one tool-free user message and request fewer than
80 words. Temperature was 0.3, top-p 1.0 and the completion limit 4,096
tokens per call, including reasoning. Times measure the complete response
after warmup and include any simulated tool round trips. They exclude
startup, real device/network latency, speech recognition and speech
synthesis. The models ran sequentially. Repeated seeds and successive
prompts can benefit from prefix caching.

The first run used seed 110. Six preselected cases also ran with seed
220. After Muse low and medium disagreed about the appliance schedule,
all three configurations received two additional attempts with seeds
330 and 440. Repeats do not increase the 30-case score. The sample is
too small to estimate general intelligence or deployment reliability.

## Reproduce

Use the [offline setup](glimmer-trial.md#reproduce-the-comparison) with
the assistant cached and GPUs 0–3 idle. The comparison prints synthetic
answers and proposed actions for review. Keep raw runs out of Git.

```bash
python3 -m unittest discover -s scripts/vllm-trial
python3 scripts/vllm-trial/run.py check --dflash
python3 scripts/vllm-trial/run.py compare
```

The recorded trial added the harder cases and extra attempts in stages
while Muse was loaded. The command above combines them into one run.
It runs both effort settings on one disposable Muse server,
removes it, then runs the same cases against the pinned Qwen definition.
It does not start Compose. A successful exit records completion of the
runner. Check each answer and action against its key, including rows that
hit the token limit.
