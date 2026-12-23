# TODO

Forward-looking items that aren't in-flight. Each bullet is a seed for a later pass; details to be fleshed out when the work is picked up.

## LLM provider work — follow-ups

- **Alternatives after the [Glimmer trial](havencore-project.md#glimmer-trial).**
  Consider [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  for voice latency. Check sparse attention and long tool sequences
  on RTX 3090s. [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  is a second option if quantization and video support are addressed.
  Qwen3.8-27B BF16 remains the known rollback model.

- **Wire the stubbed OpenAI provider.** `providers/openai.py` currently raises `NotImplementedError` and the factory falls back to vLLM when it's selected. Shape should mirror vLLM (`AsyncOpenAI` with a different base_url + key + model). The System-page button is already rendered disabled with "soon"; un-disable once the provider lands. Translation layer is not needed — OpenAI tool-calling is already OpenAI-shaped.
- **Consider caching the summarize-and-reset call too.** The `_summarize_session` path uses a different system prompt than normal chat so it's always a cache miss (`read=0 create=N`). Tiny cost per compaction, but trivial to add — one `cache_control` breakpoint on the summary's system block. Only worth doing if a profile shows compactions are fireing often enough to matter.

## Agent tool surface — additions

- **Todo / shopping list tool over HA's `todo.*` services.** *Coordinate with the companion app's list screen* — the LLM-facing tool and the human-facing list display are joint work, no point shipping one without the other. Ship them in the same pass: dedicated tool (or small tool family) in `mcp_homeassistant_tools/` with list-name + item-text params over `todo.add_item` / `todo.remove_item` / `todo.get_items`, alongside the app screen that renders/checks-off the same lists. Check which `todo.*` list entities exist in the target HA instance before committing to the param shape.
- **`web_quick_answer` — additive convenience over `brave_search` + `fetch`.** Keep both primitives; add a convenience tool that runs a search and auto-fetches the top result's body in one call. Saves a round trip on the common "look something up" path, which matters on a local model. Not a replacement — when the model wants result #3 or wants to inspect titles before fetching, it still uses the primitives.
- **Direct CalDav access for calendar edit/delete.** `ha_create_calendar_event` works against HA's CalDav integration, but `ha_update_calendar_event` / `ha_delete_calendar_event` are currently hidden because HA's CalDav integration doesn't declare the `UPDATE_EVENT` / `DELETE_EVENT` features — the WS commands always fail. The underlying CalDav protocol fully supports PUT/DELETE on events by `uid`; the limitation is HA's wrapper. Path forward: bypass HA and talk to the CalDav server directly via the [`caldav` Python lib](https://github.com/python-caldav/caldav), with URL + creds added to the agent's env (likely the same ones HA already uses). Handler methods `_update_calendar_event` / `_delete_calendar_event` and their dispatch branches in `mcp_homeassistant_tools/mcp_server.py` are kept as dead code so re-enabling is just a Tool() restore once the backing transport is swapped. Decide alongside the Android companion app — that work also has to pick a calendar transport, and using one shared CalDav client would be cleanest.

## Android companion app

The [shared HC plan](havencore-project.md) owns cross-repository work.
HC-01 through HC-38 are complete. See [open decisions](havencore-project.md#backlog-and-open-decisions)
for dashboard coverage, shared lists, calendar edits and future phone
actions. Keep server implementation notes for those items above.
The [device trial](havencore-project.md#device-checks) is tracked separately.

## Camera service follow-ups

- **Check competing motion on Fluent first.** In the [offline comparison](services/camera/verification.md#front-stream-comparison),
  the moving bicycle reduced eligible views on both preview sources.
  Trace close-window placement, detector hits and track breaks separately.
  Compare the current alternating crop with retaining a close look at a
  recently detected person. Keep the full scene and periodic scans.
  Check two people, pauses, brief passes, misses, fragmentation and CPU.
  A tracking-only diagnostic should need one reader and no timing probe.
  The existing walk commands require the pair.

- **Test one source for track and crop.** Before investing in feed
  calibration, try the [same-picture design](services/camera/design.md#choosing-a-stream-for-the-front-camera)
  on generated Clear video. Pace the input and overlap scanning with
  decode. Measure sustained headroom, drops, age and native frame memory
  with one and three cameras. Verify masks, exact frame ownership, short
  and later views, expiry, ambiguity and stop without a matcher. Keep
  Fluent-only tracking available if the main path cannot keep up.

- **If retaining the paired diagnostic**, distinguish timeouts and
  incomplete recovery from inconclusive motion in its summary. Give
  timing its own bounded work budget and stop promptly. Retain the
  selector limits. [Synthetic replay](services/camera/verification.md#front-stream-comparison)
  reproduced timeouts but cannot establish their physical cause.

- **Protect later face views during full-resolution clip recovery.**
  In [CAM-22c](services/camera/verification.md#full-resolution-guarded-matching)
  the first clip occupied the shared decoder through two later passes on
  both codecs. Before considering clips alongside matching, compare shorter
  interruptible recovery windows with the current worker in the
  [generated rehearsal](../services/camera/README.md#rehearse-full-resolution-matching).
  Measure coverage, unavailable stills, clip gaps, CPU and peak memory.
  Preserve mask edges, deadlines, erasure and decoder limits. Keep media
  out of the separately approved history-only trial.

- **Validate direct tracking before expanding CAM-16.** The
  [temporary motion trial](services/camera/verification.md#direct-motion-trial)
  confirmed both walks. The moving pass had much less coverage than the
  paused pass. Repeat with and without competing motion, distance and
  lighting changes. Check the second close crop, possible animal false
  positives, parked vehicles, track fragmentation and misses by pass.
  The [one-login walk](services/camera/operator.md#one-login-for-the-front-camera)
  also measures paired timing and requires separate approval. The first
  full run covered a parked vehicle. Moving traffic remains unverified
  on the front camera.
  Compare window counts with ground truth.
  The [offline rehearsal](services/camera/verification.md#video-only-walk-rehearsal)
  covered generated motion and crop delivery. Check true
  packet loss separately from nominal timing jitter. Verify preview and
  main geometry, relative delay and uncertainty before testing the existing
  face selector. Keep weak, distant and rear views out of unknown reviews.
  The earlier burst cannot be reconstructed from single saved stills.
  The [guarded rehearsal](services/camera/verification.md#guarded-face-matching)
  checked visit decisions with generated inputs. The [connected replay](services/camera/verification.md#connected-system-rehearsal)
  uses painted classes and a virtual clock for the long visit. Actual
  model accuracy, stream timing under load and gallery query costs
  remain open. Record separately authorized trials under
  [device checks](havencore-project.md#device-checks).

Follow the [active queue](next-steps.md) for production readiness.
The [camera plan](camera-plan.md) and [completed steps](havencore-project.md#camera-work)
cover the earlier face work.
CAM-01a preserves HA source IDs. CAM-02b covers per-camera quality.
CAM-05e and CAM-10c group visits and suppress duplicate alerts while
keeping new arrivals visible. Avoid a blanket trigger cooldown that
could discard a second person or a better face.

- **[Continuous recording](camera-plan.md#continuous-recording-plan).**
  Keep Frigate recording. Prototype weeks of playback on ZFS over SMB,
  bounded outage buffering and verified recovery with generated video.
  Schedule separately from event processing and release work.
- **Decoder shutdown.** The [release rehearsal](services/camera/verification.md#pinned-release-rehearsal)
  reported an unclosed asyncio child transport during the full camera
  run. The [generated timing test](services/camera/verification.md#timing-probe-cost)
  also reported unhandled broken-pipe futures during the timeout run.
  Check cancellation during a pending packet write with resource
  warnings enabled. The two warnings may have different causes.
  Exercise cancellation during EOF and shutdown. Verify the reader
  closes its pipes and waits for the child before the event loop exits.
- **Retained per-camera status for outside subscribers.** CAM-12a
  includes health and freshness for HavenCore clients. If an external
  HA card needs status on reconnect, evaluate retained per-camera
  MQTT state with expiry, offline handling and removal on deregistration.
  Keep the existing global lifecycle topic unretained.
- **Alternative local scene models.** Use the [camera video comparison](services/camera/verification.md#video-model-experiment)
  if selected clips still miss important actions or slow interactive
  work. Compare larger frame budgets and a dedicated worker separately
  from changing the chat model.

## Stretch goals

Post-MVP / "v2"-class features — multi-modal perception, identity awareness, richer output surfaces. To work on **after** the items above are cleared. Scoping, feasibility, effort, and suggested sequencing live in [`stretch-goals.md`](./stretch-goals.md).
