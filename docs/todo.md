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

- **Camera action tools.** The [camera tools](services/agent/tools/camera.md) (`camera_recent_events`, `camera_event_details`, `camera_activity_now`, `camera_look_at_event`, `camera_watch_event`, `camera_look_now`) are read-only and chat only. Investigate tools that act: start a recording on a camera, store "that was NAME" as the owner's correction on an event, and judge an event again. Each changes the worker's data, so decide who may ask (a paired phone, a kiosk, any chat), whether Selene confirms first, and what a correction given by voice is worth next to one made on the dashboard. A correction must never enrol a face.
- **Camera tools: open points.** Not checked on a real open event, because none was open during the build. `describe_camera_snapshot` in the [vision tools](services/agent/tools/vision.md) overlaps `camera_look_now` for the cameras the worker runs; it stays while autonomy's allow-list names it and Home Assistant has cameras the worker does not run. Autonomy and notifications do not use the camera tools.
- **Todo / shopping list tool over HA's `todo.*` services.** *Coordinate with the companion app's list screen* — the LLM-facing tool and the human-facing list display are joint work, no point shipping one without the other. Ship them in the same pass: dedicated tool (or small tool family) in `mcp_homeassistant_tools/` with list-name + item-text params over `todo.add_item` / `todo.remove_item` / `todo.get_items`, alongside the app screen that renders/checks-off the same lists. Check which `todo.*` list entities exist in the target HA instance before committing to the param shape.
- **`web_quick_answer` — additive convenience over `brave_search` + `fetch`.** Keep both primitives; add a convenience tool that runs a search and auto-fetches the top result's body in one call. Saves a round trip on the common "look something up" path, which matters on a local model. Not a replacement — when the model wants result #3 or wants to inspect titles before fetching, it still uses the primitives.
- **Direct CalDav access for calendar edit/delete.** `ha_create_calendar_event` works against HA's CalDav integration, but `ha_update_calendar_event` / `ha_delete_calendar_event` are currently hidden because HA's CalDav integration doesn't declare the `UPDATE_EVENT` / `DELETE_EVENT` features — the WS commands always fail. The underlying CalDav protocol fully supports PUT/DELETE on events by `uid`; the limitation is HA's wrapper. Path forward: bypass HA and talk to the CalDav server directly via the [`caldav` Python lib](https://github.com/python-caldav/caldav), with URL + creds added to the agent's env (likely the same ones HA already uses). Handler methods `_update_calendar_event` / `_delete_calendar_event` and their dispatch branches in `mcp_homeassistant_tools/mcp_server.py` are kept as dead code so re-enabling is just a Tool() restore once the backing transport is swapped. Decide alongside the Android companion app — that work also has to pick a calendar transport, and using one shared CalDav client would be cleanest.

## Voice latency and speech

Measured on 2026-12-27 with Muse Glimmer: a short reply is generated in
0.5 to 0.9 s once the prompt is read, so streaming saves under a second
on a short answer and more on a long one. It does nothing for the time
to read the prompt. Kokoro's own time per sentence is not measured yet,
so measure that before choosing.

- **Speak a long reply sentence by sentence under Kokoro.** The agent's
  `/api/tts/speak/stream` sends Kokoro's audio as one chunk. Split the
  text in the agent and synthesize a sentence at a time, in the same
  NDJSON events Chatterbox already produces. No client changes. Smallest
  step, and it helps most on long replies.
- **Stream the model's reply over `/ws/chat`.** Ask the provider to
  stream and send `response_chunk` events as text arrives. Tool calls
  and reasoning have to be assembled from pieces, and the tail must be
  held back until the `<<EXPRESSION>>` cue is known. Text chat gains at
  once. Clients that do not know the event ignore it.
- **Speak while the model is still writing.** The agent buffers the
  stream into one or two sentences, cleans each for speech and sends it
  to the engine, and pushes audio to the client as it is ready. Needs
  the item above, a way for a client to ask for audio on a chat turn,
  and changes in the phone, the dashboard and the satellite firmware.
  Stopping generation and playback together belongs with
  [barge-in](stretch-goals.md#3-streaming-tts--barge-in-high-leverage).
- **Speech cleaner gaps.** Text sent straight to an engine through
  nginx `/v1/audio/speech` skips the [cleaner](services/text-to-speech/README.md#text-cleaned-for-speech).
  How Chatterbox reads numbers, money and times is not checked. The
  voice testing page in the dashboard does not yet offer `clean: false`.
- **Warm the prefix at once** when the agent starts and when L4 memories
  or the phase change, instead of waiting up to five minutes for the
  [warmup ping](services/vllm/README.md#chat-prefix-warmup). The first
  request after the restart on 2026-12-27 read the whole prompt, 31 s.

## Android companion app

The [shared HC plan](havencore-project.md) owns cross-repository work.
HC-01 through HC-38 are complete. See [open decisions](havencore-project.md#backlog-and-open-decisions)
for dashboard coverage, shared lists, calendar edits and future phone
actions. Keep server implementation notes for those items above.
The [device trial](havencore-project.md#device-checks) is tracked separately.

## Camera service follow-ups

What works today and what still needs a real check is under
[camera goals and status](next-steps.md#camera-goals-and-status), and the
chosen work is in its queue. This list holds later ideas and known gaps. Use
only real feeds or recordings from the owner's cameras. Frigate stays the
independent recorder. The numbered build plan that stood here is in Git at
`880ddbd:docs/todo.md`.

### People and events

- **One visit across events and cameras.** Consecutive events of one camera
  are linked, not merged. Across cameras this needs a visit record above
  events, each camera's clock offset, which picture borders lead to which
  camera, and a re-identification embedding per track (a new GPU model).
  Clothing colour matches only neighbouring pieces of one clip.
- **Looking back only.** A vehicle that arrives before its driver is
  recognised in a later event is not explained by that recognition.
- **Linked, but the face disagrees.** A linked person whose own usable face
  matched nobody stays `notable`. The open event does not say that the face
  disagreed with the carried name.
- **Standing still.** A person who stands still for a whole event with no
  visible face becomes `static`.

### Zones

- "Driveway Entrance 1" is crossed in the picture by traffic on the road
  behind it. Shorten it, or require a stay on the property after a crossing.
- A subject is placed by the bottom centre of its box, so a vehicle seen from
  the side or a person cut off by the picture's edge is placed too low or high.
- The phone's overlay draws every kind of line alike and has no words for the
  doorway and passage tags.
- An event with only ignored subjects keeps its video.

### Verdicts and corrections

- An event that got "no verdict" while the model was away, and a picture look
  that failed, are not retried. `POST /verdict` judges them.
- A correction left unattached by another analysis can only be removed, not
  put on a subject by hand.
- Correcting a verdict made by a rule teaches nothing, because rules are not
  asked again.

### Notifications

- Rules by zone tag (`at_door`, `on_property`), area name or time spent.
- A person who walks from the front to the back yard is two visits.
- **Fast door alert.** Tell of a person at the door while the event is still
  recording, before any verdict. Low priority: the owner said not yet.

### Phone

- Only the newest 500 events can be reached. The worker pages its whole list
  (`GET /events/page`), the paired route does not use it.
- No changes from the phone: delete, "Who is this?", judge again,
  corrections, notes and zones. Paired phones are refused by the bulk routes.
- A phone that can only decode these clips in software needs a smaller copy.
- An event tagged with earlier shapes shows no zones.

### Sound test

The [sound test](../services/camera/README.md#sound-test) is a trial behind
`CAMERA_SOUND_TEST`, reviewed on the Audio Test tab.

- **Classes per camera.** Let the owner choose which sounds each camera
  listens for, such as impacts and skids only on a camera that faces the
  street. Today every camera listens for every class.
- **Distant sounds.** The cameras hear dogs several houses away, and the
  model is as sure of a far bark as of a near one. Add a level floor per
  camera, or a minimum rise per class. The microphones differ: the front
  camera's background is near -53 dB, the back cameras' near -37 dB.
  Choose the numbers from captures the owner has noted as near or far.
- **Loud change.** If it is still mostly wrong at 24 dB, require a sudden
  rise against the half second before, add vehicles to `KNOWN_NOISE`, and
  give captures with only a loud change their own, smaller limit.

### Dashboard

- **Wildlife gallery.** The best frame of each animal and a page for them.
- `GET /trash` answers the whole list, and a job does not name the events it
  skipped.
- **Continuous recording** by the worker, as a longer-term idea.

## Stretch goals

Post-MVP / "v2"-class features — multi-modal perception, identity awareness, richer output surfaces. To work on **after** the items above are cleared. Scoping, feasibility, effort, and suggested sequencing live in [`stretch-goals.md`](./stretch-goals.md).
