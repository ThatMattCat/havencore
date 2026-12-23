# Stretch Goals

These experiments sit outside the [shared HC plan](havencore-project.md)
and [server backlog](todo.md). Check the board for current priorities.

Effort scale: **S** = weekend (4–12 hrs), **M** = 1–2 weeks spare-time, **L** = 3–6 weeks spare-time, **XL** = 2+ months.

---

## 1. Speaker Recognition (owner vs others)

**Plausibility: High.** Clean hook points, proven models, no architectural fight.

**Approach:**
- Run a speaker-embedding model (SpeechBrain ECAPA-TDNN or pyannote, ~50 MB, 192-dim vector, CPU-fast) on each inbound utterance.
- Best location: **satellite-side** if ESP32 can afford the cycles; otherwise add a parallel step inside `services/speech-to-text/` that returns `{transcript, embedding}` — the STT service currently discards audio after Whisper runs (`services/speech-to-text/app/main.py`), so adding a second pass on the same buffer is the natural fit.
- Enrollment flow: dashboard page records 3–5 utterances per household member, stores centroid embeddings in a new `speakers` table.
- At turn time: cosine-similarity against enrolled profiles, attach `speaker_id` + confidence to the turn. Fallback label: `unknown`.
- Storage: `turn_metrics.metadata` JSONB is already flexible — no migration needed. A `speakers` table is additive.

**Effort: S–M.**
- S: owner-only binary classifier, single enrolled profile, no UI.
- M: multi-user enrollment UI, per-user memory namespacing in the Qdrant L1–L4 tiers, autonomy gating ("only the owner can arm/disarm").

**Unlocks:** per-user memory, owner-only privileged actions, personalized tone, emotion detection (same pipeline, different head).

**Gotchas:**
- STT endpoint at `services/agent/selene_agent/api/stt.py` currently passes through a multipart file; would need to either forward it to STT with a richer response or do embeddings upstream.
- No audio retention in Whisper — if satellite doesn't do embeddings, STT service must do it before discarding the buffer.

---

## 2. Larger Displays + Generated Avatar

HC-18 through HC-25 delivered a native Android [room dashboard](companion-pairing.md#shared-display-access-hc-19)
and an optional [Compose moon](../../havencore-companion-app/docs/kiosk-design.md#selenes-moon).
The [mounted tablet trial](havencore-project.md#device-checks) remains open.
The alternatives below are experiments for other hardware or renderers.

### 2a. Hardware options

| Option | Cost/unit | Pros | Cons |
|---|---|---|---|
| Wall-mounted tablet with a browser | $30–100 | Can display a web page | Needs a suitable public room view. The personal dashboard exposes household data |
| Raspberry Pi 4/5 + 7" touchscreen + ReSpeaker mic HAT | $150–200 | Full control, good mic | DIY assembly |
| ESP32-S3 + larger display (WT32-SC01, Cheap Yellow Display 4.3"/5") | $40–80 | Same firmware lineage as current satellites | Limited rendering; avatar must be pre-rendered sprites |
| HA Voice PE / Onju Voice / similar appliance | $60–100 | Off-the-shelf | Small screens, limited extensibility |

### 2b. Avatar rendering approaches

| Approach | Latency | Effort | Quality |
|---|---|---|---|
| Static image + CSS mouth-animation driven by TTS amplitude | Instant | S | Cute but obviously fake |
| **Live2D / VTuber model** (open-source rigging + amplitude-driven lip-sync) | ~real-time | M | Anime-ish but expressive, cheap |
| Talking-head neural models (MuseTalk, EchoMimic, SadTalker) | 0.5–2× realtime on good GPU | L | Photorealistic but uncanny and slow |
| ComfyUI per-utterance generation | 10–30 s | S to wire, unusable for speech | N/A |
| Pre-rendered emotion frames cycled by state | Instant | S–M | Sprite-sheet feel |

The legacy personal wall overlay already consumes `avatar_state` over
`/ws/chat` and uses Live2D with speech cues. Kiosk keeps its own room
voice state. Keep any new display transport bound to a paired identity.
A chat device name is editable and grants no access.

## 3. Streaming TTS + Barge-in (HIGH leverage)

**Effort M.** Chatterbox supports per-sentence streaming. Kokoro sends
one buffered chunk through the agent's streaming endpoint. [Kiosk](companion-pairing.md#ask-selene-conversations)
supports Stop, tap replies and automatic listening once or until quiet.
Check echo and interruption timing
on hardware before extending automatic interruption to personal chat
or satellites. Coordinate cancellation of generation and playback.

## 4. Presence Awareness ("who's home, which room")

**Effort: S.** HA already tracks phones/BT/wifi. Add an MCP tool that reads HA presence state; combine with speaker-ID + satellite `device_name` for room-level confidence.

## 5. Emotion-from-Voice

**Effort: S** alongside speaker ID. SpeechBrain has pretrained emotion classifiers running on the same audio buffer. Attach `emotion` label to turn metadata; system prompt / autonomy rules adapt.

## 6. Doorbell Visitor Greeter

**Effort: S** given the shipped face-recognition service plus bi-directional doorbell audio. Unknown face → autonomy trigger → TTS through doorbell speaker → capture reply → transcribe → decide: notify owner, take message, open gate, etc.

## 7. Personal Wake-Word Trained on Owner

**Effort: S–M**, mostly in the satellite firmware repo. microwakeword on-device training pipeline. Combine with on-device voice-print check to reject imposter wake attempts.

## 8. End-to-End Speech-to-Speech Mode (Moshi / Qwen-Audio)

**Effort: XL.** Replaces STT+LLM+TTS with one model for latency (~200 ms). Would need fallback to classical pipeline for tool-calling turns. Defer until open models close the quality gap with Qwen2.5-72B tool-calling.

## 9. Learned Routines / Predictive Automation

**Effort: L.** Nightly job over HA history + conversation logs proposes automations. Fits naturally on top of the L1–L4 memory consolidation pipeline.

## 10. Follow-Me Audio Across Satellites

**Effort M.** Android already supports explicitly selected
[receivers](companion-pairing.md#android-receivers-and-room-requests-hc-21).
Following a listener across rooms would need a separate opt-in and a
reliable presence signal. Keep private replies local.

## 11. Ambient Info on Idle Displays

Kiosk already has an idle clock and optional weather. Evaluate other
room-safe readings during the device trial. Keep camera previews tied
to [authorized events](companion-pairing.md#household-alerts-hc-24).
Avoid exposing personal schedules, photos or conversation history.

---

## Suggested Sequencing

Ordered by leverage and dependency.

1. **Voice interruption (#3, M)** — measure echo and response timing.
2. **Speaker recognition (#1, S–M)** — unlocks per-user memory, security; feeds emotion/presence.
3. **Presence + emotion (#4 + #5, S each)** — small additions on top of #1.
4. **Display experiments (#2)** — assess other hardware after the mounted trial.
5. **Doorbell greeter (#6, S)** — composes the shipped face-recognition MQTT events with bi-directional doorbell audio.
6. **Personal wake-word (#7, S–M)** — satellite-repo work, can parallelize.
7. **Learned routines (#9, L)** — longer horizon, plugs into the L1–L4 memory consolidation tier.
8. **Speech-to-speech (#8, XL)** — defer; revisit when open models catch up.

---

## Notes

- GPU budget is the real constraint. vLLM (`-tp 4`) owns the four main GPUs outright at `--gpu-memory-utilization 0.90`; STT, TTS, embeddings, face-recognition and ComfyUI all share the 5th RTX 3090 (GPU 4). Vision rides on the multimodal chat model, so the former dedicated `vllm-vision` instance is shelved (freeing ~10.5 GiB on GPU 4). A neural-avatar talking head would still need new headroom. Live2D sidesteps this.
- Satellite firmware lives in a separate repo (`havencore-satellite-firmware`); anything touching audio capture, wake-word, or on-device embeddings straddles both repos.
- Track cross-repository experiments on the [HC board](havencore-project.md#backlog-and-open-decisions).
- Multi-user / speaker-aware memory pairs naturally with the L1–L4 memory consolidation tiers — speaker ID (#1) is effectively the prerequisite for that direction, not a side quest.
