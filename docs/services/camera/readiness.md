# Camera production readiness

CAM-13a · 2026-12-22 UTC · Server `153d435` (camera 0.23.0) · Android `7c3f608`

**Keep the existing face service authoritative.** The new worker can
write visits and serve them to clients in isolation. Since CAM-14f a
[separate pilot](../../../services/camera/README.md#single-camera-pilot)
can guard one selected camera. The [guarded matcher rehearsal](verification.md#guarded-face-matching)
used generated streams, synthetic detections and vector hits with the
actual matcher and disposable SQL references. Physical timing, real
recognition accuracy and delivery remain outside that check.

**CAM-25e update.** The [two-pass option](verification.md#guarded-two-pass-worker)
in camera 0.35.15 kept the first report running through Clear loss and
timeout. It amended a generated visit on both H.264 and HEVC. Some
full-size previews were overwritten before the first report. Keep
this option off outside disposable checks. All revisions stay
in history. Client behavior, sustained load and physical alignment
remain open.

**CAM-26a update.** [Isolated agent reads](verification.md#two-pass-agent-reads)
kept one report across replacement. The agent ignored replay for delivery
and checked live identity rules separately with simulated recipients.

**CAM-26b update.** [Dashboard checks](verification.md#two-pass-dashboard)
kept one visit through all five report stages with intercepted browser
requests.

**CAM-26b1 update.** The [simulated Coral check](verification.md#fluent-coral-with-cpu-clear)
kept one visit during Fluent fallback and reconnect. Clear stayed on
CPU. The optional package remains test-only.

**CAM-26b2 update.** The [generated load comparison](verification.md#simultaneous-camera-activity)
supports continuing one-camera rehearsals. Keep multi-camera ownership
blocked. The [physical comparison](../../next-steps.md#coral-load-check)
and sustained USB use still need separate checks.

**CAM-26c update.** The [phone checks](verification.md#two-pass-phone)
used fake HTTPS responses. The phone updated an open visit in place and
cleared private content on revocation. No device installation or change
to the pilot.

**CAM-26d update.** The [connected rehearsal](verification.md#connected-two-pass-rehearsal)
kept one visit across simulated Coral loss, CPU fallback and Clear
recovery on both codecs. The agent checked both readers through
switchback, erasure and expiry. A separate paired trial still missed
later usable faces when clip recovery yielded every 200 ms. Keep the
two-pass worker off and history-only.

**CAM-26e update.** [CPU 0.35.18](verification.md#two-pass-release-rehearsal)
is packaged locally. The isolated upgrade, stop, virtual day and
restore checks passed. An older dump could not bring back a withdrawn
identity or either path. Use the current agent for matching list and
detail times. Keep 0.35.4 away from two-pass history. Coral passed
device-free tests only in this rehearsal. The [rollout gates](../../next-steps.md#owner-approved-rollout)
remain separate, including private recovery, calibration, hardware
checks and sustained load. No approval to start a worker.

**CAM-27 update.** The [private writer](verification.md#single-reader-event-recording)
preserved original video from one generated reader through ring eviction.
Camera 0.35.20 [recovered recordings](verification.md#visit-recording-recovery)
after track replacement and respected later deletions on restore.
The [guarded recorder](verification.md#guarded-event-recording) in
0.35.21 kept Fluent reports during simulated write failures and saved
both codecs with CPU or simulated Coral on Fluent. It defaults off.
The [local event workflow](../../camera-integration.md#local-event-recording)
has since passed isolated client checks. The history-only release
cannot save these originals.

**CAM-28a update.** Camera 0.35.22 [replayed closed recordings](verification.md#recorded-replay)
with a separate CPU detector, including after restart and ring eviction.
Load the detector before opening either reader. Starting native sessions
during capture stalled both generated feeds. Replay defaults off.

**CAM-28b update.** Camera 0.35.23 [amended closed visits](verification.md#recorded-reports)
with measured Clear paths, timed boxes and optional guarded recognition.
The tests used generated video and synthetic identities. Uncertain
coverage can leave the first report unchanged.

**CAM-29a update.** Camera 0.35.24 and the agent served [silent playback
and optional timed measurements](verification.md#recorded-playback)
on generated visits. Exact history and clip permissions apply. Only
people access adds names. The [dashboard](verification.md#dashboard-recording-review)
and [phone](verification.md#phone-recording-review) controls passed
isolated checks in CAM-29b and CAM-29c. Physical decoding, sustained
capacity, recognition quality and rollout remain unverified.

**CAM-29d update.** The [recording and review rehearsal](verification.md#recording-and-review-rehearsal)
covered one and three independent generated pilots with competing CPU
work, simultaneous playback during replay, a 90-second arrival, disk
pressure, restart and a restored package. Keep current readers and
cleanup through a switch to legacy ownership. Neither a short burst
nor a simulated delegate establishes capacity for expansion. Keep the
pilot off and [rollout](../../next-steps.md#owner-approved-rollout) separate.

The paired pilot and [panorama comparison](verification.md#supervised-decoder-crops)
now share a selector that transfers masked head regions and gives each
person a first view. Evidence recovery still requests whole pictures.
The [full-resolution guarded rehearsal](verification.md#full-resolution-guarded-matching)
also exercised matching and writes. With clips enabled, one recovery
occupied the decoder through both later passes. All paths survived.
Keep clips off for the [history-only pilot](operator.md#history-only-recognition-pilot).
The [video-only walk rehearsal](verification.md#video-only-walk-rehearsal)
measured the injected delay and delivered masked crops for both tracks
on each generated panorama. Physical alignment remains unverified.
The [front-camera check](verification.md#front-camera-walk) stopped on
a main stream format change before a preview arrived. The
[one-login rehearsal](verification.md#one-login-front-walk) covered
late codec parameters offline. The [physical run](verification.md#live-one-login-walk)
started both readers and tracked both passes. All 19 timing attempts
timed out. The [offline comparison](verification.md#front-stream-comparison)
separates tracking coverage from paired timing. The [Fluent tracking check](verification.md#fluent-tracking-check)
also ran on one generated feed with no timing requirement. The current paired
selector still needs verified timing before any head crops or matching.

The worker can also retain [measured object paths](verification.md#measured-object-paths)
with private visit history, including when media saving is off.
[Dashboard and granted phone playback](verification.md#connected-visit-playback)
have synthetic coverage. Device playback and physical timing remain open.
The [connected rehearsal](verification.md#connected-system-rehearsal)
also checks measured paths after erasure, optional recordings, sound,
scene requests, simulated recipients and a reviewed switchback.
Only shadow accepts direct HA events. The pilot keeps its single RTSP
source while the agent can use a separate presence estimate.

**Leave `AUTONOMY_CAMERA_ALERTS` at its default `{}` outside isolated tests.**
CAM-13d closes the [delivery gap](#delivery-boundary) found in CAM-13a.
The updated agent requires explicit production authority on both the
source visit and current writer. The pilot requires an explicit grant.
The normal shadow command cannot issue one.

The [release rehearsal](verification.md#isolated-release-rehearsal)
tested upgrade and rollback with generated input. Its 11 observations
included a sound, with zero face decisions, clips or outbound alerts.
That is consistent with the code below. This audit covers the checked-out
entry points and tests. It makes no claim about installed versions, active
subscriptions, settings or devices. See the [queue](../../next-steps.md)
for the work, the [camera package](../../../services/camera/README.md)
for setup and the [design](design.md) for the intended system.

The [owner walkthrough](owner-review.md) compares the dashboard and
phone against these limits. Setup cannot stop legacy routines or
establish which agent version is installed.

**CAM-14a update.** The tables below describe the audited 0.23.0 tree.
Version 0.24.0 now connects [private RTSP inputs](../../../services/camera/README.md#private-rtsp-inputs)
to shadow capture, probes and role swaps. The [isolated check](verification.md#private-rtsp-shadow-inputs)
covers generated inputs only. Legacy ownership, withheld production
authority and the remaining matcher, evidence and review limits still apply.

**CAM-14b update.** Version 0.25.0 supplies an [optional Coral image](../../../services/camera/README.md#coral-image-and-device-free-check)
and a separate filtered USB overlay. The default image remains CPU only.
[Packaged checks](verification.md#coral-image-and-fallback) exercised
the real ONNX fallback and simulated device changes. Physical USB
permissions, delegation in this image and recovery still need a trial.

**CAM-14c update.** Version 0.26.0 passed a [generated RTSP walk](verification.md#generated-rtsp-visit)
through CPU detection, tracking, spatial facts, HA and visit history.
Preview resets now end interrupted visits even in silence. Private history
distinguishes reader resets from missed scans. This leaves physical
calibration, face matching, evidence and production authority open.

**CAM-14d update.** Camera 0.28.0 connects the selector and matcher
through a [private socket](../face-recognition/README.md#private-track-matcher)
for [generated replay](verification.md#private-face-replay). The worker
saves decisions with both revisions. Shadow rejects recognition and
face writes. Live ownership, physical calibration, retained evidence
and review are still open.

**CAM-14e update.** Camera 0.29.0 connects [private recording and playback](verification.md#private-evidence-and-playback)
in generated replay only. The phone rechecks selected evidence after
download and while open. Production ownership and review are still open.

**CAM-14e2 update.** Camera 0.30.0 adds [isolated visit review](verification.md#visit-owner-review)
inside Activity and Camera visits. The original face inbox stays separate.
The optional face-service deletion hook targets a single private catalog.
Shadow has no such routes. Production ownership and wiring remain open.

**CAM-14f update.** Camera 0.31.0 connects one RTSP writer, matching,
evidence, review and erasure to the [face guard](../face-recognition/README.md#pilot-ownership).
The [isolated check](verification.md#single-camera-ownership) covers
switchback and withheld delivery. Normal Compose still starts neither
a pilot nor the guard.

**CAM-14g update.** Camera 0.32.0 adds an [optional audio session](../../../services/camera/README.md#pilot-sound)
under the same guard. [Generated RTSP checks](verification.md#pilot-sound)
cover local classification, independent clocks, reconnect and withdrawal.
No raw audio is retained. Degraded audio can withhold agent delivery
while video continues. The pilot still supports one camera only.

**CAM-14g2 update.** An [optional paired read](../../api-reference.md#private-visit-analysis)
now schedules selected scenes from retained evidence. The
[verification](verification.md#selected-visit-analysis) used generated
clips and a Glimmer stub. No client UI or automatic delivery was added.

**CAM-14h update.** Camera 0.33.0 reports the installed worker’s rule
inputs. [Generated policy checks](verification.md#policy-activation)
connect preview, save, activation and paired pickup. Real recipients
and device behavior remain outside this audit.

## Current capture and review

1. [Face startup](../../../services/face-recognition/app/main.py) loads
   InsightFace, SQL and the gallery when enabled. With face MQTT enabled,
   [FaceMqttBridge](../../../services/face-recognition/app/mqtt_bridge.py)
   serially consumes `haven/face/trigger/+`. The camera comes from the
   topic. It preserves the source event key and uses a supplied UUID or
   generates one. [POST /api/trigger](../../../services/face-recognition/app/api/detections.py)
   calls the same pipeline directly, outside that queue, without the
   mirror, MQTT status or result publisher. The optional guard checks both paths before capture.
2. [process_event](../../../services/face-recognition/app/pipeline.py)
   requests an [HA JPEG burst](../../../services/face-recognition/app/ha_snapshot.py)
   via `camera_proxy`, selects one subject using camera geometry and
   quality gates, matches its views and rechecks gallery hits against
   SQL. It can store a snapshot, detection and subject evidence and
   contribute a qualifying reference through `curation.py`. No frames
   means no result notice. With frames but no usable subject it can
   still save a scene. SQL distinguishes uncertainty from a usable miss.
   The MQTT result topics are `haven/face/{identified,unknown,no_face}`.
   `haven/face/status` is lifecycle only. A topic alone cannot establish
   review eligibility.
3. [Legacy routines](../../../services/agent/selene_agent/autonomy/seeds/camera_events.py)
   include three face topics. When enabled, `mqtt_listener.py` normalizes
   and matches events, then dispatches through the autonomy engine.
   `sensor_events.py` uses the legacy camera zone map. `watch_llm.py` can
   gather a scene description and send a notification with a snapshot.
   Actual agenda edits and other subscribers require inventory. These
   routines operate independently of visit policies.
4. [Face APIs](../../../services/face-recognition/app/api) own detections,
   available photos, grouped review, corrections, gallery capture, rescan
   and deletion. The dashboard uses `/api/face` and People. Paired phones
   use [visitors](../../../services/agent/selene_agent/api/visitors.py),
   `face_review.py`, `face_gallery.py` and Android `VisitorApi` for Camera
   activity and Needs review. A review needs usable evidence and review
   authority. `face_who_is_at` and `face_recent_visitors` query detections.
   None reads new visit decisions as review cases.

**Other camera users.** Explicit enrollment and guided capture can
request their own HA images. `HACamSnapper` in the MQTT and vision tools
uses an HA script and `home/cameras/snapshots`. A paired current snapshot
uses its own exact HA grant. A phone's one-shot device action uploads to
`/api/companion/upload` and can use `/api/identify`. These flows and the
[kiosk stream](#clients-and-controls) do not feed the visit writer.
Use the [private preflight worksheet](preflight.md) to inventory them
separately before changing any producer or source. The checked-in
report covers synthetic data only.

**Evidence.** In [face tests](../../../services/face-recognition/app/tests),
`test_camera_shadow` counts capture, learning and publication with fake
inputs through disconnect and switchback. `test_subjects`, `test_quality*`,
`test_tiling`, `test_curation`, `test_detection_*`, `test_review*`,
`test_rescan` and `test_person_delete_cleanup` exercise subject selection,
review, migration, retention and recovery. [Agent tests](../../../services/agent/tests)
cover sensor normalization, trigger matching, the watch handler, face
tools, phone uploads, galleries and reviews. The manual trigger was
traced in source. Tests call the pipeline directly. [CAM-14f](verification.md#single-camera-ownership)
subsequently exercised both processes together.

## New worker path

The [Compose profile](../../../compose.yaml) `camera-shadow` is off by
default. It adds an internal network, private PostgreSQL and Mosquitto
sockets and a media volume. No host port, camera LAN route or USB mount
is supplied. The [image](../../../services/camera/Dockerfile) runs
`haven-camera-shadow`. [service.serve](../../../services/camera/haven_camera/service.py)
starts one [Shadow.supervise](../../../services/camera/haven_camera/shadow.py)
and its private API. `claim` holds a database advisory lock and checks
settings. The supervisor recovers a writer for each enabled camera and
starts `CameraWorker.run`. That loop drains HA and sound, ticks the
writer even in silence and feeds each preview to `process`. A failed
worker or lost revision can stop the supervisor. `service.reads` and
`api.create_app` never start capture. The [private routes](../../api-reference.md#private-camera-visits)
use separate credentials for reads, mirror, HA, setup and grouping edits.

The [other scripts](../../../services/camera/pyproject.toml) validate or
publish settings, replay declared detections or benchmark generated inputs.
`tracking_replay` exercises association separately. The smoke scenario's
visits are in memory. The sample parcel detector is a fixture adapter.
Neither the CPU nor Coral SSD detects a package class.

### Inputs and processing

Test names below refer to [camera tests](../../../services/camera/tests)
unless another suite is named.

| Stage | Reachable behavior | Limit and test evidence |
|---|---|---|
| Settings | [Settings and resolve](../../../services/camera/haven_camera/settings.py) accept replay or shadow, dry-run rules and four source adapters. The supervisor requires shadow. | Shadow rejects secret references, stills and clips. Recognition and automatic enrollment are disabled by schema. `test_settings`, `test_settings_store`, `test_setup`, `test_replay`, `test_kit`. |
| Continuous video | `Shadow.streams` calls [fixture_streams](../../../services/camera/haven_camera/video.py) for local sub and optional main MKVs. [Supervisor](../../../services/camera/haven_camera/ingest.py) runs decoder children, keeps the latest masked preview and buffers compressed main packets with positive pre-roll. | Low-level `Stream` accepts private RTSP and timing calibration. No inventory adapter resolves endpoints or timing into the service. The ring can contain unmasked packets. `test_ingest`, `test_rtsp` (loopback), `test_ring`, `test_recovery`. |
| Burst mirror | `compose.camera-mirror.yaml` connects [Mirror](../../../services/face-recognition/app/camera_shadow.py) to `/v1/legacy/{ref}/{action}`. `LegacySource` accepts begin, frame and finish by ticket. A burst starts an epoch. The scanner applies masks. | Pixels can cross the private link unmasked. Only categorical legacy outcomes and rejection counts support comparison. No main stream, reliable exposure clock, identity or fallback capture. `test_shadow`, face `test_camera_shadow`. |
| HA | `compose.camera-ha.yaml` opts [camera_bridge](../../../services/agent/selene_agent/services/camera_bridge.py) into registry and state observation. `/v1/ha/{camera}` validates a logical report. `HAInbox.drain` writes edges through `VisitStore.signal`, including sensor-only cameras. | Main and sub availability does not transport video. No capture command. Agent `test_camera_ha`, `test_ha`, `ha_smoke.py` cover binding, freshness, duplicates and reconnect. |
| Sound | `Microphone.run` starts `audio_reader` for a separately consented local Matroska file or pipe. YAMNet and level changes reach `VisitStore.signal`. `SoundGroups` and `sound_context` compare uncertain windows. | No microphone producer supplied. Video drops audio. A shared group cannot establish cause. Only common-clock fixtures support a nearby sighting today. `test_microphone`, `test_sound`, `test_sound_context`. |
| Detection | `CameraWorker.process` runs [Scanner](../../../services/camera/haven_camera/detection.py) with motion, periodic scans, optional tiles and one shared [CoralPool](../../../services/camera/haven_camera/coral.py). Busy, late or failed inference can yield tracker gaps. | CPU ONNX uses a mounted model. The audited 0.23.0 image lacked the [pinned worker runtime](../../../services/camera/haven_camera/edgetpu.py). See the CAM-14b update above. `test_detection`, `test_adapter_contract`, `test_coral`, `test_shadow`. |
| Tracks and zones | [Tracker](../../../services/camera/haven_camera/tracking.py) associates boxes per camera. [TrackRecorder.observe](../../../services/camera/haven_camera/visit_tracks.py) stores confirmed sightings, segment changes, heartbeats, gaps during visits and spatial facts when configured. | A silent reader stall is distinct from a failed scan. Verify coverage and restart across stalled real-time inputs. `test_tracking`, `test_spatial`, `test_routes`, `test_visits`. |

### Visits and evidence

- [VisitStore](../../../services/camera/haven_camera/visits.py) serializes
  changes by camera and active revision. Signals deduplicate by source
  key or a short fallback window. Ticks settle and close visits. Late
  amendments, restarts, continuations and split or merge preserve source
  facts. `routes.py` derives corroborated links at read time, without
  transferring identity. `set_link` is a library edit with no HTTP caller.
  [VisitFeed](../../../services/camera/haven_camera/visit_feed.py) exposes
  the transactional outbox on `/v1/changes` and publishes short-lived
  `haven/camera/visit` notices to the isolated broker at QoS 1 without
  retention. Consumers must tolerate duplicates. The agent polls
  HTTP. It does not subscribe to that broker. `test_visits` covers
  competing triggers, restart, expiry, failed publish and a broker round trip.
- **Recognition is available in isolated replay.** The audited 0.23.0
  version stopped at library calls. The [replay command](../../../services/camera/haven_camera/face_replay.py)
  now supplies the published calibration, combined masks and
  [socket client](../../../services/camera/haven_camera/face_socket.py)
  to the camera worker. [FaceSelector](../../../services/camera/haven_camera/faces.py)
  and [TrackMatcher](../../../services/face-recognition/app/track_matcher.py)
  operate on a single uninterrupted segment per request. The recorder
  checks the selected sighting and revisions. Shadow receives no socket.
  A review-floor flag alone creates no case.
- **Recording is opt-in for generated replay.** Shadow only maintains
  [EvidenceStore](../../../services/camera/haven_camera/evidence.py).
  The [replay recorder](../../../services/camera/haven_camera/replay_evidence.py)
  can schedule `save_still` and `save_clip` with separate host and
  camera permissions and an explicit local volume. A retained face
  requires the decision ID, exact crop, frame and track. A silent clip
  requires the member ID and a sighting inside its interval.
  [visit_media](../../../services/camera/haven_camera/visit_media.py) and
  [the private route](../../../services/camera/haven_camera/api.py) already
  recheck ownership, revision, expiry and deletion around reads.
  `test_evidence` and `test_visits` cover masks, pressure, interrupted
  writes, erasure and byte access. CAM-14c2 adds [operator limits](../../../services/camera/README.md#bound-visit-history)
  and [isolated recovery](verification.md#bounded-visit-history) for
  visits, links, edits and outbox changes. Expiry defaults off. Keep
  current erasure records separately. [Visit review](../../../services/camera/haven_camera/visit_review.py)
  now handles corrections and erasures in isolation. Production wiring
  must preserve this path alongside the single capture owner.

## Rules and delivery

### What a preview proves

Camera YAML and agent policy have separate owners. Camera settings feed
[SpatialRules](../../../services/camera/haven_camera/spatial.py) its zone,
line and dwell thresholds. `EffectiveCamera.score_threshold` describes
mode overrides, but the worker uses the camera minimum and spatial zone
checks without an agent household mode. The camera executes no actions.

The [agent editor](../../../services/agent/selene_agent/api/camera_rules.py)
compares synthetic cases through `camera_policy.compare` and
`camera_rules.simulate`. A reviewed save changes the registry's policy
revision and targets. It does not publish thresholds to the camera.
`camera_replay` is a separate fixture CLI. See `test_camera_rules`,
`test_camera_policies` and `test_spatial`.

**Original mismatch (CAM-13a).** Use `GeometryTests.setUp()` and
`route([0.61] * 22)` from [test_spatial](../../../services/camera/tests/test_spatial.py)
at the default 200 ms step. Compare a home-mode person rule in `path`
with a three-second dwell and notify action. At noon UTC with fresh home
presence, [the preview](../../../services/agent/selene_agent/autonomy/camera_policy.py)
constructed a three-second fact and returned notify. Replacing that fact
with each actual tracker fact gave history throughout. The worker emitted
dwell at one and two seconds only. Changing `draft.rules[0].when.dwell_s`
from one to three produced a three-second fact at 3,200 ms and the same
agent evaluation returned notify. This checked the two functions with
synthetic observations, without sending anything.

**Resolution (CAM-14h).** With one- and two-second timers the updated
[preview](../../api-reference.md#camera-rules-and-recipients) identifies
the unsupported dwell and shows effective History. A dry-run save in
this state cannot deliver. After configuring three seconds, compare
and save again. The [generated pilot](verification.md#policy-activation)
confirmed agreement at home and away. The check covers configured facts.
A particular visit still needs a reliable track, sufficient dwell, the
requested identity evidence and any other matching conditions. A preview
proves neither an activated policy nor receipt by a device.

### Delivery boundary

**CAM-13d · 2026-12-22 UTC.** The agent checks two authenticated private
responses before recording an alert decision. A policy pin enables polling.
It grants no production authority. The [delivery design](design.md#deliver-camera-alerts)
describes the visit, writer and engine checks. The current shadow worker
issues no grant. Face replay writes isolated history and starts no publisher or HTTP feed.

We reproduced CAM-13a on server `51548a8` before changing the agent.
In a disposable copy of [test_camera_alerts](../../../services/agent/tests/test_camera_alerts.py),
add `"mode": "shadow"` to the fake health response and set `fake.producer`
in a fresh fixture for each row. Keep the exact revision pin, phone consent,
room selection and test clock. Submit the same synthetic person using
`change(fake, object_row(fake.now))`, poll once and dispatch once. This
isolates the gate without assuming a microphone can detect a person.

| Producer | Before, hints / phone / room | After, hints / phone / room |
|---|---|---|
| `fixture` | 1 / 1 / 1 | 0 / 0 / 0 |
| `ha` | 1 / 1 / 1 | 0 / 0 / 0 |
| `microphone` | 1 / 1 / 1 | 0 / 0 / 0 |
| `legacy` | 0 / 0 / 0 | 0 / 0 / 0 |
| `rtsp` | 0 / 0 / 0 | 0 / 0 / 0 |

The [regression checks](verification.md#shadow-and-replay-isolation)
also report zero preview reads and zero deliveries at the digest hour
for shadow, simulated replay and omitted mode. CAM-13d used a loopback double
for production authority. The [pilot verification](verification.md#single-camera-ownership)
now uses a guarded RTSP writer and retained origin fields.
The [activation check](verification.md#policy-activation) uses these fields and the reviewed worker capabilities.

## Clients and controls

The [agent](../../../services/agent/selene_agent/selene_agent.py) owns
the public projections. The [paired router](../../../services/agent/selene_agent/api/pairing.py)
below uses `/api/companion/pairing`. The trusted dashboard has no login.
Its visit, setup and rule calls use dashboard headers and origin checks
without a paired bearer. Phone and display identities remain distinct.
Neither a chat label nor a push UUID grants access.

[Dashboard permissions](../../../services/agent/selene_agent/api/permissions.py)
apply [role dependencies](../../../services/agent/selene_agent/utils/permission_roles.py)
and exact selections through `device_registry.py`. Clip and sound access
require visit access. A setup grant is independent. Android
[Visitors](../../../../havencore-companion-app/app/src/main/kotlin/ai/havencore/companion/ui/today/Visitors.kt)
checks the paired origin and routes to separate sessions. See the
[wire contract](../../../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a).

| Surface | Implemented path and remaining limit | Focused tests |
|---|---|---|
| Setup | [Cameras](../../../services/agent/frontend/src/routes/cameras) calls `/api/camera-setup`. `compose.camera-setup.yaml` supplies separate write authority for `/v1/setup`. The phone's `CameraSetupApi` needs the exact configuration grant. Both support geometry, synthetic walk, publish, restore and pause. Test and swap controls support files and private RTSP inputs. Pausing shadow cannot stop legacy. | Camera `test_setup`, agent `test_camera_setup`, `test_phone_setup`, Android `CameraSetupTest` |
| Discovery and calibration | [Dashboard overview](../../api-reference.md#dashboard-camera-overview) now lists HA cameras and offers opt-in stills without a worker. `/api/cameras` assigns legacy zone labels. Setup discovers HA devices and logical bindings. `/api/camera-calibration` uses ephemeral simulated devices. It cannot calibrate a physical camera or write HA settings. | `test_camera_ha`, `test_camera_calibration`, dashboard simulator tests |
| Camera visits | `compose.camera-visits.yaml` connects [camera_visits](../../../services/agent/selene_agent/api/camera_visits.py) to the private catalog, activity, health, recap, detail and evidence routes. [Camera visits](../../../services/agent/frontend/src/routes/activity) uses `/api/camera-visits`. Only the dashboard can split or merge, with `compose.camera-visit-edits.yaml`. | `test_camera_visits`, `test_camera_health`, `test_visit_recap`, dashboard filters, playback, edits and expiry |
| Personal phone | `VisitApi` and `VisitSession` read `/visits` on a selected camera. People access gates faces. The agent rechecks grants and evidence after transfer. `VisitClip` plays authorized bytes. Recognition health counts come from the mirror. Visit detail is separate from legacy review. | `VisitHistoryTest`, `VisitorsTest`, `test_visitors`, `test_face_review`, `test_face_gallery` |
| Policy and phone alerts | `/api/camera-rules` selects targets. Paired `/camera-rules` separates editor and phone consent. `PushReceiver` handles `camera_hint`, `CameraInbox` reconciles `/camera-alerts`, and `CameraAlertActivity` rechecks the exact delivery, lock and grants. | `test_camera_policies`, `test_camera_alerts`, `CameraRulesTest`, `VisitHistoryTest` |
| Shared display | `RoomAlerts` polls `/display/{assignment}/camera-alerts` with local opt-in. A separately approved tap fetches a current public HA JPEG. [Live tiles](../../../services/agent/selene_agent/api/display_streams.py) use `/display/streams`, HA HLS and `CameraStream` with individual consent. Neither grants private history, visit media or review. | `test_display_alerts`, `test_display_streams`, `AlertPolicyTest`, `RoomAlertsTest`, `CameraStreamTest`, `CameraTileTest` |

**Optional analysis.** [Recap](../../../services/agent/selene_agent/api/visit_recap.py)
can decode an authorized animal clip on demand. The paired
[history question](../../../services/agent/selene_agent/api/visit_history.py)
route `/visits/ask` reads scoped facts through a phone-only tool. No
Android question UI or general chat registration exists. These reads use
parts of [camera_scenes](../../../services/agent/selene_agent/autonomy/camera_scenes.py).
The original audit found no caller for its bounded Glimmer queue.
[Visit analysis](../../../services/agent/selene_agent/api/visit_analysis.py)
now calls `camera_movement.summarize` and optionally `camera_parcels.track`
for one closed visit. The [server profile](../../../services/camera/README.md#selected-visit-analysis)
controls selected views and the clear reference. No annotations are
written to history. Keep this separate from the legacy snapshot routine.

## Verification and handoff

All results below are local to this audit. The [prior rehearsal](verification.md#isolated-release-rehearsal)
also covers `shadow_smoke.py`, `ha_smoke.py`, `visits_smoke.py`,
`rollback_smoke.py` and virtual queue pressure. Those scripts and the
full Android suite were not rerun here.

- **Camera** · 252 passed from the checkout using the [test extras](../../../services/camera/README.md#concurrent-video-ingest),
  disposable PostgreSQL 15, a private Mosquitto socket, generated loopback
  RTSP, pinned CPU and YAMNet models and simulated Coral faults.
  Use `python -B -m unittest discover -s tests -v` in `services/camera`
  with the isolated `HAVEN_CAMERA_TEST_{DSN,MQTT_SOCKET,MODEL,YAMNET}`
  settings and `HAVEN_CAMERA_TEST_LOOPBACK=1`.
- **Face and agent** · [Face runner](../../../services/face-recognition/test.sh)
  passed 245 with four Pydantic deprecation warnings. The agent passed
  406 existing tests plus the five temporary producer probes in offline
  containers with fresh SQL and loopback doubles. Pytest selection under
  `services/agent/tests` was `test_camera_*`, `test_visit*`, `test_face_*`,
  `test_display_{alerts,streams}`, `test_phone_setup`, `test_device_registry`,
  `test_permissions`, `test_pairing`, `test_pairing_access_log`,
  `test_sensor_events`, `test_watch_llm_handler`, `test_trigger_match`,
  `test_companion_face_chain` and `test_mqtt_tool`. No live integration test.
- **Clients** · Dashboard `npm run build` and all 46 [intercepted Chromium tests](../../../services/agent/frontend/tests/dashboard.test.js)
  passed. [Android checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  passed debug assembly, lint with 11 existing warnings, 144 tests across
  the eight classes above and the coverage check for 20 pages and 179
  route references. [Client source](../../../../havencore-companion-app/app/src/main/kotlin/ai/havencore/companion)
  and [tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion)
  use a sibling checkout.

Before a pilot, require a generated stream through the packaged worker
and clients, a single owner across switchback, bounded metadata and
erasure across restore, and independently authorized review and delivery.
The [scorecard](verification.md#scorecard) still needs real-world accuracy,
USB recovery, load, physical playback and accessibility checks under the
[separate rollout decisions](../../next-steps.md#owner-approved-rollout).
No deployment, installation, household access or hardware trial occurred.
