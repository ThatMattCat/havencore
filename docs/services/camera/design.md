# Camera service design

[Owner plan](../../camera-plan.md) · [Coding queue](../../next-steps.md) · [Verification](verification.md)

**Current target.** [Local event recording](../../camera-integration.md#local-event-recording)
keeps live Fluent detection and saves the camera's compressed Clear
video at original quality. Detailed Clear tracking and face matching
start after closure. Earlier in-memory and paired modes remain separate.

**Proposed contracts.** The paths, messages and settings below describe
the intended implementation. See the [production path audit](readiness.md)
for current connections and the [API reference](../../api-reference.md)
for shipped behavior.

[Extension points](#extension-points) · [Settings](#configuration-and-maintenance) ·
[Capture](#capture-and-timing) · [Events](#event-model) ·
[Faces](#face-recognition-and-corrections) · [Sound](#sensors-and-sound) ·
[Rules and vision](#rules-delivery-and-local-vision) · [Access](#access-and-data-lifecycle)

## Service boundaries

Build `services/camera/` in the server repository as a Python package,
with a private FastAPI control API, supervised media workers and a
headless replay command. Start with one Compose service and an optional
isolated Coral worker on the same host. Run one supervisor for the cameras.
Adding API workers must never start a second copy of capture.

```mermaid
flowchart TD
    A[Local camera] --> B[Per-camera stream reader]
    B --> C[Low resolution motion and object detection]
    B --> D[Compressed video ring in RAM]
    B --> E[Optional local sound classifier]
    C --> F[Tracks and spatial rules]
    F --> I[Preliminary visit]
    F -->|Confirmed activity| K[Local Clear event recording]
    D -->|Pre-roll and arriving video packets| K
    K -->|Finalized video| Q[Wait for closed visit and recording]
    I -->|Visit closed| Q
    Q --> G[Detailed tracks and selected Clear crops]
    G -->|People only| H[Existing face service and gallery]
    G --> R[Revise the same visit]
    H --> R
    E --> I
    J[Home Assistant sensors and context] --> I
    K -->|Playable clip| N
    R --> N
    I --> L[Agent rules and delivery]
    I --> M[Optional local scene analysis]
    M --> I
    I --> N[Agent read and review APIs]
    N --> O[Dashboard and authorized phones]
    L --> P[Selected recipients and public room alerts]
```

| Owner | Responsibilities |
|---|---|
| Camera service | Source inventory, streams, buffering, detection, tracking, sound, zones, visit lifecycle, private evidence, rule facts and health |
| Face service | Existing InsightFace inference, gallery, Qdrant namespace, profile lifecycle, decision evidence, review transactions and retention of its own snapshots |
| Agent | Existing HA client and grants, dashboard, paired APIs, devices, owner settings, Selene tools, local vision scheduling, policy, quiet hours and delivery |
| Storage | PostgreSQL for versioned facts and references. Bounded local files for explicitly retained media. One writer per data set. |
| MQTT | Low-volume event and status signals. No frames, credentials, recordings or embeddings in new topics. |

Prefer in-process typed interfaces within a service. Use supervised
processes for blocking decoders, native inference and incompatible runtimes.
Transfer frame references through bounded local buffers with explicit
lifetimes. Keep inference work off the API event loop. A worker crash
must release its buffers and leave unrelated cameras running.
Hold each recovery slot through [decoder shutdown](verification.md#decoder-shutdown).
If cancelled during startup, wait for the process handle before cleanup.
Discard pending input and wait for both pipes to close and the child
to exit before reusing the slot.

## Extension points

Keep the domain package free of FFmpeg, hardware runtimes, network clients
and ORM imports. Give it an injected clock and deterministic ID provider
for replay. Implement adapters behind small, versioned interfaces.

| Module | Consumes | Produces | First implementations |
|---|---|---|---|
| Source | Source reference and requested stream roles | Capabilities, timestamped packets, reconnect boundary | Fixture files, RTSP via [FFmpeg](https://ffmpeg.org/ffmpeg-protocols.html) or [PyAV](https://pyav.org/docs/stable/), degraded HA stills |
| Detector | Masked image, region transform, deadline | Class, score, normalized box, model revision | Recorded boxes for tests, CPU via [ONNX Runtime](https://onnxruntime.ai/docs/execution-providers/), Coral via compiled TFLite |
| Tracker | Per-camera ordered boxes and elapsed times | Track IDs, associations, motion, uncertainty | [Local BYTE and overlap comparison](verification.md#tracker-comparison) |
| Geometry | Projection, tracks, polygons, lines | Entry, exit, direction, dwell, stop and crossing times | Normalized coordinates with per-camera calibration |
| Face matcher | One track and selected regions | Quality reasons, candidates and decision | Existing service through a new internal adapter |
| Sound classifier | Opted-in audio windows | Class scores and intervals | CPU baseline using [YAMNet](https://www.tensorflow.org/hub/tutorials/yamnet) or a compatible local model |
| Visit logic | Ordered observations and configuration | Versioned visits, evidence requests and facts | Deterministic rules with an explicit state machine |
| Scene analysis | Selected evidence and timing map | Validated optional annotations | Local Glimmer, replay stub, future alternate model |
| Policy and delivery | Visit delta, current grants and household state | Decision, reasons, idempotency key and delivery receipt | Dry run, existing agent notifiers and paired pickup |

An installed adapter declares its ID, interface version, supported classes,
coordinate or audio format, model checksum, required devices, configuration
schema, health probe and fallback. Use a reviewed allowlist at build
time. Provide a fixture adapter as the example for contributors. No
arbitrary module names, scripts, shell commands or downloads in user rules.

To add a detector, implement its adapter and manifest, normalize labels,
publish the input transform and test unknown classes, timeout, cancellation
and restart. Run the shared replay corpus against the incumbent. Ship
both revisions until rollback passes. A new camera model should normally
need only a source profile and calibration. A new rule over existing facts
should need only configuration. Change the shared schema when a new fact
has meaning outside its adapter.

The [contributor guide](../../../services/camera/EXTENDING.md) covers
fixture replay, module dependencies, generated API and settings references,
the sample adapter, contract tests and upgrade checks. Keep the
[compatibility table](../../../services/camera/README.md#extending-the-service)
current for service, adapter, model, settings and event versions. New optional
fields must leave older consumers working. For breaking changes add a
parallel reader, migrate on a copy, compare results and announce the
retirement window before removing the old reader.

## Configuration and maintenance

Use one validated schema for UI forms, a local CLI, API input and versioned
YAML import/export. Store immutable revisions and one active pointer in
PostgreSQL. Keep secret references separate from portable settings. Host
limits and access restrictions always apply. For ordinary options resolve
defaults, profile, camera, zone and active mode in that order. Show the
effective value, its source, units, bounds and restart cost. Masks combine
and restrictive permissions win. A rule cannot enable a disabled sensor.

The [dashboard overview](../../api-reference.md#dashboard-camera-overview)
reads the HA registry and states independently of the supervisor.
The agent keeps per-entity still choices in PostgreSQL. Requests use
the HA proxy directly. Worker masks, sensor mappings, shadow ownership
and paired grants do not apply to dashboard stills.

CAM-08e adds [dashboard setup](../../../services/camera/README.md#dashboard-camera-setup)
for prebound shadow cameras. The agent discovers HA capabilities and
the supervisor owns publication. Each edit affects one camera and may
add a reusable profile. The [setup API](../../api-reference.md#dashboard-camera-setup)
keeps configuration separate from history, HA observations and visit edits.
Recording and device writes remain disabled.

CAM-08f uses the [geometry editor](../../../services/camera/README.md#edit-zones-exclusions-and-lines)
to apply the same validation to grid and keyboard edits. A synthetic walk
feeds reliable feet into the spatial evaluator with each revision's masks
and projection. Exclusion names are metadata. A changed polygon replaces
the readers, and evidence reads and encoders keep the revision they
started with through their final database check.

CAM-08g adds a [paired phone editor](../../api-reference.md#paired-camera-setup).
The agent projects one camera from the same private supervisor and
rechecks the independent setup grant before dispatch and after each
response. A short-lived review binds one phone to the proposed change.
The kiosk has no configuration grant.

The [settings CLI](../../../services/camera/README.md#camera-settings-v1)
validates and publishes replay, shadow and
[single-camera pilot](../../../services/camera/README.md#single-camera-pilot)
settings. Validate
this example with the [fixture inventory](../../../services/camera/fixtures/inventory.yaml).
The [private video reader](../../../services/camera/README.md#reader-contract)
runs separately. The CLI does not connect to a camera. The private
[scanner](../../../services/camera/README.md#scanner-contract)
accepts masked substream samples. The
[USB Coral pool](../../../services/camera/README.md#scheduling-and-recovery)
shares one isolated worker across cameras. Shadow video requires the
ONNX model even with Coral selected. On loss, each camera gets at most
one CPU scan per 400 ms of source time within an epoch. Only the
[optional shadow overlay](../../../services/camera/README.md#scoped-usb-for-an-approved-trial)
mounts the host-filtered device directory. The [image test](verification.md#coral-image-and-fallback)
simulates re-enumeration. See the [CPU](verification.md#cpu-detection-baseline) and
[USB](verification.md#usb-coral-results) comparisons. The private
[face selector](../../../services/camera/README.md#face-selection) requires
explicit calibration and a separate private matcher. The agent can [simulate household rules](#replay-household-rules)
offline. Live recognition and delivery remain separate.

```yaml
schema_version: 1
mode: replay
delivery: dry_run
cameras:
  - id: demo_entry
    profile: panoramic_yard
    source: {adapter: fixture, ref: two_arrivals}
    capture: {detect_fps: 5, pre_roll_s: 20, post_roll_s: 8}
    detector: {preferred: fixture}
    recognition: {enabled: false, automatic_enrollment: false}
    audio: {enabled: false, classes: [knock, impact]}
    media: {save_clips: false, save_audio: false}
    zones:
      - id: path
        polygon: [[0.42, 0.38], [0.56, 0.38], [0.80, 1.0], [0.25, 1.0]]
rules:
  - id: path_dwell
    camera: demo_entry
    zone: path
    when: {class: person, dwell_s: 30, modes: [away, sleeping]}
    action: {kind: notify, priority: high}
```

Validate imports offline with size limits, safe parsing, unique IDs, known
options, supported capabilities, valid geometry, concrete targets and
bounded costs. Reject unknown major versions and unsafe combinations with
field-level errors. Exports omit credentials, private endpoints, household
data and device grants. Rebind sources and recipients locally after import.

Use draft, validate, compare on replay, confirm and publish. Save with
an expected revision and reject stale edits. Stage the new worker settings
and swap atomically after readiness. Apply hot changes between frames.
Restart only affected readers for stream changes. Retain a known-good
revision on failure. Stamp visits with the revisions that produced them.
Apply revoked grants, stronger masks and stop requests immediately,
including to queued jobs and existing evidence. Invalidate old derivatives
until safely remasked or expired.

CAM-12b rehearses the [review and restore contract](../../api-reference.md#camera-calibration-simulator)
on an isolated [fake HA number](../../../services/agent/selene_agent/services/camera_calibration.py)
in the agent. Labeled examples specify the minimum sensitivity or
visible duration of each visitor and distraction. Try one step either
way within bounds. Offer a change only if it catches more visitors or
reduces false triggers without worsening the other count. The separate
restore option shows the original results, including any regression.
The simulator never reads a household device, health report or visit.

Physical camera sensitivity and delay changes would require a separate
owner-reviewed HA action. Read capabilities, current value, range and
step afresh. Show the target, exact difference and affected automations.
Apply one bounded change, read it back, and keep the previous value for
an explicit restore if it still matches the expected revision. On a
timeout reconcile before retrying. Replaying stored observations can
predict how a HavenCore rule changes. It cannot reveal events the camera
never sent. Compare device tuning in a separate controlled trial.

Pin dependencies, container images and model files. Document source,
license, format, checksum, supported runtimes, resource cost and a local
rollback artifact for every release. Separate release notes for migrations,
behavior, owner-visible defaults and client compatibility. Upgrade one
adapter at a time. Never mix incompatible embeddings in the same index.
Build a separate candidate collection, compare, then change the active
reference atomically. Keep deletion and revocation effective in both.

## Capture and timing

**CAM-27 to CAM-29.** The [local event recorder](verification.md#recording-and-review-rehearsal)
and in-memory replay are alternatives. In recording mode the main reader
feeds a bounded, independent writer. Do not run live Clear analysis,
the paired face selector or the lossless RGB clip encoder on this path.
The owner uses no exclusion masks. Copy original video for this case
without a masking pass. Refuse that mode on a binding with exclusions.
The [staging tests](verification.md#single-reader-event-recording)
exercise the reader and writer separately from the pilot. The original
time base, PTS, DTS and duration ticks travel with the compressed data.
One segment can cross many ring evictions. Loss or a new reader epoch
requires a fresh keyframe and a separate file. Only the requested
review interval contributes to coverage.

**Guarded capture.** The [0.35.21 recorder](../../../services/camera/README.md#guarded-event-recording)
uses one unmasked, dry-run pilot. The first committed Fluent object
starts a bounded packet queue before any disk wait. Later confirmed
matches extend the tail, even between stored object heartbeats.
Keep intervening packets in memory during quiet time. Release them
in decode order if a subject returns before visit closure. A second
queue can retain an overlapping visit while the first writer drains.
Never wait for a free slot on the Fluent loop. Recheck ownership and
closure at publication. If recording fails, retain the Fluent report.
The [generated checks](verification.md#guarded-event-recording) cover
the capture side. Post-event analysis remains separate.

**Recorded replay.** The [0.35.22 worker](../../../services/camera/README.md#recorded-replay)
is a separate opt-in for the guarded recorder. At finalization, save the
closed revision and queue one job under the recording UUID. The volume
lock serializes admission. The existing single supervisor and pilot
locks limit consumption to one job. Keep the row pending during replay.
On restart, a new writer for the same settings can read a visit from
an older run. Recheck the active writer, closed visit revision, media
ownership, expiry and erasure. Finish under the current settings and
row locks. A new settings publication cancels the queue.

Load the independent CPU sessions before starting the readers. Keep
the live ring out of the replay path. Verify the original, retain only
open descriptors for media access and release the volume lock before
decoding. Use exact MP4 presentation offsets to identify pictures and
recorded observation times to drive the sampling clock. Start new
tracks after holes and segment boundaries. Pause between pictures for
new activity and drain the child before releasing the guard. Keep the
[private outcome](verification.md#recorded-replay) separate from clip
readiness and visit stage. See [recorded annotations](#recorded-annotations)
for publication and recognition.

**Visit storage.** In the [generated rehearsal](verification.md#visit-recording-recovery)
one immutable UUID identifies the recording revision. Its owner is the
visit. The catalog keeps the visit revision at reservation for context.
New tracks can replace all the original members without issuing another
recording or notice. The [store](../../../services/camera/README.md#visit-recording-storage)
reserves the clip budget under the volume lock, then leases a private
staging directory. The writer releases the volume lock during capture.
Publication syncs an index and opaque segments together, then commits
readiness under the current settings and writer checks. Preserve the
UTC anchor for the review interval and the monotonic packet times.
An interval with no decodable prefix can have a full gap.

Keep derived work tied to the recording UUID. Withdrawal applies to
the entire original because removing one subject would require editing
the video. Different visits keep independent copies even when their
review windows overlap. The private reader verifies the catalog,
index and every segment. Client evidence still requires the existing
subject match. The following descriptions of paired recovery and
history-only replay apply to earlier modes.

CAM-14a connects [operator-bound RTSP](../../../services/camera/README.md#private-rtsp-inputs)
to the shadow supervisor. The supervisor resolves the physical role and
its optional timing together. A setup probe uses the same binding in a
short-lived reader. Publication checks the selected streams before
switching. HA supplies independent metadata and cannot initiate capture.
Shadow has no production authority.

CAM-14c checks the [preview epoch on writer ticks](../../../services/camera/README.md#generated-rtsp-visit)
as well as on new observations. A reset closes the interrupted visit
and records a reader gap in the same transaction when space permits.
This keeps a silent source from appearing to have observed an empty
scene. A failed scan has a frame timestamp and breaks the tracking
segment within the current visit. The main buffer has its own epoch.

The private [reader](../../../services/camera/README.md#reader-contract)
and [masked recovery](../../../services/camera/README.md#masked-recovery)
support synthetic checks of pre-roll, timing and stop controls. The
[event store](../../../services/camera/README.md#private-event-evidence)
can retain selected masked media in an isolated rehearsal. Spatial and
timing calibration on hardware remain separate.

- Give each physical camera a stable ID independent of an HA entity rename.
  Resolve the HA device, stream roles, binary sensors and settings
  explicitly. Preserve the existing camera registry and FOV mapping.
  Confirm replacements and invalidate old grants and calibration before
  reusing a source. Keep the existing camera-wide `camera_zones` label for
  routing. A polygon is a separate object.
- Share one reader per requested stream among internal consumers. Check
  connection limits alongside HA snapshots and authorized kiosk playback.
  [Reolink's HA integration](https://www.home-assistant.io/integrations/reolink/)
  documents simultaneous connection limits and model-specific entities.
  The availability of an HA entity does not establish a usable direct
  stream, matching aspect ratios, a microphone or event coordinates.
- Decode the substream for motion and tracking. Test five detection samples
  per second first. Use periodic full scans so motion filtering cannot
  erase a stationary person. Increase cadence for quick crossings within
  the budget. Repeated HA triggers can extend coverage or request a burst.
  They must never block independent capture.
- The [direct motion trial](verification.md#direct-motion-trial) uses
  ten preview samples/s with a one-second periodic scan. Masked local
  change or a candidate can raise inference to the preview rate.
  Track the full scene and, when useful, a close crop. With competing
  motion, give a subject seen only in the crop [one more look](verification.md#fluent-second-look)
  before switching. Apply the same score and association rules to both
  views. Anonymous motion windows can continue across one-minute
  reporting intervals. Only a confirmed object can start a tracker
  visit. The database keeps its existing quiet period and continuation
  policy.
- Buffer the main stream as compressed video packets in RAM, bounded by
  bytes and seconds. Index timestamps, keyframes and codec parameters.
  Start decoding from a preceding usable [keyframe](https://ffmpeg.org/ffmpeg-formats.html).
  Request pre-roll, the activity and post-roll. Preserve gaps if packets
  expired. Discard audio packets before buffering video. The older
  evidence encoder masks and re-encodes selected windows.
- Align presentation timestamps to a per-source monotonic clock. Record
  estimated UTC capture time, arrival time, uncertainty and stream epoch.
  Account for clock drift, B-frame ordering and unequal main/substream
  delay. On a jump, codec change or reconnect, flush and start a new epoch.
  Do not attach a stale frame to a new event. Label HA proxy images with
  unknown freshness when capture time cannot be established.
- Normalize model padding, orientation, cropping, lens seams and aspect
  ratio back to the camera reference plane. In the paired path, map a
  tracked box into a high-resolution frame at the same instant.
  Use calibrated overlap, seam deduplication and a padded head region.
  Verify that the face belongs to that person. Reject uncertain mapping,
  missing timestamps and two plausible subjects. Preserve the scene even
  if identity is unavailable.
- Apply privacy exclusions before detection, annotation, thumbnails,
  analysis, export and playback where exclusions are configured.
  Such a compressed ring can contain excluded pixels. Limit its
  lifetime and readers, prevent spill to disk, and
  disable buffering or require a camera-side mask if those pixels may
  never be held. A masked zone differs from a zone where alerts are quiet.

Use bounded per-camera queues, fair scheduling, timeouts and cancellation
on stop. Drop obsolete analysis first, then sample fewer frames and mark
lost coverage. Reserve capacity for fresh tracks and urgent events.
Reconnect with bounded backoff and jitter. Never replay old footage as a
new arrival. Keep a degraded sensor-only path when video is unavailable.

### Choosing a stream for the front camera

**History-only baseline through CAM-26e.** Use Fluent for the first report. Buffer
compressed Clear packets in RAM during capture. A few seconds of delay
is acceptable for detail. One camera fell behind until the ring
evicted a required keyframe with [one decode thread](verification.md#paced-replay-capacity)
and with [four](verification.md#clear-decoder-threads). Ordinary
recovery still uses a single decode thread. [Separate tests](verification.md#separate-clear-stages)
found that even with no crops, masked preparation and shared CPU
scanning each fell behind. [Parallel resize](verification.md#parallel-clear-resize)
preserved masks and picture ownership but still accumulated lag.
With [heap reuse](verification.md#native-rgb-allocation) in each
experimental child, preparation kept up on both codecs alongside
Fluent. This trades memory for fewer page faults. A [second CPU
detector](verification.md#dedicated-clear-detector) let Clear scan
ready previews without holding up Fluent. In the [combined trial](verification.md#combined-clear-replay)
each stream still admitted one scan at a time. The test child could
prepare the next masked picture while waiting for the crop decision
on the current one. It kept both pictures private and sent only
the requested previews and crops in presentation order. Both codecs
accumulated lag even with searches off. [Timing the overlap](verification.md#combined-replay-delays)
showed that regular scans took most of each chunk. [Parallel calls](verification.md#parallel-clear-calls)
used two Clear CPU sessions for one pending frame. The experiment
kept input order and discarded the whole scan on failure or expiry.
This reduced scan time, but searches still grew the backlog.
[Worker reuse](verification.md#clear-worker-reuse) then sustained
10 samples/s on both codecs with and without searches. Carry the
[tested policy](../../camera-integration.md#cam-24) into private
staging for one generated camera. Share startup across at most
three consecutive two-second chunks of one interval. Keep one
supervised slot through exit and one 10 s deadline including waits.
Flush and reset the decoder, check packet ownership and verify
coverage on every chunk. Close the child on any gap, invalidation,
failure or cancellation. Only the guarded two-pass option shares
startup across chunks in the worker.

Use a broad window around the activity, then build a self-contained
result entirely on Clear.
For a person, select native face views from that same track. For an
animal or vehicle, check masked detail regions and preserve uncertainty.
Verify the interval and coverage before [publishing a revision](../../camera-integration.md#cam-25).
Keep one visit as results improve. Never transfer a face, track ID or
coordinates from one pass to the other. If the interval is ambiguous
or the second analysis loses important coverage, keep the best existing
report.

**Current code.** With zero pre-roll and media and recognition disabled,
the [shadow service](../../../services/camera/haven_camera/shadow.py)
can open the preview alone. [Generated Fluent visits](verification.md#fluent-visits)
confirmed class filtering, measured paths and zone events without a main
connection or external trigger. Count overwritten previews separately from
failed scans when comparing coverage. The [walk launcher](operator.md#one-login-for-the-front-camera)
can check tracking on Fluent alone. Its paired mode opens Clear
and measures relative timing. Ordinary pilot recognition requires
the calibrated paired path. The [stream comparison](verification.md#front-stream-comparison)
did not test a completed second pass.

**Guarded two-pass worker.** Camera 0.35.15 accepts an explicit
[`clear_replay` setting](../../../services/camera/README.md#guarded-two-pass-worker)
for one pilot. Both streams use the same supervisor and owner.
The option requires dry run, disables the broker and writes every
revision to history alone. Keep recording and audio off. Only Clear
can request matching here. A missing main input or unavailable second
detector leaves the first report running.

Since 0.35.17, [Fluent can use a warm Coral](verification.md#fluent-coral-with-cpu-clear).
Start one pool for the approved camera before opening readers. Keep it
through quiet periods. A failed tile invalidates the whole scan. Record
the producer of the completed retry, even if the delegate has already
reconnected. A rate-limited sample is a gap. Keep the visit and discard
any replay interval that would bridge the gap.

[One background consumer](../../../services/camera/haven_camera/visit_replay.py)
drains intervals from committed Fluent updates. Clear copies the
detector settings with CPU selected while the writer retains the
original camera binding for ownership and mask checks. Give Clear two
dedicated CPU sessions and one pending scan. Recovery, scans and face
lookups run independently of Fluent. Serialize catalog checks, final
comparison and publication with the Fluent writer. A stale revision
keeps the current report. Recheck pending work on quiet ticks and
after maintenance. On shutdown invalidate pending work, empty the
ring and wait for readers and recovery before releasing ownership.
See the [generated checks](verification.md#guarded-two-pass-worker).

**Interval recovery.** [ClearReplay](../../../services/camera/README.md#buffered-clear-activity)
pins a current Fluent trigger to both reader sessions and epochs. Its
only input from tracking is the time interval. The caller supplies
neighboring activity and a skew margin. Refuse overlapping padded
windows. A Clear picture already covering the start can extend the
window back to its presentation time within the same epochs and clear
of the previous window. Decode dependencies stay private. Recheck
the view and masks around callbacks and retain only the measured end
of coverage across chunk boundaries. The [generated trials](verification.md#clear-activity-windows)
tested delayed decoding and gaps. When the reader slews its clock
forward by 1 ms, replay extends the preceding span only if consecutive
presentation timestamps and measured duration prove adjacency in the
same reader epoch. Keep paired selection and packet times unchanged.
Real view alignment remains unverified.

**Private visit staging.** [VisitReplay](../../../services/camera/README.md#private-visit-staging)
opens on a committed Fluent match. Overlapping arrivals share the
growing interval. Independent bursts can complete under one visit ID
after all tracks have ended and an empty scan establishes separation.
A split during a track, a coverage gap or an unresolved edge invalidates
the candidate. Keep the preliminary visit available throughout.

Both ends of the Clear activity need an empty scan. Check the original
member set under the writer lock and reject a neighboring visit in
the padding. Every saved Fluent observation and each member's last
confirmed match must have a single consistent Clear track of the same
class within the configured skew, with box intersection over union at
least 0.35 in the common view. Two members cannot claim the same track.
These conservative checks can veto a replacement. They grant no
identity and the candidate contains no cross-stream association.
An additional confirmed Clear track must have a measurement inside the
activity itself. The [generated checks](verification.md#private-visit-staging)
leave history and delivery unchanged.

| Choice | What it can establish | Cost or limitation |
|---|---|---|
| Fluent alone | Motion, confirmed people, paths, stops and crossings | Keep periodic and close scans. At these sizes a feature 100 pixels wide on Clear spans only 20 on Fluent for equal framing. Test native detail against the camera's quality gates before ruling it in or out for faces. |
| One Clear decode | Detect on a small copy and select native pixels from the **same picture** | Avoid a second feed and the need to estimate relative delay. Decode dependencies still cost CPU even when sampling. Check capacity and frame drops under load. |
| Fluent triggers independent Clear analysis | Replay the buffered activity and replace the preliminary result with complete Clear tracks and their own evidence | Must bound the backlog and separate neighboring visits. A face in that window has no proven link to a Fluent path. Starting late, sampling only keyframes or taking one snapshot can miss a short pass or a later useful view. |
| Project Fluent boxes onto Clear | Reuse the existing selector with less continuous main decoding | Requires verified common crop, orientation and seam, bounded timing error and unique ownership. A second detector on Clear can reject a bad crop but linking two sets of detections still requires proving which person is which. |

**Same-picture replay.** [ClearTracks](../../../services/camera/README.md#independent-clear-tracks)
opens an independent scanner and tracker on the interval. The worker
masks the native RGB plane before resizing and reapplies the mask at
preview resolution. During a scan only that native RGB picture can
supply crops. The child may prepare one more picture ahead.
A 7680 × 2160 picture takes 47.5 MiB. Its 1536 × 432 copy fits the
existing 8 MiB preview limit. Other decoded pictures still contribute
to the coverage check.

One private pipe serves a single camera, session and epoch. Request
regions on the exact sequence before advancing the decoder. Use the
original presentation time for motion and tracking even when packet
sequence goes backwards. The [selector](../../../services/camera/haven_camera/faces.py)
and replay share the reliable person and overlap checks. A gap ends
tracking for this interval. [Generated checks](verification.md#independent-clear-tracks)
found that halving the sample rate lost the moving return.

**Recognition within Clear.** In the [guarded rehearsal](verification.md#recognition-within-clear)
the staging consumer requests a native head only for a reliable person
whose foot is outside the masks. Every person detection still participates
in the overlap check. The preview, track measurement and masked crop
must share a single Clear packet stamp. Recheck the retained packet
around the socket call. Compare quality only within the same track
and uninterrupted segment. A usable miss followed by an identification
withholds the name. Different model or gallery revisions across replies
invalidate the interval. The last reply cannot establish that a gallery
is still current at publication.

The private result points directly to a Clear measurement. This allows
matching to finish after departure without a Fluent association, a live
membership exception or a second decode. The decision retains no pixels.
The [live writer](../../../services/camera/haven_camera/visit_tracks.py)
still requires an active paired member.

**Atomic visit revisions.** Only the queue that produced an intact
[staged interval](../../../services/camera/README.md#atomic-visit-revisions)
can publish it. Use an independent recorder for Clear measurements.
Apply the usual segmentation, bystander, mask, gap, spatial and path
limits while every detection is available. Each Clear subject needs
a measured path. Compare the retained Fluent sample times with the
safe Clear measurements before simplification, within the configured
skew. Reject a missing point or a shorter stored series. Require an
extra subject, a path gain, a supported animal refinement or a useful
face. Keep the whole first pass if the result loses known animal
detail or would supersede existing faces, spatial facts or media.

A [single writer transaction](../../../services/camera/haven_camera/visit_publication.py)
locks settings, the camera writer and the original visit. Recheck
the expected revision, reader sessions, epochs, mask, expiry, guard,
neighboring visits and all original object rows in the interval. A
retry against a newer revision requires an unchanged interval. Hold
off after regrouping. Only ended Fluent members can be superseded.
Keep their observations and paths under the original retention and
mask rules. The current member view excludes those rows across
history, paths, recaps, review and media reads. Keep activity bounds
on the original visible input times until a grouping edit.

Insert fresh Clear members, selected sightings, exact decisions and
paths together. Preserve gaps, sensor rows, unrelated live tracks,
the visit ID, clock and lifecycle. Emit one history-only amendment
under the existing feed cursor. Failed writes roll back that cursor
too. The [read checks](verification.md#atomic-visit-revisions) cover
a request spanning commit. An old path revision requires a fresh
read. The two-pass worker never requests delivery.

**Serving a revision.** Camera 0.35.16 derives the [report stage](../../api-reference.md#two-pass-visit-reports)
from the original camera settings, visit state and current object sources
in the read transaction. This describes what was published, independent
of queue progress. Supply original object times separately until regrouping
so the agent can combine them with visible signals and gaps. Keep the
revision counter private to dashboard edits. The phone uses the existing
opaque path version. [Generated snapshots](verification.md#two-pass-agent-reads)
exercise both readers across replacement.

**Dashboard refresh.** [Camera visits](../../../services/agent/frontend/src/routes/activity)
rechecks access and the applied history query from the first page.
It keeps the expanded camera and visit ID, replacing the summary and
detail together. If detail overtakes a filtered row, retry the read once
to verify membership. Each new path version starts with a fresh page.
Keep the selected point only on the same member and anchor, with the
same anchor time, offset, coordinates and stroke boundary. A withdrawn
recording releases its local URL. [Browser checks](verification.md#two-pass-dashboard)
cover interrupted reads, filter changes, corrections and access loss.

**Review and deletion during replay.** The [guarded writer](../../../services/camera/README.md#review-and-deletion-during-replay)
checks the active inventory and settings, member paths and mask
revision, moves and erasure ledger under the publication locks.
After inserting a report with face decisions, request a short hold on
the original [model and gallery revisions](../face-recognition/README.md#private-track-matcher).
Since profile deletion can hold the gallery lock while calling camera
erasure, the listener declines a contested hold. Roll back on failure.
Release the socket after the transaction. This assumes one local face
process and the existing gallery write lock.

The review writer takes the exclusive settings lock. Only a closed,
current member with matching, unexpired evidence can offer a review.
Clear evidence must also agree with the retained path mask. Review
proofs bind the visit revision. A concurrent improvement invalidates
an older proof. A correction that commits first survives a retry on a
disjoint interval.

The private replay ID records a replacement interval through grouping
edits. When a current member expires or loses its path through erasure,
withdraw hidden paths of the same class in that interval. This can
remove multiple archived paths. It does not identify a Fluent person
or affect another current subject. [Recovery](verification.md#review-and-deletion-during-replay)
also checks the latest permitted media IDs and deadlines even if the
visit revision never changed.

**Distant objects, offline.** The [optional search](../../../services/camera/README.md#distant-animals-and-vehicles)
compares successive masked luma images up to 640 × 180. Use the
camera delta. Ignore a change over a quarter of the image. Require
12 changed pixels in a 40 × 40 cell on a 20-pixel stride and two
successive peaks within 20 pixels on each axis. A Fluent peak can
open an interval in the experiment. Clear independently locates its
own peak. The worker returns at most one 512 × 512 square per sample,
four per second. Even a weak person box in the last scanned preview
takes priority. A quiet sample cannot clear it.

Filter the crop by enabled classes, model support and camera score.
Only animal and vehicle rows can enter the Clear scan from this crop.
Project into the same native picture and merge before tracking.
Overlapping alternatives at IoU ≥ 0.5 that disagree on type suppress
the detail. As in [wildlife encounters](#wildlife-encounters), require
two times at 0.80 or better. Here both must belong to one reliable
Clear segment. An unsupported, missing or conflicting type anywhere
in the segment, or a start outside the 32-sighting trail, leaves the
broad class. A later contradiction withdraws the provisional suggestion.
See [generated results](verification.md#distant-objects). No live gate,
identity, persistence or API changes.

**Timing depends on the claim.** Live tracking needs ordered samples,
elapsed time, freshness and explicit gaps within its source. Rewind needs
a decodable packet history. Neither needs the offset between feeds.
Choosing the right visit for replay still needs a bounded time window
and evidence that it covers the event without conflating adjacent visits.
Attributing a separate picture to a path or synchronizing that path
precisely with other footage requires a measured offset between feeds.
The paired walk measures relative arrival, which includes
preview decoding on one side and packet receipt on the other. It cannot
give both capture delays or establish a common field of view. The paired
selector still requires measured delays and uncertainties on both roles
and limits frame separation plus both errors to 80 ms. Packet jitter
tolerance only controls when the ring breaks the decode chain.

## Recorded annotations

The [recorded report](../../../services/camera/README.md#recorded-reports)
uses the same reliable segments, overlap checks, face decisions and
path simplifier as the earlier Clear replay. Capture retains the original
video without overlays. The recording starts at the confirming Fluent
timestamp minus pre-roll. Subtract the configured tail from its exclusive
end to recover the last confirmed activity time, including matches between
heartbeats. A zero-second tail includes the last millisecond. Only a
reliable segment measured during activity, with 200 ms of timing tolerance,
can start face selection. That segment can continue into the tail.
The matcher receives native head pixels from the exact picture that
produced the detection. Nothing in the result pairs a Fluent track with
a Clear identity.

**Time and gaps.** Within a single file the reader can advance its
clock offset by 1 ms. As in ring replay, assign that millisecond to
the prior picture only when the prior PTS plus its exact duration in
source ticks equals the next PTS. The [presentation iterator](../../../services/camera/haven_camera/recording.py)
drives both gap accounting and tracker resets. It leaves packet times
and bytes intact. Never infer coverage from a nominal frame rate.
A new file always starts a separate tracker. A missing detection breaks
the reliable segment even if the tracker recovers the same object.

**Catalog.** In the same transaction as the visit amendment and job
outcome, store one `camera_recording_boxes` row per new measured member.
The row identifies the original recording UUID, publication revision,
member UUID and object class. Each sample in presentation order is
`[ms, sequence, segment, start, [left, top, right, bottom], score, detail]`.

- `ms` is relative to `camera_recordings.start_ms`. Add that offset to
  `review_at` for UTC. A path point instead uses its anchor observation's
  time. Add the anchor's `timing.observed_ms` to the point offset and
  subtract the recording start for the same playback clock.
- `sequence` counts original packets from one across files in decode
  order, including keyframe lead-in. It can decrease between displayed
  pictures. Use the indexed PTS and time base for media seeks. Honor
  the review window, missing intervals and `start` flags. Draw no
  predicted boxes. Samples retain breaks and positions even after
  simplification of the separate path to 128 points.
- Coordinates are normalized to the full image. The class score is
  independent of recognition. Optional detail requires consistent
  animal or vehicle votes and two scores at least 0.80. For longer
  segments, recorded replay can retain a type confirmed before the
  start left the 32-sighting trail. Every later match must agree.
  Unknown or conflicting detail stays null.
- Resolve identity from `camera_reviewed_faces` through the current
  Clear observation on this member and reliable segment. Never extend
  an identity across segments. No names or gallery IDs appear in a
  series. A correction may advance the visit beyond the publication
  revision. Recheck the current visit, membership, grants, path, media
  state and deadline on every future playback read. Neither a recording
  UUID nor an old revision grants access.

Expiry and erasure remove series through the recording and path foreign
keys. A grouping edit blocks the original. Use the private index and
current visibility checks even while file cleanup is pending.

**Playback clock.** [Camera 0.35.24](../../../services/camera/README.md#recorded-playback)
cuts parts at file and gap boundaries and bounds each decode. It seeks
back to a keyframe and verifies each requested picture against
`(pts - first_pts) × time_base`. Decode-only lead-in and references stay
private. Trim the visible interval to the requested review clock. At a
rounded overlap the newer picture starts at its measured time. Set MP4
PTS to that visible start minus the part start, in milliseconds. Resizing
uses the entire image. Each file can have its own dimensions.

The [index](../../api-reference.md#recorded-visit-playback) lists these
half-open intervals and missing time. No black frames or duplicate
pictures fill gaps. Optional measurements must match the exact packet
ordinal and time. Each sample ends with its own picture. Preserve
separate strokes even when a later measurement resumes on the same
member. A size cut can split a continuous stroke between two parts.

Use the agent's existing path version and the current recording UUID
together. A new publication or correction supersedes the version.
Withdrawal can also occur without a revision change. Recheck the
reference and caller after transfer. The agent projects names only for
authorized readers, using the current reviewed decision on a measured
picture within the reliable segment and a fresh profile lookup.
The recording and private series stay free of names.

## Event model

Keep facts, identity decisions, human review and interpretations separate.
Persist compact state transitions and selected evidence. Most frame boxes,
PCM samples and intermediate vectors should expire in memory. For
[event review](../../camera-integration.md#cam-29) keep a bounded set of
measured Clear boxes keyed by recording, presentation time, track and
segment. Associate the original video with the visit independently of
replaceable members. Resolve names at read time. Withdraw affected
video and annotations together on erasure or expiry.

| Record | Stable data and invariants |
|---|---|
| Observation | Internal ID, schema version, camera, stream epoch, source, opaque source event ID, observed and received times, kind, class, score, box or interval, producer revision and validity. Preserve the original HA ID even when it is a timestamp string. |
| Track | One class instance in one camera epoch. Start, last seen, trajectory, zone transitions, evidence links, confidence in association and end reason. IDs are never recycled across restarts. |
| Visit | ID, revision, state, start and end, member tracks or sound observations, linked cameras, route, coverage gaps, relevant context, rule facts and split or merge history. Can have zero or many people. |
| Evidence | ID, media kind, source interval, track and exact crop coordinates, protected storage key, digest, mask revision, expiry, deletion state and owners. Never expose paths in the new API. |
| Decision | Track ID, evidence IDs, model and gallery revisions, quality factors, result, optional person link and reason. A separate append-only correction supersedes an earlier decision, subject to erasure. |
| Delivery | Visit, rule, escalation, recipient, authorization revision, expiry, deduplication key, attempt and disposition. Keep sensitive content outside delivery logs. |

Track lifecycle follows tentative, active, briefly lost and ended. End
on timeout, exit or stream reset. During an ambiguous crossing, split
or keep separate hypotheses and withhold identity until confirmed again.
Physical continuity can preserve a name when someone turns away. A time
window, clothing, presence or a shared visit cannot transfer one.

The [tracker v1 contract](../../../services/camera/README.md#tracker-v1)
separates physical tracks from uninterrupted runs of reliable sightings.
Pass only current person associations with the same nonempty `identity_key`
to a face selector. The key includes the segment start sequence. On
uncertainty, invalidate pending identity work for the old segment. Keep
the detector manifest on each sighting since fallback can change it
without resetting the stream. Face ownership and alignment still require
independent checks. The [CAM-05d tests](verification.md#track-face-selection)
exercise those checks with synthetic input. Associate a decision with
the full segment key and its source timestamps when recording a visit.
Keep a missing decision distinct from a usable face that missed the gallery.

Visits open on evidence, update while active, settle during a configurable
quiet interval and close at expiry. Bound long visits with linked segments.
Use a limited reorder window. Late evidence can amend history without
repeating an expired alert or overwriting a correction. Start with one
camera. Link across cameras only with configured adjacency, plausible
travel time, direction and corroboration. Keep ambiguous links separate
and reversible. Derive speed only with a calibrated ground plane and
reliable times. Otherwise report direction or stationary time.

The optional [spatial evaluator](../../../services/camera/README.md#spatial-rules)
uses bottom-center points on ordered reliable matches before visit
compaction. Test both masks in source coordinates before projecting
feet into the zone plane. Confirm polygon sides using separate margins
and persistence. Intersect measured steps with finite directed lines.
Keep the crossing time separate from the confirmation time. A missed
interval breaks continuity, so a later sighting must establish occupancy
again. A fixed anchor distinguishes stopping from a series of small steps.
Commit the [facts](../../api-reference.md#private-camera-visits) with
the confirming sighting, then advance in-memory state. Mode, scheduling
and delivery decisions remain separate.

The [object path](../../../services/camera/README.md#measured-object-paths)
uses the same reliable matches in source coordinates even when spatial
rules are off. The writer stages up to 128 samples per active track.
An existing visit revision commits changed paths alongside the selected
observations. Each path follows its member through moves and is anchored
to a measured observation in that member. Recheck both host and camera
masks before simplifying. Suppress ambiguous intervals independently
of face decisions. The [private read](../../api-reference.md#private-camera-visits)
requires a matching visit revision and never supplies identity or media.
Path erasure follows visit retention and the owner and profile ledger.
The [agent projection](../../api-reference.md#measured-path-playback)
uses an opaque visit version on both clients. History permits the
diagram. Clip and people access remain independent. Recheck even a
paused path because a mask change can invalidate it at the same version.

CAM-07b adds [directed routes](../../../services/camera/README.md#cross-camera-links).
Index each configured crossing with the confirming observation in the
same writer transaction. The shared supervisor session scopes monotonic
times across cameras. Private reads look in both directions for a unique
same-class candidate across all routes before checking corroboration.
Each endpoint retains its own visit, member and decision evidence.
An [edit](../../../services/camera/haven_camera/visits.py) locks both
writers in camera order and records the observation pair. A later split
can separate an arrival from its supporting sensor. Recompute from current
membership and the original settings on each read.

### Transport and recovery

Store a visit revision and its outgoing event in one database transaction.
Deduplicate upstream events by source, camera and opaque event key with
a bounded fallback for missing IDs. Preserve distinct subjects. Consumers
deduplicate by event ID and ignore superseded revisions. Allow catch-up
by cursor over the private API. On restart terminate uncertain tracks,
recover unfinished jobs and reconcile pending deliveries without replaying
stale alerts.

CAM-05e implements [local visit history](../../../services/camera/README.md#visit-history-v1)
and [private reads](../../api-reference.md#private-camera-visits).
The [CAM-05f supervisor](../../../services/camera/README.md#shadow-service)
authenticates service requests and sends lightweight `haven/camera/visit`
notices only to an isolated Unix socket broker. Registration with the agent
[normalizer](../../../services/agent/selene_agent/autonomy/sensor_events.py)
remains separate. [Camera delivery](#deliver-camera-alerts) uses the
authenticated change cursor directly. An example notice with synthetic identifiers follows.

```json
{
  "schema_version": 1,
  "event_id": "14a88ce6-82fe-44fa-983f-55860a393808",
  "visit_id": "1e854833-0881-4d2d-8ceb-fb0b2496b105",
  "revision": 3,
  "change": "updated",
  "camera": "demo_entry",
  "observed_at": "2030-01-01T12:00:00Z"
}
```

Look up the authoritative revision privately before acting. Reject
malformed, stale or unknown notices. Use a separate versioned health feed
with per-camera timestamps, expiry and offline status. Keep health out
of triage. Use the [private preflight](preflight.md#triggers-subscribers-and-owners)
to inventory existing subscribers to `haven/face/trigger/+`,
`identified`, `unknown`, `no_face` and `status` under `haven/face/`.
Preserve the [legacy contract](../face-recognition/README.md#mqtt-contract)
through an adapter during migration. Only one path may cause capture,
gallery writes or alerts for a given camera and event. Respect disabled
and owner-edited routines.

## Face recognition and corrections

CAM-14d connects [generated paired video](verification.md#private-face-replay)
to the read-only [matcher socket](../face-recognition/README.md#private-track-matcher).
Shadow never runs recognition or writes decisions. In replay and the pilot the camera
worker binds the published settings and inventory, recovers masked
views outside the scan lock and reacquires the lock before validating
and saving changes. The matcher sees a logical camera, request ID
and padded head regions. The pilot also sends the current run UUID. The recorder owns the mapping back to the visit,
member, uninterrupted segment, observation, selected frame and crop.
Keep the returned model and gallery revisions with that decision. A
continuation visit needs fresh evidence even for the same physical track.
Synthetic HA input labels can support route tests in replay. The HA
report inlet is confined to shadow.

### First migration

Add explicit outcome, quality reason, source ID and review eligibility
to new records. Align startup migration and fresh PostgreSQL initialization.
Share one eligibility predicate across the service and the paired SQL
reader. Apply it **before** pagination, counts and write claims. Do not
reuse it silently for retention or bulk deletion.

| Observation | Review behavior |
|---|---|
| Capture failed or unavailable | Health and coverage gap, never a face review |
| No face, obscured face, too small, blurred, poorly exposed or unsuitable pose | Activity only with the most specific supported reason |
| Detector rejected or owner flagged a false detection | Diagnostic or dismissed activity |
| Clear face, reliable match | Named track, correction available |
| Usable face, conflicting or borderline evidence | Optional possible-match review without asserting the name |
| Clear unmatched face | Eligible once per unresolved track with a reviewable photo |
| Removed identity, missing photo, expired evidence or indeterminate legacy record | No automatic enrollment or new stranger alert |

For legacy rows use the known no-face signature (zero quality, null
confidence and no person) conservatively. A null match score can also
mean an empty gallery. Preserve labeled, confirmed and rejected history.
Treat orphaned or contradictory evidence as uncertain. Never recreate a
deleted profile, relabel from time alone or rewrite historical scores.
Keep `no_frames` separate. Preserve old reads and receipts while updating
both clients, recent-visitor tools, last seen, rescans and review writes.

### Quality and matching

Require sufficient source pixels, eye separation, landmark reliability,
detector confidence, usable pose, sharpness, exposure and unobstructed
features before matching. Measure on the original crop. Rank remaining
views for quality and diversity. Test candidate minimum widths of 70,
85 and 100 pixels by camera and day or infrared mode. Do not deploy a
global cutoff from synthetic examples. A single weak frame should not
prevent a better one later.

Compare distinct views of the same track. Rank **different people** by
aggregating references per identity. Fetch enough neighbors to distinguish
the runner-up from duplicate references of the winner. Require calibrated
similarity, separation and agreement. Handle an empty or single-person
gallery explicitly. Display scores as similarities. Keep the
existing match threshold as the starting control. Ambiguity means abstain.
Before tracking ships, decline mixed-person bursts instead of averaging.

Use the same subject selection for live capture, confirmation, enrollment,
rescans and rebuilds. Preserve panoramic tiling. Recheck the exact saved
region and image digest. If the subject is ambiguous, request selection
or decline. Preserve the separate, non-persisting phone `/api/identify`
path. Do not use estimated age or sex for identity or policy.

### Visit corrections

CAM-14e2 keeps [visit reviews](../../../services/camera/README.md#review-generated-visits)
with the camera catalog that owns the bytes. Copying them to household
detections would bypass per-camera history grants. Reuse the existing
action and receipt checks with the [visit route](../../api-reference.md#visit-face-review).
The agent locks the paired grant and selected profile during a write.
The camera locks the volume before the settings row and appends a decision
and a history-only visit revision together. Detail, person filters and
route checks use the effective decision. Owner labels never transfer
between sightings. A profile deletion locks the profile first and
requires camera erasure before the face transaction commits. Retry after
a lost acknowledgement. Superseded identities and the associated review
records remain subject to erasure and history expiry.

### Human review

Serialize changes in the face service with an expected revision and
idempotent request ID across dashboard, phone and maintenance jobs.
Check photo availability and ownership before profile creation. Distinguish
label, dismiss, correct, add reference and undo. Introduce label-only
behavior through a versioned action, keep existing clients informed of
the legacy confirm-and-enroll behavior and verify the recorded receipt.
Allow learning only from the chosen, verified subject with appropriate
permission. Keep automatic improvement off for the new path by default.

CAM-09a implements [gallery coverage and suggestions](../face-recognition/README.md#gallery-coverage-and-suggestions)
in the face service. Protect primary and approved examples from automatic eviction. Detect
near-duplicates, prioritize missing conditions, cap suggestions and retain
provenance. Quarantine questionable automatic additions. A correction
must retract derived bad references and re-evaluate affected decisions
without generating new alerts. Reconcile database, vector and file
operations after partial failure. Use stable keyset pagination with a
high-water mark for a rescan, even when a full page has no matches.
Make progress, cancellation, dry run and per-reason totals visible.

CAM-09b adds [guided enrollment](../../api-reference.md#guided-enrollment)
with one voluntary HA still and short-lived in-memory review. On personal
phones require the exact camera snapshot grant, people review and the
separate guided enrollment grant. Existing suggestions stay within
household review. Only explicit approval adds a reference in either flow.

## Sensors and sound

CAM-06a connects [explicit HA bindings](../../../services/camera/README.md#home-assistant-inputs)
to the supervisor's existing writer. The agent resolves registry entries
and checks their device IDs on startup, registry changes and reconnect.
Only logical inputs and fresh changes reach the [private inlet](../../api-reference.md#private-camera-visits).
The writer records overlapping classes as distinct observations in the
same camera visit, with no inferred tracks. HA reconnects affect input
health independently of the video epoch. The sensor-only adapter uses
epoch one within the fenced writer run. No capture or delivery flows
back from this observer. Presence, rule evaluation and audio are separate.

Map HA person, animal, vehicle, general motion, doorbell, contact and
presence events into observations with freshness and availability. A
binary sensor cannot count people or locate them in a frame. Correlate
an overlapping generic motion event with a more specific event without
suppressing simultaneous classes. Keep other motion available for quiet
counts, diagnostics or an explicit rule. Vehicle and animal events do
not require a face request. Allow enriched camera-native crossing or
linger facts if discovered. Keep the software geometry available regardless.

CAM-06b adds [local sound](../../../services/camera/README.md#local-sound)
in shadow mode. An isolated reader per opted-in microphone handles
decoding, overlap, level gates and CPU inference. The supervisor accepts
only a fixed [window report](../../../services/camera/haven_camera/microphone.py).
It queues up to 16 selected onsets for the camera's existing writer and
expires events after two seconds. It uses epoch one for sensor-only
cameras and the current camera epoch otherwise. For paired fixtures
the microphone and substream use the same monotonic playback origin.
The estimated observation time is the 975 ms window midpoint, with
up to 487.5 ms of placement uncertainty plus unknown upstream delay.
Echo suppression uses a model score. No playback session data crosses
into this service.

CAM-06c adds [window grouping and sighting context](../../../services/camera/README.md#sound-and-video-timing).
The supervisor assigns a common opaque ID to same-class reports from
distinct microphones in one configured listening area when their windows
share an interval. Each existing writer persists its source observation
independently. The private read derives nearby video from the same visit
and epoch, using its saved settings, optional local zone and tracker
timestamps. It withholds a link for gaps and ambiguous or uncalibrated
timing. A sound group carries no location, identity or causal claim.
Sound groups provide no corroboration for cross-camera routes.

CAM-14g adds [pilot sound](../../../services/camera/README.md#pilot-sound)
through the same disposable classifier. The published inventory binds
one additional RTSP endpoint to the opted-in microphone. Resolve the
endpoint once, after recovering the exclusive writer. Check the guard
and writer before each connection and again on database writes. Loss
of an audio session discards overlap and queued reports. The supervisor
retains the per-class cooldown across retries and keeps scanning video.
Loss of ownership stops both readers. No setup or HTTP audio inlet exists
on the pilot.

The first decoded audio block establishes a host arrival clock. Compare
subsequent timestamps with the decoded sample count, allowing 5 ms.
Reject more than one second of divergence from host time. The upstream
delay is unknown. Even an overlapping calibrated video sighting cannot
establish shared playback. Give each pilot onset a fresh group ID and
withhold the sighting link. The [generated checks](verification.md#pilot-sound)
cover this distinction and opt-out with a queued onset.

Use one opted-in microphone input per camera. If a stream carries audio
by default, drop it before analysis or storage unless authorized. Bind
analysis to that source, separately from kiosk playback and voice sessions.
Decode short overlapping windows locally, resample to the classifier's
input format and measure the ambient floor. Combine relative level and
class confidence with minimum duration, persistence, hysteresis and a
cooldown per sound type. Support a separate loud-change trigger so an
unclassified event stays unclassified. Never label a relative sample
level as calibrated sound pressure.

Map supported classes to the [owner's sound choices](../../camera-plan.md#rules-worth-shipping).
Verify class availability and accuracy individually. Use opt-in quiet
periods and per-camera thresholds. Flag wind, rain, clipping, silent
feeds and possible echo from HavenCore playback. Correlate repeated
microphone detections within clock uncertainty. Pair a sound with the
nearest relevant track or buffered scene by time and zone. Keep sound-only
events when video is missing. A nearby sound does not identify its cause.

Discard PCM after classification. Store only permitted labels, scores
and times. No continuous speech recognition, speaker identification,
transcripts or raw audio retention. The first saved clips are silent.
Stop and clear samples and queued work on opt-out. Treat future saved
audio as a separate design and consent change.

## Rules, delivery and local vision

Evaluate ordered, bounded conditions on structured facts first. Support
class, count, area, line direction, dwell, local schedule, known or
unresolved identity, household mode, contact changes and missing inputs.
Use timezone-aware schedules and test daylight saving changes. Specify
precedence, a default action and behavior when presence is stale. Show
the matching rule, input facts, suppressed alternatives and cooldown in
the dry run. No user-provided executable expressions.

Keep the [autonomy engine](../agent/autonomy/cameras.md) responsible for
quiet hours, rate limits and delivery. Escalate a significant new fact
on an existing visit. Update an existing notification when supported.
Key duplicate suppression by visit, rule, subject or escalation and
recipient. A generic zone cooldown can hide a second person. Validate
authorization again at dispatch. Stop retries after expiry and distinguish
submission from receipt or acknowledgement. Keep a lost response from
causing duplicate sends.

Provide quiet history, digest, personal notification, priority delivery
and approved public room announcements. Use content-free hints and
authenticated pickup for private phone data. General push, MQTT, speaker,
Signal and HA routes receive only content explicitly allowed for those
destinations. Do not forward a legacy snapshot link as private media.
Time-sensitive rules operate without a scene description.

### Replay household rules

Run the [agent simulator](../../../services/agent/selene_agent/autonomy/camera_replay.py)
from the server checkout with Python 3.11 or newer, Pydantic 2 and local
time zone data. It prints the seven [camera examples](../../camera-plan.md#rules-worth-shipping)
at home, away and during sleep. Add `--json` for the facts, local time
and offset, mode source, ignored presence readings, first failed
condition or suppression reason per rule and remaining cooldown seconds.

```sh
cd services/agent
python -B -m selene_agent.autonomy.camera_replay tests/fixtures/camera_rules.json
```

Try a copy of the [example policy](../../../services/agent/tests/fixtures/camera_rules.json).
For example, raising the gate threshold above 30 seconds leaves the
sample in history. The CLI accepts up to 256 KiB and 128 unique rules.
It reads only the policy and uses synthetic visits. There are no live
inputs, settings writes, recipients, delivery calls or saved cooldowns.
The agent policy accepts the camera v1 dwell rule shape. Its additional
conditions belong to the agent and do not change camera settings.

The [evaluator](../../../services/agent/selene_agent/autonomy/camera_rules.py)
takes a policy, a context with an explicit decision time, a private v1
visit snapshot and the triggering observation ID.

- Supply one occupancy estimate per independent whole-house source.
  A manual mode wins. Otherwise fresh estimates must agree. A home
  estimate becomes sleeping during the local sleep window. Away stays
  away. Ignore unavailable, future and older readings. The example
  accepts ages through 300 seconds. Conflict or no usable input yields
  `unknown`. Only rules listing that mode can match it. A rule can also
  require a specific presence status, including stale or missing.
- Sleep and rule windows use the decision time in the policy's IANA
  zone. Start is inclusive, end exclusive. Overnight windows belong to
  the starting weekday, with Monday numbered zero. Both occurrences of
  a repeated minute match. Skipped minutes never occur. Freshness and
  cooldowns use elapsed UTC time.
- Match one camera and class. Use only current observations through the
  decision time. Count distinct tracked members of that class in the
  visit. A known person requires an identified decision with a single
  unambiguous person ID on that member and reliable segment. Presence
  and HA sensors cannot identify or count people. Contact uses the
  latest visit edge, with conflicting simultaneous edges kept explicit.
  Require direction on the selected line and dwell duration on an actual
  dwell fact in the selected zone. Never interpolate between sightings.
- Highest rank wins, then priority notification, notification, digest,
  history, quiet and ignore. Break ties in declaration order. The solo
  arrival exception outranks a generic door approach. History is the
  default. A supplied previous notification of equal or greater urgency
  for the same camera, visit, member and rule can suppress the winner
  to history. Lower-ranked rules cannot bypass that cooldown.

### Configure camera rules

CAM-10b adds [dashboard and paired operations](../../api-reference.md#camera-rules-and-recipients).
The agent keeps `camera_policies` and `camera_policy_targets` in PostgreSQL
beside pairing grants. The camera service owns shapes and capture. A
policy uses their service IDs and does not publish a camera revision.
`delivery` still accepts only `dry_run`. The CLI remains a pure simulator.

The [comparison](../../../services/agent/selene_agent/autonomy/camera_policy.py)
generates an observation using the draft rule’s class, exact count, spatial
condition, identity and contact. The [worker](../../../services/camera/haven_camera/shadow.py)
reports its configured classes, recognition, lines and the actual tracker's
timers for each zone and class through private health. Check the selected
sample and both policies against that report. A three-second rule requires
a three-second timer even when a higher threshold could eventually match.
Known requires the matcher. Unresolved includes the absence of a decision.
The production pilot has no HA visit inlet. Whole-house presence is a
separate agent read. The check establishes configuration only. No
previous alerts are supplied. Both policies use the same observation
and instant with fresh home and away readings,
a sleeping override, absent readings, disagreeing readings and an old
reading. Sleep can change fresh home to sleeping. Quiet hours use the
same local window logic as sleep, after priority resolution and cooldown.
The autonomy default window also applies in the server time zone. Quiet
hours and unavailable inputs reduce notify, priority and digest to
history without falling through to another rule. Both outcomes remain
visible. See the [preview fields](../../api-reference.md#camera-rules-and-recipients).

The [agent](../../../services/agent/selene_agent/api/camera_rules.py)
serializes edits per camera and locks relevant pairing rows during grant
checks. A five-minute process-local proof binds a preview to the actor,
revision, sample, policy, visible device choices and a fingerprint of
the reported capabilities. The agent reads capabilities again before
saving. Only a fully supported policy stores a non-null `fact_key`.
An unsupported suppression rule can change the winning action, so it
blocks the entire policy. Pre-upgrade saves have no key. Consent alone
cannot supply one. A write advances the revision, including a separate
phone opt-in. Dashboard edits preserve
acceptance only for retained phone invitations. Grant removal clears
that selection. Neither a setup grant alone nor a visit grant alone
enables a target. A room selection binds the exact assignment and only
approves generic public text.

### Deliver camera alerts

CAM-10c keeps the simulator and policy editors in dry-run mode.
[Activation](../../companion-pairing.md#camera-alerts) is an independent
operator choice for an exact policy revision. Keep this disabled outside
isolated tests. The [autonomy worker](../../../services/agent/selene_agent/autonomy/camera_feed.py)
starts only with a valid nonempty map of up to 64 camera IDs to positive
revisions. It never changes agenda items or invokes the LLM, general
push fanout, speaker, Signal or HA notification tools.

**Production authority (CAM-13d).** The agent requires both of the
following [private responses](../../api-reference.md#private-camera-visits).
Only the [exclusive pilot](verification.md#single-camera-ownership)
can issue the grant. The agent still requires independent policy pins.

- Health must report `mode=production`, status `ok`, a positive revision
  and an explicit paused list excluding this camera. The observation
  must be current with at most five seconds to expiry from observation.
  The camera must be running with `producer=rtsp`, a UUIDv4 `run_id`
  and `delivery_authorized=true`. Its capability fingerprint must match
  the reviewed policy at decision, dispatch, hint, pickup, receipt and
  public preview. A changed label, line or timer can therefore require a
  new review even if no rule uses it. The fingerprint covers configured
  facts. It excludes polygon coordinates and detection quality.
  Check geometry and calibration separately. Degraded health, including
  pilot silence or clipping, blocks all delivery while history can continue.
- The exact current visit detail must independently carry its original
  `mode`, `producer`, `run_id`, `config_revision` and explicit
  `delivery_authorized=true`. Match the camera, writer and revision
  against health. Store this binding once per visit. Never infer it for
  an old row, derive it from current settings or update it on a later
  notice. CAM-14f pins the catalog and revision on startup, holds the
  shared capture lock until the readers drain and rotates the writer
  UUID on every start. Paused and legacy runs have no visit writer.
  [Switchback](../../../services/camera/README.md#stop-or-switch-back)
  retains review history and the erasure path.

1. Poll the private `/changes` feed every two seconds, faster while
   paging through backlog. Checkpoint the last processed event even
   at the end of the feed. Coalesce by visit and verify the entire notice
   against current private detail. Skip history edits,
   stale, future, mixed-camera and superseded facts. Read up to four
   visits concurrently. Retry failed reads while fresh, preserving
   processed revisions across restarts. Rebuild a rejected cursor from
   the beginning with the same age and duplicate checks.
2. Evaluate new observations less than 30 seconds old. Exclude Clear
   objects from live triggers, counts and identity checks even when a
   later update carries them alongside a new arrival. An identification
   on the ordinary live path can qualify its own previously seen sighting
   or a spatial event on that member and segment. Only an explicit
   known-identity rule can use that recheck. For immediate delivery both
   the event and a supporting match must still be under 30 seconds old
   at submission. A heartbeat cannot renew the match.
   Apply the saved mode, schedule and quiet
   rules and autonomy default quiet hours. Bind each queued item to the
   engine control revision. Pause and restart invalidate pending and
   submitted items, including digests. Ignore observations before startup
   or resume. Keep the revision, event ID,
   seen observations and decisions, crossing membership and pending
   alerts in one transaction before advancing the cursor.
3. The [delivery worker](../../../services/agent/selene_agent/autonomy/camera_delivery.py)
   records the winning rule and highest urgency per recipient, visit and
   member. One slot lasts through the visit even if a cooldown ends.
   A new subject has its own slot. A priority escalation replaces an
   ordinary alert with the same ID and a new receipt. Suppress a duplicate
   across authorized visits only with the same sound group or an enabled
   corroborated link to that member. Never return a cross-camera composite.
4. At the next UTC hour, batch digest subjects by phone, camera, policy
   revision and rule. Check each visit against fresh writer authority
   before grouping. Recheck quiet hours and current recipients.
   Drop submissions 30 seconds late or over budget. The worker checks
   up to 64 groups at a time, priority first. Each recipient has a camera
   budget using `AUTONOMY_DEFAULT_EVENT_RATE_LIMIT` and
   `AUTONOMY_MAX_RUNS_PER_HOUR`. A replacement consumes another submission.
5. Commit to the [paired inbox](../../api-reference.md#camera-alert-pickup)
   before attempting one content-free hint per phone per batch. A lost
   reply never repeats that send. A crash can lose the hint. Reconcile
   the snapshot on resume. The [same grant checks](../../../services/agent/selene_agent/utils/camera_alerts.py)
   guard dispatch, hints, pickup and receipts. Each step reads fresh
   health and matches the saved source and engine revision. A posting receipt records
   only client posting. Displays can dismiss only their current assignment's
   generic public text.
6. CAM-10d keeps a phone notification generic and hidden on lock. The
   private viewer checks delivery and visit grants around detail and media
   reads. A room needs local consent for messages and a separate opt-in
   for [public snapshots](../../companion-pairing.md#public-camera-snapshots).
   A local owner binds one exact public HA entity to the display target,
   assignment and policy revision. Only observations after approval qualify.
   Check writer authority, pending delivery and mapping on both sides of the JPEG read.
   Never accept a camera name or upstream URL from a display.

Expired items immediately disappear from pickup. On schema initialization
and every five minutes while running, remove hourly budget records after
one hour and deduplication records two hours after expiry or last check.
The agent stores no media, face identities or household presence log
in the alert tables.

### Select the moments that matter

CAM-14g2 connects the CAM-11a [scene planner and queue](../../../services/agent/selene_agent/autonomy/camera_scenes.py)
to an [explicit paired read](../../api-reference.md#private-visit-analysis).
The [handler](../../../services/agent/selene_agent/api/visit_analysis.py)
pins a [server profile](../../../services/camera/README.md#selected-visit-analysis),
the saved camera policy and a closed visit. It narrows the reader to
one camera without people, peer links or sounds. Every check still
authenticates the original phone and compares its whole visit grant set.
No capture, alert or ordinary history read starts this analysis.
Use structured facts first. Request a view only if it could change a
summary or answer a question.

1. Call `read_scene(reader, camera, visit_id)` with a scoped visit reader.
   The plan keeps authorized first and last sightings, spatial events,
   sensor times and coverage gaps. A last sighting alone says nothing
   about departure. Convert tracker times using the observation clock
   so a delayed crossing confirmation still selects the crossing.
   A sound can use a nearby view only when the camera service resolved
   one unambiguous sighting and explicitly marked shared playback.
   A nearby object need not have made the sound.
2. Choose a moment and call `await queue.describe(reader, scene, moment,
   policy_revision=revision)`. The reader must recheck current access
   and the selected policy on each check. The queue reopens the projection
   before work, before model dispatch and after inference. A changed
   revision, withdrawn reference or lost grant aborts the read. Only
   retained masked clips in the projection qualify. Never use a face
   crop or a live snapshot as a substitute.
3. The [PyAV worker](../../../services/agent/selene_agent/services/scene_media.py)
   accepts one contiguous, silent camera-store MP4 in memory. It skips
   clips spanning known gaps, rejects invalid timing and limits the
   source to 900 frames, 30 seconds and 4096 by 2160 pixels in area.
   Selected media is at most 640 pixels on the long side and 8 MiB.
   For a long delivery, request separate moments for stopping, carrying,
   placing and leaving. Never join disjoint windows into continuous video.

| Mode | Selection |
|---|---|
| `view` | One sharp context image near the first or last sighting |
| `instant` | The frame covering a brief action or nearby sound time |
| `change` | Distinct views around a stop or dwell, nominally half a second to either side. Fall back to one image at the edge. |
| `action` | A silent window around an entry, crossing or exit. Sample at 2 fps on a grid anchored to the event. Default four seconds, maximum 16. Use a still if fewer than four samples fit. |

`Result.offsets` records each original frame time in milliseconds from
`fact.source.start`. The [loader check](verification.md#timed-scene-evidence)
covers both the two-image budget and the 32-frame video limit.

One `SceneQueue(busy=...)` on the agent loop checks session locks and
active chat, transcription and speech HTTP requests through the last
streamed chunk. It skips new work during these turns but cannot preempt
inference already dispatched. The queue admits four jobs
including the active one, runs one at a time and times out after 30 s
by default. Cancel the caller to cancel waiting, decoding or inference.
The agent budgets four attempts per visit per five minutes across
revisions, with at most 128 visits in that interval. Cache only validated
results in memory, keyed by visit revision, moment, immutable evidence
reference, policy revision and selection parameters. Recheck access
even on a hit.

Only the Compose Glimmer endpoint can receive selected media. The client
ignores provider and proxy settings, refuses redirects and supplies no
tools. Treat camera text and model replies as untrusted. Accept one
allowlisted appearance tied to the selected evidence ID and an exact
source offset. Keep this optional `hint` separate from `fact`. On missing
media, overload, timeout, malformed output or unsupported claims, use
the fact alone. Hints cannot establish identity, change settings,
authorize actions or trigger alerts.

### Summarize movement

CAM-11b adds an internal [movement summary](../../../services/agent/selene_agent/autonomy/camera_movement.py)
for one visit. For example, two independent entries can yield
“A person entered the approach zone. The approach zone was entered
again after 30 seconds.” Both observations remain available to the
caller. The summary makes no claim about who returned.

Call `await summarize(reader, visit_id, profile, policy, context)` with an
authorized visit reader and the household policy and context for that
time. The server supplies a `Profile` with the camera, camera settings
revision, policy revision, boundary line and its inward direction.
Match the camera settings to the recorded visit and have the reader
recheck the grants and policy revision. The result provides plain
`text`, ordered `findings` with source times and observation IDs, and an
optional `description`. Keep the whole result private to that read.

- A confirmed crossing of the mapped line suggests arrival or departure.
  Apply an optional after-hours window to the inward crossing time in
  the policy timezone. A last sighting, zone exit or contact alone says
  nothing about departure. Contacts report the observed on or off edge
  because physical polarity varies.
- Supply optional whole-house readings taken before the crossing in
  `previous` and those taken afterward in `context.presence`. Only use
  authorized observations from the time of the visit. Apply the
  [rule freshness checks](#replay-household-rules) to both sets. Show
  disagreement explicitly. Report a change only when consistent sets
  bracket a person crossing without a gap. Presence never identifies
  someone. A face match needs people access and one unambiguous ID on
  the same member and uninterrupted segment. A projected route remains
  a suggestion with independent endpoints.
- Map an optional approach zone. Count separate entries at least five
  seconds apart within `repeat_s` (default 120). A coverage break starts
  a new sequence. In an optional parking zone, compare a recorded vehicle
  stop with measured person dwell of at least `dwell_s` (default 10).
  Require overlapping intervals without gaps. Keep the longest qualifying
  dwell per member and stop. Shared zone and timing establish neither
  distance nor intent. A later sighting cannot extend a stop.
- Pass the shared `queue` explicitly to describe at most one person
  crossing or approach with an authorized clip. Only the identity-free
  scene enters the queue. Link the validated appearance to its exact
  sample time and evidence ID. Rebuild the findings after analysis
  because peer links can change independently. Deny a changed visit,
  lost access or withdrawn evidence, even on a cache hit.

The [fixture checks](verification.md#movement-summaries) include presence
and identity cases. The [paired read](verification.md#selected-visit-analysis)
uses neither. It returns movement findings separately from any hint.

### Compare doorstep visits

CAM-11c adds an internal [parcel tracker](../../../services/agent/selene_agent/autonomy/camera_parcels.py).
The [current detectors](verification.md#usb-coral-results) lack a parcel
class. A lasting change after a person approaches can suggest a delivery.
It cannot establish the contents, ownership or identity of an object.
The tracker makes no claim about who left or picked up an item.

Call `await track(reader, profile, review)` for one authorized reader.
Supply a server-selected camera and configuration revision, policy
revision, approach zone, normalized doorstep rectangle (left, top,
right, bottom) and the ID of a retained clip known to start with that
rectangle clear. Include its visit in `review.visit_ids`. Without a
trusted clear reference the comparison stays uncertain. Include the
intervening visits for the time under review. The caller must check
current camera and clip permissions and the policy revision in the
reader's callback. The agent checks again after decoding and reopens
each projection before returning private findings.

- Replay up to eight visits and eight complete clips in source order.
  The [isolated decoder](../../../services/agent/selene_agent/services/scene_media.py)
  samples a 32 by 32 grid in each masked clip at 0, 500 and 1000 ms
  and at 1500, 1000 and 500 ms before the end. The comparison uses
  actual frame times. Only the visit, clip and observation references,
  times and interpretation leave the read.
- Require a single person entry and exit in the approach zone, on the
  clip's member, between the two stable views. A change from clear to
  one compact interior object starts a possible delivery. The entry
  observation ID identifies this item. A matching object followed by
  the clear reference after another approach suggests removal. A
  carrying hint or a missing detection establishes neither.
- Compare size and color with the initial change and position with the
  last match. A later clip can show continued presence or movement
  without another approach. A blocked view leaves the question open.
  Inconsistent views, multiple objects, darkness or broad lighting
  changes give no positive result. Contradictory evidence, gaps,
  overlapping clips and lost media break the association. A new
  delivery starts with its own entry ID.
- Notices are a dry run for one recipient. Pass previously handled
  `Key` values in `review.previous` to suppress retries across revisions.
  A fresh delivery gets one slot. Opt into removal or a weather reminder
  separately with a `FollowUp` for that item and policy revision. A
  reminder needs a new matching view after the chosen delay and a
  supplied rain, snow, hail or storm reading at most five minutes old.
  Only observations under 30 seconds old qualify for notices.

The [replays](verification.md#doorstep-comparisons) exercise a fixed
camera and a single item at a time. Similar objects, shadows and camera
movement can confuse this simple comparison. Thresholds have no
household calibration.

For CAM-14g2 the agent discovers intervening visits through the private
recap from the configured clear clip start to the last complete target
clip end. Require a complete window of at most 24 hours, one video run
and epoch, matching settings and closed visits. Check the window again
after comparison. Only one comparison runs at once with a 15 second
deadline. Skip short fragments under three seconds and break the
association. Only findings with both sample times in a target clip can
leave the read. Expire them at the earliest contributing clip expiry.
Keep patches, notices and follow-ups out of the response. No weather
polling or dispatch runs here.

### Wildlife encounters

CAM-11d preserves the optional animal category from the pinned CPU and
Coral SSD outputs through projection and the track recorder. The broad
`animal` label still drives tracking, zone rules and delivery. Existing
observations and HA inputs have no category. Animal tracks never qualify
for a face identity key.

The [agent](../../../services/agent/selene_agent/api/visit_recap.py)
groups a [scoped snapshot](../../api-reference.md#wildlife-and-activity-recap)
in observation order. A group ends at an interruption, run, epoch or
settings change, a gap over five minutes, or 30 minutes from the first
sighting. The group is a period of activity. It can cover several visits
or animals and makes no claim of continuous presence. A single label
needs scores of at least 0.80 at two distinct times on one member. Any
conflicting category in the group suppresses the suggestion. The labels
are bird, cat, dog, horse, sheep, cow, elephant, bear, zebra and giraffe.
These are tentative model categories. The threshold is a conservative
display choice with no measured household accuracy.

Compute each recap on request without persisting a summary. Keep the
newest 4,096 observations at most, leaving a tied batch for the previous
window. Reject an instant that alone exceeds the bound. A gallery frame
uses the strongest available animal observation with a candidate clip.
Recheck the current visit, exact member, time interval, coverage, expiry
and grants around the isolated [instant decoder](#select-the-moments-that-matter).
At most two decoders run for previews per agent process, each with an
18-second timeout. No vision prompt, extra recording or new notification
schedule. Existing [rule digests](#deliver-camera-alerts) remain separate.

### Answer history questions

CAM-11e adds the [private history tool](../../../services/agent/selene_agent/api/visit_history.py).
Only the [paired question endpoint](../../api-reference.md#private-camera-history-questions)
binds a verified personal phone reader to the tool context. The
[schema](../../../services/agent/tests/fixtures/tool_schemas/private_camera_history.tools.json)
accepts a single query. The agent keeps this tool off the shared MCP
mounts, dashboard, chat, voice and autonomy paths. A pairing authenticates
a phone. It cannot establish who is speaking or when they were away.

1. Recheck grants and parse a limited English question locally. Resolve
   wall times against household timezone rules and elapsed durations in
   UTC. Return a clarification before reading history when a qualifier
   cannot be resolved. Use the sound-filtered observation feed, including
   gap markers. A 25 hour day needs two adjacent windows. Each covers up
   to 24 hours and 4,096 samples. No previews or model calls.
2. Match current observations inside the interval, including visits
   that started earlier. A zone requires a confirmed spatial fact on
   the same observation with its event time also inside the interval.
   An explicit person filter requires people access and an identified
   decision on that observation. A sensor edge, nearby person or linked
   camera cannot supply that identity. Reuse the [wildlife confidence
   check](#wildlife-encounters) within five minutes on the same member
   and stream, without crossing a gap.
3. Inspect the newest eight candidate visits, or up to 24 for zone or
   person filtering. Return at most eight sources and 16 interruption
   times. Mark any truncation as partial. A 20 second timeout fails the
   request. Reopen each cited visit and compare revisions, matches and
   authorized evidence before answering. Reject stale results, expired
   references and changes to the reader. Each media read still requires
   fresh permission.

Questions stay in the POST body. The agent builds the answer from
allowlisted facts and keeps it out of logs, general memory, conversation
history, notifications and shared screens. No descriptions or transcripts
are stored. A future client should keep this flow separate from chat.

## Access and data lifecycle

Keep the service private on the Compose network with authenticated
service calls and narrowly scoped database and device access. Provision
source credentials by secret reference, keep them out of command lines,
logs and exported settings, and restrict sources to configured endpoints.
Use bounded input sizes and timeouts. The camera worker needs no general
Home Assistant control, MCP token, public port or notification credential.

| Surface | Boundary |
|---|---|
| Dashboard | Existing trusted-network administration has no login. Keep it separate from paired APIs. Keep sensitive setup local to authorized operators. Never return stored secrets. |
| Personal phone | Preserve exact HA still grants, household-wide people history and distinct review authority under [HC-16](../../companion-pairing.md#camera-and-people-access-hc-16). Add separate, default-off rights for visit history by camera, clip playback, sound metadata, enrollment and configuration as needed. |
| Shared display | Preserve [individual live access](../../companion-pairing.md#live-kiosk-cameras-hc-35), local consent, initial mute and temporary approved previews. Only approved public alert text. No review, private history, face crops or implicit microphone analysis. |
| Selene | Authorize the principal and selected cameras server-side on each query. Restrict unauthenticated legacy surfaces. Never infer authorization from a chat name, presence signal, face match or push UUID. |

Enforce the intersection of all required rights. A visit from several
cameras needs a fresh projection for each recipient. Omit unauthorized
tracks, names, routes, counts, summaries and derivatives. Require people
access for identity details. Deny an inseparable mixed result. Never
grant new capabilities by migrating an existing role or profile.

Expose paged visit lists, detail, authorized evidence bytes, review
receipts, capabilities, health, draft validation and revision-checked
publication through separate agent handlers. Use opaque cursors and
opaque evidence IDs. Reauthorize every media request, including ranges
and segments, and recheck after slow work. Use no-store responses and
clear private UI state on lock, background, revoke or origin change.
Version new contracts and test old clients. Update the [API reference](../../api-reference.md),
[owner guide](../../companion-pairing.md), Android [wire protocol](../../../../havencore-companion-app/docs/wire-protocol.md)
and [coverage inventory](../../../../havencore-companion-app/docs/mobile-coverage.md)
as changes ship. Check route, role and tool schema fixtures together.

### Camera health

CAM-12a reads the existing supervisor health feed through the
[visit API](../../api-reference.md#camera-health). Each client requests
one camera on demand. The agent uses the visit grant for stream
diagnostics, people access for aggregate mirror results and sound
access for audio health. The phone receives only the selected worker's
metrics and applicable detector state. The dashboard can also inspect
shared storage and broker status. No health reading produces a visit,
alert, camera request or settings change.

CAM-26b2 adds [private load counters](../../../services/camera/README.md#private-load-counters)
to the supervisor. The detector pool owns fixed counters for its
configured cameras. Use the monotonic clock at motion, admission,
dispatch, completion and validated replay boundaries. Expire quiet
windows in deadline order on the next change or read. Record actual
image attempts before awaiting the detector so a failed tile and the
whole CPU retry both count. Only the authenticated operator query
builds the summary. No polling task, copies, extra inference, storage
or detector selection by load. Keep the [multi-camera comparison](verification.md#simultaneous-camera-activity)
outside the single-owner pilot.

### Retention

CAM-14c2 adds [optional visit limits](../../../services/camera/README.md#bound-visit-history)
to the private operator inventory. The settings row lock serializes
expiry with capture, edits and publication. The volume lock protects open
media readers. Age and count apply to closed visits per camera. A
monotonic change boundary separates catch-up from the retained first and
current event IDs. Page validation and selection use one snapshot.
[Offline recovery](../../../services/camera/README.md#recover-a-history-backup)
requires current erasures and exact surviving revisions. It suppresses
old notices even if a claim had time left. The agent already restarts
polling after a 400 and rechecks authority, freshness and current detail.

CAM-14e connects [opt-in recording](../../../services/camera/README.md#record-replay-evidence)
to finite replay. CAM-14f reuses it under the pilot lock. A committed member triggers clip selection independently
of recognition. The exact face decision can own a cropped still. Keep
the original track and run through encoding, verify the owner again
under the settings and volume locks, and release it on visit expiry.
Use the same masked ring and existing read projections. Never grant
media rights from a review flag, notification or linked visit.

CAM-04e implements the [media policies and recovery procedure](../../../services/camera/README.md#private-event-evidence)
for stills, thumbnails and silent clips. PostgreSQL holds the catalog,
links and erasure ledger. The service creates no face profiles,
embeddings or search derivatives. Keep their lifecycle with the owning
services as integration proceeds.

Set separate per-camera limits for activity metadata, unidentified
evidence, known snapshots, thumbnails, optional event clips, short-lived
review suggestions and diagnostic samples. Configure duration and byte
caps. Preview estimated disk use and the effect of a shorter policy.
Recording defaults off. Keep profiles and approved references under
explicit owner control. Preserve existing detection retention during
migration. Never make a newly hidden inbox row eligible for accidental
bulk deletion.

Write files atomically, track every derivative, fence concurrent readers
and mark unavailable before unlinking. Expiry removes clips, stills,
cached summaries, search entries and temporary vectors. Handle shared
media references, missing files and retries. Profile deletion removes
gallery images and vectors, anonymizes linked history and invalidates
derived names. Keep an erasure record for restore. Reconcile storage
against PostgreSQL and Qdrant after a crash. At the free-space reserve,
stop optional writes and surface a warning. Never silently evict approved
gallery data or let camera files fill the system volume.
