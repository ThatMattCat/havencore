# Camera verification and rollout

[Owner plan](../../camera-plan.md) · [Service design](design.md) · [Owner walkthrough](owner-review.md#repeat-the-review) · [Queue](../../next-steps.md) · [Past evidence](../../havencore-project.md#camera-work)

See [current status](../../next-steps.md#camera-goals-and-status) and
[real camera results](../../havencore-project.md#device-checks). Use only
the owner's live cameras or recordings from them. The old experiments
and test instructions below are historical. Keep images, private audio,
addresses, names and household activity out of published results.

[Sizing](#first-sizing-calculation) · [CPU](#cpu-detection-baseline) · [Coral](#direct-usb-coral-trial) · [Coral image](#coral-image-and-fallback) ·
[Tracking](#tracker-comparison) · [Face selection](#track-face-selection) · [Shadow](#shadow-comparison) ·
[Extension kit](#extension-kit) · [Release rehearsal](#isolated-release-rehearsal) · [Test scenes](#required-scenarios) · [Scorecard](#scorecard) ·
[Vision comparison](#video-model-experiment) · [Connected rehearsal](#connected-system-rehearsal) · [Clear worker reuse](#clear-worker-reuse) · [Private staging](#private-visit-staging) · [Atomic revisions](#atomic-visit-revisions) · [Two-pass rehearsal](#connected-two-pass-rehearsal) · [CPU candidate](#two-pass-release-rehearsal) · [Recorded playback](#recorded-playback) · [Dashboard player](#dashboard-recording-review) · [Phone player](#phone-recording-review) · [Rollout](#release-and-recovery)

## Private paired input

2026-12-24 UTC. The [SSH procedure](operator.md#private-front-capture)
prepares one bounded front-camera sample. The pinned local 0.35.4 CPU
image supplied dependencies with current 0.35.24 camera source mounted
read-only. The 0.35.18 image was absent from the local Docker cache.
The launcher preflight loaded the CPU SSD and paired profile with
networking disabled. No deployment or installation.

**Helper safety checks.** [Terminal tests](../../../scripts/test_cam.py)
used a disposable home and fake login. Hidden prompts, cancellation,
file permissions, link refusal, video overwrite refusal and independent
removal passed. The [transport tests](../../../scripts/test_camera_pair.py)
used isolated inputs during helper development. A loopback pair opened
once per feed. Two replays retained a deliberate 170 ms difference in
first packet arrivals. The existing recorder accepted all 13 reordered
HEVC packets in each replay without a review gap. Truncation failed
verification. A stalled session never cued. The watchdog and lost
operator pipe were also checked inside a network-disabled container.
A local sandbox test stalled at shutdown and was stopped. The isolated
container completed the transport checks.

**What still needs real input.** These checks provide no camera or
accelerator performance result. Use the owner's saved pair for the
comparison. Check both real passes independently against observed
motion. A count of matched person frames cannot establish recall.
The [transport](../../../scripts/camera_pair.py) reports first packet
arrival offsets. Sensor alignment remains unknown. Measure missing video
against the available Clear packets and the requested review interval
separately, including the warm prefix. The earlier [CAM-29d](#recording-and-review-rehearsal)
gaps remain unresolved on real footage. Verify deferred work during a
new capture separately. Three-camera claims require three distinct
cameras and shared hardware. No physical USB, live media or gallery
access during helper preparation.

## Single-server budget

The initial target is a 16-core EPYC 7302 host with about 251 GiB of
usable system memory, five 24 GiB RTX 3090s, a directly attached USB
Coral and three panoramic cameras. Treat stream formats, bitrates,
connection limits, frame alignment, sound quality and sustained hardware
capacity as unverified until measured.

| Work | First choice | Constraints and fallback |
|---|---|---|
| Stream handling | CPU demux, substream decode, compressed main stream in RAM | Decode high resolution only around selected times. Evaluate hardware decode separately if this dominates. |
| Object inference | CPU for the release candidate | Keep USB Coral [test-only](#pinned-release-rehearsal). Check scheduling, reduced-rate fallback, each class and field of view. |
| Motion, tracking, zones and sound | CPU | Bound worker and native thread counts. Lower analysis cadence before capture stalls. |
| Face identification | Existing service on GPU 4 | Bound and batch requests. Keep visits anonymous if overloaded. No new always-resident GPU model assumed. |
| Scene summaries | Existing local vLLM on GPUs 0–3 | Preserve chat and voice priority. Skip or defer low-priority work. |
| Storage | Local media volume with a quota and free-space reserve | Memory-only pre-roll. Persistent clips disabled unless explicitly selected. |

GPU 4 also serves speech, embeddings and image generation. A previous
[image workload](../vllm/glimmer-trial.md#memory-and-context) left only
479 MiB spare. Do not budget from idle utilization. Do not allocate
continuous camera inference on the four chat GPUs.

### First sizing calculation

Use measured aggregate bitrates, including substreams, before committing
to retention or network requirements. Values below are synthetic.

| Input | Calculation | Implication |
|---|---|---|
| Three cameras at 5 detection samples/s | 3 × 5 = 15 frames/s | Two tiles per panorama give 30 detector calls/s before retries or additional regions. Decode cost may still follow source FPS. |
| One serial detector at 30 calls/s | 1,000 / 30 = 33.3 ms/call at saturation | Aim below 25 ms mean including transfers and preprocessing for roughly 25% time in reserve. Measure tail latency and fairness too. |
| Three 8 Mbit/s main streams, 20 s each | 3 × 8 × 20 / 8 = 60 MB | Compressed payload only. Allow for bitrate peaks, keyframes, indexes and active decodes. |
| One 7,680 × 2,160 BGR image | 7,680 × 2,160 × 3 = 49,766,400 bytes | About 47.5 MiB per frame. Avoid decoded full-resolution rings. |
| 24 Mbit/s saved continuously | 24 × 86,400 / 8 = 259,200 MB/day | About 259 GB/day. At 5% saved time, about 13 GB/day before re-encoding and overhead. |

Start the replay trial with a 20 s pre-roll and 8 s post-roll, per-camera
ring byte caps, bounded decoder pools and a process memory limit. Count
drops, gaps and degraded intervals. Report peak RSS, CPU core-seconds,
I/O, temperatures, power, USB activity, GPU memory and network traffic.
Select final defaults from results.

### Direct USB Coral trial

1. Implement against a fixture worker and CPU baseline first. Obtain
   compatible CPU and Edge TPU versions of the same [detector](https://coral.ai/models/object-detection/)
   where possible. Check label coverage, license, checksums and the
   [integer quantization and compilation requirements](https://coral.ai/docs/edgetpu/models-intro/).
   Report operations that remain on CPU. A detector without a package
   label needs a separate change detector or model for parcels.
2. During an authorized hardware trial, connect the existing accelerator
   directly to USB 3 on the HavenCore host. Follow the [Coral runtime guide](https://coral.ai/docs/accelerator/get-started/).
   Verify the local kernel, userspace library, permissions, device
   initialization and re-enumeration. Start with the standard clock.
   Isolate legacy runtime constraints in the worker. Provide only the
   device access needed, without privileged containers or general USB
   access for the rest of the stack.
3. Verify cold start and repeated inference using synthetic input. Check
   execution really uses the TPU. Benchmark whole images against overlapping
   tiles for distant subjects. Measure full pipeline latency, misses,
   duplicate boxes, USB transfers and sustained throughput.
4. Rehearse unplug, timeout, worker crash, reconnection and host restart.
   Expose the active backend and reason for any fallback. Continue CPU
   coverage at a measured rate, then sensor-only if necessary. Recover
   cleanly without duplicate tracks or a restart loop.

The Coral is an object detector option. It has no responsibility for
video decompression, tracking, ArcFace, sound analysis or Glimmer.

### When a purchase might help

Compare baseline and candidate with the same recordings and competing
workloads. Optimize configuration first. A proposed purchase needs an
observed bottleneck, target improvement, power and cooling estimates,
slot or port and driver checks, cost, and a rollback path on this host.

| If measurements show | Evaluate |
|---|---|
| Excess decode load | Lower substream rate, share readers, then test compatible hardware decoding for the actual codec, resolution and bit depth. A dedicated decoder or small GPU is a candidate only if this still fails. |
| Insufficient detector throughput or distant-person recall | Better crop scheduling, different input size or model, then compare a supported accelerator or dedicated inference GPU against the Coral and CPU. More calls cannot recover missing pixels. |
| Good tracks, consistently tiny or backlit faces | Check view, lighting, lens and mounting. An additional entry camera may help more than inference hardware. |
| Media writes displace databases or other jobs | Reduce retained windows and quotas, then evaluate dedicated local storage and endurance. |
| Scene summaries block interactive work | Reduce frequency, split clips and constrain scheduling. Benchmark an independent local vision worker before buying hardware or changing the main model. |

## Test harness

The [replay command](../../../services/camera/README.md#scenario-v1)
accepts a versioned scenario with fixture streams, optional synthetic HA
and sound events, a configuration revision and a clock origin. The only
backend is `fixture`. The command emits a JSON trace grouped by camera and
epoch, work counts and a redacted comparison with expected observations.

The separate [video tests](../../../services/camera/README.md#concurrent-video-ingest)
use generated MPEG-2 files and an opt-in loopback H.264 RTSP server.
They exercise concurrent capture, reader recovery and epoch boundaries.
The [recovery tests](../../../services/camera/README.md#masked-recovery)
pair H.264 in Matroska and MPEG-TS, check the brightness of aligned frames,
verify both masks and compare missing intervals in generated MPEG-2.
The fixture clock assumes each pair starts at the same instant. Check
actual delay, drift, fields of view and hardware timing separately.

The CAM-04d memory check simulated 120 seconds across three independent
rings. Each received ten 100,000-byte packets per second, including four
bytes of parameters per packet, with one keyframe per second. Limits were
20 seconds and 20,000,000 bytes per ring. Combined payload stayed at
60,000,000 bytes at 20, 60 and 120 seconds and fell to zero on stop.
Peak Python process RSS was about 93 MiB with allocation tracing enabled.
This measures the ring and indexes alone. Budget active decoders, RGB
output and other services separately.

The [CAM-04e tests](../../../services/camera/tests/test_evidence.py)
use a new PostgreSQL schema and temporary media directory per case.
They recover seven generated H.264 pictures at 100 ms intervals, encode
a silent MP4 and decode it again. Additional RGB fixtures check both
mask edges, precise crops and thumbnail generation. Two writers compete
for one file's quota. An active read delays erasure. Simulated 4 KiB
blocks and an 8 KiB reserve exercise the exact boundary, a post-write
space drop and a failed rename with `ENOSPC`. Interruptions on both
sides of rename and a failed unlink test restart cleanup. These tests
do not fill a real volume or simulate a physical power loss.

As adapters ship, keep the command, fixture generator, seed and dependency
versions in the service README. For integration tests use a disposable
database, local test broker, fake notifiers, temporary media root and no
route to household services.

Use three levels of replay. Keep the same scoring code across all three.

1. **Logic.** Inject timestamped boxes, landmarks, fake embedding scores,
   sensor edges and classifier scores. Verify exact states, reasons, expiry,
   revisions, rights and side effects on every run.
2. **Media.** Generate numbered clips, moving shapes, marked crops, seam
   crossings, clock drift, malformed packets, quiet and transient audio.
   Test synchronized decode, masking, timing and failure recovery with real
   codecs. Mock detector results when the content is schematic.
3. **Inference and coexistence.** Benchmark eligible, labeled synthetic
   scenes with the actual models. Compare with speech, chat, image generation
   and kiosk playback alone and together. Separate a model's misses from
   capture gaps. Synthetic tests cannot establish household recognition
   accuracy. Use separately authorized, local-only calibration before
   enabling a real match or alert policy.

### CPU detection baseline

CAM-05a, 2026-12-22. Two [offline runs](../../../services/camera/README.md#reproduce-the-benchmark)
of package 0.6.0 on Linux, EPYC 7302, Python 3.10.12, ONNX Runtime 1.23.2
with four intra-op threads, NumPy 2.2.6 and Pillow 12.2.0. The
[pinned SSD MobileNet V1 model](../../../services/camera/haven_camera/cpu.py)
processed 24 generated 960 by 320 RGB samples per policy. The
[panorama v1 sequence](../../../services/camera/haven_camera/panorama.py)
uses fixed geometry without randomness. Subjects grow, pause with one
person at the tile seam, then move again. A second person appears. The last
scene includes a parcel. The clock advances 200 ms per sample without
sleeping. The 30 s interval puts the first periodic scan beyond this clip.

The [scorer](../../../services/camera/haven_camera/benchmark.py) pairs
predictions scoring at least 0.5 with same-class silhouette bounds in
descending score order, one-to-one at IoU ≥ 0.5. Counts agreed on both
runs. There are 57 supported boxes including repeats of stationary subjects.
Misses count unmatched targets on scanned frames. Skips count targets on
quiet frames. The model lacks a parcel label, so **four more boxes were
unsupported in every run**. No run produced a false positive after merging.

| Coverage | Gate | Calls | Person hits / 21 | Animal hits / 18 | Vehicle hits / 18 | Misses | Skips |
|---|---|---:|---:|---:|---:|---:|---:|
| Whole | Every frame | 24 | 6 | 0 | 15 | 36 | 0 |
| Whole | Motion + 30 s | 10 | 6 | 0 | 5 | 16 | 30 |
| Whole | Motion + 1 s | 13 | 6 | 0 | 7 | 20 | 24 |
| Two tiles | Every frame | 48 | 20 | 12 | 17 | 8 | 0 |
| Two tiles | Motion + 30 s | 20 | 10 | 2 | 7 | 8 | 30 |
| Two tiles | Motion + 1 s | 26 | 12 | 4 | 9 | 8 | 24 |

Timing below uses the first run after one warm-up call. Include masking,
motion checks, preprocessing, inference and merging. Exclude fixture
generation, scoring and model startup. Rates and mean cost per call
use total processing time including quiet frames. The p95 covers only
scanned frames. Peak process RSS including all fixtures and startup was
233–239 MiB across the two runs.

| Coverage | Gate | Input frames/s | Calls/s | Mean ms/call | p95 ms/scanned frame | CPU seconds |
|---|---|---:|---:|---:|---:|---:|
| Whole | Every frame | 35.83 | 35.83 | 27.91 | 28.05 | 2.674 |
| Whole | Motion + 30 s | 81.52 | 33.97 | 29.44 | 27.93 | 1.182 |
| Whole | Motion + 1 s | 64.16 | 34.75 | 28.77 | 28.11 | 1.502 |
| Two tiles | Every frame | 19.04 | 38.08 | 26.26 | 52.75 | 5.053 |
| Two tiles | Motion + 30 s | 45.00 | 37.50 | 26.67 | 52.62 | 2.130 |
| Two tiles | Motion + 1 s | 35.17 | 38.10 | 26.25 | 51.89 | 2.736 |

Scanning both tiles every frame sustained 38.08 and 37.96 calls/s in
these short runs. That clears the 30 calls/s sizing example but misses
the 25 ms mean reserve target. Four periodic scans at 1 s recovered six
extra tiled hits during the pause. One periodic scan coincided with
motion. Keep the two-tile comparison for CAM-05b. Budget reduced CPU
cadence under load and measure fairness and contention separately.
Drawings cannot establish real-camera recall, site calibration or
sustained capacity. No capture gaps, live cameras or accelerators were
part of this comparison.

### USB Coral results

CAM-05b, 2026-12-22. See the [worker pins and commands](../../../services/camera/README.md#usb-coral-worker).
Use the same panorama, scorer, thresholds, accounting and 24 samples
per policy as the [ONNX baseline](#cpu-detection-baseline). Times include
preparation, local pipe transfer, inference and merging. Exclude startup
and warm-up. Worker reports count parent CPU seconds separately from wall
time. The benchmark never switches backends.

**Software checks.** Synthetic workers exercised interruption during the
second tile, invalid and stale replies, timeouts, camera stop, queued
expiry, excess submissions and a slow restart. Three scanners received
equal service through fallback and recovery. Repeated failures backed off
to 60 s. The pinned ONNX model also processed both tiles when the worker
rejected an invalid model. With both detectors missing, callers got a
coverage gap. These checks required no USB device.

**Direct USB check.** Linux 5.15.0-208, 5 Gbit/s USB link, existing
group permissions, standard-clock libedgetpu1-std 16.0. An isolated
TFLite 2.14 probe crashed. CPython 3.9.23, TFLite 2.11.0 and NumPy 1.26.4
worked in a separate environment with runtime 14. Both fresh worker
starts took about 2.94 s through the first synthetic inference. Each
verified the delegate's output tensors against the compiled TPU node.
The host performed two dequantizations and SSD postprocessing. The
paired quantized CPU control used the same interpreter with four threads
and no delegate. Both embedded label files matched the published labels.

The table uses the packaged 0.7.0 run. Counts agreed in two runs of
each TFLite model. All policies had zero false positives after merging
and four unsupported parcel boxes. The 57 supported boxes include
repeated views. Misses exclude skipped boxes.

| Coverage | Gate | Calls | Person / 21 | Animal / 18 | Vehicle / 18 | Misses | Skips | USB calls/s | USB mean ms/call | USB p95 ms/scan |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Whole | Every frame | 24 | 21 | 0 | 12 | 24 | 0 | 50.40 | 19.84 | 20.97 |
| Whole | Motion + 30 s | 10 | 11 | 0 | 2 | 14 | 30 | 42.24 | 23.67 | 21.80 |
| Whole | Motion + 1 s | 13 | 13 | 0 | 4 | 16 | 24 | 44.61 | 22.42 | 21.62 |
| Two tiles | Every frame | 48 | 21 | 16 | 17 | 3 | 0 | 55.53 | 18.01 | 36.68 |
| Two tiles | Motion + 30 s | 20 | 11 | 6 | 7 | 3 | 30 | 54.26 | 18.43 | 36.41 |
| Two tiles | Motion + 1 s | 26 | 13 | 8 | 9 | 3 | 24 | 52.66 | 18.99 | 36.37 |

At full tiled cadence, USB reached 55.53–56.58 calls/s, below the
25 ms mean target on both runs. The matching TFLite CPU control reached
7.23–7.80 calls/s. Keep ONNX as the fallback. It reached 37.96–38.08
calls/s with eight misses. The model revisions differ, so the change
in hits cannot be attributed to acceleration.

**Concurrent synthetic inputs.** Three scanners each offered all 24
frames on the same 200 ms ticks, with two tiles and motion gating off.
Measure latency from the scheduled tick through the complete result.
The USB worker served all 72 frames with a 200 ms budget. The slowest
finished in 88.4 ms. Separately, a missing compiled model forced ONNX.
The 400 ms fallback cadence intentionally skipped 36 of the 72 inputs.
With a 200 ms deadline, 10 of the 36 scheduled scans timed out in each
of two trials. A 400 ms deadline allowed all 12 per camera to finish,
with a maximum of 236.6 ms. Start shadow testing with that budget subject
to sample freshness. Never extend a deadline after a fault.

The USB device was already enumerated. Physical unplug and re-enumeration,
host restart, isolated USB transfer timing, contention, sustained trials
and live-camera accuracy remain open. No device settings changed.

### Tracker comparison

CAM-05c, 2026-12-22. Two runs of the
[tracking replay](../../../services/camera/README.md#object-tracking)
on the installed 0.8.0 wheel produced identical JSON (Python 3.10.12,
NumPy 2.2.6, lap 0.5.13). Both adapters received 34 labeled detections
of seven synthetic subjects in five independent scenes. The scorer
kept subject labels outside the tracker. One extra detection represented
two merged people and one represented noise.

| Adapter | Labeled boxes assigned | Switches | Splits | Tracks mixing subjects | Noise starts | Merged boxes withheld |
|---|---:|---:|---:|---:|---:|---:|
| Last-box overlap | 34/34 | 2 | 3 | 2 | 1 | 1/1 |
| Elapsed-time BYTE | 34/34 | 0 | 2 | 0 | 0 | 1/1 |

A switch assigns a previously seen subject another existing track ID.
A split assigns a fresh ID. Both adapters deliberately split the two
subjects after the merged box. Overlap also split a moving vehicle
after an empty scan and swapped the people who crossed between samples.
BYTE kept the vehicle, recovered a weak animal box and followed a person
who stopped before quiet frames. Use BYTE for the next fixture stage.
It emitted seven distinct person grouping keys with no mixed labels.
Overlap disables these keys. No faces, vectors or names were evaluated.

The [camera tests](../../../services/camera/tests/test_tracking.py) also
ran the pinned CPU model on the tiled panorama at the default periodic
cadence. The seam person kept one track for nine detections across
the pause. The second person had a separate track on frames 16–18.
There were 11 quiet samples. Early animal scores near 0.51 fell below
the 0.60 start threshold, delaying that track until frame 15. Repeated
coverage gaps can prevent confirmation even when a track survives.
The [simulated scheduler](../../../services/camera/tests/test_coral.py)
preserved one track through USB loss, CPU fallback, a rate limit and
USB recovery. The gap broke its face grouping key. These cases cannot
establish real-camera identity accuracy or tune production thresholds.

### Track face selection

CAM-05d used camera wheel 0.9.0 and the cached face test image with
disposable PostgreSQL. All 124 camera tests and 214 face tests passed.
The [selector tests](../../../services/camera/tests/test_faces.py) and
[matcher tests](../../../services/face-recognition/app/tests/test_track_matcher.py)
use injected detections and synthetic pixels.

- Two 960 × 320 observations mapped to two 1920 × 640 pictures, one
  decode per sample. Reversing detection order preserved the seam face
  at (910, 112, 1010, 212) and the visitor at (1510, 112, 1610, 212).
  Overlapping candidates, even a weak bystander, withheld the crop.
  A separate 2048 × 1024 fixture sent two distinct vectors to the fake
  gallery. Only the visitor passed the unmatched review quality check.
- Generated H.264 at 128 × 64 and 256 × 128 verified the mask edge and
  equal presentation times. A simulated 75 ms offset and 2 + 3 ms of
  uncertainty passed at 80 ms. One extra millisecond failed. Reset,
  changed timestamps and expiration during matching invalidated work.
- Tiny, turned, blurred, obscured and missing faces produced reasons
  without a gallery query. A later batch rejected an 85 px IR view,
  picked the 120 px view and checked the distinct 100 px view. Both
  matched the same synthetic person. The weaker similarity was 0.76.
  Ties, stale references and conflicting views withheld identity.
- A simulated blocked native call retained its slot after cancellation.
  The next request returned busy, then fresh work succeeded on release.
  A five-person frame rotated the fifth person to the front on the next
  drain. Frames arriving during a successful match preserved a second
  arrival without repeating the first lookup.

These checks establish neither actual recognition accuracy nor GPU
capacity. Validate stream geometry, timing, per-camera quality limits and
coexistence with other GPU work separately before enabling recognition.

### Visit persistence and notices

CAM-05e passed all 145 tests from camera wheel 0.10.0, including 21
[visit tests](../../../services/camera/tests/test_visits.py). Each visit
case used a fresh schema on disposable PostgreSQL 15. Paho 2.1.0 sent and
received one synthetic QoS 1 notice through Mosquitto 2.1.2 on a private
Unix socket with networking disabled.

- Four simultaneous copies of an opaque trigger yielded one revision.
  Reordered classes survived independently. A knock alone had no track
  or face. The opt-out camera rejected sound.
- A forced outbox constraint failure left no visit, member or observation.
  A missing acknowledgement retried with the same event ID. Duplicate
  claims, superseded revisions, expired notices and a settings change
  were checked separately. Private reads exercised authorization,
  cursor recovery, stable list ordering and unknown IDs in process.
- A missed exit timed out. New epochs and supervisor restarts ended
  old tracks. Duration and observation limits both produced linked
  segments. Closed visits split and rejoined under revision checks.
- Two tracks shared a visit while retaining distinct selected frames,
  crops and decisions. A gap invalidated a pending match. A missing
  decision and a too-small face produced no unmatched result. Only
  the exact selected still appeared among five candidate media links.
  Erasing the owner removed it.

These tests used synthetic inputs. The agent, production broker, live
cameras, device grants and notification delivery stayed outside the run.

### Shadow comparison

CAM-05f, 2026-12-22. The [image check](../../../services/camera/README.md#isolated-image-check)
ran the 0.11.0 Docker image with a disposable PostgreSQL 15 database,
Mosquitto 2.1.2 and the pinned ONNX model. Networking was disabled
outside test loopback. The fixture supplied 11 generated panorama frames
and a synthetic legacy `no_face` result. Six scans used 12 tiles, five
frames were quiet, and one visit held four observations. The broker
subscriber saw only private visit notices. No face decision or media
was recorded. A second pass sent the same sequence through the actual
face mirror in a separate container on the test loopback with local
name resolution stubbed. Both bursts counted as `no_face/person`.
They committed two visits and the supervisor exited cleanly on stop.
This checks transport and object tracking. It cannot measure identity
accuracy, events outside a legacy burst or physical camera latency.

- All 151 camera tests passed from the wheel. The [supervisor tests](../../../services/camera/tests/test_shadow.py)
  used a simulated USB failure and deterministic detector. Three concurrent
  cameras completed six tiled fallback frames. A frame already 750 ms old
  had at most 250 ms left. Shutdown cancelled blocked inference. Silent
  ticks closed visits and a forced free-space reserve produced a warning.
  Verified credential separation, a read replica, a rejected competing
  supervisor, restart fencing, one decoder per fixture and a disabled input.
- All 216 face tests passed. [Four synthetic triggers](../../../services/face-recognition/app/tests/test_camera_shadow.py)
  exercised legacy alone, an enabled mirror, a disconnect and legacy alone
  again. Mock HA requests, learning and result publication each ran exactly
  once per trigger. Busy copies were skipped. No delivery or gallery change
  was attempted outside the test doubles.
- Rendered Compose with the same TTS profile in each case. The shadow
  profile added three isolated services and left existing service definitions
  unchanged. Only the separate mirror override attached the face service.
  The [existing rules](../../../services/agent/selene_agent/autonomy/seeds/camera_events.py)
  select identified, unknown and no-face topics. The bridge consumes
  triggers and publishes status as before. Check actual subscriptions,
  owner edits and enabled routines separately before a live trial.

No deployment, household media, real USB work or notifications in this step.

### Home Assistant observation

CAM-06a, 2026-12-22. The [combined test](../../../services/camera/README.md#home-assistant-inputs)
ran the agent observer against a synthetic HA WebSocket and the 0.12.0
camera image on isolated loopback. The [fixture](../../../services/camera/tests/ha_smoke.py)
sent six simultaneous classes with the same timestamp-like key, then
repeated one. A generated 11-frame burst followed. One visit contained
six HA observations and four video observations, with the key unchanged,
one legacy comparison and no face decisions. The private broker carried
only revision notices. Running without HA produced four video observations.

- All 156 camera tests passed from the wheel with disposable PostgreSQL
  and Mosquitto. [Sensor tests](../../../services/camera/tests/test_ha.py)
  covered independent credentials, rejected class changes, stale and
  oversized requests, bounded queues, expiry, both contact transitions,
  no frames and a sensor-only run without a model. Ticks continued and
  a removed input stayed disabled on restore.
- 138 agent tests passed across [HA mapping and reconnects](../../../services/agent/tests/test_camera_ha.py),
  sensor events, visitors, pairing, rooms and displays. A renamed entity
  kept its binding. Old names, replacements, disabled entries and a
  reconnect snapshot with an active sensor produced no new activity.
- Compared rendered Compose configurations with and without the face
  mirror. The HA override added a private network and two read-only
  mounts to the agent. No dashboard, paired or Android API changes.

No deployment, live HA, physical devices, household capture or real
notifications. Check actual registry permissions, clock skew, event
types and contact polarity separately before any authorized trial.

### Local sound

CAM-06b, 2026-12-22. All 173 camera tests passed from the 0.13.0 wheel
with disposable PostgreSQL, Mosquitto, loopback video and both CPU
models. The [isolated image check](../../../services/camera/README.md#local-sound)
added a [generated stereo tone](../../../services/camera/tests/synthetic_sound.py)
to the synthetic HA and burst trial. Four windows produced one alarm
observation alongside six HA and four video observations. MQTT payloads
validated as revision notices. With both optional inputs absent the
image processed zero audio windows and recorded four video observations.
The Compose profile and private mounts retained their isolation.

- [Analysis tests](../../../services/camera/tests/test_sound.py) used
  the pinned YAMNet graph for synthetic decaying impulses and a pulsed
  tone. Injected class scores tested every mapping, unselected labels,
  ambiguous glass, wind, rain and echo. Generated PCM tested silence,
  clipping, duration, relative rise, persistence, hysteresis, cooldown
  and erasure of partial buffers on failure and stop.
- [Microphone tests](../../../services/camera/tests/test_microphone.py)
  recorded an alarm with no video or HA. Selecting only level changes
  yielded one `loud_change` instead. The media directory remained empty
  of files. Opt-out opened no reader. A revision change stopped a blocked
  named pipe reader before supervisor exit. A separate generated stream
  through a named pipe also produced one alarm.

These tests do not establish field accuracy or identify playback as
the source of an echo. Check drift, latency, interference and per-class
false alarms separately on authorized hardware. No deployment, household
capture, device changes or real notifications.

### Sound and video timing

CAM-06c, 2026-12-22. All 188 camera tests passed from the 0.14.0 wheel
using disposable PostgreSQL and Mosquitto, loopback video and the two
CPU models. Ruff, formatting, offline replay and Compose validation passed.

- The [two-microphone test](../../../services/camera/tests/test_microphone.py)
  used generated stereo tones, generated video and a stub object detector.
  Two distinct alarm observations in separate visits shared one group
  ID. Only the camera with video reported a nearby sighting. No files
  appeared in the media directory and no group ID entered the notices.
- [Synthetic window and track tests](../../../services/camera/tests/test_sound_context.py)
  kept an off-screen knock separate from an HA person report and later
  vehicle sighting. A vehicle in the selected polygon appeared 87.5 ms
  before an impact window midpoint. The link disappeared on split and
  returned on merge with both original observations intact. Checks also
  covered reordered reports, non-transitive overlap, different listening
  areas, delayed video, unknown timing, ambiguous tracks, gaps and epoch
  changes. The measurement describes fixture playback only.
- The [isolated image check](../../../services/camera/README.md#isolated-image-check)
  read one alarm, six HA and four video observations through the private
  API. The legacy burst had unknown capture delay, so the alarm showed
  `uncertain` and no sighting ID. Without HA or audio, four video
  observations remained and the audio window count was zero.

Hardware timing, actual acoustic overlap and field accuracy remain
unverified. No deployment, live capture, device changes or real notifications.

### Spatial rules

CAM-07a, 2026-12-22. All 204 camera tests passed from the 0.15.0 wheel
with disposable PostgreSQL and Mosquitto, loopback video and both CPU
models. Ruff, formatting, offline replay, the example settings and
Compose validation passed.

- The [spatial tests](../../../services/camera/tests/test_spatial.py)
  distinguished a street pass and endpoint contact from crossings in
  both directions. Two lines crossed in one step were ordered at 475
  and 525 ms even with their definitions reversed. A mirrored view
  reversed direction and kept sound and zone checks on the same foot.
  A moving vehicle reached two seconds of dwell before stopping twice.
- The fixtures exercised boundary jitter, concave polygons, host and
  camera masks including a step touching a masked vertex, quiet frames,
  weak matches, missed scans, long intervals, epoch changes and concurrent
  tracks. An injected outbox failure rolled back a transition between
  heartbeats. Retry kept one confirmation and a subsequent split retained
  its facts.
- Both [isolated image checks](../../../services/camera/README.md#isolated-image-check)
  reported a single dwell and a single stop for the person on the path.
  The vehicle outside it had neither. The private API returned four
  observations with video alone and eleven with synthetic HA and audio.
  Revision notices kept the same fields.

These results use generated scenes and coordinates. Real camera calibration,
threshold tuning and field accuracy remain unverified. No deployment,
live capture, device changes or real notifications.

### Cross-camera links

CAM-07b, 2026-12-22. All 226 camera tests passed from the 0.16.0 wheel
with disposable PostgreSQL and Mosquitto, loopback video and both CPU
models. Ruff, formatting, offline replay, schema generation, both settings
examples and Compose validation passed.

- The 22 [route tests](../../../services/camera/tests/test_routes.py)
  used generated tracker input. The [example](../../../services/camera/fixtures/routes.yaml)
  points the two lines in opposite directions. Crossings 1750 ms apart
  had a combined error radius of 152 ms. Their confirmations were 1900 ms
  apart. Private HTTP detail on a read-only connection kept the departure
  identity out of the arrival visit.
- Reordered writes produced the same direction. Duplicate HA reports
  produced no extra revision. Incorrect, late and ambiguous corroboration,
  unknown legacy delay, different sessions, turnarounds, conflicting people
  and excessive travel times gave no link. Simultaneous departures and
  arrivals stayed separate. A second possibility at the time boundary
  or a fork to a third camera withdrew the earlier suggestion.
- An injected outbox failure rolled back both revisions and the dismissal.
  Two concurrent dismissals committed one edit. The decision survived
  restart, schema initialization and local regrouping. Undo restored
  the suggestion without changing members or face decisions.
- Both [isolated image checks](../../../services/camera/README.md#isolated-image-check)
  passed on the existing single-camera legacy path. Video alone returned
  four observations. Video with synthetic HA and audio returned eleven.

These checks do not establish field accuracy, clock calibration or travel
times for any physical route. No deployment, live capture, device changes
or real notifications.

### Visit access

CAM-08a, 2026-12-22. The camera 0.17.0 wheel passed 228 tests with
disposable PostgreSQL, Mosquitto, loopback video and both CPU models.
The [visit tests](../../../services/camera/tests/test_visits.py) exercised
sound filtering before pagination, exact ownership, PNG crops and thumbnails,
silent MP4 decoding, shared file refusal, stale revisions, erasure and
policy changes on a read-only connection.

- The agent passed 866 tests in an isolated container with a disposable
  autonomy schema, UTC and synthetic tool settings. The live memory review
  integration was excluded. Two Qdrant version checks warned while offline.
  [Visit tests](../../../services/agent/tests/test_camera_visits.py)
  covered older roles, display denial, peer and people grants, hidden audio,
  withdrawn links, single and invalid ranges and revocation during transfer.
- The [isolated image check](../../../services/camera/README.md#isolated-image-check)
  combined generated tracking, six HA labels and one classified alarm.
  The agent returned activity through both routes. The phone without sound
  access received no alarm. The dashboard retained the local revision.
- The dashboard production build and 26 synthetic Chromium tests passed,
  including selecting history cameras and removing dependent grants.
  Verified the Compose overlay with and without the HA and mirror overrides,
  Nginx syntax with a temporary certificate and 143 mobile route references.

No deployment, real notifications, household capture or physical device
checks. See [phone verification](#personal-phone-visits) for CAM-08c.

### Activity timeline

CAM-08b, 2026-12-22. The [dashboard](../../../services/agent/frontend/README.md)
uses the [visit contract](../../api-reference.md#dashboard-activity).

- All 229 camera tests passed from the 0.18.0 wheel with temporary
  PostgreSQL, MQTT, generated streams and the pinned SSD and YAMNet models.
  Search precedes paging. Tests covered time bounds, hidden sounds,
  crossing direction, zone and matching a person and outcome on the
  same decision. An oversized merge rolled back both visit revisions.
- All 867 agent tests passed with an isolated database and synthetic
  settings, excluding live memory review. Two offline Qdrant version
  warnings remained. Verified separate dashboard credentials, origin
  checks, read-only phone access, stale edits and older service behavior.
  The Compose check compared read and edit overrides with and without
  HA and mirror integration. The companion check covered 144 routes.
- The [isolated image test](../../../services/camera/tests/visits_smoke.py)
  ran both projections, filtered by zone and split a synthetic doorbell
  signal after closure. Repeating the request returned 409. Merging it
  back restored all original observations and recorded two moves.
- The production dashboard build and 30 Chromium tests passed. Checked
  20 routes at 320, 390, 768, 1024 and 1366 px. The visit checks exercised
  keyboard access, linked visits, image selection, muted playback, URL
  release, background clearing, stale revisions and a lost reply. Untagged
  lossless RGB initially looked green in Chromium. Explicit sRGB metadata
  restored the expected test pixel. The offline demo also ran through
  both edits and reflowed at up to 200% text size.

No deployment, household capture, physical device, real notification or
screen reader checks. Recording remains off in shadow mode. Other browsers
still need playback checks with the generated RGB MP4.
Rule and delivery history depend on later camera work.

### Personal phone visits

CAM-08c, 2026-12-22. The [Android tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/VisitHistoryTest.kt)
use a loopback HTTPS server, generated PNG and a byte-for-byte copy of
the [silent MP4](../../../services/agent/frontend/tests/synthetic.mp4).
Check the [phone review](../../../../havencore-companion-app/docs/mobile-design.md#camera-visits)
for reproduction steps.

- Tested separate camera, sound, clip and people access, stale cursors,
  interrupted transfers, withdrawn links, keyguard and revocation with a
  still on screen. No dashboard fallback or display access.
- PyAV decoded ten frames on the host. Media3 read one 240 × 128 AVC
  track, codec `avc1.F4000B`, duration two seconds, with audio disabled.
  The simulated Android 35 device lacked a compatible decoder. The app
  reported this and kept the ordered text sequence. A simulated first
  frame exercises playback controls independently of codec availability.
- Real Android decoding of High 4:4:4 Predictive RGB, color fidelity,
  secure windows, TalkBack and interruption on hardware remain unverified.
  No deployment, installation, household capture or real notifications.

### Grouped face review

CAM-08d, 2026-12-22. The [review inbox](../face-recognition/README.md#grouped-reviews)
uses face-service snapshots. These checks used generated JPEGs, simulated
embeddings and disposable PostgreSQL. They measure review behavior.
Recognition accuracy and live track ingestion require separate trials.

- All 230 face tests passed, including schema migration and
  [grouped review](../../../services/face-recognition/app/tests/test_review_groups.py).
  Three available views and one missing photo in a single segment yielded
  one entry with the best available crop. A new segment and another camera
  stayed distinct. An identified track left the second person visible.
  No-face and ambiguous rows stayed out. One existing Pydantic warning.
- Verified all-or-nothing changes, fresh evidence checks on excluded rows,
  concurrent decisions, exact receipt replay, undo without training and
  revocation during inference. A changed cleanup scope or new event
  blocked deletion. Shared photos survived and a failed unlink retried.
- All 868 agent tests passed with synthetic settings, excluding live
  memory review. Two offline Qdrant version warnings. Checked dashboard
  isolation, read versus review, displays, reauthorization, receipt
  validation and count-only phone cleanup.
- Dashboard build and 32 browser tests passed. The offline fixture also
  exercised selection, undo and cleanup preview at 320 and 1366 pixels.
  Android debug assembly, lint (11 warnings, zero errors), all 399
  simulated tests and 150 route references passed. The [phone tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/VisitorsTest.kt)
  cover opt-in selection, stale replies, permission loss after pause
  and changing cleanup scope. Hardware accessibility, field accuracy
  and review burden per 100 visits remain unmeasured.

### Dashboard camera setup

CAM-08e, 2026-12-22. Synthetic inputs only. Camera 0.19.0 built as an
offline wheel. All 233 camera tests passed with disposable PostgreSQL,
a private Mosquitto socket, loopback streams and pinned CPU models.

- [Setup tests](../../../services/camera/tests/test_setup.py) checked
  separate credentials, masked file probes with reversed roles, a
  missing file and model, invalid input choices, host budgets, inheritance,
  tampered previews, two competing saves and a failed worker swap. A
  score change retained the same reader with one open. A restore left
  the other profiles intact and could not resume a paused source.
- Stopping one camera invalidated its burst and pending notice. The
  peer retained its reader and eligible notice. Stopping the final
  camera survived a restart. The original seed could resume one camera
  through a reviewed edit. A changed seed was refused. A generated
  stereo signal exercised opt-in analysis, stop and queue clearing.
- All 870 isolated agent tests passed excluding the live memory review
  integration test. Two compatibility warnings came from unavailable
  Qdrant. [Synthetic HA and private endpoints](../../../services/agent/tests/test_camera_setup.py)
  exercised renamed, disabled, unrelated and mismatched registry entries,
  same-origin checks, bounded bodies and credential separation.
- The dashboard built and all 34 Chromium tests passed. Setup covered
  keyboard selection, edits, revision comparison, stale and lost replies,
  background clearing and layouts from 320 to 1366 pixels. The standalone
  offline simulation passed at 320 and 1120 pixels. The companion
  inventory checked 152 method and path references. Android changes
  were documentation only.
- The [isolated rehearsal](../../../services/camera/test-shadow.sh) ran
  current source over cached image dependencies with a synthetic HA
  server, generated video and audio. The agent exercised visit reads,
  grouping, setup preview, publication, stale replay rejection and pause.
  Rendered Compose with and without the HA and mirror overlays. Only
  the agent gained the private connection and read-only setup credential.

No deployment, live cameras, microphone capture, real notifications or
device changes. Screen reader checks, optical alignment, upstream lag
and real resource limits remain separate trials.

### Geometry editor

CAM-08f, 2026-12-22. Camera 0.20.0 built offline. All 237 tests passed
with disposable PostgreSQL and Mosquitto, generated video, loopback
streams and the pinned CPU models. Ruff, formatting, schema generation,
smoke replay, both settings examples and Compose configuration passed.

- [Setup tests](../../../services/camera/tests/test_setup.py) rejected
  crossing polygons, repeated endpoints, duplicate IDs, out-of-range
  vertices, host overrides and tampered reviews. Reversing a walk reversed
  its crossing direction and moved the stop before the crossing. A
  projected walk applied exclusions before projection. The restored
  camera kept its geometry through restart.
- A synthetic burst frame arrived while publication held the worker
  lock. The old worker skipped it and the replacement rejected its
  session. The pending visit notice became ineligible. Changing a
  local file camera's mask emptied its ring and both queues and started
  both readers with the new mask.
- [Evidence tests](../../../services/camera/tests/test_evidence.py)
  changed masks during a thumbnail read and still encoding. Neither
  could release old pixels after a supervisor reload. New pixels in
  the exclusion were black. Old stills, thumbnails and clips remained
  blocked after relaxing the policy and were removed on expiry.
- The [isolated rehearsal](../../../services/camera/test-shadow.sh)
  exercised draft geometry, walk results, save, stale review rejection,
  readback and pause through the agent. All 870 isolated agent tests
  passed excluding live memory review. Two offline Qdrant compatibility
  warnings. Companion documentation only, 152 method and path references
  checked. No change to phone or display grants.
- The production dashboard built and all 36 Chromium tests passed.
  Keyboard input, single taps, undo, review clearing and camera changes
  ran against synthetic responses. Layout checks included 320 to 1366
  pixels and double text size. The standalone offline simulation passed
  at 320 and 1120 pixels. Its illustrative walk approximates the server
  evaluator.

No deployment, installation, live camera use, device changes or real
notifications. Screen readers, physical controls and alignment still
need separate trials.

### Personal phone camera setup

CAM-08g, 2026-12-22. The agent and phone use the existing private
setup service. Camera runtime and settings schema unchanged.

- All 874 isolated agent tests passed with disposable PostgreSQL.
  Live memory review was excluded. Two offline Qdrant compatibility
  warnings. [Setup tests](../../../services/agent/tests/test_phone_setup.py)
  exercised exact grants, default-off roles, kiosk denial, role removal,
  revocation during catalog access, hidden fields, inconsistent previews,
  blocked restores, expired and transferred proofs and attempted reuse.
- The production dashboard built and all 37 Chromium tests passed.
  At 320 pixels the permission editor rejected a wildcard and reviewed
  one exact setup ID independently of visit history.
- The [isolated rehearsal](../../../services/camera/tests/visits_smoke.py)
  used the cached camera 0.20.0 test image with synthetic media and
  loopback-only agent requests. The phone read the authorized draft,
  reversed the walk, published a changed detection rate, received a
  conflict on reuse, restored one camera, paused it and read back the
  retained geometry at revision 6.
- [Android setup checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  passed with 413 simulated tests. The 14 setup tests covered profiles,
  geometry, an uncertain write after commit, stale revision, mismatched
  readback, revocation, lock, rotation and wall mode. After two label
  edits, debug assembly, lint (11 existing warnings, no errors) and the
  setup tests passed again. Reviewed 390 dp light and 320 dp dark
  Robolectric captures, the latter at 150% text size.
- The [coverage inventory](../../../../havencore-companion-app/docs/mobile-coverage.md)
  verified 155 method and path references. The standalone offline guide
  loaded all nine synthetic captures at 320 and 1366 pixels.

No deployment, installation, live input or real notifications. Physical
alignment, keyboard handling with an on-screen keyboard and TalkBack
remain hardware checks.

### Gallery curation

CAM-09a, 2026-12-22. The isolated face runner passed 239 tests with
temporary PostgreSQL, synthetic JPEGs, injected detections, mocked
publishing and both simulated search and in-memory Qdrant. The isolated
agent suite passed 874 tests excluding live memory review. Mobile coverage
remained at 20 pages and 155 method/path pairs.

- Fresh initialization and repeated upgrades preserved legacy rows.
  A verified automatic photo kept its reference links after its detection
  expired. A subsequent correction withdrew both photos and cleared a
  dependent name. Simulated vector deletion failure left a durable retry.
  Repair matched the dependent again without publishing or learning.
- A blocked unlink still allowed vector deletion. A second point claiming
  a current image failed SQL verification and rebuild removed it.
- Tests covered camera and angle counts, explicit hat and outdoor tags,
  missing files, exact and near duplicates, the selected view versus
  the weakest match, protection at capacity and rollback. Unconfigured
  cameras, automatic-only evidence and disabled modes could not train.
- The bounded review queue ranked missing conditions first and counted
  an identical JPEG under two camera IDs just once. Expiry,
  edits, deletion and missing evidence suppressed stale candidates.
  Review required an explicit reference action to add a searchable photo.

These checks do not calibrate the pose bands, duplicate cutoff or
day/IR proxy. Real capture, deployment and physical checks remain separate.

### Guided enrollment

CAM-09b, 2026-12-22. All checks used synthetic data and isolated services.

- The face suite passed 243 tests with disposable PostgreSQL and
  injected face detections. Guided cases checked a single HA request,
  cancellation during capture, discard, expiry, duplicate and ambiguous
  photos, failed rechecks, deletion, wrong proofs and grant loss during
  save. Unapproved samples left no JPEG, detection, point or publication.
  Skip preserved the event. Approval verified the current suggestion
  and an identical review retry returned the same receipt.
- The isolated agent suite passed 876 tests excluding live memory review.
  Checks included dashboard origin and credential rejection, read-only
  and display boundaries, unchanged identity scopes, exact camera access,
  mid-request revocation and mismatched receipts.
- The production dashboard build and 42 synthetic Chromium tests passed.
  Reviewed desktop and narrow captures, keyboard cancellation, camera
  labels, separate consent, hidden-tab discard, stale suggestions and
  lost replies. The mobile inventory matched 20 pages and 160 method
  and path references.
- The [Android checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  covered mock HTTPS, lifecycle clearing and synthetic screens. Compare
  the selected crop and actual camera perspective before relying on
  left and right guidance. Live capture, hardware accessibility,
  notifications, deployment and installation were outside this check.

### Household rule replay

CAM-10a, 2026-12-22. The [agent rule tests](../../../services/agent/tests/test_camera_rules.py)
passed 37 checks. The full isolated agent suite passed 913 tests with
disposable PostgreSQL, excluding live memory review. Two unrelated
origin tests warned that Qdrant version discovery was unavailable.

- All 21 [example outcomes](../../camera-plan.md#rules-worth-shipping)
  matched in a read-only container without networking. Raising the gate
  threshold from 30 to 31 seconds changed only the three gate outcomes
  to history. The camera v1 fixture's `path_dwell` rule yielded history
  at home and priority when away or sleeping.
- Checked missing, stale, future, conflicting and unavailable presence,
  mode overrides, overnight weekdays, the spring gap and both autumn
  occurrences. A second person defeated the solo exception. A decision
  from another segment could not supply identity. Tests also covered
  contact changes, sound alone, mismatched directions, gaps, priority
  ties, escalation and cooldown expiry.
- Repeated evaluations returned the same explanation without changing
  the visit. An audit hook guarded the CLI against writes, sockets and
  subprocesses. No registry, notifier or engine loaded. Visit read tests
  kept segment IDs private. Mobile coverage remained at 20 dashboard
  pages and 160 method and path references.

The [simulator](design.md#replay-household-rules) has no deployment,
physical device, capture or delivery path. Live input quality and alert
delivery were outside these checks.

### Camera policy editing

CAM-10b, 2026-12-22. Verified [policy configuration](design.md#configure-camera-rules)
with synthetic inputs. No delivery, live camera access, deployment,
installation or device changes.

- The isolated agent suite passed 927 tests against disposable PostgreSQL,
  excluding live memory review. Two unrelated origin tests warned about
  Qdrant version discovery. The 14 [policy tests](../../../services/agent/tests/test_camera_policies.py)
  covered simultaneous saves, modified and expired previews, duplicate
  labels, reassigned rooms, revoked phones, invitation removal, opt-out,
  regrant, priority ties, empty and conflicting presence, quiet boundaries,
  contact conflict, line, dwell, sound and identity examples. Preview
  left policy and recipient tables empty on first use.
- The production dashboard build and 43 Chromium tests passed. Keyboard
  review covered widths of 320, 390, 768 and 1366 pixels, stale changes
  and a lost response. A separate Chromium run routed the real dashboard
  requests to the agent with a synthetic setup catalog and temporary
  database. At 23:00 UTC a 30-second porch dwell matched priority when
  away or sleeping. Quiet hours held both in history. After saving and
  reading back, removing quiet hours in a new draft restored priority.
  Missing, conflicting and stale presence stayed in history.
- Android passed [426 simulated tests](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
  Debug assembly, lint and the seven rules tests passed after a unit
  label adjustment. Reviewed synthetic light, dark and large-text layouts.
  The inventory covers 20 pages and 165 method and path references.
  Hardware, screen reader and real alert checks remain separate.

### Camera alert delivery

CAM-10c, 2026-12-22. [Agent tests](../../../services/agent/tests/test_camera_alerts.py)
used temporary PostgreSQL 15 schemas, synthetic time and pairings, a
loopback camera feed, fake HA and a fake ntfy receiver. The agent and
disposable database shared an isolated network namespace without external
network access. The suite passed 963 tests including 36 camera alert
checks, excluding live memory review. Two origin tests warned about
Qdrant version discovery.

- Concurrent workers, a replayed cursor, reordered revisions, a lost hint
  response, repeated pickup and stale receipts produced one ordinary
  notification for a member and one priority replacement with the same
  ID. A second member still alerted. Cross-camera tests suppressed the
  corroborated arrival and a grouped knock while keeping a separate person.
- Three animal subjects produced one hourly phone digest. Exercised
  rate limits, pause and resume, quiet transitions, stale HA, disabled
  and legacy producers, a stalled read alongside a healthy visit,
  100 stale changes before a fresh event and expiry at pickup. Checked
  withdrawal before dispatch, hint and pickup, removed people and
  sound grants, room reassignment and role loss. Only the content-free
  hint reached the fake topic. The display got only generic public text.
- A separate check used the camera package's real visit writer and v1
  FastAPI reads against disposable PostgreSQL. Replaying the two changes
  and authoritative detail for a synthetic HA person and animal through
  the agent produced one immediate alert and one digest at the next hour.
- [Android contract](../../../../havencore-companion-app/docs/wire-protocol.md#camera-alerts)
  and inventory updated. The coverage check passed for 20 dashboard pages
  and 170 distinct method and path references. No Android code changed.
  Real notification transport, Android pickup, installation, deployment,
  device behavior and household capture were outside this verification.

### Shadow and replay isolation

CAM-13d, 2026-12-22 UTC. We reproduced the [five producer results](readiness.md#delivery-boundary)
on `51548a8` and ran the updated [camera alert tests](../../../services/agent/tests/test_camera_alerts.py)
in the agent image with the checkout mounted read-only. Only the
disposable PostgreSQL 15 container shared its offline network namespace.
The camera, HA and hint receiver used loopback doubles. From `/app`,
`python -m pytest -q --ignore=tests/test_integration_memory_review.py`
passed 1,158 tests including 84 camera alert cases. Two origin tests
warned about offline Qdrant version discovery.

- Armed the reviewed policy with a consenting phone, an assigned room
  and a separately approved public preview. Each of the five producers
  in shadow, replay and missing mode yielded zero queue rows, hints,
  phone or display items, HA preview requests and submissions, including
  at the next UTC hour. Replay health was simulated.
- A production health response could not promote a visit with missing,
  nonproduction or mismatched source fields. Changed the writer, mode,
  revision and authority after submission but before sending a hint.
  Checked pause, restart, stale or unavailable health, pending immediate
  alerts, queued digests, receipts and a swap during JPEG transfer.
  Restoring the old schema and applying the upgrade twice left old rows
  ineligible. A new run could deliver its own digest without counting
  the previous run's members.
- Only the isolated double supplied matching [production authority](design.md#deliver-camera-alerts).
  Positive controls exercised delivery, deduplication and authorized
  public JPEG reads. No live access, deployment, device or real alert.
  Repeat with the packaged worker once production ownership exists.

### Opening camera alerts

CAM-10d, 2026-12-22. Synthetic fixtures and fake recipients only.

- The isolated agent suite passed 973 tests with disposable PostgreSQL 15,
  excluding live memory review. Two origin tests warned about Qdrant
  version discovery. The [alert checks](../../../services/agent/tests/test_camera_alerts.py)
  include ten new cases. A phone, another tablet in the same room and
  an event predating approval could not fetch the public JPEG. A delayed
  HA response was discarded on revocation, role loss, mapping removal,
  revision change, reassignment, expiry, dismissal and pause.
- Decoded separate FastAPI phone and display responses with the compiled
  Android serializers. The phone received the synthetic visit. Only the
  public feed had a preview flag and its own delivery ID. The dashboard
  production build and 43 synthetic Chromium tests passed. The mobile
  inventory checked 20 pages and 171 route references.
- [Companion checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  passed debug assembly, lint with 11 existing warnings and 440 tests.
  Exercised secure detail, keyguard, origin change, rotation, interrupted
  reads, muted clips, replacements, lost receipts and disabled notifications.
  Tablet checks included owner switches, quiet hours, mismatched feeds,
  silent tap-only views, a delayed frame at expiry and lock during pickup.
  Reviewed synthetic phone and tablet renders. No deployment, installation,
  household capture, real notifications or physical device checks.

### Timed scene evidence

CAM-11a, 2026-12-22. The [fixture check](../../../scripts/vllm-trial/camera_loader.py)
used the camera store's masked RGB encoder, the agent's selector and the
pinned vLLM image on CPU with networking disabled. Every generated frame
encodes its number in two color channels. Frame 356 alone carries an
action marker in the third. The loader returned the expected source
numbers in order and the excluded edge stayed black in every sample.

| Input to the loader | Samples | Frame 356 |
|---|---:|---|
| Original 4 s at 30 fps | 8 | Outside the clip |
| Original 16 s at 30 fps | 32 | Missed |
| Original 30 s at 30 fps | 32 | Missed |
| Selected 4 s from the 30 s source | 8 | Present |
| Selected 16 s from the same source | 32 | Present |
| Exact still | 1 | Present |
| Before and after pair | 2 | Present in the first image |

To repeat from the repository root, use a Python environment with the
camera package's video dependencies and the Compose vLLM image already
cached. The pipe carries generated media only. No model weights, live
service, camera, GPU or output files are required.

```bash
set -o pipefail
image=$(awk '/^  vllm:$/ {found=1} found && /^    image:/ {print $2; exit}' compose.yaml)
PYTHONPATH=services/camera:services/agent python3 -B scripts/vllm-trial/camera_loader.py generate |
  docker run --rm -i --pull never --runtime=runc --network none \
    -e HF_HUB_OFFLINE=1 -e CUDA_VISIBLE_DEVICES= \
    -v "$PWD/scripts/vllm-trial/camera_loader.py:/check.py:ro" \
    --entrypoint python3 "$image" /check.py check
```

The isolated agent suite passed 990 tests with disposable PostgreSQL 15,
excluding live memory review. Two origin tests warned about Qdrant version
discovery. The 17 [scene tests](../../../services/agent/tests/test_camera_scenes.py)
cover timing and gaps, distinct stills, a real decoder subprocess, fake
Glimmer replies, endpoint pinning, redirects, unsupported claims, busy and
full queues, timeouts, cancellation, budgets, duplicates, revision changes,
expiry and revocation. After adjusting sharpness scoring for contrast
changes near a mask, repeated the loader check and all 23 scene and visit
tests. The 14 host runner tests and mobile inventory also passed.

This verifies sample selection and response handling. Model interpretation,
host contention, live capture, deployment and hardware trials remain
separate. No household media or real recipients were used.

### Movement summaries

CAM-11b, 2026-12-22. The [movement tests](../../../services/agent/tests/test_camera_movement.py)
use synthetic private visits. The [scene tests](../../../services/agent/tests/test_camera_scenes.py)
exercise the optional description path with generated video and fake local
replies. Repeat both from the agent test container in `/app` with
`python -m pytest -q tests/test_camera_movement.py tests/test_camera_scenes.py`.

- A known person and a second person crossed inward together. Only the
  matching segment carried an identity. Reversing the line mapping
  reversed the interpretation. The local after-hours boundary used the
  crossing time even when confirmation came later.
- A reported change in household presence remained separate from the
  contact and direction. Conflicting estimates and simultaneous opposite
  contact edges stayed explicit. Stale, future and unavailable readings
  could not explain a crossing. A quiet timeout gave no departure.
- A gap broke recognition continuity, repeated approaches, delayed
  confirmation, occupancy changes and dwell comparisons. Two approaches
  30 seconds apart gave one repeat. A close group alone gave none.
- A three-second vehicle stop overlapped 12 seconds of measured person
  dwell in the same parking zone. Moving the stop to another zone or
  ending it before the dwell prevented the association. Multiple dwell
  thresholds kept the longest measurement per member for that stop.
- The optional hint referred to a real sample at 2700 ms. A claim at
  2701 ms fell back to the same findings as a busy queue or missing
  clip grant. Revocation, an edited visit and withdrawn evidence after
  analysis each prevented the result from being returned.

All 1,011 agent tests passed with disposable PostgreSQL 15 and live
memory review excluded. Two origin tests warned about Qdrant version
discovery. Ruff, the 14 host runner tests and mobile inventory passed.
These checks cover the [agent summary](design.md#summarize-movement).
Live model quality, household capture, deployment and device trials
remain separate. No real notifications were sent.

### Doorstep comparisons

CAM-11c, 2026-12-22. The [parcel tests](../../../services/agent/tests/test_camera_parcels.py)
generate six-second silent clips with a 32 by 32 doorstep inside a
changing background. They use a fake private visit service, supplied
weather readings and dry-run notice keys. Run from the agent test
container in `/app` with `python -m pytest -q tests/test_camera_parcels.py`.

- Duplicate, reordered visits produced one delivery with views at
  1 and 5.5 seconds. Moving the object and checking it again preserved
  the item ID. Replaying a newer visit revision with the prior notice
  key suppressed another notice.
- A blocked view stayed uncertain. A matching before view and clear
  after view around a later approach supported one removal follow-up.
  A second delivery inherited neither follow-up. An unexplained
  disappearance ended the association even if a lookalike returned.
- Snow and a new sighting after the requested delay allowed one reminder.
  Early or stale sightings, future or stale readings, dry or missing
  weather, changed policy and missing opt-in produced none.
- A transient change, multiple objects, darkness, a lighting change,
  overlapping clips, broken media and a coverage gap stayed uncertain.
  A different zone, mixed subjects, late data and incomplete or mistimed
  approaches could not establish delivery.
- Missing grants, expired evidence and wrong camera or configuration
  prevented media reads. Revocation, an edited original visit and a
  withdrawn reference during follow-up prevented the result.
- A separate check used the camera package's `encoding.clip` with 40
  generated 640 by 360 frames alternating between 120 and 180 ms.
  A mask outside the doorstep allowed one possible delivery. Moving
  the mask into the rectangle produced uncertainty and no notice. Both
  comparisons cited the original frames at 900 and 5400 ms.

All 1,046 agent tests passed with disposable PostgreSQL 15 and live
memory review excluded. Two origin tests warned about Qdrant version
discovery. Ruff, all 14 host runner tests and mobile inventory passed.
The [tracker](design.md#compare-doorstep-visits) has no live input or
notification path. These generated scenes do not measure performance
in household lighting or weather.

### Wildlife and activity recap

CAM-11d, 2026-12-22. Generated detector outputs, silent clips and
sensor edges only. No household media or delivery.

- All 240 camera tests passed from the 0.21.0 wheel with disposable
  PostgreSQL 15 and an isolated broker. [Animal-only tracking](../../../services/camera/tests/test_visits.py)
  requested no main frame alignment or matcher calls. Verified both SSD
  label maps with fixtures, rejected shared and erased clip candidates
  and paged 4,500 sightings across a tied boundary without losing a row.
  The isolated shadow check used updated source on the cached camera test
  image. Its synthetic six-class visit reached both recap routes. Checked
  the Compose profile and overlays with example settings.
- All 1,051 agent tests passed with disposable PostgreSQL 15 and live
  memory review excluded. Two origin tests warned about Qdrant version
  discovery. The [grouping tests](../../../services/agent/tests/test_visit_recap.py)
  cover five-minute spacing, the half-hour bound, gaps, session changes,
  mixed or weak labels and repeat observations. [Reader tests](../../../services/agent/tests/test_camera_visits.py)
  check dashboard separation, hidden sound, revocation and exact PNG
  selection from a generated clip. Deletion or grant loss during the
  read prevented disclosure. Ruff and 14 host runner tests also passed.
- Production dashboard build and all 44 Chromium tests passed. Checked
  keyboard opening, earlier activity, source navigation, an expired frame,
  service failure, hiding and widths from 320 to 1366 pixels. The
  [Android checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  include the paired gallery and simulated grant changes. Physical
  accessibility and detection accuracy remain unverified.

### Private history questions

CAM-11e, 2026-12-22. The agent ran in an isolated container with
disposable PostgreSQL 15, the autonomy schema and synthetic settings.
From `/app`, `python -m pytest -q --ignore=tests/test_integration_memory_review.py`
passed 1,085 tests. Two origin tests warned about Qdrant version
discovery. Live memory review stayed excluded.

- The 34 [question tests](../../../services/agent/tests/test_visit_history.py)
  compare the private MCP schema and result with the paired handler.
  Missing context, spoofed caller fields, duplicate phone labels,
  displays, dashboard requests and unauthorized cameras failed before
  any history read. The loopback fixture disables access logs like the
  [camera supervisor](../../../services/camera/haven_camera/service.py).
  Captured agent logs and validation errors omitted private inputs.
- Tested household midnight, 23 and 25 hour days, a repeated hour with
  offsets and clarification for skipped times, unclear clocks and unknown
  speakers. A 30 visit fixture checked the scan and citation limits.
  Separate observations could not jointly satisfy identity and zone
  filters. Withdrawn evidence, changed revisions, mixed cameras, late
  sightings and in-flight revocation prevented disclosure.
- The [isolated shadow check](../../../services/camera/tests/visits_smoke.py)
  used the cached CAM-11d camera test image, current agent source,
  generated frames and audio, synthetic HA inputs and a fake phone.
  A ten minute path query cited the tracked person and omitted the
  ungranted alarm. Ruff passed on changed Python files. The mobile
  coverage checker verified 20 pages and 176 method and path references.
  Android changes were documentation only. No deployment, household
  capture, hardware changes or real notifications.

### Camera health

CAM-12a, 2026-12-22. Checked the [health report](../../api-reference.md#camera-health)
with generated streams, fake Home Assistant inputs and a simulated phone.
Recognition totals cover completed mirrored bursts only. Measuring accuracy,
latency and resource use in a household still requires a separate trial.

- All 242 camera tests passed against the 0.22.0 wheel with disposable
  PostgreSQL 15 and Mosquitto, CPU ONNX, YAMNet and simulated Coral.
  Checked repeated masked samples across stream restarts, detector delays,
  pending and dropped work, rate limits, timeouts and fallback. The
  [isolated replay](../../../services/camera/tests/visits_smoke.py) ran current
  camera source over a cached test image. Both clients read the selected
  camera, ungranted metrics stayed hidden and pausing cleared readings.
  The Compose profile resolves to 0.22.0 without published camera ports.
- All 244 face tests passed with four existing Pydantic warnings. Quality
  gates and the optional mirror header carried categorical rejection
  reasons without names or scores. Ruff passed on the camera, agent and
  mirror changes. The face pipeline and quality gate tests retained 22
  existing findings.
- All 1,087 agent tests passed with the live memory review suite excluded
  and two Qdrant discovery warnings. [Health tests](../../../services/agent/tests/test_camera_health.py)
  covered missing and expired reports, invalid timestamps, stalled streams,
  idle mirrors, display denial, mixed credentials and revocation during a read.
- The dashboard production build and 45 tests passed. Checked keyboard use,
  reduced motion, camera switching, expiry, unavailable versus zero values
  and recovery in Chromium from 320 to 1366 pixels. The compiled Android
  client decoded full, restricted and expired agent responses. Debug build,
  lint, 449 Android tests and the 20-page coverage check passed. See the
  [phone handoff](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  for simulated layouts and remaining device checks. No deployment,
  installation, household capture, device changes or real notifications.

### Camera calibration simulator

CAM-12b, 2026-12-22. The [dashboard simulator](../../api-reference.md#camera-calibration-simulator)
uses a separate fake Home Assistant number for each example. The labels
include missed visitors independently of the simulated camera. These
counts illustrate the decision rule only.

| Example | Current and proposed setting | Visitors detected | False triggers |
|---|---|---|---|
| Entry | Sensitivity 60 to 65 | 4 to 6 of 6 | 0 of 4 |
| Garden | Sensitivity 70 to 65 | 4 of 4 | 3 to 0 of 5 |
| Path | Delay 750 to 500 ms | 3 to 5 of 5 | 0 of 4 |
| Drive | Delay 500 to 750 ms | 4 of 4 | 3 to 0 of 4 |
| Gate | Sensitivity 80, already at maximum | 3 of 4 | 0 of 2 |

- All 1,120 agent tests passed in isolation with disposable PostgreSQL 15,
  excluding live memory review. Two Qdrant discovery warnings remained.
  The 33 [calibration tests](../../../services/agent/tests/test_camera_calibration.py)
  covered bounds, tradeoffs, changed capabilities and automations,
  separate restore approval, invalid or expired reviews, readback and
  revision conflicts even when the value matched. Five simultaneous
  confirmations advanced one revision. A lost acknowledgement or first
  readback never caused a repeated write. Ruff passed on the new files.
  The agent entry point retained the same 29 existing findings.
- The dashboard production build and all 46 browser tests passed.
  Checked keyboard review and cancellation, hidden pages, lost replies
  and recovery. Routed Chromium requests from the compiled dashboard to
  the isolated agent handler for all five examples. Inspected the review,
  verified change, restore and failure layouts from 320 to 1366 pixels.
  The companion coverage check passed for 20 pages, 132 groups and 179
  route references. Companion changes were documentation only.
- No deployment, household capture, device changes or real notifications.
  Measuring physical sensitivity, timing and missed events requires a
  separate controlled trial with independent labels.

### Extension kit

CAM-12c, 2026-12-22. Built the camera 0.23.0 source distribution and
wheel offline on Linux x86-64, CPython 3.10.12. Follow the
[quick start](../../../services/camera/EXTENDING.md#first-run) for the
commands, pins, fixture generators and interpretation. Each of the
three comparisons ran twice in fresh processes with
`OPENBLAS_NUM_THREADS=1`. Each pair produced identical `results`.
Times and peak memory below are observed ranges, including setup.

| Workload | Wall seconds | CPU core-seconds | Peak RSS MiB |
|---|---:|---:|---:|
| Painted parcel and rings | 1.11–1.21 | 1.11–1.21 | 108.7–109.1 |
| ONNX SSD and rings | 8.11–8.16 | 19.83–20.08 | 253.1–254.7 |
| Numbered video | 0.436–0.442 | 0.436–0.442 | 80.4–80.5 |

- The two detectors saw the same 24 generated frames. Whole-frame
  policies made 24, 10 and 13 calls. Overlapping tiles made 48, 20
  and 26. The [sample](../../../services/camera/haven_camera/sample_adapter.py)
  found the painted parcel in 4, 1 and 2 of four labeled frames for
  each layout. The remaining frames were skipped by the motion gate.
  SSD lacks that class. Continuous scanning with SSD found 6 of 21
  person boxes in whole frames and 20 of 21 with tiles.
- The [ring trial](../../../services/camera/haven_camera/resource_benchmark.py)
  retained 20,000,000 bytes per camera at 20, 60 and 120 simulated
  seconds. Each of three rings expired 1,000 of 1,200 packets and held
  zero bytes after clear. This checks memory accounting without readers.
- The [video comparison](../../../services/camera/haven_camera/video_benchmark.py)
  ran one masked, silent 900-frame sequence through the camera encoder
  and compared uniform sampling to the agent's real scene selector.
  The blue channel marks approach, placement and departure. Placement
  lasts only frame 356. The reader checked the two other channels against
  source frame numbers and verified that the masked edge stayed black.

| Policy | Requests | Samples | Surviving markers | Selection and decode ms |
|---|---:|---:|---|---:|
| Still pair | 1 | 2 | Placement | 44–45 |
| Uniform | 1 | 32 | Approach, departure | 23 |
| Four-second window | 1 | 8 | Placement | 40 |
| Three separate windows | 3 | 24 | Approach, placement, departure | 118–119 |

The timed policies received synthetic cues. Only three separate windows
preserved all three markers. The [CPU loader check](#timed-scene-evidence)
also passed all seven cases in the pinned vLLM image without networking.
This measures action survival through sampling. Visual interpretation,
unsupported model claims, GPU use, concurrent voice impact, long load
tests and hardware trials still need separate evidence.

All 252 camera tests passed on the installed wheel, with disposable
PostgreSQL 15 and Mosquitto, loopback RTSP, pinned ONNX models and
simulated Coral faults. The [shared contract](../../../services/camera/tests/test_adapter_contract.py)
covered the example and CPU SSD. [Kit tests](../../../services/camera/tests/test_kit.py)
checked the inventories and reference, masked pixels, time maps, repeat
runs and redacted errors. Local file sizes and SHA-256 digests matched
all four model entries. The separate TFLite CPU control passed six
policies with the pinned CPython 3.9 environment including ctypes.
The 14 host runner tests, Ruff, Compose validation and mobile coverage
also passed. No deployment, device changes, household media or real
notifications.

### Isolated release rehearsal

CAM-12d, 2026-12-22. The [upgrade test](../../../services/camera/README.md#rehearse-an-upgrade-and-rollback)
ran on Linux x86-64 with disposable PostgreSQL 15, Mosquitto and
loopback-only containers. We reused a cached test image and overlaid
the camera package, comparing all package files with Git for 0.22.0
(`b24e11a`) and 0.23.0 (`a142e0c`). This tests source compatibility in
the same runtime. A release build still needs its own image pin and check.
No change to production defaults, schema, client contracts or permissions.

1. **Baseline and coexistence.** Both versions returned the same seed 42
   trace for six observations on three cameras. The previous CLI initialized
   the schema and checkpointed revision 1. Rendering Compose with the
   example environment and Kokoro left all 16 existing service definitions
   unchanged when adding the three shadow services. The mirror override
   changed only the face service. HA, setup, reads and grouping overrides
   changed only the agent. The [legacy trigger test](../../../services/face-recognition/app/tests/test_camera_shadow.py)
   counted one capture, learning call and publication per trigger through
   mirror enablement, disconnect and switchback, all with test doubles.
2. **Candidate.** The CPU worker processed 13 generated panorama frames,
   six HA signal classes with a duplicate input, and four YAMNet windows.
   One visit contained 11 observations including one alarm. One dwell
   and one stop survived grouping edits. The private broker received
   visit notices. There were no face decisions, retained clips or outbound
   alerts. The basic run without HA or sound also passed.
3. **Restore.** The dashboard added a mask and paused the camera. A
   synthetic phone reviewed a change, restored revision 2 as revision 5
   and paused again at 6. The previous worker could not claim the
   supervisor lease during that pause. After shutdown a logical backup
   of the latest database was restored into an empty database. The previous
   worker accepted the restored state. The [comparison](../../../services/camera/tests/rollback_smoke.py)
   matched all six revision entries, effective settings, both masks, the
   closed visit, split and merge history and change feed. No current
   notice or new change followed the last cursor. The old read credential
   failed. The inactive burst endpoint rejected capture. Neither the
   checkpoint nor the setup preview could undo the pause.
4. **Deletion during recovery.** The [face tests](../../../services/face-recognition/app/tests/test_detection_storage.py)
   exercised fresh SQL and two legacy layouts with repeated migration.
   A second case interrupted deletion after SQL commit. On reopening a
   stale local Qdrant index, the test vector still found a candidate.
   SQL rejected it. The event remained anonymous and outside review.
   Cleanup removed the JPEG and point, and a second sweep did no work.
   This requires current SQL and its deletion records. Quarantine older
   backups until later deletions and revocations can be reconciled.
5. **Clients.** With simulated phone authentication, the restored
   [agent projection](../../../services/camera/tests/visits_smoke.py)
   denied setup, omitted sound and denied the visit after grant removal.
   An offline OkHttp interceptor supplied the paired responses to the
   compiled Android visit client. All ten authorized observation IDs
   matched across rollback. The health decoder accepted running and
   paused reports at their observation times. [Android tests](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
   separately exercised an older agent returning 404, changed grants
   and recovery after a lost alert receipt.

**Load and failure checks.** The [virtual day](../../../services/camera/tests/day_replay.py)
ran three pairs of main and preview buffers at 10 packets per second.
One input stalled for ten seconds each hour, rotating across cameras.
Each reader received 863,200 packets and recovered eight times. Each
preview rejected eight stale arrivals. With 5 fps selection and a 2 fps
consumer, 258,951 previews per camera were replaced and nine flushed.
All 20-second rings stayed at or below 20,000,000 bytes each and emptied
on stop. Peak RSS was 92.3–92.5 MiB across three runs with hourly
checkpoints. An earlier run reported 433 MiB without intermediate
measurements. The cause is unknown. Monitor process memory separately
during the soak. This test covers queue pressure, clock gaps and retention
in RAM. It excludes decoder processes, continuous storage, inference and
host contention.

**Regression suites.** All 252 camera tests passed with the installed
0.23.0 wheel, pinned CPU models, local test broker, disposable SQL,
loopback RTSP and simulated Coral faults. The 245 face tests and 1,120
agent tests passed in isolated containers with generated fixtures and
fake recipients. The live memory integration test was excluded. These
suites include rescan interruption, mask changes, shared file expiry,
storage pressure, stale workers, lost broker acknowledgments, revoked
access, duplicate triggers and suppressed late alerts.

**Accessibility.** The production dashboard build passed all 46 Chromium
tests with intercepted traffic. Checked keyboard navigation to a polygon
vertex, visible focus and arrow adjustment at 200% text. The accessibility
tree listed a person, knock and coverage gap in order. Reviewed Android
35 Robolectric renders of history, revoked access and stalled health in
light and dark layouts including 320 dp with 150% text. Simulated lock,
rotation and background checks do not establish physical device behavior.

**Remaining gates.** Keep the legacy producer authoritative. The
[production audit](readiness.md) traces the missing worker connections
and reproduces two cases to add to the next rehearsal. Check that an
armed test policy [cannot deliver shadow events](#shadow-and-replay-isolation) and that a previewed
dwell threshold has corresponding facts from the worker. Before any
pilot, inventory actual subscriptions and owner rules, verify current
backup and deletion records, and rehearse the pinned artifacts. Obtain
separate authorization for the [staged rollout](#release-and-recovery).
Keep the [device checks](../../havencore-project.md#device-checks) open
for USB loss and re-enumeration, day and IR accuracy, real audio timing,
HA and kiosk limits, concurrent voice and GPU load, power loss, the
72-hour soak, screen reader and TalkBack navigation, physical lock and
playback, and delivery to approved recipients. No deployment, install,
device access, household capture or real notification in this rehearsal.

### Private RTSP shadow inputs

CAM-14a, 2026-12-22 UTC. Verified the [0.24.0 binding](../../../services/camera/README.md#private-rtsp-inputs)
with generated H.264 only. Built the wheel offline and installed it over
the cached Python 3.11 camera runtime for the image checks. No fresh base
image build, camera LAN access, physical timing check, installation on
a device, deployment or alert.

- **Isolation.** Rendered Compose with a blank environment file, with
  and without the profile, then with streams alone and alongside HA,
  mirror, setup and visit reads. Only the worker got the read-only stream
  directory and internal stream network. No published port, external
  network on the worker, device or SQL and broker network. The base
  profile gained neither mount nor bridge.
- **Packaged service.** [test-shadow.sh](../../../services/camera/test-shadow.sh)
  with `HAVEN_CAMERA_TEST_RTSP=1` put the publisher and worker on a fresh
  internal Docker bridge. SQL and Mosquitto used private sockets. An
  isolated agent test process shared the worker network namespace.
  [Dashboard and paired routes](../../../services/camera/tests/visits_smoke.py)
  returned 128 × 64 main and 96 × 64 preview respectively. Previewing
  the change kept revision 1 paused. Phone publication started CPU scans
  at revision 2 and pause stopped them at 3. No test URL, credential
  marker or file names appeared in the worker log.
- **Reader behavior.** The [integration tests](../../../services/camera/tests/test_stream_source.py)
  covered startup with only the preview, independent HA status, both
  roles and calibration after a swap, stale and discontinuous probe
  clocks, rejected bindings, masked preview and main recovery. Closing
  each connection invalidated its old epoch. Both reconnected. Removing
  both files did not prevent a local pause, clear of queued work and
  buffered packets, continued burst intake or a paused restart. The
  [stall test](../../../services/camera/tests/test_rtsp.py) used a silent
  TCP peer. The first frame's actual age upstream remains unknown.
- **Regression.** All 268 camera tests passed with disposable PostgreSQL
  15, Mosquitto, pinned CPU and sound models and loopback RTSP. A separate
  [rollback rehearsal](#isolated-release-rehearsal) with the compatible
  0.23.0 legacy configuration preserved replay, mirrored bursts, HA,
  sound, grants, masks, pause and restored history. Older workers cannot
  parse an RTSP revision. The 127 focused agent tests passed, including
  authorization, setup, health, visits, HA and the shadow alert block.
- **Clients.** Dashboard build and 47 intercepted Chromium tests passed.
  Probe and review captures showed no page overflow at 1366 and 320 px
  or at 320 px with 200% root text. Android debug assembly, lint with
  11 existing warnings and all 460 simulated tests passed. Rechecked
  the 17 setup tests with renders. [Phone evidence](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  uses mock HTTPS. Coverage stayed at 20 pages and 179 route references.

Keep [production authority](readiness.md#delivery-boundary) withheld.
These checks do not establish alignment across physical feeds, exclusive
capture ownership or a complete visit from a generated person.

### Coral image and fallback

CAM-14b, 2026-12-22 UTC. Built both Linux x86-64 camera 0.25.0 targets
from the [Dockerfile](../../../services/camera/Dockerfile). Ran the
[CPU check](../../../services/camera/README.md#isolated-image-check) and
[Coral check](../../../services/camera/README.md#coral-image-and-device-free-check)
without devices or external networking at runtime. No host rule install,
hardware access, deployment, household input or notification.

- **Packaging.** The default image had no worker interpreter or delegate.
  The optional target loaded CPython 3.9.23, NumPy 1.26.4, TFLite 2.11.0
  and the standard-clock library reporting runtime 14 as UID 1883.
  Checked the source archive, wheel and kit manifest. The [image test](../../../services/camera/tests/coral_smoke.py)
  rejected both swapped TFLite models. The CPU control recognized a
  generated person. The compiled model passed its digest check and the
  worker declined to start without USB.
- **Recovery.** A [test-only interpreter double](../../../services/camera/tests/synthetic_coral.py)
  kept the packaged child process, model and runtime checks, pipes and
  scheduler. Removing a synthetic address broke the pipe. A one-second
  retry found no node. A new address appeared during backoff and the next
  retry after two seconds opened a fresh worker. All three concurrent
  cameras switched from the old synthetic class to real ONNX person
  detections and then to the new synthetic class. Each received three
  two-tile CPU scans and three rate-limited gaps on 200 ms source steps.
  All admitted scans met the shared 400 ms deadline. The backoff clock
  was simulated. Sustained throughput remains unmeasured.
- **Service.** The unmodified shadow entry point with a generated mirror
  burst, private SQL and Mosquitto sockets and no USB reported degraded
  CPU coverage and retried initialization. With motion gating disabled,
  13 samples produced seven scans, six rate-limited gaps and no timeouts.
  The CPU-only run with normal gating reported healthy, no gaps, one
  dwell and one stop. Repeated the Coral checks from the source archive.
  The default image passed the [generated RTSP regression](#private-rtsp-shadow-inputs)
  with both setup paths, CPU scans and pause. All 270 camera tests passed
  with disposable PostgreSQL 15, Mosquitto, loopback RTSP, pinned ONNX
  and YAMNet models.
- **Access.** Rendered Compose with a blank environment file, the profile
  off and on, the [overlay](../../../compose.camera-coral.yaml) alone
  and with streams, HA, mirror, setup and visit reads. Only the overlaid
  camera got the filtered read-only directory, supplementary group and
  USB rule. An absent GID failed validation. Debian's `udevadm verify`
  accepted the [example](../../../services/camera/99-haven-camera-coral.rules.example).
  With its link commands redirected to temporary regular files, an
  offline container saw the old link disappear and its replacement
  appear through one read-only mount. An unrelated file stayed outside.

Keep the [earlier hardware result](#usb-coral-results) separate. Before
rollout review the legacy interpreter and archive terms. The authorized
trial still needs to verify actual udev events and device permissions,
firmware re-enumeration, delegated inference, hot unplug, restart and
contention with other workloads.

### Generated RTSP visit

CAM-14c, 2026-12-22 UTC. The [loopback tests](../../../services/camera/tests/test_rtsp_visit.py)
ran the 0.26.0 shadow supervisor, its decoder children, pinned ONNX SSD,
scanner, tracker, spatial evaluator and HA writer against disposable
PostgreSQL 15. The [repeat command](../../../services/camera/README.md#generated-rtsp-visit)
requires the CPU model. No boxes or track updates were injected.

- **Walk.** Two synchronized H.264 publishers sent the same generated
  540 × 320 scene at five frames per second. After four empty seconds
  a drawn person moved from left to right over 21 frames. One confirmed
  track in one segment entered the path, crossed the gate from positive
  to negative, then left the path. Each fact preceded its confirming
  sighting. Two accepted HA reports for one doorbell event added one
  observation. The member timed out and the same visit settled and closed
  for quiet. The outbox had one opening and one closure.
- **Timing.** The test used saved preview timestamps to recover masked
  main pictures before, during and after the walk. It located the shirt
  independently in all 21 positions, checked the crossing against the
  pictures on either side and compared each saved box with the corresponding
  main frame. Separation plus both uncertainties stayed within 100 ms.
  The test allows a partial frame at the start of the requested interval
  and up to 1 ms of clock adjustment between pictures. The synthetic
  preview and main delay settings were 15 and 30 ms.
- **Interruption.** Two consecutive injected inference timeouts on
  received frames counted as two missed scans and one timestamped tracker
  gap. The reader stayed healthy. The same track resumed in a new segment.
  Then one publisher stopped sending data while keeping TCP open.
  The writer recorded a separate reader gap without inventing a frame,
  closed the visit as history and issued no current notice. The peer
  continued scanning and committing to its original visit. Reconnection
  produced a fresh epoch, visit and track. Separate SQL checks cover an
  HA edge arriving before the reset tick and a visit opening during
  ongoing scan loss. A reduced observation cap confirmed that a full
  visit still closes without exceeding the limit.

All 274 camera tests passed with disposable PostgreSQL, a private
Mosquitto socket, loopback RTSP and the pinned CPU and sound models.
The walk and interruption tests also passed from the unpacked wheel
with the broker disconnected. The separate
[packaged RTSP check](#private-rtsp-shadow-inputs) used a private broker
and exercised both setup paths, CPU scans and pause. Both CPU and Coral
images built. No household input, physical timing measurement, USB access,
recognition, media write from the walk, deployment or real notification.
The drawing does not measure visitor recall on a physical camera.

### Bounded visit history

CAM-14c2, 2026-12-22 UTC. Camera 0.27.0 adds [opt-in history limits](../../../services/camera/README.md#bound-visit-history)
and an offline [recovery command](../../../services/camera/README.md#recover-a-history-backup).
The [retention tests](../../../services/camera/tests/test_visit_history.py)
use a synthetic clock and disposable PostgreSQL 15 schemas.

- Over ten simulated days, two cameras wrote 1,440 visits and 4,320
  revisions. At each of 45 sweeps, the seven-visit policy kept 14 closed
  visits, 28 observations and at most 33 outbox rows including the
  list and recovery IDs. Five changes remained pageable. The counter
  reached 4,320. Silent cameras and unexpired notices kept their
  protections. Older visits disappeared by age even below the count cap.
- A 131-visit backlog cleared in two batches. The active continuation
  survived. Initialization over the previous schema and repeated
  initialization preserved the data. An injected constraint failure
  rolled back both deletion and cursor advancement. Repeating the sweep
  succeeded. Pausing and restarting did not reopen the erased interval.
- After 105 moves, both details kept the latest 100. Expiry retained
  the moved member with its current visit. [Route tests](../../../services/camera/tests/test_routes.py)
  kept a dismissal through compaction and prevented an ambiguous journey
  becoming certain after a competing crossing expired. [Media tests](../../../services/camera/tests/test_visits.py)
  interrupted an unlink. Reconciliation removed the private still and
  thumbnail, preserved deletion records and left shared files readable
  only by their remaining owner.
- A backup from before a split lost the superseded revision on recovery.
  The erased member stayed absent. Reapplying a checkpoint merged both
  sets of erasures. Damaged, foreign and older checkpoints and an active
  supervisor blocked recovery. A separate `pg_dump` and `pg_restore`
  rehearsal used a second database and a copy of the private volume.
  The packaged CLI removed all four erased files, preserved six erasure
  records and one unchanged visit, and suppressed a still-fresh pending
  notice. The original visit list cursor and change window have separate
  lifetimes. Expired cursors on all three private routes returned 400.
- All 85 [agent alert tests](../../../services/agent/tests/test_camera_alerts.py)
  passed in isolated containers. A missing change cursor reset the
  checkpoint. Polling skipped a stale event and a withdrawn notice,
  then delivered one fresh hint to the loopback double.
- All 288 camera tests passed from the unpacked 0.27.0 wheel with the
  source distribution's fixtures, the sibling agent package, isolated
  PostgreSQL and Mosquitto, loopback RTSP and pinned CPU and sound models.
  Compared the wheel against 0.26.0. All four fixture inventory digests
  matched. The generated reference matched across 12 private paths,
  setup and HA requests and the notice schema after excluding the
  package version. Compose rendered the default, shadow, Coral and
  combined profiles with synthetic inputs.

This tests retention under synthetic load. It does not establish a
production database size, sustained throughput or backup freshness.
Keep the latest checkpoint independently recoverable. No live services,
household inputs, hardware trials, deployments or real notifications.

### Private face replay

CAM-14d, 2026-12-22 UTC. Camera 0.28.0 adds an [opt-in command](../../../services/camera/README.md#private-face-replay)
and the face service adds a [private Unix socket](../face-recognition/README.md#private-track-matcher).
Use only generated media and isolated databases. The shadow supervisor
does not mount the socket and cannot record face decisions.

- **Separate processes.** A disposable face process ran the socket
  listener and read-only matcher. The camera command read 27 generated
  H.264 frames at five per second, 540 × 320 for detection and 2160 × 1280
  for recovery. A drawn person stayed in place. A 120 px checkerboard
  appeared in the main head region after two seconds. The pinned ONNX
  detector supplied the person boxes. A template detector supplied
  synthetic landmarks and an embedding. The vector lookup returned a
  fixture hit backed by a real disposable SQL reference. The worker
  recorded one no-face result followed by one identification. The
  reference count remained one and there were zero face detection rows.
- **Quality and revisions.** [Socket tests](../../../services/face-recognition/app/tests/test_track_socket.py)
  used the camera client, generated arrays, injected face geometry and
  fake vector hits. A 20 px face and a 55 degree turn failed before
  gallery lookup. In a later three-view batch only the middle view
  qualified. The matcher rechecked the winning person and point in SQL.
  Changing model bytes and updating an existing reference changed the
  respective digests. Removing a reference during the request discarded
  the reply. Malformed geometry, unbound cameras and unsafe permissions
  did not grant access.
- **Ownership and stale work.** [Camera tests](../../../services/camera/tests/test_face_replay.py)
  used a scripted socket peer and disposable PostgreSQL. Paired H.264
  fixtures verified masked pixels and aligned clocks with the CPU
  detector. Injected scans verified that preview 5, main 55 and absolute
  crop (910, 112, 1010, 212) stayed together. Two people crossed and
  reversed screen order. Four overlapping regions were withheld and
  only one member acquired a person ID. A delayed identification after
  a missed scan could not label the resumed segment. The new segment
  recorded its own unmatched result. A mismatched request ID or missing
  revision failed validation. The [selector tests](../../../services/camera/tests/test_faces.py)
  also cover a visit change without a track or segment change.
- **Isolation.** Publishing recognition in shadow, attaching a matcher
  to a shadow writer and trying to save a face directly all failed.
  [Route tests](../../../services/camera/tests/test_routes.py) now use
  replay for synthetic decisions alongside injected HA labels. Replay
  opens no HA inlet. Restoring an earlier opt-in requires explicit review.
  The four inventory digests and generated private reference with 12
  paths matched 0.27.0 after excluding the package version.

Repeat the camera cases with the [generated visit prerequisites](../../../services/camera/README.md#generated-rtsp-visit)
and the face tests with the cached test images. From the repository root
with the camera wheel and extras installed, run

```sh
python -m unittest discover -s services/camera/tests -p 'test_face*.py' -v
services/face-recognition/test.sh -k 'track_matcher or track_socket'
```

The 0.28.0 wheel passed 295 tests with disposable PostgreSQL 15, a
private Mosquitto socket, loopback RTSP and pinned CPU and sound models.
One video benchmark initially skipped for lack of the sibling agent
source. Supplying it and rerunning all seven kit tests passed, covering
all 296 cases. The face suite passed 249 tests with six Pydantic
deprecation warnings from importing camera settings in the older face
test image. The lifespan check opened and removed the socket without
adding a public route. Compose rendered the default, shadow, Coral and
combined overlays without enabling the matcher.

The tests cover data flow and decisions with synthetic inference.
Physical stream calibration, InsightFace accuracy, live vector search,
GPU load and gallery revision cost at household scale remain unverified.
No deployment, device trial, household input, learning, saved visitor
media or real notification.

### Private evidence and playback

CAM-14e, 2026-12-22 UTC. Camera 0.29.0 adds [opt-in evidence](../../../services/camera/README.md#record-replay-evidence)
to generated replay. Run the following from `services/camera` with the
`video`, `detection`, `api` and `test` extras, the pinned SSD model in
`HAVEN_CAMERA_TEST_MODEL` and a disposable `HAVEN_CAMERA_TEST_DSN`.

```sh
python -B -m unittest discover -s tests -p test_face_replay.py -v
python -B -m unittest discover -s tests -p test_visits.py -v
```

- **Recording.** The [paired H.264 tests](../../../services/camera/tests/test_face_replay.py)
  used a scripted matcher. Omitting the media root wrote nothing even
  with both save flags enabled. Shadow refused a recorder. Clip-only
  replay used no matcher. Still-only replay saved one unmatched crop and
  thumbnail for one decision without assigning a person ID. Dropping
  the main packet at 1.8 seconds interrupted decoding until the 2.2 second
  keyframe. Two silent clips for the same member contained nine and four
  frames at 200 ms intervals. Both masked corners stayed black. The
  decision owned the PNG and its thumbnail. Deleting that owner left
  both clips available. Deleting one clip left the other available.
  Tightening the mask then restoring it kept the earlier file hidden.
- **Limits.** A one-byte quota prevented both writes and kept the
  visit and decision. Sweeping one day after the visit removed a clip
  with a two-day lifetime. [Owner tests](../../../services/camera/tests/test_visits.py)
  rejected a different decision, track, frame, crop, category, multiple
  owners and a replaced writer. A one-second unmatched retention limit
  removed both stills and preserved the clip.
- **Separate processes.** Repeated the [private matcher trial](#private-face-replay)
  with the 0.29.0 wheel, the same two resolutions and synthetic face
  inference. One no-face result followed by one identification yielded
  a 120 × 120 crop, a thumbnail and a silent 5.4 second MP4. The gallery
  remained unchanged with no face detection rows. PyAV decoded all 27
  frames, each with both masks black and the expected timestamp.
- **Authorized reads.** The read-only camera service used a private
  socket. The agent used fixture phone authentication and synthetic
  grants. Dashboard and paired routes returned identical files on full
  GETs and matching first 24 bytes on range requests (200 and 206).
  Removing people access hid both images while the clip stayed readable.
  Revoking clip access during a range read returned 403 and a later
  request returned 404. Removing history access denied detail.
- **Clients.** Chromium used the captured responses in the production
  dashboard build. The crop opened and the muted 2160 × 1280 clip
  played with controls. The compiled Kotlin client parsed the paired
  access, page and detail responses and read the exact MP4 bytes.
  Separate [phone tests](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  used loopback HTTPS and Robolectric API 35. Reviewed the thumbnail,
  withdrawal, unavailable and decoder failure states, including 150%
  text. Media3 parsed RGB AVC but the simulator lacked a decoder.
  Playback controls used simulated first-frame events.

The 300-test camera suite passed with disposable PostgreSQL 15, private
MQTT, loopback RTSP and pinned models. All 11 private face replay tests
passed again with the added still-only case, covering 301 distinct tests.
The source distribution and wheel built. Ruff and the default, shadow,
Coral and combined Compose checks passed. The agent passed 30 visit,
scene and pairing log tests. The dashboard build and three focused
tests passed. The final Android run passed all 463 tests, including
44 visit cases, with no skips. Debug assembly and lint passed with
11 existing warnings. Mobile coverage checked 20 pages and 179 references.

Recording remains off by default. No shadow recording, hardware decoding
trial, household input, installation, deployment or real notification.

### Visit owner review

CAM-14e2, 2026-12-22 UTC. Camera 0.30.0, synthetic inputs only.
[Review generated visits](../../../services/camera/README.md#review-generated-visits)
describes the isolated service, credentials and deletion prerequisite.

- **Selection.** [Visit tests](../../../services/camera/tests/test_visits.py)
  withheld open visits, no-face results and poor views. Two useful misses
  produced one offer. Corrupting the best file invalidated its proof and
  exposed the next useful crop. Removal, expiry, conflicting views and a
  later identification suppressed stale offers. The [replay test](../../../services/camera/tests/test_face_replay.py)
  selected the full PNG over its thumbnail.
- **Decisions.** Two simultaneous labels produced one winner. Dismissal
  survived initialization. A correction changed detail and person search.
  Reusing a request with another actor or camera failed. Separate read,
  review and erasure credentials were required. The [agent tests](../../../services/agent/tests/test_camera_visits.py)
  rejected displays, mixed credentials, missing origins, enrollment,
  missing people, mismatched receipts and revoked grants. Revoking review
  during detail lookup withheld the response.
- **Forgetting.** Erasing a superseded profile preserved the correction.
  Erasing its replacement removed both views, both thumbnails and the
  member clip. [Route tests](../../../services/camera/tests/test_routes.py)
  lost the independent match at both ends. Reinstalling the older catalog
  and five files, then applying a separate current [checkpoint](../../../services/camera/README.md#recover-a-history-backup),
  discarded the superseded visit, its reviews and restored files.
  An initial delayed-match test caught a zero-column SQL row that evaluated
  as false. Returning a value now fences delayed identification and new
  owner labels for a forgotten ID. The [face hook](../../../services/face-recognition/app/tests/test_detection_storage.py)
  held deletion on missing credentials and mismatched acknowledgement.
- **Separate processes.** Repeated the [generated replay](#private-evidence-and-playback)
  with the packaged wheel, disposable PostgreSQL, pinned CPU detector,
  synthetic face inference and a private socket. One no-face result then
  one identification produced a crop, thumbnail and clip. The agent used
  fixture authentication and a stored phone grant. Both clients' routes
  returned matching full files and 24-byte ranges. The paired correction
  returned the same receipt on retry. Fresh detail showed the owner label.
  The dashboard could not reuse the phone command (409). Deleting the
  selected profile through the face database hook removed the media.
  The original gallery still had one reference and no detection was added.
- **Clients.** Chromium fixtures exercised correction, cancellation,
  dismissal and a bad receipt. Inspected the dashboard at 1366 and 320
  pixels, including 200% text. The selected profile is repeated below
  the narrow selector. [Android tests](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  used loopback HTTPS and API 35 simulation, including 150% text, a lost
  receipt and withdrawal before confirmation.

All 309 camera tests passed with PostgreSQL 15, private MQTT, loopback
RTSP and pinned models. Built the source distribution, wheel and API
reference. Ruff and default, shadow, Coral and combined Compose checks
passed. The isolated agent suite passed 1,161 tests excluding the live
memory test (two offline Qdrant warnings). The face service passed 250
tests with six Pydantic warnings. Dashboard build and 48 tests passed.
Android debug assembly, lint (11 existing warnings) and 467 tests passed.
Mobile coverage checked 20 pages, 133 action groups and 181 route references.

Review stays off by default. No automatic learning, shadow capture changes,
live services, hardware trial, TalkBack, installation, deployment or real
notifications. Production ownership and switchback remain open.

### Single-camera ownership

CAM-14f, 2026-12-22 UTC. Camera 0.31.0, synthetic inputs only. The
[single-camera pilot](../../../services/camera/README.md#single-camera-pilot)
and [face guard](../face-recognition/README.md#pilot-ownership) are
separate opt-ins. Neither starts through the checked-in Compose files.

- **Ownership.** [Pilot tests](../../../services/camera/tests/test_pilot.py)
  used disposable PostgreSQL 15, a private directory and loopback RTSP.
  A second supervisor, held legacy lock, missing guard, wrong entity,
  wrong catalog and stale pin all failed before opening a stream.
  Restart changed the writer UUID. The original visit kept its old
  binding and lost its notice. History-only runs had no delivery grant.
  An external publication fenced the writer and invalidated health.
  Losing the face guard stopped the pilot. A disabled camera started
  no reader and issued no legacy permission. Both host and camera masks
  prevented switchback. A combined unpause and switchback failed.
- **Queued work.** Pausing during a held matcher request left zero
  decisions, evidence rows and files. The [face tests](../../../services/face-recognition/app/tests/test_camera_guard.py)
  covered both triggers, competing bursts, stale and retained MQTT,
  mismatched runs, permission loss during capture and withheld publication.
  An unrelated HA entity still worked. The existing shadow and replay
  isolation tests passed.
- **Two processes.** Repeated the generated visit with the extracted
  wheel and a network-isolated face process sharing the lock directory.
  Used the real socket listener with a synthetic comparison and gallery
  revision. The CPU SSD observed a drawn person at five frames/s. There
  was one preview connection, one main connection and one visit. MQTT
  and manual triggers started zero legacy bursts. The visit had a silent
  clip, a full unmatched crop, a thumbnail and one review offer.
  Read authority alone could not open review. A review credential
  authorized a label. After switching to legacy, the same catalog
  returned the correction, withheld pilot authority and erased the
  label and files on the private erasure request. A trigger queued
  during the pilot was discarded. A fresh trigger ran the stub legacy
  pipeline once and published one simulated result.
- **Delivery.** Passed the generated private changes, detail and two
  health responses unchanged through the [agent alert fixture](../../../services/agent/tests/test_camera_alerts.py)
  with its clock set to the health observation, an armed person rule,
  fake phone consent, a test display and a loopback hint receiver.
  Two dispatch attempts produced one content-free hint, one phone
  inbox item and one public room item. After switchback both inboxes
  were empty. Repeating with switchback after queuing but before
  dispatch produced no hint or pickup. Existing grant, revocation,
  digest, stale revision and restart cases passed. This did not test
  the policy editor against emitted dwell facts. See [policy activation](#policy-activation).

All 316 camera tests passed with pinned models, private MQTT and
loopback RTSP. The face suite passed 253 tests with six existing
Pydantic warnings. The agent passed 114 focused tests plus the two
temporary delivery cases above. Built the source archive, wheel and
API reference. Checked default, shadow, Coral and combined Compose
configurations. Ruff passed on the camera changes and new face files.
The touched legacy face files still have pre-existing diagnostics.
No new face diagnostics. No client or paired protocol changes.

The lock requires a shared local filesystem, one configured face
process and correct physical mappings. It cannot fence an old binary,
an unmapped alias or an independent subscriber. No live inventory,
installation, rollout, household media, device trial or real delivery.

### Pilot sound

CAM-14g, 2026-12-22 UTC. Camera 0.32.0. The [pilot tests](../../../services/camera/tests/test_pilot_sound.py)
use disposable PostgreSQL 15, a synthetic face guard and loopback
publishers for H.264 and 16 kHz mono L16 over TCP. Both the detector
and YAMNet use the pinned CPU models. See the [repeat command](../../../services/camera/README.md#pilot-sound).

- **Knock and approach.** With empty video a series of generated decaying
  impulses produced one knock, no visitor and no media files. Filtering
  out sound removed the visit from activity. The private detail reported
  ±487.5 ms placement and unknown upstream delay. The notice omitted the
  label. A drawn person approaching in silence produced a person visit
  with no sound observation. Silence appeared in microphone health.
- **Recovery and clocks.** Shortening one 20 ms packet by 10 ms produced
  a mismatch between RTP time and sample count. The reader stopped and
  recovered from the original endpoint even after the reference file
  changed. Video stayed on one connection in the same epoch. The knock
  and person in that visit had `uncertain` context without a sighting
  ID or offset. A separate check kept an independent clock out of a
  shared group and preserved the cooldown. The [two-microphone shadow
  test](#sound-and-video-timing) still groups overlapping fixture reports.
- **Consent.** A stale inventory failed startup. A symlink left audio
  unavailable while video kept scanning. Losing the face guard killed
  a stalled reader. Publishing opt-out while the camera writer held a
  queued knock fenced the old write, cleared the queue, stopped the child
  and left no visit. Restart opened only video and never looked up the
  microphone file.
- **Recording and switchback.** A separate temporary wheel test ran
  preview, main and audio together with one connection each. It found
  both a person and a knock. An initial check assumed one clip and
  failed on multiple fragments. On repeat, the recorder reported four
  gaps and one unavailable interval. All three saved files came back
  through authenticated playback. PyAV decoded 17, 3 and 3 video frames
  respectively and found zero audio tracks. Switching back to legacy
  with audio disabled opened no more connections and invalidated the
  old notice. Scene selection must tolerate fragmented coverage.

All 324 camera tests passed with private PostgreSQL and Mosquitto
sockets. The full suite emitted one intermittent asyncio child exit
warning and the existing Starlette test client deprecation. All eight
pilot sound tests also passed from the unpacked wheel, without those
warnings. The agent passed 191 isolated camera tests covering grants,
visits, alerts, health, history, recaps, rules and scenes. The four
existing inventory fixtures kept their 0.31.0 digests. The private
API references changed only in the package version. The settings CLI
validated the example against a generated pilot draft.

**Timing sensitivity.** In a separate in-memory check, discard 0 to
460 ms from the start of the generated `packets()` waveform in 20 ms
steps. Feed each remaining waveform to a fresh analyzer with the default
0.5 threshold. Seventeen of 24 alignments reported a knock. The initial
impulse pattern also missed in the first loopback trial. The passing
fixture exercises the connection. It cannot establish acoustic coverage,
field accuracy or timing on a physical camera. No household inputs,
deployment, hardware trial or real notifications.

### Selected visit analysis

CAM-14g2, 2026-12-22 UTC. The [paired analysis tests](../../../services/agent/tests/test_visit_analysis.py)
used an in-process HTTPS client, disposable PostgreSQL, synthetic private
history, generated silent MP4s and a Glimmer stub. Run them with
`test_camera_scenes.py`, `test_camera_movement.py` and
`test_camera_parcels.py` in the isolated agent test image.

- **Opt-in and access.** Absent, invalid and stale profiles failed closed.
  A normal detail read submitted no job. The new route rejected dashboard
  markers, displays, HTTP and client-supplied analysis switches. History
  alone returned an after-hours crossing. Even people review and sound
  access supplied no identity, peer or sound context to analysis.
- **Fragments.** A crossing between clips stayed factual. A second crossing
  selected one frame from the matching three-frame fragment. Two reads
  used one model call. The [queue tests](../../../services/agent/tests/test_camera_scenes.py)
  checked timed eviction without another read and withheld a nearby
  sighting when shared playback was false or absent.
- **Independent encoder check.** Pass generated 128 by 128 RGB pictures
  with frame durations cycling through 99, 100 and 101 ms and a left-edge
  exclusion to [encoding.clip](../../../services/camera/haven_camera/encoding.py).
  Use the midpoint of each separate output with the agent's
  [action selector](../../../services/agent/selene_agent/services/scene_media.py).
  The 17, 3 and 3 frame inputs yielded one silent still each at 799, 99
  and 99 ms. A 60-frame control gave eight video samples and six doorstep
  samples. Decoded selections kept the masked edge black and center intact.
- **Failure handling.** Busy chat, saturation, timeout, missing references,
  an absent file and broken media preserved the same movement findings.
  Changing grants, profile, policy, visit, settings revision or evidence
  during transfer stopped dispatch. Revocation in the model stub withheld
  the reply. Cancelled chat and speech streams released priority.
- **Doorstep.** Three generated visits showed a clear step, a new object
  after an approach and possible removal after another approach. The
  last comparison included the intervening visit and expired with the
  first clip. Short, withdrawn, changed or expired baselines, a partial
  window, an epoch change and interactive load withheld comparison
  without losing movement.

All 511 selected agent tests passed, including camera, visit, pairing,
permission, session, chat, speech and display coverage. Compose rendering
with synthetic settings verified the extra read-only profile directory
only on the opted-in agent. No camera service change, live inference,
physical calibration, Android build, installation, rollout or real delivery.
The tests establish no model accuracy or GPU latency under chat load.

### Policy activation

CAM-14h, 2026-12-22 UTC. Camera 0.33.0. The [repeat command](../../../services/camera/README.md#policy-verification)
runs [generated RTSP visits](../../../services/camera/tests/policy_feed.py)
through the guarded worker, then replays its authenticated responses
at the original clock through the [agent tests](../../../services/agent/tests/test_camera_alerts.py).
The guard, matcher replies, broker acknowledgments, occupancy, devices
and hint receiver were synthetic. The isolated agent and camera used
separate disposable PostgreSQL 15 databases.

- **Preview.** Repeated the [original route](readiness.md#what-a-preview-proves).
  The tracker reported one and two seconds for people, two for vehicles.
  The agent showed History for a proposed three-second notification.
  Changing the person timer to three produced the fact at 3,200 ms
  and invalidated the old proof. In separate tests a wrong class,
  zone, line, sensor, contact, sound, unavailable matcher, missing
  report or unsupported suppression rule blocked the whole pinned policy.
  A schema upgrade left old saves unverified. A change after submission
  blocked hints, inboxes, receipts and public JPEG reads.
- **Positive control.** A generated person stood in the path for six
  seconds. The pinned CPU detector, tracker and recorder produced a
  three-second dwell. The socket double returned an identification
  on another sighting in the same segment. The consenting phone editor
  compared and saved a home-only rule. The old policy pin yielded no
  items. At the reviewed revision, reading the cursor twice produced
  one content-free hint, one private notification and one generic
  “Camera activity” message with a separate ID. No public image was
  authorized. A simulated delayed identification resolved the earlier
  dwell. The compiled Android clients read the six example cases and
  both distinct inbox responses through intercepted OkHttp calls.
- **Withholding.** Away mode, an unresolved-only rule for the identified
  person, policy quiet hours, default quiet hours and simulated replay
  and shadow modes produced zero submissions. A second pilot visit
  with a silent RTSP microphone still accumulated dwell. The audio flag
  was `silence` and overall health was `degraded`. A video rule with no
  identity condition also produced zero submissions. The initial combined
  audio and recognition attempt lacked a match. The repeat disabled
  recognition for this case to isolate the health check. Reassignment
  and phone revocation denied old credentials or assignments. Returning
  to the guarded legacy owner cleared current notices and hid both
  inbox items before expiry.

All 325 camera tests passed. The source archive, wheel and private API
reference built. All ten agent scenarios also passed with new responses
from the unpacked wheel. Camera checks logged an intermittent asyncio
child exit warning and a Starlette test-client deprecation. The isolated
agent passed 1,217 tests excluding live memory review, with two offline
Qdrant version warnings. The dashboard built and passed 48 Chromium
checks. The rule review had zero horizontal page overflow at 320 pixels
with normal and doubled root text. [Android results](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
include simulated phone and display checks. Coverage passed for 20
pages and 181 method and path references. CPU and Coral Compose files
rendered with synthetic settings. No USB, household access, deployment,
installation, device trial or real notifications.

### Pinned release rehearsal

CAM-15a, 2026-12-22 UTC. Keep legacy capture and review authoritative
and `AUTONOMY_CAMERA_ALERTS={}`. This was an isolated upgrade exercise
with synthetic data. No deployment, installation, household access,
USB, GPU, live model service, physical client or real notification.

**Builds.** Linux x86-64, Git exports, untagged local Docker builds.
These SHA-256 values identify local images. They cannot be used as
registry pull references. Record new IDs and inventories if rebuilding.
OS packages and some Python dependencies can change.
The [Android record](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
covers the debug build at `4b80b31` and the wall listener regression.

| Component | Source | Image ID |
|---|---|---|
| Agent and dashboard | `7b54d23` | `ee37a42ac8e350dfb5e749f0653f31599d81ef779afa559f418488ac319cdc00` |
| Face | `7b54d23` | `49a89f8dc886f19f2cc0d6d9c1c714dc8ce355848d155b00756d4205160cf08d` |
| Camera CPU 0.33.0 | `7b54d23` | `4d6ed9a9174dbcdf632d110e186cd22f5e09a8ba4f1efdb3be4d9f8d7fa7bfc0` |
| Camera Coral 0.33.0, testing only | `7b54d23` | `53cd2fcc4b7a80c7e5dd7e2cf59110fd2012099ceb01e4159f5acc0a9407aab6` |
| Camera CPU 0.32.0 | `af12f8b` | `1d2a6bfb7c683dd93dbc89182208034b13ec6c645e7bf3050326e4710cd2dd41` |
| Camera CPU 0.23.0 | `628b41b` | `7dc29b20bfb67ee7a2f6300447159c3a54b4e10053dc9be16268741c30cd812d` |

The camera source archive now includes the [virtual day](../../../services/camera/tests/day_replay.py).
Its SHA-256 was `643b3c7fc909f7794544c5938e53e019550cba073d95fb12b013a121721ce5ca`.
The wheel rebuilt from it (`825171e036652443587115b5031fb625eba38b9b7a80bfb92e63f81ea36839f4`)
matched the CPU image's kit manifest.
Settings, inventory and built-in profiles matched 0.32.0. Only the version
changed in the generated API reference since 0.32.0. The private shadow
paths, notice, setup request, HA report and four weight digests matched
0.23.0 too. The live private health response adds rule inputs.

**Upgrade and recovery.**

- Ran the [image rehearsal](../../../services/camera/README.md#rehearse-an-upgrade-and-rollback)
  separately from 0.23.0 and 0.32.0. Seed 42 replay agreed. Both offline
  migration passes preserved revision 1 and its checkpoint. A legacy
  burst of 13 generated frames, six HA classes and four YAMNet windows
  produced one visit with a dwell, a stop and one alarm. Shadow granted
  no delivery authority and saved neither clips nor face decisions.
- After split, merge, a stronger mask, phone restore and pause, a second
  writer could not claim the supervisor. Stopped the candidate, dumped
  the latest PostgreSQL 15 database, restored to an empty database and
  rotated the read credential. Both previous readers preserved the six
  revisions, two masks, pause, closed visit, moves and change cursor.
  The old key failed. No new change or current notice appeared. The CLI
  and editor refused the unsafe checkpoint.
- In a separate agent database, used the `628b41b` registry to create
  two phones, a display, an old policy, a visit and a pending digest.
  Ran the current migration twice, revoked one phone and removed the
  other's sound and clip grants. Dumped and restored to a fresh database
  and reran migration. Both registry readers kept the revocation, display
  role and remaining history grant. The policy proof, visit source and
  delivery revision stayed null. Zero submissions. No older dispatcher ran.
- [Face migration](../../../services/face-recognition/app/tests/test_detection_storage.py)
  covered fresh SQL and two legacy layouts. Current SQL rejected a
  deleted identity from a stale local vector index. The [history](../../../services/camera/tests/test_visit_history.py)
  and [review](../../../services/camera/tests/test_visits.py) tests applied
  a newer checkpoint over old records and files. Moved or erased facts
  stayed withdrawn. A corrected and then erased profile left two erased
  fingerprints and no restored visit or media. The pilot test switched
  back under the same guard and kept erasure available.
- **Rollback limit.** The older binaries only read a compatible shadow
  fixture with no saved evidence or retention cuts. Never point the
  0.23.0 reader at reviewed, expired or pilot history. Keep current
  readers, erasures, restrictions and the guard through [switchback](../../../services/camera/README.md#stop-or-switch-back).
  Follow the [version limits](../../../services/camera/EXTENDING.md#upgrade-or-revert).
  A real coordinated restore including gallery, vector state, assignments
  and all later restrictions still requires [private evidence](preflight.md#recovery-evidence).

**Clients and defaults.** Repeated the 0.32.0 switchback with the packaged
agent and captured synthetic responses from [both projections](../../../services/camera/tests/visits_smoke.py).
Replayed each role's own GET bodies offline. Chromium opened Activity by
keyboard on dashboards `628b41b` and `7b54d23`. Each showed 11 observations
including the alarm, dwell and stop on both sides. OkHttp interceptors
fed Android `a4aa674` and `4b80b31`. Both read the same ten
authorized observation IDs, no alarm, and running then paused health.
The agent denied setup and then visit detail after removing the respective
grants. The packaged dashboard passed 56 intercepted Chromium tests.

Rendered Compose from an export with a copy of the example environment.
The 16 Kokoro services stayed unchanged when adding the three shadow
services. Without the profile none of the three appeared. Each optional
overlay affected only its intended service. No default USB mount, pilot,
mirror, matcher, review, scene profile or alert pin. The sample RTSP
camera was paused. A generated RTSP pair passed probe, scan and pause on
an internal bridge. The [synthetic preflight](preflight.md#reproduce-the-synthetic-report)
blocked as expected. The [policy test](#policy-activation) used a fresh
generated feed, fake presence, recipients and a loopback hint receiver.
It checked the three-second timer, unsupported inputs, old policy proof,
guard withdrawal and suppression for shadow and replay.

**Coral stays test-only.** The [binary archive](https://github.com/google-coral/libedgetpu/releases/tag/release-grouper)
matched the Dockerfile checksum. Its runtime notice matched the in-image
copy byte for byte. Absent an applicable Google agreement it covers
revocable testing use only. Keep deployment and redistribution out of
scope. The [worker interpreter](https://devguide.python.org/versions/#unsupported-versions)
is unsupported. The [offline check](../../../services/camera/README.md#coral-image-and-device-free-check)
loaded runtime 14 under CPython 3.9.23, rejected swapped models and
detected the generated person with the TFLite CPU control. With no USB
device the worker refused delegation. Three simulated cameras each got
three ONNX scans and three rate limits through loss and recovery. In the
unmodified supervisor, 13 samples yielded seven scans, six gaps and zero
timeouts with USB preferred. The CPU image lacked the delegate and
worker environment. It reported no gaps in the ordinary gated burst.
Physical device permissions, inference, hot unplug and recovery remain open.

**Memory and coverage.** Two simulated days on CPython 3.10 each drove
three main and preview pairs at 10 Hz. Each reader received 863,200
of 864,000 scheduled packets (99.91%) after eight scripted ten-second
stalls. Each preview rejected eight stale packets, replaced 258,951
pending samples under the slower consumer and flushed nine. The three
20,000,000-byte rings stayed bounded and emptied on stop. Hourly process
peak RSS reached 92.6 and 92.7 MiB. This measures buffers only. The
shadow process with generated HA, video and sound reached 256.4 MiB
before shutdown in the client run. Neither measurement includes child
process memory.

Ran the [CPU resource comparison](../../../services/camera/EXTENDING.md#first-run)
on the same 24 generated panorama frames per policy, four alternating
pairs with default scheduling and four more restricted to the same
four CPU indices. All 16 result objects matched. With two tiles and
motion gating off, the candidate found 20/21 people, 12/18 animals
and 17/18 vehicles, with no false positives and four unsupported parcel
examples. Whole-frame scanning found 6/21 people. These count boxes
in generated frames. A person can appear in multiple frames.

| Image | Peak RSS, default (MiB) | Tiled scan p95 (ms) | Peak RSS, four CPUs (MiB) | Tiled scan p95 (ms) |
|---|---|---|---|---|
| 0.32.0 | 255.7–260.9 | 49.3–62.0 | 268.9–281.9 | 44.2–47.8 |
| 0.33.0 | 259.8–263.5 | 61.6–78.5 | 267.9–281.5 | 44.9–68.7 |

Each range spans four runs. RSS covers all six policies and the ring
exercise. Latency uses the ungated two-tile policy only. Some candidate
runs were slower even with fixed affinity. The scanner and model did
not change. These short runs overlapped other tests and cannot isolate
the cause. Measure end-to-end latency, total memory, camera fairness
and voice and chat contention separately before expanding.

**Regression checks.** Used the [isolated development checks](../../development.md#companion-development)
with temporary PostgreSQL and Mosquitto sockets, loopback streams and
synthetic responses. No household integrations.

- All 325 camera tests passed on CPython 3.10 with the installed wheel,
  source archive tests, preflight helper and agent scene selector. An
  earlier import-path check picked up an older CLI in a child process
  and missed helpers. A kit command also timed out once. Install the
  candidate in an isolated environment before running the suite.
- The agent image passed 1,217 tests with all ten generated feed cases.
  Excluded the live memory review integration. The face image passed
  253 tests. Warnings included offline Qdrant version checks, Pydantic
  field options and the Starlette test client deprecation.
- The camera suite reported an unclosed asyncio subprocess transport at
  loop shutdown. The child was gone after the run. Five separate repeats
  of the decoded preview test passed cleanly. See the later
  [shutdown checks](#decoder-shutdown). The Android suite passed 480
  tests after the wall listener fix and speaker test change. An
  intermittent room preview retry and a first-open speaker timeout
  still lack a confirmed cause.

These checks cannot establish real day and night coverage, HA and kiosk
continuity or sustained resource use. Keep the [rollout stages](../../next-steps.md#owner-approved-rollout)
separate and require owner approval before any live comparison.

### Operator command checks

CAM-15b, 2026-12-22 UTC. Verified the [runbook examples](operator.md#disposable-command-checks)
in disposable environments using the pins above. No household access,
deployment, device installation, hardware trial or real notifications.

- The RTSP example validated paused with two masks. The synthetic
  worksheet exited 1 and matched the checked-in report byte for byte.
  Passed 12 preflight, seven settings store, 11 visit history and six
  pilot tests, including loopback RTSP, guard loss, pause, switchback
  and erasure with a simulated matcher.
- Rendered only the three shadow services from a clean export with
  example settings. Used a fresh Compose project, internal bridge,
  private sockets and CPU 0.33.0 by local image ID. The [generated burst](../../../services/camera/tests/shadow_smoke.py)
  produced one visit with a dwell and a stop from 13 frames. Verified
  the supervisor exited before copying. An empty running-service list
  printed a newline on this Compose version. Check the explicit state.
- Checked the dump, private media archive and checkpoint hashes. Restored
  into an empty database on a second isolated PostgreSQL 15 instance.
  After `init` and `history-restore`, revision 1 and one visit remained.
  No damage, orphans, saved evidence or pending notices. Separately,
  [the image test](../../../services/camera/README.md#rehearse-an-upgrade-and-rollback)
  passed again with the 0.32.0 reader, including grant loss, key rotation
  and refusal of the unsafe settings restore.
- In a separate catalog, CLI imports for an unmasked synthetic source
  switched from pilot to legacy and back, then paused. A fresh attempt
  to switch straight from pause to legacy failed with exit 2 and kept
  revision 4. No capture ran in this CLI check.

See [Android evidence](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
These checks cannot establish actual ownership or a coordinated restore
of gallery, vectors, assignments and later restrictions. Require the
[private recovery evidence](preflight.md#recovery-evidence) before release.

### Required scenarios

| Replay | Evidence to assert |
|---|---|
| Legacy and fresh databases | Migration reruns safely. Ambiguous, deleted, no-face, empty-gallery, rejected, confirmed and missing-photo rows have correct list, action, retention and cleanup behavior. No automatic deletion. |
| More than 200 unmatched rows | First page completely unchanged. Later match still reached exactly once. Concurrent review, cancellation and resume preserve the newer decision. |
| Tiny, turned, blurred, occluded, IR and then clear | One continuous subject. No premature unknown. Quality reasons explain abstention. One later match updates the visit. |
| Two people and a face at a panorama seam | One track per person, no mixed vectors, correct crop for each review, ambiguous crossovers abstain. A known resident never hides a second person. |
| Duplicate and reordered triggers, doorway across two views | No duplicated alert. Corroborated links preserve direction. Two unrelated close arrivals stay distinct. A missed exit expires. |
| Three simultaneous cameras, one stalled | Other captures start independently. Fair scheduling, correct pre-roll, timestamped gaps and recovery without old-frame matches. |
| Animal, vehicle, person and generic motion together | Independent classes survive. Motion does not multiply visits or trigger unnecessary face work. |
| Street pass, gate dwell, stop, line crossing and mask | Stable boundary handling, correct direction, no inferred dwell through a gap, no excluded pixels in any output. |
| Knock, bark, impact, alarm-like tone, wind and silence | Class-specific tests, audio-only and correlated cases, cooldown, no duplicate cross-camera event. No audio processing on opt-out or audio in clips. |
| Package left, moved, hidden and removed | Ordered evidence, single arrival notice, obstruction stays uncertain, follow-up tied to the same item. |
| Busy or unavailable face, vision, HA, MQTT, SQL or vector service | Explicit degraded state, bounded queues, no invented result, repeatable recovery and no catch-up notification storm. |
| Access revoked mid-request, stale revision or lost reply | Separate phone, display and dashboard paths. Deny unauthorized mixed-camera derivatives, no stale media or repeated write. |
| Disk full, expired shared file, profile deletion, rollback | Keep the reserve, clean derivatives and vectors, restore safely without deleted names reappearing. |
| Accessibility and device lifecycle | Keyboard-only setup including polygons, text equivalents, zoom, screen readers, large text, light and dark layouts. Lock, rotate, background, revoke and reconnect. |

### Scorecard

Compare each release against the same baseline and held-out visits.
Separate camera, day and infrared, distance band, pose and crowd size.
Report denominators and unknown ground truth. Classify **no observation**,
**no usable face**, **unmatched usable face** and **wrong identity**
separately. Never claim an accuracy win from filtering out difficult cases.

| Metric | Initial acceptance target for the trial |
|---|---|
| Review burden | Zero known no-face fixtures in the inbox. At most one open review per unresolved track. Report reviews per 100 person visits and useful reviews retained. |
| Identity | Zero mixed-person embeddings and false accepts on the release fixtures. Report wrong names per labeled decision, misses per known visit, abstentions and mistaken gallery additions. Require measured improvement without increasing wrong matches before changing thresholds. |
| Visits and alerts | Count missed visitors, identity switches, false merges, split visits, missed rule matches and duplicate notices. Zero lost scripted critical cases and duplicate deliveries in deterministic tests. |
| Audio | Per-class misses and false alarms per camera-hour, separately for daytime, night and weather. Keep poorly calibrated classes off. |
| Responsiveness | Trial targets of p95 under 1 s from available input to first track and under 2 s from a satisfied immediate rule to local decision. Measure time to best face, model summary and external delivery separately. |
| Host contention | Compare p50 and p95 voice and chat latency to matched control runs. Aim for under 10% p95 regression, no new out-of-memory failures, no unbounded growth or starved camera. |
| Reliability | Test a 24-hour simulated load and a separate authorized 72-hour soak before broad rollout. Count coverage time, stale frames, decoder restarts, backlog, recoveries, retention lag and peak resource use. |
| Privacy | Zero prohibited writes, cross-grant disclosures, external media transfers, raw audio artifacts or leaked credentials in the test suite. |

### Video model experiment

The [Glimmer trial](../vllm/glimmer-trial.md) showed a failed 600-frame
startup profile and a working 32-frame configuration. It did not establish
a maximum or compare long-video reasoning. Keep the current two-image,
one-video configuration initially. Compare a still pair, uniform sampling,
selected short windows and multiple clips on the same labeled actions.
Measure whether the action survives sampling, sequence accuracy, unsupported
claims, latency, GPU memory, queue delay and impact on concurrent voice.

If brief actions are still lost, test 48, 64, 96, 128 and 256 frames at
controlled resolutions in isolated sessions, stopping on resource limits.
Bound both vLLM profiling and actual media decoding. Hold context, batch,
reasoning and drafter settings constant where supported. Compare Glimmer,
Qwen3.8 and a suitable Qwen4 or separate local vision candidate only when
available and compatible. Include the main assistant regression suite.
Changing the production model is a separate decision.

## Dashboard first run

2026-12-23 UTC. [All cameras](runbook.md#first-run) reads HA metadata
independently of CAM-15 processing. The previous [location route](../../../services/agent/selene_agent/api/cameras.py)
starts with face discovery, which [walks person sensors](../../../services/face-recognition/app/api/cameras.py)
and can infer a missing camera. [Shadow setup](../../../services/agent/selene_agent/api/camera_setup.py)
requires its private catalog before it can add device groups. Neither
can enumerate all HA camera entities on a default install.

- The [overview tests](../../../services/agent/tests/test_camera_overview.py)
  used a loopback HA REST and WebSocket stand-in, simulated face hints
  and fresh PostgreSQL. They covered 158 rows including two views on
  one device, disabled and state-only cameras, a saved missing location
  and no inferred camera. Access checks covered changed bindings,
  re-enabling during a slow transfer, failed discovery, invalid JPEGs,
  separate dashboard headers and no media on discovery or enable.
- The agent suite in isolated containers passed 1,223 tests excluding
  live memory review. Two offline Qdrant version warnings remained.
  The [nginx configuration](../../../services/nginx/nginx.conf) passed
  `nginx -t` with synthetic TLS and isolated host aliases. No live proxy
  or household discovery was exercised.
- All 59 [dashboard tests](../../../services/agent/frontend/tests/dashboard.test.js)
  passed with the production build and intercepted HTTP and WebSocket
  traffic. Checked the list, location editor, empty and unavailable states,
  saved choices, one requested still, page hiding, failed writes and
  missing shadow service. Inspected renders at 320 and 1366 px with
  100% and 200% root text. Shortened the search prompt. Repeated the
  two first-run tests after allowing two animation frames for the scrolled
  editor to paint. No horizontal overflow.
- A separate offline build of the list with synthetic rows passed local
  still, edit, reset and network isolation checks in Chromium. One test
  card timed out at 3.5 seconds. Four consecutive runs passed at 8.5
  seconds. The cause of the timeout was not established. No Windows
  hardware check.
- Ruff found no new issues against the server baseline. The queue tests,
  links and [mobile coverage](../../../../havencore-companion-app/docs/mobile-coverage.md)
  passed for 20 pages and 184 method and path references.
- No deployment, mobile changes beyond documentation, device tests,
  live media or delivery. Worker settings, pins and Frigate were untouched.
  The earlier release rehearsal predates this change.

## Live dashboard release

2026-12-23 UTC. The owner approved the dashboard and supporting services
from server `46bedfe` and a metadata check. The existing face service
remains the sole capture path for face recognition. Frigate was left alone.

- Built from a clean Git export. All 59 intercepted dashboard tests
  passed. Packaged the updated agent and static assets on the
  [rehearsed runtime](#pinned-release-rehearsal) with PyAV 16.1.0.
  Local image `agent:web-46bedfe` has SHA-256
  `c2b358b2f4a67723764ee2329e74b159d29ca70d1354c5dca56fb0d66993f56e`.
  The face sources and dependencies matched the rehearsed face image
  `49a89f8dc886`. Both services retain the standard Compose code mounts.
- Preserved prior image tags, source exports and configuration privately.
  Stopped application writers for the final database, gallery, snapshot
  and vector backup. Verified file checksums. Restored PostgreSQL offline,
  ran both schema upgrades twice and verified record totals and review
  eligibility. Restored face vectors into isolated Qdrant and compared
  IDs, payloads and embeddings. The private backup includes sensitive files
  outside normal retention. Reconcile later deletions and revoked access
  before any recovery. No live rollback or remote recorder backup.
- Validated and reloaded nginx. Recreated face recognition, MCP tools
  and the agent in that order. Verified CUDA, database, vector store,
  MQTT topics, model and tool availability. Checked unchanged camera and
  location mappings, routine selections, roles, display rules, existing
  grants and revocations. New camera permissions and policies were empty.
- Matched four HTTPS routes and all 111 release files. The overview
  rejected missing dashboard headers and cross-site requests and returned
  private, non-cacheable metadata. Both HA discovery sources and the
  settings store responded. Every linked camera device had an available
  view. No dashboard still permissions were enabled.
- Chromium at 1440 and 390 px rendered the live list without horizontal
  overflow. Filtering, refresh and enabled controls matched discovery.
  The synthetic calibration example applied and restored a simulated
  setting. Other APIs and WebSockets were intercepted. No media request,
  location edit, hardware setting change, test alert or Android install.

This verifies access to the dashboard. Recognition accuracy and missed
visitors still require a separate trial. The new worker, shadow, pilot
and camera alert map remain off. The full processing release still needs
the [operator checks](operator.md).

## Temporary camera comparison

2026-12-23 UTC. The owner approved a metadata review, then a time-limited
single-source [legacy mirror](../../../services/camera/README.md#passive-legacy-comparison-and-rollback)
with no exclusions or pauses on that source. The private worksheet still
blocks full rollout. HA recovery, deletion history, other privacy paths
and kiosk consent need verification. The trial made no ownership change.

- Rehearsed the pinned CPU worker on generated input and checked automatic
  shutdown without a camera. Used independent time limits, private sockets,
  transient SQL and media storage and an internal network for the worker
  and face service only. One mapped MQTT burst source, shadow mode, dry
  run, no HA or RTSP session from the worker. No new media retention,
  recognition, learning, audio, delivery or paired feed.
- Both owner-confirmed test passes triggered the existing service.
  The worker scanned all 12 samples at a mean of 62 ms per scan, with
  no gaps or timeouts. Neither burst produced a reliable person match.
  Stopped early and removed the worker, isolated broker, database,
  socket volumes and network. Verified the original face configuration,
  model, MQTT subscription, HA discovery, permissions and rules. Other
  services kept their container IDs. Kiosk playback was not observed.
- With separate permission, checked only the two existing middle frames
  saved by the face service. The recorded outcomes were `no_face` and
  `uncertain`. Neither qualified for review. The mirror groups ambiguous
  subjects with unusable faces. One saved frame cannot establish why
  another frame in a burst was ambiguous.
- Offline CPU inference on those two stills returned a high-scoring person
  on one and no person on the other. Extra square tiles and full resolution
  did not recover the miss. These stills cannot reproduce the full burst.
  [LegacySource.complete](../../../services/camera/haven_camera/legacy.py)
  counts a person only on a reliable [track association](../../../services/camera/haven_camera/tracking.py).
  A single detection can therefore appear under `other`. Keep the trial
  separate from accuracy estimates. [Measure each stage](../../todo.md#camera-service-follow-ups)
  before another live comparison.

## Direct motion trial

2026-12-23 UTC. Camera 0.34.0 development, following the
[temporary snapshot comparison](#temporary-camera-comparison).
The [trial command](../../../services/camera/README.md#local-motion-trial)
shares preview ingestion, motion analysis, object inference and tracking
with the service. It has no visit writer or alert publisher.

**Approved live check.** The owner supplied private endpoints and approved
one camera for at most 30 minutes. The temporary read-only CPU container
used the existing 0.33.0 runtime with candidate source mounted, logging
and swap disabled and a hard stop. It opened video only. It did not save
footage, open a gallery, match names, learn, send alerts or change the
working face service or recorder. Stopped early. Verified removal of the
test containers and deleted the temporary endpoint files.

- The first run recovered an old keyframe but dropped most dependent
  packets. On 200 HEVC packets the nominal duration was 50 ms, while
  actual ordered spacing ranged from 1 to 117 ms. The default 2 ms
  check broke the decode chain. After synthetic checks, used a 75 ms
  deviation allowance on that input and required a dependent picture
  for the rewind check. This can mask real loss within the tolerance.
  Presentation gaps, timestamp uncertainty and alignment checks remain.
- Through the last complete report of the corrected run, about 155 s,
  the reader handled 1,532 sampled previews at 1536 × 432. It skipped
  inference on 805 and scanned 727 with no detector timeouts. Ten stale
  preview inputs and one overwritten sample were counted separately.
  An earlier 7680 × 2160 dependent frame decoded 15,022 ms behind
  the newest compressed packet. The ring held about 22 seconds at
  steady state. A successful point decode does not prove continuous
  coverage or main/preview synchronization.
- Two owner-confirmed passes corresponded to two windows with reliable
  person matches, five frames for the moving pass and 46 for the pass
  with a pause. Across the 51 matched frames the mean from preview
  arrival to decision was 76 ms. This excludes camera and transport
  delay. The two earlier snapshot walks were different events.
  This is a functional result and cannot estimate recall. Multiple
  tentative starts occurred. Competing vehicle motion was reported on
  the first pass. An animal classification was unverified.

**Offline checks.** A generated short walk initially produced only a
single person candidate with fixed tiles. Whole-scene coverage plus a
moving crop recovered a confirmed track. [Motion tests](../../../services/camera/tests/test_motion.py)
exercise small edge movement, masks, lighting changes, noise, repeats,
timeouts, periodic recovery, 126 seconds across three reporting segments
and a generated RTSP walk with actual CPU inference and rewind.
The [service test](../../../services/camera/tests/test_rtsp_visit.py)
created a person visit in temporary PostgreSQL with no HA input.
After the live trial, added alternating close crops for two separated
motion peaks and per-segment summaries. Those changes have synthetic
coverage only. Simulated Coral fallback also exposed an asyncio timeout
reported as a lost worker under Python 3.11. Fixed and retested it.

183 distinct targeted tests passed across runs, including the initially
skipped broker and scene-selector checks with their isolated prerequisites.
Both Compose variants validated with synthetic inputs. Built CPU image
`havencore-camera:0.34.0` locally and passed the isolated shadow smoke test.
No installation, production activation, physical Coral run or client change.
Check competing subjects, day and night, relative stream timing and
actual packet loss before testing the face path. Keep the
[release checks](#release-and-recovery) separate.

## Motion to face handoff

CAM-21a, 2026-12-23 UTC. Synthetic verification only. Camera 0.34.1
adds validation and internal counters for the [integration plan](../../camera-integration.md).
The [direct motion trial](#direct-motion-trial) did not run this matcher.

The [pilot test](../../../services/camera/tests/test_pilot.py) starts
two synchronized H.264 peers on loopback. The 540 × 320 preview
contains a moving figure. Only the 1080 × 640 main feed has a cyan
marker in its head region. Local motion starts a window without a
sensor message. The pinned CPU model detects the person. The tracker,
selector, compressed rewind, private socket client, PostgreSQL writer
and visit detail route all run. The peer verifies that the selected
head comes from the larger feed and that the run ID is current.

The test scripts two matcher responses, first `no_face` for a turned
view, then `identified` for a later sample. Both saved observations
belong to one visit member and one uninterrupted segment. No unmatched
decision, stored image, clip or delivery authorization results.
This proves the handoff. It does not establish real matching accuracy,
actual camera alignment or the cost of decoding the full panorama.
The [guarded matcher rehearsal](#guarded-face-matching) adds the
face service with synthetic gallery data.

To repeat from `services/camera`, use the [test dependencies](../../../services/camera/README.md#reproduce-the-benchmark)
with the pinned model in `HAVEN_CAMERA_TEST_MODEL` and a disposable
PostgreSQL database in `HAVEN_CAMERA_TEST_DSN`. Check for skipped cases.

```sh
HAVEN_CAMERA_TEST_LOOPBACK=1 python -m unittest discover -s tests -p test_pilot.py -v
```

Both stream roles must have timing for an enabled recognition pilot.
Tests cover missing inputs, swapped roles, the 80 ms boundary including
rounding, an expired delay and an emergency pause. Tracking alone
remains available. The [private counters](../../api-reference.md#private-camera-visits)
distinguish ineligible sightings, queued regions, alignment, attempted
matches and committed outcomes. No new mobile or dashboard fields.

144 camera tests passed with generated inputs, the pinned CPU model,
loopback RTSP, a disposable PostgreSQL database and isolated MQTT socket.
Both Compose variants validated. The local CPU build
`havencore-camera:0.34.1` passed the standalone shadow smoke test.
No physical camera, gallery, Coral device or production service was used.

## Paired timing and crop cost

CAM-21b, 2026-12-23 UTC. [Repeat the offline check](../../../services/camera/README.md#offline-alignment-and-crop-check)
with camera 0.34.2. This is a reference workload for the
[integration plan](../../camera-integration.md). **The full panorama did
not reliably deliver a head within the existing deadline.** Keep physical
alignment, recognition and rollout separate.

The [generated pair](../../../services/camera/haven_camera/alignment_fixture.py)
uses a common field at 1536 × 432 and 10 fps, and 7680 × 2160 and
20 fps. A larger moving vehicle competes with a brief pass and a second
pass that pauses across a simulated reconnect. A mask crosses the head
region. The scanner and tracker run against masked, decoded previews.
A fixture detector reads the shapes in the actual padded windows.
Only the main marker carries a frame number. The in-memory sink checks
the owned region against the decoded packet's presentation timestamp
and counts each code once. Usable here means an intact synthetic marker.
There is no face inference or gallery.

**Timing.** Main sampling starts 20 ms later. Simulated transport delays
are 20 ms for preview and 60 ms for main. The diagnostic independently
interpolates main arrival at each preview marker position. It needs three
distinct crossings with clear left-to-right travel and skips holes.
The uncertainty is the largest deviation from the median plus two
preview pixels of localization error converted to time and 2 ms for
rounding. Treat this as a fixture allowance only.

| Interval | Crossings | Estimated main delay relative to preview |
|---|---:|---:|
| Brief pass | 5 | 40 ± 11 ms |
| Second pass before packet loss | 4 | 38 ± 14 ms |
| Stationary after reset | 0 | Undetermined |
| Last second with increasing delay | 9 | 107.2 ± 67 ms |

The selector uses fixed fixture delays and 4 ms uncertainty per role,
plus rounding and observed clock residuals. No estimate goes into
settings. The 80 ms limit covers both errors and frame separation.
The [tests](../../../services/camera/tests/test_alignment.py) also reject
an extra millisecond, missing timing, ambiguous movement, wrong geometry,
an excluded marker and reuse across a reset. A dropped packet at 1.65 s
left six dependent packets unusable. Both inputs began a new epoch at 2 s.

**Processing.** One Linux x86-64 CPython 3.10.12 wheel run with PyAV
16.1.0 took 19.93 s including generation. Parent peak RSS and the
largest child high-water mark were each 337.6 MiB. These process peaks
can include memory inherited at fork. They do not measure concurrent
stack memory. Each pass saw 34 eligible observations on three tracks,
36 alternating focus selections, one packet gap and no scan gaps.
The decoder ran in a real subprocess under the pilot's 750 ms deadline.

| Strategy | Batches timed out | Batch p50 / p95 ms | Checks and copy p50 / p95 ms | Unique crops | Tracks without a crop |
|---|---:|---:|---:|---:|---:|
| Pilot selector | 2 of 5 | 654.68 / 764.83 | 0.74 / 1.90 | 0 | 3 |
| Shared keyframe decoding | 3 of 5 | 776.02 / 795.17 | 0.84 / 0.93 | 0 | 3 |
| Newest preview only | 0 of 5 | 646.85 / 667.28 | 0.84 / 0.97 | 2 | 2 |

Nearest-rank batch times include immediate refusals and cleanup after
cancellation. The separate 220 ms wait precedes the drain. Only two,
three and two pictures respectively yielded a head copy before any
later rejection. The newest-only run superseded 23 pending samples.
Its two verified crops took 683 and 715 ms from preview receipt.
Scheduling and host load affect the counts. These small samples cannot
establish recall or sustained throughput.

The installed CPU image on Python 3.11.14 produced identical timing
estimates and the same counts of timeouts and usable crops. This isolated
run used a read-only filesystem with a 16 MiB temporary mount, no network,
a 2 GiB memory limit and a 60 s cutoff. It finished in 20.24 s. The
standalone shadow smoke test passed separately. No deployment or hardware
test took place.

Both alternatives are offline comparisons. Sharing a prefix still
transfers up to 49,766,400 RGB bytes per full picture. Test bounded
masked cropping inside the decoder before considering a larger budget.
Keep the existing pilot unchanged. This run used synthetic H.264 and
injected clocks. Actual HEVC delay, packet loss, common view, CPU model
latency, matching and simultaneous service load remain unverified.

## Guarded face matching

CAM-21c, 2026-12-23 UTC. [Repeat the rehearsal](../../../services/camera/README.md#rehearse-the-guarded-matcher)
with camera 0.34.2. The [camera tests](../../../services/camera/tests/face_pilot_smoke.py)
start a separate [face process](../../../services/face-recognition/app/tests/pilot_gallery.py)
with the real guard, Unix listener, quality checks, matcher and SQL
reference checks. A colored tag on a generated checkerboard supplies
the detector geometry, pose and embedding. Search returns fixture hits
or an empty list. The model revision uses fixture bytes. Each case
starts with one disposable reference and checks for unintended changes
and face detection rows at shutdown.

Four checks used two loopback H.264 feeds at 5 fps, the same 540 × 320
preview and 1080 × 640 main dimensions as the [earlier walk](#motion-to-face-handoff),
local motion, the pinned CPU detector and the supervised visit writer.

- **History and switchback.** A 20 px face and a 55 degree turn produced
  `small_crop` and `large_pose_angle`. The clear view made the only gallery
  lookup. All three decisions belonged to one member and segment with
  the same model and gallery revisions. There was no unknown review,
  saved media or delivery authority. The listener rejected the wrong
  camera, missing or incorrect run and retired run. Legacy permission
  stayed closed through shutdown.
  Explicit switchback allowed a fresh permission check with no pilot reader.
- **Review and deletion.** A separate still-enabled run rejected the turn.
  A usable miss fell below the synthetic review floor. A clearer unmatched
  view passed it. Only the best qualifying still was offered after closure.
  Labeling the visit left the gallery revision unchanged. Deleting the
  fixture person called the pilot erasure route over a temporary Unix
  HTTP connection. History retained the person sighting without the link.
  Stills, thumbnails and offers disappeared. Reusing the old command
  returned 409.
- **Outage.** Holding a vector query beyond the camera deadline, then
  stopping just the listener, advanced `face_timeout`, `face_busy` and
  `face_unavailable`. Scanning continued on the person visit without
  a face decision. The disconnected test broker makes overall health
  `degraded` even when the worker reports `running`. The
  [private counters](../../api-reference.md#private-camera-visits)
  remained numeric and the test broker received no publication.
- **Ownership loss.** Replacing the writer UUID during lookup stopped
  the supervisor. Health returned 503. The person visit remained without
  a match or current notice. The guard still denied legacy capture.

Two additional checks injected scan positions, clock values and main
pictures to control timing precisely. They used the same guard, socket,
tracker, selector and SQL visit writer.

- Two people reversed screen order. The selector withheld four overlapping
  regions. Only the original left-hand track received the identity on
  the right. The other track had a genuine gallery miss.
- An in-place SQL reference edit invalidated an in-flight match. A gap
  discarded another reply from the previous segment. The next three-view
  batch selected its middle crop at (928, 128, 992, 192) on preview 7,
  main 57, segment 5 with the new gallery revision. A close score tie
  on a later segment returned `ambiguous_identity` without a crop or
  name. Erasing the profile during a subsequent lookup prevented the
  delayed result from restoring it.

All six connected checks passed. The camera suite passed 344 tests.
All 16 pilot tests passed again after sharing the paired feed fixture.
The face suite passed 253 tests with nine Pydantic deprecation warnings
from the cached image. The camera source archive includes the runner.
The wheel's runtime files are unchanged.

The [panorama limits](#paired-timing-and-crop-cost) remain unchanged.
See the later [full-resolution rehearsal](#full-resolution-guarded-matching)
for synthetic coverage. InsightFace accuracy, hardware alignment and
real vector search latency remain unverified. No deployment, household
access, learning, client changes or real notifications.

## Measured object paths

CAM-21d, 2026-12-23 UTC. Camera 0.35.0 used generated tracks and
disposable PostgreSQL. Run the [path tests](../../../services/camera/tests/test_object_paths.py)
from `services/camera` with the [camera test dependencies and disposable DSN](../../../services/camera/README.md#publish-and-restore)
and the detection, video and API extras.

```sh
python -B -m unittest discover -s tests -p test_object_paths.py -v
python -B -m unittest discover -s tests -p test_visits.py -k profile_erasure -v
```

- **Long visit.** A 5 fps person track crossed a line twice, turned
  and stayed in view through the five-minute limit. An animal joined
  after 90 seconds in the same visit. The first person path retained
  128 points, including both crossing steps and the turn. The visit
  had fewer than 320 observations and revisions over 1,500 scan intervals.
  The continuation had a fresh member and five measurements from 0 to
  800 ms. A separate full 512-observation visit flushed its earlier
  measurements and reanchored both subjects on rollover.
- **Discontinuities.** Weak detections, misses, timeouts, a long quiet
  interval and a preview reset left breaks. Camera and inventory masks
  excluded edges, interiors and connecting lines even with spatial
  rules off. Simplification retained an unmarked reversal and cut a
  shortcut through an exclusion. A merged detection ended both old
  tracks. The [guarded crossing](../../../services/camera/tests/face_pilot_smoke.py)
  preserved two members as they swapped sides. Both had separate
  measurements at 0 and 800 ms with no stroke across the overlap.
- **History.** An outbox failure rolled back the path. Retrying twice
  committed each point once. A replacement writer kept the last
  committed series and fenced the old writer. The uncommitted tail was
  lost. Split and merge preserved membership and relative times.
  Expiry removed paths. Erasure blocked pending writes and later
  continuations of the same physical track while preserving the other
  person. An offline restore discarded geometry withdrawn by new masks
  even after the original settings returned.
- **Private read.** Seventeen paths paged as 16 and one. Missing authority
  returned 401. A wrong camera, stale revision or invalid member cursor
  returned 404. Repeating schema initialization left older visits
  readable without inventing points. Visit detail and notices stayed
  unchanged. See the [private contract](../../api-reference.md#private-camera-visits).

The camera suite passed 355 tests. Two more cases covered the full
observation limit and an unmarked reversal. The installed wheel passed
all 12 path tests and the profile erasure test. All six [guarded matcher
checks](#guarded-face-matching) passed, including generated video,
switchback and profile deletion. Checked the source archive, private
API descriptions, Ruff and both Compose variants with synthetic settings.
Built `havencore-camera:0.35.0` locally. Its isolated shadow smoke test
returned a measured person path, one dwell and one stop. No deployment,
live camera, household gallery, device test or delivery. Playback,
public authorization checks and physical accuracy were outside CAM-21d.

## Connected visit playback

CAM-21e, 2026-12-23 UTC. All checks used generated data. The
[public read contract](../../api-reference.md#measured-path-playback)
keeps the private revision counter off phones. The two clients
offer a schematic and text timeline. Playback advances one retained
measurement every 800 ms. Source offsets show the actual timing.
The same member's open clip can seek approximately to that time.
Never infer a position within a break or copy a face label across it.

- **Source and authorization.** Reran the 12 [worker path tests](../../../services/camera/tests/test_object_paths.py)
  against temporary PostgreSQL. A separate local check passed the private
  detail and paths JSON from a generated person and animal through both
  agent routes. Both retained the source points and two line crossings.
  The [agent tests](../../../services/agent/tests/test_camera_visits.py)
  used a loopback camera fixture with real grants in disposable PostgreSQL.
  The 93 tests across visits, recap, analysis, history, pairing, access logs,
  permissions and device registry passed. Covered an older worker with no
  paths route, 16 plus one paging, missing paths at the same version,
  stale versions, mixed anchors, malformed strokes, kiosk denial, revoked
  credentials and changing grants during a read. Ruff passed.
- **Browser.** Built the static dashboard and passed all 63
  [Chromium tests](../../../services/agent/frontend/tests/dashboard.test.js)
  with intercepted requests. Repeated the four path tests with
  `CAMERA_RENDER_DIR` set to a temporary folder. Reviewed 320 and
  1366 pixel renders at 100% and 200% text with reduced motion.
  Checked keyboard traversal, step controls, a separate animal, gaps,
  text-only history, quality reasons and missing or withdrawn evidence.
  Seeking reached 800 ms in the generated silent MP4. The end boundary
  and a different member left playback alone. Withdrawal released the
  paused recording.
- **Phone.** See the [Android checks](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  and [screen guide](../../../../havencore-companion-app/docs/mobile-design.md#camera-visits).
  Both clients recheck the visible path and recording periodically.
  Removal can take a polling interval plus request time to appear.

No live streams, gallery, deployment, device install, hardware checks
or delivery. Physical timing, TalkBack and real decoder behavior remain
open. Keep the pilot exclusive and off outside approved trials.

## Connected system rehearsal

CAM-21f, 2026-12-23 UTC. Repeat the [single command](../../../services/camera/README.md#rehearse-a-connected-visit)
from the checkout. The loopback controls use actual CPU models for
the guarded walk, shadow walk and knock. Two identical HA doorbell
hints contributed one shadow observation. The pilot returned 404 for
both copies and kept its HA inlet closed. The agent read a synthetic
whole-house presence estimate independently.

**Long visit.** The [camera driver](../../../services/camera/tests/connected_smoke.py)
replayed 112 seconds seven times in the same disposable catalog.
At 2 fps the scanner saw 300 × 180 preview frames. A color detector
located painted classes after letterboxing. The paired 600 × 360
frames supplied generated face tags. The real matcher used the
[synthetic gallery](#guarded-face-matching). Each run kept one visit
with four measured paths. The first person turned, then matched on the
same track. The vehicle moved across the view and parked. The second
person remained unidentified. A dog joined more than 90 seconds after
the first observation. Two simulated knock scores within cooldown
produced one onset. Independent clocks left its timing uncertain and
associated it with no person or clip.

**Agent checks.** The [offline agent](../../../services/camera/tests/connected_agent_smoke.py)
read the same visit and worker capabilities over a private socket.
Each phone path had a visible anchor on that exact member. With scene
analysis off the structured summary still reported two inward crossings
and one vehicle stop when spatial analysis was on. With clips, spatial
analysis and scene analysis enabled the selected action requested one
silent video. Decoding the four-second input found the 500 ms marker in
exactly one of eight samples at the first entry. The vision response was
a stub. Repeating the summary reused the result. Three additional window
sizes exhausted the four-request budget. A fifth returned `budget`.

| Disabled for this replay | Clips | Simulated recipient decisions | Scene model calls |
|---|---:|---:|---:|
| Stills and clips | 0 | 10 | 0 |
| Stills | 18 | 10 | 1 |
| Clips | 0 | 10 | 0 |
| Sound | 18 | 8 | 1 |
| Recognition | 18 | 10 | 1 |
| Spatial analysis | 18 | 2 | 0 |
| None, with extra budget checks | 18 | 10 | 4 |

For simulated away presence, two path dwell events each reached two
eligible phones and one assigned room. The parking digest selected
only the phones. The knock selected the sound-granted phone and the
room. The declined phone had no entry. Repeating each decision left
one row per recipient and member. Missing presence or an empty policy
selected nobody. These checks supplied a test pin to the eligibility
query only and rolled back the transaction. The pilot had no delivery
authority, the agent alert map stayed empty and no dispatch ran.

**Erasure and ownership.** A retained known still was available for
correction. The face deletion hook withdrew that member's evidence
and path, invalidated the old phone version with 409 and made the old
image return 404. Fresh playback kept the other three paths. Erasure
is scoped to the matched track. It does not redact a bystander from
another member's clip. A restart kept the erasure and changed the run
ID. Each active pilot refused a competitor and legacy permission.
Pause admitted neither producer. Automatic settings restore, a combined
unpause and switchback and a stale pin failed. A reviewed import as a
new revision returned to history only. A separate legacy revision then
allowed a fresh permission check with zero pilot readers. Stopping that
supervisor withdrew permission again.

**Measurements.** All four checks passed in 98.1 seconds in a standalone
run. Each long replay made 136 scans. Across 14 person passes there
were no misses, false unknown reviews, expired writes, stale face
decisions or coverage gaps. The saved media files across all seven
visits totaled 6,417,262 bytes before erasure. The seven replays,
restart and rollback took 45.35 seconds, including 26.16 CPU seconds
in the camera test process. Peak resident memory for that process
was 573,264 KiB including the earlier loopback tests. These process
figures exclude child processes, PostgreSQL, the agent and face service.

On an earlier run concurrent with the camera suite, the shadow walk's
preview to main time difference plus both uncertainties reached 111 ms,
above the 100 ms test limit. The walk passed in the full suite and in
the standalone command with the same limit. Run the command separately.
Stream alignment under load still needs measurement.

The accelerated replay replaces stream decoding, detector inference,
microphone classification and normal face batching delays. It cannot
measure physical timing, recognition accuracy, hardware capacity or
delivery. Use the [one-camera checklist](operator.md#one-camera-checklist)
for separately authorized work. No household access, deployment, device
change or real notification.

## Full-resolution head recovery

CAM-22a, 2026-12-23 UTC. Camera 0.35.1 adds three offline alternatives
to the [paired timing baseline](#paired-timing-and-crop-cost). The
[two commands](../../../services/camera/README.md#offline-alignment-and-crop-check)
use a 1536 × 432 H.264 preview at 10 fps with a 7680 × 2160 main at
20 fps. The HEVC variant changes only the main encoding. Both use
generated motion, half-second keyframe spacing, a competing vehicle,
a partial mask, injected delay and drift, a dropped packet and a reset.
There are two walks and three eligible tracks because the reset splits
the second walk. A useful crop contains the intact frame code in the
expected owner's region. All comparisons retain the 220 ms wait,
750 ms batch deadline, 80 ms alignment limit and original freshness checks.

**Why the first view matters.** In an HEVC trace, the first two pictures
in a batch arrived at 1,873 and 1,958 ms. The third arrived at 2,021 ms.
The 2,000 ms reset invalidated the whole batch before the matcher could
use either earlier view. The [first-view strategy](../../../services/camera/haven_camera/faces.py)
prioritizes one aligned picture per admitted person when any of them
is new. It picks the shortest decode prefix with newest first on ties.
The next batch can again consider several views. Starting a disposable
decoder during the wait gives it a head start on imports. It receives
no packets until the batch has been selected.

**Isolated CPU image.** Ran each command once, sequentially, with
Python 3.11.14 and PyAV 16.1.0 in the local read-only CPU image, no
network, a 16 MiB temporary mount, 2 GiB memory cap and 90 s process
cutoff. Both reproduced the original offset estimates. Each pass
had 34 eligible observations with no scan gaps or decoder errors.
Batch times include cleanup, immediate refusals and timeouts. With
five to nine batches per row, nearest-rank p95 is the maximum.

| Main | Strategy | Timed out | Batch p50 / p95 ms | Useful views | Tracks covered |
|---|---|---:|---:|---:|---:|
| H.264 | Pilot selector | 3 / 5 | 757 / 763 | 0 | 0 / 3 |
| H.264 | Shared decoding | 3 / 5 | 787 / 792 | 0 | 0 / 3 |
| H.264 | Newest only | 0 / 5 | 654 / 691 | 2 | 1 / 3 |
| H.264 | Decoder crops | 0 / 7 | 527 / 590 | 9 | 2 / 3 |
| H.264 | Prepared decoder | 0 / 8 | 323 / 370 | 13 | 3 / 3 |
| H.264 | First view per person | 0 / 9 | 198 / 314 | 6 | 3 / 3 |
| HEVC | Pilot selector | 3 / 5 | 810 / 830 | 0 | 0 / 3 |
| HEVC | Shared decoding | 3 / 5 | 803 / 821 | 0 | 0 / 3 |
| HEVC | Newest only | 3 / 5 | 801 / 820 | 0 | 0 / 3 |
| HEVC | Decoder crops | 0 / 5 | 645 / 710 | 5 | 1 / 3 |
| HEVC | Prepared decoder | 0 / 7 | 462 / 575 | 9 | 2 / 3 |
| HEVC | First view per person | 0 / 8 | 268 / 500 | 5 | 3 / 3 |

Prioritizing the first view gave the widest coverage across both codecs
at the cost of fewer samples for later quality selection. Time from
preview arrival to a usable crop was 416 / 511 ms at p50 / p95 on H.264
and 544 / 737 ms on HEVC. For those two passes, completed RGB transfers
were 17,841,600 and 16,354,800 bytes respectively. The same pictures
would take 597,196,800 and 547,430,400 bytes as full RGB, a 97% reduction
for these head sizes. This measures the decoder pipe only. Both streams
still require compressed input and native decoding.

The commands took 34.35 and 54.92 seconds. Parent and largest child peak
RSS were each 341.4 MiB for H.264 and 951.7 MiB for HEVC. Peaks include
generation and can reflect inherited memory. They cannot establish total
simultaneous memory or the cost of a camera feed without generation.

**Repeatability.** On Python 3.10.12 with PyAV 16.1.0, three additional
runs of the first-view strategy per codec covered all three tracks
each time. The six runs delivered 33 useful views with zero timeouts
in 51 batches. Maximum batch times ranged from 376 to 394 ms on H.264
and 482 to 521 ms on HEVC. Worst preview arrival to usable crop was
698 ms, including the wait. Each run reported the injected packet gap,
six dependent packets skipped and a new epoch on both streams. Some
runs overlapped isolated tests. This is a short replay of the same
scene, with no sustained capacity or real-world recall estimate.

**Pixel integrity.** The [decoder](../../../services/camera/haven_camera/unpack.py)
masks the full RGB plane including conservative polygon edges, respects
the actual row stride and transfers only the requested rectangles. One
batch can request up to three main pictures and twelve head regions.
The parent keeps ownership and timing, checks the echoed sequence and
regions, reads exact sizes and checks packet retention after receipt.
[Recovery tests](../../../services/camera/tests/test_recovery.py)
matched both masked crops byte for byte with whole-picture extraction
on reordered frames. Wrong regions, short reads, expiry and reset
during transfer produced no partial pictures. [Selector checks](../../../services/camera/tests/test_alignment.py)
cover shared targets, per-person admission, tie order, subsequent views
and geometry changes. Missing and masked frame codes remain unusable.

**Scope.** In 0.35.1 only the kit requested regions. The pilot used
its original selector. Generated packets lack real camera jitter
and scene complexity. The fixture uses shape detection and an in-memory
marker reader. It cannot measure facial recognition accuracy or remaining
time under a real matcher workload. See [integration follow-up](../../todo.md#camera-service-follow-ups)
before trialing recognition. No live camera, gallery, device, deployment
or notification was involved.

## Supervised decoder crops

CAM-22b, 2026-12-23 UTC. Camera 0.35.2 uses the same
[FaceSelector](../../../services/camera/haven_camera/faces.py) for
opted-in replay, the single-camera pilot and the `first` pass in the
[generated comparison](../../../services/camera/README.md#offline-alignment-and-crop-check).
The `selector` pass preserves the original approach of recovering
one whole picture per preview. The painted detector, marker reader
and synthetic arrival clock stay in the comparison.

**Coverage and latency.** Ran both commands on the local CPU image
with the [CAM-22a inputs and container limits](#full-resolution-head-recovery).
Each of the twelve passes saw 34 eligible observations and three
tracks. The counts below follow the short pass, the next pass before
the reset and its continuation in the new epoch. Both streams reset
once. Each main ring reported one packet gap and six skipped dependents.
No scan gaps, preview overwrites, input expiry or decode errors occurred.
Other isolated tests ran on the same host.

| Main | Strategy | Useful views per track | Timeouts / batches | Batch p50 / p95 ms | Preview arrival to useful crop p50 / p95 ms | Completed RGB bytes |
|---|---|---|---|---|---|---:|
| H.264 | Original | 0, 0, 0 | 2 / 5 | 675 / 765 | No useful crop | 149,299,200 |
| H.264 | Supervised first views | 1, 1, 3 | 0 / 9 | 187 / 294 | 439 / 465 | 16,354,800 |
| HEVC | Original | 0, 0, 0 | 3 / 5 | 761 / 788 | No useful crop | 99,532,800 |
| HEVC | Supervised first views | 1, 1, 3 | 0 / 8 | 184 / 515 | 580 / 705 | 13,381,200 |

Batch times start at the end of the 220 ms wait and include cleanup.
The 750 ms deadline and 80 ms alignment limit stayed fixed. The p95
is the maximum in these small samples. The first-view runs rejected
10 and 6 unaligned samples respectively. The corresponding full
pictures for the completed transfers would take 547,430,400 and
447,897,600 bytes. Crops saved 97% of those RGB bytes. The original
selector completed fewer pictures. Neither byte measure includes
partial reads, compressed input, headers or child memory.

The prepared all-views pass yielded 3, 3, 6 useful views on H.264
and 3, 0, 5 on HEVC. First views preserved coverage on both with
fewer later samples. In three more first-view runs per codec using
Python 3.10.12 and PyAV 16.1.0, both early tracks received one useful
view every time. The last track received four to five on H.264 and
three to four on HEVC. Across those repeats, 35 useful views reached
the sink in 51 batches with no timeouts, scan gaps or decode errors.
The slowest batch took 504 ms. The longest preview-to-crop interval
was 789 ms including the wait. Real scheduling, mask position and
drift affect which later samples survive.

**Admission and cleanup.** [Supervisor](../../../services/camera/haven_camera/ingest.py)
reserves one recovery slot for a disposable child before preparation.
It selects the latest pending samples after the wait, merges keyframe
prefixes in decode order and releases the slot after reaping, before
matching. [Recovery tests](../../../services/camera/tests/test_recovery.py)
covered per-camera and global limits with a competing clip and still,
cancellation during preparation and cleanup, a stopped peer, startup
failure, a stalled subprocess and an epoch reset. The tests checked
return codes, empty job tables and slot reuse. Reordered masked crops
matched whole-picture extraction byte for byte, including mask edges.
Short reads, malformed replies and eviction during transfer failed closed.

**Delivery.** [Selector tests](../../../services/camera/tests/test_faces.py)
checked the exact packet stamp, original preview, geometry, segment
and visit generation, including expiry or exit while waiting for the
writer. A writer lock wait consumes batch time. An admitted SQL write
finishes before the lock is released, even if the deadline passes.
[Generated replay](../../../services/camera/tests/test_face_replay.py)
retained person sightings without face requests after a failed decoder
start followed by stalled subprocesses. The selector timed out and
reaped each child without a scan gap. The first integration run lost
an unmatched still and a clip. Preparing another batch could take
the slot ahead of queued evidence. Queued stills and clips now get
priority within the existing wait. Work arriving after admission can
still see a busy slot. Whole-picture evidence requires its existing
separate permissions and exact sighting checks.

The smaller [guarded rehearsal](#guarded-face-matching) now checks a
poor first view on a new segment, followed by three views. Only the
middle view qualified. The identified crop remained (928, 128, 992, 192)
on segment 5, preview 8 and main 58. The early and later results belonged
to the same member. The [connected rehearsal](#connected-system-rehearsal)
also passed, including all seven virtual-clock cases with no missed
passes, false reviews, stale results or scan gaps.

**Scope.** These full-size measurements end at the in-memory reader.
[CAM-22c](#full-resolution-guarded-matching) covers guarded matching
and writes at panorama size. No live capture,
model accuracy trial, deployment or delivery took place.

## Full-resolution guarded matching

CAM-22c, 2026-12-23 UTC. The [panorama rehearsal](../../../services/camera/README.md#rehearse-full-resolution-matching)
used the camera 0.35.2 pilot on Python 3.10.12 with PyAV 16.1.0.
It replayed a seven-second scene through the supervised file readers,
scanner, tracker, selector, [guarded private socket](../face-recognition/README.md#private-track-matcher)
and PostgreSQL writer. The face process and PostgreSQL 15 ran in
network-disabled containers. The SQL gallery, media directory and
guard were disposable. The broker client stayed disconnected.

**Inputs.** A 1,536 × 432 H.264 preview at 10 fps and a 7,680 × 2,160
main at 20 fps shared a file clock. This unmasked fixture was eligible
for a legacy handoff. See [decoder checks](#supervised-decoder-crops)
for mask edges and [alignment measurements](#full-resolution-head-recovery)
for independent clocks. A short pass shared the view with traffic.
Two more people crossed, separated and paused. The detector read
painted channels. Only the main video carried checkerboards for the
[synthetic face detector and vector search](../../../services/face-recognition/app/tests/pilot_gallery.py).
The face service applied its actual ownership, quality, matching and
gallery checks. This measures the protocol with synthetic model output.
It cannot predict InsightFace accuracy, GPU or real vector search cost.

**Results.** Each row covers one replay. Other isolated checks ran on
the same host. Counts in each triple follow
the short pass, pausing walker and unknown visitor. Views count tagged
heads in completed socket calls. Usable counts the clear markers among
them, including later views that need no new decision. Missed counts
person tracks without a usable view. Busy means refused face batches.

| Main | Saving | Views | Usable | Missed | Busy | Batches | Batch p50 / p95 ms |
|---|---|---|---|---:|---:|---:|---|
| H.264 | Off | 1, 13, 19 | 1, 3, 9 | 0 | 0 | 9 | 388 / 493 |
| H.264 | Stills | 1, 13, 13 | 1, 3, 3 | 0 | 4 | 11 | 178 / 480 |
| H.264 | Stills and clips | 1, 0, 0 | 1, 0, 0 | 2 | 14 | 15 | 1 / 175 |
| HEVC | Off | 1, 7, 13 | 1, 2, 8 | 0 | 0 | 8 | 440 / 631 |
| HEVC | Stills | 1, 7, 7 | 1, 2, 2 | 0 | 5 | 10 | 2 / 644 |
| HEVC | Stills and clips | 1, 0, 0 | 1, 0, 0 | 2 | 13 | 14 | 1 / 284 |

**Deadlines.** Batch times start at the end of the 220 ms wait and
include immediate refusals and cleanup. The alignment limit stayed at
80 ms. The low medians under contention reflect refusals. None of 67
batches timed out across these six replays. HEVC reported three stale
samples with saving off and three with stills. The writer accepted
no stale decisions. These small samples put nearest-rank p95 at the maximum.

| Main | Saving | Requests / writes | Minimum ms left before socket / before write / after write | Socket p50 / p95 ms | Write p50 / p95 ms |
|---|---|---:|---|---|---|
| H.264 | Off | 13 / 6 | 311 / 317 / 308 | 53 / 61 | 7 / 11 |
| H.264 | Stills | 11 / 5 | 324 / 334 / 323 | 42 / 64 | 11 / 11 |
| H.264 | Stills and clips | 1 / 1 | 606 / 585 / 575 | 21 / 21 | 11 / 11 |
| HEVC | Off | 9 / 5 | 205 / 164 / 157 | 34 / 53 | 6 / 12 |
| HEVC | Stills | 7 / 5 | 180 / 129 / 124 | 34 / 45 | 5 / 10 |
| HEVC | Stills and clips | 1 / 1 | 508 / 474 / 466 | 32 / 32 | 8 / 8 |

Remaining time uses the same 750 ms deadline for all requests and
decision writes in a batch. Each minimum is independent. A request can
produce no change. Socket time includes the pilot check and both sides
of the call. Write time includes SQL and queuing any authorized still.
The selector charges waiting for the writer lock to the batch before
the write starts. A transaction already admitted can finish late.
With saving off, elapsed time from the selected preview to a committed
decision was 463 / 607 ms at p50 / p95 for H.264 and 537 / 784 ms for
HEVC. These times include the wait.

**Media contention.** With stills alone each replay saved three pairs
of PNGs. From queuing to publication the median / maximum times were
638 / 1,243 ms for H.264 and 753 / 1,484 ms for HEVC. With clips also
enabled the short pass saved one still pair in 634 and 629 ms respectively.
At ten seconds of configured pre-roll and one of post-roll, recovery
and publication of the first silent clip took 8.42 and 6.98 seconds.
The first clip occupied the shared decoder through both later passes.
The short pass kept its match and still. All four paths survived with
no scan gap. Later people stayed anonymous. The rehearsal waits for
the first clip interval, then stops with more work queued. It checks
release of reader tasks and the recovery slot. This gives no sustained
recording rate. An earlier run on both codecs had the same coverage.
It left as little as 84 ms after a decision write, and one additional
HEVC still was unavailable. A usable review survived. See the
[follow-up](../../todo.md#camera-service-follow-ups).
Keep recording off in a future [history-only pilot](operator.md#history-only-recognition-pilot).

**Ownership and recovery.** Each replay produced one visit. The two
overlapping head regions withheld 14 opportunities across seven previews.
Paths broke at the overlap. With the decoder available the turned and
small markers produced no face, no crop and no review. Clear views on
the same members and segments produced an identification and an
unmatched decision. Stills allowed one unknown review after closure.
Known corrections were separate. The checks compared selected packet
numbers, markers, crop coordinates, stored revisions and path positions.

Each active writer rejected a competitor and denied legacy capture.
An in-flight gallery edit discarded the pending match. A new settings
revision stopped the writer and the old pin failed. Explicit switchback
closed history, left zero pilot readers and admitted a fresh legacy
permission check. The deletion hook removed the matched tracks' links,
paths, stills, thumbnails and clip. Their files disappeared and fresh
evidence reads returned 404. The other visitor's path and review survived
restart. Erasure follows ownership and cannot redact an incidental
appearance in a different track's clip.

In separate fault runs a held query timed out, the occupied matcher
refused work and the listener went offline. Person scans continued
without decisions or false offers. Losing the guard stopped the pilot
and returned 503 on health. No delivery authority or publish call,
live access, deployment, client change or hardware trial.

## Video-only walk rehearsal

CAM-22d, 2026-12-23 UTC. Camera 0.35.3 adds an opt-in
[walk diagnostic](../../../services/camera/README.md#video-only-walk-diagnostic)
to the temporary motion reader. All results below use generated video
on Python 3.10.12 with PyAV 16.1.0. No real stream, gallery, recognition,
installation, deployment or notification was involved in the walk.

**Terminal command.** Two private loopback peers served a moving and
then stationary drawing at 540 × 320 and 1080 × 640, both at 10 fps.
The main peer started 40 ms later. Each ten-second run used the pinned
CPU object detector. Without calibration the estimate was 41 ms with
32 ms uncertainty and no head crops. With independently supplied timing,
the estimate was 40 ms with 32 ms uncertainty. The selector delivered
23 crops for one eligible track. Preview arrival to delivery p50 and
p95 were 247 and 350 ms. Parent and largest child peak RSS were 238
and 238 MiB respectively, with 19.6 CPU seconds across processes.
These peaks do not measure simultaneous total usage.

**Masked panoramas.** The [generated test](../../../services/camera/tests/test_walk.py)
used the [comparison scene](#supervised-decoder-crops) at 1536 × 432
and 7680 × 2160, 10 and 20 fps. It kept the independent sample phases,
short pass, second pass with a pause, exclusion and competing vehicle.
For this stable pair there was no injected reset, drop or drift. Six
seconds of quiet followed the four-second scene to let timing work drain.
The painted detector supplied object boxes. Moving edges on four masked
rows supplied timing without reading the marker code. Both codecs
measured **39.4 ms** against a 40 ms input, with **13 ms** estimated
uncertainty, 96 crossings in five usable bursts and three inconclusive
bursts. Each saw 35 eligible observations across two tracks. Both tracks
received crops. No packet gaps, scan gaps or batch timeouts occurred.

| Main | Delivered crops | RGB bytes delivered | Batches | Batch p50 / p95 ms | Arrival to crop p50 / p95 ms |
|---|---:|---:|---:|---:|---:|
| H.264 | 14 | 20,815,200 | 8 | 279 / 307 | 456 / 591 |
| HEVC | 8 | 11,894,400 | 6 | 468 / 653 | 653 / 927 |

Batch latency starts after the 220 ms wait. Arrival latency includes
scanning and waiting. The 750 ms batch and 80 ms alignment limits
remained in force. The p95 is the maximum for these small samples.
A shorter HEVC rehearsal delivered crops but ran out of timing evidence
under load. Prefer a nearby keyframe for timing and leave a quiet tail.
The final test also checked zeroed pixels inside the exclusion. Counting
delivered regions cannot establish a visible face, image quality or
recognition accuracy. Traffic can supply timing even if a person is missed.

**Refusals and cleanup.** Static, single-feature, repeated, gapped and
ambiguous crossings did not establish timing. Synthetic burst estimates
exercised drift and excessive uncertainty. A reset, changed configuration
or wrong dimensions failed the run. A disabled camera, invalid endpoint
pair, link, missing view attestation, impossible timing or excessive
duration failed before capture. The original uncalibrated motion and
rewind check still passed. Verified endpoint redaction, unchanged inputs,
automatic stop, SIGTERM during startup, cancellation of a prepared decoder,
released recovery slots, empty buffers and removal of the temporary
generated files. No live pause integration was exercised.

All 14 walk checks and 373 other camera tests passed in separate runs,
including disposable database and broker tests. Also passed three queue
tests, Ruff, source and wheel inspection, both Compose configurations,
a local CPU build and the isolated image smoke test. Only the synthetic
rehearsal is complete. Follow the [operator procedure](operator.md#video-only-walk)
only after separate approval. Leave the recognition pilot off.

## Front camera walk

2026-12-23 UTC, camera 0.35.3. The owner approved front-only video
timing and person tracking with a three-minute limit. The owner confirmed
no pause or required exclusions and the same upright view on Fluent
and Clear. Each temporary CPU container used a read-only filesystem,
RAM-only inputs, no swap, no core dumps and no Docker logs.

**Source error.** The initial start and an approved retry used an address
later identified as a different camera. The private input check verified
two roles on one host but did not establish the physical camera. Both
attempts ended before the walk cue. The first reported an unhealthy pair
or missing or unexpected preview. The retry accepted three main packets
and no preview frames in 1,503 ms. The stop controller discarded the final
reason. Exclude both attempts from front-camera evidence.

**Front-camera result.** The owner approved a fresh size check and
conditional walk, with the assistant monitoring and controlling the stop.
The temporary launcher pinned the corrected address in RAM, used one
hidden login and checked the two streams on the same connections intended
for the walk. Each reader opened once. After **2,435 ms**, the main
reader had accepted 21 packets and reported 7680 × 2160 and one format
reset. No preview frame had arrived. The size check stopped before
scanning or signaling the walk. Current preview dimensions, relative
timing, uncertainty, pass coverage and competing motion remain unknown.

**Separate offline evidence.** On generated video, the timing-only
test measured a 40 ms offset at 40 ms with 31 ms uncertainty. A second
loopback run checked the combined size check and walk. Synthetic
checks covered private entry, pauses, masks, Ctrl+C, delayed startup
and stalls. Ten buffer and walk lifetime tests passed. Changing only
codec parameters on the 21st synthetic packet triggered the same
[format reset](../../../services/camera/haven_camera/ingest.py) with
unchanged dimensions. The [format comparison](../../../services/camera/haven_camera/video.py)
also covers codec, pixel format, dimensions and time base. The live
counter cannot identify which field changed.

**Cleanup and decision.** All three sessions ended with zero established
TCP connections, reader or decoder processes and trial directories.
Verified temporary container removal. The local agent and face service
remained running. Frigate and HA were unchanged, with no independent
health check. No trial audio, head crops, matching, retained media,
visit or settings writes, deployment or alerts. Investigate startup
format changes offline before another separately approved
[walk](operator.md#video-only-walk). Keep the recognition pilot off.

## One-login front walk

2026-12-23 UTC, camera 0.35.4. **Offline only.** The
[front launcher](operator.md#one-login-for-the-front-camera) separates
operator preparation from a single hidden login. The walker enters no
address, stream URLs or settings. The same two connections check sizes
and run timing and tracking. There is no crop option or automatic retry.

- **Joining a stream.** In the [packet tests](../../../services/camera/tests/test_front_walk.py),
  20 dependent packets preceded a keyframe with new codec parameters.
  The previous policy reset. The walk skipped the unusable prefix and
  kept only the keyframe. A later parameter change invalidated the old
  packets. Size and time base changes also stopped startup. Diagnostics
  identified the changed fields without printing parameter data.
- **Terminal.** In the network-disabled CPU image, fake credentials and
  an unavailable source yielded no cue. With two generated loopback
  feeds substituted for the camera, the operator and walker each saw
  one cue. The readers checked 1536 × 432 and 7680 × 2160 in 1,475 ms,
  with one open per role and four leading main packets skipped. Ctrl+C
  stopped both readers. Verified container removal.
- **Timing.** The [generated moving scene](../../../services/camera/tests/test_walk.py)
  at 540 × 320 and 1080 × 640 used actual CPU detection, a 40 ms injected
  delay and no crops. The new path issued one cue, measured timing,
  tracked the person and closed both connections. The earlier manual
  command and both masked panorama tests also passed.
- **Full-size HEVC.** A separate generated panorama run used the painted
  detector and injected 20 dependent main packets before the first
  keyframe. The first fixture clock put eight before startup, so those
  counted as stale. With the fixture start corrected, the reader skipped
  all 20, counted one provisional parameter change and issued one cue.
  It covered both tracks and measured 39.4 ms of a 40 ms delay with
  13 ms uncertainty, no packet or scan gaps and no head crops.

This covers a possible explanation for the [live reset](#front-camera-walk).
That run did not identify the changed field or first keyframe. The
rehearsal involved no deployment, household input or alert. See the
[separate physical run](#live-one-login-walk).

Passed 22 walk checks across the full run and focused reruns, 373 other
camera tests and three queue tests. Verified Ruff, source and wheel
contents, both Compose configurations and the isolated CPU image smoke
test. The CPU image is built locally. The Coral image was not rebuilt.

## Live one-login walk

2026-12-23 UTC, camera 0.35.4. The owner approved one
[front-only session](operator.md#one-login-for-the-front-camera) for
video timing and person tracking, up to three minutes. The assistant
monitored the stop. The owner confirmed two passes past a stationary
vehicle and no moving traffic.

**Startup and tracking passed.** Fluent at 1536 × 432 and Clear at
7680 × 2160 were ready in 2,311 ms. The main reader skipped 19 packets
before the first keyframe and counted one provisional parameter change.
Each feed opened once. No reset occurred. This is consistent with the
[rehearsal](#one-login-front-walk). The cause of the earlier reset
cannot be established retrospectively.

| Pass | Activity samples | Person-matched frames | Longest consecutive run |
|---|---:|---:|---:|
| Across | 240 | 16 | 5 |
| Return with pause | 277 | 56 | 46 |

The two activity windows corresponded to the two passes. Across 72
matched frames the mean from preview arrival to decision was 71.7 ms.
This excludes upstream camera delay. Nine tentative person starts and
eight eligible tracks do not count distinct people. The 100 vehicle
associations are compatible with repeated views of a parked vehicle.
Moving traffic, continuous tracking and recall remain unverified.

**Relative timing unresolved.** All 19 timing attempts timed out under
the [750 ms limit](../../../services/camera/haven_camera/walk.py). No
bursts yielded an offset or uncertainty. No work remained pending.
The 0.35.4 [summary](../../../services/camera/haven_camera/walk_timing.py)
used the generic reason `motion` for too few estimates, even after
timeouts. [CAM-23d](#fluent-tracking-check) separates those outcomes.
The incomplete exit concerns timing. There was no reader
failure. See the [offline comparison](#front-stream-comparison) before
considering another live request.

**Health and cleanup.** All 28 reports were healthy over 140 seconds.
There were 602 scans, five stale preview samples and no reported scan
or packet gaps. The ring counted 2,772 jitter events under the reviewed
75 ms allowance. These checks cannot exclude all loss. Combined CPU
time was 217.9 s. Parent and largest child peak RSS were 256 and 252 MiB
respectively. These peaks need not coincide.

The reader exited and the disposable container, its processes, private
network namespace and RAM inputs were removed. The local agent and face
service remained running. Frigate and HA were left unchanged and were
not independently health-checked. No trial audio, head crops, identity
matching, saved media, visit or settings writes, deployment or alerts.
Leave recognition off. Any further live access requires separate approval.

## Front stream comparison

2026-12-23 UTC. [Repeat the offline comparison](../../../services/camera/README.md#compare-front-camera-sources-offline)
with the pinned CPU object detector. **Prioritize tracking with competing
motion.** Both preview sources lost most opportunities on the return
when a bicycle moved. No cross-stream timing enters that result.
See [stream choices](design.md#choosing-a-stream-for-the-front-camera)
for the separate question of assigning a native crop to a track.

### Tracking on one input

The [script](../../../services/camera/tests/stream_choice.py) draws
four seconds of video with two levels of static texture and compression.
It compares H.264 at 1536 × 432 and 10 fps with HEVC at 7680 × 2160 and
20 fps. Each HEVC preview is a 1536 × 432 copy of every other decoded
picture. Both sources use the same drawing times, mask, motion focus,
scanner and tracker. The bicycle stays parked on the first pass. For
the return, the control freezes the bicycle side of the decoded preview
while preserving the walker pixels. The walker pauses near the end.

Counts are samples with a reliable person segment eligible for face
selection. Each counted box contained the drawn torso center. These
counts exclude tentative starts, weak associations and skipped repeats.
They differ from the walk's person-matched frame count. No face
detection, matching or gallery was involved.

| Preview source | First pass, 15 visible samples | Return parked, 18 visible | Return moving, 18 visible |
|---|---:|---:|---:|
| H.264 at 1.66 Mbit/s | 14 | 13 | 2 |
| From HEVC at 6.14 Mbit/s | 14 | 12 | 2 |
| H.264 at 2.07 Mbit/s | 14 | 13 | 2 |
| From HEVC at 14.92 Mbit/s | 14 | 13 | 2 |

With competition both eligible return samples came during the pause,
at 3.7 and 3.8 s. Neither main keyframe (0 and 2 s) showed the walker.
This illustrates the risk of checking only keyframes. The
[Fluent trace](#fluent-focus-trace) isolates the first loss. This short
synthetic scene cannot predict traffic performance or explain the
[physical passes](#live-one-login-walk).

**Preparation cost.** One unpaced CPU run with Python 3.10.12 and PyAV
16.1.0. Decode, resize, mask and pack 40 previews. Times exclude fixture
generation, scanning and interprocess transfer.

| Source | One thread, wall / CPU seconds | Two frame threads, wall / CPU seconds |
|---|---:|---:|
| H.264, both runs | 0.072–0.075 / 0.072–0.075 | Unmeasured |
| HEVC, 6.14 Mbit/s | 3.29 / 3.35 | 2.50 / 3.96 |
| HEVC, 14.92 Mbit/s | 3.88 / 3.94 | 3.21 / 5.01 |

Separate scan and tracker p95 times were 60–62 ms on H.264 and
86–89 ms on HEVC-derived previews. The test submits every preview
with a synthetic clock. It cannot measure queue loss, decoder lag, mask
edges after resampling, native picture lifetime or sustained service
capacity. Even two threads leave little room to process everything
serially. Check a bounded pipeline under load before choosing Clear
for continuous tracking.

### Fluent focus trace

CAM-23a, 2026-12-23 UTC. **The scanner misses the returning walker at
2.1 s when the close view goes to the bicycle.** It still sees
motion and scans the whole scene. At that scale the person scores
0.363 or 0.368 across the two textures, below the 0.50 filter. The
original [focus policy](../../../services/camera/haven_camera/motion.py) alternates
between two peaks. Its first crop covers columns 0–539, missing the
torso at x = 924.6. With the bicycle parked the crop covers 642–1181.
The same walker scores 0.861 or 0.915 and starts a track.

[Repeat the trace](../../../services/camera/README.md#compare-front-camera-sources-offline)
with the pinned CPU SSD. Both textures reproduced the original eligible
indices, 3–16 outbound, 22–34 on the parked return and 37–38 on the
competing return. All 40 Fluent packets matched the original byte for
byte. The no-pause variant kept packets 0–32 identical and removed the
walker at 3.3 s after 12 moving return samples. One motion window
opened at 0.2 s and spanned both passes in each run. Each scan during
a pass used one full and one close view. The counts below apply to
each texture separately.

| Pass and bicycle | Visible | Scans | Close views on walker | Scanned misses | Detected frames | Starts | Weak | Confirmed | Breaks | Eligible |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Outbound, parked in all runs | 15 | 15 | 15 | 0 | 15 | 1 | 0 | 14 | 0 | 14 |
| Return with pause, parked | 18 | 14 | 14 | 0 | 14 | 1 | 0 | 13 | 0 | 13 |
| Return with pause, moving | 18 | 18 | 9 | 8 | 10 | 2 | 2 | 6 | 5 | 2 |
| Return without pause, parked | 12 | 12 | 12 | 0 | 12 | 1 | 0 | 11 | 0 | 11 |
| Return without pause, moving | 12 | 12 | 6 | 5 | 7 | 1 | 2 | 4 | 4 | 0 |

Pass boundaries come from the drawing. A missed pass has zero reliable
person matches, including when no track starts. All 16 passes across
eight runs had a match. The parked pause skipped four exact repeats.
Each close view covering the torso detected the walker. Before merging,
the full view cleared 0.50 on one return frame with the bicycle moving
and two with it parked in either variant. Overlapping hits count once
after merging.

**Why confirmed frames outnumber eligible views.** A confirmed frame
has a reliable `match`, as in the [service](../../../services/camera/haven_camera/shadow.py).
A break counts a tracked segment lost while the person is still visible,
including a tentative start. Eligibility requires a second reliable
observation in the same [segment](../../../services/camera/README.md#tracker-v1).

- With competing motion, only samples 22, 24, 26, 28, 30 and 32 get
  a close look at the moving walker. Sample 22 starts a track and 23
  misses it. At 24 the overlap is about 0.29, below the reliable 0.35.
  At 25 the full view scores 0.512–0.523, below the strong 0.60.
  Both associations are weak.
- Samples 26, 28, 30 and 32 are reliable matches on the same track.
  Each begins a new segment after a weak association or miss. None
  yields an eligible view. During the pause the crop reaches the walker
  at 36 and a new track yields eligible views at 37 and 38.

See the [second look comparison](#fluent-second-look) for the change.
In this baseline, scan and track p95 was 60.2–61.3 ms per
run across 40 unpaced previews, excluding decoding and trace assembly.
This measures generated Fluent only. No detector, tracker or threshold
changed. No face inference, device trial or service rollout ran.

### Fluent second look

CAM-23b, 2026-12-23 UTC, camera 0.35.5. **The moving walker now has
two pairs of consecutive reliable matches on both textures**, before
the pause and on the uninterrupted return. The [scanner](../../../services/camera/haven_camera/detection.py)
still scans the whole scene first. When two peaks compete and the crop
adds a detection absent from the overview, the [motion window](../../../services/camera/haven_camera/motion.py)
follows the nearer peak on the next preview, then switches. A box is
new if no overview box of its class overlaps it at IoU ≥ 0.5.
No score, association or identity threshold changed.

[Repeat the comparison](../../../services/camera/README.md#compare-front-camera-sources-offline)
with the checksum-pinned CPU SSD. All eight original traces reproduced
CAM-23a observations apart from elapsed times. Scan reasons, call counts
and overview scores matched across policies. The parked controls were
unchanged. For each texture the outbound walker kept 14 eligible samples
of 15, the parked return 13 of 18 or 11 of 12 without the pause.

**Competing return, original → second look.** First confirmation uses
the observation clock from appearance. The longest run counts adjacent
`match` results on one track and segment, excluding tentative starts.
Breaks count lost segments while visible, including tentative segments.
The first row covers the moving part of the second row as well as the
entire return in the no-pause case.

| Subject | Scanned | Misses | Confirmed | Eligible | Longest | Breaks | First ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Moving walker | 12 | 5 → 5 | 4 → 5 | 0 → 3 | 1 → 2 | 4 → 2 | 500 → 300 |
| Walker including pause | 18 | 8 → 8 | 6 → 7 | 2 → 5 | 2 → 2 | 5 → 3 | 500 → 300 |
| Bicycle from motion onset | 19 | 6 → 6 | 12 → 12 | — | 7 → 7 | 6 → 3 | 200 → 100 |

The first crop still goes to the bicycle. The walker starts at sample 23
and confirms at 24. A weak association at 25 breaks continuity.
Samples 27–28 share a segment and 31–32 share another on the same
track. Each pair supplies one eligible observation. The pause still
costs a track change at 36, followed by eligible views at 37–38.
The small bicycle was invisible to the detector while parked, including
all four parked controls. Both policies confirmed all 16 walker passes
and all four moving bicycles.

**Other subjects.** Six separate two-second H.264 scenes used the same
masked 1536 × 432 preview at 10 fps. Walker heights of 150–228 pixels
simulate distance, with horizontal steps of 10–24 pixels in both
directions. The two dimmer scenes scale RGB to 62% and 78%. These
drawings do not measure physical range or infrared performance.
Repeating every crop hit initially cost one extra miss in the two-person
scene. Requiring a detection absent from the overview restored both
walkers' counts. The final two scenes were held out from that choice.

| Scene and subject | Scanned | Misses | Confirmed | Longest | Breaks | First ms |
|---|---:|---:|---:|---:|---:|---:|
| Two walkers, east | 16 | 0 | 15 | 15 | 0 | 100 |
| Two walkers, west | 16 | 3 | 11 | 3 | 4 | 100 |
| Dim, smaller walker | 16 | 0 | 12 | 5 | 3 | 100 → 200 |
| Dim, bicycle | 16 | 8 → 5 | 7 → 10 | 1 → 2 | 8 → 5 | 200 → 100 |
| Parked car | 19 | 0 | 18 | 18 | 0 | 200 |
| Walker beside car | 16 | 5 | 8 | 7 | 2 | 600 |
| Cat beside bicycle | 16 | 8 | 7 | 1 → 2 | 8 → 4 | 200 → 100 |
| Bicycle beside cat | 16 | 8 | 7 | 1 → 2 | 7 → 3 | 300 |
| Reverse, walker | 16 | 0 | 14 → 13 | 9 | 1 → 2 | 100 |
| Reverse, bicycle | 16 | 8 → 5 | 7 → 10 | 1 → 2 | 8 → 5 | 200 → 100 |
| Dusk, cat | 16 | 8 → 5 | 7 → 10 | 1 → 2 | 8 → 5 | 200 → 100 |
| Dusk, walker | 16 | 0 | 14 | 9 | 1 | 100 |

Single numbers held for both policies. Both confirmed all 12 subjects.
The reverse walker lost one reliable match and two eligible views
despite detection on every frame. The car had one skipped repeat.

**Totals and cost.** The [scorer](../../../services/camera/tests/focus_comparison.py)
matches same-class detections to drawn silhouettes one-to-one in score
order at IoU ≥ 0.5. Across 756 labeled subject samples, 35 were skipped.
Misses on 721 scanned samples fell from 316 to 307. Person misses held
at 34 of 328, vehicle misses fell from 266 to 260 of 361 and animal
misses from 16 to 13 of 32. Neither run produced a false positive,
false start or transfer of a track between subjects. Segment breaks
fell from 92 to 56. Both had 35 track starts and three changes of ID
for the same visible subject, two on paused returns and one beside
the car.

Each policy used 796 SSD calls over the same 440 previews, at most
two per scan with four CPU threads and a shared 400 ms deadline.
The final run reproduced all counts after capping the second look at
the motion window's end. Total scan and track CPU time was 95.39 s
with alternation and 95.69 s with the change. Per-case p95 elapsed
time ranged from 59.3–62.2 ms and 59.3–61.4 ms respectively. These
unpaced runs exclude decoding, generation and scoring. They do not establish
live throughput or service latency. Synthetic only. No USB, live
camera, face service, deployment or notifications.

### Fluent visits

CAM-23c, 2026-12-23 UTC, camera 0.35.5. **One preview reader produced
one anonymous visit across two bursts of activity.** The
[loopback checks](../../../services/camera/README.md#fluent-visits-on-loopback)
ran the shadow supervisor, decoder children, pinned CPU SSD and SQL
writer against disposable PostgreSQL 15. The [publisher](../../../services/camera/tests/test_rtsp.py)
split large H.264 units into RTP fragments to carry the original
1536 × 432 drawings without re-encoding. No detections were injected.

**Measured paths.** The [visit tests](../../../services/camera/tests/test_fluent_visit.py)
used the competing return at texture 6 followed by three empty seconds
and the cat and bicycle scene. The first burst entered the path, crossed
the gate and exited. On the return, the two reliable pairs on opposite
sides of the gate stayed separate. No reverse crossing was inferred.
The cat joined the settling visit. A second settling interval ended in
quiet closure. There was one opening and one closure.

These are individual paced runs with the same encoded scenes. The
tests compare each path point against the bottom center and time of
a reliable tracker measurement relative to its first saved sighting.
The 8 fps mixed run stored 48 points on seven tracks alongside 23 selected
object observations. Several tracks can represent the same subject.

| Preview rate and selection | Scans | Mean scan ms | Overwritten | Person / animal / vehicle matches | Saved points |
|---|---:|---:|---:|---:|---:|
| 10 fps, all three | 58 | 101 | 4 | 18 / 7 / 19 | 44 |
| 8 fps, all three | 61 | 98 | 0 | 21 / 7 / 20 | 48 |
| 8 fps, person with gate masked | 61 | 99 | 0 | 22 / 0 / 0 | 20 |
| 8 fps, animal | 61 | 101 | 0 | 0 / 9 / 0 | 9 |

All four runs had zero inference gaps. At 10 fps, the reader sometimes
replaced pending previews while analysis was busy. This can change
which matches survive and where a new track starts. The repeat test
paces these scenes at 8 fps for CPU headroom. The configured ceiling
remains 10 fps. These short runs do not establish sustained capacity.
Check both counters in the [capacity trial](../../camera-integration.md#cam-24).
History queries returned only the selected classes. The masked run
omitted two measurements inside the exclusion and broke the path across it
without recording a crossing.

**Lifecycle and isolation.** At 10 fps the vehicle-only run kept the
parked car and excluded the walker. A four-second test limit linked
the continuation to the first visit with the same track and a new path
anchor. A concurrent supervisor could not acquire the writer. Restart
closed the interrupted visit as history and started a separate run.
Pausing through private setup withdrew paths, stopped the reader and
retired the writer. Restarting from the original seed kept it paused.
The [interruption test](../../../services/camera/tests/test_rtsp_visit.py)
repeated one Fluent keyframe at 5 fps. Two forced inference timeouts
made one tracker gap and a new path segment. A subsequent stall made
a reader gap and closed that visit. Reconnection started a new epoch,
track and visit while the peer kept updating its original visit.

With zero pre-roll, only the preview endpoint was looked up. No main
reader, ring, timing probe, alignment, recovery, HA input or external
trigger was required. The camera reported running while the disconnected
broker left overall health degraded. Shadow history carried no delivery
authority. The media volume contained no files and the evidence and face
tables stayed empty. Synthetic only. No USB, household input, face service,
deployment or real notifications.

### Fluent tracking check

CAM-23d, 2026-12-23 UTC, camera 0.35.6. **One Fluent connection and
one cue covered two generated passes without Clear.** The
[front tests](../../../services/camera/tests/test_front_walk.py) used
the [competing return](#fluent-focus-trace) at texture 6, split at
the return keyframe with ten quiet seconds inserted. The 1536 × 432
H.264 publisher ran at 8 fps for CPU headroom. The pinned SSD made
42 scans with 81 detector calls during 19 seconds of observation.

| Activity window | Person-matched frames | Longest consecutive run |
|---|---:|---:|
| Across | 14 | 14 |
| Return with moving bicycle and a pause | 7 | 2 |

Both windows had person matches. The run counted three eligible tracks
and 12 vehicle matches. Track starts and repeated vehicle
observations cannot identify distinct subjects. An uninterrupted window
that spanned three reporting segments counted once in a separate test.
The short return run still shows breaks in coverage.

**Loss accounting.** The reader replaced a pending preview while checking
startup. There were zero further replacements and zero scan gaps in this
run. Stalling the first scan through the 400 ms deadline produced one
scan gap and additional preview overwrites. The cue waited for a
successful scan. A run with no successful scan gave no cue.

**Isolation and stop.** The [launcher](operator.md#one-login-for-the-front-camera)
requires an explicit mode. Fluent created and resolved only the `sub`
secret and removed the temporary file before reading. A sampled point
inside the exclusion was black on every preview before analysis.
No ring, rewind, timing or crop probe ran. A wrong size or changed
configuration prevented the cue. Closing the login socket cancelled
the session. Dropping the publisher stopped the reader without retry.
The peer closed, reader tasks finished and pending buffers emptied.
Reports contained only aggregates. A separate process rehearsal used
fake hidden inputs and a substituted loopback feed. Timed completion
and SIGINT each produced one cue and one STOP per walker session.

**Paired regression.** The [walk tests](../../../services/camera/tests/test_walk.py)
measured the injected 40 ms offset on the small CPU pair. Both generated
panoramas with painted detections returned 39.4 ms. A forced timing
timeout and a completed inconclusive sample counted separately. With
too few estimates, the timeout took precedence over `motion`. A reset
still invalidated timing. No change to the 750 ms timing budget.

All 32 [walk checks](../../../services/camera/README.md#video-only-walk-diagnostic)
and 28 further motion, RTSP and ingest tests passed. Repeated 24 checks
from the unpacked wheel. Physical tracking under traffic, relative
timing and sustained capacity remain unverified. No live walk, USB,
face service, saved media, visit writes, deployment or alerts.

### Location and time

- Two simulated edges moved at 200 preview pixels/s. The walk estimator
  returned 40 ± 12 ms for a 40 ms delay. Moving the main features eight
  preview pixels ahead returned **0 ± 12 ms** with the same delay. A
  consistent estimate can hide a geometry error. This does not establish
  a physical shift.
- Two 32-pixel person boxes centered at 600 and 648 had disjoint padded
  regions. The [alignment check](../../../services/camera/haven_camera/faces.py)
  accepted 70 ms separation plus 5 ms uncertainty per input. A 70-pixel
  native marker starting at the first center passed the first
  [owner check](../../../services/camera/haven_camera/face_views.py).
  After 21 preview pixels of travel it passed neither. After 48 it
  passed only the second. These are geometry counterexamples with no
  identity decision. Timing and padding alone cannot prove ownership.

### Timing probe cost

The [walk](../../../services/camera/haven_camera/walk.py) applies the
pilot's 750 ms batch limit to a separate diagnostic. Each attempt
starts a cold child, replays from a keyframe and recovers four masked
rows from each of three pictures. The [child](../../../services/camera/haven_camera/unpack.py)
converts each selected picture to full RGB before masking and slicing.
The paired selector can prepare a child during its 220 ms wait and
choose one initial picture. Its batch must also allow for matching
and writer contention. **A diagnostic timeout leaves the delay between
feeds unknown.** It cannot predict whether the face batch would have
succeeded.

Generated HEVC used closed two-second groups, no B-frames and timestamp
perturbations from −8 to +6 ms with no reported gap. Median packet
sizes were 17,891 and 39,880 bytes, maxima 1,017,316 and 1,883,960.
These are stress cases. The live group length and packet sizes were
not established. Eight starts spaced 250 ms apart in the first group
required 5 to 40 packets. Empty preview features deliberately prevent
any offset estimate. Timed-out requests were rerun individually under
the supervisor's 10 s watchdog to measure completion.

| HEVC | Timed out at 750 ms | Completed attempts including reruns | Local decode of 5 / 25 / 40 packets | Three conversions, masks and row copies |
|---|---:|---:|---:|---:|
| 6.14 Mbit/s | 7 of 8 | 670–1,522 ms | 206 / 747 / 1,235 ms | 32 ms |
| 14.92 Mbit/s | 8 of 8 | 770–1,885 ms | 326 / 1,027 / 1,598 ms | 31–32 ms |

An empty child took 225–232 ms to acknowledge startup. The local
stage measurements exclude pipes and process management. They do
not sum to the supervised times. Replay length mattered far more than
copying strips. All recovery slots cleared. Four unhandled
`BrokenPipeError` future warnings appeared during the heavier run.
See [decoder shutdown](#decoder-shutdown) for the separate pipe fix.
This reproduces the timeout symptom without identifying the
cause of the 19 physical timeouts.

**Deadline decision.** Keep the existing face batch bounded. The 220 ms
wait and 750 ms budget already total 970 ms before counting the first
sample's prior age. The selector can use fresher observations and still
checks the 1,000 ms preview age, stream epochs and active segment.
There is no demonstrated need for a 750 ms limit on retrospective
calibration. Skip it for tracking. If calibration is needed, bound its
work separately by retention, the session stop and decoder capacity,
and report timeouts separately from inconclusive motion. Never convert
a longer processing budget into a wider alignment tolerance.

### Decoder shutdown

CAM-24a, 2026-12-23 UTC, camera 0.35.7. Generated video only on
Linux, Python 3.10.12 and PyAV 16.1.0. Enabled asyncio debug checks
and resource warnings. Two different failures could leave a passing
test with an error on stderr.

- **Blocked write.** The ordinary [comparison](../../../services/camera/tests/stream_choice.py)
  did not reliably reproduce the earlier warning. For the heavier
  HEVC burst, a one-second delay before the first child read input
  left its first packet queued at 750 ms. Before the fix this produced
  an unobserved `BrokenPipeError` on the stdin close future. Cancelling
  `drain()` had left the transport flushing bytes as the child died.
  The same delayed run finished cleanly after the fix. Both ordinary
  runs timed out on 7 of 8 lighter and 8 of 8 heavier probes. All
  retries finished and the slots cleared. The eligible frame indices,
  [timing limit](#timing-probe-cost) and alignment checks stayed the same.
- **File end.** With the worker from before CAM-22b (`682e1dd^`),
  four of 12 repetitions of the [one-frame scan](../../../services/camera/tests/test_detection.py)
  warned about an unclosed subprocess transport. The existing CAM-22b
  protection passed 30 repeats and the revised worker passed 12.
  A second cancellation during cleanup could still release the slot
  early in 0.35.6. The [recovery test](../../../services/camera/tests/test_recovery.py)
  holds cleanup open to check this race directly.

The [worker](../../../services/camera/haven_camera/worker.py) finishes
startup before handling cancellation, discards pending input and waits
for the child and both pipes before releasing admission. The
[ingest](../../../services/camera/tests/test_ingest.py) and recovery
checks cover stop at EOF, blocked reads, a blocked 2 MiB write, a
peer closing early, startup, timeout, reset and slot reuse. A failed
write remains visible on an otherwise successful exchange. Cleanup
preserves an existing consumer error. Timeout retained the compressed
ring for retry. Reset and stop cleared its bytes.

In a separate 64-cycle stress run, partial output, blocked input,
peer exit and startup cancellation left seven open file descriptors
and one test task, the same as at entry, with no loop errors or
resource warnings. These checks do not establish sustained capacity
or the cause of physical timing failures. No live inputs or deployment.

### Delayed replay check

2026-12-23 UTC, source `744f7ef`. Tested the [packet index](../../../services/camera/haven_camera/ring.py)
with the synthetic [ring helpers](../../../services/camera/tests/test_ring.py).
Push 41 ten-byte samples at 100 ms intervals from 0 through 4,000 ms,
keyframes every 2 s, six seconds of retention. At 4,000 ms look up the
packet at 1,000 ms and ask for its one-millisecond interval.

| Byte cap | Timing | Indexed decode plan | Eligible as live |
|---|---|---|---|
| 1,024 | Synthetic calibration | 11 packets back to the first keyframe | No |
| 1,024 | Unknown | Same plan in the main clock. Paired lookup refused. | No |
| 260 | Either | None. Byte pressure evicted the group. | No |

Reset cleared every plan. Fourteen ring, mask and input buffer tests
also passed. This checks packet availability only. No video decoding,
recognition, USB or live input. The [live selector](../../../services/camera/haven_camera/faces.py)
checks freshness and current segments. The [writer](../../../services/camera/haven_camera/visit_tracks.py)
also requires an active member and uses a [default two-second reorder window](../../../services/camera/haven_camera/visits.py).
Raising a diagnostic timeout alone cannot provide [delayed analysis](../../camera-integration.md#cam-25).

### Clear activity windows

CAM-24b, 2026-12-23 UTC, camera 0.35.8. The [generated tests](../../../services/camera/tests/test_clear_replay.py)
extend the [packet check](#delayed-replay-check) through the supervised
decoder. CPU only, Python 3.10.12 and PyAV 16.1.0. The fixture pairs
256 × 72 H.264 preview video with 512 × 144 H.264 or HEVC panoramas.
Both main encoders use two B-frames and closed groups every two seconds.
The test checks the gray frame number, moving marker and both excluded
edges on the recovered pixels.

- At 10 fps the six-second ring held 41 packets at 4,000 ms.
  Motion covered 1,000 through 1,400 ms, end exclusive. Adding 300 ms
  before and after plus 200 ms for skew on each side requested
  [500, 1,900) ms. Both codecs decoded from the keyframe at zero
  and returned 14 ordered pictures, including all four moving frames.
  With 15 ms arrival jitter, the shared fixture clock gave frames
  5–18. Removing that clock and leaving timing unknown gave 3–16
  because packet reordering shifted the mapped times by 200 ms.
  Paired lookup refused the uncalibrated pair. In a separate paced
  run with one reader per role, both reads started 3,001 ms after
  the trigger and recovered the same 14 shared-clock samples. The
  preview had expired for live use.
- Dropping the eleventh packet lost [1,000, 2,000) ms. Age or byte
  eviction instead lost [500, 2,000) ms. Both recovered the next
  four pictures through 2,400 ms. The byte cap included each codec's
  actual parameters and payload for the last 21 packets. Eviction in
  the last callback invalidated the entire chunk. A reset of either
  reader, changed session or edited mask also invalidated work.
- Touching padded visits split at 1,900 ms without a repeated picture.
  A one-millisecond overlap refused both windows. An off-cadence
  start used the picture covering that instant only if it did not
  cross a prior visit or reset. Duplicate presentation times failed.
- A simulated ongoing interval drained four two-second chunks before
  closure and two more chunks at the end. All 103 pictures in
  [500, 10,800) ms arrived once, even as the first keyframe expired.
  A 125 ms picture covered the first 25 ms of the next chunk.
  A busy slot reported a gap. A simulated hour of unserved work
  collapsed to one late gap and three bounded reads of the remaining
  six seconds.

The [library](../../../services/camera/haven_camera/clear_replay.py)
uses the existing masked picture sink. These margins are fixture
choices. They cannot establish physical skew or identify a subject
across feeds. No native-size capacity result, tracking in replay,
recognition, visit publication, live input or deployment.

### Independent Clear tracks

CAM-24c, 2026-12-23 UTC, camera 0.35.9. **Keep 10 fps as the offline
reference.** At 5 fps the CPU detector and tracker could no longer
confirm the returning person in either generated sequence. Even at
10 fps the return had gaps and replay took longer than the input.

**Ownership and bounds.** The [generated tests](../../../services/camera/tests/test_clear_tracks.py)
use the same clock, masks and reordered H.264 and HEVC groups as the
[interval checks](#clear-activity-windows). A fixture detector reads
two moving markers from the 256 × 72 masked copy. The markers exchange
sides across the seam. Their native crops carry different gray levels
and a frame number from the 512 × 144 picture.

- Each codec returned 14 ordered updates with two distinct track keys.
  The first picture established the tracks. Each key supplied 11
  native views, starting at 600 ms and ending at 1,800 ms. The two
  overlapping pictures at 1,100 and 1,200 ms supplied no views.
  Every delivered marker and number agreed with its track and original
  packet, including when sequence numbers went backwards.
- Separate checks covered masking before resize, the preview edge and
  a native crop spanning an exclusion, a crop across the seam, a weak
  bystander, a segment break, non-people and the four-region cap.
  Wrong image IDs, sizes, boxes and short reads failed closed.
  Expiry, a changed session during transfer, a reset, a mask edit,
  a scan timeout, cancellation and dropped packets ended tracking.
- Six incremental reads delivered 103 samples and 102 crops from
  one uninterrupted scripted subject. Prior heads were released before
  the next crop. History stayed within 32 sightings. The child waits
  on one sampled picture at a time. The consumer must bound any views
  it chooses to retain.

**Full-size CPU comparison.** Run the [Linux comparison](../../../services/camera/README.md#independent-clear-tracks)
with PyAV 16.1.0 and the checksum-pinned ONNX SSD. For each texture,
replay identical HEVC packets at both rates. The [drawings](../../../services/camera/tests/clear_comparison.py)
use the moving bicycle and two uninterrupted passes from CAM-23.
A generated Fluent trigger at 200 ms starts a padded [0, 4,000) ms
interval in a simulated 30 s ring. Each two-second chunk starts at a
keyframe. Two supervised decodes covered all 80 pictures at 20 fps.
Whole-scene scans and motion focus ran on masked 1536 × 432 copies.
Score one-to-one at IoU ≥ 0.5 against the drawing extents.

| Texture / CRF | Samples/s | Calls | Outbound views / visible | Return views / visible | Wall s | Parent CPU s | Decoder CPU s | Decoder peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 / 32 | 10 | 77 | 14 / 15 | 3 / 12 | 9.65 | 10.49 | 6.90 | 259.1 |
| 6 / 32 | 5 | 39 | 5 / 8 | 0 / 6 | 6.45 | 5.34 | 5.02 | 259.1 |
| 8 / 29 | 10 | 77 | 14 / 15 | 3 / 12 | 10.25 | 10.82 | 7.39 | 259.8 |
| 8 / 29 | 5 | 39 | 5 / 8 | 0 / 6 | 7.05 | 5.38 | 5.61 | 259.4 |

At 10 fps both runs confirmed the outbound person after 100 ms and
the return after 300 ms of source time. Five confirmed return matches
included two segment breaks. Only the samples at 2,400, 2,800 and
3,200 ms qualified for crops. The longest consecutive return run was
two matches. At 5 fps the first pass needed 400 ms to confirm and the
second had two detections but no confirmation. No extra person boxes
or track switches were observed. This is a small drawing comparison.
The crossing detector above does not establish SSD accuracy in crowds.

Times exclude video generation and model loading. Decoder CPU includes
startup, decode, masking, resize and transfer. Peak is the larger
Linux `VmHWM` observed in the two decoder children during callbacks,
excluding the fixture generator. Each preview was 1,990,656 bytes.
The largest single crop was 829,080 bytes. The worker kept the native
panorama private throughout. These runs were unpaced, without live
contention. Sustained capacity, physical coverage and recognition
remain unverified. No matcher calls, visit writes, real inputs,
deployment or alerts.

### Distant objects

CAM-24d, 2026-12-23 UTC, camera 0.35.10. **Tight framing recovered
three tracks.** The pinned CPU SSD supported likely bicycle and likely
car. Keep the cat drawing at **animal**. A same-area crop from the
Clear preview found the same broad classes but called the cat a bird
on three frames. These drawings establish neither a general advantage
for native resolution nor household accuracy.

Run the [offline comparison](../../../services/camera/README.md#distant-animals-and-vehicles)
with the checksum-pinned ONNX SSD. Each of ten independent 1.4 s
[sequences](../../../services/camera/tests/detail_comparison.py) used
generated H.264 Fluent at 1536 × 432 and 10 fps, HEVC Clear at
7680 × 2160 and 20 fps, and 10 Clear samples/s. Both runs decoded
the same packets and masked native pixels before resizing. A target was
visible from 200 to 1,100 ms inclusive, ten samples per unmasked
object. Score the broad class against the drawing at IoU ≥ 0.5,
once per sample. A skip means zero calls on that sample. Even a
successful trigger can lead to zero detections.

| Drawing and native height | Ordinary Fluent trigger | Persistent trigger | Extra Clear calls | Hits / scanned misses / skips with search | Final supported detail |
|---|---:|---:|---:|---:|---|
| Cat 192 px | 200 ms | 300 ms | 4 | 4 / 6 / 0 | Animal |
| Cat 160 px | 200 ms | 300 ms | 4 | 0 / 10 / 0 | None |
| Cat 96 px | None | 300 ms | 4 | 0 / 5 / 5 | None |
| Bicycle 128 px | None | 300 ms | 4 | 4 / 1 / 5 | Likely bicycle |
| Bicycle 64 px | None | None | 0 | 0 / 1 / 9 | None |
| Car 112 px | 200 ms | 300 ms | 4 | 4 / 6 / 0 | Likely car |
| Stationary bicycle 64 px | None | None | 0 | 0 / 0 / 10 | None |
| Masked cat 128 px | None | None | 0 | Excluded | None |
| Moving square 128 px | 200 ms | 300 ms | 4 | No object | None |
| Moving square 72 px | None | 300 ms | 4 | No object | None |

**Trigger limits.** Ordinary Fluent motion or a classification could
start replay. A separate instance of the [finer motion check](design.md#choosing-a-stream-for-the-front-camera)
added three triggers, one useful bicycle, one missed cat and one extra
false trigger. Both moving squares spent a burst. No extra object
boxes or head crops occurred. The two 64 px bicycles escaped both
motion checks and the Fluent periodic scan. Without some other event
they would never reach Clear. The table includes forced windows for
both and the masked control. No box, type or name crossed streams.

**Where the gain came from.** A 128 px bicycle spans only five pixels
vertically when the 7,680 px width fits a 300 px input. In a 512 px
square it spans 75. The ordinary preview policy uses a whole view
and motion focus. The two native panorama controls force a scan on
every sample, either whole or in two overlapping full-height tiles.
For the crop control, take the same selected area on the same Clear
picture after resizing to 1536 × 432, rounding edges to preview
pixels. Its 28 calls alone matched the 12 broad hits. All four car
and four bicycle hits agreed on type at both resolutions. Native
cat hits included three cat labels and one suppressed conflict.
The lower-resolution crop had three bird labels and one suppressed
conflict. Each native track had a start and three reliable matches.
The [segment rule](design.md#choosing-a-stream-for-the-front-camera)
withheld a species despite four strong broad detections.

| Path across all ten scenes | Calls | Hits / scanned misses / skips | Wall s |
|---|---:|---:|---:|
| Fluent scanner | 104 | 0 / 34 / 36 | 3.97 |
| Whole native image | 140 | 0 / 70 / 0 | 17.89 |
| Two native tiles | 280 | 0 / 70 / 0 | 26.66 |
| Selected areas on Clear preview alone | 28 | 12 / 8 / 50 | 0.87 |
| Supervised Clear replay with preview scans | 110 | 0 / 33 / 37 | 27.68 |
| Same replay plus native searches | 138 | 12 / 29 / 29 | 29.16 |

**Cost.** Compare wall times within each method. The first four
rows time scanning on prepared images, excluding decode. The finer
Fluent gate added 0.77 s across 140 samples. The last two include
decoder startup, masking, transfer, scanning and tracking. Parent
CPU went from 17.15 to 22.08 s and decoder CPU from 22.48 to
22.56 s. Each four-call burst transferred 3 MiB, 21 MiB total.
Generation and model loading are excluded. These unpaced trials
already exceeded the 14 s input duration. See the [paced tests](#paced-replay-capacity)
for the cost of the extra triggers and searches under load.

**Mixed scene.** The installed wheel repeated all ten Fluent trigger
and Clear search outcomes. On the [moving walker and bicycle](#independent-clear-tracks)
at texture 6, CRF 32 and 10 fps, enabling search added seven calls
and 5.25 MiB. Both runs returned the same 14 outbound and three
return head crops by subject and timestamp, with no extra person.

The [generated exchange and recorded outputs](../../../services/camera/tests/test_clear_detail.py)
also check both codecs, exclusions, class and score filters, conflicting
overlaps, the four-call limit, lost segments, truncated history, quiet
people, timeout and session reset. Non-person tracks had no identity
keys. Even a person label from the extra search cannot request a face.
No live input, USB, face service, visit writes, rollout or alerts.

### Paced replay capacity

CAM-24e, 2026-12-23 UTC, camera 0.35.10. **Keep Fluent. Rework
replay before CAM-25.** One camera confirmed both directions promptly,
but the 28 s ring lost a required keyframe during sustained motion.
Only 12 of 24 s on HEVC and 18 of 24 s on H.264 passed chunk validation.
Neither interval was complete. Three synchronized cameras missed
moving returns even on Fluent alone. Defer expansion.

**Method.** The [paced comparison](../../../services/camera/README.md#paced-replay-capacity)
covered 70 runs and 138 camera cases, including two reduced-rate controls,
on Linux with PyAV 16.1.0 and the pinned ONNX CPU SSD. Each camera
has its own [supervisor](../../../services/camera/haven_camera/ingest.py),
fixture readers, one pending preview, scanner and tracker. Fluent
is 1536 × 432 H.264 at 10 fps throughout. Clear is 7680 × 2160 at
20 fps with 10 samples/s unless stated. The [test harness](../../../services/camera/tests/replay_capacity.py)
adds one Clear consumer per camera to the same FIFO lock and CPU
detector used by live scans. The service accepts Fluent alone in
that pool. No boxes, focus positions, track keys or names cross feeds.

- Allow one second of repeated keyframes for startup. Then pace
  identical files concurrently across cameras. Use the [uninterrupted
  walk](#independent-clear-tracks) at texture 6 and CRF 32, once or
  six times without a break. The bicycle starts parked and moves
  during the return. The class and drawing must match at IoU ≥ 0.5.
  Score overwritten and missed passes against all drawn samples.
- Ordinary motion or detection can trigger replay. Use the first
  current preview from 200 through 2,000 ms with a trigger, padding
  back to the start. Advance the scripted bounds during the walk and
  finalize at file end with 100 ms tail and 100 ms skew. Each two-second
  chunk starts at a keyframe. Each camera retains at most 64 MiB for
  28 s. The 400 ms scan and 10 s recovery deadlines still apply.
  The stall case delays one main feed by 4 s at 2.5 s, with no retry.
- First track measures wall time from the start of measured input to
  the first confirmed drawing. Person latency starts at each pass's
  first visible sample. Both are nearest-rank p95 in ms over successes.
  First track has only one or three samples per row. One return has
  12 visible samples and the outbound pass has 15. A pass needs at
  least one confirmed match. Count eligible return views separately.
- CPU is parent plus reaped child core-seconds through drain, including
  reader startup. Peak is summed RSS in MiB sampled every 50 ms, including
  the loaded model, readers and recovery children. Shared pages can
  count twice, short spikes can be missed and retained allocations
  can carry into later cases. Generation and model loading are untimed.
  These are individual runs. Timing and surviving measurements vary.

**Quiet.** Each four-second run kept 40 previews per camera, scanned
once per camera, and opened no window. No overwrites or gaps. Across
the two codec runs one camera used 1.2 CPU s on Fluent alone and
1.6–1.7 with buffering. Three used 3.5–3.6 and 4.9–5.1 respectively.
Combined RSS ranged from 352 to 1,182 MiB. These repeated keyframes
exercise the quiet gate without estimating a household bitrate.

**Short activity.** Fluent alone is the control for each Clear codec.
Both means ordinary replay. Search adds the fine Fluent gate and
native Clear searches. All outbound passes and bicycles were confirmed,
with zero live inference gaps. Each camera offered 40 measured previews.

| Clear comparison | Cameras | Mode | First / person ms | Fluent returns / expected | Eligible return views | Overwrites | CPU s | Peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| HEVC | 1 | Fluent | 388 / 398 | 1 / 1 | 3 | 0 | 13.8 | 377 |
| HEVC | 1 | Both | 413 / 393 | 1 / 1 | 3 | 0 | 33.9 | 701 |
| HEVC | 1 | Search | 423 / 447 | 1 / 1 | 3 | 0 | 36.0 | 703 |
| HEVC | 3 | Fluent | 836 / 636 | 0 / 3 | 0 | 55 | 20.8 | 530 |
| HEVC | 3 | Both | 867 / 667 | 0 / 3 | 0 | 56 | 76.1 | 1,513 |
| HEVC | 3 | Search | 816 / 1,254 | 1 / 3 | 0 | 50 | 84.7 | 1,563 |
| H.264 | 1 | Fluent | 375 / 373 | 1 / 1 | 3 | 0 | 11.1 | 660 |
| H.264 | 1 | Both | 378 / 365 | 1 / 1 | 3 | 0 | 30.2 | 906 |
| H.264 | 1 | Search | 378 / 367 | 1 / 1 | 3 | 0 | 31.7 | 905 |
| H.264 | 3 | Fluent | 844 / 1,376 | 1 / 3 | 0 | 54 | 20.4 | 807 |
| H.264 | 3 | Both | 836 / 1,484 | 1 / 3 | 1 | 57 | 70.3 | 1,542 |
| H.264 | 3 | Search | 818 / 1,438 | 2 / 3 | 1 | 49 | 76.7 | 1,551 |

All 16 short Clear intervals covered 80 pictures, confirmed both
directions and returned 14 outbound and three return crops each.
Search spent seven extra calls and 5.25 MiB per camera and produced
one extra vehicle box per interval. Ordinary replay produced none.
Fluent had one extra vehicle box in each three-camera Both run.

**Time to detail.** A completed interval ends at the last validated
chunk, including child cleanup. Columns show the slowest camera in
seconds. The second chunk waited behind the first. Its age at handoff
is measured from its first picture. All four seconds could be pending
at once. Last sighting uses the last reliable Fluent drawing match.
Close projects the current eight seconds of quiet from that sighting.
Negative values mean detail was already available at projected close.

| Codec | Cameras | Mode | Waiting | From input end | From last sighting | From close |
|---|---:|---|---:|---:|---:|---:|
| HEVC | 1 | Both | 5.52 | 8.87 | 8.97 | 0.97 |
| HEVC | 1 | Search | 5.84 | 9.69 | 9.79 | 1.79 |
| HEVC | 3 | Both | 6.36 | 9.65 | 9.75 | 1.75 |
| HEVC | 3 | Search | 6.84 | 11.32 | 11.42 | 3.42 |
| H.264 | 1 | Both | 4.91 | 7.37 | 7.47 | −0.53 |
| H.264 | 1 | Search | 4.92 | 7.87 | 7.97 | −0.03 |
| H.264 | 3 | Both | 5.78 | 8.31 | 8.41 | 0.41 |
| H.264 | 3 | Search | 6.09 | 9.63 | 9.73 | 1.73 |

At 1, 3 and 5 s after input end or the last sighting, **0 of 16**
were complete at each point. After projected close the counts were
**5, 8 and 8 of 8** for ordinary replay and **1, 5 and 8 of 8** for
search. These checkpoints are descriptive. There is no agreed final
detail deadline.

**Sustained motion.** Each camera offered 240 previews, six outbound
and six return passes. Every bicycle was confirmed. First track stayed
under 1 s, including at three cameras. That measure hides missed and
late returns. The two three-camera Fluent controls already spent
about 24 s each in the serial detector during 24 s of input.

| Clear comparison | Cameras | Mode | First / person ms | Fluent outbound / returns | Eligible return views | Overwrites / gaps | CPU s | Peak MiB |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| HEVC | 1 | Fluent | 382 / 374 | 6 / 6 | 18 | 0 / 0 | 66.9 | 463 |
| HEVC | 1 | Both | 383 / 435 | 6 / 6 | 15 | 7 / 0 | 137.6 | 800 |
| HEVC | 3 | Fluent | 837 / 1,368 | 18 / 2 | 1 | 349 / 0 | 114.7 | 631 |
| HEVC | 3 | Both | 817 / 1,188 | 13 / 7 | 1 | 438 / 3 | 159.2 | 1,659 |
| H.264 | 1 | Fluent | 390 / 381 | 6 / 6 | 18 | 0 / 0 | 66.2 | 679 |
| H.264 | 1 | Both | 381 / 506 | 6 / 6 | 16 | 7 / 0 | 152.7 | 925 |
| H.264 | 3 | Fluent | 823 / 1,358 | 18 / 4 | 4 | 336 / 0 | 114.3 | 824 |
| H.264 | 3 | Both | 876 / 1,506 | 16 / 2 | 2 | 382 / 2 | 123.9 | 1,575 |

No person changed track ID within a pass at one camera. Across
three cameras the number of such changes rose from 15 to 51 in the
HEVC comparison and 13 to 23 in the H.264 comparison. Repeated starts
can fragment one person. There were three extra live vehicle boxes
across these eight runs.

| Replay | Completed seconds per camera | Peak source seconds pending | Oldest waiting / in progress s | Fluent / Clear calls | Recovery CPU s | Clear detector wall s |
|---|---|---:|---:|---:|---:|---:|
| HEVC × 1 | 12 | 18 | 24.11 / 28.12 | 463 / 269 | 23.42 | 8.58 |
| HEVC × 3 | 8, 2, 2 | 20 | 24.76 / 28.05 | 549 / 307 | 27.21 | 9.63 |
| H.264 × 1 | 18 | 16 | 24.82 / 28.05 | 463 / 387 | 25.70 | 11.36 |
| H.264 × 3 | 0, 0, 0 | 9.53 | No handoff / 9.53 | 663 / 85 | 6.90 | 2.65 |

Pending time includes the current chunk until validation. Ages use
the oldest unvalidated picture, at successful handoff and at completion
or failure respectively. The table gives maxima across cameras. All
eight intervals failed. The HEVC trio saw eviction, a busy CPU after
cancellation and a scan timeout. The H.264 trio lost two scans to
CPU unavailability and one to timeout before finishing the first
chunk. Counts include work on failed intervals. No final time or
usable replacement can be claimed from partial crops.

**Bottleneck.** On one camera, the first two seconds of HEVC finished
at 8.02 s and the first twelve at 36.11 s. H.264 reached two at
6.64 s and eighteen at 42.82 s. The largest sampled ring was 24.5 MiB.
Age alone was sufficient for eviction. The chunks already start at
keyframes, so repeating a decode prefix does not explain the growth.
For the ordinary four-second walks the recovery child alone used
6.95 CPU s on HEVC and 5.34 on H.264, including startup, decode,
masking, resize and transfer. The 77 Clear calls occupied the shared
detector for another 2.54 and 2.63 wall seconds respectively. Detector
time measures dispatch through inference, excluding queue wait.
Recovery CPU uses sampled Linux process ticks. These measures can
overlap. Faster inference alone would leave the serial picture
exchange too slow. No USB trial is implied.

**Stall.** In four runs the stalled reader reset after the 3 s
watchdog. Every interrupted interval had zero validated chunks. All
four unaffected peers completed in the two three-camera runs. Fluent
kept running with no inference gaps. One camera lost one preview on
HEVC and none on H.264. Three lost 49 and 57 respectively. Only
two of six returns were confirmed across the three-camera runs.

**Reduced-rate control.** After checking the moving return at 10 fps,
repeat the short one-camera walk on the same packets with Clear at
5 fps. Both codecs still covered all 80 pictures. Each took 20 samples,
used 39 calls, supplied five outbound crops and lost all confirmation
in the six sampled return frames. Fluent kept its three return views.
HEVC finished 5.25 s after input end and H.264 took 3.78 s. Reject the
lower rate. A complete packet interval can still miss a critical pass.

**Optional searches.** Repeat three scenes from the [distant object trial](#distant-objects)
independently for 1.4 s each. Compare ordinary triggering,
adding the fine motion gate alone, then adding native searches on
the same Clear pictures. Ordinary motion opened the car window at
200 ms. It missed the 128 px bicycle and 72 px square entirely.
The fine gate opened both at 300 ms. Each cost a full replay even
when the search was disabled. No forced windows. The table shows
total CPU core-seconds under each policy, the slowest completion
after input end and peak MiB with search.

| Drawing | Codec | Cameras | CPU ordinary / gate / search | Gate / search s | Peak MiB |
|---|---|---:|---:|---:|---:|
| Bicycle | HEVC | 1 | 1.3 / 4.3 / 5.3 | 2.49 / 2.70 | 522 |
| Bicycle | HEVC | 3 | 3.7 / 12.6 / 15.1 | 2.61 / 2.90 | 1,052 |
| Bicycle | H.264 | 1 | 1.4 / 3.8 / 4.8 | 2.01 / 2.18 | 527 |
| Bicycle | H.264 | 3 | 3.9 / 11.2 / 13.3 | 2.19 / 2.47 | 944 |
| Clutter | HEVC | 1 | 1.3 / 4.2 / 5.1 | 2.39 / 2.68 | 549 |
| Clutter | HEVC | 3 | 3.8 / 12.4 / 14.7 | 2.60 / 2.94 | 1,067 |
| Clutter | H.264 | 1 | 1.4 / 3.9 / 4.8 | 2.04 / 2.25 | 552 |
| Clutter | H.264 | 3 | 4.0 / 11.5 / 13.7 | 2.21 / 2.39 | 944 |
| Car | HEVC | 1 | 11.1 / 11.5 / 12.1 | 3.36 / 3.66 | 558 |
| Car | HEVC | 3 | 27.4 / 27.9 / 29.6 | 3.72 / 4.24 | 1,078 |
| Car | H.264 | 1 | 10.5 / 10.8 / 12.0 | 2.86 / 3.33 | 551 |
| Car | H.264 | 3 | 25.5 / 25.3 / 27.6 | 3.20 / 3.71 | 944 |

Each search used four calls and 3 MiB per interval. All eight bicycles
and eight cars gained one start and three reliable matches apiece,
supporting likely bicycle or car. Neither control confirmed an object.
All eight clutter bursts returned nothing. The 24 searches finished
0, 16 and 24 intervals within 1, 3 and 5 s of input end. No live
match meant no projected visit close. Only the three-camera car runs
overwrote previews, 12–16 of 42. Keep the searches optional.

**Decision and limits.** The [decoder thread comparison](#clear-decoder-threads)
checks the moving return and backlog without extending retention.
Keep the current service off. The measurements
stop at private tracks, type suggestions and exact-picture crops.
They exclude a matcher, visit writer, notifications, network inputs,
competing chat and voice measurements, physical accuracy and soak
testing. No USB access, real media, service deployment or device changes.

### Clear decoder threads

CAM-24f, 2026-12-23 UTC, camera 0.35.10. **Keep Fluent and hold CAM-25.**
Four frame threads reduced the time spent waiting for Clear decode.
They still left **6 s of HEVC and 4 s of H.264 unvalidated** during
24 s of sustained motion. Neither result can replace a visit.

**One change.** The 24 runs repeated the [paced method](#paced-replay-capacity)
with fresh files, reusing the same packets within each comparison.
The [test worker](../../../services/camera/tests/replay_worker.py)
allows PyAV to decode frames concurrently inside the existing recovery
child. The normal launcher uses one thread. No change to the two-second
chunks, single recovery slot per camera, 28 s / 64 MiB ring, 1.5 GiB
child address limit, 8 MiB preview cap, deadlines or shared CPU detector.
Clear still decodes 20 pictures/s of source and samples 10/s. Each
scan and crop exchange holds one masked native RGB picture.

**Profile.** In four [instrumented walks](../../../services/camera/README.md#profile-clear-replay)
of four seconds each, cProfile measured wall seconds in the recovery
children across two chunks. RGB is conversion before masking. Writes
cover preview and region pipe writes. Reply is the wait for crop
instructions, including the scan. The CPU lock wait and detector
dispatch are parts of this time. These are selected calls, excluding
startup and cleanup. Background frame decoding can overlap other
work, so the decode column alone cannot measure CPU consumption.

| Codec | Threads | Decode | RGB | Native mask | Resize | Preview mask | Writes | Reply | Lock / detector |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HEVC | 1 | 2.875 | 1.296 | 0.060 | 1.631 | 0.102 | 0.163 | 3.572 | 0.124 / 2.540 |
| HEVC | 4 | 0.425 | 1.758 | 0.074 | 1.689 | 0.103 | 0.174 | 3.729 | 0.083 / 2.650 |
| H.264 | 1 | 1.258 | 1.362 | 0.060 | 1.637 | 0.103 | 0.175 | 3.465 | 0.010 / 2.610 |
| H.264 | 4 | 0.230 | 1.705 | 0.064 | 1.672 | 0.101 | 0.192 | 3.560 | 0.103 / 2.476 |

**Sustained motion without profiling.** All six runs confirmed every
Fluent outbound, return and bicycle with zero live inference gaps.
First track has one observation per run. Person p95 covers 12 passes.
CPU includes work through completion or eviction. Peak is sampled
combined RSS. The largest sampled ring was 24.5 MiB.

| Clear comparison | Threads | First / person p95 ms | Overwrites | Eligible Fluent return views | CPU s | Peak MiB | Clear validated s | Peak pending s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEVC control | Fluent alone | 378 / 372 | 0 | 18 | 66.4 | 342 | — | — |
| HEVC | 1 | 385 / 457 | 0 | 18 | 136.9 | 695 | 12 | 18 |
| HEVC | 4 | 381 / 411 | 0 | 18 | 169.6 | 825 | 18 | 16 |
| H.264 control | Fluent alone | 383 / 376 | 0 | 18 | 67.0 | 372 | — | — |
| H.264 | 1 | 379 / 524 | 9 | 15 | 154.0 | 642 | 18 | 16 |
| H.264 | 4 | 380 / 471 | 4 | 16 | 168.7 | 795 | 20 | 16 |

With four threads, HEVC was 4.52 s behind after validating the first
2 s and 12.10 s behind after validating 8 s. H.264 fell from 4.41 to
11.53 s behind at those points. At input end each had validated only
8 s. The oldest waiting picture reached 24.62 and 25.41 s respectively.
Eviction interrupted the next chunk at ages 28.08 and 28.15 s.
All four replays failed. No completion time applies. The single
detector spent 26.15 and 27.23 s dispatching both feeds through the
threaded failures, including work after input ended. Even with less
time in decode, RGB conversion, resize and waiting for scans together
already took over 6 s per four-second profiled walk.

**Short walks without profiling.** All six replays validated 80
pictures, sampled 40, confirmed both directions and the bicycle,
and returned 14 outbound and three return crops. No lost Fluent
previews. Each optional search used seven more calls and 5.25 MiB
and produced one extra vehicle box. Times below are seconds from
input end, last reliable Fluent match and projected quiet close.

| Codec | Threads | Search | End | Last | Close | Recovery CPU s |
|---|---:|---|---:|---:|---:|---:|
| HEVC | 1 | Off | 8.81 | 8.91 | 0.91 | 6.86 |
| HEVC | 4 | Off | 6.90 | 7.00 | −1.00 | 8.26 |
| HEVC | 4 | On | 7.40 | 7.50 | −0.50 | 8.30 |
| H.264 | 1 | Off | 7.49 | 7.59 | −0.41 | 5.30 |
| H.264 | 4 | Off | 6.67 | 6.77 | −1.23 | 6.24 |
| H.264 | 4 | On | 7.09 | 7.19 | −0.81 | 6.38 |

At 1, 3 and 5 s after input end or last match, zero of six were
complete at each point. All six finished within 1 s of projected
close or earlier. With a stalled main reader both four-thread runs
reset with zero validated chunks. Fluent kept all 40 previews.

**Detail and ownership.** Six separate four-thread searches on the
1.4 s scenes gave three reliable matches apiece for the bicycle and
car on both codecs, supporting the likely type where Fluent had no
match. Clutter returned nothing. Each used four extra calls and
3 MiB. All six completed 2.03–2.79 s after input end. The [reordered
picture tests](../../../services/camera/tests/test_clear_tracks.py)
checked both crossing markers and their frame numbers with each
decoder setting. Masked detector inputs and 19 native crops per
codec matched byte for byte across a keyframe and final flush.

**Decision.** Keep frame threading experimental. Measure the
[separate preparation and scan rates](#separate-clear-stages)
alongside Fluent before budgeting a pipeline. Each run is a single
synthetic comparison. Recognition, publication, hardware, competing
services and sustained household operation remain unverified.

### Separate Clear stages

CAM-24g, 2026-12-23 UTC, camera 0.35.10. **Both stages fell behind.**
On the 24 s generated walk, even with immediate crop replies, preparation
finished only 18 s by input end. With ready previews the shared detector
and tracker finished 18–20 s and Fluent lost 13–19 previews. Both
stages eventually drained. Overlapping them alone cannot recover the
required 10 samples/s. Keep Fluent and hold CAM-25.

**Method.** The [repeat command](../../../services/camera/README.md#separate-clear-stages)
uses the same one-camera [paced walks](#paced-replay-capacity) and
pinned CPU SSD. Use a host where Python can wake its event loop from
worker threads. The restricted environment denied local socket-pair
writes and Fluent alone lost 15 of 40 previews. Exclude those timings.
The 12 runs below used working local wake-ups. Each group reused the
same generated files across three runs. Six more runs repeated the
sustained comparisons from the source archive.

1. **Fluent alone** kept the ordinary 10 fps reader, scanner and tracker.
2. **Prepare** added the 20 fps compressed Clear reader and the
   [four-thread recovery child](#clear-decoder-threads). Every selected
   picture passed through native RGB conversion, masking, area resize,
   preview masking and the pipe. The parent requested zero crops
   immediately. No Clear inference or tracking.
3. **Scan** repeated both readers with fresh sessions. The [harness](../../../services/camera/tests/replay_capacity.py)
   substituted the first validated cycle of masked Clear previews for
   decode on the identical repeating groups. It checked masks and
   geometry before timing. Only 40 generated RGB samples of 1,990,656
   bytes each were kept in RAM as fixtures. Each scan used the current
   main packet stamp, its own motion history and tracker and the same
   FIFO and detector as Fluent. No native crop selection, transfer,
   detail searches or associations from the other feed.

Both stages still required a current trigger, both reader sessions,
epochs, masks, a retained decode prefix and all 40 packets per 2 s
chunk. The 28 s / 64 MiB ring, 8 MiB per preview, one recovery slot,
10 s chunk timeout and 400 ms scan deadline were unchanged. The test
fixture is separate from the ring and included in sampled RSS. The
[tests](../../../services/camera/tests/test_replay_capacity.py) reject
missing, extra, malformed or unmasked fixture samples and stop a scan
on eviction. Neither partial run produces a complete replay.

**Sustained rates.** Count the 20 samples in each whole chunk validated
by 24 s and divide by the sum of those chunks' service times. This
includes startup and cleanup for preparation and FIFO waits for scans.
Exclude waiting for input and work finished after input ended. Lag
measures elapsed time minus the validated source end, first after
2 s of coverage and then at the last chunk completed during input.
Peak pending includes the chunk in progress. Drain starts at input end.

| Clear stage | Samples/s | Validated by 24 s | First / last lag s | Peak pending s | Oldest waiting s | Drain s |
|---|---:|---:|---:|---:|---:|---:|
| HEVC prepare | 8.473 | 18 s | 2.58 / 5.47 | 7.47 | 6.16 | 6.52 |
| H.264 prepare | 8.822 | 18 s | 2.46 / 4.61 | 6.61 | 5.04 | 5.31 |
| HEVC scan | 9.293 | 20 s | 2.19 / 3.77 | 5.77 | 3.77 | 3.26 |
| H.264 scan | 9.245 | 20 s | 2.30 / 3.88 | 5.88 | 3.88 | 3.06 |

Each preparation decoded 480 pictures and sent all 240 previews.
Every chunk took longer than 2 s. Both scan runs processed 240 samples,
including one quiet sample each, for 239 detector submissions and
477 model calls. HEVC spent 7.85 s waiting for admission and 13.30 s
in dispatch. H.264 spent 7.89 and 13.15 s. Fluent dispatch alone added
12.37 and 12.41 s respectively on the same serial detector. Even with
live drops those dispatch totals exceed the 24 s source duration.

**Fluent during sustained motion.** First track is one observation.
Person p95 covers the 12 passes. Wait is p95 ms from requesting the
detector to dispatch. Overwrites are out of 240 previews. CPU sums
parent and child core-seconds through drain. Peak is summed RSS
sampled every 50 ms, subject to shared pages and allocator reuse.
The largest sampled ring was 24.5 MiB.

| Comparison | First / person p95 ms | Wait Fluent / Clear ms | Overwrites | Fluent calls | CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| HEVC control | 411 / 473 | 0.06 / — | 3 | 471 | 86.4 | 409 |
| HEVC prepare | 417 / 434 | 0.07 / — | 0 | 477 | 132.2 | 857 |
| HEVC scan | 415 / 550 | 42.11 / 41.53 | 17 | 443 | 115.9 | 516 |
| H.264 control | 416 / 481 | 0.05 / — | 0 | 477 | 87.7 | 517 |
| H.264 prepare | 414 / 419 | 0.06 / — | 0 | 477 | 122.2 | 921 |
| H.264 scan | 412 / 526 | 42.11 / 42.46 | 18 | 441 | 115.5 | 656 |

Every run confirmed all six outbound, return and moving bicycle passes
on Fluent with no inference gaps. Score only the 19 moving bicycle
samples per cycle. Both Clear scan runs confirmed 84/90 outbound,
30/72 return and 72/114 moving bicycle samples. Fluent matched those
counts during preparation. During scanning Fluent fell to 78, 26 and
64 on HEVC and 78, 25 and 62 on H.264. Eligible Fluent return views
fell from 18 to 15 and 13 respectively. No crops were requested.
The first independent Clear track appeared at 2.48 and 2.52 s.
Clear person p95 from first visibility reached 4.07 and 4.12 s.

**Short walks.** All six runs confirmed every Fluent pass. First
track took 379–386 ms. Only the two scan runs lost previews, one
each. Both Clear scans confirmed 14 outbound, five return and 12
moving bicycle samples with 77 calls each. Each partial run processed
all 40 samples. Preparation drained 2.94 s after input end on HEVC
and 2.60 s on H.264. Scanning drained in 1.84 and 1.81 s. No whole
chunk finished while input was still arriving in these short runs.

**Repeat from the source archive.** Fresh files, same settings and
model. The harness reports the same rate calculation directly in
`under_load_fps`. All six runs kept the critical passes. Neither
stage reached 10 samples/s. Clear again processed all 240 samples
only after input stopped. The two Fluent controls lost no previews.

| Stage | Samples/s | Validated by 24 s | Drain s | Fluent overwrites | First track ms | CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEVC prepare | 8.576 | 18 s | 6.24 | 0 | 382 | 115.1 | 843 |
| H.264 prepare | 9.006 | 18 s | 4.79 | 0 | 384 | 102.8 | 836 |
| HEVC scan | 9.491 | 20 s | 2.64 | 13 | 380 | 112.3 | 501 |
| H.264 scan | 9.235 | 18 s | 3.56 | 19 | 377 | 115.6 | 571 |

**Decision.** [Reduce preparation time and detector contention](../../camera-integration.md#cam-24)
separately before combining them. Require sustained rates with moving
coverage on both codecs. Even passing both partial checks leaves exact
crops, useful detail, simultaneous load and the full paced backlog
test open. No service changes, live inputs, USB, matching, publishing
or delivery.

### Parallel Clear resize

CAM-24h, 2026-12-23 UTC, camera 0.35.10. **Capacity failed on both
codecs.** Four horizontal bands sped up masked preparation. Even
without Clear inference or crop transfer it still fell short of
10 previews/s during sustained motion. On each codec the backlog
drained only after input stopped. Keep Fluent and hold CAM-25.

**One experimental change.** The [comparison](../../../services/camera/README.md#parallel-clear-resize)
reused the [separate stage method](#separate-clear-stages), including
the pinned CPU SSD, working local asyncio wake-ups, the same generated
packets within each comparison and four Clear decoder threads. The
[test worker](../../../services/camera/tests/replay_worker.py) added a
pool of four threads inside the same supervised child. Each resized
one 7680 × 540 view of the same masked RGB plane to 1536 × 108 with
PyAV AREA. Each output row covers five whole native rows. The worker
joined the results in order, applied the preview mask and served crops
from the original masked picture. Only one picture could be awaiting
a reply. No new queue of frames or raw RGB ring.

Clear arrived at 20 fps and sampled at 10 fps alongside 10 fps Fluent.
The 28 s / 64 MiB ring, one recovery slot, 1.5 GiB child address cap,
8 MiB preview limit, 2 s chunks, 10 s recovery timeout and 400 ms scan
deadline stayed in force. Each preparation sent 1,990,656 bytes per
preview and got an empty crop reply. The parent compared every candidate
preview byte for byte with the control. Both runs checked repeated
cycles against the first 40 samples. The separate scan used the
candidate's cycle in those same 40 slots and fresh Clear timestamps,
motion history and tracks. No Fluent box or identity entered Clear.

**Sustained motion.** Count whole validated chunks finished during
the 24 s input and divide their sample count by their service time,
including startup and cleanup. Lag is elapsed time minus validated
source end at the first and last such chunks. Pending includes the
chunk in progress. Waiting excludes it. Drain starts at input end.

| Clear preparation | Previews/s | Validated by 24 s | First / last lag s | Peak pending s | Oldest waiting s | Drain s |
|---|---:|---:|---:|---:|---:|---:|
| HEVC control | 8.506 | 18 s | 2.52 / 5.39 | 7.39 | 6.12 | 6.53 |
| HEVC bands | 8.969 | 18 s | 2.49 / 4.34 | 6.34 | 4.81 | 5.15 |
| H.264 control | 8.841 | 18 s | 2.48 / 4.57 | 6.57 | 5.08 | 5.32 |
| H.264 bands | 9.594 | 20 s | 2.33 / 3.04 | 5.04 | 3.20 | 3.30 |

Each preparation decoded 480 pictures and delivered all 240 previews.
Every two-second chunk took longer than two seconds. The largest
sampled ring was 24.5 MiB. First Fluent track is one observation,
person p95 covers 12 passes and wait is p95 time to detector dispatch.
CPU sums process core-seconds through drain. Recovery CPU is sampled
separately and included in total CPU. Peak sums RSS every 50 ms and
can count shared pages more than once.

| Run | First / person p95 ms | Fluent wait ms | Overwrites | CPU s | Recovery CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| HEVC Fluent alone | 418 / 440 | 0.04 | 0 | 87.3 | — | 405 |
| HEVC control | 417 / 406 | 0.07 | 0 | 133.1 | 46.2 | 857 |
| HEVC bands | 409 / 473 | 0.07 | 0 | 142.0 | 57.3 | 875 |
| H.264 Fluent alone | 416 / 497 | 0.05 | 2 | 87.0 | — | 448 |
| H.264 control | 415 / 415 | 0.07 | 0 | 121.3 | 35.2 | 845 |
| H.264 bands | 416 / 422 | 0.07 | 0 | 132.4 | 47.0 | 862 |

**Moving coverage.** Every run confirmed all six outbound walks,
returns and moving bicycles on Fluent. During preparation Fluent
confirmed 84/90 outbound, 30/72 return and 72/114 moving bicycle
samples with 18 eligible return views. Separate Clear scans matched
those counts on each codec, using 477 model calls for 239 submissions
and one quiet sample. The shared detector still fell behind at 9.447
and 9.438 samples/s on HEVC and H.264. Clear queue p95 reached 42.10
and 42.95 ms. Fluent lost 14 and 15 previews respectively during
scanning. Neither partial test measures a combined replay.

**Short walks and ownership.** The four-second walks preserved every
pass. Each preparation delivered all 40 previews. Drain fell from
2.89 to 2.69 s on HEVC and 2.55 to 2.42 s on H.264. No chunk finished
during input. The [mask test](../../../services/camera/tests/test_replay_capacity.py)
checked a sloped exclusion across every join at 5:1 scaling, including
the native pixels before resize and the masked preview and crop after
the exchange. Padded planes, partial bands, fractional grids and changed
fixture pixels failed closed. [Reordered marker tests](../../../services/camera/tests/test_clear_tracks.py)
verified crossing subjects, frame numbers and source stamps. Detector
inputs and 19 native crops per codec matched the normal worker byte for
byte across a keyframe and final flush. Cancelling during crop selection
released the recovery slot after child cleanup.

An additional pipe check used six generated 7680 × 2160 pictures
per codec at 20 fps. Four-thread control and candidate sampled
every other picture and returned three 160 × 120 native crops per
preview, centered on the three band joins. All three previews and
nine crops per codec matched byte for byte, including the numbered
luma levels and masked edges. The diagonal ran from x = 960 to
x = 6720 over the picture height. It crosses three pixels in the
first row of each new band. All three must be black before the
first uncovered pixel.

**Repeat from the source archive.** Eight more sustained runs on
fresh files brought the total to 32 runs including eight profiled
short walks. Both Fluent-only runs lost zero previews. All critical
passes survived. Both preparations again delivered all 240 masked
samples per run and lag grew on every chunk. Even the fastest H.264
banded chunk took 2,001 ms. The separate scans confirmed the same
Clear samples but Fluent overwrites varied substantially, especially
on HEVC. Treat these as individual observations on a shared host.

| Repeat | Samples/s | Validated by 24 s | First / last lag s | Drain s | Fluent overwrites | First / person p95 ms | CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEVC control | 8.547 | 18 s | 2.47 / 5.23 | 6.31 | 0 | 380 / 379 | 115.3 | 844 |
| HEVC bands | 9.057 | 18 s | 2.36 / 4.05 | 4.84 | 0 | 376 / 379 | 126.6 | 859 |
| HEVC ready scan | 7.544 | 16 s | 2.11 / 7.52 | 6.85 | 55 | 374 / 930 | 130.8 | 502 |
| H.264 control | 8.969 | 18 s | 2.40 / 4.25 | 4.93 | 0 | 382 / 379 | 103.1 | 838 |
| H.264 bands | 9.811 | 20 s | 2.19 / 2.55 | 2.72 | 0 | 382 / 385 | 114.4 | 856 |
| H.264 ready scan | 9.157 | 18 s | 2.18 / 3.89 | 3.62 | 20 | 383 / 870 | 115.8 | 576 |

**Profile.** Separate instrumented four-second walks timed selected
calls in the child. Values are wall seconds over 40 samples. Banded
resize includes NumPy import, thread startup, waiting and assembly.
It saved about 0.54 s per walk while native RGB conversion took
0.22–0.26 s longer. These runs exclude startup outside the measured
calls and do not establish the cause of the conversion slowdown.

| Preparation | Decode | RGB | Native mask | Resize | Preview mask | Writes | Reply |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEVC control | 0.422 | 1.340 | 0.071 | 1.627 | 0.103 | 0.169 | 0.069 |
| HEVC bands | 0.433 | 1.563 | 0.069 | 1.087 | 0.107 | 0.169 | 0.028 |
| H.264 control | 0.236 | 1.313 | 0.060 | 1.622 | 0.102 | 0.188 | 0.060 |
| H.264 bands | 0.236 | 1.569 | 0.061 | 1.084 | 0.109 | 0.175 | 0.034 |

In a separate allocation probe, repeatedly converting a constant
generated 7680 × 2160 YUV420P frame with `unpack._masked` and releasing
each RGB result incurred about 12,150 minor page faults per picture
(`getrusage`, two groups of 20). That is one fault per 4 KiB of native
RGB. The whole-picture control spent about 24 ms of system CPU in
33 ms of conversion and masking per sample. This probe omitted decode,
Fluent and pipes. Check allocation cost under paced load before
attributing the remaining lag to it.

**Decision.** [Test native RGB allocation](../../camera-integration.md#cam-24)
before trying overlap. Check detector contention separately and require
a full one-camera paced pass before connecting visits. Keep the
single-threaded service unchanged. No live inputs, hardware access,
recognition, publication, notifications or deployment.

### Native RGB allocation

CAM-24h2, 2026-12-23 UTC, camera 0.35.10. **Masked preparation passed
on one generated camera.** Reusing heap pages in the experimental
child sustained 10 previews/s alongside Fluent on HEVC and H.264.
Lag stayed below two seconds after each validated chunk. Peak memory
rose. Separate scans still cost Fluent previews. Keep Fluent and hold
CAM-25 for a full replay test.

**One change.** The [comparison](../../../services/camera/README.md#native-rgb-allocation)
used the [four-band control](#parallel-clear-resize) twice on identical
generated packets. For the second preparation only, the [test launcher](../../../services/camera/tests/replay_worker.py)
set glibc 2.35's mmap and trim thresholds to 64 MiB in the recovery
child. A 7680 × 2160 RGB24 allocation uses 47.5 MiB. Freed space can
then serve another picture before the child exits. This policy applies
to all allocations in the child. It leaves PyAV conversion, native
masking, AREA resize, preview masking and crop ownership unchanged.

The [separate stage method](#separate-clear-stages) used the pinned
CPU SSD and working local asyncio wake-ups. Fluent ran at 10 fps.
Four decoder threads read Clear at 20 fps. Every other picture
produced one 1536 × 432 masked preview. Each preparation got immediate
empty crop replies. The candidate had to match every control preview
byte for byte. The separate scan used the candidate's 40-sample
cycle, current Clear timestamps and its own tracker. No Fluent
coordinates or identity entered Clear.

**Sustained motion.** For 24 s of input, divide the sample count in
whole chunks validated during input by their service time. This
includes child startup and cleanup. Waiting for the next chunk and
drain after input do not contribute. Lag is elapsed time minus
validated source end for the first and last such chunks. Peak pending
includes in-flight work. Oldest waiting excludes it.

| Preparation | Previews/s | Validated by 24 s | First / last lag s | Peak pending s | Oldest waiting s | Drain s |
|---|---:|---:|---:|---:|---:|---:|
| HEVC bands | 9.168 | 20 s | 2.26 / 3.99 | 5.99 | 4.19 | 4.52 |
| HEVC heap | 12.833 | 22 s | 1.71 / 1.66 | 3.83 | 1.83 | 1.60 |
| H.264 bands | 9.780 | 20 s | 2.26 / 2.62 | 4.62 | 2.66 | 2.70 |
| H.264 heap | 13.839 | 22 s | 1.63 / 1.62 | 3.66 | 1.66 | 1.41 |

All four preparations decoded 480 pictures and delivered 240 previews
without gaps. With heap reuse, all twelve 2 s chunks took 1.49–1.65 s
on HEVC and 1.39–1.49 s on H.264. The last chunk needed the end of
input. It alone remained to drain. The largest sampled ring was
24.5 MiB. Limits stayed at 28 s / 64 MiB, one recovery slot, 1.5 GiB
child address space, 8 MiB per preview, 10 s per recovery and 400 ms
per scan.

**Fluent and resources.** First track is one observation. Person
p95 covers 12 passes. Wait is Fluent p95 time to detector dispatch.
CPU sums core-seconds through drain. Recovery total and system CPU
are subsets. Minor faults cover all recovery threads. These counters
use the last available Linux process sample per child. Peak sums RSS
every 50 ms and may count shared pages more than once.

| Run | First / person p95 ms | Wait ms | Overwrites | CPU s | Recovery total / system s | Minor faults | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEVC Fluent | 379 / 375 | 0.04 | 0 | 66.6 | — | — | 342 |
| HEVC bands | 379 / 380 | 0.06 | 0 | 125.8 | 57.01 / 12.74 | 4,311,784 | 859 |
| HEVC heap | 380 / 378 | 0.06 | 0 | 117.4 | 48.19 / 3.64 | 1,219,842 | 900 |
| HEVC scan | 383 / 484 | 42.38 | 7 | 111.4 | — | — | 502 |
| H.264 Fluent | 382 / 376 | 0.04 | 0 | 66.3 | — | — | 436 |
| H.264 bands | 381 / 378 | 0.06 | 0 | 114.0 | 45.66 / 12.16 | 4,183,183 | 852 |
| H.264 heap | 380 / 374 | 0.06 | 0 | 106.9 | 38.64 / 3.06 | 1,091,088 | 892 |
| H.264 scan | 381 / 546 | 41.72 | 16 | 114.6 | — | — | 572 |

**Moving coverage.** Fluent confirmed all six outbound walks, returns
and moving bicycles in each run. During each preparation it confirmed
84/90 outbound, 30/72 return and 72/114 moving bicycle samples, with
18 eligible return views. Both separate Clear scans matched those
counts with 239 submissions, one quiet sample and 477 model calls.
The shared detector ran at 9.766 and 9.339 Clear samples/s on HEVC
and H.264. Clear queue p95 reached 42.59 and 41.57 ms respectively.
Fluent lost 7 and 16 previews during scanning.

**Allocation profile.** Instrumented four-second walks measured 40
samples per preparation. Minor faults and system CPU use the calling
thread around native conversion and masking. Remaining call times
are wall seconds. The reduction from about 12,150 to 900 faults per
sample supports the allocation hypothesis. Preview masking also
sped up, so the total savings cannot be attributed to RGB alone.

| Preparation | Native faults | Native system s | RGB s | Mask s | Resize s | Preview mask s | Drain s |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEVC bands | 486,164 | 1.205 | 1.606 | 0.071 | 1.112 | 0.107 | 2.82 |
| HEVC heap | 36,018 | 0.106 | 0.697 | 0.083 | 1.073 | 0.036 | 1.62 |
| H.264 bands | 486,150 | 1.182 | 1.548 | 0.059 | 1.088 | 0.107 | 2.54 |
| H.264 heap | 36,062 | 0.114 | 0.696 | 0.073 | 1.080 | 0.037 | 1.50 |

**Exact pictures.** The [reordered crossing tests](../../../services/camera/tests/test_clear_tracks.py)
checked packet stamps, subject ownership and numbered pictures on
both codecs. Through a keyframe and final flush, detector inputs and
19 native crops per codec matched the normal worker byte for byte.
The candidate discarded invalid work on mask change, eviction,
epoch reset and timeout. Cancellation during selection released the
recovery slot after cleanup. [Capacity checks](../../../services/camera/tests/test_replay_capacity.py)
covered the child environment, counters, geometry and control fixture.

A separate full-size pipe check used 12 generated pictures per codec.
Each successive picture increased luma by 10 and each horizontal band
by 16. A diagonal from x = 960 to x = 6720 crossed all three joins.
Separate runs excluded each side. For each codec and mask, six
previews and 18 native 160 × 120 crops matched the banded control.
Every crop row preserved its masked edge and the exposed luma marker
identified the correct picture. Skipped pictures returned no crops.

**Source archive repeat.** Eight sustained runs with fresh fixtures
brought the total to 24 runs including the short profiles. Both
Fluent-only runs lost zero previews. Both preparations again preserved
every preview and moving pass on both codecs. With heap reuse all
chunks took under 1.64 s and peak RSS rose by 40–42 MiB. Both separate
Clear scans confirmed the same moving samples as before. Fluent still
confirmed every pass during those scans, but HEVC person p95 exceeded
one second despite a prompt first track. Repeat detector comparisons
on this shared host.

| Repeat | Samples/s | Validated by 24 s | First / last lag s | Drain s | Fluent overwrites | First / person p95 ms | CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEVC bands | 9.197 | 20 s | 2.30 / 3.92 | 4.50 | 0 | 384 / 379 | 125.9 | 859 |
| HEVC heap | 12.912 | 22 s | 1.64 / 1.72 | 1.58 | 0 | 378 / 380 | 117.0 | 899 |
| HEVC scan | 7.628 | 16 s | 2.14 / 7.29 | 6.49 | 54 | 383 / 1118 | 129.8 | 500 |
| H.264 bands | 9.538 | 20 s | 2.26 / 3.18 | 3.41 | 0 | 412 / 417 | 130.9 | 867 |
| H.264 heap | 13.823 | 22 s | 1.69 / 1.70 | 1.45 | 0 | 419 / 463 | 125.3 | 909 |
| H.264 scan | 9.269 | 20 s | 2.32 / 3.90 | 3.30 | 18 | 417 / 861 | 116.1 | 588 |

**Decision.** Keep heap reuse experimental. Retest [CPU scan contention](../../camera-integration.md#cam-24)
before any overlap. Require a complete paced run with useful detail
before connecting visits. No service change, live inputs, hardware
trial, recognition, delivery or deployment.

### Dedicated Clear detector

CAM-24i, 2026-12-23 UTC, camera 0.35.10. **Ready scans passed on
both codecs.** A dedicated CPU detector sustained 13.43–17.56 Clear
scans/s with zero Fluent overwrites. Sharing one detector yielded
9.17–9.40 scans/s and cost Fluent 13–18 previews per walk. Test both
stages together before connecting visits.

**Method.** Run the [detector comparison](../../../services/camera/README.md#dedicated-clear-detector)
on one generated camera with working local asyncio wake-ups. Group 1
used the checkout and group 2 repeated from the source archive with
fresh fixtures. The 20 runs used the 24 s [paced walk](#paced-replay-capacity)
on HEVC and H.264. Each codec starts with Fluent alone, then repeats
the four-band and [heap preparations](#native-rgb-allocation)
alongside Fluent. The two scan runs use the same 40 masked 1536 × 432
Clear previews from the heap trial. Each matched the control bytes.
Both runs keep the compressed reader at 20 fps, pick every other
packet and use its current Clear stamp. Fluent stays at 10 fps.
Each pass has its own scanner and tracker. No coordinates or identity
cross streams. These scans omit Clear decode, native crops and detail
searches.

The [test harness](../../../services/camera/tests/replay_capacity.py)
first shares one CPU detector and FIFO, then gives Clear a dedicated
FIFO and a second [CPU SSD session](../../../services/camera/haven_camera/cpu.py).
Each loads the same checksum-pinned 29,461,455-byte graph. ONNX
Runtime uses four intra-op threads and one inter-op thread per session.
Each stream can have one frame waiting or in service. The 400 ms
scan deadline includes queue time. The 28 s / 64 MiB ring, single
recovery slot and 10 s chunk limit remain in force.

**Clear throughput and lag.** Count only whole two-second chunks
validated before input ended. Divide by their service time including
queue waits. This excludes time waiting for more input and the drain.
Samples include quiet frames. Scans count only detector submissions,
even when a submission makes two model calls. Lag is elapsed time
minus validated source end, at the first and last such chunks. Peak
pending includes work in progress. Oldest waiting excludes it.
Drain starts at the end of input. First track starts at the beginning
of measured input. Person confirmation starts at first visibility
on each pass.

| Clear run | Scans/s | Samples/s | Source s validated by 24 s | First / last lag s | Peak pending s | Oldest waiting s | Drain s | First / person p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| HEVC 1 shared | 9.402 | 9.450 | 20 | 2.350 / 3.402 | 5.402 | 3.402 | 3.128 | 2545 / 3786 |
| HEVC 1 dedicated | 17.310 | 17.390 | 22 | 1.360 / 1.411 | 3.425 | 1.425 | 1.386 | 2438 / 2466 |
| H.264 1 shared | 9.170 | 9.221 | 18 | 2.153 / 3.835 | 6.000 | 4.009 | 3.587 | 2438 / 4279 |
| H.264 1 dedicated | 13.431 | 13.493 | 22 | 1.719 / 1.640 | 3.771 | 1.771 | 1.723 | 2489 / 2533 |
| HEVC 2 shared | 9.346 | 9.393 | 20 | 2.149 / 3.606 | 5.606 | 3.606 | 3.280 | 2392 / 3862 |
| HEVC 2 dedicated | 14.768 | 14.835 | 22 | 1.406 / 1.752 | 3.788 | 1.788 | 1.566 | 2500 / 2544 |
| H.264 2 shared | 9.269 | 9.316 | 20 | 2.016 / 3.848 | 5.848 | 3.848 | 3.446 | 2413 / 4072 |
| H.264 2 dedicated | 17.556 | 17.636 | 22 | 1.218 / 1.358 | 3.403 | 1.403 | 2.127 | 2367 / 2460 |

All eight scan runs covered 480 packets without gaps, processing
240 previews with one quiet sample, 239 submissions and 477 model
calls each. With a dedicated detector, all 11 chunks validated
during input took under 1.59 s each. Lag after these chunks stayed
below 1.79 s. Only the final chunk needed to drain. In the H.264
repeat that chunk took 2.092 s, slower than its source duration.
Across the four dedicated runs, dividing all 239 scans by service
time including the drain still gave 13.26–17.01 scans/s. Check the
tail again under combined load. The largest sampled ring was 24.5 MiB.

**Fluent and resources.** Each first track is a single observation.
Person p95 covers 12 outbound and return passes. Wait is p95 time
from requesting the detector until dispatch. CPU sums parent and
child core-seconds through drain with models loaded. Threads are
the peak in the parent. Peak RSS sums parent and reader memory,
including the 76 MiB fixture in scan runs. Both peaks are sampled
every 50 ms. Shared pages and allocator reuse affect the comparison.

| Run | First / person p95 ms | Overwrites | Wait Fluent / Clear ms | Fluent calls | CPU s | Threads | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| HEVC 1 Fluent | 370 / 375 | 0 | 0.04 / — | 477 | 66.9 | 6 | 341.7 |
| HEVC 1 shared | 423 / 871 | 13 | 42.91 / 42.84 | 451 | 115.0 | 8 | 514.2 |
| HEVC 1 dedicated | 412 / 365 | 0 | 0.05 / 0.02 | 477 | 127.7 | 12 | 631.7 |
| H.264 1 Fluent | 380 / 376 | 0 | 0.04 / — | 477 | 67.0 | 6 | 526.3 |
| H.264 1 shared | 379 / 544 | 18 | 43.49 / 43.35 | 441 | 115.5 | 8 | 656.5 |
| H.264 1 dedicated | 417 / 409 | 0 | 0.06 / 0.03 | 477 | 144.6 | 12 | 695.0 |
| HEVC 2 Fluent | 375 / 382 | 0 | 0.04 / — | 477 | 66.7 | 6 | 343.8 |
| HEVC 2 shared | 380 / 541 | 15 | 42.74 / 42.67 | 447 | 114.4 | 8 | 503.7 |
| HEVC 2 dedicated | 418 / 410 | 0 | 0.07 / 0.03 | 477 | 137.2 | 13 | 639.2 |
| H.264 2 Fluent | 379 / 380 | 0 | 0.04 / — | 477 | 66.4 | 6 | 520.3 |
| H.264 2 shared | 382 / 560 | 16 | 43.27 / 43.43 | 445 | 115.1 | 8 | 649.2 |
| H.264 2 dedicated | 415 / 365 | 0 | 0.06 / 0.02 | 477 | 128.4 | 11 | 707.3 |

The second session added 3–5 observed parent threads, 38.5–135.5 MiB
of peak RSS and 12.7–29.1 core-seconds per walk relative to sharing.
The extra work includes Fluent frames saved from overwrite. Total
Clear queue time fell from 7.84–7.92 s to 4–5 ms.

**Moving coverage.** Every scanned stream confirmed all six outbound
walks, six returns and six moving bicycle passes. The moving score
excludes the parked bicycle. Each Clear run confirmed 84/90 outbound,
30/72 return and 72/114 moving bicycle samples with 18 eligible
return views. Fluent matched these counts both alone and with the
dedicated detector. With sharing, Fluent confirmed 78–80, 23–26
and 64–68 respectively with 12–15 eligible return views. No native
crops were requested. The four heap preparations again sustained
12.71–14.00 masked previews/s with no Fluent losses.

**Expiry and cancellation.** [Generated checks](../../../services/camera/tests/test_replay_capacity.py)
held Clear in the queue until its packet expired. No model call
started. Expiry during inference discarded the result. A late reply
after cancellation at the scan deadline left a gap with no validated
coverage. Cancelling a queued scan freed admission while Fluent
continued. Cancelling an active scan released the recovery slot,
discarded the chunk and prevented continuation. A second Clear
frame was refused while the first was active. Fluent could still
dispatch independently. The [CPU adapter check](../../../services/camera/tests/test_detection.py)
kept the native slot occupied until the cancelled call exited.

**Decision.** Keep the second detector experimental. Test [bounded
overlap](../../camera-integration.md#cam-24) with exact crops, useful
detail and draining backlog before CAM-25. No service change, live
input, hardware trial, recognition, deployment or delivery.

### Combined Clear replay

CAM-24j, 2026-12-23 UTC, camera 0.35.10. **Keep Fluent and hold
CAM-25.** With one generated camera, Clear could finish after input
ended. Work accumulated during sustained motion even with optional
searches off. An interval that eventually drains can still lose its
keyframe during a longer visit.

**Method.** The [combined comparison](../../../services/camera/README.md#combined-clear-replay)
repeats the one-camera [paced trial](#paced-replay-capacity) with
working local asyncio wake-ups. The measurements exclude an interrupted
run where the sandbox denied writes to the wake-up socket.
Fluent reads 1536 × 432 H.264 at 10 fps. Clear reads 7680 × 2160
HEVC or H.264 at 20 fps and samples at 10 fps. Each stream has its
own scanner, tracker, pinned CPU SSD session and single pending scan.
Only the activity interval crosses streams. No Fluent boxes, identity
or focus positions enter Clear.

The [test worker](../../../services/camera/tests/replay_worker.py)
combines [heap reuse](#native-rgb-allocation), four decoder threads
and four resize bands with the [dedicated detector](#dedicated-clear-detector).
One preparation thread can mask and resize the next Clear picture
while the parent scans the current one. The child holds up to two
masked native RGB pictures. Each 1536 × 432 preview is masked again.
The decoder thread owns both pipes and checks the reply sequence
before taking crops from that same native plane. At most one
unsampled coverage marker waits behind it. The last pending sample
drains at each keyframe transition and at end of input. Real supervised
recovery replaces the repeated preview fixture.

Limits remain 28 s / 64 MiB for compressed history, one recovery slot,
2 s chunks, 10 s per recovery, 400 ms per scan, 1.5 GiB child address
space and 8 MiB per preview. The Linux measurements include reader
startup through final drain. CPU sums parent and child core-seconds.
Recovery CPU uses the last sampled child counters. Detector time
measures dispatch through inference and overlaps recovery. Peak MiB
sums RSS every 50 ms, which can miss spikes and count shared pages
twice. Model loading and fixture generation are outside timing.

**Sustained motion.** The 78 runs included six sustained walks
in group 1 and two full 36-run comparisons. Group 2 used the
source archive. Group 3 repeated the matrix after making
decoder release explicit at each flush and
counting actual samples at chunk boundaries. Each validated two-second
chunk in these fixtures yields 20 samples. The rate divides those
samples by service time for whole chunks validated during input.
It excludes waiting for more input and work completed after input.
Lag measures elapsed time minus validated source end at the first
and last such chunks. Peak pending includes work in progress.
Waiting measures the oldest picture behind a completed chunk.
Close projects eight seconds of quiet after the last reliable
Fluent sighting. Negative times indicate earlier completion.

| Clear run | Samples/s | Source s validated by 24 s | First / last lag s | Peak pending / oldest waiting s | From end / last / close s |
|---|---:|---:|---:|---:|---:|
| HEVC 1 Replay | 10.209 | 20 | 2.115 / 2.230 | 4.237 / 2.339 | 2.774 / 2.874 / -5.126 |
| HEVC 1 Search | 7.904 | 16 | 2.515 / 6.448 | 8.448 / 8.693 | 9.759 / 9.859 / 1.859 |
| H.264 1 Replay | 9.250 | 20 | 2.023 / 3.977 | 5.977 / 4.311 | 4.838 / 4.938 / -3.062 |
| H.264 1 Search | 7.813 | 16 | 2.619 / 6.660 | 8.660 / 8.835 | 9.816 / 9.916 / 1.916 |
| HEVC 2 Replay | 9.974 | 20 | 2.098 / 2.391 | 4.391 / 2.514 | 2.759 / 2.859 / -5.141 |
| HEVC 2 Search | 7.757 | 16 | 2.492 / 6.812 | 8.812 / 9.427 | 10.486 / 10.586 / 2.586 |
| H.264 2 Replay | 10.182 | 20 | 2.135 / 2.163 | 4.247 / 2.247 | 2.537 / 2.637 / -5.363 |
| H.264 2 Search | 8.615 | 18 | 2.403 / 5.223 | 7.223 / 6.835 | 7.374 / 7.474 / -0.526 |
| HEVC 3 Replay | 8.738 | 18 | 2.450 / 4.811 | 6.811 / 5.839 | 6.348 / 6.448 / -1.552 |
| HEVC 3 Search | 7.643 | 16 | 2.703 / 7.197 | 9.197 / 8.675 | 8.927 / 9.027 / 1.027 |
| H.264 3 Replay | 9.228 | 18 | 2.161 / 3.841 | 6.000 / 4.435 | 4.913 / 5.013 / -2.987 |
| H.264 3 Search | 7.852 | 16 | 2.676 / 6.580 | 8.580 / 7.230 | 7.394 / 7.494 / -0.506 |

Ordinary replay had little margin. On the first H.264 walk, all ten
chunks validated during motion showed increasing lag. On repeat,
the same codec kept roughly two seconds of lag. HEVC ran close to
10 samples/s twice, then fell to 8.74 on the final walk. Searches
added 42 calls and 31.5 MiB of native crops per walk. The backlog
grew on both codecs. Timing varies on this shared host. Across
12 sustained replays, 0, 3 and 5 finished within 1, 3 and 5 s of
input end. From the last sighting the counts were 0, 3 and 4.
From projected close they were 8, 12 and 12. No final-detail
deadline has been set.

**Fluent and resources.** The table shows the final walks and stalls. Each
first-track time has one observation from measured input start.
Person p95 starts at first visibility on each pass, with 12 passes
in sustained motion and two in each short walk or stall. Calls
count detector inputs, including two-tile scans and native searches.
Recovery CPU is a subset of total CPU. Clear inference is wall time.

| Case | Run | First / person p95 ms | Overwrites | Fluent / Clear calls | CPU s | Recovery CPU s | Clear inference s | Peak MiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| busy | HEVC 3 Fluent | 380 / 371 | 0 | 77 / — | 11.3 | — | — | 438.5 |
| busy | HEVC 3 Replay | 378 / 364 | 0 | 77 / 77 | 31.3 | 8.39 | 2.08 | 1024.7 |
| busy | HEVC 3 Search | 392 / 432 | 1 | 75 / 84 | 34.7 | 8.23 | 2.38 | 1127.2 |
| sustained | HEVC 3 Fluent | 416 / 398 | 0 | 477 / — | 76.8 | — | — | 559.4 |
| sustained | HEVC 3 Replay | 390 / 404 | 0 | 477 / 477 | 196.4 | 49.48 | 13.28 | 1169.3 |
| sustained | HEVC 3 Search | 410 / 455 | 0 | 477 / 519 | 205.3 | 49.30 | 14.06 | 1218.2 |
| stall | HEVC 3 Replay | 381 / 369 | 0 | 77 / 37 | 21.8 | 3.92 | 1.02 | 1168.8 |
| busy | H.264 3 Fluent | 378 / 376 | 0 | 77 / — | 11.2 | — | — | 589.6 |
| busy | H.264 3 Replay | 383 / 367 | 0 | 77 / 77 | 29.8 | 6.74 | 2.07 | 1155.8 |
| busy | H.264 3 Search | 416 / 450 | 1 | 75 / 84 | 34.5 | 7.21 | 2.53 | 1163.8 |
| sustained | H.264 3 Fluent | 414 / 460 | 3 | 471 / — | 86.7 | — | — | 554.8 |
| sustained | H.264 3 Replay | 423 / 495 | 1 | 475 / 477 | 183.7 | 40.02 | 12.77 | 1237.5 |
| sustained | H.264 3 Search | 421 / 410 | 0 | 477 / 519 | 196.5 | 40.88 | 13.89 | 1282.1 |
| stall | H.264 3 Replay | 392 / 373 | 0 | 77 / 37 | 21.0 | 3.34 | 0.97 | 1213.5 |

Across all 18 sustained walks, Fluent p95 was 430 ms for first
track and 431 ms for person confirmation over 216 passes. Six
of 4,320 previews were overwritten, three during a Fluent-only
control. No scan gaps. Each walk confirmed all six outbound
passes, six returns and six moving bicycles. Excluding parked
matches, Fluent confirmed 71–72 of 114 moving bicycle samples
per walk. It confirmed 82–84 of 90 outbound and 29–30 of 72
return samples, with 17–18 eligible return views.

All 12 sustained Clear intervals validated 480 pictures and
sampled 240 each. Every interval confirmed all 18 moving passes,
with 84 outbound, 30 return and 72 moving bicycle matches.
Each returned 84 outbound and 18 return crops. Search added six
extra vehicle boxes per walk. Ordinary replay added none.
The largest sampled ring was 24.5 MiB. Clear spent just 4–6 ms
total per walk waiting for detector dispatch. The measurements
cannot separate time waiting for the next prepared picture from
startup, pipe transfers or the rest of the scan and crop exchange.

**Quiet and short walks.** Both full comparisons kept all 40 Fluent
previews per quiet run. One scan, no replay trigger. Across the 12
four-second busy runs, Fluent first track was 420 ms p95 and person
confirmation was 432 ms p95 over 24 passes. Three searches each cost
one Fluent preview. All directions and moving bicycles still had
confirmed matches. All eight triggered intervals covered 80 pictures
and returned 14 outbound and three return crops each. Each search
added seven calls, 5.25 MiB and one extra vehicle box.

Ordinary detail finished 2.53–2.86 s after input end. Searches
finished 3.12–3.45 s after input end. From input end or the last
sighting, 0, 4 and 8 of 8 finished by 1, 3 and 5 s. All eight
finished before projected close.

**Stalls.** In all four runs the four-second Clear interruption
tripped the reader watchdog. One two-second chunk had validated.
The reset left the interval incomplete with no final timing.
All 40 Fluent previews survived each stall, with both directions
and the moving bicycle confirmed. The 14 provisional crops per
interrupted interval cannot support a replacement.

**Distant objects.** The 1.4 s drawings gave the same results on
both codecs in each full comparison. Ordinary motion triggered the
car at 200 ms. The fine Fluent gate triggered the bicycle and clutter
at 300 ms. Neither ordinary replay nor adding that gate alone confirmed
the bicycle or car. Each native search cost four extra calls and
3 MiB. All four bicycles and four cars gained three reliable matches
each, with the correct tentative type. All four clutter searches
returned nothing. Of these 12 searches, 0, 12 and 12 completed within
1, 3 and 5 s of input end. No Fluent match meant no projected close.

**Picture ownership.** The [pipe tests](../../../services/camera/tests/test_replay_capacity.py)
blocked preparation of a second picture until the first decision
started. The first reply still read the first plane. A reply naming
the second picture was rejected. [Reordered crossings](../../../services/camera/tests/test_clear_tracks.py)
kept both people on their own Clear segments through the seam.
Masked inputs and 19 crops per codec matched the serial control
through a keyframe and final flush. Sampling every other picture
also matched, with nine crops per codec. Expiry, reset, changed
masks, timeout, a new session during crop transfer and cancellation
discarded the interrupted work and freed admission.

The separate [full-size diagonal check](#native-rgb-allocation)
compared the overlapping child with the four-band heap control.
Across both codecs and two exclusion sides, all 24 previews and
72 native 160 × 120 crops matched byte for byte. The exposed luma
identified each sampled picture. The exclusion edge stayed black
across all three band joins. Skipped pictures had no crops. The
children respected the memory cap and exited.

**Decision.** Retain Fluent and keep the experiment out of the
service. Both codecs fell behind on the final sustained walks.
[Measure delays during overlap](../../camera-integration.md#cam-24)
before selecting one improvement to retest. Keep the original
deadlines, privacy limits, moving cases and both search policies.
These CPU tests used generated video only. No physical camera,
accelerator, recognition, visit writes, deployment or delivery.
Longer operation and interference with chat or voice remain untested.

### Combined replay delays

CAM-24k, 2026-12-23 UTC, camera 0.35.10. **Keep Fluent and hold
CAM-25.** Regular Clear scans took most of each two-second chunk.
The next CPU experiment will run two detector calls for the same
Clear scan in parallel. No change to the service.

**Method.** The [paired timing runs](../../../services/camera/README.md#timing-combined-replay)
repeat [combined replay](#combined-clear-replay) on one generated
camera with working local asyncio wake-ups. Each codec starts with
Fluent alone. Each pair uses identical packets for an unprofiled
control and a profile. The control ran first on HEVC and second on
H.264. Group 1 used the checkout. Group 2 regenerated the fixtures
from the source archive and added a counter for two-image detector
submissions in both runs. Model loading and generation are outside
the 24 s walk. Clear still samples 10 of 20 pictures/s. Only the
activity interval crosses streams.

**Controls.** Read paired numbers as control / profile. Count only
whole chunks validated during input for throughput, coverage and
first → last lag. Lag is elapsed time minus validated source end.
Drain starts when input ends. The last column compares the sum of
all 12 chunk service times including drain. A positive value means
the profile took longer. Shared host load can change between walks.

| Group and policy | Samples/s | Source s by 24 s | Control lag s | Profile lag s | Drain s | Change |
|---|---:|---:|---:|---:|---:|---:|
| 1 HEVC replay | 10.18 / 9.97 | 20 / 20 | 2.01 → 2.24 | 2.21 → 2.29 | 2.70 / 2.96 | +2.6% |
| 1 HEVC search | 8.13 / 7.68 | 16 / 16 | 2.35 → 6.00 | 2.81 → 7.08 | 9.41 / 8.12 | -3.9% |
| 1 H.264 replay | 9.09 / 9.62 | 18 / 20 | 2.15 → 4.04 | 2.26 → 2.96 | 5.32 / 3.83 | -5.3% |
| 1 H.264 search | 7.95 / 7.85 | 16 / 16 | 2.77 → 6.34 | 2.79 → 6.58 | 9.12 / 9.64 | +1.7% |
| 2 HEVC replay | 9.53 / 8.80 | 20 / 18 | 2.06 → 3.65 | 2.35 → 4.65 | 4.76 / 4.90 | +2.3% |
| 2 HEVC search | 7.77 / 7.46 | 16 / 16 | 2.48 → 6.78 | 2.54 → 7.64 | 10.47 / 10.85 | +1.2% |
| 2 H.264 replay | 8.93 / 8.73 | 18 / 18 | 2.38 → 4.37 | 2.15 → 4.83 | 4.99 / 6.57 | +5.9% |
| 2 H.264 search | 8.26 / 7.74 | 18 / 16 | 2.41 → 6.00 | 2.80 → 6.85 | 8.74 / 9.26 | +1.7% |

Profiles varied from 5.3% faster to 5.9% slower than their controls
through drain. This comparison cannot isolate small profiling costs.
The first HEVC pair straddled 10 samples/s. In group 2 even ordinary
replay fell behind on both codecs. With searches on,
lag grew in all eight walks even though all drained.

**Coverage.** All 16 Clear walks validated 480 pictures and sampled
240. Each profile matched its control on all moving passes and crop
counts. Each walk confirmed 84 outbound, 30 return and 72 moving
bicycle samples and returned 102 person crops. Each search walk
added 42 native calls, 31.5 MiB and six vehicle boxes. On smaller
[reordered inputs](../../../services/camera/tests/test_clear_tracks.py),
profiled previews and exact masked crops matched the serial control
on both codecs at full and half cadence through flush.

Across 20 walks including four Fluent-only controls, Fluent p95 was
420 ms for the first track and 409 ms for person confirmation over
240 passes. The first HEVC search pair lost two previews in the
control and one in the profile, the only overwrites in 4,800
measured previews. All moving passes survived. Combined walks
used 177–211 CPU seconds through drain. Sampled peak RSS reached
1,320 MiB and the largest sampled ring was 24.5 MiB.

**Where each chunk spent time.** Means in ms over the indicated
number of profiled chunks validated during input. The [profiler](../../../services/camera/tests/replay_profile.py)
matches child and parent events by Clear packet sequence on the same
Linux monotonic clock. Columns partition wall time before rounding.

| Group and policy | Chunks | Total | Start / cleanup | Decode / wait | Preview / crop pipes | Scan | Choose / receive | Search | Other |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 HEVC replay | 10 | 2006 | 228 / 90 | 212 / 108 | 93 / 27 | 1194 | 14 / 3 | 0 | 37 |
| 1 HEVC search | 8 | 2605 | 230 / 94 | 213 / 110 | 109 / 47 | 1543 | 111 / 5 | 114 | 30 |
| 1 H.264 replay | 10 | 2079 | 230 / 78 | 145 / 128 | 86 / 27 | 1273 | 13 / 3 | 0 | 96 |
| 1 H.264 search | 8 | 2547 | 231 / 85 | 141 / 76 | 116 / 46 | 1541 | 118 / 5 | 118 | 69 |
| 2 HEVC replay | 9 | 2273 | 229 / 93 | 207 / 103 | 98 / 28 | 1456 | 13 / 3 | 0 | 44 |
| 2 HEVC search | 8 | 2682 | 228 / 90 | 213 / 102 | 123 / 49 | 1583 | 119 / 5 | 128 | 41 |
| 2 H.264 replay | 9 | 2291 | 228 / 87 | 151 / 100 | 96 / 32 | 1467 | 13 / 3 | 0 | 114 |
| 2 H.264 search | 8 | 2583 | 230 / 90 | 141 / 82 | 117 / 48 | 1564 | 109 / 5 | 115 | 82 |

- Start runs from launch through the PyAV import. Cleanup includes
  the timing footer, pipe closure and child reaping. Decode times
  the packet and flush calls. Frame threads can continue in parallel.
  Wait measures blocking on the next masked picture.
- Preview runs from the child starting its write to the parent choosing
  crops. Crop runs from returning the decision through receiving the
  masked bytes, including copying and validation. At flush a new wait
  or transfer can start while the parent consumes the previous result.
  Charge that overlap once to the parent.
- Scan includes motion, window preparation and ordinary detection.
  Choose covers tracking and crop selection, including the finer
  motion gate with searches on. Receive covers remaining tracking,
  view extraction and scoring. Search isolates native refinement.
  Other includes compressed packet input, acknowledgements, codec
  setup, scheduling gaps and final validation.

**Work hidden by overlap.** The same eight profiles averaged
415–721 ms per chunk converting and masking native RGB and
531–564 ms resizing and masking the preview. Of the combined
946–1,271 ms, 75–80% ran during ordinary scans. Adding preparation
to the table would count that time twice. The first picture alone
accounted for 68–103 ms of visible wait. All subsequent waits
together averaged 4–59 ms. Startup and cleanup together cost
308–323 ms, less than the 547–682 ms shortfall with searches.

**Why target ordinary scans.** Across 70 profiled chunks validated
during motion, regular scans accounted for 59–64% of each walk's
mean service time. Each walk had 239 regular detector submissions.
The [repeat counter](../../../services/camera/tests/replay_capacity.py)
measured 238 two-image submissions per Clear walk. Those calls
consumed 12.13–14.20 s through drain, 91.4–99.8% of Clear detector
dispatch time including optional searches. Waiting for dispatch
took just 4–6 ms per profiled walk.

**Decision for CAM-24l.** Test concurrent execution of the two
[serial detector calls](../../../services/camera/haven_camera/detection.py)
within one Clear scan. Give the second input its own pinned CPU
session. Keep the same images, ordered results, one pending frame
and one deadline. Leave Fluent and the optional search unchanged.

The HEVC search repeat illustrates the risk. Two-image dispatch
took 14.09 s across 12 profiled chunks. Even halving that time with
all else fixed would lower mean service through drain from 2,723
to 2,135 ms per two-second chunk. Faster scans could also expose
more preparation waits. Measure CPU contention, memory
and Fluent losses in the [full retest](../../camera-integration.md#cam-24).
These walks alone cannot establish capacity or unlock CAM-25.
No physical inputs, accelerator, recognition, visit writes, delivery
or deployment.

### Parallel Clear calls

CAM-24l, 2026-12-23 UTC, camera 0.35.10. **Keep Fluent and hold
CAM-25.** Running the two inputs of one Clear scan concurrently
reduced detector time. All four parallel walks without searches
exceeded 10 samples/s. With native searches enabled, both codecs
fell behind in both groups.

**Method.** The [comparison](../../../services/camera/README.md#parallel-clear-calls)
reuses [combined replay](#combined-clear-replay) on one generated
camera. Fluent runs independently on H.264 at 1536 × 432 and 10 fps.
Clear reads 7680 × 2160 HEVC or H.264 at 20 fps and scans masked
1536 × 432 previews at 10 fps. Only the activity interval crosses
streams. Within each policy the serial and parallel runs use the
same packets. HEVC runs serial first and H.264 runs parallel first.
Group 1 ran all 66 trials from the checkout. Group 2 repeated
the ten sustained walks from the source archive with fresh fixtures.

The [test pool](../../../services/camera/tests/replay_capacity.py)
loads a third copy of the pinned CPU SSD for the second Clear input.
Each session has four intra-op threads. A single Clear frame holds
both calls under one 400 ms deadline. The normal scanner projects
ordered results onto its own windows. Single-image scans, including
native searches, still use the first Clear session. The four-thread,
four-band child can prepare one picture ahead. The 28 s / 64 MiB
ring, one recovery at a time, two-second chunks, 10 s recovery
deadline, 1.5 GiB child limit and 8 MiB preview cap are unchanged.

**Sustained motion.** Pair time sums elapsed dispatch for the
238 two-image submissions through drain. Throughput divides
samples by service time for whole chunks validated during the
24 s input. Lag is elapsed time minus validated source end at
the first and last such chunks. Peak pending includes in-flight
work. Oldest waiting measures age behind a validated chunk.
The last column times completion from input end, last reliable
Fluent sighting and projected close after eight seconds of quiet.
Negative values mean the replay finished before close.

| Walk | Pair time s | Samples/s | Source s by 24 s | First / last lag s | Peak pending / oldest waiting s | From end / last / close s |
|---|---:|---:|---:|---:|---:|---:|
| HEVC 1 Replay serial | 12.94 | 8.715 | 18 | 2.373 / 4.839 | 6.839 / 5.608 | 6.038 / 6.138 / -1.862 |
| HEVC 1 Replay parallel | 7.17 | 11.010 | 22 | 1.835 / 1.903 | 4.180 / 2.180 | 1.805 / 1.905 / -6.095 |
| HEVC 1 Search serial | 14.34 | 7.466 | 16 | 2.705 / 7.709 | 9.709 / 10.427 | 11.527 / 11.627 / 3.627 |
| HEVC 1 Search parallel | 7.79 | 9.362 | 20 | 2.187 / 3.655 | 5.655 / 3.727 | 4.137 / 4.237 / -3.763 |
| H.264 1 Replay parallel | 7.63 | 10.886 | 22 | 2.052 / 1.914 | 4.270 / 2.270 | 2.011 / 2.111 / -5.889 |
| H.264 1 Replay serial | 13.80 | 8.562 | 18 | 2.484 / 5.210 | 7.210 / 6.273 | 6.799 / 6.899 / -1.101 |
| H.264 1 Search parallel | 7.77 | 9.796 | 20 | 2.008 / 2.822 | 4.822 / 2.828 | 2.992 / 3.092 / -4.908 |
| H.264 1 Search serial | 14.47 | 7.614 | 16 | 3.002 / 7.343 | 9.343 / 9.865 | 10.872 / 10.972 / 2.972 |
| HEVC 2 Replay serial | 10.86 | 10.132 | 20 | 2.077 / 2.221 | 4.249 / 2.249 | 2.889 / 2.989 / -5.011 |
| HEVC 2 Replay parallel | 7.34 | 10.796 | 20 | 1.913 / 2.034 | 4.189 / 2.189 | 2.040 / 2.140 / -5.860 |
| HEVC 2 Search serial | 14.00 | 7.672 | 16 | 2.696 / 7.157 | 9.157 / 9.848 | 10.799 / 10.899 / 2.899 |
| HEVC 2 Search parallel | 7.57 | 9.621 | 20 | 2.113 / 3.159 | 5.162 / 3.285 | 3.778 / 3.878 / -4.122 |
| H.264 2 Replay parallel | 7.36 | 11.155 | 20 | 1.827 / 2.104 | 4.361 / 2.361 | 1.926 / 2.026 / -5.974 |
| H.264 2 Replay serial | 13.99 | 8.566 | 18 | 2.411 / 5.215 | 7.215 / 6.497 | 7.148 / 7.248 / -0.752 |
| H.264 2 Search parallel | 7.75 | 9.715 | 20 | 2.070 / 2.995 | 4.995 / 2.995 | 3.333 / 3.433 / -4.567 |
| H.264 2 Search serial | 14.84 | 7.526 | 16 | 2.715 / 7.522 | 9.522 / 10.236 | 11.443 / 11.543 / 3.543 |

Parallel replay without searches sustained 10.80–11.16 samples/s.
Lag varied between 1.81 and 2.36 s while motion continued. Only one
of four serial controls reached 10 samples/s. With searches, parallel
calls cut two-image dispatch time by 46–48% and total chunk service
time by 22–25% through drain. Throughput rose from 7.47–7.67 to
9.36–9.80 samples/s. All four parallel search walks still gained
0.81–1.47 s of lag during motion. They finished 2.99–4.14 s after
input stopped. Timing varies on this shared host.

Of 16 sustained replays, 0, 6 and 9 finished within 1, 3 and 5 s
of input end. From last sighting the counts were 0, 5 and 9.
From projected close they were 12, 14 and 16. All eight parallel
replays finished before projected close. This does not establish
capacity for a longer interval. No final-detail deadline was set.

**Fluent and resources.** First track measures time from input
start. Person p95 uses time from first visibility across 12 passes
per walk. Calls count individual images. CPU sums parent and child
core-seconds through drain. Recovery CPU uses the last sampled
child counters and is part of the total. Peak MiB sums RSS sampled
every 50 ms, which can miss peaks and double count shared pages.
Timing excludes generation and model loading.

| Walk | First / person p95 ms | Overwrites | Fluent / Clear calls | CPU s | Recovery CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| HEVC 1 Fluent | 416 / 415 | 0 | 477 / — | 81.2 | — | 631.8 |
| HEVC 1 Replay serial | 393 / 396 | 0 | 477 / 477 | 194.9 | 48.99 | 1250.1 |
| HEVC 1 Replay parallel | 415 / 428 | 0 | 477 / 477 | 207.7 | 46.31 | 1305.7 |
| HEVC 1 Search serial | 416 / 495 | 0 | 477 / 519 | 213.8 | 49.60 | 1322.4 |
| HEVC 1 Search parallel | 421 / 821 | 2 | 473 / 519 | 221.8 | 46.81 | 1363.9 |
| H.264 1 Fluent | 414 / 423 | 0 | 477 / — | 85.7 | — | 653.0 |
| H.264 1 Replay parallel | 389 / 419 | 0 | 477 / 477 | 202.6 | 37.39 | 1364.4 |
| H.264 1 Replay serial | 402 / 408 | 0 | 477 / 477 | 194.2 | 41.03 | 1399.6 |
| H.264 1 Search parallel | 421 / 434 | 1 | 475 / 519 | 211.4 | 37.38 | 1436.3 |
| H.264 1 Search serial | 426 / 557 | 2 | 473 / 519 | 207.1 | 41.87 | 1420.4 |
| HEVC 2 Fluent | 382 / 377 | 0 | 477 / — | 66.8 | — | 344.9 |
| HEVC 2 Replay serial | 379 / 417 | 0 | 477 / 477 | 179.8 | 48.96 | 1081.6 |
| HEVC 2 Replay parallel | 414 / 434 | 0 | 477 / 477 | 209.0 | 46.42 | 1306.7 |
| HEVC 2 Search serial | 424 / 798 | 1 | 475 / 519 | 211.9 | 49.38 | 1324.5 |
| HEVC 2 Search parallel | 426 / 452 | 0 | 477 / 519 | 220.3 | 46.88 | 1343.5 |
| H.264 2 Fluent | 385 / 415 | 1 | 475 / — | 72.6 | — | 625.4 |
| H.264 2 Replay parallel | 395 / 412 | 0 | 477 / 477 | 200.4 | 38.11 | 1311.2 |
| H.264 2 Replay serial | 415 / 423 | 0 | 477 / 477 | 194.4 | 40.90 | 1359.0 |
| H.264 2 Search parallel | 424 / 463 | 1 | 475 / 519 | 214.0 | 38.67 | 1402.9 |
| H.264 2 Search serial | 417 / 483 | 1 | 475 / 519 | 208.7 | 41.08 | 1404.0 |

Across 20 sustained walks, Fluent p95 was 426 ms for the first
track and 428 ms for person confirmation across 240 passes.
Parallel runs alone gave 426 and 434 ms. One return on parallel
HEVC search took 821 ms. Of 4,800 measured previews, nine were
overwritten, four each on parallel and serial searches and one
on Fluent alone. No scan gaps. All 18 moving passes per walk
survived. Fluent confirmed 83–84 of 90 outbound samples, 28–30
of 72 returns and 71–72 of 114 moving bicycle samples per walk.
Each return set yielded 16–18 eligible views.

Every sustained Clear interval validated 480 pictures and sampled
240. Each had 84 outbound, 30 return and 72 moving bicycle matches,
with 84 outbound and 18 return crops. Each search added 42 calls,
31.5 MiB and six extra vehicle boxes. Dispatch wait totalled
4–6 ms per walk. The largest sampled ring was 24.5 MiB. Parallel
searches used 4.3–8.4 additional CPU seconds per walk compared
with their serial controls. Peak parent threads rose from 12–14
to 17 across the sustained replay runs. RSS peaked at 1,436 MiB.

**Quiet and short walks.** All six quiet runs delivered 40 measured
Fluent previews and one scan each. No replay opened. Across ten
four-second busy walks, Fluent p95 was 431 ms for first track and
409 ms for person confirmation across 20 passes. One preview out
of 400 was overwritten during parallel HEVC search. All ten kept
both directions and the moving bicycle. Each of eight Clear
intervals validated 80 pictures and returned 14 outbound crops
and three return crops. Each search added seven calls, 5.25 MiB
of masked RGB and one extra vehicle box.

Parallel replay finished 1.95–2.02 s after input end without
searches and 2.30–2.35 s with them. Serial replay took 2.89–2.95 s
and 3.73–3.81 s respectively. Of the eight replays, 0, 6 and 8
finished within 1, 3 and 5 s of input end. From last sighting the
counts were 0, 5 and 8. All finished before projected close.

**Stalls.** All four interruptions tripped the Clear watchdog.
Only the first two seconds validated. Each run discarded the
incomplete interval with a reset and no final timing. The 14
provisional crops cannot support a replacement. Fluent kept all
160 measured previews and all moving passes. First track and
person p95 were 418 and 486 ms respectively.

**Distant objects.** Ordinary motion triggered the car at 200 ms.
The finer Fluent check triggered the bicycle and clutter at 300 ms.
Neither ordinary replay nor the finer trigger alone confirmed the
distant bicycle or car. Each of the four bicycle and four car
searches produced three confirmed matches and the correct tentative
type. All four clutter searches returned nothing. Each search cost
four extra single-image calls and 3 MiB. All 12 finished between
1.175 and 2.144 s after input end, with no reliable Fluent sighting
to project a close. These results show what the searches added on
drawings. Their value on household footage remains untested.

**Picture ownership and failure.** In the [reordering test](../../../services/camera/tests/test_clear_tracks.py)
the scanner issued two tiles on each of 20 pictures per codec.
The scripted person occupied the left tile. Serial and parallel
inputs and all 19 native crops per codec matched byte for byte
across a keyframe and the final flush. The excluded side stayed
black. Luma on the exposed side identified each picture.

The [pool tests](../../../services/camera/tests/test_replay_capacity.py)
finished the second call first and checked input order, the shared
deadline and a single-image follow-up. Failure cancelled the other
call. A stale or late pair contributed no results. Cancellation
requested termination of both simulated native calls. A new
submission was refused until both had drained, including their
late errors.

**Decision.** Keep Fluent and leave the service unchanged. Hold
CAM-25 and CAM-26. A parallel search chunk took 2,042–2,136 ms
on average during motion. The [earlier profiles](#combined-replay-delays)
measured 308–323 ms for startup and cleanup per two-second chunk.
Sharing that cost over three chunks could save about 205–215 ms
per chunk if the cost is similar. Test [bounded reuse](../../camera-integration.md#cam-24)
within one activity, keeping the recovery slot and original
deadline through exit. Measure the gain and recheck isolation.
The tests used generated CPU video only. No live access, USB,
recognition, visit writes, deployment or delivery. Long runs and
contention with voice or chat remain unverified.

### Clear worker reuse

CAM-24m, 2026-12-23 UTC, camera 0.35.10. **One simulated camera
passed on both codecs.** Sharing startup across up to three chunks
kept up with 10 samples/s on all eight sustained reuse walks.
Searches with fresh children fell behind on all four controls.
Proceed to [private staging](../../camera-integration.md#cam-25).
Keep Fluent as the first report and fallback. The service is unchanged.

**Method.** The [comparison](../../../services/camera/README.md#clear-worker-reuse)
kept [parallel calls](#parallel-clear-calls) on both sides. One
generated camera supplied H.264 Fluent at 1536 × 432 and 10 fps,
plus HEVC or H.264 Clear at 7680 × 2160 and 20 fps. Clear sampled
masked 1536 × 432 previews at 10 fps. Only the activity interval
crossed streams. HEVC used fresh children first and H.264 ran
reuse first. Each pair used identical packets. Group 1 ran all
66 cases from the checkout. Group 2 repeated the ten sustained
walks from the source archive with new fixtures.

The [test adapter](../../../services/camera/tests/replay_reuse.py)
kept one supervised slot across up to three consecutive two-second
chunks. One 10 s deadline covered launch, processing, waits for
more input and cleanup. Each plan checked the owning camera,
sessions, epochs, view, masks, retained packets and coverage.
The [child](../../../services/camera/tests/replay_worker.py)
flushed delayed frames at each boundary. It shared imports, heap
and thread pools. Decoder state, target packets, masks and pending
pictures were local to each plan.

The 28 s / 64 MiB ring, 1.5 GiB child address limit, 8 MiB preview
cap, four decoder threads, four resize bands and one-picture
lookahead stayed in place. Fluent had one pinned CPU SSD session.
Clear used two sessions for one pending frame with a single 400 ms
deadline. Native searches still used one session.

**Sustained motion.** Service time sums all twelve chunks through
drain. Each child launch counts toward the first chunk it served
and cleanup toward the last. Time waiting for the next input
counts against the deadline and contributes to lag. Throughput
uses only service time and samples in whole chunks validated
during the 24 s input. Source seconds count the video those chunks
covered. Lag measures elapsed time minus validated source end for
the first and last of them. Peak pending includes in-flight work.
Oldest waiting measures age behind a completed chunk. Final times
start at input end, last reliable Fluent sighting and projected
close after eight seconds of quiet. Negative means before close.

| Walk | Service s | Samples/s | Source s by 24 s | First / last lag s | Peak pending / oldest waiting s | From end / last / close s |
|---|---:|---:|---:|---:|---:|---:|
| HEVC 1 Replay fresh | 22.12 | 10.881 | 20 | 2.060 / 2.146 | 4.146 / 2.146 | 1.919 / 2.019 / -5.981 |
| HEVC 1 Replay reused | 19.64 | 12.228 | 22 | 1.998 / 1.744 | 4.135 / 2.135 | 1.664 / 1.764 / -6.236 |
| HEVC 1 Search fresh | 25.79 | 9.394 | 20 | 2.261 / 3.597 | 5.597 / 3.714 | 4.094 / 4.194 / -3.806 |
| HEVC 1 Search reused | 22.88 | 10.489 | 20 | 2.105 / 2.413 | 4.474 / 2.474 | 2.222 / 2.322 / -5.678 |
| H.264 1 Replay reused | 17.28 | 14.039 | 22 | 1.666 / 1.559 | 3.934 / 1.934 | 1.646 / 1.746 / -6.254 |
| H.264 1 Replay fresh | 22.48 | 10.743 | 20 | 2.134 / 2.276 | 4.276 / 2.276 | 2.141 / 2.241 / -5.759 |
| H.264 1 Search reused | 20.65 | 11.731 | 22 | 2.019 / 1.987 | 4.439 / 2.439 | 1.887 / 1.987 / -6.013 |
| H.264 1 Search fresh | 25.37 | 9.505 | 20 | 2.504 / 3.273 | 5.273 / 3.282 | 3.606 / 3.706 / -4.294 |
| HEVC 2 Replay fresh | 20.57 | 11.869 | 22 | 1.823 / 1.857 | 3.977 / 1.977 | 2.029 / 2.129 / -5.871 |
| HEVC 2 Replay reused | 18.84 | 12.833 | 22 | 1.773 / 1.916 | 4.021 / 2.021 | 1.690 / 1.790 / -6.210 |
| HEVC 2 Search fresh | 25.37 | 9.597 | 20 | 2.187 / 3.057 | 5.057 / 3.169 | 3.591 / 3.691 / -4.309 |
| HEVC 2 Search reused | 22.57 | 10.599 | 20 | 2.184 / 2.373 | 4.620 / 2.620 | 2.076 / 2.176 / -5.824 |
| H.264 2 Replay reused | 18.40 | 13.102 | 22 | 2.008 / 1.508 | 4.008 / 2.008 | 1.629 / 1.729 / -6.271 |
| H.264 2 Replay fresh | 22.07 | 10.946 | 22 | 1.968 / 1.983 | 4.182 / 2.182 | 1.964 / 2.064 / -5.936 |
| H.264 2 Search reused | 21.12 | 11.432 | 22 | 1.909 / 1.905 | 4.402 / 2.402 | 1.886 / 1.986 / -6.014 |
| H.264 2 Search fresh | 24.97 | 9.695 | 20 | 2.224 / 2.962 | 4.962 / 2.962 | 3.304 / 3.404 / -4.596 |

Reusing children reduced total service time by 8–23% without
searches and 11–19% with them. Ordinary replay reached 12.23–14.04
samples/s with reuse. With searches it rose from 9.39–9.70 to
10.49–11.73 samples/s. Fresh search lag grew by 0.74–1.34 s during
input. With reuse the first chunk of each group paid for startup.
Search lag fluctuated between 1.66 and 2.62 s through drain. At 6,
12, 18 and 24 s of validated source, it measured as follows.

- HEVC 1 took 1.88, 2.18, 2.17 and 2.22 s.
- HEVC 2 took 1.76, 2.32, 1.92 and 2.08 s.
- H.264 1 took 1.85, 1.97, 1.81 and 1.89 s.
- H.264 2 took 1.91, 1.96, 1.76 and 1.89 s.

Only one reused group needed more than six seconds of work for six
seconds of input. On the second HEVC search walk it took 6.06 s.
The next group took 5.26 s and recovered the delay. The narrowest
margin was on HEVC with searches. Longer activity and contention
with other services remain unverified.

Of 16 sustained replays, 0, 12 and 16 finished within 1, 3 and 5 s
of input end. The counts from last sighting were identical. All
16 finished before projected close. The eight sustained reuse walks
drained 1.63–2.22 s after input end. The test points are descriptive.
There is no agreed final-detail deadline.

**Fluent and resources.** First track measures time from input
start. Person p95 uses time from first visibility across 12 passes
per walk. Calls count individual images. CPU sums parent and child
core-seconds through drain, including recovery. Recovery CPU uses
the last sampled child counters. Peak MiB sums RSS sampled every
50 ms. This can miss short peaks, double count shared pages and
include allocations retained between runs. The child memory limit
applies to each child individually. Timing excludes generation and
model loading.

| Walk | First / person p95 ms | Overwrites | Fluent / Clear calls | CPU s | Recovery CPU s | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| HEVC 1 Fluent | 416 / 461 | 3 | 471 / — | 86.9 | — | 811.3 |
| HEVC 1 Replay fresh | 417 / 425 | 0 | 477 / 477 | 207.7 | 45.44 | 1443.9 |
| HEVC 1 Replay reused | 416 / 475 | 0 | 477 / 477 | 209.1 | 43.68 | 1475.0 |
| HEVC 1 Search fresh | 425 / 794 | 2 | 473 / 519 | 221.2 | 46.43 | 1451.0 |
| HEVC 1 Search reused | 421 / 523 | 2 | 473 / 519 | 217.2 | 41.78 | 1480.7 |
| H.264 1 Fluent | 386 / 413 | 0 | 477 / — | 81.7 | — | 777.4 |
| H.264 1 Replay reused | 390 / 418 | 0 | 477 / 477 | 193.6 | 33.95 | 1480.6 |
| H.264 1 Replay fresh | 415 / 419 | 0 | 477 / 477 | 203.5 | 38.99 | 1521.0 |
| H.264 1 Search reused | 425 / 547 | 2 | 473 / 519 | 206.1 | 33.53 | 1591.2 |
| H.264 1 Search fresh | 423 / 412 | 0 | 477 / 519 | 215.0 | 38.65 | 1579.5 |
| HEVC 2 Fluent | 375 / 382 | 0 | 477 / — | 67.2 | — | 345.4 |
| HEVC 2 Replay fresh | 379 / 413 | 0 | 477 / 477 | 198.9 | 45.54 | 1198.1 |
| HEVC 2 Replay reused | 417 / 432 | 0 | 477 / 477 | 203.4 | 42.78 | 1440.3 |
| HEVC 2 Search fresh | 423 / 413 | 0 | 477 / 519 | 220.2 | 46.70 | 1427.8 |
| HEVC 2 Search reused | 418 / 432 | 2 | 473 / 519 | 217.0 | 42.82 | 1462.2 |
| H.264 2 Fluent | 384 / 382 | 0 | 477 / — | 66.9 | — | 773.2 |
| H.264 2 Replay reused | 378 / 429 | 0 | 477 / 477 | 193.5 | 33.73 | 1504.2 |
| H.264 2 Replay fresh | 417 / 433 | 0 | 477 / 477 | 203.0 | 38.39 | 1497.7 |
| H.264 2 Search reused | 421 / 418 | 0 | 477 / 519 | 207.9 | 33.19 | 1581.3 |
| H.264 2 Search fresh | 424 / 554 | 2 | 473 / 519 | 213.9 | 39.79 | 1543.2 |

Across 20 sustained walks Fluent first track and person p95 were
425 and 430 ms, with 240 person passes. On reuse alone they were
425 and 439 ms. Thirteen of 4,800 Fluent previews were overwritten,
six with reuse, four with fresh children and three on Fluent alone.
No inference gaps or missed moving passes. Per walk Fluent confirmed
82–84 of 90 outbound samples, 28–30 of 72 returns and 71–72 of 114
moving bicycle samples. Each walk yielded 16–18 eligible return views.

All 16 Clear intervals validated 480 pictures and sampled 240.
Each confirmed 84 outbound, 30 return and 72 moving bicycle samples,
with 84 outbound and 18 return crops. Each search added 42 calls,
31.5 MiB and six extra vehicle boxes. Search results matched across
each pair. The largest sampled ring was 24.5 MiB.

Each sustained walk used four reused children instead of twelve
fresh ones. Across all eight pairs this cut launches from 96 to 32.
Reused lifetimes were 5.24–6.06 s including input waits. Sampled
recovery minor faults fell from 1.62–1.99 million to 0.73–1.15
million per walk. Search trials used 3.2–8.8 fewer CPU seconds
with reuse but peaked 12–38 MiB higher. Peak summed RSS reached
1,591 MiB. These results support testing one camera only.

**Quiet and short activity.** All six quiet runs scanned once,
kept all 40 measured Fluent previews and opened no replay.
On ten four-second walks, Fluent first track and person p95 were
424 and 404 ms respectively. One preview out of 400 was overwritten
during H.264 search with fresh children. Every walk confirmed both
directions and the moving bicycle. Each of the eight Clear intervals
validated 80 pictures and yielded 14 outbound crops and three return
crops. Each search added seven calls, 5.25 MiB of masked RGB and
one extra vehicle box.

With reuse, drain took 1.60–1.65 s without searches and 1.90–2.38 s
with them. Fresh children took 1.84–2.06 s and 2.37–2.48 s respectively.
All eight finished more than one second and less than three seconds
from both input end and last sighting. All beat projected close.

**Stalls.** Four Clear interruptions each triggered a reset.
Only two seconds validated. The 14 provisional crops in each trial
could not support a replacement. No trial reported a completion
time. Fluent kept all 160 measured previews and all moving passes.
First track and person p95 were 414 and 438 ms.

**Distant objects.** Ordinary motion triggered the car at 200 ms.
The finer Fluent check triggered the bicycle and clutter at 300 ms.
Ordinary replay and the finer trigger alone never confirmed either
vehicle. All four bicycle and four car searches yielded three
confirmed matches each with the correct tentative type. All four
clutter searches returned nothing. Each search used four additional
calls and 3 MiB. All twelve finished 1.20–1.73 s after input end,
with no reliable Fluent sighting to project close. Each interval
fit in one chunk, so no child was needed twice.

**Isolation and cleanup.** On each codec the [generated tests](../../../services/camera/tests/test_replay_reuse.py)
compared 80 pairs of tiled inputs and 79 native crops across four
chunks with reordered pictures. Both sides matched byte for byte.
A luma marker identified each source picture beside the black mask.
The fourth chunk required a new process. A short final chunk also
flushed successfully.

A missing packet, foreign camera, overlapping visit, changed mask,
geometry, session or reader epoch blocked a second decode. A second
visit found the slot busy while the child waited for input. A reset
during that wait ended the job without another Fluent frame.
A shortened two-second deadline covered the first chunk and the
wait together. Simulated pipe failure, stop and cancellation during
the second exchange kept the slot through reap. No incomplete
interval had a final timing.

An initial comparison exposed a reference cycle between the
adapter and tracks. Detector sessions survived into later trials.
The adapter now holds a weak reference. A regression test checks
that a short final chunk releases the detector without waiting for
cyclic collection. The measurements exclude the interrupted run,
setup checks and a sandbox probe with delayed asyncio wake-ups.

**Decision.** Carry the [tested policy](../../camera-integration.md#cam-24)
into the isolated one-camera staging work. Keep optional searches
bounded. If replay is late, incomplete or unsafe, keep the best
existing report. The experiments used generated CPU video only.
No live input, USB, recognition, visit writes, delivery or deployment.

### Two-pass Coral comparison

2026-12-23 UTC, camera 0.35.16. Separate owner-requested USB test
with generated packets only. The [benchmark](../../../services/camera/README.md#compare-coral-placement-in-two-pass-replay)
uses the [CAM-24m workload](#clear-worker-reuse) with and without extra
region searches. One person crosses twice while a bicycle starts moving
on the return. Compare the same packets across placements within each
run. Fluent is 1536 × 432 H.264 at 10 fps. Clear is 7680 × 2160 HEVC
at 20 fps, sampled at 10 fps. Each placement uses the same masks,
scanner, tracker, 400 ms scan budget and bounded decoder reuse.

**Hardware.** One physical 5 Gbit/s USB Coral, standard-clock runtime
and [pinned worker](../../../services/camera/README.md#runtime-and-model-pins).
Each run started one worker and checked the compiled operation was
delegated. Startup including a black frame took 2.94–2.95 s. It stayed warm
through the comparisons. The test counts successful USB image calls
per pass and has no CPU fallback for those calls. Shared USB serializes
whole scans. CPU uses one ONNX session for Fluent and two parallel
sessions for Clear. The model weights differ, so coverage, crops and
search counts can change. The deployed services did not participate.

**Short burst.** Four seconds of video in the order shown. CPU time
includes the parent, readers, recovery and USB worker through drain.
It excludes fixture generation, model loading and worker startup.
Person latency starts at first visibility. Drain starts at input end.

| Coral on | USB calls Fluent / Clear | CPU core-s | Slower of two Fluent confirmations | Clear drain | Eligible Clear return views |
|---|---:|---:|---:|---:|---:|
| Neither | 0 / 0 | 33.98 | 379 ms | 1.90 s | 3 |
| Clear | 0 / 82 | 25.13 | 409 ms | 2.10 s | 8 |
| Fluent | 77 / 0 | 26.49 | 161 ms | 2.27 s | 3 |
| Both | 77 / 82 | 13.46 | 161 ms | 1.94 s | 8 |

All four saw both passes and the moving bicycle with no overwritten
previews. The short walk often ends before the first Clear chunk
finishes. Use the longer comparison for throughput.

**24 seconds with searches.** Six repeats of the same drawing. Ran
the placements in reverse order using `--case sustained --placement both
--placement fluent --placement clear --placement cpu`. Fluent person p95
uses all 12 passes, so it is the slowest confirmation here. Throughput
counts validated samples divided by chunk service time during input,
as in CAM-24m. A rate over 10 means the worker had some spare capacity.
The input rate stayed fixed.

| Coral on | USB calls Fluent / Clear | Fluent person p95 | Overwritten previews | Clear samples/s | Clear drain | CPU core-s |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 0 / 0 | 448 ms | 1 | 11.20 | 1.86 s | 211.37 |
| Clear | 0 / 507 | 496 ms | 5 | 10.96 | 2.34 s | 144.64 |
| Fluent | 477 / 0 | 166 ms | 0 | 10.27 | 2.14 s | 157.15 |
| Both | 477 / 507 | 210 ms | 0 | 9.21 | 3.54 s | 80.90 |

Every placement confirmed all person passes and moving bicycles on
both streams. All validated 480 Clear pictures, sampled 240 and had
zero scan gaps. With one shared Coral, Clear lag at 6, 12 and 18 s
of processed footage grew from 2.51 to 3.40 to 3.73 s. It caught up
after input stopped. The other three peaked at 2.57 s or less.

Clear on Coral yielded 48 eligible return views versus 18 on CPU,
and 30 extra region searches versus 42. The test stopped at candidate
views. The [TFLite adapter](../../../services/camera/haven_camera/tflite.py)
currently preserves broad vehicles but drops the vehicle subtype.
Clear on CPU suggested bicycle and also returned six extra vehicle
boxes across the six repeats. Neither detector's real accuracy follows
from this scene.

**24 seconds without extra searches.** This most closely approximates
the [CAM-25e pilot](#guarded-two-pass-worker). Run the same benchmark
with `--case sustained --mode replay --placement cpu --placement fluent`.

| Coral on | USB calls Fluent / Clear | Fluent person p95 | Overwritten previews | Clear samples/s | Clear drain | CPU core-s |
|---|---:|---:|---:|---:|---:|---:|
| Neither | 0 / 0 | 419 ms | 0 | 11.73 | 1.74 s | 206.22 |
| Fluent | 477 / 0 | 162 ms | 0 | 11.38 | 1.44 s | 149.71 |

Both confirmed all 12 person crossings and all six moving bicycles on
each stream. Clear decoded 480 pictures, sampled 240, produced 102 crops
and finished without gaps in both runs. Moving Fluent detection to a
warm Coral cut person confirmation time by 61% at p95 and CPU work by
27%. Clear processed slightly fewer samples per second during input.
The shorter final drain alone does not establish a throughput gain.

**Recommendation.** Try Coral on Fluent with CPU Clear first. Keep the
delegate ready between motion bursts to avoid paying startup on each
visit. Test CPU fallback and competing load before changing defaults.
Each configuration ran once per scene and mode. This benchmark omits
the full service, recognition, storage and delivery. Multi-camera load,
continuous operation and performance under CPU contention remain open.
The 0.35.16 two-pass pilot required CPU. See the later
[simulated worker check](#fluent-coral-with-cpu-clear). Separately, 70 offline Coral,
replay, reuse and Clear track tests passed from the source archive.

### Private visit staging

CAM-25a, 2026-12-23 UTC, camera 0.35.11. **Complete intervals stayed
private.** [VisitReplay](../../../services/camera/README.md#private-visit-staging)
returned a candidate only after complete video coverage, separated
boundaries and the [subject checks](design.md#choosing-a-stream-for-the-front-camera).
A failed second pass left the first report intact.

The [18 staging tests](../../../services/camera/tests/test_visit_replay.py)
used the real tracker, recorder and revision feed with a disposable
PostgreSQL 15 schema per test. The server ran without network access.
Each generated camera had a 28 s / 64 MiB ring. The [reuse adapter](../../../services/camera/tests/replay_reuse.py)
ran the four-band child with one-picture lookahead and up to three
two-second chunks per admission. The ordinary library path was also
checked for cancellation.

- **Full-size check.** One second of a drawn person between empty
  stretches, with repeated closed keyframes. Independent pinned CPU SSD
  detectors saw 1536 × 432 H.264 Fluent at 10 fps and masked previews of
  7680 × 2160 HEVC Clear at 20 fps sampled at 10 fps. Clear used the
  parallel pair with a 400 ms scan deadline. The completed interval
  belonged to the original one-member visit. This case drained after
  input ended. It did not measure throughput.
- **Controlled timing.** Generated 256 × 72 Fluent and 512 × 144
  H.264 or HEVC Clear at 10 fps used reordered packets, scripted
  detector outputs and a simulated clock. A visit already closed for
  quiet yielded the original person and an extra dog. Another person
  arriving during the first decode extended the same request. Over
  92 s of activity, a dog joined 90 s after the person. Sixteen
  supervised children returned 914 confirmed person measurements and
  14 animal measurements across ring expiry. Two distinct visits in
  one epoch used separate children. Two resolved intervals in one
  visit left a third arrival in Fluent when the queue filled.
- **Withheld results.** A visit split during tracking, a late neighbor
  in the padding, failed or missing scans, lost packets after the first
  chunk, a subject cut off at either edge, competing matches, missing
  members and an early end between heartbeats all prevented a result.
  The same held for changed reader, view, mask, writer or settings,
  expiry before and during processing and a reduced measurement cap.
  Checks compared visits, observations, members, paths and outbox
  before and after processing. No face or media rows were created.

These are isolated coverage checks. Physical alignment, recognition,
improvement quality, atomic publication and the integrated worker
were outside this check. No live inputs, USB, gallery, delivery or deployment.

### Recognition within Clear

CAM-25b, 2026-12-23 UTC, camera 0.35.12. The
[ten generated cases](../../../services/camera/tests/visit_faces_smoke.py)
used [private visit staging](#private-visit-staging), the supervised
reuse adapter and the [guarded socket](#guarded-face-matching).
PostgreSQL 15 and the face process ran in network-disabled containers.
The camera tests claimed a temporary guard in the disposable catalog.
Only Clear carried the checkerboard tags. The face fixture supplied
geometry, pose, embeddings and vector hits. Quality checks, ranking,
SQL reference checks and the model and gallery revision checks ran
through the ordinary matcher.

- **Full-size input.** The independent CPU SSD detectors ran on the
  same generated H.264 Fluent and 7680 × 2160 HEVC Clear setup as
  staging. The first confirmed Clear measurement owned the identified
  native box (3160, 880, 3224, 944). One lookup sufficed.
- **Brief view and exit.** Reordered 1024 × 288 Clear video used
  scripted object detections and a simulated reader clock. A face
  appeared on just one 100 ms sample. Matching began after the visit
  closed for quiet. Only the person got a decision, even with tags
  on a dog and a vehicle. In another run Fluent lost its active member
  while a lookup was held. The result still belonged to the earlier
  Clear packet and segment.
- **Later evidence.** A small face and turned head gave way to a
  match in the next chunk. Another person kept the better unmatched
  view despite a later weaker view. Both selected observations came
  from 2600 ms. Tests checked the staged native bounds exactly against
  the returned crop-local box. Compression could move the detected
  tag center one pixel from the drawing.
- **Ownership and ambiguity.** Two walkers reversed screen order.
  Six overlapping heads were withheld. The initial left track matched
  on the right. The other remained unmatched. A weak bystander blocked
  three views. A weak association broke identity reuse on the same
  track. A person without a face stayed anonymous. A score tie and
  a usable miss followed by a match both withheld the identity and crop.
- **Rejected intervals.** A substituted timestamp, swapped track key,
  face outside the owner region, changed gallery between requests,
  timeout and reader reset returned no candidate. The original visits,
  members, observations, paths and outbox stayed intact. No face rows,
  evidence, reviews or alerts were created.

The 202 camera regression checks included the paired selector, shadow
restrictions, pilot timing, Clear recovery and visit history. All passed,
as did 15 matcher and socket tests. The test environments reported
Starlette and Pydantic deprecation warnings. See the
[repeat command](../../../services/camera/README.md#recognition-within-clear).
These checks establish ownership on generated inputs. They do not measure
real recognition accuracy, sustained matching cost or safe publication.
No household data, real gallery, device access or deployment.

### Atomic visit revisions

CAM-25c, 2026-12-23 UTC, camera 0.35.13. The [offline writer](../../../services/camera/README.md#atomic-visit-revisions)
published complete Clear intervals from generated video to disposable
PostgreSQL 15. Each success advanced the same visit by one revision.
The feed retained the original event position and exposed one
history-only amendment. The [publication tests](../../../services/camera/tests/test_visit_publication.py)
used independent database connections, a simulated reader clock,
scripted detections and the supervised CPU replay adapter.

- **One report.** A quiet-closed visit gained a dog alongside the
  person. Both Clear members had independent three-point paths. The
  original Fluent observation and path remained in storage. Detail,
  paths, activity and recap returned the current subjects. The earlier
  notice stopped resolving and the fake publisher had no second send.
- **Long activity.** The [92-second simulation](../../../services/camera/tests/test_visit_replay.py)
  carried 914 person measurements and 14 for an animal arriving after
  90 seconds. Clear supported a dog refinement. Fewer than 100
  observations were needed. The person path retained 128 points
  spanning 91.3 seconds. The dog kept all 14 points spanning 1.3 seconds.
  A separate case withheld a denser path with a missing middle sample.
- **Order and edits.** Two complete intervals under one ID finished
  staging at the same revision. Publishing the second first and then
  retrying the first against fresh history kept the second, an active
  third arrival, a gap and an independent HA signal. The third track
  continued recording. A second decode of the same interval could
  never supersede the winner. A split, a seeded owner correction,
  a late neighbor, incomplete copies, no gain, capacity exhaustion,
  a mask change, a reset and stale writers all kept the current result.
- **Atomicity.** A failure after the outbox insert rolled back the
  members, observations, paths, revision and cursor. A retry committed
  once. Expiry inside the transaction also rolled back. A separate
  reader saw only the old report before commit. A detail request
  paused after reading the header still saw its original members
  after commit. The next read saw both new members. Old path requests
  failed the revision check.
- **Guarded recognition.** The [synthetic face cases](../../../services/camera/tests/visit_faces_smoke.py)
  published after a quiet exit, with a better view in a later chunk,
  and from full-size 7680 × 2160 HEVC video using independent CPU
  detectors. Each saved result retained its Clear track, segment,
  native timing, crop and model and gallery revisions. The matching
  path belonged to the same Clear member. No photos, reviews or
  additional broker notices were created.

Across runs, 326 distinct camera checks passed. The 0.35.13 wheel
passed all 40 replay checks, including 11 publication tests, 19
staging tests and ten guarded cases. The broader checks included
visit history, settings, media, paths, tracking, spatial rules,
shadow restrictions and the isolated broker. The test environment
reported an existing Starlette test client deprecation warning.

The [upgrade check](../../../services/camera/tests/test_object_paths.py)
initialized an older schema twice without changing the original
visit. [Keep matching readers](../../../services/camera/EXTENDING.md#upgrade-or-revert)
after publication. Existing faces, spatial facts, media and regrouping
can veto replacement. Rechecking current gallery state, concurrent
review, retention, erasure and restore across both passes remains
[CAM-25d work](../../camera-integration.md#cam-25). This exercise
did not measure sustained matching cost or enable an integrated
worker, pilot, client update, live capture or delivery.

### Review and deletion during replay

CAM-25d, 2026-12-23 UTC, camera 0.35.14. The [generated rehearsal](../../../services/camera/README.md#review-and-deletion-during-replay)
used a disposable PostgreSQL 15 catalog, CPU replay and the same
synthetic face fixture and private guard as [recognition within Clear](#recognition-within-clear).
Only the evidence tests explicitly saved selected generated crops and
thumbnails. The queue still writes history alone.

- **Eligibility.** The [guarded cases](../../../services/camera/tests/visit_faces_smoke.py)
  recovered the exact Clear pictures for two useful misses on different
  segments of one track and a below-floor miss on another. Fluent,
  staging and an open visit with all three photos offered nothing.
  After quiet close the best useful crop yielded one review. Deleting
  it invalidated its proof. The other useful crop became available.
  Dismissing it left no review. A named result without its photo
  also offered nothing. A delayed photo save failed after visit erasure.
- **Concurrent decisions.** A second database connection tried to
  dismiss a face during publication. The review waited for the writer
  and rejected the old proof. A fresh proof worked. In the other
  order an owner correction survived a retry for a different interval,
  a split and deletion of the original profile. The old group could
  no longer use the offer. Deleting the corrected profile retired
  the photo, thumbnail, review and paths.
- **Publication.** A gallery edit after SQL inserts rolled back the
  entire report. So did loss of the guard. A missing listener withheld
  the unmatched result. A switch back to the legacy owner during a held
  lookup discarded both that interval and a completed result. The
  [socket tests](../../../services/face-recognition/app/tests/test_track_socket.py)
  checked the producer lock, both digests, contention with gallery
  writes and release on close and timeout. The hold is local and
  bounded. These checks did not simulate a stalled database commit.
- **Erasure.** A profile erased during a lookup could not leave a
  staged name. The face deletion hook also removed a published match
  and blocked its pending repeat. Another current visitor retained
  their review, photo and path. Both hidden Fluent person paths in
  the affected interval were removed because the streams cannot prove
  which one belonged to that visitor. Other intervals and classes
  survived. A 0.35.13 catalog without replay IDs used the broader
  writer run for cleanup after two initializations.
- **Retention and restore.** [Cleanup tests](../../../services/camera/tests/test_visit_cleanup.py)
  exercised edits, stop during decode, writer replacement, a missing
  inventory revision, mask changes, pause, expiry and restore with
  both passes present and a second result waiting. Expiry removed
  the entire closed visit. Restoring an exact visit fenced the pending
  result. Restoring older paths and photos at an unchanged visit
  revision respected a later 30-second deadline and mask withdrawal.
  Use the [current recovery procedure](../../../services/camera/README.md#recover-a-history-backup).

Across runs, 369 distinct camera checks passed, including 61 on the
0.35.14 wheel. The sound setup check skipped without its model and
passed twice with the pinned model. Both reruns logged an asyncio
child process warning. All 254 face service tests passed. Starlette
and Pydantic emitted deprecation warnings.

These checks cover isolated camera and matcher behavior. They do not
establish sustained recognition capacity, physical accuracy or client
behavior. See the [integrated worker checks](#guarded-two-pass-worker).
No live camera, USB, household data, real alerts or deployment.

### Guarded two-pass worker

CAM-25e, 2026-12-23 UTC, camera 0.35.15. The
[isolated commands](../../../services/camera/README.md#guarded-two-pass-worker)
used one generated camera, disposable PostgreSQL 15 and the pinned CPU
SSD. The [guarded rehearsal](../../../services/camera/tests/two_pass_smoke.py)
used the private face listener with synthetic detections and gallery
hits. Both readers and the supervised recovery child ran as processes.
There was no paired timing calibration. The successful comparisons
scanned every sampled preview. The failure checks used motion focus.

| Generated pair | Fluent scans through the amendment | Scan gaps | Preview overwrites by first report / later | Clear path points |
|---|---:|---:|---:|---:|
| Moving person on loopback RTSP, 540 × 320 and 2160 × 1280 H.264 at 5 fps | 46 | 0 | 0 / 0 | 23 |
| Paced files, 1536 × 432 H.264 at 10 fps and 7680 × 2160 HEVC at 20 fps, tiled and masked | 53 | 0 | 2 / 0 | 9 |

The source rerun and wheel gave the same counts. An earlier full-size
run had three overwrites in total. The file test substitutes only the
private input paths and uses a shared presentation clock. Repeated
keyframes put a one-second appearance between blank stretches. These
short samples do not establish sustained throughput.

- **History.** Each case first exposed one unnamed Fluent visit. One
  independent Clear track and a decision on its own picture replaced
  the displayed member. The visit ID, start and writer run stayed
  fixed. One reader opened per feed and a second writer was refused.
  The catalog contained one amendment and only history rows. No
  notice, broker publish, evidence row, saved still or clip appeared.
  The service entry point skipped broker connection and loop startup
  with a fake client. The ordinary pilot still made both calls.
- **Coverage.** Earlier smaller drawings missed a subject or retained
  fewer points. Both kept the first result. A separate loopback run
  exposed a 1 ms gap caused by the reader adjusting its clock. The
  [ring regression](../../../services/camera/tests/test_ring.py)
  distinguishes continuous source timestamps from an actual 1 ms
  hole. Only replay coverage uses that correction. The paired selector
  still declines the uncertain picture.
- **Fallback.** [Generated RTSP checks](../../../services/camera/tests/test_two_pass.py)
  exercised a missing main binding, duplicate endpoint and failed
  second detector startup. Each left one Fluent reader. Disconnecting
  Clear during recovery changed the epoch. Blocking its scan exhausted
  the 400 ms deadline. In both cases Fluent continued with at least
  six more observed frames, no scan gaps and no partial amendment.
- **Ownership.** A settings v1 revision without the option stayed off.
  Reinitialization retained the explicit opt-in and the old approval
  failed. Restart and pause during decode reaped the child, cleared
  the ring and queue and released the capture lock. Restart closed
  the old visit. Pause opened no reader. A separately published legacy
  revision returned capture to the guarded legacy path and preserved
  the completed history.

Across runs 400 distinct camera checks passed, including 147 against
the 0.35.15 wheel. The alignment CLI subprocess cleared `PYTHONPATH`
and initially found an older installation. All nine alignment checks
passed from the unpacked wheel. The API test client emitted a
Starlette deprecation warning.

Keep the pilot off. No hardware, real identities, physical alignment,
household inputs, client rehearsal, delivery or deployment. Optional
native object searches stayed off. [CAM-26](../../camera-integration.md#cam-26)
includes the agent checks below.

### Two-pass agent reads

CAM-26a, 2026-12-23 UTC. Camera 0.35.16 and the agent used generated
inputs and disposable PostgreSQL 15. Both API readers returned [one
current report](../../api-reference.md#two-pass-visit-reports). No client
UI, hardware, household input, deployment or real delivery was involved.

- **Worker.** Reran the [guarded pair](#guarded-two-pass-worker) with
  `HAVEN_CAMERA_TEST_REPORTS` pointing to a new private temporary file.
  The H.264 and HEVC runs retained 23 and 9 Clear points respectively.
  Neither had scan gaps. The full-size run lost three previews before
  the first report, none later. No media, notice or broker send. A separate
  restart case retained a closed Fluent-only visit. Out-of-order publication
  with a later arrival produced a mixed report after close.
- **Readers.** Passed the generated H.264 file to the [loopback camera
  fixture](../../../services/agent/tests/test_camera_visits.py) via the same
  variable in an isolated agent container. The dashboard and personal
  HTTPS routes read preliminary, improved and closed Clear snapshots of
  one ID. Identity search matched only after replacement. Activity and
  detail agreed on the visible clock. Each recap and history answer
  counted one visit. The phone needed people access to see or select
  an identity. No media meant no review, even for a reviewer.
- **Races and access.** Additional fixtures covered a hidden sound,
  obsolete route anchors, independent camera grants, kiosk denial, withdrawn
  evidence and an expired list cursor. A changed revision during the
  second path page returned 409. A missing cursor at the same revision
  returned 404. Separate [generated crop checks](../../../services/camera/tests/visit_faces_smoke.py)
  rejected a stale proof after publication, kept a correction across
  regrouping and checked mask changes, expiry and closed-visit eligibility.
- **Delivery.** The [fake recipients](../../../services/agent/tests/test_camera_alerts.py)
  used independent simulated authority, a loopback hint sink and a test
  clock. A person triggered an immediate alert. A Clear replacement and
  extra animal produced no alert or digest even on a later update. A
  second arrival earned its own slot on each recipient. Rewinding the
  cursor and closing the visit added none. A face decision after quiet
  hours could not retry an ordinary rule. An explicit live identity
  condition with a crossing passed at 29 seconds, failed at 30 seconds
  on evaluation or dispatch, and respected withdrawal before dispatch.
  The [generated policy feed](../../../services/camera/tests/policy_feed.py)
  also exercised presence, quiet hours, degradation and switchback.

Passed 350 agent tests and 122 distinct camera checks, including 66
against the unpacked wheel. A relative socket path broke the first
wheel harness. Repeating with an absolute path and a disposable Unix
socket broker passed, including the broker check skipped on source.
The test client emitted a Starlette deprecation warning. Also checked
Ruff, both Compose variants with example settings, shell syntax, queue
selection and documentation links. The [Android contract](../../../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a)
changed only in documentation. Keep the pilot off. Client refresh,
the combined rehearsal and release checks remain in [CAM-26](../../camera-integration.md#cam-26).

### Two-pass dashboard

CAM-26b, 2026-12-23 UTC. Built the static [dashboard](../../../services/agent/frontend/README.md#build-and-check)
and exercised [Camera visits](../../companion-pairing.md#visit-history-and-evidence-cam-08a)
in Chromium with intercepted requests. The [generated reports](../../../services/agent/frontend/tests/visits.js)
used the existing [agent contract](../../api-reference.md#two-pass-visit-reports).
No running agent, household data, deployment, device or delivery was involved.

- **One visit.** A simulated clock advanced the same expanded row from
  preliminary through improved, a second improved revision, mixed and
  complete. A separate closed first-pass report gained detail. One
  person with two observations counted as one track. A later vehicle
  had its own track. Names, crossings, route buttons and review offers
  followed the current observations. Older and unfamiliar stages kept
  the ordinary sequence. History alone required no image request.
- **Refresh and playback.** The applied query starts on page one and
  rebuilds the loaded pages. It can look one page farther for a displaced
  selection. A missing row closes detail. Checked a changed identity
  filter, unapplied edits, stale list and path cursors, a second path
  page with a new cursor and removal of measurements at the same version.
  Focus and the exact selected measurement survived a revision. A changed
  sample reset the position. Late responses lost to a manual refresh,
  another visit or a hidden page. Access loss cleared private history.
- **Separate evidence fixtures.** The two-pass worker remains history-only.
  A generated silent clip retained its paused position at 800 ms on the
  same member. Withdrawal released the URL. Refresh made a failed clip
  available for another explicit request. A new proof canceled a pending
  dismissal. Removed editing access closed a split confirmation. No
  automatic write or new grant. The first full run caught a duplicate
  URL release and a test racing a page load. Bound release to cancellation
  and waited for the older row before selecting it.

All 74 [browser cases](../../../services/agent/frontend/tests/dashboard.test.js)
passed with `npm run build` and `npm test`. Repeated the 11 two-pass cases
with `CAMERA_RENDER_DIR` set to a temporary folder. Reviewed the preliminary
and mixed reports at 320 and 1366 px with 100% and 200% text, reduced
motion and keyboard navigation. No horizontal overflow. The [coverage
inventory](../../../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
still has 20 pages and 135 groups. Checked 186 route references. The
phone UI, combined rehearsal and release checks remain in [CAM-26](../../camera-integration.md#cam-26).

### Fluent Coral with CPU Clear

CAM-26b1, 2026-12-23 UTC, camera 0.35.17. The
[guarded worker](../../../services/camera/README.md#guarded-two-pass-worker)
used generated inputs and a disposable catalog. Both simulations
replaced the delegate before startup. No physical USB access, household
inputs, delivery or rollout.

- **Fallback and recovery.** [Scripted replies](../../../services/camera/tests/test_two_pass.py)
  drove the real pool, scanner, tracker and visit writer on a controlled
  source clock. Initial startup failed. One reconnect served periodic
  and motion scans before losing the second tile. The worker retried both
  tiles on CPU. The visit kept the actual producer of each completed
  observation. No partial vehicle result survived. A scan 100 ms later
  was a gap and canceled that replay interval. CPU resumed at 400 ms.
  A second reconnect restored Coral in the same visit and run. The pool
  completed four simulated Coral scans and five CPU scans, with one gap.
  Both delegates closed. The first test design relied on native detections
  in a small tiled walk and timed out before reaching the fault. Fixed
  replies and timestamps make the exact failure point repeatable.
- **Independent replay.** The [generated H.264 rehearsal](../../../services/camera/tests/two_pass_smoke.py)
  used a separate ONNX session to simulate one warm delegate. The
  preliminary report came from Fluent. Two private CPU sessions
  handled Clear, which replaced the measurements once and identified
  the synthetic person on its own track. The visit ID and start time
  survived through switchback. The writer saved history alone. This
  checks routing and ownership. It gives no USB speed or accuracy measurement.
- **Labels and guards.** [Detector fixtures](../../../services/camera/tests/test_coral.py)
  matched the sparse ONNX and zero-based TFLite labels for person,
  ten animal types and five vehicle types. Unsupported classes stayed
  out. Clear retained masks, score, classes and scan policy and rejected
  a Coral backend. A second inventory camera could not enter the pool.

All three guarded rehearsals passed. Count overwritten previews
separately from gaps in processed samples. All overwrites here occurred
before the first report.

| Generated inputs | Fluent detector | Fluent scans | Overwrites | Gaps | Clear path points |
|---|---|---:|---:|---:|---:|
| H.264 loopback | Simulated Coral | 47 | 0 | 0 | 23 |
| H.264 loopback | CPU | 46 | 0 | 0 | 23 |
| Full-size pair with HEVC Clear | CPU | 53 | 2 | 0 | 9 |

Passed 125 camera tests from the checkout and repeated 28 against
the unpacked wheel with tests from the source archive. Checked both
Compose variants with synthetic settings, Ruff, shell syntax, queue
selection and documentation links. No image build. Keep the worker
off. See [generated overlap](#simultaneous-camera-activity) below and the
separate [physical comparison](../../next-steps.md#coral-load-check).

### Simultaneous camera activity

CAM-26b2, 2026-12-23 UTC, camera 0.35.18. The [paced comparison](../../../services/camera/README.md#compare-simultaneous-motion)
ran the same generated 24-second walk on one feed and three starting
together. Each had 240 Fluent previews, six outbound and six moving
return passes, and six moving bicycle passes. Same masks, dimensions,
codecs and sampling as the [earlier walk](#two-pass-coral-comparison).
One FIFO pool handled whole Fluent scans. Each feed had two CPU
sessions for Clear and one recovery slot. No extra searches. Two
threads continuously computed checksums on synthetic blocks through
drain. This was a scheduling comparison without a writer or pilot.

**Simulation.** A separate ONNX session seeded replies on a four-second
walk. The fake warm delegate waited at least 18 ms per tile and used
the exact generated image to look up a reply. A new focus crop used
ONNX, included in measured CPU. Each timed case started from the
same cache. No Coral hardware, speed or accuracy claim. CPU rows
used configured CPU at full rate. Discarded an initial attempt where
the sandbox denied asyncio socket wakeups. All rows below used
working local sockets.

**Monitoring cost.** Each pair ran once with the counters off, then on.
CPU core-seconds include readers and recovery and exclude model setup,
input generation and the competing threads. Person time is the worst
observed confirmation from first drawn visibility. Counts cover all
feeds. The last two columns show the slowest Clear rate during input
and longest drain after input across those feeds.

| Fluent | Feeds | Counters | CPU core-s | Person passes | Worst ms | Overwrites | Clear samples/s | Drain ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| CPU | 1 | Off | 197.68 | 12/12 | 401 | 0 | 12.88 | 1,752 |
| CPU | 1 | On | 198.30 | 12/12 | 406 | 0 | 13.95 | 1,566 |
| Simulated | 1 | Off | 144.80 | 12/12 | 375 | 0 | 11.61 | 1,711 |
| Simulated | 1 | On | 147.54 | 12/12 | 378 | 0 | 11.08 | 1,537 |
| CPU | 3 | Off | 496.61 | 27/36 | 1,398 | 319 | 9.93 | 2,220 |
| CPU | 3 | On | 494.43 | 27/36 | 1,427 | 321 | 9.88 | 2,364 |
| Simulated | 3 | Off | 402.66 | 36/36 | 920 | 95 | 10.90 | 1,806 |
| Simulated | 3 | On | 401.86 | 36/36 | 893 | 95 | 10.91 | 1,840 |

All moving bicycles were confirmed. No extra boxes, scan gaps, timeouts,
rate limits or backend switches occurred in these eight cases. Every
Clear replay finished with 240 samples and all moving passes. Each
monitored feed made 477 Clear image calls.
The rate uses validated samples divided by chunk service time for work
completed during input. Incomplete chunks at input end contribute only
to drain. Simulated runs needed three new CPU replies each for one
camera, then 25 and 23 for three. The end-to-end CPU differences ranged
from −0.44% to +1.90%. Per-frame confirmations varied with dropped
previews. These single pairs cannot separate monitor cost from scheduling
variation.

A separate counter check alternated off/on and on/off twice. Each block
sent 30,000 two-tile scans round-robin through the real pool with fixed
empty replies, a renewed motion window and no detector work. The
difference between median process CPU times was 5.81 microseconds per
scan. Reading and JSON encoding the three-camera summary took 45.7
microseconds of CPU on average in the median block of 1,000 reads.
No HTTP or storage work in that measurement.

**Per-camera results with counters enabled.** Wait includes one sample
per admission. First report uses one motion onset to the first matched
association per feed. Person latency uses all matched passes from
first visibility. A missed pass contributes no time. Backlog includes
the in-flight chunk and measures the distance from the input head to
the last validated cursor.

| Fluent | Feed | Wait samples | Mean / max wait ms | Image calls | First report ms | Returns | Worst person ms (n) | Clear samples/s | Peak backlog / drain ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CPU | Alone | 239 | 0.02 / 0.03 | 477 | 218 | 6/6 | 406 (12) | 13.95 | 3,916 / 1,566 |
| Simulated | Alone | 239 | 0.02 / 0.03 | 477 | 171 | 6/6 | 378 (12) | 11.08 | 4,129 / 1,537 |
| CPU | 0 | 132 | 94 / 127 | 263 | 321 | 4/6 | 1,305 (10) | 9.88 | 4,719 / 2,364 |
| CPU | 1 | 132 | 98 / 141 | 263 | 695 | 2/6 | 1,304 (8) | 10.11 | 4,710 / 1,914 |
| CPU | 2 | 132 | 93 / 128 | 263 | 394 | 3/6 | 1,427 (9) | 10.06 | 4,705 / 2,044 |
| Simulated | 0 | 207 | 52 / 76 | 413 | 242 | 6/6 | 889 (12) | 10.98 | 4,347 / 1,835 |
| Simulated | 1 | 208 | 52 / 87 | 415 | 205 | 6/6 | 893 (12) | 11.01 | 4,351 / 1,779 |
| Simulated | 2 | 207 | 52 / 95 | 413 | 279 | 6/6 | 580 (12) | 10.91 | 4,367 / 1,840 |

**Limit before expansion.** Each triple produced one overlapping motion
burst, 23.96 s on CPU and 23.86 s in simulation. Two or more outstanding
scans occurred in two and 17 separate periods respectively. All three
held slots for a total of 13.49 and 8.22 s. No camera starved. The
shared serial Fluent detector could not serve three full-rate feeds.
The single-feed work would require about 60 image calls/s for three.
Actual totals were 789 CPU or 1,241 simulated calls in 24 seconds.
CPU lost nine returns. Feed 2 had the slowest confirmed person on CPU,
feed 1 in simulation. Clear on CPU also fell just below 10 samples/s
on one feed with CPU Fluent. Before expansion, compare bounded parallel
CPU Fluent and recheck Clear headroom. Keep one-camera work moving
without changing scan policy, ownership or automatic recovery.

**Faults and access.** [Scripted scheduler tests](../../../services/camera/tests/test_coral.py)
verified FIFO order under a flood, expired and cancelled waits, and a
second-tile fault. Each of three scanners received three CPU fallback
scans and three rate limits before simulated Coral returned. The
[guarded history test](../../../services/camera/tests/test_two_pass.py)
counted ten calls to each detector, including two failed-scan Coral
attempts and the whole CPU retry. A rate-limited gap interrupted
the interval. [Private health tests](../../../services/camera/tests/test_shadow.py)
checked authentication, isolation from ordinary health and visits,
and reset on restart. [Counter tests](../../../services/camera/tests/test_load.py)
covered silence, brief overlap between polls, four active cameras and
10,000 renewals.

**Separate worker rehearsal.** Passed 155 checkout tests including
three [guarded history cases](../../../services/camera/tests/two_pass_smoke.py)
with a disposable catalog and synthetic gallery. All three confirmed
positive Clear sample, call and backlog counters and one timed
publication decision. The full-size CPU pair with HEVC Clear lost
three previews by first report and one later. Both H.264 loopback
cases (CPU and simulated Coral) had no overwrites. None had scan gaps.
Repeated 33 tests from the source archive on the unpacked 0.35.18
wheel. Checked Ruff, both offline Compose variants, shell syntax,
the operator example with mock HTTP, queue selection and links.
No image build, deployment, household access, USB or delivery.

### Two-pass phone

CAM-26c, 2026-12-23 UTC. The [companion tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/VisitHistoryTest.kt)
used Android 35 Robolectric and a local HTTPS fixture. Run
`./gradlew --offline :app:testDebugUnitTest --tests '*VisitHistoryTest.report*'`
from the companion checkout with the [test runtime](../../development.md#companion-development)
available. See the [Android record](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
for build and visual checks.

- **One visit.** The same history entry gained a second pass, another
  observation outside the original time range and a separate vehicle.
  A repeated stage still changed the report. Two sightings of one
  person counted as one track. A closed first-pass visit could improve.
  Missing, null and unfamiliar stages left the ordinary sequence.
  A temporary test of the previous client (`a56f5b3`) read the list,
  detail and measured path for every stage with its original decoder.
- **Access and ownership.** History alone fetched no media. Separate
  fixtures changed a face review proof, the owner of a still, a linked
  visit and the granted scopes. The phone discarded stale content and
  sent no review automatically. A shared display could not use a personal
  alert to open history. A failed refresh closed the view and recovery
  checked access again.
- **Measurements.** A stale path version prompted fresh detail. The
  same sample on the same anchored member retained its position.
  A replacement member started at its own first point. Manual refresh
  removed withdrawn measurements at an unchanged version.

No connected stack, installation, hardware check or real notification.
Keep the worker history-only in the [connected rehearsal](../../camera-integration.md#cam-26).

### Connected two-pass rehearsal

CAM-26d, 2026-12-23 UTC. Camera 0.35.18, PyAV 16.1.0 and the agent
checkout used generated files, a synthetic gallery and disposable
PostgreSQL 15. The database, agent and face containers had networking
disabled. The [driver](../../../services/camera/README.md#rehearse-two-passes-through-the-agent)
ran the guarded worker, private matcher and actual agent routes over
local sockets. No installation, live streams, USB, real recipients or
deployment. Keep processing off.

**One visit.** The 1536 × 432 H.264 Fluent file at 10 fps and
7680 × 2160 Clear file at 20 fps used the same file clock. A drawn
person appeared for four seconds, left for four and returned for
one. Only Clear carried the face marker. The detector used the pinned
CPU SSD for both simulated delegates, fallback and the two dedicated
Clear sessions. After Clear had decoded and scanned a sample the
second Fluent tile failed. The pool retried the whole scan on CPU.
Rate limiting left explicit gaps and discarded the unfinished Clear
interval. No partial face decision reached the first path.

| Clear codec | Simulated Fluent Coral scans | Fluent CPU fallback scans | Rate-limited gaps | Overwritten previews | Clear publications |
|---|---:|---:|---:|---:|---:|
| H.264 | 120 | 3 | 9 | 3 | 1 |
| HEVC | 121 | 3 | 9 | 2 | 1 |

On both runs the pool reconnected, the second appearance got a new
Fluent member and Clear replaced only that member. The first path
stayed anonymous. The face belonged to the new Clear path with matching
picture and decision timestamps. One ID, start time and writer run
survived. No evidence files, review offers, broker sends or alerts.
The outbox contained history alone.

The three [guarded controls](#guarded-two-pass-worker) ran without
injected loss. All reported zero scan gaps. CPU and simulated Coral
on loopback each retained 23 Clear points with no preview overwrites.
The full-size HEVC CPU control retained nine points. It overwrote two
previews by first report and one later.

**Agent and rollback.** The [offline agent](../../../services/camera/tests/connected_agent_smoke.py)
read the same list, detail and path anchors through the dashboard
and paired phone APIs. The report advanced from preliminary to
improved to mixed on closure. Earlier path versions returned 409.
Removing people access hid the name and kept the paths. Stopping
drained the replay queue and ring. Legacy permission remained denied
until explicit switchback with no pilot readers. The deletion hook
then removed the identity and its path. The other path remained.
The visit survived until one millisecond before the one-day test
cutoff. At expiry both APIs returned empty lists and 404 for detail
and paths. SQL retained no members, observations, paths or media.

The initial simulator created a new ONNX session on reconnect.
One run timed out and another opened a second visit. A diagnostic
run showed a 3.79 s event loop stall at reconnect and both readers
reopened. Real delegate startup runs in a separate process. Preparing
both substitutes before starting the file clock kept the pool retry
delay and the original reader deadlines. This tests routing and
recovery, with no measurement of physical startup or throughput.

**Review and evidence.** All ten [Clear review checks](../../../services/camera/tests/visit_faces_smoke.py)
passed separately with disposable evidence. Only the best eligible
unmatched image could enter review after closure. A stale proof failed
after publication. A correction survived regrouping. Mask and expiry
checks still applied at an unchanged visit revision. A gallery edit
rolled back publication. Losing the guard also invalidated a second
staged result. Deleting one profile preserved an unrelated review.
These tests attach generated evidence outside the history worker.

**Optional consumers.** Reran the [separate paired rehearsal](#connected-system-rehearsal)
with a virtual clock and generated inputs. All seven 112-second cases
kept both visitors, the vehicle and a dog arriving after 90 seconds.
Presence was synthetic, the scene model was a stub and recipient
transactions rolled back. With all options selected there were ten
recipient decisions and four scene calls. Turning off sound left eight
decisions. Turning off clips left zero scene calls. No dispatcher ran.

**Separate recording comparison.** Repeated the [paired panorama](#full-resolution-guarded-matching)
on the same seven seconds of painted subjects per mode. Only this
separate pilot admitted recording. The [test variation](../../../services/camera/tests/panorama_pilot_smoke.py)
let face batches take the decoder between 200 ms slices of one clip.
It kept the original encoder, ten-second recovery deadline and 750 ms
face deadline. Each replay made 65 scans, retained four paths and
reported zero scan gaps. Counts of usable views follow the short pass,
pausing walker and unidentified visitor, in that order.

| Clear codec | Saving | Usable views | Busy / timed out batches | Still pairs | First clip saved ms | CPU s | Camera peak KiB |
|---|---|---|---|---:|---:|---:|---:|
| H.264 | Off | 1, 3, 9 | 0 / 0 | 0 | — | 7.54 | 227268 |
| H.264 | Stills | 1, 3, 3 | 4 / 0 | 3 | — | 7.99 | 278384 |
| H.264 | Stills and clips | 1, 0, 0 | 13 / 0 | 1 | 1600 | 16.14 | 652940 |
| H.264 | Same, sliced | 1, 0, 0 | 0 / 4 | 1 | 1600 | 18.41 | 657060 |
| HEVC | Off | 1, 2, 8 | 0 / 0 | 0 | — | 7.69 | 264040 |
| HEVC | Stills | 1, 2, 2 | 5 / 0 | 3 | — | 8.45 | 316384 |
| HEVC | Stills and clips | 1, 0, 0 | 14 / 0 | 1 | 1600 | 18.37 | 683420 |
| HEVC | Same, sliced | 1, 0, 0 | 0 / 4 | 1 | 0 | 18.54 | 684020 |

**Keep clips disabled.** The first 1600 ms clip took 6.67 s on H.264
and 8.45 s on HEVC. Slicing recovered two poor views on H.264 and
finished in 9.20 s. HEVC reached 10.07 s including cleanup, reported
one recovery gap and published no clip. Both strategies missed usable
later views on both codecs. Stills alone preserved the later decisions
and one unknown review after close. The three still pairs took a
median of 585 ms on H.264 and 850 ms on HEVC from queue to publication.
The HEVC history and stills runs each discarded three stale samples.
The checks verified saved markers, silent video dimensions, owner
links, removal of matched files and survival of the unrelated review
through switchback and restart.

Each row measures one replay through shutdown, excluding generation.
CPU includes the camera process and reaped reader and decoder children.
RSS samples every 50 ms cover the camera process only and can include
allocations retained from earlier rows. The clip runs stopped after
the first interval with more work queued. These results cannot establish
sustained recording capacity. See the [follow-up](../../todo.md#camera-service-follow-ups).

**Checks.** Passed 140 distinct camera checks including the two
connected panoramas, ten review cases and both recording comparisons.
Passed 206 isolated agent tests covering alerts, reads, movement,
scenes, history and recaps. Fake recipient tests gave a new arrival
its own slot and suppressed repeat delivery on Clear replacement.
The seven optional consumer cases also passed on the updated driver.
Checked both tables against the logs, Ruff, shell syntax, queue
selection and documentation links. No changes to the service runtime,
paired contract or Android checkout.

### Two-pass release rehearsal

CAM-26e, 2026-12-23 UTC. **CPU 0.35.18 passed the isolated checks.
Keep processing off.** Linux x86-64, server runtime `7cfa53b`, generated
inputs and disposable PostgreSQL 15. The release change adds test code
and documentation only. Android stayed at `a7e8923`. No household inputs,
USB, GPU, installation, deployment or real delivery.

**Local artifacts.** These are SHA-256 values. Docker IDs identify local
images, which may change on rebuild. The agent and face tests mounted
the exported server code read-only over the cached dependencies.

| Artifact | SHA-256 |
|---|---|
| Local `services/camera/dist/cam-26e/SHA256SUMS` | `796843b003b400d857f0cb35c8d356a63b68b26486b3293524d0f4dd28c3efcb` |
| CPU 0.35.18 image ID | `0332cc23befe5b1e904e664be201f72f44b92dfa5799fc9e3e8ca5c11d597f0f` |
| CPU 0.35.18 compressed Docker archive | `b4f8ff0d7a9005a2a466439a0ac5c61f5193ceb0506e549217432e842e3581b4` |
| Source archive with CAM-26e checks | `c6ecabe79d92f56227e3f25bf48a873ad573545ffb223ae53e79dba192f54eae` |
| Wheel rebuilt from that archive | `47c5d555b99b385b49d7b7255487bc79deadcd19794ac0f250e68609c2568b26` |
| Previous CPU 0.35.4 image ID | `a8d248f49dd8594ff1c0eec61926c95e738677bb5b444375c3175611b133fdcc` |
| Test-only Coral 0.35.18 image ID | `88bef23139408465ebc2078adb726ceadcbf83517d119d580ca7c5301768a0fa` |
| Agent dependency image ID | `3d4295e743998b3e0b6e26400b907e899e365cfb36375fdc69457a440b6fff39` |
| Face dependency image ID | `49a89f8dc886f19f2cc0d6d9c1c714dc8ce355848d155b00756d4205160cf08d` |

Git ignores the local package directory. Check the manifest digest
above before running `sha256sum --check SHA256SUMS` there.
The independent default build passed verification of its saved image
configuration and nine layer digests. It ran as UID 1883 without the Coral
interpreter, native library or TFLite runtime. The two targets and
previous CPU image passed `pip check`. The CPU image used CPython
3.11.14, PyAV 16.1.0, ONNX Runtime 1.23.2 and NumPy 2.2.6. The
[kit](../../../services/camera/EXTENDING.md#first-run) manifest, settings
schema and API reference matched the unpacked wheel on CPython 3.10.12.
Compared with 0.35.4, the settings schema added only `clear_replay`
defaulting to false. Profiles, inventory, model pins, notices and
generated routes matched apart from version numbers. Response fields
are covered by the [reader checks](#two-pass-agent-reads).

**Upgrade and stop.** Ran the [image rehearsal](../../../services/camera/README.md#rehearse-an-upgrade-and-rollback)
from 0.35.4 with synthetic HA and sound. Seed 42 matched and two
migrations preserved revision 1 and its checkpoint. A generated burst,
six HA classes and one alarm produced one visit. After edits and pause
at revision 6, the previous worker could not claim the lease. Following
shutdown, dump, restore and read key rotation, it read the same compatible
shadow history, moves and change cursor. Both masks and pause held.
The old key and unsafe restore failed. The agent rechecked setup,
sound and visit grants. A separate generated RTSP pair on an internal
bridge passed both setup routes, CPU scans and pause.

The [operator commands](operator.md#disposable-command-checks) validated
the paused RTSP example with two masks. The incomplete preflight exited
1 and matched the blocked report byte for byte. Kokoro listed 16 services
without shadow. Ran only the three isolated shadow services from a
temporary project. Private health reported six CPU scans from 13 samples,
zero gaps and zero overwrites. Stop took about one second and the
supervisor exited with code 0. Verified the dump, matching media archive
and checkpoint checksums. Restored on a second empty PostgreSQL server.
Revision 1 and one visit survived with no damage, orphans, media or
pending notice.

**Emergency stop.** The [guarded failure test](../../../services/camera/tests/test_two_pass.py)
stopped the worker during Clear recovery, restarted it, then published
a pause during the next decode. The capture lock stayed held through
shutdown. The child exited, both readers drained and the ring and
queues emptied without publishing the interrupted result. Restarting
paused left zero writers, no legacy permission and no broker sends.
The earlier Fluent report survived.

**Switchback and erasure.** With the supervisor stopped, the CLI imported
an enabled two-pass CPU revision, an eligible unmasked legacy revision
without the flag, then pilot and pause. Direct switchback from pause
failed with exit 2 and left revision 4 active. The old CLI accepted the
legacy draft and refused the two-pass flag. Never run 0.35.4 against
two-pass history. It predates the view that hides superseded members.
Keep the [current guard, readers and cleanup](operator.md#rollback-and-switchback).

All three [guarded checks](../../../services/camera/README.md#guarded-two-pass-worker)
passed from the final source archive. H.264 loopback on CPU and simulated
Coral each retained 23 Clear path points without overwrites. Full-size
HEVC on CPU retained nine and overwrote two previews before the first
report. All three had zero scan gaps.

The [CPU loopback test](../../../services/camera/tests/two_pass_smoke.py)
backed up a closed visit after guarded switchback. It then erased the
synthetic profile in the camera catalog and checkpointed the newer
revision. The old dump contained a named decision and two paths, one
superseded. In an empty database, each of two `init` and `history-restore`
passes retained the erasure fingerprint and removed the obsolete visit
from view. No members, observations, paths, decisions or outbox entries
remained. Recovery discards the stale revision. It cannot reconstruct
the newer anonymous report or restore the separate gallery.

**Readers.** Passed 50 current agent tests for visits, history and
recaps with the generated preliminary, improved and complete reports.
One additional compatibility test used unchanged agent code from
`ac90fc9` with assertions for the older response. Both API routes
kept one visit, served the replacement path and rejected stale versions.
The phone still needed people access for identity. The older agent
omitted stages. After replacement its detail ended about 200 ms later
than the list on both routes. The current reader aligned both times.
See the separate [dashboard](#two-pass-dashboard) and [phone](#two-pass-phone)
simulations.

**Measured limits.** The [virtual day](../../../services/camera/tests/day_replay.py)
in the CPU image drove three main and preview pairs at 10 Hz. Each
reader received 863,200 of 864,000 packets after eight ten-second
stalls. Each preview rejected eight stale packets, replaced 258,951
waiting samples and flushed nine. At most one waited per feed.
Each ring reached 20,000,000 bytes and emptied on stop. Peak process
RSS was 97,828 KiB. This measured buffers without decoding or inference.

One [CPU benchmark](../../../services/camera/EXTENDING.md#first-run)
per image returned identical results across six policies. On 24
generated panoramas the ungated two-tile scanner found 20/21 people,
12/18 animals and 17/18 vehicles with zero false positives and four
unsupported parcel examples. Scan p95 was 51.15 ms on 0.35.4 and
52.60 ms on 0.35.18. Process peak RSS across all policies and ring
work was 256.7 and 257.3 MiB respectively. Other tests ran concurrently.
These short runs cannot establish a speed change or sustained capacity.

**Coral stays test-only.** The [device-free check](../../../services/camera/README.md#coral-image-and-device-free-check)
passed on the optional target. Runtime 14 loaded with CPython 3.9.23,
NumPy 1.26.4 and TFLite Runtime 2.11.0. Swapped models failed and
the TFLite CPU control detected the generated person.
Delegation failed without a device. Three simulated cameras each made
three ONNX scans and hit three rate limits through loss and reconnect.
The unmodified shadow worker with Coral preferred reported degraded
CPU coverage with seven scans, six rate-limited gaps and zero timeouts
from 13 samples. Keep the independent CPU image. Runtime terms,
Python 3.9 support and [physical load](../../next-steps.md#coral-load-check)
remain open. No Coral binary was included in the CPU archive.

**Regression checks.** All 553 camera tests passed on the first
unpacked wheel with the source archive's tests, isolated PostgreSQL
and Mosquitto sockets, CPU models, loopback and generated walks.
Starlette warned about deprecated HTTPX use in its test client.
All 85 wheel files matched the final build byte for byte. The only
changed test file was the separate two-pass driver, rerun in all
three configurations above. Three queue tests, Ruff, shell syntax,
documentation links and package checksums passed.

### Local event recording experiment

2026-12-23 UTC after CAM-26e. The original experiment in `5be50d8`
used the camera package's PyAV 16.1.0, generated unmasked video and a
temporary local directory. It exercises the [new architecture](../../camera-integration.md#local-event-recording)
without changing the 0.35.18 runtime.

| Input | H.264 | HEVC | Preserved in the local Matroska recording |
|---|---:|---:|---|
| Matroska | 340/340 | 340/340 | Compressed packet bytes, relative picture times and decoded RGB |
| MPEG transport stream | 340/340 | 340/340 | Relative picture times and decoded RGB after container framing changes |

Each input contained 38 seconds at 10 fps, 128 × 72, with reordered
pictures and closed groups every two seconds. A simulated clock drove
the existing 28 s / 64 MiB packet ring. Confirmation at 5 s requested
two seconds of pre-roll. The preceding keyframe started at 2 s. The
test copied packets in decode order through a scripted tail ending at
36 s, without decoding or encoding pictures in the copy loop. The
first five seconds had already aged out of the ring by then.

After closing the file and clearing the ring, the test decoded a
reference, removed the input and reopened the 34-second recording.
All four cases retained a single video stream and matched each
reference frame and its relative timestamp. Passed 16 offline tests
including the ring and ingest buffer tests.

The experiment used the input stream as a codec template in the same
process. The [single-reader check](#single-reader-event-recording)
below replaces that test with separate reader and writer children.

### Single-reader event recording

CAM-27a, 2026-12-23 UTC. Camera 0.35.19 with PyAV 16.1.0 and CPython
3.10.12. Run the [offline checks](../../../services/camera/README.md#local-event-recording)
from the camera checkout. The [generated tests](../../../services/camera/tests/test_event_recording.py)
use private temporary files. There is no recording setting or pilot change.

| Generated input | Silent MP4 result |
|---|---|
| H.264 and HEVC from Matroska | 340/340 pictures each. Identical compressed payloads, relative PTS and DTS, durations and decoded RGB. |
| H.264 and HEVC from MPEG-TS | 340/340 pictures each. Identical relative PTS and DTS, durations and decoded RGB after Annex B conversion. |
| H.264 at 30000/1001 fps with AAC | One supervised open, 45/45 pictures, 3,003 ticks per picture at 90 kHz, no audio stream. |

For each 38 s input the private reader sent compressed packets, original
duration ticks and parameters through its pipe. The test decoded a
reference separately and removed the source **before** starting the
writer. A simulated arrival clock drove the normal buffer at 10 fps.
Confirmation at 5 s requested review from 3 s. The first stored key
at 2 s gave one second of lead-in. The writer drained the prefix,
continued through 36 s and finished after the 28 s ring had evicted
the beginning and the test cleared the rest. Reopening the files
matched all 1,360 reference pictures, including reordered frames.

The short tests also covered a mid-group join, missing packets before
a key, a reconnect with a fresh clock and changed sequence headers on
both codecs. A stale 128 × 72 demuxer size gave way to 160 × 96 in
the new segment. The writer kept the decode chain through complete
eviction from a one-second ring and still detected loss. A stop after
only the 0 and 300 ms pictures left 100–300 ms missing. Queue limits
charged setup bytes and resumed on a key. A total file cap one byte
short of the second completed segment discarded the whole attempt.
Mask refusal, cancellation, writer timeout, supervisor stop and slot
reuse passed.

All 11 recording tests passed. Offline camera discovery ran 564 tests
with 323 passes and 241 skips for optional databases, models and
opt-in fixtures. Three queue tests passed.

**Limits.** The inputs used closed groups and known timing. Files are
temporary and have no visit binding yet. This check does not establish
durability, full-size throughput, post-event analysis or client playback.
No live cameras, physical USB, SMB, deployment or real notifications.

### Visit recording recovery

CAM-27b, 2026-12-23 UTC. Camera 0.35.20, CPython 3.10.12, PyAV 16.1.0
and disposable PostgreSQL. The [storage tests](../../../services/camera/tests/test_recording_store.py)
use a temporary private volume and generated Fluent and Clear streams.
Repeat them with the [storage procedure](../../../services/camera/README.md#visit-recording-storage).

| Case | Observed result |
|---|---|
| H.264 and visit revision | The recording kept 500 ms of keyframe lead-in. The Clear publisher replaced the entire Fluent member set, leaving one visit and the original recording UUID. Reinitializing the catalog and restarting the writer preserved the packet times and decoded pictures. |
| Reordered HEVC | Dropping the 1,300 ms packet left holes at 1,300–1,400 and 1,600–2,000 ms. Both intervening pictures survived. Two segments reopened with the same pictures, ticks and epochs. With no usable prefix the entire review window was missing. |
| Simultaneous reservations | Two visits shared 700 ms of review time. The later recording published first. The store rejected attempts to swap the recordings at publication or read time. Erasing the first visit's media left the second recording readable. |
| Budget and interruption | Volume, camera and clip quotas, outstanding reservations, the free-space floor before and after writing, a short segment and simulated ENOSPC all preserved visit history. Expiry counted the stored lead-in. |
| Restart | Closing the database connection with a partial file or after directory rename left no readable recording. Reconciliation removed both abandoned attempts and an orphan link without following it. Losing the reply after a successful commit kept exactly one readable recording. |
| Withdrawal | A changed mask, a manual split, track or visit erasure, history expiry and damage to one segment withdrew the original. A failed unlink succeeded on retry. Erasure during staging and writer replacement prevented publication. |
| Restore | Replayed a newer history checkpoint over earlier media rows, recording rows and private files. The erased recording stayed gone and the retained one expired at the shorter deadline. |
| Client isolation | The private visit detail and recap exposed no original. In-process HTTP evidence requests for the recording and segment UUIDs both returned 404. The packaged API and event reference matched 0.35.18 apart from version numbers. |

All 582 camera tests passed, including 18 new storage checks. Each group
used its own disposable database after concurrent supervisors correctly
refused to share a database lock. The source archive and wheel built.
All 57 recording, evidence and history checks passed again against the
unpacked wheel. Ruff and the three queue tests passed.

**Limits.** Capture and publication used the library directly. The Clear
revision test used the existing replay machinery with scripted detections.
There is no automatic trigger, deferred job, playback derivative or new
client grant. The crash tests simulated interruptions on local disk.
Power loss and sustained write capacity remain unverified. No household
inputs, physical USB, SMB, deployment or real notifications.

### Guarded event recording

CAM-27c, 2026-12-23 UTC. Camera 0.35.21, CPython 3.10.12, PyAV 16.1.0,
ONNX Runtime 1.23.2 and disposable PostgreSQL. Repeat the
[generated checks](../../../services/camera/tests/test_visit_recording.py)
with the [guarded recorder procedure](../../../services/camera/README.md#guarded-event-recording).
An isolated pilot held the local capture lock and used private temporary
storage. Both settings and inventory masks independently blocked opt-in.

| Paced input in the camera suite | Fluent | Original Clear video |
|---|---|---|
| H.264 over loopback RTSP, CPU with motion and focus | 25 scans, no preview overwrites or gaps. First report 303 ms from motion. | 31 packets and 15,846 bytes at peak. No writer drops. Four missing intervals totaling 801 ms. |
| Generated HEVC file, simulated Coral with a separate CPU SSD session | 53 tiled scans, two preview overwrites, no scan gaps. | 42 packets and 344,250 bytes at peak. No writer drops. The requested pre-roll began 1,400 ms before available video. |

Both cases opened each reader once. The initial report was visible
while the recording was still private and unfinished. The final report
stayed on the same visit at `first_pass_only`. Silent MP4 segments
decoded after publication. No Clear detector, recovery call, Clear scan,
paired clip encoder or face request ran at any point. The broker stayed
offline and every revision stayed in history. The HEVC fixture used a
7,680 × 2,160 main stream and a repeated pose on Fluent. The whole-frame
trial did not confirm that pose. The passing run used the existing
panorama tiles and scanned every sample. The quiet timer closed the
visit after both files ended.

The timed tests used generated packets and scripted detections with
the normal tracker, visit writer, reservation and muxer.

- A single tentative box created no visit or file. A person confirmed
  at 3.5 s, then an animal and a vehicle arrived during separate quiet
  periods. The final match at 35.2 s fell between SQL heartbeats.
  A six-second ring yielded continuous review from 0.5 to 38.2 s with
  500 ms of keyframe lead-in and no dropped packets.
- A ten-second visit limit produced a linked continuation. Independent
  recordings covered 0.5–15.5 s and 10.5–17.5 s without gaps. With
  20-second tails, a third simultaneous request kept its report and
  incremented the busy count. The first two recordings finished.
- With the muxer held, the test queue stayed at 64 packets within
  64 KiB. More than ten visit revisions committed during the stall.
  After 96 packet drops the recording resumed on the 16 s keyframe.
  The index preserved the gap. Blocking the free-space check also let
  Fluent advance. Low space, duplicate endpoints and a simulated writer
  timeout each preserved a single report without retrying on heartbeats.
- A pause during writing reaped the child and discarded staging before
  releasing the lock. Restart closed the interrupted visit as history.
  Guard loss during sealing prevented publication and left no original.

All 594 camera cases passed across the 592-test suite and two additional
cases for guard loss and long overlapping tails. The source archive and
wheel built. All 49 recording, storage and two-pass checks passed against
the unpacked wheel. Compared with 0.35.18 the settings schema added only
`local_recording`, default false. The API and event reference changed
only in version numbers. Ruff, the README example, local links and the
three queue tests passed.

**Limits.** These timings are individual synthetic runs. Missing review
time includes unavailable startup footage and clock gaps. A zero drop
count alone cannot prove full coverage. There is no deferred analysis
or client playback of originals yet. Sustained disk capacity and hardware
timing remain unverified. No household inputs, physical USB, SMB, live
access, deployment or notifications.

### Recorded replay

CAM-28a, 2026-12-23 UTC. Camera 0.35.22, CPython 3.10.12, PyAV 16.1.0,
ONNX Runtime 1.23.2 and disposable PostgreSQL. Repeat the
[generated cases](../../../services/camera/tests/test_recorded_replay.py)
with the [recorded replay procedure](../../../services/camera/README.md#recorded-replay).
Both paced runs used the pinned CPU SSD for Clear. Each reader opened
once and neither stalled. The first report remained visible and its
closed revision stayed unchanged. No face requests or delivery.

| Paced input | H.264 loopback RTSP | HEVC file, 7,680 × 2,160 |
|---|---:|---:|
| Fluent detector | CPU, motion and focus | Simulated Coral, tiled CPU session |
| First report from motion | 269 ms | Motion disabled |
| Fluent scans / overwritten previews / scan gaps at publication | 25 / 0 / 0 | 53 / 2 / 0 |
| Peak writer packets / bytes | 34 / 18,065 | 42 / 328,659 |
| Dropped packets / missing review time | 0 / 801 ms | 0 / 1,400 ms |
| Stored bytes with index | 62,767 | 611,793 |
| Clear samples / CPU calls | 38 / 38 | 34 / 68 |
| Peak observed queue age | 1,644 ms | 6,852 ms |
| Enqueue to completion | 1,740 ms | 6,881 ms |
| Observed queue drain | 1,706 ms | 6,834 ms |
| Process / reaped child CPU time during replay | 5.61 / 0.42 s | 19.72 / 4.87 s |

Peak age samples the oldest pending job, including active work. Drain
starts at the first nonempty poll. Completion includes time before that
poll. CPU seconds include concurrent work in the test process and exclude
detector startup. Both jobs were partial. The missing intervals matched
the private indexes. The HEVC pre-roll started before available video.
The 20 fps original produced 10 samples per recorded second, even when
processing took longer than playback.

**Reader protection.** An initial attempt constructed the two Clear
sessions on a background thread during the first job. The event loop
paused for 3.83 and 3.80 seconds. Both RTSP readers crossed the three-second
stall deadline and reconnected even with a longer generated stream.
Loading both sessions before opening the readers fixed the reset. A
simulated model setup failure left the recording readable and pending.
A healthy restart replayed it without any live packets.

The controlled-clock cases used real muxing, decoding, scanning, tracking
and SQL with scripted detections.

- A visit still settling at 39 seconds had no job. A separate closed
  visit waiting on a 20-second tail also had no job. The 37.7-second
  HEVC review retained all 377 scheduled pictures after eviction from
  a six-second ring. UTC anchors and reordered packet numbers matched.
  A person, an animal and a vehicle produced separate confirmed tracks.
- With a two-job test cap, capture interrupted replay. All three originals
  published without drops or gaps. Two jobs finished and the third was
  skipped. Peak pending age reached 1,086 ms. Drain took 1,570 ms.
- A stop after three samples left one pending job. A new writer with an
  empty ring replayed all 60 samples. Another restart did no work.
  A transient timeout succeeded on retry. Three successive timeouts
  ended in failure with the original and first report intact.
- A settings change cancelled queued work. Blocking media prevented
  opening it. Erasure after one sample removed the job and files. A
  visit revision change at commit rejected the result.
- A missing reordered picture left gaps at 1,300–1,400 and 1,600–2,000 ms.
  The tracker restarted across each hole. Both intervening pictures
  survived. An entirely missing six-second interval yielded zero samples.

All 609 camera tests passed across nine disposable databases, including
15 new replay checks. The source archive and wheel built. All 70 replay,
recording, storage and Clear tracking tests passed again against the
unpacked wheel. Compared with 0.35.21 the schema added only
`recorded_replay`, default false. The generated API and event reference
changed only in version numbers. Ruff, README examples, changed links
and all three queue tests passed.

**Limits.** These short trials establish recovery and bounded admission.
They cannot establish sustained capacity for consecutive full-size events.
The worker emits provisional updates only. Publishing tracks, recognition,
timed annotations and client playback remain open. No physical USB, SMB,
household access, deployment or real notifications. Keep the pilot off.

### Recorded reports

CAM-28b, 2026-12-23 UTC. Camera 0.35.23. Repeat the
[recorded report checks](../../../services/camera/README.md#recorded-reports)
with generated originals, disposable PostgreSQL, a private broker and
the synthetic face listener. Both paced runs used the pinned CPU SSD
on Clear. Each reader opened once without stalling. Each visit gained
one history-only amendment with timed boxes. The original stayed
readable and the closed visit kept its ID and clock. No notice.

| Paced input | H.264 loopback RTSP | HEVC file, 7,680 × 2,160 |
|---|---:|---:|
| Fluent detector | CPU, motion and focus | Simulated Coral, tiled CPU session |
| First report from motion | 259 ms | Motion disabled |
| Fluent scans / overwritten previews / scan gaps at publication | 25 / 0 / 0 | 53 / 2 / 0 |
| Peak writer packets / bytes | 35 / 18,113 | 42 / 328,659 |
| Dropped packets / missing review time | 0 / 799 ms | 0 / 1,400 ms |
| Stored bytes with index | 62,723 | 611,793 |
| Clear samples / CPU calls / confirmed matches | 38 / 38 / 22 | 34 / 68 / 9 |
| Peak observed queue age | 1,633 ms | 6,806 ms |
| Enqueue to completion | 1,675 ms | 6,902 ms |
| Observed queue drain | 1,670 ms | 6,866 ms |
| Process / reaped child CPU time during replay | 5.35 / 0.41 s | 19.65 / 5.06 s |

Both private jobs remained partial. Missing time matched the index.
The useful measurements covered the activity in each case. In a
separate three-event burst, capture interrupted replay once. All three
originals survived. The two admitted jobs published and drained in
1,753 ms with peak age 1,251 ms. The third kept its first report.

**Timing and publication.** An early paced H.264 run kept the first
report. The [controlled tests](../../../services/camera/tests/test_recorded_replay.py)
reproduced a false track break during a 1 ms reader clock adjustment.
The index and tracker now count that millisecond only with exact
adjacency in presentation ticks. Shortening the duration by one tick
preserved the gap. A missing reordered HEVC picture still split tracking.

- A 37.7 s HEVC visit scanned all 377 pictures after ring eviction.
  Inconsistent animal and vehicle locations prevented replacement.
  Ambiguous assignment also left the original report and no series.
- A separate HEVC visit gained a dog and truck with 37 measured boxes
  each. The person path restarted at +3,300 ms after a missed detection
  at +3,200 ms. Times, scores, centers, feet and stroke starts matched
  the packet index and paths, including reordered frames. Reopening
  the same original produced identical decoded frame checksums.
- A second reader saw no partial rows during a failed write. Retry
  produced one amendment. A failed gallery hold, expiry during the hold
  and erasure after lookup prevented publication. A simulated correction
  in the review ledger survived stale replay and removal of the old
  profile. Erasing the current profile removed the original and series.
  This mode saves no stills and offers no new review action.

**Guarded recognition.** All 22 [visit matcher checks](../../../services/camera/tests/visit_faces_smoke.py)
passed. In the two new recording cases the listener used synthetic
markers. On HEVC there were no requests before closure. A turned face
and a tiny crop preceded a match on the exact +3,200 ms box. The gallery
received one query. Profile erasure removed paths, video and boxes.
Conflicting usable H.264 views stayed anonymous. A separate scripted
weak bystander blocked head selection and measured boxes during overlap.
The later segment had no inherited name.

All 618 camera tests passed across nine disposable databases. The source
archive and wheel built. All 102 recording, replay, path and publication
checks passed again against the unpacked wheel. The generated settings
schema was unchanged from 0.35.22. Only version numbers changed in the
generated API and event reference. Ruff, both README settings examples
with optional recognition, changed links and the three queue tests passed.

**Limits.** These individual runs do not establish sustained capacity
or recognition accuracy. See the [private annotation layout](design.md#recorded-annotations)
for playback work. No client playback route yet. No household input,
physical USB, SMB, deployment or real notifications. Keep the pilot off.

### Recorded playback

CAM-29a, 2026-12-23 UTC. Camera 0.35.24 and the agent. Repeat the
[generated playback checks](../../../services/camera/README.md#recorded-playback)
with disposable history, private media and the camera extras. Feed the
export to the [agent tests](../../../services/agent/tests/test_camera_visits.py)
over loopback with a temporary pairing database. Keep camera alerts off.

**Camera and timing.** The [playback tests](../../../services/camera/tests/test_playback.py)
covered both original codecs and reopened each generated MP4 in PyAV.
The HEVC review started 500 ms after the decode keyframe. Its two parts
covered 0–5,000 and 5,000–6,000 ms. Decoded brightness and presentation
times matched the original pictures in both parts, including when
requesting the second part first. A repeated request after publication
returned identical media. The original checksum stayed unchanged.

- Pending analysis returned clean coverage and empty measurements.
  The next revision had 59 exact person boxes from +100 ms. An exhausted
  H.264 analysis still left a playable tail. Removing a path at the
  same revision removed its measurements. The simulated review ledger
  retained the measured segment after a correction and profile removal.
- A missing reordered HEVC picture left gaps at 800–900 and 1,100–1,500 ms.
  Three independent MP4s contained exactly the remaining pictures.
  A separate six-second visit with no video had one gap and zero parts.
  A 7,680 × 2,160 HEVC source resized to 1,280 × 360. A controlled
  variable review clock and trims at both ends yielded 0, 91, 190, 291
  and 390 ms PTS with a 401 ms duration.
- Erasure during encoding withheld the bytes. Expiry at the deadline
  hid the reference before cleanup. Generic evidence reads stayed separate.
  Both agent prefixes served the generated pre- and post-amendment reports
  and identical full and partial bytes. Checked stale versions, corrected
  and dismissed identities, missing profiles, grants removed during
  transfer, kiosk denial, mixed credentials, invalid ranges, malformed
  boxes, gap crossing, hidden fields and rejection of Fluent anchors.

**Compatibility.** The existing dashboard reader accepted an added
reference. In a network-blocked page, Chromium 151 decoded the five-second
part and sought to four measured pictures in both directions. Returning
to the first picture reproduced its pixel value. In a temporary Android
checkout, two offline Android 35 Robolectric checks passed. The
[existing client](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
ignored the new field, retained old evidence and made no recording request.
Media3 parsed the generated part as a single silent AVC track and accepted
an 800 ms seek. No device decoder or new player UI was exercised.

**Builds and limits.** All 622 camera tests passed across nine disposable
databases. Built the source archive and wheel. All 29 focused checks passed
again against the unpacked wheel. The settings schema matched 0.35.23.
The generated private, pilot and review API references gained the two
reads. All 1,252 isolated agent tests passed excluding live memory review.
Two compatibility warnings came from an unavailable Qdrant version check.
Ruff, queue tests, changed links and 190 mobile route references passed.

Each read verifies the sealed set. A range triggers a new encode. These
results do not establish sustained throughput under concurrent recording
and analysis. Keep the pilot off. No household access, USB trial,
installation, deployment or real notification.

### Dashboard recording review

CAM-29b, 2026-12-23 UTC. Built the [static dashboard](../../../services/agent/frontend/README.md#build-and-check)
in a private temporary copy with Node 20.19.5 and Chromium 151.
Intercepted HTTP and WebSockets. Repeat the [browser cases](../../../services/agent/frontend/tests/dashboard.test.js)
from the frontend directory with matching dependencies installed.

```sh
npm run build
npm test
CAMERA_RENDER_DIR="$(mktemp -d)" node --test --test-name-pattern='^recording' tests/dashboard.test.js
```

- **Media and clock.** The [fixtures](../../../services/agent/frontend/tests/visits.js)
  pair a generated 640 × 360 silent AVC clip with 240 × 128 bars.
  Checked clean playback, decoded pixels under the two subjects, a
  leading gap, a 300 ms interruption, an adjacent join, forward and
  backward seeks, an entirely missing interval and a delayed report.
  The [player](../../../services/agent/frontend/src/routes/activity/Recording.svelte)
  holds one part and pauses at gaps. There can be a delay while loading
  a new part. Part changes and closing the view released the old URLs.
- **Drawing.** The [reader](../../../services/agent/frontend/src/routes/activity/recording.js)
  joins measured paths by member, anchor and exact sample time.
  A single point, two separate arrows, a later unnamed stroke,
  tentative animal type and class confidence stayed distinct. Browser
  playback can skip pictures. Checked the reported frame times across
  both passes and separately sought to the shared picture at 400 ms.
  A seek could briefly show new labels over the previous picture.
  Kept both layers hidden through repaint and checked again.
- **Rechecks.** Detail and index reads precede playback and seeks and
  repeat after nine seconds while open. The path still also rechecks
  paths. Exercised dashboard headers, independent clip and people access,
  mismatched identity, expiry, late transfer after hiding, revised
  analysis, stale version, replacement name, withdrawn path, malformed
  coverage and boxes, denial and outage. Changes discard the affected
  view. A new open starts clean. The text sequence and separate member
  evidence keep their existing access rules.
- **Generated camera export.** In a temporary browser check, mapped
  the [CAM-29a export](#recorded-playback) to simulated dashboard reads.
  The five-second part from HEVC played with its measured boxes.
  Sought to 100, 1,800, 4,900, 2,400 and 100 ms. The first pixel's red
  values were 47, 126, 79, 154 and 47. The normalized box left edge
  and height matched the index within 0.001 at each seek.

All 83 cases passed, including nine recording cases. Reviewed the path
still and overlays with reduced motion, keyboard input, 320 and 1366 px
widths and 100% and 200% text. No horizontal overflow. Compact numbers
leave room for the subjects at large text sizes and match the full
labels below. The [coverage inventory](../../../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
checked 20 pages and 190 route references. Phone playback remains open.
No household data, device install, physical trial, deployment or alerts.
Combined load, recovery and device decoding remain unverified.

### Phone recording review

CAM-29c, 2026-12-24 UTC. Used an isolated copy of the companion,
JDK 17, SDK 35, Robolectric native graphics and mock HTTPS on loopback.
Repeat from the companion checkout with the cached Android test runtime.

```sh
./gradlew --offline :app:testDebugUnitTest --tests '*.RecordingTest' --tests '*VisitHistoryTest.recording*'
python3 scripts/check-mobile-coverage.py
```

- **Same event.** The [recording tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/RecordingTest.kt)
  pair the dashboard’s generated silent AVC scene with the same
  6,300 ms clock. Media3 parsed the 640 × 360 track and accepted
  seeks to 400, 1,400 and 200 ms. Simulated callbacks exercised
  the [phone controls](../../companion-pairing.md#phone-event-recordings),
  the gap at 2,000–2,300 ms, the adjacent part at 4,300 ms,
  replay and backward seeking. Parts load individually. Each seek
  rechecks the report and index, even within the same downloaded part.
- **Drawing.** The [visit tests](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/VisitHistoryTest.kt)
  render Compose over a still decoded offline from the 400 ms picture.
  Checked the two boxes, numbered labels, tentative type, separate
  class confidence and measured time. The name disappears on a later
  stroke. A simplified path keeps separate starts and arrows even when
  only the recording index marks a break. A single point stays separate.
  Checked keyboard input, accessible slider actions, a 390 dp light
  layout, 320 dp dark at 200% text and an 800 dp dynamic color layout.
  See `app/build/reports/visits/recording-*.png`.
- **Privacy and recovery.** Checked the paired headers and full reads,
  no clip or people grant, local expiry rejection, stale version,
  changed name, withdrawn path, changed report, access lost during
  transfer, interruption and offline recovery. An older detail with no
  recording starts no recording read. Missing measurements leave clean
  playback. An empty interval or unsupported decoder leaves the sequence.
  A kiosk has no visit session. No new grants or dashboard requests.
- **Generated camera export.** In a separate temporary Android test,
  mapped the [CAM-29a export](#recorded-playback) to phone fields with
  a synthetic path version and no people access. Coverage stayed the
  same before and after analysis. The reader matched all 59 measured
  pictures across the 5,000 ms cut. Media3 parsed the first five-second
  part from HEVC. Its reported seek positions matched the sample starts
  at 100, 1,800, 4,900, 2,400 and 100 ms.

See the [companion build record](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
These tests simulate the decoder surface. Physical decoding, frame
release timing, resizing at part changes, playback stalls, touch,
TalkBack, system insets and interruption on a real phone remain open.
See the [combined rehearsal](#recording-and-review-rehearsal) for load
and recovery. No household media, installation, deployment, hardware
trial or alerts.

### Recording and review rehearsal

CAM-29d, 2026-12-24 UTC. Camera 0.35.24, CPython 3.10.12, PyAV 16.1.0,
ONNX Runtime 1.23.2 and disposable PostgreSQL 15. The
[repeat procedure](../../../services/camera/README.md#rehearse-recording-and-review)
uses generated inputs and private temporary directories. The camera
runtime, grants and default settings are unchanged.

**Paced capture.** The [load check](../../../services/camera/tests/recording_smoke.py)
starts both RTSP roles together for each 5 fps H.264 walk, with the
pinned CPU SSD, motion and focus on Fluent. Each pilot has its own
process, database, volume and guard. Two independent CPU tasks compute
checksums throughout. The 540 × 320 preview contains 23 person frames.
Clear is 1,080 × 640. Each pilot requested the longest available part
during replay, then opened it at the current revision.

These figures are from the unpacked wheel. Times are milliseconds
unless marked otherwise. The last three columns are the same burst.

| Measure | Single | A | B | C |
| --- | ---: | ---: | ---: | ---: |
| Confirmed person frames | 22/23 | 22/23 | 22/23 | 22/23 |
| Fluent scans / overwrites / scan gaps | 25 / 0 / 0 | 25 / 0 / 0 | 25 / 0 / 0 | 25 / 0 / 0 |
| Motion onset to first report | 312 | 272 | 274 | 286 |
| Writer peak packets / bytes | 36 / 18,161 | 35 / 18,113 | 34 / 18,065 | 34 / 18,065 |
| Dropped packets / missing review time | 0 / 799 | 0 / 801 | 0 / 800 | 0 / 799 |
| Stored bytes including index | 62,666 | 62,666 | 62,723 | 62,723 |
| Clear samples / matches | 37 / 22 | 37 / 22 | 38 / 22 | 38 / 22 |
| Read five seconds of video | 391 | 375 | 399 | 413 |
| Peak observed job age | 2,115 | 1,397 | 1,411 | 1,802 |
| Enqueue to completion | 2,155 | 1,494 | 1,508 | 2,000 |
| Observed queue drain | 2,106 | 1,463 | 1,505 | 1,910 |
| CPU seconds during observed replay | 7.42 | 5.32 | 5.39 | 6.79 |

Live confirmation held steady. Each pilot opened one reader per
stream and served its first part request with HTTP 200 before the
queue emptied. The current read returned identical bytes. Each job
published one amendment but remained partial. All four playback
indexes and replay counters agreed on the missing intervals. Zero
packet drops did not imply complete video.

Drain runs from the worker's first nonempty poll to its empty poll.
All three queues were observed pending together for 1,357 ms. CPU
time covers each test process and reaped children from observing
pending work at the part request to observing drain. This includes
concurrent reads and excludes model startup. The two competing tasks
used a combined 70.77 and 70.55 CPU seconds over the respective runs.
The shorter drains in the second run do not establish a speedup.

**Other loads.** The [same-camera burst](../../../services/camera/tests/test_recorded_replay.py)
used a two-job test cap and scripted detections. Capture interrupted
replay once. All three originals published with zero gaps or drops.
The two admitted jobs drained in 1,789 ms. Peak age was 1,271 ms.
The third kept its first report and video. In a separate paced run,
a 7,680 × 2,160 HEVC file with simulated Coral on Fluent produced
53 scans with two overwritten previews and no scan gaps. The writer
peaked at 42 packets and 344,250 bytes. No packets dropped. Pre-roll
exceeded available video by 1,400 ms. The CPU pass took 68 calls for
34 samples and drained in 6,928 ms. This case had no concurrent player.

**Failure, late arrival and recovery.** The [controlled test](../../../services/camera/tests/test_recording_review.py)
used real encoding, queues, tracking and history with scripted boxes
and matcher responses.

- Three H.264 analysis timeouts left the six-second recording, first
  report and clean playback unchanged. A simulated free-space failure
  on the next reservation kept that visit in history without a recording.
  The first original remained readable.
- After a person and a vehicle, an animal arrived 90 seconds after
  confirmation. The pending HEVC job resumed from disk after restart
  with an empty ring. The worker scanned all 961 scheduled pictures
  in the 96.1-second recording.
  One amendment contained three measured subjects and a `no_face`
  decision. The first possible dog measurement was at +92,600 ms.
  Original digests matched and part 18 decoded to the same 50 pictures
  before and after analysis. Its first picture corresponds to +90 s.
- A new legacy-owner revision turned off `local_recording` and
  `recorded_replay` while retaining clip access. The service admitted
  a synthetic legacy ticket and ran no pilot readers. Both visits
  stayed playable. Restoring older files, jobs, paths and boxes with
  the latest checkpoint removed the erased long recording. The shorter
  recording survived until its own expiry. Cleanup left no jobs or
  event directories.

**Same clips through both clients.** The [agent checks](../../../services/agent/tests/test_camera_visits.py)
served those generated snapshots on loopback with disposable pairing
history. The dashboard marker and paired phone credential stayed
separate. Clean and annotated coverage matched. The agent returned
identical silent MP4 bytes. The [browser](../../../services/agent/frontend/tests/dashboard.test.js)
and [phone](../../../../havencore-companion-app/app/src/test/kotlin/ai/havencore/companion/VisitHistoryTest.kt)
consumed the respective agent outputs in isolated builds.

- Chromium decoded the failed-analysis clip without boxes. On the
  long visit it sought to 2.6 s in part 18, displayed the tentative
  dog and 94% class score, then stepped back to the unlabeled 2.5 s
  picture and returned to part zero. A separate visit test exposed
  a delayed dialog close that cleared a reopened split confirmation.
  The handler now checks the event's dialog. The regression test reopens
  it before dispatch and checks that no write occurs until confirmation.
- The Android 35 paired reader used mock HTTPS. Media3 parsed both
  five-second AVC parts and sought to 2.5, 2.6, 4.9 and 2.6 s. The
  recording clock matched the same absent and present labels without
  carrying a name. See also the [dashboard interaction checks](#dashboard-recording-review)
  and [simulated phone surfaces](#phone-recording-review).

**Package recovery.** Rebuilt the wheel from the source archive. The
settings schema and generated reference matched CAM-29a. Repeated 23
recovery, playback and storage checks using the unpacked wheel. For
the package run, dumped the stopped test schema and copied its media
before erasure. Restored into an empty database. Ran the wheel's
`init` and `history-restore` twice with the newer checkpoint. The
first pass removed one recording, the second removed none. Neither
found damaged sets or orphans. The shorter clip remained byte-identical.
A 0.35.23 detail read on the disposable copy omitted the recording.
Generated a new checkpoint with 0.35.24. Keep current cleanup and
[recovery tools](../../../services/camera/EXTENDING.md#upgrade-or-revert)
even when switching producers.

**Verification.** All 623 camera tests passed in nine isolated
databases. The 25 agent visit tests and 85 Chromium cases passed
with the generated exports. The offline Android build assembled,
and lint reported 10 warnings and no errors. Of 521 tests, 520 passed
on the first run. A speaker redirect check timed out. All 15 speaker
and 14 recording checks then passed together, including both
generated clips. See the [companion handoff](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).

**Limits.** A single short burst with independent workers cannot
establish sustained disk or detector capacity, multi-camera ownership
or performance with several viewers on one service. One encoder slot
can still return busy. Clock gaps, motion coverage and recognition
quality need real measurements. Robolectric cannot establish physical
decoding, frame release, resizing, interruptions, touch or TalkBack.
Keep expansion blocked. No automatic tuning, physical USB, household
access, SMB, installation, deployment or notifications. Keep the new
processor off and [rollout](../../next-steps.md#owner-approved-rollout)
separate.

## Release and recovery

Use the [quick start](runbook.md) for dashboard access.
For the full processing rollout use the [operator appendix](operator.md) for the approval boundary,
startup order, emergency stops, command checks and switchback.

1. **Preflight.** With owner approval, complete the [private inventory](preflight.md)
   including manual paths, subscribers, owner rules, grants and masks.
   Back up configuration, gallery files, PostgreSQL and corresponding
   vector state. Check [recovery evidence](preflight.md#recovery-evidence)
   including newer deletions and revocations. Test restore in isolation.
   Pin the previous images and schema readers. Add fields first, keep
   old projections and exercise old phone and dashboard behavior. Ship
   server support before clients that depend on it.
2. **Replay.** Pass functional, upgrade, privacy, accessibility and failure
   scenarios. Use the [development checks](../../development.md#companion-development)
   and [dashboard browser suite](../../../services/agent/frontend/README.md#build-and-check)
   for affected surfaces. Report what used stubs. Keep real delivery off.
3. **Shadow one camera with authorization.** Use isolated state and no
   production outputs, learning, persistent media, live setting writes or
   alerts. Keep the current path authoritative. Compare timing, missed
   events, HA availability, kiosk continuity, network and hardware load.
   Expand to three concurrent cameras only after the first comparison.
4. **Pilot one owner-selected camera.** Assign a single producer for
   each side effect. Fence old workers by camera and revision, drain stale
   work and test switching back. Enable history first, then optional review,
   clips, sound and notifications independently. Check a phone and tablet
   separately. Leave other cameras on the known-good path.
5. **Expand gradually.** Review the scorecard and remaining blind spots.
   Validate hot changes, upgrades, cold boot and storage pressure before
   enabling more cameras. Keep a per-camera stop and a global off switch.
   Retire a legacy path only after checking every subscriber and restore.
6. **Rollback.** On privacy failure, wrong identity propagation, missed
   critical cases or resource instability, stop affected processing and
   delivery. Invalidate queued work and grants, discard temporary media,
   restore the previous worker and settings, and verify a single active
   producer. Restore a legacy path only if current privacy restrictions
   can be honored. Keep new data readable, honor deletions and revocations,
   and reconcile partial writes before resuming. No destructive downgrade.

For each trial record revision, fixture set, backend, environment class,
sample size, result against target, known gaps and next decision. Keep
the board concise and link to reproducible, sanitized evidence.
