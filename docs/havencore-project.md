# HavenCore

Shared development notes for the HavenCore server and Android companion.
Use the [active queue](next-steps.md) for coding steps. Record shared
decisions and confirmed changes here with their repository and verification
status. Keep it short and safe to publish. Personal memories, chat
transcripts, private server details and credentials stay out of Git.

## Current project

**Ask Selene live, 2026-12-23 UTC.** The [agent, dashboard, phone
and tablet](#deployment-and-hardware-evidence) are updated. Kiosk
supports [natural conversation](#ask-selene-on-shared-displays) and
device proposals. The separate [mounted tablet checks](#device-checks)
remain open.

**Cameras, 2026-12-24 UTC.** See the [six goals and current status](next-steps.md#camera-goals-and-status)
and [live checks](#device-checks). The owner reset the plan. Both
repositories use only real camera feeds or their actual recordings.
Use the real client for playback. If evidence is missing, report the gap.
Future handoffs contain only the chosen task. Companion `ff6eae0`
uses the same workflow. Checked the launcher from both repositories
and task selection against 50 previous queue revisions. The previous
queue is in Git at `bfbd9a4:docs/next-steps.md`.

### Earlier camera work

These notes describe the earlier builds and decisions. The
[shared workflow](next-steps.md#workflow) supersedes their test and
handoff instructions.

**Earlier integration.** [CAM-21](camera-integration.md) connects motion
to recognition, measured object paths and a shared visit experience.
The first [generated handoff](services/camera/verification.md#motion-to-face-handoff)
used real CPU detection and scripted matcher replies.
[Panorama replay](services/camera/verification.md#paired-timing-and-crop-cost)
found missed crop deadlines even with shared decoding. The
[guarded matcher](services/camera/verification.md#guarded-face-matching)
ran with generated small streams and a disposable gallery. Review,
erasure and switchback stayed isolated. [Measured paths](services/camera/verification.md#measured-object-paths)
now follow individual visit members. [Connected playback](services/camera/verification.md#connected-visit-playback)
uses a separate, version-bound [agent read](api-reference.md#measured-path-playback).
Visit history reveals measured movement even without media. Face and
clip grants stay independent. Shared displays have no visit access.
The [connected rehearsal](services/camera/verification.md#connected-system-rehearsal)
checks the same generated visits through the worker and agent, including
erasure and an exclusive switchback. This ends the CAM-21 coding queue.
[CAM-22b](services/camera/verification.md#supervised-decoder-crops)
integrates the [offline first-view strategy](services/camera/verification.md#full-resolution-head-recovery)
into the pilot. The selector covered all three generated tracks on both
H.264 and HEVC. Decoder preparation shares the media recovery limits.
[CAM-22c](services/camera/verification.md#full-resolution-guarded-matching)
carried three generated person tracks through the private matcher and
visit writer on both codecs. With stills and clips together, only the
first person reached the matcher. Keep media off for a future
[history-only pilot](services/camera/operator.md#history-only-recognition-pilot).
[CAM-22d](services/camera/verification.md#video-only-walk-rehearsal)
closed the previous queue. On both generated panoramas the video-only
reader measured 39.4 ms of a 40 ms delay and delivered masked crops for
both tracks. The [live one-login walk](services/camera/verification.md#live-one-login-walk)
confirmed both passes. Physical alignment remains unknown.
Keep the pilot off. Use the [one-camera checklist](services/camera/operator.md#one-camera-checklist)
for separately approved work.
Earlier [CAM-13 through CAM-16 checks](camera-steps-13-16.md) are archived.

**Camera decision after CAM-26e, 2026-12-23 UTC.** The owner chose
[local event recordings](camera-integration.md#local-event-recording).
Use Fluent for prompt detection and basic tracking. Copy original Clear
video locally with no masking needed for this installation. Wait for
the visit and file to close before Clear analysis and face recognition.
Keep one report and playable footage even if analysis fails. The dashboard
and granted personal phone should offer a path overview on a still,
plus optional boxes and labels during playback. Keep names separate
from video. SMB and possible best-effort live identification can wait.
CAM-27a [verified the private writer](services/camera/verification.md#single-reader-event-recording)
and CAM-27b [verified visit storage](services/camera/verification.md#visit-recording-recovery)
with generated video. The visit owns the recording across track
replacement. [CAM-27c](services/camera/verification.md#guarded-event-recording)
connected recording to Fluent under the pilot guard with generated
inputs. [CAM-28a](services/camera/verification.md#recorded-replay)
replayed finalized media after closure and restart.
[CAM-28b](services/camera/verification.md#recorded-reports) published
one history amendment with private timed boxes, paths and optional
recognition. [CAM-29a](services/camera/verification.md#recorded-playback)
verified the [playback API](api-reference.md#recorded-visit-playback)
and [Android contract](../../havencore-companion-app/docs/wire-protocol.md#recorded-visit-playback)
with generated video. Companion docs `cd3c423` record the compatibility
checks. Use the recording UUID and current path version
for both clean parts and optional timed strokes. History and clip
grants are required. Only people access adds current names.
[CAM-29b](services/camera/verification.md#dashboard-recording-review)
verified clean playback, the path still and optional overlays in an
isolated dashboard build. [CAM-29c](services/camera/verification.md#phone-recording-review)
verified the same event in the personal phone UI with mock HTTPS and
simulated frames. The [phone comparison](../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
now includes recording review. Recheck the detail and index for playback
and seeks, including on an unchanged version. No grant changes.
[CAM-29d](services/camera/verification.md#recording-and-review-rehearsal)
closed the coding queue. Three separate one-camera pilots drained an
overlapping CPU burst. Both clients opened the same generated clips
after analysis failure and a restart with a late arrival. Restoring an
older copy respected the newer deletion. Keep the current media tools
through switchback. Physical Android decoding, accessibility, sustained
capacity and rollout need separate scheduling. Keep recording and replay off.

**Earlier two-pass work.**
CAM-23 verified [Fluent visits](services/camera/verification.md#fluent-visits)
and a [one-reader tracking check](services/camera/verification.md#fluent-tracking-check)
on generated video. The operator now selects Fluent or paired timing
explicitly. CAM-24 verified [decoder shutdown](services/camera/verification.md#decoder-shutdown),
[delayed Clear windows](services/camera/verification.md#clear-activity-windows),
[independent tracks with exact-frame crops](services/camera/verification.md#independent-clear-tracks)
and [distant object searches](services/camera/verification.md#distant-objects)
offline. Keep 10 fps for comparison. At 5 fps the returning walker lost
all confirmed matches. Tight crops recovered an animal, bicycle and
car. The animal type remained uncertain. Vehicle types are provisional
and in memory only. In the [paced CPU trial](services/camera/verification.md#paced-replay-capacity)
one camera lost Clear coverage during sustained motion. [Four decode
threads](services/camera/verification.md#clear-decoder-threads) still
lost 6 of 24 s on HEVC and 4 s on H.264. Three cameras missed moving
returns even on Fluent alone. Keep Fluent and postpone expansion.
[Separate CPU tests](services/camera/verification.md#separate-clear-stages)
showed growing lag during both masked preparation and scanning alongside
Fluent. [Parallel resize](services/camera/verification.md#parallel-clear-resize)
kept exact masked crops and moving matches but missed 10 previews/s.
[Reusing heap pages](services/camera/verification.md#native-rgb-allocation)
in the experimental worker kept preparation ahead of 10 previews/s on
both codecs with stable lag. A [dedicated CPU detector](services/camera/verification.md#dedicated-clear-detector)
kept up on ready Clear previews alongside Fluent. Both experiments
cost memory. [Combined replay](services/camera/verification.md#combined-clear-replay)
held two masked native pictures at most, kept the moving passes
and drained after input ended. Even without optional searches,
both codecs fell behind on the final sustained walks. Keep Fluent
and leave the service unchanged. [Regular Clear scans](services/camera/verification.md#combined-replay-delays)
took 59–64% of chunk time. [Parallel calls](services/camera/verification.md#parallel-clear-calls)
within one scan saved time but sustained searches still fell behind.
[Worker reuse](services/camera/verification.md#clear-worker-reuse)
kept up on both codecs in the one-camera test and repeat.
With searches, reuse reached 10.49–11.73 samples/s. One admission
covered up to three chunks and child exit under one 10 s deadline.
[Private staging](services/camera/verification.md#private-visit-staging)
kept the original visit and its outbox unchanged in disposable tests.
[Guarded Clear matching](services/camera/verification.md#recognition-within-clear)
bound synthetic results to their own track, segment and native picture,
including after departure. [Atomic revisions](services/camera/verification.md#atomic-visit-revisions)
kept one visit and one current set of subjects through out-of-order
updates and retries. The isolated catalog retains original observations.
[Review and deletion](services/camera/verification.md#review-and-deletion-during-replay)
kept corrections and restrictions across replacement and restore.
Use 0.35.14 or later cleanup and checkpoints with the matching private
face listener. The [0.35.15 worker](services/camera/verification.md#guarded-two-pass-worker)
updated one generated visit and retained Fluent through Clear loss.
Keep both passes history-only and off by default. [CAM-26a](services/camera/verification.md#two-pass-agent-reads)
verified one visit through both agent APIs with generated inputs.
The [CAM-26b dashboard](services/camera/verification.md#two-pass-dashboard)
uses the optional [report stage](api-reference.md#two-pass-visit-reports)
and fetches fresh detail and path pages even after activity closes.
The [CAM-26c phone](services/camera/verification.md#two-pass-phone)
updated the same visit and rechecked evidence with a simulated server.
The [history row](../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
remains partial because the phone filters by camera alone.
Never transfer identity across members. The existing grants still apply.
There is no change to processing authority or the running service.

**Detector decision after CAM-26b.** The owner selected a [warm Coral
for Fluent and CPU for Clear](camera-integration.md#when-to-try-the-coral)
with CPU fallback. [CAM-26b1](services/camera/verification.md#fluent-coral-with-cpu-clear)
verified the split with a simulated delegate. The single-camera
history worker remains off. [CAM-26b2](services/camera/verification.md#simultaneous-camera-activity)
measured overlapping triggers and monitoring overhead with generated
walks. The private supervisor counters stay out of client responses.
[CAM-26d](services/camera/verification.md#connected-two-pass-rehearsal)
verified both agent routes through simulated detector loss, recovery,
switchback, deletion and expiry on generated H.264 and HEVC. Both
paired clip strategies missed later usable views. Keep media off.
[CAM-26e](services/camera/verification.md#two-pass-release-rehearsal)
closed the history-only phase. CPU 0.35.18 passed isolated upgrade, virtual
load, stop, restore and erasure checks. Only compatible shadow data
went back to 0.35.4. Retain current readers for two-pass history.
No live processing, client installation or grant change.
The earlier [one-camera comparison](services/camera/verification.md#two-pass-coral-comparison)
used generated video. Physical three-camera throughput and sustained
use remain unverified. Schedule the [USB load check](next-steps.md#coral-load-check)
separately. Live trials and multi-camera ownership remain separate.

The full rollout retains the CAM-15b
[operator checks](services/camera/operator.md), [Android checklist](../../havencore-companion-app/docs/mobile-design.md#camera-release-checks)
and [remaining gates](next-steps.md#owner-approved-rollout).

The owner approved verified commits on local `main` in both repositories
across chats. If direct commits are unavailable, continue on one shared
`work/havencore` branch per repository. Push only on explicit request.

CAM-13a, 2026-12-22 UTC. The [server and Android audit](services/camera/readiness.md)
confirmed shadow visit writing and client reads. Keep legacy capture and
review authoritative. The worker lacks production stream, matcher and
media connections. An armed test policy accepted shadow events. Keep
agent camera alerts off outside isolated tests. The queue adds delivery
isolation before integration and checks previewed rules against emitted
facts. Synthetic verification only. No deployment or device changes.

CAM-13b, 2026-12-22 UTC. The [owner walkthrough](services/camera/owner-review.md)
records synthetic dashboard and Android renders and keyboard checks.
Keep the delivery block in CAM-13d. Check source and pause scope,
legacy review eligibility and simulated versus recorded outcomes as
their connections land. CAM-14i and CAM-14i2 cover pilot wording and
large text separately. No runtime change or physical trial.

CAM-13c, 2026-12-22 UTC. Use the [private worksheet](services/camera/preflight.md)
for the CAM-15 operator handoff. The [example report](../services/camera/fixtures/preflight-report.json)
shows simulated gaps. Only the owner-approved preflight can establish
actual coverage, ownership, current deletions and restore results.

CAM-13d, 2026-12-22 UTC. The server [blocks shadow and replay alerts](services/camera/readiness.md#delivery-boundary)
even with armed test policies. Paired formats are unchanged. Keep
production authority absent during stream integration. CAM-14f must
bind it to exclusive ownership and a new writer run after any pause,
replacement, restart or switchback. No deployment or device changes.

CAM-14a, 2026-12-22 UTC. The [opt-in RTSP adapter](../services/camera/README.md#private-rtsp-inputs)
feeds shadow video from private role files and timing. HA availability
is independent. The dashboard and phone can test approved roles even
while paused and see dimensions only. [Isolated checks](services/camera/verification.md#private-rtsp-shadow-inputs)
covered the packaged worker and both agent paths. Keep legacy ownership
and delivery isolation. No live trial, deployment or device installation.

CAM-14b, 2026-12-22 UTC. The [optional Coral build](../services/camera/README.md#coral-image-and-device-free-check)
and filtered USB overlay leave the default CPU image unchanged in behavior.
[Device-free checks](services/camera/verification.md#coral-image-and-fallback)
verified fair ONNX fallback and simulated re-enumeration. Review the
legacy interpreter and archive terms before rollout. Physical USB
permissions and recovery remain open. No host rule installation or deployment.

CAM-14c, 2026-12-22 UTC. A [generated RTSP visit](services/camera/verification.md#generated-rtsp-visit)
passed through CPU detection, geometry, HA and private history. A silent
preview reset ends the interrupted visit while its peer continues. Private
gap sources distinguish reader resets and missed scans. Both still project
as coverage gaps to clients. Keep tracking separate from identity, saved
media and delivery. No deployment or hardware trial.

CAM-14c2, 2026-12-22 UTC. [Visit expiry](../services/camera/README.md#bound-visit-history)
defaults off. The [recovery rehearsal](services/camera/verification.md#bounded-visit-history)
used a separate current checkpoint to exclude superseded visits, merge
media erasures and suppress old alerts. Future evidence and review work
must release the exact member or decision owner and preserve erasures
across backup restore. Private cursor expiry uses the existing 400
response. Paired contracts are unchanged. No rollout or device checks.

CAM-14d, 2026-12-22 UTC. [Private face replay](services/camera/verification.md#private-face-replay)
uses a same-user Unix socket for masked views. Keep the exact decision
ID, member, segment, main timestamp and crop together for CAM-14e.
The matcher supplies model and gallery revisions. Shadow cannot save
face decisions. Keep physical recognition, review, learning and delivery
off in this path. No paired contract change, deployment or hardware trial.

CAM-14e, 2026-12-22 UTC. [Private evidence and playback](services/camera/verification.md#private-evidence-and-playback)
use generated replay and the existing visit grants. Stills follow the
exact decision. Silent clips follow one member. The phone checks for
withdrawal during use. Keep review separate and recheck decision,
evidence and owner authority for CAM-14e2. Recording defaults off.
No shadow recording, live trial, delivery or installation.

CAM-14e2, 2026-12-22 UTC. [Visit review](services/camera/verification.md#visit-owner-review)
uses one available full crop for an unmatched track in closed history.
Dashboard Activity and paired Camera visits can label, correct or dismiss.
Keep the existing face inbox separate. Use only existing profiles and
never learn from a label. CAM-14f must bind [review and erasure](../services/camera/README.md#review-generated-visits)
to the same catalog as the capture owner. Preserve erasure and corrected
reads on switchback. Isolated tests only. Shadow and Compose leave review
off. No installation, deployment, hardware checks or real delivery.

CAM-14f, 2026-12-22 UTC. The [one-camera pilot](services/camera/verification.md#single-camera-ownership)
binds RTSP, matching and evidence to one guarded writer. Switchback
retains review and erasure in the same catalog. Keep both legacy triggers
guarded and leave agent pins empty. Use the [operator procedure](../services/camera/README.md#stop-or-switch-back)
in isolation. The setup UI still controls shadow only. No rollout,
device changes or real notifications.

CAM-14g, 2026-12-22 UTC. [Pilot sound](services/camera/verification.md#pilot-sound)
requires a separate approved input under the same guard. Keep sound
off by default and clips silent. Independent RTSP clocks cannot link a
sound to a sighting. A degraded input can withhold agent delivery while
video keeps writing history. Keep this in the CAM-14h checks. No paired
contract change, deployment, household capture or real delivery.

CAM-14g2, 2026-12-22 UTC. [Private visit analysis](api-reference.md#private-visit-analysis)
is an explicit paired phone read with a server profile. Ordinary reads
start no inference. Keep movement separate from tentative clip results
and never derive identity or alerts from them. [Synthetic checks](services/camera/verification.md#selected-visit-analysis)
used a model stub. Android [wire notes](../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a)
only. Off by default, with no deployment, device change or real delivery.

CAM-14h, 2026-12-22 UTC. [Policy activation](services/camera/verification.md#policy-activation)
requires a supported review against the current worker’s configured
facts. Old or unsupported policies need a fresh comparison and save.
Phone opt-in and the exact server pin remain separate. Keep pins empty
outside isolated tests. The dashboard and phone now distinguish missing
inputs and quiet hours in examples. Preserve this in CAM-14i and identify
recorded decisions separately. Generated RTSP and fake recipients only.
No deployment, installation or physical trial.

CAM-14i, 2026-12-22 UTC. Both clients explain [shadow pause scope,
input samples and coverage gaps](services/camera/owner-review.md#camera-controls-and-visit-decisions).
Keep **Camera visits** and **Face events** separate. Visit review
requires a current offer. The visit API has no alert decision field.
Only the personal phone can match a current inbox outcome by camera
and visit. An example or missing item proves nothing about delivery.
No new routes, grants, activation or deployment.

CAM-14i2, 2026-12-22 UTC. Both editors support arrows for 0.01 and
Shift+Arrow for 0.001. Keep [control and focus checks](services/camera/owner-review.md#large-text-and-keyboard-focus)
alongside page width checks. At large text the crop label includes the
subject and time. All five phone destinations keep their names. Only
synthetic dashboard and Android renders were checked. Carry the
[release rehearsal](services/camera/verification.md#release-and-recovery)
forward without live access.

CAM-15a, 2026-12-22 UTC. Use the [tested images and recovery limits](services/camera/verification.md#pinned-release-rehearsal)
for the CAM-15b operator handoff. Only compatible shadow fixtures
went back to old readers. Keep current privacy guards and restrictions
through a pilot switchback. The [Android recheck](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
fixed a wall listener command lost on role changes. Keep Coral local
for testing, legacy capture authoritative and the alert map empty.
No deployment, device installation, physical trial or real alerts.

### Completed camera development

[HavenCore cameras](camera-plan.md) through CAM-12d, 2026-12-22.

CAM-01a through CAM-01c separate activity from review in the server APIs,
visitor tools, dashboard and phone. CAM-02a and CAM-02b add quality
measurements, offline replay and opt-in checks by camera and lighting.
CAM-03a adds complete, resumable rescans with a dashboard preview.
CAM-03b binds recognition to one subject and preserves the face region.
CAM-03c and CAM-03d separate labels and corrections from adding a
reference on the dashboard and paired phones. CAM-04a adds the private
service skeleton and deterministic offline replay. CAM-04b adds
versioned profiles, local capability checks and settings recovery.
CAM-04c adds independent video readers and bounded delivery queues.
CAM-04d adds masked pre-roll, aligned main frames and per-camera stops.
CAM-04e adds private event storage with recording off by default.
CAM-05a adds motion filtering and CPU object detection.
CAM-05b adds a shared USB Coral worker with reduced-rate CPU fallback.
CAM-05c tracks people and moving objects with separate face evidence keys.
CAM-05d selects aligned views and reuses face decisions within reliable segments.
CAM-05e persists camera-local visits and publishes private revision notices.
CAM-05f adds opt-in shadow comparisons from copies of legacy bursts.
CAM-06a adds explicitly mapped Home Assistant observations with or without video.
CAM-06b adds opt-in local sound classification and relative level changes.
CAM-06c groups overlapping microphone reports and shows nearby video when timing permits.
CAM-07a records confirmed zone changes, directional crossings, dwell and stops.
CAM-07b links corroborated crossings across configured camera routes.
CAM-08a adds separate dashboard and paired visit reads with per-camera grants.
CAM-08b adds the Activity timeline and optional dashboard grouping edits.
CAM-08c brings visit history and private evidence to personal phones.
CAM-08d groups Needs review and adds optional batch review and cleanup previews.
CAM-08e adds camera setup and profile management.
CAM-08f adds named zones, exclusions and lines with a synthetic walk preview.
CAM-08g adds authorized personal phone configuration.
CAM-09a measures gallery coverage and protects approved references.
CAM-09b guides enrollment and suggestion review on the dashboard and phone.
CAM-10a simulates household rules without side effects.
CAM-10b adds reviewed policies, quiet hours and per-camera opt-ins.
CAM-10c adds deduplicated server alerts and separate paired inboxes.
CAM-10d opens private visits on phones and optional public snapshots on shared displays.
CAM-11a selects timed evidence for optional local Glimmer analysis.
CAM-11b summarizes arrivals, departures and unusual movement within one authorized visit.
CAM-11c tracks possible deliveries and removals in synthetic doorstep visits.
CAM-11d groups wildlife sightings in a browsable activity recap on the dashboard and phone.
CAM-11e answers private camera history questions through a paired phone API.
CAM-12a surfaces camera health and performance on the dashboard and phone.
CAM-12b rehearses bounded sensitivity and delay changes with fake Home Assistant devices.
CAM-12c packages an offline detector example, benchmarks and upgrade guide.
CAM-12d completed the [isolated release rehearsal](services/camera/verification.md#isolated-release-rehearsal).
The legacy path remains authoritative.
Hardware trials, installation and rollout require separate authorization.
HC-01 through HC-38 remain complete and deployed.

The [latest rollout](#deployment-and-hardware-evidence) includes the
server, phone and tablet. Manage paired devices and roles on the
[Permissions page](companion-pairing.md#dashboard-permissions).
The [extended device trial](#device-checks)
and [dashboard follow-ups](#backlog-and-open-decisions) remain separate.
The dated notes under each milestone describe that step when verified.

**Camera decision, 2026-12-21.** Build our own service for capture,
tracking, visits, sound and evidence on the HavenCore host. Use the
existing USB Coral directly on that host with a CPU fallback. Keep
Glimmer for selected scenes. See the [design](services/camera/design.md)
and [trial plan](services/camera/verification.md). The
[initial Coral check](services/camera/verification.md#usb-coral-results)
used generated images. Live capture and extended trials remain planned.

| Milestones | What is available | Where to look |
|---|---|---|
| HC-01–05 | Separate device credentials, private reminders and shared Done and Snooze outcomes | [Pairing guide](companion-pairing.md) |
| HC-06–11 | Native Home and Today, Chat, sharing, voice, image generation and vision | [Phone design and checks](../../havencore-companion-app/docs/mobile-design.md) |
| HC-12–17 | Rooms, speakers, memory, routines, decisions, cameras, people and system metrics | [Dashboard coverage](../../havencore-companion-app/docs/mobile-coverage.md) |
| HC-18–25 | Room dashboards, screensavers, Android receivers, voice, optional moon, alerts, camera previews and phone management | [Kiosk design and checks](../../havencore-companion-app/docs/kiosk-design.md) |
| HC-26–37 | Per-tablet grids, cross-room selection, owner editing, live camera tiles and display-specific access for Selene | [Upgrade and recovery](../../havencore-companion-app/docs/kiosk-design.md#upgrade-and-recovery) |
| HC-38 | Edit devices and camera tiles after one local owner PIN unlock | [Kiosk owner access](#kiosk-owner-access) |

For setup use the [Android integration guide](integrations/companion-app.md).
Android document links assume the [companion repository](https://github.com/ThatMattCat/havencore-companion-app)
is checked out alongside this repository.

### Dashboard coverage

The [Android inventory](../../havencore-companion-app/docs/mobile-coverage.md)
covers 20 dashboard pages and 136 action groups as of 2026-12-24.
The phone comparison includes 90 native, 15 partial and 20 open groups.
Eleven dashboard-only groups cover Permissions, dashboard stills, visit grouping, camera
recipient selection, HA discovery and the calibration simulator.
Phones filter visits by camera. Other search filters remain on the dashboard.
The original milestone counts below are historical.
The coverage script checked 190 method and path references against the agent.
Eight Android extras include opening private camera alerts and digests.
Device trials remain separate.

**[Web UI deployed](#deployment-and-hardware-evidence), 2026-12-21 UTC.**
The [dashboard refresh](../services/agent/frontend/README.md)
adds page search, quick chat from Home, links to saved conversations,
device filters, activity charts and confirmation before switching model
providers. The Android inventory records the updated controls. Routes,
action group counts and paired APIs are unchanged. The production build,
11 synthetic Chromium tests (19 pages at five widths) and coverage check
passed locally.

### Glimmer trial

**Active, 2026-12-21 UTC.** [Muse Glimmer 1.5 30B with DFlash](services/vllm/README.md)
runs at low effort for all local LLM tasks, including vision and Enhance.
No automatic model changes. Qwen3.8-27B is the
[manual rollback](services/vllm/README.md#rollback). See [deployment and
checks](#deployment-and-hardware-evidence) below.

**Earlier isolated trial, same day.**
The [offline runner](../scripts/vllm-trial/run.py) passed 12 host tests.
On GPUs 0–3 plain Muse filled 524,288 tokens. A concurrent voice answer
took 19.67 s. DFlash filled 262,144 tokens and reduced median standalone
voice latency from 1.11 to 0.83 s. Muse failed the strict schema control.
Text mode with a JSON example passed 7/8 Enhance checks. Recheck
[structured output support](services/vllm/glimmer-trial.md#why-enhance-failed)
before relying on schema constraints. See [other candidates](todo.md#llm-provider-work--follow-ups).

The [pinned Qwen recovery](services/vllm/glimmer-trial.md#recovery)
passed all 13 functional checks, warmup, generation and schema control.
Removed the trial containers and verified all five GPUs idle. No production
changes, deployments, installations or device actions.

In the separate [30-scenario comparison](services/vllm/reasoning-comparison.md)
on the same day, Qwen scored 27/30, Muse DFlash low 29/30 and medium
30/30 on first attempts. All three passed all eight simulated actions.
Muse low took a median 2.92 s for actions against Qwen's 9.45 s.
The runner passed 14 host tests.
All 114 runs used synthetic inputs and the five GPUs returned to idle.

### Image generation

Selene, the dashboard and Android Create share [Qwen-Image 2.1](services/text-to-image/README.md).
The agent selects the workflow for [mobile jobs](api-reference.md#mobile-image-jobs).
Existing apps can still send a negative prompt, which has no effect.
The updated [Create settings](../../havencore-companion-app/docs/mobile-design.md#image-generation-and-vision)
offer seed and steps. Phone output still requires a separate HTTPS job grant.

**Deployed to the server, phone and tablet, 2026-12-21 UTC.**
The dashboard and Create offer an editable local [Enhance preview](api-reference.md#image-options-and-prompt-enhancement)
with Undo. They share [seven ratios](services/text-to-image/README.md#aspect-ratios)
with chat and voice. Square remains the default. The [Android client](../../havencore-companion-app/docs/wire-protocol.md#image-jobs)
discovers support before sending a non-square ratio. Existing MCP names
retain their previous sizes.

- Passed 829 isolated agent tests excluding live memory review. Verified
  all seven workflow sizes with synthetic jobs. Built the dashboard and
  checked editing, cancellation, retry, old servers and responsive controls
  in Chromium. Local vLLM answered three synthetic preview requests in
  about five seconds each. Nine tool-selection dry runs matched the
  expected ratios without invoking the image tool.
- Android debug build and lint passed with 47 warnings. All 363 simulated
  tests passed on rerun after a speaker timeout. Reviewed the [Android
  controls](../../havencore-companion-app/docs/mobile-design.md#image-generation-and-vision)
  with mock HTTPS on phones and a tablet.
- See [rollout checks](#deployment-and-hardware-evidence) for live image
  results. Phone interaction and spoken requests remain hardware checks.

### Ask Selene on shared displays

[Paired conversations](companion-pairing.md#ask-selene-conversations)
use the local model for every spoken request. Give Selene the current
display selection and permitted controls, excluding cameras. Keep
device changes behind tablet review and the existing server checks.
[Android](../../havencore-companion-app/docs/kiosk-design.md#room-voice)
keeps context only for the open panel. Repeated listening and public
lookups have separate local opt-ins. Update the agent before the tablet.
See [deployment checks](#deployment-and-hardware-evidence) and the
[tablet setup guide](integrations/companion-app.md#talk-to-selene-on-a-shared-tablet).

### Kiosk camera audio

Deployed to the agent and tablet, 2026-12-21 UTC. The existing [stream
grant](companion-pairing.md#live-kiosk-cameras-hc-35) includes optional
AAC-LC alongside AVC or HEVC. [Camera tiles](../../havencore-companion-app/docs/kiosk-design.md#live-camera-tiles)
start muted on every session. Anyone at the tablet can unmute one view.
Verified 782 isolated agent tests (live memory review excluded) and a
loopback HTTPS comparison of synthetic HEVC video and AAC audio. See
[Android checks](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).

### Deployment and hardware evidence

- **Ask Selene, 2026-12-23 UTC.** Deployed server `20f5b4c` from a
  clean export on the existing runtime. Recreated only the agent,
  ready in nine seconds. The new image is `agent:web-20f5b4c`.
  The previous image remains tagged `agent:web-46bedfe`. Both use the
  Compose source mount. Recovery must also account for mounted code.
  - 106 isolated agent tests, 63 intercepted browser tests and
    [496 Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed. Verified 171 agent files in the container and all 111
    dashboard files over HTTPS, including the [visit playback](services/camera/verification.md#connected-visit-playback)
    update. The new camera processor stays off. No grants or recording changes.
  - All 15 services running, ten healthy checks, 11 connected MCP servers
    and 69 tools. The new route rejected missing credentials with 401
    over HTTPS and 403 over HTTP. Local vLLM handled a general question,
    a follow-up and a 25 percent brightness proposal for a synthetic
    lamp. An unlisted request produced no command. Streamed synthetic
    audio transcribed successfully over HTTPS without playback.
  - Installed companion `e744615` on the Android 17 phone and Android 16
    tablet in place. Verified both APKs by SHA-256. The phone stayed in
    the background. Android accessibility confirmed **Ask Selene** on
    the reopened tablet. No household command or microphone test.
    See [device checks](#device-checks) for remaining work.

- **Kiosk power and banner, 2026-12-23 UTC.** Updated only the Android 16
  tablet in place and verified the signed build by SHA-256. Kiosk now
  keeps the screen awake on external power when charging pauses. Phone
  reports retain the original charging meaning. The [moonlit header](../../havencore-companion-app/docs/kiosk-design.md#native-device-grid)
  uses bundled art. The earlier build released its screen hold on AC at
  a charge limit. Verified battery operation on the updated tablet.
  The [later device check](#device-checks) confirmed the screen hold on AC.
  See the [Android checks](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
  The extended mounted trial remains open.

- **Lakeside phone and tablet updates, 2026-12-23 UTC.** Updated the Android 17
  phone and Android 16 tablet in place with companion `8ede938`. Both installed APKs
  matched the signed build. Verified the launcher and text and JPEG
  share targets. See [installation details](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
  No on-device visual review or mounted tablet trial.

- **Personal phone, 2026-12-23 UTC.** Updated the existing signed debug
  installation in place from companion `20c3ff6`. The installed APK
  matched the local build and the launcher resolved. See [build and
  test results](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
  The tablet was unchanged. No on-device camera or pairing test.

- **Camera dashboard, 2026-12-23 UTC.** Deployed server `46bedfe` with
  new dashboard assets on the rehearsed agent runtime. Recreated only
  face recognition, MCP tools and the agent. Reloaded nginx. The switch
  took 35 seconds. All 15 services running, ten healthy checks, 11
  connected MCP servers and 69 tools. Verified live HA discovery over
  HTTPS and the synthetic calibration controls. See the [release and
  recovery evidence](services/camera/verification.md#live-dashboard-release).
  No new processing, live media test, notification test or client install.

- **Web UI, 2026-12-21 UTC.** Recreated only the agent, first with the
  dashboard from `a46ef90`, then with the WebP and WOFF2 media types from
  `73f7127`. Final image `agent:web-73f7127decd6` keeps the Python
  dependencies from `agent:muse-0bdf48be6d10` (retained for rollback).
  All 15 services running, ten healthy Docker checks, 11 connected MCP
  servers and 69 tools.
  - Verified seven HTTPS routes and all 90 release files against the
    tested build, including the artwork and font headers. Chromium at
    1440 and 390 pixels verified the HTTPS dashboard, live status, page
    search and device filtering with synthetic entities. No Android
    installation, hardware trial or notification test.

- **Muse DFlash low, 2026-12-21 UTC.** Started the full Kokoro stack
  with `agent:muse-0bdf48be6d10` for the agent and MCP host. The same
  vLLM container stayed loaded on GPUs 0–3. Verified 15 running services,
  ten healthy Docker checks, 11 connected MCP servers and 69 tools.
  Verified the real Muse ID in discovery, dashboard, HTTPS chat and
  streaming replies. Fixed and checked both direct completion routes.
  - Verified draft acceptance, the 262,144-token window, video order,
    repeated lettering through HTTPS and a synthetic Kokoro to Whisper
    round trip. The first full agent chat check took 37.91 s with
    concurrent traffic. Three later short replies took 3.16, 3.42 and
    5.07 s. No live device actions, notification tests or Android changes.
  - Isolated tests passed 840 agent cases with synthetic PostgreSQL
    fixtures (live memory review excluded) and 14 host cases. The final
    Enhance set passed 16/16, including two automatic retries. Validated
    the Qwen override and cached weights without reloading Qwen.

- **Image ratios and Enhance, 2026-12-21 UTC.** Deployed the MCP tools
  and then the agent with its dashboard using `agent:enhance-e07d360079e9`.
  No other services restarted. Verified HTTPS, the served dashboard,
  seven sizes, square default, legacy tool names and 11 MCP connections.
  Pairings, grants, assignments, alert rules and layouts stayed unchanged.
  - Local Enhance preserved quoted lettering in 4.9 s. A synthetic mobile
    HTTPS job rendered it correctly at 1152 × 864 in 30.4 s. Verified
    grant enforcement and release. The dashboard returned 1536 × 864 in
    35.6 s with GPU usage sampled up to 24,097 MiB on the shared card.
    Qwen drew four balloons for a request for three. A direct MCP call
    returned 864 × 1536 in 36.7 s. Verified PNGs and workflow metadata,
    then removed the dashboard and MCP test images from the public mount.
  - Updated the Android 17 phone and Android 16 tablet in place. Both
    APK hashes matched the signed debug build. Original install dates,
    launcher and text and JPEG share targets verified. Neither app was
    in the foreground. No on-device Create or voice interaction.
- **Qwen-Image 2.1, 2026-12-21 UTC.** Replaced only the agent and
  bundled dashboard with `agent:qwen-image-29ce95d76e24`. The existing
  MCP tool already used Qwen. Verified HTTPS, service health and all
  11 MCP connections. Synthetic requests via the mobile and dashboard
  APIs returned 1024 × 1024 PNGs with Qwen-Image 2.1 BF16, seed zero
  and 25 steps in their metadata. Verified mobile grant enforcement
  and release. Removed the test image from the dashboard mount.
  - Passed 790 isolated tests in the release image, excluding live
    memory review. Chromium verified the dashboard with mock jobs.
    Android debug build and lint passed with 47 warnings and no errors.
    All 360 simulated tests passed with three workers after unrelated
    speaker and visitor timeouts. No device installation or phone test.
- **Camera sound, 2026-12-21 UTC.** Replaced only the agent with
  `agent:camera-aac-fef33656f74b` and updated the Android 16 tablet
  in place. Verified service health, HTTPS and paired route protection.
  Pairings, grants, assignments, alert rules and dashboard layouts
  matched across the agent restart. The tablet's HEVC decoder rejected
  the 7680 × 2160 feed. The owner confirmed playback on the lower-resolution
  stream. Speaker output, audio focus and muted renewal remain hardware checks.
- **HC-38 and dashboard permissions, 2026-12-21 UTC.** Deployed only
  the agent and bundled dashboard from `bbd10d1` as
  `agent:hc38-permissions-bbd10d1`. The image uses packaged source and
  keeps the outputs and clone mounts. Passed 777 isolated tests in the
  image, excluding live memory consolidation. Verified service health,
  HTTPS, paired route protection and all eight roles in the live UI.
  Live checks were read-only. Existing grants matched before and after
  rollout, including all 15 phone scopes and both kiosk pairings.
- **HC-38 Android installs, 2026-12-21 UTC.** Updated the Android 17 phone
  and Android 16 tablet in place from companion `0158bb8`. Both installed
  APKs matched the signed debug build by SHA-256 and both devices resolved
  the launcher and text and JPEG share targets. No fresh management report
  arrived during verification. Check the active pairing and reporting
  with the kiosk open during the [device trial](#device-checks).
- **Kiosk lights and fans, 2026-12-21 UTC.** The agent now accepts
  [HA estimates](companion-pairing.md#display-controls-hc-33) in the
  catalog, dashboard and readback. Verified 767 isolated tests and four
  live catalog entries without operating any devices. Deployed only
  `agent:hc37-light-fan-20261221` from HC-37 with the changed display
  module. The subsequent HC-38 image includes this fix.
- **Deployed through HC-37, 2026-12-21 UTC.** The agent, dashboard and
  MCP tools use the tested image. After fixing test timing for WebSocket
  session updates, 765 isolated tests and an extra 100-update check
  passed. Excluded live memory consolidation. Verified TLS, dashboard,
  model, scheduler, database migration, 11 tool servers and 69 tools.
  New editor, publication and stream routes returned 401 without
  credentials over HTTPS and 403 over HTTP.
- **Permissions verified, 2026-12-21 UTC.** Both Android installations
  have all requested runtime grants, overlay access and battery exemptions.
  The upgrade preserved both pairings, all 15 personal phone scopes, the
  read-only display assignment, management and audio grants. Check for
  a fresh tablet report when the kiosk is open. Use the [owner editor](companion-pairing.md#kiosk-editor-hc-27)
  to change shared controls without reassigning the room.
- **Installed through HC-37, 2026-12-21 UTC.** Updated the Android 17
  phone and Android 16 tablet in place over Wireless ADB. Both installed
  APKs matched the signed debug build by SHA-256. Both devices resolved
  the launcher and the text and JPEG share targets. The
  [mounted tablet checks](../../havencore-companion-app/docs/kiosk-design.md#mounted-tablet-checklist)
  remain pending.
- **Deployed through HC-25, 2026-12-20.** The rebuilt agent, dashboard
  and MCP tools share the image that passed 120 checks. Verified the
  running image and configuration, gateway certificate, dashboard, model,
  database, display tables, scheduler, memory counts, 11 tool servers
  and 69 tools. Protected display, receiver, speaker wake and operations
  routes returned 401 over HTTPS without credentials and 403 over HTTP.
- **Installed through HC-25, 2026-12-20.** Updated the Android 17 phone
  first, then the Android 16 tablet in place over Wireless ADB. Both
  installed APKs matched the signed debug build by SHA-256. Android
  resolved the launcher and both share targets on each device.
- **Kiosk connected, 2026-12-20.** Paired and assigned a read-only
  room after local owner unlock. Verified four rows on the locked
  tablet dashboard. Enabled phone management and confirmed a live
  battery and screen settings report in the server's owner phone feed.
  Remote edits from the phone and the extended trial remain open.
- **Owner access and room audio, 2026-12-20.** Verified all 15 phone
  scopes, current home controls, cameras, direct speaker grants and
  display ownership. Enabled phone send and receive permissions and
  assigned the display as a receiver. Verified both grants after the
  change. The tablet's local opt-in and live playback need confirmation.
- **Pairing and speaker setup, 2026-12-20.** Verified the personal phone's
  [server grants](companion-pairing.md) and read the room, camera and
  direct speaker lists without operating devices. Configured the audio
  origin and kept pairing paths out of nginx and agent access logs.
  The updated agent passed 111 tests. A synthetic link was absent from
  both live access logs. Check playback, stop and reports on hardware.
- **Cast standby fix in both checkouts, 2026-12-20.** Home Assistant
  hides volume while the Cast receiver is off. The [speaker picker](companion-pairing.md#speaker-playback-hc-13)
  can now request wake on an authorized Google Home Mini and review
  the reported volume before sending. Read-only inventory recognized
  standby. Simulated HA and Android covered wake, permission changes,
  failed verification and separate playback. Included in the HC-25
  deployment. Live wake, volume, playback and stop remain untested.

## Next steps

Use [next-steps.md](next-steps.md) for all active items. The
[workflow](next-steps.md#workflow) covers verification, documentation and
handoffs. Run `python3 scripts/next-step.py` to select the current item.

## Completed work

- [x] **HC-01 — Add a revocable device registry in the agent.**
  Start at `services/agent/selene_agent/api/push.py` and
  `utils/push_db.py` in that package. Separate authenticated identity
  from existing public labels, chat names and push registration IDs.
  Add storage and tests for issuing expiring one-use invitations,
  claiming one atomically, listing paired devices and revoking one.
  Test expiry, concurrent replay, duplicate labels and isolated
  revocation. Use synthetic devices and keep this step server-internal.
  - Verified in havencore, 2026-12-20. Four agent tests passed in isolated
    PostgreSQL schemas covering expiry, eight competing claims, rollback,
    duplicate labels and isolated revocation. `utils/device_registry.py`
    stores token digests and issues independent pairing IDs. HC-02 can
    use this internal registry for owner commands and HTTPS enrollment.
- [x] **HC-02 — Expose an owner-controlled pairing flow.**
  Provide local owner commands to invite, list and revoke. Document
  the Android contract. Add protected enrollment and identity checks
  over HTTPS. Test unauthorized, expired and revoked credentials, and
  keep credentials out of logs and unauthenticated registration routes.
  - Verified in havencore, 2026-12-20. Six registry and pairing tests
    passed in isolated PostgreSQL schemas. A loopback TLS check confirmed
    enrollment (201), identity (200) and denial after revocation (401).
    See [owner commands and Android contract](companion-pairing.md).
    Configure a trusted HTTPS endpoint before live pairing. No deployment.
- [x] **HC-03 — Pair this phone from Android Settings.**
  Show the destination and requested scopes before pairing. Protect
  credentials with Android Keystore. Handle cancel, forget, revocation
  and offline recovery. Keep legacy chat usable. Verify with a mock
  server and cover wall-display behavior.
  - Verified in havencore-companion-app, 2026-12-20. Debug build and
    lint passed with 46 warnings. All 18 tests passed, including mock TLS
    enrollment, encrypted reload with a test key, offline recovery,
    revocation, forget, cancellation and wall-display privacy. Reviewed
    light and dark Settings renders. Live HTTPS and Android Keystore
    remain device checks. HC-04 needs a new scope beyond identity.
- [x] **HC-04 — Deliver one reminder to one paired phone.**
  Add a device target to the reminder tool and handler. Send an opaque
  hint only to that device. Fetch details after authorization. Test a
  phone and a tablet, expiry, offline pickup and revocation. Never fall
  back to general broadcast for a private reminder.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    43 agent tests and 18 Android tests passed. Isolated PostgreSQL,
    mocked push and HTTPS covered phone/tablet isolation, expiry, offline
    pickup, revocation and notification receipt. Debug build and lint
    passed (46 warnings). Reviewed both pairing themes. See the
    [setup guide](companion-pairing.md) for fresh reminder scope,
    REMINDER_NTFY_ORIGIN and 24-hour pickup. Live delivery and system
    notification appearance remain hardware checks. No deployment.
    HC-05 needs durable task state separate from delivery receipts.
- [x] **HC-05 — Make Done and Snooze reliable.**
  Reconcile reminder state across the phone, dashboard and scheduler.
  Test duplicate delivery, repeated taps, simultaneous completion,
  process death and a delayed retry. Verify only one future reminder
  survives a snooze and none survives completion.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    76 agent tests and 22 Android tests passed. Isolated PostgreSQL
    and mock HTTPS covered duplicate deliveries, concurrent taps,
    interrupted dispatch, persisted job reconstruction and late retries.
    Snooze left one 10-minute deadline and Done left none for that
    occurrence. Dashboard and Android builds passed, lint had 46 warnings.
    Reviewed synthetic Chromium and Robolectric renders. See the
    [outcome contract](companion-pairing.md#done-and-snooze-hc-05).
    Live push, OS process death, reboot and TalkBack remain device checks.
    No deployment.

### Native Android redesign and full HavenCore access

Use the [mobile design brief](../../havencore-companion-app/docs/companion-roadmap.md#native-mobile-redesign-and-full-havencore-access)
and its visual release checks for each item. Keep the experience native
to mobile. Track any missing server contracts here as they surface.

- [x] **HC-06 — Design the mobile experience and map web coverage.**
  Inventory dashboard and playground actions, settings and permissions.
  Prototype Home, a playground and Chat with synthetic data. Review
  light and dark screenshots before settling the design.
  - Verified in havencore-companion-app, 2026-12-20. Mapped 18 web
    routes in the [action inventory](../../havencore-companion-app/docs/mobile-coverage.md).
    Reviewed [native Home, Chat and speech studio renders](../../havencore-companion-app/docs/mobile-design.md)
    in both themes with synthetic data. Debug build, lint (46 warnings)
    and 31 tests passed. Check reach, TalkBack and live audio on hardware.
    HC-07 can try the open ring and center dot at launcher sizes.
  - Server gaps for later items include scoped reads, writes and protected
    media, HA rooms and verified controls,
    speaker playback status and stop, memory re-indexing after edits,
    recipient task history, paired decision proof, fresh camera views
    and redacted logs. Keep sensitive controls gated. No deployment.
- [x] **HC-07 — Give HavenCore a distinctive Android icon.**
  Replace the launcher artwork with an original adaptive mark. Check
  round, squircle, themed monochrome, splash and notification
  treatments at actual size.
  - Verified in havencore-companion-app, 2026-12-20. Reviewed the
    [adaptive halo and notification glyph](../../havencore-companion-app/docs/mobile-design.md#android-icon)
    in Android 35 renders at actual size, including round, squircle,
    themed and day/night splash samples. Debug build and 35 tests passed.
    Lint reported 44 warnings and no errors. Check real launcher tints,
    cold launch and the notification shade on hardware. No installation
    or live push. HC-08 starts with the native Home dashboard.
- [x] **HC-08 — Build the native Home dashboard.**
  Bring Today, quick chat, recent conversations, home and system
  status, memory, autonomy and tool discovery together. Make every
  available destination reachable and test offline recovery and deep
  links.
  - Verified in havencore-companion-app, 2026-12-20. Debug build, lint
    (44 warnings, no errors) and 45 tests passed. Android 35 Robolectric
    and MockWebServer covered review and return, chat resume, cold and
    warm notification links, shortcuts, offline recovery and wall privacy.
    Reviewed [Home renders](../../havencore-companion-app/docs/mobile-design.md#home-dashboard)
    in both themes, large text, dynamic color and tablet layouts.
    Browser links are labeled. Memory stays at proposals pending scoped
    reads. No installation or deployment. HC-09 continues with existing
    screens. Check reach, TalkBack, insets, audio and live links on devices.
- [x] **HC-09 — Refresh the existing Android experience.**
  Carry the new design through Chat, History, Settings, pairing,
  sharing, review sheets, voice assist and wall display. Verify
  existing navigation, capture and playback flows.
  - Verified in havencore-companion-app, 2026-12-20. Debug build and
    58 tests passed. Lint reported 44 warnings and no errors. Android 35
    Robolectric and MockWebServer covered navigation, photo consent, four
    camera actions, recording cancellation, delayed history, wake handoff
    and single- and multi-chunk speech. Reviewed [Android screens](../../havencore-companion-app/docs/mobile-design.md#existing-android-screens)
    in both themes, large text, dynamic color, reduced motion and wall
    mode. No installation or deployment. Check TalkBack, insets, camera,
    audio, assistant role and wake detection on hardware.
- [x] **HC-10 — Build the voice and audio playground.**
  Support speech recording, file transcription, voice selection, speech
  generation, preview, saving and sharing. Check provider capabilities
  and preserve drafts across interruptions.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Four mocked agent tests and 68 Android tests passed. Debug build
    and lint passed with 44 warnings. Robolectric and MockWebServer
    covered recording, consent, retries, draft recovery, seeking,
    streaming, save and share. Reviewed [studio renders](../../havencore-companion-app/docs/mobile-design.md#voice-and-audio-playground).
    `GET /api/tts/voices` now marks fallback lists and reports provider
    capabilities. Older agents get buffered WAV. Check live audio,
    file providers and TalkBack on hardware. No deployment or install.
    HC-11 continues Create with images and vision.
- [x] **HC-11 — Build image generation and vision playgrounds.**
  Offer prompt editing, generation controls, progress, results, save
  and share, plus camera or gallery analysis with explicit consent.
  Test failures and retries.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 79 Android tests and nine agent tests passed. Lint
    reported 44 warnings and no errors. Mock HTTPS and Robolectric
    covered consent, retries, job recovery, isolation, expiry and export.
    Reviewed [Android renders](../../havencore-companion-app/docs/mobile-design.md#image-generation-and-vision).
    [HTTPS job grants](../../havencore-companion-app/docs/wire-protocol.md#image-jobs)
    protect only each new job’s agent copies. Keep ComfyUI and legacy
    outputs private. Check live providers, proxy, Keystore, camera, video,
    sharing and TalkBack on hardware. No deployment or install.
    HC-12 starts with room data and authorized state changes.
- [x] **HC-12 — Control the home by room.**
  Add favorites, device search, state and domain-specific controls.
  Verify authorized changes against actual state and distinguish
  unavailable devices.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 89 Android tests and 21 agent tests passed. Lint had
    44 warnings and no errors. Isolated PostgreSQL, simulated HA and
    mock HTTPS covered area mapping, revocation, stale state, delayed
    readback and recovery without replay. Reviewed [Android renders](../../havencore-companion-app/docs/mobile-design.md#rooms-and-device-controls).
    [Owner grants](companion-pairing.md#room-access-hc-12) enable the
    inventory and exact light, fan or switch IDs. Scenes stay read-only.
    Check live HA, proxy, Keystore and TalkBack on devices. No deployment
    or install. HC-13 needs separate speaker routing and playback access.
- [x] **HC-13 — Send audio to selected speakers.**
  Choose phone or room output for generated speech and supported audio.
  Verify routing, volume, stop and failure handling. Never redirect
  private audio to another output.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 98 Android tests and 30 agent tests passed. Lint had
    44 warnings and no errors. Isolated PostgreSQL, simulated HA and
    mock HTTPS covered exact routing, volume readback, stop, cancellation,
    revocation and failure without replay or fallback. Reviewed [Android renders](../../havencore-companion-app/docs/mobile-design.md#room-playback).
    [Separate speaker grants](companion-pairing.md#speaker-playback-hc-13)
    require direct HA players with fixed addresses and HTTPS. Check live
    proxy, sound, stop, codecs and TalkBack on hardware. No deployment
    or install. HC-14 starts with scoped memory reads and edits.
- [x] **HC-14 — Browse and manage memory.**
  Cover memory layers, search, sources, proposals and authorized edits
  or deletion. Test privacy, review, cancellation and stale data.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 110 Android tests and 46 agent tests passed. Lint had
    44 warnings and no errors. Mock HTTPS, isolated PostgreSQL and
    disposable Qdrant 1.17.1 covered privacy, proposal review, cancellation,
    re-indexing and stale edits including concurrent deletion. Reviewed
    [Android renders](../../havencore-companion-app/docs/mobile-design.md#memory-library).
    [Owner grants](companion-pairing.md#memory-access-hc-14) separate read
    and manage access. Phase changes and manual consolidation stay in the
    dashboard pending admin controls. Check live embeddings, proxy, Keystore,
    screen privacy and TalkBack on hardware. No deployment or install.
    HC-15 starts with schedules, run traces and separate approval authority.
- [x] **HC-15 — Manage automations and decisions.**
  Expand Today into schedules, run traces, pending decisions and
  authorized controls. Verify confirmation, concurrent changes and safe
  retries.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 124 Android tests and 99 agent tests passed. Lint had
    44 warnings and no errors. Isolated PostgreSQL, mock HTTPS and
    simulated HA covered concurrent answers, expiry, changed targets,
    revocation and recovery without replay. Reviewed [Android renders](../../havencore-companion-app/docs/mobile-design.md#routines-and-decisions).
    [Owner grants](companion-pairing.md#automation-access-hc-15) separate
    schedule changes, decisions and household pause. Advanced editors
    and other actuator types stay in the dashboard. Check live HA,
    proxy, screen privacy and TalkBack on devices. No deployment or install.
    HC-16 starts with authorized camera views and shared-display privacy.
- [x] **HC-16 — Bring cameras and people to mobile.**
  Cover camera views, detections, profiles and unknown-person review.
  Test access boundaries and shared-display privacy.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 145 Android tests and 79 agent tests passed. Lint had
    44 warnings and no errors. Isolated PostgreSQL, mock HTTPS and
    simulated HA and face services covered revocation, concurrent reviews,
    missing photos, expiry and wall mode. Reviewed [Android renders](../../havencore-companion-app/docs/mobile-design.md#cameras-and-people).
    [Owner grants](companion-pairing.md#camera-and-people-access-hc-16)
    separate exact camera stills, household-wide history and review.
    Zone and profile administration, rescans and bulk cleanup stay in the
    dashboard. Check live frames, recognition, proxy, screen privacy and
    TalkBack on devices. No deployment or install. HC-17 starts with
    system, tools and metrics drill-downs and the coverage audit.
- [x] **HC-17 — Complete system, metrics and dashboard coverage.**
  Add service health, tools and metrics drill-downs. Recheck every web
  action against the mobile inventory, queue remaining gaps and run the
  full visual and accessibility review.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 159 Android tests and 64 agent tests passed. Lint had
    44 warnings and no errors. Mock HTTPS and isolated PostgreSQL covered
    [operations access](companion-pairing.md#operations-access-hc-17),
    revocation during reads, missing metrics, recovery and wall privacy.
    Reviewed [Android renders and accessibility](../../havencore-companion-app/docs/mobile-design.md#system-tools-and-metrics).
    The [original 18-page audit](../../havencore-companion-app/docs/mobile-coverage.md#remaining-work)
    recorded 72 native, 14 partial and 20 open action groups. Check live
    providers, proxy, screen privacy, reach and TalkBack on hardware.
    See the deployment checks above. HC-18 starts with shared tablet roles.

### HavenCore tablet kiosk and room audio

After HC-17, use the [tablet kiosk brief](../../havencore-companion-app/docs/companion-roadmap.md#tablet-kiosk-and-room-audio)
and its visual checks. Keep Companion and Kiosk modes in one Android app.
HavenCore replaces the tablet dashboard. Home Assistant continues to
provide devices, sensors and automations.

- [x] **HC-18 — Design kiosk mode and device roles.**
  Define setup, room assignment, pairing and permissions for a shared
  display. Prototype dashboard, idle and voice states with synthetic
  data. Verify role switching keeps personal content private.
  - Verified in havencore-companion-app, 2026-12-20. The [debug prototype
    and role policy](../../havencore-companion-app/docs/kiosk-design.md)
    cover PIN-gated setup, room choice and optional permissions. Reviewed
    day and night dashboard, idle and voice renders. Debug build and 173
    tests passed, with 44 lint warnings and no errors. Mock HTTPS and
    Robolectric covered identity-only pairing, revocation, role switches,
    chat socket closure and private links. Legacy wall mode still shows
    History. No deployment or install. Check distance, TalkBack, Keystore
    and audio on hardware. HC-19 needs server-enforced room assignments
    and filtered reads per display. The phone grant reads all rooms.
- [x] **HC-19 — Build the customizable tablet dashboard.**
  Give each room its own layout, favorites, controls, household status,
  activity and media. Verify touch and distance readability, reported
  device state, offline recovery and independent tablet layouts.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 192 Android tests and 71 agent tests passed. Lint had
    44 warnings and no errors. [Display grants](companion-pairing.md#shared-display-access-hc-19)
    filter HA readings and allow exact lights and thermostat steps.
    Isolated PostgreSQL, simulated HA and mock HTTPS covered independent
    saved layouts, delayed readback, revocation and recovery without replay.
    Reviewed [day and night renders](../../havencore-companion-app/docs/kiosk-design.md#room-dashboard)
    at full and reduced size. Check mounted distance, glare, touch, TalkBack,
    Keystore and live HA on hardware. No deployment or install.
- [x] **HC-20 — Manage the display and screensaver.**
  Add fullscreen, stay awake while charging, scheduled brightness and
  an in-app screensaver. Test idle, wake, power changes and return to
  the dashboard after touch, voice, motion or a doorbell event.
  - Verified in havencore-companion-app, 2026-12-20. Debug build and
    208 tests passed. Lint had 44 warnings and no errors. Robolectric
    and mock HTTPS covered charging, unplugging, local brightness, idle,
    touch, simulated voice, authorized motion and doorbell wake, lost
    access and relocking. Reviewed [day and night renders](../../havencore-companion-app/docs/kiosk-design.md#display-and-screensaver).
    HC-19 reads refresh every 15 seconds and can miss brief motion.
    Kiosk never unlocks Android. Check mounted brightness, power, mic,
    real HA events and TalkBack on hardware. No deployment or install.
    HC-21 starts with opt-in audio receivers and authenticated room routing.
- [x] **HC-21 — Receive audio and route requests by room.**
  Make opted-in tablets and phones selectable playback destinations.
  Use authenticated device identity and room context. Test volume, stop,
  quiet hours, revocation and loss of connectivity without rerouting.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 223 Android tests and 51 agent checks passed. Lint had
    44 warnings and no errors. Mock HTTPS, isolated PostgreSQL and
    simulated HA and playback covered [receiver grants](companion-pairing.md#android-receivers-and-room-requests-hc-21),
    duplicate labels, explicit groups, volume, quiet hours, stop, expiry,
    revocation and disconnect without rerouting. Reviewed [native renders](../../havencore-companion-app/docs/kiosk-design.md#room-audio-and-requests).
    Check live audio, stop latency, focus and TalkBack on hardware. No
    deployment or install. HC-22 can reuse the room request resolver
    and suspend incoming playback during voice turns.
- [x] **HC-22 — Bring Selene and voice interaction into the dashboard.**
  Integrate the avatar, wake word, touch, captions and spoken replies
  in-app. Check lip-sync, expressions, interruption, follow-up and
  return to idle with the avatar enabled and disabled.
  - Verified in havencore-companion-app, 2026-12-20. Debug build and
    242 Android tests passed. Lint had 44 warnings and no errors.
    [Room voice and renders](../../havencore-companion-app/docs/kiosk-design.md#room-voice)
    cover touch, wake, captions, streaming, interruption, one optional
    follow-up and idle. Mock HTTPS and Robolectric checked room access,
    light confirmation, focus and revocation. Chromium checked expressions
    and mouth positions for the original model, replaced in HC-23.
    Check live wake, echo, sync and TalkBack on the tablet.
    No deployment or install.
- [x] **HC-23 — Create a moon avatar for Selene.**
  Compare [moon concepts](../../havencore-companion-app/docs/companion-roadmap.md#hc-23--create-a-moon-avatar-for-selene)
  and replace the kiosk’s bundled character with an original, subtly
  expressive moon. Reuse HC-22 voice states and lip-sync. Keep the avatar
  optional and off by default. Verify day and night layouts, reduced
  motion, interruption and voice controls with the avatar on and off.
  - Verified in havencore-companion-app, 2026-12-20. Debug build and
    245 Android tests passed. Lint had 44 warnings and no errors.
    Compared [three designs and native renders](../../havencore-companion-app/docs/kiosk-design.md#selenes-moon)
    in both themes. The Compose moon defaults off. Robolectric and mock
    HTTPS covered idle, reduced motion, five vowels, missing and late
    cues, interruption and voice controls with the moon on and off.
    Check distance, TalkBack, frame pacing and live lip-sync on the
    tablet. No install or deployment. HC-24 needs room grants and
    interruption rules for alerts and cameras.
- [x] **HC-24 — Show announcements, cameras and contextual information.**
  Route household alerts and authorized camera views to selected rooms.
  Coordinate room-specific grants and interruptions with active voice turns.
  Test doorbell wake, competing events, expiry, dismissal and privacy.
  - Verified in havencore and havencore-companion-app, 2026-12-20.
    Debug build, 260 Android tests and 54 agent tests passed. Lint
    had 44 warnings and no errors. [Owner rules](companion-pairing.md#household-alerts-hc-24)
    route public HA alerts and temporary camera previews. Mock HTTPS,
    isolated PostgreSQL and synthetic HA covered two rooms, quiet hours,
    wake, interruptions, expiry, dismissal and revocation. Reviewed
    [native renders](../../havencore-companion-app/docs/kiosk-design.md#household-alerts).
    Check live timing, camera freshness, sound and TalkBack on the tablet.
    No deployment or install. HC-25 needs per-display owner access
    that preserves local opt-ins.
- [x] **HC-25 — Manage kiosks remotely and verify reliability.**
  Configure paired displays from an owner phone and report health.
  Test recovery from reboot, power and network loss. Verify access
  controls and record hardware results and outstanding device checks.
  - Verified locally in havencore and havencore-companion-app, 2026-12-20.
    [One owner phone per display](companion-pairing.md#remote-display-management-hc-25)
    and local opt-in enable health reports, brightness and screensaver
    edits. Debug build, 272 Android tests and 53 agent checks passed.
    Lint had 44 warnings and no errors. Mock HTTPS, isolated PostgreSQL
    and Robolectric covered cold start, power, outage recovery, access
    and revocation. An accelerated run confirmed 24 edits across 5,760
    reports. Reviewed [native renders and recovery](../../havencore-companion-app/docs/kiosk-design.md#remote-management-and-recovery).
    Deployed and installed on both devices as recorded above.
    This completed the first kiosk series.

### Configurable kiosks

Use the [implementation brief](../../havencore-companion-app/docs/kiosk-builder.md)
and [interactive prototype](../../havencore-companion-app/docs/kiosk-builder.html)
for HC-26 through HC-37. The prototype is a visual and interaction reference.
Build the production experience in native Compose and the paired agent API.
Use the [test guide](development.md#companion-development) and synthetic
fixtures. Update the paired API and Android wire docs together when a contract
changes. Record Android evidence in the [roadmap](../../havencore-companion-app/docs/companion-roadmap.md).
For UI work, compare native renders with the prototype under both themes.
Record gaps for hardware separately.

- [x] **HC-26 — Store a versioned dashboard for each paired display.**
  Server only. Start in `services/agent/selene_agent/utils/device_registry.py`
  and the isolated database fixtures in `tests/test_device_registry.py`
  and `tests/test_displays.py`. Implement schema initialization, validated
  dashboard records and atomic revision-checked create, read and replace.
  Bind each record to its display and assignment. Include exact entity IDs,
  allowed actions, label, precision, header and grid rectangles by column
  count. Distinguish no record from a saved empty dashboard. Leave existing
  HTTP behavior and room grants intact. Test schema reruns, two tablets,
  concurrent saves, invalid layouts, reassignment and revocation. Prove
  that edits preserve manager, alert and audio grants. Document the model
  and the interface HC-27 can use.
  - Server, 2026-12-20. Added [dashboard storage](companion-pairing.md#dashboard-storage-hc-26).
    38 agent tests passed with disposable PostgreSQL schemas, including
    competing creates and replacements, schema reruns, isolation, invalid
    layouts, grant preservation, reassignment and revocation. No deployment
    or hardware checks. HC-27 adds editor authorization.
- [x] **HC-27 — Authorize kiosk setup and browsing across rooms.**
  Server. Add a short-lived editor session for one paired tablet using
  a one-use owner setup code. Support first setup before room assignment
  and later PIN-protected editing. Expose a searchable, restricted HA
  catalog with real areas, unassigned devices, channel names, measurement
  classes, units and capabilities. Test expiry, replay, revocation, wrong
  tablet, duplicate labels and denial to ordinary display and appearance
  credentials. Document how the owner starts an edit.
  - Server, 2026-12-20. Added [owner setup](companion-pairing.md#kiosk-editor-hc-27) and searchable metadata. 41 tests passed with disposable PostgreSQL schemas and simulated HA, including concurrent redemption, expiry, role isolation, duplicate labels and mid-request revocation. No deployment or device checks. HC-28 must recheck editor access inside the publication transaction.
- [x] **HC-28 — Publish selections and enforce them on reads and writes.**
  Server. Add revision-checked publication, initial assignment and a
  locked feed using exact selections independent of routing area. Verify
  owner authority for access changes. Support presentation edits without
  expanded grants. Preserve legacy behavior until migration, then prevent
  old routes or stale commands from bypassing the selection. Check mixed
  areas, empty selection, bulk limits, removed targets, light and thermostat
  readback, stale revisions, group exclusion and concurrent revocation.
  - Server, 2026-12-20. Added [publication and locked access](companion-pairing.md#dashboard-publication-hc-28).
    56 tests passed with disposable PostgreSQL schemas and simulated HA,
    including mixed areas, empty selection, limits, missing targets, groups,
    stale commands, light and climate readback, editor rotation and revocation.
    No deployment or hardware checks.
  - HC-26–28 review, 2026-12-20. Two new server tests reproduced
    retained legacy grants and a group with one other member. Publication
    now clears the old lists atomically. Catalog, reads and adjustments
    reject that group. All 80 checks passed with isolated PostgreSQL
    schemas and synthetic HA. No deployment.
- [x] **HC-29 — Connect Android to the new dashboard and migrate favorites.**
  Android. Add typed paired clients, revision-aware state and owner drafts.
  Seed legacy drafts from authorized visible favorites in their saved order.
  Preserve explicit empty layouts, read-only access, local opt-ins and
  wake dependencies. Keep legacy mode until successful owner publication.
  Test old and new server responses, rotation, conflicts, lost replies,
  relocking and revocation with mock HTTPS. Prevent stale voice or touch
  requests during transitions.
  - Android, 2026-12-20. [Migration and recovery](../../havencore-companion-app/docs/kiosk-design.md#dashboard-migration)
    passed mock HTTPS tests for ordered and empty selections, owner
    relocking, rotation, revocation, conflicts, lost replies and stale
    commands. Debug build and lint passed with 44 warnings. All 283
    Android tests passed. Reviewed native day, night and large-text
    renders. HC-30 can use the published document for the grid. HC-31
    connects the owner picker to the tested controller. No install or
    hardware checks.
- [x] **HC-30 — Render the native device grid and compact landscape.**
  Android. Build a reusable tile registry and responsive grid shared by
  preview and the locked screen. Match the panoramic day and night design,
  Compact default, Thin and Scenic choices, clock expansion, filters and
  custom device icons. Use main names and the brief's sensor defaults.
  Test precision, unknown and stale states, label collisions, pending
  actions, existing control readback, large text and rotation. Compare
  1120 × 700 and portrait renders with the reference.
  - Android, 2026-12-20. The [native grid and renders](../../havencore-companion-app/docs/kiosk-design.md#native-device-grid)
    cover published layouts and read-only preview. Debug build and all
    296 tests passed. Lint had 44 warnings and no errors. Robolectric
    and mock HTTPS verified precision, naming, stale states, filters,
    rotation and light and thermostat readback. Compared day, night,
    portrait and large-text renders. No install, deployment or hardware
    checks. HC-31 connects the owner picker to the draft and preview.
- [x] **HC-31 — Let owners choose devices at setup and edit them later.**
  Android. Wire first setup and PIN-protected Owner mode to the same
  catalog and draft. Support search, room and type filters, eligible bulk
  selection, names, per-tile Auto or 0–2 decimals, view-only defaults,
  explicit controls, header choice, preview, cancel and save and lock.
  Test fresh and migrated displays, visual-only edits, failed saves,
  conflict recovery and clearing catalog access on lock. Verify preview
  cannot send actions and published changes survive restart.
  - Android, 2026-12-20. The [owner editor](../../havencore-companion-app/docs/kiosk-design.md#owner-editor)
    supports setup, migration, PIN-only appearance edits and explicit
    controls. Debug build and lint passed with 44 warnings. All 306
    tests passed with fresh workers after speaker picker timeouts.
    Mock HTTPS covered inert preview, relocking, save failures and restart.
    Reviewed day, night, portrait and large-text renders. No install,
    deployment or hardware checks. HC-32 adds movement and resizing.
- [x] **HC-32 — Move and resize widgets on the grid.**
  Android. Implement drag, four corner handles, snapped cells, swaps,
  displacement, intentional gaps, edge scrolling, undo and accessible
  position and size controls. Save independent layouts by column count.
  Test bounds and overlap with randomized placements plus Compose gestures,
  cancellation, preview, rotation, saving and reopening. Confirm gestures
  cannot operate a device. Match the prototype's editor.
  - Android, 2026-12-20. [Arrange tiles](../../havencore-companion-app/docs/kiosk-design.md#arrange-tiles)
    saves independent positions and sizes by column count. Debug build
    and all 317 tests passed. Lint had 44 warnings and no errors.
    6,000 randomized placements, Compose gestures and mock HTTPS covered
    bounds, undo, cancellation, rotation and reopening a saved layout.
    Editing and preview sent no device commands. Compared native day
    and night renders with the prototype. No install, deployment or
    hardware checks. HC-33 adds authorized fan and switch controls.
- [x] **HC-33 — Add authorized fan and switch controls.**
  Both. Support exact fan and switch power and capability-dependent fan
  speed and light brightness. Keep actions independently grantable.
  Confirm state from fresh HA reads. Test unsupported levels, groups,
  partial permissions, stale state, revocation, failed readback and no
  replay. Review active, pending, view-only and unavailable tile states.
  - Server and Android, 2026-12-20. [Independent grants](companion-pairing.md#display-controls-hc-33)
    cover power and levels on exact IDs. The device must be on to change levels.
    88 agent and 325 Android tests passed. Debug build and lint passed
    with 44 warnings. Isolated PostgreSQL, synthetic HA and mock HTTPS
    covered unsupported steps, groups, partial grants, stale commands,
    mid-request revocation and failed readback without replay. Reviewed
    [day, night and narrow renders](../../havencore-companion-app/docs/kiosk-design.md#device-controls).
    No deployment, install or hardware checks. HC-34 extends typed and
    spoken requests to the published selection.
- [x] **HC-34 — Limit Selene to this tablet's published devices.**
  Both. Extend typed and spoken kiosk requests using the same selection,
  aliases, real areas, precision and action permissions as touch. Resolve
  ambiguity before acting. Keep explicit confirmation and recheck revision
  and permissions on the server. Start with local resolution. Any model
  context must be derived server-side and exclude private chat, unrestricted
  tools and camera frames. Test two kiosks, off-screen tiles, filters,
  bulk requests, duplicate names and removal mid-turn.
  - Server and Android, 2026-12-20. [Local requests](../../havencore-companion-app/docs/kiosk-design.md#requests-on-a-published-dashboard)
    use the full published selection and require a tap. The [agent](companion-pairing.md#published-kiosk-requests-hc-34)
    checks each exact action, area and revision. 76 agent and 338 Android
    tests passed with synthetic HA, isolated PostgreSQL and mock HTTPS,
    including two displays, filters, off-screen tiles, duplicate names,
    bulk interruption and removal during speech. Debug build and lint
    passed with 44 warnings. Reviewed day, night and large-text renders.
    No deployment, install or hardware checks. HC-35 covers individual
    camera stream authorization.
- [x] **HC-35 — Serve individually authorized camera streams.**
  Server. Separate continuous camera permission from event snapshots.
  Require individual selection and support revocation. Implement a paired
  HTTPS playback path for compatible HA streams, authorizing playlists,
  segments and keys for the current display and revision. Keep upstream
  URLs and credentials private. Test with synthetic media, including
  two displays, expiry, removal, failures and snapshot-only sources.
  - Server, 2026-12-21. [Individual stream grants](companion-pairing.md#live-kiosk-cameras-hc-35)
    and paired video-only HLS passed 115 agent tests with isolated
    PostgreSQL and synthetic HA. Covered two displays, snapshot isolation,
    expiry, removal, mid-request revocation and invalid media. A separate
    loopback HTTPS check matched all 24 decoded frames to the synthetic
    source. No deployment or hardware checks. HC-36 adds local consent
    and playback using the [Android contract](../../havencore-companion-app/docs/wire-protocol.md#live-kiosk-cameras-hc-35).
- [x] **HC-36 — Add resizable live camera previews to Android.**
  Android. Implement individual camera selection with local opt-in,
  muted inline playback, pause, expansion and explicit stalled or
  snapshot-only states. Stop and clear frames on removal, background,
  owner entry, screensaver and access loss. Test two synthetic streams,
  unrelated device changes, resizing, interruption and cleanup.
  Verify no bulk camera grants, recording or access by Selene.
  - Android, 2026-12-21. [Live camera tiles](../../havencore-companion-app/docs/kiosk-design.md#live-camera-tiles)
    require individual publication and a local switch. Media3 fetched
    two synthetic HLS feeds over mock HTTPS. Robolectric covered resizing,
    unrelated updates, pause, expansion, interruption, expiry, removal
    and access loss. Reviewed day, night and large-text renders. Debug
    build, lint (47 warnings) and 351 Android tests passed. No deployment,
    installation or hardware checks. HC-37 covers integrated recovery.
- [x] **HC-37 — Verify the complete kiosk upgrade and recovery flows.**
  Both. Run the combined server and Android suites and review native
  screenshots against the brief. Exercise HC-25 upgrade and new pairing,
  independent tablet layouts, saved permissions, offline recovery,
  concurrent edits, alerts, audio, wake, voice and streams together.
  Fix regressions, update setup and recovery docs and leave a separate
  mounted-tablet checklist for touch, TalkBack, glare, latency, decoder
  limits, heat and power. Record deployment and hardware status separately.
  - Server and Android, 2026-12-21. Verified [upgrade and recovery](companion-pairing.md#kiosk-upgrade-and-recovery)
    on two simulated tablets, including new pairing, conflicting saves,
    phone edits, alerts, audio, wake, voice and HLS. Fixed stale camera
    consent after missed revisions. Replayed agent feeds on Android and
    compared [native renders](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    with the prototype. Passed 765 isolated agent tests on rerun (live
    memory review excluded), 353 Android tests, debug build and lint
    (47 warnings). See [deployment and hardware evidence](#deployment-and-hardware-evidence)
    for the subsequent rollout.

### Kiosk owner access

- [x] **HC-38 — Edit the paired tablet after one owner PIN unlock.**
  Both. Once the six-digit per-device PIN unlocks Owner settings, allow
  all dashboard and device changes without any further authentication
  prompt. Remove the setup code from the owner workflow, including
  catalog, camera selection, first publication and later edits. Keep
  initial pairing, local PIN protection, per-display isolation, selected
  device permissions, local choices and revocation. Never send the PIN
  to the server. Verify migration and relocking in both repositories.
  - Verified in both repositories, 2026-12-21. The [agent](companion-pairing.md#kiosk-editor-hc-27)
    trusts the paired display to enforce the local PIN. Android supports
    repeated saves until relock. Migration, isolation, revocation and
    [editor screens](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    checked with synthetic data. Passed 777 isolated agent tests (live
    memory review excluded), 356 Android tests, debug build and lint
    (47 warnings). No deployment, install or hardware checks at that point.

### Dashboard permissions

- **[Deployed](#deployment-and-hardware-evidence), 2026-12-21 UTC.** The [Permissions page](companion-pairing.md#dashboard-permissions)
  manages phone and kiosk grants with eight editable starter roles.
  Existing pairings keep individual settings. Role changes propagate to
  assigned devices. Exact targets and local consent remain separate.
  The dashboard has no login and requires a trusted network. Owner PIN
  unlock stays on the tablet. Passed 777 isolated server tests (excluding
  live memory consolidation), 356 Android tests, lint with 47 warnings
  and the production dashboard build. Desktop and mobile Chromium checks
  used synthetic devices and verified role CRUD, conflict handling,
  camera confirmation, room removal and revocation.

### Camera work

Follow the [camera plan](camera-plan.md) and [service boundaries](services/camera/design.md).
Each lettered entry is one coding step. Server includes the dashboard.
Both means server and Android. Use the [test scenarios](services/camera/verification.md#required-scenarios)
and [development checks](development.md#companion-development). Keep
current API, pairing, Android wire and mobile coverage docs aligned as
changes ship. Test changes with fixtures. Physical checks, capture of
household media, real notifications and deployment remain separate.

#### Improve the existing recognition path

- [x] **CAM-01a — Persist explicit face outcomes and review eligibility.**
  Server. Follow the [first migration](services/camera/design.md#first-migration).
  Align fresh and upgraded schemas, preserve source IDs and history, and
  test legacy no-face, null scores, deleted people, rejected and confirmed
  rows. Keep retention, cleanup and current public contracts unchanged.
  - Server, 2026-12-22. The [face service](services/face-recognition/README.md#detection-outcomes-and-review-eligibility)
    stores outcomes, quality reasons and original trigger IDs. PostgreSQL
    computes `review_eligible`. Scored legacy rows without a person stay
    uncertain because the original match threshold is unknown.
    Passed [46 isolated face tests](../services/face-recognition/README.md#isolated-tests)
    covering fresh and upgraded schemas, migration reruns, history, cleanup
    and synthetic triggers. All 840 isolated agent tests passed on rerun
    (live memory review excluded). CAM-01b must also check photo availability
    and expiry. No deployment, installation, hardware trial or real notification.
- [x] **CAM-01b — Apply eligibility to history, tools and review writes.**
  Server. Filter before limits in face and paired SQL. Recheck eligibility
  on review. Preserve old reads, receipts and MQTT distinctions. Verify
  visitor tools, last seen, pagination, expired evidence and grant denial.
  - Server, 2026-12-22. [History and review](services/face-recognition/README.md#detection-outcomes-and-review-eligibility)
    retain activity, skip unavailable evidence when filling review pages
    and recheck writes. Visitor tools and last seen exclude dismissed
    or unreliable sightings. CAM-01c can use the [new event fields](../../havencore-companion-app/docs/wire-protocol.md#paired-cameras-and-people)
    alongside the phone grant. Migrate the face service first at rollout.
    Passed 53 face tests, 846 isolated agent tests on rerun (live memory
    review excluded), dashboard build, 12 Chromium tests and mobile coverage.
    A synthetic agent and face service check verified photos, review receipts,
    visitor counts and grant denial together. No deployment, installation,
    hardware trial or real notification.
- [x] **CAM-01c — Show activity separately from review.**
  Both. Update dashboard and phone labels, counts and available actions.
  Verify old and new responses, unavailable photos and a mixed timeline.
  - Dashboard and Android, 2026-12-22. [Activity and Needs review](services/face-recognition/README.md#managing-the-review-queue)
    count events on the current page. Older responses remain readable.
    Identify and Ignore require explicit eligibility, a loaded photo and
    the [phone grant](companion-pairing.md#private-images-and-review) on Android.
    Both synthetic timelines kept nine events and one review. Passed the
    dashboard build, 18 Chromium tests, mobile coverage, Android debug build,
    offline lint (13 warnings) and [367 simulated tests on rerun](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    No deployment, installation, hardware trial or real notification.
- [x] **CAM-02a — Measure individual quality factors.**
  Server. Return source dimensions, landmarks, pose, blur, exposure and
  detector reasons. Add synthetic edge cases and redacted comparison output.
  - Server, 2026-12-22. The [face scorer](services/face-recognition/README.md#quality-scoring)
    reports independent diagnostics. Empty crops score zero. All 81 isolated
    face tests passed. Scores matched the previous scorer on 1,024 synthetic
    detections with visible crops. Two [offline comparisons](../services/face-recognition/README.md#compare-face-quality-offline)
    produced identical redacted JSON and all 14 cases met expectations.
    The 20 × 20 crop still passed at 0.703. CAM-02b can compare minimum
    widths of 70, 85 and 100 pixels by camera and lighting condition.
    No deployment, installation, hardware trial or real notification.
- [x] **CAM-02b — Gate matching by camera and conditions.**
  Server. Compare candidate settings in replay first. Test tiny, turned,
  obscured and IR faces, independent review and learning floors and rollback.
  - Server, 2026-12-22. [Camera quality profiles](services/face-recognition/README.md#camera-quality-profiles)
    use color and near-monochrome frames as day and IR proxies. Automatic
    learning defaults off on profiled cameras. Two identical [offline replays](../services/face-recognition/README.md#compare-camera-gates-offline)
    rejected all 28 weak views. Widths of 70, 85 and 100 px retained 14,
    10 and 6 of 16 clear views. No global cutoff selected. All 131 isolated
    face tests passed, including rollback. CAM-03a should retain the saved
    camera and both quality checks on rescan. No deployment, installation,
    hardware trial or real notification.
- [x] **CAM-03a — Make rescan complete and resumable.**
  Server. Use stable cursors, dry run, cancellation, totals and conflict
  checks. Reach older rows after 200 consecutive misses. Never auto-enroll
  in preview or send historical alerts.
  - Server, 2026-12-22. [Rescans](services/face-recognition/README.md#managing-the-review-queue)
    checkpoint the latest job in PostgreSQL. The dashboard previews first
    and rechecks matches before labeling without training. Legacy direct
    runs keep the learning gates. All 142 isolated face tests passed,
    including 201 misses before one match, cancellation, restart, rollback
    and conflicts. The proxy test, dashboard build, 20 synthetic Chromium
    tests and 134 coverage references passed. Companion docs only (`10ca758`).
    CAM-03b should use the same subject selection in `rescan.match` and
    live capture. No deployment, installation, hardware or real alerts.
- [x] **CAM-03b — Match one subject at a time.**
  Server. Prevent mixed embeddings, retain exact crop provenance, compare
  distinct identities and test ambiguity, seam duplicates and gallery rebuild.
  - Server, 2026-12-22. [Single-subject matching](services/face-recognition/README.md#matching-one-subject)
    checks distinct people and agreement across views. Mixed bursts stay
    in Activity. [Saved evidence](services/face-recognition/README.md#saved-subject-and-gallery-rebuild)
    binds the box, camera, tiling and JPEG digest. All 181 isolated face
    tests and 134 coverage references passed, including seam duplicates,
    a runner-up behind 18 references, stale photos and panoramic rebuild.
    CAM-03c can use the private subject record and gallery detection link.
    Calibrate separation and inspect skipped legacy references before
    rollout. No deployment, installation, hardware or real notifications.
- [x] **CAM-03c — Separate correction from adding a reference.**
  Server. Version review actions, serialize dashboard, phone and job
  writes, verify receipts and handle undo, stale photos and partial failures.
  - Server, 2026-12-22. [Versioned review](services/face-recognition/README.md#versioned-detection-review)
    separates labels and corrections from explicit learning. Use the
    [paired contract](../../havencore-companion-app/docs/wire-protocol.md#versioned-detection-review)
    (companion docs `f1b2e37`) and separate dashboard route in CAM-03d.
    Preview the crop, check the revision and receipt, and never fall back
    to legacy confirm for labeling. Primary or untraceable contributions
    can block correction. Only recorded dependencies can be rechecked.
    All 203 isolated face tests, 46 targeted agent tests and 138 coverage
    references passed. A synthetic cross-service run verified seven writes
    and seven replays with disposable PostgreSQL and in-memory Qdrant.
    No deployment, installation, hardware or real notifications.
- [x] **CAM-03d — Expose safe corrections on web and phone.**
  Both. Preview the exact subject. Separate labeling and authorized learning.
  Test legacy confirmation, wrong matches, concurrent edits and lost replies.
  - Verified locally, 2026-12-22. Dashboard and [companion](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    (`1973a69`) preview the selected crop, confirm a reference separately
    and verify v2 receipts. Activity supports correction and undo. Refresh
    after conflicts or lost replies. Neither client retries or falls back
    to legacy confirmation. The existing phone grant is `people_review`.
  - Production web build, 25 Chromium tests, 49 isolated face tests,
    29 agent tests and 135 coverage references passed. Android debug build,
    lint (11 warnings, zero errors) and 375 tests passed on rerun after an
    interruption. Reviewed synthetic Chromium and Robolectric renders.
    No deployment, install, hardware checks or real notifications.

#### Build the local camera service

- [x] **CAM-04a — Create the camera package and deterministic replay.**
  Server. Add the private service skeleton, adapter interfaces, fake clock,
  scenario format and a runnable offline smoke test with no live dependencies.
  - Server, 2026-12-22. [Offline replay](../services/camera/README.md#offline-smoke-test)
    passed 10 standard-library tests and one in-process FastAPI test.
    Source and installed CLI reports were byte-identical for three synthetic
    cameras, six observations and one reset. Visits use fixture grouping.
    No deployment, device access or notifications.
- [x] **CAM-04b — Version camera profiles and settings.**
  Server. Implement validated configuration, secret references, capabilities,
  CLI import, redacted export, revision conflict tests and known-good restore.
  - Server, 2026-12-22. [Settings v1](../services/camera/README.md#camera-settings-v1)
    uses fixture-only YAML and a separate local inventory. All 26 camera
    tests passed, including seven in disposable PostgreSQL 15 schemas.
    One of four concurrent edits won. The installed CLI restored revision
    1 as 3. Failed activation left state intact. Restore refused to drop
    a new mask or restart a stopped input.
    No deployment, live capture, device changes or notifications.
- [x] **CAM-04c — Ingest concurrent local video streams.**
  Server. Supervise independent readers, bound queues and reconnect safely.
  Test three generated streams with stalls, format changes and stale frames.
  - Server, 2026-12-22. All 39 camera tests passed, including disposable
    PostgreSQL 15 and [generated video](../services/camera/README.md#concurrent-video-ingest).
    Both peers advanced through one stall. The restarted reader rejected
    old frames. Decoded width and compressed header changes reset epochs.
    Both H.264 roles recovered over loopback RTSP. Installed 0.3.0 also
    drained three files. CAM-04d must check timing uncertainty and mask
    private frames before use. No deployment, device access or notifications.
- [x] **CAM-04d — Recover pre-roll and aligned high-resolution frames.**
  Server. Add compressed rings, keyframe lookup, clock alignment, privacy
  masks and stop controls. Verify memory limits and missing intervals.
  - Server, 2026-12-22. All 51 camera tests passed with disposable
    PostgreSQL and generated video. Verified B-frame timing, both masks,
    missing intervals and cancellation while two peers kept running.
    Three [simulated rings](services/camera/verification.md#test-harness)
    held 60 MB total and cleared on stop. Installed 0.4.0 aligned a masked
    3840 × 1920 frame to its substream. CAM-04e can consume
    [masked pictures and gaps](../services/camera/README.md#masked-recovery).
    Physical calibration pending. No deployment, devices or notifications.
- [x] **CAM-04e — Store private event evidence.**
  Server. Add masked stills and optional silent clips, retention, quotas,
  erasure, crash reconciliation and reserve tests. Default recording off.
  - Server, 2026-12-22. All 67 camera tests passed with package 0.5.0,
    disposable PostgreSQL and synthetic video. [Private event storage](../services/camera/README.md#private-event-evidence)
    requires separate still and clip opt-ins. Verified masks, silent
    playback, expiry, shared erasure, revocation during writes, concurrent
    quotas and [simulated disk and crash recovery](services/camera/verification.md#test-harness).
    CAM-05f should schedule reconciliation, sweeps and storage warnings.
    No deployment, device access or notifications.
- [x] **CAM-05a — Add motion filtering and a CPU object detector.**
  Server. Compare whole-frame and tiled detections, periodic scans and
  class coverage against known boxes. Save throughput and miss counts.
  - Server, 2026-12-22. All 83 camera tests passed with package 0.6.0,
    isolated PostgreSQL, generated video and the pinned ONNX CPU model.
    Two [synthetic runs](services/camera/verification.md#cpu-detection-baseline)
    agreed on 36 whole-frame and 8 tiled misses among 57 supported boxes
    at full cadence. Parcels are unsupported. Tiling reached 38 calls/s
    but exceeded the 25 ms mean target. No hardware trial, deployment,
    device changes or real notifications.
- [x] **CAM-05b — Support the directly attached USB Coral.**
  Server. Add a versioned Edge TPU worker, runtime manifest and CPU
  fallback. Simulate device loss, backpressure, reinitialization and fairness.
  - Server, 2026-12-22. All 95 camera tests passed against package 0.7.0
    with isolated PostgreSQL, generated video and the ONNX model.
    Simulations covered loss mid-scan, queue pressure, timeout, cancellation,
    three-camera fairness, CPU fallback, sensor-only gaps and recovery.
    See [worker and runtime pins](../services/camera/README.md#usb-coral-worker)
    and [device checks](#device-checks). No deployment or notifications.
- [x] **CAM-05c — Track individuals and moving objects.**
  Server. Compare tracker adapters. Test crossings, occlusion, stationary
  subjects, camera resets, uncertain associations and independent identities.
  - Server, 2026-12-22. All 110 camera tests passed on wheel 0.8.0
    with isolated PostgreSQL, generated video, ONNX and simulated USB.
    Two [tracker replays](services/camera/verification.md#tracker-comparison)
    agreed on zero BYTE switches versus two for overlap across 34 boxes.
    Both split the ambiguous pair. Source timing, resets, gaps, quiet
    frames, empty scans and producer changes verified. No deployment,
    hardware trial or notifications.
- [x] **CAM-05d — Resolve a face from the best views of each track.**
  Server. Map panoramic regions across streams, verify timestamps, reuse
  face decisions and test a late clear view, two people and a busy GPU.
  - Server, 2026-12-22. All 124 camera and 214 face tests passed with
    generated video, isolated PostgreSQL and simulated face inference.
    [Selection checks](services/camera/verification.md#track-face-selection)
    covered late clear views, separate seam and visitor crops, stale
    work, segment breaks and GPU backpressure. Private matcher only.
    No deployment, live recognition, hardware or notifications.
- [x] **CAM-05e — Persist visits and publish revision notices.**
  Server. Add observations, links, visit state, outbox, private reads and
  recovery. Test duplicate triggers, sound-only visits and reversible grouping.
  - Keep [face decisions](../services/camera/README.md#face-selection)
    scoped to the full `identity_key` and selected timestamps. A missing
    decision or unusable face must never become an unmatched visitor.
  - Verified in havencore, 2026-12-22. All 145 camera tests passed from
    wheel 0.10.0 with disposable PostgreSQL and isolated Mosquitto.
    [Visit checks](services/camera/verification.md#visit-persistence-and-notices)
    covered competing triggers, sound alone, reversible membership, exact
    face evidence, rollback, restart and notice retries. No deployment,
    live access or real notification.
- [x] **CAM-05f — Integrate the new service in shadow mode.**
  Server. Add opt-in Compose wiring, private service authentication, health,
  a legacy adapter and one producer per camera. Rehearse isolated comparisons
  and switching back without duplicate capture, learning or delivery.
  - Check [fallback timing](services/camera/verification.md#usb-coral-results).
    Start with a 400 ms budget for synchronized tiled scans within the
    sample freshness limit. Expose the pool's active backend and reason.
  - Bind [private reads](api-reference.md#private-camera-visits) through
    `create_app(authorized_feed=...)`. Only the supervisor should
    [recover writers and schedule ticks](../services/camera/README.md#visit-history-v1).
    Keep shadow state and broker traffic isolated from legacy side effects.
  - Server, 2026-12-22. Passed 151 camera and 216 face tests. The
    [isolated image trial](services/camera/verification.md#shadow-comparison)
    compared generated bursts with ONNX, private PostgreSQL and Mosquitto.
    Verified authenticated reads, one supervisor, simulated USB fallback,
    stop, restart and rollback without extra legacy work. The opt-in
    [mirror](../services/camera/README.md#shadow-service) copies existing
    frames. Proxy receipt time has unknown exposure uncertainty. No
    deployment, device access, household capture or real notifications.

#### Understand events

- [x] **CAM-06a — Map Home Assistant camera capabilities and events.**
  Server. Bind person, animal, vehicle, motion, contact and doorbell inputs
  explicitly. Test overlapping classes, renames, disconnects and HA-only fallback.
  - Keep HA credentials in the agent. The [shadow supervisor](../services/camera/README.md#shadow-service)
    owns the per-camera writers and ticks. A copied burst, topic suffix or
    outcome does not establish a sensor class. Preserve opaque source IDs
    and avoid a second capture or delivery path.
  - Server, 2026-12-22. Passed 156 camera and 138 agent tests. The
    [isolated trial](services/camera/verification.md#home-assistant-observation)
    recorded six HA classes and four video observations in one visit.
    Verified [explicit inputs](../services/camera/README.md#home-assistant-inputs),
    opaque keys, duplicate suppression, renames, disconnects and HA alone
    without a model. No deployment, live HA, device changes or real notifications.
- [x] **CAM-06b — Detect selected sounds locally.**
  Server. Add microphone opt-in, CPU classifier and level triggers. Test
  unsupported classes, weather, echo, silence and immediate buffer clearing.
  - Keep microphone consent independent of HA and kiosk playback. The
    [supervisor](../services/camera/README.md#shadow-service) owns all visit
    writers and ticks, including sensors without a video reader. Keep raw
    samples out of observations, notices and storage.
  - Server, 2026-12-22. Passed 173 camera tests. The
    [isolated trial](services/camera/verification.md#local-sound) recorded
    one generated alarm alongside six HA and four video observations.
    Verified CPU inference, independent level triggers, interference gates,
    opt-out, buffer clearing and a blocked reader stop. Field accuracy
    remains unverified. No deployment, live capture or real notifications.
- [x] **CAM-06c — Correlate sound and video.**
  Server. Test multiple microphones, a knock off screen, an impact near a
  vehicle, uncertain timing and sound-only history without retaining speech.
  - [Local sound](../services/camera/README.md#local-sound) reports the
    midpoint of a 975 ms window with 480 ms hops. Allow for placement
    uncertainty and unknown upstream delay. Keep the supervisor's existing
    camera writers, preserve source observations and avoid inferring a cause.
  - Server, 2026-12-22. Passed 188 camera tests and two
    [isolated image checks](services/camera/verification.md#sound-and-video-timing).
    Two microphones shared a group ID while keeping separate observations.
    Verified an off-screen knock, an impact near a vehicle, gaps, split
    and merge, and no sighting link for uncertain legacy timing. No audio
    retention, deployment, live capture or real notifications.
- [x] **CAM-07a — Evaluate spatial rules.**
  Server. Add polygon entry, exit, line direction, dwell and stopping.
  Check jitter, masked areas, missing intervals and calibrated coordinates.
  - [Region.contains](../services/camera/haven_camera/settings.py) excludes
    polygon edges. The [tracker](../services/camera/haven_camera/tracking.py)
    exposes bottom-center points and gaps. Visit history saves sparse
    sightings, so evaluate motion on ordered updates before compaction.
  - Server, 2026-12-22. Passed 204 camera tests and two
    [isolated image checks](services/camera/verification.md#spatial-rules).
    Verified opt-in spatial facts, jitter, combined masks, gaps, calibrated
    coordinates and atomic retry. Hardware calibration remains open.
    No deployment, live capture, device changes or real notifications.
- [x] **CAM-07b — Link related activity across cameras.**
  Server. Use adjacency, direction and corroboration. Test conflicting
  evidence, simultaneous arrivals, reversible links and no identity transfer.
  - [Private visit detail](api-reference.md#private-camera-visits) keeps
    directed line crossings on the confirming observation. Use the
    configured line orientation and source timing uncertainty. Legacy
    bursts have unknown upstream delay. Preserve camera-local membership
    and keep identity decisions on their original tracks.
  - Server, 2026-12-22. Passed 226 camera tests and two
    [isolated image checks](services/camera/verification.md#cross-camera-links).
    Verified directed links, timing uncertainty, conflicting evidence,
    simultaneous arrivals, reversible edits and separate identity decisions.
    Field calibration remains open. No deployment, live capture, device
    changes or real notifications.

#### Give owners and paired clients control

- [x] **CAM-08a — Authorize visit history and evidence.**
  Server. Add default-off grants, typed paired and separate dashboard reads.
  Test mixed-camera redaction, private audio metadata, range requests,
  revocation, old roles and display isolation.
  - [Private visit detail](api-reference.md#private-camera-visits) derives
    `links` from both cameras on each read. Omit unauthorized references,
    dismissed suggestions and derivatives. Recheck peer access and people
    rights for independent face matches. The local revision alone cannot
    validate a cached route. Keep sound groups and context private.
  - Server, 2026-12-22. [Verified](services/camera/verification.md#visit-access)
    228 camera, 866 agent and 26 browser tests plus an isolated image check.
    The [optional agent connection](../services/camera/README.md#agent-visit-reads)
    and phone grants start off. Companion 5fbf6db documents the wire contract
    and checks both route sets. No deployment, device changes or real alerts.
- [x] **CAM-08b — Build the Activity timeline.**
  Server. Add web filtering, detail, text sequence, clips, gaps, split and
  merge. Check keyboard access, narrow screens and stale revisions.
  - Use [dashboard visit reads](api-reference.md#authorized-camera-visits).
    The shadow supervisor keeps recording off. Use synthetic media.
    [VisitStore.move](../services/camera/haven_camera/visits.py) checks
    closed revisions. Add separate write authority for dashboard edits.
  - Server, 2026-12-22. [Verified](services/camera/verification.md#activity-timeline)
    229 camera, 867 agent and 30 Chromium tests plus isolated image checks.
    [Grouping edits](../services/camera/README.md#dashboard-visit-edits)
    start off. Companion 878abbd updates coverage and wire notes.
    No deployment, device changes or real notifications.
- [x] **CAM-08c — Bring visits to personal phones.**
  Android. Implement scoped history, private playback and evidence detail.
  Test mock HTTPS, keyguard, large text, interruption and clearing on revoke.
  - Follow the [paired contract](api-reference.md#authorized-camera-visits).
    Check playback compatibility with the [synthetic silent clip](../services/agent/frontend/tests/synthetic.mp4).
    It uses lossless H.264 RGB 4:4:4 with explicit sRGB metadata. Chromium
    played it. Android decoder support remains unverified. Keep the
    sequence readable if media is unavailable.
  - Android 8e8f65b, 2026-12-22. [Camera visits](../../havencore-companion-app/docs/mobile-design.md#camera-visits)
    passed debug assembly, lint, all 395 simulated tests and the 144-route
    coverage check. [Media3](services/camera/verification.md#personal-phone-visits)
    parsed the fixture. Verified the text fallback without a decoder.
    Hardware playback and color remain open. No deployment, installation
    or real notifications.
- [x] **CAM-08d — Group Needs review by unresolved subject.**
  Both. Offer best crops, optional related appearances, per-item exclusions,
  undo and scoped cleanup previews. Test stale groups and permission changes.
  - Server and Android af12fe7, 2026-12-22. [Grouped review](services/face-recognition/README.md#grouped-reviews)
    uses saved face evidence. Tracker keys remain optional. Legacy bursts
    combine only identical crops. Deletion requires an unchanged dashboard
    preview. [Synthetic checks](services/camera/verification.md#grouped-face-review)
    passed 230 face, 868 agent, 32 browser and 399 Android tests, both
    builds, lint and 150 route references. No deployment, installation,
    hardware changes or real notifications.
- [x] **CAM-08e — Build camera setup and profile management.**
  Server. Add discovery, stream mapping, presets, inheritance, sound choices,
  quotas, preview, revision comparison, restore and per-camera pause.
  - Server and companion docs b020c7a, 2026-12-22. [Dashboard setup](api-reference.md#dashboard-camera-setup)
    manages preapproved shadow inputs, profiles and camera-local pause.
    [Synthetic checks](services/camera/verification.md#dashboard-camera-setup)
    passed 233 camera, 870 agent and 34 browser tests, both server builds,
    an isolated rehearsal and 152 route references. No deployment, device
    changes or real notifications. CAM-08f can reuse the preview and
    publication path. Configuration grants remain separate for CAM-08g.
- [x] **CAM-08f — Edit zones, exclusions and lines accessibly.**
  Server. Combine drawing with named vertex lists, keyboard controls and
  replay. Verify mask changes invalidate old derivatives and queued work.
  - Server, 2026-12-22. [Editor checks](services/camera/verification.md#geometry-editor)
    passed with 237 camera, 870 agent and 36 Chromium tests and an isolated
    rehearsal. Mask changes blocked older media, queued frames and notices.
    Companion documentation only. CAM-08g can reuse the [draft and replay](api-reference.md#camera-geometry-and-replay)
    with exact camera grants. Keep host exclusions read-only. No deployment,
    device changes or real notifications. Screen readers and optical
    alignment still need separate trials.
- [x] **CAM-08g — Support authorized phone configuration.**
  Both. Add exact configuration grants and a native editor with preview,
  revision checks and recovery. Keep administration out of kiosk mode.
  - Server and Android `2864df3`, 2026-12-22. [Exact setup grants](companion-pairing.md#phone-camera-setup)
    enable the native editor and synthetic comparison on personal phones.
    [Local checks](services/camera/verification.md#personal-phone-camera-setup)
    passed with 874 agent tests, 37 Chromium tests, 413 simulated Android
    tests and an isolated publish, restore and pause rehearsal. No deployment,
    installation, device changes or real notifications. TalkBack, physical
    input and alignment remain separate checks.
- [x] **CAM-09a — Curate a diverse gallery.**
  Server. Measure coverage, limit duplicates, protect approved photos,
  quarantine uncertain additions and reconcile corrections with the index.
  - Verified in havencore, 2026-12-22. [Synthetic checks](services/camera/verification.md#gallery-curation)
    passed with 239 face and 874 agent tests plus unchanged mobile coverage.
    Automatic learning and suggestions default off. CAM-09b can use the
    private [gallery read](services/face-recognition/README.md#gallery-coverage-and-suggestions)
    and fresh v2 previews. No paired change, deployment, device access
    or real notifications. Camera calibration remains separate.
- [x] **CAM-09b — Guide enrollment and review suggestions.**
  Both. Show missing conditions, selected face and source. Test voluntary
  capture, cancellation, separate consent and discarded samples.
  - Verified in havencore and Android `4e3849b`, 2026-12-22.
    [Guided enrollment](api-reference.md#guided-enrollment) uses a separate
    default-off phone grant and one HA still. Suggestions require review.
    [Synthetic checks](services/camera/verification.md#guided-enrollment)
    passed with 243 face, 876 agent, 42 Chromium and 419 Android tests.
    No deployment, installation, household media or real notifications.
    Camera alignment, TalkBack and physical checks remain separate.

#### Deliver and explain useful activity

- [x] **CAM-10a — Simulate household rules.**
  Server. Resolve modes, presence freshness, schedules and priorities.
  Replay the [example policies](camera-plan.md#rules-worth-shipping) with
  an explanation and zero side effects.
  - Verified in havencore, 2026-12-22. The [agent simulator](services/camera/design.md#replay-household-rules)
    matched all 21 outcomes offline. [913 isolated tests](services/camera/verification.md#household-rule-replay)
    passed, including 37 rule checks. No public API changes, deployment,
    device access or notifications. CAM-10b can reuse the policy and
    explanations for editing and comparison.
- [x] **CAM-10b — Configure rules and recipients.**
  Both. Offer editable policies, dry-run comparison, quiet hours and explicit
  opt-ins. Test conflicts, missing inputs and revoked destinations.
  - Verified in both repositories, 2026-12-22. [Policy checks](services/camera/verification.md#camera-policy-editing)
    passed with 927 agent, 43 Chromium and 426 simulated Android tests,
    both builds, lint and 165 route references. [Owner selection](companion-pairing.md#camera-rules)
    separates phone editing, private opt-in and assignment-bound public
    text. CAM-10c must recheck recipients and rights at dispatch and
    pickup. Keep delivery off by default. No deployment, installation,
    device changes, household capture or notifications.
- [x] **CAM-10c — Deliver deduplicated, permission-aware alerts.**
  Server. Integrate autonomy with visit updates, priority escalation,
  digest, expiry and authenticated pickup. Verify only with fake recipients.
  - Verified in havencore, 2026-12-22. [963 isolated agent tests](services/camera/verification.md#camera-alert-delivery)
    passed, including 36 alert checks with fake recipients. The companion
    contract and inventory cover 170 route references. [Delivery](companion-pairing.md#camera-alerts)
    defaults off and requires an exact policy revision. CAM-10d should
    use [paired pickup](api-reference.md#camera-alert-pickup), stable replacement
    IDs and separate posting receipts. Keep public previews independently
    approved. No deployment, installation, devices, capture or real notices.
- [x] **CAM-10d — Open alerts on phones and shared displays.**
  Both. Add private phone detail and separately approved public previews.
  Test lock, mute, expiry, revocation and unrelated tablet isolation.
  - Verified in both repositories, 2026-12-22. [Checks](services/camera/verification.md#opening-camera-alerts)
    passed for 973 isolated agent tests, 43 dashboard tests, 440 Android
    tests, both builds, Android lint and 171 route references. The private
    viewer rechecks delivery and visit grants. [Public snapshots](companion-pairing.md#public-camera-snapshots)
    require an explicit public HA view, local opt-in and a tap. No deployment,
    installation, device access, household capture or real notifications.
- [x] **CAM-11a — Select short clips and key moments for Glimmer.**
  Server. Test timed evidence selection against the 32-frame loader with
  generated clips. Add a local-only queue and factual fallback.
  - Verified in havencore, 2026-12-22. The [CPU loader check](services/camera/verification.md#timed-scene-evidence)
    recovered a one-frame action missed in the full 30 s clip. Both selected
    windows, a still and a pair preserved it. All 990 isolated agent tests
    passed. CAM-11b can use the [internal queue](services/camera/design.md#select-the-moments-that-matter)
    with a scoped reader and a chat and speech activity check. Model replies
    were simulated. No automatic submissions, deployment or device changes.
- [x] **CAM-11b — Summarize arrivals, departures and unusual movement.**
  Server. Combine structured context and optional validated descriptions.
  Test conflicting presence, gaps, repeated approaches and a parked vehicle.
  - Verified in havencore, 2026-12-22. All 1,011 isolated agent tests
    passed. [Synthetic visits](services/camera/verification.md#movement-summaries)
    covered all four cases, independent face matches, simulated Glimmer
    replies and revocation. CAM-11c can reuse `read_snapshot` and the
    [scoped findings](services/camera/design.md#summarize-movement).
    A carrying hint alone establishes no delivery. No deployment, live
    capture, device changes or real notifications.
- [x] **CAM-11c — Track possible deliveries and removals.**
  Server. Check before and after scenes, obstruction, weather reminders
  and single-item follow-ups with synthetic visits.
  - Verified in havencore, 2026-12-22. All 1,046 isolated agent tests
    passed. [Synthetic clips](services/camera/verification.md#doorstep-comparisons)
    covered placement, movement, obstruction, removal, opt-in weather
    reminders and a second item. The [internal tracker](services/camera/design.md#compare-doorstep-visits)
    needs a known clear reference and produces dry-run notices only.
    CAM-11d can reuse scoped visit reads and source times. No deployment,
    household capture, device changes or real notifications.
- [x] **CAM-11d — Build wildlife and activity digests.**
  Both. Group encounters, expose uncertain species and add a browsable
  gallery and recap. Verify animal-only events skip face work.
  - Verified in havencore and havencore-companion-app, 2026-12-22.
    The [recap](api-reference.md#wildlife-and-activity-recap) uses existing
    history, sound and clip grants. [Synthetic verification](services/camera/verification.md#wildlife-and-activity-recap)
    passed 240 camera, 1,051 agent, 44 dashboard and 445 Android tests.
    Animal-only tracking skipped alignment and face matching. Android
    build, lint and mobile coverage passed. CAM-11e can reuse the scoped
    observation window and source visit IDs with a verified caller.
    No deployment, household capture, device changes or real notifications.
- [x] **CAM-11e — Answer scoped questions about camera history.**
  Server. Add time and zone search, evidence references and coverage gaps.
  Test tool schema parity, caller identity, ambiguous times and privacy.
  - Verified in havencore, 2026-12-22. The [paired question API](api-reference.md#private-camera-history-questions)
    keeps results out of chat and memory. A phone cannot identify the
    speaker. [Synthetic checks](services/camera/verification.md#private-history-questions)
    passed 1,085 agent tests, the isolated shadow rehearsal, Ruff and
    mobile coverage. Companion wire and coverage docs only. CAM-12a
    can start with the private supervisor health report and keep camera
    permissions separate. No deployment, household capture, device
    changes or real notifications.

#### Maintain and release

- [x] **CAM-12a — Surface camera health and performance.**
  Both. Show per-camera status, stream quality, recognition and rejection
  reasons, resource pressure and fallback. Test stale and missing metrics.
  - Verified in havencore and havencore-companion-app, 2026-12-22.
    [Camera health](api-reference.md#camera-health) uses visit access with
    separate people and sound checks. [Synthetic checks](services/camera/verification.md#camera-health)
    passed 242 camera, 244 face, 1,087 agent, 45 dashboard and 449 Android
    tests plus isolated replay, builds, Android lint and mobile coverage.
    CAM-12b can use these readings for simulated advice with fake HA.
    No deployment, household capture, device changes or real notifications.
- [x] **CAM-12b — Preview calibration and reversible HA setting changes.**
  Server. Simulate sensitivity and delay advice, capability bounds,
  owner-reviewed write, readback, conflicts and restore using fake HA.
  - Verified in havencore, 2026-12-22. The dashboard [simulator](api-reference.md#camera-calibration-simulator)
    uses labeled examples and separate change and restore reviews.
    [Synthetic checks](services/camera/verification.md#camera-calibration-simulator)
    passed 1,120 agent tests, the dashboard build, 46 browser tests and
    mobile coverage. Companion docs only. Physical calibration remains
    separate. No deployment, household capture, device changes or real
    notifications. CAM-12c can reuse the deterministic replay examples.
- [x] **CAM-12c — Package the benchmark and extension kit.**
  Server. Include a sample adapter, contract tests, dependency and model
  manifests, repeatable resource and video comparison reports and upgrade guide.
  - Verified in havencore, 2026-12-22. The [0.23.0 kit](../services/camera/EXTENDING.md)
    includes adapter contracts, model and dependency manifests and generated
    references. [Repeated comparisons](services/camera/verification.md#extension-kit)
    matched for the sample, CPU SSD and video. All 252 camera and 14 host
    tests passed, plus seven offline vLLM loader cases. CAM-12d can reuse
    the kit for compatibility checks. Model interpretation and hardware
    remain separate. No deployment, household capture, device changes
    or real notifications.
- [x] **CAM-12d — Rehearse migration, coexistence and rollback.**
  Both. Run isolated end-to-end replay, compatibility, privacy, accessibility,
  failure and recovery suites. Record remaining hardware gates separately.
  - Verified in both checkouts, 2026-12-22. The [rehearsal](services/camera/verification.md#isolated-release-rehearsal)
    preserved the pause, masks, current grants and history after restoring
    PostgreSQL and reverting the worker. A virtual day covered 24 stalls.
    Passed 252 camera, 245 face, 1,120 agent and 46 dashboard tests.
    [Android](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed assembly, lint, coverage and all 39 visit tests. The last
    full run passed 450/451. The speaker timeout passed separately.
    Keep [hardware checks](#device-checks) open, including memory monitoring
    during the soak. No deployment, installation, household capture,
    device changes or real notifications.

## Device checks

**Cameras, 2026-12-24 UTC.** The deployed dashboard API reported six
available and seven disabled Home Assistant views. All three enabled
stills decoded in memory, two at 4608 × 1728 and one at 7680 × 2160.
Home Assistant may cache stills. This checks image access only.
The existing face service reported ready and connected to MQTT.
No visit worker was running in Compose. `GET /api/camera-visits/access`
returned 503. No images saved, service changes or notifications.

**Kiosk, 2026-12-23 UTC.** After the [Ask Selene rollout](#deployment-and-hardware-evidence),
the tablet held the screen awake on AC at 80 percent with charging
paused and Android Stay awake off. The full 30-minute timeout, touch
return, real voice timing, echo and TalkBack remain open. No changes
to the listening or lookup preferences.

**One-login front walk, 2026-12-23 UTC.** One approved timing and
tracking run reached both verified sizes, with no resets in 140 s.
[Both passes](services/camera/verification.md#live-one-login-walk)
corresponded to person tracks, with 16 and 56 matched frames. The
vehicle was stationary. All 19 timing attempts timed out, leaving
feed alignment unresolved. Verified removal of the temporary reader
and its inputs. Investigate offline. No head crops, matching, retention,
deployment or alerts.


**Front camera walk, 2026-12-23 UTC.** The owner approved video timing
and tracking only, up to three minutes. Two initial starts used the wrong
camera and are excluded. A separately approved check pinned the corrected
source. The main reader reset on a format change after 21 packets at
7680 × 2160. No preview or walk cue. [Results and cleanup](services/camera/verification.md#front-camera-walk)
confirm removal of inputs, connections, processes and containers.
No timing or pass result. The [later startup checks](services/camera/verification.md#one-login-front-walk)
used generated inputs only. A new walk and
any later history pilot require separate decisions.

**CAM-16 direct motion, 2026-12-23 UTC.** With separate authorization
for one camera, the temporary CPU reader processed both owner-confirmed
passes without waiting on HA, decoded earlier high-resolution video in
memory and stopped early. No saved footage, audio, identities, learning,
new alerts or production change. Trial credentials and containers removed.
The [results](services/camera/verification.md#direct-motion-trial)
separate live behavior from later offline changes. Further trials and
rollout remain separate.

**CAM-16 limited comparison, 2026-12-23 UTC.** The owner authorized
one temporary passive mirror after a private metadata review and
confirmed the source had no exclusions or pauses. The CPU worker
processed both test passes without scan gaps but confirmed no person
track. Stopped early, removed the isolated trial and verified the
original face service, broker connection, HA list and grants.
The owner separately allowed inspection of the two existing test
stills. See [results and limits](services/camera/verification.md#temporary-camera-comparison).
Keep processing off pending [diagnostics](todo.md#camera-service-follow-ups)
and separate approval. The full preflight and kiosk checks remain open.

**Camera dashboard, 2026-12-23 UTC.** The approved release and metadata
check passed. Every linked HA camera device had an available view.
Disabled entities stayed disabled. See the
[first run](services/camera/runbook.md#first-run). No camera setting
change, physical phone or kiosk check, live recognition trial or
processing cutover was part of this check.

**Two-pass USB Coral, 2026-12-23 UTC.** The [placement comparison](services/camera/verification.md#two-pass-coral-comparison)
used the physical accelerator with one generated camera. Without extra
searches, Fluent on Coral and Clear on CPU reduced person confirmation
p95 from 419 to 162 ms and total CPU work by 27%. Sharing the device with
searches on dropped Clear below 10 samples/s. The pilot remains CPU
only. No camera access, matching, installation or deployment.

**USB Coral, 2026-12-22.** The [synthetic hardware check](services/camera/verification.md#usb-coral-results)
verified delegated inference and 55.53–56.58 tiled calls/s. All 72 scans
from three simulated cameras finished within 200 ms. Separately, ONNX
fallback completed 26/36 scheduled scans at 200 ms and 36/36 at 400 ms.
No camera access, device setting changes or physical unplug.

**Extended camera trials are pending.** Follow the [operator runbook](services/camera/runbook.md)
and [rollout gates](next-steps.md#owner-approved-rollout)
separately for USB re-enumeration, competing workloads, HA and kiosk
connection limits, day and IR calibration, opt-in audio, one-camera shadow
comparison, authorized pilot, phone and tablet checks and sustained operation.
No purchase, deployment, setting change or recording follows from the queue.

The [HC-25 extended tablet trial](../../havencore-companion-app/docs/kiosk-design.md#extended-device-trial)
remains open. The initial read-only pairing reported to the owner feed.
Record hardware results separately from simulation. Wireless ADB installation and HavenCore pairing are independent.
The [HC-37 mounted tablet checklist](../../havencore-companion-app/docs/kiosk-design.md#mounted-tablet-checklist)
remains open for the configurable kiosk builds.

- **Owner phone and tablet** — Check the phone UI, send a screen change
  and verify the tablet reports the new settings. Test opt-out, reboot,
  process death, charging, Wi-Fi loss, day and night visibility and TalkBack.
- **Room features** — Verify local consent before testing wake, voice,
  moon lip-sync, alerts and camera previews. Check Android receiver
  playback and stop separately from Cast wake, volume, playback and stop.
- **Personal phone** — Check Today, cold and warm notification opens,
  private reminder delivery and actions, and a user-selected photo
  through analysis and review of the unsent draft.

## Backlog and open decisions

| Project | Owner | Next decision |
|---|---|---|
| [Dashboard follow-ups](../../havencore-companion-app/docs/mobile-coverage.md#remaining-work) | Both | Track the 35 partial or open groups separately from HC-18–25. Android owns chat rendering, clear and paging. Both need extended paired visit filters. Server grants are needed for saved history, voice administration, Music Assistant, memory jobs, advanced routines, camera zones, profile changes, cleanup, provider switching and redacted logs. |
| Shared tasks and shopping | Both | Check available HA to-do lists. Choose stable item IDs and completion semantics before exposing tools and UI. See [server backlog](todo.md#agent-tool-surface--additions). |
| Calendar | Both | Choose one source of truth for edits. Existing HA read/create and deferred CalDAV work are in [todo.md](todo.md). |
| Phone capabilities | Both | Add a typed result path for cancellation, denial, launch and completion. Decide which capabilities each paired device offers. |
| Automation trials | Server first | Replay a conditional alert on sensor history with no side effects. Count missed data separately. |
| Voice continuity | Both | Kiosk supports Stop, tap replies and optional listening once or until quiet. Test real echo and timing before extending this to personal sessions. See [longer-term experiments](stretch-goals.md). |

## Decisions to carry between chats

- Keep the Android app an outbound client. MCP credentials belong on the
  server. Prefer existing agent endpoints and Home Assistant sensors.
- Reading a proposed action does not approve it. Native confirmation
  uses a short-lived paired review proof that listings omit. Verify the
  reviewed targets and explicit sensor guards. Device names and push
  IDs are identifiers only. Keep approval and private delivery gated on pairing.
- A notification reaching its destination and a person finishing a task
  are separate events. Private companion reminders use one paired
  recipient. Phone and trusted dashboard share per-occurrence outcomes.
  Signal, HA push and speakers retain their existing delivery behavior.
- Keep proposals distinct from working features. Check
  `services/agent/selene_agent/api/` and the matching Android client for
  actual contracts. The companion's `docs/companion-demo.html` is a
  simulation. The [server backlog](todo.md) owns server-only work.

## How to leave a handoff

Keep short verification notes or blockers under the active item in
[next-steps.md](next-steps.md). Add shared decisions and changes in
ownership here. Link detailed design and test results in the owning guide.
Keep deployments, installations and physical checks separate.

## Working across checkouts

The [active workflow](next-steps.md#workflow) covers `next`, `fresh next`
and `haven-next --show`. Use `haven-next` in the terminal to open a new
interactive session with both checkouts writable.

Both Git roots have their own instructions and histories. With sibling
checkouts, open `../havencore-companion-app/HavenCore.code-workspace`
in VS Code, or start Codex from the repository you want to lead the
task. For work that needs edits on both sides, use
`codex --add-dir ../havencore-companion-app` here or
`codex --add-dir ../havencore` from the companion. Read each repo's
instructions before changing its files. Review and commit each diff in
its own repository.
