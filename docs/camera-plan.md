# HavenCore cameras

**Current work.** [Record events locally](camera-integration.md#local-event-recording)
at original Clear quality. Keep live Fluent detection and initial
reports. Wait for closure before detailed tracking or recognition.
Review the same visit with a path overview and optional video overlays.
SMB and continuous recording can follow independently.

**History-only baseline.** See [progress and remaining work](camera-integration.md#milestones).
Keep Fluent for the first report. [Combined CPU replay](services/camera/verification.md#combined-clear-replay)
kept the moving subjects and returned exact Clear crops on one
generated camera. Work still accumulated during sustained motion,
especially with optional detail searches. [Parallel detector calls](services/camera/verification.md#parallel-clear-calls)
reduced scan time but sustained searches still fell behind. [Worker
reuse](services/camera/verification.md#clear-worker-reuse) kept up
on both codecs with searches enabled. [Private staging](services/camera/verification.md#private-visit-staging)
verified complete intervals for one generated camera. [Guarded matching](services/camera/verification.md#recognition-within-clear)
kept synthetic identities on their own Clear observations.
[Atomic visit revisions](services/camera/verification.md#atomic-visit-revisions)
updated history once per improved interval. [Review and deletion](services/camera/verification.md#review-and-deletion-during-replay)
covered corrections and erasure through replay and restore.
[One guarded worker](services/camera/verification.md#guarded-two-pass-worker)
updated the same visit on both codecs and kept Fluent during Clear
loss. [Agent reads](services/camera/verification.md#two-pass-agent-reads)
preserved one visit across replacement. The [dashboard](services/camera/verification.md#two-pass-dashboard)
updated that report in place with generated visits. [Simulated Coral on Fluent](services/camera/verification.md#fluent-coral-with-cpu-clear)
kept Clear on CPU through detector changes. The [overlap comparison](services/camera/verification.md#simultaneous-camera-activity)
used generated video outside the pilot. The [personal phone](services/camera/verification.md#two-pass-phone)
updated the same visit with a fake server. The [connected rehearsal](services/camera/verification.md#connected-two-pass-rehearsal)
checked recovery on both codecs. The [CPU 0.35.18 package](services/camera/verification.md#two-pass-release-rehearsal)
passed isolated upgrade, stop and restore tests. The running service is unchanged.
The goal remains one visit with updates as better evidence arrives,
including faces for people and supported details for other objects.
The [guarded recorder](services/camera/verification.md#guarded-event-recording)
saved original video during generated Fluent visits.
[Post-event replay](services/camera/verification.md#recorded-replay)
scanned that video after closure. [Recorded reports](services/camera/verification.md#recorded-reports)
published Clear paths, timed boxes and guarded synthetic identities in
one update. The [playback API](api-reference.md#recorded-visit-playback),
[dashboard player](services/camera/verification.md#dashboard-recording-review)
and [phone player](services/camera/verification.md#phone-recording-review)
passed offline checks. The [combined rehearsal](services/camera/verification.md#recording-and-review-rehearsal)
closed the [coding queue](next-steps.md#next-steps) with generated clips
through restart, switchback and restore. Keep the new modes off.
The [one-camera check](services/camera/operator.md#one-camera-checklist)
needs separate approval.

**Start with [All cameras](services/camera/runbook.md#first-run).** The
dashboard discovers Home Assistant camera entities without a worksheet
or camera worker. The CAM-15b [processing and recovery checks](services/camera/operator.md)
apply to the full service rollout. Keep Frigate recording while the
[continuous recorder](#continuous-recording-plan) remains a plan.
The [production audit](services/camera/readiness.md) traces the current paths.
The [pinned release rehearsal](services/camera/verification.md#pinned-release-rehearsal)
verified migration, restore, older clients and rollback on synthetic data.
The existing face service still owns capture and review. Keep agent
alerts disabled for shadow data. Live comparison, hardware trials and
rollout are separate decisions.

**Direct motion, 2026-12-23 UTC.** The target is independent camera
capture. HavenCore checks the full preview and follows movement with
a closer crop. Tracking can run on the preview alone. The paired path
already keeps recent compressed main video in RAM. HA and MQTT signals
can add context. A person sensor is optional. The
[first temporary trial](services/camera/verification.md#direct-motion-trial)
confirmed both test passes. Keep the old service authoritative.
The [choice of source](services/camera/design.md#choosing-a-stream-for-the-front-camera)
determines what needs calibration before recognition.

The [camera package](../services/camera/README.md)
supports offline replay, versioned fixture settings and concurrent
[video ingest](../services/camera/README.md#concurrent-video-ingest)
tested with generated streams. [Private event storage](../services/camera/README.md#private-event-evidence)
supports masked stills and silent clips with recording off by default.
[Private replay](services/camera/verification.md#private-evidence-and-playback)
connects generated inputs to authorized playback and optional
[owner review](services/camera/verification.md#visit-owner-review).
Shadow has no recorder or visit review endpoint.
The [CPU detector](../services/camera/README.md#motion-and-cpu-detection)
has a [synthetic baseline](services/camera/verification.md#cpu-detection-baseline)
for whole frames, overlapping tiles and periodic scans. A separate
[USB Coral worker](../services/camera/README.md#usb-coral-worker)
supports reduced-rate CPU fallback. The [optional image check](services/camera/verification.md#coral-image-and-fallback)
simulated a disconnect and a new USB address. The earlier
[hardware comparison](services/camera/verification.md#usb-coral-results)
used generated inputs only. [Camera-local tracking](../services/camera/README.md#object-tracking)
follows people and moving objects in replay. A [generated RTSP walk](services/camera/verification.md#generated-rtsp-visit)
also exercised tracking, spatial facts and duplicate doorbell events
in shadow history. [Face selection](../services/camera/README.md#face-selection)
uses aligned main-stream crops in paired tests. Buffered [Clear recognition](../services/camera/README.md#recognition-within-clear)
gets each masked native crop from the same picture as its track measurement.
[Visit history](../services/camera/README.md#visit-history-v1) persists
camera-local observations and publishes revision notices in isolation.
Operators can [preview and bound history](../services/camera/README.md#bound-visit-history)
and [reconcile an older backup](../services/camera/README.md#recover-a-history-backup).
Visit expiry defaults off.
The [opt-in shadow supervisor](../services/camera/README.md#shadow-service)
compares object tracks against legacy burst outcomes on the same samples.
It has passed an [isolated rehearsal](services/camera/verification.md#shadow-comparison)
with generated video. It also accepts [private RTSP inputs](../services/camera/README.md#private-rtsp-inputs)
through an optional isolated binding. [Home Assistant inputs](../services/camera/README.md#home-assistant-inputs)
can now supply shadow observations alongside video or on their own.
The [single-camera pilot](../services/camera/README.md#single-camera-pilot)
can also classify [separately approved sound](services/camera/verification.md#pilot-sound).
It saves labels and timing without audio. Independent streams cannot
show which person or object made a sound.
[Cross-camera links](../services/camera/README.md#cross-camera-links)
can suggest a route between independently supported observations while
keeping visits and identity decisions local to each camera.
The dashboard [Camera visits timeline](api-reference.md#dashboard-activity)
supports search, evidence playback and optional grouping edits. The
[personal phone view](../../havencore-companion-app/docs/mobile-design.md#camera-visits)
uses separate per-camera grants for history, silent clips and sound labels.
Both clients can [play measured paths](api-reference.md#measured-path-playback)
with visit history alone. Open a permitted silent clip to seek it by sample.
Both views offer an on-demand [wildlife gallery and 24-hour activity recap](api-reference.md#wildlife-and-activity-recap)
with tentative animal types and optional frames from retained clips.
The [private history tool](api-reference.md#private-camera-history-questions)
answers short English questions for a verified phone through a separate
server API. It can cite visits and recorded gaps without opening chat.
The [optional visit analysis API](api-reference.md#private-visit-analysis)
uses movement facts, selected local Glimmer views and a separately
configured clear doorstep reference. It has no phone UI or delivery path.
[Camera health](api-reference.md#camera-health) shows per-camera coverage,
processing pressure, fallback and available recognition outcomes on both
clients. The dashboard [calibration simulator](api-reference.md#camera-calibration-simulator)
compares synthetic examples and rehearses change and restore with fake
Home Assistant devices. Physical calibration and trials remain separate.
The [extension kit](../services/camera/EXTENDING.md) compares detector cost,
ring usage and video sampling on generated inputs.
The [setup editor](../services/camera/README.md#dashboard-camera-setup)
can configure and pause individual shadow cameras using preapproved inputs.
Owners can [draw or enter vertices](../services/camera/README.md#edit-zones-exclusions-and-lines)
and compare synthetic walks before publishing a change. Personal phones
can edit individual cameras with a [separate setup grant](companion-pairing.md#phone-camera-setup).
Live trials remain separate.
The plan is to run the local service on the same server as the rest
of the stack. Use CPU for the release candidate. Keep the USB Coral
[test-only](services/camera/verification.md#pinned-release-rehearsal). HavenCore will
own the whole path from video and
sound to the activity someone sees on their phone. The future design
can run independently of Frigate, a second server or VM passthrough.

| Start here | Purpose |
|---|---|
| [Active queue](next-steps.md) | Production readiness, integration and staged rollout decisions |
| [Implementation history](havencore-project.md#camera-work) | Completed steps, ownership and verification evidence |
| [Service design](services/camera/design.md) | Components, contracts, extension points, configuration and upgrades |
| [Verification and rollout](services/camera/verification.md) | Test scenes, hardware budget, Coral trial, quality measures and recovery |
| [Current face service](services/face-recognition/README.md) and [camera routines](services/agent/autonomy/cameras.md) | Existing recognition path |

[Visit examples](#what-a-visit-should-feel-like) · [Phases](#delivery-sequence) ·
[Owner controls](#what-the-owner-can-change) · [Alert examples](#rules-worth-shipping)

## What a visit should feel like

A person approaches from far away, looks to the side, faces the camera
briefly and walks back out. Open one visit on the first reliable activity.
Update it as better evidence arrives. Show the best view and the time
range. Once a face is reliably recognized, keep the name while the same
person remains in view. If they never turn around, report **Person seen,
no clear face**. Leave the review inbox alone.

Three questions have different answers. What happened? Who, if anyone,
can we identify? Does someone need to hear about it now? The last question
must still work with a hidden face, missing audio or an unavailable model.

| Example | Activity and evidence | Review and notification |
|---|---|---|
| A distant pedestrian stays on the sidewalk | Quiet pass-by or aggregate count, depending on the zone | No face task or interruption |
| A resident arrives with a visitor | One visit, two distinct tracks, separate best views | Only the clear unmatched face is eligible for review |
| Two unrelated people enter close together | Preserve both tracks and the evidence for any grouping | A second arrival can alert during the first visit |
| Someone stays by a side gate after dark | Show entry direction, time spent there and a masked scene | An enabled rule can alert promptly even without a face |
| A vehicle stops, a person approaches and a box remains | Show a possible delivery, the before and after views, and any gaps | One alert, optional follow-up for removal or an item left outside |
| An animal crosses the yard repeatedly | Group the encounter, optionally suggest a species | Wildlife gallery or morning digest, no face work |
| Knocking comes from outside the image | A sound-only event with time and source | Optional knock alert, no invented visitor |
| An impact coincides with a reversing vehicle | Show both observations together | Report coincidence. Do not claim a collision without evidence. |
| A camera goes offline | Mark the gap, keep other cameras running | Health warning. Never summarize the gap as an empty yard. |

## Continuous recording plan

The following storage and SMB plans apply to 24/7 recording. The
[event recorder](camera-integration.md#cam-27) starts with local
storage and saves only triggered intervals and their playback dependencies.

**Future work only. Keep Frigate recording.** Aim for several weeks of
24/7 playback per selected camera, independent of event detection.
Do not switch recorders until coverage, playback, recovery and rollback
have been demonstrated under load and the owner approves the change.

1. **Record by camera.** Opt in to a specific video stream, segment on
   keyframes and index each segment by camera, sequence and UTC start
   and end. Track clock drift and discontinuities. Keep audio off unless
   separately approved. Resolve masking and access before storing video.
2. **Store on ZFS over SMB.** Use a dedicated dataset, restricted share
   and private credentials. Confirm the expected share is mounted and
   writable before each session. Never write into an empty mount point.
   Budget from measured aggregate bitrate. Each 1 Mbit/s averages
   10.8 GB/day before overhead. Set per-camera days and byte limits,
   a dataset quota and a free-space reserve, including snapshots and
   pinned footage. Display the effective retention window.
3. **Handle outages locally.** Enforce a hard **50–100 GB total** local
   buffer across all cameras, with a separate disk reserve. Journal
   completed segments durably. Show remaining hours at the current rate.
   If full, expire the oldest unprotected segments within fair shares,
   mark exact gaps and warn. Stop affected writes when nothing is safe
   to evict. Never fill the system disk or silently lose coverage.
4. **Verify backfill.** Resume live ingest first. Copy queued segments
   in order with bounded bandwidth, temporary names and stable IDs.
   Reopen each remote copy, verify length, checksum and playable time
   range, publish atomically on the share and commit the index before
   releasing the local copy. Reconcile after restarts and interrupted
   transfers. Avoid duplicates and never resurrect expired or deleted
   material. Expose queue size, oldest backlog, failures and actual gaps.
5. **Review and export.** Give cameras a synchronized timeline with
   scrubbing, event markers, gaps and clock uncertainty. Bookmarks can
   mark ranges across views. Explicit pins consume quota. Export selected
   spans with camera names, times, gaps and access checks. Let an owner
   draw a region and search a time window for changes, with jump-to-time
   results and a sensitivity control. Missing footage is unknown.
6. **Optional storage tiers.** After the main path is reliable, consider
   fast local playback for recent footage, the main SMB archive and
   longer retention for selected clips or lower-rate copies. Keep a single
   index and enforce the same expiry, access and deletion rules throughout.

Rehearse with generated video, an isolated share and a small test cap.
Exercise a long disconnect, a missing or full share, a crash mid-copy,
corrupt segments, clock jumps, concurrent viewing and quota pressure.
Compare indexes against source timestamps and checksums. Require every
interval to be playable or explicitly marked as a gap, bounded disk use,
verified replay after recovery and a tested return to Frigate.

## Why start with review

The [pipeline](../services/face-recognition/app/pipeline.py) distinguishes
an unmatched face from a burst with no usable face. An unnamed row can
also result from deleting a profile. Before CAM-01, the
[history query](../services/face-recognition/app/db.py), the
[paired query](../services/agent/selene_agent/api/visitors.py) and
[Selene's visitor tools](../services/agent/selene_agent/modules/mcp_face_tools/face_mcp_server.py)
lost some of that distinction. The [review filter](services/face-recognition/README.md#detection-outcomes-and-review-eligibility)
now keeps activity in history while limiting the inbox to usable,
unmatched faces with available evidence.

Other findings determine the order of work.

- [Quality](../services/face-recognition/app/quality.py) lets brightness
  and sharpness compensate for tiny crops. A synthetic 20 by 20 pixel
  candidate scored 0.703 against a floor of 0.40. This tested the scoring
  function in isolation. It says nothing about detector accuracy.
- The [MQTT consumer](../services/face-recognition/app/mqtt_bridge.py)
  serializes entire [six-image bursts](../services/face-recognition/app/ha_snapshot.py)
  across cameras. Capture dominated processing time in a small timing
  sample. Prioritize timely frames and independent cameras.
- The three best faces in a burst can belong to different people.
  [CAM-03b](services/face-recognition/README.md#matching-one-subject)
  declines mixed bursts and binds each new single-subject decision to
  its original face region and image digest. CAM-05d reuses the quality
  and agreement checks for each track through a private, read-only matcher.
  CAM-14d connects it to [isolated paired video replay](services/camera/verification.md#private-face-replay).
  Shadow still records no face decisions.
- [Rescan](services/face-recognition/README.md#managing-the-review-queue)
  used to stop at the first 200 unchanged rows. CAM-03a checkpoints the
  entire review set and rechecks previewed matches before applying them.

## Delivery sequence

The [active queue](next-steps.md) owns upcoming work. Each row below
describes a capability with [verification notes](havencore-project.md#camera-work).
Hardware trials are separate from completing code.

| Phase | Result | Demonstration |
|---|---|---|
| CAM-01 | Honest history and a smaller inbox | Replay old and new detections on web, phone and through Selene. No-face activity remains visible and cannot be reviewed as a stranger. |
| CAM-02 | Measurable face quality | Explain why a crop was skipped. Compare per-camera settings on the same examples without changing matches. |
| CAM-03 | Safe matching, review and repair | Separate people, fix pagination, correct a label without training and undo a bad reference. |
| CAM-04 | Custom service, replay and capture | Run simulated cameras concurrently, recover pre-trigger footage and survive a broken stream. |
| CAM-05 | Object detection, tracking and visits | Swap CPU and Coral detectors behind one interface. Follow two people independently and resolve the best high-resolution face per track. |
| CAM-06 | Home Assistant and audio | Combine class-specific sensors, motion and optional sound, including events with no visible subject. |
| CAM-07 | Spatial rules | Draw areas, privacy masks and directional lines. Distinguish passing, entering, stopping and lingering. |
| CAM-08 | Activity, Needs review and camera setup | Browse a visit and its evidence on authorized devices. Tune a camera with a preview and restore the previous settings. |
| CAM-09 | Guided enrollment | Show reference coverage and propose genuinely useful new views for approval. |
| CAM-10 | Household-aware alerts | Compare home, away and sleeping policies in a dry run. Deliver one appropriate alert with controlled updates. |
| CAM-11 | Scene understanding and search | Explain arrivals, deliveries, wildlife and unusual sequences with source times. Answer questions about camera history. |
| CAM-12 | Camera health, calibration and releases | Measure errors and resource contention. Rehearse upgrades, cutover and rollback before enabling a camera. |

**First useful release** covers CAM-01–03 on the current capture path.
**First end-to-end camera trial** follows CAM-05 with alerts, learning and
permanent media writes disabled. **Household trial** follows the access,
setup and alert work. **Full rollout** follows the recovery rehearsal.
Each is a decision point. A checked coding step does not enable a trial.

## What the owner can change

### Camera setup

Today the [dashboard](services/camera/runbook.md) lists each HA camera,
supports individual still access and maps locations. The optional
processing editor uses explicit bindings. The broader owner goals follow.

1. Discover available HA devices and show what each actually exposes.
   Pair the low and high streams, sensor classes, optional microphone
   and adjustable settings by device. Allow corrections, replacement
   cameras and manual local sources. Test each stream independently.
2. Choose a starting profile such as panoramic yard, driveway or entry.
   Preview the mapping between streams, seam alignment and any blind
   areas. Draw exclusions before saving media or enabling analysis.
3. Choose what runs for this camera. Examples include motion only,
   person tracking, face recognition, vehicle stops, wildlife, package
   checks, individual sound classes and event clips. Each can be disabled.
4. Set zones, hours, household modes, recipients, retention and a disk
   allowance. Explain which settings affect the physical camera and which
   affect only HavenCore. Preview before and after outcomes on examples.
5. Save a named revision, show what changed and offer restore. Show when
   a device is missing a feature, a setting is inherited or a worker
   cannot keep up. A reset can restore one camera without disturbing others.

### Everyday use

These are owner goals. The [walkthrough](services/camera/owner-review.md#camera-controls-and-visit-decisions)
shows the current screens and [remaining gaps](services/camera/owner-review.md#priority-fixes).
Visit history has no alert decision field. A phone can show a matching
inbox outcome. Face events supply **Needs review** independently of visit history.

- **Camera visits** groups visits, showing duration, cameras, route, people,
  vehicles, animals, sounds and a best still. Expand a visit for the
  sequence, clip, alternative crops, missing intervals, correction history
  and why it did or did not alert. Filter by date, local time, zone,
  object, direction, identity, rule, outcome or sound. Keep raw diagnostics
  available separately. Support manual split and merge without relabeling
  everyone in the group.
- **Needs review** shows one best clear crop per unresolved person, plus
  optional possible matches and reported mistakes. Inspect the exact face
  in context. Offer dismiss, wrong detection, correct identity, create
  profile and a separate add-reference action. Show related appearances
  for short-lived, opt-in batch review with individual exclusions and
  undo. Never enroll a group with one click. Preview the scope of rescans
  and destructive cleanup separately.
- **People** shows approved, suggested and automatic references with their
  sources. A coverage view distinguishes front, left and right angles,
  outdoor cameras, hats, daylight and infrared. A voluntary guided session
  prompts for missing angles, previews the selected crop and discards
  rejected samples. Protect primary and manually approved examples.
- **Camera health** shows current coverage, lag, missing data, frame
  duplication, recognition results and resource use. Drill into a camera
  for actionable reasons, an example with private areas masked, comparison
  to its own baseline and a reversible suggestion.

### Accessible by default

Keep ordinary operation in the existing SvelteKit dashboard and native
Android app. Provide sensible presets, plain-language help, advanced
options with units and bounds, searchable settings, and a documented
private API and configuration export for repeatable setups. No source
edits should be needed to add a camera, zone, schedule, sound or rule
using an installed capability.

Target [WCAG 2.2 AA](https://www.w3.org/TR/WCAG22/) on the web. Provide
keyboard navigation, visible focus, large touch targets, high contrast,
adjustable text, reduced motion and light and dark themes. Supply an
ordered text timeline, labeled sounds and explicit states alongside media.
Make playback user-controlled, muted initially and usable without audio.
Support a list of editable polygon vertices, keyboard nudging, named
regions and undo alongside drawing. Never require dragging, color,
hovering, hearing a sound or identifying an unlabeled thumbnail to act.
Test screen readers, TalkBack, zoom, rotation and narrow layouts.

## Rules worth shipping

The [offline simulator](services/camera/design.md#replay-household-rules)
replays this table with an editable JSON policy and delivery disabled.
It explains the winning rule, alternatives and cooldown. The examples
use history when presence is missing or conflicting. [Dashboard and phone editors](companion-pairing.md#camera-rules)
compare saved and proposed rules with quiet hours and separate device
consent. [Server delivery](companion-pairing.md#camera-alerts) defaults
off and requires an exact policy revision plus [production authority](services/camera/design.md#deliver-camera-alerts)
on the source visit and current writer. The opt-in [single-camera pilot](../services/camera/README.md#single-camera-pilot)
can supply both after the face service fences MQTT and manual capture.
[Generated tests](services/camera/verification.md#single-camera-ownership)
covered switchback with the same corrections and erasure catalog.
[Policy activation](services/camera/verification.md#policy-activation)
also requires a reviewed match to the current worker’s configured facts.
Production rollout remains separate.

| Activity | Home | Away | Sleeping |
|---|---|---|---|
| Recognized arrival with no other person | Quiet | History | History |
| Passing traffic outside the property | Ignore | Ignore | Ignore |
| Person approaches the door | History | Notify | Notify |
| Animal enters a selected zone | Digest | Digest | Quiet |
| Unexpected entry into the yard | Notify | Priority | Priority |
| Vehicle enters the driveway | History | Notify | Notify |
| Gate occupied beyond the chosen duration | Notify | Priority | Priority |

- **Arrivals and departures.** Combine direction, door contacts, HA
  presence transitions, a vehicle stopping and independently confirmed
  faces. A home phone cannot identify an obscured person. Handle a
  resident and a guest together.
- **Deliveries.** [Doorstep replay](services/camera/design.md#compare-doorstep-visits)
  compares retained views before and after an approach. Track
  a possible parcel through arrival, continued presence, removal and
  uncertainty from obstruction. Offer opt-in reminders for a parcel still
  out in bad weather and separate rules for a vehicle that stays too long.
- **Wildlife.** Group repeated sightings, suggest species only with
  adequate evidence and provide a morning gallery. Allow a specific
  zone or animal to override the digest.
- **Unexpected activity.** Detect repeated approaches, time near a parked
  vehicle, a route across multiple sides of the house, after-hours entry
  and objects left behind. Expose the conditions and observed sequence.
  Avoid guessing intent or calling two disconnected sightings the same person.
- **Sound.** Offer knock, barking, breaking glass, horn, impact,
  alarm-like sound and unusual nighttime noise. Allow sound-only rules,
  visual corroboration or optional pre-trigger video review. Keep critical
  household alarm systems independent of these experimental classifications.
- **Ask Selene.** Support questions such as “Did anyone stop by while I
  was out?”, “When did I last leave?”, “What animals visited overnight?”
  and “Show deliveries between noon and four.” Return a concise answer,
  supporting visits and gaps. Resolve “I” only with authorized identity
  context. Never guess from a chat label.

## Decisions to keep

- Preserve Home Assistant, MQTT, PostgreSQL, Qdrant, the existing
  InsightFace gallery, the agent and paired clients. Add a service for
  camera processing and a direct USB Coral detector. Keep a CPU option
  usable without the device. Measure before buying anything.
- Keep Muse Glimmer for chat and selected scene interpretation. Use
  tracking and time-stamped evidence for continuous work. Compare other
  models separately if the camera study warrants it.
- Keep processing local. Audio analysis, persistent clips, automatic
  gallery changes, camera setting writes and real notification delivery
  each require their own opt-in. Provide a visible pause and a per-camera
  stop that ends capture and clears temporary buffers.
- Recognition informs a visit. It never grants access, authorizes an
  action or unlocks a door. Preserve the distinction between a personal
  phone, a trusted dashboard and a shared tablet.
