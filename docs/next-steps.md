# HavenCore next steps

## Workflow

This is the active queue for both checkouts. `next` works here. `fresh next`
opens one new chat. Run `python3 scripts/next-step.py` from the server or
`haven-next --show` from either checkout. Read this workflow and the
generated item. Use linked sections as needed. The [shared board](havencore-project.md)
keeps history, decisions and device results. Skip its completed lists.

**Local commits.** The owner approves verified local commits to `main`
in both repositories across chats. Work on `main` by default. If a
direct commit to `main` is denied, use one local `work/havencore` branch
per repository. Create it from local `main` only if absent. Once either
checkout uses that fallback, continue on it in both checkouts across
handoffs. Preserve unrelated work and report any branch conflict.
Never create a new branch for each item. Pushing needs a separate request.

**Starting point.** See [camera status and remaining work](camera-integration.md).
CAM-27 through CAM-29 keep Fluent live, copy original Clear event video
locally and analyze it only after the visit closes. See the
[recording decision](camera-integration.md#local-event-recording).
Use generated inputs, private temporary storage, CPU and
simulated Coral workers. Physical USB tests are [scheduled separately](#coral-load-check).
Frigate, HA face capture and routines remain authoritative.
The new processor stays off.
Keep `AUTONOMY_CAMERA_ALERTS={}` outside isolated tests.
[Prior checks](camera-steps-13-16.md) are historical.

**For each item**

1. Recheck the generated request and inspect both working trees. Follow
   each checkout's AGENTS.md. Use synthetic data and isolated services.
   No live access, household media, hardware trials, device installs, deployments
   or real notifications. Stop at the [rollout boundary](#owner-approved-rollout).
2. Verify one item against its acceptance cases and the relevant
   [development checks](development.md#companion-development). Reuse
   working code. If the audit changes the plan, correct the remaining
   steps here. Keep a blocked item open with the blocker and next action.
3. **Update documentation in the same change.** Check affected service
   READMEs, setup, design, owner guides and verification notes against
   actual behavior. Keep API and Android wire docs together. Update
   mobile coverage for dashboard changes and the companion roadmap for
   Android results. Check examples and links. Distinguish planned,
   simulated, deployed and physically verified behavior.
4. Mark the item `[x]` only after verification. Add a short indented note
   with checks, limitations and links to changed docs, or why no other
   docs changed. Put details in the owning guide. Link prerequisites in
   the affected open item or its section guidance so the next chat can
   skip completed notes. Update the shared board for cross-repository
   decisions, changed handoffs and rollout evidence.
   For camera work, update the [milestone record](camera-integration.md#milestones)
   at phase boundaries or when the evidence changes the route.
   Keep secrets and household data out. Review and commit each changed
   checkout separately.

**Fresh chat handoff.** After verifying and committing one camera queue
item, automatically use `fresh next` once. Regenerate the request after
saving the handoff. Stop if paused, blocked or awaiting a decision. Empty
successful output means coding is complete. Report errors separately.
Pass the entire current request to the new-thread action once and leave
execution there. If over the prompt limit, save it unchanged to a new
private `mktemp` file under `/tmp` and pass its absolute path with
instructions to read and follow it. If the action is unavailable, point
the user to `haven-next` in the terminal. Never start two chats for one item.

## Next steps

### CAM-27 · Record the original event locally

Read the [architecture](camera-integration.md#local-event-recording),
[CAM-27](camera-integration.md#cam-27) and the
[writer and storage contract](../services/camera/README.md#local-event-recording).
Use the [visit reservation](../services/camera/README.md#visit-recording-storage)
and [recovery checks](services/camera/verification.md#visit-recording-recovery).
Use generated H.264 and HEVC. No SMB, live cameras or physical USB.
Keep history-only mode available and the new mode off.

- [x] CAM-27a · Copy Clear packets from one reader to local video
  Reuse the private reader and pre-roll ring. Pass codec setup to a
  bounded writer without reopening the source. Save silent video at
  original quality without decoding or re-encoding. Check non-keyframe
  starts, reordered frames, exact timing, gaps, reconnect, byte caps
  and cancellation. Reopen after ring eviction and compare frames.

  Camera 0.35.19 [verified the reader handoff](services/camera/verification.md#single-reader-event-recording).
  All 1,360 pictures matched. Offline camera suite 323 passed, 241
  skipped. Updated the [writer guide](../services/camera/README.md#local-event-recording),
  [design](services/camera/design.md#capture-and-timing), readiness,
  rollback, board and milestones. Private temporary files only.
  No visit storage, worker activation, live checks or deployment.

- [x] CAM-27b · Attach recordings to visits and recover local storage
  Publish closed files atomically under opaque IDs with coverage, timing
  and gap records. Bind to a visit across track replacement. Exercise
  disk reserve, quota, retention, partial writes, restart, overlapping
  visits, erasure and restore. Keep private originals off client routes.

  Camera 0.35.20 [verified storage and recovery](services/camera/verification.md#visit-recording-recovery).
  All 582 camera tests passed, including 18 new checks. Repeated 57
  against the wheel. Ruff, queue tests and changed links passed.
  Updated the [storage guide](../services/camera/README.md#visit-recording-storage),
  design, readiness, rollback, board and milestones. Generated fixtures
  only. No pilot change, household input, deployment or client access.

- [x] CAM-27c · Record during Fluent activity in the guarded worker
  Add an explicit local recording option for one unmasked camera.
  Confirm subjects, include pre-roll and tail, extend through late
  arrivals and preserve the first report on failure. Verify bounded
  writes under load and safe shutdown. Prove zero Clear analysis and
  zero face requests before closure. Check CPU and simulated Coral.

  Camera 0.35.21 [verified guarded recording](services/camera/verification.md#guarded-event-recording)
  on generated H.264 and HEVC. All 594 camera cases passed across runs,
  plus 49 wheel repeats, Ruff, queue tests, example and link checks.
  Updated the [worker guide](../services/camera/README.md#guarded-event-recording),
  design, readiness, rollback, board and milestones. Off by default.
  No live or USB checks, deployment, deferred analysis or client playback.

### CAM-28 · Improve the same visit after recording

Read [CAM-28](camera-integration.md#cam-28) and the [recording contract](camera-integration.md#cam-27).
Use [recorded replay](../services/camera/README.md#recorded-replay),
[recognition within Clear](../services/camera/README.md#recognition-within-clear)
and the [generated checks](services/camera/verification.md#recorded-replay).
Use generated H.264 and HEVC with disposable services. Keep capture first.
No SMB or physical USB. Leave the pilot off.

- [x] CAM-28a · Replay closed recordings in a restartable background job
  Require visit closure and finalized media. Read by recorded timestamps
  independently of the live ring. Yield to new capture. Verify retries,
  bounded backlog, cancellation, deletion, missing spans, multiple
  arrivals and events longer than the ring. Measure queue age and drain.
  Camera 0.35.22 [verified recorded replay](services/camera/verification.md#recorded-replay)
  on both codecs. All 609 camera tests passed. The two-job burst drained
  in 1.57 s. Loading CPU sessions before capture prevented reader stalls.
  Updated the [service guide](../services/camera/README.md#recorded-replay),
  upgrade, design, operator, readiness, plan, milestone and board notes.
  The wheel passed 70 checks. Replay stays off. No recognition,
  revised reports or live trials.

- [x] CAM-28b · Publish Clear tracks, identities and timed boxes together
  Reuse detection and recognition on Clear only after closure. Retain
  measured boxes, labels, scores and paths for playback. Check ambiguous
  tracks, new subjects, corrections, gaps and erasure. Improve the same
  report once, with the original clip still playable. No extra alerts.
  Camera 0.35.23 [verified one amendment](services/camera/verification.md#recorded-reports)
  on both generated codecs. All 618 camera, 22 guarded matcher and
  102 wheel checks passed. Corrections used a simulated review entry.
  Updated the [service guide](../services/camera/README.md#recorded-reports),
  upgrade, design, operator, readiness, plan, milestones and board.
  No client playback or live trial. Keep the pilot off.

### CAM-29 · Review recorded events

Read [CAM-29](camera-integration.md#cam-29) and [post-event results](camera-integration.md#cam-28).
Use the [playback API](api-reference.md#recorded-visit-playback),
[annotation layout](services/camera/design.md#recorded-annotations)
and [generated checks](services/camera/verification.md#recorded-playback).
Keep original video independent of overlays. Use generated clips, existing
grants and isolated builds. No device install, hardware trial or rollout.

- [x] CAM-29a · Serve playable clips and synchronized annotations
  Provide compatible playback independently of analysis, including
  seeking and gaps. Reuse existing access checks for clips, paths and
  people. Check revisions, revocation, expiry, corrections and older
  clients. Update the API and Android wire guide together.
  Camera 0.35.24 and the agent [verified playback](services/camera/verification.md#recorded-playback)
  before and after analysis, through gaps and on failure. Passed 622 camera,
  1,252 agent, 29 wheel and two temporary Android checks, Chromium seeks,
  Ruff, coverage, queue and links. Updated the [API](api-reference.md#recorded-visit-playback),
  [wire guide](../../havencore-companion-app/docs/wire-protocol.md#recorded-visit-playback),
  roadmap, inventory, service and owner guides, design, plan and board.
  Each range regenerates a part. Sustained load and device decoding remain
  unverified. No player UI, installation, deployment or hardware trial.

- [x] CAM-29b · Show the path overview and video overlays on the dashboard
  Draw paths on a still and optional boxes and labels on the clip.
  Check clean playback, seeks, resizing, missing data, delayed analysis,
  permissions, keyboard access and mobile coverage.
  [Dashboard verification](services/camera/verification.md#dashboard-recording-review)
  passed all 83 browser tests, including nine recording cases, generated
  camera seeks, 320 and 1366 px renders, queue checks and links. Updated
  the [dashboard](../services/agent/frontend/README.md), [owner guide](companion-pairing.md#dashboard-event-recordings),
  plan, board and [mobile inventory](../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
  with companion roadmap `9ad20d6`. Checked 190 routes. Parts load
  individually. No rollout, device trial or combined load check.

- [x] CAM-29c · Review the same event on a granted personal phone
  Support the overview, toggles and timed boxes. Check seeking, fallback,
  offline refresh, corrections, access loss, accessibility and older
  servers. Keep kiosk access separate. Record hardware checks still due.
  See the [paired contract](../../havencore-companion-app/docs/wire-protocol.md#recorded-visit-playback)
  and [dashboard checks](services/camera/verification.md#dashboard-recording-review).
  Update the open event review group in the mobile inventory.
  Companion `d7d7721` passed [phone checks](services/camera/verification.md#phone-recording-review),
  debug assembly, lint (10 unrelated warnings), 520 tests, generated
  Media3 seeks, 190 route references, queue tests and changed links.
  Updated the [roadmap](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff),
  inventory, guides, wire and API notes, plan, readiness and board.
  Simulated surfaces only. Device decoding and TalkBack remain open.
  No installation, rollout, hardware trial or combined load check.

- [x] CAM-29d · Rehearse capture, deferred analysis and playback together
  Use generated single and simultaneous events with competing load.
  Verify local originals survive analysis failure, clips open on both
  clients, late arrivals, cleanup, restart, rollback and package recovery.
  Compare live coverage and background drain, record outstanding limits
  and stop before rollout. No automatic performance tuning loop.
  Reuse [dashboard](services/camera/verification.md#dashboard-recording-review)
  and [phone](services/camera/verification.md#phone-recording-review) checks.
  The [rehearsal](services/camera/verification.md#recording-and-review-rehearsal)
  passed 623 camera, 23 wheel, 25 agent and 85 browser checks. Fixed a
  stale split confirmation. Companion `4961e4a` built and linted. One
  of 521 tests timed out. All speaker and recording tests passed on rerun.
  Checked 190 route references, links and queue tests. Updated the
  [repeat procedure](../services/camera/README.md#rehearse-recording-and-review),
  recovery, plan, [milestones](camera-integration.md#milestones), board,
  readiness, inventory and [phone record](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
  Three independent pilots drained with partial video coverage. Sustained
  load and hardware remain open. No tuning, installation or rollout.

### CAM-23 · Independent detection on Fluent

Read CAM-23 in docs/camera-integration.md. Pinned CPU SSD only.
No USB, live walk or face service.

- [x] CAM-23a · Locate missed people during competing motion
  Extend services/camera/tests/stream_choice.py. Compare moving and
  parked bicycles on identical Fluent walks. Count windows, scans,
  close views, detections, confirmed frames, track breaks and eligible
  views by pass. Verify the baseline and explain the first loss before
  changing behavior.
  Verified eight [Fluent traces](services/camera/verification.md#fluent-focus-trace)
  and 40 offline tests. The [guide](../services/camera/README.md#compare-front-camera-sources-offline)
  now includes the no-pause return. Alternating focus left four isolated
  matches and no eligible views while moving. Synthetic CPU runs only.
  No runtime changes, devices, face service or rollout.

- [x] CAM-23b · Keep the moving person in view
  Fix [alternating focus](services/camera/verification.md#fluent-focus-trace).
  Compare to the original at the same CPU budget. Require consecutive
  reliable observations on one segment before the pause and on the
  no-pause return. Preserve other subjects. Report misses, false
  positives, fragmentation and latency.
  Verified [second looks](services/camera/verification.md#fluent-second-look)
  in 14 synthetic CPU comparisons, 67 camera tests and three queue
  tests. Both Compose configs validated offline. Moving returns gained
  three eligible views at the same call count. The pause still splits
  the track. One held-out walker lost a reliable match. Updated the
  [guide](../services/camera/README.md#compare-front-camera-sources-offline),
  [design](services/camera/design.md#capture-and-timing),
  [upgrade notes](../services/camera/EXTENDING.md#upgrade-or-revert) and
  [estimate](camera-integration.md#milestones). No image build, device
  access, face service or deployment.

- [x] CAM-23c · Verify visits with only a preview reader
  Exercise the actual shadow supervisor on generated Fluent alone
  through tracking, paths, zones, history and health. Verify person,
  animal and vehicle filters, gaps, pause and restart without HA
  triggers, main input, identity, retained media or alert authority.
  Verified five [Fluent visit cases](services/camera/verification.md#fluent-visits)
  within 137 passing camera tests, plus three queue tests. The mixed
  8 fps run saved all 48 measured points. At 10 fps four previews
  were overwritten despite zero inference gaps. Updated the
  [repeat command](../services/camera/README.md#fluent-visits-on-loopback),
  [design](services/camera/design.md#choosing-a-stream-for-the-front-camera)
  and [milestones](camera-integration.md#milestones). Synthetic CPU
  and disposable PostgreSQL only. No runtime change or deployment.

- [x] CAM-23d · Make the tracking check independent of Clear
  Add a one-login Fluent-only option to the bounded front diagnostic.
  Verify one connection, cue, pass counts, masks, safe stop and
  cleanup on synthetic inputs. Keep paired mode explicit and report
  timing timeouts separately from inconclusive motion.
  Distinguish [preview overwrites](services/camera/verification.md#fluent-visits)
  from failed scans.
  Verified the [Fluent check](services/camera/verification.md#fluent-tracking-check)
  with one generated feed and one cue. Person matches covered 14
  frames outbound and 7 on return. Passed 60 camera and three queue
  tests, Ruff, packaging and Compose checks. Updated the
  [launcher guide](../services/camera/README.md#one-login-front-walk),
  [operator steps](services/camera/operator.md#one-login-for-the-front-camera),
  design, readiness, upgrade notes, backlog, board and
  [milestones](camera-integration.md#milestones). Synthetic only.
  No image build, deployment or hardware test. Physical timing remains open.

### CAM-24 · Replay buffered Clear video

Read CAM-24 in docs/camera-integration.md. Generated CPU video only.
Never transfer boxes or names between streams.

- [x] CAM-24a · Close decoder pipes cleanly
  Reproduce the stream comparison cancellation warnings and test
  shutdown at EOF, blocked writes and startup. Fix confirmed leaks
  or unobserved errors. Check children, tasks, buffers and admission
  slots on success, timeout, reset and stop.
  Verified [shutdown](services/camera/verification.md#decoder-shutdown)
  on generated CPU video. Reproduced both warnings separately. The
  forced blocked write now cancels cleanly. No descriptor or task
  growth in 64 stress cycles. Passed 137 camera tests, 31 repeats
  from the wheel, three queue tests, Ruff and offline Compose checks.
  Updated the [reader guide](../services/camera/README.md#reader-contract),
  [upgrade notes](../services/camera/EXTENDING.md#upgrade-or-revert),
  design, operator guide, backlog, board and CAM-24 handoff. The
  750 ms probe still timed out 15 times in 16 attempts. No image
  build, live access, hardware trial, deployment or alerts.

- [x] CAM-24b · Recover a short activity window from Clear
  Reuse the main packet ring. Verify delayed recovery from before
  motion through the tail, masks, reordering, gaps, eviction, resets
  and adjacent visits on both codecs. Bound work for long activity.
  Keep live freshness and paired timing checks intact.
  [Verified offline](services/camera/verification.md#clear-activity-windows)
  with generated H.264 and HEVC. Both returned 14 masked pictures
  three seconds after onset and 103 across six incremental reads.
  Passed 117 camera tests, 32 repeats from the wheel, three queue
  tests, Ruff and offline Compose checks. Updated the [reader guide](../services/camera/README.md#buffered-clear-activity),
  upgrade notes, design, operator guide, board and CAM-24 handoff.
  Small panoramas only. No live input, image build, deployment or alerts.

- [x] CAM-24c · Track and crop within Clear
  Reuse detection and tracking on a masked copy during replay.
  Request native crops from the exact same pictures. Test moving
  people, crossings, seam, masks, frame markers, expiry and memory.
  Use original frame times. No matcher or visit writes.
  Build on [ClearReplay](../services/camera/README.md#buffered-clear-activity).
  [Verified offline](services/camera/verification.md#independent-clear-tracks)
  on both codecs. Native markers stayed with their tracks through
  a crossing. The pinned CPU model recovered 14 outbound views and
  three on the moving return at 10 fps on both full-size HEVC cases.
  At 5 fps the return lost all confirmation. Passed 143 camera tests,
  65 repeats from the wheel, three queue tests, Ruff and offline
  Compose checks. Updated the [reader guide](../services/camera/README.md#independent-clear-tracks),
  upgrade notes, design, operator guide, board and CAM-24 handoff.
  Unpaced only. No matcher, writes, live input, deployment or alerts.

- [x] CAM-24d · Check detail for distant animals and vehicles
  Compare preview, whole Clear and selected native regions with the
  pinned detector. Check small targets, weak motion, class filters,
  conflicting labels and cost. Keep only supported details. Never
  request a face for a non-person.
  Reuse the [Clear preview and crop exchange](../services/camera/README.md#independent-clear-tracks).
  [Ten generated scenes](services/camera/verification.md#distant-objects)
  gave 12 hits in 70 target frames. Tight crops recovered an animal,
  bicycle and car. Smaller targets escaped detection. Clutter opened
  two windows. No non-person face requests. Passed 167 camera tests,
  70 wheel repeats, three queue tests, Ruff and both offline Compose
  checks. The wheel reproduced the ten trigger and search outcomes.
  Updated the [guide](../services/camera/README.md#distant-animals-and-vehicles),
  upgrade notes, operator guide, design, board and CAM-24 handoff.
  Unpaced CPU only. No image build, hardware, rollout or alerts.

- [x] CAM-24e · Measure whether replay can keep up
  Compare Fluent alone and both passes at one and three cameras.
  Pace quiet, busy and sustained motion. Measure coverage, backlog,
  [preview overwrites](services/camera/verification.md#fluent-visits),
  CPU, memory and time to final details. Apply the plan's capacity
  decision. If detection is slow, Coral bursts after motion are an
  option for either pass. No USB access.
  Start with the [10 fps Clear reference](services/camera/verification.md#independent-clear-tracks).
  Check the moving return before reducing the rate. Measure
  [optional object searches](services/camera/verification.md#distant-objects)
  separately, including weak motion and clutter.
  Verified [70 paced comparisons](services/camera/verification.md#paced-replay-capacity).
  One camera lost Clear coverage after 12 of 24 s on HEVC and
  18 on H.264. At 5 fps neither confirmed the return. Keep Fluent
  and retest capacity before CAM-25. Passed 135 camera and three
  queue tests, Ruff, nine source archive repeats and the packaged
  HEVC walk. Updated the [repeat command](../services/camera/README.md#paced-replay-capacity),
  design, camera plan, milestones and board. Generated CPU only.
  Visit closure projected. No hardware, deployment or alerts.

- [x] CAM-24f · Recover one-camera replay capacity
  Profile Clear and test one CPU fix on [both codecs](services/camera/verification.md#paced-replay-capacity).
  Keep 10 fps moving coverage, masks, bounds and exact crops.
  Require prompt Fluent, useful detail and a draining backlog
  before CAM-25. On failure keep Fluent and revise the plan.
  Verified [24 generated CPU runs](services/camera/verification.md#clear-decoder-threads).
  **Capacity failed.** Four decoder threads validated 18 of 24 s
  on HEVC and 20 on H.264. Both lost a keyframe. Fluent kept all
  critical passes. Keep Fluent and the single-threaded service default.
  Passed 139 camera checks including isolated loopback, three queue
  tests, Ruff, 18 source archive repeats and the packaged H.264
  comparison. Updated [repeat commands](../services/camera/README.md#profile-clear-replay),
  design, camera plan, milestones and board. No live access or rollout.

- [x] CAM-24g · Check CPU capacity before redesigning replay
  Measure masked preparation and scanning separately alongside
  Fluent on [both codecs](services/camera/verification.md#clear-decoder-threads).
  Keep 10 fps, privacy and bounds. Record which stage falls behind
  and revise the queue. Only a full paced retest can unlock CAM-25.
  Verified [18 synthetic CPU runs](services/camera/verification.md#separate-clear-stages).
  Both stages fell behind on both codecs. Preparation reached
  8.47–9.01 samples/s and scanning 9.24–9.49 with 13–19 Fluent
  overwrites per sustained scan run. Keep Fluent. Improve each stage
  before testing overlap. Passed 144 camera tests including loopback,
  23 source archive repeats, three queue tests and Ruff. Updated
  [repeat commands](../services/camera/README.md#separate-clear-stages),
  design, camera plan, milestones and board. No runtime or live changes.

- [x] CAM-24h · Speed up masked Clear preparation
  Test one CPU improvement against the [four-thread control](services/camera/verification.md#separate-clear-stages).
  Require 10 masked previews/s alongside Fluent on both codecs.
  Verify privacy, exact crops, moving matches, lag and bounds.
  Keep changes experimental. Hold CAM-25 and revise on failure.
  **Capacity failed.** [Parallel resize](services/camera/verification.md#parallel-clear-resize)
  preserved masked pixels, exact native crops and moving passes.
  In two sustained trials preparation reached 8.97–9.06 previews/s
  on HEVC and 9.59–9.81 on H.264. Lag grew despite zero Fluent
  overwrites in preparation. Separate scans still lost previews.
  Keep Fluent. Passed 148 camera tests including isolated loopback,
  27 source archive repeats, three queue tests and Ruff. Updated
  [repeat commands](../services/camera/README.md#parallel-clear-resize),
  design, camera plan, milestones and board. No runtime or live changes.

- [x] CAM-24h2 · Reduce native RGB allocation cost
  Compare one CPU change with the [banded control](services/camera/verification.md#parallel-clear-resize).
  Require 10 masked previews/s with Fluent and stable lag on
  both codecs. Verify exact crops, moving matches and bounds.
  Keep it experimental. Hold CAM-25 and revise on failure.
  **Preparation passed.** [Heap reuse](services/camera/verification.md#native-rgb-allocation)
  reached 12.83–12.91 previews/s on HEVC and 13.82–13.84 on H.264
  in two trials with stable lag and no Fluent overwrites. Peak memory
  rose. Verified exact previews and crops, moving matches and cancellation.
  Separate scans still lost Fluent previews. Keep CAM-25 on hold.
  Passed 150 camera tests including isolated loopback, 29 source
  archive repeats, three queue tests and Ruff. Updated
  [repeat commands](../services/camera/README.md#native-rgb-allocation),
  design, camera plan, milestones and board. No runtime or live changes.

- [x] CAM-24i · Reduce competition for CPU scans
  Test one bounded CPU alternative against the [shared detector](services/camera/verification.md#native-rgb-allocation).
  Require 10 ready Clear scans/s with prompt Fluent. Repeat both
  codecs. Measure drops, coverage, lag and resources. Test expiry
  and cancellation. Hold CAM-25 and revise on failure.
  **Ready scans passed.** A [dedicated detector](services/camera/verification.md#dedicated-clear-detector)
  sustained 13.43–17.56 scans/s on both codecs over two trials
  with all moving passes and zero Fluent overwrites. CPU and peak
  memory rose. The last H.264 chunk took 2.09 s on repeat. Verified
  queued expiry, late replies and cancellation. Passed 155 camera
  tests including isolated loopback, 34 source archive repeats,
  three queue tests and Ruff. Updated [repeat commands](../services/camera/README.md#dedicated-clear-detector),
  design, camera plan, milestones and board. Synthetic only.
  No service change. Hold CAM-25 for combined replay.

- [x] CAM-24j · Verify combined one-camera capacity
  Test bounded overlap of [both stages](camera-integration.md#cam-24)
  on both codecs at 10 fps. Repeat the full paced trial. Require
  prompt Fluent, moving coverage, exact masked crops, useful detail
  and a stable backlog that drains. On failure keep Fluent,
  hold CAM-25 and revise the queue.
  **Capacity failed.** In [78 generated runs](services/camera/verification.md#combined-clear-replay)
  Fluent kept the moving passes. Clear returned exact crops and
  useful detail but lag grew on both codecs. Final ordinary replay
  reached 8.74 and 9.23 samples/s. All four stalls withheld final
  results. Passed 159 camera and three queue tests, full-size mask
  checks, source packaging and Ruff. Updated [repeat commands](../services/camera/README.md#combined-clear-replay),
  design, plan, milestones and board. No service or live changes.
  Keep Fluent. Hold CAM-25 for CAM-24k and CAM-24l.

- [x] CAM-24k · Measure delays during combined replay
  Profile [bounded overlap](camera-integration.md#cam-24) on both
  codecs with and without searches. Separate startup, preparation,
  pipe, scans, crops and cleanup. Check against unprofiled walks.
  Select one CPU change from measured delays. Keep Fluent and
  hold CAM-25 for a full retest.
  **Measured.** Across [20 generated walks](services/camera/verification.md#combined-replay-delays)
  regular Clear scans took 59–64% of profiled chunk time. All
  search walks fell behind. Test parallel calls within one scan.
  Keep Fluent and hold CAM-25. Passed 161 camera tests, 40 repeated
  from the source archive, three queue tests and Ruff. Checked
  timings, links and [commands](../services/camera/README.md#timing-combined-replay).
  Updated design, milestones, plan and board. No service or live changes.

- [x] CAM-24l · Retest parallel Clear calls
  Compare serial and parallel calls within one scan.
  Run full [combined replay](camera-integration.md#cam-24) on both
  codecs at 10 fps. Require prompt Fluent, moving coverage, exact
  masked crops, useful detail, safe stalls and stable backlog
  through drain. On failure keep Fluent, hold CAM-25 and revise.
  **Measured.** In [76 generated runs](services/camera/verification.md#parallel-clear-calls),
  parallel replay kept moving coverage and exact masked crops.
  All four parallel search walks fell behind at 9.36–9.80 samples/s
  before draining. Keep Fluent and hold CAM-25. Test bounded
  worker reuse next. Passed 167 camera tests, 46 repeated from
  the source archive, three queue tests and Ruff. Checked timings,
  links and [commands](../services/camera/README.md#parallel-clear-calls).
  Updated design, milestones, plan and board. No service or live changes.

- [x] CAM-24m · Test Clear worker reuse
  Compare [parallel replay](camera-integration.md#cam-24) with
  fresh and reused children. Keep one slot and 10 s total for
  up to three chunks. Check isolation and cleanup. Retest both
  codecs at 10 fps with and without searches. Require a full
  pass for CAM-25. On failure keep Fluent and revise.
  **One camera passed.** Across [76 generated CPU runs](services/camera/verification.md#clear-worker-reuse),
  reuse sustained 10.49–11.73 samples/s with searches. All moving
  passes survived. Stalls withheld incomplete results. Verified
  exact masked crops, isolation, deadline and cleanup. Passed 174
  camera tests, 53 repeated from the source archive, three queue
  tests and Ruff. Checked timings, links and
  [commands](../services/camera/README.md#clear-worker-reuse)
  and updated design, plan, milestones, backlog and board. Start
  CAM-25 in isolation. No service or live changes. Longer runs
  and recognition costs remain unverified.

### CAM-25 · Improve one visit over time

Read [CAM-25](camera-integration.md#cam-25). Use [CAM-24m](camera-integration.md#cam-24).
Isolated CPU stack, generated feeds and disposable data. Pilot off.

- [x] CAM-25a · Stage complete intervals for the same visit
  Bind replay to the first visit and covered interval. Stage Clear
  results privately. Test brief, long, back-to-back and overlapping
  activity, gaps, unresolved boundaries, extra or missing subjects
  and expiry. Never publish a partial replacement.
  **Verified privately.** [18 staging tests](services/camera/verification.md#private-visit-staging)
  included full-size CPU replay and a simulated 92 s interval.
  Original visits and outbox stayed intact. Passed 170 camera
  checks across runs, including the isolated broker separately.
  Rechecked staging from the 0.35.11 wheel. Queue tests, Ruff,
  Compose parsing, shell syntax and links passed. Updated the
  [service guide](../services/camera/README.md#private-visit-staging),
  upgrade notes, design, operator version, plan, milestones and
  board. No recognition, publication, deployment or live checks.

- [x] CAM-25b · Recognize only people in the second pass
  Use VisitReplay and the guarded matcher with synthetic outputs.
  Prove Clear frame and track ownership. Test a brief face, a
  better later view, crossing people, no face, unknown and delay
  past exit. Keep live selector safeguards. No real gallery.
  **Verified privately.** [Ten guarded cases](services/camera/verification.md#recognition-within-clear)
  passed on the 0.35.12 wheel, including full-size CPU replay
  and a lookup held across exit. Passed 202 camera regressions,
  15 face-service checks, queue tests, Ruff, shell syntax, Compose
  parsing and links. Updated the [replay guide](../services/camera/README.md#recognition-within-clear),
  face test guide, upgrade notes, design, operator version, plan,
  milestones and board. Synthetic only. No publication, deployment,
  real gallery, accuracy or sustained matching measurements.

- [x] CAM-25c · Publish a better revision atomically
  Reuse StagedInterval, the visit writer and feed. Publish complete
  Clear results under the same visit ID. Preserve later arrivals
  and owner edits. Test long visits, reordered updates, retries,
  failure, concurrent reads and no duplicate subjects or notices.
  **Verified in isolation.** [Atomic revisions](services/camera/verification.md#atomic-visit-revisions)
  passed on a 92 s visit, competing completions, expiry, rollback,
  owner edits and concurrent reads. Passed 326 distinct camera checks
  across runs, including 40 on the 0.35.13 wheel. Queue tests, Ruff,
  Compose parsing, shell syntax and links passed. Updated the
  [service guide](../services/camera/README.md#atomic-visit-revisions),
  upgrade notes, design, operator version, plan, milestones and board.
  Earlier readers can show both passes. History only. No service
  activation, deployment, live access, client changes or real alerts.

- [x] CAM-25d · Keep reviews and deletion consistent
  Exercise review eligibility, grouping edits, retention, erasure,
  revocation, restore and guard loss during and after replay. Check
  masks and revisions again at write. No provisional face review,
  overwritten correction or resurrected evidence.
  Use [atomic revisions](services/camera/verification.md#atomic-visit-revisions).
  Check both current and superseded members and pending results.
  **Verified in isolation.** [Review and deletion checks](services/camera/verification.md#review-and-deletion-during-replay)
  passed across both passes and pending work. Passed 369 distinct
  camera checks including 61 on the 0.35.14 wheel, 254 face tests,
  queue tests, Ruff, Compose parsing, shell syntax and link checks.
  Updated the [camera guide](../services/camera/README.md#review-and-deletion-during-replay),
  [matcher protocol](services/face-recognition/README.md#private-track-matcher),
  upgrade notes, design, operator version, plan, milestones and board.
  Synthetic only. No stalled commit trial, worker integration, live
  access, deployment, client changes or real alerts.

- [x] CAM-25e · Integrate both passes in one guarded worker
  Add explicit opt-in and test real readers with generated inputs.
  Keep tracking independent during Clear loss, overload, restart,
  pause and switchback. Check single ownership and history alone.
  No default activation, saved media or delivery.

  [Generated checks](services/camera/verification.md#guarded-two-pass-worker)
  passed on H.264 and HEVC. Clear loss and timeout preserved Fluent.
  Full-size previews saw two overwrites by the first report on repeat,
  none later and no scan gaps. Passed 400 distinct camera checks
  including 147 on the 0.35.15 wheel, three queue tests, Ruff, Compose,
  shell, settings example and link checks. Updated the [camera guide](../services/camera/README.md#guarded-two-pass-worker),
  upgrade notes, design, readiness, operator guide, plan, milestones
  and board. Synthetic only. No sustained trial, clients, deployment,
  household inputs, saved evidence or alerts. Pilot off.

### CAM-26 · Connect and rehearse the two passes

Read [CAM-26](camera-integration.md#cam-26), including the 26a contract.
Isolated tests only. Keep existing grants and the worker history-only.

- [x] CAM-26a · Serve one current visit through the agent
  Verify preliminary and complete revisions, path reads, search,
  recaps, reviews, grants and stale cursors. Test policy timing,
  distinct arrivals and no duplicate or expired delivery with fake
  recipients. Keep API and wire docs aligned.

  [Isolated checks](services/camera/verification.md#two-pass-agent-reads)
  passed 350 agent tests and 122 distinct camera checks, including
  66 on the 0.35.16 wheel. Verified one visit, grants, replacement
  races and fake alert timing. Updated the [API](api-reference.md#two-pass-visit-reports),
  [wire guide](../../havencore-companion-app/docs/wire-protocol.md#paired-visit-history-cam-08a),
  service, owner, design, upgrade, operator and readiness guides,
  plan, milestones and board. No UI changes, live inputs, deployment,
  installation or real sends. Both passes stay history-only.

- [x] CAM-26b · Update the dashboard visit in place
  Show preliminary, improved and final results in the same report.
  Test paths, counts, identity visibility, filters, privacy, review,
  refresh races, access loss and keyboard use with generated visits.
  Check mobile coverage. No new administration rights.

  [Dashboard checks](services/camera/verification.md#two-pass-dashboard)
  passed the production build, all 74 browser tests and the 11 two-pass
  cases with renders at 320 and 1366 px, normal and doubled text.
  [Mobile coverage](../../havencore-companion-app/docs/mobile-coverage.md#cameras-and-people)
  passed for 20 pages and 186 route references. Updated the dashboard
  README, [owner guide](companion-pairing.md#visit-history-and-evidence-cam-08a),
  design, review, readiness, plan, milestones and board. Synthetic only.
  No API, grant, Android code, hardware, deployment or delivery changes.

- [x] CAM-26b1 · Run Fluent detection on a warm Coral with Clear on CPU
  Follow the [detector plan](camera-integration.md#when-to-try-the-coral).
  Reuse the existing pool for Fluent. Keep CPU-only operation and the
  single-camera guard. Verify independent Clear settings, object labels,
  one evolving visit, reduced-rate fallback and recovery with simulated
  USB startup, loss and reconnect. Keep actual USB access out of this step.

  [Simulated Coral and CPU checks](services/camera/verification.md#fluent-coral-with-cpu-clear)
  passed 125 camera tests, 28 repeats on the 0.35.17 wheel and three
  guarded rehearsals. One visit survived whole-scan fallback and
  reconnect. A rate limit interrupted replay. Full-size CPU replay
  saw two early overwrites and no scan gaps. Updated the [guide](../services/camera/README.md#guarded-two-pass-worker),
  [upgrade notes](../services/camera/EXTENDING.md#upgrade-or-revert),
  design, operator notes, readiness, plan, milestones and board.
  No physical USB, image build, deployment, grants or delivery changes.

- [x] CAM-26b2 · Measure simultaneous camera activity with low overhead
  Reuse [camera health](../services/camera/README.md#camera-health).
  Start from the [split detector checks](services/camera/verification.md#fluent-coral-with-cpu-clear).
  Follow the [measurement plan](camera-integration.md#measuring-overlapping-motion).
  Check one and three simultaneous triggers, queue fairness, fallback,
  Clear lag and monitoring cost with generated inputs and a simulated
  Coral. Keep multi-camera ownership outside the pilot. Supply a short
  repeatable [hardware comparison](next-steps.md#coral-load-check) for separate use.
  Record capacity limits once. Avoid an automatic tuning loop.

  [Eight generated comparisons](services/camera/verification.md#simultaneous-camera-activity)
  found fair service and lost previews with three feeds. Keep one
  owner. Passed 155 camera tests including three guarded rehearsals,
  33 wheel repeats, Ruff, offline Compose, shell, queue and link checks.
  Updated the [private health guide](../services/camera/README.md#private-load-counters),
  [separate USB procedure](#coral-load-check), API reference, design,
  operator and upgrade notes, readiness, backlog, plan and board.
  No physical USB, live access, image build, deployment or grant changes.

- [x] CAM-26c · Update the granted phone visit in place
  Follow companion guidance. Handle the same revisions, older
  servers, offline refresh, mixed permissions, revocation and
  accessibility. Test with fake visits. Keep shared displays out
  of visit history. No device install.
  - Companion `a7e8923` passed all 71 [visit checks](services/camera/verification.md#two-pass-phone)
    with fake HTTPS, including 200% text, older readers, offline
    recovery and revocation. Debug build passed. Lint had 46 warnings
    and no errors. All 507 tests passed across runs. Two unrelated
    Compose tests timed out before passing on [separate reruns](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Checked 186 route references, links and queue tests. Updated
    [owner guidance](companion-pairing.md#visit-history-and-evidence-cam-08a),
    API, wire, phone, coverage, readiness and [handoff](camera-integration.md#cam-26)
    notes. No install, deployment, live access or delivery. TalkBack,
    touch and playback on hardware remain unverified.

- [x] CAM-26d · Rehearse both passes end to end
  Run the connected stack with generated panoramas and fake
  recipients. Check the simulated Fluent Coral path and CPU fallback
  during Clear replay. Compare history, stills and clips under contention.
  Verify late arrivals, review, evidence ownership, expiry, failure
  and rollback. Keep unsafe media combinations disabled.
  [Both codecs](services/camera/verification.md#connected-two-pass-rehearsal)
  kept one visit through simulated Coral loss, CPU fallback and a later
  Clear update. Both paired clip strategies missed later usable views.
  Passed 140 camera, 206 agent and three queue tests, Ruff, shell,
  table and link checks. Updated the [guide](../services/camera/README.md#rehearse-two-passes-through-the-agent),
  [operator checklist](services/camera/operator.md#one-camera-checklist),
  [readiness](services/camera/readiness.md), [board](havencore-project.md#camera-work),
  [milestone](camera-integration.md#milestones) and [backlog](todo.md#camera-service-follow-ups).
  Synthetic only. No runtime or grant changes, hardware, delivery or rollout.

- [x] CAM-26e · Package the CPU candidate and record readiness
  Rehearse upgrade, simulated load, recovery and emergency stop.
  Verify operator commands on disposable inputs. Check the independent
  CPU package and the [test-only Coral path](../services/camera/README.md#coral-image-and-device-free-check)
  without USB. Record versions, measured limits and unresolved gates
  in the milestone record. Stop before any hardware, household input,
  install or deployment.
  - [CPU 0.35.18](services/camera/verification.md#two-pass-release-rehearsal)
    passed upgrade, a virtual day of buffer load, emergency stop and
    restore after erasure. Coral fell back to CPU without USB. Verified
    [operator commands](services/camera/operator.md#disposable-command-checks),
    553 camera tests, three guarded runs, 50 current agent tests, an
    older reader, three queue tests, Ruff, shell, links and checksums.
    Updated the [milestone](camera-integration.md#milestones), guides,
    [readiness](services/camera/readiness.md), board and backlog.
    Roll back to 0.35.4 only for compatible shadow history. Keep
    two-pass processing off and history-only. No hardware or rollout.

### CAM-21 · Connect direct video to camera visits

Read your section in docs/camera-integration.md. Reuse the scanner,
private matcher and visit writer. Keep the pilot exclusive. No live
streams, household gallery, deployment or delivery.

- [x] CAM-21a · Verify the motion-to-face handoff
  Reject unusable pilot timing. Trace private stage counts. Exercise
  motion, real CPU detection, paired video, a synthetic matcher reply
  and a persisted visit. Test poor views and a known match.
  - 2026-12-23 UTC. [Generated handoff](services/camera/verification.md#motion-to-face-handoff)
    passed with two resolutions and scripted replies on one track.
    144 camera tests, three queue tests, lint, both Compose checks,
    a local CPU 0.34.1 build and isolated smoke passed. Updated the
    [plan](camera-integration.md), board, backlog, private API, camera
    README, upgrade and verification notes. No live run, deployment,
    real recognition, client change or new grant.

- [x] CAM-21b · Measure alignment and crop cost
  Add an offline, bounded paired-stream timing and head-crop check.
  Exercise synthetic panoramic video, competing motion, drift, resets
  and real decoder deadlines. No face queries or automatic calibration.
  - 2026-12-23 UTC. [Offline results](services/camera/verification.md#paired-timing-and-crop-cost)
    reproduced the 40 ms offset. Full-size batches missed deadlines
    even with shared decoding. Kept pilot limits unchanged. The 343-test
    camera suite, six final alignment checks, three queue tests, lint,
    both Compose checks, wheel, local CPU 0.34.2 build and isolated smoke
    passed. Updated the [plan](camera-integration.md), board, backlog,
    [camera guide](../services/camera/README.md#offline-alignment-and-crop-check),
    upgrade and verification notes. Synthetic only. No deployment or client change.

- [x] CAM-21c · Connect the read-only face service
  Test the real private matcher and guarded pilot together with synthetic
  gallery results, quality gates, a better later view, ownership changes
  and erasure. Verify visit review behavior and matching diagnostics.
  - 2026-12-23 UTC. Six [guarded matcher checks](services/camera/verification.md#guarded-face-matching),
    344 camera, 253 face and three queue tests passed. Repeated all 16
    pilot tests. Lint, links, source archive and wheel passed. Updated
    the [rehearsal](../services/camera/README.md#rehearse-the-guarded-matcher),
    face guides, readiness, plan, board and backlog. Synthetic only.
    No deployment, client change or accuracy claim. Panorama limits unchanged.

- [x] CAM-21d · Record object paths
  Keep bounded measured path points for confirmed tracks, with breaks for
  gaps, masks and ambiguity. Test long visits, retention and deletion.
  Expose a private projection without changing public grants.
  - 2026-12-23 UTC. [Measured path checks](services/camera/verification.md#measured-object-paths)
    passed with 355 camera tests, 13 installed-wheel checks including
    two additional cases, six guarded checks and three queue tests.
    Ruff, links, archive, both Compose variants and the local 0.35.0
    CPU image smoke passed. Updated the [worker guide](../services/camera/README.md#measured-object-paths),
    [private API](api-reference.md#private-camera-visits), design, upgrade,
    readiness, erasure, integration plan and board. A restart can lose
    the uncommitted tail. Synthetic only. No public, Android or live change.

- [x] CAM-21e · Show the connected visit
  Add accessible path playback and decision explanations in the dashboard
  and granted phone view. Keep kiosk and phone access separate. Verify
  old readers, revocation, browser and Android behavior.
  - 2026-12-23 UTC. [Synthetic playback](services/camera/verification.md#connected-visit-playback)
    passed 12 worker, 93 agent and 63 browser tests. [Android](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed 485 tests, assembly and lint with ten warnings. Coverage checked
    20 pages and 186 route references. Updated the [API](api-reference.md#measured-path-playback),
    wire protocol, coverage, owner and service guides, design, readiness,
    integration plan and board. Approximate clip timing, TalkBack and
    hardware need separate checks. No live access, installation or delivery.

- [x] CAM-21f · Rehearse the connected system
  Exercise the same generated visits through zones, optional media,
  sound, scene analysis, HA context and dry-run policy. Package the
  repeatable single-camera start, stop and rollback checks.
  - 2026-12-23 UTC. All four [connected checks](services/camera/verification.md#connected-system-rehearsal)
    passed, including seven replays, erasure and exclusive switchback.
    All 14 generated passes were seen. A shadow timing check reached
    111 ms under concurrent load and passed the unchanged 100 ms limit
    on rerun. The 357 camera tests, six guarded pilot checks, 289 agent
    tests, three queue tests, lint and package checks passed. Added the
    [command](../services/camera/README.md#rehearse-a-connected-visit)
    and [operator checklist](services/camera/operator.md#one-camera-checklist).
    Updated the camera and integration plans, readiness, backlog and
    board. No live access, household gallery, deployment or delivery.

### CAM-22 · Full-resolution head recovery

Read your CAM-22 section in docs/camera-integration.md. Use one
fresh conversation per step. Run the new worker only in isolation.
Live walks and recognition are separate owner decisions.

- [x] CAM-22a · Recover masked crops inside the decoder offline
  Compare against the three existing strategies. Preserve exact masks,
  ownership and freshness across eviction and reset. Check track coverage,
  transfer cost and deadlines without widening timing limits.
  - 2026-12-23 UTC. The [comparison](services/camera/verification.md#full-resolution-head-recovery)
    covered all three tracks with first views on H.264 and HEVC, including
    six additional runs. The pilot selector missed all three in both image
    runs. Passed 361 camera tests, then 16 final kit and alignment tests,
    six guarded matcher checks, three queue tests, lint, packages, both
    Compose checks and isolated CPU image smoke. Updated the camera and
    upgrade guides, verification, readiness, plan, board and backlog.
    Synthetic only. Pilot integration, physical checks and release remain
    separate. No live access, deployment, client change or delivery.

- [x] CAM-22b · Integrate supervised decoder crops
  Use first views in the actual pilot code. Share decoder limits with
  media recovery and verify cleanup, masks, ownership and deadlines.
  Compare H.264 and HEVC with the original selector on generated video.
  - 2026-12-23 UTC. The [supervised comparison](services/camera/verification.md#supervised-decoder-crops)
    covered all three tracks on both codecs without timeouts. The original
    missed all three. Fixed contention with queued stills and clips.
    Passed 373 camera tests across the full run and focused reruns, six
    guarded checks, four connected checks, three queue tests, lint,
    packages, both Compose checks and isolated CPU smoke. Updated the
    [camera guide](../services/camera/README.md#face-selection), upgrade
    notes, private counters, readiness, plan, board and backlog. Synthetic
    only. Full-resolution matching and writes remain CAM-22c. No live
    access, deployment, client change or delivery.

- [x] CAM-22c · Verify the full-resolution recognition path
  Exercise the supervised pilot with the private matcher, synthetic
  gallery and evidence writes. Measure deadlines, later views, erasure,
  competing people and safe recovery under load.
  - 2026-12-23 UTC. Both [panorama checks](services/camera/verification.md#full-resolution-guarded-matching)
    passed. History and stills covered three people on each codec.
    Clip recovery left two anonymous on each. No scan gaps or timeouts
    in 67 measured batches. Passed 113 focused camera tests, six guarded
    checks, four connected checks on rerun, three queue tests, lint and
    packaging. Updated the service guides, verification, readiness,
    [pilot procedure](services/camera/operator.md#history-only-recognition-pilot),
    plan, board and [clip backlog](todo.md#camera-service-follow-ups).
    Synthetic only. Real alignment, recognition and capacity remain
    open. No live access, deployment, client change or delivery.

- [x] CAM-22d · Prepare the front-camera walk test
  Build and verify a bounded video-only timing and crop diagnostic
  on generated inputs. Document start, stop and cleanup. End the
  queue before any real stream, matching or deployment.
  - 2026-12-23 UTC. The [video-only rehearsal](services/camera/verification.md#video-only-walk-rehearsal)
    measured 39.4 ms of a 40 ms delay and covered both tracks on each
    generated panorama. Passed 14 walk, 373 other camera and three queue
    tests, lint, links, packages, both Compose checks and isolated CPU
    image smoke. Updated the [camera guide](../services/camera/README.md#video-only-walk-diagnostic),
    [operator steps](services/camera/operator.md#video-only-walk), upgrade,
    readiness, plan, board and backlog. This closed CAM-22. Physical timing
    is unverified. No live access, real matching, deployment, client
    change or delivery.

### Shared display voice

- [x] Let Selene handle natural conversation and device requests on Kiosk.
  - 2026-12-23 UTC. [Paired conversations](companion-pairing.md#ask-selene-conversations)
    use only the display selection and existing action grants. Passed
    106 isolated agent checks and the [Android checks](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Updated the API reference, board, owner guides, kiosk design and wire
    contract. [Deployed](havencore-project.md#deployment-and-hardware-evidence)
    to the agent, web dashboard, phone and tablet. Checked local vLLM
    with synthetic devices, HTTPS speech, 63 dashboard tests and both
    installed APKs. Updated setup, troubleshooting and provider docs.
    [Mounted checks](havencore-project.md#device-checks) remain open.

## Owner-approved rollout

These are separate decisions outside the automatic queue. Record actual
scope, results and the next decision under [device checks](havencore-project.md#device-checks).
The [camera list](services/camera/runbook.md#first-run) is deployed and
the metadata-only check passed. Leave Frigate recording. No manual
inventory is needed for discovery. Live images and location edits are
outside that check.

### Coral load check

Schedule separately with the owner. The [four-case USB command](../services/camera/README.md#compare-simultaneous-motion)
measures the CAM-26 baseline with concurrent Clear replay. For the
new architecture, measure live detection alongside packet writes
and track background drain separately. In either case run once with
the pinned worker and models. Keep the generated walk,
two competing CPU tasks and CPU Clear fixed. Check one and three
cameras on CPU and warm USB. Stop if the delegate fails. Compare
actual calls, missed passes, slowest confirmation and wait with
sample counts, overwrites, gaps, CPU cost, Clear rate and lag.
Record aggregate results on the [board](havencore-project.md#device-checks)
apart from the [simulation](services/camera/verification.md#simultaneous-camera-activity).
No automatic reruns, live inputs, ownership change or rollout.

### Camera rollout

The [earlier trials](camera-steps-13-16.md#temporary-trials) and
[offline rehearsal](services/camera/verification.md#video-only-walk-rehearsal)
are complete. The [front-camera check](services/camera/verification.md#front-camera-walk)
stopped on a main stream format change before the walk cue.
The [one-login rehearsal](services/camera/verification.md#one-login-front-walk)
checked late codec parameters, paired startup, a single cue and cleanup
on synthetic inputs. The [physical run](services/camera/verification.md#live-one-login-walk)
then covered both passes with a stationary vehicle. All 19 relative
timing attempts timed out. The [launcher](services/camera/operator.md#one-login-for-the-front-camera)
now supports a separate [Fluent tracking check](services/camera/verification.md#fluent-tracking-check)
on one feed. Only paired mode tests relative timing.
Paired head crops require independent timing review on both feeds and separate
approval. Review physical results before a new conversation and decision
on a history-only recognition pilot. Keep learning and alerts separate.

**Two-pass plan, 2026-12-23 UTC.** The [new milestones](camera-integration.md#milestones)
allow details to arrive later in the same report. Test buffered Clear
replay before continuous decoding. The [packet check](services/camera/verification.md#delayed-replay-check),
14 ring, mask and buffer tests and three queue tests passed. Simulated
all 19 handoffs through an empty queue. Updated the plan, design,
verification, board, docs index and backlog. Coding starts at CAM-23a.
No runtime change, new live test or deployment.

**Stream review, 2026-12-23 UTC.** The [generated comparison](services/camera/verification.md#front-stream-comparison)
reproduced timing timeouts and reduced coverage with competing motion.
Prioritize Fluent tracking, then test [one Clear decode](services/camera/design.md#choosing-a-stream-for-the-front-camera)
offline for per-person detail. Passed 54 focused camera and three queue
tests, lint and package checks. Updated the service and integration
guides, readiness, board and [backlog](todo.md#camera-service-follow-ups).
Physical timing, sustained capacity and cancellation warnings remain
open. No runtime change, live access, matching or deployment.

**Walk simplification, 2026-12-23 UTC.** Passed 395 camera tests across
runs, three queue tests, lint, packaging, both Compose checks and isolated
CPU smoke. Updated the camera and operator guides, verification, readiness,
upgrade notes, board and backlog. No live access or deployment in this
change. The cause of the physical reset remains unknown.

For the full processing release use the [operator appendix](services/camera/operator.md)
and [release criteria](services/camera/verification.md#release-and-recovery).
Agree on the private read-only review first. Obtain separate approval for
backup and restore work, deployment, device changes or any trial.
Stop and roll back on privacy failures, wrong identities, missed critical
events or unstable resource use.

| Stage | Scope after explicit authorization |
|---|---|
| CAM-15 full service release | Complete the [private inventory](services/camera/preflight.md) of actual sources, rules and subscribers. Verify backups, deletions and isolated restore. Deploy server and dashboard first with new processing off. Check [phone and display](../../havencore-companion-app/docs/mobile-design.md#camera-release-checks) separately. |
| CAM-16 comparison | Check Fluent tracking alone, including competing motion. Separately compare buffered Clear coverage and lag in isolation. Keep legacy authoritative. No new learning, retained media, settings writes or alerts. Check HA and kiosk continuity. |
| CAM-17 calibration | Verify visit boundaries, masks and Clear crop ownership. Compare day and infrared, distance and pose, useful reviews per 100 visits, missed subjects, wrong names and competing voice workloads. Review settings changes and any [Coral trial](camera-integration.md#when-to-try-the-coral) separately. |
| CAM-18 pilot | Switch one chosen camera to history first. Verify one producer, emergency stop and switchback. Keep other cameras unchanged. |
| CAM-19 features | Enable review, clips, audio, scene analysis and notifications individually. Check authorized phone and display behavior separately. |
| CAM-20 stability | Monitor memory, coverage, latency, storage and recovery for 72 hours. Review the scorecard and [multi-camera requirements](camera-integration.md#from-rehearsal-to-daily-use) before expanding. Retire legacy only after subscriber and rollback checks. |
