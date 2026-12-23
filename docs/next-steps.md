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

**Starting point.** HC-38 is deployed. CAM-01a through CAM-12d passed
[isolated verification](services/camera/verification.md#isolated-release-rehearsal).
The existing face service still owns capture and alerts follow existing
routines. The camera service supports replay, shadow and a separate
[isolated pilot](services/camera/verification.md#single-camera-ownership).
Keep the agent's alert map empty outside isolated tests. The updated agent
[requires production authority](services/camera/readiness.md#delivery-boundary).
The mirror compares bursts without identifying people. The USB Coral
ran on generated images. Keep CPU fallback and Glimmer for selected
scenes. The goal is fewer needless reviews without missing visitors or
guessing names from poor views.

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

### CAM-13 · Production readiness

Start with the [audit](services/camera/readiness.md).

- [x] **CAM-13a — Audit the production path.**
  Server and Android. Trace capture through tracking, recognition, visits,
  evidence, rules and clients. Document each real entry point, stub,
  missing connection and test in a readiness report. Link it here and
  adjust the remaining queue from evidence.
  - 2026-12-22 UTC. [Report and checks](services/camera/readiness.md)
    cover 252 camera, 245 face, 406 agent, 46 dashboard and 144 Android
    tests. Reproduced shadow delivery with fake recipients and a dwell
    preview mismatch. Updated the queue, [plan](camera-plan.md), [board](havencore-project.md),
    [package](../services/camera/README.md), [design](services/camera/design.md),
    [owner guide](companion-pairing.md#camera-alerts), [verification](services/camera/verification.md#isolated-release-rehearsal)
    and [Android roadmap](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Synthetic checks only. No runtime, API, deployment or device changes.
- [x] **CAM-13b — Review the owner experience.**
  Both. Walk through setup, zones, activity, review, health and rule
  simulation in narrow and wide synthetic renders. Check keyboard and
  large text. Compare with the [owner goals](camera-plan.md#everyday-use).
  Check whether shadow limits, legacy reviews and simulated outcomes are
  clear. Record prioritized fixes and reproducible checks.
  - 2026-12-22 UTC. [Walkthrough and checks](services/camera/owner-review.md)
    cover 45 dashboard captures, 46 Chromium tests, 111 focused Android
    tests, debug assembly, lint (11 warnings) and mobile coverage.
    Linked the [plan](camera-plan.md), [audit](services/camera/readiness.md),
    [verification](services/camera/verification.md) and [board](havencore-project.md).
    Clarified [setup](../services/camera/README.md#dashboard-camera-setup),
    [owner](companion-pairing.md#phone-camera-setup) and [phone guidance](../../havencore-companion-app/docs/mobile-design.md#camera-setup).
    The last [full Android run](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed 457/459 including the updated camera retry check. Visit
    revocation and wall mode passed separately. Recheck in CAM-15a.
    Synthetic only. Physical accessibility and rollout remain open.
    No UI or API changes.
- [x] **CAM-13c — Prepare a private preflight inventory.**
  Server. Map configured sources, HA events, MQTT consumers, owner rules,
  grants, masks and backup dependencies. Include manual triggers, other
  snapshot users, HLS, policy pins and deletion records. Build a redacted
  fixture report. Flag missing data, duplicate owners and restore gaps.
  Leave actual inventory to the owner-approved preflight.
  - 2026-12-22 UTC. [Offline checker and guide](services/camera/preflight.md)
    verified in 263 isolated camera tests including 11 preflight cases.
    The source archive reproduced the [redacted fixture](../services/camera/fixtures/preflight-report.json).
    Ruff, queue tests and links passed. Updated the [package](../services/camera/README.md),
    [audit](services/camera/readiness.md), [design](services/camera/design.md),
    [release checks](services/camera/verification.md#release-and-recovery)
    and [board](havencore-project.md). Synthetic only. Actual coverage,
    ownership and restore remain unverified. No deployment or alerts.
- [x] **CAM-13d — Block delivery from shadow and replay.**
  Server. Reproduce the [five producer cases](services/camera/readiness.md#delivery-boundary).
  Require explicit production authority tied to the source visit. Fail
  closed on old or absent mode, pause, replacement and restart. With
  armed test policies verify zero hints, phone or display items and
  previews, including queued digests. Keep positive tests isolated.
  - 2026-12-22 UTC. Reproduced all five cases. [1,158 isolated agent tests](services/camera/verification.md#shadow-and-replay-isolation)
    passed including 84 alert checks. No shadow or replay delivery.
    Queue, coverage and links passed. Ruff found no new issues (75
    existing in `engine.py`). Updated the [audit](services/camera/readiness.md#delivery-boundary),
    [design](services/camera/design.md#deliver-camera-alerts), [API](api-reference.md#private-camera-visits),
    [package](../services/camera/README.md), [owner guide](companion-pairing.md#camera-alerts),
    [walkthrough](services/camera/owner-review.md), [preflight](services/camera/preflight.md),
    [plan](camera-plan.md) and [board](havencore-project.md). Only a
    test double grants production authority. No rollout or live alerts.

### CAM-14 · Production integration

See the [audit](services/camera/readiness.md#delivery-boundary) and
[generated visit](services/camera/verification.md#generated-rtsp-visit).
Keep new behavior off by default.

- [x] **CAM-14a — Connect a stream source to the supervisor.**
  Both. Bind private main and preview references and timing to the existing
  reader. Separate stream access from HA status. Update setup probes and
  clients. Check isolated networking, generated RTSP, reconnects, stale
  inputs, masks, redaction and local stop. Preserve replay and the mirror.
  - 2026-12-22 UTC. [Isolated checks](services/camera/verification.md#private-rtsp-shadow-inputs)
    passed for the 0.24.0 wheel on a cached runtime, generated RTSP,
    replay and mirror rollback, 268 camera, 127 agent, 47 dashboard
    and 460 Android tests. Updated [setup](../services/camera/README.md#private-rtsp-inputs),
    [API](api-reference.md#dashboard-camera-setup), [owner guide](companion-pairing.md#phone-camera-setup),
    design, audit, board and [phone docs](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Shadow only. No device trial, live access, deployment or alerts.
- [x] **CAM-14b — Package the Coral runtime and CPU fallback.**
  Server. Package the pinned interpreter, delegate and model checks.
  Add optional scoped USB access. Check the image, simulated loss,
  re-enumeration and fair reduced-rate CPU recovery without a device.
  - 2026-12-22 UTC. Both 0.25.0 images, source and wheel, scoped
    Compose renders, udev syntax, generated RTSP and 270 isolated
    camera tests passed. Ruff, links and the three queue tests passed.
    [Device-free recovery](services/camera/verification.md#coral-image-and-fallback)
    gave all three cameras equal ONNX coverage. Updated [setup](../services/camera/README.md#coral-image-and-device-free-check),
    [upgrade guide](../services/camera/EXTENDING.md#upgrade-or-revert),
    design, audit, plan and board. Review legacy Python and archive terms
    before rollout. Physical USB remains untested. No deployment or alerts.
- [x] **CAM-14c — Follow a person through a visit.**
  Server. Exercise the existing scanner, tracker, spatial facts and HA
  writer on [generated RTSP](services/camera/verification.md#private-rtsp-shadow-inputs).
  Verify buffered timing, arrival, crossing, departure and duplicate
  triggers in isolated history. Distinguish missing scans from a stalled
  reader and keep its peer running.
  - 2026-12-22 UTC. The [generated walk and stall](services/camera/verification.md#generated-rtsp-visit)
    passed from source and wheel. All 274 camera tests, both 0.26.0
    builds, Compose checks and isolated agent RTSP smoke passed.
    Ruff, local links and three queue tests passed.
    Updated [reader behavior](../services/camera/README.md#generated-rtsp-visit),
    [private API](api-reference.md#private-camera-visits), upgrade guide,
    design, audit, plan and board. Shadow only. No physical calibration,
    deployment, hardware access or alerts.
- [x] **CAM-14c2 — Bound stored visit history.**
  Server. Media sweeps leave metadata and the outbox untouched. Add safe
  limits and recovery for visits, links, edits and change cursors. Test a
  long synthetic run, expired cursors and restore without resurrecting
  erased facts, losing deletion records or replaying stale alerts.
  - 2026-12-22 UTC. [Ten-day simulation and isolated restore](services/camera/verification.md#bounded-visit-history)
    passed with 288 packaged camera tests, 85 agent alert tests, Compose,
    Ruff, links and three queue tests. Updated [limits and recovery](../services/camera/README.md#bound-visit-history),
    [private API](api-reference.md#private-camera-visits), upgrade guide,
    design, preflight, audit, plan and board. Off by default. Keep a
    current erasure checkpoint separately. No rollout or live alerts.
- [x] **CAM-14d — Resolve a face from the best view.**
  Server. Connect calibrated masked crops to the read-only matcher over
  a private boundary. Record decisions on the exact segment with model
  and gallery revisions. Test distance, turns, late clarity, two people
  crossing and stale results. No learning, identity transfer or shadow writes
  of face decisions.
  - 2026-12-22 UTC. [Generated replay and checks](services/camera/verification.md#private-face-replay)
    passed 296 camera cases across two runs, 249 face tests, Compose,
    private reference comparison, links and three queue tests. Ruff
    found one existing broad catch in face startup. Updated [replay](../services/camera/README.md#private-face-replay),
    [matcher](services/face-recognition/README.md#private-track-matcher),
    service guides, API, design, audit, plan and board. Synthetic face
    inference and vector hits only. No shadow recognition or rollout.
- [x] **CAM-14e — Connect private evidence and visit playback.**
  Both. Connect masked recovery to opt-in still and silent clip writes.
  Start with [private face replay](../services/camera/README.md#private-face-replay).
  Bind exact decision and member IDs and honor [visit expiry](../services/camera/README.md#bound-visit-history).
  Use the existing dashboard and paired reads. Test gaps, quotas, expiry,
  deletion, mask changes and revocation with generated media. Keep
  recording off by default.
  - 2026-12-22 UTC. [Synthetic playback](services/camera/verification.md#private-evidence-and-playback)
    passed 301 camera tests across runs, 30 agent, three dashboard and
    463 Android tests. Checked the wheel, Compose, grants, playback,
    coverage, links and three queue tests. Updated [recording](../services/camera/README.md#record-replay-evidence),
    API, pairing, design, audit, plan, board and [phone guides](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Simulated Android controls only. No device decoding or rollout.
- [x] **CAM-14e2 — Connect visit decisions to owner review.**
  Both. Reuse review authority and correction flows. Require
  [available evidence](../services/camera/README.md#record-replay-evidence)
  and at most one useful unmatched review per track. Test poor views,
  later identification, wrong names, dismissal, revocation and
  deletion across linked history, derivatives and [restore](../services/camera/README.md#recover-a-history-backup).
  No auto-learning.
  - 2026-12-22 UTC. [Isolated review and restore](services/camera/verification.md#visit-owner-review)
    passed with the packaged replay, correction, revocation and erasure.
    Passed 309 camera, 1,161 agent, 250 face, 48 dashboard and 467 Android
    tests plus builds, lint, Compose, coverage, links and three queue
    tests. Updated service guides,
    design, audit, plan, pairing, board, [API](api-reference.md#visit-face-review)
    and [Android docs](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff).
    Existing profiles only. Off by default. No hardware or rollout.
- [x] **CAM-14f — Enforce one producer per camera.**
  Server. Bind delivery to explicit pilot ownership and safe switchback.
  Gate the [matcher and evidence](services/camera/verification.md#private-evidence-and-playback)
  behind the same ownership check. Keep shadow free of face decisions.
  Fence MQTT and manual triggers as well as the supervisor. Test a
  competing worker, restart, stale revision and queued work.
  Verify one capture, [review and erasure](../services/camera/README.md#review-generated-visits)
  and delivery path with fake recipients.
  Preserve pauses, masks, deletions and grants.
  - 2026-12-22 UTC. [Isolated ownership and switchback](services/camera/verification.md#single-camera-ownership)
    passed with one generated visit, guarded triggers, correction, erasure
    and fake phone and room delivery. Passed 316 camera, 253 face and
    116 agent checks including two temporary delivery cases. Built the
    wheel, source and API reference. Checked Compose, Ruff, links and
    three queue tests. Existing face warnings remain. Updated the
    [pilot](../services/camera/README.md#single-camera-pilot), [guard](services/face-recognition/README.md#pilot-ownership),
    private API, upgrade, preflight, plan, design, audit, walkthrough
    and board. One Linux host and exact mapping. Off by default.
    No rollout, device access or real delivery.
- [x] **CAM-14g — Connect optional sound.**
  Server. Bind a consented private source to the local audio reader.
  Extend the [single-camera pilot](../services/camera/README.md#single-camera-pilot)
  under the same [ownership checks](services/camera/verification.md#single-camera-ownership).
  Check timing uncertainty, recovery, a knock, a silent approach, shared
  sounds, conflicting clocks, opt-out and queued work. Retain no raw audio.
  - 2026-12-22 UTC. [Generated checks](services/camera/verification.md#pilot-sound)
    passed with reconnect, queued withdrawal and silent clip fragments.
    Passed 324 camera, 191 agent and three queue tests. Checked packaging,
    API and settings references, Compose, Ruff, replay and links. Updated
    [setup](../services/camera/README.md#pilot-sound), upgrade, preflight,
    plan, design, audit, private API and board. Sound defaults off.
    Only 17 of 24 synthetic offsets triggered. No rollout or hardware trial.
- [x] **CAM-14g2 — Connect selected scenes to visits.**
  Server. Schedule the existing bounded Glimmer queue on opted-in evidence.
  Recheck grants and revisions, expire derivatives and preserve factual
  results when busy, timed out or missing clips. Test movement and parcel
  analysis with synthetic baselines. Never infer identity from a scene.
  Account for [fragmented pilot clips](services/camera/verification.md#pilot-sound)
  and withhold sighting links across independent clocks.
  - 2026-12-22 UTC. [Synthetic checks](services/camera/verification.md#selected-visit-analysis)
    passed for the explicit phone read, cached hints, withdrawal, expiry,
    queue pressure, independent clocks, fragments and doorstep comparisons.
    Passed 511 agent and three queue tests, encoder, Compose, links and
    mobile coverage. No new Ruff findings. The agent entry point and
    session pool retain 73. Updated [setup](../services/camera/README.md#selected-visit-analysis),
    [API](api-reference.md#private-visit-analysis), pairing, design, plan,
    audit, preflight, board and companion wire and handoff notes. Off by
    default. Model stub only. No Android UI, deployment or device trial.
- [x] **CAM-14h — Connect policies to delivery.**
  Both. Resolve the [preview mismatch](services/camera/readiness.md#what-a-preview-proves).
  Test zones, dwell, mode and identity against generated facts. Verify
  activation, quiet hours, deduplication, fake phone pickup, public display
  limits, revocation, switchback and zero sends from replay or shadow.
  Include degraded [pilot sound](services/camera/verification.md#pilot-sound)
  when checking the agent's requirement for healthy sources.
  - 2026-12-22 UTC. [Generated pilot checks](services/camera/verification.md#policy-activation)
    passed with the checkout and wheel, including delayed identity,
    degraded sound and switchback. 325 camera, 1,217 isolated agent,
    48 Chromium and 468 [Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed. The wall stop test needed a rerun. Builds, lint, Compose,
    Ruff, links and coverage passed. Updated [setup](../services/camera/README.md#policy-verification),
    [API](api-reference.md#camera-rules-and-recipients), pairing, design,
    plan, audit, preflight, board and companion guides. Old policies
    need review. Delivery remains off. No rollout, devices or real alerts.
- [x] **CAM-14i — Close the priority usability gaps.**
  Both. Apply the [owner review](services/camera/owner-review.md#priority-fixes).
  Preserve [verified rule previews](services/camera/verification.md#policy-activation)
  and the distinction between configured inputs and recorded decisions.
  Show source, pause scope, coverage gaps, review eligibility and
  simulated versus recorded outcomes. Verify setup, visits, health,
  review and rule previews including empty, offline and denied states.
  - 2026-12-22 UTC. [Owner checks](services/camera/owner-review.md#camera-controls-and-visit-decisions)
    passed with 52 Chromium tests, 63 captures and 128 camera tests on
    simulated Android. All 476 [Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed on repeat after wall and speaker failures. Builds, lint,
    coverage, links and queue tests passed. Updated [owner guide](companion-pairing.md#visit-history-and-evidence-cam-08a),
    [API](api-reference.md#camera-alert-pickup), setup, plan, audit,
    board and phone guides. Only the phone can match an inbox outcome
    to a visit. No activation, deployment, devices or real alerts.
- [x] **CAM-14i2 — Keep camera controls readable at large text.**
  Both. Start from the [current controls](services/camera/owner-review.md#camera-controls-and-visit-decisions)
  and repeat the [render checks](services/camera/owner-review.md#repeat-the-review).
  Fix tab overlap, vertex precision, times, crop labels and review text.
  Keep phone destinations identifiable. Test individual controls,
  keyboard focus and reflow in narrow and wide layouts.
  - 2026-12-22 UTC. [Control checks](services/camera/owner-review.md#large-text-and-keyboard-focus)
    passed with 56 Chromium tests and 96 renders at 320 and 1366 px.
    All 131 camera tests and the full 479-test [Android suite](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed after two Gradle disconnects. Builds, lint, coverage, links
    and queue tests passed. Updated the [owner guide](companion-pairing.md#phone-camera-setup),
    walkthrough, board, phone design and coverage. No API changes,
    deployment, device, screen reader or real notification tests.

### CAM-15 · Release preparation

Follow [release and recovery](services/camera/verification.md#release-and-recovery).
Use disposable environments only.

- [x] **CAM-15a — Rehearse the pinned release.**
  Both. Build candidates. Test migration, restore, old clients and
  rollback. Verify new processing stays off. Recheck the [optional Coral image](../services/camera/README.md#coral-image-and-device-free-check)
  and its runtime terms without USB. Recheck [Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
  for speaker timeout, wall mode and visit revocation. Record memory,
  coverage and risks.
  - 2026-12-22 UTC. [Pins, recovery, coverage and memory](services/camera/verification.md#pinned-release-rehearsal)
    cover both prior readers, disabled defaults and device-free Coral.
    Passed 325 camera, 1,217 agent, 253 face, 56 dashboard and 480
    Android tests after the [wall listener fix](../../havencore-companion-app/docs/wake-word.md).
    Updated the [image checks](../services/camera/README.md#rehearse-an-upgrade-and-rollback),
    [board](havencore-project.md#current-project), [plan](camera-plan.md),
    [owner review](services/camera/owner-review.md#large-text-and-keyboard-focus)
    and Android roadmap. Check slower CPU runs, [decoder shutdown](todo.md#camera-service-follow-ups)
    and intermittent Android timeouts. Synthetic only. No rollout.
- [x] **CAM-15b — Prepare the operator handoff.**
  Both. Document the approved-scope [checklist](services/camera/preflight.md),
  backup and restore checks, startup order, stop controls and rollback.
  Use the [rehearsal pins and limits](services/camera/verification.md#pinned-release-rehearsal).
  Verify commands in isolation.
  Link the runbook and remaining gates from the board. End the coding
  run with a readiness summary and the first owner decision.
  - 2026-12-22 UTC. Added the [runbook](services/camera/runbook.md)
    and [phone and kiosk checks](../../havencore-companion-app/docs/mobile-design.md#camera-release-checks).
    Updated the board, plan, service README, preflight and rollout gates.
    [Isolated checks](services/camera/verification.md#operator-command-checks)
    passed 36 camera tests, Compose startup and stop, PostgreSQL restore,
    shadow rollback and guarded publication checks. All 153 focused
    [Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed on repeat after a speaker timeout. Links, queue tests and
    mobile coverage passed. No live access, deployment, installation or
    real alerts. Await the owner's decision on read-only inventory.

### Dashboard first run

- [x] **Discover Home Assistant cameras on the Web UI.**
  - 2026-12-23 UTC. Added [All cameras](services/camera/runbook.md#first-run),
    individual still controls and location editing without a worker.
    [Isolated checks](services/camera/verification.md#dashboard-first-run)
    passed 1,223 agent tests, 59 dashboard tests, the production build,
    nginx syntax, links, three queue tests and
    [mobile coverage](../../havencore-companion-app/docs/mobile-coverage.md)
    for 20 pages and 184 route references. Updated API and wire notes,
    owner and service guides, board, [operator appendix](services/camera/operator.md)
    and the future [recording plan](camera-plan.md#continuous-recording-plan).
    Synthetic only. No deployment, live inventory, device access or alerts.
  - **Separate live release, 2026-12-23 UTC.** Deployed `46bedfe` and
    verified [discovery and recovery](services/camera/verification.md#live-dashboard-release).
    Updated the [quick start](services/camera/runbook.md), [board](havencore-project.md#deployment-and-hardware-evidence)
    and rollout status. Live metadata only. Stills and the new processor
    remain off. The agent camera alert map is empty. No Android install
    or physical device trial.

## Owner-approved rollout

These are separate decisions outside the automatic queue. Record actual
scope, results and the next decision under [device checks](havencore-project.md#device-checks).
The [camera list](services/camera/runbook.md#first-run) is deployed and
the metadata-only check passed. Leave Frigate recording. No manual
inventory is needed for discovery. Live images and location edits are
outside that check.

**CAM-16 limited trial, 2026-12-23 UTC.** The owner separately authorized
the metadata review, one temporary comparison and review of its two
existing test stills. [Stopped and restored](services/camera/verification.md#temporary-camera-comparison)
after missed tracks. Hold expansion. The [phone build](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
passed assembly and lint, 150 uncached focused tests, package verification
and in-place installation. No tablet update. Recorded [device checks](havencore-project.md#device-checks)
and [diagnostic work](todo.md#camera-service-follow-ups).
The full CAM-15 release and CAM-16 acceptance remain open.

**CAM-16 direct video, 2026-12-23 UTC.** Implemented opt-in
[local motion and bounded rewind](../services/camera/README.md#local-motion-trial).
One separately approved camera confirmed both walks in a temporary CPU
trial. Stopped and removed the trial. The production path stays unchanged.
The [verification record](services/camera/verification.md#direct-motion-trial)
separates the live result, 183 targeted tests across runs, the local
0.34.0 build and isolated smoke test. Alternating close views and segment
summaries were added after the live run. Updated the camera plan, design,
quick start, upgrade notes, [device checks](havencore-project.md#device-checks)
and [follow-ups](todo.md#camera-service-follow-ups). Test competing movement
and stream alignment before face selection. No paired contract change.

For the full processing release use the [operator appendix](services/camera/operator.md)
and [release criteria](services/camera/verification.md#release-and-recovery).
Agree on the private read-only review first. Obtain separate approval for
backup and restore work, deployment, device changes or any trial.
Stop and roll back on privacy failures, wrong identities, missed critical
events or unstable resource use.

| Stage | Scope after explicit authorization |
|---|---|
| CAM-15 full service release | Complete the [private inventory](services/camera/preflight.md) of actual sources, rules and subscribers. Verify backups, deletions and isolated restore. Deploy server and dashboard first with new processing off. Check [phone and display](../../havencore-companion-app/docs/mobile-design.md#camera-release-checks) separately. |
| CAM-16 comparison | Shadow one chosen camera with isolated metadata. Keep legacy authoritative. No new learning, retained media, settings writes or alerts. Check HA and kiosk continuity. |
| CAM-17 calibration | Compare day and infrared, distance and pose, useful reviews per 100 visits, missed visitors and wrong names. Test USB recovery and competing voice workloads. Review settings changes separately. |
| CAM-18 pilot | Switch one chosen camera to history first. Verify one producer, emergency stop and switchback. Keep other cameras unchanged. |
| CAM-19 features | Enable review, clips, audio, scene analysis and notifications individually. Check authorized phone and display behavior separately. |
| CAM-20 stability | Monitor memory, coverage, latency, storage and recovery for 72 hours. Review the scorecard before expanding. Retire legacy only after subscriber and rollback checks. |
