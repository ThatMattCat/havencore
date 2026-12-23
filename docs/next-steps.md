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

**Starting point.** See the [integration plan](camera-integration.md).
The existing recorder, HA face capture and routines remain authoritative.
The 0.35.4 CPU worker is built locally and off. The latest front walk
confirmed both passes but returned no timing estimate. The temporary
reader is gone. Face matching was off.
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
    readiness, plan, board and backlog. Coding ends here. Physical timing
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

The [earlier trials](camera-steps-13-16.md#temporary-trials) and
[offline rehearsal](services/camera/verification.md#video-only-walk-rehearsal)
are complete. The [front-camera check](services/camera/verification.md#front-camera-walk)
stopped on a main stream format change before the walk cue.
The [one-login rehearsal](services/camera/verification.md#one-login-front-walk)
checked late codec parameters, paired startup, a single cue and cleanup
on synthetic inputs. The [physical run](services/camera/verification.md#live-one-login-walk)
then covered both passes with a stationary vehicle. All 19 relative
timing attempts timed out. The [timed walk](services/camera/operator.md#one-login-for-the-front-camera)
tests both streams. Tracking alone does not require it.
Paired head crops require independent timing review on both feeds and separate
approval. Review physical results before a new conversation and decision
on a history-only recognition pilot. Keep learning and alerts separate.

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
| CAM-16 comparison | Shadow one chosen camera with isolated metadata. Keep legacy authoritative. No new learning, retained media, settings writes or alerts. Check HA and kiosk continuity. |
| CAM-17 calibration | Compare day and infrared, distance and pose, useful reviews per 100 visits, missed visitors and wrong names. Test USB recovery and competing voice workloads. Review settings changes separately. |
| CAM-18 pilot | Switch one chosen camera to history first. Verify one producer, emergency stop and switchback. Keep other cameras unchanged. |
| CAM-19 features | Enable review, clips, audio, scene analysis and notifications individually. Check authorized phone and display behavior separately. |
| CAM-20 stability | Monitor memory, coverage, latency, storage and recovery for 72 hours. Review the scorecard before expanding. Retire legacy only after subscriber and rollback checks. |
