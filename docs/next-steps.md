# HavenCore next steps

## Workflow

This is the active queue for both checkouts. `next` works here. `fresh next`
opens one new chat. Run `python3 scripts/next-step.py` from the server or
`haven-next --show` from either checkout. Read this workflow and the
generated item. Use linked sections as needed. The [shared board](havencore-project.md)
keeps history, decisions and device results. Skip its completed lists.

**Starting point.** HC-38 is deployed. CAM-01a through CAM-12d passed
[isolated verification](services/camera/verification.md#isolated-release-rehearsal).
The existing face service still owns capture and alerts follow existing
routines. The new single-host service supports replay and shadow mode
with dry-run delivery. The mirror compares bursts without identifying
people. The USB Coral ran on generated images. Keep CPU fallback and
Glimmer for selected scenes. The goal is fewer needless reviews without
missing visitors or guessing names from poor views.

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

Start with the [release rehearsal](services/camera/verification.md#isolated-release-rehearsal)
and [camera package](../services/camera/README.md).

- [ ] **CAM-13a — Audit the production path.**
  Server and Android. Trace capture through tracking, recognition, visits,
  evidence, rules and clients. Document each real entry point, stub,
  missing connection and test in a readiness report. Link it here and
  adjust the remaining queue from evidence.
- [ ] **CAM-13b — Review the owner experience.**
  Both. Walk through setup, zones, activity, review, health and rule
  simulation in narrow and wide synthetic renders. Check keyboard and
  large text. Compare with the [owner goals](camera-plan.md#everyday-use).
  Record prioritized fixes and reproducible checks.
- [ ] **CAM-13c — Prepare a private preflight inventory.**
  Server. Map configured sources, HA events, MQTT consumers, owner rules,
  grants, masks and backup dependencies. Build a redacted checklist or
  report using fixtures. Flag missing data, duplicate owners and restore
  gaps. Leave actual inventory to the owner-approved preflight.

### CAM-14 · Production integration

Use the [design](services/camera/design.md) and [scorecard](services/camera/verification.md#scorecard).
Keep new behavior off by default.

- [ ] **CAM-14a — Connect a stream source to the supervisor.**
  Server. Bind main and preview streams by private reference. Test local
  generated RTSP, reconnects, timing, stale inputs, masks, credential
  redaction and per-camera stop. Preserve replay and the legacy mirror.
- [ ] **CAM-14b — Package the Coral runtime and CPU fallback.**
  Server. Pin runtime and model versions. Add optional scoped USB access
  for the worker. Check the rendered container setup, simulated loss,
  re-enumeration and fair reduced-rate CPU recovery without a device.
- [ ] **CAM-14c — Follow a person through a visit.**
  Server. Wire buffered video, detection, tracking, zones and HA events to
  the visit writer. Verify a stalled peer, arrival, crossing, departure
  and duplicate triggers with generated streams and isolated history.
- [ ] **CAM-14d — Resolve a face from the best view.**
  Server. Connect selected masked crops to the face service and review
  rules. Test a distant person, a turned resident, a later clear view and
  two people crossing. No unusable face in review, identity transfer or
  automatic learning. Preserve passive shadow behavior.
- [ ] **CAM-14e — Connect private evidence and visit playback.**
  Both. Exercise masked stills and silent clips from opt-in retention
  through dashboard and paired reads. Check expiry, deletion, revocation,
  quotas and gaps with generated media. Keep recording off by default.
- [ ] **CAM-14f — Enforce one producer per camera.**
  Server. Implement explicit pilot ownership and safe switchback.
  Test a competing worker, restart, stale revision and queued work.
  Verify a single capture, review and delivery path with fake recipients.
  Preserve pauses, masks, deletions and grants.
- [ ] **CAM-14g — Connect optional sound and local scene analysis.**
  Server. Route consented sound events and selected scenes through visit
  updates. Test a knock, a silent approach, conflicting clocks, disabled
  audio, a busy model and timeouts. Retain no raw audio. Bound GPU work.
- [ ] **CAM-14h — Connect policies to delivery.**
  Both. Trace an authorized visit through rule simulation, activation,
  quiet hours and deduplicated delivery. Use fake recipients and simulated
  clients. Verify private phone pickup, public display limits, revocation
  and no sends from replay or shadow.
- [ ] **CAM-14i — Close the priority usability gaps.**
  Both. Resolve the CAM-13b findings for the pilot. Split substantial
  fixes into individual queue items. Verify rendered setup, visit detail,
  review explanations and rule previews on desktop and phone. Check
  empty, offline and denied states with synthetic data.

### CAM-15 · Release preparation

Follow [release and recovery](services/camera/verification.md#release-and-recovery).
Use disposable environments only.

- [ ] **CAM-15a — Rehearse the pinned release.**
  Both. Build the actual candidate artifacts. Test migration, restore,
  old clients and rollback with synthetic data. Check the server upgrade
  leaves new processing off. Recheck the Android timeout and record
  memory, test coverage and outstanding risks.
- [ ] **CAM-15b — Prepare the operator handoff.**
  Both. Document the approved-scope checklist, backup and restore checks,
  startup order, stop controls and rollback. Verify commands in isolation.
  Link the runbook and remaining gates from the board. End the coding
  run with a readiness summary and the first owner decision.

## Owner-approved rollout

These are separate decisions outside the automatic queue. Record actual
scope, results and the next decision under [device checks](havencore-project.md#device-checks).
Follow the [rollout procedure](services/camera/verification.md#release-and-recovery).
Stop and roll back on privacy failures, wrong identities, missed critical
events or unstable resource use.

| Stage | Scope after explicit authorization |
|---|---|
| CAM-15 release | Inventory actual sources, rules and subscribers. Verify backups, deletions and restore. Deploy server and dashboard first with new processing off. |
| CAM-16 comparison | Shadow one chosen camera with isolated metadata. Keep legacy authoritative. No new learning, retained media, settings writes or alerts. Check HA and kiosk continuity. |
| CAM-17 calibration | Compare day and infrared, distance and pose, useful reviews per 100 visits, missed visitors and wrong names. Test USB recovery and competing voice workloads. Review settings changes separately. |
| CAM-18 pilot | Switch one chosen camera to history first. Verify one producer, emergency stop and switchback. Keep other cameras unchanged. |
| CAM-19 features | Enable review, clips, audio, scene analysis and notifications individually. Check authorized phone and display behavior separately. |
| CAM-20 stability | Monitor memory, coverage, latency, storage and recovery for 72 hours. Review the scorecard before expanding. Retire legacy only after subscriber and rollback checks. |
