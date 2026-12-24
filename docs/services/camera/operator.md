# Camera processing and recovery

For the dashboard alone use [First run](runbook.md#first-run).
This appendix covers the full CAM-15 release and later trials. Keep
the current recorder and legacy paths in place until a separately approved
change. See [rollout decisions](../../next-steps.md#owner-approved-rollout).

[Emergency stop](#stop-controls) · [Recovery](#backup-and-restore) ·
[One camera](#one-camera-checklist) · [Startup](#startup-order) · [Rollback](#rollback-and-switchback) ·
[Disposable checks](#disposable-command-checks)

## One camera checklist

For one reusable sample, follow [Private front capture](#private-front-capture).
The older video-only walk below retains no media.

1. **Check a real event.** Use the owner's live camera or footage from it.
   Compare each observed pass with what HavenCore detected. Report missed
   subjects, gaps and any part of the event that could not be checked.
2. **Start within scope.** The [video-only walk](#video-only-walk)
   needs only a temporary reader. Keep Frigate, legacy capture and routines
   in place. Compare moving subjects alongside traffic. For paired
   checks also review geometry, time offset, uncertainty and any crop
   deadlines. Leave matching, retained media and delivery off.
   A later history pilot needs its own
   approval and [startup checks](#startup-order). Fence aliases, drain
   earlier producers, start the guard first and verify one fresh writer,
   the pinned revision, no legacy permission and no delivery authority.
3. **Stop at the limit or on a failure.** Remove the temporary reader
   and verify existing services still work. For a pilot use the
   [stop controls](#stop-controls). Keep the guard and locks, drain
   readers and outstanding work and verify neither owner can capture.
4. **Roll back a pilot only within the approved scope.** Import reviewed
   settings as a new revision and re-pin. Preserve erasures and current
   restrictions. Never combine an unpause and [legacy switchback](#rollback-and-switchback).
   If eligible, verify zero pilot readers and fresh legacy permission
   on the same binding. Otherwise stay stopped. Record aggregate results.

### Private front capture

Use the owner's SSH terminal with session logging off. Keep the address,
login and footage out of chat and shell commands. From the server checkout
run [the helper](../../../scripts/cam) with no arguments.

```sh
scripts/cam
```

Enter the front camera's private IPv4 address, username and password at
the hidden prompts. Use a read-only camera account. This saves or replaces
the login without contacting the camera. The file is **plaintext** at
`~/.havencore-camera/login`, mode 0600 in an owner-only 0700 directory
outside Git and the service mounts. Keep the directory out of sync and
backup jobs. Anyone with access to this account or root can read it.

**Only the owner starts a recording.** Check that this is the unmasked
front view and it is safe to record. Allow at least 1 GiB free. Run
this separate command once and keep the tab open.

```sh
scripts/cam capture
```

1. Wait out of view for **WALK**. Both feeds must have at least 20 seconds
   of common history, Clear must have a 15-second ring span and Fluent must
   have completed a live CPU scan. Stop if the camera is paused or privacy
   is in doubt. The helper cannot see dashboard pauses.
2. Cross, wait out of view for about ten seconds, then walk back and leave
   the view. Keep the last 20 seconds quiet. **Ctrl+C** cancels and
   discards an unfinished attempt. Losing the terminal also stops capture.
   The 90-second limit includes opening, warm-up and the quiet tail.
3. Wait for **STOP**. The private pair stays under
   `~/.havencore-camera/front/` until removed. There is no automatic
   retry, restart or overwrite. An incomplete run needs investigation.
   A host crash can leave an unpublished temporary directory under
   `~/.havencore-camera/`. Check for it privately before repeating.

| Separate command | Effect |
| --- | --- |
| `scripts/cam replay` | Replay the same pair once on CPU at recorded speed, with networking disabled. No login needed. |
| `scripts/cam forget` | Remove the login. Leave the pair available. |
| `scripts/cam erase` | Delete the saved pair. Leave the login available. |

Files are removed locally. Backups, snapshots and camera credentials
remain separate. The helper uses video only. It has no sound, matching,
gallery, visit writes, delivery or camera controls. Frigate, Home Assistant
and running services stay in place. See [transport checks and limitations](verification.md#private-paired-input).

### Video-only walk

Use the front camera in read-only mode. Keep Frigate, Home Assistant
capture, routines and alerts running as usual.

#### One login for the front camera

Use Fluent alone for tracking. Paired mode compares when the same
movement reaches Fluent and Clear. The launcher runs for up to three
minutes. Check startup before anyone walks.

**Walker.** After the operator says the prompt is ready, run
`services/camera/walk` from the repository in an SSH tab with logging off.
Enter the camera username and password when ready. Both are hidden.
Leave the tab open. The operator can watch and stop the run while you
walk. Wait for **WALK**, cross normally, stay out of view for ten seconds,
then return with a short pause. Leave the view and let it finish.
**STOP** before the cue means no walk is needed. Ctrl+C in either
terminal stops the test.

**Operator.** Confirm the physical camera, no pause, reviewed masks and
1536 × 432 Fluent view. For paired mode also verify the same upright view
including edges and panorama seam on 7680 × 2160 Clear. Use the matching
local 0.35.18 CPU image and [pinned model](../../../services/camera/README.md#reproduce-the-benchmark).
With logging off, choose **one** command below from the repository.
Enter the verified private address at the hidden prompt. Keep the address
and credentials out of chat, command arguments and notes.

```sh
# Tracking on Fluent alone
services/camera/walk prepare fluent "$model"

# Timing and tracking on both feeds
services/camera/walk prepare paired "$model"
```

The default [profile](../../../services/camera/fixtures/motion) has no
exclusions. Its measured main packet jitter applies only in paired mode.
For other reviewed masks or jitter, append the directory containing the
reviewed `settings.yaml` and `inventory.yaml`. Use `sub` for Fluent and
`main` for Clear. Fluent mode also accepts an inventory with only `sub`.
The command mounts just these two files and the model read-only.
Check the [launcher limits](../../../services/camera/README.md#one-login-front-walk).
Watch the terminal and stop on any pause, privacy concern or instability.
The reader cannot see dashboard pauses. Confirm removal of
`hc-front-walk` and service continuity. Compare matched windows, frames
and longest runs to each observed pass. Record preview overwrites, scan
gaps and any paired timing timeouts separately. Stop after one attempt.
Review physical timing on both feeds and obtain
separate approval before any head crops.

#### Manual diagnostic

1. **Prepare.** Use a read-only isolated CPU installation with swap, core
   dumps and persistent logging off. Check pauses and review the
   [private pair and masks](../../../services/camera/README.md#local-motion-trial).
   Create a private RAM directory with `trial=$(mktemp -d /dev/shm/walk.XXXXXXXX)`.
   Put only trial copies of `settings.yaml`, `inventory.yaml`, `sub` and
   `main` there.
   Supply the URLs privately through the two endpoint files. Set `$model`
   to the pinned SSD path. Verify the common upright field, crop, seam
   and sizes independently. Confirm the address belongs to the approved
   physical camera before connecting. Two valid URLs on one host cannot
   establish that. Check the [startup result](verification.md#front-camera-walk)
   before reusing the example sizes. Stop if uncertain and clean up
   the trial files.
2. **Start once.** Example for verified reference sizes and a window of
   at least two minutes. Adjust both timers to the observation window. Leave
   `--crops` off unless the owner included it and both roles already have
   reviewed timing. Append that flag to this same invocation if eligible.

   ```sh
   ulimit -c 0
   OPENBLAS_NUM_THREADS=1 timeout --kill-after=3s 110s \
     python -B -m haven_camera.motion_trial --config "$trial" \
     --endpoints "$trial" --model "$model" --seconds 100 \
     --verified-upright-view 1536 432 7680 2160
   ```

3. **Walk.** Wait for healthy readers. Walk across the view at normal
   speed, clear it, then pass again with a short pause before moving on.
   Note incidental competing motion separately. Leave several seconds
   for pending samples. Compare pass counts with the activity windows.
4. **Stop and clean up.** Press Ctrl+C immediately on a pause, privacy
   concern, unhealthy input or unstable load. This reader cannot see a
   dashboard pause. Otherwise let the timer stop it. Verify both connections
   and decoder children are gone, remove the temporary reader if containerized
   and check existing services. Remove only the four trial copies and
   their empty directory, including after failure.

   ```sh
   rm -- "${trial:?}/sub" "$trial/main" "$trial/settings.yaml" "$trial/inventory.yaml"
   rmdir -- "$trial"
   ```

Review only the [aggregate results](../../../services/camera/README.md#video-only-walk-diagnostic).
Treat incomplete timing, disagreement, missed passes and resource or
coverage gaps as unresolved. Do not retry outside scope, apply calibration
or proceed to recognition. A history pilot needs a separate decision.

### History-only recognition pilot

This needs a separate owner decision after the video-only walk. Agree
on one camera, a time limit, a stop operator and how to retain or erase
the trial history. History with recognition can contain identity links
and movement paths even with every media option off.

1. Verify the common view and masks. The paired selector requires
   measured timing within the 80 ms alignment budget. For independent
   [Clear replay](../../../services/camera/README.md#guarded-two-pass-worker),
   verify interval coverage, backlog, gaps and native crop ownership.
   Keep every name on its own Clear track. Stop if calibration or the
   [switchback prerequisites](#rollback-and-switchback) are unresolved.
   Review the previous settings, erasure ledger and recovery checkpoint.
2. Follow [startup order](#startup-order) and [publish a reviewed change](#publish-a-reviewed-pilot-change).
   Use `delivery: dry_run`, `owner: pilot`, a calibrated recognition
   profile and the read-only matcher. Leave recording, sound, review
   writes, gallery learning and alerts off. Verify a single current run,
   working deletion, no legacy permission and no delivery authority.
3. Compare person passes, paths, aligned views, matching requests and
   decisions on [private health](../../api-reference.md#private-camera-visits)
   and private history. Count anonymous passes separately from missed
   tracks. Watch busy refusals and timeouts. A missing matcher can leave
   history running without decisions. Guard loss must stop the writer.
   [Full-size clip recovery](verification.md#full-resolution-guarded-matching)
   can occupy the decoder for an entire pass. Even the [shorter
   recovery experiment](verification.md#connected-two-pass-rehearsal)
   missed later usable faces. Keep clip recovery off.
4. At the agreed limit or any [stop condition](#stop-controls), stop
   and drain the pilot. Verify that neither owner can capture. Use the
   [guarded switchback](#rollback-and-switchback) only if eligible and
   approved. Check erasures and delivery again after the handoff. If
   blocked, stay stopped and keep the guard and deletion service available.

## Stop controls

Stop on privacy exposure, a wrong identity propagating, a missed critical
event, duplicate ownership or delivery, loss of the guard, or unstable
storage, memory or latency. If the affected paths are uncertain, stop
all camera processing and delivery within the incident scope. Keep
unaffected cameras on their verified path.

- **Dashboard stills.** Select **Disable stills** for the affected camera,
  close open views and restrict dashboard access. Preserve these withdrawals
  across restores. A previous copy of `agent_state` can contain old preview
  choices. Clear or reconcile them before restoring access.
- **Visit alerts.** Pause autonomy for an emergency stop, accounting for
  other routines. Remove the affected policy pin or use `{}` globally.
  Recreate every affected agent with the changed environment. Check
  effective pins, stale inbox items, pending digests and recipients.
  Revoke affected grants, invitations and room targets. A local mute
  still allows in-app access.
- **Legacy capture and alerts.** Suspend relevant publishers, manual
  trigger callers, face processing and independent Home Assistant (HA),
  MQTT and agenda rules. Block retries and drain in-flight bursts.
  Include aliases and other instances. Check snapshots, enrollment,
  uploads, HA streams and kiosk playback separately. Empty visit alert
  pins leave all of these paths independent.
- **Shadow.** For one managed source use **Pause shadow processing**,
  then reload the revision and check the paused list. For an unmanaged
  source stop the supervisor and publish `enabled: false` before
  restarting peers. For all sources stop `camera-shadow` and remove any
  mirror or HA forwarding. Block setup probes too. They can sample a
  paused stream.
- **Pilot.** Stop the `haven-camera-pilot` supervisor and prevent automatic
  restart. Keep the face guard and lock files. Confirm both readers,
  Clear replay, matcher calls and recording have drained. Check for a
  surviving decoder or delegate and verify neither trigger path can capture.
  For a persistent stop publish a new pilot revision with `enabled: false`,
  audio off and `delivery: dry_run`. Re-pin and restart in maintenance
  only. Expect no writer or legacy permission. Disabling can permanently
  block retained media.

Restrict reads during an incident. Discard temporary buffers and files,
invalidate stale credentials and work, and reconcile partial writes.
Preserve current restrictions, erasures and recovery records. If the
erasure service is unavailable, keep access closed and retry deletion.
Never bypass the [deletion hook](../face-recognition/README.md#visit-erasure).
Do not replay missed triggers, outbox events or notifications.

## Approved scope checklist

This worksheet covers changes to capture, storage, recognition or delivery.
[Dashboard discovery](runbook.md#first-run) requires no worksheet.
Read-only camera checks are routine. Use the worksheet for changes to
production capture or delivery.

Use the [private worksheet](preflight.md#collect-only-within-the-approved-scope)
only within the approved boundary. Keep the alias key separate. Store
copies, reports and evidence in an owner-only location outside Git,
service mounts and shared logs. Use `umask 077`. Leave unverified fields
unknown. Never generate activity to fill a gap.

- [ ] Reconcile **all aliases per physical camera**, including disabled
  and unregistered sources. Compare exact HA entities, sensors, manual
  callers, main and preview bindings, timing, active revisions and host
  inventory. Check pauses, microphone consent, retention and actual
  exclusions on each path. Worker masks cannot cover HA stills, HLS or
  unmasked mirror traffic.
- [ ] Map publishers, persistent and wildcard subscribers, status and
  result topics, snapshots, cleanup, private notices and HTTP consumers.
  Compare actual edited and disabled routines with seeds. Include manual
  HTTP triggers, queues, retries, gallery learning and external handlers.
  Require one producer per enabled effect and zero for disabled effects.
- [ ] Check phone and display grants, revocations, room assignments,
  public previews, HLS consent, invitations, quiet periods, policy
  revisions and effective pins. Account for independent snapshot tools
  and phone uploads. Review dashboard access separately. Neither push
  registration nor a chat label authorizes access.
- [ ] Run the [offline checker](preflight.md#reproduce-the-synthetic-report)
  against private inputs with `synthetic: false`. Use effective settings
  and matching inventory when a worker exists. For `worker: absent` omit
  both arguments and still account for earlier state. Exit 2 means invalid
  inputs, 1 means blocked, 0 means consistent declarations only. Require
  the underlying evidence, including the restore below, before release.
  Recheck after changes to configuration, membership or consent.

## Backup and restore

Proceed only within an approved recovery window. Record the actual
previous and candidate images, mounted code, models, package inventories,
schema readers, profiles, overrides and client builds. Preserve local
artifacts and verify checksums. Use the [two-pass CPU candidate](verification.md#two-pass-release-rehearsal)
for the disposable checks below. The [earlier stack rehearsal](verification.md#pinned-release-rehearsal)
predates the HA dashboard change. Verify installed versions independently.
Use local IDs only with cached images. Recheck any rebuild. Keep Coral test-only
and out of deployment and redistribution. The runtime terms and unsupported
worker interpreter remain constraints.

Allow for slower CPU scans in some rehearsal runs. The virtual days
measured buffers and excluded child process memory. Check decoder
[shutdown](verification.md#decoder-shutdown), total resource use
and contention during authorized trials. The synthetic results cannot
establish physical coverage or host capacity.

1. **Freeze one recovery point.** Fence capture, learning, edits, cleanup,
   subscribers and delivery. Drain writers. Under one private set ID
   collect every [required group](preflight.md#recovery-evidence), including
   HA and broker configuration, secret recovery, agent and face SQL,
   gallery, snapshots and matching Qdrant points. Include worker SQL,
   settings, inventory, media catalog and volume if present. A redacted
   export cannot restore bindings. Record revisions, counts, checksums,
   ownership and free space. Protect the latest deletion, review,
   revocation and pause records independently of older backups.
2. **Restore into quarantine.** Use fresh databases and copies of the
   matching volumes, with no household routes, broker bridges, usable
   delivery credentials, clients or workers. Verify manifests before
   restoring. Check role ownership, migrations twice, active and known-good
   revisions, volume UUID, masks, limits and reader compatibility. For
   visits apply the [latest checkpoint](../../../services/camera/README.md#recover-a-history-backup)
   before any reads. It discards obsolete revisions, merges erasures and
   fences old writers, cursors and notices. It cannot recreate newer visits.
   Use 0.35.14 or later for replay cleanup and the final checkpoint.
   Renew it after a mask, pause or retention change even at the same
   visit revision. Earlier checkpoints leave restored media blocked.
3. **Prove withdrawals.** Compare authoritative SQL with gallery files,
   snapshots, references, vector IDs and model versions. Check corrections,
   cleanup and recheck retries, expired evidence, thumbnails, orphans and
   erased profile fingerprints. Verify lost grants, changed assignments,
   paused inputs and stronger exclusions still apply. Test old credentials,
   stale work and withdrawn facts for denial. Use fresh change cursors.
   Require zero duplicate producers and no submissions or catch-up.
   Quarantine any mismatch or unknown later deletion. Empty retry queues
   alone cannot establish a deletion history.

## Startup order

Each stage requires its own approval. Recheck the stop controls and
recovery evidence before crossing a gate.

1. **CAM-15 server first, new processing off.** Compare the effective
   configuration privately. Preserve the existing TTS and other profiles.
   For the initial release exclude `camera-shadow`, all camera overlays,
   pilot, matcher, visit review, scene and USB configuration. If linked
   pilot history already exists, stop and reconcile it before changing
   the guard or deletion hook. Confirm empty agent pins. Pin the code
   mounted over the images too. Keep inputs and delivery fenced during
   migration. Check PostgreSQL, Qdrant and broker readiness. Migrate
   [face first](../face-recognition/README.md#detection-outcomes-and-review-eligibility)
   and check its model, SQL, vector and MQTT health. Wait for model and
   MCP readiness, then start the matching agent and packaged dashboard.
   Verify health and gateway access. Check current grants, old clients
   and the existing face inbox before releasing approved legacy paths.
   Confirm just one legacy processor and unchanged routine selection.
2. **Clients only after server support.** Use the [Android handoff](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
   for the debug build at `4b80b31` and the [phone and kiosk checklist](../../../../havencore-companion-app/docs/mobile-design.md#camera-release-checks).
   Keep the trusted, login-free dashboard isolated from paired access.
   Record server deployment, phone installation, display installation
   and actual device results separately.
3. **CAM-16 comparison, then CAM-17 calibration.** Start one approved
   CPU shadow with isolated SQL, media and broker sockets. Verify
   `mode: shadow`, `delivery: dry_run`, distinct private credentials,
   bounded metadata and only the intended [input](../../../services/camera/README.md#operator-configuration).
   Keep legacy authoritative. No new learning, saved media, audio, live
   settings writes or delivery. The streams overlay supplies no LAN route.
   Check fresh health, samples, scans, gaps, storage and broker, plus HA
   and kiosk continuity. Compare day and IR misses, wrong names, useful
   reviews per 100 visits, fairness, total memory and competing voice
   and chat latency. Require review before expanding or adjusting settings.
4. **CAM-18 one-camera history pilot.** First rehearse the stop and
   switchback. Drain shadow and old capture queues. Fence aliases and
   manual and MQTT entry points. Follow the [pilot setup](../../../services/camera/README.md#prepare-a-disposable-catalog)
   with isolated state, one enabled RTSP source, no setup mount or HA
   inputs, `mode: production`, `owner: pilot`, `delivery: dry_run`.
   Initialize and import the reviewed revision. Match the logical camera,
   exact entity, catalog UUID and erasure credential across both services.
   Start the [face guard](../face-recognition/README.md#pilot-ownership)
   before the revision-pinned pilot. Compose has no pilot profile. Require
   one fresh writer, the expected revision, no legacy burst and no delivery
   authority. Missing guard or lost ownership means stop.
5. **CAM-19 optional features, then CAM-20 stability.** Review matching,
   review writes, silent clips, sound, local scene analysis and alerts
   independently. Require calibrated inputs, current grants and separate
   consent. Before any delivery decision verify the [policy and writer checks](design.md#deliver-camera-alerts),
   recipient selection and no overlapping legacy sender. A preview or
   save proves no delivery. Check recovery, cold boot and disk pressure
   during the authorized 72-hour soak. Review the [scorecard](verification.md#scorecard)
   before expansion. Verify each subscriber and rehearse recovery again
   before retiring any legacy path.

## Rollback and switchback

Apply the [stop controls](#stop-controls) first. Keep current restrictions
and data. Switch producers without rewinding the database.

- **Server or client regression.** Withhold affected access. Restore
  verified compatible images, mounted code and configuration together.
  Keep additive migrations and current readers wherever older ones
  could undo corrections, erasures, pauses or grants. Recheck the old
  client projections and legacy ownership. Leave unsupported features off.
- **Shadow.** Stop the supervisor, detach optional integrations and
  recreate affected services with their approved previous configuration.
  Keep isolated volumes private. Verify one legacy consumer and routine
  set. CPU 0.35.4, 0.32.0 and 0.23.0 read only compatible
  synthetic shadow history without retained evidence or retention cuts
  in rehearsal. Apply the [reader limits](../../../services/camera/EXTENDING.md#upgrade-or-revert).
  Never point 0.23.0 at RTSP, reviewed, expired or pilot state. Keep
  all three away from two-pass history. Keep older dispatchers away
  from all restored feeds.
- **Guarded pilot.** After drain, require the same enabled, unmasked
  camera, source, inventory and media permissions. A pause, mask, changed
  binding or unmet privacy restriction blocks switchback. Leave capture
  stopped. Otherwise explicitly import a new production revision with
  `owner: legacy`, sound off and `delivery: dry_run`. Omit
  `clear_replay`, `local_recording` and `recorded_replay`.
  Re-pin and start the **same guarded service and catalog**.
  Retain current review and erasure support. Verify zero pilot readers
  and writers, fresh legacy permission only, and no queued deliveries.
  Check one fresh synthetic burst in isolation. Never remove locks or
  rely on automatic failover.
  [Re-entry](../../../services/camera/README.md#stop-or-switch-back) needs
  a new approved revision and writer.

Record scope, versions, duration, denominators, gaps, stop or rollback
result and next decision under [device checks](../../havencore-project.md#device-checks).
Publish only reviewed aggregate findings. Keep private evidence local.

## Disposable command checks

These examples use Bash and synthetic inputs only. Stop on any unexpected
exit or result. Do not paste the sequence into a household stack.
See the [current command results and limits](verification.md#two-pass-release-rehearsal).

### Offline inputs

From the server root in a clean export with the [camera CLI](../../../services/camera/README.md#camera-settings-v1)
installed, check that the sample RTSP source is disabled with two masks.
The deliberately incomplete worksheet must exit 1 and match the
[blocked report](../../../services/camera/fixtures/preflight-report.json).

```bash
cd services/camera
haven-camera-settings validate fixtures/shadow-rtsp.yaml --inventory fixtures/rtsp-inventory.yaml
python -B preflight.py fixtures/preflight.yaml \
  --settings fixtures/shadow-ha.yaml --inventory fixtures/shadow-inventory.yaml
```

### Start and stop shadow

In a fresh shell at the server root, render the [base definitions](../../../compose.yaml)
from the pinned Git export. The Kokoro example should list 16 services
with no shadow components. Generate a separate file for the three shadow
services only. All subsequent commands use this disposable project.

```bash
set -euo pipefail
trial=$(mktemp -d)
git archive 7cfa53b .env.example compose.yaml services/camera | tar -x -C "$trial"
cd "$trial"
cp .env.example .env
project="camcheck$(python3 -c 'import secrets; print(secrets.token_hex(6))')"
file="$trial/shadow.json"
render=(env -i PATH="$PATH" HOME="$trial" HOST_IP_ADDRESS=127.0.0.1
        docker compose --env-file /dev/null -p "$project" -f compose.yaml --profile kokoro)
"${render[@]}" config --services
"${render[@]}" --profile camera-shadow config --format json camera-shadow > "$file"
```

Check the generated file for exactly three services, fresh project-scoped
volumes, bind paths under the export, internal networking and no host
ports. Remove the worker's `build` entry and set its image to the
[pinned local CPU ID](verification.md#two-pass-release-rehearsal) with
its `sha256:` prefix. Stage the [synthetic legacy fixture](../../../services/camera/fixtures/shadow.yaml),
matching inventory, empty fixtures directory, generated credentials and
SSD as in [operator configuration](../../../services/camera/README.md#operator-configuration).
Do not attach the face service. For the generated burst below, add
these fields to the single camera in the disposable settings copy,
as in [test-shadow.sh](../../../services/camera/test-shadow.sh).

```yaml
    zones:
      - id: path
        polygon: [[0.40, 0.60], [0.65, 0.60], [0.65, 1], [0.40, 1]]
    spatial: {dwell_s: 1, stop_s: 1, max_gap_ms: 1600}
```

The empty database should seed revision 1. The burst should produce
one visit with a measured path, a dwell and a stop.

```bash
shadow=(docker compose --env-file /dev/null -p "${project:?}" -f "${file:?}" --profile camera-shadow)
"${shadow[@]}" config --quiet
"${shadow[@]}" up -d --no-build --pull never --wait camera-shadow-db camera-shadow-broker
"${shadow[@]}" up -d --no-build --pull never --wait camera-shadow
"${shadow[@]}" exec -T camera-shadow haven-camera-shadow health
"${shadow[@]}" exec -T camera-shadow python - < services/camera/tests/shadow_smoke.py
```

Exit 0 checks API availability. Inspect [fresh health](../../api-reference.md#private-camera-visits)
for the revision, mode, camera list, backend, gaps, storage and broker.
Even degraded health can return HTTP 200. For a running disposable
supervisor, read the [private load counters](../../../services/camera/README.md#private-load-counters)
on demand. Keep the output private. This uses the existing read file
inside the container and prints only aggregate load and stream metrics.

```bash
"${shadow[@]}" exec -T camera-shadow python - <<'PY'
import json
from urllib.request import Request, urlopen
from haven_camera.service import CONFIG, credential

request = Request("http://127.0.0.1:6070/v1/health?load=1")
request.add_header("Authorization", credential((CONFIG / "read").read_text().strip()))
with urlopen(request, timeout=2) as response:
    report = json.load(response)
streams = {k: v["stream"] for k, v in report["cameras"].items()}
print(json.dumps(dict(load=report.get("load"), streams=streams), indent=2))
PY
```

After the check, expect `exited` and exit code 0. Confirm no supervisor
remains before touching state.

```bash
"${shadow[@]}" stop camera-shadow
"${shadow[@]}" ps --all --format "{{.State}}" camera-shadow
"${shadow[@]}" ps --all --format "{{.ExitCode}}" camera-shadow
```

### Restore a camera copy

Use a fresh private directory. Run the CLI offline with
`HAVEN_CAMERA_SETTINGS_DSN` set privately to the stopped worker's **source**
catalog. Keep its database online. Record both revision numbers.

```bash
haven-camera-settings status
haven-camera-settings history-checkpoint latest.history.gz
```

Export the matching private media tree as `media.tar`, including its
UUID directory. Gather the checkpoint and archive in the private directory
on the test host. Run the dump with the same Compose selection as above.

```bash
"${shadow[@]}" exec -T -u postgres camera-shadow-db pg_dump -Fc camera_shadow > camera.dump
sha256sum camera.dump media.tar latest.history.gz > SHA256SUMS
"${shadow[@]}" stop camera-shadow-broker camera-shadow-db
```

On an **independent, empty PostgreSQL 15 test cluster**, verify the
destination socket and provision the `camera_shadow` role. Use that
cluster's administrative client environment for the following commands.
Verify the checksum list against the trusted manifest first.

```bash
sha256sum --check SHA256SUMS
pg_restore --list < camera.dump > contents
createdb -T template0 camera_recovery
pg_restore --exit-on-error -d camera_recovery < camera.dump
```

Unpack the verified media copy under `media/` owned by the CLI user
(private directories 0700, files 0600). Supply the matching inventory.
Switch `HAVEN_CAMERA_SETTINGS_DSN` to **camera_recovery on the isolated
cluster**. Check the destination again before these writes.

```bash
haven-camera-settings init
haven-camera-settings history-restore latest.history.gz --inventory config/inventory.yaml --media-root media
haven-camera-settings status
```

Compare pointers, visits and cleanup counts. Require zero damage, no
resurrected evidence and no pending notices. Repeat the [withdrawal
checks](#backup-and-restore) before considering any restored data usable.
The [image rehearsal](../../../services/camera/README.md#rehearse-an-upgrade-and-rollback)
separately exercises older clients and rejection of an unsafe restore.
Use the current [two-pass driver](../../../services/camera/README.md#guarded-two-pass-worker)
from the CAM-26e source archive with its sibling face fixture to test a
newer profile erasure against an older two-pass dump. The pinned Compose
export above predates that test.

### Publish a reviewed pilot change

Use a different disposable production-mode catalog with its supervisor
stopped, the [pilot prerequisites](../../../services/camera/README.md#prepare-a-disposable-catalog)
and a reviewed synthetic `reviewed.yaml`. Check the private DSN. After
`init`, set `revision` to the **reviewed active number** from `status`.

```bash
haven-camera-settings status
haven-camera-settings validate reviewed.yaml --inventory inventory.yaml
haven-camera-settings import reviewed.yaml --inventory inventory.yaml \
  --name handoff --expected-revision "${revision:?}"
haven-camera-settings status
```

Expect one new revision. Match the mounted settings and revision pin
before a permitted start. On conflict or lost reply reread status and
review again. Settings `restore` cannot switch production ownership.
After testing remove only the disposable resources.
