# Private camera preflight

For [All cameras](runbook.md#first-run), use the existing HA connection.
This worksheet is for processing and recovery planning only.

**Actual inventory requires the owner's approval of the
[read-only scope](operator.md#approved-scope-checklist).** Keep the
face service authoritative and `AUTONOMY_CAMERA_ALERTS` at `{}` outside
isolated tests. The [audit](readiness.md) explains the two independent
alert paths. Even a complete worksheet grants no permission to connect,
deploy, change settings, capture, restore or notify.

## Reproduce the synthetic report

Use the [camera development environment](../../../services/camera/README.md#camera-settings-v1).
Run these commands from the repository root. In an unpacked source
archive, skip the directory change.

```sh
cd services/camera
python -B preflight.py fixtures/preflight.yaml \
  --settings fixtures/shadow-ha.yaml --inventory fixtures/shadow-inventory.yaml
python -B -m unittest discover -s tests -p test_preflight.py
```

The checker deliberately exits **1** for the [fixture](../../../services/camera/fixtures/preflight.yaml).
Compare stdout with the [redacted JSON](../../../services/camera/fixtures/preflight-report.json).
Row 1 lacks a review of status subscribers. A second manual processor
competes with the MQTT capture owner. A matching policy pin could add
visit delivery alongside legacy routines. The vector copy belongs to a
different recovery set, current erasures are unconfirmed and the isolated
restore is unverified. These are simulated faults.

The [checker](../../../services/camera/preflight.py) reads only the named
YAML inputs using the [bounded loader](../../../services/camera/haven_camera/settings_io.py).
It reuses settings validation before any secret lookup. It never discovers
services, reads a database, subscribes, fetches a frame, sends an alert or
writes a backup. It runs separately from the service and the installed CLI.

| Exit | Meaning |
|---|---|
| 0 | The supplied declarations are consistent. Verify the underlying evidence separately. |
| 1 | Resolve every global and numbered row issue before proceeding. A missing category is unknown. A reviewed empty list has count zero. |
| 2 | Missing, unreadable, invalid or incompatible inputs. No partial report. Check required fields, the version, duplicate keys and the settings pair privately. |

## Collect only within the approved scope

Keep the worksheet, input copies, alias key and resulting report in an
owner-only directory outside both checkouts, service mounts and shared logs.
Use a private working copy and restrictive permissions such as `umask 077`.
Even counts and capabilities reveal information. Never commit a filled
worksheet or its report. Share only reviewed aggregate findings. Keep
credentials, endpoints, media, payloads, transcripts, names and recipient
details out of the worksheet. Do not trigger activity to fill a gap.

Record the approved scope, observation time, revisions and evidence for
each row privately. Set `synthetic` to false for an authorized inventory.
Use stable local aliases matching `[a-z][a-z0-9_]{0,47}`.
Keep the correspondence to exact entities, processing instances, pairings
and recovery artifacts separate. Reconcile the union of all sources below,
including disabled, unregistered and unmapped entries. A missing legacy
source cannot be inferred from worker settings. Leave unresolved items
blocked and recheck after any revision, consent or membership change.

### Sources and privacy

- Give each logical camera a row in `sources`. Reuse `physical` for every
  alias of the same unit. Include the [face registry and HA discovery](../../../services/face-recognition/app/api/cameras.py),
  even when discovery used a naming fallback. Check the exact sensor and
  snapshot entity, field of view, resolution, zone label in `camera_zones`,
  device identity, main and preview roles and any source replacements.
- For `shadow`, `replay` or `production`, supply the current effective settings document
  and matching host inventory, using consistent aliases. A startup seed
  can lag dashboard edits and a portable export removes bindings.
  Match `camera` and `worker_ref` to every inventory binding, including
  unused ones. `unreviewed_bindings` lists missing rows by one-based
  inventory position. Set `worker_ref` to `null` for legacy-only rows. For a
  legacy-only installation use `worker: absent` and omit both file options.
  Record paused inputs, reverse roles, microphone scope, retention and
  recording permissions. Check the [mirror mapping](../../../services/camera/README.md#passive-legacy-comparison-and-rollback)
  from HA entity to source reference separately. The mirror receives
  MQTT bursts only.
- For [pilot sound](../../../services/camera/README.md#pilot-sound) verify
  the microphone ID, separate endpoint mapping, selected classes, consent,
  additional session capacity and stop procedure. Confirm that clips
  remain silent. Check delay, drift and false alarms separately. The
  worksheet cannot establish acoustic coverage or consent.
- Check the [optional scene profiles](../../../services/camera/README.md#selected-visit-analysis)
  separately. Record approval for local inference, matching camera and
  policy revisions, masks, clip permissions and any trusted clear view
  privately. Remove stale profiles before restoring older history.
- In `ha_events` list active HA trigger classes publishing to the face
  path. In `ha_inputs` copy the selected logical IDs and labels after
  checking the [agent bindings](../../../services/camera/fixtures/ha-bindings.json)
  against HA registry and device IDs. Check `state_changed` and
  `entity_registry_updated`, sensor edges, contact polarity and bell
  timestamps using the [HA contract](../../../services/camera/README.md#home-assistant-inputs).
  Main and sub labels report availability only. Keep the original event
  key intact in the source system.
- Compare `expected_worker_masks` with the combined host and active camera
  masks. For an unused binding count only host masks. Set `paths_mask_checked`
  only after checking the actual exclusions and revisions on both views,
  stops, buffers, mirror, HA stills, HLS, saved evidence and rollback.
  Equal counts cannot detect moved polygons. The mirror can carry unmasked
  pixels. Worker masks do not protect legacy HA images or live tiles.

### Triggers, subscribers and owners

Review HA automations, broker subscriptions, persistent sessions, wildcard
matches, other consumers and owner changes together. Record enabled and
disabled rules and the effect of service switches. Confirm whether the
face bridge, autonomy and its MQTT listener are active. A default seed or
an idle broker cannot establish that a topic is unused.

| Worksheet entry | Evidence to reconcile for this camera |
|---|---|
| `mqtt.trigger`, `trigger_observers` | Expand `haven/face/trigger/+` to the exact entity. List active capture processors under trigger and passive observers separately. Check publisher overlap and preservation of the event ID. |
| `owners.manual` | Map each reachable caller of [POST /api/trigger](../../../services/face-recognition/app/api/detections.py) privately to its processing instance. List each such instance once. This path bypasses the MQTT queue, result publisher and mirror. |
| `mqtt.identified`, `unknown`, `no_face`, `status` | Reconcile each [face topic](../face-recognition/README.md#mqtt-contract) under `haven/face/`. Status carries lifecycle updates. Capture with no frames produces no result. |
| `mqtt.snapshots`, `cleanup_status` | Review `home/cameras/snapshots` and `home/cameras/cleanup/status` for both tool clients and any other listeners. |
| `mqtt.visit`, `other` | Inventory isolated `haven/camera/visit` subscribers separately from the agent's HTTP change cursor. Include custom bridges and other camera-related topics. |
| `routines` | Compare [seeds](../../../services/agent/selene_agent/autonomy/seeds/camera_events.py) with current `agenda_items`, triggers, filters and recipients. Record origin, topic category, consumer, enabled state and whether the rule can alert. Preserve edits, disabled rows, zone filters, quiet periods, limits and snapshot choices privately. |
| `owners.other_capture`, `review`, `learning`, `other_alerts` | Include any independent producer, review writer, automatic gallery writer and additional alert handler. Check queued work, manual retries and overlapping rules for the same event. |

Use a distinct alias per active processing instance. Reuse it across
the triggers and rules it handles. `capture_expected` records whether event
capture should be active, independent of a shadow pause. Counts group
writers by physical camera and effect. Multiple paths to one instance
still need an event deduplication check. Multiple instances block even
if a switchback is planned. This tool provides no runtime fence.

For the [single-camera pilot](../../../services/camera/README.md#single-camera-pilot),
`worker: production` checks the expected capture state against the
published camera and counts the enabled pilot reader automatically.
Keep independently active manual and MQTT processors in their own
columns. A second active processor blocks the report. Check that the
legacy guard covers all paths before treating a subscription as passive.
Legacy ownership needs a listed processor and a paused camera needs
zero active capture paths. Confirm the guard and lock state separately.

### Other readers, grants and alerts

- Review independent `snapshots` users, including [enroll from camera](../../../services/face-recognition/app/api/people.py),
  [guided capture](../../../services/face-recognition/app/guided.py),
  the [MQTT tool](../../../services/agent/selene_agent/modules/mcp_mqtt_tools/mcp_server.py)
  and vision tool using HA `script.capture_all_cameras`, legacy scene
  descriptions and attachments, phone stills and public room images.
  Record custom readers under `other`. Check the phone's independent
  one-shot upload and optional identify path once under `companion_upload`.
  These are separate from event capture ownership.
- Review [paired selections](../../companion-pairing.md#camera-and-people-access-hc-16),
  role dependencies and revocations. List active phone aliases under
  each effective grant. Check exact HA snapshot entities separately from
  logical visit, clip, sound and setup IDs. Apply household People access
  across rows. Count guided enrollment only where capture is allowed.
  Keep dashboard access private and separate. A push registration or chat
  label supplies no authority.
- Check [policy targets](../../companion-pairing.md#camera-rules) for the
  exact phone editor, invitation and opt-in. For displays check the current
  room assignment, HA automation alerts and camera selection, room target,
  public preview entity, revision, approval time and local switches.
  Record [HLS](../../companion-pairing.md#live-kiosk-cameras-hc-35) publication
  under `stream` and local consent under `hls_opt_in`. Verify tile continuity,
  audio exposure and HA stream capabilities separately. Use disjoint
  pairing aliases for phones and displays.
- Compare the saved `camera_policies` revision and actions (`null` if no
  policy) with the complete `AUTONOMY_CAMERA_ALERTS` map in `policy_pins`.
  Use `{}` only for verified empty and `null` for unknown. Any pin blocks
  this preflight, including stale or orphan pins. A matching delivery
  action counts as a potential independent sender. Review targets, presence,
  schedules, quiet hours, pending digests and pickup separately. The
  [updated agent](../../../services/agent/selene_agent/utils/camera_alerts.py) also
  requires [production authority](design.md#deliver-camera-alerts) and a
  reviewed `fact_key` matching the current worker. Confirm the actual
  zone and class timers, recognition and sensor inputs separately.
  Keep the preflight conservative across old versions and rollback.

## Recovery evidence

Use one `backup_set` alias for a consistent recovery point. Assign each
artifact its actual set alias under `backups`. Omit an unverified artifact.
Matching labels alone cannot prove integrity or restorability.

| Group | Required coverage |
|---|---|
| `configuration`, `ha`, `broker` | Compose overrides, settings, inventory, mirror and HA bindings, credential recovery procedure, HA registry, scripts, masks, automations and broker configuration. |
| `agent_sql`, `face_sql` | Coordinated PostgreSQL copy covering zones, agenda, pairing grants, assignments, policies, targets, delivery state, cameras, people, detections, reviews, references, cleanup and rechecks. |
| `gallery`, `snapshots`, `vectors` | Enrollment files and retained detection photos with matching SQL and Qdrant face collection. Check shared files, point IDs, model compatibility and missing evidence. |
| `camera_sql`, `media` | Private settings revisions and pointers, visit history, edits, cursor, outbox, media catalog and its matching volume. Keep the latest erasure ledger separately recoverable. |
| `images`, `readers` | [Pinned rollback artifacts](../../../services/camera/EXTENDING.md#upgrade-or-revert), models, package versions and compatible schema readers. |

Mark a `recovery` check true only with evidence. Missing or false checks
block. Only omit `camera_sql`, `media` and `evidence_erasures` together
when there is no worker or prior worker state.

1. **Face deletions and retries.** Reconcile the latest authoritative
   person, reference and detection deletions, corrections and retention
   against the restore point. Verify `face_cleanup`, `face_rechecks`,
   file and vector retries. Completed retry queues cannot establish a
   full deletion history. Keep older copies quarantined if later deletions
   cannot be established. See the [interrupted deletion rehearsal](verification.md#isolated-release-rehearsal).
2. **Evidence erasures.** Require the latest `camera_evidence_erased`
   records by scope and ID, including owner removals. Verify [reconciliation](../../../services/camera/README.md#worker-contract-and-recovery)
   on a separate copy with dependent thumbnails, expired media and orphans.
   For visit history keep the [latest private checkpoint](../../../services/camera/README.md#recover-a-history-backup)
   separately recoverable under the same erasure check. Confirm that
   erased or regrouped facts cannot reappear from an earlier backup
   and that old change cursors, claims and notices no longer work.
   Check linked history and derivatives separately. Require the latest
   erased profile fingerprints, effective review revisions and media
   ledger. Test [profile erasure](../face-recognition/README.md#visit-erasure)
   before releasing any linked history. The [pilot guard](../face-recognition/README.md#pilot-ownership)
   and deletion hook have only been exercised in isolation.
3. **Revocations, pauses and masks.** Verify current grants, removed
   pairings, display assignments, consents, stronger exclusions and stopped
   inputs survive recovery. A stale seed or old gallery cannot override them.
4. **Delivery fence and isolated restore.** Require a disposable restore
   rehearsal with capture and delivery isolated. Check cursors, pending
   digests, outbox and old credentials for stale replay. Verify the previous
   readers, current restrictions, single ownership and rollback before
   considering the [next release gate](verification.md#release-and-recovery).
