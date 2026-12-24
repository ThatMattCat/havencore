# Companion pairing

## Choose a role

1. [Verify HTTPS](#https-prerequisite) with the hostname the device will use.
2. Create a fresh invitation under [Permissions](#dashboard-permissions) for each installation.
   On a personal phone, open **Settings → Phone pairing → Pair this phone**.
   On a dedicated tablet, start [Shared room display](#shared-display-access-hc-19)
   and set a local owner PIN before enrolling.
3. Compare the full pairing ID in the app with the owner list. Select
   grants below. Examples that replace permissions are alternatives.
   Preserve any existing entries you still need.

| Role | Available setup |
|---|---|
| Personal phone | [Private reminders](#private-reminders-hc-04) and [Done and Snooze](#done-and-snooze-hc-05) at enrollment. Add [rooms](#room-access-hc-12), [HA speakers](#speaker-playback-hc-13), [memory](#memory-access-hc-14), [routines and decisions](#automation-access-hc-15), [cameras and people](#camera-and-people-access-hc-16) and [operations](#operations-access-hc-17) independently. |
| Kiosk | [Set up or upgrade a tablet](#kiosk-upgrade-and-recovery). Assign any [alert rules](#household-alerts-hc-24) before publication. Choose devices on the tablet, then link an optional [manager phone](#remote-display-management-hc-25). |
| Both | [Android receivers and room requests](#android-receivers-and-room-requests-hc-21) use separate grants. Only phones can send clips. |

The [API index](api-reference.md#paired-companion-api) lists the routes.
General push registration, chat labels and Wireless ADB are independent
of this pairing.

## Dashboard permissions

Open **Administration → Permissions** in the HavenCore sidebar or phone
menu, or go directly to `/permissions`. **There is no login.**
Anyone who can reach the dashboard or its API can invite new
devices, change access and revoke pairings. Keep the entire service,
including port 6002 and the proxy, on a trusted network. Use HTTPS and
keep invitations private. Roles govern paired device requests. They
do not limit visitors to the dashboard, legacy chat or general push.

1. Under **Devices**, choose **Pair device** for a ten-minute, one-use
   invitation. After pairing, refresh the list. Select the device by
   its full pairing ID, especially if two share a label. The list includes
   offline pairings. Revoked entries are read-only.
2. Choose a role or **Individual permissions**. Existing devices keep
   their grants until you save. Phone identity stays active until revocation.
   Choose the exact controls, camera IDs, receivers and speaker addresses
   on each device. A permission with no selected targets allows none.
3. For a kiosk, choose a room, tiles and actions, alerts, event cameras
   and an eligible owner phone. Check the room before changing it because
   reassignment resets local consent and pending remote edits. Expanding
   a legacy selection publishes a cross-room grid. Confirm each new live
   camera. The tablet still controls its own PIN, playback, listening,
   wake word, notifications and camera consent.
4. Choose **Review changes**, check the devices and removals, then save.
   A conflicting edit requires a refresh. After an interrupted save, refresh
   to verify the result before retrying. **End editor access** closes the
   current session. The tablet owner can reopen it after local unlock.

Under **Roles**, create, rename, edit or delete any role, including the
eight starters. Each device can follow one role of its own type. Saving
a policy updates all linked devices together. Disabling a permission
removes its targets. Re-enabling it requires choosing targets again.
Switch a device to individual access before making exceptions. Deleting
a role keeps current device grants as individual settings. Deleted
starters stay deleted. A direct CLI grant change to a phone or a new
CLI display assignment switches it to individual access.

| Starter | Initial access |
|---|---|
| Owner | All original phone permissions, including display management eligibility. Visit, clip, sound and camera setup grants start off |
| Administrator | Owner permissions except memory changes and face review |
| Adult | Reminders, home inventory, selected controls, speakers and Android audio |
| Child | Reminders and receiving room audio |
| Guest | Selected direct speakers |
| Read Only | Household room and device inventory |
| Kiosk | Selected tiles and actions, alerts, live video, receiving audio and remote management |
| Custom | Paired identity only |

Home inventory exposes all device states. People access covers detection
history and photos from every camera. Read the sections below before
granting these permissions. General Android permissions and local opt-ins
remain under device control.

## Owner commands

Run these from the server checkout with local access to the agent container.

```sh
docker compose exec agent python -m selene_agent.devices invite
docker compose exec agent python -m selene_agent.devices list
docker compose exec agent python -m selene_agent.devices revoke PAIRING_UUID
```

Invite prints a JSON object with an opaque `invitation` and an ISO 8601
`expires_at`. Transfer the invitation privately to the intended phone.
Anyone with the code can claim it once within ten minutes. Keep terminal
recording off. The [dashboard](#dashboard-permissions) offers the same pairing actions.

List includes active and revoked pairings. Labels can repeat and come from
the client. Match the full `pairing_id` on the phone before revoking.
Revocation disables future checks immediately. An unknown or already
revoked ID exits with status 1. Revocation leaves legacy push and chat alone.

## HTTPS prerequisite

Use the [nginx gateway](services/nginx/README.md) over HTTPS with a
hostname and certificate the phone trusts. The supplied Compose stack
routes `/api/` over a private network between nginx and the agent.
Only nginx's fixed address is trusted for the scheme and client IP.
After changing this configuration, recreate both services. Verify
`GET /api/companion/pairing/me` **without a credential**. Expect 401
over HTTPS and 403 over HTTP, both with `Cache-Control: no-store`.

For a custom TLS proxy, send `/api/companion/pairing/*` and
`/api/comfy/jobs` with its subpaths directly to the agent on its
private network. Overwrite `X-Forwarded-Proto` with the actual incoming
scheme on every request. Set Uvicorn's `FORWARDED_ALLOW_IPS` in the agent
environment to the proxy's exact, stable source IP. Never trust all peers
or a shared gateway address. Restrict upstream access and keep the other
unauthenticated agent routes private. The handlers check the ASGI scheme
and ignore raw forwarding headers.

Disable header and body capture at the proxy and client, including debug
interceptors. Keep secrets out of URLs, logs, labels and push registration.
Use only the Authorization header for requests. Never follow redirects,
retry enrollment automatically, disable certificate checks or send a
secret to HTTP even to upgrade to HTTPS.

## Identity-only contract for HC-03

This is the original label-only request. For current phone enrollment see
[private reminders](#private-reminders-hc-04). For Kiosk use the
[display request](#shared-display-access-hc-19).

For identity-only enrollment, show the HTTPS origin and the sole scope `identity` before confirmation.
It allows reading this pairing's identity only. No approval, notification
delivery or chat permissions are granted.

1. Send `POST /api/companion/pairing/enroll` with
   `Authorization: Bearer <invitation>` and JSON `{"label":"Phone"}`.
   The label must be 1 to 120 characters after trimming with no ASCII
   controls. Extra fields are rejected. Success returns 201 with
   `pairing_id` (UUID string), `label`, `paired_at` (ISO 8601 timestamp),
   `scopes` (["identity"]) and a one-time disclosure of `credential`.
   Discard the invitation. Protect the opaque credential with Android
   Keystore and bind it to the confirmed origin. It lasts until revoked.
2. Send `GET /api/companion/pairing/me` with
   `Authorization: Bearer <credential>`. Success returns 200 with the
   same identity fields and no secret. Both successes use
   `Cache-Control: no-store`. A push UUID, pairing UUID or chat name
   cannot substitute for a credential.

For a valid request shape, 401 covers missing or invalid authorization,
expired or spent invitations and revoked credentials. Prompt for a fresh
invitation. A 403 indicates HTTPS is required and 422 indicates invalid
input. Treat transport failures and 5xx as inconclusive. Preserve an
existing credential while offline. If enrollment may have succeeded but
the response was lost, check the owner list and revoke the orphan before
pairing again. Forgetting locally does not revoke server access.

## Private reminders (HC-04)

New personal phone clients show both scopes before enrolling and include
`"reminders":true` alongside the label. Enrollment and identity responses
then list `["identity","reminders"]`. The dashboard can disable or restore
reminder access. Disabling clears the pickup endpoint. After restoring,
open the app with push enabled to register again. Older identity-only
clients may require re-pairing to enable pickup locally.
The owner list shows the reminders flag.

Set `REMINDER_NTFY_ORIGIN` in the agent environment to the exact trusted
ntfy origin, preferably HTTPS. Only single topics with letters, digits,
underscores and hyphens are supported. The topic must accept a plain
POST without authentication. No redirects or general push fallback.
If hints are unavailable, open the app with push enabled to check for
pending reminders. Disabling push stops local pickup. Revoke a retired
device so hints stop going to its last registered endpoint.

Use the full active pairing UUID as `pairing_id` on `schedule_reminder`.
Omit channel and recipient overrides. The agenda hides the text and
target. Recreate a reminder to change its target. Private delivery does
not secure the original chat, tool arguments or server storage.

All inbox calls use the HTTPS credential and origin rules above.
`POST /api/companion/pairing/reminders` sends a JSON object with
`endpoint` set to a UnifiedPush URL or null. It refreshes the hint
destination and returns an array of unexpired deliveries with UUID
`id`, `title`, `body` and ISO timestamp `expires_at`. The server queues each occurrence with a 24-hour pickup window,
then immediately attempts the content-free `{"type":"reminder_hint"}` push. Only the recipient can fetch it.
`DELETE /api/companion/pairing/reminders/{id}` acknowledges posting
and returns 204 even for an absent delivery. This is a delivery receipt
only. Expired entries are purged on enqueue or pickup.

## Done and Snooze (HC-05)

Use **Autonomy → Private reminders** on the trusted dashboard. Match the
short reference in the expanded phone notification. The dashboard lists
recent tasks by time and reference only. The title, body and recipient
stay off this surface. The dashboard refreshes on return and every 15
seconds while visible. A change there sends the same opaque hint to the
paired phone. Resume the app to reconcile if the hint gets lost.

The original agenda schedules the first delivery of each occurrence.
The server disables a one-shot in the same transaction that creates the
task. A posting receipt leaves the task open. Snooze sets one deadline
ten minutes after the server accepts the request. The next unpaused
autonomy tick after that deadline issues one new delivery ID with a
fresh 24-hour pickup window. This explicit redelivery is independent
of the original cron and its quiet-hours policy. Done clears the deadline
and private text, including when it races with a snooze. It affects only
that occurrence of a recurring schedule. The server retains the completion
record until inbox expiry. Expired tasks cannot be changed.

- `GET /api/companion/pairing/reminders` returns the recipient’s task history.
- Android uses the existing HTTPS reminders scope. Add `?snapshot=true`
  to the pickup POST to include posted deliveries and the extra fields
  `task_id` and `posted`. A successful snapshot omits done, snoozed and
  expired entries. Dismiss withdrawn notifications. Preserve posted
  ones without replaying them. Legacy pickup still returns unposted
  deliveries only.
- Send `POST /api/companion/pairing/reminders/{task_id}` with
  `{"action":"done","delivery_id":"<delivery UUID>"}` or action
  `snooze`. The response reports the current task and delivery IDs,
  `state` (queued, posted, snoozed or done), `created_at`,
  `snoozed_until` and `completed_at`. Retrying an old snooze returns
  current state without changing a newer delivery. Done is final for
  the task even when sent from a previous delivery. A missing, expired
  or other device's task returns 404.
- The dashboard reads redacted summaries with `GET /api/autonomy/reminders`.
  Its matching POST at `/api/autonomy/reminders/{task_id}` requires a
  same-host or allowlisted browser origin and rejects Authorization
  headers. Like the other dashboard controls, it trusts the local network.
  Origin checks alone cannot authenticate a non-browser client. Keep
  these routes private and expose only the protected pairing paths to
  remote phones.

## Room access (HC-12)

Use an updated agent and phone with the same trusted HTTPS origin.
Home Assistant must be configured on the agent. Its token stays there.
The agent reads states through REST and joins the area, device and entity
registries over the Home Assistant WebSocket. An explicit entity area
takes precedence over the device area.

Pairing alone grants no room access. Match the full phone pairing ID,
then run **one** of these local owner commands. Each replaces that
pairing’s previous room permissions.

```sh
# Read all entity states, names, rooms and automation timestamps.
docker compose exec agent python -m selene_agent.devices home PAIRING_UUID

# Read the same inventory and control only these example entities.
docker compose exec agent python -m selene_agent.devices home PAIRING_UUID light.reading switch.desk fan.ceiling

# Remove both grants while preserving identity and reminder permissions.
docker compose exec agent python -m selene_agent.devices home PAIRING_UUID --disable
```

Only grant inventory access to a personal device trusted with the full
household state. Check what each ID controls, including any group members
and automations triggered by a change. Review grants after renaming or
replacing devices. Grants follow the entity ID. Keep sensitive switches
out of the list. Scenes, scripts, locks and arbitrary services have no
write path here. The legacy dashboard, chat and tools still depend on
trusted network access.

The owner list shows `home_entities` as null (disabled), an empty list
(read only) or the exact IDs. `GET me` reports `home_read` and, when
the list has entries, `home_control`. The phone sends the original
credential to `/api/companion/pairing/home` only over HTTPS.

- GET returns `entities` and `areas_available`. Each entry includes
  `entity_id`, `name`, `state`, `last_changed`, `updated` (HA’s
  `last_updated`) and applicable room, unit, level and permission data.
  A registry outage leaves states searchable with room filtering suspended.
- POST accepts a single entity, its observed update timestamp and an
  explicit state. For example,
  `{"entity_id":"light.reading","expected_updated":"2026-12-20T09:00:00+00:00","state":"on","brightness_pct":60}`.
  Power uses on or off. For on, optionally supply a supported light
  brightness or fan `percentage` from 1 to 100. See the Home Assistant
  [fan feature flags and speed steps](https://contributors.home-assistant.io/core/entities/fan/)
  and [light color modes](https://contributors.home-assistant.io/core/entities/light/).
- A 200 includes `outcome` and a projected `entity`. A stale precondition,
  unavailable device, assumed state or lost capability yields `changed`
  without a write. A matching state requires no call. For a change the
  agent checks the grant again, issues one service call, then polls the
  same entity up to four times. Only a newer timestamp with the requested
  state and level gives `confirmed`. A mismatch gives `unconfirmed` and
  the last observation. HA state can change between reads. Confirmation
  covers HA’s report only. Check physical operation separately.
- A 401 rejects the pairing, 403 denies access, 404 can mean a removed
  entity, and 422 rejects invalid commands. Missing HA configuration gives
  503 and upstream failures give 502. After a timeout or lost response,
  refresh the inventory before deciding whether to send another command.

## Speaker playback (HC-13)

Use a paired phone and an individual Home Assistant speaker that fetches
HTTPS audio directly. The agent uses HA’s [media player actions](https://www.home-assistant.io/integrations/media_player/)
and [reported features](https://github.com/home-assistant/core/blob/dev/homeassistant/components/media_player/const.py).
The older Music Assistant announcement endpoint matches display names
and cannot verify which clip is playing. It remains separate.

1. Configure HA and set `SPEAKER_AUDIO_ORIGIN` in the agent environment
   to the HTTPS origin reachable by the speakers, for example
   `https://audio.example.org`. The certificate must be trusted by the
   selected speaker. This origin serves `/api/companion/pairing/audio/*`.
   Use one agent process for both media and phone requests. On the phone
   proxy allow request bodies up to 24 MiB and disable upload replay.
2. Follow the [HTTPS prerequisite](#https-prerequisite). At the trusted
   TLS proxy **replace** incoming `X-Forwarded-For` with the direct
   client's address. Verify that the agent sees each speaker’s distinct,
   reserved IP address. Keep paths, audio and headers out of logs and
   caches. Use a trusted LAN. The IP check depends on correct address
   assignment and proxy isolation. Never grant a shared proxy, NAT,
   relay, cast group or multi-room output. Verify the physical speaker
   and reassess after address, entity or grouping changes. Do not enable
   this route if the integration can silently forward audio elsewhere.
3. Grant only exact entity and address pairs to the phone. Each command
   replaces its whole list. Omitting the targets clears playback access.
   These are documentation addresses. Use the real speaker addresses locally.

```sh
docker compose exec agent python -m selene_agent.devices speakers PAIRING_UUID media_player.den=192.0.2.10 media_player.study=192.0.2.11
docker compose exec agent python -m selene_agent.devices speakers PAIRING_UUID
```

The owner list shows the assignments. `GET me` adds `speakers` when granted.
Room inventory and control grants remain independent. The phone sends
its bearer only to its paired HTTPS origin under `/api/companion/pairing`.

| Request | Result |
|---|---|
| `GET speakers` | Granted ID, name, volume percent and opaque revision. A null revision blocks playback. Only idle or on, unmuted, individual players with reported volume, set volume, play media and stop support qualify. A separate optional `wake_revision` permits a standby request. |
| `POST speakers/wake?entity_id=…&revision=…` | Empty body. Supply the wake revision. The agent rechecks the exact grant, address, Cast identity and state, then calls `media_player.turn_on` once. A fresh idle or on receiver with known volume and mute off returns a new row for review. No volume change or clip upload. Refresh the list after any failure. |
| `POST speakers/{play_id}?entity_id=…&revision=…&volume=…` | One phone-generated UUID per play. Body is the reviewed audio bytes with audio MIME type. Volume is 1 to 100 percent. The agent rechecks identity, revision and availability. If changing volume it requires newer matching HA state before issuing play once. The new level persists even if playback fails. |
| `GET speakers/{play_id}` | The same phone can read `play_id`, `entity_id`, `state` and `volume`. Only the matching URL, fresh HA playing state, confirmed volume and a speaker fetch give `playing`. Queued is pending. Physical audibility requires a live check. |
| `POST speakers/{play_id}/stop` | Withdraw future downloads. Cancel an unfetched, idle request or stop only the matching media on the exact player. A later idle report confirms stopped. A different track, lost status or ambiguous readback leaves the outcome unconfirmed. |

On a [Cast speaker](https://github.com/home-assistant/core/blob/2026.11.2/homeassistant/components/cast/media_player.py#L511-L527)
such as a Google Home Mini, `off` can mean no receiver app is running.
[Home Assistant hides the volume](https://github.com/home-assistant/core/blob/2026.11.2/homeassistant/components/media_player/entity.py#L676-L690)
in this state. The agent offers wake only for recognized individual
Google Home and Nest audio models in the HA Cast registry with turn-on
and playback support. Registry lookup failure leaves standby disabled.
Opening the picker never launches an app. **Wake speaker** can sound a
chime. It waits for the default media receiver on that same speaker.
Review the reported level before **Send and play**. Never grant a second
Music Assistant entity as a workaround for standby.

Media is held in process memory for up to two minutes, with at most four
uploads or staged clips. A random URL permits HTTPS HEAD, GET and single
byte ranges from the assigned IP after grant and state checks. The player
receives no phone credential. Revocation prevents subsequent requests.
Already downloaded audio can keep playing. Metadata expires after 30
minutes. Restarting the agent loses both. If a speaker rewrites media IDs,
reports no state or outlives the control window, check and stop it directly.

Use WAV, MP3, M4A, FLAC, Ogg audio or AAC that the chosen speaker supports.
The agent checks file signatures and forwards the original bytes. No
transcoding or fallback. A 409 requires fresh review. A 401 or 403 blocks
access. After a timeout check the play ID before sending anything else.
Use a short synthetic clip at low volume to verify the configured route.

## Memory access (HC-14)

Use the [HTTPS prerequisite](#https-prerequisite) and an updated agent
and companion. Grant access only on a private phone. Each grant covers
the **entire household memory collection**, including archived episodes.
Existing and new pairings start with memory access off. Choose one command
after matching the full pairing ID. Each command replaces the previous grant.

```sh
docker compose exec agent python -m selene_agent.devices memory PAIRING_UUID read
docker compose exec agent python -m selene_agent.devices memory PAIRING_UUID manage
docker compose exec agent python -m selene_agent.devices memory PAIRING_UUID off
```

`read` enables the suggestion count, memory layers, search, source text,
agent phase and recent memory reviews. `manage` also enables changes,
including permanent deletion. Check `devices list` for `memory_access`.
The identity endpoint reports `memory_read` and adds `memory_manage` when
applicable. Neither permission authorizes a phase switch, a manual
consolidation run or a bulk purge.

The protected routes live under `/api/companion/pairing/memory`.
Keep the legacy dashboard, chat, embeddings and Qdrant on a trusted
network. Their existing access rules are independent. Pairing alone
cannot secure those other paths. Keep request bodies and authorization
headers out of logs, disable automatic proxy retries and bypass caches.

| Request | Result |
|---|---|
| `GET /count` | Pending suggestion count only |
| `POST` to the base path | Set `section` to `proposals`, `L2`, `L3`, `L4`, `search` or `activity`. Pass the opaque `next` value as `cursor` for another page of up to 25 entries. Search uses `q` and one or more `tiers`. Activity includes phase and up to 20 memory reviews. Missing stats are unknown. |
| `POST /sources` | Supply the reviewed `id` and `revision` for archived and surviving sources plus a missing count. |
| `POST /change` | Supply one `action` and UUID `id`. Use a fresh ID for `add`. All other actions require the reviewed `revision`. Only `add` and `edit` take `text` (1–4,000 characters) and `importance` (1–5). |

The agent verifies the stored result. `approve` moves a pending L3
summary to L4. `reject` dismisses the suggestion and keeps the summary.
`demote` moves L4 to L3. `delete` permanently removes an episode or a
nonpending summary, including any source text archived in that summary.
Deleting an episode does not erase copies in existing summaries or chats.

Add and edit require the embedding service, qdrant-client 1.19 or newer
and Qdrant server 1.17.1 or newer for conditional writes. Edits replace
the vector and payload together, preserve tags and invalidate the L4 cache.
A 409 means the reviewed state could not be matched or verified. Reload
and review the current entry. After an interrupted write, check the
collection before making another change. A 401 or 403 blocks access.

## Automation access (HC-15)

Use the [trusted HTTPS setup](#https-prerequisite) with an updated agent
and Android app. Grant access only to a private owner phone. Match the
full pairing ID. New and existing pairings start with no automation
scopes. Choose one command. Each replaces all automation grants for that
pairing and invalidates outstanding reviews.

```sh
docker compose exec agent python -m selene_agent.devices automations PAIRING_UUID read
docker compose exec agent python -m selene_agent.devices automations PAIRING_UUID read --decide
docker compose exec agent python -m selene_agent.devices automations PAIRING_UUID manage --admin
docker compose exec agent python -m selene_agent.devices automations PAIRING_UUID manage --decide --admin
docker compose exec agent python -m selene_agent.devices automations PAIRING_UUID off
```

- `automation_read` covers household schedules and traces, including
  action arguments, rationale and results. Treat these as sensitive.
  Lists omit raw configuration, messages, event payloads, topic names,
  webhook bindings, private reminder text and approval proof.
- `automation_manage` adds scheduling. A phone with reminder scope can
  create a private reminder for itself. Editing an ordinary cron entry
  preserves kind, level, triggers and configuration. Private delivery
  is fixed. Other recipients' private entries are read-only. Act entries
  allow disabling only. Run now excludes private, one-shot, reactive and
  act entries. It honors quiet hours and the hourly limit.
- `--admin` adds `automation_admin` for pausing and resuming the household
  engine. Pause applies to future dispatch, including snooze pickup.
  The pause flag is in memory and resets on agent restart. It cannot
  override the environment kill switch.
- `--decide` adds `automation_decide` for a single run at a time. This
  works with read or manage. It does not grant any device controls.
  For approval, separately grant [room control](#room-access-hc-12) for
  each exact light. Declines require no light grants.

### Paired requests

Paths below are relative to `/api/companion/pairing`. Use the HTTPS
credential. Disable caching and request replay. Keep bodies out of logs.

| Request | Contract |
|---|---|
| `GET automations` | Status, control revision, permissions, agenda with allowed actions and item revisions, pending and recent runs, daily trigger counts |
| `GET automations/runs` | Last 50 matching runs with optional `kind`, `status`, `source`. Specify `kind=warmup` for maintenance runs |
| `POST automations/forecast` | Five-field `cron` in scheduler time. Returns the next UTC `next_fire_at` for review |
| `POST automations/change` | `action` of create, edit, enable, disable, delete or run with the item UUID `id` and current `revision`. Create uses a fresh UUID and no revision. Create and edit need `name`, `cron` and the reviewed `next_fire_at`. Set `one_shot` on create. Pause and resume take the engine revision alone with the action |
| `POST automations/runs/{id}/review` | Fresh trace and server time. An eligible review returns a short-lived proof bound to the phone, item and run revisions, plus evidence or a reason approval is blocked |
| `POST automations/runs/{id}/decide` | Supply the review proof and boolean `approved`. Check the returned run and every step |
| `GET reminders` | Unexpired tasks for this recipient, including snoozed and completed occurrences. No push registration side effects. Use the existing [outcome route](#done-and-snooze-hc-05) for Done and Snooze |

New parked plans capture the schedule definition and absolute deadline.
Proof expires after at most 90 seconds and never extends that deadline.
The claim and deadline check are atomic across dashboard and phone.
Approval needs an enabled act item, the act tier, an enabled and unpaused
configuration and explicit permission for `ha_control_light`. Only on
or off and optional brightness on distinct direct lights qualify. The
phone path checks each target and uses the same HA controller as Rooms,
including independent state readback. An error stops later steps. Earlier
effects may remain. A recorded decision alone does not confirm execution.

For a sensor prerequisite, set `confirmation_states` in the act config,
for example `{"binary_sensor.studio_motion":"off"}`. Use up to ten binary
sensors. Guarded plans require paired approval. A legacy approval attempt
blocks the run. Recheck state and last update before sending. Natural
language in the prompt or rationale does not create a sensor check or
enforce elapsed occupancy time. HA reads and service calls are separate.
An external change can still occur between them.

A 401 or 403 stops access. A 409 requires a fresh review. After a lost
response read the schedule or trace before taking further action. Creation
IDs survive one-shot cleanup, manual dispatch consumes the item revision
and a decision spends its proof. Never retry effects automatically. An
agent interruption after claiming can leave a run in progress. Check the
actual devices before intervening. Keep legacy LAN routes and the trusted
dashboard private. Their existing browser and notification proofs are
separate from these grants.

## Camera and people access (HC-16)

[All cameras](services/camera/runbook.md#first-run) lists Home Assistant
entities without a person sensor or worker. Dashboard still access is
shared by everyone who can reach the dashboard. It never grants phone
or kiosk access. Revoking it leaves existing paired access intact.

[Camera setup](../services/camera/README.md#dashboard-camera-setup),
profiles and [geometry edits](api-reference.md#camera-geometry-and-replay)
use trusted dashboard administration or a separate [phone setup grant](#phone-camera-setup).
The dashboard has no login. Keep it on a restricted operator network. Pairing, visit history, live
tiles and people review grant no setup authority. Pausing the shadow
worker leaves separately configured HA and kiosk playback in place.

Use only on an unlocked, personal phone. Pairing and room inventory alone
grant no photos. Each command replaces just the named grant. Match the
full pairing ID in Settings. The camera IDs below are examples.

```sh
docker compose exec agent python -m selene_agent.devices cameras PAIRING_UUID camera.entry camera.hall
docker compose exec agent python -m selene_agent.devices people PAIRING_UUID read
docker compose exec agent python -m selene_agent.devices people PAIRING_UUID review
```

- **Cameras** enables `camera_read` for the exact Home Assistant camera IDs.
  Open one at a time to request a current JPEG. A camera may return a
  cached still. Receipt time cannot establish capture time.
- **People read** enables `people_read` for **all household history**,
  including detections and their photos from every camera, profiles,
  access levels, notes and reference photos. This works independently
  of the current snapshot list. Keep it off for a camera-only phone.
- **People review** adds `people_review` to read. The phone can ignore
  unknown events, attach them to a profile or name a new profile. A
  legacy confirmation can add a reference for future recognition.
  Versioned review also allows correction, explicit reference addition
  and undo. This grant cannot set access levels, delete profiles, rescan
  or purge history.
- **Guided enrollment** is off on all starter roles. Enable it for a
  personal phone in Permissions and select individual Home Assistant
  cameras under **Camera snapshots**. This also requires **Review faces**
  and **People and detections**. Running the people command again clears
  the guided grant. Removing camera access stops capture on that camera.
  Existing suggestions can be reviewed with household review access alone.

To remove people and camera access while keeping the pairing, run both commands.

```sh
docker compose exec agent python -m selene_agent.devices cameras PAIRING_UUID
docker compose exec agent python -m selene_agent.devices people PAIRING_UUID off
```

### Private images and review

Use the [trusted HTTPS proxy](#https-prerequisite) for the following
routes under `/api/companion/pairing`. Disable request logging of private
IDs, image data and review bodies. Keep the dashboard, legacy `/api/face`
and `/api/cameras` routes, HA, database and face service private. Their
access policies are independent. These grants cover only the paired API.
The agent needs HA access for current views. History uses the face
service's tables in the shared PostgreSQL database. Images and reviews
use the corresponding service at `FACE_REC_API_BASE`.

| Request | Result |
|---|---|
| `GET cameras` | Granted cameras, reported availability, optional sensor and zone |
| `GET cameras/{entity}/snapshot` | One JPEG from the selected HA camera proxy |
| `GET people` and `GET people/{id}` | Directory with last named sighting and photo count, then notes and gallery metadata |
| `GET`, `POST people/{id}/gallery/v1` | [Coverage, suggestions, one voluntary still and a separate approval](api-reference.md#guided-enrollment). Guided capture uses the HA still, independently of shadow camera settings. |
| `GET people/{id}/images/{image_id}` | One JPEG after checking the photo belongs to that profile |
| `GET detections` | Newest first. Optional camera, state, limit from 1 to 200 and unknowns=true. Includes camera choices and can_review |
| `GET detections?unknowns=true&grouped=true&limit=100` | Best available view per unresolved subject with photo counts and optional small crops. Requires people read. |
| `GET`, `POST detections/{id}/related/v1` | [Compare and review selected appearances](services/face-recognition/README.md#grouped-reviews) or undo with people review. |
| `POST detections/cleanup/v1` | Preview counts with people review. Permanent deletion and rescans remain on the trusted dashboard. |
| `GET detections/{id}/snapshot` | Saved photo for this detection only |
| `POST detections/{id}/review` | Legacy only. Send action reject alone or confirm with exactly one person_id or new name. Verify id, review_state and person_id. Check embedding_contributed separately |
| `GET`, `POST detections/{id}/review/v2` | [Review the selected crop, label, correct, dismiss, explicitly add a reference or undo](services/face-recognition/README.md#versioned-detection-review). Both methods require `people_review`. |

Open a profile and choose **Reference coverage**. Ask the person before
taking a photo. Confirm the crop and source before saving the full frame
for future recognition. Closing a preview drops the local sample. The
server expires unapproved samples after one minute. **Skip suggestion**
removes a proposal while keeping the original event and name.

History includes activity with no usable face. Each event adds the capture
`outcome`, `quality_reason`, `snapshot_available` and `review_eligible`.
The [face service](services/face-recognition/README.md#detection-outcomes-and-review-eligibility)
checks the photo, any recorded digest and expiry. A mixed burst or
ambiguous match stays in Face events as `uncertain`. The `unknowns=true` filter
selects only eligible events before the page limit. The page's `can_review` reflects the phone grant.
On a review phone, **Review face** opens a fresh v2 preview for an
eligible unmatched event or a named match in Face events. Check the selected
crop and profile before confirming. Saving a label never adds a reference.
To learn from a named event, reopen it and confirm **Add reference photo**
when offered. A correction or dismissal can withdraw a linked reference.
**Undo last review** shows the prior identity and status and can remain
available without the photo. Read-only phones and older responses without
eligibility support browsing only. An unavailable photo returns 410. If the agent
cannot check availability, ordinary history remains readable with the
event flags off. Requests that need that check for the queue or a write
return 503.

JPEGs are limited to 8 MiB. The agent checks grants again before returning
image bytes. A lost response can leave a review applied. Refresh history
before considering another action. A two-minute claim serializes legacy paired
attempts for an unknown detection. A 409 means another review, a stale
event, changed or ambiguous evidence or a name conflict. The face service
checks the phone grant at write time and serializes
changes with dashboard edits and rescans. V2 requires the preview revision
and a unique request ID. Only an identical request from the same caller can
recover a current receipt. No v2 action falls back to legacy confirmation.
In **Needs review**, open the saved scene and choose **Related appearances**
to compare nearby events. Only the first photo starts selected. Check the
others individually and exclude any incorrect suggestions, including
the first. Confirm one existing name or ignore the selection. Undo the
selection promptly or reopen individual events from Face events. Suggestions
expire in two minutes. They add no recognition photos. **Preview cleanup**
counts ignored or all unlinked events for one camera or the whole home,
including events outside Needs review. The phone receives no deletion token.

A [dashboard rescan](services/face-recognition/README.md#managing-the-review-queue)
skips newer review decisions. Phones cannot start, control or apply rescans.
Revocation cannot recall a dispatched action or a photo already received.

## Phone camera setup

CAM-08g requires the [private setup integration](../services/camera/README.md#dashboard-camera-setup).
Only grant it to a trusted personal phone. It can start and pause shadow
processing, change exclusions, opt into bound microphone analysis, shorten
retention and add reusable profiles. It cannot change host exclusions,
physical devices, source references or recording permissions.
Use a fresh service ID when replacing a camera. Revoke the retired ID.

Under **Permissions → Camera activity**, enable **Camera setup**
(`camera_configure`) for this phone or its role. Add each exact camera
service ID under **Setup cameras** on the phone pairing (`config_cameras`).
Review the list and save. No starter role grants this. Removing the
permission clears its targets. The local owner command replaces the
list for an individual phone. Omit targets to clear it.

```sh
docker compose exec agent python -m selene_agent.devices camera-setup PAIRING_UUID demo_entry
docker compose exec agent python -m selene_agent.devices camera-setup PAIRING_UUID
```

On an unlocked phone, open **More → Camera setup**. Select a camera,
edit its [settings and shapes](../../havencore-companion-app/docs/mobile-design.md#camera-setup),
name the revision and preview it. With a keyboard, focus the selected
point and use arrows for 0.01 steps or Shift+Arrow for 0.001. Check X
and Y before leaving the editor. Review any exposed areas before
publishing. **Compare and restore** keeps the current geometry.
The setup revision names the shadow worker and its configured source.
Test the main or sub role to read an approved local file or
briefly open a [private RTSP feed](../services/camera/README.md#private-rtsp-inputs)
even while paused. Compare the requested role with the input shown
beside the dimensions. A role swap moves calibration
with the feed. HA labels report availability independently. Publishing
starts the preview and, with positive pre-roll, buffers main video in
memory. Dimensions alone do not establish continuous coverage.
**Pause shadow processing** needs a separate confirmation on the phone. It
stops the shadow worker. The physical camera, existing face service,
its routines and kiosk streams can continue. Existing routines can still
send alerts. Keep [agent alerts](#camera-alerts)
disabled for shadow sources regardless of the setup screen. If the result is
uncertain, refresh and inspect the active revision before taking further
action. Revoking a grant cannot cancel a write already dispatched.
The [paired API](api-reference.md#paired-camera-setup) never returns
camera media or household discovery results.

## Camera rules

CAM-10b is a dry run. It saves future choices without enabling live
delivery. On a trusted dashboard with [camera setup](#phone-camera-setup)
configured, open **Cameras → Setup & profiles**. Choose a service camera,
then **Rules and recipients**. Each camera starts with history only,
UTC and no recipients. Set the time zone, sleep schedule and quiet hours.
Add rules and choose the one to test. **Compare dry run** shows how the
same sample fares under both revisions. Expand a case to see why.
The example beside the save button shows the effective result. If quiet
hours hold Priority, the example stays in History. The comparison sends nothing.

**Check camera inputs before saving.** The agent uses the private
[visit read](../services/camera/README.md#agent-visit-reads) to check every
proposed rule against the current worker. If the worker emits dwell at
one and two seconds, a three-second rule stays in History. Choose an
available time or have the operator configure that exact timer for the
zone and class. Saving a rule cannot change capture settings. A missing
input can also change which rule wins, so one unsupported rule blocks
delivery for the whole policy. You can still save choices, change
recipients or withdraw consent. After correcting the inputs or restoring
the read connection, compare and save again. A successful check says
only that the worker is configured to produce those facts.

| Selection | What it permits |
|---|---|
| Edit rules | A personal phone with Camera setup for this ID can change rules and timing. It cannot see or select other devices. |
| Private alerts | A personal phone with Visit history for this ID can opt in. The invitation alone never enables alerts. |
| Public room alert | Approve only the generic text “Camera activity” for the current display assignment. Requires room alert authority. No image, audio, name or private details. Tablet consent and playback remain separate. |

Use the full pairing ID to tell similar labels apart. Review the selected
access list before saving. On a selected unlocked phone, open **More →
Camera rules**. Choose **Private alerts on this phone** and confirm opt-in
or opt-out. This choice applies to that phone and camera and clears draft
edits. Editing and accepting are independent. No push registration or
reminder grant is a substitute for this consent.

Remove a selection on the dashboard to withdraw it. Removing the underlying
phone permission also removes its selection. Regranting visit history
requires a new invitation and acceptance. Reassigning a room requires a
new public approval. Revoke access before retiring a camera ID and use a
new ID for a replacement. If a save is uncertain, reload the [current
revision](api-reference.md#camera-rules-and-recipients) before doing anything else.

## Camera alerts

CAM-10c and CAM-10d use separate [paired inboxes](api-reference.md#camera-alert-pickup)
for phones and shared displays. Delivery is off by default. Saving or
accepting [camera rules](#camera-rules) alone never starts it.

**Leave `AUTONOMY_CAMERA_ALERTS` at `{}` outside isolated tests.**
The updated agent [blocks shadow and replay alerts](services/camera/readiness.md#delivery-boundary).
Older agents could send them even with dry-run camera settings.
Only the [guarded pilot](../services/camera/README.md#single-camera-pilot)
can authorize a production writer. Existing face routines and household
automation alerts remain separate. Updated agents require the
[reviewed camera inputs](services/camera/readiness.md#what-a-preview-proves)
and a healthy writer. A degraded microphone can block even video alerts.

For an isolated rehearsal use [private visit reads](../services/camera/README.md#agent-visit-reads),
synthetic cameras and fake recipients. Keep legacy mirror inputs on the
existing alert path. In the [generated pilot test](services/camera/verification.md#policy-activation),
the dashboard selects recipients and an editor before pilot review.
Pilot mode has no setup catalog. An invited phone editor can review
against its private health report without changing the recipients.
The operator can select an exact reviewed policy revision in the agent
environment. For example,
`AUTONOMY_CAMERA_ALERTS='{"demo_entry":2}'` selects only revision 2 of
that camera, including its recipient choices. Review the policy **after**
consent. Every save or consent change advances the revision and stops
delivery for that entire camera until the operator reviews and selects
the new revision. An empty object disables the worker. Leave live
systems unchanged until a separate rollout.

- An optional `AUTONOMY_CAMERA_PRESENCE` names one HA `binary_sensor`
  reporting whole-house occupancy. On means home and off means away.
  Use a sensor with regular timestamps. Without fresh data only rules
  explicitly matching unknown mode can deliver. Sleep and quiet windows
  use the policy time zone. Autonomy pause and default quiet hours apply.
- Only an opted-in phone can register a camera wake-up endpoint. The
  trusted origin is `REMINDER_NTFY_ORIGIN`. Camera registration has its
  own storage. No reminder permission or general push registration is
  required. Leave the endpoint unset to rely on authenticated reads.
- An approved room gets only “Camera activity” through its own short-lived
  feed. Leave polling off without local consent. The [delivery rules](services/camera/design.md#deliver-camera-alerts)
  describe expiry, replacement and missed hints.

On an unlocked phone, **More → Camera visits** shows active alerts above
the visit filter. Tap an alert to open that visit. A digest opens its latest
visit. **Settings → Enable notifications** and Android notification
permission allow private notices with the configured UnifiedPush distributor.
The optional wake-up topic is registered separately for camera pickup.
Muting notifications leaves the in-app list available. Taps check the
exact delivery and current visit access. Old notifications cannot reopen
expired or withdrawn alerts.

### Public camera snapshots

1. Choose the display under **Rules and recipients**. Check the exact
   assignment and reviewed revision with `python -m selene_agent.devices list`
   in the agent. The display's `active_camera_rules` lists armed targets.
   A Kiosk role needs `alerts` for messages and `alert_camera` for snapshots.
2. For public images only, choose a Home Assistant entity whose entire
   view is safe for anyone by the tablet. Use a dedicated masked source
   where needed. Camera service masks do not apply to an HA snapshot.
   In an isolated stack the following example approves a synthetic view.
   Omit the final entity to withdraw it.

   ```sh
   python -m selene_agent.devices camera-preview PAIRING_UUID ASSIGNMENT_UUID demo_entry 2 camera.public_demo
   ```

3. On that tablet unlock **Owner settings → Display and screensaver**.
   Enable **Show camera activity for this room**. Optionally enable
   **Allow public camera snapshots** separately. Review **Pause alerts
   at night** and choose **Save and lock**. Existing automation previews
   and live tiles do not enable these switches.
4. Only activity observed after approval can offer **View camera**.
   A tap fetches current, silent snapshots until hidden, interrupted,
   dismissed or expired. A snapshot may differ from the original event.
   A new rule revision or display assignment requires fresh server
   approval. No visit history, face data, live stream or audio grant
   comes with this view.

## Visit history and evidence (CAM-08a)

[Enable the private read integration](../services/camera/README.md#agent-visit-reads)
only on a trusted network. The dashboard has no login. Enabling reads
makes all available history, including identities, sound labels and media,
accessible to dashboard users. The phone grants below apply only to the
[paired visit routes](api-reference.md#authorized-camera-visits).

On an unlocked personal phone, open **More → Camera visits** or select
**Visits** beside **Cameras**. Choose a camera, then a visit. Tap a still
or silent clip to load it. The [sequence](../../havencore-companion-app/docs/mobile-design.md#camera-visits)
remains available if the phone cannot play the recording. Leaving the
app closes the private view. The phone checks grants during use and
discards the page when access changes. It also checks the selected
recording after download and every ten seconds while open. If a mask
change, deletion or expiry withdraws it, the phone closes the media.
Use **Refresh** to check again. [Generated replay](../services/camera/README.md#record-replay-evidence)
and the [isolated pilot](../services/camera/README.md#single-camera-pilot)
support recording. Shadow still saves no visit media.

In isolated checks on the [dashboard](services/camera/verification.md#two-pass-dashboard)
and [personal phone](services/camera/verification.md#two-pass-phone),
one visit can improve even after activity ends. An open two-pass report
checks every ten seconds. Tap **Refresh visit** beside the camera on
the phone to check now. If a report check fails, the private view closes.
Reconnect and choose **Refresh** to check permissions and reload history.
On the dashboard, **Refresh** uses the last applied filters. A visit can
leave the results when a name changes. The two-pass worker saves no
media, offers no face review and sends no alerts.

- **Preliminary** shows first-pass tracks. **Improved** means a second
  pass has supplied more detail while the visit is open.
- **Closed** means activity ended. **Complete** means every current track
  has second-pass results. **Mixed** keeps some first-pass tracks.
  **First pass only** keeps the initial results. More detail may arrive.
  Check coverage gaps separately.
- The [report stage](api-reference.md#two-pass-visit-reports) can be
  absent on older services. Track counts and observation counts can
  differ. A track can have several observations and one person can
  appear on multiple tracks. A new track starts at its own first point.

On either screen choose **Show object paths** when available. Select a
subject and use **Play path**, the slider or **Text path timeline**.
Squares mark separate starts. The timer steps through measurements
evenly. Read the offsets for elapsed time. Gaps leave the intervening
movement unknown. The sequence lists zone crossings and, with people
access, face decisions and quality explanations for individual views.

Paths work without a recording. To seek a subject clip, open a permitted
silent clip first, then show paths. Only points for that subject within
the clip can seek it. The diagram uses preview coordinates. Timing is
approximate. Both clients recheck paths on playback and every ten seconds
while open. Earlier versions and withdrawn paths can leave just the
sequence. Shared displays have no visit history.

Look above the media for the latest gap and last visible observation.
The dashboard has no recorded alert decision for the visit. A phone can
show the current inbox outcome for that exact camera and visit. A digest
links to its latest visit. A posting receipt only confirms that the phone
reported posting a notification. An empty inbox cannot establish whether an
alert was sent, suppressed or received.

The [visit analysis API](api-reference.md#private-visit-analysis) is off by
default and has no Android control yet. With a [server profile](../services/camera/README.md#selected-visit-analysis),
an explicit request can summarize movement. Clip access also permits the
selected local appearance and doorstep checks. Opening a visit, granting
people access or opting into alerts does not start analysis. A possible
delivery or carrying hint cannot identify anyone.

Choose **Camera health** for the selected camera on the phone or
**Cameras → Health** on the trusted dashboard. The [report](api-reference.md#camera-health)
shows the last scan and sample, scan gaps and detector fallback above
the counters. Receiving frames can coexist with missed scans or an
offline sensor.
Refresh to check the latest status. The phone needs visit history for
that service ID. People access adds counts and rejection reasons from
copied recognition bursts. Sound access adds microphone diagnostics.
The dashboard also shows storage and message delivery service status.
This read starts no recording or analysis and gives no setup access.

**Cameras → Calibration** on the trusted dashboard runs a [simulation](api-reference.md#camera-calibration-simulator)
with example devices only. The dashboard has no login. The owner review
is a rehearsal and grants no authority to control a physical camera.
Neither phone nor kiosk has a calibration route.

Choose **Wildlife and activity recap** in **Camera visits** on a personal
phone or in **Camera visits** on the dashboard. Browse the last 24 hours for
one camera or choose **Earlier activity**. Open the source visits to check
an uncertain sighting. Visit history alone includes the grouped sightings.
Sound counts and **Show clip frame** follow their separate grants below.
This [recap](api-reference.md#wildlife-and-activity-recap) works without an
alert invitation. It adds no room access or delivery.

The [private question API](api-reference.md#private-camera-history-questions)
uses the same visit permissions on one camera. A selected person requires
people access. The server cannot tell who is holding a phone or infer when
they were away. This is a server feature with no Android question control
yet. Keep private questions out of ordinary chat and shared displays.

On the dashboard, use **Camera visits** to filter and expand visits.
[Split and merge](../services/camera/README.md#dashboard-visit-edits)
require a separate opt-in. This lets anyone with dashboard access change
visit grouping. Phone and display permissions cannot enable these edits.
**People → Face events** and the phone’s **Face events** show individual
face service events. That service still supplies **Needs review**. The
visit end reason “quiet” describes a lull in activity, independent of
alert quiet hours.

With [isolated visit review](../services/camera/README.md#review-generated-visits)
enabled, open a closed visit and choose **Review face** in the evidence
list or the dashboard still selector. Check the subject number and local
time on the selected crop, then the profile name and short ID before
confirming. On a personal phone grant both
visit history for that camera and people review. Anyone who can reach the
trusted dashboard can review. Only available full crops qualify. A poor
view or an unmatched score alone gives no action. Check the sequence
for a later match on the same track, an unavailable crop or a missing
review offer. Choose an existing profile to identify or correct this
sighting, or confirm dismissal to
clear its name and hide the crop. Dismissal is final. Check the updated
visit before making another change. This flow never trains recognition.

In **Permissions**, select the exact personal phone. Use individual
permissions or edit its role under **Camera activity**, then set the
targets on the phone. All three start off, including for Owner. Use
camera service IDs from the published settings, such as `demo_entry`.
Home Assistant entity IDs have a separate purpose. Keep service IDs stable
and remove grants before retiring or reusing an ID.

| Permission | Key and target list | What the phone can read |
|---|---|---|
| Visit history | `visit_read`, `visit_cameras` | Activity, measured object paths and gaps on the selected cameras. A route needs both cameras. Household `people_read` also reveals face decisions, crops and links based on identity. |
| Visit clips | `clip_read`, `clip_cameras` | Available silent recordings on a subset of history cameras |
| Sound labels | `sound_read`, `sound_cameras` | Sound events, times and scores on a subset of history cameras |

Choose up to 64 distinct IDs. No selection grants nothing. Saving a role
removal clears those targets across linked phones. For individual access,
the CLI replaces all three lists together. The second example clears them.

```sh
docker compose exec agent python -m selene_agent.devices visits PAIRING_UUID demo_entry demo_drive --clips demo_drive --sounds demo_entry
docker compose exec agent python -m selene_agent.devices visits PAIRING_UUID
```

The [recording API](api-reference.md#recorded-visit-playback) uses the
same history and clip grants for local event video and timed boxes.
Only people access adds names. The trusted dashboard has access to
all of these when private reads are connected. The [dashboard](#dashboard-event-recordings)
and [phone](#phone-event-recordings) players have been checked offline.
The new recording mode stays off.

The original `/me` scopes stay unchanged for compatibility. Use
`GET /api/companion/pairing/visits/access` for the current selections.
A shared display, snapshot permission or people permission alone has no
visit access. Nothing here enables recording or microphone analysis.

### Phone event recordings

In the [offline Android build](services/camera/verification.md#phone-recording-review),
open **More → Camera visits** on an unlocked personal phone. Select a
visit and tap **Open recording**. A silent event can be ready before
analysis finishes. The slider includes missing time. Playback pauses
at gaps. **Play next part** skips to the next available picture.

Choose **Path overview** to see one subject’s path on a paused picture.
Squares mark separate starts and arrows show direction. Use **Recorded
path timeline** to seek to a measured point. **Play** returns to video.
Turn on **Boxes** and **Labels** independently. Match numbers to the
text below the picture. Class confidence describes the object type.
Only a separate identification can supply a name for that pass.

After a change, reopen the recording. If playback fails, read **Sequence**
or try **Show object paths** with history access alone. Leaving the app
clears private media. See the [phone guide](../../havencore-companion-app/docs/phone-guide.md#snapshots-and-visits)
for older clips and refresh after an outage.

### Dashboard event recordings

In the [offline dashboard build](services/camera/verification.md#dashboard-recording-review),
expand a closed visit under **Camera visits**. If **Open recording** is
available, it loads a silent, paused picture. The event can be ready
before detailed analysis. **Play** starts clean. The slider measures time
from the start of the recording, including any missing video. Arrow keys
step by 100 ms. Page Up and Page Down move by one second. Playback pauses
at a gap. **Play next part** resumes at the next available picture.

- Choose **Path overview** to pause on a measured picture. Select a
  **Recorded subject**. Squares show separate starts and arrows show
  direction. Choose a row in **Recorded path timeline** to see that
  picture. **Play** returns to moving video.
- Toggle **Boxes** and **Labels** separately. Read the class confidence,
  any tentative animal or vehicle type and the measured video time in
  that segment below the picture. This percentage rates the object class.
  A name needs a separate identification. On narrow screens with large
  text, match the numbers above the subjects to the labels below.
- Reopen the recording after a report change. A failed check, loss of
  access or expiry clears the player. The visit sequence and **Show object
  paths** can still be available with history access alone.

## Operations access (HC-17)

Grant a trusted personal phone read access to the running chat provider
and household activity. Confirm its full pairing ID with the owner first.

```sh
docker compose exec agent python -m selene_agent.devices operations PAIRING_UUID read
```

Use the same command with `off` to remove access. New and existing
pairings default to off. The grant adds `operations_read` to `GET me`.
It confers no permission to change providers, run tools or read logs.

Use the [trusted HTTPS proxy](#https-prerequisite). Keep the dashboard,
legacy metrics and provider routes and log socket private. The grant
applies only to these reads under `/api/companion/pairing/operations`.

- `GET provider` reports the provider and model in use. A timestamp appears
  only when saved settings match that provider. The separate vLLM health
  probe does not determine which provider handles chat.
- `GET metrics` covers all household turn timings, the last 14 database
  dates, seven-day aggregates and top ten tools, and up to 50 recent
  turns. Recent activity includes timestamps, device labels, iterations,
  cache counts, tool names and durations. It excludes session IDs,
  messages, tool arguments and results. The server checks access again
  after querying. A failed section is null. If all three sections fail,
  the server returns 503.

The app reads reports on demand, hides them on pause and clears them
after two minutes. Revocation prevents subsequent reads. It cannot
withdraw data already received. Never enable the grant on a shared display.

## Kiosk upgrade and recovery

Update the agent before updating tablets in place. The registry adds
dashboard and editor fields to existing rows at schema initialization.
Keep the same HTTPS origin and check the full pairing ID, assignment,
area, dashboard revision, alert rules, manager and audio grants with
[`devices list`](#owner-commands). Keep that output private.

- **Voice already enabled.** Keep the current pairing and grant list.
  With both versions updated, [Ask Selene](#ask-selene-conversations)
  can handle follow-up questions. A previous single follow-up choice
  carries over. Repeated listening and public queries default off.
- **Existing HC-25 display.** Leave the pairing and assignment in place.
  Revision zero keeps the old room feed until an owner publishes. Use
  [Choose devices](#kiosk-editor-hc-27) and review the visible favorites,
  wake dependencies and controls on the tablet. The first publication
  retires both legacy lists and preserves the room, manager, alert rules
  and receiver grants.
- **New display.** Use a fresh invitation and local PIN for each tablet.
  To include alerts, [assign the rules](#household-alerts-hc-24) with the
  intended physical area before first publication. You can omit
  the legacy read and control lists. Otherwise let first publication set
  the area. Add the manager and receiver grants after assignment and
  confirm the local switches.
- **Later edits.** Use the editor for selection and control changes.
  The `devices display` command always replaces the assignment, even with
  the same area. It clears the dashboard, editor and manager and replaces
  all alert rules. Local preferences reset. After a deliberate reassignment,
  publish again and recheck the manager, receiver, wake and camera choices.

If a save times out or conflicts, restore connectivity and read the
current revision and tiles before editing again. A saved empty dashboard
is valid. An older agent cannot restore the retired lists. After a
rollback, restore a compatible agent and verify the published feed
before allowing changes. For revocation or a lost enrollment reply,
follow [tablet recovery](../../havencore-companion-app/docs/kiosk-design.md#upgrade-and-recovery).

## Shared display access (HC-19)

Use the updated agent and Android app on a trusted HTTPS origin. On a
dedicated tablet, open **Settings → Shared room display → Set up Kiosk**.
Confirm a new six-digit PIN, then open the lock and pair with a fresh
[invitation](#owner-commands). The display sends `"display":true` and
`"reminders":false` at enrollment. It accepts only `identity` and
`display` together. A new display has no room access. Phone credentials
cannot become display credentials and personal grants reject displays.

For a configurable dashboard, use the [kiosk editor](#kiosk-editor-hc-27)
after pairing. The following command is for a legacy room setup or a
deliberate reassignment. It replaces any published dashboard.

Use `devices list` and compare the full pairing UUID in owner settings.
Check the Home Assistant area ID and only choose entities whose name,
state and activity or playing title are safe for anyone in the room.
Choose individual lights and thermostats. A group can affect devices
outside the room. The following command uses synthetic IDs.

```sh
docker compose exec agent python -m selene_agent.devices display PAIRING_UUID kitchen \
  --read weather.local light.counter climate.floor sensor.humidity binary_sensor.window media_player.kitchen automation.porch \
  --control light.counter climate.floor
```

Each command replaces the assignment and resets the layout. Omit
`--control` to make a display read-only. Omit both lists for an empty
display. Use `devices revoke PAIRING_UUID` to retire a tablet. Leaving
Kiosk removes its local credential. Server revocation is separate.

- `GET /api/companion/pairing/display` returns the pairing ID, assignment
  UUID, area ID, room name and ordered readings. Specify up to 64 exact
  IDs. Lights, climate devices, sensors, binary sensors and media players
  must belong to that area. Explicitly named weather and automation feeds
  can be household-wide. The projection omits arbitrary attributes, media
  URLs, other rooms and unlisted entities. Registry failure hides the room.
  Measurements from sensors and weather providers age out after two hours
  without a report. Stable switch states can stay unchanged for longer.
- `POST` on the same route requires `assignment`, `entity_id`,
  `expected_updated` from the last snapshot and either boolean `power`
  for a light or numeric `target` for a thermostat. Both lists must name
  the device. The agent requires an available, reported state. It allows
  one step inside the reported range in heat, cool or auto mode when the
  [single target feature](https://github.com/home-assistant/core/blob/dev/homeassistant/components/climate/const.py)
  and step are present. It never changes HVAC mode. See the
  [Home Assistant climate actions](https://www.home-assistant.io/integrations/climate/).
- The agent checks the grant and area before sending and checks again
  after readback. A stale revision returns `changed` without a write.
  A matching request needs no write. After a write, only a newer, matching
  reading can yield `confirmed`. An `unconfirmed` result or a lost
  response means the device may have changed. Read again before acting.
  A 401 requires fresh enrollment. A 403 or 409 hides the room until the
  next authorized read. An accepted HA call cannot be withdrawn.

These checks protect the paired API. Keep legacy dashboard and chat
routes on a trusted network. The app PIN cannot prevent Android app
switching, clearing local data or access through another app.

## Remote display management (HC-25)

Use the updated agent and Android builds over trusted HTTPS. Pair the
phone and tablet separately and [assign the room](#shared-display-access-hc-19)
first. Match both full UUIDs with the IDs shown on the two devices.

```sh
docker compose exec agent python -m selene_agent.devices list
docker compose exec agent python -m selene_agent.devices manage-display TABLET_UUID PHONE_UUID
```

One personal pairing can manage several tablets. Each tablet accepts one
manager. The local list shows `managed_by`. The owner phone can now see
the tablet label, ID and area. In the tablet’s PIN-protected **Display
and screensaver** settings, enable **Allow remote management** and
choose **Save and lock** to share health and allow appearance changes.
On the phone, open **Settings → Phone pairing → Room displays**.
Check the area and ID suffix before sending. A matching report from
the tablet confirms a change.

To remove access, run the command with just the tablet ID.

```sh
docker compose exec agent python -m selene_agent.devices manage-display TABLET_UUID
```

Replacing the manager, assigning the room again or revoking either
pairing deletes the last report and pending request. Even granting
the same phone again requires fresh local consent. Turning the switch
off on the tablet stops local application of changes and clears the
server report on the next successful sync. Use the server command to
remove access immediately when the tablet is offline.

The [HTTPS contract](../../havencore-companion-app/docs/wire-protocol.md#remote-display-management)
checks the grant on each request. Enrollment and identity scopes stay
unchanged. Only screen brightness levels, idle delay and clock background
can be set remotely. No PIN, app exit, permissions, listening, camera,
playback, alert routing, quiet hours or HA access are granted. The agent
keeps the latest report only. See the [recovery checks](../../havencore-companion-app/docs/kiosk-design.md#remote-management-and-recovery)
before mounting a tablet.

## Household alerts (HC-24)

Use an updated agent and Kiosk app. Give each display its own
[room assignment](#shared-display-access-hc-19). Use the full pairing
UUID, even when two tablets have the same name. Run the command on
the server with the intended display’s ID and your own HA entities.
**This command replaces the entire assignment.** Set rules before
publishing a new dashboard. For an existing tablet, review
[what resets](#kiosk-upgrade-and-recovery) first. Include any legacy
reads, controls and alert rules you want to retain.

```sh
docker compose exec agent python -m selene_agent.devices display PAIRING_UUID kitchen \
  --read light.counter sensor.humidity --control light.counter \
  --alert reminder automation.bin_night "Take out the recycling" \
  --alert doorbell automation.entry_ring "Front door" \
  --view automation.entry_ring camera.porch \
  --alert security automation.gate_open "Garden gate opened"
```

- Choose up to eight distinct Home Assistant automations. Use one
  `--alert KIND AUTOMATION MESSAGE` per source. Keep each public message
  to 100 printable characters. Anyone at the screen can read it. Avoid
  personal details in messages and command history. No automation
  templates, names, arbitrary attributes or private reminder bodies
  are copied into announcements. An alert does not require `--read`.
- A `--view` must match a doorbell or security source in this assignment.
  It allows that one HA camera during the event, even if the camera
  is in a different area. Check the physical location and field of view.
  Anyone at the tablet can open it after local opt-in. This grants
  no phone camera inventory, history, profiles or face recognition.
- To send the same alert to another room, explicitly assign the same
  source to that display. Dismissal affects one occurrence on one
  display. To remove a view or alert, replace the assignment without
  it. Each replacement resets the layout and local opt-ins. Review
  the current rules with `devices list`.
- On the tablet, enable **Show alerts for this room** in **Owner settings
  → Display and screensaver**. Review night hours, enable previews
  separately if needed and choose **Save and lock**. Use separate
  test automations with synthetic messages when checking routing.

The [Android contract](../../havencore-companion-app/docs/wire-protocol.md#household-alerts)
uses the display credential over HTTPS. The server takes the latest
`last_triggered` from each enabled source. It must follow both assignment
and the last dismissal, and be less than 45 seconds old. A newer run
replaces the previous one. Each camera request checks the current event
before fetching a bounded HA JPEG and again before returning it. Keep
agent, HA and tablet clocks synchronized. These silent foreground
alerts can be missed during outages, pauses or quiet hours. Keep the
original alarm and notification paths in place.

## Android receivers and room requests (HC-21)

Use the updated single-process agent and trusted HTTPS gateway. Android
polls outbound. It never opens a listener or needs the public HA speaker
audio origin. New pairings have no playback rights. Match every full
pairing ID with the intended device before granting access.

```sh
docker compose exec agent python -m selene_agent.devices audio TABLET_UUID --receive
docker compose exec agent python -m selene_agent.devices audio SECOND_PHONE_UUID --receive --area study
docker compose exec agent python -m selene_agent.devices audio PHONE_UUID --area kitchen --send TABLET_UUID SECOND_PHONE_UUID
```

Each invocation **replaces** that device’s receiver permission, sender
list and optional personal area. Combine flags to send and receive on the
same phone. Omit all flags to clear these settings. The owner list includes
`audio_receive`, `audio_targets` and `area_id`. These grants are checked
directly by the receiver routes. They leave enrollment and the existing
`me` scope lists unchanged. Displays inherit their HC-19 area and can
only receive. Reassignment invalidates the session and local consent.
Room context does not grant inventory or control rights.

Enable **Receive room audio** separately on each receiver. Keep HavenCore
in the foreground. The owner chooses a local volume ceiling and whether
to silence incoming clips from 22:00 to 07:00. Use only trusted senders
and household-safe material. An authorized sender decides what is safe to
share. The agent cannot classify a recording’s contents. Private reminders,
chat and voice replies never enter this transport.

See the [Android contract](../../havencore-companion-app/docs/wire-protocol.md#android-receivers)
for room requests, receiver status, pickup and stop. Playback is independent
on each chosen device. No synchronization or offline delivery is promised.
The receiver stops on loss of contact. A sender going offline after submission
does not recall a clip. Stop locally if the sender cannot verify the result.

Run `python -m pytest -q tests/test_room_audio.py` in the test environment.
The tests use isolated pairing tables, a mock HA registry and synthetic audio.
Verify actual focus changes, device output, volume and stop latency with a
short nonprivate sample before using the feature in a household.

## Dashboard storage (HC-26)

The internal DeviceRegistry methods use the active display pairing UUID
and assignment UUID. Route owner edits through [publication](#dashboard-publication-hc-28)
so the agent checks editor authority and camera selections atomically.
The lower-level storage helpers below do not check owner permissions.

- `read_dashboard(pairing_id, assignment)` returns None for an assigned
  tablet without a publication. A SavedDashboard includes both IDs,
  revision and dashboard. An empty tiles list is an explicit publication.
- `save_dashboard(pairing_id, assignment, expected_revision, document)`
  validates a complete dictionary and returns the saved record. Use zero
  to create and the last read revision to replace. PostgreSQL checks the
  active assignment and revision in one update and increments the revision.
  Invalid documents raise ValueError. Either method raises DashboardConflict
  for inactive or mismatched bindings, and saves also conflict on stale
  revisions. Recheck authority and reload before editing again.
- The paired_devices row holds dashboard JSONB and dashboard_revision.
  HC-37 adds `dashboard_streams` JSONB for [camera continuity](#live-kiosk-cameras-hc-35).
  Reassignment and revocation clear all three in the same update. Layout
  edits leave room, management, alert and audio settings intact.

Version 1 in `selene_agent/utils/dashboard.py` accepts compact (default),
thin or scenic headers and up to 64 ordered tiles keyed by unique exact
entity_id. Selection implies read intent. Actions default to empty and
allow only distinct [actions for that domain](#display-controls-hc-33).
Check real HA capabilities and owner permissions separately.
Optional printable labels use 1–80 characters
and optional precision uses 0–6 decimal places.

Each tile supplies grids keyed by the same nonempty subset of "1" through
"4" (column counts). Each rectangle uses zero-based integer x and y,
positive width and height, at most six rows tall within 384 rows
(64 full-height tiles). Rectangles cannot overlap or cross a boundary.
Camera tiles need two rows and at least two columns when available.

```json
{"version":1,"header":"thin","tiles":[
  {"entity_id":"light.desk","actions":["power"],"label":"Desk",
   "grids":{"2":{"x":0,"y":0,"width":1,"height":2}}}
]}
```

## Kiosk editor (HC-27)

Update the agent first, then the tablet. HC-38 keeps the existing pairing,
local PIN, room, grants and dashboard. A new display still needs an
invitation. Unlock **Owner settings** with the six-digit PIN for this
tablet. On first setup open **Choose devices** and select its room if
unassigned. For a published dashboard, open **Edit dashboard → Choose
devices**. Review each control, then preview the result. **Save** returns
to Owner settings so you can enable local options or make another edit.
**Save and lock** returns to the shared screen.

Android verifies the PIN locally. The agent trusts the HTTPS display
credential to open an editor session for that pairing. Anyone with a
copy of that credential can open its editor. Revoke the pairing if
the credential is exposed. A phone, including the appearance manager,
cannot open a display editor. The locked feed and commands still use
only the published selection and approved actions.

Opening an editor replaces the prior session and any pending camera
choices. Closing it invalidates only the matching session. If the
tablet cannot report closure, the session expires after 15 minutes.
Reassignment or revocation ends access. Pre-HC-38 tablets still use
the legacy one-use exchange during an upgrade. A supplied legacy code
must match the pairing and be unexpired. Updated tablets omit it.

See [tablet setup and recovery](../../havencore-companion-app/docs/kiosk-design.md#owner-editor).

See the [wire contract](../../havencore-companion-app/docs/wire-protocol.md#kiosk-editor-hc-27).
The default catalog excludes cameras. Use the separate
[live camera list](#live-kiosk-cameras-hc-35) for individual selection.
Both lists exclude hidden, disabled and categorized registry entries.
They return metadata without state values, grants or arbitrary attributes.
The appearance manager cannot browse either list.

## Dashboard publication (HC-28)

Use the editor session above for initial assignment, migration and every
change to selected entities or controls. Choose a real HA routing area on
first assignment. Later publications keep that area. Owner reassignment
resets publication and editor access. Publishing clears the previous
room read and control lists in the same transaction. An older agent
reading those lists after rollback sees no devices. A saved empty
selection hides all dashboard readings.

Publish up to 64 exact, available catalog entries from any area, including
unassigned entities. Exclude groups and use the [individual selection
flow](#live-kiosk-cameras-hc-35) for cameras. A reported group
containing even one other entity is ineligible for publication, readings
and controls. A device may report itself alone. When changing access,
remove unavailable entries or wait for recovery. Existing selections can
still be rearranged, relabeled or reformatted with the display bearer
while a target is offline. The locked feed marks missing targets unavailable.
The [control grants](#display-controls-hc-33) are independent per device.
Refresh after a revision conflict and check actual state before retrying.

See the [paired wire contract](../../havencore-companion-app/docs/wire-protocol.md#kiosk-publication-hc-28).

## Display controls (HC-33)

Update both the agent and the tablet before granting new actions. In
the [owner editor](#kiosk-editor-hc-27) open **Edit tile** for each
device. Give the tablet only the actions everyone nearby may use.
Keep sensitive switches off shared displays. Existing grants stay
unchanged until the owner publishes a new selection.

| Exact entity | Available actions |
|---|---|
| Light | `power` and, for dimmable lights, `brightness` |
| Fan | `power` for supported directions and `speed` for adjustable fans with a reported step |
| Switch | `power` |
| Thermostat | `target` for a single temperature step |

Choose any supported subset. Selecting a device alone allows only
readings. The locked feed intersects the saved list with the current
capabilities. Level changes require the device to be on and reporting a
level, even if the tablet also has power access. A level request may
otherwise turn on a device. See the HA [fan actions](https://www.home-assistant.io/integrations/fan/)
and [light actions](https://www.home-assistant.io/integrations/light/).

Kiosk lights and fans use Home Assistant’s reported state even when
the integration sets `assumed_state`. The catalog, live tiles and command
readback all follow that estimate. A confirmed change means HA reports
the requested value. The physical device may lack feedback. Unknown or
unavailable entities, invalid timestamps and missing grants still block
control. Reopen the device list to fetch a fresh catalog after an update.

Send one [display action](../../havencore-companion-app/docs/wire-protocol.md#display-controls-hc-33)
per request with the exact entity ID, assignment, dashboard revision
and last update. The agent checks the registry, fresh state and
authorization before dispatch. Power uses explicit on or off. Speed
uses `fan.set_percentage`. Brightness uses `light.turn_on` with
`brightness_pct`.
Fan speeds follow the [ordered speed percentages](https://github.com/home-assistant/core/blob/dev/homeassistant/util/percentage.py)
for 2–100 steps. A three-speed fan accepts 33, 66 and 100 percent.

After dispatch only a newer matching read of the same device can confirm
the change. A revision change during the request invalidates the response.
Check the latest state before another action. A service call already sent
to HA cannot be withdrawn. There is no automatic retry.

## Published kiosk requests (HC-34)

Update the agent before the tablet. No new owner grant is needed. Typed
and spoken [kiosk requests](../../havencore-companion-app/docs/kiosk-design.md#requests-on-a-published-dashboard)
use the published selection and [per-action grants](#display-controls-hc-33).
The tablet resolves typed requests locally. [Ask Selene](#ask-selene-conversations)
uses the same selection for natural speech. Filters, scroll position
and layout do not change access.

After an explicit tap, each `POST /display` carries one exact command
plus `expected_area`. Use the reviewed HA area ID or an empty string
for an unassigned device. The entity area takes priority over the parent
device area. The agent checks current membership before dispatch and
after readback. A mismatch returns 409. Omitting this optional guard
keeps ordinary touch behavior. The field grants no access.

“All lights” can cover multiple rooms. Android shows the exact proposed
changes, then sends them individually in reviewed order. The agent
authenticates each request, checks the assignment, published revision,
individual action and fresh HA state, and rechecks access after the
readback. The first failure or uncertain result stops the sequence.
Earlier changes can stand. Reload the dashboard before another attempt.
Never replay a failed POST. See `tests/test_display_requests.py`.

## Ask Selene conversations

[Set up voice](integrations/companion-app.md#talk-to-selene-on-a-shared-tablet)
under the tablet PIN. An assigned display with **Allow voice
requests** uses the [paired conversation route](api-reference.md#kiosk-conversations)
when `GET /display` returns `voice_chat: true`. Older versions keep
the original room phrases. No new invitation or device grant is needed.

`POST /display/conversation` takes the display bearer, current
assignment and revision, local selection, question and up to six prior
question and answer pairs. The agent intersects the selection with a
fresh dashboard read. Kiosk uses local vLLM regardless of the dashboard
provider selection. The model gets the current room, names,
readings and actions for those devices. The prompt excludes cameras,
owner inventory and phone data. The agent bypasses personal sessions,
saved chat, long-term memory and unrestricted home tools. It checks the
pairing again before returning the reply.

A reply contains either short speech or proposed changes. Only an
allowed action on a current device can become a proposal. No device
service runs in this route. The tablet reviews the exact targets,
requires a tap and uses the usual verified [controls](#display-controls-hc-33).
A model can misunderstand a name, so check the room and intended result.

**After Selene speaks** controls automatic follow-ups. Closing the
panel discards the recent exchanges. **Allow online lookups** defaults
off. If enabled, Selene can send a query to one configured public
service per turn through
Brave Search, WeatherAPI, Wikipedia or Wolfram Alpha. Tool logs and the
remote service may retain search terms. The result can only produce a
spoken answer. See the [Android wire contract](../../havencore-companion-app/docs/wire-protocol.md#kiosk-voice)
and [setup](../../havencore-companion-app/README.md#ask-selene-in-kiosk).

## Live kiosk cameras (HC-35)

Everyone near a shared tablet can see a live view. Anyone at the tablet
can unmute a camera that has audio. Choose a low-resolution source
appropriate for that room. Use a video-only source if sound must stay
private. Follow the [Android setup
steps](../../havencore-companion-app/README.md#live-camera-tiles) to publish
each tile, then enable its local switch under **Live views on this tablet**.
Keep the existing [doorbell and security frames](#household-alerts-hc-24)
and [phone snapshots](#camera-and-people-access-hc-16) separate. Neither
permission enables continuous viewing, and a stream grants neither kind
of snapshot.

Use the [display editor](#kiosk-editor-hc-27) for that specific pairing.
Open the camera list separately and confirm each new camera individually.
The agent checks the exact HA entity and HLS capability before staging a
choice. Browsing and selection start no playback. The regular catalog
and bulk picker exclude cameras. Publish the chosen tiles with the
`stream` permission. Publication checks all additions against this
editor's staged IDs in the same database update that advances the
revision. Closing or replacing the session, saving, reassigning or revoking
clears the choices. An expired editor cannot publish them.

To revoke one view, remove its tile in an authorized edit and publish.
A camera-only removal works even when HA is offline. The tablet needs
a fresh individual selection to add the view again. Reassignment resets
the dashboard. To retire a tablet, use `devices revoke PAIRING_UUID`.
A change of revision, including a visual edit, invalidates previous
playback. Already delivered bytes cannot be recalled.

HC-37 records the earliest proven revision of each continuous camera
selection in the same update as publication. Only currently selected IDs
are stored. `GET /display` includes `stream_since_revision` on camera rows
when this record matches the assignment and revision, even if the HA
source is unavailable. The editor cannot set the field. A removal followed
by a new selection starts a new interval. Android uses this to [check
local consent after a missed revision](../../havencore-companion-app/docs/wire-protocol.md#camera-consent-across-dashboard-revisions).
Every playback request still needs fresh authorization.

The [paired HTTPS routes](../../havencore-companion-app/docs/wire-protocol.md#live-kiosk-cameras-hc-35)
require the active display bearer even for HLS keys. The tablet checks
local consent and visibility. The agent checks the assignment, revision,
published grant and HA source on playback, then rechecks access before
returning media. Stopping releases the session and rejects pending
responses. The agent keeps only temporary resource mappings in memory
for up to five minutes. A restart ends playback. The tablet starts every
session muted, including renewals. The speaker button controls local
playback only. There is no recording, talkback, recognition or Selene access.

Use [Home Assistant Stream](https://www.home-assistant.io/integrations/stream/)
with the agent's configured HA endpoint. The agent checks
[capabilities and requests HLS](https://github.com/home-assistant/core/blob/dev/homeassistant/components/camera/__init__.py)
over the HA WebSocket. It accepts [HA's single-rendition fMP4 playlists](https://github.com/home-assistant/core/blob/dev/homeassistant/components/stream/hls.py)
with AVC or HEVC video and optional AAC-LC (`mp4a.40.2`) in the same
fragments. The stream permission covers both tracks. Audio arrives at the
tablet even when muted. The agent serves complete segments, omits
low-latency parts and proxies local AES-128 key references. It rejects
redirects, external references, unknown playlist formats, audio-only
streams and separate audio renditions. Snapshot-only and WebRTC-only
sources cannot start HLS. Check the camera's stream format before retrying.
Keep HA and its logs private. The paired API returns only local resource IDs.

Run `tests/test_display_streams.py` with the [agent checks](development.md#companion-development).
Live camera compatibility, latency and tablet playback remain device checks.
