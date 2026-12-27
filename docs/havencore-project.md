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

**Cameras, 2026-12-24 UTC.** See the [current status](next-steps.md#camera-goals-and-status)
and [live checks](#device-checks). The owner reset the plan. Both
repositories use only real camera feeds or their actual recordings.
Use the real client for playback. If evidence is missing, report the gap.
Future handoffs contain only the chosen task. Companion `ff6eae0`
uses the same workflow. Checked the launcher from both repositories
and task selection against 50 previous queue revisions. The previous
queue is in Git at `bfbd9a4:docs/next-steps.md`.

### Earlier camera work

The shadow, pilot and visit camera work (CAM-04 to CAM-26, the Coral
detector, the visit database and the dashboard **Camera visits**, setup,
rules, health and calibration pages) was removed on 2026-12-24 in
favour of one always-on [camera worker](services/camera/README.md).
Its records and documents are in Git history.

#### Paired camera clean-up

Also on 2026-12-24 the 22 paired visit, rule, alert and setup routes,
their grants and CLI commands, and the Android screens that called them
[were removed](api-reference.md#removed-paired-camera-routes). The phone's
camera alert path was not kept: every part carried visit, rule or policy
fields. Event notifications were rebuilt on 2026-12-26 on the reminder
path (content-free push hint, then paired HTTPS pickup), which is
unchanged: see [camera notifications](companion-pairing.md#camera-notifications).
The owner turned them on for phones on 2026-12-26. The new Android build
was installed on the phone and the tablet the same day.

The agent no longer creates or reads these. They are left in PostgreSQL
for the owner to drop: tables `camera_alerts`, `camera_alert_visits`,
`camera_alert_submissions`, `camera_alert_cursor`,
`camera_policy_targets` and `camera_policies`, and the `paired_devices`
columns `visit_cameras`, `clip_cameras`, `sound_cameras`,
`config_cameras` and `camera_alert_endpoint`. nginx needs a reload to
pick up the shorter private-path match.

The Home Assistant [camera routines](services/agent/autonomy/cameras.md),
face recognition and kiosk live streams are unchanged.

### Dashboard coverage

The [Android inventory](../../havencore-companion-app/docs/mobile-coverage.md)
covers 19 dashboard pages and 123 action groups as of 2026-12-24, after
the [camera removal](#earlier-camera-work). The phone comparison covers
115 groups with 81 native, 14 partial and 20 open. Eight groups are
dashboard-only. The coverage script checked 155 method and path
references against the agent. Count the eight Android extras and nine
companion settings separately. The milestone counts below are historical.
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

- **Session pre-warm and a separate voice session, 2026-12-27 UTC.**
  A spoken greeting from the phone took 6.1 s because the phone resumed
  a 40-hour-old conversation and the model read about 3,100 uncached
  tokens of it at 500 to 600 tokens a second. The agent now
  [pre-warms a session's history](services/vllm/README.md#session-history-pre-warm)
  when a `/ws/chat` client binds it. The phone's assistant overlay and
  avatar keep [their own conversation](../../havencore-companion-app/docs/voice-assist.md)
  with a five minute idle timeout. Text chat is unchanged.
  - Rebuilt the agent image and recreated `agent` and `mcp-tools`, both
    healthy. Binding the phone's old session with no message logged
    `[prewarm]` at 31.0 s on the first try after the restart, a full
    cold read, and 139 ms on the second.
  - 1081 agent tests passed. `test_mass_tool.py::test_mcp_call_tool_list_players_null_include_hidden_reads_false`
    failed before and after the change.
  - Installed the Android debug build on the phone and the tablet. No
    spoken request was made afterwards, so the latency of a real voice
    turn and the new voice session are not yet checked on a device.
  - Open: Muse puts the date near the start of the prompt, so the first
    request of a day reads the whole prefix again, about 25 s. Several
    24 to 48 s first turns in `turn_metrics` since 2026-12-21 may be
    this. Not confirmed.

- **Ask Selene, 2026-12-23 UTC.** Deployed server `20f5b4c` from a
  clean export on the existing runtime. Recreated only the agent,
  ready in nine seconds. The new image is `agent:web-20f5b4c`.
  The previous image remains tagged `agent:web-46bedfe`. Both use the
  Compose source mount. Recovery must also account for mounted code.
  - 106 isolated agent tests, 63 intercepted browser tests and
    [496 Android tests](../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
    passed. Verified 171 agent files in the container and all 111
    dashboard files over HTTPS, including the visit playback
    update (removed on 2026-12-24). The new camera processor stays off. No grants or recording changes.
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

- **Camera notifications, 2026-12-26 UTC.** Built in the agent and
  deployed switched off: rebuilt the agent image for the dashboard and
  recreated only the agent. MCP tools, the camera worker and nginx were
  not touched (the paired path was already covered). 11 MCP servers and
  70 tools connected afterwards. The master switch is off and no phone
  holds the new **Camera notifications** permission. A replay in shadow
  over 115 stored events sent nothing; see
  [status](next-steps.md#camera-goals-and-status). The
  [contract for the Android app](companion-pairing.md#camera-notifications)
  is written; the app side is not started. No notification test, no
  speaker test, no client install.

- **Camera dashboard, 2026-12-23 UTC.** Deployed server `46bedfe` with
  new dashboard assets on the rehearsed agent runtime. Recreated only
  face recognition, MCP tools and the agent. Reloaded nginx. The switch
  took 35 seconds. All 15 services running, ten healthy checks, 11
  connected MCP servers and 69 tools. Verified live HA discovery over
  HTTPS and the synthetic calibration controls (removed on 2026-12-24).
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
- **Assistant announcements on displays, 2026-12-25.** Decision: the
  assistant is a separate room audio sender, allowed per display by the
  new `audio_assistant` grant, off by default. Speaker reminders and the
  new `speaker_announce` tool try Music Assistant first, then the display.
  Displays stay out of media and queue tools. Android is unchanged.
  Covered by agent tests with synthetic receivers. Not deployed. No live
  announcement has been played on the tablet yet. See
  [assistant announcements](companion-pairing.md#assistant-announcements).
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

**Removed, 2026-12-24 UTC.** The owner replaced the shadow, pilot and
visit work with the [live camera worker](services/camera/README.md).
See [earlier camera work](#earlier-camera-work) for what was removed and
what remains. Only the face recognition steps below are still in place.

**Phone playback, 2026-12-25 UTC.** Built on branch `phone-camera-events`
in both checkouts. The build with it was installed on the phone and
tablet on 2026-12-26; playback there is not checked yet. The server adds
five read-only [paired routes](api-reference.md#paired-camera-events)
and the per-camera [Camera events](companion-pairing.md#camera-events-on-a-phone)
permission, off for every pairing. The app adds the **Events** tab under
Cameras and people. Agent, dashboard and Android unit tests use invented
events. Real events were only read to check shapes: all 88 stored events
passed through the phone projection. Unverified until the owner deploys,
grants the phone and installs: decoding of the 3840 pixel clips on the
phone, seeking through the HTTPS gateway, gestures and rotation, a clip
on the recordings share and cutting a running clip on withdrawal. The
open follow-ups are under [camera follow-ups](todo.md#camera-service-follow-ups).

**Phone overlays, 2026-12-25 UTC.** Built on branch
`phone-event-overlays` in both checkouts. Installed on
2026-12-26 with the same build and not checked on the phone yet. The server adds one read-only route,
[`/camera-events/{event}/overlay`](api-reference.md#paired-event-overlay),
under the same **Camera events** permission: each subject's boxes over
time on the clip's clock, thinned, one box for a still subject, and the
camera's shapes while they are the ones the event was tagged with. All
88 stored events passed through it read-only: at most 16 kB (4.7 kB
with gzip), median 2.9 kB, 2,549 of the 4,287 points of moving subjects
kept. The app draws boxes, paths and zones over the clip in the page and
in full screen, with remembered layer chips and a highlight from each
subject card. Agent and Android tests use invented paths. Unverified
until the owner deploys and installs: alignment of a box on a moving
person on real clips of both picture shapes, after a seek, zoomed and in
full screen, and smoothness while playing.

#### Improve the existing recognition path


- [x] **CAM-01a — Persist explicit face outcomes and review eligibility.**
  Server. Align fresh and upgraded schemas, preserve source IDs and history, and
  test legacy no-face, null scores, deleted people, rejected and confirmed
  rows. Keep retention, cleanup and current public contracts unchanged.
  - Server, 2026-12-22. The [face service](services/face-recognition/README.md)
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
  - Server, 2026-12-22. [History and review](services/face-recognition/README.md)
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
  - Dashboard and Android, 2026-12-22. [Activity and Needs review](services/face-recognition/README.md)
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
  - Server, 2026-12-22. [Rescans](services/face-recognition/README.md)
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
  - Server, 2026-12-22. [Versioned review](services/face-recognition/README.md)
    separates labels and corrections from explicit learning. Use the
    [paired contract](../../havencore-companion-app/docs/wire-protocol.md#removed-camera-features)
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
- [x] **CAM-08d — Group Needs review by unresolved subject.**
  Both. Offer best crops, optional related appearances, per-item exclusions,
  undo and scoped cleanup previews. Test stale groups and permission changes.
  - Server and Android af12fe7, 2026-12-22. [Grouped review](services/face-recognition/README.md)
    uses saved face evidence. Tracker keys remain optional. Legacy bursts
    combine only identical crops. Deletion requires an unchanged dashboard
    preview. Synthetic checks
    passed 230 face, 868 agent, 32 browser and 399 Android tests, both
    builds, lint and 150 route references. No deployment, installation,
    hardware changes or real notifications.
- [x] **CAM-09a — Curate a diverse gallery.**
  Server. Measure coverage, limit duplicates, protect approved photos,
  quarantine uncertain additions and reconcile corrections with the index.
  - Verified in havencore, 2026-12-22. Synthetic checks
    passed with 239 face and 874 agent tests plus unchanged mobile coverage.
    Automatic learning and suggestions default off. CAM-09b can use the
    private [gallery read](services/face-recognition/README.md#gallery-coverage)
    and fresh v2 previews. No paired change, deployment, device access
    or real notifications.
- [x] **CAM-09b — Guide enrollment and review suggestions.**
  Both. Show missing conditions, selected face and source. Test voluntary
  capture, cancellation, separate consent and discarded samples.
  - Verified in havencore and Android `4e3849b`, 2026-12-22.
    [Guided enrollment](api-reference.md#guided-enrollment) uses a separate
    default-off phone grant and one HA still. Suggestions require review.
    Synthetic checks
    passed with 243 face, 876 agent, 42 Chromium and 419 Android tests.
    No deployment, installation, household media or real notifications.
    Camera alignment, TalkBack and physical checks remain separate.

## Device checks

**Cameras, 2026-12-24 UTC.** The deployed dashboard API reported six
available and seven disabled Home Assistant views. All three enabled
stills decoded in memory, two at 4608 × 1728 and one at 7680 × 2160.
Home Assistant may cache stills. This checks image access only.
The existing face service reported ready and connected to MQTT.
No images saved, service changes or notifications.

**Kiosk, 2026-12-23 UTC.** After the [Ask Selene rollout](#deployment-and-hardware-evidence),
the tablet held the screen awake on AC at 80 percent with charging
paused and Android Stay awake off. The full 30-minute timeout, touch
return, real voice timing, echo and TalkBack remain open. No changes
to the listening or lookup preferences.

**Earlier camera trials.** The front camera walks, CAM-16 comparisons
and USB Coral checks from 2026-12-22 and 2026-12-23 tested the shadow
and pilot code that was [removed on 2026-12-24](#camera-work). Their
records are in Git history. Current results for the live worker are
under [camera goals and status](next-steps.md#camera-goals-and-status).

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
| [Dashboard follow-ups](../../havencore-companion-app/docs/mobile-coverage.md#remaining-work) | Both | Track the 34 partial or open groups separately from HC-18–25. Android owns chat rendering, clear and paging. Server grants are needed for saved history, voice administration, Music Assistant, memory jobs, advanced routines, camera zones, profile changes, cleanup, provider switching and redacted logs. |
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
