# Camera owner walkthrough

CAM-13b · 2026-12-22 UTC · Dashboard at server `5c2faef` · Companion `3d3b299`

**An owner can follow a visit, inspect a gap and try a rule. It is harder
to tell which process is running, whether an unmatched visit face needs
review or whether an alert could leave the server.** Keep
the existing face service responsible for capture and review. Leave
`AUTONOMY_CAMERA_ALERTS` at `{}` outside isolated tests.

This is a walkthrough of the checked-out interfaces using independent test
responses. The two clients use different fixtures. A name, a visit clip
or an alert outcome on screen demonstrates how the client presents it.
The [production audit](readiness.md#clients-and-controls) describes what
the worker can actually supply. No deployment, installation, household
input, device access or notification was involved.

The [CAM-14i follow-up](#camera-controls-and-visit-decisions) and
[large text checks](#large-text-and-keyboard-focus) supersede the labels
and behavior below. The original captures describe CAM-13b.

## Dashboard first run

2026-12-23 UTC. The [first-run guide](runbook.md#first-run) supersedes
the starting point below. **All cameras** lists Home Assistant entities
directly. **Setup & profiles** is for optional shadow work. When that
service is missing the page points back to **All cameras**. The
[synthetic checks](verification.md#dashboard-first-run) include separate
views on one device, unavailable cameras and an old location.

## What the owner sees

The checks follow the goals for [setup](../../camera-plan.md#camera-setup),
[everyday use](../../camera-plan.md#everyday-use) and
[accessibility](../../camera-plan.md#accessible-by-default). The names in
backticks identify [repeatable captures](#repeat-the-review).

### Check a source

Dashboard **Cameras → Setup & profiles** (`setup`, `sources`) separates
discovery, approved inputs and the first local file sample. The pause
explanation names the services that continue. Phone **More → Camera setup**
(`start`, `inputs`, `pause`) separates settings, revision and confirmation.
Both protect the physical camera settings.

The dashboard promises “Recording and delivery stay off” and also offers
Pause in Rules, away from the setup explanation. Android shows “Active” and
“Test main stream” with 640 × 480 for a fixture. Its pause sheet names a
shadow worker without saying that existing face capture continues. Neither a
successful sample nor HA availability establishes continuous coverage or
alignment.

**CAM-14a follow-up.** Both clients now distinguish [private RTSP probes](../../../services/camera/README.md#private-rtsp-inputs)
from HA availability. The phone pause sheet also names continuing
face routines and displays. These changes were tested with synthetic
responses. The captures above describe CAM-13b.

### Exclude part of the view

In setup, open **Zones, exclusions and lines**. Both show a normalized grid,
fixed masks, editable points and undo. The dashboard shows the walk direction
and keyboard increments (`zones`, `walk`). Android labels its synthetic walk
and says it uses no footage (`zone`, `nudge`, `walk`).

This is a schematic. There is no check against the physical scene. At large
text the diagram and coordinates separate. Android explains tapping and
coordinates but leaves arrow nudging undisclosed. On the web the precise Y
value is clipped.

### Reconstruct a visit

Dashboard **Activity** (`activity`, `sequence`, `media`) shows duration,
filters, a possible route, grouped events, crop selection and user-controlled
silent playback. Phone **More → Camera visits** (`feed`, `detail`,
`sequence`) offers evidence on demand. Both distinguish a late event and a
coverage gap of unknown length in text.

The phone puts media and routes before the sequence. The 320 dp first sheet
shows no explanation of the gap yet. Neither client explains alert delivery
in ordinary visit detail. “Closed · quiet” describes how the visit ended.
It says nothing about quiet hours. The dashboard has grouping history and
optional split/merge. Rule filtering and the full correction history remain
goals.

**CAM-26b follow-up.** The [dashboard check](verification.md#two-pass-dashboard)
uses **Camera visits**. Look for the report stage below the activity
type. A closed visit can still improve. Compare the number of tracks
with the observations in **Sequence**. When the selected path changes,
check the subject and the new start before continuing playback.

**CAM-29 follow-up.** The [dashboard](../../companion-pairing.md#dashboard-event-recordings)
and [personal phone](../../companion-pairing.md#phone-event-recordings)
now have an offline check for **Open recording**. Compare the clean
picture with **Boxes** and **Labels**. The **Path overview** uses a
still from that recording. Inspect the timeline across separate starts.
A later pass can be unnamed even if the earlier one was identified.

### Decide whether to review

**People → Activity** on the dashboard (`detections`) and **Camera activity**
on the phone (`mixed`) show nine face events with one eligible review. Poor views
remain activity. **Needs review** (`inbox`) opens the exact selected crop.
Both confirmations (`label`, `crop`) explicitly separate labeling from adding
a reference. Canceling on the phone sent no write.

“Activity” also names the independent dashboard visit page. Phone **Visits**
and **Activity** are adjacent, with icons alone at large text. “Unmatched
face” appears in both visit detail and the review list. Only the existing
face service supplies the queue today. The phone list gives time and camera
before inspection, with no crop until requested. A visit score alone cannot
establish review eligibility.

**CAM-14e2 follow-up.** In [isolated replay](verification.md#visit-owner-review)
choose **Review face** for a full crop in a closed visit. Check the current
name, select a profile and save, or confirm dismissal. Both clients
reload that visit. Camera activity and Needs review keep their own events.
See the [updated review guidance](#camera-controls-and-visit-decisions) for missing offers.

### Diagnose coverage

Open **Cameras → Health** or **Camera visits → Camera health** (`health`,
`stalled`, `status`, `health-narrow`). Both distinguish missing readings
from zero, timestamp reports, identify mirrored face counts and explain
a stall. Both show CPU fallback and reduced rate.

“Receiving frames” can coexist with three scan gaps, a disconnected Coral and
a sensor offline in the dashboard fixture. On a narrow phone fallback is
below the first screen. There is no comparison with this camera’s baseline,
masked example or reversible recommendation.

### Test an alert

**Setup & profiles → Rules and recipients** or **More → Camera rules**.
Select Priority, enable quiet hours, compare and expand Away (`policy`,
`rules`, `recipients`, `comparison`, `explanation`). Both summaries show
History with Priority held by quiet hours. The dashboard shows the selected
phone waiting for opt-in. Android says comparisons send nothing and
activation is separate.

Expanded detail emphasizes “Priority”. On a small screen the effective
result, dry-run warning and save action can be screens apart. A preview
assumes matching input facts. It cannot establish a supported dwell
threshold, activation or delivery.

**CAM-14h follow-up.** The [updated comparison](verification.md#policy-activation)
checks the proposed rules against the worker’s configured inputs and
shows the effective result in expanded examples. The dashboard and
phone flag missing timers and an unavailable check before saving.
Keep recorded visit decisions and source or pause wording in CAM-14i.

## Priority fixes

Use these checks in the [queue](../../next-steps.md). CAM-13b changes
tests and documentation only.

1. **P0 · State what stops and what can still send.** CAM-13d blocks
   [shadow delivery](readiness.md#delivery-boundary) in the updated agent. CAM-14a and
   CAM-14i should identify file, mirror, HA status and stream sources,
   show the active processor beside its revision and scope every Pause
   control. Check setup, Rules and the pause receipt with independent
   legacy processing. An owner must know that face capture and existing
   routines continue. A sample should report what was actually read.
   Avoid a global assurance about delivery from a camera setting.
   The [isolated pilot](verification.md#single-camera-ownership) now
   guards both legacy triggers. Its operator pause and switchback
   remain outside dashboard and phone setup.
2. **P1 · Explain the decision at the point of action.** CAM-14h and
   CAM-14i cover the example and the actual visit. Keep the effective
   outcome, cause and “No alert sent” beside the expanded example and
   save action. Distinguish saving a policy, phone consent and server
   activation. Preserve the [unsupported timer warning](readiness.md#what-a-preview-proves).
   In visit detail, show a recorded decision or say it is unavailable.
   Never infer delivery from a preview, visit end reason or empty inbox.
3. **P1 · Identify the source of review.** CAM-14e2 and CAM-14i should
   distinguish visit history from face events in navigation and detail.
   State whether a review is available and why. Try a poor view, a
   usable unmatched face, a later match, expired media and a revoked
   grant. Require at most one authorized review, retain separate
   reference consent and give the owner a way back to the same visit.
4. **P1 · Keep labels and precision readable.** At 320 CSS px and 200%
   root text, `setup` shows “Locations” running under its neighbor,
   `zones` cuts off the end of 0.199 and splits Delete, `activity` splits
   the seconds in the time and `media` truncates the selected crop.
   The review controls stay at 13 px (Review face) and 15 px (Save label)
   at both root sizes. See the [CAM-14i2 fixes](#large-text-and-keyboard-focus).
   All 45 web captures reported zero horizontal overflow
   in `main`. A page width assertion misses these failures.
5. **P2 · Reduce scrolling and explain degraded coverage.** Surface the
   key gap, last usable observation and fallback reason near the visit
   or health heading. Keep counters available below. Compare running,
   stalled, stale and missing reports without implying a healthy camera
   from one fresh frame. Retain visible navigation cues at large text.
   Baselines, masked examples and physical alignment remain future work.

## Camera controls and visit decisions

CAM-14i · 2026-12-22 UTC. Both clients use the existing contracts. The
[owner guide](../../companion-pairing.md#visit-history-and-evidence-cam-08a)
and [phone guide](../../../../havencore-companion-app/docs/mobile-design.md#camera-visits)
describe the current screens.

| Where to look | What the result means |
|---|---|
| **Camera setup** | The revision applies to shadow processing. The dashboard adds worker status. The phone shows the configured setting. Check health separately. Local files, private RTSP streams and mirrored face service bursts have distinct labels. Home Assistant main and sub labels report availability only. A sample identifies the requested role, the input after any swap and dimensions. |
| **Pause shadow processing** | On the dashboard the scope stays visible in Rules. The phone asks for confirmation. Check the new revision and disabled setting on readback. Face capture, displays and existing routines continue independently. Those routines can still send alerts. Pilot controls remain separate. |
| **Camera visits** | Check the latest gap and last visible observation before the media. A lull can close a visit independently of quiet hours. The dashboard has no alert decision. On a phone, only a current inbox item for this camera and visit can show an outcome. A digest points to the last included visit. A posting receipt establishes only what the phone reported. |
| **Visit evidence** | An unmatched score or thumbnail cannot open a review. Look for **Review face** on a current full crop. The sequence can explain poor views, an identified sighting on the same track, missing media or no offer. An absent crop has no definitive expiry reason. After a confirmed label or dismissal the same visit reloads. A visit label adds no reference. |
| **Face events** and **Needs review** | These use the face service. On the phone the **Faces** and **Review** tabs retain visible names at large text. Reference consent remains a separate choice in Face events. |
| **Camera health** | A worker receiving frames can have scan gaps, reduced-rate CPU fallback or offline sensors. Read the last scan and sample separately. Missing and stale responses provide no current readings. Counters follow the summary. |
| **Camera rules** | The expanded example and save area show the effective result. Check the rule and reason for History, including missing inputs or quiet hours. Comparing uses synthetic activity. Saving a policy, consenting on a phone and enabling server delivery are separate. |

The intercepted dashboard build passed 52 tests. The 63 captures include
`shadow-scope` and `visit-summary`. Main content had no horizontal overflow
at 1366 or 320 CSS pixels, including doubled root text at 320. One
early run kept the Rules toggle selected after losing setup access.
The editor now clears that state. The tests also check failed pause
readback, offline and denied access, empty lists, a missing input
report, unsupported dwell and expiry while a crop is open.

The four [Android test classes](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
cover the same owner flows with synthetic HTTPS responses, including a
later match, withdrawn access and an unavailable crop. The narrow health
render shows CPU fallback and scan gaps above the counters. The visit
sheet shows the interruption before the still or clip controls. No live
inputs, rollout, installation, hardware trial or real notifications.

## Large text and keyboard focus

CAM-14i2 · 2026-12-22 UTC. Check these controls with the
[synthetic renders](#repeat-the-review).

| Task | What to check |
|---|---|
| Choose a destination | On the dashboard the four camera buttons wrap before labels collide. At 320 px they use two columns at default size and one at 200%. On Android, Tab visits **Cameras**, **Visits**, **Faces**, **Profiles** and **Review** in order. The selected tab stays distinct from keyboard focus. Enter on **Review** opens the face service queue. |
| Position a vertex | Focus the selected point and use Right, then Shift+Up. Read the full Y value of 0.199. Dashboard Tab moves through X, Y and **Delete** in that order. The phone lists the points before the two fields. Its synthetic preview contains the precise coordinates. |
| Check evidence | Read the local time including seconds. On the dashboard, Down changes **Still image** from the thumbnail to the crop. The closed selector wraps the media type, subject and time. The phone prints them under the selected media. |
| Check a profile | Read the name and short ID before confirming. The native web picker still handles arrow keys. With doubled root text, **Review face** grows from 13 to 26 px and **Save label** from 15 to 30 px. Escape returns focus to **Review face** without a write. |

The keyboard tests exposed a lost return path. Opening the dashboard review
disabled the button before the dialog could record it. The dialog now
keeps the background inert while the button remains available on close.
The tests measure text inside controls, check focus and exercise a long
profile name. Android checks tab bounds, text layout and visible coordinates.
The clients keep separate fixtures and use the existing grants. All 56
Chromium tests passed. The 96 captures showed no horizontal overflow
in the dashboard's main content.

## Repeat the review

From the server checkout, with the frontend dependencies and Playwright
Chromium installed, run the [intercepted dashboard tests](../../../services/agent/frontend/tests/dashboard.test.js).
They serve the build inside the browser, including synthetic API,
WebSocket and media responses. No development proxy is needed.

```bash
cd services/agent/frontend
npm run build
shots=$(mktemp -d)
CAMERA_RENDER_DIR="$shots" npm test
printf '%s\n' "$shots"
```

Compare `NAME-WIDTH-SCALE.png` at 320 and 1366 CSS px wide by 844 px
high, each with 100% and 200% root text. Check single controls at native
size. Include `setup`, `zones`, `activity`, `media`, `visit-profile`,
`inbox`, `profile`, `related` and `label`. The control assertions also run without
`CAMERA_RENDER_DIR`. Enter opened setup, discovery,
review, health and comparison. Right then Shift+Up
moved the selected vertex to 0.26, 0.199. Undo restored Y to 0.2.
From the expanded visit, Tab reached the still selector, Down switched
to the crop and Tab then Enter loaded a paused, muted clip. Tab from
the comparison heading reached Away and Enter exposed its explanation.

In the sibling Android checkout with JDK 17, SDK 35 and cached dependencies,
run the [phone tests](../../../../havencore-companion-app/docs/mobile-design.md#reproduce-the-camera-and-people-review).

```bash
./gradlew --offline :app:assembleDebug :app:lintDebug :app:testDebugUnitTest \
  --tests '*CameraSetupTest' --tests '*VisitHistoryTest' \
  --tests '*VisitorsTest' --tests '*CameraRulesTest'
python3 scripts/check-mobile-coverage.py
```

Debug assembly and lint passed with 11 existing warnings. All 131 tests
in those four classes passed. Coverage checked 20 pages and 181 distinct
route references. Compare `narrow-*.png` (320 × 680 dp, dark, 150% text)
and `wide-*.png` (800 × 1024 dp, light, default text) in
`app/build/reports/{camera-setup,visits,hc16,camera-rules}/`.
Android 35 Robolectric and mock HTTPS exercised the personal phone role
at both widths. The tests scroll to selected controls and request keyboard
focus. Enter opened health, returned to visits, opened detail, canceled
pause and labeling, tested a file and expanded Away. Right and Shift+Up
moved the selected point to 0.21, 0.199. Tab focused point two. Compare
`narrow-coordinate`, `narrow-selected` and `narrow-confirm` with their
wide equivalents. Check `visits/extra-large-tabs.png` at 320 dp and 200%
text for all five destinations. The phone tests use semantics for other actions.

The [release rehearsal](verification.md#pinned-release-rehearsal)
rechecked speaker selection, wall mode and visit revocation. See the
[Android results](../../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff)
for the wall listener fix and intermittent timeouts.

This sampled keyboard paths and visual states. Full keyboard traversal,
browser zoom, screen readers, TalkBack, dynamic system insets, a real
soft keyboard, physical reach, device playback and performance
remain unverified. There was no owner trial or accessibility certification.
