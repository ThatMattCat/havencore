# Cameras pages: design review

Reviewed on 2026-12-25 against commit `40718b4`. This is one of three files:

- `review.md` (this file): what is wrong with the pages today, in priority order.
- `proposal.md`: the proposed design, the shared patterns and the build plan.
- `mockup.html`: a click-through of the proposal. Open it in a browser.
  `screenshots/` holds pictures of it at 1920, 1440 and 390 wide.

Nothing in the repository or the running system was changed for this review.

## What was looked at

- **The deployed pages** at `/cameras`, in headless Chromium (the frontend's own
  Playwright), at 1920×1080, 1440×900 and 390×844 (touch), twice: once in the
  morning and again after the species, link and picture-verdict changes were
  deployed. Every request that was not a `GET` was blocked, and none was
  attempted. Ten real events were opened across the two passes: recognised
  people with and without vehicles, a night visit, back yard events with
  joined track pieces and a "Continues from" link, an event with saved faces
  and no name, vehicles-only events, empty events, and two events that were
  notable at the time. The camera picker, the household notes editor, "Who is
  this?", the Zones tab and the All cameras tab were opened too. Every
  screenshot of the real pages has been deleted.
- **The source** at `40718b4`: `services/agent/frontend/src/routes/cameras/`
  (`+page.svelte` 64 lines, `Events.svelte` 832, `Zones.svelte` 387,
  `Overview.svelte` 263, `zones.js` 90), the relay
  `services/agent/selene_agent/api/camera_events.py`, and the routes in
  `services/camera/haven_camera/live.py` and `archive.py`. Every code claim
  below was checked a second time against that commit, and all line numbers
  are for it.
- **The rest of the dashboard**, for its design language: Dashboard (home),
  Permissions, Devices, History, People, Needs review, Memory, Autonomy,
  Metrics and System, on screen and in CSS.

### The data the page has to serve

| | |
|---|---|
| Events stored | 88 in about 31 hours, so roughly 70 to 80 a day |
| Per camera | 76 front, 9 back yard left, 3 back yard right |
| Verdict now | 88 none (100%). In the morning it was 79 none and 6 notable of 85; the verdict rules were tightened during the day and the stored events judged again. No concern has been recorded yet. |
| Decided by | about five in six by a rule, the rest by the chat model |
| Contents | about 62 vehicles only, 36 nothing moving, 12 with a person, 1 animal only |
| Faces | 6 events with saved faces, 4 with a recognised name |
| State | 53 analysed with video, 35 empty (video dropped) |
| Stored | all on the share, roughly 100 MB for an event that kept its video |

At this rate the list passes 500 events in a week and 2,000 in a month. The
share is sized for tens of thousands.

Two things follow for the design. A normal day has nothing notable at all, so
"nothing needs a look" is the page's most common state and must be designed,
not left as an empty filter. And the interesting events are the few with a
person in them, whatever their verdict.

## Summary

The camera pipeline produces good, careful information: plain sentences about
where a subject went, an explanation for every joined track, a verdict with a
reason. The page then makes that information hard to reach. It is four
stacked cards built one feature at a time. An opened event appears in a card
far above the list the owner clicked in. The list gives a parked-car
thumbnail and the words "No concern" to nine events in ten and shows the few
that matter in the same size and place. Nothing can be selected. The
panoramic video is 300 pixels tall on a desktop and 92 on a phone. Half of
the buttons do not look like buttons because the pages never define what a
button looks like. And once more than 100 events are stored (88 are today), the older ones cannot
be reached at all.

None of this needs the pipeline to change much. It needs a list built for
"mostly nothing", an event view built for a very wide picture, the
corrections placed next to what they correct, and the dashboard's own
components.

## What works and should be kept

- **Plain words.** "On the street until 0:25, crossed onto the property at
  0:25." "Hidden or missed for 0.2 s; the person reappears 0.0 body lengths
  away." Verdict sentences. This is the page's best quality.
- **Nothing is hidden or deleted by a filter or a shape**, and the page says so.
- **Background jobs report progress** (re-tag, judge again) with counts per result.
- **No horizontal overflow** at any width tested, down to 390.
- **Text contrast is fine.** Every text colour in use is at least 5.5:1 on
  its background (muted on selected is the lowest).
- **Some care is already there**: thumbnails load lazily, the live picture
  stops refreshing in a hidden tab, list rows are keyed, status lines use
  `role="status"`.
- **The All cameras tab** (`Overview.svelte`) is well made: icons, 44 px
  targets, abortable requests, real empty and error states. It is the standard
  the other two tabs should meet.

## Findings, in priority order

Each finding says where it is, why it matters to this owner, and the fix.
"Proposal" points to the section of `proposal.md` that covers it.

### 1. An opened event appears somewhere else

**Where.** `Events.svelte` renders the event card (`{#if detail}`, line 546)
above the list card (line 694). `open()` (line 89) changes nothing about
scroll or focus.

**Seen.** At 1440 wide, clicking a card low in the list left the event's top
edge up to 2,770 px above the viewport (1,081 px for a card in the fifth row).
At 390 wide it was up to 11,368 px above: about fourteen screens. The only visible change is the card's border. The owner
must scroll up to see the event, then scroll back down and find their place
to open the next one. Checking six events means twelve long scrolls.

**Why it matters.** Opening events is the main thing done here. On a phone
this alone makes the page unusable.

**Fix.** List and event side by side on a desktop (the layout History and
Permissions already use). On a phone the event is its own screen with a back
button, like History. The open event goes in the URL. Proposal: "Layout".

### 2. The list is built as if every event mattered equally

**Where.** The `.grid` of `.event` cards (lines 750 to 774).

**Seen.** With the default filter the list shows 52 events. Every one says
"No concern" today, and each gets the same 258×204 px card. In the morning,
when six were notable, they were scattered through the grid in amber at the
same size. There is no grouping by day, no count of anything, and no order
other than time. "Hide events with nothing moving" removes 36 events but not
the forty or so where a car only drove past on the street, which are just as
uninteresting. The twelve events with a person in them cannot be told from
the rest without reading each card's third line.

Every thumbnail is cropped to 32:9 and shown at 240×68 px (the 8:3 back yard
picture loses its top and bottom). The same
parked car fills every front camera thumbnail, so events cannot be told apart
by looking. The subject that opened the event is a few pixels.

Cards in a row stretch to the tallest one and spread their lines to fill
it, so the same line sits at a different height in each card.

**Why it matters.** The owner wants to see what matters first and clean up
the rest. The page makes them read 52 cards to find the few with a person.

**Fix.** Rows, not cards. Group by day. Fold runs of quiet events into one
line that can be opened or selected as a whole. Give a notable or concern
event more room and its reason. Crop the thumbnail to the subject.
Proposal: "The event list".

### 3. Nothing can be selected, and delete fails silently

**Where.** `remove()` (lines 173 to 178).

**Seen.** Events are deleted one at a time: open the event, find "Delete",
confirm in a browser `confirm()` box that does not say which event. Clearing
yesterday's 40 quiet events takes 40 rounds of that.

`remove()` ignores the answer. `fetch` does not fail on an HTTP error, and
the code adds `.catch(() => {})` and then closes the event view. When the
worker answers 409 (the event is being moved or re-tagged) or 503 (the share
is away), the event view closes as if the delete worked and the event is
still in the list, with no message. `record()` (line 169) and `removeCamera()`
(line 225) swallow errors the same way.

The worker's delete (`live.py`, lines 1625 to 1641) runs inside the request,
one event at a time, with up to 60 s for the share. It does not check whether
the event is queued for analysis or being judged, so an event can be deleted
while the analysis process is writing into it.

**Why it matters.** Bulk clean-up is one of the owner's two explicit
requests. A delete that fails without saying so is worse on a share that can
be away.

**Fix.** Selection with a bulk bar, one confirmation that states the count
and the size, a background job with progress, and results reported per event.
Proposal: "Selection and bulk actions". Needs a worker route.

### 4. Only the newest 100 events can be reached

**Where.** `get('events?limit=100')` (line 67). The worker's `/events`
(`live.py`, line 1520) takes only `limit`, capped at 500. There is no paging
and no filtering on the server.

**Seen.** With about 80 events a day the list covers a little over one day.
Everything older stays on the share, uses space, and cannot be opened,
filtered or deleted from the dashboard. Counts such as "36 of 85 hidden" are
counts of the loaded page and will quietly become wrong at 100.

Both filters run in the browser over those 100 rows. A filter for "unknown
person" would say "no event matches" when the last unknown person was the
day before yesterday.

**Why it matters.** The owner asked for filters by content. Filters that
only see the last day answer a different question.

The worker keeps no index of what events contain. For each request it reads
one file per listed event: the whole `event.json` for a local event, a small
row file for one on the share. That is fine for 100 rows and is the reason
filtering and counting cannot simply be added to the route as it is.

**Fix.** Paging by cursor, filters and counts on the server, from a small
index the worker keeps in memory and updates as events change. Proposal:
"What the server has to provide".

### 5. The panoramic video is too small to see anything in

**Where.** `.stage video { width: 100% }` inside a page capped at 1100 px
(`+page.svelte`, `.page`).

**Seen.**

| Window | Front camera (32:9) | Back yard (8:3) |
|---|---|---|
| 1440 wide | 1068×300 | 1068×401 |
| 1920 wide | 1068×300 (584 px of the window unused) | 1068×401 |
| 390 wide | 327×92 | 327×123 |

The recording is 3840 px wide. A person who is 150 px tall in it is 12 px
tall on the phone. There is no zoom, no pan and no way to follow a subject.

The browser's own video controls cover the bottom 70 px. On the phone that
is most of the picture. The overlay's labels are drawn at a fixed 11 to 13 px
whatever the size of the picture: on the phone four zone names cover the
whole frame. The overlay canvas is sized in CSS pixels, so it is blurred on a
phone or a high-density screen.

The page knows when each subject is in view but shows no timeline. Each
subject row has a "Jump" button instead.

**Why it matters.** "Check who it was" needs to see the person.

Measured again after the latest deployment: the same.

**Fix.** A player with its own controls below the picture, a view that fills
the height and pans, "follow subject", a strip showing the whole picture
with the current window, and a timeline with one lane per subject.
Proposal: "The panoramic player". No server change.

### 6. Controls do not look like controls

**Where.** `Events.svelte` and `Zones.svelte` use `class="btn sm"` on every
button but style only `.btn[aria-pressed='true']` (`Events.svelte` line 791,
`Zones.svelte` line 371). `theme.css` gives `.btn` a minimum height, a weight
and a hover brightness, and nothing else: no background, border or colour.
Every other page defines its own button look in scoped CSS, and `theme.css`
resets `button` to no background and no border (line 33).

**Seen.** "Re-analyse", "Delete", "Close", "Jump", "Gap", "Judge again",
"Yes", "No", "Record 15 s now", "Add or remove a camera", "Household notes",
"Save notes", "Judge stored events again", "Remove", "Who is this?", and in
Zones "Add area", "Add line", "Save", "Cancel", "Edit points", "Delete" and
"Flip inside" are all plain 16 px text with no border, background or icon.
So are "Done", "Add", "Judge this event", "Add to gallery", "Re-tag this
event" and the new "the event at 15:42:59" link: about forty actions in all.
They are larger than the 13 px text around them, so they read as headings.
"Delete" sits between "Re-analyse" and "Close" and looks the same as both.

On the phone's event view 34 of 89 interactive elements are smaller than
44 px in one direction (41 of 130 on the busiest event seen). Checkboxes are 13×13 px.

At phone width the "Gap" buttons wrap to one letter per line
(`.joins li { flex-wrap: nowrap }`, line 814).

**Why it matters.** The owner cannot tell what can be pressed, and the
destructive action has no distinction at all.

**Fix.** One button, chip and field style for the whole dashboard, defined
once. Proposal: "Design system" and "Shared patterns".

### 7. Corrections are missing or far from what they correct

The owner wants to correct a wrong name, a wrong verdict and a wrong zone.

- **Wrong name.** A recognised subject has no "this is not them". "Who is
  this?" only adds a face to a person. The button sits under the face
  picture and wraps to a separate line from the subject it belongs to.
- **Wrong verdict.** "Was this right?" takes Yes or No. It cannot record
  what the verdict should have been, which is what would help tune the
  prompt. The note is saved only when Yes or No is pressed, so a note typed
  on its own is lost. An answer cannot be removed (the API allows it).
  "Was this right?" is also offered on "Nothing moved in this event", where
  there is little to judge.
- **Wrong zone.** There is no way from an event to the Zones editor. The
  owner must switch tabs (which closes the event, see finding 9), choose the
  camera, and find the same event again in a list of times.
- **Wrong species.** The species is the subject's title, and its confidence
  and source are appended to the grey detail line (line 625). There is
  nothing to press.
- **Wrong link.** "Continues from the event at 15:50:05" and "Probably X,
  carried over from the event at 15:42" cannot be confirmed or refused, and
  the carried line is not a link to the event it names (line 632).

**Fix.** Each subject is a card. Its name, its place and its kind each carry
their own correction. The verdict panel asks "Right" or "Wrong, it should
be…". Proposal: "Subject cards" and "Verdict panel". "Not this person", the
corrected level and the species correction need small worker routes.

### 8. Subjects are listed in analysis order, with diagnostics mixed in

**Seen.** In the event with a recognised person and six vehicles, the six
cars come first and the person last, below the fold. One real event has 54
subjects (most are parked cars, hidden behind a checkbox).

Each row is one wrapped line that mixes what the owner cares about with what
a developer cares about: "12.9 s in view in 3 joined pieces · match 0.99 ·
best 2 of 82 usable faces from 260 frames". Join rows read "Joined (strong,
0.92): Hidden or missed for 0.2 s; the person reappears 0.0 body lengths
away, clothing colours alike 0.82". The words "Clear" and "Fluent" (the
camera maker's names for its two streams) are in more than twenty of the
page's texts: "Clear analysed", "Clear connected", "Fluent boxes", "Original
Clear file", "5.7 s of Clear in memory (8.8 MiB)". Raw event ids appear in
pills ("Recording 2026…-front").

**Fix.** People first, then animals, then vehicles that touched the
property, then the rest. Say "recorded", "analysed", "full quality". Put
scores, frame counts and join strengths behind "Details". Proposal:
"Subject cards" and "Words".

### 9. Nothing is in the URL, and switching tabs throws state away

**Where.** `+page.svelte` keeps the tab in `let tab = $state('events')` and
mounts one of three components. `Events.svelte` keeps the filters and the
open event in local state.

**Seen.** Reloading returns to the Events tab with default filters and no
event open. Going to Zones and back closes the event and resets the filters.
The browser's Back button leaves the page instead of closing the event. No
event, filter or tab can be linked to, so a notification or the phone app
cannot point at "this event". History (`?entry=`) and Devices (`?domain=`)
already keep their state in the URL, and People uses real routes for its
four pages.

**Fix.** Real routes for the views, `?event=` for the open event, and the
filters as query parameters. Proposal: "Information architecture".

### 10. An open page costs a lot while doing nothing

Measured on the deployed page:

| What | Cost | Why |
|---|---|---|
| Live picture | 94 KB every second, about 5.6 MB a minute | Refreshed by a timer (line 440) while the tab is visible, also when the picture is scrolled off screen or has not changed. The back yard cameras produce one new picture every 3 to 4 s. |
| Event list | 54 KB every 4 s | `refresh()` runs on a timer (line 439) even in a hidden tab, with no guard against two running at once, fetches all 100 rows and replaces the array. The array is deep reactive state, so every row is wrapped and compared again each time. At 500 rows this is about 350 KB each time. |
| Thumbnails | 108 to 314 KB each, about 10 MB to scroll the default list | Each is the full 1536×432 picture shown at 240×68. No resized version exists. The worker sends no `Cache-Control` for them, the relay drops `ETag` and `Last-Modified` and forwards only `Range` from the browser, so nothing is cached between visits. A thumbnail of an event on the share is read from the share on every view. |
| Overlay | Redrawn 60 times a second | `draw()` (line 368) re-arms itself every frame from mount, also with no event open or the video paused, and walks every shown track's points each time through reactive proxies. One real event has 3,148 points. |

**Why it matters.** On a phone on mobile data this is hundreds of megabytes
an hour and a warm battery. It also competes with the video for the share.

**Fix.** Refresh the live picture only while it is on screen and only when
there is a new one. Ask the list for changes since a cursor. Small cached
thumbnails. Draw the overlay when the video's time changes. Proposal:
"Performance budget".

### 11. The first screen is the live picture and its diagnostics

**Seen.** The Live card (443 px) and the Cameras card (74 px, for one
button) come first. The first row of events starts at 820 px on a 900 px
tall desktop window and at 1,049 px on the phone, below the first screen.
Under the live picture are three lines of stream sizes, megabytes in memory
and reconnect counts. Opening a back yard event leaves the live card showing
the front camera.

**Fix.** Events first. Live pictures get their own view and a one-line
status strip on Events. Stream diagnostics move to Settings. Proposal:
"Information architecture".

### 12. The pages do not use the dashboard's design language

| | Rest of the dashboard | Events and Zones |
|---|---|---|
| Panel | `--panel`, 1 px `--edge` border, 17 px radius | `--surface`, no border, 14 px radius |
| Page width | up to 1510 px (home), 1210 (Permissions) | 1100 px |
| Buttons | filled, bordered or danger styles | plain text (finding 6) |
| Status colours | `--mint`, `--amber`, `--danger` | `#7be08a`, `#ffb86b`, `#ff8f8f`, `#ff5d5d` typed in place |
| Headings | 17 px with an accent icon | 16 px, no icon |
| Icons | Lucide throughout | none |
| Master and detail | side by side (History, Permissions) | stacked cards |
| Views | routes (People) or `?param=` (Devices) | local state |
| Empty and error states | icon, sentence, action | a line of red or grey text |

The three tabs of the one page are in two visual systems: All cameras looks
like the dashboard, the other two do not.

**Fix.** Rebuild on the shared tokens and patterns. Proposal: "Design system".

### 13. Races and smaller state bugs

- `open()` (line 89) sets `selected` at once and `detail` when the request
  returns, with no check that the answer still belongs to the selected
  event. Two quick clicks can show event A under event B's highlight. While
  loading, the old event stays on screen under the new selection, with no
  loading state.
- When the answer is an error (the event was deleted or pruned, or it is on a
  share that is away: 404 or 503), `open()` clears the event view and shows
  nothing (lines 94 to 96). The row stays highlighted with no message.
  Following a "Continues from" link to such an event makes the open event
  vanish with no way back.
- The camera's zones are fetched after the event is shown (line 97). Until
  they arrive the previous camera's zones are drawn on the new event, and the
  "zones changed, re-tag" line can flash wrongly.
- When the open event's state changes, the poll calls `open()` again
  (line 72), which clears a note the owner is typing under "Was this right?".
- "Jump" (line 627) and "Gap" (line 646) throw when a subject has no usable
  track points.
- `FACE_RESULTS` (lines 303 to 312) has the key `conflicting_views` twice.
  The second silently wins.
- The end of a re-analysis is inferred from the poll: the event was seen
  being analysed and no longer is, or 15 s passed with an empty queue
  (lines 73 to 82). A job that starts and ends between two polls is reported
  as finished after 15 s whatever happened, and "Re-analysis finished" is
  also shown when the analysis failed.
- Zones: "Cancel" discards every unsaved shape at once with no question.
  Switching to another tab with unsaved shapes discards them silently too.
- Zones: choosing a camera has no guard against a slow earlier answer
  (`Zones.svelte` lines 49 to 61). Two quick clicks can show camera A's shapes
  under camera B, and "Save" then stores them on B.
- Zones: while drawing, Enter on a focused "Cancel drawing" button finishes
  the shape instead (lines 150 to 157). The re-tag progress loop is not
  stopped when the tab is left, and a failed poll leaves "Re-tagging x of y"
  on screen for good (lines 174 to 185).

### 14. Accessibility

| Area | State today |
|---|---|
| Contrast | Text passes (5.5:1 or better). Controls have no boundary at all (finding 6). Overlay boxes are 2 px lines in fixed colours over daylight video. |
| Keyboard | Everything can be reached with Tab, but only with Tab: 50 stops to pass the list. No shortcuts. Opening an event moves neither focus nor scroll. The overlay cannot be used to choose a subject. Zone corners can only be dragged with a pointer; drawing has Enter, Backspace and Escape. |
| Labels | Selects and inputs are labelled, except the new person "Name" field (line 666). An event card's accessible name is its whole text. Information that exists only in `title` cannot be reached by touch or keyboard: the verdict reason on quiet cards, face scores, the reason for a link between events, which sensor a pill stands for, what the pictures showed (list row), what "Pictures checked" means. |
| Colour alone | A sensor that is on differs from one that is off only by a green fill. |
| Target size | 34 of 89 controls under 44 px on the phone event view (30 of 33 on the Zones tab). Zone handles are 16 px circles on a picture 92 px tall. |
| Announcements | Notes use `role="status"`. Opening an event, a finished re-analysis in another event and a failed delete announce nothing. Close, Delete, Done, Cancel and following a link remove the pressed button and move focus nowhere, so it falls to the page body. |
| Reduced motion | The global rule removes transitions. The live picture still changes every second with no way to hold it other than a checkbox in the card header. |
| Time zone | The list and titles use the browser's time zone. Event ids, the verdict sentence and the new "event at 15:42:59" links use the home's clock. In a browser set to another zone one page shows two clocks. This review saw "4:29 PM" above a picture stamped 08:29. |

### 15. Zones tab

- It cannot be reached from an event with that event's picture (finding 7).
- The picture is 327×92 px on a phone. Drawing a driveway there is not possible.
- The "Picture" list offers the newest 60 stills of the newest 500 events by
  time only. The useful ones are those with a subject on the driveway.
- Shapes are named and typed in a list under the picture, away from the
  shape. Deleting a shape is immediate, with no undo other than "Cancel",
  which discards everything.
- After a save the offer to re-tag is a sentence with two text buttons.

### 16. All cameras tab

It lists every Home Assistant camera entity, including disabled ones, with
entity ids, in order to share stills and set routine locations. The Events
tab has a second, different camera list ("3 watched") with its own
add and remove picker. Two lists with different meanings on one page is
confusing. Both are settings, used rarely.

**Fix.** One Settings view: watched cameras first, then stills and locations.

### 17. Household notes and storage are in the wrong place

"Household notes" is a toggle button in the event list's filter row. It
opens an editor inside the list card, with "Judge stored events again", a
job over every event. Progress shows only while the panel is open. The share's
state is a line of grey text under the live picture, and on an event card it
is the words "share unavailable" at the end of a detail line. An event on a
share that is away does not open at all: the card is highlighted and nothing
else happens.

**Fix.** Notes and storage in Settings. Share state as a banner on Events
when it is away, with affected rows marked and their actions disabled with
the reason.

### 18. No loading, empty or error design

Until the first answer arrives the page says "0 watched" and "No events yet",
which is false, and it says the same next to "Camera worker unavailable" when
the worker is down. That message is one red line. "No event matches this
filter" is a grey sentence with no way forward. There is no state for the
common case, a day on which nothing needed a look. The home page shows the pattern to
follow: "Loading…", then content, or "Unavailable" with Retry.

### 19. No tests for Events or Zones

`tests/dashboard.test.js` has fixtures and interaction tests for the People
pages and the All cameras tab. For Events and Zones it only checks that
`/cameras` does not overflow. There are no `/api/camera-events` fixtures.
About 1,200 lines of interface, changed in eleven commits within two days by
different agents, are unchecked. The todo list says of the latest change:
"The Events tab changes were not checked in a browser."

## How the three newest additions fit the current layout

Commit `5f38523` added three things. Each is correct and each makes the
current layout worse, because the layout has no place for them:

- **Species** is appended to the subject's grey line: "… · species high
  confidence, by the detector and the chat model (the detector said bear)".
- **Links between events** are a sentence in the subject row with a button
  labelled "the event at 15:42:59". Following one opens the other event in
  the same far-away card. There is no sign in the list that events belong
  together.
  A link whose event is outside the newest 100, or hidden by a filter,
  highlights nothing. The time in the link comes from the event's id (the
  home's clock, no date); a carried name can come from another day.
- **The picture verdict** adds a "Pictures checked" pill and a second
  paragraph inside the verdict box, between the reason and "Judge again".
  The line above still says "Judged by the chat model" or "Decided by a rule"
  from the first verdict, also when the pictures changed the level.

The proposal gives each a place: species is the subject card's title with a
correction, links are a chain at the top of the event and a bracket in the
list, and the picture verdict is a second line in the verdict panel with the
first verdict behind "Details".

## Code: `Events.svelte` and how to split it

### What it is now

`Events.svelte` is one component of 832 lines:

- 459 lines of script with 34 `$state` variables, 12 `$derived` values,
  25 functions and 7 one-line helpers,
- 315 lines of markup in four cards,
- 56 lines of styles.

It holds seven jobs: the live picture, the camera picker, the event list
and its filters, the event view, the overlay drawing, naming faces, and the
household notes. Most of them write to the one `note` line inside the event
card and all depend on the one `refresh()`; `events` and the open event's
report are deep reactive state although nothing mutates them in place. It
also contains its own HTTP helpers (`get`, `send`), which `Zones.svelte`
repeats as `request`, while the dashboard has a typed client in
`$lib/api.ts` that the All cameras tab uses.

It has been changed in eleven commits in two days, and three other worktrees
are open beside the main checkout. Every camera feature
touches this one file, so every pair of agents collides in it.

### Proposed split

The rule: one file per thing a person would name, and no file over about 250
lines. State that several parts need lives in one store, not in a parent.

```
src/lib/cameras/
  api.ts            typed client for /api/camera-events: list, detail, actions,
                    jobs. Throws on HTTP errors. Replaces get/send/request.
  events.svelte.ts  the list store: pages, filters, counts, polling for
                    changes, selection. The only place that knows the URL.
  format.ts         times in the home's zone, durations, state and level words,
                    FACE_RESULTS, species words.
  subjects.ts       subjectsOf(), order by importance, identity of a subject,
                    seconds in view. Pure functions with tests.
  overlay.ts        draw boxes, paths and zones on a canvas for a given time.
                    Pure. Takes the current draw() body and zones.js drawZones.

src/lib/components/           shared with the People pages, see proposal
  Button styles in theme.css, FilterChips.svelte, BulkBar.svelte,
  ConfirmDialog.svelte, Toasts.svelte, IdentityChip.svelte, VerdictBadge.svelte

src/routes/cameras/
  +layout.svelte              title, the four view links, the status strip
  +page.svelte                Events: filters, list and event side by side
  EventFilters.svelte         chips with counts, search
  EventList.svelte            day groups, quiet runs, windowed rows
  EventRow.svelte             one row
  DayStrip.svelte             the day across three cameras
  EventView.svelte            header, links to neighbours, the parts below
  PanoramaPlayer.svelte       video, pan and zoom, strip, timeline, toggles
  SubjectCard.svelte          who, where, when, corrections
  NameFace.svelte             "Who is this?"
  VerdictPanel.svelte         level, reason, facts, pictures, feedback
  live/+page.svelte           live pictures and "Record now"
  zones/+page.svelte          today's Zones.svelte, zones.js beside it
  settings/+page.svelte       sections below
  settings/WatchedCameras.svelte   today's "Cameras" card and picker
  settings/HouseholdNotes.svelte   today's notes editor and "judge again"
  settings/Storage.svelte          the share line from the Live card
  settings/Stills.svelte           today's Overview.svelte
```

### Order of extraction, so that nobody collides

Do the moves as their own commits with no change in behaviour, before any
redesign, and while no feature is in flight on the file:

1. `lib/cameras/api.ts` and `format.ts`. Pure moves. Fixes the silent delete
   and the duplicate key on the way. Hold the list and the open report in
   `$state.raw`.
2. `overlay.ts` and `subjects.ts`, with unit tests from two saved reports.
3. `HouseholdNotes` and `WatchedCameras` already have their own state and
   their own note and leave with it. `NameFace` has its own state but writes
   to the shared note: it gets the toast instead.
4. `PanoramaPlayer` and `SubjectCard`: the event view becomes a parent of parts.
5. The list and its store.

After step 3 a new feature such as the picture verdict touches one small
file. After step 5 the redesign in `proposal.md` replaces parts one at a time.

### Tests to add with the split

- Fixtures for `/api/camera-events/health`, `/events`, one event of each
  kind and `/cameras/<id>/zones` in `tests/fixtures.js`, with invented data.
- Interaction tests in the existing style: open an event and check focus and
  URL, filter and check the count, select and delete with a failing answer,
  name a face, answer a verdict.
- The existing overflow test already visits `/cameras`. Add the new routes.

## Measurements

Taken from the deployed page with the owner's real events.

| Measure | 1440 wide | 390 wide |
|---|---|---|
| Height of the Events tab, default filter | 3,684 px (52 cards) | 13,236 px (52 cards) |
| Height with all events | 6,170 px (88 cards) | 22,345 px |
| First event card starts at | 820 px | 1,017 px |
| Event view above the click, worst seen | 2,770 px | 11,368 px |
| Front camera video | 1068×300 | 327×92 |
| Back yard video | 1068×401 | 327×123 |
| Thumbnail shown | 240×68 | 309×87 |
| Controls under 44 px, event view open | 34 of 89 (pointer, for reference) | 34 of 89 |

At 1920 wide everything is the same size as at 1440: the page is 1,100 px
wide with 290 px unused on each side.

In about one minute on the Events tab the page made 43 live picture
requests, 11 list requests and 11 health requests.

| Payload | Size |
|---|---|
| `/events?limit=100` (85 rows) | 54 KB, about 700 bytes a row |
| One event's report | 98 KB on average, 265 KB at most |
| Live picture | 94 KB |
| Thumbnail | 108 to 314 KB, 1536×432 |
| Playback video | about 24 MB for 50 s, 3840 px wide |
