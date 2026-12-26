# Cameras pages: the approved design

The owner approved this design on 2026-12-25, with every recommendation in
[the proposal's decision table](proposal.md#1-decisions-for-the-owner) accepted.

- [proposal.md](proposal.md): the decisions, the dashboard's design system,
  the design, the shared patterns and the build plan.
- [review.md](review.md): what was wrong with the pages before the rebuild,
  with the code split and the bug list.
- [mockup.html](mockup.html): a click-through with invented data. Open it in
  a browser, then narrow the window for the phone layout. It is the visual
  target.

The three files are kept as approved. Changes of plan are recorded below, not
in them.

## Progress

Steps are those of [the implementation plan](proposal.md#7-implementation-plan).

| # | Step | State |
|---|---|---|
| 1 | Safety net: fixtures, tests, the no-cost bug fixes | done 2026-12-25 |
| 2 | Shared styles and parts | done 2026-12-25 |
| 3 | Split `Events.svelte`, views as routes, state in the address | done 2026-12-25 |
| 4 | The new list | done 2026-12-25 |
| 5 | Selection and bulk actions | done 2026-12-25; worker jobs and Undo since step 9 |
| 6 | The event view | done 2026-12-25; its three corrections came with step 11 |
| 7 | Live and Settings views | done 2026-12-25; "Recently deleted" came with step 9 |
| 8 | Server list | done 2026-12-25 |
| 9 | Server bulk and trash | done 2026-12-25; no swipe to delete |
| 10 | Small pictures and caching | done 2026-12-25: the worker's small pictures ([its notes](../../../services/camera/README.md#live-worker)), the relay's caching (step 8), the rows (step 4) and Live's 304 (step 7) |
| 11 | Corrections | done 2026-12-26; the owner's first correction of a person or an animal is still to come |
| 12 | Zones editor | done 2026-12-25 |
| 13 | People pages on the shared parts | done 2026-12-25 |
| 14 | Polish and checks | done 2026-12-26; the event view since step 11 |

### Step 1, as built

- `services/agent/frontend/tests/fixtures-cameras.js` holds invented camera
  worker data (two cameras, eleven events of every kind). `tests/cameras-harness.js`
  answers the worker's routes from memory, with switches for a refused
  request, a share that is away, a worker that is down and a slow answer.
  `tests/cameras.test.js` uses both. `tests/media/clip.webm` is a recorded
  test pattern, not camera footage.
- Fixed, each with a test: a refused delete (409, 503) closing the event as
  if it had worked; a failed recording or camera removal saying nothing; an
  event on a share that is away, or a deleted one, opening to nothing; a
  refresh wiping the note typed under "Was this right?"; a slow answer in
  Zones putting one camera's shapes under another; `btn sm` without a look;
  requests from a hidden tab; overlapping refreshes; "No events yet" and
  "0 watched" before the first answer; the lost "Added …" line after adding
  a camera; "Jump" and "Gap" on a subject without track points; the duplicate
  `conflicting_views` key.
- Left for step 3, where the player is rebuilt: the overlay still redraws on
  every frame.

### Step 2, as built

- Tokens are in `services/agent/frontend/src/lib/theme.css`. The patterns of
  the proposal's section 4 are in `src/lib/ui/ui.css`, with the mock-up's
  class names and values.
- The parts are in `src/lib/ui/`: `FilterChips` (logic in `chips.js`),
  `SelectionHead`, `Pick`, `BulkBar`, `ConfirmDialog`, `Toasts` (queue in
  `toasts.svelte.js`), `VerdictBadge`, `IdentityChip`, `KindChip`,
  `StatusPill`, `Skeleton`, `EmptyState`, `Banner`.
- `/system/ui` shows every part with invented data. It is not in the
  navigation. `tests/ui.test.js` and `tests/ui-logic.test.js` test the parts
  there.

Changes of plan:

- **`src/lib/ui`, not `src/lib/components`.** The People branch already has
  a `lib/components/BulkBar.svelte` with another interface. A second file of
  that name would collide when the branch lands.
- **The styles are opt-in.** Every rule sits under the class `ui`. A page
  puts `ui` on its root; the parts carry it themselves. A bare `.btn` rule in
  `theme.css` would have restyled the twelve pages that define their own
  `.btn`, which this step must not do. A page is moved over by adding the
  class and deleting its own button, chip and badge rules.
- **The filter menu is `role="menu"`**, not `role="group"` as in the
  mock-up: `menuitemcheckbox` is only valid inside a menu.
- **The bulk bar is sticky at the foot of its list** and fixed on a phone,
  as designed. Toasts move up above it on a phone with `:has()`, not a class
  on `body`.
- **One divider in a chip row**, after the lead chip. Dividers before every
  group started a wrapped row with a stray line.

### Step 3, as built

Routes, all under one header (`routes/cameras/+layout.svelte`: title, one
status line, the four view links):

| Address | View | Parts |
|---|---|---|
| `/cameras?event=&cam=&level=&quiet=1` | Events | `EventFilters`, `EventList`, `EventRow`, `EventView` with `VerdictPanel`, `PanoramaPlayer`, `SubjectCard`, `NameFace` |
| `/cameras/live?cam=` | Live | `live/+page.svelte` |
| `/cameras/zones?cam=` | Zones | `zones/+page.svelte` (the editor, unchanged inside) |
| `/cameras/settings` | Settings | `WatchedCameras`, `HouseholdNotes`, `Storage`, `Stills` (the Home Assistant list, unchanged inside) |

- Opening an event adds a history entry, so Back closes it. A filter
  replaces the address. An event the filters would hide stays in the list
  while it is open. An address the page cannot read is ignored.
- `src/lib/cameras/` has the logic. Plain modules, tested without a
  browser in `tests/cameras-logic.test.js`: `api.js`, `format.js`,
  `subjects.js`, `overlay.js`, `zones.js`, `address.js`. Stores:
  `worker.svelte.js` (health and the newest 100 rows, one poll for all four
  views, none in a hidden tab) and `event.svelte.js` (the open event, its
  turn guard, its actions).
- Times are on the home's clock. An event's id carries the home's wall
  clock and `started_at` the same moment in UTC; `format.js` takes the
  offset from the two. The tests run the browser in another time zone.
- Delete event and remove camera ask in `ConfirmDialog`. Results and
  failures are toasts. The view links, the status line, panels, fields,
  buttons, verdict badges and status pills are the shared ones.
- The overlay is drawn when the time, the size, a switch or the event
  changes, and per frame only while the video plays.
- An opened event is scrolled into sight and its heading takes the focus.
  Close returns the focus to the event's row.

Kept as it was, for the later steps: the card grid and its wording
(step 4), the event view's layout and the words "Clear" and "Fluent"
(step 6), the Live and Settings contents (step 7), the Zones editor's
drawing (step 12). The list still reads `events?limit=100` and filters in
the browser (step 8 moves that to the server).

Where the later steps plug in:

- Step 6: re-lay `EventView`, `VerdictPanel`, `SubjectCard`; the player's
  crop and minimap go in `PanoramaPlayer` over `overlay.js`.
- Step 7: `live/+page.svelte` and the three Settings panels.
- Steps 8 to 11: `worker.svelte.js` is the only reader of the list, and
  `event.svelte.js` holds every action on an event.

### Step 4, as built

`/cameras?event=&level=&has=&who=&tag=&cam=&look=1&q=&fold=0`

- **Rows, not cards.** `EventList` groups the rows by day under a sticky
  heading ("Yesterday · Mon 11 Jan · 76 events · 6 worth a look") with the
  three-lane strip (`DayStrip`: a lane per camera, a tick per event, the
  open one ringed, a legend under the first day). `EventRow` is a full row
  (small picture with the subject's box, time, camera, a moon at night, the
  verdict badge unless it is "No concern", the verdict's sentence, the
  identity chip, animal and vehicle counts, the most telling place, the
  length, "you said right") or one line for a quiet event. Three or more
  quiet events in a row fold into a run ("12 quiet events · 12:12 to 14:26",
  "8 with vehicles passing, 4 with nothing moving") with Show and Fold.
  "Fold quiet" in the list heading turns folding off (`fold=0`).
- **Small pictures.** A row asks for
  `thumb.jpg?kind=subject&size=1&v=<thumbs.v>` with `size=2` in `srcset`,
  in a 16:9 slot with `object-fit: cover`, loaded as the row comes near. A
  row without `thumbs` gets the first picture.
- **Filters.** `EventFilters` holds the search (`/` focuses it, Esc clears
  it) and two rows of `FilterChips`: "Worth a look" and the four verdicts;
  Person, Vehicle, Animal and the Who, Where and Camera menus. Every chip
  has its count. All of it is in the address and survives a reload.
- **Two panes.** From 1,000 px of page width the list (360 to 460 px) and
  the event are side by side, each scrolling, and the page itself does not
  scroll. Below that one pane shows at a time: an open event hides the
  list, the filters and the page header, and "Events" or Back returns to
  the list where it was. The event view sits in a plain container
  (`.view` in `+page.svelte`); its inside is step 6.
- **States.** Skeleton rows while loading, "No events yet", "Nothing needs
  a look", "No event matches", "Choose an event" in the empty pane, and a
  banner with the way to Storage while the share is away (its rows are
  dimmed and say so).
- **Keyboard.** `j` and `k` walk the rows and the folded runs, Enter and
  `o` open, `/` searches, `?` lists the shortcuts
  (`src/lib/cameras/shortcuts.js`: a part of the page that takes keys adds
  its section there). With an event open, `j` and `k` open the next one in
  its place, so one Back still leaves.
- **Logic** is in `src/lib/cameras/list.js` (what a row says, quiet events,
  days, runs, the strip, the chips' test, the search) with `address.js` for
  the address, tested without a browser in
  `tests/cameras-list-logic.test.js`. `tests/cameras-list.test.js` tests
  the page. `shell.svelte.js` holds the layout's state and the links
  between events.

The list is the newest 500 events with every filter and count worked out in
the browser. **500 is the worker's own limit** (`GET /events?limit=` is
capped at 500 in `haven_camera/live.py`); the page says so under the list
when it is reached. `worker.svelte.js` reads the worker's state every 4 s
and the list only when that state has moved (an event opened or closed, an
analysis, a verdict, a job) or after 30 s, and keeps the object of a row
that did not change, so a refresh redraws only what changed.

Measured with 500 invented events in headless Chromium (the test prints
it): the list on screen 0.5 to 0.7 s after the page starts; a chip 0.13 to
0.16 s; clearing the filters 0.2 to 0.26 s; "Fold quiet" off (all 500 rows,
with their checkboxes since step 5) 0.3 to 0.45 s; a key in the search 0.05
to 0.08 s; a refresh without changes 0.11 to 0.16 s including the invented
worker's answer; 73 to 84 small pictures asked for after scrolling all 500
rows.

Changes of plan:

- **The list is not windowed.** Every row is in the document, with
  `content-visibility: auto`, so the browser lays out and paints only the
  rows near the viewport, the scrollbar stays honest, and the keyboard and
  find-in-page reach every row. With the worker's limit of 500 that is
  fast enough (above). Step 8, which lifts the limit, needs real windowing.
- **The two-pane switch is measured, not a container query.** The layout
  sets `wide` on `.cameras` from its own width. A container query would
  make the page a containing block for `position: fixed`, which the phone
  bulk bar and the filter sheet use.
- **What a row cannot know yet** (the worker's list rows have no `kinds`,
  `who`, `linked` or `night`, see the proposal's section 6):
  - *Who* is derived: a name in `names` is recognised; a person with a
    saved face and no name is "Unknown"; a person without one is "No usable
    face". "Name carried over" appears in the Who menu only when a row
    carries `who`. An event with two people shows the recognised one.
  - *Visit* and the blue bracket show on a row that has `linked`
    (`{previous, next}`), and until the worker sends that, on the rows
    whose links the page has seen in a report it opened.
  - *Night* is the home's clock (21:00 to 06:00) unless a row has `night`.
    The strip shades the same hours. The mock-up shaded 18:00 to 06:00.
  - The Who menu lists the people named in the listed events, not
    everyone enrolled.
- **"No verdict" leaves out events still being recorded or analysed.**
  They are in progress, not unjudged, and are not counted as worth a look.
- **No swipe to delete on a phone**, and the hover delete waits for step
  5: delete is permanent until step 9.
- **The Events link carries the count of listed events** ("88", "500+"),
  not of all stored events, which the page does not know before step 8.

### Step 5, as built

- **Selecting.** On a wide screen every row and every folded run has a
  checkbox, the list heading has one for everything, and each day has
  "Select day". Shift-click selects a range over the rows as listed. A
  run's checkbox selects or clears its events and shows when only some are
  selected. `x`, Shift `x`, Ctrl A and Esc do the same from the keyboard;
  `?` lists them. On one pane (a phone) the checkboxes stay away until
  "Select" or a long press on a row; while selecting, a tap selects, and
  "Done" ends it.
- **Everything** is every listed event the filters match, folded or not.
  While the list holds the whole history the heading says "All 88 events
  that match are selected". When the list is cut at 500 it says that
  older events are not selected. An event that leaves the list (a filter,
  a search, a delete) leaves the selection, so nothing is selected unseen.
  An open event that does not match the filters stays in the list and is
  not swept up by "everything".
- **The bar** docks under the list (fixed above the bottom of a phone's
  screen): the count, clear, **Judge again**, **Right**, **Delete**. One
  action runs at a time.
- **Delete** asks once, in one dialog with Cancel focused: "Delete 9
  events?", the storage freed (from each row's `bytes`), how many are "No
  concern", how many are notable or a concern and how many have a person
  (in amber), and how many are skipped because they are being recorded or
  on a share that is away. **It says the delete is permanent, and there is
  no Undo**: the worker has no "Recently deleted" yet. A row's own delete
  button (on hover) and the Delete key ask the same question for one
  event.
- **Judge again** asks for the verdict again on every selected event that
  is finished and readable, two at a time. **Right** records "this verdict
  was right" on every selected event that has a verdict and is not marked
  right already, and keeps a note that was there.
- **How a job runs.** `src/lib/cameras/bulk.js` sends the existing
  one-event request for each event through `lib/bulk/runner.js`: four at a
  time for delete and Right, two for judging. More than six events show a
  progress toast with Stop, which sends nothing further. The result is one
  toast: "7 events deleted. 1 not deleted: the event is being moved to the
  share (12:12). 1 skipped: being recorded." Events that failed stay
  selected and say why in their rows. A delete the worker answers with 404
  counts as done. If the open event is deleted its pane closes.
- Tests: `tests/cameras-bulk-logic.test.js` (the plan, the loop, the
  words) and `tests/cameras-bulk.test.js` (the page, with a refused delete,
  a stopped job, the keyboard and a phone).

Selecting all 500 invented events takes about 0.1 s.

Changes of plan:

- **No "Select all 1,302 that match"** for events that are not listed.
  That selection is the filter itself and needs the server (step 8). Until
  then a selection is always a set of listed events.
- **No Undo and no "Recently deleted".** The dialog's text in the mock-up
  ("removed after 24 hours") is step 9's. So is the mock-up's "Not loaded
  on this page" line.
- **No swipe to delete** on a phone, for the same reason.
- **The loop runs in the browser.** Closing the tab stops a job where it
  is; what was done stays done. Step 9's server jobs replace the loop
  behind `bulk.js`'s `each`.
- **The shared checkbox** (`Pick`) lets the click through its drawn box to
  the input, so a ticked box is as clickable as an empty one for a script
  as well as a person.

### Step 6, as built

The open event, top to bottom (`EventView` and its parts):

- **The verdict's sentence is the headline**, with the verdict badge
  before it. Under it: the camera, the day and time on the home's clock,
  the length, and what opened the event. Its actions are at the top right
  (previous, next, a "More actions" menu with Judge again, Analyse the
  video again, Apply the current zones, Download the original file and
  Delete, then delete and close); on a phone they are a bar that stays at
  the top, with "Events" as the one way back.
- **Who decided, "Why?" and "Was this right?"** (`VerdictPanel`). "Judged
  by the chat model at 03:25 · the pictures lowered it from Concern", or
  "Decided by a rule". **Why?** opens the facts as a table: what the
  pictures showed, the verdict from the facts alone, who decided, when and
  whether it was dark, the zones and their revision, each subject with its
  identity, seconds in view and place, the household notes' revision with a
  link to them, and Judge again. **Right** and **Wrong** save at once; the
  note field appears with an answer and is saved by Enter or Save;
  "Remove my answer" takes both back. An event without a verdict says so
  and offers Judge again.
- **Linked events are the steps of one visit** (`VisitChain`): "One visit,
  6 events · 15:40 · 54 s later · 15:42 …", the open one marked, one press
  to move along. Two steps that began in the same minute show their
  seconds. A report names only its two neighbours, so the chain is walked
  outwards, up to six steps each way.
- **The player** (`PanoramaPlayer`, arithmetic in `lib/cameras/player.js`)
  has its own controls under the picture, never over it: play, time, a
  scrub bar with a mark where the sensor fired, speed, sound when the
  recording has any, the wide player, full screen, and a lane per subject
  (a bar where it is in view, dotted across a gap; a press chooses the
  subject and jumps there).
  - **Whole and Fill.** Fill is the default: the picture fills the height
    and shows a window onto the panorama. Whole shows all of it. A
    double-click or `z` switches.
  - **Follow** keeps the chosen subject in the window. Dragging the
    picture turns it off. In Fill **the whole picture is in the corner**,
    with the window as a frame and a dot per subject; a press or a drag
    there moves the window. It steps up to the top corner while the
    followed subject is under it.
  - **Zoom** 1× to 4× with the buttons on the picture, `+` and `-`,
    Ctrl-wheel and a pinch; a zoomed picture is dragged, or moved with the
    arrow keys while Follow is off.
  - **Layers**: Boxes, Paths, Zones, and Still and Ignored when the event
    has such subjects. The choice, the view, Follow, the speed and the
    mute are remembered in the browser (`prefs.svelte.js`).
  - **Full screen is asked on the player, never on the video**, so the
    overlay and the controls come along. Where the browser cannot or will
    not do that (an iPhone), the player expands over the page instead,
    with the same controls. The `<video>` has no browser controls, so
    there is no way into a full screen of the bare video.
  - **The wide player** (`t`, or its button) puts the list away and gives
    the open event the width, and brings it back. It needs two panes.
  - **Without a clip** the still stands in with a notice: recording now
    (with "Watch live"), waiting or being analysed, video not kept because
    nothing moved, analysis failed (with "Analyse the video again"), the
    share unavailable, the video gone, a clip the browser cannot read
    (with "Original file").
- **Subjects are cards, in the order that matters** (`SubjectCard`,
  `subjects.js`): the one that decided the verdict first, then people,
  animals and vehicles. A card has the name ("Resident A", "Probably
  Resident A", "Unknown person", "Person", "Cat"), the identity chip,
  "first seen 0:28 · 76 s in view", "Show from 0:28", then Who, Kind,
  Where and Parts in sentences, with a button per join that plays its gap.
  **Scores and ids are behind "Details"** on each card. "Who is this?"
  (one per subject) opens `NameFace` with the saved faces. Vehicles that
  only passed on the street are one line each under "Also in view"; still
  objects and those inside an ignore area are folded away and drawn on
  request.
- **Recording and analysis details**, closed: the event's id, where it is
  stored, the recording's shape, the original file, and the analysis'
  time and counts. The words "Clear" and "Fluent" are gone from the page
  (`words.js` holds the wording).

Beside the list (the reconciliation after both branches landed):

- **Esc steps back once per press**, decided in one place
  (`shortcuts.js` `escapeStep`, heard by the page before any other
  handler): a dialog, a menu or a field first, then the full-screen or
  expanded player, the wide player, the selection, and last the open
  event.
- **Keys.** The list keeps `j` `k` Enter `o` `x` Shift `x` Delete `/` `?`;
  the view takes Space, the arrows, `f` (full screen), `z` (whole or
  fill), `c`, `b`, `p`, `m`, `+` `-`, `1` to `9`, `t`, `r` and `w`. No
  letter means two things. None fires in a field, a menu or under a
  dialog. Space on a button, link or checkbox is that control's. The
  list's keys rest while the player has the screen. `?` lists them all.
- **One back control on a phone**: the view's bar. The page's own link
  above the view is gone.
- The event view's icons moved into `src/lib/icons.js`.

The three corrections (**"It should have been …"** under Wrong, **"Yes,
NAME"** and **"Not NAME"** on a carried or recognised name, and **"Not a
cat"** on an animal) came with [step 11](#step-11-as-built). The view
asks the worker what it accepts: `/health` lists `corrections` with any
of `should`, `identity` and `species`, and each control appears only when
its word is there.

Checked on the owner's real events on 2026-12-25, read-only, in headless
Chromium at 1920, 1440 and 390 px: a 32:9 front event and an 8:3 back yard
event play; the drawn boxes sit within one pixel of where the report and
the `<video>` element's rectangle put them, at the start, middle and end
of a track, in Fill with Follow, zoomed 2×, in Whole and in full screen
(`document.fullscreenElement` is the player, with the canvas inside); a
linked back yard event shows its visit of six events and moves along it;
an event whose video was not kept shows its picture and report. Real data
changed three things: a person too small for a face view is "No usable
face", not "Not checked"; two steps in one minute show their seconds; a
lost space; the corner picture, which lay over a followed person at
the left edge of a back yard picture, now steps aside; and a box stays on
between two samples of one track that are up to 1.5 s apart (the worker's
own limit for one track), where it used to go out after 1 s while a
person stood still. No real event was on an unavailable share that day, so that
state was checked only against the invented worker.

Changes of plan:

- **`f` is full screen and `z` is whole or fill.** The proposal had `f`
  for whole or fill and `z` for zones. Full screen is the more common
  wish and `f` its usual key; Zones has its button.
- **Esc also closes the open event**, as the last step, and leaves the
  wide player before it clears a selection.
- **The wide player is not in the address.** It is a state of the page
  that ends when the event closes.
- **The Visit mark in the list** still shows only for events whose links
  the page has seen (step 8 brings `linked` on the rows).
- **Lanes are capped** at six subjects (four on a phone), with "and N
  more below".
- **A still or ignored subject is one line each**, not grouped ("13 still"
  lists thirteen lines when opened).

Tests: `tests/event-view.test.js` (the view against the invented worker:
header, "Why?", the answer, the chain, every state, cards, "Who is
this?", the player's overlay alignment in both shapes, the keys, full
screen and its fallback, the wide player, the Esc order, a phone),
`tests/player-logic.test.js` (the player's arithmetic and the wording)
and `tests/fixtures-event-view.js`.

### Step 7, as built

**Live** (`live/+page.svelte`, one `LiveCamera` per camera):

- **Every watched camera at once.** The widest picture (32:9 and wider)
  takes a row; the others sit two by two, and the last of an odd run takes
  a row as well. A page under 1000 px has one column.
- **Each camera's panel** has its name, its state in one pill
  ("Watching", "Recording · 0:37" from the open event's start, "Not
  answering"), its sensors as pills (the one that is on says "on" and is
  red; one that Home Assistant does not report says "unavailable"), how
  many line and area rules are on, and "Record 15 s now". That button
  says "Starting…", then counts the 15 s down, and its toast offers "Open
  Events"; a refusal is a toast with the worker's reason and the button
  can be pressed again.
- **A polite picture** (`lib/cameras/picture.js`). One address per camera
  (`live.jpg?camera=`), one request at a time, each with the last
  picture's ETag: an unchanged picture answers 304 without a body. Nothing
  is asked for while the camera is off screen, the tab is hidden or
  "Pause pictures" is on, and requests slow down to one in 5 s while a
  camera gives none. The picture says "No picture yet", "No new picture
  for 12 s" (from the worker's `X-Frame-Age-Ms`) or "No new picture: the
  camera is not answering", and the last one stays, dimmed.
- **One camera enlarged.** A press on a picture or the link in its corner
  shows that camera alone at `/cameras/live?cam=<camera>`, which is also
  where the header's "is recording" link leads. "All cameras", Esc and
  Back return; the focus goes to the way back and returns to the
  camera's link. Up to 820 px the enlarged picture is at least 320 px
  high (or half the screen) and pans sideways from its middle.
- **Conditions that last are banners or lines, not pills:** Home Assistant
  unreachable (with whether the live detector has taken over), and a
  camera whose events the live detector opens. Before a camera is added
  the page says how to add one.

**Settings** (`settings/`), four panels on the shared rows:

- **Watched cameras.** A row per camera: what it is ("Panoramic 32:9 ·
  person, vehicle, animal and motion sensors · 5 line and area rules"),
  its state with the same words as Live, "Details" (live picture and
  recording sizes, seconds held in memory, events since the worker
  started, reconnects, the last problem) and "Remove", which asks with the
  shared confirmation. "Add a camera" reads the Home Assistant list when
  it is pressed, marks the cameras already watched, says why one cannot be
  watched, and says why when Home Assistant does not answer.
- **Household notes** (`lib/cameras/notes.svelte.js`). What is typed is
  kept apart from what is stored. "Save notes" is enabled when they
  differ, with "Not saved yet", "Saving…" and "Saved" beside it. The
  stored notes are read again when the tab comes back, and never replace
  typed text; the text also survives a visit to another view. A save the
  worker refuses with 409 says that the notes were changed elsewhere and
  offers "Load the stored notes". Within 200 characters of the limit the
  field counts.
- **Judge stored events again** (`lib/cameras/judging.svelte.js`). The
  answer to the request and every later look at the worker feed one
  toast with a progress bar, on all four views, which ends in "Judged 85
  of 85 stored events in 48 s." or, in red, the reason it stopped. The
  panel shows the same progress and the last run.
- **Storage.** "Recordings share" (events, GB of GB, a bar, when an event
  was last moved there, free space) and "Local buffer" (what waits, a
  bar), or "This computer" where no share is set up. A bar turns amber at
  nine tenths. A share that is away says whether it is mounted, what that
  means, and the last problem. `/cameras/settings#storage` lands on this
  panel after the panels above it have loaded.
- **Stills and locations.** The Home Assistant list, unchanged inside,
  opens on "Manage cameras" and is then in the address (`#stills`), so a
  reload keeps it open. Home Assistant is no longer asked for every
  camera on each visit to Settings.

**The share banner** on Events was built in step 4. It now uses the
shared `Banner` (which took an `icon`), with the mock-up's words.

Shared parts added in `lib/ui`, shown on `/system/ui`: `.rowlist` and
`.rowline` (a symbol, a title with a small line, the state and actions at
the end), `Meter`, and `Banner`'s `icon`. A `textarea.field` is 14 px as
it was meant to be (the rule for inputs outweighed it at 13 px), and
16 px on a phone.

Differences from the mock-up that remain:

- **"Recently deleted"** in Storage is not there: nothing is kept after a
  delete until step 9.
- **"Watching"**, not "Connected", for a camera that is up, on Live and in
  Settings; "Not answering", not "No answer".
- **The motion sensor has a pill too**, after person, vehicle and animal.
- **One sentence under the grid** says how often pictures come and what
  opens an event, where the mock-up repeats it in every panel. The
  mock-up's "every 3 to 4 seconds" for the back yards is not said: the
  page asks every second and the camera decides.
- **"Pause pictures"** and **enlarging one camera** are not in the
  mock-up.
- **"Manage cameras"** does not say how many there are: that is known
  only once Home Assistant was asked.
- **The judging progress** is a toast and a line in the panel, not only a
  toast.

Checked in a browser on the owner's three cameras on 2026-12-25, reading
only, at 1920, 1440 and 390: the front camera across the page and the two
back yards side by side (one column on the phone), every camera
"Watching" with four sensor pills, pictures in their own shape (1536×432
and 1536×576). In 6.5 s the page made 21 picture requests, 18 of them
with an ETag, and 9 were answered 304. On the phone the third camera,
below the fold, was not asked at all, and the enlarged front picture was
1138×320 and panned from its middle. Settings showed the three cameras
with their shapes and rules, four note fields with "Save notes" off,
"89 events · 5.3 GB of 1,800 GB" with its bar, 13 Home Assistant cameras
behind "Manage cameras", and no overflow. That check found one thing: at
1440 the enlarged front picture was 54 px wider than the page, so the
320 px floor now applies to narrow pages only. Recording, adding and
removing a camera, saving notes and judging were exercised only against
the invented worker.

Tests: `tests/cameras-live-settings.test.js` (the grid, the polite
picture with its 304s, off screen and hidden, old and missing pictures,
Home Assistant away, record, enlarge, a phone; cameras, notes, judging,
storage and a phone in Settings), `tests/live-logic.test.js` (state,
sensors, the grid's rows, storage in words), and the Live and Settings
parts of `tests/cameras.test.js`. `tests/cameras-harness.js` answers
`live.jpg` like the worker (ETag, 304, the picture's age) and starts a
judging job.

### Step 8, as built

The worker ([`index.py`](../../../services/camera/haven_camera/index.py)):

- **One row per stored event in memory**, local and archived. Local
  events are read from `event.json` when its time or size changes;
  archived ones come from the row files the archive already keeps on the
  local disk. The index never reads the share, so a share that hangs or is
  away cannot hold a list up: its rows stay, marked unavailable. A restart
  builds the same index from the same files (89 events in 9 ms; 5,300
  invented ones in 0.4 s). Row files written before this step are made
  again from the reports at the first hourly check of the share.
- **`GET /events/page`** pages by event id, newest first, 50 rows or more
  to the end of the day (500 at most), with the page's filters as query
  parameters. **`GET /events/counts`** gives the count beside every chip
  with the other groups as they are, the count per day, the people and the
  cameras found in stored events. **`GET /events/changes?since=<token>`**
  answers a poll with only the rows that changed. **`POST
  /events/selection`** says what a selection of ids, or of a filter less
  some ids, holds. `GET /events?limit=` is unchanged, for the paired phone
  routes. See the [API reference](../../api-reference.md#the-event-list-recently-deleted-and-jobs).
- **Row fields added**: `kinds`, `who`, `whos`, `carried`, `linked`
  (`previous`, `next`), `night` and `bytes`. `night` is what the verdict
  or the analysis found in the picture. An event that cannot say (never
  analysed) gets the home clock, 21:00 to 06:00.
- **The filters are the page's**, and `tests/test_index.py` checks every
  count against a plain recount. A person's chip counts the events where
  the name was recognised or carried over a link.

The page:

- **`worker.svelte.js` reads a page at a time.** The first read is one
  request for a day or so with the counts. The 4 s poll reads `/health`,
  and asks `/events/changes` only when the index's token moved. The list
  is read again only after a worker restart.
- **Only the rows near the screen are in the document.** A day is cut into
  blocks of about 8 rows; a block away from the screen is an empty box of
  its measured (or guessed) height. With 3,000 invented events at most 77
  rows were in the document. The end of the list brings the next page;
  "Load older events" does the same by hand.
- **Chips, day headings and the heading use the worker's counts**, so they
  are true for the whole history, not for the rows in hand.
- **"Select all N that match"** selects the filter itself, less the rows
  unticked afterwards. Other filters or Esc end that selection.
- **The Events badge** is the number of stored events.
- **An event opened by a link** that is older than the rows read, or
  hidden by the filters, is fetched on its own and shown at the end of the
  list until its place is read.

The relay part of step 10: thumbnails and `live.jpg` already kept
`Cache-Control`, `ETag` and their 304 through `/api/camera-events`
(`tests/test_camera_events_relay.py` now pins it). The relay now also
forwards small `POST` bodies, which the selection and job routes need.

Checked on the real dashboard on 2026-12-25 at 1920, 1440 and 390 with
every write blocked: 106 events; the badge, the heading, every chip and
menu count and the day headings equal numbers worked out separately from
the reports on the share (verdicts 4, 1 and 101; person 28, vehicle 47,
animal 19; 7 worth a look); the first page held 88 of 106 and the end of
the list read the rest in one more request; 18 rows were in the document
at the end; "Select all 106 that match" gave 106, and 105 after one
untick; no write was attempted.

Differences from the plan, and what remains:

- **After a worker restart the page reads the list on to where it was**
  (since step 14): 500 rows in the first request, the rest in the next,
  and the rows in hand stay until all are back, so a selection far down
  the list is kept.
- **The Zones page** asked the old `GET /events?limit=500` for its
  examples until step 12 landed; it now reads `events/page` with its camera
  as the filter (below).
- **A far event opened by a link** sits at the end of the list, not at its
  place in time, until the list is read that far.

Tests: `services/camera/tests/test_index.py` (25),
`services/agent/tests/test_camera_events_relay.py` (5),
`tests/cameras-paging.test.js` (12: paging at 1,300 events, windowing at
3,000, counts, "all that match", the changes poll, links, the keyboard, a
phone) and the list's logic tests.

### Step 9, as built

The worker ([`trash.py`](../../../services/camera/haven_camera/trash.py),
[`jobs.py`](../../../services/camera/haven_camera/jobs.py)):

- **Delete is a move.** One rename of the event's folder on the disk it is
  on: to `media/trash/events/<id>/` for a local event, to
  `<share>/trash/<id>/` for an archived one, with a note in
  `media/trash/<id>.json` (when, where, size, the list row). The event is
  where it was or in the trash, never half of each. A share that is away
  refuses and nothing moves. A note that cannot be written puts the event
  back. A folder found without a note is kept for the full time from then.
- **A deleted event is nowhere but in Recently deleted**: no list, count,
  verdict context ("Recently"), link, picture or video route, and not on
  the paired phone routes. The events it was linked to are placed again.
- **Restore** renames it back and queues its verdict. **Delete now**
  removes one for good. **The sweep** looks once a minute (not in the first
  five minutes after a start) and removes only what has been deleted for
  `CAMERA_TRASH_HOURS` (24; `0` makes delete remove at once, as before).
  Archived ones wait while the share is away.
- **Deleted events count toward both storage limits** and are released
  before any stored event, the longest deleted first. `/health` reports
  them under `trash`.
- **The safer delete**: refused with the reason (409) while the event is
  being recorded or saved, waits for or is under analysis, is being
  archived, edited or moved by another request.
- **Jobs**: `POST /jobs` with `delete`, `judge` or `right` over ids or a
  filter less exceptions, and `restore` or `purge` over Recently deleted
  (ids, everything, or what one delete job moved). One runs at a time,
  four may wait. A job has its total, a count per result, the failures by
  id with their reason, and stops between two events. Jobs are kept in
  memory: a worker restart ends them and what they did stays done. A
  filter with a key or value that is not understood is refused.
- **An independent review** of this code found seven things, all fixed
  with tests before the page used it: one move of an event at a time
  (restore could have met a removal of the same folder), the seconds
  between the end of a recording and its queueing, double counting while a
  storage limit is checked, the failed note, the share's trash check
  during a move, one stuck folder stalling the sweep, and filters that
  widened by mistake.

The page:

- **Bulk actions are worker jobs** (`jobs.js`, `work.svelte.js`). An
  explicit selection sends its ids; "all that match" sends the filter and
  the unticked ids and reads nothing more. More than six events show
  progress with Stop. The result says what was done, skipped and failed,
  and failed rows say why. A job that is running when the page loads is
  picked up, on every Cameras view.
- **Delete, in the mock-up's words.** Several events: "They leave the list
  now. Their video and pictures are removed from storage after 24 hours;
  until then you can bring them back from Recently deleted in Settings."
  with the facts as before (from `POST /events/selection` for "all that
  match"). One event, from its row, the Delete key or the event view:
  no question. Both end with **Undo** in the toast (also Ctrl Z).
- **With `CAMERA_TRASH_HOURS=0`** every delete asks, says it is permanent
  and offers no Undo.
- **Recently deleted** in Settings, under Storage: how many events and how
  much they hold, when the next goes, and behind "Show N events" each one
  with **Restore** and **Delete now** (which asks), 50 at a time, plus
  "Restore all" and "Delete all now" as jobs. Events on a share that is
  away say so and their buttons are off.
- **A deleted event opened by a link** says "This event was deleted", when,
  and until when it can be brought back, with **Restore**.

Checked on the real system on 2026-12-25 with two events made by "Record
15 s now" on one back yard camera (nothing moved, so no video was kept
for them), and only those. In the worker: delete, restore (every file
back, by SHA-256), a delete job and its Undo, delete and "delete now". On
the dashboard at 1920, 1440 and 390 with every other write blocked: the
event view's delete and Undo; a selection of one with the question, the
job (1 of 1) and Restore from Settings; "Select all 107 that match"
(107, then 106 after one untick, the question's facts from the worker,
cancelled); on the phone width the deleted event's page, the paired phone
route's reads without it (107 rows, 404 for its detail) and "Delete now".
Six writes were sent, all for that event. The owner's 107 events had the
same files and sizes before and after, and the 17 sample files of the
first snapshot the same SHA-256.

Differences from the plan, and what remains:

- **No swipe to delete** on a phone. A row is a link with a long-press
  under vertical scrolling; a swipe needs its own reveal, click
  suppression and a question for `CAMERA_TRASH_HOURS=0`. A phone deletes
  from the event view, or through Select.
- **The routes are `/trash` and `/jobs`**, not the plan's
  `/events/deleted` and `/events/restore`.
- **One selected event through the bar still asks**; only a row's own
  delete, the Delete key and the event view do not.
- **A job's skipped events are counted, not named**, so a row that was
  skipped cannot say why. Events in use are tried three times, two
  seconds apart.
- **Undo after a worker restart** works for an explicit selection (by
  ids). For "all that match" it needs the job, which the restart forgot:
  the page says so and points to Recently deleted.
- **`GET /trash` is not paged**, and a job that waits behind another is
  picked up by a reloaded page only once it runs.
- **A clock set forward by more than the kept time** makes the sweep
  remove early. The five minutes after a start cover a clock that is not
  set yet.

Tests: `services/camera/tests/test_trash.py` (38) and `test_jobs.py`
(11), on temporary folders with `/dev/shm` as the share;
`tests/cameras-trash.test.js` (7), `tests/cameras-jobs-logic.test.js` (8)
and the changed bulk, paging and event-view tests.

### Step 11, as built

The owner can say three things about a stored event, each from the open
event, each taken back with **Remove my correction**. The worker's side
is in [its notes](../../../services/camera/README.md#corrections) and
the routes in the [API reference](../../api-reference.md).

- **"It should have been …"** After **Wrong**, a row of the three levels
  (No concern, Notable, Concern) appears under the answer. Pressing
  Wrong alone stores "wrong" as before and shows nothing else. With a
  level chosen, the event shows the owner's level everywhere: the
  headline's badge, the list row, the counts and filters, and a paired
  phone. The verdict it corrects is kept and shown beside it: **"You
  said: No concern. The model said: Notable."** (or "A rule said"). "Judge
  again" writes a new verdict beside the answer and never replaces it.
- **"Yes, NAME" and "Not NAME"** on a person's card, only where the card
  shows a name: recognised by face, or carried over a link from a
  neighbouring event. "Not NAME" makes a recognised person unknown or
  drops a carried name, and that name is then carried neither to this
  person nor past them. "Yes" on a carried name makes it the person's
  own on this event. Neither enrols a face, asks the face service or
  changes a profile: the card says so, and **Who is this?** stays the way
  to teach recognition.
- **"Not a cat"** on an animal's card opens a choice of what it was: one
  of the worker's 21 animals (`/health` `animals`), **Not an animal**, or
  nothing chosen, which leaves the species open and keeps what it is
  not. The choice is a small form with its own keys (`data-keys="own"`
  for [the shared rule](#step-14-as-built)): Esc closes the choice, not
  the event, and no letter is a shortcut while it is open.

What holds for all three:

- **On the event only.** A correction is written into the event's
  report (`event.json`), so it moves with the event to the share, into
  Recently deleted and back. Nothing else is changed by it: no zone, no
  household note, no face.
- **Kept through another analysis.** "Analyse the video again" makes new
  subjects. A correction is put back on the subject that was at the same
  place at the same time. One that fits no subject, or two equally well,
  changes nothing and is listed under the cards as **unattached**, with
  its own "Remove my correction".
- **A new verdict follows** a correction of who or what, and its removal,
  unless the owner has already said what the level should have been. The
  events linked with it are judged again too.
- **Later verdicts hear the level corrections.** When the chat model
  judges an event it is told at most three recent "should have been"
  answers on similar events (same kind of subject, same sort of person,
  same species, same light, this camera's first), each with the direction
  the owner moved the level. Nothing is trained, a rule's verdict hears
  none, and a correction never says who a person is. "Why?" says how
  many the model was told. For something that always holds, the
  **household notes** remain the place: the text under a correction
  links there.
- **Only what the worker stores is offered.** With an older worker
  (`/health` without `corrections`) none of the controls, the chip or
  the count exist.
- **Refused while the event is in use** (recording, analysis, a move to
  the share or to Recently deleted): the page says why and nothing is
  written.

In the list:

- **"Corrected by you"** is a chip after the Who, Where and Camera menus,
  with the worker's count (`counts.corrected`, what `corrected=1` would
  show with the other filters as they are). It is in the address as
  `corrected=1`. It appears once the worker has answered that it counts
  them, and its place is remembered so the row of chips does not move on
  the next visit.
- **A row whose level is the owner's** has "Your answer" over its badge;
  the badge's title and the screen reader's text say what the model or
  rule had said. Under the sentence a corrected row says "you corrected
  who it was" or "what it was".
- **A corrected event is never a quiet one**: it is not folded into a
  run.
- **Right over a selection skips them.** The worker's `right` job leaves
  an event with a "should have been" answer alone, and the result says
  so: "N skipped: you said what the verdict should have been". When that
  is every selected event the bar says so without starting a job.

**What the owner called "not an animal"** becomes a subject of the kind
`object`. It is under none of the three kinds: no Person, Vehicle or
Animal chip or count has it, the row has no kind chip and a plain
picture frame, the card has a box for its icon and the heading "Not an
animal". The event is `none` by a rule when nothing else moved, yet it
is neither "nothing moved" (`still=1`) nor quiet. A paired phone gets
`labels: {"object": 1}` and a subject with `label: "object"`, and the
route's `kind` filter (person, vehicle, animal) never selects it. The
Android app words any kind from the label itself ("object" on a row,
"Object" on its card) and sends no kind filter, so it needs no change.
Nothing on the phone says that it was corrected.

**The event view's own polish**, left by step 14: the headline is 17 px
at every width (18 px was no step of the type scale); 13.5 and 11.5 px
became 13, 12 and 11; the link in the sentence under a correction is
underlined. On a touch screen of any width every control of the view,
its verdict panel, cards, visit steps and player is 44 px, where before
only the narrow layout had them. A phone on its side with the player
expanded keeps the smaller controls, so the picture keeps the screen.
`tests/polish.test.js` no longer leaves the event view out and opens it
in three more states (an answer with "It should have been" and "Why?"
open, the owner's level with More actions open, a name to confirm with
the species choice open).

**A phone and a corrected event.** The paired routes give the owner's
level, name and kind and do not say whose they are. An event in which
nothing moved is left out of a phone's list unless it asks for the quiet
ones; one the owner corrected is not quiet there either
(`event_playback._quiet`), so an event raised to Notable is listed.

Checked on the real system on 2026-12-25 (the home's evening), after
the worker was restarted and the agent rebuilt:

- **Read-only**, in headless Chromium at 1920, 1440 and 390 px with
  every request but GET refused (none was tried): `/health` lists the
  three corrections and 21 animals. On five real events (a named person,
  an unnamed one, an animal, vehicles only, nothing moving) the cards
  have "Yes, NAME" and "Not NAME" exactly where the report has a name,
  the species button exactly on animals, and its choice lists the 21
  animals and "Not an animal". No event shows "It should have been"
  before Wrong is pressed. `POST events/<id>/verdict?dry=true` on one
  real event answered in 3 s and left `verdict.at` and the report's
  bytes as they were.
- **The level correction end to end**, on an event made for it: "Record
  15 s now" once on a back yard camera with every sensor off gave an
  empty event (nothing moved, `none` by the rule). Wrong, then
  **Notable**: the view says "You said: Notable. A rule said: No
  concern.", the row has "Your answer", "Corrected by you" counts 1 and
  lists that one event under `?corrected=1`, the worker's row has
  `verdict.owner` with `model: none`, the stored verdict is still the
  rule's, and a phone would get `notable`. **Right** over it changes
  nothing and says "You said what this verdict should have been. Your
  answer stays."; the worker's `right` job skips it as `corrected`.
  "Remove my correction" and "Remove my answer" put the event back as
  it was. It was then deleted and removed for good from Recently
  deleted.
- **The owner's 115 events** were compared before the restart and after
  all of this: the same ids, the same 955 files with the same sizes, the
  same checksum for every report, the same counts by level, and zones,
  notes and cameras untouched.

Not tried on the real system: a correction of who a person is or what
an animal is. That needs a subject, and the only events with subjects
are the owner's.

Tests: `services/camera/tests/test_corrections.py` (40);
`tests/event-corrections.test.js` (8, on
[an in-memory worker that stores corrections](../../../services/agent/frontend/tests/corrections-harness.js)),
`tests/cameras-corrected.test.js` (5: the chip, its count and the
address, the row mark, Right over corrected events, an older worker, a
phone), more in the list, bulk and polish tests, and one in the agent's
`tests/test_event_playback.py` for the phone and the `object` kind.

### Step 12, as built

`/cameras/zones?cam=<camera>&from=<event>` (`zones/+page.svelte`, the
picture in `zones/Stage.svelte`, the logic in `lib/cameras/zones.js`, the
job in `lib/cameras/retag.svelte.js`). Nothing is written before **Save**.

- **From an event.** A subject card's zones button leads here with the
  event in `from`. The editor then draws on that event's picture, with the
  path each moving subject took as a dotted line (the bottom middle of its
  box, which is the point the worker tests against the shapes), and a
  banner: "Drawing on the picture from the 03:21 Front event. … Saving
  applies the zones to that event again. Back to the event." **Paths**
  turns the lines off. **Picture** chooses the live picture (asked for
  again every 2 s, without boxes) or one of the camera's 60 newest events.
  Those are read from `events/page?cam=<camera>&limit=60`, and again when
  an event changes, not from the Events view's list, which is a page of
  whatever that view is filtered to. The event the owner came from stays
  in the choice when it is older than those.
- **The shapes are a list** beside the picture from 1,180 px of page
  width, under it below that: the colour (a press shows the shape on the
  picture, and a shape chosen on the picture marks its row), the name,
  edited in place (40 characters, and an empty name stops Save with the
  reason), the kind as a select for an area, **Flip inside** for a line,
  delete (a toast offers **Put it back**), and a line that says what it is
  ("area · 4 corners", "line · 2 points · the tick points to the inside";
  since [line kinds](#line-kinds) the last words name the side).
  Under the list, a sentence says what the chosen shape's kind means for
  an event, and "What each kind means" lists them all.
- **Drawing.** **Area** or **Line**, then a press per corner. Enter
  finishes, a press on the first corner closes an area, Backspace removes
  the last point, Esc cancels. Without a pointer the arrow keys move a
  cross over the picture and Space puts a point there. A bar above the
  picture says what to do and how many points there are, with the same
  three actions as buttons. The worker's limits hold in the page: 3 to 40
  corners for an area, 2 to 20 points for a line, 24 areas and 12 lines.
- **Corners** are 24 px across and 44 px to the touch. A drag moves one;
  Tab reaches each, and the arrow keys move it (Shift further, Alt finer).
  The small dot between two corners, dragged, adds one, as does Insert or
  `n` on a corner. Delete, Backspace or a double press removes one, down
  to the least a shape needs.
- **Zoom and pan.** 1× to 6× with the buttons, `+` and `-`, Ctrl and the
  wheel, or a pinch; `0` shows the whole picture again. A larger picture
  is dragged, and a corner moved by key is kept in sight. Where the
  picture is flatter than its room there is **Whole** and **Fill**; a page
  under 700 px starts in Fill with a picture 200 to 340 px high, since the
  whole 32:9 picture is 92 px tall there.
- **Undo and redo** for every change (buttons, Ctrl Z, Ctrl Shift Z or
  Ctrl Y), a hundred steps deep; one drag, one run of typing in a name or
  one run of arrow presses is one step. In a field outside the shapes
  list Ctrl Z belongs to the typing.
- **Leaving with unsaved shapes asks first**: another view, another
  camera, Back or a link gets "Leave without saving?" with how many shapes
  are new, changed and deleted and the shape being drawn; a reload or a
  closed tab gets the browser's own question.
- **Save** is off until something differs from the stored shapes, and
  sends the revision it read. A save the worker refuses with 409 says the
  shapes were changed elsewhere, keeps the drawing and offers "Load the
  stored shapes". A save says "Saved as revision 4. New events on Front
  are tagged with these shapes.", and after arriving from an event also
  applies them to that event.
- **Apply to stored events** is offered after a save and stays under the
  list: one question in the shared dialog ("Apply the zones to 1,204
  stored events?", with the number the worker gave with the shapes), then
  the worker's job with its progress in a toast on every Cameras view and
  one sentence at the end ("… 4 changed, 2 already right, 1 busy"). The
  worker cannot stop that job, so the toast offers no Stop.
- **A camera without shapes** says what that costs and offers "Draw an
  area". A camera whose shapes cannot be read says why, with Try again.
- **Keys** are in the `?` sheet (`shortcuts.js`), which the Zones page
  opens with its own sections first.

Changes of plan:

- **The mock-up's kind pills are selects**, and a line has a button, since
  both are edited there.
- **The camera choice changes the address** (`?cam=`), replacing it, so a
  reload and a copied link keep the camera.
- **No stop for the apply job**, and it is not one of step 9's jobs: it is
  the worker's older `POST /cameras/<camera>/retag`.

Tests: `tests/cameras-zones.test.js` (14: the list and the picture, rename,
kind, flip and delete, corners by pointer and key, drawing both ways, zoom
and pan, undo and redo, the `?` sheet, the guard, save and apply with
progress, a refused save and job, the Picture choice, arriving from an
event, an empty camera, a phone) and `tests/zones-logic.test.js` (9).

### Step 13, as built

The four People pages use the shared parts of step 2 and the selection,
filter and chunked-run modules of `lib/bulk`. Their own parts are in
`lib/people`: `SelectList` (the heading with its checkbox, the cards, the
bulk bar), `PickCard`, `ChipLine` and `FormChip` (a chip that opens a small
form: dates, quality, page size), `DetectionBulk` (label, ignore, undo and
delete over face events), `BulkFaceReview`, `BulkResult`, `PeopleHeader`,
and the words in `actions.js`, `words.js` and `jobs.js`.

- **Face events** (`/people/detections`). Chips for the review state
  (Automatic, Confirmed, Ignored, Pending) and the outcome (Identified,
  Unmatched, Uncertain, No usable face), menus for Person and Camera, and
  **More** for a range of days, the quality and the page size. The face
  service filters and counts; every count is what the chip would show
  with the other groups as they are. The filters are in the address, a
  change replaces it and clears the selection. Cards are selected by
  their checkbox (on hover or focus, always while anything is selected),
  Shift-click for a range, `x`, Shift `x`, Ctrl A, or on a phone after
  **Select** or a long press. The heading's checkbox selects everything
  shown, and then offers **Select all N that match**.
  - **Label** and **Ignore** open one dialog with every selected open
    face as the crop the review is bound to; any can be left out, then
    one confirmation. Each face still gets its own preview, command and
    receipt, 25 to a request.
  - **Undo review** takes back the reviews of the selected faces, and a
    label's or an ignore's toast offers the same as Undo.
  - **Delete** asks once and says how many selected events have a name
    and are kept; the others go 200 to a request.
  - More than six items show progress with **Stop**. A lost or
    incomplete reply stops the run and sends nothing more. The result is
    one sentence; what was not done stays selected and says why on its
    card, and "Show details" lists it.
- **Needs review** (`/people/unknowns`). The queue is short (100 at a
  time) and filtered where it is shown: chips for the face quality (Good,
  Usable, Low), a Camera menu and **More** for days. The same selection
  and the same Label, Ignore and Delete, with a new profile made by the
  first label that succeeds. **Rescan faces** and the cleanup of unlinked
  activity ask in the shared dialog with their totals as facts; the typed
  `DELETE` is gone.
- **People** (`/people`). A search (`/` focuses it, Esc clears it) and
  chips for the access level and for profiles with and without reference
  photos, all in the address and counted over the directory. Selected
  profiles get **one access level** after one question that says who
  changes from what and who has it already, 100 to a request. A profile is
  added by name from the page.
- **A profile** (`/people/[id]`). The gallery has chips for the photo
  quality and a Source menu, in the address. Photos are selected like
  cards and **deleted together** after one question that says what
  recognition rests on afterwards, and warns when nothing would remain;
  100 to a request. The primary photo cannot be selected. One photo's own
  delete asks the same question. Deleting the profile asks once with what
  goes with it.
- **Dialogs.** One face and its related appearances (`FaceReview`,
  `RelatedReview`), the guide to a new photo (`ReferenceGuide`) and the
  enlarged photo (`ImageLightbox`) use the shared sheet and buttons, the
  safe button first, named checkboxes, and send nothing before their last
  step. No native `confirm()` or `prompt()` is left on these pages.
- **States.** Every list has a skeleton while it loads, "could not be
  read" with Try again, and an empty state that says what to do. Results
  and failures are toasts.

Changes of plan:

- **One value per chip group.** The face service's routes take one review
  state, one outcome, one person and one camera, so a chip replaces the
  choice in its group instead of adding to it.
- **No text search on face events.** The service has none; Person and
  Camera are menus. The People list has one, since it is short and
  filtered in the page.
- **Cards in a grid**, not rows: a face needs its crop at a size that can
  be judged.
- **Requests are chunked**: 200 face events, 25 reviews, 100 photos or
  profiles each, one chunk at a time, in the page. Closing the tab stops a
  run where it is; what was done stays done.
- **"All that match" holds at most 5,000 face events.** The page asks the
  service for the matching keys once and works on those.
- **Profiles have no bulk delete**, and a named sighting no delete at all.

Reconciled at the merge (2026-12-26), in the shared parts: an open filter
menu or form has the keys from the moment it opens (`lib/ui/keys.js`), so
Esc closes it and leaves the selection, also while the focus is still on
its chip; the bulk bar is the one place that clears a selection on Esc; a
toast that stays gives the page its height at the end, so no control is
kept under it.

Tests: `tests/people-bulk.test.js` (13, against `tests/people-harness.js`,
an in-memory face service), `tests/people-profiles.test.js` (17),
`tests/people-logic.test.js` (24) and the People parts of
`tests/dashboard.test.js`.

### Step 14, as built

Every Cameras and People page was gone through on the invented services at
1920, 1440, 768 and 390 px, with axe-core, a layout-shift observer and a
measure of every text size and control. The event view's own files
(`EventView`, `VerdictPanel`, `SubjectCard`, `NameFace`,
`lib/cameras/event.svelte.js`) were left to step 11, which
[did them](#step-11-as-built).

What was off, and is fixed:

- **Pages moved while they loaded.** Measured as layout shift (0.1 is
  the usual limit for "good"), before and after: Events at 768 px 0.84
  to 0.01; Live on a phone 0.56 to 0.04; Settings 0.18 to 0.03 (0.46 to
  0.02 on a phone); Zones from an event on a phone 0.34 to 0.02; Face
  events 0.50 to 0.06; Needs review 0.44 to 0.04; a profile on a phone
  0.19 to 0.02. The causes: the Cameras header's status line grew when
  it got a link and pushed the view links to a new row (below two panes
  they now have their own row); filter chips and their counts arrived
  after the list (a count's place is held at the width of the number it
  showed on the last visit, kept in `localStorage` for the fixed chips
  only, never a menu's names; the People pages hold the chip line's place
  without showing a filter before there is a list). On the deployed Face
  events page with the counts 1.5 s late, the three-digit counts took the
  chips from one row to two at 1920 px, a shift of 0.44; with the width
  remembered, none;
  the Settings panels, the Zones editor and a profile's Reference
  coverage stood in at another size than their content (the waits are
  laid out like what they stand for, with as many camera rows as the
  last visit saw, kept in `localStorage`); a face event's card grew when
  its photo arrived and "Review face" appeared (its place is held).
- **A tablet had a phone's fingers and a desktop's targets.** The 44 px
  sizes sat under `max-width: 640px` only. A touch screen of any width
  (`hover: none` and `pointer: coarse`) now gets them: the shared parts
  in `ui.css`, the view links, the Zones editor, a profile's upload, the
  day's "Select day", a face event's name.
- **Sizes off the type scale**: 10, 13.5 and 14.5 px and `rem` values
  between steps are now 10.5, 13, 14, 12, 12.5, 15 and 17 px (the mock-up
  itself has 13.5 px in two places; the proposal's scale wins).
- **axe, serious**: a chip that would show nothing was dimmed by 46%
  opacity, 3:1 on the page (now a colour of its own, above 4.5:1);
  "Select day", the shell's Search button and its assistant link had a
  name that was not what they show; a wait was a `div` with a label and
  no role (now `role="status"`, as on the People pages). Moderate: the
  list's day headings had no heading above them, and on a phone an open
  event left the page without its `h1`.
- **Zones**: the banner of the event the owner came from is there from
  the first frame, and the tools are there, switched off, while the
  shapes are read. Under 900 px of panel the tools have a row of their
  own: whether they fit beside the cameras depended on the cameras' names
  and changed as these arrived (0.44 at 768 px with late answers).
- **The Events list's heading** was 52 px while it waited and 61 px with
  its 44 px buttons on a touch screen (0.60 on the deployed page on a
  phone when the list was 1.5 s late); it is 61 px from the start.

- **The font arrived a frame after the first paint.** Text first set in
  the stand-in font is wider, so a row of chips wrapped one way and then
  the other and the list under it moved: 0.45 on the deployed Events page
  at 768 px, 0.27 on Face events at 1920 px. The first paint of the whole
  dashboard now waits for the font, 300 ms at most
  (`src/routes/+layout.js`); it was ready 25 to 30 ms after it was asked
  for.

All of the above was measured again with every answer 800 ms late, on a
second visit, on eleven pages at the four widths: every page is at or
under 0.05.

Checked and found right: no "Clear" or "Fluent" for a stream on any page;
no running animation under reduced motion; nothing scrolls sideways at
any of the four widths; a focus ring on every control (the search field
shows it on its frame, a zone's corner on its knob).

The leftovers of the earlier steps:

- **The 500-row re-read after a worker restart** is gone (above, under
  step 8).
- **"Recently deleted" is already paged in the page**: 50 rows, then
  "Show 50 more". `GET /trash` itself is not paged; that is the worker's.
- **The keyboard test that failed now and then** (`f` twice, in "the
  keyboard drives the player"): the browser has the player full screen a
  moment before it says so to the page, and the player went by what it
  had been told. A second `f` in that moment asked for full screen again
  and the player stayed there. `PanoramaPlayer.fullscreen()` now goes by
  the browser's own word. 1 run in 24 failed before, none in 24 after,
  and a test presses the second `f` in exactly that moment.

Left, with the reason:

- **In the event view**: nothing any more. Its type sizes and its 44 px
  controls on a tablet were done with [step 11](#step-11-as-built), and
  `tests/polish.test.js` includes it.
- **The page's own code for `/cameras` is 482 KB unpacked** on a first
  visit (the others 270 to 340 KB), since the event view and its player
  load with the list. Loading them when an event opens would delay the
  first open; not done.
- **A first visit in a browser that has never shown the page** has no
  remembered count widths. On Face events the counts, which were asked
  for after the list had answered, then took the chips from one row to
  two under the cards (0.47 on the deployed page at 1920 px). Closed on
  2026-12-26: the counts are asked for beside the list, the first cards
  wait up to 400 ms for them, and with nothing remembered the chips wait
  as a line of their own height until the counts are in. With invented
  faces at the width where the counts wrap the chips (1720 px) it was
  0.57 to 0.72 and is 0.04, whichever answers first. An older face
  service refuses the counts (404), which costs one request and changes
  nothing else.
- **Swipe to delete** is not built, as decided.

The built dashboard: 149 files, 1,417 KB (514 KB gzip) under
`_app/immutable`; 1,406 KB (511 KB) before this step, and 1,281 KB (449 KB)
before steps 12 and 13.

Tests: `tests/polish.test.js` (4: axe with nothing serious or critical,
no sideways scroll, the type scale and the streams' names on fifteen
pages and states at 1440 and 390 px and on each page while it loads; 44 px
controls at 390 and 768 px with touch), one more in
`tests/cameras-paging.test.js` (the restart), one in
`tests/event-view.test.js` (the second `f`) and one in
`tests/people-bulk.test.js` (a count's remembered width). 299 in all.

### Notifications, as built

Added on 2026-12-26, after the fourteen steps and outside the proposal.
The [notifier](../../../services/camera/README.md#notifications) is in
the agent and is off until the owner turns it on.

- **Cameras → Settings → Notifications** (`settings/Notifications.svelte`,
  `#notifications`), between Household notes and Storage. The master
  switch comes first and states itself in a sentence: "Off: nothing is
  sent. Decisions below show what would have been sent." Turning it on
  asks once and says who will be told; turning it off is one press. The
  switch is not part of **Save settings**, and cannot be turned on
  while changes are unsaved.
- **Two channels**, each a fieldset with the same controls: on or off,
  the levels that notify, at most how many in one hour, and quiet hours
  per level by the half hour on the home's clock, which is named.
  **Phone app** lists the phones that hold Camera notifications and
  says when the app has not registered for push or no push server is
  set. **Speakers and displays** adds a sentence or a chime, volume,
  "Say names aloud" (with what is spoken either way) and the targets:
  Music Assistant speakers and displays that take announcements. A
  chosen target that is no longer offered stays listed as "not found
  now" so it can be removed.
- **Test buttons**, one per channel, with "Sends one clearly labelled
  test now, also while notifications are off" beside each. The answer
  names who it reached and why not the others.
- **Cameras**: a checkbox per watched camera.
- **Recent decisions**: counts per day (phone, speaker, held back with
  the reasons, level does not notify), then a row per event with its
  time, camera, level, one line ("Would have notified: phone", "Not
  notified: quiet hours") and what would have been said, linking to
  the event. Events whose level simply does not notify are counted and
  listed only on request. A deleted event has no link.
- **Replay stored events in shadow**: the last 1 to 60 days with the
  saved settings, the result in numbers, and its decisions as a second
  list. It says it sends nothing.
- **The mark on an event** (`NotifyMark.svelte`), under the verdict
  line: the same one line and a link to the section. An event from
  before notifications shows what the last replay decided ("In the
  last replay: would have notified: phone"). Nothing is shown for a
  quiet event whose level simply does not notify, for an event nothing
  was decided for, or while the agent cannot be asked.
- **Permissions** has **Camera notifications** under Camera events, off
  for every phone.
- Shared parts only (`panel`, `seg`, `rowlist`, `field`, `btn`,
  `StatusPill`, `VerdictBadge`, `ConfirmDialog`, toasts). The words are
  in `lib/cameras/notify.js`, the state in `lib/cameras/notify.svelte.js`.
- Tests: `tests/notify-logic.test.js` (9), `tests/cameras-notify.test.js`
  (11), one Permissions test in `tests/dashboard.test.js`, and two
  states in `tests/polish.test.js` (the section turned on with every
  kind of decision, and an event with its mark). 335 in all.
- Not built: a notification's own page, rules by zone, and anything on
  the phone.

### Line kinds

Added on 2026-12-26, after the fourteen steps.

- A line row in the Zones list has its kind beside **Flip inside**:
  **Boundary**, **Doorway** or **Way in from elsewhere** (`passage` in
  the worker). On a narrow list the two controls take a row of their
  own, 44 px high on a tablet or phone.
- The kind is the line's stroke on the picture, in the list's swatch and
  over an event's video: whole for a boundary, long dashes for a
  doorway, dots for a way in. The colour stays the line colour, so the
  kind never rests on colour alone.
- The tick still points to the inside and the word beside it says what
  the inside is: "property side", "house side" or "this view". The row
  says it too ("line · 2 points · the tick points to the house side"),
  and the note under the list says it in a sentence, such as "The
  inside is the house side: the tick points at the door."
- **What each kind means** lists the six kinds of area and the three of
  line. Each has what it is for and the sentences a verdict is told
  about it, with `<name>` for the shape's name, both directions for a
  line. The sentences come from the worker (`words` in the zones
  answer), so the page has none of its own. `tests/fixtures-cameras.js`
  reads the worker's pinned copy, `services/camera/tests/wording.json`.
- A worker from before there were kinds sends no `line_kinds`. The page
  then offers no kind and every line is a boundary.
- The Where menu has "Came out of the house", "Went into the house",
  "Came into view from elsewhere" and "Went out of view to elsewhere".
- Tests: two in `tests/zones-logic.test.js`, three in
  `tests/cameras-zones.test.js` and one state in `tests/polish.test.js`.
  340 in all.
