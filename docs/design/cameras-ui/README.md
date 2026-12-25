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
| 5 | Selection and bulk actions | not started |
| 6 | The event view | not started |
| 7 | Live and Settings views | not started |
| 8 | Server list | not started |
| 9 | Server bulk and trash | not started |
| 10 | Small pictures and caching | not started |
| 11 | Corrections | not started |
| 12 | Zones editor | not started |
| 13 | People pages on the shared parts | not started |
| 14 | Polish and checks | not started |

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

- Step 5: `SelectionHead`, `Pick` and `BulkBar` around `EventList`, with
  `lib/bulk/selection.js` and `runner.js`.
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
it): the list on screen about 0.55 s after the page starts; a chip 0.13 to
0.16 s; clearing the filters 0.22 s; "Fold quiet" off (all 500 rows) 0.3 s;
a key in the search 0.05 s; a refresh without changes 0.12 to 0.16 s
including the invented worker's answer; 84 small pictures asked for after
scrolling all 500 rows.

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
