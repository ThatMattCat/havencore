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
| 4 | The new list | not started |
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

- Step 4: replace `EventList` and `EventRow`; put `FilterChips` in
  `EventFilters`; add filter keys to `address.js` (`readFilters`, `href`,
  `listed`).
- Step 5: `SelectionHead`, `Pick` and `BulkBar` around `EventList`, with
  `lib/bulk/selection.js` and `runner.js`.
- Step 6: re-lay `EventView`, `VerdictPanel`, `SubjectCard`; the player's
  crop and minimap go in `PanoramaPlayer` over `overlay.js`.
- Step 7: `live/+page.svelte` and the three Settings panels.
- Steps 8 to 11: `worker.svelte.js` is the only reader of the list, and
  `event.svelte.js` holds every action on an event.
