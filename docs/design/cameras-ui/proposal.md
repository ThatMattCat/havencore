# Cameras pages: design proposal

Written on 2026-12-25 for the owner of HavenCore. Nothing has been built and
nothing in the repository or the running system was changed. This is one of
three files:

- `review.md`: what is wrong with the pages today, in priority order.
- `proposal.md` (this file): the decisions to make, the dashboard's design
  system as it really is, the proposed design, the shared patterns and the
  build plan.
- `mockup.html`: a click-through of the proposal with invented data. Open it
  in a desktop browser, then narrow the window or open it on a phone.
  `screenshots/` holds pictures of it at 1920, 1440 and 390 wide.

Contents:

1. [Decisions for the owner](#1-decisions-for-the-owner)
2. [The dashboard's design system as it is](#2-the-dashboards-design-system-as-it-is)
3. [The design](#3-the-design)
4. [Shared patterns](#4-shared-patterns)
5. [Applying the patterns to the People pages](#5-applying-the-patterns-to-the-people-pages)
6. [What the server has to provide](#6-what-the-server-has-to-provide)
7. [Implementation plan](#7-implementation-plan)
8. [The mock-up: how to use it, what changed in each pass, what is still weak](#8-the-mock-up)

## 1. Decisions for the owner

Each has a recommendation. The mock-up shows the recommended choice.

| # | Decision | Recommendation | The other choice |
|---|---|---|---|
| 1 | **What the list shows first** | Every event, newest first, grouped by day, with runs of quiet events folded into one line. One chip, "Worth a look", narrows to concern, notable, no verdict and unknown faces. | Open on "Worth a look" only. On most days that list is empty (all 88 stored events are "none" today), and the owner would miss who came and went. |
| 2 | **How delete behaves** | Deleted events go to "Recently deleted" for 24 hours and can be brought back. One event deletes at once with an "Undo" toast. Several events ask once, stating how many, how much space and how many are notable or have a person. | Delete for good at once. Then every delete, also of one event, needs a confirmation, and a slip cannot be repaired. |
| 3 | **Four views instead of three tabs** | Events, Live, Zones, Settings, each with its own address. Live pictures move to Live. Watched cameras, household notes, storage and today's "All cameras" tab move to Settings. | Keep everything on Events. This is what pushes the first event below the first screen today. |
| 4 | **A day timeline across cameras** | Yes, as a thin strip under each day's heading in the list (three lanes, midnight to midnight, one tick per event). It is a way to jump, not a second page. | A separate timeline page. Not worth it for about 80 events a day and three cameras. |
| 5 | **The word for linked events** | "Visit": "One visit, 3 events" above the player, a blue bracket and "Visit" on the rows. It describes the "Continues from / Continues in" links on one camera that exist today. | "Linked events". More exact, less clear. If the earlier, removed "visits" feature makes the word confusing, choose this. |
| 6 | **New corrections** | Add three, in this order: "Wrong, it should have been…" on a verdict; "Not Resident A" on a recognised or carried name; "Not a cat" on a species. Each sits next to what it corrects. Each needs a small worker route (section 6). | Keep only "Who is this?" and yes/no. The owner then cannot correct a wrong name or say what a verdict should have been, which is what tuning needs. |
| 7 | **How the player opens** | Filling the height, following the subject that decided the verdict, with a small picture of the whole view in the corner. "Whole" shows the entire panorama. | Always the whole picture. A person is then 12 px tall on a phone. |
| 8 | **Words** | Remove the camera maker's stream names "Clear" and "Fluent" from the pages: "recorded", "analysed", "full quality", "live picture". Scores and frame counts go behind "Details". | Keep them. They appear in more than twenty texts and mean nothing to anyone but the developer. |
| 9 | **Which clock** | The home's clock everywhere, whatever the browser's time zone. | The browser's zone. Today the page mixes both. |
| 10 | **Light theme** | Not here. The dashboard has no light theme at all (`color-scheme: dark` only), so the mock-up is dark only. The tokens in section 2 would allow one later for every page at once. | Add a light theme for the camera pages alone. They would then match nothing. |
| 11 | **Thumbnails cropped to the subject** | Yes. The worker saves a second, small picture around the subject that decided the verdict. Today every front camera thumbnail shows the same parked car. | Keep the squeezed whole picture. No worker change, and events stay indistinguishable. |
| 12 | **Scope of the shared styles** | Define buttons, chips, badges, the bulk bar, the confirmation dialog and toasts once in `theme.css` and `lib/components`, use them on Cameras and People now, and move other pages over when they are next touched. | Style Cameras locally again. That would be the dashboard's thirteenth button definition. |
| 13 | **Phone** | The same pages in a phone browser now, built for touch (section 3.11). The filters, paging and bulk routes of section 6 are the ones a later app screen would use. | Wait for the app. The owner asked for a phone browser. |

## 2. The dashboard's design system as it is

Extracted from `services/agent/frontend/src/lib/theme.css`, the shell in
`routes/+layout.svelte`, the home page (`routes/+page.svelte`,
`DashboardHero.svelte`) and the other pages' own styles. The home page,
Permissions and Devices are the best-made pages and are the reference.

### 2.1 Colour

One dark theme. All tokens are in `theme.css` lines 1 to 25.

| Token | Value | Role |
|---|---|---|
| `--canvas` | `#0c0e16` | page background, input wells |
| `--sidebar` | `#10121c` | sidebar, phone header |
| `--panel` | `#151823` | panels, cards, dialogs |
| `--surface` | `#1b1f2e` | raised fill inside a panel |
| `--hover` | `#202435` | hover fill, quiet button fill |
| `--selected` | `#292540` | selected row, tab or nav item |
| `--edge` | `#282d3e` | default 1 px border |
| `--strong-edge` | `#383e55` | dialog and control borders |
| `--heading` | `#f5f6fe` | headings |
| `--text` | `#e2e5f3` | text in rows |
| `--secondary` | `#bbc1d4` | secondary text |
| `--muted` | `#969fba` | meta text, icons at rest |
| `--accent` | `#b7a9ff` | links, active states, focus ring, heading icons |
| `--primary` | `#6955d9` | filled button |
| `--violet` | `#997dff` | checkbox tint, input focus |
| `--mint` | `#57dcb0` | good |
| `--blue` | `#78baff` | information |
| `--amber` | `#ffbd70` | warning |
| `--danger` | `#ff939d` | error, destructive |

**Where it is inconsistent.** Pages type colours in place: Permissions has a
private palette of 41 values, the camera pages have their own status colours
(`#7be08a`, `#ffb86b`, `#ff8f8f`, `#ff5d5d`), error banners exist in three
recipes, and several pages carry leftovers of another palette (`#c4b5fd`,
`#818cf8`, `#94a3b8`). Only the home page derives its tints from the tokens.

**Pick.** Tokens only. Add the few that pages keep reinventing:

| New token | Value | Role |
|---|---|---|
| `--selected-edge` | `#665399` | border of a selected row or pressed chip (Permissions' value) |
| `--well`, `--well-on` | `#2b2d43`, `#413764` | count badge fill, at rest and on a pressed chip |
| `--tint-mint`, `--tint-amber`, `--tint-danger`, `--tint-blue`, `--tint-violet` | the status colour at 7 to 12% | fill behind coloured text (the home page's `#57dcb012` generalised) |
| `--kind-person`, `--kind-vehicle`, `--kind-animal` | `--violet`, `--blue`, `--mint` | boxes, paths, timeline lanes |

Zone colours stay the worker's own (green property, blue street, orange
driveway, pink door, yellow line), because the owner has learnt them.

### 2.2 Type

DM Sans Variable, self-hosted, with `system-ui` as fallback. No base size is
set; 13 px is the most used size, then 12, 11 and 14.

| Role | Best pages | Pick |
|---|---|---|
| Page title | 27 px, weight 650, tracking -0.035em (home). Weight is 600 to 650 elsewhere. | 27 px / 650. 22 px under 640 px. |
| Panel heading | 17 px / 630 with a 20 px accent icon (home). 16 px on `Card`, 20 px on Permissions. | 17 px / 630 with icon. |
| Row title, event headline | 14 to 15 px / 580 to 630 | 14 px / 630 in rows, 17 px / 630 for the open event's headline. |
| Body | 13 or 14 px | 13 px in dense lists, 14 px in forms and dialogs. |
| Meta | 12 or 13 px in `--muted` | 12 px, 12.5 px where a line needs to breathe. |
| Small label | uppercase 10.5 px / 700, tracking 1.45 px (sidebar). Four other trackings elsewhere. | The sidebar's, for menu and group headings only. |
| Numbers | `tabular-nums` on tables and home rows | Tabular for every time, count and duration. |

**Inconsistent:** about 45 font sizes, px and rem mixed (`0.8125rem` 36 times
beside `13px` 95 times). **Pick:** px, and only 27, 20, 17, 15, 14, 13, 12.5,
12, 11 and 10.5.

### 2.3 Spacing, widths, radii

- Shell: content up to 1,510 px wide, padded by `--gutter`
  (`clamp(23px, 2.55vw, 42px)`, less under 820 px). Grid gap `--gap`
  (`clamp(14px, 1.4vw, 22px)`). Panel padding `clamp(16px, 1.55vw, 24px)`.
- **Inconsistent:** Permissions caps itself at 1,210 px, People and Cameras at
  1,100 px. **Pick:** the shell's 1,510 px for Cameras, because the picture is
  very wide. Small gaps: 6, 8, 10, 12.

| Radius | In use | Pick |
|---|---|---|
| Panel | `--radius` 17 px (home, `Card`), 14 px (Permissions, Devices, camera cards), 10 and 8 px elsewhere | `--radius` (17, 15 on phones) for panels and dialogs |
| Card inside a panel | 14, 10, 8 | `--radius-card: 14px` |
| Button, input | 6, 8, 9, 10, 12 | `--radius-control: 10px` (home, Devices, sidebar), 9 px for small buttons |
| Badge, tag | 4, 8, 10, 17, 999 | `--radius-tag: 8px` (the home page's status pill) |
| Filter chip | none exist | `--radius-pill: 999px`, to tell "press to filter" from "this is a status" |
| Thumbnail | 6, 8, 10 | 9 px |

### 2.4 Elevation and motion

- The system is flat: fill plus a 1 px border. Shadows exist only on dialogs
  (`0 28px 85px #0305109e`, backdrop `#03050dc2` with a 6 px blur) and on
  Permissions' sticky footer (`0 -10px 24px #0f111740`). The hero alone uses a
  gradient and a blurred form. **Pick:** keep it flat. Two more shadows only:
  a floating one for popovers, toasts and the phone bulk bar, and the
  Permissions footer shadow for the docked bulk bar.
- Motion: colour, background, border and shadow change in 0.16 s. The home
  stat tiles lift 2 px on hover. One global rule removes all animation under
  `prefers-reduced-motion`. **Inconsistent:** the global transition is declared
  on `:hover` only, so it runs on the way in and snaps on the way out.
  **Pick:** declare it on the element. Popovers and toasts rise 4 to 8 px in
  0.14 to 0.18 s. Nothing else moves.

### 2.5 Icons

Lucide (`@lucide/svelte`), imported one by one through `lib/icons.js`. Sizes
16 to 17 in rows, 19 in the sidebar, 20 in panel headings; stroke 1.8 to 2.
Half the pages have no icons, and Permissions draws its own. **Pick:** Lucide
everywhere, 14 to 16 in buttons and chips, 20 in headings, 22 in empty states.

### 2.6 Patterns

| Pattern | As it is | Pick |
|---|---|---|
| **Panel** | Home: `--panel`, 1 px `--edge`, `--radius`; heading row with icon left and a link right. Camera Events and Zones use `--surface` with no border. | Home's. |
| **Button** | No shared look. Twelve or more local definitions: heights 31 to 48 px, radius 6 to 10, four primary fills (gradient, solid `--primary`, `--accent` with dark text, `#6144c9`), three danger looks. Camera Events and Zones have none, so about forty actions render as plain text. | One `.btn` in `theme.css` (section 4.1): Permissions' colours with the home page's radius. |
| **Input, search** | Background, border, radius and focus all vary. Search-with-icon is built three ways. | Devices' wrapper: `--panel`, `--edge`, a leading icon, accent border on focus. |
| **Status pill** | `StatusBadge` (17 px radius), home `.state` (8 px, tinted, with a dot), `.chip` (10 px), camera `.pill` and `.badge` (999 px, solid fills). | Home's `.state`: tinted fill, coloured text, 6 px dot. |
| **Tabs** | Three forms: the segmented `.sub-nav` (People as links, Cameras as buttons), underline tabs (Devices, Permissions), button pairs (Memory, System). | `.sub-nav` as links to real routes, top right of the header, as People does. Segmented buttons (`.seg`) for a choice inside a panel. |
| **Selected row** | `--selected` fill everywhere; the border is `--violet`, `#665399`, `--accent` or none. | `--selected` with `--selected-edge`. |
| **List and detail** | Built three ways. History: list and detail side by side, each scrolling; under 1,050 px one replaces the other with a back button. Permissions: a grid with a sticky list. | History's behaviour, on a grid, switching on the container's width. |
| **Dialog** | `Modal.svelte` wraps a native `<dialog>`: Esc and backdrop close it, focus returns to the opener. Each user draws its own surface. Seventeen native `confirm()` calls and one `prompt()` remain, two of them on the camera pages. | One `ConfirmDialog` on `Modal` (section 4.4). No native `confirm()`. |
| **Feedback** | No toast exists. Success is a banner, a coloured paragraph, a "· saved" flash or a changed button label, depending on the page. | One toast region (section 4.5). |
| **Loading** | The word "Loading…". No skeleton anywhere. | Skeletons shaped like the content for lists and the event view. "Loading…" stays for small panels. |
| **Empty and error** | Best: Permissions (icon, heading, sentence, primary button) and the home page ("Unavailable" with Retry). Elsewhere a grey or red sentence. | Permissions' form: an icon tile, a heading, one sentence, one action. |
| **Checkbox** | Native, tinted violet, 13 to 20 px. | A drawn 18 px box inside a 30 px target (44 px on phones), with a mixed state. |
| **Focus** | One global ring: 2 px `--accent`, 2 px offset. Some pages remove it for mouse focus. | The global ring, never removed. |
| **Breakpoints** | About twenty values, `@media` and `@container` mixed. | Container queries on the page: two panes from 1,000 px, phone rules under 640 px. The shell's own 820 px switch stays. |
| **State in the address** | History (`?entry=`) and Devices (`?domain=`) only. | Views as routes, everything else as query parameters. |
| **Keyboard** | Ctrl K opens page search. Nothing else. | Section 3.10. |

## 3. The design

### 3.1 Information architecture

```
/cameras                     Events   (the default)
/cameras?event=<id>          Events with one event open
/cameras?level=notable,concern&has=person&who=unknown&cam=front&tag=at_door&q=parcel
/cameras/live                Live pictures and "Record 15 s"
/cameras/zones?cam=front     Zones editor
/cameras/zones?cam=front&from=<event id>     …drawing on that event's picture
/cameras/settings            Watched cameras, household notes, storage, stills
```

- The header is one row: the title, one line of status ("3 cameras
  watching", plus "Front is recording" or "Share unavailable" when true,
  linking to Live or Settings), and the four views as the dashboard's
  segmented navigation. On Events this row and two rows of filters are all
  that stands above the list: the first event starts about 250 px from the
  top at 1440×900, against 820 px today.
- The browser's Back button closes an open event, then leaves the page.
  Reloading restores the view, the filters and the open event. A link to
  `/cameras?event=<id>` is what a later notification would carry.

Where today's parts go:

| Today | Proposed |
|---|---|
| Live card and its diagnostics, first on Events | Live view. Stream sizes, memory and reconnects under Settings → a camera's "Details". |
| "Cameras · 3 watched" card and picker | Settings → Watched cameras |
| "Household notes" button in the filter row | Settings → Household notes. The verdict's "Why?" links to it. |
| Share line under the live picture | Settings → Storage, a word in the header status, and a banner on Events while the share is away |
| "All cameras" tab | Settings → Stills and locations, unchanged inside |
| Zones tab | Zones view, also reached from any subject's "Where" |

### 3.2 The event list

Rows, not cards. One column, 360 to 460 px wide beside the open event, full
width on a phone.

**Three kinds of row.**

| Row | For | Height | Contents |
|---|---|---|---|
| Full | any event with a person or an animal, any verdict other than "none", any event the owner answered, recording and analysing | about 100 px | checkbox · thumbnail cropped to the subject (104×58) with its box · time, camera, a moon at night, "Visit" when linked, the verdict badge at the right (omitted for "none") · the verdict's sentence in two lines · identity chip, species or vehicle count, the most telling place, duration |
| Quiet | "none" with only vehicles on the street, or nothing moving | 46 px | checkbox · small thumbnail · time, camera, "2 vehicles on the street" or "nothing moved", duration |
| Run | three or more quiet events in a row, folded | 46 px | checkbox for all of them · "12 quiet events · 12:12 to 14:26" · "8 with vehicles passing, 4 with nothing moving" · Show |

- **Grouping.** A sticky heading per day: "Yesterday · Mon 11 Jan · 76
  events · 6 worth a look", with "Select day". Under it the day strip
  (section 3.6).
- **De-emphasising "none".** A "none" event gets no badge and grey text.
  Quiet ones shrink to one line and fold into runs. "Fold quiet" in the list
  heading turns folding off. A recognised resident coming home is "none" and
  still gets a full row: it is what the owner wants to check.
- **Linked events** share a blue bracket at the left edge and say "Visit".
- **States on a row:** hover, focus ring, selected (violet tint), open
  (`--selected` with border), pressed. "Recording" and "Analysing" replace
  the badge. An event on a share that is away keeps its row, dimmed
  thumbnail and a cloud-off mark.
- **One-event actions.** A delete button appears on hover and focus at the
  row's lower right. On a phone, swipe the row left.

**Filters.** Two rows above the list (one on screens wide enough).

- Search: "Search names, cameras, reasons". Matches person names, camera
  names, the verdict sentence, kinds and place words. `/` focuses it, Esc
  clears it. `?q=`.
- "Worth a look": concern, notable, no verdict, or an unknown face. `?look=1`.
- Verdict chips with counts: Concern, Notable, No concern, No verdict. `?level=`.
- Contains chips with counts: Person, Vehicle, Animal. `?has=`.
- Three menu chips, because their options grow: **Who** (anyone recognised,
  each enrolled person by name, name carried over, unknown face, no usable
  face; `?who=`), **Where** (at the door, on the property, on the driveway,
  came onto the property, on the street; `?tag=`), **Camera** (every watched
  camera; `?cam=`). A menu chip shows its choice ("Camera · Front") or how
  many are chosen.
- Within a group the choices are "or"; between groups "and". Each count is
  the number of events the chip would show with the other groups as they
  are. A chip with a count of 0 is dimmed, not removed.
- "Clear filters" appears when any is set. Filters look at every stored
  event, not only the loaded ones, and the empty state says so.
- Changing a filter clears the selection (as the People branch does).

**Long lists.** Fifty rows per page from the server, older ones on reaching
the end of the list (and a "Load older events" button). Only rows near the
viewport are in the document; day headings and folded runs keep the
scrollbar honest. The list is told about changes since its newest row
instead of fetching everything every 4 s (section 3.13).

### 3.3 Selection and bulk actions

Defined as a shared pattern in section 4.2. On this page:

- A checkbox on every row and run, and in the list heading. `x` selects the
  focused row, Shift-click and Shift-`x` select a range, Ctrl A selects
  everything loaded, "Select day" selects a day, a run's checkbox selects its
  events.
- Selecting everything loaded offers "Select all 1,302 that match". That
  selection is the filter itself, minus anything unticked afterwards, so it
  covers events that were never loaded.
- The bulk bar docks at the foot of the list on a desktop and floats at the
  bottom of the screen on a phone: "4 selected ✕ · Judge again · Right ·
  Delete". Esc clears the selection.
- **Delete** asks once (section 4.4): "Delete 1,302 events?", the space
  freed, how many are "none", how many are notable or concern and how many
  have a person in them (in amber), how many were never loaded, how many will
  be skipped because the share is away. Cancel has the focus. Then a progress
  toast with Stop, and a result toast with Undo.
- **Judge again** runs the existing judging job over the selection.
  **Right** records "this verdict was right" on each, which is the cheap way
  to confirm a day of quiet events before deleting them.
- Events being recorded cannot be deleted; they are skipped and counted.

### 3.4 The event view

Beside the list on a desktop, its own screen on a phone. Top to bottom:

1. **Header.** The verdict badge and the verdict's sentence as the headline:
   it is the best title an event has. Under it: camera, day and time, length,
   what opened it. At the right: previous and next event in the list (`k`,
   `j`), delete, close.
2. **Verdict line.** "Judged by the chat model at 03:25 · the pictures
   lowered it from Concern", "Why?", and "Was this right? Right · Wrong".
   - **Why?** opens the facts as a table: "In the pictures: …", "From the
     facts alone: Concern. …", when and whether it was dark, the zones and
     their revision, each subject with identity, seconds in view and place,
     the household notes' revision with a link to edit them, and "Judge
     again".
   - **Wrong** opens "It should have been [No concern] [Concern]" and a note
     field with Save and "Remove my answer". The note is saved by Save or
     Enter, not only by pressing Yes or No as today.
   - When the pictures could not be used the line says so and "Why?" gives
     the reason.
3. **Linked events.** "One visit, 3 events · 23:10 · 69 s later · 23:12 ·
   70 s later · 23:14", the open one marked. One press moves along the chain.
   This replaces the sentence with a button inside one subject's row.
4. **The player** (section 3.5).
5. **Subjects**, people first, then animals, then vehicles that touched the
   property. Each is a card:
   - Head: an icon in the kind's colour, the name ("Resident A", "Probably
     Resident A", "Unknown person", "Person", "Cat"), the identity chip,
     "Decided the verdict · first seen 0:34 · 26 s in view", and "Show",
     which jumps the player there and follows it.
   - **Who** (people): "Matched Resident A with 0.99 of 1." / "Not recognised
     here. The name comes from the event at 17:42, where this person was
     recognised and then carried on into this one." / "A usable face that
     matches nobody enrolled." / "No face good enough to compare." Then the
     saved face pictures and how many views there were. Corrections right
     there: "Not Resident A"; for a carried name "Yes, Resident A" and "Not
     Resident A"; for a face without a name "Who is this?" (a dialog: the
     faces, a person or a new one, "Add to their pictures").
   - **Kind** (animals): "Probably a cat, decided by the chat model from one
     picture. The detector said bear." with "Not a cat".
   - **Where**: the worker's sentence ("Crossed onto the property over the
     Property line at 0:13, at the door (Porch) from 0:22 to 0:31…"), with
     "Wrong? Fix the zones on this picture", or "Not known. Back yard right
     has no zones drawn yet." with "Draw zones on this picture".
   - **Pieces** (joined tracks): "3 pieces joined into one person. Weakest
     link: fair." and one line per join with a button that plays the gap.
     The strength number is in brackets at the end.
6. **Also in view**: vehicles that only passed on the street, one line each
   with "Show". Parked and still objects are a player toggle, not rows.
7. **Recording and analysis details**, closed: the event's id, where it is
   stored and its size, the recording's size, the original file, analysis
   time and counts, "Analyse the video again", "Apply the current zones".

### 3.5 The panoramic player

The recordings are 32:9 (front) and 8:3 (back yards). Shown whole, a person
is a few pixels tall on anything narrower than a desktop.

- **Two views.** "Fill" (the default) fills the available height and shows a
  window onto the panorama. "Whole" shows the entire picture. `f` or a
  double-click switches.
- **Follow.** In Fill the window follows the chosen subject, easing after
  it. Dragging the picture, or the corner picture, turns Follow off; `c` or
  the Follow button turns it on again.
- **The whole picture in the corner** with the window as a white frame and a
  dot per subject in view. Press or drag in it to move the window.
- **Zoom** 1× to 4×: the + and − buttons on the picture, Ctrl-wheel, `+`
  and `-`, pinch on a phone.
- **Controls below the picture, never over it**: play, time, a scrub bar
  with an amber mark where the sensor fired, speed (1×, 2×, 4×, 0.5×), wide
  player (hides the list, `t`), full screen.
- **A lane per subject** under the scrub bar: a bar where it is in view,
  dots where joined pieces have a gap. Pressing a lane or its label chooses
  the subject and jumps there. This replaces the "Jump" and "Gap" buttons.
- **Overlay toggles**: Boxes (`b`), Paths (`p`), Zones (`z`), Still (parked
  and other still objects, with their count). Boxes carry the subject's
  name. A path is solid where the subject was seen and dotted across a gap.
  Zones are drawn faintly with their names. Overlay text and lines keep one
  size on screen at any zoom and are drawn at the screen's pixel density.
- **Height.** On a desktop the player takes what is left of the pane minus
  about 110 px, so the first subject card's head is always in sight: "who
  was it" needs no scrolling. On a phone it is about 62% of the width, at
  least 200 px.
- **When there is no video**: the still picture with a plain overlay.
  "The share is unavailable: this event's video is stored there. Its report
  and tags are shown from the local copy." / "Video not kept: nothing moved."
  / "Being analysed, about a minute." / "Recording now", with "Watch live".

### 3.6 Is a day timeline across cameras worth it?

Yes, small. Under each day's heading: one lane per camera, midnight to
midnight, the dark hours shaded, one tick per event. Concern ticks are red
and taller, notable amber, events with a person violet, the rest grey; the
open event is ringed. Pressing a tick opens the event. It shows at a glance
when things happened and on which camera, makes a visit across the night
visible as a cluster, and costs about 60 px per day. It is drawn from the
list rows the page already has. A full page for it would be a second way to
see the same eighty events.

It is a pointer aid: every tick's event is also a row, so keyboard and
screen-reader users lose nothing. Ticks are 3 px wide with a larger pressable
area; on a phone the rows are the main way in.

### 3.7 Live

One panel per watched camera: name, state ("Recording · 0:37" or
"Connected"), the person, vehicle and animal sensors as pills (the one that
is on says "on" and is red, not only filled), and "Record 15 s". The front
camera spans the width; the two back yards sit side by side on a wide screen.
A picture refreshes only while its panel is on screen and the tab is in
front, and only when the worker has a new one.

### 3.8 Settings

Four panels: **Watched cameras** (each with state, "Details" for stream
diagnostics, "Remove" with a confirmation; "Add a camera" opens the picker
from Home Assistant), **Household notes** (the two note fields, "Save
notes", "Judge stored events again" with its progress as a toast that stays
while the owner moves about), **Storage** (the share and its fill, the local
buffer and what waits there, "Recently deleted"), **Stills and locations**
(today's "All cameras" content).

### 3.9 Zones editor

Kept: one camera at a time, areas and lines, click the corners, Enter to
finish, drag to adjust, a new revision per save, re-tagging afterwards.

Changed:

- **Arriving from an event.** "Fix the zones on this picture" opens the
  editor on that event's still with the subject's path drawn on it, and a
  banner: "Drawing on the picture from the 03:21 Front event… Saving applies
  the zones to that event again. Back to the event." This is the missing
  step in "correct a wrong zone".
- The camera choice is a segmented control, "Area", "Line" and "Save" are
  real buttons, and Save is disabled until something changed.
- The picture can be zoomed and panned like the player (required on a
  phone, where the whole picture is 92 px tall). Corner handles are 24 px,
  44 px to the touch, and can be reached with Tab and moved with the arrow
  keys; Delete removes a corner.
- The list of shapes under the picture: colour, name (edited in place),
  kind (a select), corners. Choosing a row highlights the shape and the
  other way round.
- Undo and redo for every change instead of one "Cancel" that discards
  everything. Leaving with unsaved shapes asks first.
- After saving, the re-tag offer is the confirmation dialog and its progress
  a toast.
- A camera with no zones says what that costs: "Until there are some, events
  on this camera cannot say where a subject was, and an unidentified person
  is always notable."

The mock-up shows this view as a static screen: shapes can be chosen, not
drawn.

### 3.10 States

| State | List | Event view |
|---|---|---|
| Loading | six skeleton rows | skeleton headline, picture and card |
| No events yet | icon, "No events yet", what opens an event, "Open Live to record 15 s" | "Nothing to show" |
| Nothing needs a look | green tick, "Nothing needs a look", "None of the 1,289 stored events is a concern, notable, without a verdict or has an unknown face", "Show all events" | "Choose an event" |
| No match | "No event matches", "Filters look at every stored event", "Clear filters" | unchanged |
| Nothing open (desktop) | | "Choose an event. Pick one from the list, or press j and k to walk through them." |
| Recording, analysing | a row with a pulsing "Recording" or a spinning "Analysing" | the still with the matching overlay; the verdict line appears when there is one |
| No verdict | hollow "No verdict" badge, counted as worth a look | "The chat model gave no verdict", the reason, a primary "Judge again" |
| Share unavailable | an amber banner above the filters with a link to Storage; affected rows dimmed with a cloud-off mark; their delete disabled with the reason | the report from the local copy, the picture with "The share is unavailable" |
| Worker unavailable | amber triangle, "The camera worker is not answering. Recording may have stopped. Events already stored are safe.", "Try now" | "Nothing to show" |
| An action failed | a red toast that says what and why ("Not deleted: the share is unavailable"), and stays until dismissed | |
| The open event has gone (deleted, pruned) | its row leaves | "This event no longer exists", with the next event offered |

### 3.11 Keyboard

`?` shows this list.

| Where | Keys |
|---|---|
| List | `j` `k` next and previous event · `x` select · Shift-click a range · Ctrl A everything loaded · Delete deletes the selection or the open event · Ctrl Z undoes the last action · `/` search · Esc clears the selection, a search or a menu, or goes back on a phone |
| Player | Space play and pause · ← → 1 s (with Shift 5 s) · `f` whole or fill · `c` follow · `+` `-` zoom · `b` `p` `z` boxes, paths, zones · `t` wide player · `1`…`9` choose a subject |
| Verdict | `r` right · `w` wrong |

Letters act only when no field has the focus and no dialog is open. Focus
moves with the action: opening an event on a phone moves it to "Events"
(back); closing returns it to the row; a dialog returns it to its opener.
Changes are announced in a polite live region ("4 selected", toasts).

### 3.12 Phone

- One pane at a time. Opening an event replaces the list and hides the page
  header, filters and view navigation; a sticky bar holds "← Events",
  previous, next and delete. Back returns to the same scroll position.
- The view navigation spans the width, four equal parts, 44 px high.
- Filters are one row that scrolls sideways. The Who, Where and Camera menus
  open as a sheet from the bottom with 48 px rows.
- Checkboxes are hidden until selecting starts: press and hold a row, or
  "Select" in the list heading. The bulk bar floats at the bottom, above the
  toasts.
- Swipe a row left to delete it (it can be undone).
- The player: drag to pan, pinch to zoom, double-tap for whole or fill.
  Controls are 44 px. The overlay toggles are a row that scrolls sideways.
- Every control is at least 44×44 px. Today 34 of 89 are smaller.
- Dialogs are nearly full width with full-width buttons.

### 3.13 Words

| Today | Proposed |
|---|---|
| Clear analysed | (nothing: it is the normal state) |
| Clear connected | Connected |
| Fluent boxes | Live boxes |
| Original Clear file | Original file |
| Re-analyse | Analyse the video again |
| Re-tag this event | Apply the current zones |
| Parked / still objects | Still |
| Yes / No under "Was this right?" | Right / Wrong |
| "match 0.991 · best 3 of 114 usable faces from 535 frames" | "Matched Resident A with 0.99 of 1." and "Best 3 of 114 usable views." |
| "Joined (strong, 0.93): The camera sent nothing for 1.6 s…" | "The camera sent nothing for 1.6 s… (strong, 0.93)" |
| "Continues from the event at 15:50:05 1 s earlier · link 0.99" | "One visit, 2 events · 15:50 · 1 s later · 15:50" |
| Raw event ids in pills | only under "Recording and analysis details" |

### 3.14 Performance budget

| What | Today | Budget |
|---|---|---|
| List refresh | 54 KB every 4 s, also in a hidden tab | changes since the newest row, a few hundred bytes when nothing happened; paused in a hidden tab |
| Rows in the document | every loaded event (a button with a picture each) | about 40, whatever the list's length |
| Thumbnail | 108 to 314 KB, never cached | under 15 KB (about 320 px wide, cropped to the subject), cached for good by its address |
| Live picture | 94 KB every second while the tab shows | only on the Live view, only on screen, only when new |
| Overlay | redrawn 60 times a second from page load | drawn when the video's time, the view or a toggle changes |
| First events on screen | after health, 100 rows and 52 pictures | skeleton at once, 50 rows, pictures as they scroll into view |
| Opening an event | 98 KB report on average, then the zones | the same, with the previous answer dropped if another event was opened meanwhile |

### 3.15 Accessibility

- Every control has a visible boundary and a name. Nothing is only in a
  `title`: verdict reasons are text, "Pictures checked" is a sentence, face
  and join scores are text under "Who" and "Pieces".
- State is never colour alone: verdicts have words, a sensor that is on says
  "on", identity chips have an icon and a word, linked rows say "Visit".
- Contrast: text at least 4.5:1 on its fill. The concern badge is dark text
  on the solid red, the only solid badge, so it is the loudest thing in a
  list. Overlay labels have a dark outline for daylight pictures.
- The list is an ordered list of links, each named by time and camera, with
  the checkbox a separate labelled control. The scrub bar is a slider with a
  spoken time.
- Motion follows `prefers-reduced-motion`: no easing of the followed
  window, no pulsing dots, no shimmer on skeletons.

## 4. Shared patterns

Class names are the mock-up's; its `<style>` block has the exact rules under
"Shared patterns". They belong in `theme.css` (styles) and
`src/lib/components` (behaviour).

### 4.1 Button

```html
<button class="btn">Cancel</button>
<button class="btn primary">Save notes</button>
<button class="btn danger">Remove</button>
<button class="btn danger solid">Delete 12 events</button>   <!-- only as a dialog's confirm -->
<button class="btn quiet">Clear filters</button>
<button class="btn sm icon" aria-label="Next event">…</button>
<button class="btn" aria-pressed="true">Following</button>
```

| | Value |
|---|---|
| Height | 36 px, `sm` 30 px, both 44 px under 640 px |
| Shape | `--radius-control` (10 px), `sm` 9 px, padding 0 13 px, gap 7 px, 13 px / 550 |
| Default | `--hover` fill, `--strong-edge` border, `--text` |
| `primary` | `--primary` fill, `#876be3` border, white. One per panel or dialog. |
| `danger` | `#321f2a` fill, `#683b4c` border, `#ffa8af` text |
| `danger solid` | `#b9374f` fill, white |
| `quiet` | no fill or border, `--accent` text |
| Pressed (`aria-pressed`) | `--selected` fill, `--selected-edge` border, `--accent` text |
| Hover, active, disabled | lighter fill and border; 0.5 px down; 45% opacity |

`Toggle` (`.toggle`) is the 28 px variant for the player's overlay switches;
`.seg` is the segmented choice inside a panel.

### 4.2 Selection and bulk bar

**Markup.**

```html
<div class="list-head">
  <label class="pick"><input type="checkbox" aria-label="Select all 122 loaded events"><span></span></label>
  <span class="what"><strong>1,302 events</strong> · 8 worth a look</span>
</div>
<div class="notice" role="status">All 122 loaded events are selected.
  <button class="btn quiet sm">Select all 1,302 that match</button></div>

<li class="row" data-picked>
  <label class="pick"><input type="checkbox" aria-label="Select the 03:21 Front event"><span></span></label>
  <a class="row-main" href="?event=…">…</a>
</li>

<div class="bulkbar" role="region" aria-label="Actions for the selected events">
  <span class="count">4 selected</span>
  <button class="btn sm quiet icon" aria-label="Clear selection">✕</button>
  <span class="actions">
    <button class="btn sm">Judge again</button>
    <button class="btn sm">Right</button>
    <button class="btn sm danger">Delete</button>
  </span>
</div>
```

**Behaviour.**

1. The selection is either a set of ids, or "everything that matches the
   current filters" with a set of exceptions. The second is offered only
   after everything loaded has been selected, in the notice line.
2. The heading checkbox selects everything loaded; it is mixed when some are
   selected. Group checkboxes (a day, a folded run) work the same way.
3. Click selects one. Shift-click selects from the last selected to this
   one. `x` toggles the focused row. Ctrl A selects everything loaded. Esc
   clears.
4. Changing a filter or the search clears the selection.
5. The bar appears when at least one item is selected and says how many. It
   is docked at the foot of the list it acts on (background `#24253b`, top
   border `#544a76`, the Permissions footer shadow). Under 820 px it is
   fixed 10 px above the bottom of the screen with the floating shadow, and
   its secondary actions show icons only.
6. At most three actions, the destructive one last and in the danger style.
   Actions that cannot apply to part of the selection run on the rest and
   report the skipped ones.
7. On touch the checkboxes are hidden until press-and-hold or "Select".
8. The count is announced in a polite live region.

### 4.3 Filter chips

```html
<div class="chips">
  <div class="chip-group" role="group" aria-label="Verdict">
    <button class="chip" aria-pressed="false"><i class="dot"></i>Notable<span class="n">4</span></button>
  </div>
  <div class="chip-menu">
    <button class="chip menu" aria-haspopup="true" aria-expanded="false" aria-pressed="true">Camera<b>Front</b>⌄</button>
    <div class="pop" role="group" aria-label="Camera">
      <button role="menuitemcheckbox" aria-checked="true"><span class="box"></span>Front<span class="n">109</span></button>
    </div>
  </div>
  <button class="btn quiet sm clear">Clear filters</button>
</div>
```

- A chip is 32 px high (44 px on phones), a pill, `--panel` with an `--edge`
  border; pressed it takes `--selected`, `--selected-edge` and `--accent`.
  The count sits in a small well at its right in tabular figures.
- Flat chips for groups of up to four fixed options. A menu chip for groups
  that grow (people, cameras, places). The menu opens under the chip, as a
  bottom sheet on phones; arrow keys move in it; Esc closes it and returns
  focus to the chip.
- "Or" within a group, "and" between groups. A count is what the chip would
  show given the other groups. Zero dims the chip.
- Every filter is a query parameter with comma-separated values. The address
  is replaced, not pushed, so Back does not walk through filter changes.
- One "lead" chip per page may hold a saved combination ("Worth a look").

### 4.4 Destructive confirmation

One dialog (`ConfirmDialog`, on `Modal.svelte`), at most 470 px wide.

```
[trash icon tile, red tint]
Delete 12 events?                                  ← the action and the number, as a question
They leave the list now. Their video and pictures are removed from storage
after 24 hours; until then you can bring them back from Recently deleted.
────────────────────────────────────────────────
Video and pictures                       about 1.1 GB
No concern                                         10
Notable or concern                                  2    ← amber
With a person in them                               3    ← amber
Skipped: on the share, which is unavailable         1    ← amber
────────────────────────────────────────────────
                               [Cancel]  [Delete 11 events]
```

- The heading states the action and the number. The body says what happens
  and whether it can be undone. The facts list what is in the selection that
  the owner might not expect.
- Cancel is first and has the focus. The confirm button is `danger solid`
  and repeats the verb and the number that will really be affected. Esc and
  the backdrop cancel.
- Never a typed word, never two dialogs. One reversible item needs no dialog
  at all: it happens, and a toast offers Undo.
- Used for: deleting several events, removing a camera, discarding unsaved
  zones, and (non-destructive, same shape) offering the re-tag after a zone
  save.

### 4.5 Toasts and progress

```html
<div class="toasts" aria-live="polite">
  <div class="toast" role="status">✓ <span class="msg">2 events moved to Recently deleted</span>
    <button class="btn quiet sm">Undo</button><button class="btn quiet sm icon" aria-label="Dismiss">✕</button></div>
  <div class="toast busy">◌ <span class="msg">Deleting 340 of 1,302…</span>
    <button class="btn quiet sm">Stop</button> … <div class="meter"><i style="width:26%"></i></div></div>
  <div class="toast bad">! <span class="msg">Not deleted: the share is unavailable. Try again when it is back.</span> …</div>
</div>
```

- Bottom right on a desktop, full width at the bottom on a phone, above the
  bulk bar. Newest lowest. At most three; older ones leave first.
- A result stays 7 s (10 s when it offers Undo), pauses while hovered or
  focused. A failure stays until dismissed. Progress stays until the job
  ends, shows done and total with a thin bar, and offers Stop.
- A job's result says what happened to everything: "1,290 events deleted. 12
  skipped: the share is unavailable." The last undoable toast also answers
  Ctrl Z.
- Small jobs (six items or fewer) skip the progress toast.
- Messages are sentences in plain words, with the reason when something
  failed.

### 4.6 Identity chip

```html
<span class="who" data-who="recognised">[icon] Resident A</span>
```

| `data-who` | Icon | Text | Colour | Meaning |
|---|---|---|---|---|
| `recognised` | person with tick | the name | mint on mint tint | a face matched an enrolled person in this event |
| `carried` | link | "Resident A, carried over" | blue on blue tint, thin blue outline | not recognised here; the name came over a link from an earlier event |
| `unknown` | person with magnifier | "Unknown" | amber on amber tint | a usable face that matches nobody |
| `noface` | plain person | "No usable face" | `--secondary` on `--well` | nothing good enough to compare |
| `unchecked` | plain person | "Not checked" | `--muted`, outline only | analysed before faces were checked |

22 px high, `--radius-tag`, 12 px / 550, the name cut with an ellipsis when
long. In a subject card the name is the heading and the chip beside it shows
only the state ("Recognised"). The same chip serves the People pages' face
events.

Kind chips (`.kind`: "Dog", "3 vehicles") have the same shape on `--well`
with the icon in the kind's colour.

### 4.7 Verdict badge

```html
<span class="verdict" data-level="notable">Notable</span>
```

| `data-level` | Text | Look |
|---|---|---|
| `concern` | Concern | dark text on solid `--danger`: the only solid badge |
| `notable` | Notable | amber on amber tint, amber dot |
| `none` | No concern | `--muted` on `--well`, grey dot. Shown in the open event, omitted in list rows. |
| `unknown` | No verdict | `--muted`, outline only, hollow dot |

22 px high, `--radius-tag`, 12 px / 600. The level is always a word. In the
open event the header takes a faint wash of the level's colour.

### 4.8 Skeleton and empty state

- `.sk`: a rounded block with a slow shimmer (a flat fill under reduced
  motion), laid out like the content it stands for. The container has
  `aria-busy="true"` and a label.
- `.empty`: a 46 px icon tile on `--selected` (mint or amber tint for good
  or bad news), a 16 px heading, one sentence of at most 38 characters a
  line, one button.
- `.banner`: a full-width line above the content for a condition that lasts
  (the share is away): icon, a bold first sentence, the consequence, one
  action at the right. Amber for a problem, blue for information.

## 5. Applying the patterns to the People pages

The branch `ui-people-bulk` adds filters in the address, a selection bar
(`BulkBar.svelte`), a confirmation with progress and result
(`BulkConfirm.svelte`, `BulkResult.svelte`), a bulk face review
(`BulkFaceReview.svelte`) and server routes for "all matching". Its logic is
right and close to section 4. Its look follows the old People pages (6 px
buttons on `--edge`, a bar in the page flow), which would make a fourth
button recipe. Restyle, keep the logic:

| There now | Becomes |
|---|---|
| `BulkBar`: a bordered strip above the list with "Select all N shown", a status sentence, "Select all N matching", "Clear selection" and action buttons carrying counts ("Delete · 12") | Split in two as in 4.2. The checkbox and the status sentence become the list heading (`.list-head`); "Select all N matching" becomes the notice line under it; the actions become `.bulkbar`, sticky at the bottom of the list (fixed on phones), "N selected ✕" left, actions right. Buttons lose the "· 12": the bar already says how many, and the dialog says how many each action will really touch. |
| `input.pick`, a native 22 px checkbox, absolutely placed on cards | `.pick` (4.2). On cards, top left, visible on hover, focus or when anything is selected; always visible on touch once selecting. |
| No selected look | `data-picked` tint on rows and cards. |
| `BulkConfirm`: confirm, then progress in the dialog ("Keep this page open"), then the result in the dialog | The confirm step becomes `ConfirmDialog` (4.4) with its facts list ("References that will be removed: 2" in amber). Progress and result move to toasts (4.5), so the owner is not held in a dialog; a result with failures keeps a "Show details" action that opens `BulkResult` in a dialog. |
| `BulkFaceReview` | Keeps its own dialog (choosing faces is real work), with `.btn`, `.pick` and the shared footer. |
| Filters: a `.filter-row` of inputs and selects, and `details` "More filters · N" | Review state and outcome become chips with counts (4.3); person and camera become menu chips; dates and quality stay in a "More" menu chip. The address parameters the branch defined stay as they are. |
| `.state.review`, `.state.confirmed`, `.chip-resident` and friends | The shared status pill; a detection's name uses the identity chip (4.6). |
| Native `confirm()` and the typed `DELETE` prompt on single actions | `ConfirmDialog`. For "all unlinked activity" the facts list carries the weight instead of a typed word. |
| The status banner that clears itself after 8 s | A toast. |
| Buttons on all four pages (6 px, `--edge`) | `.btn` (4.1). |
| Page width 1,100 px | The shell's width. |

Nothing in the branch's server routes or its `lib/bulk` logic needs to
change. The camera pages should reuse `lib/bulk/selection.js` and
`runner.js` instead of writing a second selection model.

## 6. What the server has to provide

Worker routes are relayed unchanged under `/api/camera-events`. Names are
proposals.

| Need | Route | Notes |
|---|---|---|
| Paging | `GET /events?limit=50&before=<id>` → `{events, next, total}` | Ids sort by time, so the id is the cursor. |
| Changes | `GET /events?after=<id>` plus a `changed` list for rows whose state or verdict moved since a revision number | Replaces fetching everything every 4 s. |
| Filters | the same route with `camera`, `level`, `has`, `who`, `person`, `tag`, `from`, `to`, `q`, `look` | Needs an index: the worker reads one file per listed event today and has no idea what an event contains until it does. Keep a small row per event in memory, built at start from the row files and updated when an event changes. |
| Counts | `GET /events/counts?<the same filters>` → a count per chip, each computed without its own group | One pass over the index. |
| Row contents | each row gains `kinds` (person, vehicle, animal counts), `who` (recognised, carried, unknown, noface), `names`, `linked` (previous, next), `night`, the verdict's `pictures` flag | Today rows drop `context`, so the list cannot show links. |
| Small pictures | `GET /events/<id>/thumb.jpg?w=320`, cropped to the deciding subject, with `Cache-Control: immutable` under an address that changes on re-analysis | Written once after analysis. The relay must pass `ETag`, `Last-Modified` and `Cache-Control` and forward `If-None-Match`. |
| Bulk delete | `POST /events/delete` with `{ids}` or `{filter, except}` → `{job}` | A background job like re-tag and judge-again, but with an id. |
| Jobs | `GET /jobs/<id>` → `running, total, done, deleted, skipped{recording, unavailable, busy}, failed`; `POST /jobs/<id>/stop` | Today's two jobs have one slot each, no id, no stop and no per-result list. |
| Recently deleted | delete marks and hides; a sweep removes after 24 h; `GET /events/deleted`, `POST /events/restore` with `{ids}` | Decision 2. Space is freed by the sweep, and at once when the disk budget needs it. |
| Safer delete | refuse while the event is queued, being analysed or judged (answer 409 with the reason) | Today only recording, archiving and re-tagging are checked. |
| Bulk judge | `POST /verdict` with `{ids}` or `{filter}` | Exists for "all" and per camera. |
| Verdict feedback | `PUT /events/<id>/feedback` accepts `should` (`none`, `notable`, `concern`) | Stored with the answer for tuning. |
| Not this person | `POST /events/<id>/subjects/<sid>/identity` with `{name: null}` or `{confirm: true}` | Stores the owner's word on the subject, judges the event again, and stops carrying the name onwards. |
| Species | `PUT /events/<id>/subjects/<sid>/species` with `{name}` or `{wrong: true}` | Stored as the owner's correction. |
| Live picture | `ETag` on `live.jpg` so an unchanged picture answers 304 | |

Steps 1 to 6 of the plan need none of these.

## 7. Implementation plan

Ordered. Each step ships on its own and leaves the pages working. Size:
S up to half a day, M one to two days, L three to five days of an agent's
work with review. "Worker" means a change in `services/camera` (and usually a
line in the relay).

| # | Step | Size | Worker or relay change |
|---|---|---|---|
| 1 | **Safety net.** Fixtures for `/api/camera-events` in `tests/fixtures.js` with invented data; tests for opening, filtering, deleting with a failing answer. Fix the bugs that cost nothing: silent delete and record failures, the duplicate key, the stale-answer race in `open()` and in the Zones camera choice, the false "No events yet", overlapping polls, the overlay loop running while idle. | M | none |
| 2 | **Shared styles and parts.** Tokens of 2.1 and 2.3 in `theme.css`; `.btn`, status pill, `.pick`, `.sk`, `.empty`, `.banner`; `VerdictBadge`, `IdentityChip`, `FilterChips`, `BulkBar`, `ConfirmDialog`, `Toasts` in `lib/components`. Agree the names with the People branch first. | M | none |
| 3 | **Split `Events.svelte`** as laid out in `review.md` (api, format, subjects, overlay; then notes, cameras, naming; then player and subject card; then the list), with no change in behaviour. Views become routes; view, filters and the open event go into the address. | M | none |
| 4 | **The new list.** Rows, day groups, folded quiet runs, the day strip, search and filter chips with counts, all over the newest 500 events in the browser, with wording that says so. List and event side by side; one pane on phones; skeleton, empty and error states. | L | none (a small one helps: `linked`, `kinds` and `who` on rows; until then the page derives what it can and links show only in the open event) |
| 5 | **Selection and bulk actions.** Selection model, bulk bar, the confirmation, progress and result toasts. Delete runs through the existing one-event route, one after another, limited to loaded events. No Undo yet, so one event also asks. | M | none |
| 6 | **The event view.** Header, verdict line with "Why?" and feedback (existing routes), the chain of linked events, the player (fill, follow, corner picture, zoom, lanes, toggles), subject cards with "Who is this?" and the link to Zones, details. | L | none |
| 7 | **Live and Settings views.** Move the live pictures, watched cameras, household notes, storage and stills. Share banner on Events. | M | none |
| 8 | **Server list.** The index, paging, filters, counts, changes since a cursor. The page switches from "newest 500" to every stored event, windowed. | L | worker (L), relay (S) |
| 9 | **Server bulk and trash.** Jobs with ids, bulk delete by ids or by filter, Recently deleted with restore, the safer delete. The page gains "all that match", Undo, and single delete without a dialog. | L | worker (L) |
| 10 | **Small pictures and caching.** Subject-cropped thumbnails, cache headers through the relay, the live picture's 304. | M | worker (M), relay (S) |
| 11 | **Corrections.** "It should have been…" on feedback; "Not X" and "Yes, X"; species. | M | worker (S + M + S) |
| 12 | **Zones editor.** Arrive from an event with its path, zoom and pan, larger and keyboard-reachable handles, the shape list, undo, the unsaved-changes guard. | L | none |
| 13 | **People pages** restyled to the shared parts (section 5). | M | none |
| 14 | **Polish and checks.** Keyboard help, focus order, screen-reader pass, reduced motion, the overflow test on the new routes at 390, 1440 and 1920, the companion coverage inventory. | S | none |

Steps 1 to 7 give the owner the whole new experience on the newest 500
events without touching the worker. Steps 8 and 9 make filters and bulk
actions true for everything stored. Steps 2 and 13 should be agreed with the
agent on the People branch before either lands.

## 8. The mock-up

`mockup.html` is one file with no outside requests: the dashboard's own font
and the Lucide icons it uses are inside it. The data is invented (cameras
Front, Back yard left, Back yard right; people Resident A, Resident B and
unknown). The pictures are drawings in the dashboard's palette: a street,
lawn, driveway and porch for the front; a fence, lawn, shed, patio and gate
for the back yard. No camera picture is used anywhere.

`mockup-source/` holds the readable source (`mockup.src.html`), the script
that inlines the font and icons (`build.mjs`) and the script that took the
screenshots (`check.mjs` with `final.json`).

**What works in it.** Filters and menus with live counts, search, the
address (reload it, use Back), folding, selection by click, Shift-click, day
and run, "select all that match", the bulk bar, the delete confirmation,
progress and Undo, every keyboard shortcut in 3.11, opening events, the
player (play, scrub, lanes, pan, zoom, follow, whole and fill, the corner
picture, overlay toggles, wide player, full screen), subject cards and their
corrections, the verdict's "Why?" and "Wrong" flow, linked events, the path
from "Where" to Zones, choosing shapes in Zones, "Record 15 s", and the
phone layout with press-and-hold and swipe. The "State" menu in the dashed
bar at the top (not part of the design) switches to: a quiet week, loading,
share unavailable, worker unavailable, no events.

**What is only drawn.** Drawing and editing zones, the camera picker, saving
notes, the stills list, and "Details" of a camera.

Good events to open: Today 03:21 (notable, an unknown face at the door, the
pictures lowered the verdict), Yesterday 23:12 (concern, three linked
events), Yesterday 17:44 (a carried name and a dog with a joined gap),
Yesterday 16:29 (a recognised arrival: person joined from three pieces, a
car, two passing vehicles), Yesterday 12:08 (answered "wrong"), Yesterday
10:15 (an uncertain species), Sunday 19:40 (no verdict).

### What changed in each pass

**Pass 0, as found.** A first agent built the structure and was stopped
before reviewing it: shell, list with day strips and folded runs, flat
filter chips, selection with a floating bulk bar, the player, subject cards,
verdict flow, the other views and the states. Seen at 1440×900 its problems
were: a header, a row of underline tabs and three rows of thirteen chips
used 310 px, leaving room for three events; camera and identity chips could
not grow past three cameras or name a person, and the place filter asked for
in the todo list was missing; the floating bulk bar covered the player's
controls; the player took the whole pane, so no subject card was in sight;
there was no state for the most common real day, on which nothing is
notable; the tabs were a fourth tab style for the dashboard.

**Pass 1.**

- Title, status and views on one row, using the dashboard's own segmented
  navigation. The status became one calm line with the exception named.
- Filters in two rows. Who, Where and Camera became menu chips; Who lists
  people by name; Where (the zone tags) is new. Menus work by keyboard and
  open as a sheet on a phone.
- The bulk bar docks at the foot of the list on a desktop and no longer
  covers anything. "Wrong" left the bulk actions (marking many verdicts wrong
  at once has no use).
- The player leaves room for the first subject card.
- A folded run shows a plain count tile instead of three muddy thumbnails.
- New state: "Nothing needs a look", and a quiet-week data set to see it.

**Pass 2.**

- Found and fixed two style clashes. One made the new menu chips collapse.
  The other was in the first agent's work: the list's sticky day heading
  shared a class name with daytime pictures, which lifted every daytime
  picture above its boxes, paths, zones, corner picture and time. Every
  daytime event had been shown bare.
- The zoom control moved onto the picture, where a map has it, which removed
  an orphaned third row of controls. "Still objects" became "Still".
- On a phone the chain of linked events scrolls sideways instead of
  wrapping, and the day strip's legend is dropped.
- Live: the front camera spans the width and the two back yards sit side by
  side on a wide screen.

**Pass 3.**

- A scripted run of the keyboard and the filters (search, `j` `k` `x`,
  Delete with its one confirmation, Undo, Space, `f`, `z`, `?`, filters
  kept across a reload): all pass, with no script errors and no outside
  request at any width.
- A sweep of every view and state at 1920, 1440 and 390. Fixed the counts in
  the quiet state.
- Final screenshots.

### What is still weak

- **The pictures are diagrams.** They show layout, panning and overlays
  honestly, but not whether boxes, labels and faint zones read well over
  real footage in daylight and in infrared. That needs a check on real
  recordings in step 6.
- **Zones is a static screen**, and on a phone its picture is as small as
  today's. The zoomable editor is described in 3.9, not shown.
- **Live is static**, and with three panoramas it is a long page on a phone.
- **"Who is this?"** is a plain dialog. The face service's refusals ("too
  small", "not sharp enough") are described, not shown.
- **The phone bulk bar** shows "Judge again" and "Right" as icons only.
  They have names for assistive technology, but a first-time user must
  guess. With more width they get their words.
- **The day strip's ticks are small** on a phone. It is a secondary way in.
- **Counts for "all that match"** are estimated in the mock-up for events
  "not loaded yet", so some totals do not add up exactly.
- **The list is not windowed** in the mock-up. With the 122 invented events
  it does not need to be.
- **Dark only**, because the dashboard is.

### Screenshots

In `screenshots/`, named `<width>-<number>-<screen>.png` for 1920, 1440 and
390:

| # | Screen |
|---|---|
| 01 | Events: list and an open notable event |
| 02 | A recognised arrival: several subjects, joined pieces, daylight |
| 03 | A concern in a chain of three linked events |
| 04 | Selection and the bulk bar |
| 05 | A filter menu open, with a filter set |
| 06 | The delete confirmation for "all that match" |
| 07 | A verdict answered "wrong", with "Why?" open |
| 08 | Live |
| 09 | Zones |
| 10 | Settings |
| 11 | State: nothing needs a look |
| 12 | State: loading |
| 13 | State: share unavailable |
| 14 | Keyboard shortcuts |
