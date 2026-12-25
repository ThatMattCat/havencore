# HavenCore dashboard

[Desktop](../../../docs/images/dashboard.png) · [Phone](../../../docs/images/dashboard-mobile.png) · [Chat](../../../docs/images/chat-live.png) · [Playgrounds](../../../docs/images/playgrounds.png)

## Find your way around

- Press **Ctrl K** or **⌘ K**, or select Search. Type a page name or a keyword such as `lights`, `voices` or `roles`. Use the arrow keys and Enter to open a result. Escape closes the search.
- Submit a question on Dashboard to send it in Chat. Submit an empty field to open Chat without sending. In Chat, selecting a suggestion fills the editor. Press Shift+Enter for a new line.
- Pick a recent conversation to review that save in History. On phones, tap **Conversations** to return to the list. **Resume** continues the live session or its latest save, which can be newer than the entry you opened.
- Expand **Turn details** to inspect reply timings. After a disconnect, **Retry now** reconnects without resending the question. Check History before repeating a request that might have triggered an action.
- Open a device type from Home overview, then search by name, entity ID or state. **Active only** uses the same states as the Home Assistant summary. Use **Refresh** for a new snapshot.
- Open **Cameras** for the [camera worker](../../../docs/services/camera/README.md). Its four views are pages of their own: **Events** (`/cameras`), **Live** (`/cameras/live`), **Zones** (`/cameras/zones`) and **Settings** (`/cameras/settings`). The header says how many cameras are watching, which one is recording and whether the share is unavailable.
- **Events** lists the newest 500 events as rows, grouped by day, beside the open event (on a phone the list and the event take turns). A row has a small picture of the subject that matters, the time, the camera, the verdict and its sentence, who it was and where. Quiet events (nothing moved, or only vehicles off the property) are one line, and three or more in a row fold into one: **Show** opens a run, **Fold quiet** turns folding off. The strip under each day has a lane per camera and a tick per event. Filter with the chips (each shows how many events it would leave): **Worth a look** (concern, notable, no verdict or an unknown face), the verdicts, **Person**, **Vehicle**, **Animal**, and the **Who**, **Where** and **Camera** menus. Search names, cameras and reasons. The open event, the filters and the search are in the address (`?event=`, `level=`, `has=`, `who=`, `tag=`, `cam=`, `look=1`, `q=`, `fold=0`), so a reload, Back and a copied link return to the same view. Keys: `j` and `k` move, Enter or `o` opens, `/` searches, `?` lists them all. In the open event, **Re-analyse**, **Judge again** and **Delete** act on that event. Delete asks first and says why when the worker refuses. **Who is this?** on a saved face adds it to an enrolled or new person after the face service's checks. Times are on the home's clock, whatever the browser's time zone.
- **Live** shows one camera's newest picture and its sensors (`?cam=`). **Record 15 s now** saves a manual event. **Zones** edits the areas and lines of one camera (`?cam=`) and writes only on **Save**.
- **Cameras → Settings** holds the watched cameras (add or remove, with stream details), the household notes for verdicts, the storage state of the share, and **Stills and locations**: search Home Assistant cameras, including those without person sensors. Choose **Set location** for routines. **Enable stills** allows anyone on this dashboard to use **Show still** for one HA picture. Only that request opens an image. **Disable stills** withdraws access for that camera. These controls leave recording, processing and paired access unchanged.
- Open **People → Face events** to see camera events and how many on this page need review. **Needs review** shows one best available view per unresolved subject. Open the crop to see the scene. Choose **Related appearances** to check suggestions individually before labeling or ignoring a selection. Undo the selection immediately or use Face events later. **Rescan faces** previews matches across all cameras. Cancel and resume the latest job or choose **Apply matches** to confirm matches that still agree without adding references. [Cleanup](../../../docs/services/face-recognition/README.md#managing-the-review-queue) previews ignored or all unlinked events, including those outside the review list. Choose a camera or leave the field blank for all cameras. Confirm only after checking the totals.
- In **People**, open a profile to see missing views and suggestions. With permission, **Guide a new photo** requests one still from a home camera. Check the crop and source before saving the full photo for future recognition. **Discard photo** clears the sample. **Skip suggestion** keeps the original event and label. [Details](../../../docs/services/face-recognition/README.md#guided-enrollment)
- Choose **Review face** to check the selected crop before saving a label. In **Face events**, review a named match to correct it or remove its name. Only **Add reference photo** uses the face for future recognition. **Undo last review** shows the previous name and status. [Review details](../../../docs/services/face-recognition/README.md#versioned-detection-review) explain what happens to existing references.
- Choose **7d** or **14d** on the activity chart. Hover, tap or focus a point to read the count for that day. The greeting follows your browser clock. The chart uses the server's calendar day.

Keep the dashboard on a trusted network. Anyone who can reach it can administer [Permissions](../../../docs/companion-pairing.md#dashboard-permissions). The saved browser name labels chat sessions and carries no grants. Under **System → Model provider**, review the destination before choosing **Switch provider**. A change affects everyone's chat and autonomy runs. Anthropic receives the prompts and context outside your home network and may charge for usage.

## Build and check

Run these commands here with Node.js 20 or newer. The browser install is only needed if the matching Chromium version is missing.

```sh
npm ci
npx playwright install chromium
npm run build
npm test
```

Rebuild before testing changes. Playwright loads the compiled files from `build/`, intercepts HTTP and WebSocket traffic and supplies [synthetic fixtures](tests/fixtures.js). The tests cover all 23 routes at widths of 320, 390, 768, 1024 and 1366 pixels. The suite needs no running agent, model or household devices.

The Cameras pages have their own files: [invented worker data](tests/fixtures-cameras.js), an [in-memory camera worker](tests/cameras-harness.js) that records every read and write, browser tests ([views and the open event](tests/cameras.test.js), [the list](tests/cameras-list.test.js), which also prints how long 500 events take) and tests of the plain modules ([times and subjects](tests/cameras-logic.test.js), [the list and the address](tests/cameras-list-logic.test.js)). The shared parts are tested on `/system/ui` by `tests/ui.test.js` and `tests/ui-logic.test.js`.

## Where the code is

- `src/lib/ui/` holds the shared styles and parts (buttons, filter chips, selection and bulk bar, confirmation, toasts, badges, skeleton, empty state, banner). The styles apply under the class `ui`, which a page puts on its root. `/system/ui` shows every part with invented data and is not in the navigation.
- `src/lib/cameras/` holds the Cameras pages' logic: `api.js` (the client for `/api/camera-events`), `format.js` (words and the home's clock), `list.js` (rows, days, folded runs, filters and search), `address.js` (filters and the open event in the address), `shortcuts.js` (the keyboard list), `subjects.js`, `overlay.js` and `zones.js` (drawing), and the stores `worker.svelte.js` (one poll of the worker's state and its newest 500 events, paused in a hidden tab), `event.svelte.js` (the open event and its actions) and `shell.svelte.js` (one pane or two, and which events are linked).
- `src/routes/cameras/` holds the four views, the parts of the list (`EventFilters`, `EventList`, `EventRow`, `DayStrip`) and the parts of the event view. [The approved design](../../../docs/design/cameras-ui/README.md) records what is built and what is next.

For development against a disposable agent, `npm run dev` proxies API and WebSocket requests to `localhost:6002`. Actions in that mode reach the configured services. See the [development guide](../../../docs/development.md#live-development-with-volume-mounts) for the separate deployment process.

## Artwork

The dashboard bundles [DM Sans](static/DM-Sans-LICENSE.txt), [Lucide](static/Lucide-LICENSE.txt), the [HavenCore mark](static/mark.svg) and a [panoramic illustration](static/haven.webp) locally. The Playgrounds cards use SVG illustrations.

The built-in ImageGen tool generated the panorama with the following prompt. The web asset is a WebP export.

> Generate an original edge-to-edge, ultra-wide 3:1 landscape illustration for a smart home dashboard banner. NO typography, no UI, just art. Very wide panoramic view across a calm mountain lake at twilight. On the right shore a beautiful modern angular cedar and glass cabin with a pitched gable roof and a low annex, large glowing amber floor-to-ceiling window panes, nestled among tall black-blue pines, tiny reflections on the water. It sits at 77% of the width and 58% of height, big enough to be the distinct focal point. Behind it layers of sweeping indigo alpine ridgelines and hazy purple mountains recede to a glowing periwinkle and muted rose horizon. A small pale luminous moon in the twilight sky just left of the cabin at 63% width, 28% height, subtle sparse stars. The left 42% is moody and very dark ink navy with subdued silhouetted pine hills, quiet negative space for later copy. Restrained, stylish, high-end digital landscape illustration, art-directed screenprint with crisp graphic shapes, exquisitely fine pine silhouettes and subtle grain, beautiful soft light and atmospheric gradients, rich midnight blues, hints of violet and peach. Cozy, tranquil, magical. Keep visual interest within the middle 60% vertically for a wide crop. No people, no letters, no objects in front of the lake, no watermark.
