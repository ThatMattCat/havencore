# HavenCore dashboard

[Desktop](../../../docs/images/dashboard.png) · [Phone](../../../docs/images/dashboard-mobile.png) · [Chat](../../../docs/images/chat-live.png) · [Playgrounds](../../../docs/images/playgrounds.png)

## Find your way around

- Press **Ctrl K** or **⌘ K**, or select Search. Type a page name or a keyword such as `lights`, `voices` or `roles`. Use the arrow keys and Enter to open a result. Escape closes the search.
- Submit a question on Dashboard to send it in Chat. Submit an empty field to open Chat without sending. In Chat, selecting a suggestion fills the editor. Press Shift+Enter for a new line.
- Pick a recent conversation to review that save in History. On phones, tap **Conversations** to return to the list. **Resume** continues the live session or its latest save, which can be newer than the entry you opened.
- Expand **Turn details** to inspect reply timings. After a disconnect, **Retry now** reconnects without resending the question. Check History before repeating a request that might have triggered an action.
- Open a device type from Home overview, then search by name, entity ID or state. **Active only** uses the same states as the Home Assistant summary. Use **Refresh** for a new snapshot.
- Open **Cameras → All cameras** for the [first run](../../../docs/services/camera/runbook.md#first-run). Search Home Assistant cameras, including those without person sensors. Choose **Set location** for routines. **Enable stills** allows anyone on this dashboard to use **Show still** for one HA picture. Only that request opens an image. Stills may be unmasked. **Disable stills** withdraws access for that camera. These controls leave recording, processing and paired access unchanged.
- Open **Cameras → Health** and select a camera to check [stream quality and detector load](../../../docs/api-reference.md#camera-health). **Refresh health** requests another report. Check for gaps, reduced-rate CPU fallback and rejection reasons on mirrored bursts. A report expires after five seconds.
- In **Cameras → Calibration**, choose a [synthetic example](../../../docs/api-reference.md#camera-calibration-simulator). Compare visitors and false triggers, select a simulated response and choose **Review change**. Check the exact setting and affected automations before confirming. Use **Review restore** to return to the previous value. If the reply goes missing, choose **Check setting**. Switching examples starts over. This exercise runs without Home Assistant or a camera service.
- Open **Cameras → Setup & profiles** for [local shadow setup](../../camera/README.md#dashboard-camera-setup). Choose an approved camera, check the source and test a local file or private RTSP stream. Home Assistant camera labels show availability only. Empty capture fields inherit the selected profile. Preview the effective values, sample activity and storage impact before saving. **Compare and restore** applies only this camera’s setup. **Pause shadow processing** stops its shadow worker. Face capture and existing routines can still send alerts. Refresh after an uncertain save.
- In **Zones, exclusions and lines**, [edit a named shape](../../camera/README.md#edit-zones-exclusions-and-lines) by tapping the grid or entering coordinates. Focus a vertex button for arrow-key nudges. Compare the walk replay, check for exposed pixels and confirm the reviewed revision.
- Under **Rules and recipients**, compare a synthetic example. Check the effective outcome and any unsupported inputs before saving. Phone consent and server activation are separate.
- Open **Camera visits**. Choose a camera and activity type. **Filters** adds local start times, zone, crossing direction, person and face outcome. Select **Apply** to restart the list. Expand a visit for the ordered sequence, coverage gaps, possible routes, stills and silent clips. The first lines show any coverage interruption and the last observation. The dashboard has no alert decision for a visit. Opening another view or hiding the page releases the current media.
- Choose **Show object paths** and select a subject. Use **Play path**, the arrow keys on **Path position** or **Text path timeline**. Read offsets for elapsed time and the sequence for crossings and face quality. Squares mark separate starts. To seek a [permitted recording](../../../docs/companion-pairing.md#visit-history-and-evidence-cam-08a), load its silent clip before opening paths.
- For a visit review, choose **Review face** under **Still image**. The sequence explains missing offers where possible. A label affects only that sighting. The visit refreshes after confirmation.
- Choose **Wildlife and activity recap** in **Camera visits**. Pick a camera, see visits by type and browse encounters for the latest 24 hours or an earlier period. **Show clip frame** loads one available view. Open the source visit for its sequence and recordings.
- With [grouping enabled](../../camera/README.md#dashboard-visit-edits), expand **Split or merge** in a closed visit. Split one track or signal, or choose another closed visit from the same camera to receive the entire group. Check the summary and revisions before confirming. Refresh after a conflict or lost reply to see what was saved. Edits leave face labels unchanged.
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

Rebuild before testing changes. Playwright loads the compiled files from `build/`, intercepts HTTP and WebSocket traffic and supplies [synthetic fixtures](tests/fixtures.js). The tests cover all 20 routes at widths of 320, 390, 768, 1024 and 1366 pixels. The suite needs no running agent, model or household devices.

For development against a disposable agent, `npm run dev` proxies API and WebSocket requests to `localhost:6002`. Actions in that mode reach the configured services. See the [development guide](../../../docs/development.md#live-development-with-volume-mounts) for the separate deployment process.

## Artwork

The dashboard bundles [DM Sans](static/DM-Sans-LICENSE.txt), [Lucide](static/Lucide-LICENSE.txt), the [HavenCore mark](static/mark.svg) and a [panoramic illustration](static/haven.webp) locally. The Playgrounds cards use SVG illustrations.

The built-in ImageGen tool generated the panorama with the following prompt. The web asset is a WebP export.

> Generate an original edge-to-edge, ultra-wide 3:1 landscape illustration for a smart home dashboard banner. NO typography, no UI, just art. Very wide panoramic view across a calm mountain lake at twilight. On the right shore a beautiful modern angular cedar and glass cabin with a pitched gable roof and a low annex, large glowing amber floor-to-ceiling window panes, nestled among tall black-blue pines, tiny reflections on the water. It sits at 77% of the width and 58% of height, big enough to be the distinct focal point. Behind it layers of sweeping indigo alpine ridgelines and hazy purple mountains recede to a glowing periwinkle and muted rose horizon. A small pale luminous moon in the twilight sky just left of the cabin at 63% width, 28% height, subtle sparse stars. The left 42% is moody and very dark ink navy with subdued silhouetted pine hills, quiet negative space for later copy. Restrained, stylish, high-end digital landscape illustration, art-directed screenprint with crisp graphic shapes, exquisitely fine pine silhouettes and subtle grain, beautiful soft light and atmospheric gradients, rich midnight blues, hints of violet and peach. Cozy, tranquil, magical. Keep visual interest within the middle 60% vertically for a wide crop. No people, no letters, no objects in front of the lake, no watermark.
