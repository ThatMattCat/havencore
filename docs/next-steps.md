# HavenCore

## Camera goals and status

Checked against the running system on 2026-12-27. How each part works is in
the [camera overview](services/camera/README.md) and the
[worker notes](../services/camera/README.md#live-worker). Ideas and known
gaps are in [todo.md](todo.md#camera-service-follow-ups). The long build
records that stood here are in Git at `880ddbd:docs/next-steps.md`.

### Working

- **Recording.** The front and both back yard cameras open events from
  their own person, vehicle and animal sensors. Finished events move to
  the network share.
- **Analysis.** People, vehicles and animals are tracked, joined into one
  subject each and tagged with the drawn areas and lines. Faces are
  matched against the People gallery, animals get a species.
- **Verdicts.** Each event is `none`, `notable` or `concern`, with a reason.
  The owner can correct the verdict, a name or a species.
- **Naming.** "Who is this?" has added nine pictures to the gallery.
- **Notifications.** On since 2026-12-26 for phones, for `notable` and
  `concern`. The speaker channel is off. A test reached the owner's phone.
- **Selene.** Six read-only [camera tools](services/agent/tools/camera.md)
  for chat: recent events, one event, activity now, an event's pictures,
  its video, and a live look.
- **Dashboard.** Cameras has Events, Live, Zones and Settings. The older
  face detection pipeline and its pages are removed.
- **Phone and tablet.** The build with the Events tab, playback, overlays and
  camera notifications was installed on both on 2026-12-26.

### Not checked yet

- **On the phone:** playback of a full event, seeking, overlays that sit on
  the person, and a notification from a real event. Only the test
  notification is known to have arrived.
- **While someone is there:** asking Selene about a visit that is still
  going on.
- **People:** a real stranger, and two different people in one event or in
  back-to-back events. Only unit tests cover keeping them apart.
- **Corrections:** a first real "Not NAME" and a first real species
  correction, from start to end.
- **Speaker:** whether the spoken test and the chime are audible.

### For the owner

- The front camera has areas and lines. The back yard cameras have lines
  only, so a person there is placed only when crossing one.
- Should an unidentified person who arrives with a recognised one still make
  the event `notable`? It does today.
- Tables and columns of the removed camera alerts can be dropped. They are
  [listed on the board](havencore-project.md#paired-camera-clean-up).

## Next steps

- [ ] Let Selene watch part of an event closely.
  `camera_watch_event` takes an optional start and end ("1:02 to 1:03 PM",
  "the first 20 seconds"). `GET /events/<id>/watch.mp4` cuts that span and
  may use up to 128 frames, the chat model's limit, at two a second. Without
  a span nothing changes. The whole call has to stay within the agent's 120
  second limit for a tool. Check with a real event longer than two minutes.
- [ ] Size the copy Selene watches to each camera's shape.
  `haven_camera/watch.py` makes every copy 1280 pixels wide. The model can
  use more: by estimate about 1500 for the back yard cameras (8:3) and 1700
  for the front (32:9). Measure prompt tokens and time at both widths on
  real clips before changing it.
- [ ] Crop the copy Selene watches to the action.
  When the moving people and animals of an event stay in one part of the
  view, cut the copy to that part, using the stored tracks. Keep the whole
  view when they do not, or when nothing was tracked. Tell the model that it
  sees a part of the view. Compare answers with and without the crop on real
  events.
- [ ] Add `web_quick_answer`, one call that searches and reads the top result.
  Keep `brave_search` and `fetch` as they are. The new tool runs the search,
  fetches the body of the first result and returns both, with the other
  results' titles and addresses so the model can still pick another. A new
  tool changes the pinned schemas in
  `services/agent/tests/fixtures/tool_schemas/`. Notes are in
  [todo.md](todo.md#agent-tool-surface--additions).
- [ ] Shopping and to-do lists over Home Assistant's `todo.*` services.
  First list the `todo.*` entities of the owner's Home Assistant and settle
  stable item ids and what "done" means, as the
  [board](havencore-project.md#backlog-and-open-decisions) asks. Then add
  tools in `mcp_homeassistant_tools/` to read a list, add an item, tick one
  off and remove one, by list name and item text. The companion's list
  screen belongs to the same pass: write its handoff, and do not call the
  item done until both sides show the same list.
- [ ] Edit and delete calendar events through CalDAV directly.
  Home Assistant's CalDAV integration cannot update or delete, so
  `ha_update_calendar_event` and `ha_delete_calendar_event` are hidden and
  their handlers kept. Talk to the CalDAV server with the `caldav` library,
  by event `uid`, with the address and credentials in the agent's
  environment. Ask the owner first which calendar is the source of truth
  for edits. A new dependency needs an agent image build.

## Workflow

Use only the owner's live cameras or actual recordings from them for
camera work. If the needed event is missing, say what remains unverified.

Write each task as one self-contained `- [ ]` item. `next` handles the
first open item here. `fresh next` sends only that item to one new chat
when requested. Stop when the queue is empty.

Mark verified items `[x]`. Record the result or blocker and update affected docs.
Commit verified changes to local `main` in each checkout. If unavailable,
use the same `work/havencore` branch across chats in both repositories.
Push only on request.

## Owner-approved rollout

Read-only camera checks are part of development. Changing the recorder,
deploying services, installing apps or sending alerts needs an owner request.
