# TODO

Forward-looking items that aren't in-flight. Each bullet is a seed for a later pass; details to be fleshed out when the work is picked up.

## LLM provider work — follow-ups

- **Alternatives after the [Glimmer trial](havencore-project.md#glimmer-trial).**
  Consider [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
  for voice latency. Check sparse attention and long tool sequences
  on RTX 3090s. [Mistral 5 Nano Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
  is a second option if quantization and video support are addressed.
  Qwen3.8-27B BF16 remains the known rollback model.

- **Wire the stubbed OpenAI provider.** `providers/openai.py` currently raises `NotImplementedError` and the factory falls back to vLLM when it's selected. Shape should mirror vLLM (`AsyncOpenAI` with a different base_url + key + model). The System-page button is already rendered disabled with "soon"; un-disable once the provider lands. Translation layer is not needed — OpenAI tool-calling is already OpenAI-shaped.
- **Consider caching the summarize-and-reset call too.** The `_summarize_session` path uses a different system prompt than normal chat so it's always a cache miss (`read=0 create=N`). Tiny cost per compaction, but trivial to add — one `cache_control` breakpoint on the summary's system block. Only worth doing if a profile shows compactions are fireing often enough to matter.

## Agent tool surface — additions

- **Camera action tools.** The [camera tools](services/agent/tools/camera.md) (`camera_recent_events`, `camera_event_details`, `camera_activity_now`, `camera_look_at_event`, `camera_watch_event`, `camera_look_now`) are read-only and chat only. Investigate tools that act: start a recording on a camera, store "that was NAME" as the owner's correction on an event, and judge an event again. Each changes the worker's data, so decide who may ask (a paired phone, a kiosk, any chat), whether Selene confirms first, and what a correction given by voice is worth next to one made on the dashboard. A correction must never enrol a face.
- **Camera tools: open points.** Not checked on a real open event, because none was open during the build. `describe_camera_snapshot` in the [vision tools](services/agent/tools/vision.md) overlaps `camera_look_now` for the cameras the worker runs; it stays while autonomy's allow-list names it and Home Assistant has cameras the worker does not run. Autonomy and notifications do not use the camera tools.
- **Todo / shopping list tool over HA's `todo.*` services.** *Coordinate with the companion app's list screen* — the LLM-facing tool and the human-facing list display are joint work, no point shipping one without the other. Ship them in the same pass: dedicated tool (or small tool family) in `mcp_homeassistant_tools/` with list-name + item-text params over `todo.add_item` / `todo.remove_item` / `todo.get_items`, alongside the app screen that renders/checks-off the same lists. Check which `todo.*` list entities exist in the target HA instance before committing to the param shape.
- **`web_quick_answer` — additive convenience over `brave_search` + `fetch`.** Keep both primitives; add a convenience tool that runs a search and auto-fetches the top result's body in one call. Saves a round trip on the common "look something up" path, which matters on a local model. Not a replacement — when the model wants result #3 or wants to inspect titles before fetching, it still uses the primitives.
- **Direct CalDav access for calendar edit/delete.** `ha_create_calendar_event` works against HA's CalDav integration, but `ha_update_calendar_event` / `ha_delete_calendar_event` are currently hidden because HA's CalDav integration doesn't declare the `UPDATE_EVENT` / `DELETE_EVENT` features — the WS commands always fail. The underlying CalDav protocol fully supports PUT/DELETE on events by `uid`; the limitation is HA's wrapper. Path forward: bypass HA and talk to the CalDav server directly via the [`caldav` Python lib](https://github.com/python-caldav/caldav), with URL + creds added to the agent's env (likely the same ones HA already uses). Handler methods `_update_calendar_event` / `_delete_calendar_event` and their dispatch branches in `mcp_homeassistant_tools/mcp_server.py` are kept as dead code so re-enabling is just a Tool() restore once the backing transport is swapped. Decide alongside the Android companion app — that work also has to pick a calendar transport, and using one shared CalDav client would be cleanest.

## Android companion app

The [shared HC plan](havencore-project.md) owns cross-repository work.
HC-01 through HC-38 are complete. See [open decisions](havencore-project.md#backlog-and-open-decisions)
for dashboard coverage, shared lists, calendar edits and future phone
actions. Keep server implementation notes for those items above.
The [device trial](havencore-project.md#device-checks) is tracked separately.

## Camera service follow-ups

The [camera goals and status](next-steps.md#camera-goals-and-status) say
what works today. Use only real feeds or recordings from the owner's
cameras. Frigate stays the independent recorder. Build in this order:

1. **Recordings on the network share.** In progress: finished events move
   from local disk to the share; local disk is a 50 GB buffer.
2. **Camera sensors as the trigger.** Built on 2026-12-24: the cameras'
   own person, vehicle and animal sensors from Home Assistant open and
   close events, Fluent only supplies the live picture, the two backyard
   cameras are added, and more are added from the dashboard's Home
   Assistant list. See the [worker notes](../services/camera/README.md#live-worker).
3. **One person stays one person.** Built on 2026-12-25 for one event:
   tracks are joined into subjects by time, position, clothing colour and
   the face vote, and their faces are pooled into one vote. See the
   [worker notes](../services/camera/README.md#live-worker). Still open:
   - Check on real video that two different people stay two. No recorded
     event has two people yet.
   - Join across events and cameras into a visit. A person standing in
     the back yard ran through six events in a row on 24 December. Since
     2026-12-25 such events are linked on one camera (step 5), not
     merged. Across cameras this still
     needs a visit record above events, each camera's clock offset, which
     picture borders lead to which camera, and a person re-identification
     embedding per track (a new GPU model), because clothing colour only
     matches between neighbouring pieces of one clip. Face identity can
     link enrolled people across cameras, but Duo 2 faces are often too
     small.
4. **Property lines and zones.** Built on 2026-12-25: shapes per camera
   drawn on the dashboard's Zones tab, tags per subject after analysis,
   re-tagging of stored events without video. See the
   [worker notes](../services/camera/README.md#live-worker). Still open:
   - The front camera has the owner's shapes. The two back-yard cameras
     have none yet.
   - Line kinds were added on 2026-12-26: a line is a boundary, a
     doorway of the house or a way in from another part of the property,
     and a person first seen coming out through a doorway line is not
     treated as a stranger. The owner draws the doorway and passage
     lines, then applies the shapes to stored events. The Android
     overlay draws every line alike and has no words for the four new
     tags yet.
   - An ignored subject still keeps its event's video. Deleting video
     for events with only ignored subjects is a later decision.
   - A subject is placed by the bottom centre of its box. A vehicle seen
     from the side, or a person cut off by the picture's bottom edge, is
     placed lower or higher than its wheels or feet.
5. **Is this a concern.** Built on 2026-12-25: a verdict per event
   (`none`, `notable`, `concern`) from rules and then the chat model,
   household notes, judging again without video, a badge, a filter and
   "Was this right?" on the dashboard. Stored and shown only. See the
   [worker notes](../services/camera/README.md#live-worker). Still open:
   - The owner draws the driveway and carport on the front camera and
     shapes on the back yard cameras. Until then a person there has no
     known position and an unidentified person at night is `notable`.
   - "Driveway Entrance 1" is crossed in the picture by traffic on the
     road behind it. Shorten it, or require a stay on the property after
     a crossing before a vehicle counts as having come onto it.
     These are the owner's zones and are unchanged.
   - A stranger, a person inside a drawn property or door area, and the
     owner's own notes are untested on real events. Use the stored
     "Was this right?" answers to tune the prompt.
   - Events that got "no verdict" while the model was away are not
     retried on their own. `POST /verdict` judges them.

   Done on 2026-12-25, see the
   [worker notes](../services/camera/README.md#live-worker):
   - **Standing people.** A still person track needs at least 3 sure
     face detections over at least a second to count as a person. One
     stray face no longer does (`20261224-191621-front`).
   - **Species.** One species per animal subject from the detector's
     votes, unlikely kinds at half weight, and one question to the chat
     model with a close crop when the votes cannot settle it. This
     replaces passing the detected type, such as the cat called a
     "bear", to the verdict as it was.
   - **What came just before.** A "Recently" section in each verdict
     message (events on any camera that ended in the 10 minutes before,
     at most 4), links between consecutive events of one camera stored
     on both events, a name carried over links as "probably", and a
     count of earlier visits by an unidentified person in the last hour.
     A vehicle leaving or arriving alone is now judged with the person
     recognised shortly before.
   - **Picture second look.** `notable` and `concern` verdicts are
     checked against two pictures from the stored video.
     `CAMERA_VERDICT_PICTURES` and `CAMERA_VERDICT_PICTURE_TIMEOUT_S`.
   - The Events tab shows species, links, carried names and "Pictures
     checked".
   - **Recent context and people.** The owner decided that recent
     context may lower the level for a person only through a link. Who
     was recognised in another event is told to the model only for a
     vehicle of the same camera. A `none` is refused while a person in
     the event is neither recognised, nor linked to a recognised person,
     nor just passing in a drawn street area, unless the household notes
     say that this is normal or the pictures show no person. A link
     never lowers a usable face that matched nobody to `none`.
     `20261224-155546-backyard_left_cam` is `notable` again.

   Open or unverified after that work:
   - A real stranger has not been recorded.
   - Two different people in consecutive events on one camera: only the
     unit tests cover that they are not linked.
   - A real unlikely animal has not been seen.
   - A person who stands still a whole event with no visible face
     becomes `static`.
   - A linked person whose own usable face matched nobody is lowered to
     `notable` at most. No stored event has one: all 5 linked back yard
     subjects had no usable face. If the owner's own face starts to come
     back unknown while linked, those events will be `notable`. A
     household note covers it, as the cat walk note does, or the owner
     can ask for the rule to be loosened.
   - An unidentified person in the same event as a recognised person
     keeps the event at `notable`. The owner should say whether company
     of a recognised person should count.
   - A vehicle that arrives before its driver is recognised in a later
     event is not explained by that recognition: "Recently" only looks
     back.
   - Since 2026-12-25 the open event says under "Who" when a person
     whose face matched nobody was seen in between
     (`carried.unknown_between`). It does not yet say that this
     subject's own face disagreed with the carried name (`face_result`);
     the verdict's sentence does.
   - A `none` that is refused twice stores "no verdict" for a new event.
     That has not happened on a real event.
   - The open event was rebuilt on 2026-12-25 (step 6 of the
     [approved Cameras design](design/cameras-ui/README.md#step-6-as-built))
     and checked in a browser on real events of all three cameras.
   - Live and Settings were rebuilt on 2026-12-25 (step 7,
     [as built](design/cameras-ui/README.md#step-7-as-built)): Live shows
     all watched cameras and asks for a picture only when the camera has a
     new one, Settings keeps typed notes apart from the stored ones and
     follows "Judge stored events again" on every view.
   - The list and delete were moved into the worker on 2026-12-25
     ([step 8](design/cameras-ui/README.md#step-8-as-built) and
     [step 9](design/cameras-ui/README.md#step-9-as-built)): the Events
     tab pages through every stored event with the worker's counts, bulk
     actions are worker jobs, and delete moves events to "Recently
     deleted" for `CAMERA_TRASH_HOURS`. Still open there: swipe to delete
     on a phone, paging in `GET /trash` itself (the page shows 50 rows
     at a time, the worker answers the whole list), and a job's skipped
     events by id.
   - The owner's corrections were built on 2026-12-26
     ([step 11](design/cameras-ui/README.md#step-11-as-built)): what the
     verdict should have been, "Yes, NAME" or "Not NAME" on a person,
     and what an animal is or is not. They are stored in the event's
     report, can be removed, survive another analysis, and later
     verdicts are told at most three level corrections of similar
     events. Still open there:
     - The first real correction of a person and of an animal, end to
       end. Only the level correction was tried on the real system, on
       an event recorded for it and deleted again. To try: open an event
       whose card shows a name and press **Not NAME** (or **Yes, NAME**
       on a "probably" name), then **Remove my correction**; open one
       with an animal, press **Not a …**, choose what it was and
       **Save**. Each should show a new verdict within a few seconds
       and the row under **Corrected by you**.
     - States no real event has been in: a correction left unattached
       by another analysis, one refused because the event was in use or
       its share away, a verdict that was told a correction (the "Your
       corrections" row under "Why?"), and a subject called "not an
       animal" on the list and on a phone.
     - An unattached correction can only be removed, not put on a
       subject by hand.
     - A correction of a rule's verdict teaches nothing, since rules
       are not asked.
   - `20261224-120814-front` has damaged Clear video in the stored file
     itself.
   - A second look that failed because no picture could be cut, or
     whose answer was refused twice, is not tried again on its own.
6. **Notifications.** Built on 2026-12-26 and deployed **switched
   off**: nothing is sent until the owner turns it on in Cameras →
   Settings → Notifications. The agent follows the worker's judged
   events and records for each what it would have sent and why not
   ([how it works](../services/camera/README.md#notifications),
   [dashboard routes](api-reference.md#camera-notifications),
   [the phone's contract](companion-pairing.md#camera-notifications)).
   One notification per visit, again only when its level rises. Levels,
   quiet hours, cameras and an hourly limit are set per channel. Two
   channels: a content-free hint to phones that hold the per-phone
   **Camera notifications** permission, and a spoken sentence or chime
   on chosen Music Assistant speakers and announcement displays. Still
   open:
   - The owner tunes the household notes and zones with the shadow
     decisions, then turns it on. Nothing has been sent to a real phone
     or speaker, by test button or otherwise.
   - The Android app does not fetch or show these notifications yet.
     Until it does, the phone channel reaches nobody.
   - A phone hint needs `REMINDER_NTFY_ORIGIN`, which is empty on this
     host. Without it a phone learns of a notification only when the
     app asks.
   - The chime is a two-note sound made by the server. It has not been
     heard on any speaker; Music Assistant taking a WAV announcement is
     unchecked.
   - Rules match on the verdict's level and the camera only. Rules by
     zone tag (`at_door`, `on_property`), area name or dwell time are
     not built.
   - Notifications are per camera: a person who walks from the front to
     the back yard is two visits.
7. **Phone playback.** Built on 2026-12-25, not yet deployed or tried on
   a phone: five read-only [paired routes](api-reference.md#paired-camera-events),
   the per-camera [Camera events](companion-pairing.md#camera-events-on-a-phone)
   permission and the Android **Events** tab under Cameras and people.
   Still open:
   - Deploy, grant the owner's phone and check playback on it: that the
     phone decodes the 3840-wide H.264 level 5.0 clips, seeking through
     the HTTPS gateway, and a clip on the share.
   - No writes from the phone: delete, "Who is this?", analyse again,
     judge again, "Was this right?", notes and zones.
   - Overlays were built on 2026-12-25 on a sixth route,
     [`/overlay`](api-reference.md#paired-event-overlay), and are not
     yet deployed or tried on a phone. Check that a box sits on a moving
     person at the start, middle and end of a clip on each camera shape,
     after a seek, zoomed and in full screen. The worker keeps only a
     camera's current shapes, so an event tagged with earlier shapes
     shows no zones on the phone. Fluent boxes are not sent.
   - Only the worker's newest 500 events can be reached from the phone.
     The worker pages its whole list since 2026-12-25 (`GET
     /events/page`); the paired route still reads `GET /events?limit=500`.
   - Every thumbnail is the worker's 1536-wide JPEG. A smaller one would
     make the list lighter on mobile data.
   - A phone that can only software-decode these clips needs a smaller
     rendition made by the worker.
8. **Wildlife gallery.** Best frame per animal track and a gallery page.
   Each animal subject already has a `species`.
9. **Filters and select all.** On the dashboard Events tab, filter the
   event list by what it contains (person, vehicle, animal, recognised or
   unknown face), by camera and by zone tag (each row's `zones.tags`). Add "select all" with bulk actions to every
   list view on the dashboard and in the Android app: delete events, delete
   or label unknown faces, and the like. Bulk delete asks once and says how
   many items it will remove.
   For the People lists the face service takes
   [explicit selections](services/face-recognition/README.md#explicit-selections)
   (delete reference photos, set access levels), each item with the single
   action's checks and its own result. The agent
   [relays them](api-reference.md#explicit-selections) for the dashboard
   only. The dashboard has the selection, URL filter and chunked-run
   modules under `services/agent/frontend/src/lib/bulk` and
   `src/lib/people`. Still open:
   - The People pages that use them are on the
     dashboard's shared parts, as step 13 of the
     [approved Cameras design](design/cameras-ui/README.md#step-13-as-built):
     filter chips with counts, checkboxes, select all shown, one
     confirmation, progress with Stop and a result that says why each
     remaining item was left. One access level for several profiles;
     reference photos deleted together.
   - Profiles have no bulk delete. Deleting a person removes every photo
     and embedding, so it stays a single, named decision.
   - The dashboard's Events list has both since 2026-12-25, as steps 4
     and 5 of the [approved Cameras design](design/cameras-ui/README.md):
     filters by verdict, content (person, vehicle, animal), who
     (recognised, a named person, unknown face, no usable face), zone tag
     and camera, each with a count, and a search, all in the address;
     checkboxes, select day, select everything that matches, and Delete,
     Judge again and Right over the selection. Delete asks once with the
     number, the storage and what is in the selection. Since steps 8 and
     9 the camera worker filters, counts and pages every stored event,
     the actions run as its jobs, and a delete goes to "Recently deleted"
     for 24 hours with Undo.
     That README keeps the progress of the fourteen steps. Step 6, the
     open event (verdict as the headline with "Why?", the visit chain,
     the panoramic player with Fill, Follow, zoom and a full screen that
     keeps the overlay, subject cards), is built too. Its three
     corrections ("It should have been", "Yes, NAME" and "Not NAME",
     "Not a cat") came with step 11 on 2026-12-26, with the "Corrected
     by you" chip and "Your answer" on a row. The Zones
     editor (step 12) has the shapes as a list, zoom and pan, large
     corners that take the keyboard, undo and redo, a guard for unsaved
     shapes, and opens from an event on that event's picture with its
     subjects' paths.
     Step 14 (2026-12-26) went through every Cameras and People page for
     layout shift while loading, 44 px targets on a tablet, the type
     scale and axe, and keeps those checks as a test; the event view is
     included since step 11. All fourteen steps are built. Not built, as
     decided: swipe to delete.
   - Every list in the Android app is not started. Paired phones are
     refused by the bulk routes.

10. **Fast door alert.** Low priority; the owner said not yet. An early
    alert on a zone rule (a person at the door) while an event is still
    recording, before any verdict. Step 6 tells only finished, judged
    events, so its first word comes a minute or more after the person.

The paired visit, rule, alert and setup routes and the matching Android
screens [are removed](havencore-project.md#paired-camera-clean-up). The
phone's camera alert code was visit-specific and went with them. Step 6
is built on the reminder pattern: a content-free push hint, then a
paired HTTPS pickup of the notification, with the picture and clip
through the step 7 routes. The Fluent detector is now only the fallback while Home
Assistant is away, so a better live model is not needed. Continuous recording remains a longer-term idea.

## Stretch goals

Post-MVP / "v2"-class features — multi-modal perception, identity awareness, richer output surfaces. To work on **after** the items above are cleared. Scoping, feasibility, effort, and suggested sequencing live in [`stretch-goals.md`](./stretch-goals.md).
