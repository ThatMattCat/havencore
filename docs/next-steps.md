# HavenCore

## Camera goals and status

25 December 2026. The front camera and both backyard cameras run on the
always-on `camera` worker. Zones can be drawn on each camera's picture. Every finished event gets an "is this a concern" verdict, shown on the dashboard only. Real clips are recorded and analysed on GPU 4. One real night visit was
followed as a single person path with three face pictures. A person whose
track breaks is now joined into one person per event. Keeping two
different people apart and browser playback on the owner's own browser are
still unverified.

- **Trigger on the cameras' own sensors.** Since the evening of 24
  December each camera's person, vehicle and animal sensors, read from
  Home Assistant, open and close events. Fluent only supplies the live
  picture. Manual records on all three cameras recorded and analysed.
  The first real sensor event was a person in the back yard at 15:40: the
  person sensor opened it, the 109 s clip began 30 s earlier, and the
  Clear analysis picked the person up 1.7 s before the sensor did. The
  camera sent nothing for 1.8 s and 2.3 s during it, so the clip is in
  three parts and the person is three tracks. The
  Fluent detector it replaces opened 59 events on the front camera in 18
  hours: 31 had no moving track in the Clear analysis, 25 were vehicles
  only and 3 had a person. Over the same hours the camera's sensors
  turned on 18 times and caught all 3 people. The owner has since changed
  the camera's detection areas. The fallback to the Fluent detector was
  run once on the real cameras with an unreachable Home Assistant address
  and a 20 s limit. No event has opened in fallback yet.
- **Save Clear.** 60 s of 7680 × 2160 Clear stays in memory. Each event
  saves up to 30 s before the trigger through 15 s of quiet. The 03:21
  walk had split into two events sharing footage. Now activity within
  the quiet time extends the event, and a later clip starts after the
  previous one ends. Two real manual records 15 s apart made one 69 s
  clip, and a record right after its close started 0.8 s after that
  clip's end. A new recording with nothing moving keeps only its report
  and thumbnail (`empty`). Older events keep their video.
- **Analyse Clear afterwards.** YOLOX-L on GPU 4 (about 0.7 GiB) replaces
  the SSD model. Three real night clips of 39 to 44 s took 62 to 103 s.
  The person was one track for 18 s, across a pillar. A parked car wider
  than a tile is one still track. A porch light still reads as a weak
  still "person" and stays hidden. A forced GPU failure finished on the
  CPU in about 15 times the clip length. No real animal has been seen.
- **Faces.** Every Clear frame of a person track is searched for a face.
  The face service scores size, sharpness and pose and matches the best
  three. On the real visit it searched 352 frames, kept three forward
  views and saved nothing while the person walked away. Those infrared
  faces were 70 to 86 px wide. They matched nobody (0.10 to 0.29 against
  a 0.50 threshold) and disagreed with each other, so no name was given.
  A daylight or closer pass is needed to check a real match.
- **One person stays one person.** Built on 2026-12-25. After tracking,
  the pieces of one person (or animal) in an event are joined into a
  subject by time, position, clothing colour and the face vote, and the
  faces of all pieces go into one vote. The tracks are kept as tracked.
  The 12 real person events of 24 December were re-analysed on the share:
  25 moving person tracks and 4 still pieces became 12 people, one per
  event. The 15:40 back
  yard event went from three people to one, and the 15:56 one from five
  to one in six pieces. Frames at both ends of all 17 joins show the same
  clothing. Two joins are weaker and worth a look on the dashboard: the
  second in `20261224-082941-front` (0.52) and the third in
  `20261224-155638-backyard_left_cam` (0.64). Names did not change, except
  that the unrecognised first piece of the 08:29 visit now belongs to the
  recognised person. Furniture read as a still person stayed apart.
  Analysis time is unchanged (55 s before and after on one 50 s clip), no
  model was added and the original video files are byte for byte the same.
  **Unverified:** every recorded person event shows one and the same
  person, so no real video has tested that two different people stay
  two. Only the unit tests cover it. Infrared joins are also untested on
  real video, because the one night walk never broke. Nothing is joined
  across cameras. Colour histograms cannot carry that: unrelated
  tracks of one person in the same clothes scored 0.11 to 0.95.
- **Property lines and zones.** Built on 2026-12-25. The Zones tab draws
  areas (property, street, driveway, door, other, ignore) and lines with
  an inside on each camera's picture. Every subject of an event then
  carries where it went: stays per area, line crossings with direction
  and one line of words, shown on the Events tab over the video. A
  crossing in a gap between joined tracks is marked inferred. Changed
  shapes are re-applied to stored events without reading video. Checked
  with test shapes on the real cameras: the summaries of six real events
  (the 03:21 and 08:29 front visits, street traffic, three back yard
  events) matched the frames, 72 events on the share re-tagged in 5.8 s
  with every video file unchanged, and a re-analysis gave the same tags
  as a re-tag. The test shapes are deleted. **Since then the owner has drawn
  the front camera's shapes; the two back-yard cameras have none.** Unverified: a share going away during a
  re-tag (unit test only), the editor on a touch screen and on the
  owner's own browser, and an ignore area on a newly recorded event.
- **Is this a concern.** Built on 2026-12-25. Every finished event gets
  a verdict (`none`, `notable` or `concern`), one plain sentence and the
  facts behind it, in its report and its list row. Rules decide when
  nothing moved or only vehicles passed without touching a drawn area or
  line. Everything else is one short text question to the chat model,
  built from the report and the owner's household notes, which start
  empty. The answer is checked, and a failure stores "no verdict" with
  the reason. Stored events are judged again from their reports without
  video, and after every re-tag. The 85 stored events: 70 `none` by rule,
  4 `none` and 11 `notable` by the model, no `concern`, in 47 to 50 s.
  Judged twice, no level changed. Checked against frames: the 15 model
  verdicts say what the reports say. Some are not what the owner would
  call them. A manual recording's "person" is a still object the
  analysis counted as moving, and its sentence says it did not move. A truck on the road was read as crossing onto the property over
  "Driveway Entrance 1" (`20261224-132428-front`), the owner's car
  leaving alone is `notable`, and eight back yard events are `notable`
  because a hood hid the face or the face matched nobody. With the
  recognised name withheld, the real 03:21 walk is `notable`, not
  `concern`: the person was by the carport, which no drawn area covers,
  so the position is not known. **Unverified:** a real stranger, a
  person inside a drawn property or door area, and a verdict for an
  event opened by a sensor (one manual recording got its verdict by
  itself). The worker notifies nobody. See the
  [worker notes](../services/camera/README.md#live-worker).
- **Better verdict inputs.** Done on 2026-12-25, four changes.
  **Standing people:** a person track that never moved is kept as a
  person only with at least 3 sure face detections spread over at least
  a second, so one stray face no longer makes a still object a person.
  **Species:** each animal subject gets one species from the detector's
  votes over all its tracks. Unlikely kinds count half. When the votes
  cannot settle a moving animal, the chat model names it once from one
  close crop, at most 3 per event, in 1.2 to 3.5 s each.
  **What came just before:** each verdict message lists the events on
  any camera that ended in the 10 minutes before, by time only. Who was
  recognised in them is told only for a vehicle (see the next item). A person
  or animal that starts where one of the previous event on the same
  camera ended is linked on both events, and the events stay separate. A
  name reached over links is stored as `carried` and told to the model
  as "probably the same person", never as a recognition. Two or more
  earlier visits by an unidentified person in the last hour raise the
  level. **Picture second look:** a `notable` or `concern` text verdict
  is checked against a wide frame and a close crop cut from the stored
  video. The model confirms or changes the level and says what it sees,
  and is told never to identify people from pictures. Cutting took 1.0
  to 2.0 s and the model 6 to 12 s, about 10 to 18 s per looked-at event
  against 2 to 5 s for text. A forced run over 86 events took 75 s (15
  by the model, 1 with pictures) and chat stayed at 2.3 to 5.7 s per
  request. `CAMERA_VERDICT_PICTURES=0` turns the second look off. The
  Events tab shows species, links, carried names and "Pictures checked".
  **Unverified:** a real stranger. Two different people in consecutive
  events on one camera. A real unlikely animal. A person who stands
  still a whole event with no visible face becomes `static`. The Events
  tab changes were not checked in a browser.
  `20261224-120814-front` has damaged Clear video in the stored file
  itself. The 13:24 truck on the road is `none` by rule under the
  owner's current zones. A dry run with the old line crossing put back
  gave `notable` by text and `none` after the pictures. See the
  [worker notes](../services/camera/README.md#live-worker).
- **Recent context and people.** Decided by the owner and built on
  2026-12-25. Recent context may lower the level for a person only
  through a link to a recognised person, never because somebody was
  recognised shortly before. The model is told who was recognised in
  another event only for a vehicle of the same camera, and never while
  the event has a person who is not recognised, not linked to a
  recognised person and not just passing in a drawn street area. While
  it has such a person, an answer of `none` is refused and asked for
  once more, unless the household notes say that this is normal or the
  pictures show no person. A link never lowers a usable face that
  matched nobody to `none`. A vehicle is still explained by time alone,
  and repeat visits still raise the level.
  `20261224-155546-backyard_left_cam` (unknown face, 271 s after the
  owner was recognised, no link) went from `none` back to `notable`. The
  08:25 car and the five linked back yard events stayed `none`. The 88
  stored events were judged four times: no other level changed, no
  level differed between runs and no answer was refused. With the name
  withheld, the 03:21 walk and the 08:29 visit were `notable` in all 16
  dry runs, also with a recognised person put into "Recently". Before,
  5 of those 8 were `none`. **Unverified:** a linked person whose own
  face matched nobody, because no stored event has one, and a refused
  answer on a real event. Unit tests and dry runs cover both. **For the
  owner:** an unidentified person in the same event as a recognised one
  also stays `notable`. Say if company of a recognised person should
  count. See the [worker notes](../services/camera/README.md#live-worker).
- **Review.** Dashboard → Cameras → Events shows live view, events and
  playback with overlays. A joined person is one row with one path, dotted
  where they were not seen, and each join says why in plain words. Events
  with nothing moving are hidden by default with a count. "Who is this?" on a saved face adds it to an enrolled or
  new person's gallery after the face service's checks, then re-analyses.
  The checks accept the best view of the 03:21 visit and refuse the other
  two. Nobody has been enrolled this way yet, so a real enrolment and the
  name appearing afterwards are unverified. The deployed page was opened
  in headless Chromium with the real events. It has not been checked on
  the owner's own browser. Phone playback is built but not deployed:
  [paired routes](api-reference.md#paired-camera-events) with a
  per-camera permission and an Android **Events** tab. It has not run
  on a phone.
  2026-12-27: the older face detection pipeline was removed, with the
  dashboard's People → Needs review and Face events pages, the phone's
  Faces and Review tabs, the `face_who_is_at` and `face_recent_visitors`
  tools and the three face triage routines' seeds. The server side
  was deployed the same day, and the old detection tables, snapshot
  files and the three routine rows were deleted. The new app
  build is on the phone and the tablet. Five read-only [camera tools](services/agent/tools/camera.md)
  over the worker's events replace the two removed tools. They were
  deployed on 2026-12-27. In four real chat questions Selene chose the
  right tool each time (recent events, activity now, a live look at
  both back yard cameras, and an event's pictures). An open event has
  not been seen through them yet.
- **Notifications.** Built and deployed on 2026-12-26, **switched
  off**: nothing is sent until the owner turns it on under Cameras →
  Settings → Notifications. The agent, not the worker, follows judged
  events and records what it would have sent
  ([notes](../services/camera/README.md#notifications)). A replay in
  shadow over the 115 stored events (101 visits; 8 `concern`, 2
  `notable`, 105 `none`) with the default settings: the phone channel
  would have sent 7, all on 2026-12-25, one more was the same visit,
  107 were below the level; the speaker channel is off. Nothing was
  delivered: no phone holds Camera notifications, ntfy's count of
  published messages did not move and no speaker was called.
  **Unverified:** everything on a real device. No hint has reached a
  phone, no sentence or chime has played on a speaker, the test buttons
  have not been pressed, and the Android app does not read these
  notifications yet. The older camera routines are separate and
  unchanged.

Run and change it with the [live worker notes](../services/camera/README.md#live-worker).
The earlier shadow, pilot and visit code was removed on 2026-12-24,
including the paired visit, rule, alert and setup routes and the matching
Android screens. The installed app needs the new build.

[Live checks](havencore-project.md#device-checks) · [Camera service](services/camera/README.md)

## Next steps

No step selected.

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
