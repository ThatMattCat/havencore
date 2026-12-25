# HavenCore camera service

## Live worker

`docker compose up -d camera` runs [`haven_camera.live`](haven_camera/live.py)
against every configured camera. It is the only camera code in this package. The
earlier shadow, pilot and Coral work was removed in 0.35.25 and is in git history.

- **Cameras.** The list is `volumes/camera/media/cameras.json`, written by
  the worker. The first start lists the camera saved by `scripts/cam` as
  `front`. Add or remove others on the dashboard (Cameras → Events →
  "Add or remove a camera") or with `POST /cameras?device=<id>` and
  `DELETE /cameras/<id>`. The picker lists Home Assistant's camera
  devices. A camera can be added when the Reolink integration gives it
  Clear and Fluent streams, an address and at least one person, vehicle
  or animal sensor. The worker opens both streams before saving it.
  Removing a camera keeps its events. Each camera runs as its own session.
- **Login.** Run `scripts/cam` once in a terminal. It saves the address,
  username and password to `~/.havencore-camera/login`, which the
  container mounts read-only. `scripts/cam forget` removes it. Every
  camera uses this one username and password. Home Assistant does not
  expose a camera's password. Each camera's address comes from its Home
  Assistant device and is refreshed every 15 minutes. The streams
  are Reolink `Preview_01_sub` (Fluent) and `Preview_01_main` (Clear).
- **Settings.** [`live/settings.yaml`](live/settings.yaml) and
  [`live/inventory.yaml`](live/inventory.yaml) describe one camera. Every
  camera uses them under its own id. The ring is 60 s and 256 MiB a camera.
- **Trigger.** [`sensors.py`](haven_camera/sensors.py) holds one read-only
  websocket to Home Assistant (`HAOS_URL`, `HAOS_TOKEN`) and follows each
  camera's own `person`, `vehicle`, `animal` and `motion` binary sensors,
  plus any line, area or linger rules drawn in the Reolink app. It lists
  the device and entity registries and subscribes. It calls no service.
  Person, vehicle or animal turning on opens an event. Motion and the
  rules keep an open event open but never open one.
- **Events.** An event records Clear from 30 s before the trigger until
  15 s after the last sensor went off (`CAMERA_QUIET_MS`, default 15000),
  up to five minutes. A sensor still on at five minutes starts the next
  event at once. Files land in
  `volumes/camera/media/events/<id>/`: `event.json`, `thumb.jpg`,
  `clear/*.mp4` (original packets) and `play.mp4` (3840-wide H.264).
  `trigger` in `event.json` gives the source (`sensors`, `manual` or
  `fluent`) and each sensor's on and off time in ms from the clip start.
- **Fluent.** Only its key frames are decoded, for `/live.jpg` and the
  event thumbnail: about one picture a second on the Duo 3 and one every
  3 to 4 s on the Duo 2. A Fluent reader with no picture for 30 s is
  restarted on its own. The Fluent detector is not loaded. It becomes the
  trigger, with the old rules, only after Home Assistant has been
  unreachable for `CAMERA_HA_FALLBACK_S` (default 300), for a camera with
  no person, vehicle or animal sensor, or when `HAOS_URL` is unset. It
  unloads when Home Assistant returns. The switch restarts only the
  Fluent reader, so the Clear ring is kept. Before the fallback starts,
  no event opens. With an unreachable address and a 20 s limit, all three
  real cameras changed to the detector within 25 s and the worker then
  used 1.7 cores.
- **Duo 2 headers.** The Duo 2 alternates between two sets of HEVC
  headers from one key frame to the next. The ring continues across a
  change of headers alone. A new picture size or codec still restarts it,
  and `/health` then names the field under `format_changed`.
- **No shared footage.** Activity within the quiet time extends the open
  event. A trigger after a close starts a new clip at the first Clear key
  frame after the previous clip's end, so its pre-roll is shorter than 30 s
  and can be slightly negative. Up to one key-frame interval (under a
  second here) between the two clips is in neither. `clear.from` and
  `clear.to` in `event.json` give each clip's wall-clock range.
- **Analysis.** [`live_post.py`](haven_camera/live_post.py) runs per event
  in its own process. It decodes Clear once, scans only tiles that changed
  or hold a tracked object, and tracks on the recording clock.
- **Clear detector.** YOLOX-L (Apache-2.0) from the
  [0.1.1rc0 release](https://github.com/Megvii-BaseDetection/YOLOX/releases/tag/0.1.1rc0),
  saved as `volumes/camera/models/yolox_l.onnx`. The worker checks its SHA-256
  (`7860ae79…a411`, pinned in `live_post.py`). It runs on the GPU named by
  `CAMERA_GPU` (default `FACE_RECOGNITION_GPU`) and took about 0.7 GiB there.
  `CAMERA_GPU_LIMIT_MIB` (default 2048) caps it. If the GPU is full, a load
  or call is retried after 10 s and 30 s, then the clip finishes on the CPU,
  which took about 15 times the clip length in one forced test.
  `analysis.detector` in `event.json` records the device and any retry.
  Animals and vehicles carry a `type` such as `dog` or `truck`.
  Fluent still uses the small CPU model for live detection.
- **Faces.** For every Clear frame of a person track, the head region goes to
  `face-recognition` [`/api/track-faces/measure`](../../docs/services/face-recognition/README.md#on-demand-identify),
  which finds the face and scores its size, sharpness and how frontal it is.
  Only the best three views, at least 0.4 s apart, go to
  `/api/track-faces/identify` and are saved as `faces/<track>.jpg`,
  `<track>b.jpg` and `<track>c.jpg`. A track with no usable face saves no
  picture. Each track records `face_frames`, `face_detected`, `face_usable`,
  `faces`, `face_result` and `face_agreement`. Views that disagree name nobody.
- **One person stays one person.** [`subjects.py`](haven_camera/subjects.py)
  groups the person and animal tracks of one event into subjects after
  tracking. `analysis.tracks` stays as tracked. `analysis.subjects` lists
  each subject's `tracks` in time order and one `joins` row per pair of
  neighbouring pieces: `kind`, `gap_ms`, `strength`, `evidence` and `why`
  in plain words. `analysis.apart` lists up to 20 refused joins with the
  reason. Every limit is at the top of `subjects.py` with a comment.
  - **Never joined:** tracks in view at the same moment, tracks whose faces
    matched different enrolled people, a person with an animal, and
    vehicles (one subject per track).
  - **Kinds.** `hole`: the camera sent nothing between two recorded parts
    and the tracks stop and start within 1.5 s of it. `hidden`: not seen
    for up to 8 s. `still`: a track that never moved continues one in the
    same spot (box overlap of 0.5), so scenery read as a person cannot
    swallow a passer-by. `returned`: both ends touch the same picture
    border and the wait was 2 to 20 s.
  - **Position.** The empty space between the box where one piece ends
    and the box where the next begins must be under 0.5 body lengths plus
    1.5 for each second of the wait. A body length is the longer side of
    the larger box. Boxes that touch are 0 apart.
  - **Appearance.** Each track keeps colour histograms of its torso and
    legs at its start, at its end and overall (`look`). In daylight a
    similarity under 0.45 refuses the join, and `returned` needs 0.65.
    Infrared video has no colour (`look.grey`). There brightness counts
    half, refuses only under 0.30 and never confirms a `returned` join.
    Colour only compares neighbouring pieces. Between unrelated tracks of
    one person in the same clothes it measured 0.11 to 0.95.
  - **Faces.** Both tracks recognised as the same person make a join
    strong (0.9) and allow `returned` at night.
  - **Order.** Strongest joins first, none under 0.45. Two tracks that
    cannot be one subject (in view together, different faces, too far to
    walk, different clothes) are never brought together through a third
    piece. When two such tracks fit a third about equally well (within
    0.15), neither joins.
  - **Pooled faces.** A person subject gets one face vote over the best
    three views of all its tracks, at least 0.4 s apart. `name`,
    `confidence`, `face_result` and `faces` (file names) are on the
    subject. Each track keeps its own pictures and vote, so "Who is this?"
    is unchanged. A pooled vote with two names undoes the join.
  - **Counts.** `clear_labels`, and `tracks` and `names` in `/events`
    rows, count subjects. Events analysed before 2026-12-25 have no
    `subjects` and count tracks until they are re-analysed.
  - **Not done.** Nothing is joined across events or cameras.
- **Property lines and zones.** [`zones.py`](haven_camera/zones.py) holds
  the shapes the owner draws on a camera's picture and tags each event
  with them. It marks and counts. It never hides, masks or deletes video.
  - **Shapes.** Areas are polygons (3 to 40 points) with a name and a
    kind: `property`, `street`, `driveway`, `door`, `other` or `ignore`.
    Lines have 2 to 20 points, a name and an `inside` (`left` or `right`
    of the walk from the first point to the last, as seen in the picture).
    Points are relative to the picture (0..1), so one shape fits Clear,
    the playback copy and the live picture. At most 24 areas and 12 lines
    a camera, names up to 40 characters.
  - **Stored** in `volumes/camera/media/zones.json`, written by the
    worker like `cameras.json`: one entry per camera with `revision`
    (counts every save) and `updated_at`. Removing a camera keeps its
    shapes. Draw them on the dashboard (Cameras → Zones) or send
    `PUT /cameras/<id>/zones` with `{"areas": [...], "lines": [...]}`
    and optionally the `revision` being replaced (409 when it is stale).
    Bad shapes answer 422 with the reason.
  - **Tagging.** After the tracks are joined, each subject and each track
    gets `zones`, from the bottom centre of its box along its path:
    `stays` (area id, name and kind, `from`, `to` and `ms` on the clip's
    clock, in order, `unseen_ms` when a joined gap fell inside the stay),
    `crossings` (line, `t`, `direction` `onto` or `off`), `tags` and a
    `summary` in plain words, such as "on the street until 0:25, crossed
    onto the property at 0:25". Summary times are playback times. Where
    areas overlap, the smallest names the moment, so a door inside the
    property reads "at the door". A crossing in the gap between two
    joined tracks has `inferred: true` and `unseen` (the gap).
    `analysis.zones` records the shapes' `revision`, `updated_at` and the
    names and kinds used.
  - **Jitter.** Out of an area for under 0.6 s is not leaving it, a stay
    under 0.6 s is dropped, and an onto and an off crossing of one line
    within 1.5 s cancel. The limits are at the top of `zones.py`.
  - **Ignore areas.** A subject (or track) whose every point lies inside
    ignore areas gets `ignored: true`. It is left out of `clear_labels`
    and the `tracks` count of `/events` rows and hidden by default on the
    dashboard. Its tracks, boxes and video stay. The empty-event rule
    below does not look at `ignored`.
  - **Re-tagging.** Tags need only the stored paths.
    `POST /events/<id>/retag` re-applies the camera's current shapes to
    one event and `POST /cameras/<id>/retag` to all of its events in the
    background, one at a time. `GET /retag` and `retag` in `/health`
    report `running`, `total`, `done`, `seconds` and a count per result:
    `tagged`, `unchanged`, `skipped` (no analysis), `busy` (recording,
    queued or being analysed, moved or deleted; an analysis tags it
    anyway), `unavailable` (on the share, which is away), `missing`,
    `failed`. Only `event.json` is rewritten, and the share's list row
    with it. Events on a share that is away are counted and left for the
    next run. A camera with no shapes has its events' tags removed.
  - **Rows.** Each `/events` row of a tagged event has `zones`:
    `revision`, `tags` of its moving, not ignored subjects (most telling
    first: `at_door`, `on_property`, `on_driveway`, `crossed_onto`,
    `crossed_off`, `on_street`, `in_other`, `outside`) and `ignored`.
  - **Measured on 2026-12-25** with test shapes on the real cameras, all
    since deleted: 72 front events on the share re-tagged in 5.8 s and 10
    back yard events in 0.9 s. All 276 video and picture files kept their
    SHA-256. Re-analysing `20261224-154018-backyard_left_cam` gave the
    same tags as re-tagging it (51 subjects, 58 tracks). The summaries of
    six real events matched the frames. A share going away during a
    re-tag is only covered by a unit test.
- **Is this a concern.** [`verdict.py`](haven_camera/verdict.py) gives
  every finished event a verdict after analysis and tagging. It is stored
  and shown. Nothing is notified and Home Assistant is not touched.
  - **Stored** as `verdict` in `event.json`: `level` (`none`, `notable`,
    `concern`, or null for "no verdict"), `reason` (one plain sentence,
    letters, digits and simple punctuation only), `by` (`rule:<name>` or
    `model:<model id>`), `at`, `facts` (camera, local `time`, `dark`,
    whether the camera has `zones` and their revision, how many subjects
    moved, the deciding `subject` and per subject its kind, `who`, start,
    seconds, areas and crossings), `basis` (a fingerprint of the facts,
    notes and prompt), `notes_revision`, `ms` and, with no level, `error`.
    Each `/events` row carries `level`, `reason`, `by`, `at` and `error`.
  - **Scale.** `none`: ordinary and expected. `notable`: worth a look
    later. `concern`: the owner would want to know soon.
  - **Rules first,** with no model call: nothing moved
    (`rule:nothing_moving`), movement only inside ignore areas
    (`rule:ignored_only`) and, on a camera with shapes, only vehicles that
    entered no area but a street and crossed no line
    (`rule:vehicles_outside`) are `none`. An event that was never
    analysed gets no level (`rule:not_analysed`).
  - **Model second.** Everything else goes to the chat model as one short
    text message built from the report: camera, local date and time,
    light, the drawn areas, and per moving subject its kind, identity
    ("recognised as", "unknown" when a usable face matched nobody, "no
    usable face" otherwise), wall-clock time in view, stays and crossings
    with inferred ones marked, and joins with the weakest strength. Then
    the household notes. Vehicles that touched nothing are only counted.
    Still objects are counted, not described. A subject in none of the
    drawn areas is described as "position not known", never as off the
    property, and a camera with no shapes gets no positions at all.
  - **The answer** must be `{"level", "subject", "reason"}`. It is asked
    for with a JSON schema and an example and checked here, because this
    vLLM build does not enforce the schema. A bad answer is asked for
    once more with the reason it was refused. A reason that names a
    position on a camera with no shapes is refused. Temperature 0, seed 0.
  - **No verdict.** A bad or missing answer, a time-out or a model that
    is away stores `level: null` with the reason in `error` and changes
    nothing else in the report. A good verdict from the same facts is
    kept instead of being replaced by "no verdict".
  - **Light.** `dark` is true when the person and animal tracks were
    grey (infrared), else from the event's thumbnail, else unknown.
  - **Text only.** No picture is sent. On the 14 real events that needed
    the model, adding a wide frame and a close crop of the subject gave
    the same level 14 times, cost 1.0 to 2.0 s to cut the frame from the
    share plus 3.4 to 9.2 s of model time against 1.2 to 3.0 s, and
    needs the playback video.
  - **Household notes.** Plain text on what is normal here, for every
    camera and optionally per camera, at most 1000 characters each, in
    `volumes/camera/media/notes.json` with a `revision`. Edit them on the
    Events tab ("Household notes") or with `PUT /notes`. They start empty
    and the file does not exist until the first save. Notes outweigh the
    built-in levels: with "Nobody is expected between 23:00 and 05:00"
    the 03:21 walk became `concern` even for the recognised person, so
    write "nobody except us" if that is what is meant.
  - **Judging again** needs only the stored report.
    `POST /events/<id>/verdict` judges one event, `POST /cameras/<id>/verdict`
    all events of a camera and `POST /verdict` every event, in the
    background. Without `?force=true` an event whose facts, notes and
    prompt are unchanged keeps its verdict and the model is not asked. A
    re-tag that changes an event's tags queues its verdict, as does every
    analysis. `GET /verdict` and `verdict.job` in `/health` report
    `running`, `total`, `done`, `seconds` and a count per result:
    `ruled`, `judged`, `unchanged`, `no_verdict`, `skipped` (never
    analysed), `busy`, `unavailable` (on a share that is away), `missing`,
    `failed`. The model is asked one question at a time with half a
    second between questions. After three unanswered questions in a row
    a job stops and leaves the remaining events as they are.
  - **Was this right?** `PUT /events/<id>/feedback` with
    `{"right": true|false|null, "note": "..."}` stores `feedback` on the
    event with the level it refers to. It changes nothing else and a new
    verdict keeps it. `right: null` with an empty note removes it.
  - **Settings.** `CAMERA_VERDICT` (default 1, 0 turns verdicts off),
    `CAMERA_VERDICT_URL` (default `http://vllm:8000/v1`),
    `CAMERA_VERDICT_TIMEOUT_S` (default 30) and `CAMERA_VERDICT_MODEL`
    (empty asks the server).
  - **Measured on 2026-12-25** on the 85 stored events (73 front, 12 back
    yard): 34 `none` by `nothing_moving`, 36 `none` by `vehicles_outside`,
    4 `none` and 11 `notable` by the model, no `concern`. All 85 took 47
    to 50 s. The 15 model answers took 1.4 to 4.9 s each (median 2.1 s,
    35 to 37 s together). Judged twice, no level changed and 12 of the 15
    sentences were word for word the same. During a run the chat model
    answered a one-word request in 0.35 to 0.57 s (0.35 to 0.40 s idle)
    and the assistant's own chat endpoint in 1.9 to 5.3 s (1.8 to 3.5 s
    idle). All 276 video and picture files stored before the work kept
    their SHA-256.
  - **A new recording** (`20261224-191621-front`, manual) was judged 3 s
    after its analysis without being asked. Its "person" is a still
    object at the picture's edge: one face detection in 226 frames made
    the analysis count it as moving. The message to the model says when
    a subject stayed in one place, so the sentence reads "did not move so
    may be an object". The level stays `notable`.
  - **Known weak points.** The front camera's two areas cover the lawn and
    the porch, so a person on the gravel or by the carport has no known
    position: the 03:21 walk with the name withheld is `notable`, not
    `concern`. A truck on the road behind "Driveway Entrance 1" was read
    as crossing onto the property (`20261224-132428-front`). The owner's
    car leaving alone is `notable` because nothing links it to the person
    recognised a minute earlier in another event. A person whose hood
    hides the face is "no usable face" in every back yard event. A
    verdict is only as good as its report: a still object that the
    analysis reads as a moving person is judged as a person.
  - **Unverified.** No stranger has been recorded, so "unknown person on
    the property at night is a concern" has not been seen on real video.
    No real event has a person inside a drawn property or door area.
- **Empty events.** When the first analysis of a new recording finishes on
  the GPU with no retry note, no face service error and no moving track,
  `clear/` and `play.mp4` are deleted. `event.json` and `thumb.jpg` stay,
  the state becomes `empty` and `freed_bytes` records the space. A track
  with a detected face counts as moving. Re-analysis never deletes, and an
  `empty` event cannot be re-analysed. `CAMERA_KEEP_EMPTY=1` keeps the
  video. Events recorded before this change keep theirs.
- **Naming a face.** Each saved view also keeps the measured head region as
  `faces/<file>.region.jpg` and its face `box`. "Who is this?" on the Events
  tab calls `POST /events/<id>/faces/<file>/enrol?person=<person id>`. The
  worker sends that region to `face-recognition`
  [`/api/track-faces/enrol`](../../docs/services/face-recognition/README.md#on-demand-identify),
  which must find the face again with its standard detector and pass the
  quality gates before adding it to the person's gallery as a
  `camera_event` picture. The event is then analysed again so the name can
  appear. A refusal returns the reason. `?check=true` without a person runs
  the checks and stores nothing. Events analysed before this was added
  need "Re-analyse" first. On the 03:21 night visit, the check accepted the
  best view of the track and refused the other two (not found again, low
  detector confidence). No picture has been enrolled this way yet.
- **Tracks.** A box cut by a tile edge loses to the whole object, and when one
  object earns two labels the longer track wins. Objects that never move
  are marked `static` and hidden by default, unless a face was found.
- **API on port 6020** (localhost on the host, `/api/camera-events/*`
  through the agent): `/health`, `/live.jpg`, `/events`, `/events/<id>`,
  `/events/<id>/video.mp4`, `POST /record?seconds=15`,
  `POST /events/<id>/analyse`, `POST /events/<id>/faces/<file>/enrol`,
  `DELETE /events/<id>`, `GET /cameras`, `GET /cameras/available`,
  `POST /cameras?device=<id>`, `DELETE /cameras/<id>`,
  `GET` and `PUT /cameras/<id>/zones`, `POST /cameras/<id>/retag`,
  `POST /events/<id>/retag`, `GET /retag`, `POST /events/<id>/verdict`,
  `POST /cameras/<id>/verdict`, `POST` and `GET /verdict`, `GET` and
  `PUT /notes`, `PUT /events/<id>/feedback`. `/live.jpg` and
  `/record` take `camera=<id>` and default to the first camera. `/health`
  has one row per camera under `cameras` and the Home Assistant link under
  `home_assistant`. Each `/events` row counts moving subjects as `tracks` and saved
  `faces` and says where the event is (`stored`: `local` or `share`). The Events tab hides `empty` events and analysed events with
  neither by default and shows how many it hid. The filter deletes nothing.
- **Code changes.** The package is bind-mounted. `docker compose restart camera`
  loads worker edits. Analysis edits apply to the next job. `zones.py` is
  used by both: restart the worker after changing it, or re-tagging and
  new analyses disagree. `verdict.py` runs only in the worker. A changed
  prompt makes every stored model verdict count as out of date, so
  `POST /verdict` judges them again.
- **Image.** The `gpu` build target adds `onnxruntime-gpu` with CUDA and cuDNN
  wheels (about 3.9 GB). `docker compose build camera` after a dependency change.
- **Modules.** `live.py` (capture, events, API) and `live_post.py` (analysis)
  sit on the reader and recorder (`ingest`, `ring`, `recording`, `recovery`,
  `decoder`, `unpack`, `remux`, `worker`, `video`, `encoding`), the Fluent
  detector and tracker (`cpu`, `detection`, `motion`, `load`, `tracking`,
  `association`, `domain`, `scenario`) and the settings models (`settings`,
  `settings_io`, `masking`, `face_views`). `subjects.py` joins tracks,
  `zones.py` holds the drawn shapes and tags subjects with them,
  `verdict.py` judges each event and `archive.py` moves events to the
  share.
- **Tests.** The image has no test runner dependency. The unit tests use
  `unittest` with generated video and no camera:
  `docker run --rm --network none --entrypoint python -v "$PWD/services/camera:/src:ro" -e PYTHONPATH=/src -w /src/tests --tmpfs /tmp havencore-camera:0.35.26-gpu -B -m unittest test_ingest test_load test_ring test_rtsp test_recovery test_settings test_archive test_sensors test_subjects test_zones test_verdict`.
  `test_subjects` joins hand-written track lists.
  `test_zones` checks the shapes, the geometry and the tags of hand-written paths.
  `test_verdict` checks the rules, the message for the model and the checks on
  its answer with hand-written reports and a stand-in model.
  `test_sensors` uses made-up registry rows and sensor states, with no Home Assistant.
  `test_archive` uses the container's `/dev/shm` as a stand-in mount point.
  `python3 -B -m unittest test_cam` in `scripts/` checks the login helper
  with a fake home directory.
- **Measured on 2026-12-24.** Idle, the worker used 57% of one core for
  the front camera with the Fluent detector, 13% without it, and 28% for
  three cameras. The three 60 s rings held 90, 68 and 31 MiB. In the 7
  cases where a sensor and the Fluent trigger fired on the same object,
  the sensor reached Home Assistant between 1.7 s before and 2.8 s after
  Fluent, and a change took 4 to 6 ms from Home Assistant to this host.
  Both Duo 2 Clear streams stutter at the source: about once a second the
  next frame is 0.3 to 1 s late. The frames are all there.
- **Storage.** Oldest local events are deleted past `CAMERA_MAX_GB`
  (default 50). With a share configured this is only the buffer for when the
  share is away.

## Share storage

[`archive.py`](haven_camera/archive.py) moves finished events to a network
share. It is off until `CAMERA_ARCHIVE` is set.

- **Setup.** Mount the share on the host (here `/mnt/cameras`, cifs, `soft`,
  writable by uid 1000). In `.env` set `CAMERA_ARCHIVE_PARENT` to the host
  folder that contains the mount point (`/mnt`) and `CAMERA_ARCHIVE` to the
  share's path in the container (`/archive/cameras`). Then
  `docker compose up -d camera`.
- **Why the parent.** Compose binds the parent at `/archive` with `rslave`
  propagation. A mount or unmount on the host then reaches the running
  container. A bind of the share itself would freeze whatever was there at
  container start. The worker starts and records whether or not the share
  is mounted. Everything else under the parent is visible to the container.
- **Local first.** Recording, `staging/` and the first analysis only use
  `volumes/camera/media`. Every 15 s the worker checks the share and moves
  events in a final state (`analysed`, `fluent_only`, `analysis_failed`,
  `empty`), oldest first and one at a time. An event that is recording,
  queued, under analysis or being deleted is left alone.
- **The move.** Copy to `<share>/events/.tmp-<id>/` with an fsync per file,
  compare every file size with the local event, check the copy is on the
  mounted filesystem, rename to `<share>/events/<id>/`, write the list row
  `volumes/camera/media/archived/<id>.json`, then delete the local folder.
  A move interrupted at any step is finished or redone on the next pass.
- **Mount check.** Before every pass and every share call the worker checks
  that `CAMERA_ARCHIVE` is a mount point (`os.path.ismount`). Folders on the
  share are created one level at a time, never with parents, so nothing can
  land in the plain folder under an unmounted share.
- **Hung share.** Share calls run in their own threads with a timeout (5 s
  for a request). After a timeout, or while unmounted, requests for archived
  events answer 503 at once until the next check passes. Capture, local
  events and `/events` do not touch the share. Archived rows come from the
  local `archived/` files and carry `available: false` while it is away. A
  stream that was already playing from a share that then hangs holds its
  thread until the mount's own `soft` timeout.
- **Same API.** Detail, video, Clear parts, faces, enrol, delete and
  re-analyse work on archived events. Re-analysis reads and writes the event
  on the share in place and stops after an hour.
- **Limits.** `CAMERA_ARCHIVE_MAX_GB` (default 1800) deletes the oldest
  archived events past it, by the sizes in the local rows. The rows are
  matched to the share's contents at start, when it returns and hourly.
- **`/health`.** `archive` holds `enabled`, `mounted`, `available`,
  `archiving`, `waiting` (finished events still local), `last_archived_at`,
  `last_event`, `last_error`, `local_gb`, `share_gb`, `share_events` and
  `share_free_gb`. The Events tab shows one line from it.
- **Measured on 2026-12-24.** 56 events (2.35 GB) moved to the share in
  about 40 s and every file matched its SHA-256 from before the move. With
  a stand-in share unmounted the worker started healthy, recorded and
  analysed events locally and wrote nothing under the mount point. They
  were archived within 20 s of the mount returning, without a restart.
  Deleting an archived event and a hung (not unmounted) share were only
  exercised in the unit tests.
