# HavenCore camera service

## Live worker

`docker compose up -d camera` runs [`haven_camera.live`](haven_camera/live.py)
against every configured camera. It is the only camera code in this package. The
earlier shadow, pilot and Coral work was removed in 0.35.25 and is in git history.

- **Cameras.** The list is `volumes/camera/media/cameras.json`, written by
  the worker. The first start lists the camera saved by `scripts/cam` as
  `front`. Add or remove others on the dashboard (Cameras → Settings →
  "Watched cameras") or with `POST /cameras?device=<id>` and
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
  `thumbs/*.jpg` (the [small pictures](#small-pictures)),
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
  - **Standing still.** A person track that never moved is scenery
    unless its faces prove a person: at least 3 face detections the face
    service was sure of (not `low_detector_confidence`), first to last
    at least 1000 ms apart (`FACE_PROOF_MIN`, `FACE_PROOF_SPAN_MS`). Each
    person track records `face_sure` and `face_span_ms`. A track kept
    this way is no longer `static` and gets `standing: true`. One stray
    face no longer makes a still object a person: the object in
    `20261224-191621-front` had one weak face in 226 frames, the real
    people who stood still had 20 in 193 frames and 51 in 69.
  - **Counts.** `clear_labels`, and `tracks` and `names` in `/events`
    rows, count subjects. Events analysed before 2026-12-25 have no
    `subjects` and count tracks until they are re-analysed.
  - **Not done.** Nothing is joined across cameras. Events are never
    merged. A subject that carries on into the next event of the same
    camera is linked, see "What came just before".
- **Property lines and zones.** [`zones.py`](haven_camera/zones.py) holds
  the shapes the owner draws on a camera's picture and tags each event
  with them. It marks and counts. It never hides, masks or deletes video.
  - **Shapes.** Areas are polygons (3 to 40 points) with a name and a
    kind: `property`, `street`, `driveway`, `door`, `other` or `ignore`.
    Lines have 2 to 20 points, a name, a `kind` and an `inside` (`left`
    or `right` of the walk from the first point to the last, as seen in
    the picture).
    Points are relative to the picture (0..1), so one shape fits Clear,
    the playback copy and the live picture. At most 24 areas and 12 lines
    a camera, names up to 40 characters.
  - **Line kinds** (2026-12-26). A line says what lies on its inside,
    and `onto` always means a step that ends there:

    | `kind` | Draw it | The inside is | `onto` (tag) | `off` (tag) |
    |---|---|---|---|---|
    | `boundary` | along the edge of the property | the property | "crossed onto the property over NAME" (`crossed_onto`) | "left the property over NAME" (`crossed_off`) |
    | `doorway` | in front of a door of the house, a step out from it | the house | "went into the house through NAME" (`went_in`) | "came out of the house through NAME" (`came_out`) |
    | `passage` | where a way from another part of the property (a side gate, the corner of the house) reaches the picture | this camera's view | "came into view from NAME" (`came_into_view`) | "went out of view towards NAME" (`went_out_of_view`) |

    A line without a kind is a boundary, which is every line drawn
    before, and an unknown kind is refused with 422. `zones.json` gains
    the key on the next save, and a file without it reads as before. An
    event's stored crossing has `kind` only when it is not a boundary, so
    events on a camera with boundary lines only are stored as before.
    The table is `zones.CROSSED`. A doorway crossing that is the first
    one of a path, goes `off`, was seen (not inferred) and whose path
    begins behind the line (on its inside, no further from it than the
    line is long) also has `began_inside: true`: the person came from
    inside the house. The dashboard calls a passage "Way in from
    elsewhere".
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
    `crossings` (line, `t`, `direction` `onto` or `off`, and `kind` for
    a doorway or passage line), `tags` and a
    `summary` in plain words, such as "on the street until 0:25, crossed
    onto the property at 0:25" or "came out of the house through “Front
    door” at 0:04". Summary times are playback times. Where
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
    `crossed_off`, `went_in`, `came_out`, `came_into_view`,
    `went_out_of_view`, `on_street`, `in_other`, `outside`) and
    `ignored`. The list's `tag` filter and counts take the four new tags,
    and the "On the property" group includes them.
  - **Measured on 2026-12-25** with test shapes on the real cameras, all
    since deleted: 72 front events on the share re-tagged in 5.8 s and 10
    back yard events in 0.9 s. All 276 video and picture files kept their
    SHA-256. Re-analysing `20261224-154018-backyard_left_cam` gave the
    same tags as re-tagging it (51 subjects, 58 tracks). The summaries of
    six real events matched the frames. A share going away during a
    re-tag is only covered by a unit test.
- **One species per animal.** [`species.py`](haven_camera/species.py)
  gives every animal subject one `species` over all its tracks. The
  tracks keep their own labels.
  - **Votes.** Each track keeps the detector's votes as `types`:
    `{kind: [detections, summed score]}`. A subject's votes are the sums
    over its tracks. Kinds that are unlikely at a house (`UNLIKELY`:
    bear, horse, sheep, cow, elephant, zebra, giraffe) count half
    (`UNLIKELY_WEIGHT`).
  - **Detector alone.** Cat, dog and bird are settled by the detector
    with at least 0.75 of the weighted votes over at least 5 detections:
    `sure` is `high` from 0.9 over 15 detections, else `medium`. An
    unlikely kind is never settled by the detector alone. Nothing is
    ruled impossible: an unlikely kind is named when the detector's
    majority and the model both say it.
  - **Model.** When the votes cannot settle a moving, not ignored animal,
    the worker asks the chat model once per subject, at most 3 subjects
    per event (`SPECIES_MAX`), with one close crop cut from the stored
    video at the subject's best moment. The answer must be one word from
    a fixed list (`ANSWERS`: the house, yard and unlikely kinds, `other`,
    `none`, `unclear`) or it is discarded. `other` and `unclear` leave
    the detector's guess at `low`. `none` names nothing. An answer that
    disagrees with a detector leaning to a house animal is stored with
    `sure: low`. A stored answer is kept while the votes are unchanged.
  - **Stored** on the subject as `species`: `name` (or null), `sure`
    (`high`, `medium`, `low`), `source` (`detector`, `model`,
    `detector+model`), `votes`, `samples`, `detector` (the leading
    kind), `share` and, when the model was asked, `model` with `t`,
    `by`, `answer` or `error`, `from` (`clear` or `play`), `ms` and `at`.
  - **When.** The detector's part runs at analysis. The model is asked
    at the start of each verdict (`name_animals` in `judge_event`), under
    the same lock as the verdict questions, so the chat model gets one
    camera question at a time. Measured: 1.2 to 3.5 s per question. A
    failed question is asked again with the next verdict.
- **What came just before.** [`context.py`](haven_camera/context.py)
  places each event among its neighbours before it is judged. It works
  on a compact summary of each event (`context.brief`), so no video is
  read. Archived events keep that summary as `context` in their list
  row (`media/archived/<id>.json`) and the share is not touched. Local
  events are summarised from their own reports. `/events` does not
  return `context`.
  - **Recently.** Each verdict message has a "Recently" section: the
    events on any camera that ended in the 10 minutes before this one
    began (`RECENT_S`), at most 4 (`MAX_RECENT`), with unidentified
    people and vehicles that came onto or left the property. It is by
    time only and never says that a subject here is the same as one
    there.
  - **Who was recognised there** is told for a vehicle only
    (`context.told`). A person recognised in another event, or probably
    somebody by links there, says nothing about who a person here is.
    Such people are listed only when the event has a described vehicle,
    which has no identity of its own, and only from the same camera. An
    event with a person nothing explains (see "A none for a person"
    below) is never told about them, also when it has a vehicle. Its
    message and its fingerprint are then the same with or without that
    recognition. The 4 rows are counted after the untold ones are
    dropped.
  - **Before only, on purpose.** A verdict is made when the event ends
    and must not change later because of unrelated later events. The one
    exception is links.
  - **Links.** A person or animal subject that starts where a subject of
    the previous event on the same camera ended is linked: at most 120 s
    between them (`LINK_GAP_S`), at most one body length of empty space
    (`LINK_REACH`), colours alike by at least 0.65 (`LINK_LOOK`) and a
    strength of at least 0.5 (`LINK_MIN`). In infrared there is no
    colour, so only a gap of up to 8 s is linked. Both subjects
    recognised as the same person need no colour. The link is stored on
    both events, as `continues_from` on the later subject and
    `continues_in` on the earlier one: `event`, `subject`, `strength`,
    `gap_ms`, `distance`, `evidence`, `why` and the other subject's
    `who` and `name`. The events stay two events. When a later event
    creates a link, the earlier event is patched and its verdict is
    queued again.
  - **Never linked:** subjects recognised as different people, animals
    of different settled species, and two rivals that fit about equally
    well (within 0.15). No link is preferred over a wrong one.
  - **Carried identity.** A person subject with no name of its own that
    reaches a recognised person over links (up to 8, `MAX_HOPS`, earlier
    or later) gets `carried`: `event`, `subject`, `name`, `hops`,
    `direction` (`earlier` or `later`), `strength` (the weakest link)
    and `at`. The model is told "probably the same person as ..., not a
    recognition in this event". The subject's own `name` and face fields
    are never written. Two different names reached carry neither. A
    name that was only reached past a subject whose usable face matched
    nobody gets `unknown_between: true`. When another way without such
    a face reaches the same name, that way is carried.
  - **Earlier visits.** Separate earlier visits by an unidentified
    person on the same camera in the last hour (`VISITS_S`) are counted,
    one per chain of linked subjects. With two or more the prompt raises
    the level by one. Raising is by time alone and needs no link. A
    chain that reaches a recognised person counts as that person's, also
    when another subject in it has a face that matched nobody.
  - **Not done.** Appearance is never compared across cameras.
- **Is this a concern.** [`verdict.py`](haven_camera/verdict.py) gives
  every finished event a verdict after analysis and tagging. It is stored
  and shown. The worker notifies nobody and Home Assistant is not
  touched. The agent reads the stored level for its
  [notifications](#notifications), which are off until the owner turns
  them on.
  - **Stored** as `verdict` in `event.json`: `level` (`none`, `notable`,
    `concern`, or null for "no verdict"), `reason` (one plain sentence,
    letters, digits and simple punctuation only), `by` (`rule:<name>` or
    `model:<model id>`), `at`, `facts` (camera, local `time`, `dark`,
    whether the camera has `zones` and their revision, how many subjects
    moved, the deciding `subject` and per subject its kind, `who`, start,
    seconds, `stayed_put`, `species`, `carried`, links `earlier` and
    `later`, areas and crossings, plus `unexplained` (the ids of the
    people nothing explains), `recent` (the recent events the model was
    told about), `recent_names` (whether people recognised in them were
    told) and `visits`), `basis` (a fingerprint of the facts, notes and
    prompt), `notes_revision`, `ms`, `retried` (why a first answer was
    refused) and, with no level, `error`. After a second look also
    `text`, `picture` and `stands`, see "Pictures second".
    Each `/events` row carries `level`, `reason`, `by`, `at` and `error`,
    and `pictures: true` with `seen` when the picture verdict stands.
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
    with inferred ones marked, and joins with the weakest strength. An
    animal is given with its species and how sure that is, or "species
    not settled". Links to the neighbouring events and a carried name
    follow per subject. A person who is not recognised and carries no
    name gets "No link to a recognised person." A carried person whose
    own usable face matched nobody, or whose name came past such a face,
    gets a sentence saying that the face and the link disagree. Then the
    "Recently" section and the earlier visits. Then
    the household notes. Vehicles that touched nothing are only counted.
    Still objects are counted, not described. A subject in none of the
    drawn areas is described as "position not known", never as off the
    property, and a camera with no shapes gets no positions at all.
  - **The answer** must be `{"level", "subject", "reason"}`. It is asked
    for with a JSON schema and an example and checked here, because this
    vLLM build does not enforce the schema. A bad answer is asked for
    once more with the reason it was refused. A reason that names a
    position on a camera with no shapes is refused. Temperature 0, seed 0.
  - **A none for a person** must rest on who that person is, never on
    somebody recognised in another event. This was the owner's decision
    on 2026-12-25, after `20261224-155546-backyard_left_cam`: a usable
    face that matched nobody had been judged `none` only because the
    owner was recognised on that camera 271 s earlier, with no link
    between the two.
    - **Unexplained** (`verdict.unexplained`, stored as
      `facts.unexplained`): a person who is not recognised by face in
      this event, has no carried name or one that a face contradicts,
      and did not stay in drawn street areas only. A person the face
      service could not check counts as not recognised.
    - **The check** (`verdict.hold`): while the event has such a person,
      an answer of `none` is refused and asked for once more, as any
      bad answer is. A second refusal stores "no verdict". Raising and
      keeping a level are never refused.
    - **Out of the house** (2026-12-26, `verdict.from_house`). A person
      whose first crossing is `came_out` with `began_inside` is not
      unexplained: the facts say "Came from inside the house: this
      person was first seen right behind NAME and came out through it",
      and a `none` is accepted with no note, by day and by night. It
      does not hold when that person then stayed more than 60 s
      (`LONG_STAY_S`) at a door area they were not at when they came
      out. The facts then say so and the person is unexplained again.
      Pictures that disagree still raise the level in the second look.
      Going into the house excuses nobody: the person came from outside
      and is judged as any other, and is told plainly "went into the
      house through NAME". A passage line excuses nobody either and is
      never worded as coming onto the property. A boundary line is as
      serious as before.
    - **What the model is told about kinds.** Only on a camera that has
      a doorway or passage line: the message lists the camera's lines by
      kind, and the system prompt gains three short points on what each
      kind means. On a camera with boundary lines only, the system
      prompt, the message and so the `basis` are byte for byte what they
      were, `VERSION` stays 3 and no stored verdict goes stale.
      `test_verdict` pins that with digests made by the code from before.
      `verdict.wording()` returns every sentence a kind can put into a
      verdict. `GET /cameras/<id>/zones` serves it as `words`, and
      `tests/wording.json` pins it for the dashboard's tests.
    - **Two things get a none through:** household notes for that
      camera, when the reason says that the household notes say so (a
      reason that says they do not apply does not count), and, in the
      second look, pictures in which the red box holds no person
      (`picture.shows` is `animal`, `vehicle` or `object`).
    - **A link against a face.** A carried name lowers a person with no
      usable face, normally to `none`, as before. When the person's own
      usable face matched nobody, or the name was only reached past such
      a face (`unknown_between`), the link lowers the level by one at
      most and never to `none`. The owner's own face read as unknown
      while linked would therefore be `notable`, unless a household note
      covers it. The other choice would let a stranger who steps into
      the spot a household member just left be `none` against a usable
      face that matched nobody. No stored event has this case: all 5
      linked back yard subjects of 2026-12-24 had no usable face, and
      the 2 unknown faces there were not linked.
    - **Vehicles** have no identity of their own, so time alone can
      still explain one: a vehicle that leaves or arrives on a camera
      where an enrolled person was recognised in the 10 minutes before
      is `none` (`20261224-082526-front`). This is not told when the
      event also has an unexplained person.
    - **Same event.** An unexplained person in the same event as a
      recognised one also keeps the event at `notable` or above.
  - **No verdict.** A bad or missing answer, a time-out or a model that
    is away stores `level: null` with the reason in `error` and changes
    nothing else in the report. A good verdict from the same facts is
    kept instead of being replaced by "no verdict".
  - **Light.** `dark` is true when the person and animal tracks were
    grey (infrared), else from the event's thumbnail, else unknown.
  - **Pictures second.** The first verdict is text only. Only when it
    is `notable` or `concern` (`SECOND_LOOK`) does the model get a second
    look: one wide frame with the subject in a red box and one close
    crop, cut at the subject's best moment from the stored Clear video,
    else from `play.mp4` ([`pictures.py`](haven_camera/pictures.py)). The
    video is only read. The model gets the same facts and the text
    verdict. It confirms or changes the level and adds one sentence on
    what it sees (`seen`). The prompt (`PICTURE_SYSTEM`) forbids
    identifying people from the pictures. It also answers what the red
    box holds (`shows`: `person`, `animal`, `vehicle`, `object` or
    `unclear`). Pictures do not say who a person is: they make an
    unexplained person `none` only by showing no person (the animal read
    as a person in `20261224-223118-backyard_right_camera`), or when the
    household notes say that what they show is normal.
    - **Stored:** `verdict.text` (the text verdict's `level`, `reason`,
      `ms`), `verdict.picture` (`subject`, `t`, `from`, `cut_ms`,
      `level`, `reason`, `seen`, `shows`, `ms`, `retried`, or `error`
      and `retry`) and `verdict.stands` (`picture` or `text`). `level`
      and `reason` of the verdict are those of the one that stands.
    - **Which stands.** The picture verdict, unless no picture could be
      cut or the model gave no usable answer. Then the text verdict
      stands. A `none` that the check above refuses twice is such an
      answer. After a time-out or a model that was away (`retry: true`)
      the second look is tried again the next time the event is judged.
    - **Cost** on real events: 1.0 to 2.0 s to cut the pictures and 6 to
      12 s of model time, about 10 to 18 s per looked-at event against
      2 to 5 s for a text verdict. A forced run over 86 events took 75 s
      (15 by the model, 1 with pictures). The assistant's chat stayed at
      2.3 to 5.7 s per request meanwhile.
  - **Household notes.** Plain text on what is normal here, for every
    camera and optionally per camera, at most 1000 characters each, in
    `volumes/camera/media/notes.json` with a `revision`. Edit them on the
    dashboard (Cameras → Settings → "Household notes") or with `PUT /notes`. They start empty
    and the file does not exist until the first save. Notes outweigh the
    built-in levels: with "Nobody is expected between 23:00 and 05:00"
    the 03:21 walk became `concern` even for the recognised person, so
    write "nobody except us" if that is what is meant. Besides pictures
    that show no person, notes are the only way to make an unexplained
    person `none`: the back yard note about walking the cat keeps
    `20261224-155759-backyard_left_cam` (unknown face, cats in view) at
    `none`. The prompt asks the model to say in the reason when the
    notes decide the level.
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
    `{"right": true|false|null, "note": "...", "should": level}` stores
    `feedback` on the event with the level it refers to. The stored
    verdict is not changed and a new verdict keeps the answer. `right:
    null` with an empty note removes it. `should` is the first of the
    owner's corrections, below.
  - **Settings.** `CAMERA_VERDICT` (default 1, 0 turns verdicts off),
    `CAMERA_VERDICT_URL` (default `http://vllm:8000/v1`),
    `CAMERA_VERDICT_TIMEOUT_S` (default 30), `CAMERA_VERDICT_MODEL`
    (empty asks the server), `CAMERA_VERDICT_PICTURES` (default 1, 0
    keeps verdicts to text) and `CAMERA_VERDICT_PICTURE_TIMEOUT_S`
    (default 45, the longest wait for the second look). `compose.yaml`
    passes them to the camera service. After changing one, run
    `docker compose up -d --no-deps camera`. `/health` reports
    `verdict.pictures`.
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
  - **Measured after the rule for people** (2026-12-25, 88 stored
    events: 71 by rule, 17 by the model). One level changed:
    `20261224-155546-backyard_left_cam` went from `none` back to
    `notable`, and its pictures show a person and no cat. The car that
    left at 08:25 and the five linked back yard events stayed `none`.
    14 other sentences were reworded at the same level. Judged four
    times through the worker, no level differed between runs, no answer
    was refused and 14 or 15 of the 17 sentences were word for word the
    same from one run to the next. A forced run took 77 s. The first
    run after the change took 112 to 116 s: every stored verdict was out
    of date, and five linked events were judged a second time from the
    worker's own queue. Four events get a second look, two more than
    before: the 15:55 event, and the parked car in damaged video at
    14:47, whose text verdict became `notable` like the one at 12:08
    before the pictures make both `none`. Only `verdict` changed in the
    88 reports. The 283 video, thumbnail and face files kept their size
    and time, and the notes and zones files their content.
  - **Dry runs for that rule,** nothing stored. The 03:21 walk and the
    08:29 visit with the recognised name withheld, as an unknown face
    and as no usable face, each alone, with its real context, and with
    a recognised person put into "Recently" 4 minutes before with no
    link: all 16 were `notable`, and the model read word for word the
    same message with and without that person. Before the rule, 5 of
    the 8 runs with that person were `none`. With two earlier visits
    added, the 15:55 event and the 03:21 walk rose to `concern`. Real
    linked back yard events with the face result changed to unknown
    were `notable` without a cat and `none` with one, by the household
    notes. With an unknown face between a subject and the recognised
    person the level was `notable`, and `none` with clean links. Asked
    the second question that follows a refused `none`, the model
    answered `notable` in 6 of 6 cases and did not use the notes or
    `shows` to get past the check.
  - **A new recording** (`20261224-191621-front`, manual) was judged 3 s
    after its analysis without being asked. Its "person" is a still
    object at the picture's edge: one face detection in 226 frames made
    the analysis count it as moving. The message to the model says when
    a subject stayed in one place, so the sentence reads "did not move so
    may be an object". The level stays `notable`. Since the face proof
    rule ("Standing still" above) a new analysis leaves such an object
    `static`.
  - **Known weak points.** The front camera's two areas cover the lawn and
    the porch, so a person on the gravel or by the carport has no known
    position: the 03:21 walk with the name withheld is `notable`, not
    `concern`. A truck on the road behind "Driveway Entrance 1" was read
    as crossing onto the property (`20261224-132428-front`). The owner's
    car leaving alone was `notable` because nothing linked it to the
    person recognised a minute earlier in another event. "Recently" now
    tells the model about that person, for a vehicle only and only
    looking back: a vehicle that arrives before its driver is recognised
    in a later event is not explained by that recognition. A person whose hood
    hides the face is "no usable face" in every back yard event. A
    verdict is only as good as its report: a still object that the
    analysis reads as a moving person is judged as a person.
    An unexplained person keeps an event at `notable` whatever else is
    in it: a guest beside a recognised person, or one person whom the
    analysis split into a recognised and an unrecognised subject. While
    the face service is away nobody is recognised, so every person
    without a link is unexplained. The
    notes exception rests on the model's word: the check reads only that
    the reason says the household notes say so. `shows` is the model's
    reading of two pictures. The Events tab shows a carried name without
    saying that a face disagrees with it.
  - **Unverified.** No stranger has been recorded, so "unknown person on
    the property at night is a concern" has not been seen on real video.
    No real event has a person inside a drawn property or door area.
    No real event has a linked person whose own usable face matched
    nobody, and no answer was refused on a real event: unit tests and
    dry runs cover both.
- <a id="small-pictures"></a>**Small pictures.**
  [`thumbs.py`](haven_camera/thumbs.py) keeps four small JPEGs per event
  in `thumbs/` in the event's folder, so they move to the share with it:
  `subject-1.jpg` (320×180) and `subject-2.jpg` (640×360), a 16:9 crop
  around the subject that matters, and `wide-1.jpg` (480 wide) and
  `wide-2.jpg` (960 wide), the whole view in the camera's own shape.
  `thumb.jpg`, the first Fluent picture, is never changed: the infrared
  check reads it. Video is only read.
  - **Which subject** (`thumbs.choose`). The one the verdict rests on
    (`verdict.facts.subject`, or the subject of a second look that
    stands). Else the most significant moving subject: one outside
    ignore areas before one inside, a person before an animal before a
    vehicle, one whose centre went at least half its own length (`WENT`)
    before one that only shifted on its spot, then the largest sum of
    box sizes over its path, which is long in view and large. Still
    objects are never shown. `why` records `verdict` or `largest`.
  - **Which moment** (`thumbs.moment`). For a person with saved face
    views: the time of the best one (face score, less when the border
    cuts the body), with the body's box between the two tracked boxes
    around it. A subject lists the views of its pooled vote. Else the
    tracked box with the highest detector score × size × whole × slow:
    a box at the left, right or top border counts half (`CUT_SIDE`),
    one at the bottom 0.85 (`CUT_BOTTOM`), and speed in body lengths a
    second divides by `1 + 0.25 × speed`. `moment` records `face` or
    `largest`. No extra frame is decoded to choose.
  - **The crop** (`thumbs.window`). 16:9, as high as 2.0 times the
    subject (`ROOM_HIGH`) or wide enough for 1.6 times its width
    (`ROOM_WIDE`), at least a quarter of the picture's height (`LEAST`)
    so a far subject keeps its surroundings, at most the whole height.
    It is centred on the subject and slides inwards at a border, so
    there is never a bar and the subject sits off centre there. A
    subject too large for any 16:9 crop is centred and cut. `box` is the
    subject inside the crop and `wide_box` inside the wide picture, both
    0 to 1, for a page that draws the box. Nothing is drawn into the
    pictures.
  - **The frame** comes from the stored Clear file at that moment, else
    from `play.mp4` (`pictures.frame`). The wide pictures are the same
    frame, smaller. An event with nothing moving, or with no video left
    (`empty`, `fluent_only`, `analysis_failed`), has only the wide
    pictures, made from `thumb.jpg`. When a subject is wanted and no
    frame can be cut, the wide pictures are made from `thumb.jpg`,
    `error` says so and the next refresh tries again.
  - **When.** The wide pictures are made when an event opens, from its
    first picture. The analysis makes the subject pictures as its last
    step. After every verdict the worker checks them against the
    verdict's subject (`picture_event`) and makes them again only when
    the report asks for other pictures: another subject after a new
    verdict, a re-tag or a re-analysis, or a changed `VERSION` of the
    drawing. Pictures that come out the same are not rewritten.
  - **Stored** as `thumbs` in `event.json`: `v` (16 hex characters from
    the pictures' bytes, so it changes exactly when a picture does),
    `made`, `basis` (the fingerprint of the choice), `shows` (`subject`
    or `wide`), `subject`, `label`, `why`, `moment`, `t`, `from`
    (`clear`, `play` or `thumb`), `crop`, `box`, `wide_box`, `sizes`
    (`{kind: {size: [width, height, bytes]}}`), `ms` and `at`. Each
    `/events` row carries `thumbs` with `v`, `shows`, `wide` (the wide
    picture's pixels at size 1) and, for a subject, `subject`, `label`,
    `why`, `box` and `wide_box`.
  - **Serving.** `GET /events/<id>/thumb.jpg?kind=subject|wide&size=1|2`
    with an `ETag` of `"<v>-<kind's first letter><size>"`. A matching
    `If-None-Match` gets 304, for an archived event without touching the
    share. With `&v=<thumbs.v>` the answer is
    `Cache-Control: private, max-age=31536000, immutable`, else
    `private, no-cache`. An event with no subject picture answers
    `kind=subject` with its wide one. Without `kind`, or before the
    small pictures exist, the first picture is sent, also with an ETag.
  - **Backfill.** `POST /thumbs` (optionally `?camera=<id>`,
    `?force=true`) goes through the stored events in the background, one
    at a time, because every change to an event takes the worker's one
    event lock and one 8K frame already uses several cores. `GET /thumbs`
    and `thumbs` in `/health` report `running`, `total`, `done`,
    `seconds` and a count per result: `made`, `unchanged`, `no_picture`
    (no video and no first picture), `busy`, `unavailable` (on a share
    that is away: left for the next run), `missing`, `failed`. An event
    that already has the pictures its report asks for is `unchanged`, so
    the job can be run again at any time. `POST /events/<id>/thumbs`
    does one event.
  - **Measured on 2026-12-25** on the 88 stored events (76 front at
    7680×2160, 12 back yard at 4608×1728), all on the share. 52 have a
    subject picture: 38 a vehicle, 12 a person (6 at a face view), 2 an
    animal. 12 show the verdict's subject, 40 the most significant one.
    36 have the wide pictures only. Bytes, least / median / most:
    `subject-1` 6,087 / 13,709 / 19,715, `subject-2` 14,913 / 42,330 /
    62,836, `wide-1` 12,788 / 13,974 / 22,794, `wide-2` 34,177 / 38,841 /
    75,397. `thumb.jpg` is 107,624 / 116,908 / 321,881. A list of all 88
    rows loads 1.21 MB at size 1 and 3.41 MB at size 2 instead of
    13.05 MB. The four pictures of all events take 7.94 MB on the share.
    Making them took 0.87 to 1.90 s for an event with a subject (median
    1.55 s, nearly all of it decoding one frame from the last key frame
    of the Clear file) and 0.07 to 0.11 s for one without. The whole
    backfill took 89.6 s, a second run 5.9 s with every event
    `unchanged` and no file written. All 167 video files had the same
    SHA-256 before and after. The analysis of `20261224-082442-front`
    (56 s of 8K) took 111.6 and 107.8 s without the pictures and 107.1
    and 107.3 s with them, of which the pictures were 1.4 s: the cost is
    below the difference between two runs.
  - **Known weak points.**
    - A damaged recording gives a damaged picture, because the frame
      comes from the stored video: `20261224-120814-front`,
      `20261224-121928-front` and `20261224-144707-front`. In
      `121928` the "vehicle" is the damaged patch itself.
    - A vehicle on the street at night is its headlights and a dark
      shape at the top border. The crop is right and the picture says
      little.
    - A far, dark subject stays dark: nothing is brightened.
      `20261224-223118-backyard_right_camera` is hard to read at row
      size.
    - The moment is chosen from the tracked boxes and the saved face
      views, not from the pixels. Sharpness is only guessed from speed.
    - A subject at the top right of the picture has the camera's clock
      in its crop.
    - A subject larger than any 16:9 crop of the picture (a car parked
      right under the camera) is cut at the sides.
    - The wide pictures of an 8:3 or 32:9 camera do not fill a 16:9
      list slot. A page has to cut the middle out (`object-fit: cover`)
      or show bars.
- <a id="corrections"></a>**The owner's corrections.**
  [`corrections.py`](haven_camera/corrections.py). Three things can be
  corrected on a stored event. `/health` lists them as `corrections`
  (`should`, `identity`, `species`), with `animals`, what an animal can
  be said to be. No face is enrolled and the face
  service is never asked: "Who is this?" is the way to teach recognition.
  - **`should`: what the verdict should have been.** With `"right":
    false`, `PUT /events/<id>/feedback` takes `"should"`: `none`,
    `notable` or `concern`. It is stored in `feedback` with `about`, a
    small copy of what that verdict rested on (camera, time, light, its
    sentence, and the deciding subject's kind, who, species, areas,
    crossings and seconds). The stored `verdict` stays the model's or the
    rule's. Every reader of the event gets the owner's level instead:
    the list row's `verdict` has `level` (the owner's), `owner: true`
    and `model` (the level the verdict gave), `GET /events/<id>` answers
    the same three in its `verdict`, and counts, filters and the paired
    phone routes go by that `level`. "Judge again" writes a new verdict
    beside the answer and never changes it. The `right` job over many
    events skips an event with `should` (`corrected`).
  - **`identity`: who a person is.** `POST
    /events/<id>/subjects/<sid>/identity` with `{"confirm": true}` ("yes,
    this is NAME") or `{"name": null}` ("not NAME") is about the name
    the person shows: recognised by face, or carried over a link. Any
    other name is refused: naming a face is "Who is this?". "Not NAME"
    makes a recognised person unknown (`face_result` `unknown_person`,
    no `name`), removes a carried name, and the name is then carried
    neither to this subject nor past it to the events it is linked with
    (`context.brief` lists it as `not`; the links themselves stay).
    "Yes" on a carried name makes it the person's own (`name`,
    `face_result` `recognised`, no `confidence`), and from there it is
    carried on like a face match.
  - **`species`: what an animal is.** `PUT
    /events/<id>/subjects/<sid>/species` with `{"wrong": true}` ("not a
    cat") and, when the owner knows, `"species"`: one of `animals`, or
    `"none"` for not an animal. A named species is stored with `source`
    `owner` and is never asked of the model or changed by the detector's
    votes again. Without one the species is unsettled and `not` keeps
    what it is not. "Not an animal" makes the subject's `label`
    `object`: it leaves the animals in `clear_labels`, `kinds` and every
    count, and an event whose only moving things are such objects is
    `none` by `rule:owner_not_an_animal`. An object is under none of the
    three kinds (`has=` never finds it), yet it did move: the event is not
    one of `still=1`, and as a corrected event it is not a quiet one.
  - **The report says what the owner said.** A correction is written
    into the subject's own fields, so the verdict, the links, the list
    rows and counts, the small pictures and the phone routes need to
    know nothing about corrections. What the analysis had found is kept
    under the subject's `corrected.<what>.was` and comes back with
    `DELETE` on the same address ("Remove my correction"). The event's
    `corrections` list is the record: one entry per corrected subject
    with what was said, when, and an `anchor` (the subject's kind, its
    time in view and six of its boxes).
  - **After a new analysis** (also the one that follows "Who is this?")
    `live_post` calls `corrections.apply`, which finds each correction's
    subject again by its anchor: the same kind, in view for mostly the
    same time (overlap at least `ATTACH_TIME`, 0.5 of the whole span)
    and in the same place (mean overlap of the boxes nearest in time at
    least `ATTACH_PLACE`, 0.3). A correction that fits no subject, or two
    within `ATTACH_MARGIN` (0.1) of each other, stays in `corrections`
    with `unattached: true`. It changes nothing while it is unattached,
    is tried again after every analysis, can be removed by the subject
    id it had, and is never dropped. A re-tag keeps the subjects, so it
    keeps the corrections.
  - **A new verdict follows** an identity or species correction and its
    removal, because who somebody is and what an animal is are facts a
    verdict rests on, unless the owner has said `should` on that event.
    The events it is linked with are judged again either way, so what
    they carry is settled.
  - **In use.** A correction is refused with 409 and the reason while
    the event is being recorded, waits for or is under analysis, or is
    being moved to the share or to Recently deleted. The thread that
    writes a correction holds the same claim as a move to or from
    Recently deleted (`Trash.claim`), so the two can never meet in one
    folder. A deleted event answers 404 like every route. On a share
    that is away the answer is 503 and nothing is written.
  - **Where it is kept.** In `event.json`, so it moves with the event to
    the share, into Recently deleted and back. A list row has
    `corrected`: `what` (the words above that apply), `unattached` (how
    many, when any) and `lesson` (what later verdicts hear).
    `corrected=1` filters the list to "Corrected by you", and
    `/events/counts` has `corrected`, what that choice would show. A
    corrected event is never one of the quiet ones.
  - **Later verdicts hear the owner's `should` answers.** Nothing is
    trained. When the model is asked about an event, the message gets a
    section "The owner has corrected similar events" before the
    household notes: at most `MAX_LESSONS` (3) lines, each at most
    `MAX_LESSON_LINE` (420) characters with the note cut to 160 and the
    old sentence to 140, between two fixed sentences. A line says when,
    on which camera, the light, what was seen and where, what the
    verdict was, what the owner said it should have been, whether that
    raised or lowered the level, and the owner's note.
    `corrections.similar` chooses them: only from other events, at most
    `LESSON_DAYS` (90) days away, only where the corrected subject's
    kind moved here too, a person of the same sort (known by face, the
    owner's word or a sure link, or not identified), an animal of the
    same species where both are settled, and in the same light where
    both are known. This camera's come first, then the newest. The
    model is told to use one only for an event that matches it, to move
    the level the way the owner did (at least the owner's level after a
    raise, at most it after a lowering), that a correction never says
    who a person is, and that the household notes outweigh it. The check
    on a `none` for an unexplained person (`hold`) is unchanged: a
    correction never makes such a person `none`, only the household
    notes do. A verdict lists what it was told under `corrections`
    (`event`, `should`).
    - **Unchanged without one.** With no fitting correction the message
      is byte for byte the one from before, and the system prompt is
      untouched. Corrections are no part of `basis`, so a new one never
      makes stored verdicts out of date: it is heard by the next verdict
      that is made anyway, or by "Judge again".
    - **Rules come first** as before: an event a rule decides is never
      shown to the model, so no correction reaches it.
    - **Only `should` is told.** An identity or species correction
      changes its own event's facts and nothing else.
  - **Dry run.** `POST /events/<id>/verdict?dry=true` answers with the
    verdict the event would get now (`verdict`), the stored one
    (`stored`) and the correction lines the model read (`told`), and
    stores nothing: no species is asked for, no link is rewritten, no
    picture is cut. `&lessons=false` leaves the corrections out, to see
    what they change.
  - **Dry runs on real reports, 2026-12-26,** on copies in memory with a
    correction that was only pretended, ten text questions, nothing
    stored. A no-concern verdict for a person with no usable face in a
    back yard, pretended to be `notable`: another such person there
    stayed `none` where the household notes say that a person with a
    cat is normal; an event with only a vehicle on another camera got
    no line and the same message as without; a concern for a person
    alone stayed `concern`. A first run of that last one had come out
    `notable`, pulled down by a correction that had raised a level: the
    lines now say which way the owner moved it. A vehicle in the
    carport, pretended to be `notable`: a like event was `notable` and
    its sentence said that the owner corrected a similar event. A
    concern pretended to be `notable`: a like concern became `notable`.
    A concern for an unknown face pretended to be `none`: another
    unknown person there stayed `concern`. A cat's correction was not
    told to an event with a squirrel. The three runs without
    corrections gave the stored text level.
  - **Known weak points.** Which correction "matches" in place is left
    to the model: the gate knows kinds, people, species and light, not
    areas. A correction of a rule's verdict (nothing moved, vehicles
    that touched nothing) teaches nothing, because rules are not asked.
    A name the owner confirmed is described to later links as
    "recognised there". An unattached correction is only shown, not
    offered for a subject by hand.
- **Empty events.** When the first analysis of a new recording finishes on
  the GPU with no retry note, no face service error and no moving track,
  `clear/` and `play.mp4` are deleted. `event.json`, `thumb.jpg` and the
  wide small pictures stay,
  the state becomes `empty` and `freed_bytes` records the space. A still
  person track with face proof (`standing`) counts as moving. Re-analysis never deletes, and an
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
  detector confidence). Nine pictures were enrolled this way by 2026-12-27.
- **Running a module by hand.** In the container use `python -m haven_camera...`
  with `-w /app`. From another folder Python imports the copy baked into the
  image, not the mounted code.
- **Tracks.** A box cut by a tile edge loses to the whole object, and when one
  object earns two labels the longer track wins. Objects that never move
  are marked `static` and hidden by default. A still person track with
  face proof is kept as a person (`standing`).
- **API on port 6020** (localhost on the host, `/api/camera-events/*`
  through the agent): `/health`, `/live.jpg`, `/events`, `/events/page`,
  `/events/counts`, `/events/changes`, `POST /events/selection`,
  `/events/<id>`,
  `/events/<id>/thumb.jpg` (with `kind`, `size` and `v`),
  `POST /events/<id>/thumbs`, `POST` and `GET /thumbs`,
  `/events/<id>/video.mp4`, `/events/<id>/watch.mp4` (a small copy for
  the chat model, `watch.py`), `POST /record?seconds=15`,
  `POST /events/<id>/analyse`, `POST /events/<id>/faces/<file>/enrol`,
  `DELETE /events/<id>` (to Recently deleted), `GET /trash`,
  `GET /trash/<id>`, `POST /trash/<id>/restore`, `DELETE /trash/<id>`,
  `POST` and `GET /jobs`, `GET /jobs/<id>`, `POST /jobs/<id>/stop`,
  `GET /cameras`, `GET /cameras/available`,
  `POST /cameras?device=<id>`, `DELETE /cameras/<id>`,
  `GET` and `PUT /cameras/<id>/zones`, `POST /cameras/<id>/retag`,
  `POST /events/<id>/retag`, `GET /retag`, `POST /events/<id>/verdict`,
  `POST /cameras/<id>/verdict`, `POST` and `GET /verdict`, `GET` and
  `PUT /notes`, `PUT /events/<id>/feedback`, `POST` and `DELETE
  /events/<id>/subjects/<sid>/identity`, `PUT` and `DELETE
  /events/<id>/subjects/<sid>/species`, and the [sound test](#sound-test)'s
  `/sound` routes. `/live.jpg` and
  `/record` take `camera=<id>` and default to the first camera. `/health`
  has one row per camera under `cameras` and the Home Assistant link under
  `home_assistant`. Each `/events` row counts moving subjects as `tracks` and saved
  `faces` and says where the event is (`stored`: `local` or `share`). The Events tab hides `empty` events and analysed events with
  neither by default and shows how many it hid. The filter deletes nothing.
- **Code changes.** The package is bind-mounted. `docker compose restart camera`
  loads worker edits. Analysis edits apply to the next job. `zones.py` is
  used by both: restart the worker after changing it, or re-tagging and
  new analyses disagree. `verdict.py` and `context.py` run only in the
  worker. `species.py`, `thumbs.py`, `pictures.py` and `corrections.py`
  are used by both. A changed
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
  `species.py` names animals, `context.py` links neighbouring events,
  `pictures.py` cuts stills from stored video, `thumbs.py` makes the
  small pictures for lists, `corrections.py` keeps the owner's corrections,
  `verdict.py` judges each event and `archive.py` moves events to the
  share. The [sound test](#sound-test) is `sound.py` (analysis, captures,
  routes), `sound_media.py` (the reader's sound pipe and the clip writer)
  and `yamnet_classes.py` (the model's 521 class names).
- **Tests.** The image has no test runner dependency. The unit tests use
  `unittest` with generated video and no camera:
  `docker run --rm --network none --entrypoint python -v "$PWD/services/camera:/src:ro" -e PYTHONPATH=/src -w /src/tests --tmpfs /tmp havencore-camera:0.35.26-gpu -B -m unittest test_ingest test_load test_ring test_rtsp test_recovery test_settings test_archive test_sensors test_subjects test_zones test_verdict test_species test_context test_thumbs test_index test_trash test_jobs test_corrections test_watch test_sound`.
  Tests patch `live.MEDIA`, `live.EVENTS` and `live.QUIET_MS` per test,
  never the environment at import.
  `test_subjects` joins hand-written track lists.
  `test_zones` checks the shapes, the geometry, the line kinds and the tags of hand-written paths.
  `test_verdict` checks the rules, the message for the model, who is
  unexplained and what is told of other events, the checks on its answer
  and the second look with hand-written reports and a stand-in model.
  `test_species` and `test_context` check the votes, the model's answers,
  the links and the carried names with hand-written reports.
  `test_thumbs` checks which subject and moment are chosen, the crop at
  every border, the versions, the worker's refresh and backfill and the
  picture routes with their 304, on a generated video of two coloured
  boxes.
  `test_index` checks the list rows, that the index follows the disk, every
  filter and count against a plain recount, paging over 5,300 invented
  events with its timing, and the list routes.
  `test_trash` checks delete, restore and removal for good on temporary
  folders, local and on the stand-in share: every byte back, refusals that
  leave the event where it is, a share that is away, a worker stopped
  between the move and the note, the two storage limits and that the sweep
  removes only what is past its time.
  `test_jobs` checks the queue, progress, stop, the failures list and each
  action through the worker's routes.
  `test_corrections` checks each correction and its removal on
  hand-written reports, that a new analysis finds the subject again or
  leaves the correction unattached, what later verdicts are told and that
  it stays small and is not told to unlike events, the rows, filter and
  counts, and the routes with their refusals, the claim, the dry run,
  Recently deleted and the stand-in share.
  `test_sound` checks the class indices against the model's class map,
  the floor, rise, cooldown and each class with a stand-in model and
  generated sound, the 30 s gap and the merging, clips written from
  generated H.264 and AAC, what is kept, the routes with bad ids, that a
  slow or failing listener costs the reader nothing, and that the stream
  is opened with video only when the test is off. Two of its tests are
  opt-in: `-e HAVEN_CAMERA_TEST_LOOPBACK=1` runs the whole path over a
  local RTSP stand-in, and `-v "$PWD/volumes/camera/models:/models:ro"
  -e HAVEN_CAMERA_TEST_YAMNET=/models/yamnet.onnx` loads the real model.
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
- **The list.** [`index.py`](haven_camera/index.py) keeps one row per
  stored event in memory: local events from their reports (read again when
  `event.json` changes), archived ones from their row files in
  `media/archived/`. It never reads the share, so a share that hangs or is
  away changes nothing but each archived row's `available`, and a restart
  builds the same index from the same files (89 events in 9 ms here; 5,300
  invented ones in 0.4 s). `GET /events/page` pages by event id, newest
  first, with the dashboard's filters; `/events/counts` gives the count
  beside every filter choice and per day; `/events/changes?since=<token>`
  answers a poll with only the rows that changed. `GET /events?limit=` is
  unchanged for the paired phone routes. Measured on 5,300 events: a page
  2 ms, the counts 40 to 60 ms, an unchanged poll 1 ms. `night` in a row is
  what the verdict or the analysis saw in the picture, else the home clock
  (21:00 to 06:00).
- **Recently deleted.** [`trash.py`](haven_camera/trash.py). `DELETE
  /events/<id>` renames the event's folder into
  `media/trash/events/<id>/` (a local event) or `<share>/trash/<id>/` (an
  archived one) and writes a note, `media/trash/<id>.json`, with the time,
  the place, the size and the list row. One rename on one disk: the event
  is where it was or in the trash, never half of each, and a move to
  another disk is refused. A share that is away refuses with 503 and
  nothing moves. The trash folder on the share is made without parents and
  checked to be on the mount, like the archive's. A folder found without a
  note (the worker stopped in between) gets one dated now, so nothing is
  ever removed early. A trashed event is in no list, count, verdict
  context or link, and its routes answer 404; the events it was linked to
  are placed again. `POST /trash/<id>/restore` renames it back and queues
  its verdict. `trash_forever` looks once a minute, not in the first five
  minutes after a start, and removes what has been there for
  `CAMERA_TRASH_HOURS` (24; 0 makes delete remove at once); archived ones
  wait while the share is away. Trashed bytes count toward both storage
  limits and are released before any stored event, the longest deleted
  first. An event that is being recorded or saved, waits for or is under
  analysis, is being archived or edited cannot be deleted: 409 with the
  reason. One move of an event runs at a time (delete, restore, removal):
  the thread that does it holds the claim until it has finished, also
  when the caller stopped waiting for a slow share, so a restore can never
  meet a removal of the same folder. The sweep looks at an event's time
  again under that claim, and goes on past one it cannot remove. A note
  that cannot be written puts the event back.
- **Jobs.** [`jobs.py`](haven_camera/jobs.py). `POST /jobs` starts
  `delete`, `judge` or `right` over ids or a filter less exceptions, or
  `restore` or `purge` over Recently deleted (ids, everything, or what one
  delete job moved there: the page's Undo). One runs at a time and four
  may wait. A job has `total`, `done`, a count per result, the failures by
  id with their reason (the first 200) and can be stopped between two
  events. An event in use is tried three times, two seconds apart, then
  skipped. Jobs are kept in memory: a restart ends them, and what they did
  stays done. The older `POST /verdict` and `POST /cameras/<id>/verdict`
  runs are unchanged.

## Sound test

A trial, off by default. It answers one question: can the sound of
these outdoor cameras be told apart well enough to be useful? With
`CAMERA_SOUND_TEST=1` the worker listens to each camera's Fluent stream
and saves a short clip with sound for every detection. The owner plays
the clips and marks each one right or wrong.

Nothing else in the system sees a capture. It is not an event. It gets
no verdict, no notification, no place on the share and no row in the
event list. It does not count toward `CAMERA_MAX_GB`.

**How it works**

- **No new connection.** The worker already holds one Fluent
  (`Preview_01_sub`) session per camera for the live picture. With the
  test on, that reader opens the stream with `video+audio` instead of
  `video`. With the test off the options are exactly the old ones.
- **A pipe of its own.** The reader is a child process
  ([`decoder.py`](haven_camera/decoder.py)). Its pictures go to the
  worker as before. For sound it gets a second pipe and copies three
  things into it ([`sound_media.Tap`](haven_camera/sound_media.py)):
  every compressed video packet, every compressed audio packet, and the
  audio decoded to 16 kHz mono.
- **The reader never waits for sound.** The copies go through a queue of
  256 messages and a thread of their own. When the worker does not read
  fast enough, messages are dropped and counted. The live picture, the
  thumbnail and the fallback detector are not held up.
- **One thread per camera** in the worker
  ([`sound.Listener`](haven_camera/sound.py)) reads the pipe. It keeps
  the last 45 s of compressed packets in memory, 96 MiB at most, and
  runs the analysis. The event loop does none of this.
- **Analysis.** YAMNet (`/models/yamnet.onnx`, SHA-256 checked) runs on
  the CPU with one thread. A window is 0.975 s and a new one starts
  every 0.48 s. One window took 3.5 ms here, so about 7 ms a second per
  camera.
- **Level.** The ambient floor follows the level of each window in dBFS:
  down quickly, up by at most 0.5 dB a window. The rise is the loudest
  20 ms of the window over that floor.
- **Classes.** A class is heard when its score reaches
  `CAMERA_SOUND_MIN_SCORE` (0.5) and the rise reaches
  `CAMERA_SOUND_RISE_DB` (6). It is then not heard again on that camera
  for `CAMERA_SOUND_COOLDOWN_S` (5).

  | Class | YAMNet classes |
  |---|---|
  | `knock` | Knock |
  | `bark` | Dog, Bark, Howl, Bow-wow, Growling |
  | `impact` | Slam, Crack, Thump or thud, Thunk, Bang, Smash or crash, Breaking |
  | `bang` | Explosion, Gunshot or gunfire, Fireworks, Firecracker, Burst or pop |
  | `alarm` | Car alarm, Alarm, Siren, Smoke detector or smoke alarm, Fire alarm |
  | `horn` | Vehicle horn or car horn or honking, Air horn or truck horn |
  | `skid` | Skidding, Tire squeal |
  | `shout` | Shout, Bellow, Whoop, Yell, Children shouting |
  | `scream` | Screaming |
  | `cry` | Crying or sobbing, Baby cry, Wail or moan |
  | `glass_break` | Glass and Shatter together: the lower of the two scores |
  | `loud_change` | No class. A rise of `CAMERA_SOUND_LOUD_DB` (24). Left out when a class is heard in the same window, and not raised while the model hears a known noise at 0.2 or more: thunder, an aircraft, a helicopter, a lawn mower, a chainsaw or a power tool (`KNOWN_NOISE`) |

- **Wind, rain, echo and clipping suppress nothing.** They are written
  on the detection as `interference`, so the review shows how often they
  come with a wrong one. A silent window and the first window after a
  start are not judged.
- **A capture.** The first detection opens one. The clip runs from 10 s
  before it, starting at the key frame at or before that point, until
  10 s after it. Later detections inside that time are added to the same
  capture and do not make it longer. After that the camera makes no new
  capture until `CAMERA_SOUND_GAP_S` (30) after the first detection.
  Detections in between are counted as `skipped`.
- **The clip is copied, not encoded.** A child process
  (`python -m haven_camera.sound_media`) writes the packets into an MP4
  with `faststart`. AAC audio is copied. Any other audio codec is
  encoded to AAC so a browser plays it. Video is never encoded.
- **Sound steps aside.** If a camera's Fluent reader fails 3 times
  within 10 minutes while it carries sound, the next readers of that
  camera open without sound for 30 minutes. `GET /sound` shows the
  camera as `paused`. Sound returns at the first reopen of the stream
  after that time, not by itself.
- **Failures are counted, not raised.** A missing model, a bad packet, a
  failed clip or a full disk adds to `errors` and `last_error` in
  `GET /sound`. Capture, the Clear ring and events go on.
- **A camera without an audio track** keeps its live picture. Its state
  is `no_audio`.

**Files**

| Path | Contents |
|---|---|
| `volumes/camera/media/sound_test/<id>/clip.mp4` | The Fluent video with its audio |
| `volumes/camera/media/sound_test/<id>/thumb.jpg` | The live picture at the first detection, when one was at hand |
| `volumes/camera/media/sound_test/<id>/capture.json` | What was heard, and the owner's mark |
| `volumes/camera/models/yamnet.onnx` | The model, 16,093,603 bytes |

An id is the local time of the first detection and the camera id:
`20261227-131502-backyard_left_cam`. A capture is built in a hidden
folder and renamed, so it appears whole or not at all. The newest
`CAMERA_SOUND_KEEP` (300) are kept. Captures in which a loud change
is the only thing heard have a limit of their own, the newest
`CAMERA_SOUND_KEEP_LOUD` (50), so that they cannot crowd out the rest.
A capture that also heard a class, such as a bark, does not count
towards it.

`capture.json` has `id`, `camera`, `camera_name`, `at` (the first
detection), `classes`, `clip` (`from`, `to`, `duration_ms`, `video`,
`size`, `audio`, `audio_rate`, `audio_track` of `copied`, `encoded` or
null, `bytes`, and `cut` with the reason when the clip ended early),
`window_ms`, `thumb`, `mark` (null, `right` or `wrong`), `note` and
`detections`. A detection has `offset_ms` into the clip, `at`, `class`,
`score`, `level_dbfs`, `floor_dbfs`, `rise_db`, `interference` (null,
`wind`, `rain`, `echo` or `clipping`), `scores` for all nine classes and
`top`, the five highest YAMNet classes by name. The time of a detection
is the middle of its window.

**Routes** on port 6020, and under `/api/camera-events/` through the
agent's relay:

| Request | Result |
|---|---|
| `GET /sound` | `enabled`, `model` (`loaded`, `path`, `error`), `classes`, `settings`, `captures` (`count`, `bytes`, `keep`) and one row per camera under `cameras` |
| `GET /sound/captures` | `captures`, newest first, each the content of its `capture.json`. Filters: `camera`, `class`, `mark` (`right`, `wrong`, `unmarked`). `limit` is 50, 300 at most. `before` takes the `next` of the page before. `matching` and `total` count the filtered and all captures. `counts` covers every capture whatever the filter: `marks`, `classes` (each with `right`, `wrong`, `unmarked`, `total`) and `cameras`. 422 for an unknown class or mark |
| `GET /sound/captures/<id>` | One `capture.json` |
| `GET /sound/captures/<id>/clip.mp4` | The clip. `Range` requests work |
| `GET /sound/captures/<id>/thumb.jpg` | The picture |
| `POST /sound/captures/<id>/mark` | `{"mark": "right", "note": "..."}`. `mark` is `right`, `wrong` or null. `note` is at most 500 characters. Either may be left out |
| `DELETE /sound/captures/<id>` | Delete one capture |
| `DELETE /sound/captures` | Delete all captures |

An id that is not of the form above answers 404, so no path can be
named through one. `GET /health` has a
short `sound` block: `enabled`, `model`, `listening` (cameras),
`detections`, `captures` and `errors`.

A camera row in `GET /sound` has `state` (`off`, `waiting`,
`listening`, `no_audio` or `paused`), the audio `codec`, `rate` and
`channels`, `windows` judged, `detections`, `captures`, `merged`,
`skipped`, `errors` with `last_error`, `level_dbfs` and `floor_dbfs`,
`last_detection`, `dropped` messages, `jumps` of the stream's clock,
`holes` in the sound, `pauses` and the size of the packet buffer.

**Settings.** All in `.env`, read at start. Run
`docker compose up -d --no-deps camera` after a change.

| Variable | Default | Meaning |
|---|---|---|
| `CAMERA_SOUND_TEST` | 0 | 1 turns the test on |
| `CAMERA_SOUND_MODEL` | `/models/yamnet.onnx` | The model in the container |
| `CAMERA_SOUND_MIN_SCORE` | 0.5 | Lowest class score that counts |
| `CAMERA_SOUND_RISE_DB` | 6 | Rise over the floor a class also needs |
| `CAMERA_SOUND_LOUD_DB` | 24 | Rise that is a `loud_change` by itself |
| `CAMERA_SOUND_COOLDOWN_S` | 5 | Seconds before the same class is heard again |
| `CAMERA_SOUND_GAP_S` | 30 | Seconds between two captures of one camera, 10 at least |
| `CAMERA_SOUND_KEEP` | 300 | Captures kept |
| `CAMERA_SOUND_KEEP_LOUD` | 50 | Captures kept in which a loud change is the only thing heard. One that also heard a class does not count |

**Limits**

- One mark per capture, not per detection. A capture with a right bark
  and a wrong knock has no exact answer.
- Times come from the stream's clock, tied to this host's clock at the
  first packet of a session. They can be off by a fraction of a second.
- A reader that restarts ends an open capture short. `clip.cut` says
  why. A capture with no key frame in the buffer is counted as an error
  and not saved.
- The buffer is empty for the first seconds after a reopen, so a clip
  from then starts later than 10 s before the detection.
- A capture can be missing its picture when the live picture is older
  than 20 s.
- HEVC video is copied with the `hvc1` tag. Not every browser plays it.
- The Coral USB stick is not used. The model costs too little CPU to
  be worth a second device.

**Not checked yet.** Everything above was tested with generated video
and sound, and once over a local RTSP stand-in. None of it has run
against the real cameras:

- That the cameras' Fluent streams open as fast and stay as steady with
  `video+audio` as with `video`.
- The cameras' audio codec, rate and channels, and that sound and
  picture line up in a clip.
- The cost in CPU on this host with three cameras.
- How well YAMNet tells these sounds apart outdoors, and whether the
  default thresholds fit. That is what the test is for.

After turning it on, look at `GET /sound`: every camera should be
`listening` with `windows` rising and `errors`, `dropped` and `jumps`
near zero. Compare `fluent_restarts` and `picture` per camera in
`GET /health` with the days before.

`decoder.py` and `sound_media.py` are read by every new reader process.
An edit to either is in use at the next reopen of a stream, before any
restart of the worker.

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
  `share_free_gb`. The dashboard shows it under Cameras → Settings →
  Storage.
- **Measured on 2026-12-24.** 56 events (2.35 GB) moved to the share in
  about 40 s and every file matched its SHA-256 from before the move. With
  a stand-in share unmounted the worker started healthy, recorded and
  analysed events locally and wrote nothing under the mount point. They
  were archived within 20 s of the mount returning, without a restart.
  Deleting an archived event and a hung (not unmounted) share were only
  exercised in the unit tests.

## Notifications

The worker never notifies and holds no phone's permissions. The agent
does it, in `services/agent/selene_agent/camera_notify/`, and it is
**off by default**: nothing is sent until the owner turns it on in
Cameras → Settings → Notifications on the dashboard. While it is off
the agent still decides for every event and records what it would have
sent, or why not ("shadow"). The page lists those decisions, and each
event says it beside its verdict. An event that was only replayed says
what the last replay decided.

- **Following.** A task in the agent (`follower.py`) reads
  `GET /events/changes` every 5 s, and the newest 500 rows at its start
  and whenever the worker restarted. An event is decided once it is
  finished and has a verdict. The worker needs no change and is never
  written to.
- **Restarts.** What was decided is in the agent's database, per event,
  so a restart of either side sends nothing twice. An event first seen
  more than 15 minutes after it ended (`FRESH`) is recorded as `missed`
  (it ended while the agent or the worker was away) or `late` (its
  verdict came late) and is never sent. A finished event without a
  verdict waits for one for 15 minutes, then is recorded as
  `no_verdict`. Events from before the feature first ran are noted
  silently and never listed.
- **Level.** The event's level as the list shows it: the owner's
  answer when a verdict was corrected, else the model's or rule's. A
  failed or missing verdict never notifies.
- **One per visit.** A visit is a chain of linked events on one camera
  (`linked.previous`), and its key is the id of the chain's first
  event. A visit is told once per channel. It is told again only when a
  later event of it has a higher level (`notable` then `concern`), and
  says so.
- **The order of the checks**, per channel; the first that applies is
  the recorded reason: `no_verdict`, `channel_off`, `camera_off`,
  `below_level` (or `owner_lowered` when the owner's answer is what
  lowered it), `visit_told`, `quiet_hours`, `no_device`, `rate_limit`,
  else `send` as `first` or `escalation`. In shadow nobody to tell is a
  note on the decision, not a reason, so the list stays useful before
  any phone is chosen.
- **Settings**, stored in the agent's database (`agent_state` key
  `camera_notify_settings`), not the environment. Master switch: off.
  Per camera: on unless turned off. Phone: on, `concern` only, no quiet
  hours for `concern`, `notable` silent 22:00 to 07:00, at most 4 an
  hour. Speaker: off, `concern` only, silent 22:00 to 07:00 for both
  levels, at most 2 an hour, a spoken sentence, no targets, names not
  said. Quiet hours are on the home's clock (`CURRENT_TIMEZONE`). What
  the hourly limit holds back is counted on the next notification ("3
  more events since").
- **Phone.** Each phone that holds
  [Camera notifications](../../docs/companion-pairing.md#camera-notifications)
  for that camera gets a row in its inbox and a content-free hint
  through ntfy (`{"type":"camera_hint","id":"<uuid>"}`). The phone
  fetches the notification over its paired HTTPS route, where the
  permission is checked again. A hint is tried at most 3 times within
  10 minutes. Nothing about the event passes through ntfy.
- **Speaker.** The same code as the `speaker_announce` tool, called in
  the agent without the model: Music Assistant first, then a paired
  display that holds "Assistant announcements". One attempt per target.
  A display that is quiet, busy or offline is skipped and nothing is
  queued. The spoken sentence has letters, digits and simple
  punctuation only: "A concern at the Front camera: a person." The
  verdict's own sentence, which can name people, is added only with
  "Say names aloud". The chime is a two-note sound the agent makes
  itself; no speaker has played it yet.
- **Test buttons** send one labelled test to the phones or the chosen
  speakers, also while notifications are off. Nothing else can send
  while they are off.
- **Replay in shadow** (`POST /api/camera-notify/replay`) goes over the
  stored events of the last 1 to 60 days with the settings saved now,
  each decided 90 seconds after its end, and stores the decisions as
  mode `replay`. It reads the worker's list only and has no path to a
  phone or speaker.
- **Logs** carry event ids and reason codes only:
  `[camera-notify] <event id> shadow phone=send:first speaker=skip:channel_off`.
- **Not done.** Rules by zone tag, area or dwell time. One visit across
  two cameras. An alert while an event is still recording.

Routes: [dashboard](../../docs/api-reference.md#camera-notifications),
[paired phone](../../docs/api-reference.md#paired-camera-notifications).
Tests: `services/agent/tests/test_camera_notify_*.py`.
