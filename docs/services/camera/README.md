# Camera service

The `camera` compose service runs one always-on worker,
[`haven_camera.live`](../../../services/camera/haven_camera/live.py), against
the front camera and the two backyard cameras. The [live worker notes](../../../services/camera/README.md#live-worker)
hold the settings, file formats and measurements. This page is the short version.

The earlier shadow, pilot and visit work was removed on 2026-12-24. It is in git history.

## Pipeline

1. **Trigger on the camera's own sensors.** The worker reads each
   camera's person, vehicle and animal sensors from Home Assistant over a
   read-only websocket. Any of them opens an event. Plain motion and the
   camera's line or area rules only keep an open event open. Tune false
   triggers in the Reolink app (sensitivity, no-detection areas).
2. **Clear in memory.** Each camera's full-resolution stream
   (`Preview_01_main`) is kept in a 60 s, 256 MiB RAM ring. Nothing is
   written until an event opens. The low-resolution stream
   (`Preview_01_sub`) only supplies the live picture, from its key frames.
3. **Event recording.** An event saves the original Clear packets from up to
   30 s before the trigger until 15 s of quiet (`CAMERA_QUIET_MS`), for at
   most five minutes. A sensor inside the quiet time extends the open event.
   A later event starts after the previous clip ends, so two events never
   share footage.
4. **Analysis afterwards.** [`live_post.py`](../../../services/camera/haven_camera/live_post.py)
   runs once per event in its own process. It decodes the clip and runs
   YOLOX-L on the GPU named by `CAMERA_GPU` (default `FACE_RECOGNITION_GPU`),
   capped by `CAMERA_GPU_LIMIT_MIB`. If the GPU stays full after two
   retries, the clip finishes on the CPU.
5. **Best faces.** Every Clear frame of a person track is sent to
   `face-recognition` to be [measured](../face-recognition/README.md#on-demand-identify).
   The best three views, at least 0.4 s apart, are identified and saved.
   Views that disagree name nobody.
6. **One person stays one person.** A person hidden for a moment, back
   after leaving the picture, or cut by a hole in the camera stream ends up
   as several tracks. [`subjects.py`](../../../services/camera/haven_camera/subjects.py)
   joins them into one subject by time, position, clothing colour and the
   face vote, and the faces of all its pieces go into one vote. Tracks in
   view together or recognised as different people are never joined, and
   any doubt leaves them apart. The tracks themselves are kept. The limits
   and the reasons are in the [worker notes](../../../services/camera/README.md#live-worker).
   A person track that never moved is kept as a person only with face
   proof: at least 3 sure face detections spread over at least a second.
   One stray face does not make a still object a person. Each animal
   subject gets one species from the detector's votes over all its
   tracks ([`species.py`](../../../services/camera/haven_camera/species.py)).
   When the votes cannot settle it, the chat model names it once from
   one close crop, with a confidence. Events are never merged and nothing
   is joined across cameras.
7. **Property lines and zones.** The owner draws areas (property, street,
   driveway, door, other, ignore) and lines with an inside on each
   camera's picture. A line is a boundary of the property, a doorway of
   the house or a way in from another part of the property, and its
   crossings are worded by that kind: "crossed onto the property over",
   "came out of the house through", "came into view from". A person
   first seen coming out of the house through a doorway line is not
   treated as a stranger. [`zones.py`](../../../services/camera/haven_camera/zones.py)
   then says where each subject went, from the bottom centre of its box:
   its stays per area in order, each line crossing with its direction and
   one line of plain words. A crossing in a gap between joined tracks is
   marked inferred. A subject that stays inside an ignore area is marked
   `ignored` and left out of the counts. No video is hidden or deleted
   because of a shape. Changed shapes are re-applied to stored events
   from their saved paths, without reading video.
8. **Is this a concern.** Every finished event gets a verdict:
   `none`, `notable` or `concern`, one plain sentence of reason and the
   facts behind it. [`verdict.py`](../../../services/camera/haven_camera/verdict.py)
   decides the clear cases by rule (nothing moved, or only vehicles that
   touched no drawn area or line). Everything else is described to the
   chat model in a few lines of text built from the report, together
   with the owner's household notes. The answer is checked. A bad answer,
   a time-out or a model that is away stores "no verdict" with the
   reason. The text includes what happened just before
   ([`context.py`](../../../services/camera/haven_camera/context.py)): the
   events on any camera that ended in the 10 minutes before, by time
   only. Who was recognised in them is told only for a vehicle, which
   has no identity of its own: a car that leaves right after a
   recognised person is `none`. A person or animal that starts where one
   of the previous event on the same camera ended is linked on both
   events. A name reached over such links is "carried": the model reads
   "probably the same person", and the subject's own identity is never
   written. For a person, another event counts only through such a
   link. While an event has a person who is not recognised, not linked
   to a recognised person and not just passing in a drawn street area,
   an answer of `none` is refused, unless the household notes say that
   this is normal or the pictures of the second look show no person. A
   link never lowers a usable face that matched nobody to `none`. Repeat
   visits by an unidentified person still raise the level by time
   alone. A `notable`
   or `concern` verdict then gets a second look with two pictures cut
   from the stored video, a wide frame and a close crop. The model
   confirms or changes the level and says what it sees. It is told never
   to identify people from pictures. `CAMERA_VERDICT_PICTURES=0` keeps
   verdicts to text. Verdicts are stored and shown. The worker notifies nobody. See the
   [worker notes](../../../services/camera/README.md#live-worker) for the
   prompt's inputs, the measurements and the known weak points.
9. **Empty events.** When the first analysis of a new recording finds no
   moving track and no person standing still with face proof, the video
   is deleted. The report and the pictures
   stay and the event is marked `empty`. `CAMERA_KEEP_EMPTY=1` keeps the video.
10. **Small pictures.** Every event has small JPEGs for lists in
   `thumbs/`: a 16:9 crop around the subject that matters (320×180 and
   640×360) and the whole view (480 and 960 wide). The subject is the
   one the verdict rests on, else the most significant moving one: a
   person before an animal before a vehicle. The frame is cut from the
   stored video at the subject's best face view, else where it is large,
   whole and slow. An event with nothing moving has only the whole view.
   They are made at the end of the analysis and again when a verdict
   rests on another subject. `GET /events/<id>/thumb.jpg?kind=subject`
   serves them with an `ETag`, a 304 for an unchanged picture, and for
   good under the version in the event's row (`thumbs.v`).
   `POST /thumbs` makes them for stored events and can be run again. See
   [small pictures](../../../services/camera/README.md#small-pictures)
   and the [routes and fields](../../api-reference.md#event-pictures).
11. **Share storage.** With `CAMERA_ARCHIVE` set, a finished event is copied
   to the network share, checked and then deleted locally. See
   [share storage](../../../services/camera/README.md#share-storage).

## Review

Dashboard → **Cameras** has five views, each with its own address:
**Events** (`/cameras`) has the event list (all cameras or one) and
playback with overlays, **Live** has each camera's live picture and
sensors, **Zones** the shapes, **Settings** the watched cameras, the
household notes and the storage state, and **Audio Test** the captures
of the [sound test](#sound-test). The open event and the filters
are in the address, so a link returns to them. Under Settings, "Add a
camera" lists Home Assistant's cameras. An added camera
brings its sensors with it. Empty events and events with nothing moving are
hidden by default, with a count. "Re-analyse" and "Delete" act on one event.

An event lists one row per person, animal or vehicle. A person joined from
several pieces has one path. The stretch where they were not seen is
dotted, and each join is listed with its strength and the reason in plain
words. "Gap" plays from just before it. Events analysed before 2026-12-25
show one row per track until they are re-analysed.

The **Zones** tab draws the shapes, one camera at a time, on the live
picture or on the still of a chosen event:

1. Choose the camera. Choose "Live picture" or an event under "Picture".
2. "Add area": click each corner in order, then "Finish area" (or Enter,
   or click the first corner again). "Add line": click along the line,
   then "Finish line". Backspace removes the last point, Escape cancels.
3. In the list, type the name and choose the kind of an area. On a line,
   choose what it is: "Boundary" (the edge of the property), "Doorway"
   (in front of a door of the house) or "Way in from elsewhere" (where a
   path from another part of the property reaches this picture). The
   short tick points to the line's inside, and the word at the tick says
   what that is: "property side", "house side" or "this view". "Flip
   inside" turns it round. "What each kind means" lists every kind with
   the sentences a verdict is told about it.
4. "Edit points" selects a shape: drag a corner to move it, drag a small
   dot between two corners to add one, double-click a corner to remove it.
   "Delete" removes the shape.
5. "Save" stores the shapes as a new revision. "Cancel" goes back to the
   saved ones. After a save the page offers to re-tag that camera's
   stored events and reports how many changed and how many on the share
   could not be reached.

On the Events tab, playback draws the camera's areas and lines faintly
("Zones" toggle), each subject row carries its summary, and an event row
ends with its most telling tag, such as "at the door". Subjects in an
ignore area are hidden until "In an ignore area" is ticked. When the
shapes changed after an event was tagged, the event says so and offers
"Re-tag this event". Events without tags look as before.

Each event row and the playback card show the verdict as a badge
("Concern", "Notable", "No concern" or "No verdict") with its sentence.
The list can be filtered by verdict. "Judge again" asks for a new verdict
from the stored report. "Was this right?" stores a yes or no and an
optional note on the event. With "Wrong" the owner can say what it
should have been: the event then shows that level as the owner's, with
the model's beside it, and later verdicts on similar events are told
about it. On a subject, "Yes, NAME" and "Not NAME" confirm or reject a
recognised or carried name, and "Not a cat" corrects an animal's species
or says that it is no animal. Each can be taken back, survives a new
analysis and never enrols a face. See
[the owner's corrections](../../../services/camera/README.md#corrections).
"Household notes" under Settings is a small editor for what is normal here, for
every camera and per camera, and "Judge stored events again" applies
changed notes to stored events in the background. The notes start empty.

An animal subject shows its species with the confidence and who named
it. A linked subject shows "Continues from <time>" or "Continues in
<time>", which opens that event. A carried identity reads "Probably
NAME, carried over from the event at HH:MM. Not recognised in this
event." After a second look the playback card shows "Pictures checked"
and "In the pictures: ..." with the model's sentence, and the event row
says "pictures checked".

**Who is this?** on a saved face adds it to an enrolled or new person's
gallery. The face service must find the face again and pass its quality
checks, or it returns the reason and stores nothing. The event is then
analysed again so the name can appear.

**Stills and locations** under Settings is separate. It lists Home Assistant cameras, shares
chosen stills on the dashboard and sets [locations for routines](../agent/autonomy/cameras.md).

This worker sends no alerts. The agent can notify about a finished,
judged event: a hint to chosen phones, a sentence or chime on chosen
speakers, once per visit. It is **off by default** and nothing is sent
until the owner turns it on under Cameras → Settings → Notifications.
While off, the page lists what would have been sent and why not. See
[notifications](../../../services/camera/README.md#notifications). The existing [camera routines](../agent/autonomy/cameras.md)
are separate and unchanged. A paired phone with the
[Camera events](../../companion-pairing.md#camera-events-on-a-phone)
permission reads the events, clips, small pictures and face pictures
through the agent. It cannot change anything.

## Files

| Path | Contents |
|---|---|
| `~/.havencore-camera/login` | The login all cameras share, written by `scripts/cam` and mounted read-only |
| `volumes/camera/media/cameras.json` | The cameras, each with its Home Assistant device, address and sensors. Written by the worker |
| `volumes/camera/media/zones.json` | The areas and lines drawn on each camera's picture, with a revision. Written by the worker |
| `volumes/camera/media/notes.json` | The household notes for verdicts, with a revision. Absent until the first save. Written by the worker |
| `services/camera/live/settings.yaml`, `inventory.yaml` | Capture settings every camera uses |
| `volumes/camera/models/yolox_l.onnx` | Clear detector. The worker checks its SHA-256 |
| `volumes/camera/media/events/<id>/` | `event.json`, `thumb.jpg` (the first picture), `thumbs/` (the small pictures), `clear/*.mp4`, `play.mp4` and `faces/`. New events, and all events when no share is set |
| `<share>/events/<id>/` | The same files after the move to the share (`/mnt/cameras` on this host) |
| `volumes/camera/media/archived/<id>.json` | List row for each event on the share |
| `volumes/camera/media/trash/events/<id>/`, `<share>/trash/<id>/` | A deleted event, whole, until it is restored or its time is over |
| `volumes/camera/media/trash/<id>.json` | Note for each deleted event: when, where, its size and its list row |
| `volumes/camera/media/sound_test/<id>/` | A [sound test](#sound-test) capture: `clip.mp4`, `thumb.jpg` and `capture.json`. Only with `CAMERA_SOUND_TEST=1` |
| `volumes/camera/models/yamnet.onnx` | Sound classifier for the sound test. The worker checks its SHA-256 |

The oldest local events are deleted past `CAMERA_MAX_GB` (default 50) and
the oldest on the share past `CAMERA_ARCHIVE_MAX_GB` (default 1800).

## Deleting and restoring

Delete moves an event to Recently deleted: one rename on the disk the
event is on, so it cannot be half moved. It leaves the list, the counts,
other events' verdicts and the phone at once, and can be restored with
every file for `CAMERA_TRASH_HOURS` (24) under Cameras → Settings →
Storage, or with Undo right after the delete. After that the worker
removes it for good. `0` removes at once. Deleted events still count
toward both storage limits and are the first to go when one is passed. An
archived event cannot be deleted, restored or removed while the share is
away: the worker says so and changes nothing.

Actions on many events (delete, restore, judge again, mark right) run as
a job in the worker. A job keeps running when the page is closed, shows
its progress, can be stopped and ends with a list of what it could not
do. One runs at a time. A worker restart ends a job; what it did stays
done.

The worker keeps the list of all stored events in memory and builds it
from the local disk at start, so the dashboard pages through every event,
not only the newest 500, and its filter counts are exact.

## Sound test

A trial, off by default (`CAMERA_SOUND_TEST=1` turns it on). The worker
listens to the audio of each camera's Fluent stream, on the session it
already holds, with YAMNet on one CPU thread. It hears knocks, barks,
impacts, alarms, horns, breaking glass, shouts, screams and plain loud
changes. Each detection saves a 20 s Fluent clip with sound, from 10 s
before to 10 s after, at most one per camera in 30 s. The newest 300 are
kept. The owner plays them and marks each right or wrong. A capture is
not an event: it gets no verdict, no notification, no place on the share
and no row in the event list. The details, routes and limits are in the
[worker notes](../../../services/camera/README.md#sound-test).

The **Audio Test** tab (`/cameras/audio-test`) is where the captures are
reviewed. It says whether the test is on and what each camera hears now:
listening, no sound track or paused, with its level against its floor.
A tally counts, for each sound, the captures and how many were marked
right, wrong and not yet. Below it the captures are listed newest first,
filtered by camera, sound and mark. Each has its clip with sound, the
sounds heard with their scores, the level and the rise, any wind, rain,
echo or clipping, and the model's five best guesses, so a wrong capture
shows what the sound was taken for. A button per detection plays the
clip from two seconds before it. **Right** and **Wrong** mark a capture
and a second press clears the mark. **Delete** and **Delete all** ask
first and are permanent. With the test off the tab says how to turn it
on, and captures from before can still be reviewed.

## Without Home Assistant

No event opens while Home Assistant is unreachable. After five minutes
(`CAMERA_HA_FALLBACK_S`) the worker loads the Fluent detector and uses it
as the trigger, as it did before. It unloads when Home Assistant returns.
`GET /health` reports the link under `home_assistant` and each camera's
`trigger` (`sensors` or `fluent`). The Events tab says so in words.

## Share storage

Events are recorded and analysed on the local disk, then moved to the share
one at a time. The list, playback, faces, delete and re-analyse work the
same for both places, and each row says `stored: local` or `share`.

When the share is unmounted or not answering, the worker keeps recording.
Events collect locally up to `CAMERA_MAX_GB` and move when the share
returns, with no restart. Archived events stay in the list, marked
unavailable, and their video answers 503 until then. The worker never
writes to the folder under an unmounted share. `GET /health` reports the
state under `archive`. The dashboard shows it under Cameras → Settings →
Storage, and the header of every Cameras view says when the share is
unavailable.

`.env` needs `CAMERA_ARCHIVE_PARENT` (host folder holding the mount point)
and `CAMERA_ARCHIVE` (the share's path under `/archive` in the container).
The [worker notes](../../../services/camera/README.md#share-storage) explain
the mount, the move and the checks.

## API

The worker listens on `127.0.0.1:6020`. The agent relays it to the
dashboard under `/api/camera-events/*`. See the [API reference](../../api-reference.md#camera-events).

## Run and restart

```bash
scripts/cam                      # save the camera login once
docker compose up -d camera
docker compose restart camera    # load worker code edits
docker compose build camera      # after a dependency change
```

The package is bind-mounted. Analysis edits apply to the next job without a restart.
`thumbs.py`, `pictures.py`, `zones.py` and `species.py` are used by the
worker and the analysis: restart the worker after changing one.
