# HavenCore camera service

## Live worker

`docker compose up -d camera` runs [`haven_camera.live`](haven_camera/live.py)
against the front camera. It is the only camera code in this package. The
earlier shadow, pilot and Coral work was removed in 0.35.25 and is in git history.

- **Login.** Run `scripts/cam` once in a terminal. It saves the address,
  username and password to `~/.havencore-camera/login`, which the
  container mounts read-only. `scripts/cam forget` removes it. The streams
  are Reolink `Preview_01_sub` (Fluent) and `Preview_01_main` (Clear).
- **Settings.** [`live/settings.yaml`](live/settings.yaml) and
  [`live/inventory.yaml`](live/inventory.yaml). The ring is 60 s and 256 MiB.
- **Events.** Fluent runs the CPU detector and tracker. A moving confirmed
  object opens an event, which records Clear from 30 s earlier until 20 s
  of quiet (`CAMERA_QUIET_MS`, default 20000), up to five minutes. Files land in
  `volumes/camera/media/events/<id>/`: `event.json`, `thumb.jpg`,
  `clear/*.mp4` (original packets) and `play.mp4` (3840-wide H.264).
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
  `DELETE /events/<id>`. Each `/events` row counts moving `tracks` and saved
  `faces` and says where the event is (`stored`: `local` or `share`). The Events tab hides `empty` events and analysed events with
  neither by default and shows how many it hid. The filter deletes nothing.
- **Code changes.** The package is bind-mounted. `docker compose restart camera`
  loads worker edits. Analysis edits apply to the next job.
- **Image.** The `gpu` build target adds `onnxruntime-gpu` with CUDA and cuDNN
  wheels (about 3.9 GB). `docker compose build camera` after a dependency change.
- **Modules.** `live.py` (capture, events, API) and `live_post.py` (analysis)
  sit on the reader and recorder (`ingest`, `ring`, `recording`, `recovery`,
  `decoder`, `unpack`, `remux`, `worker`, `video`, `encoding`), the Fluent
  detector and tracker (`cpu`, `detection`, `motion`, `load`, `tracking`,
  `association`, `domain`, `scenario`) and the settings models (`settings`,
  `settings_io`, `masking`, `face_views`).
- **Tests.** The image has no test runner dependency. The unit tests use
  `unittest` with generated video and no camera:
  `docker run --rm --network none --entrypoint python -v "$PWD/services/camera:/src:ro" -e PYTHONPATH=/src -w /src/tests --tmpfs /tmp havencore-camera:0.35.25-gpu -B -m unittest test_ingest test_load test_ring test_rtsp test_recovery test_settings test_archive`.
  `test_archive` uses the container's `/dev/shm` as a stand-in mount point.
  `python3 -B -m unittest test_cam` in `scripts/` checks the login helper
  with a fake home directory.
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
