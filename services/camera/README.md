# HavenCore camera service

## Live worker

`docker compose up -d camera` runs [`haven_camera.live`](haven_camera/live.py)
against the front camera. This is the deployed path. Everything below
this section documents the earlier shadow and pilot work, which is unused.

- **Login.** Run `scripts/cam` once in a terminal. It saves the address,
  username and password to `~/.havencore-camera/login`, which the
  container mounts read-only. The streams are Reolink
  `Preview_01_sub` (Fluent) and `Preview_01_main` (Clear).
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
  `faces`. The Events tab hides `empty` events and analysed events with
  neither by default and shows how many it hid. The filter deletes nothing.
- **Code changes.** The package is bind-mounted. `docker compose restart camera`
  loads worker edits. Analysis edits apply to the next job.
- **Image.** The `gpu` build target adds `onnxruntime-gpu` with CUDA and cuDNN
  wheels (about 3.9 GB). `docker compose build camera` after a dependency change.
- **Storage.** Oldest events are deleted past `CAMERA_MAX_GB` (default 100).

## Earlier work

For a first look, use [Cameras → All cameras](../../docs/services/camera/runbook.md#first-run)
on the trusted dashboard. The agent uses Home Assistant directly. The
camera package, host inventory and overlays are optional for this view.
Keep Frigate recording.

The package supports local logic replay, versioned settings, supervised
video ingest, masked frame recovery, opt-in event storage, CPU and
[USB Coral detection](#usb-coral-worker), [tracking](#object-tracking),
[face selection](#face-selection), [spatial rules](#spatial-rules),
[local sound](#local-sound), [measured paths](#measured-object-paths),
[private visit history](#visit-history-v1)
and [cross-camera links](#cross-camera-links).
The [shadow service](#shadow-service) compares object tracks with coarse
legacy burst outcomes. A separate [private RTSP source](#private-rtsp-inputs)
can feed the same scanner. [Local motion](#local-motion-trial) can start
tracking work directly from video, with no sensor or broker trigger.
For [current camera work](../../docs/next-steps.md#camera-goals-and-status)
use only live feeds or recordings from the owner's cameras. See the
[real camera check](../../docs/services/camera/operator.md#one-camera-checklist).
Use the [private front capture](../../docs/services/camera/operator.md#private-front-capture)
for a live Fluent check and a repeatable video-only pair.
The offline examples and test commands below document earlier development.
They are outside the current workflow. Keep private data out of those tools.

The existing face service handles normal capture and review. The
[single-camera pilot](#single-camera-pilot) can [save Clear video](#guarded-event-recording)
and [analyze it after closure](#recorded-replay) to [update one visit](#recorded-reports).
[Playback](#recorded-playback) supports optional paths and labels.
These features are off. See the [operator guide](../../docs/services/camera/operator.md)
for service changes and recovery.

## Private paired replay

The checkout-only [launcher](../../scripts/cam) uses a disposable
non-root CPU container. The local 0.35.4 image supplies dependencies.
The current camera package and [front profile](fixtures/motion) mount
read-only. The pinned SSD comes from `HAVEN_CAMERA_TEST_MODEL` or the
owner's existing local camera test cache under `/tmp`. Set the variable
to a trusted local copy if the cache has expired. No pull or install.
The login passes over stdin only for explicit capture.
[Front walk](haven_camera/front_walk.py) validates the address and binds
channel one on port 554 in temporary RAM. Each role opens once using
the video-only private reader. Capture expects 1536 × 432 Fluent and
7680 × 2160 Clear. It refuses masks, a changed format, a stalled reader
or a missing warm-up. The CPU scanner and tracker use Fluent. Clear
stays compressed.

The [paired transport](../../scripts/camera_pair.py) saves original
H.264 or HEVC access units beginning at usable keys. The two private
`.video` files use the decoder pipe framing with numeric headers,
codec setup and packet bytes. Use the helper to replay them. Each file
is capped at 256 MiB and 9,000 packets. The manifest contains hashes
and aggregate live counters. The network-disabled CPU replay checks
both digests and feeds the same preview slot and Clear ring from
read-only files. It preserves PTS, DTS, durations, order and every
arrival relative to **one** monotonic start. Using the ordinary
per-file fixture clock here would discard the start difference.
Cross-feed timing uncertainty stays unknown.

For later isolated detector comparisons, reuse `Replay(root, config)`
with the same pair mounted read-only, independently of backend choice.
It implements the supervisor interface including the Clear recorder.
Keep new recording output separate. The SSH commands expose only a
CPU diagnostic. They cannot start USB, database jobs or a pilot.
See [verification](../../docs/services/camera/verification.md#private-paired-input).

## Offline smoke test

From the repository root, use Python 3.10 or newer. No installation,
network, services, devices, models or media files are needed.

```sh
cd services/camera
python3 -BS -m haven_camera.replay fixtures/smoke.json
python3 -BS -m unittest discover -s tests -p test_replay.py
```

The command writes one JSON report to stdout. The hand-authored
[smoke fixture](fixtures/smoke.json) uses seed 42 and configuration
revision 3. Expect six observations across four synthetic visits, one
reset and `comparison.passed` set to true. Exit codes are 0 for a match,
1 for a comparison failure and 2 for invalid input. The installed command
is `haven-camera-replay fixtures/smoke.json`.

## Camera settings v1

CAM-04b adds a local operator CLI. Settings v1 supports fixture replay
and opt-in shadow analysis. Both require dry-run delivery. The separate
[single-camera pilot](#single-camera-pilot) requires an explicit owner
and a pinned production revision. The CLI checks proposed capabilities
without opening a stream or executing a rule. The standalone replay
command still takes its revision label from the scenario.

From `services/camera`, install in a virtual environment and check the
synthetic [draft](fixtures/settings.yaml) against the separate
[host inventory](fixtures/inventory.yaml). Both commands work offline
after installation, without a database or credentials.

```sh
python -m pip install '.[api,test]'
haven-camera-settings schema
haven-camera-settings validate fixtures/settings.yaml --inventory fixtures/inventory.yaml
```

`schema` generates JSON Schema for both inputs, including capture units,
bounds, expected restart costs and preset overrides. `validate` reports
effective capture, score, `clear_replay`, `local_recording` and
`recorded_replay` settings in camera order.
The first example inherits a 64 MiB ring from its profile, sets five
samples/s explicitly and combines two masks. The second inherits a 12 s post-roll.

- Use one UTF-8 YAML document per file, up to 256 KiB, 16,384 nodes,
  24 levels and 128 characters per scalar. Use lowercase `true` and
  `false`. Unknown fields, tags, aliases and duplicate keys fail validation.
  IDs match `[a-z][a-z0-9_]{0,47}`.
- Pick `entry`, `driveway` or `panoramic_yard` directly, or define a
  shared profile with a unique ID and one of these bases. The schema
  version fixes the built-in defaults. Camera overrides win over profile
  settings. For object scores a zone can override the camera, then a
  matching home, away or sleeping mode can override the zone.
- Keep the inventory under operator control. Each camera and source
  reference must match exactly one binding. Declare the main stream
  for pre-roll, supported object and sound classes, and rate and memory
  caps. Host and camera masks always combine. Polygons use 3–32 normalized
  vertices with no repeated closing point, collinear turns or crossings.
  Dry-run rules must target a zone and supported object on that camera.
- The inventory alone accepts `secret_ref`, the name of an environment
  variable matching `HAVEN_CAMERA_SOURCE_[A-Z0-9_]{1,48}`. Provision its
  value outside the files and command line. Import and restore check
  availability for enabled sources. Revisions store symbolic source IDs.
  The inventory, secret references and values stay outside PostgreSQL.
  Neither YAML file accepts a raw endpoint, credential, recipient or grant.
  Shadow mode rejects `secret_ref`. Use the separate [RTSP inventory](#private-rtsp-inputs)
  and private file mount for supervised video.
- Audio defaults off. [Microphone analysis](#local-sound) needs its own binding.
  [Face replay](#private-face-replay) requires separate opt-in. Shadow rejects
  recognition. Automatic enrollment and audio storage remain unavailable.
  [Event media](#private-event-evidence) requires separate host and
  camera opt-ins.
  Settings commands never start capture, change a device or send a notification.

### Publish and restore

For a rehearsal, set `HAVEN_CAMERA_SETTINGS_DSN` privately to a disposable
PostgreSQL 15 database with an empty schema. Run `init` there to install
the [settings](haven_camera/settings.sql), [evidence](haven_camera/evidence.sql)
and [visit](haven_camera/visits.sql) tables. It is safe to repeat.
Read `status` before editing. The following sequence assumes a fresh
database and a verified synthetic baseline.

```sh
haven-camera-settings init
haven-camera-settings status
haven-camera-settings import fixtures/settings.yaml --inventory fixtures/inventory.yaml --name baseline --expected-revision 0
haven-camera-settings mark-good --expected-revision 1
trial=$(mktemp)
sed 's/detect_fps: 5/detect_fps: 8/' fixtures/settings.yaml > "$trial"
haven-camera-settings import "$trial" --inventory fixtures/inventory.yaml --name trial --expected-revision 1
haven-camera-settings export
haven-camera-settings restore --inventory fixtures/inventory.yaml --expected-revision 2
```

Each publish locks one state row, checks the expected revision and
commits an immutable document and active pointer together. `mark-good`
explicitly checkpoints the verified active revision. Restore revalidates
the checkpoint against current host limits and bindings, then publishes
a new revision. In this example revision 3 restores 1 and retains 2.
Restoring a removed or rebound camera, restarting a stopped input,
bringing back a removed or changed route, enabling or changing face
calibration, widening audio consent
or dropping an active mask requires a separately
reviewed import. A failed transaction leaves both pointers intact.
After a lost response, check `status` before any retry. Exit codes are
0 for success, 2 for invalid input or missing prerequisites, 3 for a
revision conflict and 4 for a database failure.

`export` prints an anonymized YAML template of the active settings.
It replaces local IDs, clears source references and polygon coordinates
and switches off cameras and sound. Rebind each source, redraw each
region and validate before importing. Keep the original local inventory
and database private for recovery.

Run `python -m unittest discover -s tests -v` with the extras above.
To include concurrent publication, rollback, immutability and CLI tests,
set `HAVEN_CAMERA_TEST_DSN` separately to a disposable PostgreSQL 15
database. Each test creates and drops a unique schema. The tests never
fall back to the operator DSN.

## Concurrent video ingest

CAM-04c adds an internal Python reader with an optional PyAV 16.1.0
dependency. From `services/camera`, run the following in a virtual
environment. The first suite generates temporary MPEG-2 video in Matroska
files. The second serves generated H.264 over RTSP on an ephemeral
loopback port. Neither needs a camera. No media leaves the host.

```sh
python -m pip install '.[video,api,test]'
python -m unittest discover -s tests -p test_ingest.py -v
HAVEN_CAMERA_TEST_LOOPBACK=1 python -m unittest discover -s tests -p test_rtsp.py -v
```

The [three-camera test](tests/test_ingest.py) encodes the frame number
in brightness at 10 frames/s. One input skips from 1.2 to 2.8 s, another
changes width from 64 to 96 pixels and the third keeps running. The
600 ms watchdog restarts only the stalled reader. Reopening the file
keeps its original playback clock. Both peers deliver frames during
the gap. The recovered stream starts a new epoch and rejects earlier
frames. The [loopback test](tests/test_rtsp.py) stalls two TCP sessions
and checks recovery for both stream roles. Timing depends on the host.

### Reader contract

- Build one [Supervisor](haven_camera/ingest.py) outside API workers.
  Use `async with Supervisor(streams) as capture` and one dispatcher
  calling `await capture.next()`. Delivery rotates among ready streams.
  A clean file end drains queued work once. The dispatcher receives
  `None` after all files finish or capture closes. Exiting cancels
  retries, clears queues and reaps decoder processes.
- The [worker](haven_camera/worker.py) owns a child through startup
  and shutdown, even if a timeout and a stop overlap. It discards
  pending writes, drains partial output and waits for exit and stdin
  closure before releasing a recovery slot. A timeout ends the work
  budget. Cleanup can take longer. A pipe failure during an otherwise
  successful exchange still reaches the caller.
- [fixture_streams](haven_camera/video.py) accepts validated settings,
  inventory and a mapping from `(source_ref, role)` to local `Path`
  objects for `.mkv` or `.ts` files. It skips disabled and legacy inputs, uses
  effective sample rates and binds the combined host and camera masks to
  both roles. A positive pre-roll requests a buffered main stream.
  The [shadow adapter](#private-rtsp-inputs) can also construct a
  `Stream` with a private RTSP endpoint in a `SecretStr`. Only literal
  private or loopback IPv4 addresses are accepted. Use a trusted network.
  The endpoint travels to the worker through stdin. Keep it out of logs,
  command arguments and portable configuration.
- Each unique camera and role gets one [decoder process](haven_camera/decoder.py).
  `sub` retains only the latest masked RGB24 frame, sampled at up to
  five frames/s by default. Sampling carries fractional intervals forward
  so 66/67 ms spacing can sustain 15 samples/s. `main` retains compressed packets in decode
  order, including PTS, DTS, time base, original duration ticks, keyframe
  flag and codec parameters.
  Check parameter changes and verify decoded dimensions before mapping a
  crop. Container dimensions can lag in-band changes. Audio is discarded.
  Buffered main packets stay inside capture. Only the low-level, unbuffered
  `Stream` diagnostic mode can return private compressed packets from
  `next()`. This mode rejects masks and must never feed downstream consumers.
- Default limits are 8 MiB per payload, 64 KiB of codec parameters and
  16 MiB per pending queue with at most 16 main packets. These bounds
  exclude native decoding, pipe buffers and items held by the dispatcher.
  Release items promptly. Use `capture.current(item)` after asynchronous
  work to reject expired items and obsolete epochs. A sequence gap can
  indicate lost packets. Inspect `capture.buffers[item.stream].counts`
  and the last 32 monotonic gap intervals in `gaps`.
- The default first-frame deadline is 8 s. Fresh progress renews a 3 s
  watchdog. Stalls, failures and live disconnects trigger exponential
  retry with jitter from 250 ms up to 30 s. Format changes and clock
  jumps also invalidate the previous epoch. Age checks run on receipt
  and dispatch with a default 1 s limit. UTC observation times estimate
  presentation relative to the first arrival in an epoch. They cannot
  measure delay upstream of the reader or prove the age of the first
  frame after an RTSP reconnect.

### Masked recovery

[Supervisor](haven_camera/ingest.py) uses the existing reader for all
internal reads. No recording, audio, HTTP endpoint or extra source
connection is enabled.

- `await capture.aligned(sub)` returns one masked main `Picture` or
  `None`. Pass a live sub frame from `next()`. This checks the camera,
  session, epochs, coverage and freshness again after decoding. The
  absolute difference plus both timing uncertainties must fit within
  `tolerance_ms` (default 80, maximum 250). [Face selection](#face-selection)
  requires separate calibration of the shared image plane.
- [Face selection](#face-selection) uses `capture.recover_batch` to
  prepare one disposable decoder during the preview wait. The child
  gets no packets until selection. It masks each requested picture at
  native resolution and transfers only the requested head rectangles.
  A failed crop never triggers a whole-picture retry.
- `await capture.recover(camera, start_ms, end_ms, emit)` selects
  presentation times in a half-open interval on the supervisor's
  monotonic clock. Use the trigger's `observed_ms` minus pre-roll for
  the start. Read the activity and post-roll as they arrive in subsequent
  windows. This reads available packets immediately. It cannot wait for
  future frames or recover overwritten history. It returns `Gap` intervals
  for missing coverage, disabled buffering, busy workers, reset or stop.
  An unknown packet duration establishes only the frame's millisecond.
  A reset or stop invalidates the whole request.
- The `emit(picture)` callback receives one packed, masked RGB24 image
  at a time. Consume promptly or hand it to a bounded queue. An async
  callback can wait for queue space within the recovery deadline.
  Keep the capture loop nonblocking. Recheck `capture.current(picture)` before
  using delayed results. The picture expires with its group of packets.
  Never bridge gaps by repeating an image.
- `await capture.stop(camera)` invalidates issued work, clears both
  roles and cancels and reaps their workers. Peers continue.
  `await capture.stop()` stops all cameras. Stops are idempotent.
  Stop before applying stronger masks and create new readers with the
  new settings. An earlier session's frames cannot be used in a new one.
  Callers must discard their own copies.

The [ring](haven_camera/ring.py) counts compressed bytes and codec
parameters against `ring_mib`. Each camera is also limited to 4,096
packets and `pre_roll_s + post_roll_s` seconds from arrival, including
after file end. Eviction removes dependent pictures with their keyframe.
Loss blocks new dependencies until another keyframe. A recovery plan
holds sequence numbers and starts each needed group at its keyframe.
The [worker](haven_camera/unpack.py) verifies the first decoded picture,
timestamps and dimensions before releasing selected pixels. Defaults
allow one job per camera, two concurrent jobs per supervisor and ten
seconds per job. Preparation, stills, clips and rewind share these slots.
A busy request returns immediately. Slots stay occupied through child
cleanup and are free during matching. Queued evidence gets first use of
the preview wait. A busy decoder can still leave gaps in either path.
Linux media children have a 1.5 GiB address-space ceiling each
and core dumps disabled. Budget separately for indexes, pipes, native
codecs, active RGB images and consumer queues.

The compressed ring can hold **unmasked** video. Set `pre_roll_s: 0`
to omit it. Keep capture off if the source must mask pixels before
they enter the host. Both roles must use the same normalized image
plane. [Masks](haven_camera/masking.py) black out polygon interiors
and edges at each decoded resolution. Quiet zones have no effect on
that exclusion.

For a measured variable-rate TCP feed, the operator can set
`packet_jitter_ms` on the physical RTSP input that supplies compressed
video. The default is 2 ms and the maximum is 100 ms. This controls the
allowed difference between the next decode timestamp and the previous
one plus its nominal duration. It can keep a valid decode chain through
variable timing, but can also miss a lost packet inside that tolerance.
Count tolerated deviations under `jitter`. Larger deviations, rejected
packets and resets still require a fresh keyframe. Keep missing
presentation intervals visible. This setting cannot calibrate streams
or change the requirements for face selection.

Paired fixture files must start at the same scene instant. Their first
presentation timestamps share a monotonic origin even with reordered
B-frames. For a private RTSP input, supply measured per-role
`Timing(delay_ms=..., uncertainty_ms=...)` relative to the decode clock.
The offset follows drift by up to 1 ms/s. Arrival jitter and timestamp
rounding add to uncertainty. An uncalibrated role has unknown uncertainty
and cannot provide an aligned pair. Physical timing remains unverified.

Run the [packet tests](tests/test_ring.py) and
[generated video tests](tests/test_recovery.py) with the video extra.

```sh
python -m unittest discover -s tests -p test_ring.py -v
PYTHONPATH=.:tests python -B -Walways::ResourceWarning -m unittest -v test_ingest test_recovery
```

The [shutdown checks](../../docs/services/camera/verification.md#decoder-shutdown)
include a one-frame file, a stalled reader and a blocked 2 MiB write.
Check stderr for unclosed transports and unobserved exceptions as well
as the test result. The [stream comparison](#compare-front-camera-sources-offline)
exercises timing-dependent cancellation on generated HEVC.

### Buffered Clear activity

[ClearReplay](haven_camera/clear_replay.py) provides the window checks
used by the [two-pass worker](#guarded-two-pass-worker). Use a single
supervisor with a buffered main input and an explicit
[common view](haven_camera/face_views.py) for that camera.
Matching dimensions alone cannot establish that the views agree.

1. Open one replay on the **current** Fluent trigger. Pass `pre_ms`,
   `tail_ms` and `skew_ms` explicitly. The skew margin pads both ends.
   Each padded side must fit one chunk. The replay keeps the trigger's
   timestamp and checks both reader sessions, epochs, sizes and masks.
2. Call `advance(end_ms)` with the exclusive end of ongoing activity on
   the supervisor clock. Drain `await replay.read(emit)` in one background
   consumer until it returns `None`. Repeat during activity. Each read
   attempts at most two seconds or half the ring duration, whichever is
   smaller. It leaves the skew margin at the growing end. The decoder
   can also need the preceding keyframe and intervening packets.
3. Use the same margins for neighboring activity. Pass the preceding
   activity's exclusive `previous_end_ms` at open. After the tail and
   enough quiet to rule out overlap with the next pre-roll, call
   `advance(end_ms, final=True, next_start_ms=...)` and drain again.
   Use `None` for an absent neighbor. The caller supplies the boundaries.
   Overlapping padded visits invalidate the result. A read never waits
   for future packets.
4. Consume one masked Clear picture at a time. Keep results private.
   Check each returned chunk's `gaps` and the final `replay.complete`.
   A late backlog, missing picture, busy slot or invalidated window
   prevents complete coverage. Discard provisional work on cancellation
   or failure. Never use interval coverage for paired selection.

Run the [generated tests](tests/test_clear_replay.py) with the video extra.
The [interval checks](../../docs/services/camera/verification.md#clear-activity-windows)
use small panoramas and full masked pictures.

```sh
PYTHONPATH=.:tests python -B -Walways::ResourceWarning -m unittest -v test_clear_replay
```

### Independent Clear tracks

[ClearTracks](haven_camera/clear_tracks.py) uses the same window and
`advance` calls. Choose it at onset for an offline scan. Pass the resolved
camera with the same masks and a CPU detector. The Fluent trigger supplies
timing only. The scanner and tracker start empty for each interval.

```python
tracks = ClearTracks(
    capture,
    plane,
    trigger,
    camera,
    detector,
    fps=10,
    pre_ms=pre,
    tail_ms=tail,
    skew_ms=skew,
)
tracks.advance(end_ms, final=True)
while chunk := await tracks.read(consume):
    if chunk.gaps:
        break
```

For ongoing activity drain at each advance as above. The first gap
ends tracking. Discard all provisional results after a failure,
cancellation or incomplete final window. The [guarded worker](#guarded-two-pass-worker)
uses the same tracker with private staging.

- The worker masks the native RGB plane before resizing to `plane.sub`,
  then masks the preview edges again. A preview must be smaller than
  the native picture and fit 8 MiB. Unselected pictures report coverage
  without sending pixels. Sampling follows presentation time across
  chunks. Each scan has the same 400 ms deadline as a live scan.
- `consume(frame)` receives the scan, tracking update and zero or more
  native views. Each view carries the Clear timestamp, track and segment
  key, absolute region and masked head. A weak match, a new segment
  or overlapping head regions cannot supply a view. Keep at most four
  regions of up to 2,097,152 pixels each per picture. Consume and
  release them promptly. There is no later lookup or nearest-frame retry.
- The worker holds one native RGB picture for the scan and crop request.
  A child and its pipe belong to one camera and reader epoch. The parent
  rechecks both sessions, view, masks and packet retention. The reply
  must match the exact packet sequence and requested rectangles.
  Track keys carry no names. The [visit replay consumer](#recognition-within-clear)
  can match a view inside this exchange.

With the video and detection extras, run the [generated checks](tests/test_clear_tracks.py).
For the [full-size comparison](tests/clear_comparison.py) on Linux, also
set `HAVEN_CAMERA_TEST_MODEL` to the [pinned SSD](#reproduce-the-benchmark).

```sh
PYTHONPATH=.:tests python -B -Walways::ResourceWarning -m unittest -v test_clear_tracks
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=3s 300s \
  python -B tests/clear_comparison.py
```

The [unpaced trials](../../docs/services/camera/verification.md#independent-clear-tracks)
compare 10 and 5 fps on the same moving passes. Keep 10 fps as the
reference. At 5 fps the returning walker lost all confirmed matches.

### Distant animals and vehicles

For a generated CPU trial, pass `detail=True` to `ClearTracks`. The
default stays off. [DetailMotion](haven_camera/clear_detail.py) looks
for two nearby changes on consecutive masked Clear previews. It can
request a region even when the ordinary scanner was quiet. Each
interval has its own motion history. Use a separate instance on
Fluent to test a trigger. Only the trigger time crosses to Clear.

- One search uses one square up to 512 pixels across from that exact
  native picture. Allow at most four searches per rolling second of
  source time. A preview containing a person keeps the usual head
  selection instead. No object search runs if neither animal nor
  vehicle is enabled. A search result never supplies a head.
- The preview and extra detector call share the 400 ms scan deadline.
  `frame.detail_region` gives the Clear rectangle or `None`.
  `frame.scan.calls` includes the extra call. The counters
  `detail_calls` and `detail_bytes` exclude head crops. A local
  search cannot rule out activity elsewhere.
- Use `tentative_type(track)` from the same module on a reliable
  Clear match. Replace any previous suggestion for that segment,
  including when this returns `None`. Keep the broad class if the
  evidence is incomplete or conflicting. The CPU detector retains
  bicycle, car, motorcycle, bus and truck in memory alongside the
  [animal categories](../../docs/services/camera/design.md#wildlife-encounters).
  History, APIs, rules and clients still use the broad vehicle class.

Run the [checks](tests/test_clear_detail.py) and [comparison](tests/detail_comparison.py)
with the same extras and `HAVEN_CAMERA_TEST_MODEL` as above.

```sh
PYTHONPATH=.:tests python -B -Walways::ResourceWarning -m unittest -v test_clear_detail
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=3s 480s \
  python -B tests/detail_comparison.py
```

Each JSON line compares one generated scene. `forced` means neither
Fluent gate opened and the experiment supplied a trigger for comparison.
Exclude those cases from event-driven gains. See the [measurements and
misses](../../docs/services/camera/verification.md#distant-objects).

### Paced replay capacity

Run the [Linux comparison](tests/replay_capacity.py) in `services/camera`
with the [pinned SSD and extras](#reproduce-the-benchmark). It generates
temporary transport streams and removes them after each codec. Allow
several minutes for the full matrix. Keep other benchmarks idle.

```sh
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=5s 1200s \
  python -B tests/replay_capacity.py > "$out/capacity.jsonl"
```

For a shorter run add `--codec hevc --case busy --cameras 1`.
Repeat `--case` to include more scenes. Check the moving return at
10 fps first. `--fps 5` changes Clear sampling only. Both feeds keep
their source cadence. The [results](../../docs/services/camera/verification.md#paced-replay-capacity)
use one or three independent supervisors and one CPU detector.
The test shares its FIFO between live and replay scans. The service
pool still admits Fluent alone. No live inputs, USB, matching, visit
writes or delivery.

Each JSON line reports one run. `fluent` omits the main reader.
`replay` adds the compressed ring and independently tracks a triggered
interval. `gate` also checks finer motion on Fluent. `search` adds
the native object searches on Clear. A missing replay means no window
opened. Require `complete` before using any replay result. Compare
per-pass confirmation and eligible views alongside latency. A lost
pass has no timing sample. `overwritten` excludes the one-second
reader warm-up. The raw preview counters include it.

#### Profile Clear replay

Use the same model and environment as above. The [test worker](tests/replay_worker.py)
compares one decode thread with four PyAV frame threads on the same
packets. Only Clear recovery changes. Fluent runs once per control.
The normal worker still uses one thread. The [comparison](../../docs/services/camera/verification.md#clear-decoder-threads)
lost coverage with both settings.

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
out=$(mktemp -d)
python -B tests/replay_capacity.py --cameras 1 --compare-threads \
  --case busy --profile-clear > "$out/profile.jsonl"
python -B tests/replay_capacity.py --cameras 1 --compare-threads \
  --case busy --case sustained --case stall > "$out/walks.jsonl"
python -B tests/replay_capacity.py --cameras 1 --compare-threads \
  --case bicycle --case weak_clutter --case car > "$out/objects.jsonl"
```

Use `--profile-clear` on short, complete walks. It adds child profiling
and a timing reply after each exchange. `clear_stages_s` sums wall
seconds in selected calls. `decode` measures time inside the decoder
call. Frame threads can keep running while the worker prepares a
preview or waits. `write` covers preview and crop writes. `reply`
includes the parent's scan and the round trip for crop selection.
The lock wait (`clear_wait_s`) and detector work (`inference_s.main`)
overlap that wait. Use unprofiled runs for capacity. For each successful
`chunks_ms` pair subtract the covered end from elapsed time to see how
far replay trails input. Exclude a failed chunk using `covered_ms`.

#### Separate Clear stages

Run this [CPU check](../../docs/services/camera/verification.md#separate-clear-stages)
on Linux with working local asyncio wake-ups and the pinned SSD. It
compares one camera at 10 fps on the short and sustained walks. Use
`--case sustained` for the 24 s trial alone.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=5s 480s \
  python -B tests/replay_capacity.py --stages > "$out/stages.jsonl"
```

Each group starts with Fluent alone. Fluent continues in both tests.

- `prepare` runs four decoder threads, masks native RGB, resizes and
  masks the preview, then transfers it to the parent. The parent replies
  immediately with an empty crop list. There is no Clear scan.
- `scan` uses the same generated file and the first validated four
  seconds of masked previews as a repeating test fixture. The fixture
  holds 40 RGB samples (76 MiB) in RAM. Each scan uses a current
  Clear packet, the shared CPU detector and independent Clear tracking.
  This omits decode, preview transfer, native crops and detail searches.

Read `cameras[0].stage` for each partial run. `stage_complete` means
the tested stage reached the end. Neither test can complete a replay.
Compare the per-chunk `service_ms` with the 2,000 ms of input it covers.
`under_load_fps` counts the 10 samples per source second in whole
validated chunks finished during input, divided by their service time.
It excludes initial fill and later drain. It is null with no such chunk.
Check lag, `unprocessed` samples, actual `scans`, gaps and Fluent
overwrites alongside detector queue times (`wait_ms`). The
`moving_bicycle` scores exclude the parked part of each walk.

#### Parallel Clear resize

Use the same Python environment and pinned model as for the
[separate stages](#separate-clear-stages). Run the two commands
sequentially. Use the unprofiled sustained walks for capacity.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python -B tests/replay_capacity.py --compare-resize > "$out/resize.jsonl"
python -B tests/replay_capacity.py --compare-resize --case busy \
  --profile-clear > "$out/resize-profile.jsonl"
```

For each codec and walk, read the four JSON lines in order. They cover
Fluent alone, two preparation runs with Fluent, then a separate scan
of ready Clear previews alongside Fluent. Both preparations use four
frame threads and reply with no crops. With `resize_bands=1` the
worker resizes the whole masked picture. With `resize_bands=4` four
additional threads resize horizontal bands of that picture in parallel.
The [parallel resize](haven_camera/clear_worker.py) requires tightly
packed RGB24, integer scaling and four equal output bands. It keeps
the masked native plane available for exact crops. Other layouts use
a whole-picture resize in the two-pass worker. Ordinary recovery
continues to use one decoder thread.

Each candidate preview must match the corresponding control bytes.
The first 40 replace the control in the same bounded fixture. Later
cycles must repeat exactly. The scan checks independent Clear matches
on those pixels. Use `clear_stages_s` in the short profile to compare
time spent in conversion and resize. See the [measurements](../../docs/services/camera/verification.md#parallel-clear-resize)
and run `PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_clear_tracks`
for mask boundaries, crop ownership, reordering and cancellation.

#### Native RGB allocation

On Linux with glibc, use the [same model and environment](#separate-clear-stages).
Run the [heap comparison](../../docs/services/camera/verification.md#native-rgb-allocation)
sequentially. Only the unprofiled sustained walks measure capacity.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
python -B tests/replay_capacity.py --compare-heap --case sustained > "$out/heap.jsonl"
python -B tests/replay_capacity.py --compare-heap --case busy \
  --profile-clear > "$out/heap-profile.jsonl"
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_clear_tracks
```

Each codec runs Fluent alone, two [four-band preparations](#parallel-clear-resize)
alongside Fluent and then the separate scan on the candidate pixels.
The control uses the default allocator. With `heap_reuse=true` the test
launcher sets both `MALLOC_MMAP_THRESHOLD_` and `MALLOC_TRIM_THRESHOLD_`
to 64 MiB for each new Clear recovery child only. This lets glibc keep
freed space for another 47.5 MiB RGB plane within the same two-second
chunk. It affects other allocations in that child too. The child
still converts, masks and releases each picture separately. No frame
cache or service setting changes.

Compare `unpack_minor_faults` and `unpack_system_s` across preparation
runs. These sum the last sampled Linux counters for each recovery
child. System CPU is included in `unpack_s`. In short profiles,
`native_minor_faults` and `clear_stages_s.native_system` measure
the calling thread during native conversion and masking. Compare with
the wall times `native_rgb` and `native_mask` and check `peak_mib`
for the cost of retaining pages. Require exact previews and crops,
10 previews/s and stable lag with Fluent on both codecs. This checks
preparation alone. See the [combined trial](#combined-clear-replay)
for the cost of scanning and cropping alongside preparation.

#### Dedicated Clear detector

Use Linux with glibc, working local asyncio wake-ups and the
[pinned CPU model](#reproduce-the-benchmark). Repeat the sustained
[comparison](../../docs/services/camera/verification.md#dedicated-clear-detector)
sequentially. Keep other benchmarks idle.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
for run in 1 2; do
  timeout --kill-after=5s 480s python -B tests/replay_capacity.py \
    --compare-detectors --case sustained > "$out/detectors-$run.jsonl" || break
done
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_detection
```

Each codec produces five lines. Fluent runs alone, then alongside
each [preparation](#native-rgb-allocation). Two separate scan runs
use the same 40 validated, masked Clear previews with fresh packet
stamps and independent trackers. With `cpu_sessions=1`, both streams
share a FIFO and one SSD session. With `cpu_sessions=2`, Clear gets
its own FIFO and a second copy of the same model. Each stream admits
one frame at a time including queueing. The 400 ms scan deadline
includes that wait. The [two-pass worker](#guarded-two-pass-worker) uses separate sessions.

Compare `stage.under_load_scans_s` in `cameras[0]` with the 10 scans/s
target. It uses the same whole chunks and elapsed service time as
`under_load_fps` but excludes quiet samples from the numerator. A
frame submitted with two regions counts as one scan and two model
calls. Check both streams' moving passes, Fluent overwrites, first
track and person p95, queue waits, lag and drain. Compare summed CPU
seconds, `peak_parent_threads` and `peak_mib` through drain. Timing
starts with models loaded. Ready scans omit Clear decode, resizing,
native crops and detail searches.

#### Combined Clear replay

Use the same Linux, glibc and [CPU model](#reproduce-the-benchmark)
setup as the dedicated detector check. Run sequentially with working
local asyncio wake-ups. Use only the generated files. The [results](../../docs/services/camera/verification.md#combined-clear-replay)
cover one camera at 10 samples/s on each codec.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
timeout --kill-after=5s 600s python -B tests/replay_capacity.py \
  --combined --case sustained > "$out/walk.jsonl"
for run in full repeat; do
  timeout --kill-after=5s 900s python -B tests/replay_capacity.py \
    --combined > "$out/$run.jsonl" || break
done
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_clear_tracks
```

The full command repeats the [paced cases](#paced-replay-capacity)
and adds sustained motion with optional native searches. Fluent alone
uses one model. With `combined=true`, a second CPU session serves
Clear. When activity triggers replay, the [test worker](tests/replay_worker.py)
uses four decoder threads, four resize bands and heap reuse. It prepares
at most one more picture while the parent scans the current preview.
Only the decoder thread exchanges previews, decisions and crops on
the pipe. Each reply must match the waiting sequence. Crops come
from that picture's masked native plane. Unsampled pictures still
count toward coverage. No repeated preview cache or service changes.

Compare `cameras[0].replay` across sustained runs. Read
`under_load_fps` and `covered_during_input_ms` alongside `chunks_ms`.
Each pair gives the source end and elapsed time when the chunk
finished. Count only validated chunks through `covered_ms`. Check
whether their difference keeps growing while motion continues.
Draining after input stops cannot establish sustained capacity alone.
Check moving bicycle matches separately from parked matches, both
person passes, live overwrites, and first track and person p95.
A stalled reader must leave replay incomplete with no final timing.
Compare gate and search results on the distant drawings and clutter.

#### Parallel Clear calls

Repeat [combined replay](#combined-clear-replay) on Linux with the
same [pinned CPU model](#reproduce-the-benchmark). Run the matrix
alone with working local asyncio wake-ups. It uses one generated
camera, 10 Clear samples/s and both codecs. The second command
repeats just the sustained walks.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
timeout --kill-after=5s 1500s python -B tests/replay_capacity.py \
  --combined --compare-calls > "$out/full.jsonl"
timeout --kill-after=5s 600s python -B tests/replay_capacity.py \
  --combined --compare-calls --case sustained > "$out/repeat.jsonl"
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_clear_tracks
```

Each full comparison emits 66 JSON lines. Fluent alone runs once per
quiet, busy and sustained case per codec. Each replay, gate or search
pair uses identical packets. HEVC runs serial first and H.264 runs
parallel first. Keep profiling separate. With `parallel_calls=true`,
two of the three CPU sessions serve Clear. Each two-image submission
still counts as one scan. `clear_pair_s` measures elapsed dispatch
time across those scans through drain. Both calls share the frame's
400 ms deadline. Results stay in input order. A failed, stale,
cancelled or late pair contributes no detections. Both native calls
must drain before another Clear submission. Fluent and single-image
detail searches keep their own existing behavior.

Check [the results](../../docs/services/camera/verification.md#parallel-clear-calls)
against the serial control. Compare moving passes, crop ownership,
useful search hits, Fluent first track and person p95, overwrites,
CPU and peak RSS. Check lag throughout input as well as time to
drain. Faster pairs alone cannot establish sustained capacity.
Only the [two-pass worker](#guarded-two-pass-worker) uses these extra sessions outside the comparison.

#### Clear worker reuse

Use the [parallel Clear calls](#parallel-clear-calls) setup, including
the pinned CPU model and working local asyncio wake-ups. Run these
commands sequentially in `services/camera`. The comparison instruments
the [same recovery slot](haven_camera/clear_recovery.py) as the two-pass worker.

```sh
out=$(mktemp -d)
export OPENBLAS_NUM_THREADS=1 PYTHONPATH=.
timeout --kill-after=5s 1500s python -B tests/replay_capacity.py \
  --combined --compare-workers > "$out/full.jsonl"
timeout --kill-after=5s 900s python -B tests/replay_capacity.py \
  --combined --compare-workers --case sustained > "$out/repeat.jsonl"
PYTHONPATH=.:tests python -B -m unittest -v \
  test_replay_reuse test_replay_capacity test_clear_tracks
```

The full comparison emits 66 rows and the sustained repeat emits ten.
Both Clear variants use parallel calls on the same generated input.
HEVC runs fresh children first and H.264 runs reuse first. Fluent
alone runs once per walk. With `worker_reuse=true`, the [test adapter](tests/replay_reuse.py)
holds one supervisor slot and one 10 s deadline from admission
through child exit. It accepts up to three consecutive two-second
chunks of one interval. Each chunk gets its own packet plan, decoder,
masks and lookahead. A gap or invalidation ends the interval.
Paired recognition and recording still use fresh children.

Check `recovery_ms` for child lifetimes including waits for input.
A complete 24 s walk uses twelve fresh children or four reused ones.
The per-chunk `service_ms` charges launch to the first chunk and
cleanup to the last, excluding waits for the next chunk. Compare
`chunks_ms` through drain, including lag at the same positions in
each group of three. Check moving matches, native crops, searches,
stalls, live overwrites, CPU and peak RSS alongside throughput.
See the [results](../../docs/services/camera/verification.md#clear-worker-reuse).

#### Compare Coral placement in two-pass replay

This [hardware benchmark](tests/coral_replay.py) requires a separately
approved USB trial. Use the [pinned worker and models](#runtime-and-model-pins)
and the [combined replay environment](#combined-clear-replay). It generates
one camera's input locally. It opens no endpoints, writes no visits and
leaves service configuration alone.

From `services/camera` with the camera environment active, set `worker` to
the Coral Python interpreter and `models` to the local model directory.

```sh
out=$(mktemp -d)
for scene in busy sustained; do
  OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tests python -B tests/coral_replay.py \
    --coral-python "$worker" --case "$scene" \
    --coral-model "$models/ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite" \
    --cpu-model "$models/ssd_mobilenet_v1_12.onnx" > "$out/$scene.jsonl" || break
done
```

Each line reports one placement on the same four- or 24-second walk.
The default order is CPU alone, Coral on Clear, Coral on Fluent, then a
single Coral shared by both. Repeat `--placement` to select the order.
Use `--mode replay` to omit optional native searches. The default is
`search` with HEVC Clear. The worker must confirm USB delegation before
the comparison starts. A USB failure cannot silently substitute CPU.

Compare `usb_calls`, `cpu_s`, `person_ms`, `report.overwritten` and
`report.replay` coverage, backlog and completion. CPU seconds include
the warm delegate process. Startup is measured separately. Check each
moving pass and label before interpreting speed. See the
[hardware results](../../docs/services/camera/verification.md#two-pass-coral-comparison).

#### Compare simultaneous motion

Run [overlap.py](tests/overlap.py) from `services/camera` with the
[combined replay environment](#combined-clear-replay) and the
[pinned CPU model](#reproduce-the-benchmark). Set `models` to the local
model directory. Use Linux with glibc and working local sockets for
asyncio. The default run needs no
USB device, endpoints, database, gallery or pilot. It opens independent
readers on the same generated packets and writes JSON lines to stdout.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tests python -B tests/overlap.py \
  --cpu-model "$models/ssd_mobilenet_v1_12.onnx" > "$out/overlap.jsonl"
```

One camera, then three together. Each group uses configured CPU,
then simulated Coral on Fluent, with [load counters](#private-load-counters)
off and on for each. Two competing CPU threads run through drain.
Each camera uses two CPU sessions for Clear with extra searches off.
Six repeats of a four-second walk give one 24-second activity window.
`--case busy` shortens the input to four seconds, often too short
to validate a full Clear chunk under load.

The simulation waits at least 18 ms per image and reuses pinned CPU
answers only for identical generated tiles. `sim_cpu_misses` counts
new crops requiring ONNX in the timed part. It tests queue behavior.
See [results and interpretation](../../docs/services/camera/verification.md#simultaneous-camera-activity)
for the limits of the comparison.

**Separately approved USB check.** With the [pinned worker and models](#runtime-and-model-pins)
available, use the command below once in place of the simulation.
Set `worker` to the worker interpreter. Both Coral paths and `--usb`
are required together. Four monitored rows compare the same generated
walk on CPU and one warm USB delegate for each camera count. A failed
start, reconnect, fallback or unused delegate invalidates the comparison.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tests python -B tests/overlap.py \
  --cpu-model "$models/ssd_mobilenet_v1_12.onnx" --usb \
  --coral-python "$worker" \
  --coral-model "$models/ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite" \
  > "$out/usb.jsonl"
```

Check every camera's `missed_passes`, `confirmed`, `overwritten` and
`gaps` before comparing `slowest_person` (worst observed confirmation
from first drawn visibility), `person_ms.samples` and `load` waits and
calls. An unconfirmed pass has no latency. Check Clear completion,
validated `under_load_fps`, backlog and `from_end_ms`. An interrupted
replay can have partial tracks and no finish time. Compare `cpu_s`
including child work, excluding model setup and separately reported
competing work. Follow the [hardware handoff](../../docs/next-steps.md#coral-load-check).

#### Timing combined replay

Use the same Linux setup and pinned model as [combined replay](#combined-clear-replay).
Run the [timing comparison](../../docs/services/camera/verification.md#combined-replay-delays)
on an otherwise idle test host with local asyncio wake-ups enabled.

```sh
out=$(mktemp -d)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=5s 600s \
  python -B tests/replay_capacity.py --combined --profile-clear \
  --case sustained > "$out/pairs.jsonl"
PYTHONPATH=.:tests python -B -m unittest -v test_replay_capacity test_clear_tracks
```

Each codec uses one generated 24 s walk. After Fluent alone, replay
the same packets twice without searches and twice with searches.
HEVC runs each control first. H.264 runs each profile first. Check
coverage and timing against the adjacent control. A null
`overlap_profile` means no instrumentation. An empty list means no
complete replay. Only this one-camera 10 fps case supports combined
profiling. The separate [serial timing](#profile-clear-replay)
still uses cProfile.

For a complete profile, match each row to the corresponding
`cameras[0].replay.service_ms` and `chunks_ms` entry. Use only
chunks validated by 24,000 ms to measure sustained throughput.

- `wall_ms` divides elapsed service time among child startup, packet
  decode, waiting for prepared pixels, preview transfer, scanning,
  choosing crops, the crop round trip, optional native search,
  receiving results, cleanup and remaining work. The pipe timings
  include copies and validation. The remainder includes sending
  compressed packets and acknowledgements.
- `work_ms` reports overlapping activity. Native conversion and masking
  precede resize and preview masking. `during_scan` measures how much
  preparation ran during regular scans. `first_wait` is part of
  `wall_ms.wait`. Never add these times to the chunk total.
- `clear_pair_scans` and `clear_pair_s` count two-image Clear submissions
  and their dispatch time through drain, a subset of `inference_s.main`.
  One pending frame can require two serial model calls. The optional
  native search uses a separate single-image submission.

### Private visit staging

[VisitReplay](haven_camera/visit_replay.py) is a staging queue for one
camera. The first pass owns the visit. Use the recovered [TrackRecorder](haven_camera/visit_tracks.py)
with the published inventory, its supervisor, the common view and a
separate Clear detector. Supply the [window margins](#buffered-clear-activity)
at construction. The [guarded worker](#guarded-two-pass-worker) supplies these inputs.

- After every committed Fluent update, including gaps and empty scans,
  call `queue.observe(video, update)`. Start with an empty scan. The
  first recorded match opens an interval on the current trigger. Later
  matches extend it during decoding. An empty scan with no remaining
  tracks closes it once there is room for both visits' margins.
  A quiet frame or a failed scan cannot prove departure.
- From one consumer call `await queue.process()` for each interval.
  Start draining during long activity. An empty queue or rejected
  interval returns `None`. Check `queue.counts`. Call `queue.expire()`
  during input silence and after catalog maintenance. Call `queue.stop()`
  on shutdown and await the consumer. The queue checks expiry on updates, reads and
  completion. It holds two intervals including work in progress.
  Each admits at most 512 original members and 8,192 Clear measurements.
  Work expires 28 seconds after its last confirmed activity, capped at
  the visit duration limit plus 28 seconds from the trigger.
- A private `StagedInterval` carries the visit and writer IDs, observed
  visit revision, settings and mask revisions, common view, Fluent
  trigger, exclusive activity end, padded coverage and expiry. Trigger
  and Clear timestamps carry their own reader sessions and epochs.
  Only confirmed Clear measurements retain track and segment keys.
  The default queue requests no heads. [Guarded matching](#recognition-within-clear)
  can add scalar decisions. Neither path retains pixels. Discard the
  candidate at expiry or loss of ownership. [Explicit publication](#atomic-visit-revisions)
  rechecks these bounds and the visit revision before changing history.

For the [generated checks](tests/test_visit_replay.py), use the
[worker reuse](#clear-worker-reuse) prerequisites, including the pinned
CPU model for the full-size case. Set `HAVEN_CAMERA_TEST_DSN` only to
a disposable PostgreSQL 15 database. Each test drops its own schema.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tests python -B -Walways::ResourceWarning \
  -m unittest -v test_visit_replay test_replay_reuse
```

See the [coverage checks and limits](../../docs/services/camera/verification.md#private-visit-staging).
The ordinary library reader uses a fresh supervised worker per chunk.
The pilot and capacity harness can reuse one for up to three chunks.

### Recognition within Clear

For the isolated [generated rehearsal](tests/visit_faces_smoke.py), pass
`recognize=True` to `VisitReplay`. This requires the recovered writer's
exclusive guard, enabled recognition and matching calibrated dimensions.
The queue uses that guard's [private matcher socket](haven_camera/face_socket.py)
and run UUID. Shadow cannot opt in. The [two-pass pilot](#guarded-two-pass-worker)
can start this queue in a supervisor. [Recorded reports](#recorded-reports)
use the same checks on a separate queue after closure.

- The Clear tracker selects the first safe view of each reliable person
  segment. A masked foot excludes the observation. Overlapping head
  regions block selection even for a weak neighbor or someone already
  identified. A new segment starts without a decision.
- Send one masked native head per request while its packet is retained.
  Up to four heads from the same picture share 750 ms inside the
  recovery deadline. Keep trying after poor views. Keep the highest
  quality unmatched view. A later identification after a usable miss
  is a conflict. Identification and uncertainty both end selection
  for that segment.
- Each entry in `StagedInterval.faces` points to the exact Clear
  observation in `observations`. It carries the reply, absolute native
  face bounds when usable, and model and gallery revisions. There is
  no Fluent face association. A completed interval can arrive after
  exit. The [live selector](#face-selection) still needs current paired
  views and a current track.
- Check `queue.counts` for `face_owner`, `face_timeout`,
  `face_unavailable` or `face_revision`. These failures withhold the
  whole interval. A valid no-face reply keeps the person anonymous.
  Even a usable miss above the review floor creates no review or photo
  on its own. See [review and deletion](#review-and-deletion-during-replay).

Use the [guarded matcher prerequisites](#rehearse-the-guarded-matcher)
and the [worker reuse](#clear-worker-reuse) environment. Run from the
repository root with the pinned CPU SSD in `HAVEN_CAMERA_TEST_MODEL`.

```sh
OPENBLAS_NUM_THREADS=1 services/camera/test-face-pilot.sh --visit-replay
```

The [checks](../../docs/services/camera/verification.md#recognition-within-clear)
use generated files, a disposable database and synthetic face outputs.
They require no camera, gallery files or running pilot.

### Atomic visit revisions

Camera 0.35.13 adds an explicit history write to the [staging queue](#private-visit-staging).
Use generated inputs and a disposable, initialized catalog only.
The two-pass pilot calls it on the same writer. Keep delivery off.
Shadow and writers authorized for agent delivery cannot publish a
Clear revision.

- Call `queue.publish(staged)` on the writer with the exact object
  returned by `await queue.process()`. Success returns the new visit
  revision. A stale, incomplete or unhelpful candidate returns `None`.
  Database errors propagate and roll back the write. The queue holds
  write state for at most two completed improvements, separately from
  the two decode slots. Release the result when finished.
- If the visit advanced, read `feed.detail(staged.visit_id)` again.
  For unrelated activity, retry with
  `queue.publish(staged, expected_revision=current["revision"])`.
  The writer compares the original observations, paths, membership and
  padded interval again under lock. Publication cannot reapply a
  successful revision, undo an owner edit or replace another Clear result.
- [ClearReport](haven_camera/visit_publication.py) uses independent measured
  paths and exact Clear face observations. Each track needs a path.
  Keep the original if coverage gets worse or nothing useful changes.
  An extra subject, more path points, supported animal detail, an
  identification or a usable unmatched view can improve the report.
  Defer replacements involving existing faces, spatial events, saved
  evidence or regrouping. The complete replacement must fit within
  the visit limit of 512 current observations.
- The [feed](haven_camera/visit_feed.py) exposes the new members and
  one history-only `amended` change together. The visit clock stays
  fixed. Read path pages again at the new revision. Neither a new
  arrival notice nor a review is generated. The original observations
  stay under visit retention. See [upgrade limits](EXTENDING.md#upgrade-or-revert)
  before changing readers.

Repeat the [publication checks](../../docs/services/camera/verification.md#atomic-visit-revisions)
with the staging prerequisites and the disposable database above.
Run the [guarded checks](#recognition-within-clear) separately for
the exact face and full-size cases.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:tests python -B -Walways::ResourceWarning \
  -m unittest -v test_visit_publication test_visit_replay test_visit_cleanup
```

### Review and deletion during replay

Camera 0.35.14 requires the [matching catalog and private listener](EXTENDING.md#upgrade-or-revert)
for the guarded rehearsal. Keep the pilot off. Follow the two test
commands above to repeat the [generated checks](../../docs/services/camera/verification.md#review-and-deletion-during-replay).

- A completed interval with face results needs the same model and gallery
  at commit. The writer sends a [pixel-free check](../../docs/services/face-recognition/README.md#private-track-matcher)
  after the SQL inserts. A busy, unavailable or outdated listener rolls
  back the entire interval. The original visit stays visible.
- Use a single writer for queue operations. `expire()` checks the catalog,
  both readers and ownership for queued, running and publishable work.
  `stop()` permanently closes the queue and drops its reports. Release
  any caller-held candidates too. Always check the return from `publish()`.
  Retry only an unchanged interval after rereading the visit.
- Only a closed visit with a current, verified full crop can offer
  [owner review](#review-generated-visits). The rehearsal explicitly
  saves generated pictures in a disposable volume for those checks.
  The queue itself still saves no media. Only the best eligible
  unmatched crop per unresolved track is offered, across segments.
- Erasing a Clear person removes their path and all hidden Fluent
  person paths in that interval, including across grouping edits.
  There is no reliable pairing between individual tracks. Other current
  subjects retain their own paths and reviews. Mask changes, pauses and
  history expiry cover both passes. Take a new [recovery checkpoint](#recover-a-history-backup)
  after any restriction, correction or erasure.

## Private event evidence

CAM-04e adds a private [PostgreSQL catalog](haven_camera/evidence.sql)
and [local store](haven_camera/evidence.py) for selected event media.
**Recording defaults off.** [Explicit private replay](#record-replay-evidence)
and the [single-camera pilot](#single-camera-pilot) can connect the worker
to storage. The supplied settings enable neither
kind. Shadow settings reject both save options. The [private visit route](../../docs/api-reference.md#private-camera-visits)
can serve eligible evidence in isolation. The legacy face
service keeps its own snapshots, gallery and vectors.

### Fixture settings and limits

For an isolated rehearsal, run `haven-camera-settings init` again on
the disposable settings database to add the catalog. Publish a new
revision against the current inventory before opening the store.
The host binding must allow each kind independently with `allow_stills`
and `allow_clips`. Both default to false. The camera must also be enabled,
have buffered main video and request each kind in its own `media` section.
For example, this draft requests stills only.

```yaml
media:
  save_stills: true
  save_clips: false
  max_bytes: 134217728
  unidentified: {seconds: 3600, max_bytes: 33554432}
  known: {seconds: 7200, max_bytes: 33554432}
  thumbnail: {seconds: 900, max_bytes: 8388608}
  clip: {seconds: 1800, max_bytes: 58720256}
```

- The defaults are one day and 256 MiB per kind, 1 GiB per camera.
  The inventory defaults to 4 GiB across all cameras (`media_bytes`)
  and a 2 GiB free-space floor (`reserve_bytes`). Tune these on a
  dedicated volume before any trial. Measure actual storage needs
  separately. Export drops recording options. Restore refuses to
  re-enable recording or increase enabled retention or quotas.
- `store.preview(camera, proposed_media)` reports current ready bytes,
  the proposed payload ceiling, files with shorter deadlines and bytes
  newly due now. Deadlines start at the source time. Publication can
  shorten existing lifetimes. A thumbnail expires by its parent's
  deadline. Lower caps block new writes above budget without evicting
  other evidence. Disabling a camera or media kind, changing masks or
  replacing the binding blocks affected files through expiry, even if
  the next revision restores the earlier settings.
- Quotas charge encoded bytes including pending writes and unlinks.
  The free-space check rounds up to whole blocks, budgets an extra
  block per file and checks again after sync. Handle `StoragePressure`
  as a warning and skip the optional write. Keep capture running.
  Concurrent external writers still need separate filesystem limits.

### Worker contract and recovery

Use a dedicated idle psycopg connection with `autocommit=True` per
worker, the published revision and matching inventory. Keep one local
Linux directory per catalog, owned by the worker with mode 0700, outside
any served tree. All workers must share this directory and its locks.
Use a temporary directory for tests. Keep bytes, paths and exceptions
containing filesystem details out of API responses and logs.

1. Construct `EvidenceStore(connection, root, inventory, revision)`.
   On startup call `store.reconcile()` before accepting work. On
   `RevisionConflict`, discard queued work and reopen against the new
   revision. Stop the old readers before changing their masks.
2. Request a still from a recovered main `Picture` with
   `store.save_still(picture, owners, current=check, thumbnail=True)`.
   Owners are a tuple of 1–64 opaque event UUIDs. Optionally specify
   `track_id`, `known=True` for the known snapshot policy and a
   half-open pixel crop (left, top, right, bottom). Both masks are
   reapplied before cropping and scaling. Stills and thumbnails use PNG.
3. For a contiguous interval use
   `store.save_clip(pictures, owners, current=check)`. The encoder
   accepts an iterator of recovered RGB pictures from one session,
   camera and epoch. Keep gaps in the event and split at missing
   coverage. Unknown durations, gaps within a clip and reordered
   frames are rejected. The MP4 has one lossless H.264 RGB stream,
   millisecond timestamps and no audio. This is a private storage
   format. Check client playback compatibility separately. Limits are
   30 seconds, 900 pictures per clip and 64 MiB per file.
4. Run encoding and storage outside the capture loop. Keep handoff
   queues bounded. The synchronous `check(picture)` must consult
   `capture.current(picture)` on the capture loop and reject cancelled
   jobs. A stale first frame aborts the whole write. The store reserves
   space in PostgreSQL, syncs and renames private files, then publishes
   the batch together. A successful write returns opaque evidence IDs.
   Internal `read(id, camera=..., owner=...)` rechecks expiry, integrity
   and revision. Event ownership confers no device access.
5. Call `store.sweep()` periodically even when recording is off.
   `erase_owner(uuid)` drops that link from all files and prevents its
   reuse. The last release removes the bytes. `erase(id)` removes the
   evidence for all owners, including any dependent thumbnail. Readers
   finish before cleanup marks rows unavailable and commits erasures.
   A failed unlink remains fenced for retry.
6. Keep the opaque `camera_evidence_erased` ledger separately backed up.
   Before using an older backup, [restore visit history](#recover-a-history-backup)
   with the latest ledger, reapply current restrictions and reconcile in isolation.
   It replays erasures, verifies file digests, removes incomplete,
   expired or damaged media and sweeps orphaned store files. Never
   point a restored catalog at another instance's working volume.

The [evidence tests](tests/test_evidence.py) use the video extra and
`HAVEN_CAMERA_TEST_DSN` described above. Shadow maintains its volume even with recording off.
The finite replay command maintains its private volume only during the run.

```sh
python -m unittest discover -s tests -p test_evidence.py -v
```

## Motion and CPU detection

CAM-05a adds a [scanner](haven_camera/detection.py) for masked substream
samples. Use the [benchmark](haven_camera/benchmark.py) to run the same
[generated panorama](haven_camera/panorama.py) through six scan policies.
It needs no camera, capture process, database, Coral, network or external
media. The package contains no weights and never downloads them.

### Reproduce the benchmark

In a Python 3.10 virtual environment, install the detection extra from
`services/camera`. Provision a local copy of the Apache-2.0
[ONNX Model Zoo SSD MobileNet V1](https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12)
[opset 12 file](https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12/resolve/019281f3fcb151a90e491f3b2f0273f9f31bd6be/ssd_mobilenet_v1_12.onnx).
The [CPU adapter](haven_camera/cpu.py) checks the SHA-256 before loading
the same bytes into ONNX Runtime. Keep the local file for repeat runs.

```sh
python -m pip install '.[detection,video,api,test]'
export HAVEN_CAMERA_TEST_MODEL=/path/to/ssd_mobilenet_v1_12.onnx
echo "b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058  $HAVEN_CAMERA_TEST_MODEL" | sha256sum --check
haven-camera-benchmark "$HAVEN_CAMERA_TEST_MODEL" > cpu.json
python -m unittest discover -s tests -p test_detection.py -v
```

The [results](../../docs/services/camera/verification.md#cpu-detection-baseline)
separate misses on scanned frames, boxes skipped by the gate, unsupported
labels and false positives. The tests use recorded outputs as well as
the real model when `HAVEN_CAMERA_TEST_MODEL` is set. The optional video
test decodes a generated H.264 stream. The standard-library JSON replay
continues to use only its recorded boxes.

### Scanner contract

- The default detector preference stays `fixture`. For a CPU rehearsal
  set `detector: {preferred: cpu, layout: tiles}` on the fixture camera.
  Validation reports the intersection of model and host labels. The
  [COCO categories](https://github.com/tensorflow/models/blob/master/research/object_detection/data/mscoco_label_map.pbtxt)
  used are person (1), vehicle (bicycle, car, motorcycle, bus and truck)
  and animal (16–25). Other IDs are ignored. A package rule cannot use
  this model. Settings validation neither loads weights nor starts a worker.
- Construct one `CpuDetector(local_path)` outside the capture loop. Share
  it serially across cameras on one event loop. One inference at a time
  uses [ONNX Runtime](https://onnxruntime.ai/docs/api/python/api_summary.html)
  1.23.2 with the CPU provider and four intra-op threads. Give each enabled
  camera its own `Scanner(effective_camera, backend)` for the session.
  Pass a masked `sub` sample from the reader to
  `await scanner.scan(sub, current=capture.current, deadline=end)`.
  Use an absolute `asyncio.get_running_loop().time()` deadline in seconds
  covering preparation and all tiles. Keep dispatch queues bounded.
- The scanner reapplies both masks and compares a 160 by 90 luma
  thumbnail against the last successful scan. Default `delta: 20`
  is the minimum absolute change on a 0–255 scale. Default
  `fraction: 0.005` requires at least 0.5% changed pixels. Scan the
  first sample of each epoch and repeat full coverage every
  `periodic_ms: 1000` of observation time even during motion.
  Set `motion: false` to scan every sample. A `quiet` result has zero
  calls and says nothing about whether a subject is still present.
- `layout: whole` fits the entire picture into the model square.
  `tiles` fits left and right crops covering 9/16 of the width each.
  Both use centered padding, bicubic resize and RGB bytes. A
  `RegionDetector` returns normalized left, top, right, bottom edges in
  its padded square. The scanner removes padding, clips, projects into
  the original frame, applies the effective camera score floor and keeps
  the highest score among overlapping same-class boxes at IoU ≥ 0.5.
  The result carries timestamps, epoch, producer manifest, reason and
  boxes without pixels. Recheck the original sample before delayed use.
- A timeout, busy worker, stale sample, cancellation or backend error
  invalidates the entire scan. Report lost coverage. Cancellation
  requests native termination and the slot stays busy until completion.
  If `healthy()` fails, recreate the detector and its scanners. Call
  `scanner.stop()` alongside capture stop and before replacing settings.
  This cancels outstanding work and clears motion history. Keep previous
  fixture settings for rollback. See [shadow service](#shadow-service) for integration.

### Local motion trial

The [example](fixtures/motion/settings.yaml) requests ten preview samples
per second, a 15-second rewind target, eight extra seconds of packet
retention and a 64 MiB compressed limit. An expiring keyframe can take
its dependent frames with it. Actual coverage depends on keyframe spacing,
bitrate and loss. No recording or face recognition is enabled.

With `detector.activity` present, [local motion](haven_camera/motion.py)
uses the same masked 160 × 90 thumbnail, brightness delta and global
fraction as the existing scanner. It discards isolated changes and also
checks overlapping 10 × 10 cells on a five-pixel stride. The example
requires 12 neighboring changed pixels in a cell. A uniform brightness
step requests one scan. A motion window starts before inference and
renews until `quiet_ms` without movement, eight seconds by default.
Each `segment_s` boundary starts another diagnostic interval in that window.
The scanner and tracker keep running across it. Visit closure, clip
limits and evidence retention have separate policies.

Periodic scans still run. A person or animal candidate earns up to two
seconds of follow-up checks, renewable on another candidate. Exact
consecutive repeats cannot confirm a new sighting. `focus: true` requires
`layout: whole`. It keeps the full scene and adds one full-height crop
about 1.25 times as wide as it is tall when that fits. With two distant
motion peaks, switch sides unless the last crop found a box the overview
missed. In that case follow the nearer peak once, then switch. This
applies equally to all enabled classes. A higher score for the same box
doesn't earn another look. The opportunity expires on the next preview,
after 500 ms, at the end of the motion window or on an epoch change,
whichever comes first. Both calls share a deadline, masks and
camera-plane deduplication. Motion alone cannot write a person visit,
establish identity or generate an unknown-face review.

The [read-only trial](haven_camera/motion_trial.py)
takes one enabled CPU shadow camera and the paired video endpoints for
the same host. Use a trusted isolated network, a read-only installation,
disabled swap and core dumps, and no persistent console logging. Copy
[both example files](fixtures/motion) into a private configuration directory.
The sample has no exclusions. Apply the reviewed masks first and respect
pauses. The [sample inventory](fixtures/motion/inventory.yaml) allows
75 ms of packet jitter for one measured feed. Omit that override unless
measured. Give the process a private directory with two regular files,
`sub` and `main`, each containing one private RTSP URL. Keep these files
out of source control. Never type a URL into a command or dashboard.

```sh
timeout --kill-after=3s 306s python -B -m haven_camera.motion_trial \
  --config /private/trial --endpoints /private/streams \
  --model /models/ssd_mobilenet_v1_12.onnx --seconds 300
```

Set both limits inside the authorized window. The program accepts up to
1,800 seconds and exits early after 25 seconds without healthy paired
readers. Stop with Ctrl+C. Remove trial-only secrets after shutdown.
There is no database, broker, HA client, audio, gallery or media writer.
The same [analysis function](haven_camera/shadow.py) drives the service.

- Every five seconds, check `healthy`, `buffer_ms`, ring drops and
  `rewind`. A successful rewind decodes one dependent main picture at
  least the requested interval behind the newest packet and discards it.
  This tests a point in the buffer. Gaps can remain elsewhere.
- `recent` counts activity since the previous report. `person_start`,
  `person_weak`, `person_ambiguous`, `person_below_start` and
  `person_match` separate association outcomes. `person_frames` counts
  frames with at least one reliable match. Divide `person_latency_ms`
  by that count for mean reader-arrival to decision time. Upstream camera
  delay is unknown.
- `activity` reports each segment with a run-local window number, offsets
  in milliseconds from the start of that window, gaps and the longest
  consecutive stretch of frames with a matched person. Several people
  can contribute to one stretch. Exit success checks transport, rewind
  and scanning. Compare visits with independent ground truth separately.
  See [trial results](../../docs/services/camera/verification.md#direct-motion-trial).

### Compare front camera sources offline

For the [stream choice](../../docs/services/camera/design.md#choosing-a-stream-for-the-front-camera)
review, run the [generated comparison](tests/stream_choice.py) from
`services/camera` with the [pinned SSD and Python extras](#reproduce-the-benchmark).
The script uses in-memory drawings, local CPU inference and disposable
decoders. It opens no camera, network connection, gallery or database.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=3s 360s \
  python -B tests/stream_choice.py --original
```

Compare eligible sample indices with and without competing motion.
Preparation times exclude scanning. Cancelled timing samples run again
under the supervisor watchdog to measure completion cost. Empty preview
features isolate row recovery. See [measurements and limits](../../docs/services/camera/verification.md#front-stream-comparison).

For the [Fluent focus trace](../../docs/services/camera/verification.md#fluent-focus-trace)
alone, use the same environment. This mode skips HEVC, startup and
timing probes. It writes one JSON line per run. The optional `jq`
command prints just the pass counts.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=3s 180s \
  python -B tests/stream_choice.py --fluent-trace --original > fluent.jsonl
jq -c '{texture,pause,bicycle,passes}' fluent.jsonl
```

Each texture has a return with a pause and one that ends while moving.
Each pair uses the same H.264 packets and freezes only the bicycle side
for the parked control. `samples` uses zero-based indices at 100 ms
intervals. `views` lists the full scan first, then any close view.
Each gives the horizontal pixel span, whether it covers the drawn
torso center and the best person score there before filtering. A null
score means no such box. An empty list means no scan. `people` records
the surviving boxes on that walker and how the tracker associated them.
Track and segment starts refer to sample indices. Eligibility only
checks for a grouping key. No face service runs.

Omit `--original` for the current policy. To compare both on identical
Fluent frames, including the [additional scenes](../../docs/services/camera/verification.md#fluent-second-look),
run the following from the same directory.

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=. timeout --kill-after=3s 240s \
  python -B tests/focus_comparison.py > focus.jsonl
```

The [comparison](tests/focus_comparison.py) checks scan reasons and
call counts on every preview. Each JSON line compares one case.
`moving_return` covers samples 21–32 with or without a later pause.
`longest` counts adjacent reliable matches on the same track and segment.
`first_ms` measures observation time since appearance. A null value
means no confirmation. `scan_ms` measures elapsed time for scanning
and tracking. `cpu_s` totals process CPU time across threads for that
work. Both exclude decoding, drawing and scoring.
To exercise the same drawings through the shadow reader, tracker and
private history, run the [Fluent visit checks](#fluent-visits-on-loopback).

### Video-only walk diagnostic

The [walk mode](haven_camera/walk.py) of the local motion trial measures
relative timing and optionally counts supervised head crops. The original
command above still checks rewind without calibration. Walk mode skips
that full-picture rewind and never starts the pilot, a gallery client,
any writer or an audio reader.

Use the [real front-camera walk](../../docs/services/camera/operator.md#video-only-walk).

**Interpreting the results**

- `--verified-upright-view SUB_W SUB_H MAIN_W MAIN_H` attests that the
  operator verified the same upright field, crop and seam. Both sizes are
  checked at runtime. The program cannot verify optics. This flag selects
  the timing check, with a limit of 180 seconds. No timing values are
  needed. A local settings or inventory change, wrong size or reader reset
  invalidates the run. There is no live settings subscription.
- [Timing](haven_camera/walk_timing.py) uses raw reader arrivals and moving
  light and dark edges on four masked rows, independently of detection
  boxes and configured delays. It searches within 350 ms on either side,
  requiring unique crossings of at least two features through three main
  samples per burst. The rolling window holds up to 48 preview feature
  sets. Up to 12 pending bursts retain their own window references in RAM.
  The supervisor returns only the requested masked strips. A nearby
  keyframe can shorten the decode. Crop work goes first when the decoder
  is free. Long passes can displace timing work. The walk applies the
  750 ms batch deadline to each timing attempt. If fewer than two
  estimates survive, a missed deadline gives reason `timeout`.
  Compare `timeouts` with `inconclusive` (completed samples without a
  unique estimate) and `incomplete` (missing pictures). A timeout gives
  no evidence of relative delay or absence of movement.
- Positive `walk.timing.main_minus_sub_ms` means main arrived later.
  The median and `uncertainty_ms` reflect observed spread, two preview
  pixels of localization error and rounding. These are estimates under
  roughly linear horizontal movement. Similar patterns, occlusion, frame
  reordering or traffic can mislead them. Fewer than two usable bursts,
  more than 40 ms between burst estimates or uncertainty over 80 ms
  yields `insufficient`. A still scene or repeated crossing cannot establish
  timing. No result changes settings or gives either stream's absolute delay.
- Add `--crops` only with independently reviewed `timing` for both physical
  inputs and approval to handle masked regions. The [pilot timing checks](#face-selection)
  apply before opening the readers. The same selector waits 220 ms and
  has 750 ms to finish a batch. The 80 ms alignment limit includes both
  frame errors. The local sink counts deliveries and discards the bytes.
  No image quality or identity is inferred. `timing_agrees` checks whether
  the measured and supplied relative delay intervals overlap.
- Check `eligible_tracks`, `tracks_without_crop`, `delivered`, selector
  refusals, packet and scan gaps, pending work and timeouts. Compare
  `batch_ms` after the wait with `arrival_to_crop_ms` from preview receipt.
  `resources` gives combined CPU seconds and separate parent and largest
  child peak RSS. Exit success requires healthy inputs, scans and a timing
  estimate. Crop mode also requires agreement and delivery for every
  eligible track, with at least one delivery. A pass missed by the
  detector never enters that denominator. Compare with the observed walks.

#### One-login front walk

For a front-camera walk, follow the
[operator instructions](../../docs/services/camera/operator.md#one-login-for-the-front-camera).
The walker runs just `services/camera/walk` after operator preparation.
The [launcher](walk) runs a disposable read-only Linux CPU container
with no swap, core dumps or Docker logs. The [operator](haven_camera/front_walk.py)
pins the approved LAN IPv4 address in the process. A single interactive
login supplies credentials over a container-local Unix socket. Only the
selected URLs are created for standalone Reolink channel one on port 554.
The private tmpfs files are removed before reading. No head crop option.

The operator must choose a mode at preparation. Both use the same
checked connections throughout the run and refuse reversed roles.

- `fluent` checks 1536 × 432 and tracks on that one feed. It sets
  pre-roll to zero in memory and resolves just `sub`, even with the
  paired example profile. It never starts a Clear reader, packet ring,
  rewind, timing probe or face selector. A completed run means the
  reader stayed healthy and the detector scanned. Check the counts to
  determine which observed passes had matches.
- `paired` also checks Clear at 7680 × 2160 and requires a relative
  timing estimate for success. An insufficient estimate leaves the
  tracking counts available.

Compare `walk.motion_windows` and `walk.person_windows` with the actual
passes. A person window has at least one matched frame, even if it spans
several activity segments. A single person can start several tracks.
Use the `activity` rows for matched frames and longest runs. The reader's
`sub.overwritten` includes `startup_overwrites` while waiting for readiness.
`walk.preview_overwrites` counts replacements during observation.
`walk.scan_gaps` counts failed analysis separately. Neither counts
frames deliberately skipped by the sampling rate.

Only in the paired front check, the main reader skips dependent
packets before the first keyframe. It counts them as `before_keyframe`
and counts changes to provisional codec parameters as
`startup_parameters`. They cannot extend the opening deadline or
contribute to the timing window. Geometry, codec, pixel format or time
base changes still reset the reader. After the first keyframe, any
format change, including new parameters, stops the walk. The operator
sees changed field names without private header contents.

The walk cue requires two samples per feed, healthy readers and a
completed detector scan. The opening deadline is eight seconds.
Observation lasts up to 140 seconds with a 155-second session timeout
and a 165-second hard stop from login. Ctrl+C or loss of the login
connection cancels the session. Opening the login prompt alone cannot
start a reader. See [paired startup](../../docs/services/camera/verification.md#one-login-front-walk)
and the [previous physical result](../../docs/services/camera/verification.md#live-one-login-walk).

### Offline alignment and crop check

Use the [kit environment](EXTENDING.md#first-run) with the video and
detection extras. From `services/camera`, run the generated check in a
fresh Linux process. No network, model, gallery or settings are needed.

```sh
export OPENBLAS_NUM_THREADS=1
timeout --kill-after=3s 60s python -B -m haven_camera.kit alignment
timeout --kill-after=3s 90s python -B -m haven_camera.kit alignment --hevc
python -B -m unittest discover -s tests -p test_alignment.py -v
```

[The generator](haven_camera/alignment_fixture.py) draws both views on
one upright panorama. It makes two four-second H.264 files in a private
temporary directory and removes them on normal exit. `--hevc` generates
the 7680 × 2160 main stream with libx265 instead. The preview stays H.264.
Neither command accepts streams or settings. Each of six passes has a 15 s limit, one latest
preview, a five-second, 8 MiB packet ring and one active recovery job.
The outer timeout covers generation, native libraries and shutdown.
The [benchmark](haven_camera/alignment_benchmark.py) uses the motion
trial's window reports, scanner and tracker with a painted-shape detector.
It gives the real selector an in-memory marker reader in the matcher
slot. No face query, visit, retained crop, alert or settings write occurs.

- `results.timing` measures main minus preview arrival time at the same
  moving marker positions. Positive means the main picture arrives later.
  Null means insufficient evidence. A stopped or competing marker cannot
  establish timing. The uncertainty describes this fixture only.
- `measurements.first` uses the current pilot selector. `selector` keeps
  the original whole-picture comparison, one recovery per preview.
  `shared` decodes each required keyframe prefix once per batch. `latest`
  tries just the newest pending preview. Every pass uses a 220 ms wait,
  a 750 ms batch deadline and an 80 ms alignment budget including both
  timestamp errors. Packet jitter cannot enlarge it.
- `cropped` shares decoding, masks the full native RGB plane inside the
  child and returns only distinct requested regions. `prepared` starts
  that single-use child during the wait. `first` adds a scheduling rule.
  When someone in the batch has no decision, take one aligned view per
  person with the fewest packets to decode from a keyframe. Ties prefer
  the latest preview. Later batches can still try three views per person.
  Compare track coverage as well as the number of useful views.
- For all six passes, `received_rgb_bytes` counts RGB bytes delivered
  to the parent and `full_picture_rgb_bytes` gives the cost for those
  same pictures at full size. Both omit partial transfers, compressed
  input and protocol headers.
- Compare `eligible_tracks`, `tracks_without_crop` and `unique_usable_crops`.
  `useful_views_per_track` lists counts in order of first eligibility.
  Check the short pass and both sides of the reset. Count each correct
  frame code visible inside the owned region once. A decoded picture
  can still lose its track or miss the deadline.
  Inspect gaps, stale samples, superseded work and timeouts separately.
  A successful exit means the measurement ran. Zero usable views is a
  coverage failure even when the decoder reports no errors.
- `batch_ms` includes unsuccessful drains and cancellation cleanup.
  `crop_ms` measures the parent's checks and any remaining copy after
  receipt. Decoder masking and extraction are included in `batch_ms`.
  `arrival_to_crop_ms` covers successful views from preview receipt.
  Empty percentiles are null. Compare process and largest child peak RSS
  separately. See [the baseline](../../docs/services/camera/verification.md#paired-timing-and-crop-cost)
  and [the supervised comparison](../../docs/services/camera/verification.md#supervised-decoder-crops).

**Before a separately approved camera trial**, repeat the offline check
on the intended host. Verify the actual common field, orientation, masks
and seam independently. Equal aspect ratios alone are insufficient.
Use the [video-only walk diagnostic](#video-only-walk-diagnostic) for
a separately authorized timing check. Never transfer synthetic offsets,
automate calibration or enable the pilot from this result.

## USB Coral worker

The [local scheduler](haven_camera/coral.py) shares one USB
accelerator and one ONNX fallback. The [optional image](#coral-image-and-device-free-check)
adds the worker runtime. Select `detector: {preferred: coral_usb, layout: tiles}`
on all enabled shadow video cameras to request it. In the
[guarded two-pass worker](#guarded-two-pass-worker) this preference
applies to Fluent alone. Keep USB trials separate from offline checks.
The scanner applies the same masks, transforms, score floor and class
filter on either backend. Both SSD adapters preserve the same animal
and vehicle subtypes on detections. YAML cannot select a device, program, model
file or download. The default remains `fixture`.

### Runtime and model pins

Keep the parent on the camera package's `detection` extra. The
[worker and runtime manifest](haven_camera/edgetpu.py) run in a separate
Linux x86-64 CPython 3.9.23 environment. The worker needs ctypes, NumPy
1.26.4 and tflite-runtime 2.11.0. The tested standard-clock host package
is `libedgetpu1-std` 16.0 with `libedgetpu.so.1` reporting runtime 14.
See [Coral setup](https://coral.ai/docs/accelerator/get-started/) and the
[local compatibility check](../../docs/services/camera/verification.md#usb-coral-results).
The worker checks the SHA-256 of
`/usr/lib/x86_64-linux-gnu/libedgetpu.so.1` against the standard-clock
binary before loading it. The kit manifest includes the digest.

Use the SSD MobileNet V1 pair on [Coral's model page](https://coral.ai/models/object-detection/)
from the [Apache-2.0 test repository](https://github.com/google-coral/test_data).
Provision local copies separately. These are demonstration weights.

| Artifact | SHA-256 |
|---|---|
| [Compiled USB model](https://raw.githubusercontent.com/google-coral/test_data/master/ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite) | `90ea0ccfbe524ce877f794d59b61476a8ca9eac675becca55f47618029be4a87` |
| [Matching CPU control](https://raw.githubusercontent.com/google-coral/test_data/master/ssd_mobilenet_v1_coco_quant_postprocess.tflite) | `020d9f0a3e8b84e13cb1dbe70a756ef4dd5884bfc50e77f43c7bac84e791dd9d` |
| [Labels embedded in each model](https://raw.githubusercontent.com/google-coral/test_data/master/coco_labels.txt) | `dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1` |

The worker checks the model bytes before native loading. Both accept a
300 by 300 RGB square with uint8 scale 1/128 and zero point 128. COCO
indices here start at zero. The [parent adapter](haven_camera/tflite.py)
adds one before using the ONNX label map. Neither model covers parcels.
The USB worker requires `usb:0`, checks delegation of the compiled
operation and runs a black frame before acknowledging `haven-ssd/1`.
Two dequantizations and detection postprocessing remain on the CPU.
One numbered request carries 270,000 RGB bytes. Only the matching reply
with up to 20 rows is accepted. A broken pipe or timeout retires the
process. Stderr and the parent's environment stay out of the protocol.

### Coral image and device-free check

The default BuildKit target stays CPU only. The `coral` target in the
[Dockerfile](Dockerfile) adds libusb, the standard-clock library from
[Google's runtime archive](https://github.com/google-coral/libedgetpu/releases/tag/release-grouper)
and a separate [CPython build](https://github.com/astral-sh/python-build-standalone/releases/tag/20250818)
under `/opt/coral`. The build verifies both archives and the
[worker wheels](coral-requirements.txt). It runs `edgetpu.py --check-runtime`
offline as UID 1883 to check the native imports and library version.
No models, device rules or host drivers are installed. The Python 3.11
parent keeps its own NumPy and ONNX Runtime.

**Local testing only.** The 20221024 binary archive's `libedgetpu/LICENSE`
defers to any applicable Google agreement. Otherwise it grants only
revocable, non-transferable testing use. The model licenses do not cover
the binary. The [image check](tests/coral_smoke.py) verifies the reviewed
notice at `/opt/coral/libedgetpu.LICENSE`. Keep Coral out of rollout and
redistribution unless applicable terms permit the intended use and the
[unsupported Python 3.9](https://devguide.python.org/versions/#unsupported-versions)
dependency is resolved. Keep the CPU image available independently.

From the repository root with the [isolated image check](#isolated-image-check)
prerequisites, supply the pinned ONNX file and a directory containing both
TFLite files above. Leave agent, sound, RTSP and rollback test options unset.
The build needs the public artifacts or their build cache. The test runs
offline without the USB overlay.

```sh
docker build --target coral -t havencore-camera:0.35.18-coral services/camera
HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx \
HAVEN_CAMERA_TEST_CORAL=/absolute/path/to/tflite-pair \
  services/camera/test-shadow.sh havencore-camera:0.35.18-coral
```

The [image test](tests/coral_smoke.py) checks the model pair, the TFLite
CPU control, simulated loss and address changes and the real ONNX fallback.
The shadow service then uses the unmodified worker with no USB device.
See [results and limits](../../docs/services/camera/verification.md#coral-image-and-fallback).

### Scoped USB for an approved trial

Only the optional [Coral overlay](../../compose.camera-coral.yaml) adds
USB access to `camera-shadow`. The whole container shares this access,
including its private API process. No other service receives it. Keep
the overlay out of ordinary builds and device-free checks.

1. On an approved Linux trial host, reserve a dedicated `haven-coral`
   group and one physical USB port. Review the [udev example](99-haven-camera-coral.rules.example)
   before installation. Replace `CHOSEN_PORT` with the exact kernel port
   on that host. Check both firmware states. The rule matches USB device
   IDs `1a6e:089a` and `18d1:9302` and gives the group read/write access.
   Check for conflicting permissions and rules.
2. Keep a root-owned directory `/dev/haven-camera-coral` on the same
   devtmpfs as the USB nodes, mode 0755. Ensure it exists on each boot
   before starting the container. The rule hard-links the approved node
   under its three-digit bus and address, then removes that link on
   disconnect. Keep the directory itself in place, even when empty.
   Verify that no other devices or stale links appear there.
3. Set `HAVEN_CAMERA_CORAL_GID` to the dedicated numeric GID for Compose.
   The overlay selects the Coral target and mounts only this filtered
   directory read-only at `/dev/bus/usb`. The [device rule](https://docs.docker.com/reference/cli/docker/container/run/#using-dynamically-created-devices---device-cgroup-rule)
   allows read/write on USB major 189 across changing minors. The host
   filter and group permissions enforce the device scope. Never mount
   the host USB tree, grant node creation or use privileged mode.
4. Supply both the ONNX fallback and compiled model under the private
   [models directory](#operator-configuration). Verify the preferred
   backend, actual scans, gaps and [recovery](#scheduling-and-recovery).
   To revert, stop analysis, restore the CPU preference and recreate the
   service without the overlay. Remove trial-only host access separately.

To check Compose syntax without starting anything, use a dummy GID and
a blank environment file. This does not verify host permissions.

```sh
HOST_IP_ADDRESS=127.0.0.1 HAVEN_CAMERA_CORAL_GID=41234 docker compose --env-file /dev/null \
  -f compose.yaml -f compose.camera-coral.yaml \
  --profile kokoro --profile camera-shadow config --quiet
```

### Reproduce the worker comparison

From `services/camera` with the camera environment active, create the
separate interpreter once.
Use local paths on a test host. The last command requires an available
USB Coral. Each benchmark requires its exact worker and fails if it
cannot run. The [failure simulations](tests/test_coral.py) need no USB.

```sh
/path/to/cpython-3.9.23/bin/python -m venv /path/to/coral-venv
worker=/path/to/coral-venv/bin/python
"$worker" -m pip install --require-hashes --only-binary=:all: -r coral-requirements.txt
models=/path/to/models
python -m unittest discover -s tests -p test_coral.py -v
haven-camera-benchmark --control-python "$worker" "$models/ssd_mobilenet_v1_coco_quant_postprocess.tflite" > control.json
haven-camera-benchmark --coral-python "$worker" "$models/ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite" > coral.json
```

### Scheduling and recovery

Bind trusted `Path` values outside the API. Create the CPU adapter off
the event loop. Pass `None` if CPU inference is unavailable. Share one
pool on the capture loop across all configured Coral scanners.

```python
cpu = await asyncio.to_thread(CpuDetector, onnx_path)
async with CoralPool(camera_ids, worker_python, compiled_path, cpu) as pool:
    scanner = Scanner(effective_camera, pool)
    try:
        result = await scanner.scan(sub, current=capture.current, deadline=end)
    finally:
        scanner.stop()
```

- Create one scanner per camera session. Run cameras concurrently.
  The pool admits one waiting or active frame per camera, up to 32
  configured IDs. It serves frames in arrival order. Keep the reader's
  latest-only substream queue. Discard obsolete work before submission.
- Allow up to 5 s for initial readiness, outside the frame deadline.
  USB inference has a 250 ms limit per region, capped by the original
  scan deadline. A fault discards partial outputs. While time and freshness
  allow, the pool retries the complete frame on ONNX. Inspect `Scan.producer`
  for the actual model on a completed scan. A quiet frame has zero calls.
- CPU fallback admits a frame every 400 ms of source time per camera
  and epoch. For three synchronized, tiled inputs start with a 400 ms
  scan budget within the freshness limit. A 200 ms budget lost coverage
  in [testing](../../docs/services/camera/verification.md#usb-coral-results).
  `CoverageGap` reports busy, rate-limited or unavailable work. Treat
  this, cancellation, stale input and timeouts as missing coverage.
- Inspect `pool.active`, `pool.reason` and `pool.counts` for degradation.
  `sensor_only` leaves independent signals available. `healthy()` reports
  readiness of the preferred backend. With USB selected, new scans trigger
  one background reconnect after 1 s,
  doubling to 60 s until a successful USB scan. No old frames are replayed.
  Stop scanners before closing the pool. To roll back, select `cpu` and
  recreate the pool with `worker_python=None`. It then serializes native
  ONNX calls across cameras without probing USB or limiting fallback cadence.

## Object tracking

CAM-05c adds two [association adapters](haven_camera/association.py)
behind the same [tracker](haven_camera/tracking.py). From `services/camera`
install `.[detection]` in a virtual environment. Compare the adapters
on [fixed boxes](haven_camera/tracking_replay.py) with no random inputs,
model, media or devices. The [measurements](../../docs/services/camera/verification.md#tracker-comparison)
include the optional generated panorama test, which requires
`HAVEN_CAMERA_TEST_MODEL` from the [CPU benchmark](#reproduce-the-benchmark).

```sh
python -m haven_camera.tracking_replay
python -m unittest discover -s tests -p test_tracking.py -v
python -m unittest discover -s tests -p test_coral.py -k tracking -v
```

### Tracker v1

Use one `Tracker(camera_id)` per scanner session, with one writer. Pass
each complete `Scan` to `tracker.update(scan)` before dropping the original
substream frame. If a sample could not be scanned, use `tracker.gap(sub)`
instead. Both return an immutable update and retain timing without pixels.
Discard late completions. Never submit the same sample twice.

| Coverage | Effect |
|---|---|
| `observed` | One association per detection in scan order. Check its reason even if it has no track. Unmatched tracks record a miss. |
| `empty` | The detector ran and returned no boxes. Count one miss per track. |
| `quiet` | Motion filtering skipped the detector. No sightings or misses. |
| `gap` | Coverage was lost, for example through a timeout or CPU rate limit. Break continuity without counting a miss. |

- `update.tracks` includes tentative, active and briefly lost tracks.
  Only `update.associations` describes this sample. A miss or gap marks
  a track lost. Expire before matching at `timeout_ms` since last sighting
  (default 2000, maximum 60000). Set this above the expected periodic
  interval to follow stationary subjects. Quiet frames cannot renew a track.
- Use increasing `Scan.source.sequence` and `observed_ms` within an epoch.
  Timing drives prediction and expiry. New epochs end all old tracks even
  if the clock restarts. Other sessions, cameras, roles and late samples
  raise `StaleFrame`. Producer changes preserve the camera epoch. Inspect
  `update.ended`, use `tracker.exit(track_id)` for a confirmed exit and
  drain `tracker.stop()` alongside the scanner before replacing the session.
- Keep at most 128 tracks with 32 measured sightings each. Excess starts
  report `capacity`. Each sighting includes the producer, source, box,
  detection score and association IoU when matched. Use normalized foot
  displacement for direction. Stationary time measures change within 0.01
  of a fixed bottom-center point. A miss, gap or weak match breaks the run.
  No physical speed, zone decision or predicted sighting is produced.
- Track IDs default to fresh UUIDs. Inject `next_id` for replay only.
  Group person views by the complete `association.identity_key`, a track
  UUID and segment start sequence. A key requires two reliable observations
  in that segment. A missing key means abstain. Never pool a whole trail
  for a face decision. A physical track may resume with a new segment.
  Recheck the original frame, alignment and face ownership separately.

The default `ByteTrack` adapts [BYTE association](https://arxiv.org/abs/2110.06864)
to elapsed seconds and the scanner's existing score floor. Kalman prediction
uses center velocity and the latest box size. Both adapters use same-class
linear assignment (NumPy 2.2.6 and lap 0.5.13). Plausible alternatives
within 0.10 IoU of the best in either direction end the affected tracks
and withhold their detections. After quiet frames a last-box IoU of at
least 0.70 can recover a stop if neither side has a plausible prediction.

First associate scores ≥ 0.60 at IoU ≥ 0.20. Lower scores may continue
active tracks at IoU ≥ 0.50. Reserve an active track for that pass if a
weak box fits better than every strong one. Only strong detections start
tracks. Reliable matches require mutual best overlap ≥ 0.35 and a strong
detection. For a geometry-only comparison start a fresh
`Tracker(camera_id, Overlap())`. It uses last boxes in one pass and
never issues face grouping keys. These thresholds are fixture settings.

## Spatial rules

CAM-07a adds optional [spatial analysis](haven_camera/spatial.py) to a
video camera. Omit `spatial` to leave it off. To try it, add this block
to the first camera in the [synthetic draft](fixtures/settings.yaml),
alongside its existing `zones`. The numbers below show the defaults.

```yaml
    spatial:
      lines:
        - id: gate
          points: [[0.50, 0.85], [0.50, 0.45]]
      entry_margin: 0.01
      exit_margin: 0.015
      persistence: 2
      max_gap_ms: 1250
      dwell_s: 30
      stop_s: 3
      stop_radius: 0.01
```

- Configure at least one zone or line. Use up to 16 unique lines.
  Coordinates run from zero to one with the origin at the upper left.
  Use the bottom center of the box after the scanner undoes tile offsets
  and padding. Host and camera masks always use that source plane. Exclude
  sightings with feet on or inside a mask. A step that touches a mask
  breaks the path even when both endpoints are visible.
- For a calibrated zone plane, add `projection: [a, b, c, d, e, f, g, h]`
  under `spatial`. Divide `(ax + by + c, dx + ey + f)` by `gx + hy + 1`.
  For example, `[-1, 0, 1, 0, 1, 0, 0, 0]` reverses the horizontal axis.
  The default is identity. Reject singular matrices and horizons in the
  image. A point outside the mapped unit square breaks continuity.
  Zone vertices, sound zone checks, line endpoints, margins and stop
  radius use the mapped plane. Distances are normalized Euclidean units.
  Recalibrate after changing the view. Exports omit spatial settings.
- Confirm either side with `persistence` consecutive reliable matches
  beyond the relevant margin. Starting inside can establish occupancy
  without an entry. A lost track creates no exit. For a line use
  `entry_margin` on both sides and intersect consecutive measured steps
  with the open segment. In the example, left to right is
  `negative_to_positive`. Reversing the endpoints reverses the sign.
- Count dwell between clear inside samples. Pause at the boundary.
  Record each distinct threshold once per occupancy, including
  `when.dwell_s` for rules matching the camera, zone and class. Record
  one stop after `stop_s` within `stop_radius` of a fixed point. Moving
  farther starts another interval. These are measured facts only.
  No speed, household mode, action or recipient is inferred.
- Quiet samples cannot confirm anything. Two measured sightings can
  bracket quiet samples up to `max_gap_ms` apart. Choose the periodic
  scan cadence accordingly. A missed detection, weak association,
  coverage gap, epoch change or longer interval starts fresh. Elapsed
  time uses the source clock, which for legacy bursts measures time
  at the proxy. Keep its unknown upstream delay in mind.

Supply the published `inventory=` when constructing `VisitStore` for
these cameras. The shadow supervisor does this automatically. Every
confirmed [fact](../../docs/api-reference.md#private-camera-visits)
keeps its supporting sighting even between heartbeats. See the
[synthetic checks](../../docs/services/camera/verification.md#spatial-rules).

## Face selection

The [selector](haven_camera/faces.py) and private
[matcher v1](../face-recognition/app/track_matcher.py) can run together
in [isolated replay](#private-face-replay) and the opt-in
[single-camera pilot](#single-camera-pilot).
Neither component creates reviews, saves photos, trains the gallery or
sends alerts. Shadow has no matcher and its recorder rejects face writes.

For an enabled pilot with recognition, set measured `timing` on both
physical inputs in the private inventory. The worker rejects missing
timing, either delay at or above 1,000 ms, or a combined uncertainty
above 78 ms before timestamp rounding. These are necessary bounds.
Actual jitter, picture separation and processing time can still rule
out a crop. Do not substitute the synthetic fixture timings. The
[motion trial](#local-motion-trial) does not require calibration and
cannot recognize anyone.

For the [generated handoff](../../docs/services/camera/verification.md#motion-to-face-handoff)
and [guarded matcher rehearsal](#rehearse-the-guarded-matcher),
follow `person_frames`, `face_eligible`, `face_queued`, `face_aligned`,
`face_requests`, `face_views` and decision counts in the pilot's private
[health response](../../docs/api-reference.md#private-camera-visits).
These count different units. A view lost before matching can still
contribute to a person visit.

1. Bind one `FaceSelector(calibration, capture, matcher)` to each tracker
   session. [Calibration](haven_camera/face_views.py) records the camera ID
   and exact sub and main sizes as (width, height). Supply it only for a
   verified common upright field, crop and stitch. Different fields of view,
   rotations or seam positions need separate calibration support.
2. Call `selector.observe(update, sub)` with each tracker result and its
   original video sample. Include quiet updates and gaps even during
   matching. Only current person associations with an `identity_key` add
   views. Use `selector.exit(track_id)` for explicit exits. Call
   `selector.stop()` and await outstanding work on shutdown.
3. Schedule `selector.resolve(ready=ready, deadline=deadline)` separately
   from scanning. Both times are absolute on the event loop. The pilot
   sets `ready` 220 ms ahead and `deadline` another 750 ms later. Omit
   `ready` for immediate selection. The selector takes up to three recent
   previews at selection time with capacity for four people in rotation.
   When anyone admitted has no decision yet, take one view per person.
   Prefer the shortest decode prefix, then the newest preview. Later
   batches can compare up to three views per person, newest first.
   Only one drain runs per camera. New samples can arrive throughout.
   Inspect `selector.counts` for lost coverage, timeouts or busy workers.
4. Consume returned changes by the **full key**. `selector.decisions` holds
   current results without pixels. A usable decision gives the selected
   sub and main timestamps and an absolute half-open `crop` for the main
   picture. Recheck `capture.current(decision.main)` and verify the exact
   recovered timestamp before retaining any separately authorized evidence.
   A review quality pass alone cannot open a review.

The scanner has already reversed tile offsets and padding. The selector
pins each main packet with `Supervisor.aligned_plan` under an 80 ms
budget including both uncertainties. It merges shared decode prefixes
and requests each distinct masked region once per packet. Use the top
half of each person box with 1/8 width of padding per side and 1/10
height above. Reject overlapping head regions even for weak neighbors.
The face center must lie inside the original top 40%. These are trial
values. A crop can cross the panorama seam and contain up to 2,097,152
source pixels. Drop duplicate main pictures within each person's batch.
Recheck every contributing frame and key after the final await.

The [face service](../../docs/services/face-recognition/README.md#matching-one-subject)
compares views of one person at a time. Reuse an identification while the
segment holds. Keep trying after poor views and keep the highest quality
unmatched crop. A disagreement or ambiguous subject withholds identity for
the segment. A gap, weak association, miss, exit or reset breaks reuse.
Busy or unavailable inference leaves activity intact. See the
[synthetic results](../../docs/services/camera/verification.md#track-face-selection).
Run from the repository root with the camera package and its `detection`
and `video` extras installed and the face test images cached.

```sh
python -m unittest discover -s services/camera/tests -p test_faces.py -v
services/face-recognition/test.sh -k 'track_matcher or track_socket'
```

### Rehearse the guarded matcher

Use a Linux checkout with both service trees, Docker, the camera
[`api,detection,video,test` extras](EXTENDING.md#first-run) and the
[pinned CPU SSD](#reproduce-the-benchmark) in `HAVEN_CAMERA_TEST_MODEL`.
Cache `postgres:15-alpine` and `face-recognition:latest` first. From the
repository root, the smallest history-only check is

```sh
services/camera/test-face-pilot.sh ConnectedPilot.test_history_only_walk_and_switchback
```

The [runner](test-face-pilot.sh) creates its own PostgreSQL database.
Both containers have networking disabled. The camera process serves
generated H.264 on loopback. The face process owns the real guard and
matcher socket. Only the main feed carries the checkerboard that the
[synthetic detector](../face-recognition/app/tests/pilot_gallery.py)
reads. The test uses a disposable SQL reference and synthetic vector
results. It needs no Compose settings, camera addresses or gallery files.

Expect one person track, two rejected views and a later identification.
Stills, clips, audio and delivery stay off. The test stops the pilot,
checks that legacy capture is still denied, then explicitly switches
the unmasked fixture to the legacy owner in the same catalog. It checks
permission without capturing a burst and erases the link. Test exit
discards the temporary files and database. Keep the
[operational switchback checks](#stop-or-switch-back) separate.

Run `services/camera/test-face-pilot.sh` without arguments for all
[six checks](../../docs/services/camera/verification.md#guarded-face-matching),
including a separate review case with temporary synthetic stills.

### Rehearse full-resolution matching

Use the [guarded matcher environment](#rehearse-the-guarded-matcher)
and an idle host. This variation needs no SSD weights or RTSP server.
From the repository root run both panorama codecs or select one test.

```sh
services/camera/test-face-pilot.sh --panorama
services/camera/test-face-pilot.sh --panorama Panorama.test_hevc
```

The [rehearsal](tests/panorama_pilot_smoke.py) substitutes local files
for the two endpoints. It replays the same seven seconds with history
alone, with stills, then with stills and clips twice. It uses a common file
clock, painted objects, synthetic face detections and vector hits. The
pilot guard, decoder processes, private socket, quality and matching
logic, SQL writes, media recovery and erasure run in isolation. Temporary
media and the gallery disappear on exit. No camera settings are needed.

Read the three counts in each `views` and `usable` array in order of
short pass, pausing walker and unknown visitor. Compare missing views
with scan gaps and busy refusals. The before and after fields show
milliseconds left in the batch. Socket and write fields measure elapsed
time. Compare `clips` with `sliced`. The latter yields the decoder
every 200 ms of source video in the test process alone. Both keep the
same encoder, ten-second recovery limit and first clip window.
Compare `requested_ms`, `saved_ms`, recovery gaps, still pairs and
timeouts as well as later usable views. Each run reports CPU seconds
including reaped reader and decoder children, and sampled peak RSS
of the camera process alone in KiB. See the [original measurements](../../docs/services/camera/verification.md#full-resolution-guarded-matching)
and [contention comparison](../../docs/services/camera/verification.md#connected-two-pass-rehearsal).
Passing verifies the safety checks even when some people remain anonymous.
Keep the deployed processor off. See the [operator checklist](../../docs/services/camera/operator.md#one-camera-checklist)
for the separate decisions on a walk and a history-only pilot.

### Rehearse a connected visit

Use the [guarded matcher prerequisites](#rehearse-the-guarded-matcher)
plus the sibling agent sources, a cached agent image with PyAV 16.1.0
and the [pinned YAMNet model](#configure-a-synthetic-trial). Run on an
idle host from the server checkout. The loopback checks use real deadlines.

```sh
export HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx
export HAVEN_CAMERA_TEST_YAMNET=/absolute/path/to/yamnet.onnx
export HAVEN_CAMERA_TEST_AGENT_IMAGE=agent:latest
services/camera/test-face-pilot.sh --connected
```

The first three tests check a generated CPU walk with the guarded
matcher, a shadow walk with a repeated doorbell event and a generated
knock through the audio reader. The [long replay](tests/connected_smoke.py)
uses a virtual clock, painted objects, paired RGB frames and classifier
scores. It keeps the real scanner, tracker, matcher socket, visit writer,
media encoders and private API. The [offline agent](tests/connected_agent_smoke.py)
reads those visits over a Unix socket. It uses test pairings, a synthetic
HA presence reply and a scene model stub. Only shadow accepts HA events.
Recipient checks run in transactions that roll back. No dispatcher starts.

Expect two separate person paths, a vehicle stop and a late dog in
one visit. Check the cases with saving, stills, clips, sound, recognition
and spatial analysis disabled in turn. The final case checks the scene
budget and erases the matched profile. A restart, pause, reviewed settings
rollback and explicit legacy handoff must all pass. See the
[measurements and limits](../../docs/services/camera/verification.md#connected-system-rehearsal)
and the [one-camera checklist](../../docs/services/camera/operator.md#one-camera-checklist).
All test storage is disposable. Leave the deployed processor off.

### Rehearse two passes through the agent

Use the [guarded matcher prerequisites](#rehearse-the-guarded-matcher)
and a cached agent image with PyAV. Run from the server checkout on
an idle host. The [test driver](tests/connected_replay_smoke.py) creates
both panoramas locally. No Coral runtime or hardware is needed.

```sh
export OPENBLAS_NUM_THREADS=1
export HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx
export HAVEN_CAMERA_TEST_AGENT_IMAGE=agent:latest
services/camera/test-face-pilot.sh --connected-replay
```

Expect one failed Clear interval and one published update per codec.
The pool loses a simulated Fluent delegate during Clear decoding,
falls back to CPU and reconnects. A later appearance gains its own
Clear path. The [offline agent](tests/connected_agent_smoke.py) checks
the dashboard and a paired phone through the private socket. Check
switchback, deletion and expiry on that same visit. The worker stays
history-only. Both substitutes load the pinned CPU model before the
file clock starts. This measures neither USB performance nor startup.

Run [media contention](#rehearse-full-resolution-matching),
[optional consumers and fake recipients](#rehearse-a-connected-visit)
and [review during replay](#recognition-within-clear) separately.
The [results](../../docs/services/camera/verification.md#connected-two-pass-rehearsal)
give no clearance to enable media or delivery.

### Private face replay

Camera 0.28.0 can run one pair of **generated** local videos through
the [worker](haven_camera/shadow.py) and record decisions in disposable
visit history. This is a separate [command](haven_camera/face_replay.py).
It starts no HTTP listener, HA bridge, broker publisher or review queue.
Use the camera `video` and `detection` extras. Supply the pinned SSD file.
Keep the settings database, matcher, model files and gallery isolated
from household services. Compose supplies no socket or profile mapping.

1. Start with [replay settings](fixtures/settings.yaml) in a new
   [disposable database](#publish-and-restore). For `demo_entry`, add
   these fields under the camera and use the [fixture inventory](fixtures/inventory.yaml).
   Change the dimensions to the exact upright common view of your generated
   pair. Set `recognition.enabled` only after checking both image planes.
   The worker requires buffered main video, person detection, the active
   revision and the same inventory, including host masks.

   ```yaml
   detector: {preferred: cpu, motion: false}
   recognition: {enabled: true, sub: [540, 320], main: [2160, 1280]}
   ```

2. Use the [private matcher](../../docs/services/face-recognition/README.md#private-track-matcher)
   with an explicit quality profile for this camera. Both processes need
   the same numeric user and a dedicated private socket directory. Supply
   `two_arrivals.sub.mkv` and `two_arrivals.main.mkv` with a shared
   presentation clock. Keep the replay shorter than five minutes.
3. With `HAVEN_CAMERA_SETTINGS_DSN` set to that database, run from
   `services/camera` after `haven-camera-settings init`. The example
   assumes an unpublished database. The first command publishes the
   edited copy of the settings.

   ```sh
   haven-camera-settings import "$trial" --inventory fixtures/inventory.yaml --name trial --expected-revision 0
   python -m haven_camera.face_replay demo_entry --inventory fixtures/inventory.yaml \
     --fixtures "$generated" --model "$HAVEN_CAMERA_TEST_MODEL" --socket-dir "$private"
   ```

4. Check the `capture` and `faces` counts. A completed replay can have
   zero decisions. Unavailable, busy, timed-out and stale requests leave
   the sightings intact. Identical no-face results are suppressed while
   better views can still arrive. The worker waits 220 ms for nearby
   samples, then allows 750 ms for recovery, matching and writer
   admission. It rechecks the visit, segment and frames under the writer
   lock before saving. Child cleanup and an SQL transaction already in
   progress can finish after the deadline.
   A new visit clears unresolved and final results even when the track
   continues. Read the [private visit detail](../../docs/api-reference.md#private-camera-visits)
   in the isolated database. This invocation saves no image bytes.
   [Verification](../../docs/services/camera/verification.md#private-face-replay)
   separates the generated, simulated and untested portions.

### Record replay evidence

Camera 0.29.0 can retain selected evidence from a **generated** pair.
Use the [private replay setup](#private-face-replay) and a new disposable
catalog. Three separate choices are required.

1. In a copy of the operator inventory, set `allow_stills` and/or
   `allow_clips` to true on the matching binding. Review the [volume limits](#fixture-settings-and-limits)
   and optional [visit limits](#bound-visit-history).
2. In the matching CPU replay camera, request each permitted kind with
   `media: {save_stills: true, save_clips: true}`. Publish the two edited
   files together. Face crops require calibrated recognition. For clips
   alone, omit recognition, set only `save_clips` and omit `--socket-dir`.
3. Supply `--media-root` explicitly at replay time. Use a dedicated
   private directory on a volume with room above the reserve. Reuse
   the same directory for every run on that catalog. This example starts
   with an unpublished database and both kinds enabled. Set `$inventory`
   to the edited inventory and `$media` to a new path.

   ```sh
   mkdir -m 700 "$media"
   haven-camera-settings import "$trial" --inventory "$inventory" --name trial --expected-revision 0
   python -m haven_camera.face_replay demo_entry --inventory "$inventory" \
     --fixtures "$generated" --model "$HAVEN_CAMERA_TEST_MODEL" \
     --socket-dir "$private" --media-root "$media"
   ```

The [recorder](haven_camera/replay_evidence.py) uses the existing masked
main ring and a separate catalog connection. It queues up to 32 requests
with timestamps and IDs. Two pictures can wait for the encoder. Both
roles of a fixture pair share one UTC origin. The writer checks the
active run, revision and ownership before reservation and publication.

- An identified or unmatched decision with an exact crop can own one
  PNG and its thumbnail. The worker recovers the selected main instant
  again and compares the entire timestamp, including the session and
  packet number. Missing, uncertain and no-face results save no still.
  A file alone cannot open review or add a reference.
- A committed object sighting requests a silent clip for that member.
  More sightings extend the window through post-roll. Each window uses
  at most 30 seconds and three quarters of the ring duration. Pre-roll
  takes at most three quarters of that window. Leave space for recovery
  and expect less coverage at file boundaries or under pressure.
  A tracker gap or visit change cuts the window. Missing main packets
  split the recording. Keep only contiguous runs of at least two frames
  containing a sighting for that member and epoch. Never fill a gap by
  holding or repeating a frame.
- Check `evidence` in the command output. `stills` counts saved pairs
  and `clips` counts separate files. `gaps` includes unavailable
  post-roll at file end. Busy queues, invalid or expired pictures,
  missing owners, incomplete clips and storage pressure can leave a
  visit with less media or none. Counts describe writes. Check current
  availability on read. A stale settings revision requires a fresh run.

The command reconciles at startup, sweeps during replay and at completion,
and closes remaining recorded activity as history with `end_reason=reset`.
There is no background service after exit. Reads enforce file deadlines.
Continue [maintenance](#worker-contract-and-recovery) on a retained test
catalog, including visit sweeps, or dispose of the catalog and volume
together. Use [authorized reads](#agent-visit-reads) and optionally
[owner review](#review-generated-visits) in isolation. The command starts
no network listener. See the
[generated playback checks](../../docs/services/camera/verification.md#private-evidence-and-playback)
for the tested clients and decoder limits.

### Review generated visits

Camera 0.30.0 supports review of **closed, synthetic visits**. Normal
shadow, replay and read-only replicas start no review service. Run
`haven-camera-settings init` against the disposable camera database first.
Use the [recording procedure](#record-replay-evidence) with stills.
The [isolated ASGI factory](haven_camera/service.py) needs the same catalog,
private volume and validated inventory. It starts no capture or delivery.

```python
from haven_camera.service import review_application

app = review_application(
    dsn,
    read_token,
    review_token=review_token,
    erase_token=erase_token,
    media_root=media_path,
    inventory=inventory,
)
```

Use a private test network or socket and disable access logs. Supply
three different random URL-safe tokens of 43–128 characters. Keep the
[read token](#agent-visit-reads) and `/run/camera-visits/review` on the
isolated agent. Give only the isolated face service the erasure credential
through [its file setting](../../docs/services/face-recognition/README.md#visit-erasure).
Use the fixed private camera origin for both services. Verify erasure
before enabling reviews. All participants must use the same test profiles.
No Compose overlay enables these writes. **Anyone with dashboard access
can review when enabled.** Keep the dashboard private.

- [Visit review](haven_camera/visit_review.py) offers the highest-quality
  available full crop that passed the unmatched review floor, once per
  camera track across retained segments and continuations. It checks the
  owner, frame, crop, current mask restrictions, expiry and file digest.
  Missing bytes can fall back to the next useful crop. A later identity,
  conflicting views, dismissal or erasure retires the unmatched offer.
  A named observation with its own available crop permits correction.
- [Phone and dashboard requests](../../docs/api-reference.md#visit-face-review)
  bind one crop, visit revision and current decision to an existing profile
  or dismissal. A review appends a decision and a history-only revision.
  Dismissal removes the name and hides the crop and thumbnail. It leaves
  the observation in history. Ordinary media retention continues.
  Dismissal is final. Reviews never enroll anyone, trigger an alert or
  train recognition.
- Profile deletion retires linked tracks in all cameras, including their
  earlier views, thumbnails, member clips and paths. A corrected sighting keeps
  its new label when a superseded profile is deleted. Unrelated tracks
  keep their media. Always take a fresh [checkpoint](#recover-a-history-backup)
  after a change. To stop review, remove the agent review credential.
  Keep erasure and corrected reads active for retained history.

See [synthetic verification](../../docs/services/camera/verification.md#visit-owner-review).

## Visit history v1

CAM-05e adds PostgreSQL history, private reads and an outbox. Importing
the package starts no listener, capture, scheduler or MQTT client. Use synthetic
settings and a disposable database as in [Publish and restore](#publish-and-restore).
Run synchronous database work outside the capture loop. Dedicate an idle
psycopg connection with `autocommit=True` to each worker or request.

1. Create one [VisitStore](haven_camera/visits.py) per enabled camera with
   the published settings revision. Call `recover()` once per supervisor
   start before accepting work. It fences the previous writer, ends
   uncertain tracks and closes any open visit as history. On a settings
   change stop the old workers and repeat with the new revision.
2. Pass `signal(epoch, signal, observed_at, source=..., producer=...)`
   a [Signal](haven_camera/domain.py), a stable binding ID and its revision.
   Keep opaque source event IDs unchanged. They deduplicate within kind,
   binding and camera across restarts while retained. Without an ID the default window
   is ±250 ms for the same class and epoch. Use aware timestamps and
   supply `received_at` when queueing. A sound needs an enabled class
   and a score. A knock can stand alone without a person or face.
3. With the detection extra, bind a [TrackRecorder](haven_camera/visit_tracks.py)
   to the recovered store and optional face calibration. Call `observe(update)`
   for **every** tracker update in order and `end(track)` for explicit
   exits and stop. A reliable match opens activity. Record transitions,
   producer changes, gaps and roughly one sighting per second per track.
   With the published inventory the recorder also keeps
   [measured paths](#measured-object-paths). Drop the remaining boxes
   after the bounded face selection window.
4. In replay or the pilot, forward selector changes to `face(decision, model_revision=..., gallery_revision=...)`
   using the exact revisions from the matcher.
   Keep observations under their own member ID. A face belongs to a
   track UUID and uninterrupted segment, with the exact substream sighting,
   main timestamp and absolute crop. Read decisions in source order within
   that key. Missing, uncertain and no-face outcomes stay distinct from
   unmatched. A decision alone cannot open review, train a gallery or grant access.
   For a separately permitted still, verify the selected main picture
   again and pass its exact crop, track UUID and the committed
   `decision_id` returned by `face()` as owner to the [evidence store](#worker-contract-and-recovery).
   Detail projects only available matching IDs. Recheck availability on read.
5. Schedule `tick()` even when the camera is silent. For RTSP pass the
   current preview epoch as `preview_epoch` so a failed reader can
   [close interrupted visits](#generated-rtsp-visit) before reconnect.
   Default `VisitPolicy`
   settles at 2 s and closes at 8 s since last evidence. New evidence
   resumes the same visit during settling. Epoch changes break continuity.
   Split at 300 s or 512 observations and link continuing activity with
   `previous_id`. Reorder signals within 2 s. Older signals amend an
   unambiguous interval or get a separate closed entry. Expired tracker
   samples are rejected.
6. To separate a member of a closed visit call
   `move(member_id, source=visit_id, expected=revision)`. To regroup it,
   also supply `target` and `target_revision`. Pass `None` for the member
   with an explicit target to merge the entire source. Both sides must belong to
   the same camera run, epoch and settings revision. Each edit revises
   both visits and records the move. The member keeps its observations,
   decisions and path. An emptied source remains available by ID for history.

### Measured object paths

Camera 0.35.0 adds a [bounded path](haven_camera/object_paths.py) for
each confirmed video track in a visit. The supervisor and private replay
supply the published inventory to `VisitStore`. Without it a standalone
writer cannot check host exclusions and saves no paths. Spatial rules,
recognition and media storage are optional. A path contains sensitive
location history even when neither stills nor clips are enabled.

- Use the [private paths read](../../docs/api-reference.md#private-camera-visits)
  with the exact camera, visit and revision. Match the member and its
  anchor observation in that same detail. Each position is the bottom
  center of a reliable detection in normalized source coordinates.
  Time is measured in milliseconds from the anchor on the preview clock.
  Moving the member between visits leaves those offsets intact.
- Start a new stroke at each `start=true`. Never connect across strokes
  or visits. Lost coverage, weak matches, skipped detections, overlapping
  same-class boxes and overlapping calibrated person crops interrupt the
  path. Quiet samples add no point. The maximum measured step before
  simplification is `spatial.max_gap_ms` or 1,250 ms by default.
  Mask interiors and edges exclude points. Both measured steps and
  shortcuts must clear every camera and inventory mask. A reset or
  continuation starts fresh even when a track or profile looks familiar.
- The recorder retains at most 128 measurements per member. At capacity
  it removes the interior sample with least position error at its time,
  favoring turns and protecting stroke ends, spatial events and crossing
  steps. If no safe shortcut fits, it cuts an interval near the beginning.
  `simplified` signals omitted samples. Use the stored spatial facts for
  crossings and dwell. Never infer a new event from a simplified line.
- Each changed series replaces one row alongside an existing visit
  revision. A normal close flushes the tail. A crash or writer replacement
  can lose samples since the last revision. A path alone cannot advance
  the visit clock, generate a notice or extend a retention deadline.
  A final point can be later than the last selected box.
- Visit expiry, member erasure and profile deletion remove linked paths.
  Disabling or removing a camera or changing its mask revision discards
  affected paths at publication. Restoring the old settings cannot bring
  them back. Refresh before use even if the visit revision is unchanged.
  See [synthetic checks](../../docs/services/camera/verification.md#measured-object-paths).

### Cross-camera links

CAM-07b adds optional directed routes. Start with the
[two-camera fixture](fixtures/routes.yaml). Check the lines against
the [direction convention](#spatial-rules) in each calibrated view.
The example lines point opposite ways, so the same left-to-right
motion has different signs.

```sh
haven-camera-settings validate fixtures/routes.yaml --inventory fixtures/inventory.yaml
```

- Define up to 64 top-level `routes`. Give each a unique `id` and
  distinct `departure` and `arrival` cameras. Both ends require a local
  `line` and its expected `direction`. Set `min_ms` and `max_ms` between
  1 and 120000 with the minimum strictly lower. Define the reverse
  separately if needed. Portable exports omit routes.
- Supply an `arrival_input` from the destination's HA bindings. Require
  exactly one current opening, ring or matching class onset from that
  input in the arrival visit, within two seconds of the crossing including
  uncertainty. General motion, late reports, sound groups and time alone
  cannot corroborate a route. If the input is omitted, both person
  segments must independently identify the same person in the same
  gallery revision. Shadow has no face matcher, so use an HA binding there.
- Pass the same fresh UUID to `recover(session_id=...)` on writers sharing
  a supervisor run and monotonic clock. Shadow does this at startup.
  The per-camera writer fences stay separate. A missing shared ID keeps
  the writer isolated. Crossings need the same settings revision and class.
  Legacy proxy arrivals have unknown delay and cannot support a link.
- Use the estimated intersection time on each sighting. Allow the whole
  measured step plus source clock uncertainty and take at least the
  confirmation frame's error. Reject unknown errors, errors over two
  seconds per crossing or a travel interval that extends outside the bounds.
  A second plausible crossing at either end, even on another route,
  prevents a link. Returns during transit, uncertain face decisions
  and conflicting identifications also veto a link.

[Private detail](../../docs/api-reference.md#private-camera-visits)
computes direct suggestions from the saved facts each time. Later
evidence can withdraw a suggestion. Keep local visits, membership and
identity decisions separate. Only follow links with `enabled` true.
To dismiss a suggestion between two closed visits, call the departure
writer's `set_link(departure_id, arrival_id, source=..., expected=...,
target=..., target_revision=..., enabled=False)`. Pass the two observation
IDs, visit IDs and current visit revisions in travel order. Restore with
fresh revisions and `enabled=True`. Each change appends one edit and
amends both histories atomically. A dismissal stays with the observations
through regrouping. It cannot force an unsupported link. See the
[route tests](tests/test_routes.py).

### Revision transport

Each write commits the visit revision and outgoing event together. A
transactional counter orders changes across cameras. Use [VisitFeed](haven_camera/visit_feed.py)
on a separate connection. `publish_one(publish)` claims one current event,
commits, then sends the [notice](../../docs/services/camera/design.md#transport-and-recovery)
on `haven/camera/visit` at QoS 1 without retention. For isolated tests
use `mqtt_publisher(client)` with a connected Paho 2.1.0 client and a
separate network loop. It waits up to two seconds for acknowledgement.
A failure leaves a five-second claim. Retry with the same event ID until
superseded or expired (default 30 s from last evidence). Restarts, resets,
late amendments and grouping edits are history only. The
[two-pass pilot](#guarded-two-pass-worker) makes every change history
only, including the first sighting.

Use `resolve(payload)` to compare an incoming notice to the authoritative
current revision, settings and expiry. Deduplicate by event ID at each
consumer. Use the [private reads](../../docs/api-reference.md#private-camera-visits)
for history and cursor recovery. Catch-up includes retained superseded revisions.
Never treat catch-up as a queue of alerts. The default app has no routes.
The [shadow entry point](#shadow-service) supplies credentials and workers.

Run the [visit tests](tests/test_visits.py) with `HAVEN_CAMERA_TEST_DSN`
and the `api,test,detection,video` extras. For the optional broker test
install the `mqtt` extra and point `HAVEN_CAMERA_TEST_MQTT_SOCKET` at a
disposable Mosquitto Unix listener isolated from all household services.

```sh
python -m unittest discover -s tests -p test_visits.py -v
```

### Bound visit history

Camera 0.27.0 adds optional [visit retention](haven_camera/visit_history.py).
Omit `visit_history` from the operator inventory to keep the existing
behavior. Media expiry and manual file erasure remain independent.
To preview a policy, add all three integers at the top level of a copy
of the inventory. These are illustrative values.

```yaml
visit_history:
  days: 30
  visits_per_camera: 5000
  changes: 20000
```

Use a private database connection as in [Publish and restore](#publish-and-restore).
Run `haven-camera-settings history-preview --inventory candidate.yaml` for
the number of closed visits due right now. Check the result and back up
before publishing a shorter limit. To apply the inventory, stop the
worker and publish the matching settings and inventory as a new revision.
Only the host inventory controls expiry. Widening a limit cannot recover
discarded rows.

- Startup reconciliation and each minute's sweep remove up to 128 closed
  visits, oldest last activity first. A visit is due after `days` (1–3650)
  or outside its camera's newest `visits_per_camera` (1–100000). This
  includes merged entries and paused or removed cameras. Active and
  settling visits and the last five minutes remain protected. Use the
  preview to monitor a backlog after a shorter policy or extended outage.
- The same transaction removes owned observations, paths, decisions, route
  endpoints, moves and changes. It clears references to expired segments
  and preserves members moved elsewhere. A surviving crossing cannot
  acquire a new match because a competing endpoint expired. The latest
  link override and each visit's latest 100 moves survive while both
  endpoints remain. Media owners are released under the volume lock.
  Shared files keep their other owners. Failed unlinks retry.
- `changes` (1–1000000) limits the global catch-up window. A fresh,
  actionable notice can temporarily extend it. The first and current
  outbox rows for each retained visit also support list order and recovery.
  Their event IDs stop working for change polling once outside the window.
  On HTTP 400, drop the expired cursor and restart the same query without
  `after`. Rebuild any cached lists. Visit IDs can disappear without a
  final change notice. Recheck the current detail before acting.
- Each camera keeps a cutoff through the latest expired activity. A
  delayed signal at or before it without a surviving match returns
  `None`, including after a pause or a restart. Preserve source timestamps.
  Budget separately for backups, PostgreSQL space and the append-only
  erasure ledger. These row limits do not guarantee a disk quota.

### Recover a history backup

Keep a current private recovery checkpoint separately from the database
and media backup. Use a **new** file each time. Verify its provenance,
integrity and freshness after every deletion or edit. Keep older backups
quarantined if the latest restrictions or deletions cannot be established.

```sh
# On the authoritative catalog with writers stopped for the final snapshot
haven-camera-settings history-checkpoint latest.history.gz
# Only on the isolated restore with the matching private media copy
haven-camera-settings init
haven-camera-settings history-restore latest.history.gz --inventory inventory.yaml --media-root media
```

Switch the private DSN between environments. Keep readers, capture and
delivery stopped. Supply the inventory matching the restored publication
and the media parent directory containing the catalog's volume UUID.
The checkpoint holds opaque visit, path member and current event IDs,
permitted media IDs and expiry times, replay cutoffs,
incomplete route markers, the change position, volume ID, erased profile
fingerprints and all media erasure records. These fingerprints fence late
matcher replies and label attempts. The checkpoint holds no profile names
or path coordinates. A path absent from the checkpoint is discarded,
including on recovery from a pre-0.35.0 checkpoint.
Recovery blocks media missing from the permitted set, including all
media for checkpoints before 0.35.14. It keeps the earlier of the two
expiry times. This also covers [original event video](#visit-recording-storage).
Include its closed directories with the catalog copy. Use a current
checkpoint even when only masks or retention changed and the visit
revision stayed the same.
Protect it like the database. A valid file and matching volume cannot
prove this is the latest checkpoint.

Recovery keeps only exact visit revisions present in both copies. It
discards an entire older revision if a later edit moved or erased a
member. It cannot reconstruct newer visits. Recovery merges erasures,
reconciles files and fences old writers, change cursors and notices,
including pending retries. Start new consumers without a change cursor.
Repeat the [recovery checks](../../docs/services/camera/preflight.md#recovery-evidence)
for current masks, grants, pauses, retention and other services before
allowing any reads. A settings `restore` alone does none of this.

### Activity recap

Camera 0.21.0 adds a nullable animal type and a camera/time index in
[visits.sql](haven_camera/visits.sql). Initialization is repeatable.
Older visits remain readable with unknown species. The private
[recap read](../../docs/api-reference.md#private-camera-visits) uses the
existing read credential. The [agent](../../docs/services/camera/design.md#wildlife-encounters)
groups camera-local encounters and checks clip grants for optional frames.
No recording setting changes.

## Single-camera pilot

Camera 0.31.0 adds `haven-camera-pilot` for **one selected camera on one
Linux host**. Keep normal capture on the face service and
`AUTONOMY_CAMERA_ALERTS={}` until a rollout is requested.
No Compose profile starts the pilot. The existing shadow command refuses
production settings. Read the [ownership checks](../../docs/services/camera/verification.md#single-camera-ownership)
and [rollout boundary](../../docs/next-steps.md#owner-approved-rollout).

### Prepare a disposable catalog

1. Start with the [private RTSP inputs](#private-rtsp-inputs), generated
   preview and main streams, CPU model, disposable PostgreSQL and an
   isolated media volume. Only the ordinary pilot needs isolated MQTT.
   Use the same private service paths as shadow. Stop any
   previous supervisor and drain the old face process and its queue.
   Use one stable mapping between physical camera, logical ID, RTSP pair
   and exact HA entity. Inventory any other alias or processor separately
   in [preflight](../../docs/services/camera/preflight.md).
2. Supply `/config/settings.yaml` and `/config/inventory.yaml`. Set
   `mode: production`, `owner: pilot`, `delivery: dry_run` and select one
   enabled RTSP camera. Leave HA inputs and the setup mount off. Start
   with sound disabled.
   Use [settings import](#camera-settings-v1) with the expected revision
   after `haven-camera-settings init`. The service cannot seed, edit or
   restore production settings. Pin the published revision and the
   catalog's lowercase hex UUID in `/config/pilot.yaml`. Obtain both with
   `SELECT active, replace(media_volume::text, '-', '') FROM camera_settings_state`.
   This example uses synthetic identifiers.

   ```yaml
   camera: entry
   entity: camera.demo
   catalog: "0123456789abcdef0123456789abcdef"
   revision: 1
   ```

3. Share a dedicated local directory at `/run/haven-face` between only
   the two services, same numeric user, mode 0700. Keep it across process
   restarts. Set [the face guard](../../docs/services/face-recognition/README.md#pilot-ownership)
   for the identical three identifiers. Give the camera separate random
   `/config/read` and `/config/erase` credentials as in
   [review](#review-generated-visits). Configure the face deletion hook
   with that erasure credential and the same private camera origin.
   The guard must be running before pilot startup.
4. Use the pilot entry point instead of the image's shadow command.
   It checks the pin, inventory digest, guard and erasure credential.
   One PostgreSQL leader and local file locks exclude competing runs
   and in-flight legacy bursts. A fresh writer UUID binds capture,
   [private detail and health](../../docs/api-reference.md#private-camera-visits).
   Guard loss, writer replacement or a different active revision stops
   the worker. Never unlink lock files or run an unfenced copy of the
   face service. A partial outage can stop all capture for this camera.

**Independent options for the paired pilot.** Start with history alone.
Paired recognition requires
the [private matcher](../../docs/services/face-recognition/README.md#private-track-matcher),
calibrated sizes, timing and paired buffered streams. The selector uses
both mask sets. [Recording](#record-replay-evidence) requires separate
host permissions and camera save flags. The pilot uses `/media` and
the recovered writer's exact run. Add a distinct `/config/review` and
matching agent review credential only for owner review. Deletion remains
available without review. For isolated fake recipients only, publishing
`delivery: agent` permits the current writer to supply the agent's
[production checks](../../docs/services/camera/design.md#deliver-camera-alerts).
The agent still requires the exact policy pin, current grants and consent.
The worker sends no user notifications.

### Local event recording

Camera 0.35.19 introduced the internal [recording API](haven_camera/recording.py).
Camera 0.35.21 connects it to [guarded event recording](#guarded-event-recording).
The history-only worker stays available. For a writer-only test, use one
buffered, unmasked main stream and a private temporary directory on local
disk. For [visit storage](#visit-recording-storage), reserve space first.

1. Call `job = capture.record(camera, root, start_ms)` on the reader loop
   at confirmation. Include the desired pre-roll in `start_ms`. The
   supervisor takes the retained prefix from the preceding keyframe
   and subscribes to subsequent packets without yielding. Each reader
   accepts one recording at a time. Masks disable this operation.
2. Let the reader run through the tail. Call `await job.finish(end_ms)`
   once all required packets have arrived. This stops admission immediately
   and drains the queue. The half-open review interval uses the reader's
   monotonic observation clock. The stored video can include earlier keys
   and later reference pictures. Check `lead_in_ms`, `gaps` and the
   segment packet times before claiming coverage. A missing key or
   incomplete timing can leave an entire interval empty.
3. The caller owns the returned `StagedRecording.directory` and its closed
   MP4 segments. Remove it after a writer-only test. Staging alone never
   publishes anything. To abandon an active job, call
   `await job.cancel()`. Supervisor stop also cancels it. Cancellation and
   write failure reap the child and discard the staging attempt.

The [muxer](haven_camera/remux.py) uses the keyframe's codec parameters
and parses its sequence header. It copies compressed H.264 or HEVC in
decode order without audio, pixel decoding or encoding. Each segment
subtracts its first PTS from both timestamps, including negative initial
DTS. The timing records retain the original ticks. MP4 track and movie
timescales use the source time base denominator. After loss, format change
or reconnect, a new segment waits for a usable keyframe.

Default `RecordingLimits` allow 4,096 queued packets and 64 MiB including
parameters and the packet awaiting acknowledgement. The queue holds
references and can outlive ring eviction. Budget separately for the
ring, child and pipes. Pressure drops dependent packets until a keyframe
fits. The job admits at most 65,536 packets. The writer enforces 256 MiB
across all files including indexes, 64 segments and a five-second deadline
per packet or close. A file or segment limit failure discards the attempt.

Use the camera test environment with the video and detection extras.
From `services/camera`, run the offline packet and buffer checks.

```sh
PYTHONPATH=.:tests python -B -m unittest test_event_recording test_ring test_ingest test_recovery test_clear_replay
```

The [tests](tests/test_event_recording.py) generate local inputs and
reopen the recordings after removing the originals. See the
[results and limits](../../docs/services/camera/verification.md#single-reader-event-recording).

#### Visit recording storage

Camera 0.35.20 introduced [private publication](haven_camera/recording_store.py)
for unmasked replay fixtures. Run `haven-camera-settings init` on the
disposable catalog. Use the [private local volume and clip limits](#fixture-settings-and-limits).
The binding must allow clips and the enabled camera must request them.
Neither flag alone starts an original recorder. The history-only pilot is unchanged.

1. Open an [EvidenceStore](#worker-contract-and-recovery) with the matching
   inventory, settings revision and `visit_run=writer.run_id`. Reconcile
   before capture. Take the visit UUID and Fluent timestamp from a committed
   object sighting. Include the desired pre-roll in `start_ms`.
2. Enter `recording_store.reserve(store, visit, trigger, start_ms, limits)`
   as `slot`. Run synchronous catalog and disk work off the reader loop.
   Reserve one attempt per visit. Explicit file limits must fit in full.
   Omitting `limits` caps the default 256 MiB at the remaining clip, camera
   and volume quotas. The free-space check includes other outstanding
   reservations and room for directory entries and block rounding.
3. On the reader loop call `job = slot.record(capture)`, then
   `video = await job.finish(end_ms)` after the tail. Cancel and await
   any unfinished job before leaving the reservation. Pass the exact
   completed result to `slot.publish(video)`. Keep the returned UUID as
   the recording revision. If the commit reply is lost, reconcile and
   check `slot.id` before retrying. A second reservation cannot replace
   a ready recording.
4. The [private index](haven_camera/recording_files.py) and all silent
   segments share the file budget. The index alone is limited to 64 MiB.
   The store syncs each file, renames the whole directory and rechecks
   free space, ownership, settings and expiry before publishing. On
   `StoragePressure`, keep the visit and skip that recording. An attempt
   with no usable packets can publish a full gap with no video.
5. Inside `with recording_store.read(store, camera, visit, key) as saved`,
   use only the verified segments. The volume read lock lasts for this
   scope. Do not keep paths, delete files or run analysis under that lock.
   `saved.review_at` gives the wall time at `saved.start_ms`. The index
   retains coverage, gaps, lead-in, source epochs, codec, dimensions,
   time base and packet timing in decode order. Segment IDs stay private.
   [Playback](#recorded-playback) requires a fresh authorized reference.
   File readiness alone never authorizes analysis.

Each visit owns its own directory, even when pre-roll and tail overlap.
Replacing tracks leaves that ownership unchanged. Erasing the recording,
visit or a member's track withdraws the whole original. A manual split
or merge blocks the affected recordings. The next sweep removes blocked
originals, including after a pause or mask change. Retention starts at
the earlier of the review start and stored lead-in. Keep sweeping after
capture stops. An erased in-flight attempt stays charged until its writer
exits. Reconciliation removes abandoned attempts, damaged sets and orphans.
Use the [history checkpoint](#recover-a-history-backup) for restores.
Keep cleanup and recovery on 0.35.20 or later for these volumes.

For the [generated storage checks](tests/test_recording_store.py), set
`HAVEN_CAMERA_TEST_DSN` to a disposable PostgreSQL database with no
supervisor running. Install the video, detection, API and test extras.
Run from `services/camera` on Linux with glibc.

```sh
PYTHONPATH=.:tests python -B -m unittest test_recording_store test_event_recording test_evidence test_visit_history
```

See [visit recording recovery](../../docs/services/camera/verification.md#visit-recording-recovery)
for coverage and remaining limits.

### Guarded event recording

Camera 0.35.21 adds `local_recording` to camera settings v1. It defaults
off and is omitted from portable templates. No shipped profile enables it.
Use a private catalog and a private local volume. Keep one paired RTSP binding with
`main_stream: true` and `allow_clips: true`. Both the binding and camera
must be free of masks. Never remove required exclusions to enable recording.
Use `mode: production`, `owner: pilot` and `delivery: dry_run` with a fresh
approval pin. These camera fields illustrate the isolated test setup.

```yaml
local_recording: true
media: {save_clips: true}
capture: {detect_fps: 10, pre_roll_s: 3, post_roll_s: 1, ring_mib: 64}
detector: {preferred: cpu, motion: true, activity: {focus: true}}
```

- Leave `clear_replay`, recognition, stills and sound off. The broker
  stays offline. Fluent uses the usual zones, motion, periodic scans
  and tracker with CPU or the warm Coral pool and CPU fallback. Clear
  supplies only compressed video. Recording alone makes no face request
  and starts no RGB clip encoder, Clear detector or post-event job.
- The [coordinator](haven_camera/visit_recording.py) subscribes on the
  first committed confirmed object. It requests the configured pre-roll
  and renews the tail on each confirmed match, including those between
  stored heartbeats. A zero tail includes the confirming instant.
  Packets past the current tail wait in RAM. A later arrival in the
  same visit can release them in decode order. Only necessary reference
  pictures can extend the stored video past the final review interval.
- The visit writer decides closure, including silent ticks, resets and
  continuations. Publication waits for closure and the tail, allowing
  one second for delayed packets. A continuation gets its own prefix
  and tail. One writer drains at a time. One additional prefix can
  wait while it finishes. Each queue has the [packet and byte bounds](#local-event-recording)
  above. Budget for both queues and the ring. Reservation, sealing
  and cleanup use a separate catalog connection off the reader loop.
- A full queue drops packets through the next usable key. Check the
  [private index](#visit-recording-storage) for exact missing intervals.
  Missing or duplicate main endpoints, exhausted space, a third overlapping
  visit or failed writes can leave a visit without any recording. The
  Fluent report stays in history. Only one attempt runs per visit.
  The authenticated camera health counts include `recording_triggered`,
  `recording_in_flight`, `recording_started`, `recording_published`,
  `recording_failed`, `recording_busy`, `recording_storage_pressure`,
  `recording_dropped`, `recording_gaps` and `recording_missing_ms`.
  Pending bytes and packets sum both queues. Peaks are per queue.
- [Stop or switch back](#stop-or-switch-back) before changing ownership.
  Stop cancels unfinished writes and drains catalog work under the guard.
  Use 0.35.21 or later to read revisions containing this option. To return
  to [history-only replay](#guarded-two-pass-worker), publish a reviewed
  revision without `local_recording` and disable clip saving. Disabling
  clips withdraws existing originals. Keep current cleanup tools.

For [generated checks](tests/test_visit_recording.py) use the camera extras,
a disposable `HAVEN_CAMERA_TEST_DSN` and the pinned CPU SSD path in
`HAVEN_CAMERA_TEST_MODEL`. The test replaces the USB delegate with a
separate CPU session. Run from `services/camera`.

```sh
HAVEN_CAMERA_TEST_LOOPBACK=1 PYTHONPATH=.:tests python -B -m unittest -v test_visit_recording test_two_pass
```

See [guarded recording results](../../docs/services/camera/verification.md#guarded-event-recording).

### Recorded replay

Camera 0.35.22 adds an optional [background worker](haven_camera/recorded_replay.py)
to [guarded event recording](#guarded-event-recording). With writers
stopped, run `haven-camera-settings init` on
the disposable catalog to add `camera_recording_replays` and
`camera_recording_boxes`. In a new approved revision add these camera
fields to the recording example.
Use the actual preview and original dimensions for the fixture.

```yaml
recorded_replay: true
recognition: {enabled: false, sub: [540, 320], main: [1080, 640]}
```

- **Admission.** The same transaction that publishes the original under
  a closed visit queues its recording UUID and closed visit revision.
  No backfill. Up to eight jobs can be pending, including the current
  attempt and retries. When full, the new recording stays ready with
  replay status `skipped`. The recording budget and expiry still apply.
- **Priority.** The service loads a separate CPU detector before opening
  readers. Model setup can stall Python long enough to lose both feeds.
  A failed setup leaves capture available and jobs waiting for a healthy
  restart. The worker checks for new visits and outstanding writers before
  starting work and between pictures. Verification can yield between
  blocks. A decode or scan already underway can finish. No analysis
  runs under a media lock or on the capture database connection.
- **Recorded clock.** The [decoder](haven_camera/recorded_decoder.py)
  receives one verified, read-only segment descriptor. It checks decoded
  presentation times against exact source ticks relative to the opening
  keyframe. The review clock starts at `review_at` for `start_ms`.
  Sample at `capture.detect_fps` in recorded time. Skip lead-in and
  references outside the review interval. A gap or new segment starts
  fresh tracks. Missing coverage, including an empty original, produces
  `partial`. A full pass produces `complete`. These are private job
  states. From 0.35.23 either can produce a [recorded report](#recorded-reports).
  Without a safe improvement the closed visit stays at `first_pass_only`.
- **Recovery.** One guarded supervisor consumes the oldest eligible job.
  During work the row stays `pending`. Stop and restart with the same
  approval to replay an interrupted job from the beginning. A failure
  backs off before retry. Three failures mark the job `failed`. Recheck
  the current writer, camera, closed visit revision and media before
  reading and committing. A changed visit or new settings revision
  cancels pending work. Erasure or expiry removes it with the original.
  To resume capture alone, stop the worker and publish a new reviewed
  revision omitting `recorded_replay` and disabling recognition. Keep
  clip permissions unchanged.
- **Measurement.** Authenticated health counts include `replay_pending`,
  `replay_peak_pending`, `replay_oldest_ms`, `replay_peak_age_ms`,
  `replay_yields`, `replay_retries`, `replay_failed`, `replay_partial`,
  `replay_complete` and `recording_replay_skipped`. Age starts at enqueue.
  `replay_drain_ms` measures the last observed nonempty queue through its
  return to empty, including pauses. In the [private load counters](#private-load-counters),
  `clear_finish_ms` includes queue wait and retries. Sample throughput
  counts successful passes including pauses. Check live preview overwrites,
  report latency, writer backlog, packet drops and recording gaps separately.

Use the same disposable database, loopback fixtures and pinned CPU model
as for the guarded recorder. From `services/camera` run the
[replay tests](tests/test_recorded_replay.py) and compare the
[generated results](../../docs/services/camera/verification.md#recorded-replay).

```sh
HAVEN_CAMERA_TEST_LOOPBACK=1 PYTHONPATH=.:tests python -B -m unittest -v test_recorded_replay test_visit_recording test_recording_store
```

### Recorded reports

Camera 0.35.23 can improve the closed visit during [recorded replay](#recorded-replay).
Keep both recording options off outside a disposable rehearsal. The
worker uses the existing CPU model and calibrated view. Only the
recording supplies Clear pictures. For optional matching, enable
`recognition.enabled` in that same reviewed revision, keep both
dimensions and follow the [guarded matcher prerequisites](#rehearse-the-guarded-matcher).
Keep `clear_replay`, sound, stills and delivery off.

- **Selection.** A confirmed Clear person needs an unambiguous measured
  position. Other people, including weak detections, can block a crop.
  The decoder holds the exact native picture until the worker requests
  up to four heads. Match each separately under the [Clear quality
  rules](#recognition-within-clear). A missed detection ends the reliable
  segment. A recording gap or segment boundary starts a new tracker.
  A later view of the same reliable segment can resolve a poor view.
  No Fluent face requests, saved portraits, automatic enrollment or new
  review offers.
- **Publication.** The [candidate](haven_camera/recorded_report.py)
  requires unique coverage of every Fluent object. Use the 200 ms
  comparison tolerance and 0.35 minimum box intersection over union
  only to veto a replacement. Additional subjects must appear during
  confirmed activity. Preserve the original for ambiguous assignments,
  competing visits, existing spatial facts or decisions, missing paths,
  weaker coverage or insufficient gain. Limit a candidate to 8,192
  confirmed matches and the report to 512 current observations.
- **Commit.** Recheck the approved writer, visit revision, recording,
  gallery, erasure and expiry. A successful transaction replaces the
  visible tracks and paths, saves decisions and timed boxes, records
  the job outcome and emits one history-only `amended` revision. The
  visit clock and recording UUID stay fixed. The old paths remain under
  the existing [deletion rules](#review-and-deletion-during-replay).
  The original is independently readable throughout replay and on
  failure. A stale or failed attempt publishes nothing.
- **Check the result.** Compare `replay_published` and `replay_unchanged`
  with the completed and partial job counts. A missing prefix can still
  permit replacement if all activity is covered. A report stage of
  `complete` describes the source of current objects. Check the recording
  index separately for actual video gaps. [Playback](#recorded-playback)
  checks the current recording and paths on every read.

The [private catalog layout](../../docs/services/camera/design.md#recorded-annotations)
documents playback timing and identity lookup. Run the replay tests
above and repeat the [guarded checks](../../docs/services/camera/verification.md#recorded-reports)
from the repository root with the pinned model and cached test images.

```sh
OPENBLAS_NUM_THREADS=1 services/camera/test-face-pilot.sh --visit-replay RecordedFaces
```

### Recorded playback

Camera 0.35.24 adds [recording reads](../../docs/api-reference.md#recorded-visit-playback)
to [agent visit reads](#agent-visit-reads). Keep recording off outside
isolated checks. Only closed visits with a finalized recording can expose
a reference. Discovery needs no decoder. Neither discovery nor playback
queues analysis, opens a camera or creates a second stored file.

- The [reader](haven_camera/playback.py) checks the visit, revision,
  ownership, expiry, masks and erasure state. It verifies the entire
  sealed set on the private volume on each request. It keeps verified
  descriptors and releases the volume lock before decoding. It rechecks
  the catalog after I/O. A stale or damaged set stays unavailable.
- The [encoder](haven_camera/playback_encoder.py) needs the video extra.
  A low-priority, memory-limited process with a ten-second timeout seeks
  to a keyframe, checks source PTS and writes a silent H.264 MP4 in
  memory. Each part begins on a keyframe and ends at the first file
  boundary, gap, 300 pictures or picture starting at least five seconds
  from the start. The final picture can extend past five seconds. The
  64 MiB response limit applies to each part. The original stays intact.
- One index read and one encoder can run per service process. A busy
  slot returns 503 privately. Repeated ranges regenerate the part.
  Prefer one bounded full read per part. No cache survives a request.
  The recording timeline and optional [annotations](../../docs/services/camera/design.md#recorded-annotations)
  use the same millisecond clock, including after a seek or resolution change.

Use the replay test environment above and a private temporary directory.
The optional export contains only generated before and after responses
and a silent part. Mount the directory read-only at the corresponding
test path in the isolated agent container. Set `HAVEN_CAMERA_TEST_PLAYBACK`
there too and run `tests/test_camera_visits.py` with disposable PostgreSQL.

```sh
export HAVEN_CAMERA_TEST_PLAYBACK="$(mktemp -d)"
HAVEN_CAMERA_TEST_LOOPBACK=1 PYTHONPATH=.:tests python -B -m unittest -v test_playback test_recorded_replay
```

See [generated playback checks](../../docs/services/camera/verification.md#recorded-playback).

### Rehearse recording and review

Use the [guarded recorder](#guarded-event-recording) test environment,
the pinned CPU model, camera extras and private temporary storage. Keep
`AUTONOMY_CAMERA_ALERTS={}`. Use three empty **disposable** databases on
the test PostgreSQL host. The supervisor lock applies to a whole database.
The [load comparison](tests/recording_smoke.py) takes their names as
arguments and gets connection options from `HAVEN_CAMERA_TEST_DSN`.
It runs one pilot, then three independent pilots with synchronized
loopback RTSP starts. Each still owns only one generated camera.

```sh
export OPENBLAS_NUM_THREADS=1 HAVEN_CAMERA_TEST_LOOPBACK=1
export HAVEN_CAMERA_TEST_REVIEW="$(mktemp -d)"
export HAVEN_CAMERA_TEST_CLIENTS="$(mktemp -d)"
PYTHONPATH=.:tests python -B tests/recording_smoke.py cam_test cam_two cam_three
PYTHONPATH=.:tests python -B -m unittest -v test_recording_review
```

Compare confirmed person frames, preview overwrites, first-report
delay, writer backlog and missing milliseconds with the age and drain
of each replay queue. Two CPU tasks compete throughout both runs.
Each pilot requests its longest part during replay, then opens it at
the current revision. A revision change can invalidate the first read.
The [recovery case](tests/test_recording_review.py) uses scripted
detections, a turned face and real codecs. It exports a failed-analysis
clip and the beginning and late arrival from a long recording.

Mount `HAVEN_CAMERA_TEST_REVIEW` read-only and `HAVEN_CAMERA_TEST_CLIENTS`
writable in an isolated agent test container. Set each variable to its
in-container path. With temporary pairing history run
`python -m pytest -q tests/test_camera_visits.py -k recording_after_recovery`.
Use the resulting **host** client directory for both of these checks
in fresh builds before the generated media expires.

- From the [dashboard](../agent/frontend/README.md#build-and-check),
  run `npm run build` and `npm test`. Chromium intercepts all requests.
- From the [companion](../../../havencore-companion-app/docs/companion-roadmap.md#implementation-handoff),
  run `./gradlew --offline :app:testDebugUnitTest --rerun-tasks --tests '*VisitHistoryTest.recording*'`.
  Robolectric uses local mock HTTPS. Force a new run when changing exports.

Keep the temporary files outside both repositories. Discard them after
verification. See [results and limits](../../docs/services/camera/verification.md#recording-and-review-rehearsal).

### Guarded two-pass worker

Camera 0.35.15 adds `clear_replay` to a single camera in settings v1.
It defaults off. Existing profiles, paired recognition and shadow
processing stay as configured. Use generated inputs and isolated services.
No Compose service or fixture enables this option.

Follow the [disposable pilot prerequisites](#prepare-a-disposable-catalog).
Keep one approved RTSP pair with the same upright view and masks,
`owner: pilot`, `mode: production` and `delivery: dry_run`. Pin a new
revision after import. These example camera fields describe the generated
loopback case with matching disabled. The example scans every sampled
preview. The failure tests also check motion with focus enabled.
The two reader dimensions belong to this example only.

```yaml
clear_replay: true
capture: {detect_fps: 10, pre_roll_s: 20, post_roll_s: 8, ring_mib: 64}
detector: {preferred: cpu, motion: false}
recognition: {enabled: false, sub: [540, 320], main: [2160, 1280]}
```

- Require 28 seconds total pre-roll plus post-roll, positive pre-roll,
  64 MiB and at most 10 Fluent samples/s. Declare both sizes even when
  recognition is off. Only explicit `recognition.enabled: true` allows
  the [private matcher](#recognition-within-clear) on Clear. Paired
  matching stays off in this mode. No projecting faces between feeds.
- One supervisor owns both readers and the writer. In 0.35.17,
  `detector.preferred` selects `cpu` or `coral_usb` for Fluent. Use
  `cpu` for the CPU release candidate. The optional Coral path keeps
  one delegate ready for motion and periodic scans between visits.
  The [pinned ONNX model](#reproduce-the-benchmark) is required in both modes.
- On Coral failure the [pool](#scheduling-and-recovery) retries all tiles
  on CPU within the original deadline while the frame is current.
  Fallback allows one scan per 400 ms of source time. Explicit CPU
  selection has no such limit. A rate-limited scan counts as a gap and
  interrupts any open replay interval. The visit stays in history
  while the pool reconnects. Check [health](#camera-health) for the
  current backend, gaps and rate limits.
- Clear copies the scan policy with CPU selected and keeps the same
  view, masks, allowed classes and score floor. Two dedicated CPU
  sessions handle one Clear scan at a time with a shared 400 ms
  deadline, independent of Fluent fallback. Use Linux with glibc.
  The [recovery child](haven_camera/clear_worker.py) prepares at most one
  extra masked picture and shares startup for up to three chunks.
  The optional native animal and vehicle search stays off.
- Allow 300 ms on either side plus 200 ms of skew per side. These
  rehearsal margins do not establish physical alignment. Check private
  health counts such as `clear_complete`, `clear_published`,
  `clear_unchanged`, `clear_reset` and `clear_scan_timeout`. A missing
  main binding or duplicate endpoint leaves Fluent alone with
  `clear_unavailable`. Fix the private files and restart for another
  attempt. An established reader can reconnect in a new epoch.
- No sound, saved stills, clips or delivery. Every revision stays in
  history. The broker remains offline. Check the [limits on replacement](#atomic-visit-revisions).
  On [pause or switchback](#stop-or-switch-back), drain replay before
  releasing ownership. Remove `clear_replay` for a legacy revision.

With the [guarded matcher prerequisites](#rehearse-the-guarded-matcher)
and `HAVEN_CAMERA_TEST_MODEL` set to the pinned SSD, run from the repo
root. The script creates its own database and local synthetic gallery.
It checks CPU alone and [simulated Coral on Fluent](../../docs/services/camera/verification.md#fluent-coral-with-cpu-clear)
using a separate ONNX session. Neither case needs a USB device or the Coral image.

```sh
OPENBLAS_NUM_THREADS=1 services/camera/test-face-pilot.sh --two-pass
```

The CPU loopback case also checks [recovery after erasure](tests/two_pass_smoke.py).
After switchback, the driver backs up the stopped camera schema and
matching media directory. It erases the synthetic profile from camera
history and saves a newer checkpoint. In a fresh database on the
driver's disposable PostgreSQL server it restores the old dump, then
runs `init` and `history-restore` twice. Expect one erased profile
fingerprint and no stale visit, paths, face decisions or notices.
The test excludes the gallery. Keep [coordinated recovery](../../docs/services/camera/preflight.md#recovery-evidence)
separate.

For the [agent contract check](../../docs/services/camera/verification.md#two-pass-agent-reads),
set `HAVEN_CAMERA_TEST_REPORTS` to a new file under a private temporary
directory before running this command. The H.264 case exports three
generated history snapshots. Pass the file read-only to the isolated
agent test process under the same variable. Use a disposable database
and run `tests/test_camera_visits.py` from the agent checkout.

For [failure and ownership checks](tests/test_two_pass.py) set
`HAVEN_CAMERA_TEST_DSN` to a separate disposable PostgreSQL database.
Include the `mqtt` extra to check broker startup with a fake client.
From `services/camera` run the following with the same CPU model.

```sh
OPENBLAS_NUM_THREADS=1 HAVEN_CAMERA_TEST_LOOPBACK=1 PYTHONPATH=.:tests \
  python -B -m unittest -v test_two_pass test_coral test_clear_tracks test_ring
```

Check for skipped tests. See [results](../../docs/services/camera/verification.md#guarded-two-pass-worker)
and [upgrade limits](EXTENDING.md#upgrade-or-revert). Leave the pilot off.

### Policy verification

Camera 0.33.0 reports the configured labels, recognition, line IDs and
zone timers on [private health](../../docs/api-reference.md#private-camera-visits).
The tracker emits the spatial default `dwell_s` for every supported class
in every zone, plus each configured camera rule timer for its own class
and zone. Enable spatial analysis before expecting zone or line events.
The agent checks these inputs for every rule. It owns modes, schedules,
recipients and actions. A policy save never publishes a camera timer.
Review and save again if the reported capabilities change. See the
[activation gates](../../docs/services/camera/design.md#deliver-camera-alerts).

To repeat the [generated check](../../docs/services/camera/verification.md#policy-activation)
use the disposable PostgreSQL and loopback environment from
[pilot sound](#pilot-sound) with both pinned CPU models. From
`services/camera`, write only synthetic private API responses to a
new file in a temporary directory.

```bash
trial=$(mktemp -d)
export HAVEN_CAMERA_TEST_FEED="$trial/feed.json"
python -B -m unittest discover -s tests -p policy_feed.py -v
```

Mount that file read-only in a separate offline agent test environment,
set `HAVEN_CAMERA_TEST_FEED` there to the mounted path and run
`python -m pytest -q tests/test_camera_alerts.py` from the agent root
with a disposable registry. The test uses a loopback HTTP feed, fake
presence, recipients and simulated time. It needs no device, real topic,
agent configuration change or shared broker. The optional generated
cases skip when the variable is absent.

### Pilot sound

Camera 0.32.0 can analyze one separately consented RTSP microphone on the
selected pilot camera. Use generated streams in isolation. Video readers
still request video alone. Neither a video URL, a playback grant nor a
shadow setup edit enables this input.

1. Stop the pilot. Check the [private input precautions](#private-rtsp-inputs)
   and budget for one extra TCP session and one CPU classifier. Supply
   the [pinned YAMNet model](#configure-a-synthetic-trial) under `/models`.
   In the selected inventory binding, keep the video roles and add a
   distinct audio reference, a unique microphone ID and allowed classes.
   This example shows the relevant fields of one binding.

   ```yaml
   microphone: entry_mic
   sounds: [knock]
   rtsp:
     sub: {endpoint_ref: low_feed}
     main: {endpoint_ref: high_feed}
     audio: {endpoint_ref: mic_feed}
   ```

2. Supply `/run/camera-streams/mic_feed` as a private endpoint file.
   Use one continuous mono or stereo track at 8–96 kHz. The reader
   requests only audio. It never falls back to a video role, a fixture
   or a host device. Reversing sub and main leaves audio unchanged.
3. With explicit consent, add the following to the matching camera in
   settings. Keep `owner: pilot` and `delivery: dry_run`. Publish and
   re-pin the revision as in [pilot preparation](#prepare-a-disposable-catalog).

   ```yaml
   audio: {enabled: true, microphone: entry_mic, classes: [knock]}
   ```

4. Check the private camera's `audio.status`, `flag` and `windows` in
   health. A bad endpoint file requires a corrected mount and restart.
   A lost connection, stalled decoder, failed model or discontinuity
   discards pending results and restarts the reader with backoff up
   to 30 seconds. Retries use the original endpoint and recheck the
   guard, pinned revision and writer. Video can keep recording visits.
   Unavailability, silence or clipping degrades health, which withholds
   agent delivery even for video. Check [timing](#sound-and-video-timing)
   before interpreting coincidences.
5. To withdraw consent immediately stop the supervisor. Publish
   `audio.enabled: false`, re-pin and restart for video alone. A
   revision change fences old writes. On detecting the change the
   supervisor kills the decoder and clears queued onsets. Existing
   labels follow visit retention. No audio is saved.

To repeat the [generated checks](../../docs/services/camera/verification.md#pilot-sound),
use the [test environment](#generated-rtsp-visit) with
`HAVEN_CAMERA_TEST_YAMNET` set to the absolute model path. From
`services/camera` run the following with the camera extras installed.

```sh
HAVEN_CAMERA_TEST_LOOPBACK=1 python -B -m unittest discover -s tests -p test_pilot_sound.py -v
```

### Stop or switch back

- Stop the supervisor for an immediate halt. A missing pilot never
  authorizes legacy capture. For a persistent pause publish a new
  revision with `enabled: false` and `delivery: dry_run`. Re-pin and
  restart the same pilot service for history maintenance and deletion
  with no reader. Disabling a camera blocks its retained media under
  the existing privacy rules. A later resume cannot unblock those files.
- For a planned switchback disable the agent pin and drain old automation
  and delivery work. Stop the pilot and wait for the readers, matcher
  requests, recorded replay and media writer to finish. Publish a fresh production
  revision with `owner: legacy`, `delivery: dry_run`, sound disabled
  and `clear_replay`, `local_recording` and `recorded_replay` omitted.
  Keep the camera enabled, same ID, source, host inventory and media
  permissions. The legacy HA path cannot honor masks. A pause, existing
  mask or changed binding blocks the handoff. Leave capture off if the
  old path cannot honor all current restrictions.
- Update the pinned revision and start the same service and catalog.
  No RTSP reader runs. A local permission socket now admits only fresh
  legacy triggers. Check zero pilot writers in health, one new synthetic
  burst and no queued delivery. Keep the guard, [review and erasure](#review-generated-visits),
  grants, retention and [recovery checkpoint](#recover-a-history-backup).
  Never roll the database back to switch producers. Re-entry requires
  another explicit revision and a new run.

## Shadow service

CAM-05f adds the off-by-default `camera-shadow` Compose profile. One
[supervisor](haven_camera/shadow.py) holds a PostgreSQL session lock,
reconciles the private media directory, recovers each enabled visit writer
once and starts the shared scanner pool. Each camera consumes its latest
sample independently. A scan gets up to 400 ms including both tiles, capped
by the remaining 1 s sample lifetime. Busy, stale and timed-out scans count
as gaps. The supervisor ticks silent cameras every half second and sweeps
storage and checks free space every minute. A lost database session or
changed revision stops the run. A second supervisor cannot take over an
active session. Read replicas use `service.reads(dsn, token)` only.

Keep the agent's `AUTONOMY_CAMERA_ALERTS` at `{}` outside isolated tests.
The updated agent [blocks shadow and replay delivery](../../docs/services/camera/readiness.md#delivery-boundary)
even with an armed policy. Shadow issues no delivery authority. Older agents can still act on shadow visits independently
of the worker's `delivery: dry_run`.

### Camera health

Camera 0.22.0 extends the private supervisor report used by
[agent visit reads](#agent-visit-reads). On the dashboard open
**Cameras → Health** or use **Camera visits → Camera health** on a
personal phone. Select a service camera and refresh for a new
[five-second report](../../docs/api-reference.md#camera-health).
A fresh report can describe a stalled stream. A gap leaves activity
unknown. An idle legacy mirror waits for the next independent burst.

- The worker counts processed substream samples, including quiet
  frames and gaps. It compares process-local fingerprints of successive
  successfully processed masked RGB samples of the same size and epoch.
  Repeats can reflect a still scene. Fingerprints stay inside the scanner
  and clear on stop. Input lag uses the older of mapped observation and
  arrival at scan start. HA proxy timing cannot measure camera exposure.
- A scan counts once across all tiles. The mean includes preprocessing
  and queue time for completed detector scans only. Check scan gaps,
  timeouts, rate limits, pending and overwritten frames alongside the
  mean. Counts reset on worker replacement. Retuning can replace the
  scanner and reset HA input counters while preserving the reader.
  CPU fallback after a Coral fault limits each camera to one scan per
  400 ms. A configured CPU detector has no such fallback limit.
- Recognition counts come from the optional [legacy mirror](#passive-legacy-comparison-and-rollback).
  Only completed comparisons contribute. A skipped copy supplies no
  result. The shadow worker never runs another recognition pass for
  health. With no mirror the metric is unavailable.

#### Private load counters

In camera 0.35.18 request `GET /v1/health?load=1` from the private
supervisor with the existing read credential. See the [operator check](../../docs/services/camera/operator.md#start-and-stop-shadow).
Only this query adds `load`. A null value means no detector pool.
Counters reset with a new pool, normally on supervisor restart.
Polling, camera retuning and detector reconnects preserve totals.
Compare the existing worker's `stream` gaps, timeouts, rate limits
and overwritten previews over the same period. Worker resets can
occur independently.

- `motion` counts cameras with a local or global motion window.
  It starts when the scanner detects movement and runs to the source
  quiet deadline, reset or stop. Cameras without the activity policy
  contribute only to detector demand. `outstanding` counts admitted
  Fluent scans including the one in service. Periodic scans count too.
  Each group gives the current and peak count, disjoint time and
  entries for one, two and three or more, plus continuous periods
  at two or more in `overlaps` and `overlap_ms`. A brief overlap
  remains visible even after both cameras go quiet.
- `load.cameras` gives per-camera count, mean and maximum milliseconds
  for waits through lock acquisition or cancellation, and for the
  first saved observation after a motion window starts. This latency
  includes processing from the triggering sample through commit.
  Compare samples with `motion_windows`. Missing reports add no latency.
  The no-writer benchmark uses first confirmed association instead.
  `coral_calls`, `cpu_calls` and `clear_cpu_calls` count attempted
  image calls, including failed tiles. `fallback_scans` counts complete
  CPU substitutions only.
- Clear reports validated samples per second of chunk work, peak
  requested backlog at chunk completion including that chunk, and
  time from activity end through the history publication decision.
  Successful chunks can precede an abandoned interval. Check existing
  `clear_*` counts for interruptions. The benchmark measures through
  replay completion and also reports throughput during input alone.

### Isolated image check

From the repository root with the [pinned CPU model](#reproduce-the-benchmark)
and the PostgreSQL and Mosquitto images from Compose cached locally, run

```sh
HOST_IP_ADDRESS=127.0.0.1 docker compose --env-file /dev/null --profile kokoro --profile camera-shadow config --quiet
docker build -t havencore-camera:0.35.18 services/camera
HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx services/camera/test-shadow.sh
```

[The test](tests/shadow_smoke.py) runs three disposable containers with
networking disabled. It generates credentials, sends a synthetic burst over
loopback, checks dwell and stopping in visit detail and checks the private broker. No household services,
USB or GPU are needed. See the [results and limitations](../../docs/services/camera/verification.md#shadow-comparison).

### Rehearse an upgrade and rollback

Use the [rehearsal pins](../../docs/services/camera/verification.md#two-pass-release-rehearsal)
or build from the corresponding clean Git exports. Use `docker build
--iidfile` for each image and keep the IDs with the local package inventories.
The test mounts the checked-out agent code read-only, so match that source
to the agent image. Use the pinned [SSD](#reproduce-the-benchmark) and
optional [YAMNet](#configure-a-synthetic-trial) files. From the repository
root with the three ID files under a private temporary `$trial` directory run

```sh
export HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx
export HAVEN_CAMERA_TEST_YAMNET=/absolute/path/to/yamnet.onnx
export HAVEN_CAMERA_TEST_AGENT_IMAGE=$(cat "$trial/agent.id")
export HAVEN_CAMERA_TEST_PREVIOUS_IMAGE=$(cat "$trial/previous.id")
services/camera/test-shadow.sh "$(cat "$trial/cpu.id")"
```

The previous CLI creates the schema and checkpoints revision 1. Both
images must agree on the seed 42 replay. The candidate repeats the offline
migration twice and checks both pointers before running the normal
image check with simulated HA and paired access, including a reviewed
restore at revision 5 and pause at 6. Even when paused the supervisor
must prevent a competing claim by the old worker. After shutdown the script pipes
`pg_dump` into a separate empty database on the same disposable server.
It rotates the test read credential and starts the previous worker on the
restored state with the same media volume. Recording stays off.

The [rollback check](tests/rollback_smoke.py) expects both readers to
agree on the history, grouping, change cursor and current configuration.
Both the CLI and setup API must refuse to restore the enabled checkpoint.
The [agent](tests/visits_smoke.py) checks current grants again. A failure
stops the rehearsal. The exit trap removes the test containers and volumes.
The script never accepts a database address or an existing volume.
Only this synthetic shadow history uses the older reader. For a pilot,
reviewed history, erased profiles or retention cutoffs, follow the
[reader restrictions](EXTENDING.md#upgrade-or-revert) and the
[guarded switchback](#stop-or-switch-back).

For the separate 24-hour virtual reader test, use a clean export or
the unpacked source archive. Set `tests` to its absolute camera tests
directory. Run against the CPU image by ID without a worker, streams
or model files.

```sh
docker run --pull never --rm --network none --read-only --cap-drop ALL \
  --security-opt no-new-privileges -v "${tests:?}:/checks:ro" \
  --entrypoint python "$(cat "$trial/cpu.id")" -Bu /checks/day_replay.py
```

Expect eight stalls per camera, stale packet rejection, at most one
pending preview per camera and empty rings after stop. This exercises
the real buffers with a simulated consumer. Check decoding and inference
separately with the [guarded worker](#guarded-two-pass-worker).

### Operator configuration

Keep all existing Compose profiles when adding `camera-shadow`. Explicit
`--profile` options replace the configured selection on the test host.
The validation example assumes Kokoro is already selected.

The profile alone has no host ports, household network, agent credentials,
HA client, real broker or device mounts. PostgreSQL and Mosquitto have no
network and use separate private Unix socket volumes. Only the camera
service receives those mounts. The database stores shadow history in
`shadow_pgdata`. Treat that volume and its backups as private. Only the
isolated broker receives `haven/camera/visit`. Never bridge it to production.
Keep a trial time-limited and budget for metadata growth.
[Visit expiry](#bound-visit-history) is off by default.

- Use a private, ignored `volumes/camera-shadow/` on the host. In `config/`,
  place [settings.yaml](fixtures/shadow.yaml), [inventory.yaml](fixtures/shadow-inventory.yaml)
  and two different files named `read` and `mirror`. Generate each token
  independently with `secrets.token_urlsafe(32)`. Allow container UID 1883
  to read the files. Keep them out of environment dumps and command lines.
  For video, place `ssd_mobilenet_v1_12.onnx` in `models/`. No downloads occur at startup.
- Validate with `haven-camera-settings validate settings.yaml --inventory inventory.yaml`.
  Use `mode: shadow` and `delivery: dry_run`. Choose one preferred backend
  for all enabled video cameras. The default image uses CPU. For `coral_usb`
  use the [optional image](#coral-image-and-device-free-check), [scoped USB](#scoped-usb-for-an-approved-trial)
  and `ssd_mobilenet_v1_coco_quant_postprocess_edgetpu.tflite` in `models/`.
  ONNX must load before the pool starts. An absent interpreter, bad compiled
  model, runtime mismatch or unavailable USB device leaves ONNX at reduced
  rate. Inspect `backend`, `reason` and camera counts in
  [private health](../../docs/api-reference.md#private-camera-visits).
- Each camera has one source. For `fixture`, put generated video under
  `fixtures/<ref>.sub.mkv`, plus `<ref>.main.mkv` for positive pre-roll.
  Playback runs once. For `legacy`, set pre-roll to zero. Only an
  explicitly mapped burst can supply samples. For `ha`, use the
  [sensor-only configuration](#home-assistant-inputs). For `rtsp`, use
  [private inputs](#private-rtsp-inputs). Apply masks from both YAML files
  before motion and detection. The service rejects credentials in settings,
  recording, recognition and automatic enrollment. For optional sound,
  bind a [separate local input](#local-sound). The service can record
  spatial facts. It never executes rule actions, opens reviews, saves
  pictures or sends alerts.
- First startup publishes revision 1 in an empty shadow database. Without
  [dashboard setup](#dashboard-camera-setup), later
  starts require the mounted settings and inventory to match the active
  revision. For changes, stop analysis, use the [revision CLI](#publish-and-restore)
  against the isolated socket with `HAVEN_CAMERA_SETTINGS_DSN` set to
  `host=/run/shadow-db dbname=camera_shadow user=camera_shadow`, update
  the mounted files and restart. Disable an individual camera with
  `enabled: false`. Leave the service stopped when none are enabled.

### Private RTSP inputs

Camera 0.24.0 adds a shadow source. Keep the existing face service
authoritative and leave delivery off. The [example](fixtures/shadow-rtsp.yaml)
starts paused. It needs setup enabled if it is the only camera. Validate
the binding offline from `services/camera` with no stream, token or database.

```sh
haven-camera-settings validate fixtures/shadow-rtsp.yaml --inventory fixtures/rtsp-inventory.yaml
```

1. Match the camera ID, `adapter: rtsp` and logical `ref` in settings and
   [operator inventory](fixtures/rtsp-inventory.yaml). Supply `rtsp.sub`
   and optionally `rtsp.main`. Set `main_stream: true` exactly when main
   is supplied. Each `endpoint_ref` names a distinct file using the same
   lowercase ID syntax as a camera. Only the supervisor resolves these
   names. The CLI checks structure and capabilities offline. SQL stores
   the logical source ID and a host policy digest. Use a fresh camera ID
   and new grants for a replacement.
2. The optional [streams override](../../compose.camera-streams.yaml)
   mounts only `volumes/camera-shadow/streams/` at `/run/camera-streams`
   read-only on the worker and adds an internal bridge. The base profile
   has neither. Supply one regular file per reference, readable by UID
   1883. Use one ASCII RTSP URL of at most 2,048 characters per file,
   with a literal private or loopback IPv4 address. Symlinks, hostnames,
   public addresses and non-RTSP schemes fail. Keep files out of Git,
   environment dumps, arguments and logs. Rotation takes effect on reader
   replacement or service restart. Automatic retries use the same binding.
3. Use only a trusted, isolated publisher. RTSP over TCP here is plaintext.
   The override supplies no relay, host port or LAN route. A publisher
   sharing the bridge can reach the authenticated worker API. Keep the
   bridge private and restrict any future upstream connectivity separately.
   Do not join a household network for this test. Validate the merge
   from the repository root without starting services.

   ```sh
   docker compose -f compose.yaml -f compose.camera-streams.yaml --profile kokoro --profile camera-shadow config --quiet
   ```

4. Each input can specify measured `timing.delay_ms` and
   `timing.uncertainty_ms` together. The example values are synthetic.
   Leave timing out when unknown. [Alignment](#masked-recovery) then
   refuses to pair the frames. Delay counts against the reader's 1 s
   freshness limit. A fresh timestamp cannot prove exposure time.
   The microphone fixture clock is independent of RTSP.
5. The preview reader masks decoded frames before scanning. Positive
   pre-roll also opens main and buffers compressed, potentially unmasked
   packets in RAM. Recovered RGB uses the combined exclusions. Set
   `pre_roll_s: 0` for preview alone. Swapping roles moves calibration
   with each input. Confirm both views cover the same normalized scene.
   Home Assistant main and sub labels control only availability reporting.
   A stalled required reader marks video stalled even if HA is available.

For the [isolated image test](../../docs/services/camera/verification.md#private-rtsp-shadow-inputs),
provide the pinned SSD and a cached agent image. Run separately from the
sound and rollback checks, with their optional variables unset.

```sh
HAVEN_CAMERA_TEST_MODEL=/absolute/path/to/ssd_mobilenet_v1_12.onnx \
HAVEN_CAMERA_TEST_AGENT_IMAGE=agent:latest HAVEN_CAMERA_TEST_RTSP=1 \
services/camera/test-shadow.sh havencore-camera:0.35.18
```

The script creates a disposable internal network and generated H.264
publisher. It tests both setup paths, checks CPU scans and pauses the
worker. It accepts no camera address.

### Generated RTSP visit

Camera 0.26.0 distinguishes two interruptions in private visit history.
Both use `kind=gap` and `label=coverage`. Neither starts a visit, extends
activity or proves a departure.

- A received preview that misses inference counts toward health `stream.gaps`.
  During a visit the first in a run records `source=tracker` with its
  frame sequence and timing. Tracking can resume in a fresh segment.
  A motion skip or a successful empty scan is a separate outcome.
- A preview reader reset, including the watchdog expiring during silence,
  closes the old visit with `end_reason=reset` and a history-only revision.
  The writer records `source=reader` when it sees the epoch change, even
  without a new frame. The marker has no sequence or frame timing. It
  counts against the same 512-observation limit. A full visit still closes.
  A main-only outage affects health and buffered recovery independently.

To repeat the [synthetic walk and interruption checks](../../docs/services/camera/verification.md#generated-rtsp-visit),
use the [CPU test environment](#reproduce-the-benchmark) with
`HAVEN_CAMERA_TEST_MODEL` set to the pinned ONNX file. Set
`HAVEN_CAMERA_TEST_DSN` to a disposable PostgreSQL 15 database and run
from `services/camera`.

```sh
HAVEN_CAMERA_TEST_LOOPBACK=1 python -B -m unittest discover -s tests -p test_rtsp_visit.py -v
```

Expect three tests. Missing prerequisites skip these checks. The paired
walk uses synthetic HA reports and reads masked main frames from RAM.
The short local walk needs no sensor. The interruption test uses only
previews. All publishers serve generated H.264 on loopback with the
broker disconnected and recording, recognition and delivery off.

### Fluent visits on loopback

For the [preview-only checks](../../docs/services/camera/verification.md#fluent-visits),
use the same [CPU environment](#reproduce-the-benchmark), pinned
`HAVEN_CAMERA_TEST_MODEL` and disposable PostgreSQL 15
`HAVEN_CAMERA_TEST_DSN` as above. From `services/camera` run

```sh
OPENBLAS_NUM_THREADS=1 HAVEN_CAMERA_TEST_LOOPBACK=1 PYTHONPATH=.:tests \
  python -B -m unittest -v test_fluent_visit \
  test_rtsp_visit.VisitTests.test_scan_timeouts_then_silent_reader_with_healthy_peer
```

Expect five tests. The [shadow cases](tests/test_fluent_visit.py) set
`capture.pre_roll_s` to zero and use only the generated 1536 × 432
preview. They check the mixed visit and individual inventory class
filters, masked crossings, continuation, restart and pause. The
[interruption case](tests/test_rtsp_visit.py) holds one frame steady
on two independent readers to separate failed scans from a silent
publisher. Check `stream.overwritten` as well as `stream.gaps`.
A newer preview can replace a queued frame before inference starts.

### Dashboard camera setup

For listing cameras, enabling individual HA stills and editing locations
use [All cameras](../../docs/api-reference.md#dashboard-camera-overview).
The following instructions apply only to shadow processing.

Camera 0.20.0 offers optional [setup administration](../../docs/api-reference.md#dashboard-camera-setup)
under **Cameras → Setup & profiles**. The dashboard has no login. Restrict
access to trusted operators before enabling it. Keep the ordinary profile
and [agent visit reads](#agent-visit-reads) independent of setup.
The agent also supports [phone configuration](../../docs/companion-pairing.md#phone-camera-setup)
with a separate grant per camera. The private setup credential stays
on the server. Kiosks cannot use these controls.

Keep [agent alerts](../../docs/companion-pairing.md#camera-alerts)
disabled for shadow sources. The [setup screen](../../docs/services/camera/owner-review.md)
cannot establish whether an independent agent or existing routine is
armed. Pausing here affects only the selected shadow worker.

1. Start with the [operator configuration](#operator-configuration).
   Use a fresh camera ID for a replacement. Review the new masks and
   bindings and revoke superseded grants before commissioning it. The
   editor cannot replace a source reference, take a URL or grant access.
2. Provision a separate random token named `setup` in the same private
   configuration directory as `read`. The supervisor and agent need read
   permission. [The override](../../compose.camera-setup.yaml) mounts only
   this credential on the agent and connects it to the private network.
   Check the merged configuration without launching any services.

   ```sh
   docker compose -f compose.yaml -f compose.camera-setup.yaml --profile kokoro --profile camera-shadow config --quiet
   ```

3. The inventory supplies preapproved cameras, including unused bindings.
   For [HA observation](#home-assistant-inputs), the optional inventory
   field `sources[].ha_inputs` lists the full logical inlet using the
   same ID and label pairs as the agent mapping. Otherwise the original
   mounted camera's `ha_inputs` supplies this list. The owner can select a
   subset and assign the two camera roles. Sensor labels stay pinned.
   Discovery is read-only and never starts an HA stream.
4. Test each role independently. A file test reads the first local
   sample. A stream test briefly connects to the selected private RTSP
   feed and checks clock progress, even while paused. Only dimensions
   return. Both clients show the requested role and the input used after
   any role swap. Allow for extra connections during tests and publication.
   Swap roles only for aligned views of the same scene. Availability and
   dimensions alone cannot verify alignment, blind spots or timing.
5. Preview a named change. To reuse the capture and object score choices,
   enter an unused profile ID. Existing profiles stay unchanged. Sound
   needs a bound [microphone and pinned model](#local-sound). A disk
   allowance and retention settings never enable recording. The sample
   comparison filters fixed object scores, sensor events and sound
   onsets. It cannot estimate detection accuracy or recover missing events.

The supervisor publishes a new immutable revision in PostgreSQL and
switches the selected writer between frames. Preparation probes the selected inputs
and checks model availability for new readers. An unchanged capture and sound
configuration with the same masks keeps the readers running. Changed inputs start a new
session. Peer workers retain their readers, trackers and eligible notices.
**Pause shadow processing** stops this worker, including microphone
analysis, even for the last camera. HA devices, the agent's passive HA
observer, face recognition and kiosk streams have separate lifecycles.
Existing face routines can still send alerts. Pilot controls stay separate.

With setup enabled the mounted settings seed can remain at the original
revision across restarts. The database records that base and verifies
the seed and host inventory before loading dashboard changes. A CLI
publication clears this exception. To return to CLI management, reconcile
the mounted settings with the active revision and remove setup access.
Never restore a stale seed over a newer pause or exclusion. A dashboard
restore applies only the selected camera's setup controls. It preserves
advanced policy, geometry and other cameras. Resuming, re-enabling
sound classes or restoring removed inputs requires a new explicit draft.

#### Edit zones, exclusions and lines

In **Setup & profiles**, choose a video source. **Zones, exclusions and
lines** uses a normalized grid without fetching a camera image. Check the
physical alignment separately. This editor applies to the shadow processor.
The original HA stream, face service and camera location labels are separate.

1. Choose a shape type. A zone records activity, an exclusion hides pixels
   and a line measures crossings from one side to the other. Select a
   named shape or add one with **New zone**, **New exclusion** or **New line**.
   Use up to 16 of each. Older unnamed camera exclusions get suggested IDs.
   **Fixed host exclusions** shows the operator's read-only vertices.
2. Adjust the starting shape or choose **Redraw shape**. Tap in order or
   use **Add vertex** and enter X and Y from 0 to 1. The top left is
   (0, 0). Use **Finish drawing** for a polygon. A line needs two points.
   Facing from A toward B, the right side is positive. **Reverse endpoints**
   flips that convention. The camera's [projection](#spatial-rules), if
   present, applies only to zones and lines. Exclusions stay in the source
   image plane.
3. Focus a numbered vertex or endpoint button and use the arrow keys for
   steps of 0.01 or Shift and an arrow for 0.001. Select a vertex to move
   it with one tap on the grid. Insert after a selected polygon vertex,
   delete a corner or remove a whole shape. **Undo edit** steps back
   through up to 30 edits in this editor. Keep IDs referenced by rules,
   sound or routes. A camera with custom spatial tuning must retain a
   zone or line. Changing zones or lines turns on spatial evaluation
   when at least one remains.
4. Pick a horizontal or vertical walk, set the fixed coordinate and
   optionally reverse the walk. **Preview changes** compares the same
   synthetic person in both configurations. It samples 61 reliable foot
   positions over 12 seconds, including a four-second stop halfway.
   Check the ordered facts, excluded samples and any points outside the
   calibrated plane. The walk assumes perfect detections and tests
   geometry only. It does not predict real tracking or alerts.
5. Review the vertex changes, especially any previously covered area.
   Confirm the named revision. A mask geometry change clears the selected
   readers, queues and ring and blocks older media through expiry. Renaming
   an exclusion alone leaves pixel coverage unchanged. Restoring a setup
   revision preserves the current geometry. To change it again, edit and
   preview a new draft.

### Agent visit reads

CAM-08a adds a separate, optional [Compose override](../../compose.camera-visits.yaml).
The shadow profile alone keeps these reads private. Adding the override
connects only the agent to the private network and mounts only the read
credential at `/run/camera-visits/read`. Limit file access to the service
users. The agent contacts the fixed private HTTP origin without redirects.
It receives no database, broker or media mounts. Remove the override and
recreate the agent to disconnect it during rollback.

**The dashboard has no login.** Before enabling reads, restrict the agent
and gateway to trusted users and review the [owner guide](../../docs/companion-pairing.md#visit-history-and-evidence-cam-08a).
Check the merged configuration without starting services.

```sh
docker compose -f compose.yaml -f compose.camera-visits.yaml --profile kokoro --profile camera-shadow config --quiet
```

The [agent reads](../../docs/api-reference.md#authorized-camera-visits) require
camera 0.17.0 or later. The shadow supervisor still saves no pictures or clips.
With camera 0.35.0, [measured paths](#measured-object-paths) also reach
the dashboard and phones with visit history through the
[agent projection](../../docs/api-reference.md#measured-path-playback).
History reveals movement even without clip access. Older workers keep
serving visits without paths.

Camera 0.35.16 adds the [two-pass report stage](../../docs/api-reference.md#two-pass-visit-reports)
to activity and detail for the same visit. Detail also supplies original
object times to keep Clear padding out of the visible visit clock. The
agent adds only permitted signal times. Regrouping uses the new members.
The [dashboard and phone](../../docs/companion-pairing.md#visit-history-and-evidence-cam-08a)
refresh open reports in place. Fetch paths again with the current
detail after a change. Keep the two-pass
worker history-only. The agent excludes Clear observations from delivery
even if a later activity update includes them.

[Visit-owned recordings](#recorded-playback) use separate reads. Keep
the following rules for member-owned evidence.

For an authorized worker with storage enabled, use the exact face decision
as sole owner of a crop and its thumbnail. For a silent clip, use one
object's visit member UUID as sole owner and set its track UUID. A sighting
from that member must lie in the half-open clip interval and match its epoch.
Use a common verified epoch for that recording. Keep other clips private.
Both kinds must match the camera and configuration revision. Shared files,
blocked derivatives and expired evidence stay unavailable. Reads verify
the requested visit revision, membership, file integrity and retention
around file I/O. The agent checks current evidence and phone rights again
after transfer, including on range requests.

With `HAVEN_CAMERA_TEST_AGENT_IMAGE` set, the isolated image check also
exercises [both agent projections](tests/visits_smoke.py) against the
throwaway supervisor. The temporary agent receives test read and edit
tokens, filters by zone, splits a signal after closure, rejects a stale
revision and restores the original grouping.

### Selected visit analysis

CAM-14g2 is an optional [agent read](../../docs/api-reference.md#private-visit-analysis)
for a personal phone. It defaults off. The Android UI does not call it.
For an isolated rehearsal, use generated closed visits with the
[read integration](#agent-visit-reads). Keep the alert map empty.
Only a requested visit starts work. A read never enables recording,
recognition, face review, chat or delivery.

1. Save a [dry-run camera policy](../../docs/api-reference.md#camera-rules-and-recipients).
   Use its positive revision and timezone. Obtain the recorded
   `config_revision`, line and zone IDs from the matching private camera
   history and settings. Confirm which direction points inward.
2. Keep one owner-managed JSON file per camera in
   `volumes/camera-shadow/config/scenes/`. Use a regular file named for the
   exact ID, for example `entry.json`, at most 8192 bytes. Keep other files
   and credentials outside that directory. This synthetic example enables
   movement only.

   ```json
   {
     "camera": "entry",
     "config_revision": 7,
     "policy_revision": 2,
     "boundary": "gate",
     "inward": "negative_to_positive",
     "approach_zone": "door",
     "after_hours": {"start": "22:00", "end": "07:00"},
     "glimmer": false
   }
   ```

3. For selected person crossings or approaches, set `glimmer` to true
   only with approval for local inference on masked silent clips.
   Separately, to compare a fixed doorstep, add a `doorstep` object
   with `clear_visit` and `clear_clip` UUID strings and `region` such as
   `[0.25, 0.25, 0.75, 0.75]` (normalized left, top, right, bottom).
   Set `approach_zone` and verify the retained reference clip starts
   clear. Leave this object out if the baseline is unknown. Read the
   [comparison limits](../../docs/services/camera/design.md#compare-doorstep-visits)
   before interpreting a result.
4. Layer the [profile mount](../../compose.camera-scenes.yaml) over private
   reads. Check the merged configuration without starting services.

   ```sh
   docker compose -f compose.yaml -f compose.camera-visits.yaml -f compose.camera-scenes.yaml --profile kokoro --profile camera-shadow config --quiet
   ```

The agent reads `/run/camera-scenes/{camera}.json` on every access check.
Replace a file atomically after reviewing revisions. Remove it to stop
new analysis and withhold pending results. An already submitted local
model request may finish. A changed policy, including a consent revision,
requires a new pin. Remove the overlay when retiring the integration.
No derivative goes to disk. The [synthetic checks](../../docs/services/camera/verification.md#selected-visit-analysis)
used a model stub and did not measure GPU contention or field accuracy.

### Dashboard visit edits

Camera 0.18.0 supports [dashboard filters and edits](../../docs/api-reference.md#dashboard-activity).
Filtering only needs the read integration. Grouping changes start off.
**Anyone who can reach the trusted dashboard can edit when enabled.**
For an authorized setup, provision a separate random URL-safe token
(43–128 characters, at least 32 random bytes) in the shadow configuration
file `edit`. Restrict it to the service users. The supervisor reads it
at startup. Never reuse read, mirror or HA credentials. Add the
[edit override](../../compose.camera-visit-edits.yaml) after the read
override to mount it read-only at `/run/camera-visits/edit` on the agent.
Validate the configuration without starting any services.

```sh
docker compose -f compose.yaml -f compose.camera-visits.yaml -f compose.camera-visit-edits.yaml --profile kokoro --profile camera-shadow config --quiet
```

The dashboard can edit only cameras with an active writer. Each operation
uses its own database connection with the supervisor's current writer
and settings checks. The default merged limit is 512 observations over
at most five minutes. Edits record history without sending fresh notices.
To disable editing, remove the edit override and credential and recreate
the agent and supervisor. A read-only replica cannot mount this operation.
Recording remains off in shadow mode. New silent clips carry explicit
sRGB metadata for browser playback. Old recordings are unchanged.

### Passive legacy comparison and rollback

Live comparison needs separate owner authorization. Review masks, the
existing capture and learning policy, enabled routines and recipients first.
The profile does not change them. For an authorized trial only, the additional
[mirror override](../../compose.camera-mirror.yaml) joins the existing face
service to the internal camera network and mounts only the mirror credential
and a local `bindings.json` from `volumes/camera-shadow/`. Map exact HA
entity IDs to unique inventory references, for example
`{"camera.synthetic_entry":"entry_burst"}`. The [adapter](../face-recognition/app/camera_shadow.py)
reads this map at startup. The face service remains the sole subscriber
responsible for the [legacy burst and outcomes](../../docs/services/face-recognition/README.md#mqtt-contract).
No new topic reaches the agent. No manual HTTP trigger or enrollment is copied.

The adapter offers the latest decoded frame to a background task without
waiting for the observer. It sends bounded RGB over private HTTP and a final
outcome code with an optional coarse rejection reason. No name, score,
snapshot path, person or event identifier crosses.
This link can carry unmasked pixels in memory. Use it only inside the trusted
single host where this is allowed. Source time is HA proxy receipt on that host,
with unknown exposure uncertainty. Each burst starts a new epoch. A busy
mirror, rejected input or disconnect can lose comparison data. There is no
retry, fallback capture or attempt to infer a person's identity.

To switch back, stop the shadow supervisor, remove the mirror override
and recreate the face service with its original configuration. Keep the
shadow volumes isolated. Verify a single legacy consumer and unchanged
routine selection. Never replay the outbox to an agent or reissue missed
triggers. If privacy settings have changed, verify the legacy policy still
satisfies them before continuing. Full producer cutover remains a separate
[pilot](../../docs/services/camera/verification.md#release-and-recovery).

## Home Assistant inputs

CAM-06a adds passive sensor observations to shadow history. An authorized
trial requires the separate [HA override](../../compose.camera-ha.yaml).
It attaches only the agent to the private camera network and mounts two
read-only files. The face mirror remains independently optional. Keep the
existing face registry, field of view, zones, pairing grants and HA
automations unchanged. No input requests a picture or runs a rule.

1. In the shadow settings, list the allowed logical input IDs and labels
   for each camera as in [shadow-ha.yaml](fixtures/shadow-ha.yaml). Use
   the [shadow inventory](fixtures/shadow-inventory.yaml) for the example.
   Validate and publish as for other settings changes. Omitting
   `ha_inputs` disables the inlet for that camera. Restore cannot add back
   removed inputs. Portable exports omit the list.
2. For sensors alone, set `adapter: ha` in both the source and inventory,
   specify `pre_roll_s: 0`, leave `main_stream` false and omit `detector`.
   Bind at least one sensor. A run with only HA inputs loads no model and reports
   `sensor_only`. Cameras using legacy, fixture or RTSP video also record
   fresh signals while waiting for video or after frames stop. Their video
   setup still requires the pinned model at startup.
3. In the ignored host directory `volumes/camera-shadow/`, create
   `config/ha` with a third independent token like the read and mirror
   tokens. Give the agent read access to this token and
   `ha-bindings.json` only. Follow the [synthetic mapping](fixtures/ha-bindings.json).
   The two files must agree on the camera ID and every input ID and label.
   The agent uses its existing HA connection settings. Never copy its
   HA credential into the camera service.
4. For each physical sensor, pin the HA entity registry entry's `id`
   as `registry_id` and its expected `device_id`. Contact and doorbell
   entries can explicitly override the camera's device ID. Bind each
   registry entry once. The [agent](../agent/selene_agent/services/camera_ha.py)
   follows entity renames after refreshing the registry. A replacement,
   disabled entry, ambiguous name, unexpected device or wrong domain
   cannot supply activity. Review replacements and issue fresh logical
   IDs before reuse. Keep legacy mappings and grants under separate review.

| Label | Accepted input |
|---|---|
| `person`, `animal`, `vehicle`, `motion` | A bound binary sensor changes from off to on. |
| `contact` | Both on and off transitions. Verify physical polarity locally. |
| `doorbell` | A rising binary sensor or a new HA event timestamp with event type `ring`. |
| `main`, `sub` | Optional camera entity availability only. No stream probe, geometry, audio or playback authority. |

The [observer](../agent/selene_agent/services/camera_bridge.py) uses
[HA WebSocket subscriptions](https://developers.home-assistant.io/docs/api/websocket/)
and [entity registry entries](https://github.com/home-assistant/core/blob/dev/homeassistant/components/config/entity_registry.py).
The HA account needs access to the registry, states and both subscribed
event types. Initial and reconnect snapshots establish availability only.
The [doorbell event state](https://developers.home-assistant.io/docs/core/entity/event/)
supplies its own timestamp. Binary changes use `last_changed`. Preserve
`data.event_id` verbatim if present, otherwise use the original timestamp
string. Never substitute a context ID, MQTT topic, burst ticket or outcome.

Each camera has a 32-event sender and a 32-event supervisor queue. The
[private inlet](../../docs/api-reference.md#private-camera-visits) expires
observations after two seconds. Synchronize the HA and HavenCore clocks.
During a registry refresh or reconnect the observer discards queued
changes and starts with fresh availability. Busy senders can drop old
events. There is no retry or catch-up. Monitor input status in private
health. To stop, remove the HA override when recreating the agent and
remove the logical inputs through a reviewed settings revision. For an
HA-only source, disable the camera or remove it from the revision.

To repeat the [combined test](../../docs/services/camera/verification.md#home-assistant-observation)
with a locally cached agent image, run the isolated image check above with
`HAVEN_CAMERA_TEST_AGENT_IMAGE=agent:latest` alongside `HAVEN_CAMERA_TEST_MODEL`.
The agent uses a synthetic HA server on disposable loopback.

## Local sound

CAM-06b adds opt-in microphone analysis to shadow mode. It can run alone
or alongside video and HA. The [pilot](#pilot-sound) uses a separate
RTSP audio session under exclusive ownership. Video readers discard audio.
HA capabilities, legacy bursts, voice sessions and kiosk playback confer
no microphone access. There is no audio upload, recording or transcription.

### Configure a synthetic trial

1. Compare [shadow-sound.yaml](fixtures/shadow-sound.yaml) with
   [sound-inventory.yaml](fixtures/sound-inventory.yaml). Each microphone
   has a unique logical ID in one inventory binding. Select a subset of
   its `sounds` in that camera's `audio.classes`, match `audio.microphone`
   and set `audio.enabled: true`. The camera must also be enabled. Use
   `adapter: microphone` with zero pre-roll and no detector for sound
   alone. With another source keep its adapter and add the same audio
   fields. Neither a video model nor HA is needed for sound alone.
2. Provide [yamnet.onnx](https://huggingface.co/zeropointnine/yamnet-onnx/tree/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf)
   in the private `models/` directory. The [CPU adapter](haven_camera/sound.py)
   verifies SHA-256 `1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19`
   before loading the same bytes into ONNX Runtime. Even level-only mode
   uses the model to flag interference. Nothing downloads at runtime.
3. Supply a generated Matroska input at `fixtures/<microphone>.audio.mkv`
   with one continuous mono or stereo track at 8–96 kHz. The
   [reader](haven_camera/audio_reader.py) accepts a synthetic file or
   a local named pipe. Start the stream with the reader. Use a pipe for
   ephemeral input. The service never starts a device or an upstream
   producer. A file plays once. Recreate the reader after an interrupted
   stream, a timing gap, a missing model or a changed settings revision.
4. Use the [revision workflow](#publish-and-restore). Stop analysis before
   changing inputs. Switch off `audio.enabled` to keep other sources active
   on restart. Restore cannot rebind an active microphone, revive it,
   add a class or broaden selected hours. Exports omit the microphone ID
   and clear consent. A revision change fences database writes at commit.
   On detecting it the supervisor clears queued results and terminates
   the worker, including native work or a blocked pipe read.

To reproduce the [isolated trial](../../docs/services/camera/verification.md#local-sound),
set `HAVEN_CAMERA_TEST_YAMNET` to the absolute model path alongside
`HAVEN_CAMERA_TEST_MODEL` for [test-shadow.sh](test-shadow.sh). The image
[generates](tests/synthetic_sound.py) a stereo tone and binds it separately
from the burst. Add `HAVEN_CAMERA_TEST_AGENT_IMAGE=agent:latest` to include
synthetic HA. For the wheel tests install the video, detection, api and
test extras and use the disposable PostgreSQL setup above.

### Interpreting results

The worker resamples to 16 kHz mono and runs one CPU thread per microphone.
It analyzes 975 ms every 480 ms, erases consumed samples and keeps only
the overlap for the next window. The first usable window establishes an
ambient floor. Silent or clipped windows and model scores of at least 0.2
for wind, rain or echo suppress both triggers. Echo is a possible acoustic
artifact. Its source is unknown.

- The [class map](https://github.com/tensorflow/models/blob/master/research/audioset/yamnet/yamnet_class_map.csv)
  supplies `knock`, `bark`, `impact`, `alarm`, `horn` and `glass_break`.
  Glass requires both glass and shatter scores. An impact is a thud,
  thunk, bang or crash. These experimental labels cannot replace alarms.
- Defaults require `min_score: 0.5` and a rise of `rise_db: 6` over
  ambient across at least `duration_ms: 20` of 5 ms bins. Set
  `persistence` for consecutive qualifying windows (default one).
  Each type has its own latch and `cooldown_s` (default five).
  A drop of more than 3 dB below threshold or a score below 70% of
  threshold releases the latch.
- Select `loud_change` independently for unclassified level changes.
  It defaults to `loud_db: 18` above ambient. Its score is the relative
  rise divided by 60 dB, capped at one. This measures neither calibrated
  sound pressure nor class probability. A simultaneous selected class
  takes precedence. Optionally limit level observations with
  `loud_hours_utc: [22, 23, 0, 1]`. By default all hours qualify.

### Sound and video timing

CAM-06c adds [sound context](haven_camera/sound_context.py) to private
[visit detail](../../docs/api-reference.md#private-camera-visits). Each
microphone still reports to its own camera writer. Two optional settings
control which observations can be compared.

| Setting | Example | Behavior when omitted |
|---|---|---|
| `audio.area` | Set `porch` on two microphones that cover the same space. | Each sound gets its own group ID. |
| `audio.zone` | Set `path` on a video camera with a local polygon named `path`. | Consider sightings anywhere in this camera's masked view. |

An area is a shared label. A zone restricts this camera's video candidates
to boxes whose bottom center falls strictly inside the polygon. Neither
locates the sound. Portable templates omit both fields. Changing either
on an active input requires an explicit settings revision on restore.

Within one shadow supervisor run, count equal `sound_group_id` values once for
a possible shared sound. Grouping requires different microphones, the
same explicit area and class, and a positive overlap common to **all**
975 ms windows. A report matching two groups stays separate. The
supervisor expires candidates after allowing for the reader's one-second
report lag and clears them on stop. Original visits, scores, timestamps
and source IDs remain separate. Grouping never creates another notice.

The midpoint has ±487.5 ms placement uncertainty. Upstream delay is
unknown. Only paired fixtures that share the host playback clock for the
entire window can yield a nearby sighting. A saved tracker sample and
its full timing uncertainty must fit inside that window. With one eligible
track, show its closest saved sighting. An overlapping coverage gap,
competing tracks, uncertain timing or a legacy proxy timestamp withhold
the link. Sparse video can miss a sound. A knock can stand alone. An
impact and vehicle in the same interval establish no cause or collision.
The projection uses the visit's own settings revision and current members,
so a split or merge takes effect on the next read. It stores no new media.

For [pilot sound](#pilot-sound) the first decoded block anchors a local
sample clock. RTSP timestamps check continuity only. The microphone and
video have independent origins, even with calibrated video roles. Each
onset has its own group ID. Expect `sound_only` without video observations
and `uncertain` alongside them, with no sighting or offset. A common
area cannot establish a shared clock.

## Scenario v1

Use only synthetic data. Supply one UTF-8 JSON file up to 1 MiB. Duplicate
keys, unknown fields and external source references are rejected.

- Set `schema_version` to 1 and `backend` to `fixture`. The nonnegative
  integer `seed` namespaces replay IDs. The positive integer
  `config_revision` labels the run. Each run starts with fresh state.
- Set `start_utc` to a UTC instant such as `2030-01-01T12:00:00Z`.
  The fake clock advances directly to each arrival without sleeping.
- Provide 1–32 `streams`. Each has a unique synthetic `camera` matching
  `[a-z][a-z0-9_]{0,47}` and a nonempty `events` array.
- Every event has a `kind` and `at_ms`, an integer arrival offset from
  zero through 2,147,483,647. Keep arrivals nondecreasing within each
  stream. Ties follow stream order, event order, then detection order.
  Optional `observed_ms` can precede arrival to simulate delay.

| Kind | Event fields and effect |
|---|---|
| `frame` | `detections` holds 0–128 objects with `label`, `score` and normalized `box` edges in left, top, right, bottom order. Labels are person, animal, vehicle and package. |
| `ha` | `label` is motion, person, animal, vehicle, doorbell or contact. The opaque string `source_event_id` stays in memory and is omitted from reports. |
| `sound` | A synthetic `score` and `label` for any [supported sound](#interpreting-results). No audio is read. |
| `reset` | Only `kind` and `at_ms`. Increment this camera's epoch. Reject subsequent frames observed before the reset. |

Scores and box edges range from 0 to 1. Boxes must have positive area.
Put the ordered rows to check in `expected`. Each row specifies `at_ms`,
`camera`, `epoch`, `revision`, `kind` (object, ha or sound) and `label`.
An empty frame or reset produces no observation.

The harness groups observations by camera and epoch to exercise visit
IDs and revisions. Epochs and revisions start at 1. Tracking has its own
replay. The [persistent visit tests](#visit-history-v1) run separately. The
`resources` section counts work and simulated elapsed time. Device and
host benchmarks require separate trials.

To investigate a mismatch, look up its zero-based index in `visit_trace`
and `expected`. Follow the `visit_id` and `observation_id` to the camera,
epoch and arrival offset. For example, `replay-42-visit-3` includes a
vehicle and delayed motion at 500 ms. Compare `observed_at` with
`received_at` to see the 300 ms delay.

## Extending the service

Use the [fixture-only quick start](EXTENDING.md#first-run) to generate
the private API and settings references. Run `haven-camera-kit resources`
to compare the [sample adapter](haven_camera/sample_adapter.py) on the
panorama and reproduce the three-ring memory check. From this directory,
`PYTHONPATH=../agent haven-camera-kit video` compares four sampling policies
on one generated sequence. See [results](../../docs/services/camera/verification.md#extension-kit)
and [upgrade steps](EXTENDING.md#upgrade-or-revert).

- [domain.py](haven_camera/domain.py) owns the clock, source and detector
  protocols and observation pipeline. Keep runtime dependencies outside it.
- [scenario.py](haven_camera/scenario.py) validates all input before replay.
  [replay.py](haven_camera/replay.py) wires the fake clock, ID generator,
  fixture adapter and comparison. For a new adapter, follow
  `FixtureAdapter`, declare its manifest and add [tests](tests/test_replay.py).
  Keep backend selection explicit in code.
- [api.py](haven_camera/api.py) mounts visit reads only with an injected
  service authorization dependency. It starts no workers and exposes no docs.
  To include the in-process app test, install `.[api,test]` in an isolated
  environment and run `python -m unittest discover -s tests`.
- [settings.py](haven_camera/settings.py) owns the schema, resolution
  and export projection. [settings_io.py](haven_camera/settings_io.py)
  bounds YAML input. [settings_store.py](haven_camera/settings_store.py)
  handles publication for the [CLI](haven_camera/settings_cli.py).

| Package | Adapter interface | Scenario and report | Settings | Models and live contracts |
|---|---|---|---|---|
| 0.35.24 | [Recorded playback](#recorded-playback) | Generated H.264 and HEVC, silent parts, timed annotations and current grants | Use the matching agent and existing private volume | No new settings, schema or model |
| 0.35.23 | [Recorded reports](#recorded-reports) | One history amendment and private timed boxes | Initialize series storage, optional recognition after closure | Same matcher, models and client routes |
| 0.35.22 | [Recorded replay](#recorded-replay) | Generated closed visits and restart | Initialize the queue, `recorded_replay` defaults off | Same model and client routes |
| 0.35.21 | [Guarded event recording](#guarded-event-recording) | Generated CPU and simulated Coral visits | Camera `local_recording` defaults off | Same models and client routes |
| 0.35.20 | [Visit recording storage](#visit-recording-storage) | Generated originals and recovery | Initialize the recording catalog | Same pilot and client routes |
| 0.35.19 | Original packet durations and private [local recording](#local-event-recording) | Generated H.264 and HEVC, staged files only | No changes | Same history-only pilot |
| 0.35.18 | Private motion, queue and Clear counters | Generated [overlap comparison](#compare-simultaneous-motion) | No changes | Optional private health query, same grants |
| 0.35.17 | Warm Fluent pool and independent CPU Clear | Generated history and simulated delegate faults | Existing detector preference selects Fluent | Same pins, one history-only pilot |
| 0.35.16 | Two-pass history reads | Generated revision snapshots through the agent | Optional stage and private object times | Same grants, notice and storage |
| 0.35.15 | Guarded two-pass CPU worker | Generated RTSP and HEVC file pair | Camera `clear_replay` defaults off | History only, same reader and erasure contracts |
| 0.35.14 | Guarded publication and erasure | Recheck matcher revisions before commit | Initialize replay IDs and renew checkpoints | Keep matching cleanup and recovery tools |
| 0.35.13 | Offline Clear publication | One history revision per improved interval | Initialize the current member view | Use matching catalog readers |
| 0.35.12 | Guarded recognition in offline Clear replay | One private decision per reliable person segment | No settings changes | Same history, matcher and paired behavior |
| 0.35.11 | Private visit staging | Complete Clear intervals in RAM | No settings changes | Same history and paired behavior |
| 0.35.10 | Offline Clear object detail | Bounded motion search and tentative types | No settings changes | Same history and paired behavior |
| 0.35.9 | Offline Clear tracks and native crops | Masked previews and exact-picture regions in one decode | No settings changes | Same live and paired behavior |
| 0.35.8 | Offline Clear activity windows | Ordered masked pictures and coverage gaps | No settings changes | Same live freshness and paired timing limits |
| 0.35.7 | Supervised worker shutdown | Same recovery results and deadlines | No settings changes | Same models, protocols and admission limits |
| 0.35.6 | One-login Fluent or paired walk | Matched windows, preview overwrites, scan gaps and timing timeouts | Explicit launcher mode | Same CPU model and worker contracts |
| 0.35.5 | Second look for competing motion | Original and revised Fluent comparisons | Existing whole-scene focus option | Same CPU model, thresholds and contracts |
| 0.35.4 | One-login front walk | First keyframe startup and format diagnostics | Timing and tracking only | Existing reader defaults unchanged |
| 0.35.3 | Optional video-only walk diagnostic | Timing, coverage, crop latency and resource counts | Existing physical timing required for crop checks | Same worker contracts and models |
| 0.35.2 | Supervised decoder crops for pilot and replay | Original selector retained in the comparison, per-track counts and transfer sizes | No settings changes | Same matcher, timing limits, SQL and paired contracts |
| 0.35.1 | Offline masked crop comparison | Six strategies, optional HEVC main and RGB byte counts | No settings changes | Same pilot selector, deadlines, SQL and paired contracts |
| 0.35.0 | Bounded measured paths on confirmed tracks | Same visit events | Published inventory required for paths | Additive SQL and private paths read. CAM-21e adds optional agent playback |
| 0.34.2 | Generated paired panorama in the offline kit | Arrival offset and selector costs | No settings changes | Same pilot deadlines, model, SQL and paired contracts |
| 0.34.1 | Existing private face matcher | Pilot face stage counters | Validate timing for enabled pilot recognition | Same model, SQL and paired contracts |
| 0.34.0 | Shared scanner and bounded motion trial | Optional segment and detector counts | Optional `detector.activity` and private `packet_jitter_ms` | Same model, SQL and paired contracts |
| 0.33.0 | Private health reports configured policy facts | Replay unchanged | Settings and inventory unchanged | Agent checks exact zone and class timers before activation |
| 0.32.0 | Optional RTSP audio reader for the guarded pilot | Replay unchanged | Optional inventory `rtsp.audio.endpoint_ref` and existing microphone consent | Same YAMNet pin, sound metadata and health fields |
| 0.31.0 | Exclusive pilot guard and optional matcher run UUID | Replay unchanged | Explicit production owner and catalog pin | Nullable visit origin and private writer health, pilot command only |
| 0.30.0 | Optional closed visit review and erasure | Replay command unchanged | Run init for review history and erased profiles | New review API and optional paired fields. Keep compatible readers after review |
| 0.29.0 | Async recovery sink and committed decision IDs | Optional replay evidence counters | Same opt-in media fields | Same private and paired visit reads |
| 0.28.0 | Private matcher socket v1 | Paired MKV replay | Optional replay recognition dimensions and synthetic HA labels | Revisioned face decisions in replay only |
| 0.27.0 | Unchanged capture | Unchanged scenario v1 | Optional inventory `visit_history` | Bounded private history and recovery, same visit and notice formats |
| 0.26.0 | Preview epoch on RTSP writer ticks | Unchanged scenario v1 | YAML v1 unchanged | Private reader and tracker gaps, same visit and notice v1 formats |
| 0.25.0 | Optional Coral image, exact worker pins and scoped USB | Unchanged scenario v1 | YAML v1 unchanged | ONNX required for shadow video, same models and health fields |
| 0.24.0 | Private RTSP input through the existing PyAV reader v1 | Unchanged scenario v1 | YAML v1 adds `rtsp` and per-role inventory bindings | Setup v1 role tests and swaps, same visit and notice formats, shadow only |
| 0.23.0 | Replay-only painted parcel region detector v1 | Kit reports v1, unchanged scenario v1 | YAML v1 unchanged | Same model pins, private visits and notices v1 |
| 0.22.0 | Masked sample repeats and worker counters | Replay unchanged | No change | Additive health fields and optional rejection category, unchanged notices |
| 0.21.0 | Scoped recap observations and candidate clips | Scenario replay unchanged | No change | Optional animal type on tracked sightings, unchanged notices |
| 0.20.0 | Setup geometry and walk preview | Scenario replay unchanged | YAML v1 adds optional exclusion IDs | Camera-local edits, revision checks on evidence in progress |
| 0.19.0 | Optional setup credential and per-camera worker changes | Replay unchanged | Optional logical inlet and local role reversal | Preview, named revisions, restore and pause |
| 0.18.0 | Dashboard visit search and optional grouping edits | Replay unchanged | No change | Filtered pages, edit capability and separate write credential. Silent RGB clip color metadata |
| 0.17.0 | Scoped history and evidence reads | Replay unchanged | No change | Private ID catalog, activity pages, clip references and evidence bytes |
| 0.16.0 | Directed links between camera-local sightings | Replay unchanged | YAML v1 adds optional routes | Private crossing uncertainty and visit links, unchanged notices |
| 0.15.0 | Spatial rules on ordered tracker updates | Replay unchanged | YAML v1 adds optional spatial analysis and projection | Private sighting facts, unchanged notices |
| 0.14.0 | Sound grouping and local sighting context | Replay unchanged | YAML v1 adds optional audio area and zone | Private group IDs, window timing and sighting references, unchanged notices |
| 0.13.0 | CPU YAMNet and relative level triggers v1 | Adds horn and glass_break | YAML v1 adds explicit microphone binding and tuning | Private audio health and sound observations, unchanged notices |
| 0.12.0 | Agent HA observer and private inlet v1 | Replay unchanged | YAML v1 adds logical HA inputs and sensor-only source | Separate HA report credential, input health and optional observation state |
| 0.11.0 | Passive legacy adapter v1 and shared scanner pool | JSON v1, panorama v1, tracking fixture v1 | YAML v1 adds shadow and legacy | Authenticated private health and reads, isolated notices, unchanged legacy MQTT |
| 0.10.0 | Face matcher v1, tracker v1, region detector v1, USB worker `haven-ssd/1` | JSON v1, panorama v1, tracking fixture v1 | YAML v1 unchanged | Visit reads and MQTT notices v1, opt-in fixtures only |
| 0.9.0 | Face matcher v1, tracker v1, region detector v1, USB worker `haven-ssd/1` | JSON v1, panorama v1, tracking fixture v1 | YAML v1 unchanged | Private masked crops and read-only face decisions |
| 0.8.0 | Tracker v1, region detector v1, USB worker `haven-ssd/1` | JSON v1, panorama v1, tracking fixture v1 | YAML v1 unchanged | Local box association only |
| 0.7.0 | Region detector v1, USB worker `haven-ssd/1` | JSON v1, panorama v1 | YAML v1, optional `coral_usb` | Compiled SSD MobileNet V1, ONNX fallback |
| 0.6.0 | fixture v1, private PyAV stream v1, region detector v1 | JSON v1, panorama v1 | YAML v1, optional CPU detector | Local SSD MobileNet V1 opset 12 |
| 0.5.0 | fixture v1, private PyAV stream v1 with event storage | JSON v1 | YAML v1, optional media policy | Private PNG and silent MP4 |
| 0.4.0 | fixture v1, private PyAV stream v1 with buffered recovery | JSON v1 | YAML v1 | Local masked video only |
| 0.3.0 | fixture v1, private PyAV stream v1 | JSON v1 | YAML v1 | Local video input only |
| 0.2.0 | fixture v1 | JSON v1 | YAML v1 | None |
| 0.1.0 | fixture v1 | JSON v1 | None | None |

Replay uses only the standard library. The [package metadata](pyproject.toml)
pins FastAPI 0.136.3 for the optional app and HTTPX 0.28.1 for its test.
