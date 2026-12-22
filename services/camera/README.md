# HavenCore camera service

The package supports local logic replay, versioned settings, supervised
video ingest and a private FastAPI shell. The existing camera path stays
in service. See the [design](../../docs/services/camera/design.md)
and [verification plan](../../docs/services/camera/verification.md).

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

CAM-04b adds a local operator CLI. Settings v1 accepts fixture sources,
replay mode and dry-run delivery only. The CLI checks proposed capabilities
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
effective capture and score settings in camera order. The first example
inherits a 64 MiB ring from its profile, sets five samples/s explicitly
and combines two masks. The second inherits a 12 s post-roll.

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
  No file accepts a raw endpoint, credential, recipient or grant.
- Sound classes describe synthetic events only. Audio defaults off.
  Recognition, automatic enrollment, clip and audio storage are unavailable.
  No command starts capture, changes a device or sends a notification.

### Publish and restore

For a rehearsal, set `HAVEN_CAMERA_SETTINGS_DSN` privately to a disposable
PostgreSQL 15 database with an empty schema. Run `init` there to install
the [camera tables](haven_camera/settings.sql). It is safe to repeat.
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
widening audio consent or dropping an active mask requires a separately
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
- [fixture_streams](haven_camera/video.py) accepts validated settings,
  inventory and a mapping from `(source_ref, role)` to local `Path`
  objects for `.mkv` or `.ts` files. It skips disabled cameras, uses
  effective sample rates and requests main video for pre-roll. Settings
  v1 stays fixture-only. Separately, trusted host code can construct a
  `Stream` with a private RTSP endpoint in a `SecretStr`. Only literal
  private or loopback IPv4 addresses are accepted. Use a trusted network.
  The endpoint travels to the worker through stdin. Keep it out of logs,
  command arguments and portable configuration.
- Each unique camera and role gets one [decoder process](haven_camera/decoder.py).
  `sub` retains only the latest packed RGB24 frame, sampled at up to
  five frames/s by default. `main` retains compressed packets in decode
  order, including PTS, DTS, time base, keyframe flag and codec parameters.
  Check parameter changes and verify decoded dimensions before mapping a
  crop. Container dimensions can lag in-band changes. Audio is discarded.
  All pixels here are private and unmasked. Keep them inside capture.
  Masking, compressed pre-roll and cross-stream alignment follow in CAM-04d.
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
| `sound` | A synthetic `score` and `label` for knock, bark, impact, alarm or loud_change. No audio is read. |
| `reset` | Only `kind` and `at_ms`. Increment this camera's epoch. Reject subsequent frames observed before the reset. |

Scores and box edges range from 0 to 1. Boxes must have positive area.
Put the ordered rows to check in `expected`. Each row specifies `at_ms`,
`camera`, `epoch`, `revision`, `kind` (object, ha or sound) and `label`.
An empty frame or reset produces no observation.

The harness groups observations by camera and epoch to exercise visit
IDs and revisions. Epochs and revisions start at 1. Production tracking,
visit boundaries, persistence and notifications come later. The
`resources` section counts work and simulated elapsed time. Device and
host benchmarks require separate trials.

To investigate a mismatch, look up its zero-based index in `visit_trace`
and `expected`. Follow the `visit_id` and `observation_id` to the camera,
epoch and arrival offset. For example, `replay-42-visit-3` includes a
vehicle and delayed motion at 500 ms. Compare `observed_at` with
`received_at` to see the 300 ms delay.

## Extending the service

- [domain.py](haven_camera/domain.py) owns the clock, source and detector
  protocols and observation pipeline. Keep runtime dependencies outside it.
- [scenario.py](haven_camera/scenario.py) validates all input before replay.
  [replay.py](haven_camera/replay.py) wires the fake clock, ID generator,
  fixture adapter and comparison. For a new adapter, follow
  `FixtureAdapter`, declare its manifest and add [tests](tests/test_replay.py).
  Keep backend selection explicit in code.
- [api.py](haven_camera/api.py) creates an app without routes, docs or
  worker startup. Compose, authentication and health wiring belong to CAM-05f.
  To include the in-process app test, install `.[api,test]` in an isolated
  environment and run `python -m unittest discover -s tests`.
- [settings.py](haven_camera/settings.py) owns the schema, resolution
  and export projection. [settings_io.py](haven_camera/settings_io.py)
  bounds YAML input. [settings_store.py](haven_camera/settings_store.py)
  handles publication for the [CLI](haven_camera/settings_cli.py).

| Package | Adapter interface | Scenario and report | Settings | Models and live contracts |
|---|---|---|---|---|
| 0.3.0 | fixture v1, private PyAV stream v1 | JSON v1 | YAML v1 | Local video input only |
| 0.2.0 | fixture v1 | JSON v1 | YAML v1 | None |
| 0.1.0 | fixture v1 | JSON v1 | None | None |

Replay uses only the standard library. The [package metadata](pyproject.toml)
pins FastAPI 0.136.3 for the optional app and HTTPX 0.28.1 for its test.
