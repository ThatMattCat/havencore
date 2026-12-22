# HavenCore camera service

CAM-04a provides local logic replay and a private FastAPI shell. The
existing camera path stays in service. See the [design](../../docs/services/camera/design.md)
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

| Package | Adapter interface | Scenario and report | Models and live contracts |
|---|---|---|---|
| 0.1.0 | fixture v1 | JSON v1 | None |

Replay uses only the standard library. The [package metadata](pyproject.toml)
pins FastAPI 0.136.3 for the optional app and HTTPX 0.28.1 for its test.
