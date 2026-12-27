# face-recognition

InsightFace-backed face detection + identification service for HavenCore.
Loads the `buffalo_l` pack (RetinaFace detector + ArcFace R100 embedder) on a
dedicated GPU and exposes an HTTP API consumed by the agent's
`mcp_face_tools` MCP module, the companion-app `who_is_in_view` flow, the
SvelteKit `/people/*` dashboard, and the [camera worker](../camera/README.md),
which sends the faces of each recorded event. The service stores the
gallery of named people only. It keeps no history of who was seen.

## HTTP API

All endpoints are served on port `6006` (`FACE_REC_PORT`). Routers:
`api/people.py`, `api/face_images.py`, `api/identify.py`,
`api/track_faces.py`, `api/cameras.py`, `api/admin.py`. The `/health`
endpoint is defined directly in `app/main.py`.

### Health

`GET /health` — readiness + subsystem status. Returns:

```json
{
  "ready": true,
  "enabled": true,
  "model": {
    "pack": "buffalo_l",
    "ctx_id": 0,
    "det_size": 1280,
    "providers": ["CUDAExecutionProvider", "CPUExecutionProvider"],
    "load_seconds": 4.2
  },
  "gpu_device_label": "3",
  "db": "ok",
  "qdrant": {"status": "ok", "collection": "faces", "dim": 512}
}
```

`ready: true` requires the embedder loaded **and** Postgres reachable **and**
Qdrant reachable. CPU-only fallback (no `CUDAExecutionProvider`) is logged as
a warning at startup but still answers `ready: true`.

### Identify (one-shot)

`POST /api/identify` (multipart `file`) — runs detect+embed on a single image
and returns a name only for a [single clear subject and separated match](../../docs/services/face-recognition/README.md#matching-one-subject). Stores
nothing — it is the agent's companion-camera side-channel asking "who is
this?" once.

Returns 200 in all face-not-recognized cases:

```json
{"found": true, "name": "Matt", "person_id": "...", "confidence": 0.71, "face_count": 1}
{"found": false, "face_count": 0}
{"found": false, "face_count": 1, "confidence": 0.34}
```

### Track faces (camera worker)

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/track-faces/measure` | Multipart `files`, up to 64 head regions of one tracked person. Returns each face box, quality measurements, `usable` and a `score`. |
| `POST` | `/api/track-faces/identify` | Multipart `files` (up to 5 kept regions) and `boxes`. Each view votes against the gallery. Returns `found`, `name`, `confidence` and `reason`. |
| `POST` | `/api/track-faces/enrol` | Multipart `file`, `box`, `person_id` and optional `check_only`. Stores a view named on the dashboard Events tab as a `camera_event` reference. |

Measure and identify store nothing. See the
[route notes](../../docs/services/face-recognition/README.md#on-demand-identify).

### People + enrollment

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/people` | Create person (`{name, access_level?, notes?}`) |
| `GET` | `/api/people` | List all people with `image_count` and `access_level` |
| `GET` | `/api/people/{id}` | Person detail + face_image rows |
| `GET` | `/api/people/{id}/gallery/v1` | Private [gallery coverage](../../docs/services/face-recognition/README.md#gallery-coverage) |
| `POST` | `/api/people/{id}/gallery/v1` | [Preview, discard or approve one guided photo](../../docs/services/face-recognition/README.md#guided-enrollment) |
| `PATCH` | `/api/people/{id}` | Update `access_level` and/or `notes` |
| `POST` | `/api/people/bulk/v1/access` | [Set one access level on up to 100 profiles](../../docs/services/face-recognition/README.md#explicit-selections) |
| `DELETE` | `/api/people/{id}` | Delete person, unlink JPEGs, drop Qdrant points |
| `POST` | `/api/people/{id}/images` | Multipart upload with optional `hat`. Requires one clear face or returns 422. Identical photos return 409. |
| `POST` | `/api/people/{id}/enroll-from-camera` | Enroll the best view of a single subject from an HA burst with optional `hat`. Mixed bursts return 422 and identical photos return 409. |
| `DELETE` | `/api/people/{id}/images/{image_id}` | Remove one face image (refuses to delete `is_primary`) |
| `POST` | `/api/people/{id}/images/bulk/v1/delete` | [Remove up to 100 face images](../../docs/services/face-recognition/README.md#explicit-selections), each through the single delete |
| `POST` | `/api/people/{id}/images/{image_id}/set-primary` | Atomically swap the primary marker |

`access_level` is one of `unknown`, `resident`, `guest`, `blocked` (stored
for downstream policy use; the service itself does not gate on it).

### Face images

`GET /api/face_images/{id}/bytes` — stream a face image JPEG by id (identity
URL; no on-disk path leaks to the client).

### Cameras

`GET /api/cameras` — discovers `binary_sensor.*_person` entities in Home
Assistant and pairs each with its snapshot camera entity (from the `cameras`
Postgres table when registered, otherwise falling back to the Reolink
`_clear` naming convention). Returns `sensor_entity`, `camera_entity`,
`camera_exists`, `current_state`, `registered`, `fov_type`,
`native_resolution`. Requires `HAOS_URL` + `HAOS_TOKEN`.

### Admin / maintenance

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/api/admin/rebuild-embeddings` | Re-embed [verified subjects](../../docs/services/face-recognition/README.md#saved-subject-and-gallery-rebuild) and check orphan points. Inspect errors for legacy references without provenance. |
| `GET` | `/api/admin/jobs/{job_id}` | Poll a rebuild for status, phase, totals and errors. |
| `GET` | `/api/admin/jobs?limit=20` | Most-recent jobs first |

One rebuild runs at a time. A request while one runs returns 409 with
the active `job_id`. Jobs are kept in memory and end with the process.

## Consumers

### `mcp_face_tools` (agent MCP module)

`services/agent/selene_agent/modules/mcp_face_tools/face_mcp_server.py`
reaches this service over HTTP at `FACE_REC_API_BASE` (default
`http://face-recognition:6006`):

| Tool | Endpoint(s) used |
|---|---|
| `face_list_known_people` | `GET /api/people` |
| `face_enroll_person` | `POST /api/people` (get-or-create), then either `GET /api/cameras` (fuzzy resolve) and `POST /api/people/{id}/enroll-from-camera` (`source: camera:<entity>`) or `POST /api/people/{id}/images` (http(s) URL) |
| `face_set_access_level` | `GET /api/people` (fuzzy resolve), `PATCH /api/people/{id}` |

Person and camera arguments are fuzzy-matched on the agent side so the LLM
can pass natural names like `"front door"` or `"matt"` instead of canonical
entity_ids.

### `who_is_in_view` (companion-app camera path)

`mcp_device_action_tools` exposes `who_is_in_view` to the LLM. The
orchestrator captures a photo from the user's companion app, then POSTs the
image as multipart to `/api/identify` and returns the matched name (or
`unknown`) to the LLM.

### SvelteKit dashboard

`/people` and `/people/{id}` consume the endpoints listed above, through
the agent's `/api/face/*` proxy, to render the gallery and enrollment UI.

### Camera worker

`services/camera/haven_camera` posts the head regions of each tracked
person to `/api/track-faces/measure`, the best of them to
`/api/track-faces/identify`, and a view someone named on the dashboard
Events tab to `/api/track-faces/enrol`.

## GPU pinning

Pinned via `compose.yaml` to `CUDA_VISIBLE_DEVICES=${FACE_RECOGNITION_GPU:-3}`.
Inside the container the GPU appears as `cuda:0`, so `FACE_REC_CTX_ID=0`.
To move to a different host GPU, set `FACE_RECOGNITION_GPU` in `.env` —
`ctx_id` does not change.

## Isolated tests

Run `services/face-recognition/test.sh` from the repository root with
`face-recognition:latest` and `postgres:15-alpine` cached locally. The
runner mounts the checkout read-only and shares a private loopback with
a disposable PostgreSQL instance. Tests use temporary images and fake
capture and detection. Gallery search uses synthetic matches and in-memory Qdrant. No camera, GPU, production
database or service restart is needed.

`tests/test_schema.py` checks that the startup migration and
`services/postgres/init.sql` build the same schema. It also starts the
service code against [`tests/legacy_schema.sql`](app/tests/legacy_schema.sql),
a database that still holds tables this service no longer reads, and
checks that gallery changes leave those tables alone.

### Compare face quality offline

From the repository root, run the cached image with the checkout mounted
read-only. The first lines of the JSON give the counts.

```bash
docker run --pull never --rm --network none \
  -v "$PWD/services/face-recognition/app:/app:ro" \
  face-recognition:latest -B -m tests.compare_quality
```

The [fixture generator](app/tests/compare_quality.py) uses fixed patterns
and simulated detections with no random seed or external inputs. Verified
with NumPy 1.26.4 and OpenCV 4.10.0. It runs the [service scorer](app/quality.py)
on 14 cases, including a detector miss, blur, covered eyes, a dim grayscale
example and a clear crop. The command exits nonzero if the diagnostic
reasons or the pass result at the default 0.40 floor differ from expectations.
The report includes scalar measurements and fixed labels. It omits images,
coordinates, embeddings, identities, camera names and paths.

Each row also shows whether the same crop would clear the floor with a
minimum visible width of 70, 85 or 100 pixels. These comparisons leave
service settings untouched. The [measurement guide](../../docs/services/face-recognition/README.md#quality-scoring)
explains the limits of the synthetic examples.

### Compare camera gates offline

Run the [camera comparison](app/tests/compare_gates.py) from the repository root.

```bash
docker run --pull never --rm --network none \
  -v "$PWD/services/face-recognition/app:/app:ro" \
  face-recognition:latest -B -m tests.compare_gates
```

The report groups the same 44 generated views by synthetic camera and
lighting condition. Each group has four clear widths and seven weak
views, including a cover with plausible landmarks. All 44 pass the
original 0.40 score floor. With the [optional checks](../../docs/services/face-recognition/README.md#camera-quality-profiles)
all 28 weak views fail at every width. The number of clear views that
qualify for a gallery lookup varies.

| Synthetic camera and condition | 70 px | 85 px | 100 px |
|---|---:|---:|---:|
| Near, day | 4 | 3 | 2 |
| Near, IR-like | 4 | 3 | 2 |
| Wide, day | 3 | 2 | 1 |
| Wide, IR-like | 3 | 2 | 1 |
| **Total eligible for matching** | **14** | **10** | **6** |
| Also clear the 0.78 learning floor | 4 | 4 | 3 |

These counts measure eligibility only. The replay performs no actual
identity lookup or learning. It exits nonzero on an unexpected
condition or rejection reason. No camera settings are selected from
these results. Check real lighting and false matches in a separate
authorized trial.

## Smoke test

```bash
docker compose build face-recognition
docker compose up -d face-recognition
docker compose logs -f face-recognition       # expect "InsightFace buffalo_l loaded on CUDA"
curl http://localhost:6006/health
nvidia-smi                                    # face-recognition process on the FACE_RECOGNITION_GPU card
```

`/health` should return `ready: true` and `model.providers` containing
`CUDAExecutionProvider`. CPU-only fallback is logged as a warning but the
service still starts.

## Configuration

All env vars are optional; defaults are below. `.env` changes require
`docker compose down && up -d face-recognition` (env vars are read at
container start).

### Service / model

| Var | Default | Notes |
|---|---|---|
| `FACE_REC_ENABLED` | `true` | Set false to skip model load (debugging only) |
| `FACE_REC_PORT` | `6006` | |
| `FACE_REC_MODEL_PACK` | `buffalo_l` | InsightFace pack name |
| `FACE_REC_CTX_ID` | `0` | Local CUDA index after `CUDA_VISIBLE_DEVICES` |
| `FACE_REC_DET_SIZE` | `1280` | RetinaFace input edge length; `640` for legacy low-res cameras, `1280` calibrated for high-res Reolink `_clear` feeds and panoramic dual-lens cameras (tiled per-half before detection) |
| `FACE_REC_GPU_DEVICE` | `3` | Informational label surfaced in `/health`; the actual pin is in compose |

### Thresholds

| Var | Default | Notes |
|---|---|---|
| `FACE_REC_MATCH_THRESHOLD` | `0.50` | Cosine similarity must exceed this between views and for each winning match |
| `FACE_REC_MATCH_MARGIN` | `0.05` | Minimum similarity lead over a different person, in (0, 2]. Requires local calibration. |
| `FACE_REC_QUALITY_PROFILES` | `{}` | Optional [day and IR settings by camera](../../docs/services/face-recognition/README.md#camera-quality-profiles) for camera enrollment |
| `FACE_REC_QUALITY_FLOOR` | `0.40` | Faces below this quality are discarded outright |

### Capture (camera enrollment burst)

| Var | Default | Notes |
|---|---|---|
| `FACE_REC_BURST_FRAMES` | `6` | Frames per `enroll-from-camera` request |
| `FACE_REC_BURST_INTERVAL_MS` | `500` | Spacing between burst frames |

### Gallery files

| Var | Default | Notes |
|---|---|---|
| `FACE_REC_SNAPSHOT_DIR` | `/data/snapshots` | Bind-mounted from `./volumes/face_snapshots`. Gallery JPEGs live in `enrollments/` below it. |

### Home Assistant (used by `/api/cameras`, camera enrollment and guided photos)

`HAOS_URL` and `HAOS_TOKEN` — same env vars as the agent's
`mcp_homeassistant_tools`. The trailing `/api` is stripped if present, so
the example `.env` value works unchanged. `FACE_REC_HA_TIMEOUT_SEC`
(default `10`) bounds the HA HTTP calls.
