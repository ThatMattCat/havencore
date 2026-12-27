# Face Recognition Service

Keeps a gallery of named people and answers "who is this face?" on
request. The always-on [camera worker](../camera/README.md) is a separate
service. It calls the [track face routes](#on-demand-identify) here for
each recorded event. The service keeps no history of who was seen and
publishes nothing. It enforces no access control.

## Purpose

- Maintain a per-person gallery of reference photos.
- Identify the face in one image, or in the best views of one tracked person.
- Enroll a reference from an upload, a Home Assistant camera or a view a
  person named on the dashboard.

## Architecture

```
 agent (MCP tools, dashboard,          camera worker
 who_is_in_view)                       (track faces of each event)
        │                                     │
        ▼                                     ▼
┌──────────────────────────────────────────────┐
│  face-recognition (port 6006)                │
│  • detect (RetinaFace) → quality-score       │
│    → ArcFace embedding per view              │
│  • Qdrant knn against `faces` collection     │
│  • people CRUD, enrollment, gallery coverage │
│  • one still or a burst from HA camera_proxy │
│    for camera enrollment only                │
└──────────────────────────────────────────────┘
                       │
                       ▼
        Postgres + Qdrant + gallery JPEGs
```

## Configuration

```yaml
face-recognition:
  build: { context: ./services/face-recognition }
  ports: ["6006:6006"]
  environment:
    - CUDA_VISIBLE_DEVICES=${FACE_RECOGNITION_GPU:-3}
  volumes:
    - ./services/face-recognition/app:/app
    - ./volumes/face_snapshots:/data/snapshots
    - ./volumes/insightface_models:/root/.insightface
  depends_on:
    postgres:  { condition: service_healthy }
    qdrant:    { condition: service_started }
```

| | |
|---|---|
| Service port | 6006 (HTTP, no nginx route — accessed by the agent, the camera worker and the operator on the host) |
| Model | InsightFace `buffalo_l` (RetinaFace detect + ArcFace R100 embed, 512-d, ONNXRuntime-GPU on cuDNN 9) |
| GPU | Host GPU from `FACE_RECOGNITION_GPU` in `.env` (default 3; the reference host uses 4, beside the other helpers) via `CUDA_VISIBLE_DEVICES`; `ctx_id=0` inside the container |
| Vector store | Qdrant collection `faces`, 512-d cosine |
| DB | Postgres tables `people`, `face_images`, `face_cleanup`, `cameras` (idempotent migration on startup; same DDL in `services/postgres/init.sql` for fresh deployments) |
| Files | Gallery JPEGs under `{SNAPSHOT_DIR}/enrollments/<person_id>/<image_id>.jpg` |

The env reference is in the [service README](../../../services/face-recognition/README.md#configuration).

## Data model

| Table | Purpose |
|---|---|
| `people` | Identity records — name (unique), `access_level` (`unknown\|resident\|guest\|blocked`), notes |
| `face_images` | Per-person gallery with JPEG path, Qdrant point ID, source, primary flag, quality, subject and conditions |
| `face_cleanup` | Files and vectors waiting to be removed after a deletion or an interrupted write |
| `cameras` | [Per-camera field of view](#cameras-registry--fov-aware-detection) for camera enrollment |

`face_images.path` is stored relative to `SNAPSHOT_DIR` so rows survive container or mount-point moves.

`face_images.source` says where a photo came from: `upload` (or a label
the caller supplies, such as `agent_enroll`), `guided`, or `camera_event`
for a view named on the dashboard Events tab. A stored photo with the
source `detection_confirmed` or `detection_auto` is an ordinary reference.
An upload cannot claim `guided` or a `detection_` source.

## Identification

### Matching one subject

Every image or burst must show one person. A second face in any frame
makes it ambiguous, even if only one passes quality. A panoramic seam can
produce two detections of one face. Merge only a unique cross-tile pair
with intersection over union above 0.5 and agreeing embeddings. Keep the
higher detector score. Each pair of usable views in a burst must also
have cosine similarity above `FACE_REC_MATCH_THRESHOLD` (default 0.50). A
mixed burst is refused as `ambiguous_subject`.

Search Qdrant separately for each distinct embedding. Exact search starts
with eight neighbors and doubles until another person appears or the
gallery is exhausted. If 1,024 hits still cannot establish the runner-up
or exhaust the gallery, abstain. Each person gets the highest similarity
among their references. An empty gallery yields an unmatched face. A
single identity must exceed the match threshold. With several identities,
the winner must also lead the next person by at least
`FACE_REC_MATCH_MARGIN` (default 0.05). A close contest is
`ambiguous_identity`. These defaults need separate calibration before
rollout.

For every winning point, verify its ID, person and any supplied image ID
against PostgreSQL. Legacy points can resolve by point ID alone within
the person's gallery. A withdrawn or uncommitted image cannot
substantiate a match even if its vector remains in Qdrant. The
`confidence` field is cosine similarity.

The [track face routes](#on-demand-identify) let each kept view vote on
its own, as described there.

### Gallery coverage

The private face-service read `GET /api/people/{id}/gallery/v1` returns
`person_id`, `coverage` counts, `missing` conditions, counts by camera
in `cameras` and `images`. It uses `private, no-store`.
The [agent](../../api-reference.md#guided-enrollment) exposes separate
dashboard and personal phone projections.
Counts include available gallery JPEGs only.
Each image gives its ID, source, primary flag, availability, camera and
conditions. The read omits file paths, subject digests, regions and
vectors.

| Condition | Evidence |
|---|---|
| `front`, `left`, `right` | Selected face yaw within ±12°, below −12° or above +12°. Check orientation on the intended cameras before rollout. |
| `day`, `ir` | The [camera lighting estimate](#camera-quality-profiles). Uploads have no camera lighting tag. |
| `outdoor` | Explicit optional boolean beside `day` and `ir` on the camera profile. |
| `hat` | Optional owner-supplied boolean on upload or camera enrollment. No automatic clothing inference. |

Missing metadata stays unknown. Verified rebuilds fill absent conditions
and preserve stored tags. Identical saved JPEGs for the same person
return 409 on enrollment. Every reference is added by a person. The
gallery has no size cap.

### Guided enrollment

Use **People → Profile → Reference coverage** on the dashboard or a
[granted personal phone](../../companion-pairing.md#private-images-and-review).
Choose **Guide a new photo** with the person's permission. Look for a
missing angle, choose a Home Assistant camera and indicate a hat if
present. One tap requests one still. Home Assistant may serve a cached
frame. Check the person, camera and selected crop before allowing storage
of the full image. Cancel or discard to leave the gallery unchanged.

The private `POST /api/people/{id}/gallery/v1` accepts three actions,
each with a caller-chosen `sample_id` and a `camera`:

| Action | Additional fields | Effect |
|---|---|---|
| `capture` | `hat` (boolean) | Take one still. Returns `proof`, a base64 `crop_jpeg` (longest edge at most 512 pixels), `conditions` and `ttl_seconds`. |
| `discard` | | Drop the pending sample. |
| `save_reference` | `proof` | Store the previewed photo. Returns `reference_id`. |

The face service keeps at most eight concurrent or pending samples in
one process. Only a clear single face that meets the camera learning
floor can reach preview. Keep its JPEG (up to 8 MiB), subject, conditions
and quality in memory for up to 60 seconds. A pending capture cannot
replace a discarded slot. Nothing is stored before approval and there is
no scheduled capture. Expiry, deletion and restart invalidate previews.
A lost discard is bounded by the same timeout.

Approval consumes the matching proof, reopens the exact JPEG and
rechecks the saved region, quality, profile and phone grant before
writing one non-primary `guided` reference. A paired phone is named by
the `X-Haven-Review-Phone` header and needs the review and enrollment
grants and the chosen camera. A stale or unknown sample returns 409. If
confirmation fails, refresh before deciding whether to start over.

### Saved subject and gallery rebuild

Each gallery reference stores a private `subject` record in PostgreSQL.
It includes the camera when known, field of view (FOV), zero-based burst
index when available, frame dimensions, full-frame pixel box with
exclusive right and bottom edges, and SHA-256 of the saved JPEG. No
additional crop file is needed.

Rebuilds and guided approval verify the JPEG, repeat the recorded tiling
and reassess the camera quality profile. Require one detection
intersecting the saved box and at least 0.70 intersection over union
to tolerate small detector shifts. A better face elsewhere cannot replace
it. A changed photo is unavailable.

An older reference without a subject record is a legacy photo. Rebuilds
can pin an unambiguous legacy `upload`: exactly one detection at the
standard FOV. Other legacy sources lack reliable framing, including
`agent_enroll` which could be a URL or camera. Rebuild reports
`missing_provenance` for these and leaves existing points untouched.
Inspect skipped entries before relying on a rebuilt gallery after a
model change.

### Cleanup after a deletion or interruption

PostgreSQL tracks cleanup before a reference write. Commit cancels that
cleanup alongside the reference insert. Removing a gallery row queues
cleanup in the deleting transaction. A file is unlinked only when no
other gallery row uses its path. The service retries pending cleanup at
startup and every 30 seconds. File and vector deletions can succeed
independently. Check the `face_cleanup` count if storage remains
unavailable. Rebuild can also remove older orphan points. Keep one
face-service process, as required for the maintenance job registry and
the gallery writer lock.

## HTTP API

All paths below are served on port 6006 directly. The [agent proxy](../../api-reference.md#face-recognition-agent-proxy) exposes the dashboard subset under `/api/face/*`.

### People

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/people` | List with `image_count` per person |
| `POST` | `/api/people` | Create — body `{name, access_level?, notes?}` |
| `GET` | `/api/people/{id}` | Detail with image gallery (primary first) |
| `GET` | `/api/people/{id}/gallery/v1` | Private [coverage](#gallery-coverage) |
| `POST` | `/api/people/{id}/gallery/v1` | [Preview, discard or approve one guided photo](#guided-enrollment) |
| `PATCH` | `/api/people/{id}` | Partial update of `access_level` and/or `notes` |
| `POST` | `/api/people/bulk/v1/access` | [Set one access level on up to 100 profiles](#explicit-selections). Body `{ids, access_level}`. |
| `DELETE` | `/api/people/{id}` | Cascade: face_images rows (FK), JPEG files, Qdrant points by payload filter |

### Person images

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/people/{id}/images` | Multipart upload with optional `is_primary`, `source` and `hat`. Requires one clear face or returns 422. |
| `POST` | `/api/people/{id}/enroll-from-camera` | Requires a single consistent subject across the HA burst or returns 422. Body `{camera, is_primary?, hat?}`. |
| `DELETE` | `/api/people/{id}/images/{img_id}` | Deletes file + Qdrant point + DB row. Refuses to delete `is_primary` rows with 409 — set another primary first |
| `POST` | `/api/people/{id}/images/bulk/v1/delete` | [Delete up to 100 references](#explicit-selections), each through the single delete. Body `{ids}`. |
| `POST` | `/api/people/{id}/images/{img_id}/set-primary` | Atomic primary swap |

### Face image bytes

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/face_images/{id}/bytes` | Streams the JPEG. Identity URL — no filesystem path leaks to the client. A missing or changed file returns 410. |

### On-demand identify

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/identify` | Multipart `file` (JPEG/PNG). Runs detect+embed on the upload, queries the gallery, returns `{found: bool, name?, person_id?, confidence?, face_count}`. 200 even when no face matches (face-not-recognized is a normal result). Used by the agent's `who_is_in_view` companion-camera chain — the agent calls this directly, not through the `/api/face/*` proxy. Stores nothing. EXIF orientation is honored automatically by `cv2.imdecode` in OpenCV ≥ 3.4, so phone-camera portraits decode upright without extra preprocessing |
| `POST` | `/api/track-faces/measure` | Multipart `files` (up to 64 head regions of one tracked person). Finds the face in each region and returns its box, quality measurements, rejection `reason`, `usable` flag and a `score` from size, sharpness and frontal pose. Stores nothing. Used by the [camera worker](../../../services/camera/README.md#live-worker). |
| `POST` | `/api/track-faces/identify` | Multipart `files` (up to 5 kept regions) and `boxes` (JSON list of the measured face boxes). Embeds each face again and matches each view against the gallery on its own. A view that matches nobody does not veto the others. Two different names give `conflicting_views`. A lone matching view must beat the match threshold by 0.10 or the result is `single_weak_view`. Returns `found`, `name`, `person_id`, `confidence`, `reason`, the `views` used, `view_scores`, `agreement` and `votes`. Stores nothing. |
| `POST` | `/api/track-faces/enrol` | Multipart `file` (one saved head region), `box` (JSON face box), `person_id` and optional `check_only`. Called after someone names a saved view on the dashboard Events tab. Small regions are placed on a 640 px canvas without enlarging, so the standard detector must find the same face again. It must pass the track quality gates and the enrolment quality floor. Stores the picture as a `camera_event` reference, primary only when the person had none. Refusals are `422` with the reason, an unknown person is `404`, a duplicate is `409`. `check_only` stores nothing and needs no person. |

### Cameras

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/cameras` | Discovery — queries HA `/api/states`, filters person sensors, joins the `cameras` registry table to surface `camera_entity`, `fov_type`, `native_resolution`, and `registered`. Falls back to deriving `camera.<base>_clear` for sensors not yet seeded into the registry. `camera_exists` flags naming-convention drift before a capture fails on it. Callers use it to choose a camera for enrollment. |

### Admin / operator

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/admin/rebuild-embeddings` | Returns `{job_id, status: "running"}`; [verified references](#saved-subject-and-gallery-rebuild) refresh their Qdrant points and quality scores. Skipped rows appear in `errors`. Cleans orphan points. A request while a rebuild runs returns 409 with the active `job_id`. |
| `GET` | `/api/admin/jobs/{job_id}` | Poll a rebuild for status, phase, totals and errors. |
| `GET` | `/api/admin/jobs?limit=20` | Most-recent jobs first |

### Health

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Reports `ready`, `enabled`, model providers + load time, `gpu_device_label`, db status and qdrant collection + dim |

## Cameras registry & FOV-aware detection

The `cameras` Postgres table is the per-camera metadata source. Each row maps
the HA snapshot entity (e.g. `camera.front_duo_3_clear`) to the matching
person sensor and to a `fov_type`:

| `fov_type` | Behavior |
|---|---|
| `standard` | Single-pass detection. The full frame goes to InsightFace at `FACE_REC_DET_SIZE` (default 1280) |
| `panoramic_dual_lens` | Frame is split into two horizontally overlapping halves (5% beyond the midpoint on each side). Detection runs per tile; bboxes are translated back to full-frame coordinates and [checked for duplicates](#matching-one-subject) |

Tiling exists because Reolink dual-lens cameras stitch two ~90° views into
one ~180° image. A 7680×2160 panorama hitting a 1280-wide detector is a 6×
downscale; tiling halves that loss before the resize, so faces near either
lens see ~3× the pixels they would in a single-pass run.

The registry applies to camera enrollment, guided photos and rebuilds of
their saved references. A camera that isn't registered falls back to
`fov_type=standard` so adding new cameras to HA doesn't require a DB
write first — it just won't get tiling until you seed a row. Use
`GET /api/cameras` to see which sensors are registered and which are
running on convention defaults.

Adding or correcting a camera:

```sql
-- Register a new panoramic camera
INSERT INTO cameras (entity_id, sensor_entity, fov_type, native_width, native_height)
VALUES ('camera.driveway_clear', 'binary_sensor.driveway_person',
        'panoramic_dual_lens', 4096, 1440);

-- Flip an existing camera's FOV type
UPDATE cameras SET fov_type = 'standard' WHERE entity_id = 'camera.porch_clear';
```

## Operational notes

- **Idle GPU footprint** is just the loaded model (~600 MB VRAM on the `FACE_RECOGNITION_GPU` card); active inference is <100 ms per frame.
- **Gallery photos stay on the host** — nothing leaves the LAN.
- **Volume-mounted code**: edits under `services/face-recognition/app/` go live with `docker compose restart face-recognition`. `.env` changes still need `down && up -d`.
- **Cold start downloads the buffalo_l pack** (~280 MB) into `./volumes/insightface_models`; subsequent restarts skip the download.
- **Single instance.** Run one face-service process. Rebuild admission and job history are held in memory and end with the process.

### Quality scoring

The [scorer](../../../services/face-recognition/app/quality.py) ranks
detected faces from 0 to 1. It weights detector box area at 30%, sharpness
at 30%, symmetry of the eyes around the nose at 25% and brightness at 15%.
Area saturates at 40,000 pixels regardless of frame size. Sharpness saturates
at a Laplacian variance of 300. Brightness peaks at mean grayscale 127.
An uploaded image or a burst view needs a quality score of at least 0.40
by default (`FACE_REC_QUALITY_FLOOR`) to qualify for matching or
enrollment.

`measure_face(frame, face)` runs before filtering. It measures the
visible crop in original pixels after panoramic tile translation. The INFO
log for a synthetic 20 × 20 crop illustrates why the score alone can mislead.

```
quality score=0.703 (area=0.01 sharp=1.00 pose=1.00 bright=1.00) face=20x20 det=0.95 reasons=small_crop,small_eye_distance
```

The following diagnostic thresholds stay fixed for comparison.
[Camera quality profiles](#camera-quality-profiles) can apply different
limits to these measurements.

| Measurement | What the scorer flags |
|---|---|
| Frame and visible crop width and height | Clipping and visible width below 70 pixels. A missing or malformed box or an empty intersection scores zero. |
| Five landmarks and eye separation | Missing, malformed, nonfinite, repeated or out-of-crop points and eye separation below 20 pixels. Validity checks geometry only. The detector can estimate points behind a covering. |
| Pose | Symmetry below 0.70, an unavailable angle estimate or absolute pitch, yaw or roll above 30 degrees. Only symmetry contributes to the score. |
| Sharpness | Laplacian variance below 75. Blur and a lack of texture can both give low readings. |
| Exposure | Mean grayscale below 40 or above 215. Separate shadow and highlight flags indicate at least 20% of pixels in the 0–7 or 248–255 bands. |
| Detector | No detection, absent or invalid confidence, or confidence below 0.60. This measures the detector's confidence in a face independently of gallery similarity. |

Run the [offline comparison](../../../services/face-recognition/README.md#compare-face-quality-offline)
to reproduce this example. The simulated landmarks, pose and detector
results exercise scoring only. They cannot establish camera accuracy or
calibrate matching thresholds.

### Camera quality profiles

**Off by default.** A profile applies to photos taken from that Home
Assistant camera: camera enrollment, guided photos and rebuilds of their
saved references. With no profile a camera uses the score floor alone.
Uploads, `/api/identify` and the track face routes use no profile.
Compare
[synthetic views](../../../services/face-recognition/README.md#compare-camera-gates-offline)
before changing settings. The example below is for replay only.

```dotenv
FACE_REC_QUALITY_PROFILES='{"camera.demo":{"day":{"min_width_px":85,"learning_floor":0.78},"ir":{"min_width_px":100,"min_luma":35}}}'
```

Use exact HA snapshot entity IDs. Both `day` and `ir` require a positive
integer `min_width_px`. Each mode has independent settings. Duplicate keys,
unknown fields, invalid ranges and missing modes stop startup without
printing the configuration. Keep the last known good value. For rollback,
restore that value or remove the camera entry and recreate the face
service during an authorized rollout. No setting change removes existing
references.

The HA snapshot provides BGR pixels without a verified day/night signal.
On each frame the [selector](../../../services/face-recognition/app/quality_gates.py)
samples a grid. If at least 95% of the sampled pixels have a spread of
six or less across color channels, it uses `ir`. Otherwise it uses `day`.
A monochrome daytime scene or color overlay can mislead this heuristic.
Use identical settings in both modes if the distinction is unreliable.

| Profile setting | Default and effect |
|---|---|
| `min_width_px`, `min_eye_distance_px` | Width is required. Eyes must be at least 20 source pixels apart. Reject clipped boxes and require five valid landmarks in the original crop. |
| `min_detector`, `min_symmetry`, `max_pose_deg` | Require detector confidence ≥ 0.60, symmetry ≥ 0.70 and available pitch, yaw and roll each within ±30°. |
| `min_sharpness`, `min_feature_contrast` | Require Laplacian variance ≥ 75 and local grayscale standard deviation ≥ 5 at each landmark. Flat patches may indicate a covering. Texture can fool this check. |
| `min_luma`, `max_luma`, `max_clipped_fraction` | Mean grayscale 40–215 inclusive. Reject if either shadows or highlights reach 0.20 of the crop. |
| `match_floor` | 0.40. Both this and the global quality floor must pass before a view is usable. |
| `learning_floor` | 0.65. A view must clear this score to become a reference. A guided photo requires both the capture and remeasured scores to pass. |
| `outdoor` | Optional boolean beside `day` and `ir`. Tags [coverage](#gallery-coverage) only. |

Each failed view has a specific reason such as `small_crop`,
`large_pose_angle`, `low_feature_contrast` or `below_quality_floor`.
Later usable views within a burst can still win.

[Saved subjects](#saved-subject-and-gallery-rebuild) retain the camera ID
and FOV. Reassessment uses lighting measured on the stored JPEG.

## Troubleshooting

### Camera enrollment returns 502

HA's `camera_proxy` failed or returned no frames. Check `HAOS_URL` / `HAOS_TOKEN` and that the camera entity is `camera.<base>_clear` (matches the discovery convention) or that the camera is registered in the `cameras` table with the snapshot entity HA actually exposes. `GET /api/cameras` shows the camera derived from each person sensor and whether it exists.

### Explicit selections

A bulk request names every item it changes. The service does the loop,
applies the single action's checks to each item and reports each item on
its own. One refused item never undoes the others. No route here selects
rows by a query. Both routes refuse a paired phone with 403.
The single routes are unchanged.

- **Delete reference photos.** `POST
  /api/people/{id}/images/bulk/v1/delete` takes `{ids}` with 1–100
  distinct image IDs. Each goes through the single delete in its own
  transaction. The response is `{results:[{id, status}], deleted}` in
  request order. `status` is `deleted`, `missing` (not this person's or
  already gone), `protected` (it is the primary) or `failed`. `deleted`
  counts the items. An unknown person returns 404.
- **Access levels.** `POST /api/people/bulk/v1/access` takes `{ids,
  access_level}` with 1–100 distinct profile IDs. The response is
  `{results:[{id, status}], updated}`. `status` is `updated` or
  `missing`. Notes and photos are untouched.

After a lost reply read the list again before another write. A request
repeated with the same items reports already deleted photos as `missing`.

### Postgres + Qdrant drift suspected

`POST /api/admin/rebuild-embeddings`, then poll `GET /api/admin/jobs/{job_id}`. The orphan check removes uncommitted point IDs even if their payload claims an active image. Inspect `errors[]` for skipped photos or remaining payload mismatches.

## Related files

- `services/face-recognition/app/main.py` — FastAPI lifespan + `/health`
- `services/face-recognition/app/pipeline.py` — single-subject face selection, panoramic tiling
- `services/face-recognition/app/matching.py` — gallery search and separation rules
- `services/face-recognition/app/gallery.py` — reference storage and cleanup
- `services/face-recognition/app/curation.py`, `guided.py` — coverage and guided photos
- `services/face-recognition/app/bulk.py` — explicit selections: limits and request models
- `services/face-recognition/app/api/{people,face_images,identify,track_faces,cameras,admin}.py` — HTTP routes
- `services/postgres/init.sql` — schema for fresh deployments

## See also

- [MCP Face Tools](../agent/tools/face.md) — `face_list_known_people`, `face_enroll_person`, `face_set_access_level`
- [MCP Device Action Tools](../agent/tools/device-action.md) — `who_is_in_view` posts a companion-app phone capture to `/api/identify`
- [Camera worker](../camera/README.md) — measures, identifies and enrolls the faces of recorded events
- [API Reference → Face recognition (agent proxy)](../../api-reference.md#face-recognition-agent-proxy) — the surface served by the agent for the dashboard
