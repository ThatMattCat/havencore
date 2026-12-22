# Face Recognition Service

For planned changes to capture, matching, review and sound events, see
the [HavenCore camera plan](../../camera-plan.md). This guide describes
the current service.

Identifies known people seen by Reolink cameras (or any camera Home Assistant exposes), persists detection history, and publishes results to MQTT for HavenCore and other subscribers. The service is **log-only** — no access-control enforcement; the architecture is shaped so a "welcome home" or smart-lock action can subscribe to the same MQTT topics later without schema changes.

## Purpose

- Identify *who* a camera is seeing on demand or in response to HA person-detection events.
- Maintain a per-person gallery of reference images plus auto-improvement crops.
- Surface a review queue of unknown faces so the operator can teach the system.
- Publish identified / unknown results to MQTT for downstream subscribers.

## Architecture

```
Reolink ─► HA person binary_sensor flips
           │
           ▼  HA automation (one MQTT publish, template per-camera)
   haven/face/trigger/{camera}   ◄── trigger topic
           │
           ▼
┌──────────────────────────────────────────────┐
│  face-recognition (port 6006)                │
│  • subscribes to trigger topic               │
│  • bursts N frames via HA camera_proxy REST  │
│  • detect (RetinaFace) → quality-score       │
│    → top-K → embed (ArcFace) → mean-norm     │
│  • Qdrant knn against `faces` collection     │
│  • persists detection + snapshot             │
│  • publishes result to MQTT                  │
│  • exposes HTTP API for people CRUD,         │
│    enrollment, detection history, review     │
└──────────────────────────────────────────────┘
           │                            │
           ▼                            ▼
   MQTT result topics           Postgres + Qdrant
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
    mosquitto: { condition: service_started }
```

| | |
|---|---|
| Service port | 6006 (HTTP, no nginx route — accessed by the agent + operator on the host) |
| Model | InsightFace `buffalo_l` (RetinaFace detect + ArcFace R100 embed, 512-d, ONNXRuntime-GPU on cuDNN 9) |
| GPU | Host GPU from `FACE_RECOGNITION_GPU` in `.env` (default 3; the reference host uses 4, beside the other helpers) via `CUDA_VISIBLE_DEVICES`; `ctx_id=0` inside the container |
| Vector store | Qdrant collection `faces`, 512-d cosine |
| DB | Postgres tables `people`, `face_images`, `face_detections` (idempotent migration on startup; same DDL appended to `services/postgres/init.sql` for fresh deployments) |
| MQTT | `paho-mqtt` 2.x, subscribes to `haven/face/trigger/+`, publishes results + status |

The full env reference lives in [`docs/configuration.md` → Face recognition](../../configuration.md#face-recognition).

## Data model

| Table | Purpose |
|---|---|
| `people` | Identity records — name (unique), `access_level` (`unknown\|resident\|guest\|blocked`), notes |
| `face_images` | Per-person gallery — JPEG path, Qdrant point id, source (`upload\|detection_confirmed\|detection_auto\|agent_enroll`), is_primary, quality_score |
| `face_detections` | One snapshot per captured burst, including bursts with no usable face. Stores the outcome, scores, current person link, review state and whether the detection contributed a gallery image. Age and sex estimates are for display only. |

`face_images.path` and `face_detections.snapshot_path` are stored relative to `SNAPSHOT_DIR` so rows survive container or mount-point moves.

### Detection outcomes and review eligibility

[CAM-01a and CAM-01b](../../havencore-project.md#camera-work) preserve
the capture outcome through reviews and profile deletion. HTTP history
adds `outcome`, `quality_reason`, `snapshot_available` and `review_eligible`.
The original trigger ID stays internal. MQTT topics and payloads are unchanged.

| Stored `outcome` | Evidence at capture |
|---|---|
| `no_face` | The detector found no face (`not_detected`), or all candidates failed a quality check. See [camera quality profiles](#camera-quality-profiles). |
| `unknown` | A face passed the quality floor but had no match. An empty gallery leaves confidence null. |
| `identified` | A match resolved to an existing person. |
| `uncertain` | A strong match had no resolvable profile. The legacy trigger result remains `unknown`. |

A successful quality check records `passed_quality_floor`. An unlinked face
below the separate review floor records `below_review_floor` and stays
out of Needs review and visitor results. The match outcome and MQTT topic
still describe recognition. A burst with no decoded frames returns
`no_frames` and creates no detection or snapshot.

The one-time upgrade keeps existing labels, review states, scores, UUIDs
and paths. It leaves `source_event_id` null where the original trigger ID
is unavailable. A linked legacy row retains its label. For unlinked rows
with null confidence, zero quality indicates no usable face and positive
quality can indicate an empty gallery. Missing quality, conflicting
evidence and orphaned confirmations stay uncertain. A scored row without
a person could be a deleted match even at a low score. The historical
threshold was never stored, so these rows also stay uncertain. Older
writers that omit the new fields default to uncertain.

PostgreSQL computes `review_eligible` for usable, unmatched faces with
valid scores, a snapshot path, no gallery contribution and an open
review state (`auto` or `pending`). The HTTP flag also requires a readable
JPEG header and end marker within the applicable retention window.
Expiry applies even before a sweep. A nonpositive retention period disables
expiry for that bucket. A snapshot request returns 410 for unavailable
evidence while its row exists. Retention and bulk deletion keep their
existing person and review-state rules.

The default history includes all activity. `unknowns_only=true` selects
open reviews. `visitors_only=true` adds named sightings to that set when
used alone. A named sighting requires a linked identification or confirmed
unmatched face and excludes rejections. Its time remains valid after the
photo expires while the row exists. Both filters apply before the result
limit, skipping missing files to fill the page. Camera, time, person and
state filters still intersect. The [visitor tools](../agent/tools/face.md)
and dashboard last seen use the visitor filter.

Confirm and reject check the photo and the open review again. Confirmation
fully decodes the image, repeats recognition, then conditionally updates the
row before writing a gallery reference. A concurrent review or expiry can
invalidate that update. Any new profile rolls back with the database
transaction. File and vector writes can still require reconciliation.
Rescan also skips stale claims. Review does not republish MQTT events.

For a future rollout, migrate the face service first. The agent needs
the migrated columns and uses the private batch lookup below for
[paired history](../../companion-pairing.md#private-images-and-review).

## Pipeline (per trigger event)

1. Use a supplied UUID or mint an `event_id`. Publish `capturing` to `haven/face/status`.
2. Burst-capture `FACE_REC_BURST_FRAMES` frames via HA `camera_proxy` REST (default 6 frames at 500 ms).
3. Run InsightFace detection and embedding on each frame. Score each face using area, sharpness, pose alignment and brightness.
4. Apply `FACE_REC_QUALITY_FLOOR` and any [camera quality profile](#camera-quality-profiles) before keeping the three highest scoring faces across the burst.
5. Average their L2-normalized embeddings and normalize the result again.
6. Qdrant knn (k=3); top hit > `FACE_REC_MATCH_THRESHOLD` → identified, otherwise unknown.
7. Persist a `face_detections` row + best-frame JPEG to `{SNAPSHOT_DIR}/{yyyy/mm/dd}/{event_id}.jpg`.
8. For an identification, check automatic learning permission and quality, `FACE_REC_IMPROVEMENT_QUALITY_FLOOR` and `FACE_REC_IMPROVEMENT_THRESHOLD` before adding a gallery image. At the `FACE_REC_MAX_EMBEDDINGS_PER_PERSON` cap the oldest non-primary image is evicted first.
9. Publish to `haven/face/identified` or `haven/face/unknown`; status → `idle` (in `try/finally` so it always emits).

If no face passed step 4 (frames were captured but nothing identifiable came back — hidden face, bad angle, wildlife), the pipeline still saves the *middle* frame as a snapshot, inserts a `face_detections` row with `person_id=NULL`, `confidence=NULL`, `quality_score=0.0`, `age=NULL`, `sex=NULL`, and publishes to `haven/face/no_face`. This gives downstream subscribers (the autonomy engine and the vision scene-description gather) a chance to evaluate the snapshot for context — see [autonomy/cameras.md](../agent/autonomy/cameras.md).

InsightFace inference runs in a worker thread (`asyncio.to_thread`) so a burst doesn't peg the FastAPI event loop while the MQTT bridge is consuming triggers.

## MQTT contract

| Topic | Direction | Payload |
|---|---|---|
| `haven/face/trigger/{camera}` | HA → face-rec | `{source, event_id, captured_at}`. The topic suffix supplies the camera. The bridge keeps the original ID as `source_event_id` text, including HA timestamps. Snapshot paths and result topics use the supplied UUID or a fresh UUID. |
| `haven/face/identified` | face-rec → world | `{event_id, detection_id, camera, person_id, person_name, confidence, quality_score, snapshot_path, captured_at}` |
| `haven/face/unknown` | face-rec → world | `{event_id, detection_id, camera, snapshot_path, quality_score, captured_at}` |
| `haven/face/no_face` | face-rec → world | `{event_id, detection_id, camera, snapshot_path, frames_processed, captured_at}` — person sensor tripped + frames captured, but no face passed the quality checks. Middle frame is saved so a vision-LLM gather step can still inspect it. |
| `haven/face/status` | face-rec → world | `{camera, mode: "idle"\|"capturing"\|"matching", since}` (single global topic; not retained) |

`detection_id` on the result topics is the UUID of the inserted `face_detections` row. Downstream consumers (e.g. the agent's autonomy `sensor_events` normalizer) use it to synthesize the snapshot URL `{AGENT_INTERNAL_BASE_URL}/api/face/detections/{detection_id}/snapshot` for notification attachments.

`no_frames` outcomes (HA `camera_proxy` returned zero decoded frames — capture itself failed) are still intentionally not published; there's nothing to attach.

The HA-side automation that fires the trigger is documented in [`docs/integrations/home-assistant.md` → Face recognition camera triggers](../../integrations/home-assistant.md#face-recognition-camera-triggers).

## HTTP API

All paths below are served on port 6006 directly. The agent at port 6002 mirrors them under `/api/face/*` for the SvelteKit `/people` UI — see [API reference](../../api-reference.md#face-recognition-agent-proxy).

### People

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/people` | List with `image_count` per person |
| `POST` | `/api/people` | Create — body `{name, access_level?, notes?}` |
| `GET` | `/api/people/{id}` | Detail with image gallery (primary first) |
| `PATCH` | `/api/people/{id}` | Partial update of `access_level` and/or `notes` |
| `DELETE` | `/api/people/{id}` | Cascade: face_images rows (FK), JPEG files, Qdrant points by payload filter. Detection rows survive with `person_id=NULL` |

### Person images

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/people/{id}/images` | Multipart upload — picks the highest-`det_score` face, persists file → Qdrant → DB; supports `is_primary` toggle |
| `POST` | `/api/people/{id}/enroll-from-camera` | Burst-capture from HA, picks the highest-quality face. Body `{camera, is_primary?}`. Does NOT create a detection row or publish MQTT |
| `DELETE` | `/api/people/{id}/images/{img_id}` | Deletes file + Qdrant point + DB row. Refuses to delete `is_primary` rows — set another primary first |
| `POST` | `/api/people/{id}/images/{img_id}/set-primary` | Atomic primary swap |

### Face image bytes

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/face_images/{id}/bytes` | Streams the JPEG. Identity URL — no filesystem path leaks to the client |

### On-demand identify

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/identify` | Multipart `file` (JPEG/PNG). Runs detect+embed on the upload, queries the gallery, returns `{found: bool, name?, person_id?, confidence?, face_count}`. 200 even when no face matches (face-not-recognized is a normal result). Used by the agent's `who_is_in_view` companion-camera chain — the agent calls this directly, not through the `/api/face/*` proxy. Does **not** create a `face_detections` row, save a snapshot, or publish MQTT. EXIF orientation is honored automatically by `cv2.imdecode` in OpenCV ≥ 3.4, so phone-camera portraits decode upright without extra preprocessing |

### Detections

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/trigger?camera=<entity_id>` | Manually fire the pipeline for a camera (operator/debug) |
| `GET` | `/api/detections` | Supports `camera`, `person_id`, `since_seconds_ago`, `review_state`, `unknowns_only`, `visitors_only`, `limit` (1–200, default 20) |
| `POST` | `/api/detections/availability` | Internal lookup. Send 1–200 detection UUIDs as a JSON array. Returns a map from available IDs to review eligibility. Unavailable IDs are absent. |
| `GET` | `/api/detections/{id}/snapshot` | Streams the snapshot JPEG |
| `POST` | `/api/detections/{id}/confirm` | Supply exactly one of `{person_id}` or `{name}` (get or create). Returns `embedding_contributed=false` if the label was saved but the photo failed re-detection or the learning floor. |
| `POST` | `/api/detections/{id}/reject` | Marks `review_state='rejected'` so it leaves Needs review and remains in Activity |
| `POST` | `/api/detections/bulk-delete` | Body `{scope: "rejected"\|"all_unknowns"}`. Mass-deletes unknown (`person_id IS NULL`) detection rows + their snapshot files. `rejected` narrows to `review_state='rejected'`; `all_unknowns` is the heavy hammer. Mirrors the retention sweeper's list → unlink → batch-delete pattern; file unlinks are best-effort. Returns `{rows_deleted, files_unlinked, scope}` |

### Cameras

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/cameras` | Discovery — queries HA `/api/states`, filters person sensors, joins the `cameras` registry table to surface `camera_entity`, `fov_type`, `native_resolution`, and `registered`. Falls back to deriving `camera.<base>_clear` for sensors not yet seeded into the registry. `camera_exists` flags naming-convention drift before the bridge fails on it |

### Admin / operator

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/admin/retention/sweep` | Triggers a single retention sweep right now and returns the result (rows examined, files unlinked, rows deleted) |
| `POST` | `/api/admin/rebuild-embeddings` | Returns `{job_id, status: "running"}`; full re-embed of every `face_images` row from disk in the background. Refreshes Qdrant points in place + updates `face_images.quality_score` with the freshly-computed value. Cleans orphan Qdrant points (payload references no DB row). One job at a time per process — concurrent POST returns 409 with the in-flight `job_id` |
| `POST` | `/api/admin/rescan-unknowns` | Starts one job to recheck eligible reviews against Qdrant. Matches above `MATCH_THRESHOLD` become confirmed. Gallery contributions also require `IMPROVEMENT_QUALITY_FLOOR` and `IMPROVEMENT_THRESHOLD`. A concurrent job returns 409. See the [batch limit](#managing-the-review-queue). |
| `GET` | `/api/admin/jobs/{job_id}` | Polls a job. Job-type-specific phases — rebuild: `loading → embedding → cleaning_orphans → done`; rescan: `scanning → done`. Per-row failures accumulate in `errors[]` without aborting the run. Totals shape varies by job type: rebuild reports `{images, re_embedded, missing_files, no_face, embed_failed, orphan_points_removed}`; rescan reports `{examined, matched, no_match, contributed, skipped_missing_snapshot, errors}` |
| `GET` | `/api/admin/jobs?limit=20` | Most-recent jobs first |

### Health

| Method | Path | Notes |
|---|---|---|
| `GET` | `/health` | Reports model providers + load time, db status, qdrant collection + dim, mqtt broker + subscribed topics, retention `{last_sweep, interval_min, unknown_days, known_days}` |

## Cameras registry & FOV-aware detection

The `cameras` Postgres table is the per-camera metadata source. Each row maps
the HA snapshot entity (e.g. `camera.front_duo_3_clear`) to the matching
person sensor and to a `fov_type`:

| `fov_type` | Behavior |
|---|---|
| `standard` | Single-pass detection. The full frame goes to InsightFace at `FACE_REC_DET_SIZE` (default 1280) |
| `panoramic_dual_lens` | Frame is split into two horizontally overlapping halves (10% overlap on each side of the seam). Detection runs per tile; bboxes are translated back to full-frame coordinates and overlap-deduped by IoU > 0.5 |

Tiling exists because Reolink dual-lens cameras stitch two ~90° views into
one ~180° image. A 7680×2160 panorama hitting a 1280-wide detector is a 6×
downscale; tiling halves that loss before the resize, so faces near either
lens see ~3× the pixels they would in a single-pass run.

A camera that isn't registered falls back to `fov_type=standard` so adding
new cameras to HA doesn't require a DB write before face-rec works on them
— it just won't get tiling until you seed a row. Use `GET /api/cameras` to
see which sensors are registered and which are running on convention
defaults.

Adding or correcting a camera:

```sql
-- Register a new panoramic camera
INSERT INTO cameras (entity_id, sensor_entity, fov_type, native_width, native_height)
VALUES ('camera.driveway_clear', 'binary_sensor.driveway_person',
        'panoramic_dual_lens', 4096, 1440);

-- Flip an existing camera's FOV type
UPDATE cameras SET fov_type = 'standard' WHERE entity_id = 'camera.porch_clear';
```

## Retention

A periodic asyncio task started by the FastAPI lifespan prunes old detection rows and their snapshot files:

- `FACE_SNAPSHOT_RETENTION_UNKNOWN_DAYS` (default 30) — unknowns are kept longer because they're the review-queue source of truth.
- `FACE_SNAPSHOT_RETENTION_KNOWN_DAYS` (default 7) — identified events age out faster; the gallery is the durable record.
- `FACE_REC_RETENTION_SWEEP_INTERVAL_MIN` (default 60) — set to 0 to disable the periodic loop.
- `FACE_REC_RETENTION_SWEEP_ON_STARTUP` (default true) — runs one sweep when the service starts.

Auto-improvement face_images are NOT touched here — they're gallery state, capped by the FIFO eviction the pipeline does.

Operators can force a sweep via `POST /api/admin/retention/sweep` (useful right after lowering a threshold).

## Operational notes

- **Idle GPU footprint** is just the loaded model (~600 MB VRAM on the `FACE_RECOGNITION_GPU` card); active inference is <100 ms per frame.
- **Snapshots stay on the host** — nothing leaves the LAN.
- **Volume-mounted code**: edits under `services/face-recognition/app/` go live with `docker compose restart face-recognition`. `.env` changes still need `down && up -d`.
- **Cold start downloads the buffalo_l pack** (~280 MB) into `./volumes/insightface_models`; subsequent restarts skip the download.
- **Single-instance assumption**: the in-memory job registry for `/api/admin/jobs` and the rebuild lock assume one process. Don't scale horizontally.

### Quality scoring

The [scorer](../../../services/face-recognition/app/quality.py) ranks
detected faces from 0 to 1. It weights detector box area at 30%, sharpness
at 30%, symmetry of the eyes around the nose at 25% and brightness at 15%.
Area saturates at 40,000 pixels regardless of frame size. Sharpness saturates
at a Laplacian variance of 300. Brightness peaks at mean grayscale 127.
In a burst, a crop needs a quality score of at least 0.40 by default
(`FACE_REC_QUALITY_FLOOR`) to qualify for matching. Automatic gallery
additions have a higher quality floor of 0.65
(`FACE_REC_IMPROVEMENT_QUALITY_FLOOR`) and additional match requirements.

CAM-02a adds `measure_face(frame, face)` before filtering. It measures the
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
| Frame and visible crop width and height | Clipping and visible width below 70 pixels. A missing or malformed box or an empty intersection scores zero. The scorer no longer samples an unrelated border pixel for an empty crop. |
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

**Off by default.** With no profile for a camera, the existing score,
review behavior and automatic improvement settings still apply. Compare
[synthetic views](../../../services/face-recognition/README.md#compare-camera-gates-offline)
before changing settings. The example below is for replay only.

```dotenv
FACE_REC_QUALITY_PROFILES='{"camera.demo":{"day":{"min_width_px":85,"review_floor":0.70,"learning_floor":0.78},"ir":{"min_width_px":100,"min_luma":35}}}'
```

Use exact HA snapshot entity IDs. Both `day` and `ir` require a positive
integer `min_width_px`. Each mode has independent settings. Duplicate keys,
unknown fields, invalid ranges and missing modes stop startup without
printing the configuration. Keep the last known good value. For rollback,
restore that value or remove the camera entry and recreate the face
service during an authorized rollout. An empty object or unset variable
restores the previous behavior for every camera, **including automatic
improvement**. No setting change rewrites historical review eligibility,
removes existing references or reruns past triggers.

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
| `match_floor` | 0.40. Both this and the global quality floor must pass before gallery search. The gallery similarity threshold is unchanged. |
| `review_floor` | 0.40. At capture, an unmatched face must also clear this score to enter review. |
| `learning_floor` | 0.65. Applies to camera enrollment, confirmation and automatic contributions. Saved photos require both the capture and remeasured scores to pass. Confirmation can save a label alone. |
| `automatic_learning` | False. Enabling it permits live and rescan contributions only if the existing improvement thresholds also pass. |

Each failed view has a specific reason such as `small_crop`,
`large_pose_angle`, `low_feature_contrast` or `below_quality_floor`.
If all views fail, history records the first failed check of the
highest-scoring rejected view. The middle frame remains the activity
snapshot. Later usable views within the burst can still win.

Rescan and confirmation use the saved camera ID and reassess lighting
on the stored JPEG. Gallery rebuilds lack source camera IDs. They retain
the previous selection behavior, as do uploads and the independent
phone identify route. Distinguishing multiple subjects in a burst and
recording the exact source crop remain [CAM-03b](../../havencore-project.md#camera-work).

## Troubleshooting

### `/health` shows `mqtt.connected: false`

Mosquitto isn't reachable. Check `docker compose ps mosquitto`. Set `FACE_REC_MQTT_ENABLED=false` in `.env` to run as HTTP-only (manual `/api/trigger` and the dashboard still work; HA triggers won't).

### Trigger fires but pipeline returns `no_frames`

HA's `camera_proxy` returned 0 frames. Check `HAOS_URL` / `HAOS_TOKEN` and that the camera entity is `camera.<base>_clear` (matches the discovery convention) or that the camera is registered in the `cameras` table with the snapshot entity HA actually exposes. `GET /api/cameras` will show whether the bridge can derive a camera from each person sensor.

### Identified events have `embedding_contributed: false` consistently

Check the improvement gates. On outdoor wide-angle cameras, `quality_score`
often falls below `FACE_REC_IMPROVEMENT_QUALITY_FLOOR` (default 0.65).
For [profiled cameras](#camera-quality-profiles), also check `automatic_learning` and the learning floor.

### Managing the review queue

Under **People → Activity** (`/people/detections`), the counts cover the
events shown after filtering and the subset eligible for review. No-face
events, uncertain identities, unavailable profiles and ignored events
remain in history. **Needs review** (`/people/unknowns`) requests up to
100 eligible faces independently of the Activity filters. Both clients
require explicit eligibility and a loaded photo to identify or ignore
a face. Older responses without these flags still support browsing.

After enrollment, **Rescan faces** on `/people/unknowns` calls
`POST /api/admin/rescan-unknowns` on the face service. It can update
matches and add gallery references. It stops when a batch produces no
matches, so older events beyond the newest 200 can remain unexamined.
See [CAM-03a](../../havencore-project.md#camera-work) for the planned
rescan fix.

**Clean up activity** applies across all cameras and includes events outside
this queue. **Clear ignored** removes rejected events without a linked profile
and their photos. **Delete all unlinked activity** removes every event with
`person_id IS NULL` and its photo, including no-face activity and unreviewed
faces. It requires typing `DELETE`. Both controls use the existing
`POST /api/detections/bulk-delete` scopes.

### Postgres + Qdrant drift suspected

`POST /api/admin/rebuild-embeddings`, then poll `GET /api/admin/jobs/{job_id}`. The orphan-cleanup pass removes Qdrant points whose payload references no DB row. Per-row failures land in `errors[]`.

## Related files

- `services/face-recognition/app/main.py` — FastAPI lifespan + `/health`
- `services/face-recognition/app/pipeline.py` — detection + matching + continuous improvement
- `services/face-recognition/app/mqtt_bridge.py` — paho-on-thread → asyncio.Queue
- `services/face-recognition/app/retention.py` — periodic sweeper
- `services/face-recognition/app/api/{people,detections,face_images,cameras,admin}.py` — HTTP routes
- `services/postgres/init.sql` — schema for fresh deployments

## See also

- [MCP Face Tools](../agent/tools/face.md) — `face_who_is_at`, `face_recent_visitors`, `face_list_known_people`, `face_enroll_person`, `face_set_access_level`
- [MCP Device Action Tools](../agent/tools/device-action.md) — `who_is_in_view` posts a companion-app phone capture to `/api/identify`
- [Face recognition camera triggers (HA)](../../integrations/home-assistant.md#face-recognition-camera-triggers) — the single-template MQTT automation
- [Configuration → Face recognition](../../configuration.md#face-recognition) — env var reference
- [API Reference → Face recognition (agent proxy)](../../api-reference.md#face-recognition-agent-proxy) — same surface served by the agent for the dashboard
