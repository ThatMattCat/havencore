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
│    → compare individual ArcFace views        │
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
| `face_images` | Per-person gallery with JPEG path, Qdrant point ID, source, primary flag, quality, subject, conditions and automatic reference ancestry |
| `face_suggestions` | Short-lived review candidates linked to existing named detections |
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
| `uncertain` | Ambiguous subjects, conflicting views or an inconclusive search use the `no_face` trigger result. A strong match with a missing profile keeps the legacy `unknown` result. |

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
JPEG within the applicable retention window. When a subject was recorded,
the saved camera and JPEG digest must also agree.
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
4. Check for multiple subjects and apply `FACE_REC_QUALITY_FLOOR` and any [camera quality profile](#camera-quality-profiles). A later clear view can pass after earlier weak ones.
5. [Match each distinct usable view](#matching-one-subject) separately. Pick the best quality frame for the snapshot.
6. Persist one `face_detections` row and a full JPEG at `{SNAPSHOT_DIR}/{yyyy/mm/dd}/{event_id}.jpg`. A repeated ID gets a unique filename suffix to preserve the first photo.
7. For an identification, apply the [gallery policy](#gallery-coverage-and-suggestions) for this camera and lighting. Automatic learning and suggestions default off.
8. Publish the result and return to `idle`. The manual HTTP trigger skips publication.

If no usable subject remains, the middle frame provides context for
[scene analysis](../agent/autonomy/cameras.md). Its row has no name,
similarity or demographic estimates and records zero quality. When
subject selection succeeded but the gallery search was inconclusive,
the best view and any valid similarity remain available in Face events.

### Matching one subject

In the HA path, a second face in any frame makes the burst
ambiguous, even if only one passes quality. A panoramic seam can produce
two detections of one face. Merge only a unique cross-tile pair with
intersection over union above 0.5 and agreeing embeddings. Keep the
higher detector score. Each pair of usable views in the burst must
also have cosine similarity above `FACE_REC_MATCH_THRESHOLD` (default
0.50). A mixed burst records `ambiguous_subject`.

Search Qdrant separately for each distinct embedding. Exact search starts
with eight neighbors and doubles until another person appears or the
gallery is exhausted. If 1,024 hits still cannot establish the runner-up
or exhaust the gallery, abstain. Each person gets the highest similarity
among their references. An empty gallery yields an unmatched face. A
single identity must exceed the match threshold. With several identities,
the winner must also lead the next person by at least
`FACE_REC_MATCH_MARGIN` (default 0.05). A close contest records
`ambiguous_identity`. These defaults need separate calibration before
rollout.

All views must agree. A mix of names or a match and a miss records
`conflicting_views`. Ambiguity stays in Face events, uses the existing
`no_face` topic and never trains or enters Needs review. When all views
identify the same person, the weakest winning similarity controls
automatic learning. When all miss, history keeps the highest available
similarity. The `confidence` field represents cosine similarity.

### Visit erasure

For [isolated visit review](../../../services/camera/README.md#review-generated-visits)
or a [guarded pilot](#pilot-ownership), set `HAVEN_VISIT_ERASURE_TOKEN_FILE` to the private file holding the
separate erasure token. Leave it unset in normal operation. With the
setting present [profile deletion](../../../services/face-recognition/app/db.py)
locks the profile and requires [camera confirmation](../../../services/face-recognition/app/visit_erasure.py)
at `http://camera-shadow:6070/v1/erase-profile` before committing the
gallery deletion. A missing credential, timeout or mismatched reply
returns 503. Retry deletion while keeping access restricted. The camera
can already have completed its part, which is idempotent. Do not bypass
this path with SQL or remove the setting while linked history survives.
Camera 0.35.0 removes [measured paths](../../../services/camera/README.md#measured-object-paths)
for the linked physical tracks, including their retained continuations.
The matcher remains read-only. Review adds no gallery image or vector.

### Pilot ownership

For the [single-camera pilot](../../../services/camera/README.md#single-camera-pilot)
only, configure `FACE_REC_PILOT` as three space-separated values, for example
`entry camera.demo 0123456789abcdef0123456789abcdef`. These are the logical
camera, exact HA entity and media catalog UUID in lowercase hex. Use an
enabled face service with [visit erasure](#visit-erasure) and the shared
private socket directory described below. Normal Compose leaves it off.

The [guard](../../../services/face-recognition/app/camera_guard.py)
holds a process lock before accepting MQTT or manual triggers. A matching
pilot holds the capture lock through reader shutdown. The selected
camera cannot run a legacy burst without a fresh permission from the
explicit switchback service. A denied manual trigger returns 409.
Denied MQTT triggers produce no mirror, lifecycle, detection or result.
Retained messages and triggers queued before switchback cannot start a
burst. A permitted burst holds the capture lock through result publication
and rechecks permission before each frame, matching, persistence, learning
and result. Unrelated valid camera entities keep their original paths.

Keep the guard configured across restarts and switchback. Restart the
pilot against a renewed face guard. Missing permissions stop capture.
The guard covers the exact mapped entity. Resolve aliases, other brokers,
old services and queued automation work in [preflight](../camera/preflight.md).
Enrollment, explicit snapshots and live tiles have separate permissions.

### Private track matcher

CAM-05d adds [TrackMatcher](../../../services/face-recognition/app/track_matcher.py)
for the [camera selector](../../../services/camera/README.md#face-selection).
CAM-14d connects it to [private face replay](../../../services/camera/README.md#private-face-replay).
The face-service lifespan starts the [socket listener](../../../services/face-recognition/app/track_socket.py)
only when the face service is enabled and `FACE_REC_TRACK_PROFILES`
is supplied. Leave this variable unset in normal operation. There is no
HTTP route, Compose mount or shadow caller.

For isolated tests, use disposable PostgreSQL and a synthetic gallery,
with MQTT disabled. Map each stable camera ID to an existing
[day and IR profile](#camera-quality-profiles) in the face process.
For example, `{"demo_entry":"camera.demo"}` requires the corresponding
`camera.demo` quality settings. Use one to 32 unique bindings.
A missing profile, duplicate key, unavailable model file or unsafe
directory prevents startup. The detector, recognition and other loaded
ONNX files must remain immutable through startup and use.

Share only the dedicated `/run/haven-face` directory with the isolated
camera worker, using the same numeric user. The listener requires mode
0700 and creates `matcher.sock` at 0600. The client checks both owners,
types and modes before connecting. Keep this mount inaccessible to other
services. Stop the listener before discarding a test directory. It
refuses to replace an existing socket.

In guard mode, configure only the mapped camera and entity. A pilot
request adds the current UUID `run_id`. The listener checks it against
the locked producer before processing and before returning a decision.
Replay omits the field and uses a separate unguarded test listener.
The [guarded rehearsal](../../../services/camera/README.md#rehearse-the-guarded-matcher)
checks both ownership modes, changed references and in-flight erasure
with disposable inputs. The synthetic review case and
[full-resolution rehearsal](../camera/verification.md#full-resolution-guarded-matching)
delete a fixture profile through the [visit erasure hook](#visit-erasure).
The latter checks that a different visitor's review and path survive.

Each match connection carries one newline-terminated JSON header up to 1,024
bytes with `schema_version=1`, a fresh UUID `request_id`, the logical
`camera` and ordered `views`. Each view declares `width`, `height` and
a half-open `owner` rectangle. Concatenate exactly three RGB bytes per
pixel in row order, up to 2,097,152 pixels per view, then half-close
the request. One request at a time has up to a second. Overload or a
failed request leaves a gap in recognition. The native worker keeps
its slot after cancellation until inference exits.

Each call receives one to three masked RGB crops for the same continuous
person segment. The camera service has already joined the panorama. Run
single-region detection on each crop and check ownership before quality
ranking. Apply the same view agreement, margin and gallery checks as the
HA path. Recheck matched references and the person in PostgreSQL. Return
the schema version and request UUID, a `result` with the outcome, reason
or selected region and scores, review quality flag and optional person
ID, and a `revisions` object. No embedding leaves the face service.
The matcher creates no snapshot, detection row, reference, review or MQTT
message. The companion upload path remains separate.

Both revision strings are lowercase SHA-256 digests. `model` covers
the loaded weight files, pack, detector size, matching thresholds,
quality floor and bound profile. `gallery` covers the ordered SQL image,
person and vector point IDs with their PostgreSQL row versions. Read it
under the gallery lock before and after inference and discard a changed
result. Rebuilds that update the same image invalidate earlier work.
The digest tracks SQL references. Auditing vector contents is separate.
Restoring SQL may change row versions. Treat different gallery revisions
as distinct when comparing visits.

The [isolated Clear writer](../../../services/camera/README.md#review-and-deletion-during-replay)
uses a separate connection for a final check. Its single newline-terminated
JSON header has `schema_version=2`, fresh `request_id`, `camera`, locked
`run_id` and the exact `model` and `gallery` digests. There are no views
or pixels. An unguarded listener refuses the request. A busy gallery
also refuses it immediately because deletion can already be waiting
for the camera transaction. On success the listener echoes the request
UUID as 32 lowercase hex characters and a newline under the gallery
lock. The camera allows 400 ms for acknowledgement. It closes the
socket after commit or rollback. The one-second server bound releases
the lock if the writer stalls. No response, a mismatch or a timeout
prevents publication. Keep the existing v1 request for inference.

### Gallery coverage and suggestions

The private face-service read `GET /api/people/{id}/gallery/v1` returns
`person_id`, `coverage` counts, `missing` conditions, counts by source
in `cameras`, `images` and `suggestions`. It uses `private, no-store`.
The [agent](../../api-reference.md#guided-enrollment) exposes separate
dashboard and personal phone projections.
Counts include available gallery JPEGs only. A suggestion never counts.
Each image gives its ID, source, optional detection ID, primary and
automatic flags, availability, camera and conditions. The read omits
file paths, subject digests, regions and vectors.

| Condition | Evidence |
|---|---|
| `front`, `left`, `right` | Selected face yaw within ±12°, below −12° or above +12°. Check orientation on the intended cameras before rollout. |
| `day`, `ir` | The existing [camera lighting estimate](#camera-quality-profiles). Uploads have no camera lighting tag. |
| `outdoor` | Explicit optional boolean beside `day` and `ir` on the camera profile. |
| `hat` | Optional owner-supplied boolean on upload or camera enrollment. No automatic clothing inference. |

Missing metadata stays unknown. Verified rebuilds fill absent conditions
and preserve stored tags. Identical saved JPEGs for the same person
return 409 on enrollment. V2 omits the duplicate add action and legacy
confirm can keep just the label. Explicit enrollments remain under owner
control, including similar views and additions above the automatic cap.

For a named detection, both automatic learning and suggestions require
an enabled camera mode, a verified snapshot, the learning floor and
`FACE_REC_IMPROVEMENT_QUALITY_FLOOR`. Check the selected view again
against the current gallery. Skip a changed identity, an existing
camera/angle/lighting combination or cosine similarity at least 0.97.
This duplicate filter and the angle bands are provisional curation
settings. Identity thresholds are unchanged.

Automatic additions need `automatic_learning`, the improvement similarity
threshold across views and verified approved references behind the match.
Automatic photos cannot train further automatic additions. At
`FACE_REC_MAX_EMBEDDINGS_PER_PERSON`, a new condition or camera may
replace the lowest-quality expendable automatic photo. Keep primary
photos, approved photos, the last sample of each measured condition
and camera, and references still supporting matches. Above the cap,
pause automatic additions. A failed replacement rolls back.

Review-only mode and uncertain additions use a separate queue with
reasons `review_only`, `weak_match`, `unverified_basis` or `gallery_full`.
Keep up to five distinct JPEGs per person for 24 hours, prioritizing
missing conditions, then new cameras and higher quality. Each suggestion gives the detection
ID, revision, review state, capture time, camera, conditions, reason, quality,
similarity and expiry. It has no separate file or Qdrant point.
Edits invalidate the suggestion and deletion cascades. Missing or
expired evidence and disabled modes hide candidates. Request a fresh
[v2 preview](#versioned-detection-review) to check the selected crop,
identity, revision and allowed actions before any explicit addition.

### Guided enrollment

Use **People → Profile → Reference coverage** on the dashboard or a
[granted personal phone](../../companion-pairing.md#private-images-and-review).
Choose **Guide a new photo** with the person's permission. Look for a
missing angle, choose a Home Assistant camera and indicate a hat if
present. One tap requests one still. Home Assistant may serve a cached
frame. Check the person, camera and selected crop before allowing storage
of the full image. Cancel or discard to leave the gallery unchanged.

The private `POST /api/people/{id}/gallery/v1` accepts the [agent commands](../../api-reference.md#guided-enrollment).
The face service keeps at most eight concurrent or pending samples in
one process. Only a clear single face that meets the camera learning
floor can reach preview. Keep its JPEG (up to 8 MiB), subject, conditions
and quality in memory for up to 60 seconds. A pending capture cannot
replace a discarded slot. There is no detection, file, vector, MQTT event
or scheduled capture. Expiry, deletion and restart invalidate previews.
A lost discard is bounded by the same timeout.

Approval consumes the matching proof, reopens the exact JPEG and
rechecks the saved region, quality, profile and phone grant before
writing one non-primary `guided` reference. Protect it like other
approved references. If confirmation fails, refresh before deciding
whether to start over. A suggestion instead uses the existing snapshot
and the v2 review transaction. Skip removes only the proposal. Use
Face events to correct a wrong name or undo a saved suggestion.

### Saved subject and gallery rebuild

New single-subject detections and gallery references store a private
`subject` record in PostgreSQL. It includes the camera when known,
field of view (FOV), zero-based burst index when available, frame dimensions,
full-frame pixel box with exclusive right and bottom edges, and SHA-256
of the saved JPEG. Derived references reuse those bytes and link to
the detection until it expires. Each reference retains its own region
and digest. No additional crop file is needed.

Confirmation, rescans and rebuilds verify the JPEG, repeat the recorded
tiling and reassess the camera quality profile. Require one detection
intersecting the saved box and at least 0.70 intersection over union
to tolerate small detector shifts. A better face elsewhere cannot replace
it. A changed photo is unavailable. A missing or ambiguous subject blocks
confirmation before creating a profile. A verified face can still be
labeled without learning if quality falls short. Phone identification
uses the same single-subject matching rules and stores nothing.

Migration leaves existing evidence untouched. Legacy detection photos
use the current camera FOV with the standard fallback and require exactly
one detection. A successful match or confirmation with a usable face
records the verified region. Rebuilds can similarly pin an unambiguous
legacy upload. Other old gallery sources lack reliable framing, including
`agent_enroll` which could be a URL or camera. Rebuild reports
`missing_provenance` for these and leaves existing points untouched.
Inspect skipped entries before relying on a rebuilt gallery after a
model change.

### Versioned detection review

The dashboard and phone use the CAM-03c contract. Keep the private
face service and the unauthenticated dashboard on trusted networks. Use
`/api/face/detections/{id}/review/v2` on the dashboard and the separate
[paired route](../../companion-pairing.md#private-images-and-review) on a
personal phone. Both use `/api/detections/{id}/review/v2` internally.
Never fall back from a label to legacy confirm. Legacy confirm can enroll
the face immediately.

1. GET a fresh preview. Check `id`, `revision`, `review_state`, `person_id`,
   `person_name` and `embedding_contributed`. Display the selected
   `crop_jpeg` (base64 JPEG, longest edge at most 512 pixels) and offer
   only the listed `actions`. Keep the preview in memory. The opaque
   `evidence_id` binds the detection, photo and re-detected region. The
   service repeats selection and checks the bytes again on submission.
2. POST one JSON object with a new UUID `request_id`, integer
   `expected_revision` from the preview, `action` and the fields below.
   A name creates a new profile and must be unused. Select existing people
   by ID. Check the target before requesting a gallery change.
3. Verify the response against the request. It includes `id`, `request_id`,
   `action`, the next `revision`, `review_state`, `person_id`, `person_name`,
   `embedding_contributed`, `reference_id`, `removed` (number of withdrawn
   gallery rows) and `undo_request_id`. The agent checks the committed
   action, caller, current detection and reference ownership independently.

| Action | Additional fields | Effect |
|---|---|---|
| `label` | `evidence_id` and either `person_id` or `name` | Confirm an open review without training. |
| `correct` | Same as label | Replace a named identity, retract its derived reference and leave the gallery untrained for the new label. |
| `dismiss` | `evidence_id` | Remove a wrong name or dismiss an open review. Retract its derived reference and keep the event as rejected. |
| `add_reference` | `evidence_id` and the current `person_id` | Add one verified reference to the named person when both quality checks allow it. |
| `undo` | `undo_request_id` only | Reverse the most recent v2 action at this revision. Undoing a reference removes it. Restoring a label never retrains or deletes a created profile. |

A non-null preview `undo` carries the original `request_id`, `action` and
previous `review_state`, `person_id` and `person_name`. Undo remains possible
without a crop while the reviewed row and both identities still exist.
There is no redo. Deleting a profile erases linked review records. Deleting
a detection erases its reviews while its gallery photos remain independent.

After an interrupted POST, refresh first. To recover the result, submit
the identical request with its original ID from the same phone or dashboard.
The current receipt can be returned without inference. A changed request,
superseded decision, ambiguous subject, primary reference or contribution
without a reliable detection link can return 409. Resolve primary status
or inspect legacy gallery entries directly before retrying. A missing or
expired photo returns 410 when no undo is available. A storage outage can
interrupt an operation. Check state before taking any further action.

#### Repair after a correction or interruption

Each detection update increments its revision, including older writers,
automatic contributions, profile removal and rescan decisions. A row lock
or conditional update protects the final write. Legacy direct rescans
recheck the claimed revision before learning. Rebuild checks ownership
after inference. Keep one face-service process, as required for the
maintenance job registry and the gallery writer lock.

For every winning point, verify its ID, person and any supplied image ID
against PostgreSQL. Legacy points can resolve by point ID alone within
the person's gallery. Store the winning image IDs with the decision and
any automatic photo. Migration copies known dependencies from surviving
detections. The photo keeps those links after detection expiry.
Correcting a label or removing a reference withdraws dependent automatic
photos and clears affected automatic labels in the same transaction.
The service retries matching those decisions against remaining references
without learning or publishing. A newer human edit wins. Old decisions
without this provenance cannot be traced automatically. Original capture
outcomes and similarity scores remain historical.

PostgreSQL tracks cleanup before a reference write. Commit cancels that
cleanup alongside the reference insert. Removing a gallery row queues
cleanup in the deleting transaction. Snapshot purges check revisions and
remove only unshared files after committing. The service retries pending
cleanup and rechecks at startup and every 30 seconds. File and vector
deletions can succeed independently. Silent rechecks wait for pending
vector deletions so a stale runner-up cannot force a tie. A withdrawn or
uncommitted image ID cannot substantiate a match even if its vector
remains in Qdrant. Check `face_cleanup` and `face_rechecks` counts if
storage or inference remains unavailable. Rebuild can also remove older
orphan points.

## MQTT contract

| Topic | Direction | Payload |
|---|---|---|
| `haven/face/trigger/{camera}` | HA → face-rec | `{source, event_id, captured_at}`. The topic suffix supplies the camera. The bridge keeps the original ID as `source_event_id` text, including HA timestamps. Snapshot paths and result topics use the supplied UUID or a fresh UUID. |
| `haven/face/identified` | face-rec → world | `{event_id, detection_id, camera, person_id, person_name, confidence, quality_score, snapshot_path, captured_at}` |
| `haven/face/unknown` | face-rec → world | `{event_id, detection_id, camera, snapshot_path, quality_score, captured_at}` |
| `haven/face/no_face` | face-rec → world | `{event_id, detection_id, camera, snapshot_path, frames_processed, captured_at}` — activity without a usable subject or with ambiguous recognition. The scene is available for analysis. |
| `haven/face/status` | face-rec → world | `{camera, mode: "idle"\|"capturing"\|"matching", since}` (single global topic; not retained) |

`detection_id` on the result topics is the UUID of the inserted `face_detections` row. Downstream consumers (e.g. the agent's autonomy `sensor_events` normalizer) use it to synthesize the snapshot URL `{AGENT_INTERNAL_BASE_URL}/api/face/detections/{detection_id}/snapshot` for notification attachments.

`no_frames` outcomes (HA `camera_proxy` returned zero decoded frames — capture itself failed) are still intentionally not published; there's nothing to attach.

The optional [camera comparison](../../../services/camera/README.md#passive-legacy-comparison-and-rollback)
copies samples from this same MQTT burst for explicitly mapped inputs.
The face bridge remains responsible for capture, gallery policy, status and
results. The observer cannot submit a trigger, publish a face outcome or
delay the next capture waiting for an HTTP reply. The override is off by default.

The HA-side automation that fires the trigger is documented in [`docs/integrations/home-assistant.md` → Face recognition camera triggers](../../integrations/home-assistant.md#face-recognition-camera-triggers).

## HTTP API

All paths below are served on port 6006 directly. The [agent proxy](../../api-reference.md#face-recognition-agent-proxy) exposes the dashboard subset under `/api/face/*`.

### People

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/people` | List with `image_count` per person |
| `POST` | `/api/people` | Create — body `{name, access_level?, notes?}` |
| `GET` | `/api/people/{id}` | Detail with image gallery (primary first) |
| `GET` | `/api/people/{id}/gallery/v1` | Private [coverage and suggestions](#gallery-coverage-and-suggestions) |
| `PATCH` | `/api/people/{id}` | Partial update of `access_level` and/or `notes` |
| `DELETE` | `/api/people/{id}` | Cascade: face_images rows (FK), JPEG files, Qdrant points by payload filter. Detection rows survive with `person_id=NULL` |

### Person images

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/people/{id}/images` | Multipart upload with optional `is_primary` and `hat`. Requires one clear face or returns 422. |
| `POST` | `/api/people/{id}/enroll-from-camera` | Requires a single consistent subject across the HA burst or returns 422. Body `{camera, is_primary?, hat?}`. Skips detection history and MQTT. |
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
| `POST` | `/api/track-faces/measure` | Multipart `files` (up to 64 head regions of one tracked person). Finds the face in each region and returns its box, quality measurements, rejection `reason`, `usable` flag and a `score` from size, sharpness and frontal pose. Stores nothing. Used by the [camera worker](../../../services/camera/README.md#live-worker). |
| `POST` | `/api/track-faces/identify` | Multipart `files` (up to 5 kept regions) and `boxes` (JSON list of the measured face boxes). Embeds each face again, requires the views to agree, then matches them against the gallery. Returns `found`, `name`, `confidence`, `reason` and the `views` used. Stores nothing. |
| `POST` | `/api/track-faces/enrol` | Multipart `file` (one saved head region), `box` (JSON face box), `person_id` and optional `check_only`. Called after someone names a saved view on the dashboard Events tab. Small regions are placed on a 640 px canvas without enlarging, so the standard detector must find the same face again. It must pass the track quality gates and the enrolment quality floor. Stores the picture as a `camera_event` reference, primary only when the person had none. Refusals are `422` with the reason, an unknown person is `404`, a duplicate is `409`. `check_only` stores nothing and needs no person. These references do not approve automatic learning. |

### Detections

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/trigger?camera=<entity_id>` | Manually fire the pipeline for a camera (operator/debug) |
| `GET` | `/api/detections` | Supports `camera`, `person_id`, `since_seconds_ago`, `review_state`, `unknowns_only`, `visitors_only`, `limit` (1–200, default 20) |
| `POST` | `/api/detections/availability` | Internal lookup. Send 1–200 detection UUIDs as a JSON array. Returns a map from available IDs to review eligibility. Unavailable IDs are absent. |
| `GET` | `/api/detections/{id}/snapshot` | Streams the snapshot JPEG |
| `GET`, `POST` | `/api/detections/{id}/review/v2` | [Preview, label, correct, dismiss, add reference or undo](#versioned-detection-review). |
| `POST` | `/api/detections/{id}/confirm` | Supply exactly one of `{person_id}` or `{name}` (get or create). A lost or ambiguous subject returns 409. Check `embedding_contributed` separately from label success. |
| `POST` | `/api/detections/{id}/reject` | Marks `review_state='rejected'` so it leaves Needs review and remains in Face events |
| `GET` | `/api/detections/groups/v1` | [Grouped open reviews](#grouped-reviews) with up to 100 best views |
| `GET`, `POST` | `/api/detections/{id}/related/v1` | Preview suggestions, review selected appearances or undo |
| `POST` | `/api/detections/cleanup/v1`, `/api/detections/cleanup/v1/apply` | Preview ignored or all unlinked events. Only the dashboard can confirm deletion. |

### Cameras

| Method | Path | Notes |
|---|---|---|
| `GET` | `/api/cameras` | Discovery — queries HA `/api/states`, filters person sensors, joins the `cameras` registry table to surface `camera_entity`, `fov_type`, `native_resolution`, and `registered`. Falls back to deriving `camera.<base>_clear` for sensors not yet seeded into the registry. `camera_exists` flags naming-convention drift before the bridge fails on it |

### Admin / operator

| Method | Path | Notes |
|---|---|---|
| `POST` | `/api/admin/retention/sweep` | Triggers a single retention sweep right now and returns the result (rows examined, files unlinked, rows deleted) |
| `POST` | `/api/admin/rebuild-embeddings` | Returns `{job_id, status: "running"}`; [verified references](#saved-subject-and-gallery-rebuild) refresh their Qdrant points and quality scores. Skipped rows appear in `errors`. Cleans orphan points. A concurrent job returns 409. |
| `POST` | `/api/admin/rescan-unknowns/preview` | Preview all eligible reviews without changing detections or gallery references. |
| `GET` | `/api/admin/rescan-unknowns` | Read the latest rescan as `{job}`. The value is null before the first scan. |
| `POST` | `/api/admin/jobs/{job_id}/cancel` | Request cancellation. Poll for the final checkpoint. |
| `POST` | `/api/admin/jobs/{job_id}/resume` | Continue a stopped or failed rescan in the same mode. |
| `POST` | `/api/admin/jobs/{job_id}/apply` | Recheck the latest completed preview with matches in a new job. Confirm unchanged matches without training. |
| `POST` | `/api/admin/rescan-unknowns` | Legacy direct rescan. Writes confirmations and may improve the gallery unless `dry_run=true`. |
| `GET` | `/api/admin/jobs/{job_id}` | Poll a rescan or rebuild for status, phase, totals and error samples. |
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
| `panoramic_dual_lens` | Frame is split into two horizontally overlapping halves (5% beyond the midpoint on each side). Detection runs per tile; bboxes are translated back to full-frame coordinates and [checked for duplicates](#matching-one-subject) |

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

The sweep leaves gallery photos alone. [Gallery curation](#gallery-coverage-and-suggestions) manages automatic additions separately.

Operators can force a sweep via `POST /api/admin/retention/sweep` (useful right after lowering a threshold).

## Operational notes

- **Idle GPU footprint** is just the loaded model (~600 MB VRAM on the `FACE_RECOGNITION_GPU` card); active inference is <100 ms per frame.
- **Snapshots stay on the host** — nothing leaves the LAN.
- **Volume-mounted code**: edits under `services/face-recognition/app/` go live with `docker compose restart face-recognition`. `.env` changes still need `down && up -d`.
- **Cold start downloads the buffalo_l pack** (~280 MB) into `./volumes/insightface_models`; subsequent restarts skip the download.
- **Single instance.** Run one face-service process. Admission for rebuilds and rescans is serialized in memory. PostgreSQL retains the latest rescan across restarts. Rebuilds and older job history are process-local.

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

**Off by default.** With no profile a camera keeps score-based matching
and review. As of CAM-09a it cannot add automatic photos or suggestions.
Compare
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
disables automatic learning and suggestions for every camera.
No setting change rewrites historical review eligibility,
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
| `suggest_references` | False. Enable to propose review candidates without automatic enrollment. |
| `automatic_learning` | False. Enables [curated additions and quarantine](#gallery-coverage-and-suggestions) for live matches and legacy direct rescans in this mode. |

Each failed view has a specific reason such as `small_crop`,
`large_pose_angle`, `low_feature_contrast` or `below_quality_floor`.
If all views fail, history records the first failed check of the
highest-scoring rejected view. The middle frame remains the activity
snapshot. Later usable views within the burst can still win.

[Saved subjects](#saved-subject-and-gallery-rebuild) retain the camera ID
and FOV. Reassessment uses lighting measured on the stored JPEG.

## Troubleshooting

### `/health` shows `mqtt.connected: false`

Mosquitto isn't reachable. Check `docker compose ps mosquitto`. Set `FACE_REC_MQTT_ENABLED=false` in `.env` to run as HTTP-only (manual `/api/trigger` and the dashboard still work; HA triggers won't).

### Trigger fires but pipeline returns `no_frames`

HA's `camera_proxy` returned 0 frames. Check `HAOS_URL` / `HAOS_TOKEN` and that the camera entity is `camera.<base>_clear` (matches the discovery convention) or that the camera is registered in the `cameras` table with the snapshot entity HA actually exposes. `GET /api/cameras` will show whether the bridge can derive a camera from each person sensor.

### Identified events have `embedding_contributed: false` consistently

Check the improvement gates. On outdoor wide-angle cameras, `quality_score`
often falls below `FACE_REC_IMPROVEMENT_QUALITY_FLOOR` (default 0.65).
Check the [camera profile](#camera-quality-profiles), `automatic_learning` and the learning floor.

### Managing the review queue

Under **People → Face events** (`/people/detections`), the counts cover the
events shown after filtering and the subset eligible for review. No-face
events, uncertain identities, unavailable profiles and ignored events
remain in history. **Needs review** (`/people/unknowns`) requests up to
100 [unresolved subjects](#grouped-reviews) independently of the Face events filters. Older responses
without eligibility flags still support browsing.

Choose **Review face** to see the [selected crop](#versioned-detection-review)
before labeling or ignoring an unmatched face. In Face events, review a
named event to correct a wrong match or remove its name. These changes
can withdraw an existing reference and affect related matches. Learning
requires a separate **Add reference photo** confirmation on a named
event. The option appears only when the service allows it. Use **Undo
last review** to inspect and restore the prior state. For ignored events
or unavailable photos, **Check for undo** asks whether that is possible.
After a conflict or missing reply, refresh Face events before acting again.
Neither client automatically repeats a write.

**Rescan faces** starts a preview of open reviews across all cameras,
including rows outside the visible page. It leaves detections, gallery
photos and vectors untouched. **Apply matches** asks for confirmation
and starts a new job covering only the preview's proposed matches. It
runs recognition again, checks that the photo bytes and proposed person
still agree, and skips changed or closed reviews. It adds no references.
Neither action publishes historical events or alerts.

**Cancel rescan** stops before the next decision. An in-flight transaction
can finish. Confirmed matches remain in Face events. Return to Needs review
to check the latest job, including after a lost response. Resume keeps
the original job ID, mode, position and totals. A restart leaves unfinished
work stopped until explicitly resumed. **Starting a new scan replaces
the previous checkpoint.** A rebuild or another scan in progress returns
409 with the active job ID. Stale actions return 409 or 404.

At start the service assigns positions to one PostgreSQL snapshot of
open, unexpired candidates ordered by capture time and UUID, newest first.
It reads up to 200 positions after `cursor` through `high_water`, regardless
of matches or missing files. Later inserts wait for the next scan. The
claim checks the original row version, current eligibility and retention.
Every label and its checkpoint commit together. Preview stores a digest of
the proposed person, JPEG digest, re-detected box and framing. Run a
new preview after upgrading from CAM-03a. Earlier proposals will conflict.
Completed previews retain only proposals. A completed write clears its work list.

Poll `GET /api/admin/jobs/{job_id}` for `running`, `cancelled`, `error` or
`done`. The `cancelling` phase means a stop is pending. Use `totals.processed`
against `total` for progress. Applied proposals can have gaps in their
original positions. `examined` excludes unavailable photos. `matched` counts
proposals in a dry run and confirmations in a write. The other counters
are `no_match`, `skipped_missing_snapshot`, `conflicts`, `errors` and
`contributed`. `error_counts` groups failures by reason. The first 20
appear in `errors[]` without photo paths or raw exception text.

Existing callers of `POST /api/admin/rescan-unknowns` still confirm
matches that pass the same identity and separation checks directly. They
can also contribute references under the camera, original and remeasured
quality, improvement and gallery limits. A contribution failure can
accompany a saved match. Resume never replays that side effect.
The updated route accepts `?dry_run=true` or JSON `{"dry_run": true}`.
Use the separate preview path when versions may differ. Older services
can ignore unknown options and perform a write.

**Clean up activity** opens a separate [scope preview](#grouped-reviews).
Review the counts before confirming. Permanent deletion removes review
history, including the ability to undo those decisions.

### Grouped reviews

CAM-08d changes Needs review on the dashboard and personal phones. The
original activity list, single-event v2 review, legacy readers and rescan
still work per detection. No visit evidence enters the household gallery.

- `GET /api/detections/groups/v1?limit=100` groups eligible face-service
  snapshots by camera and trusted tracker key. A producer can supply
  `identity_key=(track_uuid, segment)` to `insert_face_detection` only
  with saved subject evidence. A named recognition resolves that segment.
  The existing burst writer has no track key. It combines only duplicate
  JPEGs with the same verified face box on the same camera. Pre-region
  photos stay separate and require fresh verification in Review face.
  MQTT IDs, time, proximity and visit membership cannot establish identity.
  Shadow capture and the read-only track matcher still create no reviews.
- Rank groups by newest observation, then pick the highest quality
  available photo, breaking ties by capture time and ID. Each row adds
  `revision`, opaque `group_revision`, available `appearances` and a
  nullable base64 `thumb_jpeg` up to 128 pixels per side. The thumbnail
  opens the saved scene. A single review affects only that detection.
- `GET /api/detections/{id}/related/v1?group_revision=…` compares up to
  16 open photos on that camera, prioritizing the segment and then nearby
  times. Require the [single subject](#matching-one-subject) check and
  direct agreement with the anchor above the configured match threshold.
  Return a random `token` and up to eight `items`, anchor first, with
  `id`, `camera`, `captured_at`, `revision`, `review_state`, `evidence_id`
  and base64 `crop_jpeg` up to 256 pixels per side. These are suggestions.
  No vector, crop or name is kept in the ticket.
- POST to the same path with `{token, items:[{id, command}]}`. Send
  [v2 commands](#versioned-detection-review) with distinct request IDs for
  the selected subset only. Use one existing profile for every `label`
  or use `dismiss` throughout. No enrollment, new names or references.
  Recheck photos, even excluded suggestions, group membership, revisions
  and any phone grant. All selected rows commit together. Verify the
  ordered v2 receipt array. Undo uses the same ticket, new request IDs,
  saved revisions and each `undo_request_id`. After expiry or a lost
  response inspect Face events for individual undo. Never retry automatically.
- `POST /api/detections/cleanup/v1` takes `scope` of `rejected` or
  `all_unknowns` plus optional exact `camera` (omit for all). Count
  unlinked `events`, including those outside the queue, `ignored`,
  `no_face` and distinct `snapshots` paths. Only nonempty dashboard
  previews return a token. Confirm with the same scope and token at
  `POST /api/detections/cleanup/v1/apply`. The dashboard requires typing
  `DELETE` for all unlinked events. Changed IDs or revisions invalidate
  the preview. Check `rows_deleted` and `files_unlinked`. Shared files
  remain and failed unlinks retry. The old unpreviewed bulk-delete
  endpoint has been retired. Update the face service before the agent.
- Each preview lasts at most 120 seconds in the face process. Each
  cache holds up to 128 previews. Restart, eviction or a conflict requires
  fresh review. No new notification or gallery learning occurs.

### Postgres + Qdrant drift suspected

`POST /api/admin/rebuild-embeddings`, then poll `GET /api/admin/jobs/{job_id}`. The orphan check removes uncommitted point IDs even if their payload claims an active image. Inspect `errors[]` for skipped photos or remaining payload mismatches.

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
