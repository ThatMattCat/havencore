# Camera & Sensor Events

Generic, multi-source proactive notifications for camera/sensor events. Built
on top of the autonomy engine — no new handler kind, no new dispatcher.
Vehicles, motion, doorbell rings, presence and license-plate reads plug in
by publishing on the same topic schema. Nothing in HavenCore publishes on
these topics by default.

[Personal phone camera grants](../../../companion-pairing.md#camera-and-people-access-hc-16)
separate current snapshots from household profiles.
[Kiosk alerts](../../../companion-pairing.md#household-alerts-hc-24) poll
owner-selected HA automation events and allow a temporary view of one
authorized camera. They run independently of the MQTT pipeline below.

The always-on [camera worker](../../camera/README.md) records and analyses
camera events, including who was recognised. It publishes nothing on these
topics, and [camera notifications](../../../api-reference.md#camera-notifications)
follow its events without this pipeline.

## Topic contract

Every camera/sensor source that wants its events triaged by autonomy
publishes on:

```
haven/<domain>/<kind>
```

| Field | Allowed values | Notes |
|-------|----------------|-------|
| `domain` | `vehicle`, `motion`, `doorbell`, `presence` | Vocabulary is bounded — see `sensor_events.ALLOWED_DOMAINS`. |
| `kind`   | domain-specific (`identified`, `detected`, `rang`, …) | Free-form; flows through to the LLM as-is. |

Only two levels are read. A deeper topic such as
`haven/vehicle/trigger/<camera>` is ignored by the normalizer.

### Required + recommended payload fields

The normalizer is forgiving: missing fields downgrade gracefully rather than
dropping the event. Recommended payload shape, per domain:

**Vehicle** (when LPR / Frigate ALPR is added):
```json
{
  "event_id": "uuid",
  "camera": "camera.driveway",
  "plate": "ABC123",
  "plate_known": true,
  "make_model": "Honda Civic gray",
  "captured_at": "..."
}
```

**Motion / doorbell**:
```json
{
  "event_id": "uuid",
  "camera": "camera.front_duo_3_clear",
  "snapshot_url": "http://...",
  "captured_at": "..."
}
```

`snapshot_url` is optional. It must be reachable from the agent and the
notifier, and it feeds the scene description and the attached picture.

## How an event flows

```
publisher  ──►  mosquitto  ──►  agent autonomy/mqtt_listener
                                        │
                                        ▼
                                sensor_events.normalize()
                                        │
                                        ▼
                          { source, topic, payload, sensor_event:{
                              domain, kind, zone, zone_label,
                              subject, snapshot_url, captured_at, raw }}
                                        │
                                        ▼
                          engine.trigger_event() → trigger_match
                                        │
                                        ▼
                            watch_llm handler (per matched item)
                                        │
                                        ▼
                          gather: HA entities + L2/L3 memory (search_memories)
                                  + ha_get_presence
                                  + query_multimodal_api (scene description
                                    of the event's snapshot_url)
                                        │
                                        ▼
                            LLM judgment (JSON)
                                        │
                                        ▼
                  cooldown / severity / channel rails
                                        │
                                        ▼
              SignalNotifier | HAPushNotifier | SpeakerNotifier
```

L4 promoted facts reach the triage LLM separately — injected into the system
prompt via `build_l4_block`, not through the gather's `search_memories` call
(which returns L2/L3 hits only).

The normalizer sits in `services/agent/selene_agent/autonomy/sensor_events.py`.
It maps the raw camera entity_id (e.g. `camera.front_duo_3_clear`) to a
generic *zone* (e.g. `front_door`) using the `camera_zones` Postgres table —
the LLM downstream reasons about zones, not entity_ids, so the same logic
generalizes across deployments. Every domain uses the same passthrough
normalizer: it keeps the payload in `raw`, fills `event_id`, `camera_entity`,
`captured_at` and the zone, and leaves `subject` and `snapshot_url` empty.

## Configuring zones

Two ways:

1. **Dashboard** (recommended). Open **Cameras → Settings → Stills and locations**
   and select **Set location** or the existing location. Saves go
   straight to the `camera_zones` table. The autonomy engine refreshes its
   in-memory zone cache via `LISTEN/NOTIFY` so changes apply immediately —
   no agent restart needed.

2. **Direct SQL**:
   ```sql
   INSERT INTO camera_zones (camera_entity, zone, zone_label)
   VALUES ('camera.front_duo_3_clear', 'front_door', 'Front Door');
   ```

Common zone slugs: `front_door`, `backyard`, `driveway`, `side_yard`,
`garage`. Pick whatever vocabulary fits your home — the LLM is told to
reason about the *role* of a zone, not match a fixed list.

## Watch_llm handler — extended schema

The `watch_llm` handler that triages camera events accepts a few extra
config flags:

```jsonc
{
  "subject": "camera event triage prompt context",
  "gather": {
    "entities": [],                  // optional HA entities to pull history for
    "memories_k": 3,                 // L2/L3 memory hits
    "presence": true,                // adds ha_get_presence to the gather
    "scene_description": true,       // run the vision LLM on the trigger snapshot
    "scene_description_prompt": ""   // optional override of the default prompt
  },
  "notify": { "channel": "signal" },  // default channel; LLM may override
  "severity_floor": "low",
  "cooldown_min": 10,
  "attach_snapshot": true             // forward the event's snapshot_url
                                      // to the notifier (signal-only)
}
```

The LLM JSON output is also extended:

```json
{
  "unusual": true,
  "severity": "med",
  "summary": "...",
  "signature": "...",
  "evidence": ["...", "..."],
  "channel": "signal | ha_push | speaker | silent",
  "urgency": "info | warn | alert"
}
```

`channel` and `urgency` are optional; when omitted the agenda item's
configured `notify.channel` is used. **Safety rails** still apply on top of
the LLM's choice:

- `silent` collapses to `unusual=false` (no notification, no cooldown row).
- `speaker` is downgraded to `signal` if `ha_get_presence` shows nobody is
  home — there's no point speaking to an empty house.
- Quiet hours are evaluated *before* the handler runs, so a `speaker` choice
  during quiet hours never reaches the speaker; the run is deferred or
  dropped per the agenda item's `quiet_hours.policy`.
- The dedup `signature` for cooldown is **derived from the normalized
  `sensor_event`** (`{domain}:{kind}:{zone}:{subject_identity_or_type}`)
  rather than the LLM's `signature` field — so repeat events of the
  same kind in the same zone reliably hash to the same key regardless of
  how the LLM phrases its output. An event without a subject uses
  `unknown` as the last part. The LLM-emitted `signature` is preserved
  on the run as `signature_raw` for observability and is the fallback when
  the trigger has no `sensor_event` (generic webhooks).

## Vision-AI scene description

When `gather.scene_description: true` is set, `_gather()` extracts a snapshot
URL from the trigger event and calls `query_multimodal_api` against it. The
vision LLM's reply lands in the LLM's user prompt as a `## scene_description`
block alongside `presence` and the rest — so the triage
LLM sees a sentence like *"a person in a maroon shirt holding a small dark
dog on a grassy lawn"* instead of just `domain='motion' zone='backyard'`.

Snapshot URL resolution order (first hit wins):

1. `event.sensor_event.snapshot_url` — set only by a dedicated normalizer.
2. `event.payload.snapshot_url` — the publisher's own field.

If neither is present, the gather step silently skips — the LLM still
runs, just without a scene description.

The default prompt (`watch_llm._DEFAULT_SCENE_PROMPT`) is intentionally
generic ("describe what's visible, note people, animals, vehicles, packages,
unusual things"). An item can override it with
`gather.scene_description_prompt`, for example to bias the description
toward *resident vs. pet vs. delivery driver vs. wildlife*.

The vision call is wrapped in `_safe_tool` — a vision-LLM failure (model
unreachable, snapshot 404) won't block the triage. The state block falls
back to "tool failed: …" and the LLM still gets to judge on the rest of
the gather.

## Default seeded items

The agent seeds one `watch_llm` agenda item at first startup
(`autonomy/seeds/camera_events.py`):

| name | enabled | trigger topic | notes |
|------|---------|---------------|-------|
| `vehicle_event_triage`   | ❌ | `haven/vehicle/+`      | Off by default; flip on once an LPR / vehicle source publishes. |

It is `created_by='system_camera'`. Seeding only inserts a listed row that
is missing. It never updates or deletes a row, so dashboard tweaks survive
restarts and a `system_camera` row whose name is not in the list stays
until you delete it on the Autonomy page.

## Adding a new sensor source

1. Decide on a `<domain>/<kind>` (avoid colliding with the existing
   vocabulary above; if `domain` isn't in `ALLOWED_DOMAINS`, normalization
   is skipped and the event flows through with the legacy raw shape).
2. Publish a JSON payload that includes a `camera` field (so zone mapping
   works) and `captured_at` ISO timestamp. Include a domain-specific subject
   block where applicable.
3. Optionally add a dedicated normalizer in `sensor_events.py` to put the
   subject info into a `subject:{type, identity, confidence, quality}`
   block — that lets the LLM reason about it without parsing the raw
   payload.
4. Either enable the matching seeded `watch_llm` item, or POST a new agenda
   item via `/api/autonomy/items` with `trigger_spec.match.topic` set to
   your topic pattern.

## Worked examples

### Doorbell with a stranger at the front door

1. A publisher sends `haven/doorbell/rang` with
   `camera="camera.front_duo_3_clear"` and a `snapshot_url`.
2. Normalizer maps the camera → zone `front_door`.
3. A `watch_llm` item on `haven/doorbell/+` matches; gather pulls presence
   + 3 memories + the vision LLM's scene description of the snapshot
   ("a man in a hooded jacket carrying a clipboard at the front porch").
4. LLM sees: zone is front_door, presence shows resident is home, scene
   looks like a delivery courier → returns `{unusual: true, severity: med,
   channel: speaker, urgency: alert, summary: "Unknown person at front door"}`.
5. Engine cooldown + severity floor passes; `SpeakerNotifier` synthesizes
   "Selene: front door. Unknown person at front door." through the default
   speaker.

### Resident in the backyard (the cat-walking case)

1. A publisher sends `haven/motion/detected` for the backyard camera with
   a `snapshot_url`. Zone `backyard`.
2. Gather sees: presence has resident `home`, and the
   vision LLM's scene description reads "a person in a maroon shirt holding
   a small dark dog on a grassy lawn near a wicker patio set."
3. L4 memory contains "Resident walks the cat in the backyard most
   evenings, often at unusual angles" (you wrote this once, now it
   propagates into every autonomy turn).
4. LLM returns `{unusual: false, channel: silent, summary: ""}`. No
   notification fires; one nominal row in `autonomy_runs`.

If the same event hits with presence showing everyone away, the LLM should
flip `unusual=true` and pick `channel: signal`, so the alert reaches the
user's phone.
