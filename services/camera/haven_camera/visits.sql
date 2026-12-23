-- One capture supervisor. Restart fences old work even if epoch counters repeat.
CREATE TABLE IF NOT EXISTS camera_visit_streams (
    camera text PRIMARY KEY,
    run_id uuid NOT NULL,
    epoch bigint NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS camera_visits (
    id uuid PRIMARY KEY,
    camera text NOT NULL,
    run_id uuid NOT NULL,
    epoch bigint NOT NULL CHECK (epoch > 0),
    config_revision bigint NOT NULL REFERENCES camera_settings_revisions,
    revision bigint NOT NULL DEFAULT 0,
    state text NOT NULL CHECK (state IN ('active','settling','closed')),
    started_at timestamptz NOT NULL,
    last_at timestamptz NOT NULL CHECK (last_at >= started_at),
    end_reason text,
    previous_id uuid REFERENCES camera_visits,
    CHECK ((state = 'closed') = (end_reason IS NOT NULL))
);
-- A NULL origin means no pilot grant was recorded at creation.
ALTER TABLE camera_visits ADD COLUMN IF NOT EXISTS origin jsonb;
CREATE UNIQUE INDEX IF NOT EXISTS camera_live_visit ON camera_visits (camera)
    WHERE state <> 'closed';
CREATE INDEX IF NOT EXISTS camera_visit_history ON camera_visits (camera, started_at DESC);

-- One immutable recording revision per visit. Charge it as a clip, but
-- never attach its originals to a track or return them as member evidence.
-- History can disappear before the volume worker finishes an unlink.
CREATE TABLE IF NOT EXISTS camera_recordings (
    id uuid PRIMARY KEY REFERENCES camera_evidence ON DELETE CASCADE,
    visit_id uuid UNIQUE REFERENCES camera_visits ON DELETE SET NULL,
    visit_revision bigint NOT NULL CHECK (visit_revision > 0),
    review_at timestamptz NOT NULL,
    start_ms bigint NOT NULL,
    end_ms bigint CHECK (end_ms > start_ms),
    max_segments integer NOT NULL CHECK (max_segments BETWEEN 1 AND 256)
);

-- The single guarded consumer leaves its current item pending until commit.
-- A restart needs neither an expired lease nor a surviving reader session.
CREATE TABLE IF NOT EXISTS camera_recording_replays (
    id uuid PRIMARY KEY REFERENCES camera_recordings ON DELETE CASCADE,
    visit_id uuid UNIQUE NOT NULL REFERENCES camera_visits ON DELETE CASCADE,
    visit_revision bigint NOT NULL CHECK (visit_revision > 0),
    queued_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    retry_at timestamptz NOT NULL DEFAULT now(),
    failures integer NOT NULL DEFAULT 0 CHECK (failures >= 0),
    status text NOT NULL CHECK (status IN
        ('pending','complete','partial','failed','skipped','cancelled')),
    samples integer,
    missing_ms bigint
);
CREATE INDEX IF NOT EXISTS camera_replay_queue ON camera_recording_replays (queued_at)
    WHERE status='pending';

-- A member is one physical track in this visit, one signal, or one coverage gap.
-- Reassign the whole member, never an individual sighting or face.
CREATE TABLE IF NOT EXISTS camera_visit_members (
    id uuid PRIMARY KEY,
    visit_id uuid NOT NULL REFERENCES camera_visits,
    track_id uuid,
    state text,
    end_reason text,
    UNIQUE (visit_id, track_id),
    CHECK ((track_id IS NULL) = (state IS NULL))
);

-- Keep first-pass evidence under the same visit, mask and retention rules.
-- Current projections and grouping edits see only one version of each burst.
ALTER TABLE camera_visit_members ADD COLUMN IF NOT EXISTS superseded_revision bigint
    CHECK (superseded_revision IS NULL OR
        (superseded_revision > 0 AND track_id IS NOT NULL AND state='ended'));
CREATE OR REPLACE VIEW camera_current_members AS
    SELECT id, visit_id, track_id, state, end_reason
    FROM camera_visit_members WHERE superseded_revision IS NULL;

CREATE TABLE IF NOT EXISTS camera_observations (
    id uuid PRIMARY KEY,
    schema_version smallint NOT NULL DEFAULT 1,
    member_id uuid NOT NULL REFERENCES camera_visit_members,
    camera text NOT NULL,
    epoch bigint NOT NULL,
    source text NOT NULL,
    source_event_id text,
    observed_at timestamptz NOT NULL,
    received_at timestamptz NOT NULL,
    kind text NOT NULL CHECK (kind IN ('ha','sound','object','gap')),
    label text NOT NULL,
    score double precision CHECK (score BETWEEN 0 AND 1),
    producer jsonb NOT NULL,
    validity text NOT NULL CHECK (validity IN ('current','late','gap')),
    box double precision[],
    overlap double precision,
    sequence bigint,
    segment bigint,
    timing jsonb,
    CHECK (segment IS NULL OR (kind = 'object' AND label = 'person'))
);
ALTER TABLE camera_observations ADD COLUMN IF NOT EXISTS ha_state text
    CHECK (ha_state IS NULL OR (kind = 'ha' AND ha_state IN ('on','off','ring')));
ALTER TABLE camera_observations ADD COLUMN IF NOT EXISTS sound_group_id uuid
    CHECK (sound_group_id IS NULL OR kind = 'sound');
ALTER TABLE camera_observations ADD COLUMN IF NOT EXISTS spatial jsonb NOT NULL DEFAULT '[]'
    CHECK (jsonb_typeof(spatial) = 'array' AND (kind = 'object' OR spatial = '[]'::jsonb));
ALTER TABLE camera_observations ADD COLUMN IF NOT EXISTS animal_type text
    CHECK (animal_type IS NULL OR (kind='object' AND label='animal' AND animal_type IN
        ('bird','cat','dog','horse','sheep','cow','elephant','bear','zebra','giraffe')));
CREATE INDEX IF NOT EXISTS camera_recap ON camera_observations (camera,observed_at DESC,id);
CREATE UNIQUE INDEX IF NOT EXISTS camera_observation_event
    ON camera_observations (camera,source,source_event_id) WHERE source_event_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS camera_observation_fallback
    ON camera_observations (camera,source,epoch,label,observed_at) WHERE source_event_id IS NULL;
CREATE INDEX IF NOT EXISTS camera_member_history ON camera_observations (member_id,observed_at);

-- Deletion scope only, including after a split or merge. Earlier offline
-- replacements have no interval ID. Conservatively group those by writer run.
ALTER TABLE camera_visit_members ADD COLUMN IF NOT EXISTS replay_id uuid;
UPDATE camera_visit_members m SET replay_id=v.run_id FROM camera_visits v
    WHERE v.id=m.visit_id AND m.replay_id IS NULL AND (m.superseded_revision IS NOT NULL
        OR EXISTS (SELECT FROM camera_observations o WHERE o.member_id=m.id AND o.source='clear'));
CREATE INDEX IF NOT EXISTS camera_replay_members ON camera_visit_members (replay_id)
    WHERE replay_id IS NOT NULL;

-- One bounded series follows the member through grouping edits. Older
-- observations have no series. Never backfill a path from selected boxes.
CREATE TABLE IF NOT EXISTS camera_member_paths (
    member_id uuid PRIMARY KEY REFERENCES camera_visit_members ON DELETE CASCADE,
    anchor_id uuid NOT NULL REFERENCES camera_observations ON DELETE CASCADE,
    mask_revision text NOT NULL,
    simplified boolean NOT NULL,
    points jsonb NOT NULL CHECK (jsonb_array_length(points) BETWEEN 1 AND 128
        AND octet_length(points::text) <= 32768)
);
CREATE INDEX IF NOT EXISTS camera_path_anchor ON camera_member_paths (anchor_id);

-- One series per measured Clear path. No copied identity or image. A
-- withdrawal of either the private recording or path removes the series.
CREATE TABLE IF NOT EXISTS camera_recording_boxes (
    member_id uuid PRIMARY KEY REFERENCES camera_member_paths ON DELETE CASCADE,
    recording_id uuid NOT NULL REFERENCES camera_recording_replays ON DELETE CASCADE,
    revision bigint NOT NULL CHECK (revision > 0),
    label text NOT NULL CHECK (label IN ('person','animal','vehicle')),
    samples jsonb NOT NULL CHECK (jsonb_array_length(samples) BETWEEN 1 AND 8192
        AND octet_length(samples::text) <= 2097152)
);
CREATE INDEX IF NOT EXISTS camera_recording_series ON camera_recording_boxes (recording_id);

CREATE TABLE IF NOT EXISTS camera_visit_faces (
    id uuid PRIMARY KEY,
    observation_id uuid NOT NULL UNIQUE REFERENCES camera_observations,
    model_revision text NOT NULL,
    gallery_revision text NOT NULL,
    main_timing jsonb NOT NULL,
    crop integer[],
    result jsonb NOT NULL
);

-- Index configured crossings on the shared supervisor clock. The observation
-- owns the facts and follows its member through local splits and merges.
CREATE TABLE IF NOT EXISTS camera_route_passages (
    observation_id uuid NOT NULL REFERENCES camera_observations,
    route_id text NOT NULL,
    session_id uuid NOT NULL,
    config_revision bigint NOT NULL REFERENCES camera_settings_revisions,
    departure boolean NOT NULL,
    label text NOT NULL,
    at_ms bigint NOT NULL,
    uncertainty_ms integer CHECK (uncertainty_ms >= 0),
    peer_min_ms bigint NOT NULL,
    peer_max_ms bigint NOT NULL CHECK (peer_max_ms > peer_min_ms),
    PRIMARY KEY (observation_id, route_id)
);
CREATE INDEX IF NOT EXISTS camera_route_neighbors ON camera_route_passages
    (session_id, config_revision, route_id, departure, label, at_ms);

-- Keep an explicit dismissal across re-reads, restarts and regrouping.
CREATE TABLE IF NOT EXISTS camera_link_edits (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    departure_id uuid NOT NULL REFERENCES camera_observations,
    arrival_id uuid NOT NULL REFERENCES camera_observations,
    enabled boolean NOT NULL,
    edited_at timestamptz NOT NULL,
    CHECK (departure_id <> arrival_id)
);
CREATE INDEX IF NOT EXISTS camera_link_pair ON camera_link_edits
    (departure_id, arrival_id, position DESC);

-- Membership edits are explicit and reversible. Both sides get a revision.
CREATE TABLE IF NOT EXISTS camera_visit_moves (
    position bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    member_id uuid NOT NULL REFERENCES camera_visit_members,
    from_id uuid NOT NULL REFERENCES camera_visits,
    to_id uuid NOT NULL REFERENCES camera_visits,
    moved_at timestamptz NOT NULL,
    CHECK (from_id <> to_id)
);
CREATE INDEX IF NOT EXISTS camera_moves_from ON camera_visit_moves (from_id,position);
CREATE INDEX IF NOT EXISTS camera_moves_to ON camera_visit_moves (to_id,position);

-- Lock this counter only when emitting. Unlike a serial sequence, its values
-- appear in commit order, so catch-up cannot skip an uncommitted revision.
CREATE TABLE IF NOT EXISTS camera_visit_cursor (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    position bigint NOT NULL DEFAULT 0
);
INSERT INTO camera_visit_cursor DEFAULT VALUES ON CONFLICT DO NOTHING;

CREATE TABLE IF NOT EXISTS camera_visit_outbox (
    position bigint PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE,
    visit_id uuid NOT NULL REFERENCES camera_visits,
    revision bigint NOT NULL CHECK (revision > 0),
    change text NOT NULL,
    observed_at timestamptz NOT NULL,
    expires_at timestamptz NOT NULL,
    status text NOT NULL CHECK (status IN ('pending','sent','expired','superseded','history')),
    attempts integer NOT NULL DEFAULT 0,
    retry_at timestamptz,
    claim uuid,
    UNIQUE (visit_id, revision)
);
CREATE INDEX IF NOT EXISTS camera_pending_notice ON camera_visit_outbox (position)
    WHERE status = 'pending';
CREATE INDEX IF NOT EXISTS camera_visit_evidence_owners ON camera_evidence USING gin (owners);

-- A retained visit keeps its first and current event even outside the
-- catch-up window. Neither is a valid change cursor below this boundary.
ALTER TABLE camera_visit_cursor ADD COLUMN IF NOT EXISTS discarded_through bigint
    NOT NULL DEFAULT 0 CHECK (discarded_through BETWEEN 0 AND position);
-- A pause deletes the writer row. The ingestion fence must outlive it.
CREATE TABLE IF NOT EXISTS camera_visit_erased (
    camera text PRIMARY KEY,
    erased_through timestamptz NOT NULL
);
ALTER TABLE camera_route_passages ADD COLUMN IF NOT EXISTS incomplete boolean
    NOT NULL DEFAULT false;
CREATE INDEX IF NOT EXISTS camera_visit_expiry ON camera_visits (camera,last_at DESC,id)
    WHERE state='closed';
CREATE INDEX IF NOT EXISTS camera_continuations ON camera_visits (previous_id);
CREATE INDEX IF NOT EXISTS camera_arrival_edits ON camera_link_edits (arrival_id);
CREATE INDEX IF NOT EXISTS camera_moved_members ON camera_visit_moves (member_id);

-- Keep matcher scores intact. Owner decisions are history, never gallery inputs.
CREATE TABLE IF NOT EXISTS camera_visit_reviews (
    decision_id uuid NOT NULL REFERENCES camera_visit_faces ON DELETE CASCADE,
    revision bigint NOT NULL CHECK (revision > 0),
    request_id uuid NOT NULL UNIQUE,
    request_hash bytea NOT NULL,
    action text NOT NULL CHECK (action IN ('label','correct','dismiss')),
    person_id uuid,
    reviewed_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (decision_id,revision)
);
CREATE INDEX IF NOT EXISTS camera_review_track ON camera_visit_members (track_id);
CREATE TABLE IF NOT EXISTS camera_erased_profiles (
    fingerprint bytea PRIMARY KEY CHECK (octet_length(fingerprint)=32)
);

CREATE OR REPLACE VIEW camera_reviewed_faces AS
    SELECT f.id,f.observation_id,f.model_revision,f.gallery_revision,f.main_timing,f.crop,
           coalesce(r.revision,0) AS review_revision,
           CASE WHEN r.action IS NULL THEN f.result
                WHEN r.person_id IS NULL THEN jsonb_build_object('outcome','uncertain','reason','dismissed')
                ELSE jsonb_build_object('outcome','identified','person_id',r.person_id,
                                        'reason','owner_label','quality',f.result->'quality')
           END AS result
    FROM camera_visit_faces f LEFT JOIN LATERAL (
        SELECT revision,action,person_id FROM camera_visit_reviews
        WHERE decision_id=f.id ORDER BY revision DESC LIMIT 1
    ) r ON true;
