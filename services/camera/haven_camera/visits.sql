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
CREATE UNIQUE INDEX IF NOT EXISTS camera_live_visit ON camera_visits (camera)
    WHERE state <> 'closed';
CREATE INDEX IF NOT EXISTS camera_visit_history ON camera_visits (camera, started_at DESC);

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
CREATE UNIQUE INDEX IF NOT EXISTS camera_observation_event
    ON camera_observations (camera,source,source_event_id) WHERE source_event_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS camera_observation_fallback
    ON camera_observations (camera,source,epoch,label,observed_at) WHERE source_event_id IS NULL;
CREATE INDEX IF NOT EXISTS camera_member_history ON camera_observations (member_id,observed_at);

CREATE TABLE IF NOT EXISTS camera_visit_faces (
    id uuid PRIMARY KEY,
    observation_id uuid NOT NULL UNIQUE REFERENCES camera_observations,
    model_revision text NOT NULL,
    gallery_revision text NOT NULL,
    main_timing jsonb NOT NULL,
    crop integer[],
    result jsonb NOT NULL
);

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
