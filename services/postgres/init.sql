-- Initialize HavenCore database schema
-- This script is automatically run when the PostgreSQL container starts

-- Create conversation_histories table
CREATE TABLE IF NOT EXISTS conversation_histories (
    id SERIAL PRIMARY KEY,
    session_id VARCHAR(255),
    conversation_data JSONB NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    metadata JSONB DEFAULT '{}'::jsonb
);

-- Create index on session_id for faster queries
CREATE INDEX IF NOT EXISTS idx_conversation_histories_session_id ON conversation_histories(session_id);

-- Create index on created_at for time-based queries
CREATE INDEX IF NOT EXISTS idx_conversation_histories_created_at ON conversation_histories(created_at);

-- Create index on metadata for flexible queries
CREATE INDEX IF NOT EXISTS idx_conversation_histories_metadata ON conversation_histories USING GIN(metadata);

-- Per-turn agent metrics (LLM + tool-call timings)
CREATE TABLE IF NOT EXISTS turn_metrics (
    id BIGSERIAL PRIMARY KEY,
    session_id TEXT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT CURRENT_TIMESTAMP,
    llm_ms INTEGER NOT NULL,
    tool_ms_total INTEGER NOT NULL,
    total_ms INTEGER NOT NULL,
    iterations INTEGER NOT NULL,
    tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
    device_name TEXT
);

CREATE INDEX IF NOT EXISTS idx_turn_metrics_created_at ON turn_metrics (created_at DESC);
CREATE INDEX IF NOT EXISTS idx_turn_metrics_session ON turn_metrics (session_id);

-- Face recognition: identities, enrolled images, and detection history.
-- The face-recognition service runs the same DDL as an idempotent migration
-- on startup, so existing deployments don't need a DB rebuild — both paths
-- must stay in sync.
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TABLE IF NOT EXISTS people (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    name TEXT NOT NULL UNIQUE,
    access_level TEXT NOT NULL DEFAULT 'unknown',
    notes TEXT,
    created_at TIMESTAMPTZ DEFAULT now(),
    updated_at TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS face_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id UUID NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    qdrant_point_id UUID NOT NULL,
    is_primary BOOLEAN DEFAULT false,
    source TEXT NOT NULL,
    quality_score REAL,
    created_at TIMESTAMPTZ DEFAULT now(),
    subject JSONB
);
CREATE INDEX IF NOT EXISTS idx_face_images_person ON face_images(person_id);
CREATE INDEX IF NOT EXISTS idx_face_images_point ON face_images(qdrant_point_id);

CREATE TABLE IF NOT EXISTS face_detections (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    event_id UUID NOT NULL,
    camera TEXT NOT NULL,
    captured_at TIMESTAMPTZ DEFAULT now(),
    person_id UUID REFERENCES people(id) ON DELETE SET NULL,
    confidence REAL,
    quality_score REAL,
    snapshot_path TEXT NOT NULL,
    review_state TEXT NOT NULL DEFAULT 'auto',
    embedding_contributed BOOLEAN DEFAULT false,
    -- InsightFace genderage outputs (read-only display; not used in matching).
    age SMALLINT,
    sex CHAR(1),
    source_event_id TEXT,
    outcome TEXT NOT NULL DEFAULT 'uncertain'
        CHECK (outcome IN ('identified', 'unknown', 'no_face', 'uncertain')),
    quality_reason TEXT NOT NULL DEFAULT 'unrecorded',
    review_eligible BOOLEAN GENERATED ALWAYS AS (
        outcome = 'unknown' AND person_id IS NULL
        AND quality_reason IN ('passed_quality_floor', 'legacy_usable_face')
        AND review_state IN ('auto', 'pending') AND embedding_contributed IS FALSE
        AND quality_score IS NOT NULL AND quality_score > 0 AND quality_score <= 1
        AND (confidence IS NULL OR confidence BETWEEN -1 AND 1)
        AND btrim(snapshot_path) <> ''
    ) STORED NOT NULL,
    subject JSONB
);
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS detection_id UUID
    REFERENCES face_detections(id) ON DELETE SET NULL;
CREATE INDEX IF NOT EXISTS idx_face_images_detection ON face_images(detection_id);
CREATE INDEX IF NOT EXISTS idx_face_detections_captured ON face_detections(captured_at DESC);
CREATE INDEX IF NOT EXISTS idx_face_detections_unknown
    ON face_detections(review_state) WHERE person_id IS NULL;

-- Review revisions also cover older writers, rescans and FK actions.
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS revision BIGINT NOT NULL DEFAULT 0;
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS matched_images UUID[];
-- Optional trusted track UUID and uninterrupted segment. Never an MQTT event ID.
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS review_track TEXT;
CREATE INDEX IF NOT EXISTS idx_face_matches ON face_detections USING gin(matched_images);
CREATE OR REPLACE FUNCTION bump_face_revision() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    NEW.revision := OLD.revision + 1;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER face_revision BEFORE UPDATE ON face_detections
    FOR EACH ROW EXECUTE FUNCTION bump_face_revision();

-- Keep the measured view and automatic ancestry with the reference even
-- after retention removes the source detection. Never guess legacy views.
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS conditions JSONB;
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS basis_images UUID[];
UPDATE face_images i SET basis_images=d.matched_images FROM face_detections d
    WHERE i.source='detection_auto' AND i.basis_images IS NULL AND i.detection_id=d.id
      AND i.person_id=d.person_id AND d.matched_images IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_face_basis ON face_images USING gin(basis_images);

-- Suggestions only link to existing evidence. No second file or point.
CREATE TABLE IF NOT EXISTS face_suggestions (
    detection_id UUID PRIMARY KEY REFERENCES face_detections ON DELETE CASCADE,
    person_id UUID NOT NULL REFERENCES people ON DELETE CASCADE,
    revision BIGINT NOT NULL,
    conditions JSONB NOT NULL,
    quality_score REAL NOT NULL,
    similarity REAL NOT NULL,
    reason TEXT NOT NULL,
    expires_at TIMESTAMPTZ NOT NULL DEFAULT now() + interval '24 hours'
);
CREATE INDEX IF NOT EXISTS idx_face_suggestions_person ON face_suggestions(person_id);
CREATE OR REPLACE FUNCTION clear_face_suggestion() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    DELETE FROM face_suggestions WHERE detection_id=OLD.id;
    RETURN NEW;
END $$;
CREATE OR REPLACE TRIGGER invalidate_face_suggestion AFTER UPDATE ON face_detections
    FOR EACH ROW EXECUTE FUNCTION clear_face_suggestion();

-- Only the current revision may be undone or replayed. No copied names,
-- photos, paths or vectors. Erase history with either profile or the event.
CREATE TABLE IF NOT EXISTS face_reviews (
    request_id UUID PRIMARY KEY,
    detection_id UUID NOT NULL REFERENCES face_detections ON DELETE CASCADE,
    revision BIGINT NOT NULL,
    action TEXT NOT NULL,
    phone_id UUID,
    request_hash BYTEA NOT NULL,
    previous_state TEXT NOT NULL,
    previous_person UUID REFERENCES people ON DELETE CASCADE,
    review_state TEXT NOT NULL,
    person_id UUID REFERENCES people ON DELETE CASCADE,
    reference_id UUID,
    removed INTEGER NOT NULL,
    undo_request_id UUID,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (detection_id, revision)
);
CREATE TABLE IF NOT EXISTS face_rechecks (
    detection_id UUID PRIMARY KEY REFERENCES face_detections ON DELETE CASCADE,
    revision BIGINT NOT NULL,
    queued_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- A staged addition leaves this record behind on rollback or crash.
-- Retractions enqueue the same cleanup in the transaction removing the row.
CREATE TABLE IF NOT EXISTS face_cleanup (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    path TEXT NOT NULL,
    point_id UUID UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_face_images_path ON face_images(path);
CREATE INDEX IF NOT EXISTS idx_face_snapshot_path ON face_detections(snapshot_path);

CREATE OR REPLACE FUNCTION queue_face_cleanup() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO face_cleanup(path, point_id) VALUES (OLD.path, OLD.qdrant_point_id)
        ON CONFLICT (point_id) DO NOTHING;
    RETURN OLD;
END $$;
CREATE OR REPLACE TRIGGER cleanup_face_image AFTER DELETE ON face_images
    FOR EACH ROW EXECUTE FUNCTION queue_face_cleanup();

-- One resumable face-service scan. Keep only keys, row versions and
-- preview checks here. Never copy photos or embeddings into a job.
CREATE TABLE IF NOT EXISTS face_rescan (
    singleton BOOLEAN PRIMARY KEY DEFAULT true CHECK (singleton),
    job JSONB NOT NULL
);
CREATE TABLE IF NOT EXISTS face_rescan_items (
    position BIGINT PRIMARY KEY,
    detection_id UUID REFERENCES face_detections(id) ON DELETE SET NULL,
    detection_version TEXT NOT NULL,
    proposal_digest BYTEA
);
CREATE INDEX IF NOT EXISTS idx_face_rescan_detection ON face_rescan_items(detection_id);

-- Per-camera FOV metadata. Pipeline reads `fov_type` to decide whether to
-- tile a frame before InsightFace (panoramic_dual_lens cameras get split
-- into two horizontally overlapping halves).
CREATE TABLE IF NOT EXISTS cameras (
    entity_id     TEXT PRIMARY KEY,
    sensor_entity TEXT NOT NULL,
    fov_type      TEXT NOT NULL DEFAULT 'standard'
                  CHECK (fov_type IN ('standard', 'panoramic_dual_lens')),
    native_width  INTEGER,
    native_height INTEGER,
    notes         TEXT,
    created_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX IF NOT EXISTS idx_cameras_sensor ON cameras(sensor_entity);