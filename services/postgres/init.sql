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