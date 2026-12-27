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

-- Face recognition: identities and enrolled images.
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

-- NULL subject marks a legacy image. conditions is the measured view.
CREATE TABLE IF NOT EXISTS face_images (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    person_id UUID NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    path TEXT NOT NULL,
    qdrant_point_id UUID NOT NULL,
    is_primary BOOLEAN DEFAULT false,
    source TEXT NOT NULL,
    quality_score REAL,
    created_at TIMESTAMPTZ DEFAULT now(),
    subject JSONB,
    conditions JSONB
);
CREATE INDEX IF NOT EXISTS idx_face_images_person ON face_images(person_id);
CREATE INDEX IF NOT EXISTS idx_face_images_point ON face_images(qdrant_point_id);

-- A staged addition leaves this record behind on rollback or crash.
-- Deletions enqueue the same cleanup in the transaction removing the row.
CREATE TABLE IF NOT EXISTS face_cleanup (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    path TEXT NOT NULL,
    point_id UUID UNIQUE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_face_images_path ON face_images(path);

CREATE OR REPLACE FUNCTION queue_face_cleanup() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    INSERT INTO face_cleanup(path, point_id) VALUES (OLD.path, OLD.qdrant_point_id)
        ON CONFLICT (point_id) DO NOTHING;
    RETURN OLD;
END $$;
CREATE OR REPLACE TRIGGER cleanup_face_image AFTER DELETE ON face_images
    FOR EACH ROW EXECUTE FUNCTION queue_face_cleanup();

-- Per-camera FOV metadata. Camera enrollment reads `fov_type` to decide
-- whether to tile a frame before InsightFace (panoramic_dual_lens cameras get
-- split into two horizontally overlapping halves).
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