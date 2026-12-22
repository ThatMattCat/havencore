-- Each private media directory belongs to exactly one catalog.
ALTER TABLE camera_settings_state
    ADD COLUMN IF NOT EXISTS media_volume uuid NOT NULL DEFAULT gen_random_uuid(),
    ADD COLUMN IF NOT EXISTS media_inventory text;

CREATE TABLE IF NOT EXISTS camera_evidence (
    id uuid PRIMARY KEY,
    parent_id uuid REFERENCES camera_evidence ON DELETE CASCADE,
    camera text NOT NULL,
    kind text NOT NULL CHECK (kind IN ('unidentified', 'known', 'thumbnail', 'clip')),
    revision bigint NOT NULL REFERENCES camera_settings_revisions,
    mask_revision text NOT NULL,
    epoch bigint NOT NULL,
    start_at timestamptz NOT NULL,
    end_at timestamptz NOT NULL CHECK (end_at >= start_at),
    track_id uuid,
    crop integer[],
    owners uuid[] NOT NULL,
    size_bytes bigint NOT NULL CHECK (size_bytes > 0),
    digest bytea NOT NULL CHECK (octet_length(digest) = 32),
    expires_at timestamptz NOT NULL,
    blocked boolean NOT NULL DEFAULT false,
    state text NOT NULL CHECK (state IN ('writing', 'ready', 'deleting')),
    CHECK ((parent_id IS NOT NULL) = (kind = 'thumbnail')),
    CHECK (cardinality(owners) BETWEEN 1 AND 64 OR state = 'deleting')
);
CREATE INDEX IF NOT EXISTS camera_evidence_expiry ON camera_evidence (expires_at);
CREATE INDEX IF NOT EXISTS camera_evidence_camera ON camera_evidence (camera, kind);
CREATE INDEX IF NOT EXISTS camera_evidence_parent ON camera_evidence (parent_id);

-- Back up separately for replay over an older restore. No labels or file paths.
CREATE TABLE IF NOT EXISTS camera_evidence_erased (
    scope text NOT NULL CHECK (scope IN ('owner', 'evidence')),
    id uuid NOT NULL,
    erased_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    PRIMARY KEY (scope, id)
);
