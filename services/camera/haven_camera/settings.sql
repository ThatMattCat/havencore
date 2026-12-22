CREATE TABLE IF NOT EXISTS camera_settings_revisions (
    revision bigint PRIMARY KEY CHECK (revision > 0),
    created_at timestamptz NOT NULL DEFAULT now(),
    name text NOT NULL,
    document jsonb NOT NULL CHECK (jsonb_typeof(document) = 'object'),
    restored_from bigint REFERENCES camera_settings_revisions CHECK (restored_from < revision)
);

CREATE OR REPLACE FUNCTION camera_settings_immutable() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Camera settings revisions are immutable';
END;
$$;

CREATE OR REPLACE TRIGGER camera_settings_immutable
    BEFORE UPDATE OR DELETE OR TRUNCATE ON camera_settings_revisions
    FOR EACH STATEMENT EXECUTE FUNCTION camera_settings_immutable();

CREATE TABLE IF NOT EXISTS camera_settings_state (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    active bigint REFERENCES camera_settings_revisions,
    known_good bigint REFERENCES camera_settings_revisions,
    CHECK (known_good IS NULL OR (active IS NOT NULL AND known_good <= active))
);

INSERT INTO camera_settings_state DEFAULT VALUES ON CONFLICT DO NOTHING;

-- Only dashboard publications can inherit the operator-approved seed across restarts.
ALTER TABLE camera_settings_state ADD COLUMN IF NOT EXISTS setup_base bigint
    REFERENCES camera_settings_revisions;
