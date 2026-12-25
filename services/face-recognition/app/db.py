"""Postgres access for the face-recognition service.

Owns an asyncpg pool and runs idempotent migrations on startup so existing
HavenCore deployments pick up the face tables without a DB rebuild. Fresh
deployments get the same schema via services/postgres/init.sql; both paths
must stay in sync.
"""

import asyncio
import logging
import os
from contextlib import nullcontext
from dataclasses import astuple, dataclass
from datetime import datetime
from typing import Any, Optional
from uuid import UUID

import asyncpg

import config
import snapshots


logger = logging.getLogger("face-recognition.db")


# gen_random_uuid() lives in pgcrypto. init.sql enables it too; we re-issue
# here so databases that predate the face tables get the extension.
MIGRATION_SQL = """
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
  created_at TIMESTAMPTZ DEFAULT now()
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
  -- InsightFace genderage submodel outputs. Surfaced read-only in the
  -- dashboard; not used in matching, gating, or autonomy. NULL when no
  -- face cleared QUALITY_FLOOR (the no_face outcome) since there's no
  -- face to estimate from.
  age SMALLINT,
  sex CHAR(1)
);
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS age SMALLINT;
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS sex CHAR(1);
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS source_event_id TEXT;

-- Add and classify in the same transaction. Never rescan history or infer
-- a different outcome after a review, deletion or threshold change.
DO $$
BEGIN
  IF EXISTS (SELECT FROM pg_attribute WHERE attrelid = 'face_detections'::regclass
             AND attname = 'outcome' AND NOT attisdropped) THEN
    RETURN;
  END IF;

  -- Older writers can still insert during rollback. Fail closed for review.
  ALTER TABLE face_detections
    ADD COLUMN outcome TEXT NOT NULL DEFAULT 'uncertain'
      CHECK (outcome IN ('identified', 'unknown', 'no_face', 'uncertain')),
    ADD COLUMN quality_reason TEXT NOT NULL DEFAULT 'unrecorded';

  -- ON DELETE SET NULL left no tombstone. Even a low score can belong to
  -- a deleted match because the original threshold wasn't recorded.
  -- The old event UUID might be local, so leave the source ID NULL.
  UPDATE face_detections
  SET outcome = CASE
        WHEN person_id IS NOT NULL AND (
          review_state = 'confirmed' OR
          (quality_score > 0 AND quality_score <= 1 AND confidence BETWEEN -1 AND 1)
        ) THEN 'identified'
        WHEN person_id IS NOT NULL OR review_state NOT IN ('auto', 'pending', 'rejected')
          OR embedding_contributed IS NOT FALSE OR confidence IS NOT NULL THEN 'uncertain'
        WHEN quality_score = 0 THEN 'no_face'
        WHEN quality_score > 0 AND quality_score <= 1 THEN 'unknown'
        ELSE 'uncertain'
      END,
      quality_reason = CASE
        WHEN quality_score = 0 AND confidence IS NULL AND person_id IS NULL
          AND review_state IN ('auto', 'pending', 'rejected')
          AND embedding_contributed IS FALSE THEN 'legacy_no_usable_face'
        WHEN quality_score > 0 AND quality_score <= 1 THEN 'legacy_usable_face'
        ELSE 'unrecorded'
      END;
END $$;

-- One predicate for the face service and paired SQL reader. This checks the
-- recorded evidence. The face service must also verify the file at use time.
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS review_eligible BOOLEAN
  GENERATED ALWAYS AS (
    outcome = 'unknown' AND person_id IS NULL
    AND quality_reason IN ('passed_quality_floor', 'legacy_usable_face')
    AND review_state IN ('auto', 'pending') AND embedding_contributed IS FALSE
    AND quality_score IS NOT NULL AND quality_score > 0 AND quality_score <= 1
    AND (confidence IS NULL OR confidence BETWEEN -1 AND 1)
    AND btrim(snapshot_path) <> ''
  ) STORED NOT NULL;
-- NULL for legacy rows and activity with no single subject. Never infer a
-- crop from mutable camera settings during migration.
ALTER TABLE face_detections ADD COLUMN IF NOT EXISTS subject JSONB;
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS subject JSONB;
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

-- Per-camera FOV metadata. The pipeline reads `fov_type` to decide whether
-- to tile a frame before InsightFace (panoramic_dual_lens cameras get split
-- into two horizontally overlapping halves so each ~half-FOV gets the full
-- detector budget). entity_id is the HA snapshot entity (the high-res
-- `_clear` profile for Reolink); sensor_entity is the matching person
-- binary_sensor that fires the trigger.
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
"""


# Seed cameras the operator confirmed in the design pass — only inserted if
# the cameras table is empty, so re-running the migration on a populated
# deployment is a no-op. The three current cameras are all Reolink dual-lens
# stitched panoramas; the front Duo 3 has confirmed 7680x2160 native, the
# backyard pair's exact resolution can be filled in later (NULL preserves
# "panoramic" semantics regardless).
CAMERA_SEED_SQL = """
INSERT INTO cameras (entity_id, sensor_entity, fov_type, native_width, native_height, notes)
SELECT * FROM (VALUES
  ('camera.front_duo_3_clear',       'binary_sensor.front_duo_3_person',       'panoramic_dual_lens', 7680, 2160, 'Reolink Duo 3, dual-lens stitched'),
  ('camera.backyard_left_cam_clear', 'binary_sensor.backyard_left_cam_person', 'panoramic_dual_lens', NULL, NULL, 'Reolink dual-lens stitched'),
  ('camera.backyard_right_camera_clear', 'binary_sensor.backyard_right_camera_person', 'panoramic_dual_lens', NULL, NULL, 'Reolink dual-lens stitched')
) AS seed(entity_id, sensor_entity, fov_type, native_width, native_height, notes)
WHERE NOT EXISTS (SELECT 1 FROM cameras);
"""


# Both history and single-row review checks use the same projection.
_DETECTION_SELECT = """
    SELECT d.id, d.event_id, d.camera, d.captured_at,
           d.person_id, p.name AS person_name,
           d.confidence, d.quality_score, d.snapshot_path,
           d.review_state, d.embedding_contributed,
           d.age, d.sex, d.outcome, d.quality_reason, d.review_eligible, d.subject,
           d.revision, d.matched_images, d.xmin::text AS detection_version
    FROM face_detections d
    LEFT JOIN people p ON d.person_id = p.id
"""


@dataclass(frozen=True)
class History:
    """Filters on stored evidence, shared by history pages, counts and selections.

    The field order is the parameter order of `_HISTORY_WHERE`. Photo
    availability is checked per returned row and is never part of a filter.
    """

    camera: Optional[str] = None
    since_seconds_ago: Optional[int] = None
    person_id: Optional[UUID] = None
    review_state: Optional[str] = None
    linked: Optional[bool] = None
    outcome: Optional[str] = None
    captured_after: Optional[datetime] = None
    captured_before: Optional[datetime] = None
    min_quality: Optional[float] = None
    below_quality: Optional[float] = None


# Capture time and quality are half-open ranges, so adjacent ranges never
# share a row. Compare quality as REAL on both sides: a float8 bound would
# put a stored 0.4 below "at least 0.4".
_HISTORY_WHERE = """
    WHERE ($1::text IS NULL OR d.camera = $1)
      AND ($2::int IS NULL OR d.captured_at >= now() - make_interval(secs => $2))
      AND ($3::uuid IS NULL OR d.person_id = $3)
      AND ($4::text IS NULL OR d.review_state = $4)
      AND ($5::bool IS NULL OR (d.person_id IS NOT NULL) = $5)
      AND ($6::text IS NULL OR d.outcome = $6)
      AND ($7::timestamptz IS NULL OR d.captured_at >= $7)
      AND ($8::timestamptz IS NULL OR d.captured_at < $8)
      AND ($9::real IS NULL OR d.quality_score >= $9)
      AND ($10::real IS NULL OR d.quality_score < $10)
"""


class Database:
    def __init__(self) -> None:
        self.pool: Optional[asyncpg.Pool] = None
        self._config = {
            "host": os.getenv("POSTGRES_HOST", "postgres"),
            "port": int(os.getenv("POSTGRES_PORT", "5432")),
            "database": os.getenv("POSTGRES_DB", "havencore"),
            "user": os.getenv("POSTGRES_USER", "havencore"),
            "password": os.getenv("POSTGRES_PASSWORD", "havencore_password"),
        }

    async def initialize(self, max_retries: int = 10, retry_delay: int = 5) -> None:
        for attempt in range(1, max_retries + 1):
            try:
                self.pool = await asyncpg.create_pool(
                    **self._config,
                    min_size=1,
                    max_size=5,
                    command_timeout=30,
                )
                logger.info("asyncpg pool initialized (host=%s db=%s)",
                            self._config["host"], self._config["database"])
                return
            except Exception as e:
                logger.warning("Postgres connect attempt %d/%d failed: %s",
                               attempt, max_retries, e)
                if attempt == max_retries:
                    raise
                await asyncio.sleep(retry_delay)

    async def migrate(self) -> None:
        assert self.pool is not None, "call initialize() before migrate()"
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute(MIGRATION_SQL)
                await conn.execute(CAMERA_SEED_SQL)
        logger.info("Face-recognition migrations applied")

        # One-shot data migration: rewrite absolute face_images.path entries
        # to be relative-under-SNAPSHOT_DIR so postgres rows are container-
        # mount-agnostic. Idempotent — only matches paths with the prefix;
        # new writers use relative paths directly so re-running on a
        # fresh DB is a no-op.
        await self._normalize_face_image_paths()

        # One-shot data migration paired with the _fluent → _clear convention
        # switch. camera_zones is owned by the agent's autonomy module, but
        # both face-rec output (`face_detections.camera`) and autonomy zone
        # mapping have to agree on the entity_id, so the rename has to happen
        # before either service serves traffic against the new convention.
        # Idempotent and skipped silently if camera_zones doesn't exist yet
        # (fresh deployment where autonomy hasn't migrated).
        await self._rename_camera_zones_to_clear()

    async def _normalize_face_image_paths(self) -> None:
        """Strip the SNAPSHOT_DIR prefix from face_images.path entries."""
        assert self.pool is not None
        snapshot_dir = config.SNAPSHOT_DIR.rstrip("/")
        prefix = f"{snapshot_dir}/"
        async with self.pool.acquire() as conn:
            updated = await conn.execute(
                """
                UPDATE face_images
                SET path = substring(path FROM length($1) + 1)
                WHERE path LIKE $1 || '%'
                """,
                prefix,
            )
        # asyncpg returns "UPDATE N" — extract N for the log line.
        try:
            n = int(updated.split()[-1])
        except (ValueError, IndexError):
            n = 0
        if n:
            logger.info("Normalized %d face_images.path entries to relative", n)

    async def _rename_camera_zones_to_clear(self) -> None:
        """Rename camera_zones rows from camera.<base>_fluent → camera.<base>_clear.

        Coupled to the rollout that introduced the cameras table + switched
        the HA snapshot entity convention. No-op if the table doesn't exist
        yet (autonomy hasn't migrated on this deployment) or if no rows
        match (already converged).
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            exists = await conn.fetchval(
                "SELECT to_regclass('public.camera_zones')"
            )
            if exists is None:
                return
            result = await conn.execute(
                r"""
                UPDATE camera_zones
                SET camera_entity = REPLACE(camera_entity, '_fluent', '_clear')
                WHERE camera_entity LIKE '%\_fluent' ESCAPE '\'
                """
            )
        try:
            n = int(result.split()[-1])
        except (ValueError, IndexError):
            n = 0
        if n:
            logger.info(
                "Renamed %d camera_zones rows from _fluent to _clear", n
            )

    async def health(self) -> bool:
        if self.pool is None:
            return False
        try:
            async with self.pool.acquire() as conn:
                await conn.fetchval("SELECT 1")
            return True
        except Exception as e:
            logger.warning("Postgres health check failed: %s", e)
            return False

    async def close(self) -> None:
        if self.pool is not None:
            await self.pool.close()
            self.pool = None
            logger.info("asyncpg pool closed")

    # --- people CRUD ---------------------------------------------------

    async def create_person(
        self, name: str, access_level: str, notes: Optional[str]
    ) -> dict[str, Any]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO people (name, access_level, notes)
                VALUES ($1, $2, $3)
                RETURNING id, name, access_level, notes, created_at, updated_at
                """,
                name, access_level, notes,
            )
        return dict(row) | {"image_count": 0}

    async def list_people(self) -> list[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT p.id, p.name, p.access_level, p.notes,
                       p.created_at, p.updated_at,
                       COUNT(fi.id) AS image_count
                FROM people p
                LEFT JOIN face_images fi ON fi.person_id = p.id
                GROUP BY p.id
                ORDER BY p.created_at DESC
                """
            )
        return [dict(r) for r in rows]

    async def get_person(self, person_id: UUID) -> Optional[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT p.id, p.name, p.access_level, p.notes,
                       p.created_at, p.updated_at,
                       COUNT(fi.id) AS image_count
                FROM people p
                LEFT JOIN face_images fi ON fi.person_id = p.id
                WHERE p.id = $1
                GROUP BY p.id
                """,
                person_id,
            )
        return dict(row) if row else None

    async def list_face_images(self, person_id: UUID) -> list[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, path, is_primary, source, quality_score, created_at
                FROM face_images
                WHERE person_id = $1
                ORDER BY is_primary DESC, created_at DESC
                """,
                person_id,
            )
        return [dict(r) for r in rows]

    async def insert_face_image(
        self,
        face_image_id: UUID,
        person_id: UUID,
        path: str,
        qdrant_point_id: UUID,
        source: str,
        quality_score: Optional[float],
        is_primary: bool,
        subject: str,
        detection_id: Optional[UUID] = None,
        conn: Optional[asyncpg.Connection] = None,
        conditions: Optional[str] = None,
        basis_images=(),
    ) -> dict[str, Any]:
        """Insert one face_images row, optionally swapping primary in the same tx."""
        assert self.pool is not None
        async with (self.pool.acquire() if conn is None else nullcontext(conn)) as conn:
            async with conn.transaction():
                if is_primary:
                    await conn.execute(
                        "UPDATE face_images SET is_primary = false WHERE person_id = $1",
                        person_id,
                    )
                row = await conn.fetchrow(
                    """
                    INSERT INTO face_images
                        (id, person_id, path, qdrant_point_id, source,
                         quality_score, is_primary, subject, detection_id, conditions, basis_images)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    RETURNING id, path, is_primary, source, quality_score, created_at
                    """,
                    face_image_id, person_id, path, qdrant_point_id, source,
                    quality_score, is_primary, subject, detection_id, conditions, basis_images or None,
                )
        return dict(row)

    async def get_person_name(self, person_id: UUID) -> Optional[str]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            return await conn.fetchval(
                "SELECT name FROM people WHERE id = $1", person_id
            )

    async def delete_person(self, person_id: UUID) -> Optional[list[dict[str, Any]]]:
        """Delete a person; return their face_images rows for cleanup.

        Returns the (path, qdrant_point_id) of every face_image so the caller
        can unlink files and remove Qdrant points. Returns None if the person
        doesn't exist. The face_images rows themselves are removed by the FK
        cascade. Detection rows keep their snapshot but lose the foreign key
        (ON DELETE SET NULL on face_detections.person_id).
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                if not await conn.fetchval("SELECT id FROM people WHERE id=$1 FOR UPDATE", person_id):
                    return None
                images = await conn.fetch(
                    "SELECT path, qdrant_point_id FROM face_images WHERE person_id = $1",
                    person_id,
                )
                deleted = await conn.fetchval(
                    "DELETE FROM people WHERE id = $1 RETURNING id", person_id,
                )
        if deleted is None:
            return None
        return [dict(r) for r in images]

    async def get_face_image(
        self, person_id: UUID, face_image_id: UUID
    ) -> Optional[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, person_id, path, qdrant_point_id, is_primary,
                       source, quality_score, created_at
                FROM face_images
                WHERE id = $1 AND person_id = $2
                """,
                face_image_id, person_id,
            )
        return dict(row) if row else None

    async def get_face_image_by_id(
        self, face_image_id: UUID
    ) -> Optional[dict[str, Any]]:
        """Same as get_face_image but doesn't require knowing the person_id.

        Used by the bytes-streaming endpoint, which gets only an image id.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT id, person_id, path, qdrant_point_id, is_primary,
                       source, quality_score, created_at, subject
                FROM face_images
                WHERE id = $1
                """,
                face_image_id,
            )
        return dict(row) if row else None

    async def set_primary_face_image(
        self, person_id: UUID, face_image_id: UUID
    ) -> Optional[dict[str, Any]]:
        """Atomically swap the primary marker to `face_image_id`.

        Returns the new primary's row, or None if the image doesn't exist
        for this person.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            async with conn.transaction():
                exists = await conn.fetchval(
                    "SELECT 1 FROM face_images WHERE id = $1 AND person_id = $2",
                    face_image_id, person_id,
                )
                if not exists:
                    return None
                await conn.execute(
                    "UPDATE face_images SET is_primary = false WHERE person_id = $1",
                    person_id,
                )
                row = await conn.fetchrow(
                    """
                    UPDATE face_images SET is_primary = true
                    WHERE id = $1 AND person_id = $2
                    RETURNING id, path, is_primary, source, quality_score, created_at
                    """,
                    face_image_id, person_id,
                )
        return dict(row) if row else None

    async def update_person(
        self,
        person_id: UUID,
        access_level: Optional[str],
        notes: Optional[str],
    ) -> Optional[dict[str, Any]]:
        """Partial update. Returns None if person doesn't exist.

        COALESCE preserves existing column values for omitted fields. Caller
        should prevalidate `access_level` against ACCESS_LEVEL_PATTERN.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE people
                SET access_level = COALESCE($2, access_level),
                    notes = COALESCE($3, notes),
                    updated_at = now()
                WHERE id = $1
                RETURNING id, name, access_level, notes, created_at, updated_at
                """,
                person_id, access_level, notes,
            )
        if row is None:
            return None
        async with self.pool.acquire() as conn:
            count = int(await conn.fetchval(
                "SELECT COUNT(*) FROM face_images WHERE person_id = $1", person_id,
            ))
        return dict(row) | {"image_count": count}

    async def set_access_levels(self, person_ids: list[UUID], access_level: str) -> set[UUID]:
        """Set one access level on several profiles. Returns the profiles found."""
        assert self.pool is not None
        rows = await self.pool.fetch(
            """
            UPDATE people SET access_level = $2, updated_at = now()
            WHERE id = ANY($1::uuid[]) RETURNING id
            """,
            person_ids, access_level,
        )
        return {row["id"] for row in rows}

    # --- detections ----------------------------------------------------

    async def resolve_match(self, match, *, conn=None):
        """Resolve legacy payloads by point ID. Never accept a second
        point claiming the ID of a committed reference.
        """
        if not match.points:
            return None
        rows = await (conn or self.pool).fetch("""
            SELECT qdrant_point_id, id FROM face_images
            WHERE qdrant_point_id=ANY($1::uuid[]) AND person_id=$2 FOR KEY SHARE
        """, [point for point, _ in match.points], match.person)
        ids = dict(rows)
        if len(ids) != len(rows) or any(
            point not in ids or (image and ids[point] != image) for point, image in match.points
        ):
            return None
        return tuple(dict.fromkeys(ids[point] for point, _ in match.points))

    async def references_current(self, person_id, images, *, conn=None):
        if not images:
            return False
        rows = await (conn or self.pool).fetch(
            "SELECT id FROM face_images WHERE id=ANY($1::uuid[]) AND person_id=$2 FOR KEY SHARE",
            images, person_id,
        )
        return len(rows) == len(images)

    async def insert_face_detection(
        self,
        event_id: UUID,
        camera: str,
        captured_at: datetime,
        person_id: Optional[UUID],
        confidence: Optional[float],
        quality_score: float,
        snapshot_path: str,
        age: Optional[int] = None,
        sex: Optional[str] = None,
        *,
        outcome: str,
        quality_reason: str,
        source_event_id: Optional[str],
        subject: Optional[str] = None,
        matched_images=(),
        identity_key: tuple[UUID, int] | None = None,
    ) -> dict[str, Any]:
        track = None
        if identity_key is not None:
            key, segment = identity_key
            if not subject or not isinstance(key, UUID) or type(segment) is not int or segment < 0:
                raise ValueError("Expected a verified subject and track segment")
            track = f"{key}:{segment}"
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO face_detections
                    (event_id, camera, captured_at, person_id, confidence,
                     quality_score, snapshot_path, age, sex,
                     outcome, quality_reason, source_event_id, subject, matched_images, review_track)
                VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15)
                RETURNING id, event_id, camera, captured_at, person_id,
                          confidence, quality_score, snapshot_path,
                          review_state, embedding_contributed, age, sex,
                          outcome, quality_reason, source_event_id, review_eligible, revision
                """,
                event_id, camera, captured_at, person_id, confidence,
                quality_score, snapshot_path, age, sex,
                outcome, quality_reason, source_event_id, subject, matched_images or None, track,
            )
        return dict(row)

    async def list_detections(
        self,
        camera: Optional[str],
        since_seconds_ago: Optional[int],
        person_id: Optional[UUID],
        limit: int,
        review_state: Optional[str] = None,
        unknowns_only: bool = False,
        visitors_only: bool = False,
        history: Optional[History] = None,
    ) -> list[dict[str, Any]]:
        """Filter stored evidence in SQL, then fill the page past absent files.

        Unfiltered history retains dismissed activity and orphaned labels.
        Named sightings survive photo expiry. An unnamed visitor must still
        be reviewable. A confirmation does not rewrite the capture outcome.
        `history` replaces the four positional filters when it is given.
        """
        assert self.pool is not None
        if history is None:
            history = History(camera=camera, since_seconds_ago=since_seconds_ago,
                              person_id=person_id, review_state=review_state)
        async with self.pool.acquire() as conn, conn.transaction():
            cursor = await conn.cursor(
                _DETECTION_SELECT + _HISTORY_WHERE + """
                  AND (NOT $11::bool OR d.review_eligible)
                  AND (NOT $12::bool OR d.review_eligible OR (
                      p.id IS NOT NULL AND d.review_state <> 'rejected'
                      AND (d.outcome = 'identified' OR
                           (d.outcome = 'unknown' AND d.review_state = 'confirmed'))
                  ))
                  AND (NOT ($11 OR $12) OR d.person_id IS NOT NULL OR $13::int <= 0
                       OR d.captured_at >= now() - make_interval(days => $13))
                ORDER BY d.captured_at DESC, d.id DESC
                """,
                *astuple(history), unknowns_only, visitors_only, config.RETENTION_UNKNOWN_DAYS,
            )
            results = []
            size = limit
            while len(results) < limit:
                batch = await cursor.fetch(size)
                if not batch:
                    break
                for row in await snapshots.with_availability(batch):
                    needs_photo = unknowns_only or (visitors_only and row["person_id"] is None)
                    if not needs_photo or row["review_eligible"]:
                        results.append(row)
                if len(batch) < size:
                    break
                # Avoid one query per missing file on a limit=1 lookup.
                size = max(size, 32)
            return results[:limit]

    async def page_detections(
        self, history: History, limit: int, after: Optional[tuple[datetime, UUID]] = None,
    ) -> tuple[list[dict[str, Any]], int, bool]:
        """One page of the full history, the count of every match and whether more follow.

        Rows keep the order of `list_detections`. `after` is the capture
        time and ID of the last row of the previous page.
        """
        assert self.pool is not None
        moment, last = after or (None, None)
        async with self.pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            rows = await conn.fetch(
                _DETECTION_SELECT + _HISTORY_WHERE + """
                  AND ($11::timestamptz IS NULL OR (d.captured_at, d.id) < ($11, $12::uuid))
                ORDER BY d.captured_at DESC, d.id DESC LIMIT $13
                """,
                *astuple(history), moment, last, limit + 1,
            )
            total = await conn.fetchval(
                "SELECT count(*) FROM face_detections d" + _HISTORY_WHERE, *astuple(history),
            )
        return await snapshots.with_availability(rows[:limit]), total, len(rows) > limit

    async def matching_detections(self, history: History, limit: int) -> tuple[list[dict[str, Any]], int]:
        """Keys and row versions of every match, newest first, for an explicit selection.

        `open` is the stored review flag. The photo is checked again when a
        selected row is reviewed.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
            rows = await conn.fetch(
                """
                SELECT d.id, d.revision, d.person_id IS NOT NULL AS linked,
                       d.review_eligible AS open, d.outcome, d.review_state
                FROM face_detections d
                """ + _HISTORY_WHERE + " ORDER BY d.captured_at DESC, d.id DESC LIMIT $11",
                *astuple(history), limit,
            )
            total = await conn.fetchval(
                "SELECT count(*) FROM face_detections d" + _HISTORY_WHERE, *astuple(history),
            )
        return [dict(r) for r in rows], total

    async def detection_facets(self, history: History) -> dict[str, Any]:
        """Counts of the matching history by camera, outcome, review state and profile.

        `open` counts the stored review flag, as `matching_detections` does.
        """
        assert self.pool is not None
        rows = await self.pool.fetch(
            """
            SELECT GROUPING(d.camera, d.outcome, d.review_state, d.person_id) AS facet,
                   d.camera, d.outcome, d.review_state, d.person_id, count(*) AS events,
                   count(*) FILTER (WHERE d.review_eligible) AS open
            FROM face_detections d
            """ + _HISTORY_WHERE + """
            GROUP BY GROUPING SETS ((d.camera), (d.outcome), (d.review_state), (d.person_id), ())
            """,
            *astuple(history),
        )
        result = dict(total=0, open=0, linked=0, unlinked=0,
                      cameras={}, outcomes={}, review_states={}, people={})
        # A set bit marks a column outside the grouping set of that row.
        for row in rows:
            facet, events = row["facet"], row["events"]
            if facet == 0b1111:
                result["total"], result["open"] = events, row["open"]
            elif facet == 0b0111:
                result["cameras"][row["camera"]] = events
            elif facet == 0b1011:
                result["outcomes"][row["outcome"]] = events
            elif facet == 0b1101:
                result["review_states"][row["review_state"]] = events
            elif row["person_id"] is None:
                result["unlinked"] = events
            else:
                result["people"][str(row["person_id"])] = events
        result["linked"] = result["total"] - result["unlinked"]
        return result

    async def available_detections(self, ids: list[UUID]) -> dict[UUID, bool]:
        """Available IDs and their review flags for the paired SQL reader."""
        assert self.pool is not None
        rows = await self.pool.fetch(
            """SELECT id, captured_at, person_id, snapshot_path, review_eligible, subject, camera
               FROM face_detections WHERE id = ANY($1::uuid[])""", ids,
        )
        return {row["id"]: row["review_eligible"]
                for row in await snapshots.with_availability(rows) if row["snapshot_available"]}

    async def get_detection(self, detection_id: UUID) -> Optional[dict[str, Any]]:
        assert self.pool is not None
        rows = await self.pool.fetch(_DETECTION_SELECT + " WHERE d.id = $1", detection_id)
        return (await snapshots.with_availability(rows))[0] if rows else None

    async def lock_detection(self, conn, detection_id):
        return await conn.fetchrow(
            _DETECTION_SELECT + " WHERE d.id=$1 FOR UPDATE OF d", detection_id,
        )

    async def review_person(self, conn, person_id: Optional[UUID], name: Optional[str], *, create_only=False):
        """Resolve the target inside the review transaction, including new names."""
        if person_id is not None:
            return await conn.fetchrow("SELECT id, name FROM people WHERE id=$1 FOR KEY SHARE", person_id)
        if create_only:
            return await conn.fetchrow("""
                INSERT INTO people (name) SELECT $1 WHERE NOT EXISTS (
                    SELECT FROM people WHERE lower(name)=lower($1))
                ON CONFLICT DO NOTHING RETURNING id, name
            """, name)
        await conn.execute("INSERT INTO people (name) VALUES ($1) ON CONFLICT (name) DO NOTHING", name)
        return await conn.fetchrow("SELECT id, name FROM people WHERE name=$1", name)

    async def confirm_detection(
        self,
        detection_id: UUID,
        person_id: UUID,
        embedding_contributed: bool,
        *,
        snapshot_path: str,
        conn: Optional[asyncpg.Connection] = None,
        expected_version: Optional[str] = None,
        subject: Optional[str] = None,
        matched_images=(),
    ) -> Optional[dict[str, Any]]:
        """Claim the still-open row before adding any gallery reference."""
        assert self.pool is not None
        row = await (conn or self.pool).fetchrow(
            """
            UPDATE face_detections
            SET person_id = $2, review_state = 'confirmed', embedding_contributed = $3,
                subject = COALESCE(subject, $7::jsonb), matched_images = $8
            WHERE id = $1 AND review_eligible AND snapshot_path = $4
              AND ($6::text IS NULL OR xmin::text = $6)
              AND ($5::int <= 0 OR captured_at >= statement_timestamp() - make_interval(days => $5))
            RETURNING id, revision
            """,
            detection_id, person_id, embedding_contributed, snapshot_path,
            config.RETENTION_UNKNOWN_DAYS, expected_version, subject, matched_images or None,
        )
        return dict(row) if row else None

    async def list_all_face_images(self) -> list[dict[str, Any]]:
        """Return every face_images row for admin maintenance jobs.

        Yields full path + qdrant_point_id + person_id so the rebuild
        endpoint doesn't need a second lookup per row.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, person_id, path, qdrant_point_id, source,
                       quality_score, is_primary, subject
                FROM face_images
                ORDER BY created_at ASC
                """
            )
        return [dict(r) for r in rows]

    async def record_rebuild(
        self, face_image_id: UUID, quality_score: float, subject: str, conditions: str,
    ) -> None:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            await conn.execute(
                """UPDATE face_images SET quality_score = $2,
                       subject = COALESCE(subject, $3::jsonb),
                       conditions = COALESCE(conditions, $4::jsonb) WHERE id = $1""",
                face_image_id, quality_score, subject, conditions,
            )

    async def list_aged_detections(
        self,
        unknown_max_age_days: int,
        known_max_age_days: int,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """Return detection rows past their retention window.

        Two thresholds because the operator typically wants unknowns to
        stick around longer than identified events (the unknowns are the
        review queue's source of truth). Either threshold ≤ 0 disables
        sweeping for that bucket.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id, revision, snapshot_path, person_id, captured_at
                FROM face_detections
                WHERE
                  ($1::int > 0
                    AND person_id IS NULL
                    AND captured_at < now() - make_interval(days => $1))
                  OR
                  ($2::int > 0
                    AND person_id IS NOT NULL
                    AND captured_at < now() - make_interval(days => $2))
                ORDER BY captured_at ASC
                LIMIT $3
                """,
                unknown_max_age_days, known_max_age_days, limit,
            )
        return [dict(r) for r in rows]

    async def list_unknown_detection_paths(
        self, *, only_rejected: bool,
    ) -> list[dict[str, Any]]:
        """Return [{id, snapshot_path}, ...] for unknown (`person_id IS NULL`)
        detections. `only_rejected=True` narrows to `review_state='rejected'`.

        Bulk deletion and retention recheck the revision before deleting.
        """
        assert self.pool is not None
        if only_rejected:
            sql = (
                "SELECT id, revision, snapshot_path FROM face_detections "
                "WHERE person_id IS NULL AND review_state = 'rejected'"
            )
        else:
            sql = (
                "SELECT id, revision, snapshot_path FROM face_detections "
                "WHERE person_id IS NULL"
            )
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(sql)
        return [dict(r) for r in rows]

    async def delete_detections_by_ids(self, ids: list[UUID]) -> int:
        if not ids:
            return 0
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "DELETE FROM face_detections WHERE id = ANY($1::uuid[])", ids,
            )
        try:
            return int(result.split()[-1])
        except (ValueError, IndexError):
            return 0

    async def reject_detection(self, detection_id: UUID, *, snapshot_path: str,
                               expected_version=None, conn=None) -> bool:
        assert self.pool is not None
        return await (conn or self.pool).fetchval(
            """
            UPDATE face_detections SET review_state = 'rejected'
            WHERE id = $1 AND review_eligible AND snapshot_path = $2
              AND ($4::text IS NULL OR xmin::text=$4)
              AND ($3::int <= 0 OR captured_at >= statement_timestamp() - make_interval(days => $3))
            RETURNING true
            """,
            detection_id, snapshot_path, config.RETENTION_UNKNOWN_DAYS, expected_version,
        ) is True

    # --- cameras ------------------------------------------------------

    async def get_camera(self, entity_id: str) -> Optional[dict[str, Any]]:
        """Return the cameras row for `entity_id`, or None if unregistered.

        The pipeline calls this once per trigger to decide whether to tile
        the frame before InsightFace. Unregistered cameras fall back to
        `fov_type='standard'` at the call site.
        """
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT entity_id, sensor_entity, fov_type,
                       native_width, native_height, notes,
                       created_at, updated_at
                FROM cameras
                WHERE entity_id = $1
                """,
                entity_id,
            )
        return dict(row) if row else None

    async def list_cameras(self) -> list[dict[str, Any]]:
        assert self.pool is not None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT entity_id, sensor_entity, fov_type,
                       native_width, native_height, notes,
                       created_at, updated_at
                FROM cameras
                ORDER BY entity_id ASC
                """
            )
        return [dict(r) for r in rows]

    # --- continuous improvement ---------------------------------------

    async def evict_automatic(self, conn, image_id: UUID) -> bool:
        """Recheck ownership of the slot before the transactional replacement."""
        row = await conn.fetchrow("""
            DELETE FROM face_images WHERE id=$1 AND NOT is_primary AND source='detection_auto'
              AND NOT EXISTS (SELECT FROM face_detections WHERE matched_images && ARRAY[$1::uuid])
              AND NOT EXISTS (SELECT FROM face_images WHERE basis_images && ARRAY[$1::uuid])
            RETURNING detection_id
        """, image_id)
        if row and row["detection_id"]:
            await conn.execute("UPDATE face_detections SET embedding_contributed=false WHERE id=$1",
                               row["detection_id"])
        return row is not None


db = Database()
