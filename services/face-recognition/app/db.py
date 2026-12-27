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
from typing import Any, Optional
from uuid import UUID

import asyncpg

import config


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

-- NULL subject marks a legacy image. Never infer a crop or a measured view
-- from mutable camera settings during migration.
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS subject JSONB;
ALTER TABLE face_images ADD COLUMN IF NOT EXISTS conditions JSONB;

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
-- split into two horizontally overlapping halves so each ~half-FOV gets the
-- full detector budget). entity_id is the HA snapshot entity (the high-res
-- `_clear` profile for Reolink); sensor_entity is the matching person
-- binary_sensor.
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
        conn: Optional[asyncpg.Connection] = None,
        conditions: Optional[str] = None,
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
                         quality_score, is_primary, subject, conditions)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
                    RETURNING id, path, is_primary, source, quality_score, created_at
                    """,
                    face_image_id, person_id, path, qdrant_point_id, source,
                    quality_score, is_primary, subject, conditions,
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
        cascade.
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

    # --- matching ------------------------------------------------------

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

    # --- cameras ------------------------------------------------------

    async def get_camera(self, entity_id: str) -> Optional[dict[str, Any]]:
        """Return the cameras row for `entity_id`, or None if unregistered.

        Camera enrollment calls this to decide whether to tile the frame
        before InsightFace. Unregistered cameras fall back to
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


db = Database()
