"""Coverage of a named person's gallery by angle, lighting, setting and camera."""

import asyncio
from collections import Counter
from pathlib import Path

from fastapi import HTTPException

import config
import gallery
from db import db
from evidence import Conditions, Subject


TARGETS = ("front", "left", "right", "day", "ir", "outdoor", "hat")


def tags(view):
    conditions = view["conditions"]
    return {tag for tag in (
        conditions.angle, conditions.lighting,
        "outdoor" if conditions.outdoor else None, "hat" if conditions.hat else None,
    ) if tag}


def _views(rows):
    return [dict(row, conditions=Conditions.model_validate_json(row["conditions"])
                 if row["conditions"] else Conditions()) for row in rows]


async def references(conn, person):
    return _views(await conn.fetch("""
        SELECT id, is_primary, source, conditions,
               subject->>'camera' AS camera, subject, path
        FROM face_images WHERE person_id=$1 ORDER BY is_primary DESC, created_at DESC, id
    """, person))


def _available(photo):
    try:
        data = (Path(config.SNAPSHOT_DIR) / photo["path"]).read_bytes()
        Subject.verify(photo, data)
        return data.startswith(b"\xff\xd8") and data.endswith(b"\xff\xd9")
    except (OSError, ValueError):
        return False


async def summary(person):
    async with gallery.lock:
        if not await db.pool.fetchval("SELECT 1 FROM people WHERE id=$1", person):
            raise HTTPException(404, "person not found")
        photos = await references(db.pool, person)

    # Avoid holding up live matches while reading the files.
    def report():
        counts = Counter()
        cameras = Counter()
        images = []
        for p in photos:
            available = _available(p)
            if available:
                counts.update(tags(p))
                if p["camera"]:
                    cameras[p["camera"]] += 1
            images.append(dict(id=p["id"], source=p["source"], is_primary=p["is_primary"],
                               available=available, camera=p["camera"], conditions=p["conditions"]))
        return dict(person_id=person, images=images,
                    coverage={tag: counts[tag] for tag in TARGETS}, cameras=dict(cameras),
                    missing=[tag for tag in TARGETS if not counts[tag]])

    return await asyncio.to_thread(report)
