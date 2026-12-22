"""Availability of detection JPEGs. Retention and cleanup own deletion."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

import config
from evidence import Subject


def resolve(snapshot_path: str) -> Path:
    # Legacy rows may already hold an absolute path.
    return Path(config.SNAPSHOT_DIR) / snapshot_path


def read(row) -> bytes | None:
    days = (config.RETENTION_KNOWN_DAYS if row["person_id"] is not None
            else config.RETENTION_UNKNOWN_DAYS)
    if row["captured_at"] is None or (
        days > 0 and row["captured_at"] < datetime.now(timezone.utc) - timedelta(days=days)
    ):
        return None
    try:
        path = resolve(row["snapshot_path"])
        if not path.is_file():
            return None
        photo = path.read_bytes()
        if not (photo.startswith(b"\xff\xd8") and photo.endswith(b"\xff\xd9")):
            return None
        # New photos have a digest of a JPEG we encoded. For old files
        # check the header as before, without decoding the panorama.
        if Subject.verify(row, photo) is None and cv2.imcount(str(path)) != 1:
            return None
        return photo
    except (OSError, ValueError, cv2.error):
        return None


def available(row) -> bool:
    return read(row) is not None


async def with_availability(rows) -> list[dict]:
    """Never advertise a review on the strength of a stored path alone."""
    def check():
        result = []
        for row in rows:
            photo = available(row)
            result.append(dict(row, snapshot_available=photo,
                               review_eligible=photo and row["review_eligible"]))
        return result

    return await asyncio.to_thread(check)
