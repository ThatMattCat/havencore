"""Availability of detection JPEGs. Retention and cleanup own deletion."""

import asyncio
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

import config


def resolve(snapshot_path: str) -> Path:
    # Legacy rows may already hold an absolute path.
    return Path(config.SNAPSHOT_DIR) / snapshot_path


def available(row) -> bool:
    days = (config.RETENTION_KNOWN_DAYS if row["person_id"] is not None
            else config.RETENTION_UNKNOWN_DAYS)
    if row["captured_at"] is None or (
        days > 0 and row["captured_at"] < datetime.now(timezone.utc) - timedelta(days=days)
    ):
        return False
    # Check the JPEG header and end marker without decoding entire panoramas
    # for a history page. Confirmation still needs a successful full decode.
    try:
        path = resolve(row["snapshot_path"])
        if not path.is_file():
            return False
        with path.open("rb") as photo:
            if photo.read(2) != b"\xff\xd8":
                return False
            photo.seek(-2, 2)
            if photo.read() != b"\xff\xd9":
                return False
        return cv2.imcount(str(path)) == 1
    except (OSError, cv2.error):
        return False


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
