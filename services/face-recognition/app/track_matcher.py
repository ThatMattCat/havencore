"""Private, read-only matcher v1 for masked head crops. No capture or HTTP route."""

import asyncio
from typing import Protocol

import config
import gallery
import matching
import numpy as np
import pipeline
from db import db
from quality import source_box


class Head(Protocol):
    width: int
    height: int
    owner: tuple[int, int, int, int]
    rgb: bytes


def _compare(camera: str, views: tuple[Head, ...]):
    frames, regions = [], []
    for view in views:
        w, h = view.width, view.height
        x, y, u, v = view.owner
        if not (
            0 <= x < u <= w and 0 <= y < v <= h and w * h <= 2 << 20 and len(view.rgb) == 3 * w * h
        ):
            raise ValueError("invalid head crop")
        rgb = np.frombuffer(view.rgb, dtype=np.uint8).reshape(h, w, 3)
        frames.append(rgb[:, :, ::-1].copy())
        regions.append(view.owner)

    # The scanner already joined the panorama. A padded head is a single
    # contiguous region even when it crosses the original optical seam.
    best = pipeline.select_best_face(frames, pipeline.FOV_STANDARD, camera, head_regions=regions)
    if best.face is None:
        outcome = "uncertain" if best.rejection == "ambiguous_subject" else "no_face"
        return {"outcome": outcome, "reason": best.rejection}, ()
    if best.limits is None:
        raise RuntimeError("missing camera profile")
    match = matching.match_views(best.views)
    if match.reason:
        return {"outcome": "uncertain", "reason": match.reason}, ()
    view = views[best.frame_idx]
    return {
        "outcome": "identified" if match.person else "unmatched",
        "person_id": match.person,
        "similarity": match.score,
        "quality": best.quality,
        "index": best.frame_idx,
        "box": source_box(best.face.bbox, view.width, view.height),
        "passes_review_floor": match.person is None and best.limits.allows_review(best.quality),
    }, match.images


class TrackMatcher:
    """Share one instance across cameras. Never queue behind a busy native call."""

    interface_version = 1

    def __init__(self, profiles: dict[str, str]):
        # Stable source ID -> explicitly configured HA entity. No guessed aliases
        # or fallback to the legacy score-only gate on an uncalibrated camera.
        if not profiles or not set(profiles.values()) <= config.QUALITY_PROFILES.keys():
            raise ValueError("camera quality profile required")
        self._profiles = profiles.copy()
        self._work: asyncio.Future | None = None

    def healthy(self) -> bool:
        return config.ENABLED and pipeline.embedder.ready

    async def match(self, camera: str, views: tuple[Head, ...]) -> dict:
        if not self.healthy():
            raise RuntimeError("face service unavailable")
        if camera not in self._profiles or not 1 <= len(views) <= 3:
            raise ValueError("expected one camera and one to three views")
        if self._work is not None and not self._work.done():
            raise BlockingIOError("face service busy")
        loop = asyncio.get_running_loop()
        self._work = loop.run_in_executor(None, _compare, self._profiles[camera], views)
        # A timeout cannot preempt InsightFace. Keep the slot occupied until
        # native work actually finishes, and consume errors after cancellation.
        self._work.add_done_callback(self._finished)
        result, images = await asyncio.shield(self._work)
        person = result.get("person_id")
        if person:
            async with gallery.lock:
                if not (
                    await db.references_current(person, images)
                    and await db.get_person_name(person) is not None
                ):
                    return {"outcome": "uncertain", "reason": "gallery_changed"}
        return result

    def _finished(self, work):
        if self._work is work:
            self._work = None
        if not work.cancelled():
            work.exception()
