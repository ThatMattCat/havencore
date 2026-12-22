"""Optional passive copy of an existing burst. Never opens a camera or retries."""

import asyncio
import json
import re
import time
from pathlib import Path
from uuid import UUID

import aiohttp
import cv2

# Only these categories can leave the face pipeline with a copied burst.
# Unknown detector diagnostics, names and scores stay private.
_REJECTIONS = {
    "not_detected": "not_detected",
    "ambiguous_subject": "ambiguous",
    "ambiguous_identity": "ambiguous",
    "conflicting_views": "ambiguous",
    "small_crop": "too_small",
    "small_eye_distance": "too_small",
    "clipped_crop": "partial",
    "large_pose_angle": "pose",
    "asymmetric_pose": "pose",
    "underexposed": "lighting",
    "overexposed": "lighting",
    "clipped_shadows": "lighting",
    "clipped_highlights": "lighting",
    "low_sharpness": "blur",
    "low_feature_contrast": "low_contrast",
    "below_quality_floor": "low_quality",
    "low_detector_confidence": "low_quality",
    "below_review_floor": "below_review",
}


def _sample(frame):
    height, width = frame.shape[:2]
    scale = min(1, 960 / width, 540 / height)
    if scale < 1:
        width, height = max(1, int(width * scale)), max(1, int(height * scale))
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    return width, height, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes()


class Mirror:
    """Single-flight like the MQTT consumer. A busy mirror skips the next burst."""

    def __init__(self, bindings, token):
        self.bindings = bindings
        self._token = token
        self.task = None
        self.skipped = 0

    @classmethod
    def load(cls, directory=Path("/run/camera-mirror")):
        try:
            token = (directory / "mirror").read_text().strip()
            bindings = json.loads((directory / "bindings.json").read_bytes())
            if (
                re.fullmatch(r"[A-Za-z0-9_-]{43,128}", token)
                and isinstance(bindings, dict)
                and 1 <= len(bindings) <= 32
                and all(
                    re.fullmatch(r"camera\.[a-z0-9_]{1,120}", k)
                    and re.fullmatch(r"[a-z][a-z0-9_]{0,47}", v)
                    for k, v in bindings.items()
                )
                and len(set(bindings.values())) == len(bindings)
            ):
                return cls(bindings, token)
        except (OSError, ValueError, TypeError, RecursionError):
            pass
        return cls({}, "")

    def begin(self, camera):
        ref = self.bindings.get(camera)
        if not ref:
            return None
        if self.task and not self.task.done():
            self.skipped += 1
            return None
        burst = Burst()
        self.task = asyncio.create_task(self._copy(ref, burst))
        return burst

    async def stop(self):
        if self.task:
            self.task.cancel()
            await asyncio.gather(self.task, return_exceptions=True)
            self.task = None

    async def _copy(self, ref, burst):
        root = f"http://camera-shadow:6070/v1/legacy/{ref}/"
        try:
            async with aiohttp.ClientSession(
                headers={"Authorization": "Bearer " + self._token},
                timeout=aiohttp.ClientTimeout(total=0.8),
            ) as session:
                async with session.post(
                    root + "begin", allow_redirects=False
                ) as response:
                    if response.status != 200:
                        raise ValueError
                    ticket = str(UUID((await response.json())["ticket"]))
                while True:
                    item = await asyncio.wait_for(burst.take(), 14)
                    if item is None:
                        break
                    at, frame = item
                    width, height, rgb = await asyncio.to_thread(_sample, frame)
                    del frame, item
                    async with session.post(
                        root + "frame",
                        data=rgb,
                        allow_redirects=False,
                        headers={
                            "X-Burst": ticket,
                            "X-Sample-Ms": str(at),
                            "X-Width": str(width),
                            "X-Height": str(height),
                        },
                    ) as response:
                        if response.status != 204:
                            self.skipped += 1
                    del rgb
                async with session.post(
                    root + "finish",
                    allow_redirects=False,
                    headers={
                        "X-Burst": ticket,
                        "X-Outcome": burst.outcome,
                        "X-Rejection": burst.rejection,
                    },
                ) as response:
                    if response.status != 204:
                        self.skipped += 1
        except Exception:  # noqa: BLE001 - isolate the optional observer
            # Disconnects, malformed replies and timeouts affect only this copy.
            self.skipped += 1
        finally:
            burst.close()


class Burst:
    def __init__(self):
        self.ready = asyncio.Event()
        self.pending = self.outcome = None
        self.closed = False
        self.rejection = "none"

    def rejected(self, reason):
        self.rejection = _REJECTIONS.get(reason, "other")

    def offer(self, frame):
        if not self.closed:
            self.pending = (time.monotonic_ns() // 1_000_000, frame)
            self.ready.set()

    def finish(self, outcome):
        self.outcome = outcome
        self.ready.set()

    async def take(self):
        await self.ready.wait()
        item, self.pending = self.pending, None
        if self.outcome is None:
            self.ready.clear()
        return item

    def close(self):
        self.closed = True
        self.pending = None
