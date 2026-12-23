"""Independent detector and tracker for a single buffered Clear interval."""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace

from .clear_detail import DetailMotion, refine, square
from .clear_replay import Chunk, ClearWindow, _Invalid
from .detection import SCAN_MS, FrameDetector, RegionDetector, Scan, Scanner
from .encoding import Crop
from .face_views import MAX_PEOPLE, Calibration, CroppedPicture, Head, extract
from .faces import eligible_people, head_regions
from .ingest import SampleClock, Supervisor
from .recovery import Preview
from .settings import EffectiveCamera
from .tracking import IdentityKey, Sighting, Tracker, Update
from .video import Picture, Timestamp, Video, preview_bytes


@dataclass(frozen=True)
class ClearView:
    """One native crop, its exact packet stamp and the owning Clear segment."""

    source: Timestamp
    key: IdentityKey
    region: Crop
    head: Head


@dataclass(frozen=True)
class ClearFrame:
    """One sampled picture's observations, with no retained preview."""

    scan: Scan
    update: Update
    views: tuple[ClearView, ...]
    detail_region: Crop | None = None


def select_heads(update, plane, want_head, counts):
    """Keep every bystander in the overlap check, including resolved people."""
    people, keys = eligible_people(update)
    wanted = {i: key for i, key in keys.items() if want_head(key, people[i].track.last)}
    ready = head_regions(plane, people, wanted, counts)
    counts["capacity"] += max(0, len(ready) - MAX_PEOPLE)
    return tuple(ready.items())[:MAX_PEOPLE]


class ClearTracks(ClearWindow):
    """One writer. Never resume a track across a failed or cancelled chunk."""

    def __init__(
        self,
        capture: Supervisor,
        plane: Calibration,
        trigger: Video,
        camera: EffectiveCamera,
        backend: RegionDetector | FrameDetector,
        *,
        fps: int = 10,
        detail: bool = False,
        **margins: int | None,
    ):
        super().__init__(capture, plane, trigger, **margins)
        if (
            camera.camera.id != plane.camera
            or camera.masks != self._masks
            or type(detail) is not bool
            or type(fps) is not int
            or not 1 <= fps <= 30
        ):
            raise ValueError("invalid Clear scanner binding or sample rate")
        preview_bytes(plane.sub, *plane.main)
        # The writer rechecks the original binding by identity. Give only
        # the pilot's replay scanner a private CPU copy of the scan policy.
        self._camera = camera
        profile = camera
        if camera.camera.clear_replay:
            detector = camera.camera.detector.model_copy(
                deep=True, update={"preferred": "cpu"}
            )
            profile = replace(
                camera, camera=camera.camera.model_copy(update={"detector": detector})
            )
        self._backend = backend
        self._motion = None
        self._person_present = False
        if detail and {"animal", "vehicle"}.intersection(
            camera.objects, backend.manifest.classes
        ):
            self._motion = DetailMotion(profile.camera.detector.delta)
        self._scanner = Scanner(profile, backend, replay=True)
        self._tracker = Tracker(plane.camera, replay=True)
        self._clock = SampleClock(fps)
        self.counts = Counter()

    def _invalid(self) -> str | None:
        if (
            self._camera.camera.id != self._plane.camera
            or self._camera.masks != self._masks
        ):
            return "view"
        return super()._invalid()

    def _current(self, picture: Timestamp) -> bool:
        if reason := self._invalid():
            raise _Invalid(reason)
        if not self._capture.current(picture):
            raise _Invalid("evicted")
        return True

    def _want_head(self, key: IdentityKey, sighting: Sighting) -> bool:
        """Consumers can skip a crop. Its owner still counts as a bystander."""
        return True

    async def read(
        self, emit: Callable[[ClearFrame], Awaitable[None] | None]
    ) -> Chunk | None:
        """Emit provisional updates and their exact masked crops, one at a time."""
        if self._reading:
            raise RuntimeError("concurrent replay read")
        if self._lost:
            return None
        pending = None

        async def choose(picture: Picture):
            nonlocal pending
            deadline = asyncio.get_running_loop().time() + SCAN_MS / 1000
            try:
                scan = await self._scanner.scan(
                    picture, current=self._current, deadline=deadline
                )
            except asyncio.TimeoutError:
                raise _Invalid("scan_timeout") from None
            # Preserve all person checks and crop slots, even for a weak bystander.
            if self._motion:
                # A quiet preview cannot clear the last person. A crop-only
                # miss would otherwise break that person's reliable segment.
                if scan.calls:
                    self._person_present = any(
                        d.label == "person" for d in scan.detections
                    )
                center = self._motion.select(
                    picture.rgb,
                    self._plane.sub,
                    picture.observed_ms,
                    available=not self._person_present,
                )
                if asyncio.get_running_loop().time() >= deadline:
                    raise _Invalid("scan_timeout")
                if center is not None:
                    region = square(center, self._plane.main)
                    pending = scan, None, (), region, deadline
                    return (region,)
            update = self._tracker.update(scan)
            selected = select_heads(update, self._plane, self._want_head, self.counts)
            pending = scan, update, selected, None, deadline
            return tuple(region for _, (region, _) in selected)

        async def receive(picture: CroppedPicture):
            nonlocal pending
            self.counts["decoded"] += 1
            if pending is None:
                return
            scan, update, selected, region, deadline = pending
            pending = None
            if picture.timestamp() != scan.source:
                raise _Invalid("ambiguous")
            if region:
                loop = asyncio.get_running_loop()
                try:
                    scan = await asyncio.wait_for(
                        refine(
                            scan,
                            picture,
                            region,
                            self._camera,
                            self._backend,
                            lambda: self._current(picture),
                            deadline,
                        ),
                        deadline - loop.time(),
                    )
                except asyncio.TimeoutError:
                    raise _Invalid("scan_timeout") from None
                if loop.time() >= deadline:
                    raise _Invalid("scan_timeout")
                self._current(picture)
                update = self._tracker.update(scan)
                self.counts["detail_calls"] += 1
                self.counts["detail_bytes"] += len(picture.regions[region])
            views = tuple(
                ClearView(update.source, key, region, extract(picture, region, owner))
                for key, (region, owner) in selected
            )
            self.counts["samples"] += 1
            self.counts["crops"] += len(views)
            result = emit(ClearFrame(scan, update, views, region))
            if result is not None:
                await result

        preview = Preview(self._plane.sub, self._clock.take, choose)
        try:
            return await self._read(receive, preview=preview)
        except BaseException:
            self._lost = True
            raise
        finally:
            if self._lost or self.complete:
                self._scanner.stop()
                self._tracker.stop()
                self._motion = None
