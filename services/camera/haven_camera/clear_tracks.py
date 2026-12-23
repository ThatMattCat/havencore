"""Independent detector and tracker for a single buffered Clear interval."""

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from .clear_replay import Chunk, ClearWindow, _Invalid
from .detection import SCAN_MS, RegionDetector, Scan, Scanner
from .encoding import Crop
from .face_views import MAX_PEOPLE, Calibration, CroppedPicture, Head, extract
from .faces import eligible_people, head_regions
from .ingest import SampleClock, Supervisor
from .recovery import Preview
from .settings import EffectiveCamera
from .tracking import IdentityKey, Tracker, Update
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


class ClearTracks(ClearWindow):
    """One writer. Never resume a track across a failed or cancelled chunk."""

    def __init__(
        self,
        capture: Supervisor,
        plane: Calibration,
        trigger: Video,
        camera: EffectiveCamera,
        backend: RegionDetector,
        *,
        fps: int = 10,
        **margins: int | None,
    ):
        super().__init__(capture, plane, trigger, **margins)
        if (
            camera.camera.id != plane.camera
            or camera.masks != self._masks
            or type(fps) is not int
            or not 1 <= fps <= 30
        ):
            raise ValueError("invalid Clear scanner binding or sample rate")
        preview_bytes(plane.sub, *plane.main)
        self._camera = camera
        self._scanner = Scanner(camera, backend, replay=True)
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

    def _current(self, picture: Picture) -> bool:
        if reason := self._invalid():
            raise _Invalid(reason)
        if not self._capture.current(picture):
            raise _Invalid("evicted")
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
            try:
                scan = await self._scanner.scan(
                    picture,
                    current=self._current,
                    deadline=asyncio.get_running_loop().time() + SCAN_MS / 1000,
                )
            except asyncio.TimeoutError:
                raise _Invalid("scan_timeout") from None
            update = self._tracker.update(scan)
            people, keys = eligible_people(update)
            ready = head_regions(self._plane, people, keys, self.counts)
            self.counts["capacity"] += max(0, len(ready) - MAX_PEOPLE)
            selected = tuple(ready.items())[:MAX_PEOPLE]
            pending = scan, update, selected
            return tuple(region for _, (region, _) in selected)

        def receive(picture: CroppedPicture):
            nonlocal pending
            self.counts["decoded"] += 1
            if pending is None:
                return
            scan, update, selected = pending
            pending = None
            if picture.timestamp() != update.source:
                raise _Invalid("ambiguous")
            views = tuple(
                ClearView(update.source, key, region, extract(picture, region, owner))
                for key, (region, owner) in selected
            )
            self.counts["samples"] += 1
            self.counts["crops"] += len(views)
            return emit(ClearFrame(scan, update, views))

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
