"""Instrument the same Clear recovery slot in the capacity comparison."""

from haven_camera import recovery
from haven_camera.clear_recovery import ClearRecovery


class Reuse(ClearRecovery):
    def launch(self):
        return recovery.worker("haven_camera.unpack")

    async def drain(self, replay):
        reason = await self.run(
            replay.tracks, replay.wake, replay.receive, replay.record
        )
        if reason and not replay.gaps:
            replay.measure()
            replay.gaps.append(reason)
