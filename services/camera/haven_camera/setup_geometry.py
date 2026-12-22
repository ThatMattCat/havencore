"""Editable camera geometry and a media-free walk through the spatial evaluator."""

from typing import Literal

from pydantic import Field

from .settings import Camera, Line, Model, NamedRegion, Spatial, Unit, Zone
from .settings_io import SettingsError
from .spatial import SpatialRules, TrackPath


class Geometry(Model):
    zones: list[Zone] = Field(max_length=16)
    masks: list[NamedRegion] = Field(max_length=16)
    lines: list[Line] = Field(max_length=16)

    @classmethod
    def read(cls, camera: Camera):
        used = {mask.id for mask in camera.masks}
        names = (f"exclusion_{i}" for i in range(1, 17) if f"exclusion_{i}" not in used)
        return cls(
            zones=camera.zones,
            masks=[
                NamedRegion(id=mask.id or next(names), polygon=mask.polygon)
                for mask in camera.masks
            ],
            lines=camera.spatial.lines if camera.spatial else [],
        )

    def apply(self, camera: Camera, row: dict):
        current = self.read(camera)
        if self.masks != current.masks:
            row["masks"] = [m.model_dump() for m in self.masks]
        if self.zones == current.zones and self.lines == current.lines:
            return
        row["zones"] = self.zones
        if self.zones or self.lines:
            # Calibration and thresholds never come from the editor.
            spatial = row.get("spatial") or {}
            row["spatial"] = dict(spatial, lines=self.lines)
        elif (
            camera.spatial
            and camera.spatial.model_copy(update={"lines": []}) != Spatial()
        ):
            raise SettingsError(
                "keep a zone or line to preserve custom spatial settings"
            )
        else:
            row.pop("spatial", None)


class Walk(Model):
    axis: Literal["x", "y"] = "x"
    offset: Unit = 0.5
    reverse: bool = False

    def replay(self, config, rules):
        """One confirmed person, 5 Hz, four seconds stationary halfway across."""
        if not config or not config.camera.enabled:
            return None
        evaluator = SpatialRules(config, rules) if config.camera.spatial else None
        path = None
        facts = []
        masked = outside = 0
        positions = [*range(20), *([20] * 21), *range(21, 41)]
        for i, position in enumerate(positions):
            at = (40 - position if self.reverse else position) / 40
            foot = (at, self.offset) if self.axis == "x" else (self.offset, at)
            if any(m.contains(*foot, boundary=True) for m in config.masks):
                masked += 1
                path = None
                continue
            if not evaluator:
                continue
            point = evaluator.options.project(*foot)
            if point is None:
                outside += 1
                path = None
                continue
            path, events = evaluator.step(
                path, TrackPath(1, 1, i * 200, foot, point, 0), "person", 1.0
            )
            facts.extend(events)
        return {
            "masked": masked,
            "outside": outside,
            "samples": len(positions),
            "facts": sorted(facts, key=lambda f: f["at_ms"]),
        }
