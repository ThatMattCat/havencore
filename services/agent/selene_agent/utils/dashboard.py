"""Version one of the stored kiosk layout. Authorization belongs to the caller."""
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator


TILE_ACTIONS = {
    "camera": ("stream",),
    "light": ("power", "brightness"),
    "fan": ("power", "speed"),
    "switch": ("power",),
    "climate": ("target",),
}


class DashboardConflict(Exception):
    """The requested display, assignment or revision is no longer current."""


class _Record(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")


class Rectangle(_Record):
    x: int = Field(ge=0, le=3)
    y: int = Field(ge=0, lt=384)
    width: int = Field(ge=1, le=4)
    height: int = Field(ge=1, le=6)


class Tile(_Record):
    entity_id: str = Field(max_length=255, pattern=(
        r"^(light|climate|sensor|binary_sensor|media_player|weather|automation|camera|fan|switch)\.[a-z0-9_]+$"
    ))
    actions: list[str] = Field(default_factory=list, max_length=2)
    label: str | None = Field(default=None, min_length=1, max_length=80)
    precision: int | None = Field(default=None, ge=0, le=6)
    grids: dict[Literal["1", "2", "3", "4"], Rectangle] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_tile(self):
        domain = self.entity_id.split(".")[0]
        if self.label is not None and (not self.label.isprintable() or not self.label.strip()):
            raise ValueError("Use a printable tile label")
        if len(set(self.actions)) != len(self.actions) or not set(self.actions).issubset(TILE_ACTIONS.get(domain, ())):
            raise ValueError("Unsupported tile action")
        for key, rect in self.grids.items():
            columns = int(key)
            if rect.x + rect.width > columns or rect.y + rect.height > 384:
                raise ValueError("Tile outside grid")
            if domain == "camera" and (rect.width < min(columns, 2) or rect.height < 2):
                raise ValueError("Camera needs a larger tile")
        return self


class Dashboard(_Record):
    version: int = Field(default=1, ge=1, le=1)
    header: Literal["compact", "thin", "scenic"] = "compact"
    tiles: list[Tile] = Field(max_length=64)

    @model_validator(mode="after")
    def validate_layout(self):
        if len({tile.entity_id for tile in self.tiles}) != len(self.tiles):
            raise ValueError("Duplicate dashboard entity")
        occupied = set()
        for tile in self.tiles:
            if tile.grids.keys() != self.tiles[0].grids.keys():
                raise ValueError("Each saved grid must include every tile")
            for key, rect in tile.grids.items():
                for x in range(rect.x, rect.x + rect.width):
                    for y in range(rect.y, rect.y + rect.height):
                        if (key, x, y) in occupied:
                            raise ValueError("Overlapping tiles")
                        occupied.add((key, x, y))
        return self


class SavedDashboard(_Record):
    pairing_id: UUID
    assignment: UUID
    revision: int
    dashboard: Dashboard
    # Server history, never supplied by the editor or part of its saved document.
    stream_since: dict[str, int] = Field(default_factory=dict, exclude=True)
