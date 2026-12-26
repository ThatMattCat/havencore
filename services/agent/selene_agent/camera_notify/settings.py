"""What the owner chose for camera notifications. Stored in `agent_state`.

Everything is changed from the dashboard (Cameras, Settings, Notifications)
and checked here. A stored value that no longer passes the checks is read
as the defaults, which are off: a damaged row can never turn sending on.
"""
import json
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError, field_validator

from selene_agent.utils import agent_state
from selene_agent.utils.camera_ids import EVENT_CAMERA

KEY = "camera_notify_settings"
LEVELS = ("notable", "concern")  # the levels that can notify, lowest first
RANK = {"none": 0, "notable": 1, "concern": 2}
CHANNELS = ("phone", "speaker")
_CLOCK = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"
_NAME = re.compile(r"[^\x00-\x1f\x7f]{1,80}")


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quiet(Model):
    """Hours of the home's clock in which a level stays silent on a channel.

    `start` after `end` runs over midnight. The same time twice is the whole day.
    """
    on: bool = Field(strict=True)
    start: str = Field(pattern=_CLOCK)
    end: str = Field(pattern=_CLOCK)


def _night(on: bool) -> Quiet:
    return Quiet(on=on, start="22:00", end="07:00")


class Channel(Model):
    enabled: bool = Field(strict=True)
    levels: list[Literal["concern", "notable"]] = Field(max_length=2)
    # One window per level that can notify.
    quiet: dict[Literal["concern", "notable"], Quiet]
    # A safety limit. What is held back is counted on the next notification.
    max_per_hour: int = Field(ge=1, le=30, strict=True)

    @field_validator("levels")
    @classmethod
    def distinct(cls, levels):
        if len(set(levels)) != len(levels):
            raise ValueError("Name each level once.")
        return sorted(levels, key=LEVELS.index, reverse=True)

    @field_validator("quiet")
    @classmethod
    def every_level(cls, quiet):
        if set(quiet) != set(LEVELS):
            raise ValueError("Give quiet hours for concern and for notable.")
        return quiet


class Speaker(Channel):
    # "speak" says one short plain sentence. "chime" plays a short sound.
    mode: Literal["speak", "chime"]
    # Music Assistant speakers and paired displays that take assistant
    # announcements, by the name the announcement path knows them by.
    targets: list[str] = Field(max_length=8)
    # Off: the sentence is built from the level, the camera and what moved,
    # and the verdict's own words, which may name people, are never spoken.
    say_names: bool = Field(strict=True)
    volume: int | None = Field(ge=1, le=100, strict=True)

    @field_validator("targets")
    @classmethod
    def named(cls, targets):
        targets = [" ".join(name.split()) for name in targets]
        if any(not _NAME.fullmatch(name) for name in targets) or len({n.lower() for n in targets}) != len(targets):
            raise ValueError("Choose each speaker or display once, by its name.")
        return targets


class Settings(Model):
    # The master switch. Off: decisions are recorded and nothing is sent.
    enabled: bool = Field(strict=True)
    # Per camera. A camera that is not listed notifies.
    cameras: dict[str, StrictBool] = Field(max_length=64)
    phone: Channel
    speaker: Speaker
    # Moves with every save, so two open pages cannot overwrite each other.
    revision: int = Field(ge=0, strict=True)

    @field_validator("cameras")
    @classmethod
    def worker_ids(cls, cameras):
        if any(not re.fullmatch(EVENT_CAMERA, key) for key in cameras):
            raise ValueError("Use the camera worker's own camera ids.")
        return cameras

    def camera_on(self, camera: str) -> bool:
        return self.cameras.get(camera, True)

    def channel(self, name: str) -> Channel:
        return self.phone if name == "phone" else self.speaker


def defaults() -> Settings:
    """Off. The phone would tell a concern at any hour and nothing else. The
    speaker is off, and when turned on it is silent at night for every level."""
    return Settings(
        enabled=False,
        cameras={},
        phone=Channel(enabled=True, levels=["concern"], max_per_hour=4,
                      quiet={"concern": _night(False), "notable": _night(True)}),
        speaker=Speaker(enabled=False, levels=["concern"], max_per_hour=2,
                        quiet={"concern": _night(True), "notable": _night(True)},
                        mode="speak", targets=[], say_names=False, volume=None),
        revision=0,
    )


def parse(text: str | None) -> Settings:
    if not text:
        return defaults()
    try:
        return Settings.model_validate(json.loads(text))
    except (ValueError, ValidationError):
        return defaults()


async def load() -> Settings:
    found = await agent_state.get_state(KEY)
    return parse(found[0] if found else None)


class Conflict(Exception):
    """The settings were saved elsewhere since this page read them."""


async def save(wanted: Settings) -> Settings:
    """Store `wanted` when its revision is the stored one. Returns what is stored now."""
    current = await load()
    if wanted.revision != current.revision:
        raise Conflict()
    stored = wanted.model_copy(update={"revision": current.revision + 1})
    await agent_state.set_state(KEY, stored.model_dump_json())
    return stored
