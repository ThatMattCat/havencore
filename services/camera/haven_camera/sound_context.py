"""Approximate coincidences on the host playback clock. No media or identity."""

from dataclasses import dataclass
from uuid import UUID, uuid4

from pydantic import Field

from .settings import Audio, Camera, Model, Spatial, Zone

WINDOW_MS = 975
MAX_REPORT_LAG_MS = 1000


class SoundStamp(Model, frozen=True):
    """Created by the supervisor, never accepted from the decoder."""

    end_ms: int = Field(ge=WINDOW_MS)
    group_id: UUID
    shared_playback: bool

    def timing(self):
        return {
            "observed_ms": self.end_ms - WINDOW_MS / 2,
            "placement_ms": WINDOW_MS / 2,
            "upstream_delay_ms": None,
            "shared_playback": self.shared_playback,
        }


@dataclass
class _Group:
    id: UUID
    area: str
    label: str
    microphones: set[str]
    # Intersection of every contributing classification window.
    start: int
    end: int


class SoundGroups:
    """One event-loop owner per supervisor. Never wait on a peer or its writer."""

    def __init__(self):
        self.recent: list[_Group] = []

    def expire(self, now_ms: int):
        # Even the oldest admissible report must still overlap the group.
        cutoff = now_ms - MAX_REPORT_LAG_MS - WINDOW_MS
        self.recent = [g for g in self.recent if g.end > cutoff]

    def assign(self, audio: Audio, label: str, end_ms: int) -> UUID:
        if not audio.area or not audio.microphone:
            return uuid4()
        # Bound the search even if the supervisor's maintenance tick is delayed.
        self.expire(end_ms)
        start = end_ms - WINDOW_MS
        candidates = [
            g
            for g in self.recent
            if g.area == audio.area
            and g.label == label
            and start < g.end
            and g.start < end_ms
        ]
        if len(candidates) == 1 and audio.microphone not in candidates[0].microphones:
            group = candidates[0]
            group.start = max(group.start, start)
            group.end = min(group.end, end_ms)
            group.microphones.add(audio.microphone)
            return group.id
        # Separate onsets on one input or two plausible groups stay distinct.
        key = uuid4()
        self.recent.append(
            _Group(key, audio.area, label, {audio.microphone}, start, end_ms)
        )
        return key


def _nearby(sound, video, zone: Zone | None, spatial: Spatial | None):
    timing = sound["timing"]
    if not video:
        return "sound_only", None, None
    if not timing or not timing["shared_playback"] or sound["validity"] != "current":
        return "uncertain", None, None

    midpoint, radius = timing["observed_ms"], timing["placement_ms"]
    candidates = []
    uncertain = False
    for row in video:
        if row["camera"] != sound["camera"] or row["epoch"] != sound["epoch"]:
            continue
        if zone and row["kind"] == "object":
            left, _, right, bottom = row["box"]
            foot = ((left + right) / 2, bottom)
            point = spatial.project(*foot) if spatial else foot
            if point is None or not zone.contains(*point):
                continue
        stamp = row["timing"]
        if not stamp or stamp["uncertainty_ms"] is None:
            uncertain = True
            continue
        delta = stamp["observed_ms"] - midpoint
        error = stamp["uncertainty_ms"]
        if abs(delta) > radius + error:
            continue
        if row["kind"] == "gap":
            return "gap", None, None
        # Withhold a link if the frame could lie outside the window.
        if abs(delta) + error > radius:
            uncertain = True
            continue
        candidates.append((row, delta))
    if uncertain:
        return "uncertain", None, None
    if not candidates:
        return "sound_only", None, None
    if len({row["member_id"] for row, _ in candidates}) > 1:
        return "ambiguous", None, None
    nearest, delta = min(candidates, key=lambda pair: abs(pair[1]))
    return "nearby", nearest["id"], delta


def sound_context(observations, camera: Camera):
    """Recompute from this revision's members, including changes after a split."""
    zone = None
    if camera.audio.zone:
        zone = next(z for z in camera.zones if z.id == camera.audio.zone)
    video = [o for o in observations if o["kind"] in ("object", "gap")]
    results = []
    for sound in observations:
        if sound["kind"] == "sound":
            status, sighting, delta = _nearby(sound, video, zone, camera.spatial)
            results.append(
                {
                    "sound_id": sound["id"],
                    "status": status,
                    "sighting_id": sighting,
                    "offset_ms": delta,
                }
            )
    return results
