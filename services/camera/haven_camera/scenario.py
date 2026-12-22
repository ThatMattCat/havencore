"""Strict, bounded JSON input for synthetic logic replay."""

import json
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Literal, NamedTuple, get_args

from .domain import Detection, Frame, Packet, Payload, Signal

MAX_BYTES = 1_048_576
ObjectClass = Literal["person", "animal", "vehicle", "package"]
OBJECTS = get_args(ObjectClass)
HAClass = Literal["motion", "person", "animal", "vehicle", "doorbell", "contact"]
HA_CLASSES = get_args(HAClass)
SoundClass = Literal[
    "knock", "bark", "impact", "alarm", "horn", "glass_break", "loud_change"
]
SOUNDS = get_args(SoundClass)
CLASSES = {"object": OBJECTS, "ha": HA_CLASSES, "sound": SOUNDS}


class ScenarioError(ValueError):
    """A fixed diagnostic safe to show without echoing input values."""


class ScheduledPacket(NamedTuple):
    """One synthetic packet and its arrival offset on the fake clock."""

    at_ms: int
    packet: Packet


@dataclass(frozen=True)
class Scenario:
    """Validated schedule, recorded detector results and independent expectations."""

    seed: int
    config_revision: int
    start: datetime
    streams: tuple[tuple[ScheduledPacket, ...], ...]
    boxes: dict[str, tuple[Detection, ...]]
    expected: list[dict]


def _unique(pairs: list[tuple[str, object]]) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ScenarioError("duplicate field")
    return result


def _fields(obj: object, required: str, optional: str = "") -> None:
    keys = set(required.split())
    allowed = keys.union(optional.split())
    if not isinstance(obj, dict) or not keys <= obj.keys() <= allowed:
        raise ScenarioError("missing or unexpected field")


def _integer(value: object, minimum: int = 0, maximum: int = 2**31 - 1) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ScenarioError("invalid integer")
    return value


def _unit(value: object) -> float:
    if type(value) not in (float, int) or not 0 <= value <= 1:
        raise ScenarioError("invalid score or coordinate")
    return float(value)


def _label(value: object, kind: str) -> str:
    if not isinstance(value, str) or value not in CLASSES[kind]:
        raise ScenarioError("unsupported class")
    return value


def _detection(item: dict) -> Detection:
    _fields(item, "label score box")
    box = item["box"]
    if not isinstance(box, list) or len(box) != 4:
        raise ScenarioError("invalid box")
    left, top, right, bottom = map(_unit, box)
    if left >= right or top >= bottom:
        raise ScenarioError("empty or inverted box")
    return Detection(
        _label(item["label"], "object"),
        _unit(item["score"]),
        (left, top, right, bottom),
    )


def _stream(
    camera: str, events: list, start: datetime, boxes: dict[str, tuple[Detection, ...]]
) -> tuple[ScheduledPacket, ...]:
    if not isinstance(events, list) or not events:
        raise ScenarioError("empty or invalid stream")
    packets = []
    epoch = 1
    epoch_start = 0
    previous = 0
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            raise ScenarioError("invalid event")
        at = _integer(event.get("at_ms"), previous)
        observed = _integer(event.get("observed_ms", at), maximum=at)
        kind = event.get("kind")
        payload: Payload
        if kind == "frame":
            _fields(event, "at_ms kind detections", "observed_ms")
            if observed < epoch_start:
                raise ScenarioError("frame predates stream reset")
            entries = event["detections"]
            if not isinstance(entries, list) or len(entries) > 128:
                raise ScenarioError("invalid detections")
            ref = f"{camera}/{index}"
            boxes[ref] = tuple(map(_detection, entries))
            payload = Frame(ref)
        elif kind == "ha":
            _fields(event, "at_ms kind label source_event_id", "observed_ms")
            opaque = event["source_event_id"]
            if not isinstance(opaque, str) or not 1 <= len(opaque) <= 128:
                raise ScenarioError("invalid source event ID")
            payload = Signal("ha", _label(event["label"], kind), source_event_id=opaque)
        elif kind == "sound":
            _fields(event, "at_ms kind label score", "observed_ms")
            payload = Signal(
                "sound", _label(event["label"], kind), _unit(event["score"])
            )
        elif kind == "reset":
            _fields(event, "at_ms kind")
            epoch += 1
            epoch_start = at
            payload = "reset"
        else:
            raise ScenarioError("unsupported event kind")
        arrival = start + timedelta(milliseconds=at)
        captured = arrival - timedelta(milliseconds=at - observed)
        packets.append(ScheduledPacket(at, Packet(camera, epoch, captured, payload)))
        previous = at
    return tuple(packets)


def load_scenario(path: Path) -> Scenario:
    """Read a single self-contained fixture. Never follow references in it."""
    with path.open("rb") as file:
        data = file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ScenarioError("oversized scenario")
    doc = json.loads(data.decode("utf-8"), object_pairs_hook=_unique)
    _fields(
        doc, "schema_version backend seed config_revision start_utc streams expected"
    )
    if _integer(doc["schema_version"]) != 1 or doc["backend"] != "fixture":
        raise ScenarioError("unsupported version or backend")
    if not isinstance(doc["start_utc"], str) or not re.fullmatch(
        r"[0-9]{4}-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}:[0-9]{2}Z", doc["start_utc"]
    ):
        raise ScenarioError("invalid clock")
    start = datetime.strptime(doc["start_utc"], "%Y-%m-%dT%H:%M:%SZ").replace(
        tzinfo=timezone.utc
    )
    if not isinstance(doc["streams"], list) or not 1 <= len(doc["streams"]) <= 32:
        raise ScenarioError("invalid streams")
    cameras = set()
    streams = []
    boxes = {}
    for stream in doc["streams"]:
        _fields(stream, "camera events")
        camera = stream["camera"]
        if (
            not isinstance(camera, str)
            or not re.fullmatch("[a-z][a-z0-9_]{0,47}", camera)
            or camera in cameras
        ):
            raise ScenarioError("invalid or duplicate camera")
        cameras.add(camera)
        streams.append(_stream(camera, stream["events"], start, boxes))

    expected = doc["expected"]
    if not isinstance(expected, list):
        raise ScenarioError("invalid expectations")
    for row in expected:
        _fields(row, "at_ms camera epoch revision kind label")
        _integer(row["at_ms"])
        _integer(row["epoch"], 1)
        _integer(row["revision"], 1)
        if (
            not isinstance(row["camera"], str)
            or row["camera"] not in cameras
            or not isinstance(row["kind"], str)
            or row["kind"] not in CLASSES
        ):
            raise ScenarioError("invalid expected camera or kind")
        _label(row["label"], row["kind"])
    return Scenario(
        _integer(doc["seed"]),
        _integer(doc["config_revision"], 1),
        start,
        tuple(streams),
        boxes,
        expected,
    )
