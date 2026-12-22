"""Fixed synthetic boxes with subject labels kept outside the tracker."""

import json
from datetime import datetime, timedelta, timezone
from itertools import count
from uuid import UUID

from .association import ByteTrack, Overlap
from .detection import Scan
from .domain import Detection, Manifest
from .scenario import OBJECTS
from .tracking import Tracker
from .video import Timestamp

START = datetime(2030, 1, 1, tzinfo=timezone.utc)
PRODUCER = Manifest("fixture", 1, OBJECTS, "normalized xyxy", "tracking-fixture-v1")


def box(center: float, label: str = "person", score: float = 0.9) -> Detection:
    return Detection(label, score, (center - 0.1, 0.2, center + 0.1, 0.8))


def cases():
    # Sorted left to right. The two subjects pass each other between samples.
    yield (
        "crossing",
        [
            (0, {"a": box(0.23), "b": box(0.77)}),
            (200, {"a": box(0.32), "b": box(0.68)}),
            (400, {"a": box(0.41), "b": box(0.59)}),
            (800, {"b": box(0.41), "a": box(0.59)}),
            (1000, {"b": box(0.32), "a": box(0.68)}),
        ],
    )
    yield (
        "occlusion",
        [
            (i * 200, {"car": box(0.2 + 0.08 * i, "vehicle")} if i != 3 else {})
            for i in range(6)
        ],
    )
    yield (
        "stop",
        [
            (0, {"a": box(0.2)}),
            (200, {"a": box(0.28)}),
            (400, {"a": box(0.36)}),
            (600, None),
            (800, None),
            (1000, {"a": box(0.36)}),
            (2000, {"a": box(0.36)}),
        ],
    )
    yield (
        "weak",
        [
            (0, {"cat": box(0.2, "animal")}),
            (200, {"cat": box(0.28, "animal")}),
            (
                400,
                {"cat": box(0.36, "animal", 0.54), "noise": box(0.8, "animal", 0.51)},
            ),
            (600, {"cat": box(0.44, "animal")}),
        ],
    )
    yield (
        "merged",
        [
            (0, {"a": box(0.23), "b": box(0.77)}),
            (200, {"a": box(0.32), "b": box(0.68)}),
            (400, {"a": box(0.41), "b": box(0.59)}),
            (600, {"merged": box(0.5)}),
            (800, {"b": box(0.41), "a": box(0.59)}),
            (1000, {"b": box(0.32), "a": box(0.68)}),
        ],
    )


def compare() -> dict:
    results = {}
    for adapter in (Overlap(), ByteTrack()):
        ids = count(1)
        counts = {
            "subjects": 0,
            "boxes": 0,
            "missed": 0,
            "switches": 0,
            "splits": 0,
            "mixed_tracks": 0,
            "identity_keys": 0,
            "mixed_keys": 0,
            "false_starts": 0,
            "merged_abstentions": 0,
        }
        for _, frames in cases():
            session = object()
            tracker = Tracker(
                "demo", adapter, next_id=lambda ids=ids: UUID(int=next(ids))
            )
            last_id, owners, keys = {}, {}, {}
            subjects = set()
            for seq, (ms, truth) in enumerate(frames, 1):
                at = START + timedelta(milliseconds=ms)
                source = Timestamp(("demo", "sub"), 1, seq, ms, at, at, 1, session)
                rows = tuple((truth or {}).values())
                scan = Scan(
                    source,
                    PRODUCER,
                    "quiet" if truth is None else "motion",
                    int(truth is not None),
                    rows,
                )
                result = tracker.update(scan)
                for subject, hit in zip(truth or {}, result.associations, strict=True):
                    if subject == "noise":
                        counts["false_starts"] += hit.track is not None
                    elif subject == "merged":
                        counts["merged_abstentions"] += hit.reason == "ambiguous"
                    else:
                        subjects.add(subject)
                        counts["boxes"] += 1
                        if hit.track is None:
                            counts["missed"] += 1
                            continue
                        key = hit.track.track_id
                        if subject in last_id and last_id[subject] != key:
                            counts["switches" if key in owners else "splits"] += 1
                        last_id[subject] = key
                        owners.setdefault(key, set()).add(subject)
                        if hit.identity_key:
                            keys.setdefault(hit.identity_key, set()).add(subject)
            counts["subjects"] += len(subjects)
            counts["mixed_tracks"] += sum(len(labels) > 1 for labels in owners.values())
            counts["identity_keys"] += len(keys)
            counts["mixed_keys"] += sum(len(labels) > 1 for labels in keys.values())
        results[adapter.manifest.adapter_id] = counts
    return results


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2))
