"""FOV-aware camera enrollment (issue #55).

A single full-frame pass downscales a 7680x2160 Reolink panorama ~6x at
DET_SIZE, shrinking faces below the detector's floor, so
`POST /api/people/{id}/enroll-from-camera` tiles `panoramic_dual_lens`
frames before InsightFace. All three seeded cameras in `db.CAMERA_SEED_SQL`
are panoramic.

Same house style as `test_tiling.py` / `test_person_delete_cleanup.py`:
pure-function, no GPU / Postgres / Qdrant. `embedder.detect_and_embed` is
faked per test so we control exactly which faces "appear" at which frame
width, and the async endpoints are driven with `asyncio.run`.
"""

import asyncio
import uuid
from types import SimpleNamespace

import numpy as np
import pytest

import config
import pipeline
from api import people
from models import EnrollFromCameraRequest


PANO_CAMERA = "camera.front_duo_3_clear"

# A 4000-wide frame splits at half (2000) with 5% overlap → both tiles are
# 2200 wide, the right one starting at x=1800. Mirrors test_tiling.py.
FULL_W = 4000
TILE_W = 2200
RIGHT_OFFSET = 1800
FRAME_H = 200


# ---- fakes ---------------------------------------------------------------


def _make_face(bbox, det_score=0.9, embedding=None):
    """Mimic the insightface Face surface enrollment touches."""
    if embedding is None:
        embedding = [1.0, 0.0, 0.0, 0.0]
    return SimpleNamespace(
        bbox=np.array(bbox, dtype=np.float32),
        kps=None,
        det_score=float(det_score),
        normed_embedding=np.array(embedding, dtype=np.float32),
    )


def _make_detector(returns_by_width):
    """Fake `embedder.detect_and_embed` keyed by the width of the array it is
    handed, so a test can say "nothing is visible in the full 4000px frame,
    but there is a face in the 2200px tile" — precisely the condition tiling
    was added for.

    `returns_by_width` maps width → list of face-lists, consumed in call
    order for that width. Unlisted widths (and exhausted scripts) yield no
    faces. `.calls` records the width of every call in order.
    """
    calls: list[int] = []
    seen: dict[int, int] = {}

    def fake(frame):
        w = int(frame.shape[1])
        calls.append(w)
        idx = seen.get(w, 0)
        seen[w] = idx + 1
        script = returns_by_width.get(w, [])
        return list(script[idx]) if idx < len(script) else []

    fake.calls = calls
    return fake


def _install(monkeypatch, detector, *, fov_type="panoramic_dual_lens"):
    """Wire a fake detector + flat quality score + camera row into pipeline."""
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", detector)
    # Well above QUALITY_FLOOR (0.40) — these tests are about *finding* the
    # face, not about the quality policy.
    monkeypatch.setattr(pipeline, "score_face", lambda frame, face: 0.8)

    async def _get_camera(entity_id):
        if fov_type is None:
            return None
        return {"entity_id": entity_id, "fov_type": fov_type}

    monkeypatch.setattr(pipeline.db, "get_camera", _get_camera)


# ---- resolve_fov_type ----------------------------------------------------


def test_resolve_fov_type_defaults_to_standard_for_null_camera(monkeypatch):
    assert asyncio.run(pipeline.resolve_fov_type(None)) == "standard"


def test_resolve_fov_type_reads_the_camera_row(monkeypatch):
    async def _get_camera(entity_id):
        return {"entity_id": entity_id, "fov_type": "panoramic_dual_lens"}

    monkeypatch.setattr(pipeline.db, "get_camera", _get_camera)
    assert (
        asyncio.run(pipeline.resolve_fov_type(PANO_CAMERA)) == "panoramic_dual_lens"
    )


# ---- enroll-from-camera --------------------------------------------------


def test_enroll_from_camera_tiles_panoramic_burst(monkeypatch, tmp_path):
    """The burst path takes a list of frames rather than one saved frame, but
    needs the same tiling. Pre-fix this raised 422 'no face cleared quality
    floor' for every panoramic camera."""
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    subject = _make_face([100, 20, 300, 120], embedding=[1.0, 0.0, 0.0, 0.0])
    # Two frames × two tiles = four calls; only the second frame's left tile
    # actually resolves the face.
    detector = _make_detector({TILE_W: [[], [], [subject], []]})
    _install(monkeypatch, detector)

    person_id = uuid.uuid4()
    frames = [np.zeros((FRAME_H, FULL_W, 3), dtype=np.uint8) for _ in range(2)]

    async def _get_person(_id):
        return {"id": person_id, "name": "Ada"}

    async def _capture_burst(**kwargs):
        return frames

    enrolled: list[dict] = []

    async def _persist(**kwargs):
        enrolled.append(kwargs)
        return {"row": {"id": uuid.uuid4()}, "qdrant_point_id": uuid.uuid4()}

    monkeypatch.setattr(people.db, "get_person", _get_person)
    monkeypatch.setattr(people.ha_snapshot, "capture_burst", _capture_burst)
    monkeypatch.setattr(people, "_persist_enrollment", _persist)

    result = asyncio.run(
        people.enroll_from_camera(
            EnrollFromCameraRequest(camera=PANO_CAMERA), person_id
        )
    )

    assert detector.calls == [TILE_W, TILE_W, TILE_W, TILE_W]
    assert result.faces_kept == 1
    assert result.frames_processed == 2
    assert result.quality_score == pytest.approx(0.8)
    # Enrolled from frame index 1 — the frame the face was actually found in.
    assert len(enrolled) == 1
    assert enrolled[0]["evidence"].subject.frame_index == 1


def test_enroll_from_camera_standard_stays_single_pass(monkeypatch, tmp_path):
    """Guard-rail: a standard camera's burst is detected frame-by-frame, one
    call per frame, no tiling."""
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    detector = _make_detector({FULL_W: [[], [_make_face([10, 10, 60, 60])]]})
    _install(monkeypatch, detector, fov_type="standard")

    person_id = uuid.uuid4()
    frames = [np.zeros((FRAME_H, FULL_W, 3), dtype=np.uint8) for _ in range(2)]

    async def _get_person(_id):
        return {"id": person_id, "name": "Ada"}

    async def _capture_burst(**kwargs):
        return frames

    async def _persist(**kwargs):
        return {"row": {"id": uuid.uuid4()}, "qdrant_point_id": uuid.uuid4()}

    monkeypatch.setattr(people.db, "get_person", _get_person)
    monkeypatch.setattr(people.ha_snapshot, "capture_burst", _capture_burst)
    monkeypatch.setattr(people, "_persist_enrollment", _persist)

    result = asyncio.run(
        people.enroll_from_camera(
            EnrollFromCameraRequest(camera="camera.doorbell"), person_id
        )
    )

    assert detector.calls == [FULL_W, FULL_W]
    assert result.faces_kept == 1
