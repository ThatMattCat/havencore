"""Exercise the camera contract against real quality, gallery ranking and SQL."""

import asyncio
from datetime import UTC, datetime
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import uuid4

import config
import matching
import numpy as np
import pipeline
import pytest
from db import db
from track_matcher import TrackMatcher

from tests.compare_quality import sample, scenarios
from tests.test_quality_gates import profiles


@pytest.fixture
def matcher(monkeypatch):
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    monkeypatch.setattr(pipeline.embedder, "_app", Mock())
    return TrackMatcher({"panorama": "camera.demo"})


def view(frame, owner=(0, 0, 192, 160)):
    return SimpleNamespace(width=192, height=160, owner=owner, rgb=frame[:, :, ::-1].tobytes())


def detect(monkeypatch, *groups):
    stub = Mock(side_effect=[*groups, AssertionError("extra call")])
    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", stub)
    return stub


def gallery(monkeypatch, *results):
    query = Mock(side_effect=[*results, AssertionError("unexpected gallery query")])
    monkeypatch.setattr(matching.vector_store, "query", query)
    return query


def hit(person, score=0.81, **fields):
    return SimpleNamespace(id=person, score=score, payload=dict(person_id=str(person), **fields))


@pytest.mark.asyncio
async def test_camera_contract_late_clear_best_region_and_no_writes(matcher, monkeypatch, pool):
    # test.sh mounts the camera package read-only to check both halves of v1.
    from haven_camera.face_views import Head, Reply

    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    image = uuid4()
    await db.insert_face_image(image, person, "legacy.jpg", person, "upload", .9, False, None)
    query = gallery(monkeypatch, [hit(person)], [hit(person, 0.76)])
    for case, frame, face, *_ in scenarios():
        expected = {
            "tiny": "small_crop",
            "turned": "large_pose_angle",
            "blurred": "low_sharpness",
            "covered_eyes": "missing_landmarks",
            "miss": "not_detected",
        }
        if case in expected:
            detect(monkeypatch, [face] if face else [])
            reply = Reply.model_validate(await matcher.match("panorama", (view(frame),)))
            assert reply.outcome == "no_face" and reply.reason == expected[case]
    query.assert_not_called()

    ir, tiny = sample(85)
    clear, best = sample()
    clear[0, 0] = [25, 55, 135]
    smaller, other = sample(100)
    other.normed_embedding = np.array([0.8, 0.6])
    detector = detect(monkeypatch, [tiny], [best], [other])
    views = tuple(Head(**vars(view(frame))) for frame in (ir, clear, smaller))
    reply = Reply.model_validate(await matcher.match("panorama", views))
    reply.validate_for(views)
    assert np.array_equal(detector.call_args_list[1].args[0], clear)
    assert reply.outcome == "identified" and reply.person_id == person
    assert reply.similarity == 0.76 and reply.index == 1 and reply.box == (30, 20, 150, 140)
    assert [c.args[0].tolist() for c in query.call_args_list] == [[1.0, 0.0], [0.8, 0.6]]
    assert not await pool.fetchval("SELECT count(*) FROM face_detections")
    assert [r["id"] for r in await db.list_all_face_images()] == [image]


@pytest.mark.asyncio
async def test_seam_and_guest_reach_gallery_separately(matcher, monkeypatch, pool):
    from haven_camera.domain import Detection
    from haven_camera.face_views import Calibration, Reply, extract
    from haven_camera.video import Picture

    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    await db.insert_face_image(uuid4(), person, "legacy.jpg", person, "upload", .9, False, None)
    query = gallery(monkeypatch, [hit(person)], [])
    frame, resident = sample()
    _, guest = sample()
    guest.normed_embedding = np.array([0.0, 1.0])
    detect(monkeypatch, [resident], [guest])
    panorama = np.zeros((1024, 2048, 3), dtype=np.uint8)
    for center in (1024, 1536):
        panorama[88:248, center - 100 : center + 92] = frame
    now = datetime(2030, 1, 1, tzinfo=UTC)
    main = Picture(
        ("panorama", "main"), 1, 1, 0, now, now, 1, object(), 2048, 1024, panorama.tobytes()
    )
    plane = Calibration(camera="panorama", sub=(512, 256), main=(2048, 1024))
    results = []
    for center in (1024, 1536):
        box = ((center - 80) / 2048, 128 / 1024, (center + 80) / 2048, 528 / 1024)
        region, owner = plane.region(Detection("person", 0.91, box))
        views = (extract(main, region, owner),)
        reply = Reply.model_validate(await matcher.match("panorama", views))
        reply.validate_for(views)
        results.append(reply)
    assert [r.person_id for r in results] == [person, None]
    assert [r.passes_review_floor for r in results] == [False, True]
    assert [c.args[0].tolist() for c in query.call_args_list] == [[1.0, 0.0], [0.0, 1.0]]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case", ["second", "padding", "different", "conflict", "tie", "deleted", "stale"]
)
async def test_ambiguous_or_outdated_views_abstain(matcher, monkeypatch, pool, case):
    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    frame, first = sample()
    _, other = sample()
    other.normed_embedding = np.array([0.0, 1.0] if case == "different" else [0.8, 0.6])
    first_hits = {
        "tie": [hit(person), hit(uuid4(), 0.80)],
        "deleted": [hit(uuid4())],
        "stale": [hit(person, face_image_id=str(uuid4()))],
    }.get(case, [hit(person)])
    query = gallery(monkeypatch, first_hits, [] if case == "conflict" else first_hits)
    detect(monkeypatch, [first], [other, first] if case == "second" else [other])
    second = view(frame, (100, 0, 192, 160)) if case == "padding" else view(frame)
    reply = await matcher.match("panorama", (view(frame), second))
    expected = {
        "conflict": "conflicting_views",
        "tie": "ambiguous_identity",
        "deleted": "gallery_changed",
        "stale": "gallery_changed",
    }
    assert reply == {"outcome": "uncertain", "reason": expected.get(case, "ambiguous_subject")}
    if case not in expected:
        query.assert_not_called()


@pytest.mark.asyncio
async def test_miss_respects_review_floor_and_requires_calibration(matcher, monkeypatch):
    with pytest.raises(ValueError):
        TrackMatcher({"panorama": "camera.unconfigured"})
    frame, face = sample()
    query = gallery(monkeypatch, [], [])
    detect(monkeypatch, [face], [face], [face])
    views = (view(frame), view(frame))
    for batch in ((), views * 2):
        with pytest.raises(ValueError):
            await matcher.match("panorama", batch)
    with pytest.raises(ValueError):
        await matcher.match("unbound", views)
    reply = await matcher.match("panorama", views)
    assert reply["outcome"] == "unmatched" and reply["passes_review_floor"]
    assert query.call_count == 1
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles(review_floor=0.99))
    reply = await matcher.match("panorama", views[:1])
    assert reply["outcome"] == "unmatched" and not reply["passes_review_floor"]


@pytest.mark.asyncio
async def test_cancelled_native_work_keeps_its_slot_without_blocking_loop(matcher, monkeypatch):
    started, release = Event(), Event()

    def blocked(_):
        started.set()
        assert release.wait(5)
        return []

    monkeypatch.setattr(pipeline.embedder, "detect_and_embed", blocked)
    views = (view(sample()[0]),)
    job = asyncio.create_task(matcher.match("panorama", views))
    try:
        assert await asyncio.to_thread(started.wait, 2)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        with pytest.raises(BlockingIOError):
            await matcher.match("panorama", views)
    finally:
        release.set()
    async with asyncio.timeout(2):
        while matcher._work is not None:
            await asyncio.sleep(0.01)
    assert await matcher.match("panorama", views) == {
        "outcome": "no_face",
        "reason": "not_detected",
    }
