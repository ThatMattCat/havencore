"""Generated views through the packaged camera client and private matcher."""

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import config
import pipeline
import pytest
import track_socket
from db import db
from haven_camera.face_socket import SocketMatcher
from haven_camera.face_views import Head

from tests.compare_quality import sample, scenarios
from tests.test_quality_gates import profiles
from tests.test_track_matcher import detect, gallery, hit, view


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("FACE_REC_TRACK_PROFILES", '{"panorama":"camera.demo"}')
    monkeypatch.setattr(config, "QUALITY_PROFILES", profiles())
    models = {}
    for task in ("detection", "recognition"):
        path = tmp_path / task
        path.write_bytes(task.encode())
        models[task] = SimpleNamespace(model_file=path)
    monkeypatch.setattr(pipeline.embedder, "_app", SimpleNamespace(models=models))
    return SocketMatcher(tmp_path)


def head(frame):
    return Head(**vars(view(frame)))


@pytest.mark.asyncio
async def test_private_best_view_late_clarity_and_revisions(
    client, tmp_path, monkeypatch, pool
):
    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    image = uuid4()
    await db.insert_face_image(
        image, person, "legacy.jpg", person, "upload", 0.9, False, None
    )
    query = gallery(monkeypatch, [hit(person)])
    async with track_socket.serve(tmp_path):
        assert client.healthy()
        for case, frame, face, *_ in scenarios():
            expected = {"tiny": "small_crop", "turned": "large_pose_angle"}
            if case in expected:
                detect(monkeypatch, [face])
                poor = await client.match("panorama", (head(frame),))
                assert (
                    poor.result.outcome == "no_face"
                    and poor.result.reason == expected[case]
                )
                assert not poor.result.person_id
        query.assert_not_called()
        clear, best = sample()
        small, tiny = sample(20, 20)
        detector = detect(monkeypatch, [tiny], [best], [])
        reply = await client.match("panorama", (head(small), head(clear), head(small)))
        assert reply.result.index == 1 and reply.result.person_id == person
        assert reply.result.box == (30, 20, 150, 140)
        assert reply.revisions == poor.revisions
        assert detector.call_count == 3
        assert await pool.fetchval("SELECT count(*) FROM face_detections") == 0
        assert [r["id"] for r in await db.list_all_face_images()] == [image]
        # Replacing an existing reference in place also changes the revision.
        await pool.execute("UPDATE face_images SET quality_score=.75")
        detect(monkeypatch, [])
        fresh = await client.match("panorama", (head(clear),))
        assert fresh.revisions.gallery != reply.revisions.gallery
        assert fresh.revisions.model == reply.revisions.model
    assert not client.healthy() and not client.path.exists()
    (tmp_path / "recognition").write_bytes(b"changed")
    async with track_socket.serve(tmp_path):
        detect(monkeypatch, [])
        changed = await client.match("panorama", (head(clear),))
        assert changed.revisions.model != fresh.revisions.model
        assert changed.revisions.gallery == fresh.revisions.gallery


@pytest.mark.asyncio
async def test_gallery_changed_during_inference_drops_reply(
    client, tmp_path, monkeypatch, pool
):
    await db.migrate()
    person = (await db.create_person("Example", "guest", None))["id"]
    await db.insert_face_image(
        uuid4(), person, "legacy.jpg", person, "upload", 0.9, False, None
    )
    clear, face = sample()
    gallery(monkeypatch, [hit(person)])
    detect(monkeypatch, [face])
    original = track_socket.TrackMatcher.match

    async def change(*args):
        reply = await original(*args)
        assert reply["person_id"] == person
        await pool.execute("DELETE FROM face_images")
        return reply

    monkeypatch.setattr(track_socket.TrackMatcher, "match", change)
    async with track_socket.serve(tmp_path):
        with pytest.raises(ValueError):
            await client.match("panorama", (head(clear),))
        assert await pool.fetchval("SELECT count(*) FROM face_images") == 0


@pytest.mark.asyncio
async def test_private_opt_in_and_input_bounds(client, tmp_path, monkeypatch):
    monkeypatch.delenv("FACE_REC_TRACK_PROFILES")
    async with track_socket.serve(tmp_path):
        assert not client.path.exists()
    for bad in (
        '{"demo":"camera.unbound"}',
        '{"demo":"camera.demo","demo":"camera.demo"}',
    ):
        monkeypatch.setenv("FACE_REC_TRACK_PROFILES", bad)
        with pytest.raises(ValueError):
            async with track_socket.serve(tmp_path):
                pytest.fail("invalid profile map was accepted")
    monkeypatch.setenv("FACE_REC_TRACK_PROFILES", '{"demo":"camera.demo"}')
    tmp_path.chmod(0o755)
    with pytest.raises(ValueError):
        async with track_socket.serve(tmp_path):
            pytest.fail("public directory was accepted")
    tmp_path.chmod(0o700)
    async with track_socket.serve(tmp_path):
        assert client.healthy()
        geometry = {"width": 1, "height": 1, "owner": [0, 0, 1, 1]}
        header = {
            "camera": "demo",
            "schema_version": 1,
            "request_id": str(uuid4()),
            "views": [geometry],
        }
        for bad in (
            {"camera": "unknown"},
            {"schema_version": 2},
            {"views": [geometry] * 4},
            {"views": [dict(geometry, width=4096, height=4096)]},
            {"views": [dict(geometry, owner=[0, 0, 2, 1])]},
            {"track": "private"},
        ):
            reader, writer = await asyncio.open_unix_connection(client.path)
            writer.write(json.dumps(header | bad).encode() + b"\n")
            # Reject the header before waiting for any pixels.
            assert await asyncio.wait_for(reader.read(), 0.5) == b""
            writer.close()


@pytest.mark.asyncio
async def test_lifespan_opens_only_the_local_socket(
    client, tmp_path, monkeypatch, pool
):
    from functools import partial
    from unittest.mock import AsyncMock, Mock

    import main

    monkeypatch.setattr(config, "MQTT_ENABLED", False)
    monkeypatch.setattr(main.embedder, "prepare", Mock())
    monkeypatch.setattr(main.vector_store, "ensure_collection", Mock())
    monkeypatch.setattr(db, "initialize", AsyncMock())
    monkeypatch.setattr(db, "close", AsyncMock())
    monkeypatch.setattr(main, "repair_reviews", AsyncMock())
    for method in ("restore_rescan", "stop_rescan"):
        monkeypatch.setattr(main.admin_api, method, AsyncMock())
    for method in ("start", "stop"):
        monkeypatch.setattr(main.sweeper, method, AsyncMock())
    monkeypatch.setattr(track_socket, "serve", partial(track_socket.serve, tmp_path))
    paths = {route.path for route in main.app.routes}
    async with main.lifespan(main.app):
        assert {route.path for route in main.app.routes} == paths
        assert not any("match" in path for path in paths)
        detect(monkeypatch, [])
        reply = await client.match("panorama", (head(sample()[0]),))
        assert reply.result.outcome == "no_face"
    db.close.assert_awaited_once()
    assert not client.path.exists()
