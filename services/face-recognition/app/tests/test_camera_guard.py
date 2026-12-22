"""One legacy trigger at a time, and only during explicit switchback."""

import asyncio
import fcntl
from time import monotonic_ns
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import camera_guard
import mqtt_bridge
import pipeline
import pytest
import visit_erasure
from api import detections
from fastapi import HTTPException

ENTITY = "camera.entry"
TOPIC = "haven/face/trigger/" + ENTITY


@pytest.fixture
def guarded(monkeypatch, tmp_path):
    path = tmp_path / "erase"
    path.write_text("e" * 48)
    monkeypatch.setattr(visit_erasure, "_TOKEN", str(path))
    monkeypatch.setenv("FACE_REC_PILOT", f"entry {ENTITY} {uuid4().hex}")
    bridge = mqtt_bridge.FaceMqttBridge()
    bridge._publish_result = AsyncMock()
    result = SimpleNamespace(outcome="no_face")
    monkeypatch.setattr(pipeline, "process_event", AsyncMock(return_value=result))
    with camera_guard.serve(tmp_path):
        yield bridge


@pytest.mark.asyncio
async def test_competing_worker_manual_mqtt_and_bound_match(guarded, tmp_path):
    with pytest.raises(BlockingIOError), camera_guard.serve(tmp_path):
        pytest.fail("a second guard cannot replace the first")
    with (tmp_path / "capture.lock").open("wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        run = uuid4()
        lock.write(run.hex.encode())
        lock.flush()
        await guarded._dispatch(TOPIC, b"{}")
        for name in (ENTITY, ENTITY + "?other", "camera.%65ntry", "other/../" + ENTITY):
            with pytest.raises(HTTPException) as error:
                await detections.trigger(name)
            assert error.value.status_code == 409
        pipeline.process_event.assert_not_called()
        guarded._publish_result.assert_not_called()
        camera_guard.check_match("entry", run)
        for wrong in (None, uuid4()):
            with pytest.raises(camera_guard.Inactive):
                camera_guard.check_match("entry", wrong)
        with pytest.raises(ValueError):
            camera_guard.check_profiles({"entry": "camera.other"})
        await detections.trigger("camera.other")
    with pytest.raises(camera_guard.Inactive):
        camera_guard.check_match("entry", run)
    # Losing the pilot lock never enables a fallback burst.
    await guarded._dispatch(TOPIC, b"{}")
    assert pipeline.process_event.await_count == 1


@pytest.mark.asyncio
async def test_legacy_queue_generation_and_in_flight_switch(guarded, tmp_path):
    guarded._loop = asyncio.get_running_loop()
    guarded._queue = asyncio.Queue()
    guarded._on_message(
        None, None, SimpleNamespace(topic=TOPIC, payload=b"{}", retain=False)
    )
    queued = await guarded._queue.get()
    run = uuid4().hex
    started = monotonic_ns()

    async def permit(reader, writer):
        instance = camera_guard._active.instance
        writer.write(instance + f" {run} {started}\n".encode())
        writer.close()

    async with await asyncio.start_unix_server(permit, tmp_path / "legacy.sock"):
        await guarded._dispatch(*queued)
        await guarded._dispatch(TOPIC, b"{}", retained=True)
        pipeline.process_event.assert_not_called()
        await guarded._dispatch(TOPIC, b"{}")
        await detections.trigger(ENTITY)
        assert pipeline.process_event.await_count == 2
        guarded._publish_result.assert_awaited_once()

        async def switch(**kwargs):
            nonlocal run
            with pytest.raises(HTTPException):
                await detections.trigger(ENTITY)
            with (
                (tmp_path / "capture.lock").open("rb") as lock,
                pytest.raises(BlockingIOError),
            ):
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run = uuid4().hex
            return SimpleNamespace(outcome="no_face")

        pipeline.process_event.side_effect = switch
        await guarded._dispatch(TOPIC, b"{}")
        guarded._publish_result.assert_awaited_once()
        assert pipeline.process_event.await_count == 3


@pytest.mark.asyncio
async def test_permission_lost_during_burst_skips_match_and_storage(monkeypatch):
    from datetime import UTC, datetime
    from unittest.mock import Mock

    monkeypatch.setattr(pipeline.db, "get_camera", AsyncMock(return_value=None))
    monkeypatch.setattr(
        pipeline.ha_snapshot, "capture_burst", AsyncMock(return_value=[object()])
    )
    monkeypatch.setattr(pipeline, "select_best_face", Mock())
    monkeypatch.setattr(pipeline, "_save_snapshot", Mock())
    with pytest.raises(camera_guard.Inactive):
        await pipeline.process_event(
            ENTITY,
            uuid4(),
            datetime.now(UTC),
            recheck=AsyncMock(side_effect=camera_guard.Inactive),
        )
    pipeline.select_best_face.assert_not_called()
    pipeline._save_snapshot.assert_not_called()
