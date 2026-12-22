"""Compare on copied frames, preserving the one legacy trigger pipeline."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import camera_shadow
import cv2
import ha_snapshot
import mqtt_bridge
import numpy as np
import pipeline
import pytest

pytestmark = pytest.mark.asyncio
TOKEN = "s" * 48


class Request:
    def __init__(self, status):
        self.status = status

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        pass

    async def json(self):
        return {"ticket": str(uuid4())}


async def test_one_real_burst_per_trigger_with_shadow_disconnect_and_switch_back(
    monkeypatch,
    tmp_path,
):
    (tmp_path / "mirror").write_text(TOKEN)
    config = tmp_path / "bindings.json"
    config.write_text(json.dumps({"camera.test": "trial", "camera.other": "trial"}))
    assert not camera_shadow.Mirror.load(tmp_path).bindings
    config.write_text(json.dumps({"camera.test": "trial"}))
    mirror = camera_shadow.Mirror.load(tmp_path)
    assert mirror.begin("camera.other") is None
    client = Mock()
    calls = []
    fail = False

    def post(url, **kwargs):
        assert url.startswith("http://camera-shadow:6070/v1/legacy/trial/")
        assert not kwargs["allow_redirects"]
        calls.append((url.split("/")[-1], kwargs))
        if fail:
            raise TimeoutError
        return Request(200 if url.endswith("begin") else 204)

    client.post = post
    client.get = Mock(return_value=Request(200))
    photo = cv2.imencode(".jpg", np.full((600, 1200, 3), 80, dtype=np.uint8))[1]
    client.get.return_value.read = AsyncMock(return_value=photo.tobytes())
    context = AsyncMock()
    context.__aenter__.return_value = client
    monkeypatch.setattr(
        camera_shadow.aiohttp, "ClientSession", Mock(return_value=context)
    )
    monkeypatch.setattr(ha_snapshot, "HAOS_URL", "http://synthetic.invalid")
    monkeypatch.setattr(ha_snapshot, "HAOS_TOKEN", "private")
    learning = Mock()

    async def process(camera, event_id, mirror, **kwargs):
        await ha_snapshot.capture_burst(camera, 1, 0, mirror=mirror)
        if mirror:
            mirror.rejected("low_sharpness")
        learning(event_id)
        return SimpleNamespace(outcome="no_face", person_name="private")

    bridge = mqtt_bridge.FaceMqttBridge()
    monkeypatch.setattr(pipeline, "process_event", process)
    delivery = AsyncMock()
    monkeypatch.setattr(bridge, "_publish_result", delivery)
    for i, mode in enumerate(("legacy", "shadow", "disconnect", "legacy"), 1):
        fail = mode == "disconnect"
        bridge._mirror = mirror if mode != "legacy" else camera_shadow.Mirror({}, "")
        await bridge._dispatch(
            "haven/face/trigger/camera.test",
            json.dumps({"event_id": f"test_{i}"}).encode(),
        )
        if mode != "legacy":
            await asyncio.wait_for(mirror.task, 2)
        assert client.get.call_count == learning.call_count == delivery.await_count == i
    assert [action for action, _ in calls] == ["begin", "frame", "finish", "begin"]
    assert len(calls[1][1]["data"]) == 960 * 480 * 3
    assert calls[2][1]["headers"]["X-Outcome"] == "no_face"
    assert calls[2][1]["headers"]["X-Rejection"] == "blur"
    assert "private" not in str(calls)
    assert mirror.skipped == 1


async def test_blocked_mirror_skips_duplicate_and_stop_clears_pending(monkeypatch):
    mirror = camera_shadow.Mirror({"camera.test": "trial"}, TOKEN)
    blocked = AsyncMock()
    started = asyncio.Event()

    async def wait():
        started.set()
        await asyncio.Event().wait()

    blocked.__aenter__.side_effect = wait
    monkeypatch.setattr(
        camera_shadow.aiohttp, "ClientSession", Mock(return_value=blocked)
    )
    burst = mirror.begin("camera.test")
    await started.wait()
    assert mirror.begin("camera.test") is None
    burst.offer(object())
    burst.offer(object())
    await mirror.stop()
    assert burst.closed and burst.pending is None


async def test_only_categorical_rejections_leave_pipeline():
    burst = camera_shadow.Burst()
    assert burst.rejection == "none"
    for reason, category in (("small_crop", "too_small"), ("conflicting_views", "ambiguous"),
                             ("below_review_floor", "below_review"), ("private", "other")):
        burst.rejected(reason)
        assert burst.rejection == category
