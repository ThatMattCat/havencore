"""Generated silent camera clips, a fake private visit and a recording Glimmer stub."""

import asyncio
import base64
import io
import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import UUID

import av
import pytest
from fastapi import HTTPException
from selene_agent.api import camera_visits as visits
from selene_agent.api import visit_models as wire
from selene_agent.autonomy import camera_movement as movement
from selene_agent.autonomy import camera_scenes as scenes
from selene_agent.autonomy.camera_rules import Context, Policy
from selene_agent.services.scene_media import select

START = datetime(2030, 1, 1, tzinfo=UTC)
VISIT, CLIP, MEMBER = (UUID(int=n) for n in (1, 2, 3))


def stamp(ms):
    return START + timedelta(milliseconds=ms)


def numbered(count=60, *, static=False, jump=False, sharp=None):
    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as output:
        stream = output.add_stream("libx264rgb", rate=10)
        stream.width, stream.height = 96, 64
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast", "tune": "zerolatency"}
        for i in range(count):
            frame = av.VideoFrame(96, 64, format="rgb24")
            pixel = bytes([0 if static else i, 80, 100])
            if i == sharp:
                frame.planes[0].update((bytes(12) + bytes([255]) * 12) * 12 * 64)
            else:
                frame.planes[0].update(pixel * 96 * 64)
            frame.pts = i + (10 if jump and i >= 20 else 0)
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))
    return data.getvalue()


def test_key_views_and_short_or_damaged_clips():
    clip = numbered()
    assert select(clip, 6000, 2579, "instant")["offsets"] == [2500]
    sharp = numbered(sharp=26)
    assert select(sharp, 6000, 2500, "view")["offsets"] == [2600]
    assert select(sharp, 6000, 2500, "instant")["offsets"] == [2500]
    pair = select(clip, 6000, 2500, "change")
    assert pair["offsets"] == [2000, 3000]
    assert len(pair["media"]) == 2
    assert len(select(numbered(static=True), 6000, 2500, "change")["media"]) == 1
    assert select(numbered(10), 1000, 999, "action")["offsets"] == [900]
    for at in (0, 5999):
        times = select(clip, 6000, at, "action")["offsets"]
        assert len(times) == 8 and at // 100 * 100 in times
    for data, duration in [
        (b"broken", 6000),
        (clip, 5999),
        (numbered(jump=True), 7000),
    ]:
        with pytest.raises(ValueError):
            select(data, duration, 0, "action")
    for ms, seconds in [(6000, 4), (-1, 4), (500, 17)]:
        with pytest.raises(ValueError):
            select(clip, 6000, ms, "action", seconds)


def observation(n, ms, kind="object", label="person", validity="current", **extra):
    return dict(
        id=UUID(int=n),
        camera="demo",
        member_id=MEMBER if kind == "object" else UUID(int=n + 100),
        observed_at=stamp(ms),
        kind=kind,
        label=label,
        validity=validity,
        **extra,
    )


def clip(n, start, end):
    return {
        "member_id": MEMBER,
        "evidence_id": UUID(int=n),
        "kind": "clip",
        "start_at": stamp(start),
        "end_at": stamp(end),
        "expires_at": stamp(60_000),
    }


@pytest.fixture
def source(monkeypatch):
    state = SimpleNamespace(
        allowed=True,
        revision=1,
        reads=[],
        requests=[],
        calls=0,
        clips=[clip(2, 0, 6000)],
        observations=[
            observation(
                10,
                2400,
                timing={"observed_ms": 9200},
                spatial=[
                    {
                        "kind": "crossing",
                        "line": "private",
                        "at_ms": 9000,
                        "direction": "positive_to_negative",
                    }
                ],
            ),
            observation(
                11, 4500, spatial=[{"kind": "stop", "zone": "path", "at_ms": 4200}]
            ),
            observation(
                12,
                2600,
                "sound",
                "knock",
                timing={"observed_ms": 9400.5, "shared_playback": True},
            ),
            observation(13, 2800, "sound", "bark"),
            observation(14, 5800, validity="late"),
        ],
        sound_context=[
            {"sound_id": UUID(int=12), "status": "nearby", "sighting_id": UUID(int=10)},
            {"sound_id": UUID(int=13), "status": "uncertain", "sighting_id": None},
        ],
    )

    async def check():
        if not state.allowed:
            visits.deny(403)

    state.reader = visits.Reader(
        wire.Access(
            visit_cameras=["demo"],
            clip_cameras=["demo"],
            sound_cameras=["demo"],
            people=False,
        ),
        check,
    )

    async def private(path, params, *, media_type="application/json", **kwargs):
        if path == f"/visits/{VISIT}":
            raw = {
                "schema_version": 1,
                "camera": "demo",
                "config_revision": 7,
                "visit_id": VISIT,
                "revision": state.revision,
                "state": "closed",
                "end_reason": "quiet",
                "observations": state.observations,
                "face_evidence": [],
                "clips": state.clips,
                "links": [],
                "sound_context": state.sound_context,
            }
            return json.dumps(raw, default=str).encode()
        assert path == f"/visits/{VISIT}/evidence/{CLIP}"
        assert params == {"camera": "demo", "revision": state.revision}
        assert media_type == "video/mp4"
        state.reads.append(path)
        return numbered()

    monkeypatch.setattr(visits, "_request", private)
    return state


async def plan(state):
    return await scenes.read_scene(state.reader, "demo", VISIT)


@pytest.mark.parametrize("shared", [False, None])
async def test_nearby_requires_positive_shared_clock_evidence(source, shared):
    timing = source.observations[2]["timing"]
    if shared is None:
        del timing["shared_playback"]
    else:
        timing["shared_playback"] = shared
    sounds = [m for m in (await plan(source)).moments if m.event == "sound"]
    assert len(sounds) == 2 and all(m.source is None for m in sounds)


async def test_projected_times_ownership_and_gaps(source):
    source.clips.append(clip(8, 20000, 26000))
    source.observations.append(
        observation(
            15, 22000, spatial=[{"kind": "exit", "at_ms": 24000, "zone": "path"}]
        )
    )
    scene = await plan(source)
    crossing, first, knock, bark, stop, departure, last = scene.moments
    assert crossing.at == stamp(2200) and crossing.direction == "positive_to_negative"
    assert first.mode == "view" and first.at == stamp(2400)
    assert knock.mode == "instant" and knock.source == first.source
    assert bark.source is None
    assert stop.mode == "change" and stop.zone == "path"
    assert departure.source == last.source and departure.source != first.source
    assert departure.at == stamp(22000)
    source.observations.append(observation(16, 3300, "gap", "coverage", "gap"))
    scene = await plan(source)
    assert scene.gaps == (stamp(3300),)
    assert all(not m.source for m in scene.moments[:-2])
    source.reader.access.sound_cameras.clear()
    source.reader.access.clip_cameras.clear()
    scene = await plan(source)
    assert not any(m.source or m.event == "sound" for m in scene.moments)
    result = await scenes.SceneQueue(busy=lambda: False).describe(
        source.reader,
        scene,
        scene.moments[0],
        policy_revision=1,
    )
    assert result == scenes.Result(replace(crossing, source=None), "no_evidence")
    assert not source.reads


def reply(appearance="moving", ms=2200, evidence=CLIP, **extra):
    return json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {
                        "content": json.dumps(
                            {
                                "evidence_id": str(evidence),
                                "at_ms": ms,
                                "appearance": appearance,
                            }
                        ),
                        **extra,
                    },
                }
            ]
        }
    ).encode()


@pytest.fixture
def local(monkeypatch, source):
    source.reply = reply()
    source.status = 200

    class Session:
        def __init__(self, **opts):
            assert opts == {"trust_env": False, "auto_decompress": False}
            self.content = self
            self.status = source.status
            self.content_type = "application/json"

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        def post(self, url, *, json, allow_redirects, timeout):
            assert url == "http://vllm:8000/v1/chat/completions"
            assert not allow_redirects and timeout.total <= 20
            assert json["model"] == "meta-models/Muse-Glimmer-1.5-30B"
            assert "tools" not in json and len(json["messages"]) == 1
            source.requests.append(json["messages"][0]["content"])
            return self

        async def iter_chunked(self, size):
            yield source.reply

    monkeypatch.setenv("VISION_API_BASE", "https://external.invalid/")
    monkeypatch.setenv("HTTP_PROXY", "https://external.invalid/")
    monkeypatch.setattr(scenes.aiohttp, "ClientSession", Session)
    return source


async def test_authorized_clip_through_worker_and_pinned_transport(local):
    scene = await plan(local)
    queue = scenes.SceneQueue(busy=lambda: False)

    async def ask(index):
        return await queue.describe(
            local.reader, scene, scene.moments[index], policy_revision=1
        )

    result = await ask(0)
    assert result.status == "annotated" and result.hint.at_ms == 2200
    assert result.offsets == tuple(range(200, 4200, 500))
    video, text = local.requests[0]
    assert "private" not in text["text"] and "knock" not in text["text"]
    url = video["video_url"]["url"]
    assert url.startswith("data:video/mp4;base64,")
    with av.open(io.BytesIO(base64.b64decode(url.split(",")[1]))) as media:
        assert len(media.streams) == 1 and media.streams.video[0].average_rate == 2
        assert [
            f.to_ndarray(format="rgb24")[0, 0, 0] for f in media.decode(video=0)
        ] == [n // 100 for n in result.offsets]
    local.reply = reply("visible", 2600)
    assert (await ask(2)).hint.appearance == "visible"
    assert local.requests[1][0]["image_url"]["url"].startswith("data:image/png;base64,")
    local.reply = reply("stationary", 4000)
    assert (await ask(4)).hint.appearance == "stationary"
    assert [p["type"] for p in local.requests[2]] == ["image_url", "image_url", "text"]


@pytest.fixture
def fast(monkeypatch, source):
    async def select(scene, moment, mode, seconds):
        source.calls += 1
        return scenes.Selection((2200,), ("AA==",))

    monkeypatch.setattr(scenes, "_select", select)
    return source


@pytest.mark.parametrize(
    "bad",
    [
        b"bad",
        b"x" * 16385,
        reply(ms=2199),
        reply(evidence=MEMBER),
        reply("moving"),
        reply("unlock"),
        reply("visible", tool_calls=[{"name": "send"}]),
        reply("visible").replace(b"visible", b'visible\\", \\"name\\": \\"Sam'),
        b'{"choices":[{"message":null,"finish_reason":"stop"}]}',
    ],
)
async def test_invalid_hint_is_factual_only(local, fast, bad):
    scene = await plan(local)
    local.reply = bad
    result = await scenes.SceneQueue(busy=lambda: False).describe(
        local.reader, scene, scene.moments[0], policy_revision=1
    )
    assert result == scenes.Result(scene.moments[0], "unavailable")


async def movement_summary(state, queue=None):
    return await movement.summarize(
        state.reader,
        VISIT,
        movement.Profile(
            camera="demo",
            config_revision=7,
            policy_revision=3,
            boundary="private",
            inward="positive_to_negative",
        ),
        Policy(schema_version=1, delivery="dry_run", timezone="UTC", rules=()),
        Context(at=stamp(6000)),
        queue=queue,
    )


async def test_movement_uses_one_validated_appearance_or_facts_only(local):
    baseline = await movement_summary(local)
    assert [f.kind for f in baseline.findings] == ["arrival"]
    assert baseline.description is None and not local.reads
    assert (
        await movement_summary(local, scenes.SceneQueue(busy=lambda: True)) == baseline
    )
    assert not local.reads
    local.reply = reply("carrying", ms=2700)
    summary = await movement_summary(local, scenes.SceneQueue(busy=lambda: False))
    assert len(local.requests) == 1 and summary.findings == baseline.findings
    assert summary.description.at == stamp(2700)
    assert summary.description.observation_id == UUID(int=10)
    assert summary.description.evidence_id == CLIP
    assert "may be carrying" in summary.text and "delivery" not in summary.text
    local.reply = reply("carrying", ms=2701)
    assert (
        await movement_summary(local, scenes.SceneQueue(busy=lambda: False)) == baseline
    )
    assert len(local.requests) == 2
    local.reader.access.clip_cameras.clear()
    assert (
        await movement_summary(local, scenes.SceneQueue(busy=lambda: False)) == baseline
    )
    assert len(local.requests) == 2


@pytest.mark.parametrize("change", ["access", "revision", "evidence"])
async def test_movement_rechecks_after_description(local, fast, change):
    queue = scenes.SceneQueue(busy=lambda: False)
    describe = queue.describe
    local.reply = reply("carrying")

    async def changed(*args, **kwargs):
        assert kwargs == {"policy_revision": 3}
        result = await describe(*args, **kwargs)
        assert result.hint
        if change == "access":
            local.allowed = False
        elif change == "revision":
            local.revision += 1
        else:
            local.clips.clear()
        return result

    queue.describe = changed
    with pytest.raises(HTTPException):
        await movement_summary(local, queue)


async def test_budget_and_live_checks_before_cache_hits(local, fast):
    local.reply = reply("visible")
    scene = await plan(local)
    queue = scenes.SceneQueue(busy=lambda: False)

    async def ask(rev=1):
        return await queue.describe(
            local.reader, scene, scene.moments[0], policy_revision=rev
        )

    first, second = await asyncio.gather(ask(), ask())
    assert first == second and first.hint.appearance == "visible"
    assert len(local.requests) == 1
    assert (await ask(2)).hint and len(local.requests) == 2
    local.revision = 2
    with pytest.raises(HTTPException):
        await ask()
    scene = await plan(local)
    assert (await ask()).hint and len(local.requests) == 3
    local.status = 307
    assert (await ask(2)).status == "unavailable"
    assert (await ask(3)).status == "budget"
    assert len(local.requests) == 4
    local.clips.clear()
    with pytest.raises(HTTPException):
        await ask()


async def test_saturation_busy_cancel_timeout_and_recovery(monkeypatch, fast):
    scene = await plan(fast)
    busy = False
    queue = scenes.SceneQueue(busy=lambda: busy, capacity=2)
    entered, release = asyncio.Event(), asyncio.Event()

    async def slow(*args):
        entered.set()
        await release.wait()
        return scenes.Hint(evidence_id=CLIP, at_ms=2200, appearance="visible")

    monkeypatch.setattr(scenes, "_glimmer", slow)

    async def ask():
        return await queue.describe(
            fast.reader, scene, scene.moments[0], policy_revision=1
        )

    busy = True
    assert (await ask()).status == "busy" and not fast.calls
    busy = False
    task = asyncio.create_task(ask())
    await asyncio.wait_for(entered.wait(), 1)
    pending = asyncio.create_task(ask())
    await asyncio.sleep(0)
    assert (await ask()).status == "full" and fast.calls == 1
    for job in (pending, task):
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
    queue.timeout = 0.03
    assert (await ask()).status == "timeout"
    release.set()
    queue.timeout = 1
    assert (await ask()).hint and fast.calls == 3


async def test_revoke_during_inference(monkeypatch, fast):
    scene = await plan(fast)

    async def revoke(*args):
        fast.allowed = False
        return scenes.Hint(evidence_id=CLIP, at_ms=2200, appearance="visible")

    monkeypatch.setattr(scenes, "_glimmer", revoke)
    with pytest.raises(HTTPException) as denied:
        await scenes.SceneQueue(busy=lambda: False).describe(
            fast.reader, scene, scene.moments[0], policy_revision=1
        )
    assert denied.value.status_code == 403


async def test_recheck_before_dispatch_and_new_evidence(monkeypatch, local):
    queue = scenes.SceneQueue(busy=lambda: local.calls == 1)
    scene = await plan(local)

    async def prepare(*args):
        local.calls += 1
        await asyncio.sleep(0)
        return scenes.Selection((2200,), ("AA==",))

    monkeypatch.setattr(scenes, "_select", prepare)

    async def ask():
        return await queue.describe(
            local.reader, scene, scene.moments[0], policy_revision=1
        )

    local.reply = reply("visible")
    assert (await ask()).status == "busy"
    assert not local.requests
    local.calls += 1
    assert (await ask()).hint.evidence_id == CLIP
    local.clips = [clip(80, 0, 6000)]
    with pytest.raises(HTTPException):
        await ask()
    scene = await plan(local)
    local.reply = reply("visible", evidence=UUID(int=80))
    assert (await ask()).hint.evidence_id == UUID(int=80)
    assert len(local.requests) == 2
    local.clips[0]["expires_at"] = datetime(2000, 1, 1, tzinfo=UTC)
    with pytest.raises(HTTPException):
        await ask()


async def test_unavailable_media_and_removal_during_decode(monkeypatch, local):
    private = visits._request
    scene = await plan(local)
    queue = scenes.SceneQueue(busy=lambda: False)

    async def missing(path, params, **kwargs):
        if "/evidence/" in path:
            visits.deny(503)
        return await private(path, params, **kwargs)

    async def ask():
        return await queue.describe(
            local.reader, scene, scene.moments[0], policy_revision=1
        )

    monkeypatch.setattr(visits, "_request", missing)
    assert await ask() == scenes.Result(scene.moments[0], "unavailable")

    async def remove(*args):
        local.clips.clear()
        return scenes.Selection((2200,), ("AA==",))

    monkeypatch.setattr(scenes, "_select", remove)
    with pytest.raises(HTTPException):
        await ask()
    assert not local.requests


async def test_hint_evicted_at_source_expiry_even_without_another_read(local, fast):
    local.clips[0]["expires_at"] = datetime.now(UTC) + timedelta(seconds=1)
    local.reply = reply("visible")
    scene = await plan(local)
    queue = scenes.SceneQueue(busy=lambda: False)
    result = await queue.describe(
        local.reader, scene, scene.moments[0], policy_revision=1
    )
    budget = queue._budgets[("demo", VISIT)]
    assert result.hint and budget.results
    await asyncio.sleep(1.05)
    assert not budget.results and budget.attempts == 1
