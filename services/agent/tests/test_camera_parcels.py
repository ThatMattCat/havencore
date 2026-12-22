"""Synthetic v1 visits and lossless, silent doorstep clips. No notifications."""

import io
import json
from datetime import UTC, datetime, timedelta
from functools import cache
from uuid import UUID

import av
import numpy as np
import pytest
from fastapi import HTTPException

from selene_agent.api import camera_visits as visits
from selene_agent.api import visit_models as wire
from selene_agent.autonomy import camera_parcels as parcels

PROFILE = parcels.Profile(
    camera="demo",
    config_revision=7,
    policy_revision=2,
    approach_zone="door",
    region=(0.25, 0.25, 0.75, 0.75),
    clear_clip=UUID(int=201),
)
FIRST = UUID(int=101)
FOLLOW = parcels.FollowUp(
    item_id=FIRST, policy_revision=2, removal=True, weather_after_s=60
)


def at(s):
    return datetime(2030, 1, 1, tzinfo=UTC) + timedelta(seconds=s)


@cache
def movie(before, after):
    """The center 32 x 32 is the doorstep. Outside it lighting keeps changing."""
    data = io.BytesIO()
    with av.open(data, "w", format="mp4") as output:
        stream = output.add_stream("libx264rgb", rate=2)
        stream.width = stream.height = 64
        stream.pix_fmt = "rgb24"
        stream.options = {"crf": "0", "preset": "ultrafast", "tune": "zerolatency"}
        for i in range(12):
            pixels = np.full((64, 64, 3), 20 * i, dtype=np.uint8)
            step = pixels[16:48, 16:48]
            step[:] = (90, 100, 110)
            state = before if i < 3 else after if i >= 9 else "blocked"
            if state in ("box", "two", "other") or state == "brief" and i == 11:
                step[12:18, 4:12] = (180, 90, 50) if state != "other" else (50, 90, 180)
            if state in ("moved", "two"):
                step[14:20, 20:28] = (180, 90, 50)
            if state == "blocked":
                step[:, 3:26] = (25, 40, 35)
            if state == "dark":
                step[:] = 0
            if state == "glare":
                step[:] = 210
            frame = av.VideoFrame.from_ndarray(pixels, format="rgb24")
            frame.pts = i
            output.mux(stream.encode(frame))
        output.mux(stream.encode(None))
    return data.getvalue()


class Replay:
    def __init__(self):
        self.data = {}
        self.media = {}
        self.reads = []
        self.allowed = True
        self.reader = visits.Reader(
            wire.Access(
                visit_cameras=["demo"],
                clip_cameras=["demo"],
                sound_cameras=[],
                people=False,
            ),
            self.check,
        )

    async def check(self):
        if not self.allowed:
            visits.deny(403)

    def add(self, n, seconds, before, after, *, approach=True):
        uid, member, evidence = UUID(int=n), UUID(int=300 + n), UUID(int=200 + n)
        observations = []
        for index, event in enumerate(("entry", "exit")):
            t = 2 + index
            observations.append(
                {
                    "id": UUID(int=100 + n + index * 1000),
                    "camera": "demo",
                    "member_id": member,
                    "observed_at": at(seconds + t + 0.1),
                    "kind": "object",
                    "label": "person",
                    "validity": "current",
                    "timing": {"observed_ms": t * 1000 + 100},
                    "spatial": [{"kind": event, "at_ms": t * 1000, "zone": "door"}]
                    if approach
                    else [],
                }
            )
        self.data[uid] = {
            "camera": "demo",
            "schema_version": 1,
            "config_revision": 7,
            "visit_id": uid,
            "state": "closed",
            "end_reason": "quiet",
            "revision": 1,
            "observations": observations,
            "face_evidence": [],
            "links": [],
            "clips": [
                {
                    "member_id": member,
                    "evidence_id": evidence,
                    "kind": "clip",
                    "start_at": at(seconds),
                    "end_at": at(seconds + 6),
                    "expires_at": at(90000),
                }
            ],
        }
        self.media[evidence] = movie(before, after)
        return self.data[uid]

    async def request(self, path, params, *, media_type="application/json", **kwargs):
        _, collection, uid, *rest = path.split("/")
        assert collection == "visits"
        data = self.data[UUID(uid)]
        if not rest:
            return json.dumps(data, default=str).encode()
        assert rest[0] == "evidence" and media_type == "video/mp4"
        assert params == {"camera": "demo", "revision": data["revision"]}
        eid = UUID(rest[1])
        assert eid in [clip["evidence_id"] for clip in data["clips"]]
        self.reads.append(eid)
        return self.media[eid]

    async def report(self, seconds, profile=PROFILE, **options):
        options.setdefault("visit_ids", tuple(self.data))
        return await parcels.track(
            self.reader, profile, parcels.Review(at=at(seconds), **options)
        )


@pytest.fixture
def replay(monkeypatch):
    fixture = Replay()
    monkeypatch.setattr(visits, "_request", fixture.request)
    return fixture


def keys(report):
    return tuple(n.key for n in report.notices)


def kinds(report):
    return [f.kind for f in report.findings]


async def test_ordered_views_and_one_notice_per_item(replay):
    replay.add(2, 10, "box", "moved")
    first = replay.add(1, 0, "clear", "box")
    replay.add(3, 20, "moved", "moved", approach=False)
    ids = tuple(replay.data)
    result = await replay.report(26, visit_ids=(*ids, ids[1]))
    assert kinds(result) == ["delivery", "moved", "present"]
    arrival, moved, present = result.findings
    assert arrival.item_id == moved.item_id == present.item_id == FIRST
    assert arrival.before == parcels.View(PROFILE.clear_clip, at(1))
    assert arrival.after == parcels.View(PROFILE.clear_clip, at(5.5))
    assert arrival.observations == (FIRST, UUID(int=1101))
    assert present.at == at(25.5) and not present.observations
    assert keys(result) == (parcels.Key(item_id=FIRST, kind="delivery"),)
    assert "Possible delivery" in result.notices[0].text
    first["revision"] += 1
    assert not (await replay.report(26, previous=keys(result))).notices


async def test_obstruction_then_removal_and_an_independent_second_item(replay):
    replay.add(1, 0, "clear", "box")
    replay.add(2, 10, "box", "moved")
    replay.add(3, 60, "moved", "blocked")
    weather = parcels.Weather(at=at(65), condition="rain")
    blocked = await replay.report(66, follow_up=FOLLOW, weather=weather)
    assert kinds(blocked) == ["delivery", "moved", "uncertain"]
    assert not blocked.notices and blocked.findings[-1].item_id == FIRST

    replay.add(4, 80, "moved", "clear")
    assert not (await replay.report(86)).notices
    result = await replay.report(86, follow_up=FOLLOW, weather=weather)
    assert keys(result) == (parcels.Key(item_id=FIRST, kind="removal"),)
    removed = result.findings[-1]
    assert removed.item_id == FIRST and removed.visit_id == UUID(int=4)
    assert removed.before.at == at(81) and removed.after.at == at(85.5)
    assert not (
        await replay.report(86, follow_up=FOLLOW, previous=keys(result))
    ).notices

    replay.add(5, 120, "clear", "other")
    new = await replay.report(126, follow_up=FOLLOW)
    assert keys(new) == (parcels.Key(item_id=UUID(int=105), kind="delivery"),)
    replay.add(6, 180, "other", "other", approach=False)
    rain = parcels.Weather(at=at(185), condition="rain")
    assert not (await replay.report(186, follow_up=FOLLOW, weather=rain)).notices
    replay.add(7, 200, "other", "clear")
    assert not (await replay.report(206, follow_up=FOLLOW)).notices


async def test_weather_requires_opt_in_delay_fresh_conditions_and_fresh_presence(
    replay,
):
    replay.add(1, 0, "clear", "box")
    replay.add(2, 59, "box", "box", approach=False)
    wet = parcels.Weather(at=at(65), condition="snow")
    assert not (await replay.report(65, follow_up=FOLLOW, weather=wet)).notices
    replay.add(3, 70, "box", "box", approach=False)
    assert not (await replay.report(76, weather=wet)).notices
    changed = PROFILE.model_copy(update={"policy_revision": 3})
    assert not (
        await replay.report(76, profile=changed, follow_up=FOLLOW, weather=wet)
    ).notices
    assert not (await replay.report(76, follow_up=FOLLOW)).notices
    for condition, when in (
        ("rain", -225),
        ("rain", 77),
        ("unavailable", 75),
        ("dry", 75),
    ):
        weather = parcels.Weather(at=at(when), condition=condition)
        assert not (await replay.report(76, follow_up=FOLLOW, weather=weather)).notices
    result = await replay.report(76, follow_up=FOLLOW, weather=wet)
    assert keys(result) == (parcels.Key(item_id=FIRST, kind="weather"),)
    assert result.notices[0].source.at == at(75.5)
    assert "snow" in result.notices[0].text
    assert not (
        await replay.report(80, follow_up=FOLLOW, weather=wet, previous=keys(result))
    ).notices
    assert not (await replay.report(106, follow_up=FOLLOW, weather=wet)).notices


@pytest.mark.parametrize("after", ["two", "blocked", "dark", "glare", "brief"])
async def test_ambiguous_or_transient_change_is_not_a_delivery(replay, after):
    replay.add(1, 0, "clear", after)
    result = await replay.report(6)
    assert kinds(result) == ["uncertain"]
    assert result.findings[0].item_id is None and not result.notices


@pytest.mark.parametrize(
    "before,after",
    [
        ("box", "other"),
        ("box", "two"),
        ("box", "dark"),
        ("blocked", "clear"),
        ("clear", "clear"),
        ("box", "clear"),
    ],
)
async def test_missing_item_without_a_clear_comparison_never_means_removed(
    replay, before, after
):
    replay.add(1, 0, "clear", "box")
    replay.add(2, 90, before, after, approach=(before, after) != ("box", "clear"))
    result = await replay.report(
        96, follow_up=FOLLOW, weather=parcels.Weather(at=at(95), condition="hail")
    )
    assert kinds(result) == ["delivery", "uncertain"]
    assert result.findings[-1].item_id == FIRST and not result.notices


@pytest.mark.parametrize(
    "problem",
    [
        "zone",
        "owner",
        "late",
        "premature",
        "different_person",
        "entry_only",
        "no_approach",
    ],
)
async def test_a_change_alone_is_insufficient(replay, problem):
    visit = replay.add(1, 0, "clear", "box", approach=problem != "no_approach")
    entry, exit_row = visit["observations"]
    if problem == "zone":
        entry["spatial"][0]["zone"] = "street"
    if problem == "owner":
        visit["clips"][0]["member_id"] = UUID(int=500)
    if problem == "late":
        entry["validity"] = "late"
    if problem == "premature":
        entry["spatial"][0]["at_ms"] = 1000
    if problem == "different_person":
        exit_row["member_id"] = UUID(int=501)
    if problem == "entry_only":
        exit_row["spatial"] = []
    result = await replay.report(6)
    assert kinds(result) == ["uncertain"] and not result.notices


async def test_known_clear_reference_and_an_already_occupied_step(replay):
    replay.add(1, 0, "clear", "clear")
    replay.add(2, 45, "box", "box")
    result = await replay.report(51)
    assert kinds(result) == ["unchanged", "uncertain"] and not result.notices
    result = await replay.report(51, visit_ids=(UUID(int=2),))
    assert "reference" in result.findings[0].text and not result.notices


async def test_unexplained_disappearance_breaks_follow_up_even_for_lookalike(replay):
    replay.add(1, 0, "clear", "box")
    replay.add(2, 50, "box", "clear", approach=False)
    replay.add(3, 70, "box", "box", approach=False)
    replay.add(4, 80, "box", "clear")
    rain = parcels.Weather(at=at(75), condition="rain")
    result = await replay.report(76, follow_up=FOLLOW, weather=rain)
    assert not result.notices and result.findings[-1].item_id is None
    assert not (await replay.report(86, follow_up=FOLLOW)).notices


async def test_late_history_cannot_refresh_weather_or_trigger_catch_up(replay):
    replay.add(1, 0, "clear", "box")
    late = replay.add(2, 90, "box", "box", approach=False)
    for row in late["observations"]:
        row["validity"] = "late"
    wet = parcels.Weather(at=at(94), condition="rain")
    result = await replay.report(96, follow_up=FOLLOW, weather=wet)
    assert kinds(result) == ["delivery", "uncertain"] and not result.notices
    assert replay.reads == [PROFILE.clear_clip]


async def test_gap_blocks_clip_and_missing_or_broken_video_is_uncertain(replay):
    replay.add(1, 0, "clear", "box")
    visit = replay.add(2, 60, "box", "clear")
    visit["observations"].append(
        {
            "camera": "demo",
            "member_id": UUID(int=500),
            "id": UUID(int=501),
            "kind": "gap",
            "label": "coverage",
            "validity": "gap",
            "observed_at": at(62),
        }
    )
    replay.add(3, 70, "box", "clear")["clips"].clear()
    replay.add(4, 80, "box", "clear")
    replay.media[UUID(int=204)] = b"broken"
    result = await replay.report(86, follow_up=FOLLOW)
    assert kinds(result) == ["delivery", "uncertain", "uncertain", "uncertain"]
    assert result.findings[1].at == at(62) and "coverage" in result.findings[1].text
    assert replay.reads == [PROFILE.clear_clip, UUID(int=204)] and not result.notices


async def test_overlapping_clips_are_order_independent_and_future_clip_is_ignored(
    replay,
):
    replay.add(2, 2, "clear", "box")
    replay.add(1, 0, "clear", "box")
    replay.add(3, 30, "box", "moved")
    report = await replay.report(10)
    assert kinds(report) == ["uncertain", "uncertain"]
    assert not replay.reads
    assert report == await replay.report(10, visit_ids=tuple(reversed(replay.data)))


@pytest.mark.parametrize("problem", ["visit", "clip", "camera", "config", "expired"])
async def test_missing_scope_never_loads_media(replay, problem):
    visit = replay.add(1, 0, "clear", "box")
    if problem == "visit":
        replay.reader.access.visit_cameras.clear()
    if problem == "clip":
        replay.reader.access.clip_cameras.clear()
    if problem == "camera":
        visit["camera"] = "other"
    if problem == "config":
        visit["config_revision"] += 1
    if problem == "expired":
        visit["clips"][0]["expires_at"] = datetime(2001, 1, 1, tzinfo=UTC)
        assert kinds(await replay.report(6)) == ["uncertain"]
    else:
        with pytest.raises(HTTPException):
            await replay.report(6)
    assert not replay.reads


@pytest.mark.parametrize("problem", ["revoke", "revision", "withdraw"])
async def test_recheck_original_visit_after_follow_up_read(
    replay, problem, monkeypatch
):
    first = replay.add(1, 0, "clear", "box")
    replay.add(2, 80, "box", "clear")

    async def change(*args, **kwargs):
        result = await replay.request(*args, **kwargs)
        if len(replay.reads) == 2:
            if problem == "revoke":
                replay.allowed = False
            elif problem == "revision":
                first["revision"] += 1
            else:
                first["clips"].clear()
        return result

    monkeypatch.setattr(visits, "_request", change)
    with pytest.raises(HTTPException) as error:
        await replay.report(86, follow_up=FOLLOW)
    assert error.value.status_code == (403 if problem == "revoke" else 404)


def test_bounded_review_and_region():
    with pytest.raises(ValueError):
        parcels.Review(at=at(0), visit_ids=tuple(UUID(int=i) for i in range(9)))
    with pytest.raises(ValueError):
        parcels.Profile(**{**PROFILE.model_dump(), "region": (0.75, 0.2, 0.5, 0.8)})
    with pytest.raises(ValueError):
        parcels.FollowUp(item_id=FIRST, policy_revision=2, weather_after_s=0)
