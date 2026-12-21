"""Only synthetic phone pairings, HA and speaker fetches in these tests."""
from argparse import Namespace
import asyncio
from uuid import uuid4

import httpx
import pytest

from selene_agent.api import speakers
from selene_agent.devices import run
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_pairing import client, ME  # noqa: F401
from tests.test_rooms import ha, pair, grant, FIRST, NEXT  # noqa: F401

OUTPUTS = "/api/companion/pairing/speakers"
DEN = "media_player.den"
ROOM = "media_player.bedroom"
CLIP = b"RIFF0000WAVEfmt " + bytes(100)
LATER = "2026-12-20T09:02:00+00:00"
LAST = "2026-12-20T09:03:00+00:00"


async def allow(uid, *targets):
    return await run(Namespace(command="speakers", pairing_id=uid, targets=list(targets)))


@pytest.fixture
async def phone(client, ha, monkeypatch):
    monkeypatch.setattr(speakers.config, "SPEAKER_AUDIO_ORIGIN", "https://agent")
    monkeypatch.setattr(speakers, "_plays", {})
    for entity in (DEN, ROOM):
        ha.states[entity] = dict(entity_id=entity, state="idle", last_updated=FIRST, attributes=dict(
            friendly_name="Bookshelf", volume_level=.3, supported_features=4612, group_members=[entity]))
    uid, auth = await pair(client)
    assert await allow(uid, DEN + "=192.0.2.2", ROOM + "=192.0.2.3") == 0
    response = await client.get(OUTPUTS, headers=auth)
    assert response.status_code == 200 and "192.0.2" not in response.text
    targets = {r["entity_id"]: r for r in response.json()}
    assert len(targets) == 2 and targets[DEN]["name"] == targets[ROOM]["name"]
    return Namespace(uid=uid, headers=auth, path=OUTPUTS + "/" + str(uuid4()),
                     params=dict(entity_id=DEN, revision=targets[DEN]["revision"], volume=30))


async def play(client, phone, clip=CLIP, mime="audio/wav", **params):
    return await client.post(phone.path, headers=phone.headers | {"Content-Type": mime},
                             params=phone.params | params, content=clip)


async def status(client, phone, stop=False):
    if stop:
        return await client.post(phone.path + "/stop", headers=phone.headers)
    return await client.get(phone.path, headers=phone.headers)


def song(ha):
    path, body = ha.calls[-1]
    assert path.endswith("/media_player/play_media") and body["entity_id"] == DEN
    return body["media_content_id"]


def playing(ha, url):
    ha.states[DEN].update(state="playing", last_updated=LATER)
    ha.states[DEN]["attributes"]["media_content_id"] = url


async def test_separate_grants(client, phone, ha):
    uid, tablet = await pair(client)
    assert await grant(uid, "light.lamp") == 0
    for entry in ["media_player.*=192.0.2.5", "switch.a=192.0.2.4", DEN, DEN+"=localhost"]:
        assert await allow(uid, entry) == 1
    assert (await client.get(OUTPUTS, headers=tablet)).status_code == 403
    assert (await client.get(OUTPUTS)).status_code == 401
    assert (await client.get("http://agent" + OUTPUTS, headers=phone.headers)).status_code == 403
    assert (await client.get(ME, headers=phone.headers)).json()["scopes"] == ["identity", "reminders", "speakers"]
    assert (await play(client, phone, entity_id="media_player.den2")).status_code == 403
    assert (await play(client, phone, entity_id=ROOM)).status_code == 409
    assert await allow(phone.uid) == 0
    assert (await play(client, phone)).status_code == 403
    assert not ha.calls


async def test_exact_target_delayed_volume_status_range_and_stop(client, phone, ha):
    reads = 0

    def volume(raw):
        nonlocal reads
        reads += 1
        if reads == 2:
            raw.update(last_updated=NEXT)
            raw["attributes"]["volume_level"] = .01

    ha.update = volume
    response = await play(client, phone, volume=1)
    assert response.json()["state"] == "queued" and response.json()["volume"] == 1
    assert ha.calls[0] == ("/api/services/media_player/volume_set", {"entity_id": DEN, "volume_level": .01})
    url = song(ha)
    assert len(ha.calls) == 2 and url not in response.text
    assert (await status(client, phone)).json()["state"] == "queued"
    assert (await client.head(url)).status_code == 200
    playing(ha, url)
    assert (await status(client, phone)).json()["state"] == "queued"
    part = await client.get(url, headers={"Range": "bytes=8-11"})
    assert part.status_code == 206 and part.content == b"WAVE"
    assert "no-store" in part.headers["cache-control"]
    assert (await client.get(url)).content == CLIP
    assert (await status(client, phone)).json()["state"] == "playing"
    ha.states[DEN]["attributes"]["volume_level"] = .5
    assert (await status(client, phone)).json()["state"] == "unknown"

    def stop(raw):
        if len(ha.calls) == 3:
            raw.update(state="idle", last_updated=LAST)

    ha.update = stop
    assert (await status(client, phone, True)).json()["state"] == "stopped"
    assert (await status(client, phone, True)).json()["state"] == "stopped"
    assert (await client.get(url)).status_code == 404
    assert len(ha.calls) == 3 and ha.calls[-1] == ("/api/services/media_player/media_stop", {"entity_id": DEN})


async def test_other_client_replay_and_revoke(client, phone, ha):
    attempts = await asyncio.gather(play(client, phone), play(client, phone))
    assert sorted(r.status_code for r in attempts) == [200, 409]
    assert (await play(client, phone)).status_code == 409
    url = song(ha)
    uid, other = await pair(client)
    await allow(uid, DEN + "=192.0.2.2")
    assert (await client.post(phone.path + "/stop", headers=other)).status_code == 404
    assert (await client.get(url.replace("https:", "http:"))).status_code == 404
    transport = httpx.ASGITransport(app=client._transport.app, client=("192.0.2.3", 42))
    async with httpx.AsyncClient(transport=transport) as wrong:
        assert (await wrong.get(url, headers={"X-Forwarded-For": "192.0.2.2"})).status_code == 404
    assert await device_registry.revoke(phone.uid)
    assert (await client.get(url)).status_code == 403
    assert (await status(client, phone, True)).status_code == 401
    assert len(ha.calls) == 1


async def test_stale_group_busy_unsupported_or_bad_audio(client, phone, ha, monkeypatch):
    raw = ha.states[DEN]
    for state in ("unknown", "playing", "unavailable", "paused"):
        raw.update(state=state)
        assert (await play(client, phone)).status_code == 409
    raw.update(state="idle")
    for edit in (dict(group_members=[DEN, ROOM]), dict(group_members=[ROOM]), dict(supported_features=516),
                 dict(volume_level=None), dict(is_volume_muted=True), dict(assumed_state=True)):
        original = raw["attributes"]
        raw["attributes"] = original | edit
        assert (await play(client, phone)).status_code == 409
        raw["attributes"] = original
    raw.update(last_updated=NEXT)
    assert (await play(client, phone)).status_code == 409
    assert (await play(client, phone, volume=101)).status_code == 422
    assert (await play(client, phone, clip=b"#EXTM3U")).status_code == 415
    assert (await play(client, phone, mime="video/mp4")).status_code == 415
    monkeypatch.setattr(speakers, "_MAX_BYTES", 16)
    assert (await play(client, phone)).status_code == 413
    monkeypatch.setattr(speakers.config, "SPEAKER_AUDIO_ORIGIN", "http://agent")
    assert (await client.get(OUTPUTS, headers=phone.headers)).status_code == 503
    assert not ha.calls


async def test_volume_not_confirmed_and_grant_removed(client, phone, ha):
    assert (await play(client, phone, volume=80)).status_code == 409
    assert len(ha.calls) == 1 and ha.calls[0][0].endswith("/volume_set")

    async def revoke():
        await allow(phone.uid)

    ha.preflight = revoke
    assert (await play(client, phone)).status_code == 403
    assert len(ha.calls) == 1


async def test_never_stop_unrelated_song_or_serve_group(client, phone, ha):
    assert (await play(client, phone)).status_code == 200
    url = song(ha)
    ha.states[DEN]["attributes"]["group_members"] = [DEN, ROOM]
    assert (await client.get(url)).status_code == 404
    ha.states[DEN]["attributes"]["group_members"] = []
    playing(ha, "https://example.org/other")
    assert (await status(client, phone, True)).json()["state"] == "unknown"
    assert len(ha.calls) == 1
    assert (await client.get(url)).status_code == 404


async def test_expiry_and_failure(client, phone, ha):
    assert (await play(client, phone)).status_code == 200
    url = song(ha)
    next(iter(speakers._plays.values())).expire()
    assert (await client.get(url)).status_code == 404
    ha.fail = True
    assert (await status(client, phone)).status_code == 502
    assert len(ha.calls) == 1


async def test_cancel_before_fetch_blocks_late_player(client, phone, ha):
    assert (await play(client, phone)).status_code == 200
    url = song(ha)
    assert (await status(client, phone, True)).json()["state"] == "cancelled"
    assert (await client.get(url)).status_code == 404
    assert len(ha.calls) == 1


async def test_stale_idle_and_stop_without_readback(client, phone, ha):
    assert (await play(client, phone)).status_code == 200
    url = song(ha)
    assert (await client.get(url)).content == CLIP
    playing(ha, url)
    assert (await status(client, phone)).json()["state"] == "playing"
    ha.states[DEN].update(state="idle", last_updated=NEXT)
    assert (await status(client, phone)).json()["state"] == "unknown"
    playing(ha, url)
    assert (await status(client, phone, True)).json()["state"] == "unknown"
    assert len(ha.calls) == 2
    ha.states[DEN].update(state="idle", last_updated=LAST)
    assert (await status(client, phone)).json()["state"] == "stopped"


async def test_recording_and_speaker_remap(client, phone, ha):
    clip = bytes(4) + b"ftypM4A soun"
    assert (await play(client, phone, clip=clip, mime="audio/mp4")).status_code == 200
    url = song(ha)
    assert url.endswith(".m4a")
    assert (await client.get(url)).content == clip
    assert await allow(phone.uid, DEN + "=192.0.2.8") == 0
    assert (await client.get(url)).status_code == 403
    assert (await status(client, phone)).status_code == 403


@pytest.fixture
async def standby(client, phone, ha, monkeypatch):
    # Cast suppresses volume and mute while off. A matching display name on
    # another integration confers no authority to launch a receiver there.
    monkeypatch.setattr(speakers, "_WAKE_DELAYS", (0, 0, 0))
    ha.registry["device"].append(dict(id="mini", model="Google Home Mini"))
    ha.registry["entity"].append(dict(entity_id=DEN, platform="cast", device_id="mini", unique_id="cast-id"))
    ha.states[DEN].update(state="off", attributes=dict(
        friendly_name="Bookshelf", device_class="speaker", supported_features=152461))
    ha.states[DEN + "_2"] = dict(ha.states[ROOM], entity_id=DEN + "_2")
    rows = (await client.get(OUTPUTS, headers=phone.headers)).json()
    row, = [r for r in rows if r["entity_id"] == DEN]
    assert len(rows) == 2 and not ha.calls
    assert row["revision"] is None and row["volume"] is None and "cast-id" not in str(rows)
    return dict(entity_id=DEN, revision=row["wake_revision"])


async def wake(client, phone, params):
    return await client.post(OUTPUTS + "/wake", headers=phone.headers, params=params)


def receiver(raw):
    raw.update(state="idle", last_updated=NEXT)
    raw["attributes"].update(app_id="CC1AD845", volume_level=.14, is_volume_muted=False)


async def test_wake_then_review_and_play(client, phone, ha, standby):
    assert (await play(client, phone, **standby)).status_code == 409
    assert not ha.calls
    reads = 0

    def delayed(raw):
        nonlocal reads
        reads += 1
        if reads == 2:
            receiver(raw)
            raw["attributes"].pop("volume_level")
        elif reads == 3:
            receiver(raw)

    ha.update = delayed
    result = await wake(client, phone, standby)
    assert result.status_code == 200 and reads == 3
    assert ha.calls == [("/api/services/media_player/turn_on", {"entity_id": DEN})]
    assert not speakers._plays
    row = result.json()
    assert row["entity_id"] == DEN and row["volume"] == 14 and row["revision"] != standby["revision"]
    assert row in (await client.get(OUTPUTS, headers=phone.headers)).json()
    assert (await wake(client, phone, standby)).status_code == 409
    assert (await play(client, phone, **standby)).status_code == 409
    assert len(ha.calls) == 1
    assert (await play(client, phone, revision=row["revision"], volume=14)).status_code == 200
    url = song(ha)
    assert len(ha.calls) == 2
    playing(ha, url)
    assert (await status(client, phone)).json()["state"] == "queued"
    assert (await client.get(url)).content == CLIP
    assert (await status(client, phone)).json()["state"] == "playing"


async def test_wake_rechecks_grant_identity_and_state(client, phone, ha, standby):
    path = OUTPUTS + "/wake"
    assert (await client.post(path, params=standby)).status_code == 401
    assert (await client.post("http://agent" + path, headers=phone.headers, params=standby)).status_code == 403
    assert (await wake(client, phone, standby | dict(entity_id=DEN + "_2"))).status_code == 403
    assert (await wake(client, phone, standby | dict(entity_id=ROOM))).status_code == 409
    assert (await wake(client, phone, phone.params)).status_code == 409
    ha.registry["entity"][-1]["unique_id"] = "replacement"
    assert (await wake(client, phone, standby)).status_code == 409
    ha.registry["entity"][-1]["unique_id"] = "cast-id"
    ha.states[DEN]["last_updated"] = NEXT
    assert (await wake(client, phone, standby)).status_code == 409
    ha.states[DEN]["last_updated"] = FIRST
    assert await allow(phone.uid, DEN + "=192.0.2.8") == 0
    assert (await wake(client, phone, standby)).status_code == 409
    assert await allow(phone.uid, DEN + "=192.0.2.2") == 0

    async def revoke():
        await allow(phone.uid)

    ha.preflight = revoke
    assert (await wake(client, phone, standby)).status_code == 403
    assert not ha.calls


async def test_wake_ineligible_devices_and_registry_outage(client, phone, ha, standby):
    raw = ha.states[DEN]
    for obj, key, value in [
        (raw, "state", "unavailable"), (raw, "state", "unknown"), (raw, "state", "paused"),
        (raw["attributes"], "supported_features", 4612), (raw["attributes"], "device_class", "tv"),
        (raw["attributes"], "group_members", [DEN, ROOM]), (raw["attributes"], "is_volume_muted", True),
        (ha.registry["entity"][-1], "platform", "music_assistant"),
        (ha.registry["device"][-1], "model", "Google Cast Group"),
    ]:
        original = obj.copy()
        obj[key] = value
        assert "wake_revision" not in (await client.get(OUTPUTS, headers=phone.headers)).text
        assert (await wake(client, phone, standby)).status_code == 409
        obj.clear()
        obj.update(original)
    ha.registry.clear()
    rows = (await client.get(OUTPUTS, headers=phone.headers)).json()
    assert "wake_revision" not in str(rows) and any(r["revision"] for r in rows)
    assert (await wake(client, phone, standby)).status_code == 502
    assert not ha.calls


async def test_wake_must_confirm_receiver_and_volume(client, phone, ha, standby):
    raw = ha.states[DEN]
    original = raw["attributes"].copy()
    for state, stamp, edit in [
        ("off", FIRST, {}), ("idle", FIRST, {}), ("playing", NEXT, {}), ("idle", NEXT, dict(volume_level=None)),
        ("idle", NEXT, dict(is_volume_muted=True)), ("idle", NEXT, dict(is_volume_muted=None)),
        ("idle", NEXT, dict(group_members=[DEN, ROOM])), ("idle", NEXT, dict(friendly_name="Different")),
        ("idle", NEXT, dict(app_id="other")), ("idle", NEXT, dict(media_content_id="other")),
    ]:
        raw.update(state="off", last_updated=FIRST, attributes=original.copy())
        ha.calls.clear()

        def changed(item):
            receiver(item)
            item.update(state=state, last_updated=stamp)
            item["attributes"].update(edit)

        ha.update = changed
        assert (await wake(client, phone, standby)).status_code == 409
        assert ha.calls == [("/api/services/media_player/turn_on", {"entity_id": DEN})]
        assert not speakers._plays and not speakers._busy


async def test_wake_conflicts_and_revocation_during_startup(client, phone, ha, standby):
    entered, finish = asyncio.Event(), asyncio.Event()

    async def hold():
        if ha.calls:
            entered.set()
            await finish.wait()

    ha.update = receiver
    ha.preflight = hold
    attempt = asyncio.create_task(wake(client, phone, standby))
    await asyncio.wait_for(entered.wait(), 2)
    try:
        assert (await wake(client, phone, standby)).status_code == 409
        assert (await play(client, phone)).status_code == 409
        assert "wake_revision" not in (await client.get(OUTPUTS, headers=phone.headers)).text
        await allow(phone.uid)
    finally:
        finish.set()
    assert (await attempt).status_code == 403
    assert len(ha.calls) == 1 and not speakers._busy
