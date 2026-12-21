"""HTTPS display requests, isolated registry and a synthetic HA HLS server."""
from datetime import datetime, timezone
import re
from uuid import UUID

from aiohttp import web
import pytest

from selene_agent.api import display_streams as streams
from selene_agent.utils import camera_hls as hls
from selene_agent.utils.device_registry import device_registry as registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_display_alerts import BELL, grant
from tests.test_displays import DISPLAY, LAMP, add, assign, display
from tests.test_editor import CAT
from tests.test_pairing import client  # noqa: F401
from tests.test_publication import SAVE, owner, tile
from tests.test_rooms import ha, pair  # noqa: F401

SELECT = DISPLAY + "/cameras/select"
OPEN = DISPLAY + "/streams"
GATE = "camera.gate"
YARD = "camera.yard"
STILL = "camera.still"
TOKEN = "deadcafe" * 4
ROOT = f"/api/hls/{TOKEN}/"
MASTER = '#EXTM3U\n#EXT-X-STREAM-INF:BANDWIDTH=900000,CODECS="avc1.4d401f"\nplaylist.m3u8\n'
PLAYLIST = """#EXTM3U
#EXT-X-VERSION:6
#EXT-X-INDEPENDENT-SEGMENTS
#EXT-X-MAP:URI="init.mp4"
#EXT-X-TARGETDURATION:3
#EXT-X-MEDIA-SEQUENCE:7
#EXT-X-DISCONTINUITY-SEQUENCE:0
#EXT-X-PART-INF:PART-TARGET=0.900
#EXT-X-SERVER-CONTROL:CAN-BLOCK-RELOAD=YES,PART-HOLD-BACK=1.8
#EXT-X-START:TIME-OFFSET=-1.800,PRECISE=YES
#EXT-X-KEY:METHOD=AES-128,URI="gate.key",IV=0x00000000000000000000000000000001
#EXT-X-PART:DURATION=0.900,URI="./segment/7.0.m4s",INDEPENDENT=YES
#EXT-X-PROGRAM-DATE-TIME:2026-12-20T09:00:00.000Z
#EXTINF:2.700,
./segment/7.m4s

#EXT-X-PRELOAD-HINT:TYPE=PART,URI="./segment/8.0.m4s"
"""
KEY = b"0123456789abcdef"
VIDEO = b"synthetic-video!"
INIT = b"\x00\x00\x00\x08ftyp\x00\x00\x00\x0cmoovvide"


@pytest.fixture
def cameras(ha, monkeypatch):
    monkeypatch.setattr(streams, "_streams", {})
    for key in (GATE, YARD, STILL):
        add(ha, key, "idle", "k", supported_features=0 if key == STILL else 2, friendly_name="Entry",
            access_token=TOKEN, stream_source="rtsp://private", entity_picture="/api/private")
    ha.types = ["hls", "web_rtc"]
    ha.source = ROOT + hls.MASTER
    ha.resources = {
        hls.MASTER: (hls.PLAYLIST_TYPE, MASTER.encode()),
        hls.MEDIA: (hls.PLAYLIST_TYPE, PLAYLIST.encode()),
        "init.mp4": ("video/mp4", INIT),
        "gate.key": ("application/octet-stream", KEY),
        "segment/7.m4s": ("video/iso.segment", VIDEO),
    }
    ha.fetched = []
    ha.started = []
    ha.during = None

    def camera(msg):
        assert msg["entity_id"] in (GATE, YARD)
        if msg["type"] == "camera/capabilities":
            result = {"frontend_stream_types": ha.types}
        else:
            assert msg["format"] == "hls"
            ha.started.append(msg["entity_id"])
            result = {"url": ha.source}
        return {"id": msg["id"], "success": True, "result": result}

    async def media(request):
        assert not request.query and not request.headers.get("Authorization")
        assert request.path.startswith(ROOT)
        path = request.path.removeprefix(ROOT)
        ha.fetched.append(path)
        if ha.during:
            await ha.during()
        item = ha.resources[path]
        if isinstance(item, int):
            return web.Response(status=item, text="private", headers={"Location": ROOT + "private"})
        mime, data = item
        response = web.Response(body=data, content_type=mime, headers={"X-Private": TOKEN})
        if mime == hls.PLAYLIST_TYPE:
            response.enable_compression(web.ContentCoding.gzip)
        return response

    ha.camera, ha.media = camera, media
    return ha


def document(*ids, revision=0, assignment=None):
    tiles = []
    for i, key in enumerate(ids):
        camera = key.startswith("camera.")
        item = tile(key, 2*i, actions=["stream"] if camera else [])
        if camera:
            item["grids"]["1"]["height"] = 2
        tiles.append(item)
    return dict(area_id="d", assignment=assignment, revision=revision, dashboard=dict(tiles=tiles))


async def choose(client, editor, key=GATE, revision=0):
    return await client.post(SELECT, headers=editor, json=dict(entity_id=key, revision=revision))


async def publish(client, *ids):
    uid, auth = await display(client)
    editor = await owner(uid, auth)
    for key in ids:
        assert (await choose(client, editor, key)).status_code == 200
    saved = await client.post(SAVE, headers=editor, json=document(*ids))
    assert saved.status_code == 200, saved.text
    return uid, auth, editor, dict(entity_id=ids[0], assignment=saved.json()["assignment"],
                                   revision=1, local_opt_in=True)


async def open_player(client, auth, body):
    response = await client.post(OPEN, headers=auth, json=body)
    assert response.status_code == 200, response.text
    data = response.json()
    assert set(data) == {"stream_id", "expires_at"}
    assert datetime.fromisoformat(data["expires_at"]) > datetime.now(timezone.utc)
    return f"{OPEN}/{data['stream_id']}/"


async def paths(client, auth, base):
    master = await client.get(base + "master.m3u8", headers=auth)
    assert master.status_code == 200, master.text
    media = master.text.splitlines()[-1]
    response = await client.get(base + media, headers=auth)
    assert response.status_code == 200, response.text
    for r in (master, response):
        assert r.headers["content-type"] == hls.PLAYLIST_TYPE
        assert r.headers["cache-control"] == "no-store"
        assert TOKEN not in r.text and "X-Private" not in r.headers
        assert "segment/" not in r.text and "gate.key" not in r.text and "PART" not in r.text
    init, key = re.findall(r'URI="([^"]+)"', response.text)
    segment = response.text.splitlines()[-1]
    return ["master.m3u8", media, init, key, segment]


async def test_individual_selections_and_publication(client, cameras):
    uid, auth = await display(client)
    other, second = await display(client)
    editor = await owner(uid, auth)
    catalog = {"cameras_only": True}
    assert (await client.post(CAT, json=catalog, headers=auth)).status_code == 403
    assert "camera." not in (await client.post(CAT, json={}, headers=editor)).text
    response = await client.post(CAT, json=catalog, headers=editor)
    rows = {r["entity_id"]: r for r in response.json()["entities"]}
    assert set(rows) == {GATE, YARD, STILL}
    assert "private" not in response.text and TOKEN not in response.text
    assert rows[STILL]["camera_mode"] == "snapshot_only" and rows[STILL]["actions"] == []
    assert rows[GATE]["actions"] == ["stream"]
    for key in ("camera.*", LAMP, [GATE, YARD]):
        assert (await choose(client, editor, key)).status_code == 422
    assert (await choose(client, auth)).status_code == 403
    assert (await choose(client, editor | second)).status_code == 403
    assert (await choose(client, editor, revision=1)).status_code == 409
    assert (await choose(client, editor, STILL)).json()["detail"] == "snapshot_only"
    cameras.types = ["web_rtc"]
    assert (await choose(client, editor)).json()["detail"] == "unsupported"
    cameras.types = ["hls"]
    assert (await choose(client, editor)).status_code == 200
    assert (await client.post(SAVE, headers=editor, json=document(GATE, YARD))).status_code == 409
    assert (await client.post(SAVE, headers=await owner(other, second), json=document(GATE))).status_code == 409
    editor = await owner(uid, auth)
    assert (await client.post(SAVE, headers=editor, json=document(GATE))).status_code == 409
    for key in (GATE, YARD):
        assert (await choose(client, editor, key)).status_code == 200
    plain = document(GATE)
    plain["dashboard"]["tiles"][0]["actions"] = []
    assert (await client.post(SAVE, headers=editor, json=plain)).status_code == 422
    assert (await client.post(SAVE, headers=editor, json=document(LAMP, GATE, YARD))).status_code == 200
    feed = await client.get(DISPLAY, headers=auth)
    assert TOKEN not in feed.text and "private" not in feed.text
    _, gate, yard = feed.json()["entities"]
    assert gate["camera_mode"] == yard["camera_mode"] == "stream"
    assert not gate["controllable"] and not yard["actions"]
    assert not cameras.started and not cameras.fetched


async def test_alert_and_phone_permissions_never_authorize_a_stream(client, cameras):
    uid, auth = await display(client)
    phone, personal = await pair(client)
    assert await registry.set_cameras(phone, [GATE])
    assert await grant(uid, BELL, views=[(BELL[1], GATE)]) == 0
    room = (await client.get(DISPLAY, headers=auth)).json()
    assert room["alert_camera"]
    body = dict(assignment=room["assignment"], revision=0, entity_id=GATE, local_opt_in=True)
    for headers in (personal, auth):
        assert (await client.post(OPEN, headers=headers, json=body)).status_code == 403
    assert (await client.post(SAVE, headers=await owner(uid, auth),
                              json=document(assignment=room["assignment"]))).status_code == 200
    body["revision"] = 1
    assert (await client.post(OPEN, headers=auth, json=body)).status_code == 403
    assert not cameras.started


async def test_paired_hls_isolation_and_local_consent(client, cameras):
    uid, auth, editor, body = await publish(client, GATE, YARD)
    _, other, _, second = await publish(client, GATE)
    assert (await client.post(OPEN, headers=auth, json=body | {"local_opt_in": False})).status_code == 403
    assert (await client.post(OPEN, headers=auth, json=body | {"entity_id": STILL})).status_code == 403
    assert (await client.post(OPEN, headers=auth, json=second)).status_code == 409
    assert (await client.post(OPEN, headers=auth, json=body | {"revision": 0})).status_code == 409
    assert (await client.post("http://agent" + OPEN, headers=auth, json=body)).status_code == 403
    assert not cameras.started
    base = await open_player(client, auth, body)
    another = await open_player(client, auth, body | {"entity_id": YARD})
    second_base = await open_player(client, other, second)
    assert cameras.started == [GATE, YARD, GATE]
    master, media, init, key, segment = await paths(client, auth, base)
    assert (await client.get(base + init, headers=auth)).content == INIT
    for resource, content in ((key, KEY), (segment, VIDEO)):
        response = await client.get(base + resource, headers=auth)
        assert response.content == content and response.headers["cache-control"] == "no-store"
        assert "X-Private" not in response.headers
    assert await paths(client, auth, base) == [master, media, init, key, segment]
    assert (await client.get(second_base + master, headers=other)).status_code == 200
    fetched = cameras.fetched.copy()
    for name in (master, media, init, key, segment):
        assert (await client.get(base + name, headers=other)).status_code == 403
        assert (await client.get(base + name)).status_code == 401
        assert (await client.get("http://agent" + base + name, headers=auth)).status_code == 403
    for name in (media, init, key, segment, "gate.key", "init.mp4", hls.MEDIA):
        assert (await client.get(another + name, headers=auth)).status_code == 404
    assert fetched == cameras.fetched
    assert (await client.get("/api/companion/pairing/cameras", headers=auth)).status_code == 403
    assert not (await client.get(DISPLAY, headers=auth)).json()["alert_camera"]


@pytest.mark.parametrize("change, index, status", [
    ("expiry", 0, 410), ("presentation", 1, 409), ("reassignment", 2, 409),
    ("revoked", 3, 401), ("removal", 4, 409), ("missing", 4, 404),
    ("hidden", 1, 403), ("snapshot", 4, 422), ("group", 3, 403),
])
async def test_recheck_before_returning_bytes(client, cameras, change, index, status):
    uid, auth, editor, body = await publish(client, GATE)
    base = await open_player(client, auth, body)
    resources = await paths(client, auth, base)

    async def during():
        cameras.during = None
        if change == "expiry":
            streams._streams[UUID(base.split("/")[-2])].deadline = 0
        elif change == "presentation":
            draft = document(GATE, assignment=body["assignment"], revision=1)
            draft["dashboard"]["header"] = "thin"
            assert (await client.post(SAVE, headers=auth, json=draft)).status_code == 200
        elif change == "reassignment":
            assert await assign(uid) == 0
        elif change == "revoked":
            assert await registry.revoke(uid)
        elif change == "removal":
            draft = document(assignment=body["assignment"], revision=1)
            assert (await client.post(SAVE, headers=editor, json=draft)).status_code == 200
        elif change == "missing":
            del cameras.states[GATE]
        elif change == "hidden":
            next(e for e in cameras.registry["entity"] if e["entity_id"] == GATE)["hidden_by"] = "user"
        elif change == "snapshot":
            cameras.states[GATE]["attributes"]["supported_features"] = 0
        elif change == "group":
            cameras.states[GATE]["attributes"]["group_members"] = [YARD]

    cameras.during = during
    response = await client.get(base + resources[index], headers=auth)
    assert cameras.during is None
    assert response.status_code == status, response.text
    assert response.headers["cache-control"] == "no-store"
    assert KEY not in response.content and VIDEO not in response.content and "#EXTM3U" not in response.text
    if change in ("removal", "revoked", "presentation", "expiry", "reassignment"):
        before = cameras.fetched.copy()
        for resource in resources:
            assert (await client.get(base + resource, headers=auth)).status_code == status
        assert cameras.fetched == before


async def test_camera_continuity_after_an_older_writer(client, cameras, pool):
    uid, auth, _, body = await publish(client, GATE)
    # Simulate a missed update by an agent that does not maintain camera history.
    await pool.execute("UPDATE paired_devices SET dashboard_revision=3 WHERE pairing_id=$1", uid)
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert "stream_since_revision" not in row
    edit = document(GATE, assignment=body["assignment"], revision=3)
    edit["dashboard"]["tiles"][0]["stream_since_revision"] = 1
    assert (await client.post(SAVE, headers=auth, json=edit)).status_code == 422
    del edit["dashboard"]["tiles"][0]["stream_since_revision"]
    assert (await client.post(SAVE, headers=auth, json=edit)).status_code == 200
    del cameras.states[GATE]
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["state"] == "unavailable" and row["stream_since_revision"] == 3


async def test_removal_during_outage_and_reselect(client, cameras):
    uid, auth, editor, body = await publish(client, GATE, YARD)
    base = await open_player(client, auth, body)
    remaining = document(YARD, assignment=body["assignment"], revision=1)
    cameras.fail = True
    assert (await client.post(SAVE, headers=auth, json=remaining)).status_code == 403
    assert (await client.post(SAVE, headers=editor, json=remaining)).status_code == 200
    assert (await client.get(base + "master.m3u8", headers=auth)).status_code == 409
    cameras.fail = False
    body["revision"] = 2
    assert (await client.post(OPEN, headers=auth, json=body)).status_code == 403
    both = document(GATE, YARD, assignment=body["assignment"], revision=2)
    assert (await client.post(SAVE, headers=editor, json=both)).status_code == 409
    assert (await choose(client, editor, GATE, 2)).status_code == 200
    assert (await client.post(SAVE, headers=editor, json=both)).status_code == 200
    # Skip the intermediate feed. Only the uninterrupted camera keeps local consent.
    feed = (await client.get(DISPLAY, headers=auth)).json()
    assert feed["revision"] == 3
    assert {r["entity_id"]: r["stream_since_revision"] for r in feed["entities"]} == {GATE: 3, YARD: 1}
    assert (await client.get(base + "master.m3u8", headers=auth)).status_code == 409
    assert not cameras.fetched


async def test_snapshot_only_and_invalid_source(client, cameras):
    _, auth, _, body = await publish(client, GATE)
    attrs = cameras.states[GATE]["attributes"]
    attrs["supported_features"] = 0
    row, = (await client.get(DISPLAY, headers=auth)).json()["entities"]
    assert row["camera_mode"] == "snapshot_only"
    assert (await client.post(OPEN, headers=auth, json=body)).json()["detail"] == "snapshot_only"
    assert not cameras.started
    attrs["supported_features"] = 2
    for source in ("https://private/api/hls/bad/master_playlist.m3u8", "//private/file",
                   ROOT + "../private", ROOT + "master_playlist.m3u8?token=private", None):
        cameras.source = source
        result = await client.post(OPEN, headers=auth, json=body)
        assert result.status_code == 502
        assert "private" not in result.text and TOKEN not in result.text
    assert not streams._streams and not cameras.fetched


@pytest.mark.parametrize("video", ["avc1.4d401f", "hvc1.1.6.L150"])
async def test_muxed_aac_uses_the_same_paired_stream_and_must_match_init(client, cameras, video):
    uid, auth, _, body = await publish(client, GATE)
    _, other = await display(client)
    base = await open_player(client, auth, body)
    codecs = video + ",mp4a.40.2"
    cameras.resources[hls.MASTER] = hls.PLAYLIST_TYPE, MASTER.replace("avc1.4d401f", codecs).encode()
    master, _, init, _, segment = await paths(client, auth, base)
    assert codecs in (await client.get(base + master, headers=auth)).text
    for invalid in (INIT, INIT + b"sounOpus", INIT.replace(b"vide", b"soun") + b"mp4a"):
        cameras.resources["init.mp4"] = "video/mp4", invalid
        assert (await client.get(base + init, headers=auth)).status_code == 502
    muxed = INIT + b"sounmp4a"
    cameras.resources["init.mp4"] = "video/mp4", muxed
    assert (await client.get(base + init, headers=auth)).content == muxed
    assert (await client.get(base + segment, headers=auth)).content == VIDEO
    assert (await client.get(base + init, headers=other)).status_code == 403
    assert await registry.revoke(uid)
    assert (await client.get(base + segment, headers=auth)).status_code == 401


async def test_no_redirects_wrong_types_or_upstream_errors(client, cameras):
    _, auth, _, body = await publish(client, GATE)
    base = await open_player(client, auth, body)
    master, media, init, key, segment = await paths(client, auth, base)
    for resource, path, item in [
        (master, hls.MASTER, 302), (media, hls.MEDIA, 500),
        (media, hls.MEDIA, (hls.PLAYLIST_TYPE, b"private" * 20000)),
        (media, hls.MEDIA, (hls.PLAYLIST_TYPE, PLAYLIST.replace("gate.key", "https://private").encode())),
        (init, "init.mp4", ("text/html", b"private")),
        (init, "init.mp4", ("video/mp4", INIT + b"soun")),
        (init, "init.mp4", ("video/mp4", INIT + b"sounmp4a")),
        (init, "init.mp4", ("video/mp4", MASTER.encode())),
        (key, "gate.key", ("application/octet-stream", b"short")),
        (key, "gate.key", ("application/octet-stream", b"long" * 5)),
        (segment, "segment/7.m4s", ("video/iso.segment", b"")),
        (segment, "segment/7.m4s", (hls.PLAYLIST_TYPE, MASTER.encode())),
        (segment, "segment/7.m4s", ("video/iso.segment", MASTER.encode())),
        (segment, "segment/7.m4s", ("video/iso.segment", b"private")),
    ]:
        cameras.resources[path] = item
        result = await client.get(base + resource, headers=auth)
        assert result.status_code == 502 and "location" not in result.headers
        assert "private" not in result.text and TOKEN not in result.text
        assert result.headers["cache-control"] == "no-store"


@pytest.mark.parametrize("path, bad", [
    (hls.MASTER, MASTER.replace("playlist.m3u8", "//private/stream.m3u8")),
    (hls.MASTER, MASTER.replace("avc1.4d401f", "mp4a.40.2")),
    (hls.MASTER, MASTER.replace("avc1.4d401f", "avc1.4d401f,opus")),
    (hls.MASTER, MASTER.replace("avc1.4d401f", "avc1.4d401f,mp4a.40.2,mp4a.40.2")),
    (hls.MASTER, MASTER.replace('4d401f"', '4d401f,mp4a.40.2",AUDIO="other"')),
    (hls.MASTER, MASTER + '#EXT-X-MEDIA:TYPE=AUDIO,URI="private"'),
    (hls.MEDIA, PLAYLIST.replace("init.mp4", "../init.mp4")),
    (hls.MEDIA, PLAYLIST.replace("gate.key", "%2fprivate.key")),
    (hls.MEDIA, PLAYLIST.replace("gate.key", 'gate.key",URI="private')),
    (hls.MEDIA, PLAYLIST.replace("./segment/7.m4s", "/api/hls/abcd/segment/7.m4s")),
    (hls.MEDIA, PLAYLIST.replace("./segment/7.m4s", "https://private/7.m4s")),
    (hls.MEDIA, PLAYLIST.replace("./segment/7.m4s", "./segment/7.m4s?token=private")),
    (hls.MEDIA, PLAYLIST + '#EXT-X-SESSION-DATA:URI="private"'),
    (hls.MEDIA, PLAYLIST + "#EXTINF:3.000,"),
])
def test_reject_unknown_or_unsafe_manifests(path, bad):
    with pytest.raises(ValueError):
        hls.rewrite(path, bad.encode(), lambda _: "local")


async def test_stop_replacement_and_pending_segment(client, cameras):
    _, auth, _, body = await publish(client, GATE)
    _, other = await display(client)
    original = await open_player(client, auth, body)
    base = await open_player(client, auth, body)
    assert (await client.get(original + "master.m3u8", headers=auth)).status_code == 410
    path = base.rstrip("/")
    assert (await client.delete(path, headers=other)).status_code == 403
    segment = (await paths(client, auth, base))[-1]

    async def pause():
        assert (await client.delete(path, headers=auth)).status_code == 204

    cameras.during = pause
    response = await client.get(base + segment, headers=auth)
    assert response.status_code == 410 and VIDEO not in response.content
    assert not streams._streams
    assert (await client.delete(path, headers=auth)).status_code == 204


async def test_revoked_before_camera_start(client, cameras):
    uid, auth, _, body = await publish(client, GATE)

    async def revoke():
        assert await registry.revoke(uid)

    cameras.preflight = revoke
    assert (await client.post(OPEN, headers=auth, json=body)).status_code == 401
    assert not cameras.started and not streams._streams


async def test_sliding_window_and_plain_fmp4(client, cameras):
    _, auth, _, body = await publish(client, GATE)
    base = await open_player(client, auth, body)
    _, media, _, _, encrypted = await paths(client, auth, base)
    clear = PLAYLIST.replace("segment/7.m4s", "segment/8.m4s")
    clear = re.sub(r"#EXT-X-KEY:.*", "#EXT-X-KEY:METHOD=NONE", clear)
    cameras.resources[hls.MEDIA] = (hls.PLAYLIST_TYPE, clear.encode())
    updated = await client.get(base + media, headers=auth)
    segment = updated.text.splitlines()[-1]
    assert segment != encrypted and segment.endswith(".m4s")
    cameras.resources["segment/8.m4s"] = ("video/iso.segment", VIDEO)
    assert (await client.get(base + segment, headers=auth)).status_code == 502
    data = b"\x00\x00\x00\x08moof\x00\x00\x00\x18mdat" + VIDEO
    cameras.resources["segment/8.m4s"] = ("video/iso.segment", data)
    assert (await client.get(base + segment, headers=auth)).content == data
