"""The phones' inbox, the dashboard's settings and the two channels.

Stand-ins only: a hand-written worker list, real pairings and grants in
isolated tables, and a hint and a speaker that count what they were asked.
"""
import io
import json
import wave
from argparse import Namespace
from datetime import timedelta
from uuid import uuid4

import httpx
import pytest

from selene_agent.api import camera_notify, event_playback, room_audio
from selene_agent.autonomy.notifiers import SpeakerNotifier
from selene_agent.camera_notify import channels, decide as d, settings as chosen, store
from selene_agent.camera_notify import follower as f
from selene_agent.utils import agent_state, config
from selene_agent.utils.device_registry import device_registry
from tests.test_camera_notify_decide import change, event, row
from tests.test_camera_notify_follower import A, B, T0, YARD, Clock, Outside, StandInWorker, at
from tests.test_device_registry import pool  # noqa: F401
from tests.test_displays import display
from tests.test_pairing import client  # noqa: F401
from tests.test_permissions import HEADERS as PERMISSIONS, access, load, write
from tests.test_rooms import pair

BASE = "/api/companion/pairing/camera-notifications"
WEB = "/api/camera-notify"
DASH = {"Origin": "https://agent", "X-HavenCore-Dashboard": "camera-notify"}
ORIGIN = "https://ntfy.example"
TOPIC = ORIGIN + "/upAbc123"
FIELDS = {"id", "kind", "visit", "event", "camera", "camera_name", "started_at", "level", "current_level",
          "previous_level", "sentence", "more", "thumb", "created_at", "expires_at", "seen_at"}


@pytest.fixture
async def home(pool, client, monkeypatch):
    """The agent with a stand-in worker behind both the follower and the paired routes."""
    await agent_state.ensure_schema()
    await store.ensure_schema()
    monkeypatch.setattr(config, "CURRENT_TIMEZONE", "America/Los_Angeles")
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", ORIGIN)
    worker, clock, outside = StandInWorker(), Clock(), Outside()
    monkeypatch.setattr(store, "now", clock)
    notifier = f.Follower(worker=worker, now=clock, announce=outside.announce, hint=outside.hint)
    await notifier._baseline(T0 - timedelta(hours=1))
    app = client._transport.app.app
    app.include_router(camera_notify.router, prefix="/api")
    app.state.camera_notifier = notifier
    hooks = Namespace(before=None, asked=[])

    async def read(path, params=None):
        hooks.asked.append((path, dict(params or {})))
        if worker.down:
            event_playback.fail(503, "camera_unavailable")
        if hooks.before:
            await hooks.before()
        if path == "events/page":
            return {"events": await worker.rows(params["ids"].split(","))}
        raise AssertionError(path)

    async def names():
        return await worker.camera_names()

    monkeypatch.setattr(event_playback, "_json", read)
    monkeypatch.setattr(event_playback, "_camera_names", names)
    return Namespace(worker=worker, clock=clock, outside=outside, notifier=notifier, hooks=hooks, client=client)


async def opted_in(client, *cameras, notify=True):
    uid, auth = await pair(client)
    await device_registry.set_event_cameras(uid, list(cameras or ("porch",)))
    await device_registry.set_event_notify(uid, notify)
    return uid, auth


async def live(**parts):
    wanted = change(enabled=True, **parts)
    current = await chosen.load()
    return await chosen.save(wanted.model_copy(update={"revision": current.revision}))


# ---- the hint ------------------------------------------------------------------
async def test_a_hint_carries_one_opaque_id_and_nothing_else(monkeypatch):
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", ORIGIN)
    sent = []

    def answer(request):
        sent.append(request)
        return httpx.Response(200, json={"id": "x"})

    real = httpx.AsyncClient
    monkeypatch.setattr(channels.httpx, "AsyncClient",
                        lambda **options: real(transport=httpx.MockTransport(answer), **options))
    notification = uuid4()
    assert await channels.hint(TOPIC, notification) is None
    request, = sent
    assert str(request.url) == TOPIC and request.method == "POST"
    assert json.loads(request.content) == {"type": "camera_hint", "id": str(notification)}
    assert channels.hint_payload(notification) == {"type": "camera_hint", "id": str(notification)}
    # Nothing of an event can be in it: the function is not given one.
    for word in ("porch", "concern", "person", "2026", "Jordan", "door"):
        assert word not in request.content.decode() and word not in " ".join(request.headers.values())


@pytest.mark.parametrize("endpoint, code", [
    (None, "no_endpoint"), ("", "no_endpoint"),
    ("https://elsewhere.example/upAbc123", "endpoint_not_allowed"),
    (ORIGIN + "/a/b", "endpoint_not_allowed"), (ORIGIN + "/topic?x=1", "endpoint_not_allowed"),
])
async def test_a_hint_goes_to_the_owners_ntfy_server_only(monkeypatch, endpoint, code):
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", ORIGIN)
    monkeypatch.setattr(channels.httpx, "AsyncClient", lambda **options: pytest.fail("posted"))
    assert await channels.hint(endpoint, uuid4()) == code


async def test_no_ntfy_server_configured_means_no_hint_at_all(monkeypatch):
    monkeypatch.delenv("REMINDER_NTFY_ORIGIN", raising=False)
    monkeypatch.setattr(channels.httpx, "AsyncClient", lambda **options: pytest.fail("posted"))
    assert await channels.hint(TOPIC, uuid4()) == "endpoint_not_allowed"


async def test_a_refused_or_lost_hint_is_a_code_and_no_redirect_is_followed(monkeypatch):
    monkeypatch.setenv("REMINDER_NTFY_ORIGIN", ORIGIN)
    real, seen = httpx.AsyncClient, []

    def client_for(answer):
        def make(**options):
            seen.append(options)
            return real(transport=httpx.MockTransport(answer), **options)
        return make

    monkeypatch.setattr(channels.httpx, "AsyncClient", client_for(lambda r: httpx.Response(503)))
    assert await channels.hint(TOPIC, uuid4()) == "http_503"
    monkeypatch.setattr(channels.httpx, "AsyncClient",
                        client_for(lambda r: httpx.Response(302, headers={"Location": "https://elsewhere.example/"})))
    assert await channels.hint(TOPIC, uuid4()) == "http_302"

    def broken(request):
        raise httpx.ConnectError("down")

    monkeypatch.setattr(channels.httpx, "AsyncClient", client_for(broken))
    assert await channels.hint(TOPIC, uuid4()) == "unreachable"
    assert all(options["follow_redirects"] is False for options in seen)


# ---- what a speaker says ---------------------------------------------------------
def say(found, reason=d.FIRST, level="concern", more=0, names=False, camera="Front porch"):
    decision = d.Decision("speaker", True, reason, level, previous_level="notable" if reason == d.ESCALATION else None,
                          more=more)
    return channels.spoken(found, decision, camera, say_names=names)


def test_the_sentence_names_nobody_unless_the_owner_says_so():
    found = d.event_of(row(verdict=dict(level="concern", reason="Jordan’s friend “Sam” stood at the door 🚪 <b>twice</b>."),
                           kinds={"person": 2, "vehicle": 1, "animal": 0}))
    quiet = say(found)
    assert quiet == "A concern at the Front porch camera: two people and a vehicle."
    assert "Jordan" not in quiet and "Sam" not in quiet
    named = say(found, names=True)
    assert named == ("A concern at the Front porch camera: two people and a vehicle. "
                     "Jordan's friend Sam stood at the door twice.")


@pytest.mark.parametrize("text", [
    say(event()), say(event(), names=True), say(event(level="notable"), level="notable"),
    say(event(), d.ESCALATION), say(event(), more=3), say(event(), more=14),
    say(d.event_of(row(kinds={})), camera="Back_yard (left) 📷"), channels.TEST_SPOKEN,
])
def test_every_sentence_is_plain_enough_for_a_voice(text):
    assert text and len(text) <= 600
    assert all(c.isascii() and (c.isalnum() or c in " .,'?!:;-") for c in text), text


def test_the_other_sentences():
    assert say(event(level="notable"), level="notable") == "Worth a look at the Front porch camera: a person."
    assert say(event(), d.ESCALATION) == "Update for the Front porch camera. Now a concern: a person."
    assert say(event(), more=1).endswith("One more event since the last announcement.")
    assert say(event(), more=3).endswith("Three more events since the last announcement.")
    assert say(event(), more=14).endswith("14 more events since the last announcement.")
    assert say(d.event_of(row(kinds={"animal": 1}))) == "A concern at the Front porch camera: an animal."
    assert say(d.event_of(row(kinds={}))) == "A concern at the Front porch camera."
    long = channels.plain("word " * 200, 240)
    assert len(long) <= 241 and long.endswith(".")


def test_the_chime_is_a_short_sound_made_here():
    data = channels.chime()
    with wave.open(io.BytesIO(data)) as sound:
        seconds = sound.getnframes() / sound.getframerate()
        assert (sound.getnchannels(), sound.getsampwidth()) == (1, 2) and 0.5 < seconds < 1.0
        frames = sound.readframes(sound.getnframes())
    assert len(data) < 64 * 1024 and any(frames)  # not silence


# ---- the announcement path, with stand-ins ---------------------------------------
class StandInNotifier:
    def __init__(self, played=True, error=None, via="speaker", fail=False):
        self.calls, self.played, self.error, self.delivered_via, self.fail = [], played, error, via, fail

    async def send(self, *, title, body):
        self.calls.append(("send", title, body))
        if self.fail:
            raise RuntimeError("tts down at http://192.0.2.7:6015")
        return self.played

    async def play(self, data, mime):
        self.calls.append(("play", mime, data[:4]))
        return self.played


async def test_speak_and_chime_use_the_announcement_path_once():
    spoken = StandInNotifier()
    assert await channels.announce(None, "Kitchen", mode="speak", text="Hello.", volume=None, notifier=spoken) == {
        "target": "Kitchen", "played": True, "via": "speaker", "error": None}
    assert spoken.calls == [("send", "", "Hello.")]
    chimed = StandInNotifier(via="display")
    found = await channels.announce(None, "Tablet", mode="chime", text="", volume=30, notifier=chimed)
    assert found == {"target": "Tablet", "played": True, "via": "display", "error": None}
    assert chimed.calls == [("play", "audio/wav", b"RIFF")]


@pytest.mark.parametrize("reason", ["display is busy", "display is quiet", "display is offline", "player unavailable",
                                    "no announcement display matches 'Tablet'"])
async def test_a_busy_quiet_or_absent_target_is_recorded_and_not_tried_again(reason):
    refused = StandInNotifier(played=False, error=reason)
    found = await channels.announce(None, "Tablet", mode="speak", text="Hello.", volume=None, notifier=refused)
    assert found == {"target": "Tablet", "played": False, "via": None, "error": reason}
    assert len(refused.calls) == 1


async def test_a_failure_says_nothing_of_addresses_and_no_path_means_no_sound():
    broken = StandInNotifier(fail=True)
    found = await channels.announce(None, "Kitchen", mode="speak", text="Hello.", volume=None, notifier=broken)
    assert found["played"] is False and found["error"] == "the announcement failed"
    missing = await channels.announce(None, "Kitchen", mode="speak", text="Hello.", volume=None)
    assert missing["played"] is False and missing["error"] == "the announcement path is not ready"


class Staged:
    def __init__(self):
        self.put_calls = []

    async def put(self, data, *, content_type="audio/mpeg"):
        self.put_calls.append((data[:4], content_type))
        return "token"


class Tools:
    def __init__(self, result):
        self.calls, self.result = [], result

    async def execute_tool(self, name, payload):
        self.calls.append((name, payload))
        return json.dumps(self.result)


async def test_a_clip_that_is_not_speech_keeps_its_type_on_both_routes(monkeypatch):
    staged, tools = Staged(), Tools({"played": True, "player": "Kitchen"})
    notifier = SpeakerNotifier(tools, device="Kitchen", audio_store=staged, base_url="http://agent:6002")
    assert await notifier.play(channels.chime(), "audio/wav") and notifier.delivered_via == "speaker"
    assert staged.put_calls == [(b"RIFF", "audio/wav")]
    assert tools.calls[0][0] == "mass_play_announcement" and tools.calls[0][1]["player_name"] == "Kitchen"
    # No player by that name: the display takes the same clip, with its type.
    asked = []

    async def display_announce(name, mime, data, volume=None):
        asked.append((name, mime, data[:4], volume))
        return {"played": False, "display": name, "error": "display is busy"}

    monkeypatch.setattr(room_audio, "announce", display_announce)
    tools = Tools({"played": False, "error": "no player matches 'Tablet'"})
    notifier = SpeakerNotifier(tools, device="Tablet", audio_store=Staged(), volume=0.3)
    assert not await notifier.play(channels.chime(), "audio/wav")
    assert asked == [("Tablet", "audio/wav", b"RIFF", 30)] and notifier.error == "display is busy"
    assert not await SpeakerNotifier(tools, device="").play(b"x") and not await notifier.play(b"")


# ---- the phones' routes ----------------------------------------------------------
async def test_who_may_read_notifications(home):
    c = home.client
    assert (await c.get(BASE)).status_code == 401
    _, viewer = await opted_in(c, notify=False)  # may view the events, was not opted in
    for call in (c.get(BASE, headers=viewer), c.post(BASE, headers=viewer, json={"endpoint": TOPIC}),
                 c.get(f"{BASE}/{uuid4()}", headers=viewer),
                 c.post(BASE + "/seen", headers=viewer, json={"ids": [str(uuid4())]})):
        reply = await call
        assert reply.status_code == 403 and reply.json() == {"detail": "notify_access_required"}
        assert reply.headers["cache-control"] == "private, no-store"
    uid, plain = await pair(c)
    assert (await c.get(BASE, headers=plain)).status_code == 403
    assert not await device_registry.set_event_notify(uid, True) or (await c.get(BASE, headers=plain)).status_code == 403
    _, tablet = await display(c)
    assert (await c.get(BASE, headers=tablet)).status_code == 403
    _, auth = await opted_in(c)
    assert (await c.get(BASE.replace("https", "http"), headers=auth)).status_code == 200
    insecure = await c.get("http://agent" + BASE, headers=auth)
    assert insecure.status_code == 403 and insecure.json() == {"detail": "HTTPS required"}
    assert home.hooks.asked == []  # nobody without the opt-in reached the worker


async def test_the_opt_in_is_not_part_of_the_event_grant(home):
    c = home.client
    uid, auth = await pair(c)
    await device_registry.set_event_cameras(uid, ["porch"])
    assert (await c.get(BASE, headers=auth)).status_code == 403
    assert await store.recipients("porch") == []
    await device_registry.set_event_notify(uid, True)
    assert (await c.get(BASE, headers=auth)).json() == {"notifications": []}
    assert [p["pairing_id"] for p in await store.recipients("porch")] == [uid]
    # Taking the cameras away takes the opt-in and the hint address with them.
    await store.register(uid, TOPIC)
    await device_registry.set_event_cameras(uid, [])
    found = await home.client.get(BASE, headers=auth)
    assert found.status_code == 403
    assert await home.notifier.worker.camera_names() and await store.recipients(None) == []
    await device_registry.set_event_cameras(uid, ["porch"])
    assert (await c.get(BASE, headers=auth)).status_code == 403  # the cameras came back, the opt-in did not


async def test_a_notification_as_the_phone_gets_it(home):
    c = home.client
    await live(phone__levels=["notable", "concern"])
    uid, auth = await opted_in(c)
    posted = await c.post(BASE, headers=auth, json={"endpoint": TOPIC})
    assert posted.json() == {"notifications": [], "push": True}
    home.worker.put(at(A, "notable"))
    await home.notifier.step()
    (endpoint, hinted), = home.outside.hints
    assert endpoint == TOPIC
    reply = await c.get(BASE, headers=auth)
    assert reply.status_code == 200
    assert reply.headers["cache-control"] == "private, no-store" and reply.headers["x-content-type-options"] == "nosniff"
    item, = reply.json()["notifications"]
    assert set(item) == FIELDS
    assert item == {
        "id": hinted, "kind": "first", "visit": A, "event": A, "camera": "porch", "camera_name": "Front porch",
        "started_at": "2026-12-20T11:58:00-08:00", "level": "notable", "current_level": "notable",
        "previous_level": None, "sentence": "A person stood at the door.", "more": 0,
        "thumb": f"/api/companion/pairing/camera-events/{A}/thumb.jpg?kind=subject&size=1&v=0123456789abcdef",
        "created_at": "2026-12-20T12:00:00-08:00", "expires_at": "2026-12-21T12:00:00-08:00", "seen_at": None,
    }
    assert (await c.get(f"{BASE}/{hinted}", headers=auth)).json() == item
    # The visit rises: a second notification with the same visit, saying what it was.
    home.clock.tick(seconds=90)
    home.worker.put(at(B, "concern", linked={"previous": A}, thumbs=None))
    await home.notifier.step()
    newest, first = (await c.get(BASE, headers=auth)).json()["notifications"]
    assert (newest["kind"], newest["visit"], newest["event"], newest["level"], newest["previous_level"]) == (
        "escalation", A, B, "concern", "notable")
    assert newest["thumb"] is None and first["id"] == hinted
    assert [n["id"] for n in (await c.post(BASE, headers=auth, json={"endpoint": None})).json()["notifications"]] == [
        newest["id"], hinted]
    # The owner corrected the first event since: the level it was told at stays, the level now is beside it.
    home.worker.put(at(A, verdict=dict(level="none", model="notable", owner=True, reason="The gardener.")))
    first = (await c.get(f"{BASE}/{hinted}", headers=auth)).json()
    assert (first["level"], first["current_level"], first["sentence"]) == ("notable", "none", "The gardener.")


async def test_seen_and_unseen(home):
    c = home.client
    await live()
    uid, auth = await opted_in(c)
    other, other_auth = await opted_in(c)
    home.worker.put(at(A))
    await home.notifier.step()
    mine, = (await c.get(BASE, headers=auth)).json()["notifications"]
    theirs, = (await c.get(BASE, headers=other_auth)).json()["notifications"]
    assert mine["id"] != theirs["id"]
    # One phone cannot read or mark another's.
    assert (await c.get(f"{BASE}/{theirs['id']}", headers=auth)).status_code == 404
    assert (await c.post(BASE + "/seen", headers=auth, json={"ids": [theirs["id"]]})).json() == {"seen": 0}
    assert (await c.post(BASE + "/seen", headers=auth, json={"ids": [mine["id"], str(uuid4())]})).json() == {"seen": 1}
    assert (await c.post(BASE + "/seen", headers=auth, json={"ids": [mine["id"]]})).json() == {"seen": 0}
    assert (await c.get(BASE + "?unseen=true", headers=auth)).json() == {"notifications": []}
    seen, = (await c.get(BASE, headers=auth)).json()["notifications"]
    assert seen["seen_at"] is not None
    assert len((await c.get(BASE + "?unseen=true", headers=other_auth)).json()["notifications"]) == 1
    for bad in ({"ids": []}, {"ids": ["x"]}, {"ids": [mine["id"]], "all": True}, {}):
        assert (await c.post(BASE + "/seen", headers=auth, json=bad)).status_code == 422
    assert (await c.get(BASE + "?limit=0", headers=auth)).status_code == 422
    assert (await c.get(BASE + "?camera=porch", headers=auth)).status_code == 422
    assert (await c.get(BASE + "/not-a-uuid", headers=auth)).status_code == 422


async def test_an_expired_notification_is_history_not_an_alert(home, pool):
    c = home.client
    await live()
    uid, auth = await opted_in(c)
    home.worker.put(at(A))
    await home.notifier.step()
    home.clock.tick(hours=25)
    assert (await c.get(BASE + "?unseen=true", headers=auth)).json() == {"notifications": []}
    assert len((await c.get(BASE, headers=auth)).json()["notifications"]) == 1
    home.clock.tick(days=7)
    assert (await c.get(BASE, headers=auth)).json() == {"notifications": []}
    await store.purge()
    assert await pool.fetchval("SELECT count(*) FROM camera_notifications") == 0


async def test_a_deleted_event_yields_nothing(home):
    c = home.client
    await live()
    uid, auth = await opted_in(c, "porch", "yard")
    home.worker.put(at(A), at(YARD))
    await home.notifier.step()
    both = (await c.get(BASE, headers=auth)).json()["notifications"]
    assert {n["event"] for n in both} == {A, YARD}
    gone = next(n["id"] for n in both if n["event"] == A)
    home.worker.remove(A)  # moved to Recently deleted
    assert [n["event"] for n in (await c.get(BASE, headers=auth)).json()["notifications"]] == [YARD]
    assert (await c.get(f"{BASE}/{gone}", headers=auth)).status_code == 404
    assert (await c.post(BASE, headers=auth, json={"endpoint": None})).json()["notifications"][0]["event"] == YARD


async def test_revoking_withdrawing_or_opting_out_stops_the_fetch_at_once(home):
    c = home.client
    await live()
    uid, auth = await opted_in(c, "porch", "yard")
    home.worker.put(at(A), at(YARD))
    await home.notifier.step()
    assert len((await c.get(BASE, headers=auth)).json()["notifications"]) == 2
    # A camera is withdrawn: its notifications are no longer listed.
    await device_registry.set_event_cameras(uid, ["yard"])
    assert [n["event"] for n in (await c.get(BASE, headers=auth)).json()["notifications"]] == [YARD]
    # The opt-in is withdrawn while the worker is answering: nothing is returned.
    async def withdraw():
        await device_registry.set_event_notify(uid, False)
    home.hooks.before = withdraw
    late = await c.get(BASE, headers=auth)
    assert late.status_code == 403 and late.json() == {"detail": "notify_access_required"}
    home.hooks.before = None
    assert (await c.get(BASE, headers=auth)).status_code == 403
    # Opted in again, then revoked while the worker is answering.
    await device_registry.set_event_notify(uid, True)
    assert (await c.get(BASE, headers=auth)).status_code == 200

    async def revoke():
        await device_registry.revoke(uid)
    home.hooks.before = revoke
    assert (await c.get(BASE, headers=auth)).status_code == 403
    home.hooks.before = None
    assert (await c.get(BASE, headers=auth)).status_code == 401


async def test_the_worker_being_away_is_an_error_not_an_empty_list(home):
    c = home.client
    await live()
    uid, auth = await opted_in(c)
    home.worker.put(at(A))
    await home.notifier.step()
    home.worker.down = True
    reply = await c.get(BASE, headers=auth)
    assert reply.status_code == 503 and reply.json() == {"detail": "camera_unavailable"}


async def test_an_endpoint_elsewhere_is_not_kept(home, pool):
    c = home.client
    uid, auth = await opted_in(c)
    reply = await c.post(BASE, headers=auth, json={"endpoint": "https://elsewhere.example/topic"})
    assert reply.json() == {"notifications": [], "push": False}
    assert await pool.fetchval("SELECT event_notify_endpoint FROM paired_devices WHERE pairing_id=$1", uid) is None
    await c.post(BASE, headers=auth, json={"endpoint": TOPIC})
    assert await pool.fetchval("SELECT event_notify_endpoint FROM paired_devices WHERE pairing_id=$1", uid) == TOPIC
    await c.post(BASE, headers=auth, json={"endpoint": None})
    assert await pool.fetchval("SELECT event_notify_endpoint FROM paired_devices WHERE pairing_id=$1", uid) is None
    assert (await c.post(BASE, headers=auth, json={})).status_code == 422
    assert (await c.post(BASE, headers=auth, json={"endpoint": TOPIC, "camera": "porch"})).status_code == 422


# ---- the Permissions page ---------------------------------------------------------
async def test_the_opt_in_on_the_permissions_page(home):
    c = home.client
    uid, auth = await pair(c)
    state = await load(c)
    assert state["requires"]["event_notify"] == "event_read"
    mine = access(state, uid)
    assert "event_notify" not in mine["grants"] and "event_read" not in mine["grants"]
    # Being told needs the viewing grant.
    await write(c, state, f"/devices/{uid}", status=422, access=mine | {"grants": mine["grants"] + ["event_notify"]})
    grants = mine["grants"] + ["event_read"]
    await write(c, state, f"/devices/{uid}", access=mine | {"grants": grants, "event_cameras": ["porch"]})
    state = await load(c)
    assert "event_notify" not in access(state, uid)["grants"]  # viewing alone never opts a phone in
    assert (await c.get(BASE, headers=auth)).status_code == 403
    mine = access(state, uid)
    await write(c, state, f"/devices/{uid}", access=mine | {"grants": mine["grants"] + ["event_notify"]})
    state = await load(c)
    assert "event_notify" in access(state, uid)["grants"]
    assert (await c.get(BASE, headers=auth)).status_code == 200
    mine = access(state, uid)
    await write(c, state, f"/devices/{uid}", access=mine | {"grants": [g for g in mine["grants"] if g != "event_notify"]})
    assert (await c.get(BASE, headers=auth)).status_code == 403
    assert "event_notify" not in (await c.get("/api/companion/pairing/me", headers=auth)).json()["scopes"]
    assert PERMISSIONS


# ---- the dashboard ----------------------------------------------------------------
async def test_the_dashboard_routes_take_the_dashboard_only(home):
    c = home.client
    _, auth = await opted_in(c)
    for headers in ({}, {"X-HavenCore-Dashboard": "permissions"}, DASH | auth, DASH | {"Origin": "https://evil.example"},
                    DASH | {"Sec-Fetch-Site": "cross-site"}):
        assert (await c.get(WEB, headers=headers)).status_code == 403
        assert (await c.post(WEB + "/test", headers=headers, json={"channel": "phone"})).status_code == 403
    no_origin = {"X-HavenCore-Dashboard": "camera-notify"}
    assert (await c.get(WEB, headers=no_origin)).status_code == 200
    assert (await c.post(WEB + "/test", headers=no_origin, json={"channel": "phone"})).status_code == 403
    assert home.outside.hints == []


async def test_it_starts_off_and_says_so(home):
    c = home.client
    await opted_in(c, "porch", "yard")
    await opted_in(c, notify=False)
    reply = await c.get(WEB, headers=DASH)
    assert reply.headers["cache-control"] == "no-store"
    found = reply.json()
    assert found["mode"] == "shadow" and found["settings"]["enabled"] is False
    assert found["settings"] == found["defaults"]
    assert found["cameras"] == [{"id": "porch", "name": "Front porch"}, {"id": "yard", "name": "Back yard"}]
    assert found["phones"] == [{"label": "Phone", "cameras": ["porch", "yard"], "push": False}]
    assert found["hints_ready"] is True and found["fresh_minutes"] == 15 and found["replay"] is None
    assert found["displays"] == []
    assert found["home"]["zone"] == "America/Los_Angeles"
    text = reply.text
    assert "ntfy.example" not in text and "endpoint" not in text and "pairing_id" not in text


async def test_saving_settings(home):
    c = home.client
    wanted = change(phone__levels=["notable", "concern"], cameras={"yard": False}).model_dump()
    saved = await c.put(WEB + "/settings", headers=DASH, json=wanted)
    assert saved.status_code == 200 and saved.json()["mode"] == "shadow"
    assert saved.json()["settings"]["revision"] == 1 and saved.json()["settings"]["phone"]["levels"] == ["concern", "notable"]
    # The page that still holds revision 0 is refused.
    assert (await c.put(WEB + "/settings", headers=DASH, json=wanted)).status_code == 409
    on = await c.put(WEB + "/settings", headers=DASH, json=wanted | {"revision": 1, "enabled": True})
    assert on.json()["mode"] == "live" and (await chosen.load()).enabled
    assert (await c.get(WEB, headers=DASH)).json()["mode"] == "live"
    bad = await c.put(WEB + "/settings", headers=DASH, json=wanted | {"revision": 2, "phone": wanted["phone"] | {"max_per_hour": 0}})
    assert bad.status_code == 422 and "phone.max_per_hour" in bad.json()["detail"]
    for body in ({}, [], wanted | {"extra": 1}, {"enabled": True}):
        assert (await c.put(WEB + "/settings", headers=DASH, json=body)).status_code == 422
    assert (await c.put(WEB + "/settings", headers=DASH, content=b"{nope")).status_code == 422
    assert (await chosen.load()).revision == 2


async def test_the_decisions_list_and_the_mark_on_an_event(home):
    c = home.client
    await opted_in(c)
    home.worker.put(at(A), at(YARD, "none"))
    await home.notifier.step()
    found = (await c.get(WEB + "/decisions", headers=DASH)).json()
    entry, = found["decisions"]  # the event whose level does not notify is counted, not listed
    assert (entry["event"], entry["camera"], entry["level"], entry["mode"], entry["gone"]) == (A, "porch", "concern", "shadow", False)
    assert entry["channels"]["phone"] == {
        "send": True, "reason": "first", "note": None, "devices": ["Phone"], "text": "A person stood at the door.",
        "previous_level": None, "more": 0, "delivery": None}
    assert entry["channels"]["speaker"]["reason"] == "channel_off"
    assert {(day["channel"], day["send"], day["reason"]): day["n"] for day in found["days"]} == {
        ("phone", True, "first"): 1, ("phone", False, "below_level"): 1, ("speaker", False, "channel_off"): 2}
    everything = (await c.get(WEB + "/decisions?everything=true", headers=DASH)).json()["decisions"]
    assert {e["event"] for e in everything} == {A, YARD}
    marks = (await c.get(f"{WEB}/events?ids={A},{YARD},nonsense,20261220-000000-nowhere", headers=DASH)).json()["events"]
    assert set(marks) == {A, YARD}
    assert marks[A]["phone"]["send"] and marks[A]["phone"]["mode"] == "shadow"
    assert marks[YARD]["phone"]["reason"] == "below_level"
    assert (await c.get(WEB + "/events", headers=DASH)).json() == {"events": {}}
    assert (await c.get(WEB + "/decisions?before=yesterday", headers=DASH)).status_code == 422


async def test_the_replay_from_the_dashboard(home):
    c = home.client
    home.worker.put(at(A), at(YARD, "none"))
    reply = await c.post(WEB + "/replay", headers=DASH, json={"days": 1})
    summary = reply.json()
    assert reply.status_code == 200 and summary["events"] == 2 and summary["channels"]["phone"]["would_send"] == 1
    assert (await c.get(WEB, headers=DASH)).json()["replay"]["events"] == 2
    listed = (await c.get(WEB + "/decisions?replay=true&everything=true", headers=DASH)).json()
    assert {e["mode"] for e in listed["decisions"]} == {"replay"} and len(listed["decisions"]) == 2
    assert (await c.get(WEB + "/decisions", headers=DASH)).json()["decisions"] == []
    # An event's mark is the replay's until the notifier itself has decided the event.
    marks = (await c.get(f"{WEB}/events?ids={A},{YARD}", headers=DASH)).json()["events"]
    assert {marks[A]["phone"]["mode"], marks[YARD]["speaker"]["mode"]} == {"replay"} and marks[A]["phone"]["send"]
    await home.notifier.step()
    marks = (await c.get(f"{WEB}/events?ids={A},{YARD}", headers=DASH)).json()["events"]
    assert {marks[A]["phone"]["mode"], marks[A]["speaker"]["mode"], marks[YARD]["phone"]["mode"]} == {"shadow"}
    for days in (0, 61, "7", None):
        assert (await c.post(WEB + "/replay", headers=DASH, json={"days": days})).status_code == 422
    home.worker.down = True
    assert (await c.post(WEB + "/replay", headers=DASH, json={"days": 1})).status_code == 503
    assert home.outside.hints == [] and home.outside.spoken == []


async def test_the_phone_test_button_works_while_the_switch_is_off(home, pool):
    c = home.client
    nobody = (await c.post(WEB + "/test", headers=DASH, json={"channel": "phone"})).json()
    assert nobody["sent"] == 0 and "No phone has Camera notifications" in nobody["problem"]
    uid, auth = await opted_in(c)
    await c.post(BASE, headers=auth, json={"endpoint": TOPIC})
    silent, _ = await opted_in(c)
    assert not (await chosen.load()).enabled
    result = (await c.post(WEB + "/test", headers=DASH, json={"channel": "phone"})).json()
    assert result["sent"] == 1 and result["problem"] is None
    assert result["results"] == [{"target": "Phone", "sent": True, "error": None},
                                 {"target": "Phone", "sent": False, "error": "no_endpoint"}]
    (endpoint, hinted), _ = home.outside.hints
    assert endpoint == TOPIC
    item, = (await c.get(BASE, headers=auth)).json()["notifications"]
    assert item == item | {
        "id": hinted, "kind": "test", "event": None, "visit": None, "camera": None, "camera_name": None,
        "level": None, "current_level": None, "thumb": None, "started_at": None,
        "sentence": "This is a test notification from HavenCore. No camera event happened."}
    assert home.hooks.asked == []  # a test asks the worker nothing
    # The follower never hints a test again, switch on or off.
    await live()
    home.clock.tick(seconds=120)
    await home.notifier.step()
    assert len(home.outside.hints) == 2
    listed = (await c.get(WEB + "/decisions", headers=DASH)).json()["decisions"]
    assert [(e["mode"], e["event"], e["channels"]["phone"]["reason"]) for e in listed] == [("test", None, "test")]
    assert (await c.post(WEB + "/test", headers=DASH, json={"channel": "fax"})).status_code == 422


async def test_the_speaker_test_button(home):
    c = home.client
    nobody = (await c.post(WEB + "/test", headers=DASH, json={"channel": "speaker"})).json()
    assert nobody["sent"] == 0 and nobody["problem"] == "No speaker or display is chosen."
    current = await chosen.load()
    await chosen.save(change(speaker__targets=["Kitchen", "Tablet"], speaker__volume=35).model_copy(
        update={"revision": current.revision}))
    home.outside.refuse["Tablet"] = "display is quiet"
    result = (await c.post(WEB + "/test", headers=DASH, json={"channel": "speaker"})).json()
    assert result["results"] == [{"target": "Kitchen", "sent": True, "error": None},
                                 {"target": "Tablet", "sent": False, "error": "display is quiet"}]
    assert home.outside.spoken == [("Kitchen", "speak", channels.TEST_SPOKEN, 35), ("Tablet", "speak", channels.TEST_SPOKEN, 35)]
    current = await chosen.load()
    await chosen.save(change(speaker__targets=["Kitchen"], speaker__mode="chime").model_copy(
        update={"revision": current.revision}))
    await c.post(WEB + "/test", headers=DASH, json={"channel": "speaker"})
    assert home.outside.spoken[-1] == ("Kitchen", "chime", "", None)
