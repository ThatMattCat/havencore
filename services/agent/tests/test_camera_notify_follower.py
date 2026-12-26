"""The follower against a stand-in worker, real pairings and isolated tables.

Every event is hand-written. No hint leaves this process: the hint and the
announcement are stand-ins that count what they were asked.
"""
from datetime import datetime, timedelta, timezone

import pytest

from selene_agent.camera_notify import decide as d
from selene_agent.camera_notify import follower as f
from selene_agent.camera_notify import settings as chosen
from selene_agent.camera_notify import store
from selene_agent.utils import agent_state, config
from selene_agent.utils.device_registry import device_registry
from tests.test_camera_notify_decide import change, row
from tests.test_device_registry import pool  # noqa: F401

T0 = datetime(2026, 12, 20, 20, 0, tzinfo=timezone.utc)  # noon at home
A = "20261220-195800-porch"
B = "20261220-195930-porch"
C = "20261220-200100-porch"
YARD = "20261220-195900-yard"


def at(event, level="concern", **extra):
    """A row whose event ended a few seconds after its id's time, in UTC."""
    return row(event, level, **extra)


class StandInWorker:
    """The worker's list as the follower reads it: a token per boot and revision."""

    def __init__(self):
        self.stored, self.boot, self.revision, self.stamp, self.gone = {}, "boot1", 0, {}, []
        self.down = False
        self.asked = []

    def put(self, *rows):
        for found in rows:
            self.revision += 1
            self.stored[found["id"]] = found
            self.stamp[found["id"]] = self.revision

    def remove(self, event):
        self.revision += 1
        del self.stored[event], self.stamp[event]
        self.gone.append((self.revision, event))

    def restart(self):
        self.boot, self.revision = self.boot + "x", 0
        self.stamp = {name: 0 for name in self.stored}
        self.gone = []

    def token(self):
        return f"{self.boot}-{self.revision}"

    def _up(self, what):
        self.asked.append(what)
        if self.down:
            raise f.WorkerAway("down")

    async def newest(self, before=""):
        self._up("newest")
        names = sorted((n for n in self.stored if not before or n < before), reverse=True)
        return {"events": [self.stored[n] for n in names[:500]], "next": None, "token": self.token()}

    async def changes(self, token):
        self._up("changes")
        boot, _, number = token.partition("-")
        if boot != self.boot:
            return {"token": self.token(), "reset": True}
        since = int(number)
        return {"token": self.token(),
                "changed": [self.stored[n] for n, r in self.stamp.items() if r > since],
                "gone": [n for r, n in self.gone if r > since]}

    async def rows(self, ids):
        self._up("rows")
        return [self.stored[n] for n in ids if n in self.stored]

    async def camera_names(self):
        return {"porch": "Front porch", "yard": "Back yard"}


class Clock:
    def __init__(self, now=T0):
        self.now = now

    def __call__(self):
        return self.now

    def tick(self, **delta):
        self.now += timedelta(**delta)


class Outside:
    """Everything that could leave the agent, counted."""

    def __init__(self):
        self.hints, self.spoken, self.hint_error, self.refuse = [], [], None, {}

    async def hint(self, endpoint, notification):
        self.hints.append((endpoint, str(notification)))
        return self.hint_error if endpoint else "no_endpoint"

    async def announce(self, manager, target, *, mode, text, volume, notifier=None):
        self.spoken.append((target, mode, text, volume))
        error = self.refuse.get(target)
        return {"target": target, "played": error is None, "via": "speaker" if error is None else None, "error": error}


@pytest.fixture
async def world(pool, monkeypatch):
    await agent_state.ensure_schema()
    await store.ensure_schema()
    monkeypatch.setattr(config, "CURRENT_TIMEZONE", "America/Los_Angeles")
    worker, clock, outside = StandInWorker(), Clock(), Outside()
    monkeypatch.setattr(store, "now", clock)

    def follower():
        return f.Follower(worker=worker, now=clock, announce=outside.announce, hint=outside.hint)

    first = follower()
    # The notifier first ran an hour ago: older events are not its business.
    await first._baseline(T0 - timedelta(hours=1))
    return worker, clock, outside, follower, first


async def save(**parts):
    wanted = change(**parts)
    current = await chosen.load()
    return await chosen.save(wanted.model_copy(update={"revision": current.revision}))


async def phone(cameras=("porch",), notify=True, endpoint="https://ntfy.example/topic1", label="Phone"):
    token = (await device_registry.invite()).token
    device = (await device_registry.claim(token, label)).device
    await device_registry.set_event_cameras(device.pairing_id, list(cameras))
    await device_registry.set_event_notify(device.pairing_id, notify)
    if endpoint:
        await store.register(device.pairing_id, endpoint)
    return device.pairing_id


async def decisions(mode=None):
    rows = await store.recent(modes=[mode] if mode else ["shadow", "live"], limit=500)
    return {(r["event_id"], r["channel"]): r for r in reversed(rows)}


async def reasons(mode=None):
    return {key: ("send:" if r["send"] else "") + r["reason"] for key, r in (await decisions(mode)).items()}


# ---- shadow --------------------------------------------------------------------
async def test_shadow_records_and_sends_nothing(pool, world):
    worker, clock, outside, follower, first = world
    await phone()
    worker.put(at(A), at(YARD, "none"))
    assert await first.step() == {"decided": 2}
    found = await decisions()
    assert found[(A, "phone")]["mode"] == "shadow" and found[(A, "phone")]["send"]
    assert found[(A, "phone")]["devices"] == ["Phone"] and found[(A, "phone")]["note"] is None
    assert found[(A, "phone")]["text"] == "A person stood at the door."
    assert found[(A, "speaker")]["reason"] == d.CHANNEL_OFF
    assert found[(YARD, "phone")]["reason"] == d.BELOW_LEVEL
    assert outside.hints == [] and outside.spoken == []
    assert await pool.fetchval("SELECT count(*) FROM camera_notifications") == 0


async def test_shadow_says_when_nobody_would_be_told(pool, world):
    worker, clock, outside, follower, first = world
    await phone(notify=False)            # may view the camera, was not opted in
    await phone(cameras=("yard",))       # opted in, another camera
    worker.put(at(A))
    await first.step()
    found = (await decisions())[(A, "phone")]
    assert found["send"] and found["note"] == d.NO_DEVICE and found["devices"] == []


async def test_nothing_is_decided_twice(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A))
    await first.step()
    # The same row again: its pictures were made, it moved to the share, it was judged again the same.
    worker.put(at(A, stored="share"), at(A, verdict=dict(level="concern", reason="Same.", at="later")))
    assert await first.step() == {}
    assert await pool.fetchval("SELECT count(*) FROM camera_notify_decisions") == 2


async def test_an_event_waits_for_its_verdict(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A, "missing", state="recording"))
    assert await first.step() == {}
    worker.put(at(A, "missing"))  # analysed, the verdict follows
    assert await first.step() == {}
    assert await decisions() == {}
    clock.tick(seconds=20)
    worker.put(at(A, "concern"))
    assert await first.step() == {"decided": 1}
    assert (await reasons())[(A, "phone")] == "send:first"


async def test_no_verdict_in_time_is_recorded_once(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A, "missing"))
    await first.step()
    clock.tick(minutes=16)
    await first.step()
    await first.step()
    assert await reasons() == {(A, "phone"): d.NO_VERDICT, (A, "speaker"): d.NO_VERDICT}
    # A verdict that arrives long after is noted and never told.
    worker.put(at(A, "concern"))
    assert await first.step() == {"noted": 1}
    assert (await reasons())[(A, "phone")] == d.NO_VERDICT


async def test_a_failed_verdict_is_shown_and_a_later_good_one_can_still_notify(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A, verdict=dict(level=None, error="timeout", by="model")))
    await first.step()
    assert (await reasons())[(A, "phone")] == d.NO_VERDICT
    clock.tick(minutes=2)
    worker.put(at(A, "concern"))
    await first.step()
    assert (await reasons())[(A, "phone")] == "send:first"


# ---- restarts and downtime -----------------------------------------------------
async def test_an_agent_restart_decides_nothing_again(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    worker.put(at(A))
    await first.step()
    await first.step()
    assert len(outside.hints) == 1
    again = follower()  # a new process: no token, reads the newest events
    clock.tick(seconds=30)
    assert await again.step() == {}
    assert len(outside.hints) == 1
    assert await pool.fetchval("SELECT count(*) FROM camera_notifications") == 1


async def test_a_worker_restart_decides_nothing_again_and_misses_nothing(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    worker.put(at(A))
    await first.step()
    worker.restart()
    worker.put(at(B, "concern"))  # a new visit, judged right after the restart
    clock.tick(seconds=40)
    assert await first.step() == {"decided": 1}
    assert worker.asked[-2:] == ["changes", "newest"]
    assert (await reasons("live"))[(B, "phone")] == "send:first"
    assert await pool.fetchval("SELECT count(*) FROM camera_notifications") == 2


async def test_events_judged_while_the_agent_was_down_are_missed_not_sent(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    worker.put(at(A))                      # ended at 19:58:40, judged while nothing followed
    clock.tick(minutes=30)
    late = follower()
    assert await late.step() == {"decided": 1}
    assert await reasons("live") == {(A, "phone"): d.MISSED, (A, "speaker"): d.MISSED}
    assert outside.hints == [] and await pool.fetchval("SELECT count(*) FROM camera_notifications") == 0
    # One that ended a few minutes before the restart is still news.
    recent = "20261220-202500-porch"
    worker.put(at(recent))
    assert await late.step() == {"decided": 1}
    assert (await reasons("live"))[(recent, "phone")] == "send:first"


async def test_events_judged_while_the_worker_was_away_are_missed(pool, world):
    worker, clock, outside, follower, first = world
    await first.step()
    worker.down = True
    with pytest.raises(f.WorkerAway):
        await first.step()
    assert first.status["worker"] == "unreachable"
    worker.put(at(A))
    clock.tick(minutes=20)
    worker.down = False
    await first.step()
    assert (await reasons())[(A, "phone")] == d.MISSED and first.status["worker"] == "ok"


async def test_a_verdict_that_came_too_late_says_so(pool, world):
    worker, clock, outside, follower, first = world
    await first.step()
    clock.tick(minutes=20)
    worker.put(at(C))  # it ended after the follower started, which ran the whole time: the analysis queued
    await first.step()
    assert (await reasons())[(C, "phone")] == d.LATE


async def test_events_from_before_the_notifier_existed_are_not_listed(pool, world):
    worker, clock, outside, follower, first = world
    old = "20261219-101500-porch"
    worker.put(at(old), at("20261220-180000-porch"))  # a day before, and two hours before
    assert await first.step() == {"noted": 2}
    assert await decisions() == {}
    # And an old event judged again with another level is not told either.
    worker.put(at(A))
    await first.step()
    clock.tick(hours=3)
    worker.put(at(A, "none"), at(old, "none"))
    assert await first.step() == {"noted": 2}
    assert set(await decisions()) == {(A, "phone"), (A, "speaker")}


# ---- one notification per visit ------------------------------------------------
async def test_a_visit_is_told_once_and_again_when_it_rises(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, phone__levels=["notable", "concern"])
    who = await phone()
    worker.put(at(A, "notable"))
    await first.step()
    clock.tick(seconds=90)
    worker.put(at(A, "notable", linked={"next": B}), at(B, "notable", linked={"previous": A}))
    await first.step()
    clock.tick(seconds=90)
    again = follower()  # the visit key holds over a restart
    worker.put(at(C, "concern", linked={"previous": B}))
    await again.step()
    found = await reasons("live")
    assert [found[(e, "phone")] for e in (A, B, C)] == ["send:first", d.VISIT_TOLD, "send:escalation"]
    rows = await store.inbox(who)
    assert [(r["event_id"], r["visit_id"], r["kind"], r["previous_level"]) for r in rows] == [
        (C, A, "escalation", "notable"), (A, A, "first", None)]
    assert len(outside.hints) == 2


async def test_an_event_that_rises_itself_is_told_again(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, phone__levels=["notable", "concern"])
    await phone()
    worker.put(at(A, "notable"))
    await first.step()
    clock.tick(seconds=30)
    worker.put(at(A, "concern"))  # judged again once its neighbour was linked
    await first.step()
    rows = await pool.fetch("SELECT kind, level FROM camera_notifications ORDER BY created_at")
    assert [tuple(r) for r in rows] == [("first", "notable"), ("escalation", "concern")]


async def test_the_owner_lowering_it_in_time_is_recorded(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A, "missing"))
    await first.step()
    worker.put(at(A, verdict=dict(level="none", model="concern", owner=True, reason="The gardener.")))
    await first.step()
    assert (await reasons())[(A, "phone")] == d.OWNER_LOWERED


async def test_the_visit_of_an_event_whose_earlier_one_was_never_seen(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A, "none", linked={"next": B}), at(B, "none", linked={"previous": A, "next": C}))
    await first.step()
    lone = follower()
    worker.put(at(C, linked={"previous": B}))
    await lone.step()
    assert (await decisions())[(C, "phone")]["visit_id"] == A


# ---- live delivery -------------------------------------------------------------
async def test_live_queues_for_the_phones_that_opted_in_and_hints_them(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    told = await phone(label="Mine")
    silent = await phone(endpoint=None, label="No push")
    await phone(notify=False, label="Viewer")
    await phone(cameras=("yard",), label="Yard only")
    worker.put(at(A))
    await first.step()
    found = (await decisions("live"))[(A, "phone")]
    assert found["send"] and sorted(found["devices"]) == ["Mine", "No push"]
    rows = await pool.fetch("SELECT pairing_id, hinted_at, hint_attempts, hint_error FROM camera_notifications")
    assert {r["pairing_id"] for r in rows} == {told, silent}
    # One hint, to the one registered endpoint, carrying one opaque id.
    assert [endpoint for endpoint, _ in outside.hints] == ["https://ntfy.example/topic1", None]
    by = {r["pairing_id"]: r for r in rows}
    assert by[told]["hinted_at"] is not None and by[told]["hint_error"] is None
    assert by[silent]["hinted_at"] is None and by[silent]["hint_error"] == "no_endpoint"
    await first.step()
    assert len(outside.hints) == 2  # the phone without an endpoint is not asked again


async def test_a_failed_hint_is_retried_a_bounded_number_of_times(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    outside.hint_error = "unreachable"
    worker.put(at(A))
    for _ in range(12):
        await first.step()
        clock.tick(seconds=30)
    assert len(outside.hints) == store.HINT_ATTEMPTS
    row_ = await pool.fetchrow("SELECT hinted_at, hint_attempts, hint_error FROM camera_notifications")
    assert (row_["hinted_at"], row_["hint_attempts"], row_["hint_error"]) == (None, 3, "unreachable")


async def test_a_hint_waits_between_tries_and_stops_when_the_event_is_old(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    outside.hint_error = "http_503"
    worker.put(at(A))
    await first.step()
    await first.step()
    assert len(outside.hints) == 1  # not again within the pause
    clock.tick(minutes=11)
    await first.step()
    assert len(outside.hints) == 1  # and not once it is no longer news


async def test_revoking_or_opting_out_stops_the_hint(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    one, two, three = await phone(label="One"), await phone(label="Two"), await phone(label="Three")
    outside.hint_error = "unreachable"
    worker.put(at(A))
    await first.step()
    assert len(outside.hints) == 3
    await device_registry.revoke(one)
    await device_registry.set_event_notify(two, False)
    await device_registry.set_event_cameras(three, ["yard"])
    clock.tick(seconds=61)
    await first.step()
    assert len(outside.hints) == 3


async def test_turning_the_switch_off_stops_hints_that_were_waiting(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone()
    outside.hint_error = "unreachable"
    worker.put(at(A))
    await first.step()
    current = await chosen.load()
    await chosen.save(current.model_copy(update={"enabled": False}))
    clock.tick(seconds=61)
    await first.step()
    assert len(outside.hints) == 1


async def test_live_with_nobody_opted_in_sends_nothing_and_says_why(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True)
    await phone(notify=False)
    worker.put(at(A))
    await first.step()
    assert (await reasons("live"))[(A, "phone")] == d.NO_DEVICE
    assert outside.hints == []


async def test_the_speaker_is_asked_once_per_target_and_refusals_are_recorded(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, speaker__enabled=True, speaker__targets=["Kitchen", "Tablet"], speaker__volume=40)
    outside.refuse["Tablet"] = "display is busy"
    worker.put(at(A))
    await first.step()
    await first.step()
    assert [(t, m, v) for t, m, _, v in outside.spoken] == [("Kitchen", "speak", 40), ("Tablet", "speak", 40)]
    text = outside.spoken[0][2]
    assert text == "A concern at the Front porch camera: a person." and "Jordan" not in text
    found = (await decisions("live"))[(A, "speaker")]
    assert found["delivery"] == [
        {"target": "Kitchen", "played": True, "via": "speaker", "error": None},
        {"target": "Tablet", "played": False, "via": None, "error": "display is busy"}]
    assert found["text"] == text


async def test_an_announcement_left_by_a_crash_is_given_up_not_spoken_late(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, speaker__enabled=True, speaker__targets=["Kitchen"])
    current = await chosen.load()
    async with pool.acquire() as conn:
        ids = await store.write(conn, event=A, visit=A, camera="porch", mode="live", at=T0, texts={"speaker": "x"},
                                decisions=[d.Decision("speaker", True, d.FIRST, "concern", devices=("Kitchen",))])
    await store.remember(A, A, "porch", "concern", True, T0)
    clock.tick(seconds=30)
    await follower().step()
    assert outside.spoken == []
    assert (await decisions("live"))[(A, "speaker")]["delivery"][0]["error"] == "the notifier restarted before it spoke"
    # And a decision that was claimed is never spoken a second time.
    assert await first._speak(ids["speaker"], "x", ("Kitchen",), current) == []


async def test_a_chime_carries_no_words(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, speaker__enabled=True, speaker__targets=["Kitchen"], speaker__mode="chime")
    worker.put(at(A))
    await first.step()
    assert outside.spoken == [("Kitchen", "chime", "", None)]
    assert (await decisions("live"))[(A, "speaker")]["text"] is None


# ---- deleted events ------------------------------------------------------------
async def test_a_deleted_event_loses_its_words(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A))
    await first.step()
    worker.remove(A)
    await first.step()
    found = (await decisions())[(A, "phone")]
    assert found["gone"] and found["text"] is None and found["send"]
    worker.put(at(A))  # restored from Recently deleted
    await first.step()
    found = (await decisions())[(A, "phone")]
    assert not found["gone"] and found["text"] is None
    assert await pool.fetchval("SELECT count(*) FROM camera_notify_decisions") == 2


# ---- the replay ----------------------------------------------------------------
async def test_a_replay_decides_stored_events_at_their_own_time_and_sends_nothing(pool, world):
    worker, clock, outside, follower, first = world
    await save(enabled=True, phone__levels=["notable", "concern"], speaker__enabled=True, speaker__targets=["Kitchen"])
    await phone()
    night = "20261219-080000-porch"    # midnight at home: notable is quiet
    worker.put(
        at("20261218-200000-porch", "notable"),                               # too old for a two-day replay
        at(night, "notable"),
        at("20261219-200000-porch", "notable", linked={"next": "20261219-200200-porch"}),
        at("20261219-200200-porch", "concern", linked={"previous": "20261219-200000-porch"}),
        at("20261219-210000-yard", "concern"),
        at("20261220-190000-porch", "none"),
        at("20261220-191000-porch", "missing", state="recording"),
        at("20261220-192000-porch", verdict=dict(level=None, error="timeout")),
    )
    summary = await first.replay(2)
    assert outside.hints == [] and outside.spoken == []
    assert await pool.fetchval("SELECT count(*) FROM camera_notifications") == 0
    assert summary["events"] == 6 and summary["days"] == 2
    assert summary["levels"] == {"notable": 2, "concern": 2, "none": 1, "unknown": 1}
    phone_, speaker = summary["channels"]["phone"], summary["channels"]["speaker"]
    # The porch visit twice (first, then risen) and the yard once.
    assert phone_["would_send"] == 3 and phone_["visits_told"] == 2 and phone_["recipients"] == ["Phone"]
    assert phone_["not_sent"] == {d.QUIET_HOURS: 1, d.BELOW_LEVEL: 1, d.NO_VERDICT: 1}
    assert speaker["would_send"] == 2 and speaker["not_sent"] == {d.BELOW_LEVEL: 3, d.NO_VERDICT: 1}
    assert speaker["recipients"] == ["Kitchen"]
    by_day = {day["day"]: day for day in summary["per_day"]}
    assert by_day["2026-12-19"]["phone"] == {"send": 3, "escalations": 1}
    assert by_day["2026-12-19"]["speaker"] == {"send": 2, "escalations": 0}
    assert by_day["2026-12-19"]["events"] == 4 and by_day["2026-12-20"]["events"] == 2
    rows = await store.recent(modes=["replay"], limit=100)
    assert {r["mode"] for r in rows} == {"replay"} and len(rows) == 12
    risen = next(r for r in rows if r["event_id"] == "20261219-200200-porch" and r["channel"] == "phone")
    assert (risen["reason"], risen["previous_level"], risen["visit_id"]) == (d.ESCALATION, "notable", "20261219-200000-porch")
    # The yard has no opted-in phone: it still reads as what the settings would do.
    yard = next(r for r in rows if r["event_id"] == "20261219-210000-yard" and r["channel"] == "phone")
    assert yard["send"] and yard["note"] == d.NO_DEVICE and yard["devices"] == []
    # A second replay replaces the first, and the live list never shows replay rows.
    await first.replay(2)
    assert len(await store.recent(modes=["replay"], limit=100)) == 12
    assert await decisions() == {}
    assert (await f.last_replay())["events"] == 6


async def test_a_replay_leaves_the_live_ledger_alone(pool, world):
    worker, clock, outside, follower, first = world
    worker.put(at(A))
    await first.replay(1)
    await first.step()
    assert (await reasons())[(A, "phone")] == "send:first"  # not "already told" by the replay


# ---- the stored decisions -------------------------------------------------------
async def test_counts_per_day_and_the_telling_list(pool, world):
    worker, clock, outside, follower, first = world
    await save(phone__levels=["notable", "concern"], phone__max_per_hour=1)
    worker.put(at(A), at(B, "notable"), at(YARD, "none"))
    await first.step()
    days = await store.per_day(modes=["shadow", "live"], tz="America/Los_Angeles")
    counted = {(r["day"], r["channel"], r["send"], r["reason"]): r["n"] for r in days}
    assert counted[("2026-12-20", "phone", True, d.FIRST)] == 1
    assert counted[("2026-12-20", "phone", False, d.RATE_LIMIT)] == 1
    assert counted[("2026-12-20", "phone", False, d.BELOW_LEVEL)] == 1
    assert counted[("2026-12-20", "speaker", False, d.CHANNEL_OFF)] == 3
    telling = await store.recent(modes=["shadow", "live"], telling=True)
    assert {r["event_id"] for r in telling} == {A, B}
    assert len(await store.for_events([A, YARD, "20261220-000000-nowhere"])) == 4
