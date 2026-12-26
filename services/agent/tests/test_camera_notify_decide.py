"""The decision for one event on one channel. Hand-written events only."""
from datetime import datetime, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from selene_agent.camera_notify import decide as d
from selene_agent.camera_notify.settings import Settings, defaults, parse

HOME = ZoneInfo("America/Los_Angeles")
WALK = "20261220-101500-porch"
NEXT = "20261220-101700-porch"
THIRD = "20261220-101900-porch"
NOON = datetime(2026, 12, 20, 12, 0, tzinfo=HOME)


def row(event=WALK, level="concern", **extra):
    found = dict(
        id=event, camera=event[16:], state="analysed", duration_ms=40000,
        started_at=f"{event[:4]}-{event[4:6]}-{event[6:8]}T{event[9:11]}:{event[11:13]}:00+00:00",
        kinds={"person": 1, "vehicle": 0, "animal": 0}, names=["Jordan"],
        thumbs={"v": "0123456789abcdef"},
    )
    if level != "missing":
        found["verdict"] = dict(level=level, reason="A person stood at the door.", by="model", at="2026-12-20T10:16:10+00:00")
    return found | extra


def event(*args, **extra):
    return d.event_of(row(*args, **extra))


def change(**parts) -> Settings:
    """The defaults with some values replaced, checked like a save."""
    data = defaults().model_dump()
    for path, value in parts.items():
        node = data
        *first, last = path.split("__")
        for key in first:
            node = node[key]
        node[last] = value
    return Settings.model_validate(data)


def ask(found, settings=None, channel="phone", local=NOON, *, told=None, sent=0, held=0, recipients=("Phone",),
        live=True):
    return d.decide(found, settings or defaults(), channel, local, told=told, sent_last_hour=sent, held=held,
                    recipients=recipients, live=live)


# ---- the row -----------------------------------------------------------------
def test_a_row_becomes_an_event():
    found = event(linked={"previous": "20261220-101300-porch", "next": NEXT}, carried=["Taylor"])
    assert (found.id, found.camera, found.level, found.judged, found.finished) == (WALK, "porch", "concern", True, True)
    assert found.ended_at == datetime(2026, 12, 20, 10, 15, 40, tzinfo=timezone.utc)
    assert found.previous == "20261220-101300-porch"
    assert found.kinds == {"person": 1} and found.names == ("Jordan", "Taylor")
    assert found.thumbs_v == "0123456789abcdef"


@pytest.mark.parametrize("bad", [
    {}, {"id": "nope"}, {"id": WALK, "camera": "yard"}, None, {"id": "../../etc", "camera": "etc"},
])
def test_what_is_no_row_is_no_event(bad):
    assert d.event_of(bad) is None


def test_a_link_to_another_camera_or_a_later_event_is_no_visit():
    assert event(linked={"previous": "20261220-101300-yard"}).previous is None
    assert event(linked={"previous": NEXT}).previous is None
    assert event(linked={"previous": "x"}).previous is None


def test_the_owners_level_stands_and_the_verdicts_is_beside_it():
    found = d.event_of(row(verdict=dict(level="none", model="concern", owner=True, reason="The gardener.")))
    assert (found.level, found.model_level, found.owner) == ("none", "concern", True)


def test_a_failed_or_missing_verdict_has_no_level():
    failed = d.event_of(row(verdict=dict(level=None, error="timeout", by="model")))
    assert failed.judged and failed.level is None
    missing = event(level="missing")
    assert not missing.judged and missing.level is None
    assert not d.event_of(row(state="recording")).finished
    assert d.event_of(row(state="analysis_failed", level="missing")).finished


# ---- levels ------------------------------------------------------------------
def test_defaults_tell_a_concern_on_the_phone_and_nothing_else():
    assert ask(event()).send and ask(event()).reason == d.FIRST
    assert ask(event(level="notable")).reason == d.BELOW_LEVEL
    assert ask(event(level="none")).reason == d.BELOW_LEVEL
    assert ask(event(), channel="speaker").reason == d.CHANNEL_OFF


def test_notable_notifies_when_the_owner_chooses_it():
    both = change(phone__levels=["notable", "concern"])
    assert ask(event(level="notable"), both).send
    assert ask(event(level="none"), both).reason == d.BELOW_LEVEL
    only = change(phone__levels=["notable"])
    assert ask(event(level="concern"), only).reason == d.BELOW_LEVEL
    nothing = change(phone__levels=[])
    assert not ask(event(), nothing).send


def test_a_failed_verdict_never_notifies_and_says_so():
    for found in (event(level="missing"), d.event_of(row(verdict=dict(level=None, error="timeout")))):
        for channel in ("phone", "speaker"):
            assert ask(found, change(speaker__enabled=True), channel).reason == d.NO_VERDICT


def test_the_owners_correction_decides():
    lowered = d.event_of(row(verdict=dict(level="none", model="concern", owner=True)))
    assert ask(lowered).reason == d.OWNER_LOWERED
    raised = d.event_of(row(verdict=dict(level="concern", model="none", owner=True)))
    assert ask(raised).send
    # Lowered from a level that would not have notified anyway.
    quiet = d.event_of(row(verdict=dict(level="none", model="notable", owner=True)))
    assert ask(quiet).reason == d.BELOW_LEVEL


def test_channel_and_camera_switches():
    assert ask(event(), change(phone__enabled=False)).reason == d.CHANNEL_OFF
    assert ask(event(), change(cameras={"porch": False})).reason == d.CAMERA_OFF
    assert ask(event(), change(cameras={"yard": False, "porch": True})).send


# ---- quiet hours on the home's clock ------------------------------------------
def at(hour, minute=0, day=20, month=12):
    return datetime(2026, month, day, hour, minute, tzinfo=HOME)


def test_default_quiet_hours():
    both = change(phone__levels=["notable", "concern"], speaker__enabled=True,
                  speaker__levels=["notable", "concern"], speaker__targets=["Kitchen"])
    night, day = at(23, 30), at(12)
    # A concern reaches the phone at any hour. Notable is silent at night.
    assert ask(event(), both, local=night).send
    assert ask(event(level="notable"), both, local=night).reason == d.QUIET_HOURS
    assert ask(event(level="notable"), both, local=day).send
    # A speaker is silent at night for every level until the owner says otherwise.
    for level in ("concern", "notable"):
        assert ask(event(level=level), both, "speaker", night, recipients=("Kitchen",)).reason == d.QUIET_HOURS
        assert ask(event(level=level), both, "speaker", day, recipients=("Kitchen",)).send
    loud = change(speaker__enabled=True, speaker__targets=["Kitchen"],
                  speaker__quiet={"concern": dict(on=False, start="22:00", end="07:00"),
                                  "notable": dict(on=True, start="22:00", end="07:00")})
    assert ask(event(), loud, "speaker", night, recipients=("Kitchen",)).send


@pytest.mark.parametrize("hour, minute, quiet", [
    (21, 59, False), (22, 0, True), (23, 59, True), (0, 0, True), (6, 59, True), (7, 0, False), (12, 0, False),
])
def test_a_window_over_midnight(hour, minute, quiet):
    window = defaults().phone.quiet["notable"]
    assert d.in_quiet(window, at(hour, minute)) is quiet


def test_a_window_inside_one_day_the_whole_day_and_off():
    settings = change(phone__quiet={"concern": dict(on=True, start="09:00", end="17:00"),
                                    "notable": dict(on=True, start="08:00", end="08:00")})
    assert d.in_quiet(settings.phone.quiet["concern"], at(9)) and d.in_quiet(settings.phone.quiet["concern"], at(16, 59))
    assert not d.in_quiet(settings.phone.quiet["concern"], at(17)) and not d.in_quiet(settings.phone.quiet["concern"], at(8, 59))
    assert all(d.in_quiet(settings.phone.quiet["notable"], at(hour)) for hour in range(24))
    assert not d.in_quiet(defaults().phone.quiet["concern"], at(23))


def test_quiet_hours_follow_the_home_clock_over_a_clock_change():
    window = defaults().phone.quiet["notable"]  # 22:00 to 07:00
    # 8 March 2026: 02:00 becomes 03:00. 14:30 UTC is 07:30 at home, an hour
    # earlier by the sun than the day before, and no longer quiet.
    assert d.in_quiet(window, datetime(2026, 3, 7, 14, 30, tzinfo=timezone.utc).astimezone(HOME))       # 06:30 PST
    assert not d.in_quiet(window, datetime(2026, 3, 8, 14, 30, tzinfo=timezone.utc).astimezone(HOME))   # 07:30 PDT
    assert d.in_quiet(window, datetime(2026, 3, 8, 13, 30, tzinfo=timezone.utc).astimezone(HOME))       # 06:30 PDT
    # 1 November 2026: 01:30 happens twice. Both are quiet, and 07:00 ends it once.
    assert d.in_quiet(window, datetime(2026, 11, 1, 8, 30, tzinfo=timezone.utc).astimezone(HOME))       # 01:30 PDT
    assert d.in_quiet(window, datetime(2026, 11, 1, 9, 30, tzinfo=timezone.utc).astimezone(HOME))       # 01:30 PST
    assert d.in_quiet(window, datetime(2026, 11, 1, 14, 59, tzinfo=timezone.utc).astimezone(HOME))      # 06:59 PST
    assert not d.in_quiet(window, datetime(2026, 11, 1, 15, 0, tzinfo=timezone.utc).astimezone(HOME))   # 07:00 PST
    # A window in the hour that is skipped never comes that night.
    gap = change(phone__quiet={"concern": dict(on=True, start="02:10", end="02:50"),
                               "notable": dict(on=True, start="22:00", end="07:00")}).phone.quiet["concern"]
    moments = [datetime(2026, 3, 8, 9, 0, tzinfo=timezone.utc) + timedelta(minutes=5 * i) for i in range(36)]
    assert not any(d.in_quiet(gap, moment.astimezone(HOME)) for moment in moments)


async def test_evaluate_reads_the_home_clock_from_any_zone():
    both = change(phone__levels=["notable", "concern"])
    late = datetime(2026, 12, 21, 7, 30, tzinfo=timezone.utc)  # 23:30 the evening before at home
    phone, _ = await d.evaluate(event(level="notable"), WALK, both, late, d.Ledger(),
                                recipients={"phone": ["Phone"]}, live=True, tz=HOME)
    assert phone.reason == d.QUIET_HOURS
    phone, _ = await d.evaluate(event(level="notable"), WALK, both, late, d.Ledger(),
                                recipients={"phone": ["Phone"]}, live=True, tz=timezone.utc)
    assert phone.send


# ---- one notification per visit -----------------------------------------------
def test_a_visit_is_told_once_and_again_only_when_it_rises():
    both = change(phone__levels=["notable", "concern"])
    assert ask(event(NEXT), both, told="concern").reason == d.VISIT_TOLD
    assert ask(event(NEXT, "notable"), both, told="concern").reason == d.VISIT_TOLD
    assert ask(event(NEXT, "notable"), both, told="notable").reason == d.VISIT_TOLD
    risen = ask(event(NEXT), both, told="notable")
    assert risen.send and risen.reason == d.ESCALATION and risen.previous_level == "notable"
    first = ask(event(NEXT), both)
    assert first.reason == d.FIRST and first.previous_level is None


async def test_a_chain_of_events_is_one_visit_per_channel():
    settings = change(phone__levels=["notable", "concern"], speaker__enabled=True, speaker__targets=["Kitchen"])
    ledger, who = d.Ledger(), {"phone": ["Phone"], "speaker": ["Kitchen"]}
    now = NOON

    async def run(found):
        return await d.evaluate(found, WALK, settings, now, ledger, recipients=who, live=True, tz=HOME)

    phone, speaker = await run(event(WALK, "notable"))
    assert phone.send and phone.reason == d.FIRST
    assert speaker.reason == d.BELOW_LEVEL  # the speaker tells a concern only
    phone, speaker = await run(event(NEXT, "notable"))
    assert phone.reason == d.VISIT_TOLD
    phone, speaker = await run(event(THIRD, "concern"))
    assert phone.reason == d.ESCALATION and phone.previous_level == "notable"
    assert speaker.send and speaker.reason == d.FIRST  # the first the speaker hears of it
    phone, speaker = await run(event("20261220-102100-porch", "concern"))
    assert phone.reason == d.VISIT_TOLD and speaker.reason == d.VISIT_TOLD
    # Another visit is told on its own.
    phone, _ = await d.evaluate(event("20261220-110000-porch"), "20261220-110000-porch", settings, now, ledger,
                                recipients=who, live=True, tz=HOME)
    assert phone.reason == d.FIRST


async def test_a_visit_held_back_by_quiet_hours_is_told_when_they_end():
    both = change(phone__levels=["notable", "concern"])
    ledger = d.Ledger()
    night = datetime(2026, 12, 20, 6, 58, tzinfo=HOME)
    phone, _ = await d.evaluate(event(WALK, "notable"), WALK, both, night, ledger,
                                recipients={"phone": ["Phone"]}, live=True, tz=HOME)
    assert phone.reason == d.QUIET_HOURS
    phone, _ = await d.evaluate(event(NEXT, "notable"), WALK, both, night + timedelta(minutes=3), ledger,
                                recipients={"phone": ["Phone"]}, live=True, tz=HOME)
    assert phone.send and phone.reason == d.FIRST


# ---- the hourly limit ----------------------------------------------------------
def test_the_limit_holds_back_and_the_next_one_says_how_many():
    assert ask(event(), sent=3).send
    assert ask(event(), sent=4).reason == d.RATE_LIMIT
    after = ask(event(), sent=2, held=3)
    assert after.send and after.more == 3
    assert ask(event(), change(phone__max_per_hour=1), sent=1).reason == d.RATE_LIMIT


async def test_the_limit_counts_one_rolling_hour_per_channel():
    settings = change(phone__max_per_hour=2, speaker__enabled=True, speaker__targets=["Kitchen"],
                      speaker__max_per_hour=1)
    ledger, who = d.Ledger(), {"phone": ["Phone"], "speaker": ["Kitchen"]}
    seen = []
    for minute in (0, 5, 10, 15, 20):
        name = f"20261220-12{minute:02d}00-porch"
        seen.append(await d.evaluate(event(name), name, settings, NOON + timedelta(minutes=minute), ledger,
                                     recipients=who, live=True, tz=HOME))
    assert [p.reason for p, _ in seen] == [d.FIRST, d.FIRST, d.RATE_LIMIT, d.RATE_LIMIT, d.RATE_LIMIT]
    assert [s.reason for _, s in seen] == [d.FIRST, d.RATE_LIMIT, d.RATE_LIMIT, d.RATE_LIMIT, d.RATE_LIMIT]
    # An hour after the first one room is free again, and the summary is on it.
    name = "20261220-130100-porch"
    phone, speaker = await d.evaluate(event(name), name, settings, NOON + timedelta(minutes=61), ledger,
                                      recipients=who, live=True, tz=HOME)
    assert phone.send and phone.more == 3
    assert speaker.send and speaker.more == 4
    name = "20261220-130200-porch"
    phone, _ = await d.evaluate(event(name), name, settings, NOON + timedelta(minutes=62), ledger,
                                recipients=who, live=True, tz=HOME)
    assert phone.reason == d.RATE_LIMIT  # 12:05 and 13:01 are both inside the hour


# ---- who receives it, shadow and live -----------------------------------------
def test_nobody_to_tell():
    live = ask(event(), recipients=(), live=True)
    assert not live.send and live.reason == d.NO_DEVICE
    # In shadow nothing is sent anyway: it still says what the settings would do.
    shadow = ask(event(), recipients=(), live=False)
    assert shadow.send and shadow.reason == d.FIRST and shadow.note == d.NO_DEVICE and shadow.devices == ()
    told = ask(event(), recipients=("Phone", "Tablet"), live=False)
    assert told.send and told.note is None and told.devices == ("Phone", "Tablet")


def test_the_order_of_reasons():
    """The first reason that applies is the one given."""
    settings = change(phone__enabled=False, cameras={"porch": False})
    assert ask(event(level="missing"), settings, told="concern", sent=9, recipients=()).reason == d.NO_VERDICT
    assert ask(event(level="none"), settings, told="concern", sent=9, recipients=()).reason == d.CHANNEL_OFF
    settings = change(cameras={"porch": False})
    assert ask(event(level="none"), settings, told="concern", sent=9, recipients=()).reason == d.CAMERA_OFF
    night = at(23)
    quiet = change(phone__quiet={"concern": dict(on=True, start="22:00", end="07:00"),
                                 "notable": dict(on=True, start="22:00", end="07:00")})
    assert ask(event(level="none"), quiet, local=night, told="concern", sent=9, recipients=()).reason == d.BELOW_LEVEL
    assert ask(event(), quiet, local=night, told="concern", sent=9, recipients=()).reason == d.VISIT_TOLD
    assert ask(event(), quiet, local=night, sent=9, recipients=()).reason == d.QUIET_HOURS
    assert ask(event(), sent=9, recipients=()).reason == d.NO_DEVICE
    assert ask(event(), sent=9).reason == d.RATE_LIMIT


# ---- settings ------------------------------------------------------------------
def test_the_defaults_are_off_and_careful():
    found = defaults()
    assert found.enabled is False and found.revision == 0
    assert found.phone.enabled and found.phone.levels == ["concern"] and found.phone.max_per_hour == 4
    assert not found.phone.quiet["concern"].on and found.phone.quiet["notable"].on
    assert (found.phone.quiet["notable"].start, found.phone.quiet["notable"].end) == ("22:00", "07:00")
    assert not found.speaker.enabled and found.speaker.mode == "speak" and not found.speaker.say_names
    assert found.speaker.quiet["concern"].on and found.speaker.quiet["notable"].on
    assert found.speaker.targets == [] and found.speaker.volume is None


@pytest.mark.parametrize("path, value", [
    ("enabled", "yes"), ("enabled", 1), ("revision", -1),
    ("phone__levels", ["none"]), ("phone__levels", ["concern", "concern"]), ("phone__levels", "concern"),
    ("phone__max_per_hour", 0), ("phone__max_per_hour", 31), ("phone__max_per_hour", "4"),
    ("phone__quiet", {"concern": dict(on=True, start="22:00", end="07:00")}),
    ("phone__quiet", {"concern": dict(on=True, start="24:00", end="07:00"), "notable": dict(on=True, start="22:00", end="07:00")}),
    ("phone__quiet", {"concern": dict(on=True, start="9:00", end="07:00"), "notable": dict(on=True, start="22:00", end="07:00")}),
    ("phone__quiet", {"concern": dict(on="true", start="22:00", end="07:00"), "notable": dict(on=True, start="22:00", end="07:00")}),
    ("speaker__mode", "shout"), ("speaker__volume", 0), ("speaker__volume", 101),
    ("speaker__targets", ["Kitchen", "kitchen"]), ("speaker__targets", [""]), ("speaker__targets", ["x\x00y"]),
    ("speaker__targets", [f"Speaker {i}" for i in range(9)]), ("speaker__say_names", "no"),
    ("cameras", {"Front Door": True}), ("cameras", {"porch": "on"}), ("phone__extra", True),
])
def test_what_a_save_refuses(path, value):
    with pytest.raises(ValidationError):
        change(**{path: value})


def test_what_a_save_tidies():
    found = change(phone__levels=["notable", "concern"], speaker__targets=["  Living   Room "])
    assert found.phone.levels == ["concern", "notable"] and found.speaker.targets == ["Living Room"]


@pytest.mark.parametrize("stored", [None, "", "not json", "[]", '{"enabled": true}', '{"enabled": true, "phone": 1}'])
def test_a_damaged_row_reads_as_off(stored):
    assert parse(stored) == defaults()


def test_a_stored_row_reads_back():
    wanted = change(enabled=True, phone__levels=["notable", "concern"], cameras={"porch": False})
    assert parse(wanted.model_dump_json()) == wanted
