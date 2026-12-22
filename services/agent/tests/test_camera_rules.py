"""Synthetic household replay. No agent startup, settings, recipients or live inputs."""

import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID
from zoneinfo import ZoneInfo

import pytest
from pydantic import ValidationError

from selene_agent.api.visit_models import Face, Fact, SourceObservation, Visit
from selene_agent.autonomy.camera_replay import examples
from selene_agent.autonomy.camera_rules import (
    Context,
    Policy,
    Presence,
    Previous,
    Window,
    resolve,
    simulate,
)

FIXTURE = Path(__file__).parent / "fixtures" / "camera_rules.json"
POLICY = Policy.model_validate_json(FIXTURE.read_bytes())
NOW = datetime(2030, 1, 10, 17, tzinfo=UTC)
AWAY = Context(at=NOW, presence=(Presence(state="away", at=NOW),))
MATRIX = {
    "solo": ("quiet", "history", "history"),
    "traffic": ("ignore", "ignore", "ignore"),
    "approach": ("history", "notify", "notify"),
    "wildlife": ("digest", "digest", "quiet"),
    "yard": ("notify", "priority", "priority"),
    "driveway": ("history", "notify", "notify"),
    "gate": ("notify", "priority", "priority"),
}


def policy(*rules, **settings):
    return Policy.model_validate_json(
        json.dumps(
            {
                "schema_version": 1,
                "delivery": "dry_run",
                "timezone": "America/New_York",
                "rules": rules,
                **settings,
            }
        )
    )


def rule(name="test", label="person", **conditions):
    return {
        "id": name,
        "camera": "demo_entry",
        "when": {"class": label, **conditions},
        "action": {"kind": "notify"},
    }


def sighting(i=1, member=1, **fields):
    return SourceObservation(
        **{
            "id": UUID(int=i),
            "member_id": UUID(int=100 + member),
            "camera": "demo_entry",
            "observed_at": NOW,
            "kind": "object",
            "label": "person",
            "validity": "current",
            "segment": 1,
            **fields,
        }
    )


def visit(*rows):
    return Visit(
        schema_version=1,
        camera="demo_entry",
        visit_id=UUID(int=10),
        revision=1,
        state="active",
        end_reason=None,
        observations=list(rows),
        face_evidence=[],
        clips=[],
        links=[],
    )


def decide(*rows, rules=POLICY, context=AWAY):
    return simulate(rules, context, visit(*rows), rows[0].id)


def check(result, name):
    return next(c for c in result.checks if c.rule_id == name)


def test_all_examples_have_reproducible_explanations_without_writes():
    results = {}
    for name, context, sample, trigger in examples():
        before = sample.model_dump_json()
        result = simulate(POLICY, context, sample, trigger)
        assert result == simulate(POLICY, context, sample, trigger)
        assert sample.model_dump_json() == before
        assert result.delivery == "dry_run"
        assert result.reason == "matched"
        assert check(result, result.rule_id).reason == "matched"
        assert len(result.checks) == len(POLICY.rules)
        assert result.household.source == (
            "sleep_schedule" if result.household.mode == "sleeping" else "presence"
        )
        results[name, result.household.mode] = result.outcome
        if name == "solo" and result.household.mode == "away":
            assert check(result, "door_alert").reason == "lower_rank"
            assert result.facts.count == 1 and result.facts.identity == "known"
            assert "person_id" not in result.model_dump_json()
    assert results == {
        (activity, mode): outcome
        for activity, outcomes in MATRIX.items()
        for mode, outcome in zip(("home", "away", "sleeping"), outcomes, strict=True)
    }


def test_cli_can_replay_without_services_or_side_effects():
    script = """
import os, runpy, sys
def guard(event, args):
    if event.startswith(('socket.', 'subprocess.', 'os.system', 'os.remove', 'os.rename')):
        raise AssertionError(event)
    if event == 'open' and args[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC):
        raise AssertionError('file write')
sys.addaudithook(guard)
runpy.run_module('selene_agent.autonomy.camera_replay', run_name='__main__')
for name in ('utils.config', 'utils.device_registry', 'autonomy.engine', 'autonomy.notifiers'):
    assert 'selene_agent.' + name not in sys.modules
"""
    output = subprocess.check_output(
        [sys.executable, "-B", "-c", script, str(FIXTURE), "--json"],
        cwd=FIXTURE.parents[2],
    )
    reports = [json.loads(line) for line in output.splitlines()]
    assert len(reports) == 21 and all(r["delivery"] == "dry_run" for r in reports)
    assert {r["activity"] for r in reports} == set(MATRIX)


@pytest.mark.parametrize(
    ("inputs", "status", "mode"),
    [
        ((), "missing", "unknown"),
        ((("unavailable", 0),), "unavailable", "unknown"),
        ((("home", 300),), "home", "home"),
        ((("away", 300.001),), "stale", "unknown"),
        ((("home", -1),), "future", "unknown"),
        ((("away", 0), ("home", 120)), "conflict", "unknown"),
        ((("away", 0), ("home", 301), ("home", -1)), "away", "away"),
    ],
)
def test_freshness_and_explicit_fallback(inputs, status, mode):
    context = Context(
        at=NOW,
        presence=tuple(
            Presence(state=state, at=NOW - timedelta(seconds=age))
            for state, age in inputs
        ),
    )
    yard = sighting(spatial=[Fact(kind="entry", zone="yard", at_ms=10)])
    result = decide(yard, context=context)
    assert (result.household.presence, result.household.mode) == (status, mode)
    if mode == "unknown":
        assert (result.outcome, result.rule_id, result.reason) == (
            "history",
            None,
            "default",
        )
        explicit = policy(rule(modes=["unknown"], presence=status))
        assert decide(yard, context=context, rules=explicit).outcome == "notify"
    if len(inputs) == 3:
        assert result.household.ignored == ("stale", "future")
        assert result.outcome == "priority"


def test_override_precedes_presence_and_sleep_only_applies_at_home():
    night = NOW - timedelta(hours=13)
    reading = Presence(state="away", at=night)
    assert resolve(POLICY, Context(at=night, presence=(reading,))).mode == "away"
    assert resolve(POLICY, Context(at=night)).mode == "unknown"
    manual = resolve(POLICY, Context(at=night, presence=(reading,), override="home"))
    assert (manual.mode, manual.source, manual.presence) == ("home", "override", "away")
    assert resolve(POLICY, Context(at=NOW, override="sleeping")).mode == "sleeping"


def test_weekday_overnight_and_schedule_boundaries():
    window = Window(start="22:00", end="07:00", days=(6,))
    sunday = datetime(2030, 1, 6, 22, tzinfo=UTC)
    assert not window.includes(sunday - timedelta(seconds=1))
    assert window.includes(sunday)
    assert window.includes(sunday + timedelta(hours=8, minutes=59))
    assert not window.includes(sunday + timedelta(hours=9))
    assert not window.includes(sunday + timedelta(days=1))
    scheduled = policy(rule(schedule={"start": "12:00", "end": "13:00", "days": [3]}))
    assert decide(sighting(), rules=scheduled).outcome == "notify"
    end = Context(at=NOW + timedelta(hours=1), override="away")
    assert (
        decide(sighting(), rules=scheduled, context=end).checks[0].reason == "schedule"
    )


def test_dst_gaps_folds_and_elapsed_freshness():
    zone = ZoneInfo("America/New_York")
    spring = datetime(2030, 3, 10, 7, tzinfo=UTC)
    fall = datetime(2030, 11, 3, 5, 30, tzinfo=UTC)
    for instant, start, end, expected in (
        (spring - timedelta(seconds=1), "02:00", "03:00", "history"),
        (spring, "02:00", "03:00", "history"),
        (spring, "02:30", "03:30", "notify"),
        (fall, "01:00", "02:00", "notify"),
        (fall + timedelta(hours=1), "01:00", "02:00", "notify"),
    ):
        scheduled = policy(rule(schedule={"start": start, "end": end}))
        result = decide(
            sighting(), rules=scheduled, context=Context(at=instant, override="home")
        )
        assert result.outcome == expected
    first = fall.astimezone(zone)
    second = (fall + timedelta(hours=1)).astimezone(zone)
    assert first.fold == 0 and second.fold == 1
    context = Context(at=second, presence=(Presence(state="home", at=first),))
    assert resolve(POLICY, context).presence == "stale"


DOOR = Fact(kind="crossing", line="door", direction="negative_to_positive", at_ms=500)
KNOWN = Face(outcome="identified", person_id=UUID(int=500))


def test_same_person_not_same_visit_and_no_identity_across_segments():
    door = sighting(spatial=[DOOR])
    known = sighting(2, decision_id=UUID(int=9), decision=KNOWN)
    assert decide(door, known).rule_id == "solo_other"
    guest = sighting(3, member=2, spatial=[DOOR])
    result = decide(door, known, guest)
    assert result.rule_id == "door_alert" and result.facts.count == 2
    assert check(result, "solo_other").reason == "count"
    assert decide(guest, known, door).facts.identity == "unresolved"
    for changes in (
        {"segment": 2},
        {"segment": None},
        {"validity": "late"},
        {"observed_at": NOW + timedelta(seconds=1)},
        {"decision": Face(outcome="no_face")},
        {"decision": Face(outcome="identified")},
        {"decision_id": None},
    ):
        assert decide(door, known.model_copy(update=changes)).rule_id == "door_alert"
    other = sighting(
        4,
        decision_id=UUID(int=8),
        decision=Face(outcome="identified", person_id=UUID(int=501)),
    )
    assert decide(door, known, other).facts.identity == "unresolved"


def test_ha_does_not_count_or_identify_and_contact_must_be_current():
    sensor = sighting(kind="ha", ha_state="on", segment=None)
    single = policy(rule(count=1))
    assert decide(sensor, rules=single).facts.count is None
    assert decide(sensor, rules=single).outcome == "history"
    assert decide(sensor).facts.identity is None
    knock = sighting(2, member=2, kind="sound", label="knock", segment=None)
    contact = sighting(
        3, member=3, kind="ha", label="contact", ha_state="off", segment=None
    )
    other = sighting(
        4, member=4, kind="ha", label="contact", ha_state="on", segment=None
    )
    rules = policy(
        rule("open", "knock", contact="on"), rule("alone", "knock", contact="missing")
    )
    assert decide(knock, rules=rules).rule_id == "alone"
    assert decide(knock, other, rules=rules).rule_id == "open"
    assert decide(knock, other, contact, rules=rules).facts.contact == "conflict"
    older = contact.model_copy(update={"observed_at": NOW - timedelta(seconds=1)})
    assert decide(knock, other, older, rules=rules).rule_id == "open"
    assert decide(knock, contact, rules=rules).outcome == "history"


def test_never_infer_direction_zone_or_dwell_across_observations():
    outward = DOOR.model_copy(update={"direction": "positive_to_negative"})
    other_line = DOOR.model_copy(update={"line": "side"})
    assert decide(sighting(spatial=[outward, other_line])).reason == "default"
    short = Fact(kind="dwell", zone="gate", duration_ms=29999, at_ms=31000)
    wrong = Fact(kind="dwell", zone="side", duration_ms=60000, at_ms=65000)
    entry = Fact(kind="entry", zone="gate", at_ms=0)
    stop = Fact(kind="stop", zone="gate", duration_ms=60000, at_ms=65000)
    assert decide(sighting(spatial=[short, wrong, entry, stop])).reason == "default"
    assert (
        decide(sighting(spatial=[entry]), sighting(2, spatial=[entry])).reason
        == "default"
    )
    dwell = short.model_copy(update={"duration_ms": 30000})
    assert decide(sighting(spatial=[dwell, DOOR])).outcome == "priority"
    for fields, excluded in (
        ({"validity": "late"}, "late"),
        ({"kind": "gap", "validity": "gap", "label": "coverage"}, "gap"),
        ({"observed_at": NOW + timedelta(seconds=1)}, "future"),
    ):
        result = decide(
            sighting(spatial=[] if excluded == "gap" else [dwell], **fields)
        )
        assert result.outcome == "history" and result.facts.excluded == excluded


def test_rank_then_urgency_then_declared_order():
    high = {"kind": "notify", "priority": "high"}
    rules = policy(
        rule(), rule("first") | {"action": high}, rule("second") | {"action": high}
    )
    result = decide(sighting(), rules=rules)
    assert result.rule_id == "first"
    assert check(result, "second").reason == "later_rule"
    assert check(result, "test").reason == "lower_urgency"


def test_scoped_cooldown_does_not_fall_through_or_block_a_new_subject_or_escalation():
    row = sighting(spatial=[DOOR])
    previous = Previous(
        camera="demo_entry",
        visit_id=visit(row).visit_id,
        member_id=row.member_id,
        rule_id="door_alert",
        outcome="notify",
        at=NOW - timedelta(seconds=5.1),
    )

    def replay(*history, rules=POLICY):
        return decide(
            row, rules=rules, context=Context(at=NOW, override="away", previous=history)
        )

    alert = rule("door_alert") | {"rank": 1, "cooldown_s": 60}
    result = replay(previous, rules=policy(rule(), alert))
    assert (result.outcome, result.reason) == ("history", "cooldown")
    assert check(result, "door_alert").remaining_s == 55
    assert check(result, "test").reason == "lower_rank"
    for changes in (
        {"member_id": UUID(int=222)},
        {"visit_id": UUID(int=18)},
        {"rule_id": "other"},
        {"camera": "other"},
        {"at": NOW - timedelta(seconds=60)},
        {"at": NOW + timedelta(seconds=1)},
    ):
        assert replay(previous.model_copy(update=changes)).outcome == "notify"
    urgent = policy(alert | {"action": {"kind": "notify", "priority": "high"}})
    assert replay(previous, rules=urgent).outcome == "priority"
    assert (
        replay(previous.model_copy(update={"outcome": "priority"}), rules=urgent).reason
        == "cooldown"
    )


@pytest.mark.parametrize(
    "options",
    [
        {"schema_version": True},
        {"delivery": "live"},
        {"timezone": "../invalid"},
        {"timezone": "Missing/City"},
        {"presence_max_age_s": 0},
        {"sleep": {"start": "00:00", "end": "00:00"}},
        {"sleep": {"start": "24:00", "end": "07:00"}},
        {"sleep": {"start": "23:00", "end": "05:00", "days": [7]}},
        {"rules": [rule(), rule()]},
        {"rules": [rule(f"rule{i}") for i in range(129)]},
        {"rules": [rule(expression="any")]},
        {"rules": [rule(modes=["home", "home"])]},
        {"rules": [rule(dwell_s=30)]},
        {"rules": [rule(direction="negative_to_positive")]},
        {"rules": [rule(label="knock", count=1)]},
        {"rules": [rule(label="animal", identity="known")]},
        {"rules": [rule() | {"action": {"kind": "digest", "priority": "high"}}]},
        {"rules": [rule() | {"rank": True}]},
        {"rules": [rule() | {"cooldown_s": 86401}]},
    ],
)
def test_reject_invalid_policy(options):
    with pytest.raises(ValidationError):
        policy(**options)


def test_reject_ambiguous_or_unbounded_snapshot():
    with pytest.raises(ValidationError):
        Context(at=NOW.replace(tzinfo=None))
    with pytest.raises(ValidationError):
        Context(at=NOW, presence=AWAY.presence * 33)
    with pytest.raises(ValueError):
        decide(sighting(), sighting())
    with pytest.raises(ValueError):
        decide(sighting(), sighting(2, camera="other"))
    with pytest.raises(ValueError):
        decide(sighting(spatial=[DOOR] * 193))
    with pytest.raises(ValueError):
        decide(sighting(kind="sound", label="person"))
    with pytest.raises(ValueError):
        decide(sighting(kind="ha", label="person", spatial=[DOOR]))
    with pytest.raises(ValueError):
        decide(*([sighting()] * 513))
    with pytest.raises(ValueError):
        simulate(POLICY, AWAY, visit(sighting()), UUID(int=2))
