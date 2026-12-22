"""Replay private v1 visit responses with synthetic subjects and no live services."""

import json
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from uuid import UUID

import pytest
from fastapi import HTTPException
from selene_agent.api import camera_visits as visits
from selene_agent.api import visit_models as wire
from selene_agent.autonomy import camera_movement as movement
from selene_agent.autonomy.camera_rules import Context, Policy, Presence, Window

VISIT = UUID(int=900)
PERSON = UUID(int=901)
IN, OUT = "negative_to_positive", "positive_to_negative"
POLICY = Policy(
    schema_version=1, delivery="dry_run", timezone="America/New_York", rules=()
)
PROFILE = movement.Profile(
    camera="demo",
    config_revision=7,
    policy_revision=5,
    boundary="gate",
    inward=IN,
    approach_zone="path",
    parking_zone="bay",
    after_hours=Window(start="22:00", end="06:00"),
)


def at(ms):
    return datetime(2030, 1, 1, 3, tzinfo=UTC) + timedelta(milliseconds=ms)


def row(n, ms, *facts, member=1, label="person", kind="object", **options):
    return {
        "camera": "demo",
        "id": UUID(int=n),
        "member_id": UUID(int=1000 + member),
        "observed_at": at(ms),
        "kind": kind,
        "label": label,
        "validity": "current",
        "timing": {"observed_ms": ms + 7000},
        "spatial": [{"at_ms": ms + 7000, **f} for f in facts],
        **options,
    }


def crossing(direction=IN, **options):
    return dict(kind="crossing", line="gate", direction=direction, **options)


def match(n, ms, person=PERSON, **options):
    return row(
        n,
        ms,
        decision_id=UUID(int=n + 5000),
        decision={"outcome": "identified", "person_id": person},
        **options,
    )


def gap(n, ms):
    return row(n, ms, member=n, label="coverage", kind="gap", validity="gap")


def contact(n, ms, state):
    return row(n, ms, member=n, label="contact", kind="ha", ha_state=state)


def reading(state, ms):
    return Presence(state=state, at=at(ms))


@pytest.fixture
def visit(monkeypatch):
    data = {
        "schema_version": 1,
        "camera": "demo",
        "visit_id": VISIT,
        "config_revision": 7,
        "revision": 2,
        "state": "closed",
        "end_reason": "quiet",
        "observations": [],
        "face_evidence": [],
        "clips": [],
        "links": [],
    }

    async def request(path, params, *, edit):
        assert edit is None
        assert path == f"/visits/{VISIT}"
        return json.dumps(data, default=str).encode()

    monkeypatch.setattr(visits, "_request", request)
    return data


@pytest.fixture
def reader():
    async def check():
        pass

    return visits.Reader(
        wire.Access(
            visit_cameras=["demo"],
            clip_cameras=[],
            sound_cameras=[],
            people=True,
        ),
        check,
    )


async def report(reader, *, profile=PROFILE, presence=(), previous=(), queue=None):
    context = Context(at=at(60000), presence=presence, override="sleeping")
    return await movement.summarize(
        reader, VISIT, profile, POLICY, context, previous=previous, queue=queue
    )


def kinds(result):
    return [f.kind for f in result.findings]


async def test_arrival_with_guest_departure_and_context_in_source_order(visit, reader):
    visit["observations"] = [
        row(14, 28000, crossing(OUT), segment=3),
        contact(13, 3000, "on"),
        row(10, 2200, crossing(at_ms=9000), segment=3),
        match(11, 4500, segment=3),
        row(12, 2200, crossing(), member=2, segment=3),
        row(15, 48000, member=2, segment=3),
        row(
            16,
            1000,
            {"kind": "stop", "zone": "bay", "duration_ms": 1000},
            member=3,
            label="vehicle",
        ),
    ]
    result = await report(
        reader, previous=(reading("away", 500),), presence=(reading("home", 5000),)
    )
    assert kinds(result) == [
        "vehicle_stop",
        "arrival",
        "arrival",
        "contact",
        "presence_change",
        "departure",
    ]
    _, known, guest, edge, change, leaving = result.findings
    assert known.at == at(2000) and "after hours" in known.text
    assert known.person_id == leaving.person_id == PERSON
    assert guest.person_id is None and "recognized" not in guest.text
    assert edge.text == "A contact switched on."
    assert change.at == at(5000) and "away to home" in change.text
    assert "outward" in leaving.text and "after hours" not in leaving.text
    assert "for 1 second." in result.text
    assert result.description is None
    reader.access.people = False
    redacted = await report(reader)
    assert "recognized" not in redacted.text and str(PERSON) not in repr(redacted)
    assert kinds(redacted).count("arrival") == 2


async def test_departure_and_opposite_mapping(visit, reader):
    visit["observations"] = [row(1, 1000, crossing())]
    result = await report(
        reader,
        profile=PROFILE.model_copy(update={"inward": OUT}),
        previous=(reading("home", 0),),
        presence=(reading("away", 1300),),
    )
    assert kinds(result) == ["departure", "presence_change"]
    assert "home to away" in result.text


async def test_conflicting_presence_and_contacts_never_resolve_a_subject(visit, reader):
    visit["observations"] = [
        row(1, 1000, crossing()),
        contact(2, 2000, "on"),
        contact(3, 2000, "off"),
    ]
    result = await report(
        reader,
        previous=(reading("away", 0),),
        presence=(reading("home", 4000), reading("away", 4500)),
    )
    assert kinds(result) == ["arrival", "contact", "presence_conflict"]
    assert (
        "suggesting an arrival" in result.text
        and "Contact readings conflict" in result.text
    )
    assert all(f.person_id is None for f in result.findings)
    assert "recognized" not in result.text
    for after in (
        reading("unavailable", 3000),
        reading("home", -300000),
        reading("home", 60001),
        reading("home", 500),
    ):
        assert kinds(
            await report(reader, previous=(reading("away", 0),), presence=(after,))
        ) == ["arrival", "contact"]


async def test_no_departure_from_last_sighting_sensor_timeout_or_unmapped_line(
    visit, reader
):
    visit["observations"] = [
        row(1, 1000, {**crossing(), "line": "street"}),
        row(2, 1200, crossing(), validity="late"),
        row(3, 1300, kind="ha", ha_state="on"),
        row(4, 1900, {"kind": "exit", "zone": "path"}),
        row(5, 2500),
        row(6, 61000, crossing(OUT)),
    ]
    result = await report(
        reader, previous=(reading("home", 0),), presence=(reading("away", 4000),)
    )
    assert not result.findings and "No confirmed movement" in result.text


async def test_gap_blocks_continuity_even_with_reused_segment_and_delayed_confirmation(
    visit, reader
):
    visit["observations"] = [
        match(1, 1000, segment=5),
        row(2, 1500, {"kind": "entry", "zone": "path"}),
        gap(3, 2000),
        row(4, 2200, crossing(at_ms=8800), segment=5),
        row(5, 12000, crossing(), {"kind": "entry", "zone": "path"}, segment=5),
    ]
    result = await report(
        reader, previous=(reading("away", 500),), presence=(reading("home", 15000),)
    )
    assert kinds(result) == ["approach", "gap", "arrival", "approach"]
    assert result.findings[1].at == at(2000)
    assert "interrupted" in result.text and "recognized" not in result.text


async def test_conflicting_or_unrelated_face_decisions_are_withheld(visit, reader):
    visit["observations"] = [
        match(1, 100, segment=1),
        row(2, 500, crossing(), segment=2),
        match(3, 550, segment=2),
        match(4, 600, person=UUID(int=902), segment=2),
        row(5, 800, crossing(OUT), segment=3),
        row(6, 1300, crossing(), member=2, segment=1),
    ]
    result = await report(reader)
    assert kinds(result) == ["arrival", "departure", "arrival"]
    assert "recognized" not in result.text and str(PERSON) not in repr(result)


async def test_repeat_uses_distinct_entries_without_claiming_a_returning_person(
    visit, reader
):
    entry = {"kind": "entry", "zone": "path"}
    visit["observations"] = [
        row(4, 30000, entry, member=2),
        row(1, 0, entry, entry),
        row(2, 500, entry, member=3),
        row(3, 10000, {"kind": "exit", "zone": "path"}),
        row(5, 50000, {"kind": "entry", "zone": "unrelated"}),
    ]
    result = await report(reader)
    assert kinds(result) == ["approach", "approach", "approach", "repeated_approach"]
    repeated = result.findings[-1]
    assert repeated.observation_ids == (UUID(int=1), UUID(int=4))
    assert "30 seconds" in repeated.text and "person" not in repeated.text
    limited = await report(reader, profile=PROFILE.model_copy(update={"repeat_s": 20}))
    assert "repeated_approach" not in kinds(limited)


@pytest.mark.parametrize(
    "zone,stop_at,duration,interruption,paired",
    [
        ("bay", 17000, 12000, False, True),
        ("street", 17000, 12000, False, False),
        ("bay", 17000, 9999, False, False),
        ("bay", 8000, 12000, False, False),
        ("bay", 17000, 12000, True, False),
    ],
)
async def test_parked_vehicle_requires_overlapping_measured_dwell(
    visit, reader, zone, stop_at, duration, interruption, paired
):
    visit["observations"] = [
        row(
            1,
            stop_at,
            {"kind": "stop", "zone": zone, "duration_ms": 3000},
            label="vehicle",
            member=2,
        ),
        row(2, 20000, {"kind": "dwell", "zone": "bay", "duration_ms": duration}),
        row(3, 21000, label="vehicle", member=2),
    ]
    if interruption:
        visit["observations"].append(gap(4, 13000))
    result = await report(reader)
    assert ("parking_dwell" in kinds(result)) == paired
    assert "stationary" in result.text and "3 seconds" in result.text
    if paired:
        assert result.findings[-1].observation_ids == (UUID(int=2), UUID(int=1))
        assert "12 seconds" in result.text
    assert "arrival" not in result.text and "departure" not in result.text


async def test_route_is_a_suggestion_only_when_both_cameras_are_visible(visit, reader):
    visit["observations"] = [row(1, 1000, crossing())]
    visit["links"] = [
        {
            "enabled": True,
            "route_id": "path",
            "travel_ms": 1500,
            "uncertainty_ms": 50,
            "departure": {
                "camera": "demo",
                "visit_id": VISIT,
                "observation_id": UUID(int=1),
                "line": "gate",
                "direction": IN,
            },
            "arrival": {
                "camera": "side",
                "visit_id": UUID(int=100),
                "observation_id": UUID(int=101),
                "line": "porch",
                "direction": OUT,
            },
            "corroboration": {"kind": "independent_matches"},
        }
    ]
    assert kinds(await report(reader)) == ["arrival"]
    reader.access.visit_cameras.append("side")
    result = await report(reader)
    assert kinds(result) == ["arrival", "route"]
    assert result.findings[-1].route.arrival.camera == "side"
    reader.access.people = False
    assert kinds(await report(reader)) == ["arrival"]


async def test_wrong_profile_mixed_camera_and_revocation_fail_closed(visit, reader):
    visit["observations"] = [row(1, 1000, crossing())]
    with pytest.raises(HTTPException):
        await report(reader, profile=PROFILE.model_copy(update={"config_revision": 8}))
    visit["observations"].append(row(2, 1200, camera="other"))
    with pytest.raises(HTTPException):
        await report(reader)
    visit["observations"].pop()

    async def revoked():
        visits.deny(403)

    with pytest.raises(HTTPException) as failure:
        await report(replace(reader, check=revoked))
    assert failure.value.status_code == 403


async def test_one_parking_stay_at_multiple_thresholds_keeps_longest_measurement(
    visit, reader
):
    visit["observations"] = [
        row(
            1,
            8000,
            {"kind": "stop", "zone": "bay", "duration_ms": 3000},
            label="vehicle",
            member=2,
        ),
        row(2, 10000, {"kind": "dwell", "zone": "bay", "duration_ms": 10000}),
        row(3, 30000, {"kind": "dwell", "zone": "bay", "duration_ms": 30000}),
        row(4, 32000, {"kind": "dwell", "zone": "bay", "duration_ms": 30000}, member=3),
    ]
    result = await report(reader)
    assert kinds(result) == ["vehicle_stop", "parking_dwell", "parking_dwell"]
    assert [f.observation_ids[0] for f in result.findings] == [
        UUID(int=i) for i in (1, 3, 4)
    ]
    assert "10 seconds" not in result.text


async def test_after_hours_uses_local_crossing_time_before_confirmation(visit, reader):
    visit["observations"] = [
        row(1, 100, crossing(at_ms=6900), label="vehicle"),
        row(2, 200, crossing(at_ms=7000), label="vehicle", member=2),
    ]
    result = await report(
        reader, previous=(reading("away", -200),), presence=(reading("home", 300),)
    )
    assert kinds(result) == ["arrival", "arrival"]
    early, late = result.findings
    assert early.at == at(-100) and "after hours" not in early.text
    assert late.at == at(0) and "after hours" in late.text


async def test_old_visit_cannot_pick_up_current_household_conflict(visit, reader):
    visit["observations"] = [row(1, 1000, crossing(), observed_at=at(-500000))]
    result = await report(reader, presence=(reading("home", 0), reading("away", 500)))
    assert kinds(result) == ["arrival"]
