"""Tests for the camera MCP tools (selene_agent.modules.mcp_camera_tools).

A small stand-in for the camera worker answers the module's GET requests
from invented cameras, people and events: nothing here comes from a real
camera or names a real person. The vision model is a mock.

Covered: the schema baseline, how a list reads, the filters sent to the
worker, the default that hides minor events, loose camera and person
matching, time words, id resolution, one event's details, activity now
with an open event, the picture and video tools and their never-identify rule,
and the sentences for a worker or vision model that does not answer.
"""
from __future__ import annotations

import copy
import inspect
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock
from zoneinfo import ZoneInfo

import pytest

from selene_agent.modules.mcp_camera_tools import mcp_server as camera
from selene_agent.modules.mcp_camera_tools.mcp_server import CameraMCPServer, WorkerDown, WorkerSaid
from selene_agent.utils import config

_FIXTURE = Path(__file__).parent / "fixtures" / "tool_schemas" / "mcp_camera_tools.tools.json"

TZ = ZoneInfo("America/Denver")
# Tuesday 10 March 2026, 2:00 PM at the invented house.
NOW = datetime(2026, 3, 10, 14, 0, 0, tzinfo=TZ)

CAMERAS = [
    {"id": "porch", "name": "Porch Cam"},
    {"id": "garden_east", "name": "Garden East"},
    {"id": "garden_west", "name": "Garden West"},
]
PLACES = {
    "porch": {"areas": [{"name": "Gravel Drive", "kind": "driveway"}], "lines": [{"name": "Side Gate"}]},
    "garden_east": {"areas": [{"name": "Vegetable Beds", "kind": "property"}], "lines": []},
    "garden_west": {"areas": [], "lines": []},
}
PEOPLE = ["Jamie Quill", "Robin"]
ON_THE_PROPERTY = {"at_door", "on_property", "on_driveway", "in_other", "crossed_onto", "crossed_off",
                   "went_in", "came_out", "came_into_view", "went_out_of_view"}


def make_row(local, cam="porch", *, person=0, vehicle=0, animal=0, names=(), carried=(), whos=(), tags=(),
             level="none", reason="Nothing of note happened.", by="model:test-model", state="analysed",
             seconds=45, sensors=("person",), thumbs="subject", **extra):
    """One list row as the worker's /events/page gives it. `local` is the house's clock."""
    when = datetime.strptime(local, "%Y%m%d-%H%M%S").replace(tzinfo=TZ)
    row = {
        "id": f"{local}-{cam}",
        "camera": cam,
        "started_at": when.astimezone(timezone.utc).isoformat(),
        "state": state,
        "pre_roll_ms": 30000,
        "duration_ms": 30000 + seconds * 1000,
        "labels": {kind: 1 for kind in sensors},
        "trigger": {"source": "sensors", "sensors": [
            {"kind": kind, "entity": f"binary_sensor.{cam}_{kind}", "on": 30000} for kind in sensors
        ]},
        "kinds": {"person": person, "vehicle": vehicle, "animal": animal},
        "names": list(names),
        "whos": list(whos),
        "who": whos[0] if whos else "",
        "zones": {"revision": 1, "tags": list(tags)},
    }
    if carried:
        row["carried"] = list(carried)
    if state not in ("recording", "recorded"):
        row["verdict"] = {"level": level, "reason": reason, "by": by}
    if thumbs and state != "recording":
        row["thumbs"] = {"v": "abc", "shows": thumbs, "label": "person" if person else "vehicle"}
    row.update(extra)
    return row


def is_quiet(row):
    """The worker's rule for a quiet event (haven_camera/index.py, Facts.quiet)."""
    kinds = row["kinds"]
    return (
        (row.get("verdict") or {}).get("level") == "none" and not row.get("feedback") and not row.get("corrected")
        and not kinds["person"] and not kinds["animal"] and not row["names"]
        and not any(tag in ON_THE_PROPERTY for tag in row["zones"]["tags"])
    )


class Worker:
    """The camera worker's read routes over invented rows. Records every request."""

    def __init__(self, rows=(), details=None, cameras=None, people=PEOPLE, page=500):
        self.rows = sorted(rows, key=lambda row: row["id"], reverse=True)
        self.details = details or {}
        self.cameras = copy.deepcopy(cameras if cameras is not None else CAMERAS)
        self.people = list(people)
        self.page = page
        self.asked = []
        self.pictures = []

    def matches(self, row, params):
        def group(key):
            return [v for v in str(params.get(key) or "").split(",") if v]
        if group("cam") and row["camera"] not in group("cam"):
            return False
        if group("has") and not any(row["kinds"].get(kind) for kind in group("has")):
            return False
        level = (row.get("verdict") or {}).get("level") or ("" if row["state"] in ("recording", "recorded") else "unknown")
        if group("level") and level not in group("level"):
            return False
        if group("who"):
            names = {*row["names"], *row.get("carried", [])}
            if not any((w[3:] in names) if w.startswith("is:") else (w in row["whos"]) for w in group("who")):
                return False
        if params.get("quiet") in ("0", "1") and is_quiet(row) != (params["quiet"] == "1"):
            return False
        day = row["id"][:8]
        if params.get("from") and day < params["from"]:
            return False
        return not (params.get("to") and day > params["to"])

    async def get_json(self, path, params=None):
        params = dict(params or {})
        self.asked.append((path, params))
        if path == "/cameras":
            return {"cameras": copy.deepcopy(self.cameras)}
        if path == "/events/counts":
            return {"people": list(self.people)}
        if path == "/events/page":
            if params.get("ids"):
                wanted = params["ids"].split(",")
                return {"events": [copy.deepcopy(r) for r in self.rows if r["id"] in wanted], "next": None}
            found = [r for r in self.rows if self.matches(r, params) and not (params.get("before") and r["id"] >= params["before"])]
            limit = min(int(params.get("limit") or 50), self.page)
            return {"events": copy.deepcopy(found[:limit]), "next": found[limit - 1]["id"] if len(found) > limit else None}
        found = re.fullmatch(r"/cameras/([a-z0-9_]+)/zones", path)
        if found:
            return PLACES[found.group(1)]
        found = re.fullmatch(r"/events/([0-9a-z_-]+)", path)
        if found:
            if found.group(1) in self.details:
                return copy.deepcopy(self.details[found.group(1)])
            raise WorkerSaid(404)
        raise AssertionError(f"unexpected GET {path}")

    async def get_picture(self, path, params=None):
        self.pictures.append((path, dict(params or {})))
        return b"\xff\xd8 not a real picture", {"X-Frame-Age-Ms": "400"}

    def params(self, path="/events/page"):
        return [params for asked, params in self.asked if asked == path]


@pytest.fixture(autouse=True)
def home_clock(monkeypatch):
    monkeypatch.setattr(config, "CURRENT_TIMEZONE", "America/Denver")


def make_server(worker):
    server = CameraMCPServer()
    server._get_json = worker.get_json
    server._get_picture = worker.get_picture
    server._get_clip = AsyncMock(return_value=(b"not a real video", {"X-Seconds": "75.0", "X-Frames": "48"}))
    server._now = lambda: NOW.astimezone(timezone.utc)
    server._ask_vision = AsyncMock(return_value="A person in a green coat carries a cardboard box.")
    return server


async def call(server, name, args=None):
    result = await server.mcp.call_tool(name, args or {})
    assert not result.is_error
    return result.content[0].text


def detail(row, subjects=(), still=0, **extra):
    """An event's report as GET /events/<id> gives it."""
    data = copy.deepcopy(row)
    rows = [copy.deepcopy(s) for s in subjects] + [
        {"id": f"still{i}", "label": "vehicle", "static": True, "start": 0, "end": 9000} for i in range(still)
    ]
    data["analysis"] = {"subjects": rows, "tracks": []}
    data.update(extra)
    return data


def story():
    """A day at the invented house: five events worth telling and two minor ones."""
    rows = [
        make_row("20260310-131500", person=1, names=["Robin"], whos=["recognised"],
                 tags=["crossed_onto", "at_door", "went_in"], reason="Robin came home and went inside."),
        make_row("20260310-114210", person=1, whos=["noface"], tags=["on_driveway"], level="notable",
                 reason="A person with no usable face stood on the driveway for a minute."),
        make_row("20260310-093000", "garden_east", animal=1, tags=["on_property"], sensors=("animal",),
                 reason="A fox crossed the garden in daylight."),
        make_row("20260310-020500", person=1, whos=["unknown"], tags=["at_door"], level="concern",
                 reason="An unknown person stood at the door in darkness."),
        make_row("20260309-123000", "garden_west", person=1, carried=["Robin"], whos=["carried"],
                 tags=["came_into_view"], reason="A person linked to Robin walked through."),
        make_row("20260310-124000", vehicle=2, tags=["on_street"], by="rule:vehicles_outside", sensors=("vehicle",),
                 reason="2 vehicles moved without entering a drawn area or crossing a line."),
        make_row("20260310-101500", "garden_west", by="rule:nothing_moving", state="empty", sensors=("animal",),
                 reason="Nothing moved in this event."),
    ]
    fox = {"id": "s1", "label": "animal", "static": False, "start": 30000, "end": 41000,
           "species": {"name": "fox", "sure": "high", "source": "detector"}}
    return Worker(rows, details={rows[2]["id"]: detail(rows[2], [fox])})


def _strip_generator_noise(schema: dict) -> dict:
    schema = copy.deepcopy(schema)
    schema.pop("title", None)
    for prop in schema.get("properties", {}).values():
        prop.pop("title", None)
        if prop.get("default", "sentinel") is None:
            prop.pop("default")
    return schema


# --- the tool surface -----------------------------------------------------------


async def test_mcp_surface_matches_schema_baseline():
    baseline = json.loads(_FIXTURE.read_text())
    tools = {t.name: t for t in await CameraMCPServer().mcp.list_tools()}

    assert sorted(tools) == [t["name"] for t in baseline]  # fixture is name-sorted
    assert sorted(tools) == ["camera_activity_now", "camera_event_details", "camera_look_at_event",
                             "camera_look_now", "camera_recent_events", "camera_watch_event"]
    for expected in baseline:
        tool = tools[expected["name"]]
        assert tool.description == expected["description"]
        assert tool.output_schema is None  # structured_output=False: plain text results
        got = _strip_generator_noise(tool.input_schema)
        want = _strip_generator_noise(expected["inputSchema"])
        assert got == want, f"schema drift for {expected['name']}"
        assert "required" not in got  # nothing is refused for being left out


def test_module_is_mounted_with_its_own_token():
    from selene_agent import mcp_http_app

    assert ("camera", "MCP_TOKEN_CAMERA") in [(name, token) for name, token, _ in mcp_http_app.MODULES]


def test_camera_tools_are_chat_only():
    """No autonomy tier may call them: the allow-lists never name a camera tool."""
    from selene_agent.autonomy import tool_gating

    for tier in ("observe", "notify", "speak", "act"):
        assert not [name for name in tool_gating.tier_allow_list(tier) if name.startswith("camera_")]


def test_the_worker_is_only_ever_read():
    """One path to the worker, and it is a GET."""
    source = inspect.getsource(camera)
    assert source.count("{CAMERA_URL}") == 1
    assert "session.get(f\"{CAMERA_URL}{path}\"" in source
    for verb in ("session.put(", "session.delete(", "session.patch(", "session.request("):
        assert verb not in source
    assert source.count("session.post(") == 1  # the vision model, never the worker


# --- camera_recent_events ---------------------------------------------------------


async def test_recent_events_reads_as_plain_sentences():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events")

    assert text.startswith("4 camera events in the last 24 hours, newest first.")
    assert "Today:" in text
    assert ("1:15 PM, Porch Cam: Robin, at the door, went into the house. "
            "No concern: Robin came home and went inside. Id 0310-131500.") in text
    assert "11:42 AM, Porch Cam: an unidentified person, on the driveway. Notable: A person with no usable face" in text
    assert "9:30 AM, Garden East: a fox, on the property. No concern: A fox crossed the garden in daylight." in text
    assert "2:05 AM, Porch Cam: an unidentified person (a face matched no one), at the door. Concern:" in text
    # Newest first, in the house's own time, and nothing a voice cannot say.
    assert text.index("0310-131500") < text.index("0310-114210") < text.index("0310-020500")
    assert not re.search(r"[*_#|`\u201c\u201d]|\d{4}-\d{2}-\d{2}T", text)


async def test_recent_events_hides_minor_events_by_the_workers_rule_and_says_so():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events")

    assert "2 minor events (passing vehicles or nothing moving) are left out and can be listed by including minor events." in text
    assert "0310-124000" not in text and "0310-101500" not in text
    # The rule is the worker's `quiet` filter, the dashboard's own: asked for, not rebuilt here.
    assert sorted(params["quiet"] for params in worker.params()) == ["0", "1"]


async def test_recent_events_include_minor_brings_them_back():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events", {"include_minor": True})

    assert text.startswith("6 camera events in the last 24 hours")
    assert "left out" not in text
    assert "12:40 PM, Porch Cam: 2 vehicles, on the street. No concern" in text
    assert "10:15 AM, Garden West: nothing moving. No concern" in text
    assert all("quiet" not in params for params in worker.params())


async def test_recent_events_filters_go_to_the_worker():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events", {
        "camera": "the garden cameras", "kind": "people", "who": "robin", "level": "Notable", "hours": 48,
    })

    sent = worker.params()[0]
    assert sent["cam"] == "garden_east,garden_west"
    assert sent["has"] == "person"
    assert sent["who"] == "is:Robin"
    assert sent["level"] == "notable"
    assert "on Garden East and Garden West with a person with Robin rated notable" in text


async def test_recent_events_who_unknown_is_every_unidentified_person():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events", {"who": "any strangers"})

    assert worker.params()[0]["who"] == "unknown,noface"
    assert "0310-114210" in text and "0310-020500" in text and "0310-131500" not in text


async def test_recent_events_a_carried_name_is_marked_as_carried():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events", {"who": "Robin", "hours": 48})

    assert "Yesterday:" in text
    assert "12:30 PM, Garden West: probably Robin (name carried from a linked event)" in text


async def test_recent_events_time_window_and_time_words():
    worker = story()
    server = make_server(worker)

    last_hour = await call(server, "camera_recent_events", {"hours": 1})
    assert last_hour.startswith("1 camera event in the last hour")
    assert "0310-131500" in last_hour and "0310-114210" not in last_hour

    half = await call(server, "camera_recent_events", {"hours": 0.5})
    assert half.startswith("No camera events in the last 30 minutes.")

    yesterday = await call(server, "camera_recent_events", {"when": "yesterday"})
    assert yesterday.startswith("1 camera event yesterday")
    assert "0309-123000" in yesterday and "0310-" not in yesterday

    night = await call(server, "camera_recent_events", {"when": "last night"})
    assert "last night (6 PM to 6 AM)" in night
    assert "0310-020500" in night and "0310-093000" not in night and "0309-123000" not in night


async def test_recent_events_guessed_values_are_settled_not_refused():
    worker = story()
    server = make_server(worker)

    # Out of range, worded, or of the wrong type: clamped or read as meant.
    text = await call(server, "camera_recent_events", {
        "hours": "2 days", "limit": 999, "include_minor": "yes", "kind": "Cars", "level": None, "camera": None,
    })
    assert "in the last 2 days with a vehicle" in text
    assert worker.params()[0]["has"] == "vehicle"

    text = await call(server, "camera_recent_events", {"hours": -5, "limit": 0, "level": "purple", "kind": "ghost"})
    assert text.startswith("4 camera events in the last 24 hours")
    assert "The level purple was not understood and is ignored" in text
    assert "The kind ghost was not understood and is ignored" in text

    assert camera.clamp(999, 10, 1, 25) == 25
    assert camera.clamp(100000, 24.0, 1 / 60, camera.MAX_HOURS) == camera.MAX_HOURS
    assert camera.read_number("half an hour", "hours") == 0.5
    assert camera.read_number("90 minutes", "hours") == 1.5
    assert camera.read_number("lots") is None


async def test_recent_events_unknown_person_and_unknown_camera_are_sentences():
    worker = story()
    server = make_server(worker)

    text = await call(server, "camera_recent_events", {"who": "Zebedee"})
    assert text == ("No stored camera event names anyone like Zebedee. The people named in stored events are "
                    "Jamie Quill and Robin. Say unknown to list unidentified people.")

    text = await call(server, "camera_recent_events", {"camera": "basement"})
    assert text == "No camera matches basement. The cameras are Porch Cam, Garden East and Garden West."


async def test_recent_events_none_found_says_so():
    text = await call(make_server(Worker()), "camera_recent_events", {"camera": "porch", "kind": "animal"})
    assert text == "No camera events in the last 24 hours on Porch Cam with an animal."


async def test_recent_events_ten_events_stay_short_and_none_is_dropped():
    long = ("A person with no usable face walked along the fence line slowly, then stood near the gate "
            "for a while before leaving again.")
    rows = [
        make_row(f"20260310-{hour:02d}1000", person=1, whos=["noface"], tags=["on_property", "crossed_onto"],
                 level="concern" if hour == 9 else "none", reason=long)
        for hour in range(3, 13)
    ]
    text = await call(make_server(Worker(rows)), "camera_recent_events")

    assert len(text) < 1500
    assert all(f"Id {camera.short_id(row['id'])}." in text for row in rows)
    # The sentence that matters most is kept first.
    assert f"Concern: {long}" in text
    assert "Ask for one event's details to hear the reason for its verdict." in text


async def test_recent_events_limit_and_paging():
    rows = [make_row(f"20260310-{hour:02d}{minute:02d}00", person=1, whos=["noface"], tags=["on_property"])
            for hour in range(6, 12) for minute in range(0, 60, 10)]
    worker = Worker(rows, page=10)  # the worker pages: every page is read
    text = await call(make_server(worker), "camera_recent_events", {"limit": 3})

    assert text.startswith("The newest 3 of 36 camera events in the last 24 hours.")
    assert text.count("Id ") == 3
    assert "Id 0310-115000." in text


# --- loose matching and time words -----------------------------------------------


def test_cameras_are_matched_loosely():
    def ids(query, places=None):
        return [cam["id"] for cam in camera.match_cameras(query, CAMERAS, places)]

    assert ids("porch") == ["porch"]
    assert ids("the Porch camera") == ["porch"]
    assert ids("porch door") == ["porch"]
    assert ids("garden") == ["garden_east", "garden_west"]
    assert ids("garden west") == ["garden_west"]
    assert ids("west side") == ["garden_west"]
    assert ids("Garden East") == ["garden_east"]
    assert ids("gardn east") == ["garden_east"]  # a slip of spelling
    assert ids("the proch") == ["porch"]
    assert ids("") == ids("all cameras") == ids(None) == ["porch", "garden_east", "garden_west"]
    assert ids("basement") == []
    # A drawn area's name finds its camera.
    assert ids("the driveway", {"porch": "Gravel Drive Side Gate", "garden_east": "Vegetable Beds"}) == ["porch"]


async def test_a_camera_is_found_by_the_name_of_a_drawn_area():
    worker = story()
    text = await call(make_server(worker), "camera_recent_events", {"camera": "the vegetable beds"})

    assert worker.params()[0]["cam"] == "garden_east"
    assert "on Garden East" in text


def test_people_are_matched_loosely():
    assert camera.match_people("robin", PEOPLE) == ["Robin"]
    assert camera.match_people("Jamie", PEOPLE) == ["Jamie Quill"]
    assert camera.match_people("quill", PEOPLE) == ["Jamie Quill"]
    assert camera.match_people("Robbin", PEOPLE) == ["Robin"]
    assert camera.match_people("Zebedee", PEOPLE) == []
    assert camera.asks_unknown("someone unknown") and camera.asks_unknown("Strangers")
    assert not camera.asks_unknown("Robin")


def test_kinds_and_levels_are_read_loosely():
    assert camera.read_kind("People") == "person"
    assert camera.read_kind("a delivery truck") == "vehicle"
    assert camera.read_kind("dogs") == "animal"
    assert camera.read_kind("ghost") is None
    assert camera.read_levels("Concerning") == ["concern"]
    assert camera.read_levels("no concern") == ["none"]
    assert camera.read_levels("flagged") == ["notable", "concern"]
    assert camera.read_levels(None) == []
    assert camera.read_levels("purple") is None


def test_time_words():
    def read(text):
        found = camera.read_when(text, NOW)
        return found and (found[0].strftime("%m-%d %H:%M"), found[1].strftime("%m-%d %H:%M"), found[2])

    assert read("today") == ("03-10 00:00", "03-10 14:00", "today")
    assert read("Yesterday") == ("03-09 00:00", "03-10 00:00", "yesterday")
    assert read("this morning") == ("03-10 05:00", "03-10 12:00", "this morning")
    assert read("yesterday evening") == ("03-09 17:00", "03-09 22:00", "yesterday evening")
    assert read("last night") == ("03-09 18:00", "03-10 06:00", "last night (6 PM to 6 AM)")
    assert read("on Friday") == ("03-06 00:00", "03-07 00:00", "on Friday March 6")
    assert read("2026-03-07") == ("03-07 00:00", "03-08 00:00", "on Saturday March 7")
    assert read("march 8") == ("03-08 00:00", "03-09 00:00", "on Sunday March 8")
    assert read("3 days ago") == ("03-07 00:00", "03-08 00:00", "on Saturday March 7")
    assert read("the last 2 hours") == ("03-10 12:00", "03-10 14:00", "in the last 2 hours")
    assert read("this evening") is None  # it has not begun
    assert read("whenever") is None and read("") is None


def test_times_are_said_in_a_natural_form():
    assert camera.clock(NOW.replace(hour=0, minute=5)) == "12:05 AM"
    assert camera.clock(NOW.replace(hour=16, minute=50)) == "4:50 PM"
    assert camera.moment(NOW - timedelta(days=1), NOW) == "yesterday at 2:00 PM"
    assert camera.moment(NOW - timedelta(days=4), NOW) == "Friday March 6 at 2:00 PM"
    assert camera.span(0.2) == "under a second"
    assert camera.span(76) == "1 minute 16 seconds"
    assert camera.span(7500) == "2 hours 5 minutes"
    assert camera.plain("went in through \u201cSide Gate\u201d \U0001f600 *now*") == "went in through Side Gate now"


# --- event ids ------------------------------------------------------------------


async def test_event_ids_are_resolved_from_what_was_given():
    worker = story()
    worker.details = {row["id"]: detail(row) for row in worker.rows}
    server = make_server(worker)

    for given in ("0310-131500", "20260310-131500-porch", "id 0310-131500.", "event 0310-1315", "1:15 pm",
                  "131500", 310131500):
        text = await call(server, "camera_event_details", {"event_id": given})
        assert text.startswith("Event 0310-131500 on Porch Cam, today at 1:15 PM."), given

    # "latest" is the newest event that is not a minor one, and may name a camera.
    assert (await call(server, "camera_event_details", {"event_id": "latest"})).startswith("Event 0310-131500")
    assert (await call(server, "camera_event_details", {})).startswith("Event 0310-131500")
    text = await call(server, "camera_event_details", {"event_id": "the last one in the garden"})
    assert text.startswith("Event 0310-093000 on Garden East")


async def test_a_wrong_event_id_offers_the_closest():
    worker = story()
    server = make_server(worker)

    text = await call(server, "camera_event_details", {"event_id": "0310-131501"})
    assert text.startswith("No camera event has the id 0310-131501. The closest are: "
                           "0310-131500 (today at 1:15 PM on Porch Cam, Robin)")

    text = await call(server, "camera_event_details", {"event_id": "the blue one"})
    assert text.startswith("No camera event has the id the blue one. The newest events are: 0310-131500 (")

    # Nothing close: the newest events that are not minor ones are offered.
    text = await call(server, "camera_event_details", {"event_id": "7777-777777"})
    assert text.startswith("No camera event has the id 7777-777777. The newest events are: 0310-131500 (")


async def test_an_ambiguous_event_id_lists_the_candidates():
    rows = [
        make_row("20260310-131500", "garden_east", person=1, whos=["noface"], tags=["on_property"]),
        make_row("20260310-131500", "garden_west", animal=1, tags=["on_property"]),
        make_row("20260309-131500", "porch", person=1, names=["Robin"], whos=["recognised"], tags=["at_door"]),
    ]
    worker = Worker(rows, details={row["id"]: detail(row) for row in rows})
    server = make_server(worker)

    text = await call(server, "camera_event_details", {"event_id": "13:15:00"})
    assert text.startswith("3 events match 13:15:00. Give the id of the one you mean: ")
    # Two cameras tripped in the same second: their short ids are the same, so the whole id is given.
    assert "20260310-131500-garden_east (today at 1:15 PM on Garden East, an unidentified person)" in text
    assert "20260310-131500-garden_west (today at 1:15 PM on Garden West, an animal)" in text
    assert "0309-131500 (yesterday at 1:15 PM on Porch Cam, Robin)" in text

    # The camera said after the id settles it.
    text = await call(server, "camera_event_details", {"event_id": "0310-131500 garden west"})
    assert text.startswith("Event 0310-131500 on Garden West")

    # And a list prints whole ids where short ones would collide.
    listing = await call(server, "camera_recent_events")
    assert "Id 20260310-131500-garden_east." in listing and "Id 20260310-131500-garden_west." in listing


# --- camera_event_details ---------------------------------------------------------


async def test_event_details_tell_who_where_and_why():
    row = make_row("20260310-131500", person=2, animal=1, vehicle=3, names=["Robin"], whos=["recognised", "carried"],
                   tags=["crossed_onto", "went_in"], level="notable", reason="Two people came to the door.",
                   seconds=46, sensors=("motion", "person", "rule"),
                   verdict={"level": "notable", "reason": "Two people came to the \u201cdoor\u201d.",
                            "by": "model:test-model", "stands": "picture",
                            "picture": {"seen": "Two people stand at a door, one holds a box."}})
    subjects = [
        {"id": "s1", "label": "person", "static": False, "start": 31000, "end": 55000,
         "name": "Robin", "face_result": "recognised", "faces": ["a"],
         "zones": {"stays": [{"area": "a1", "name": "Gravel Drive", "kind": "driveway", "from": 33000, "ms": 9000}],
                   "crossings": [
                       {"line": "l1", "name": "Side Gate", "t": 32000, "direction": "onto"},
                       {"line": "l2", "name": "Back Door", "t": 54000, "direction": "onto", "kind": "doorway",
                        "inferred": True}],
                   "tags": ["crossed_onto", "went_in"]}},
        {"id": "s2", "label": "person", "static": False, "start": 40000, "end": 52000,
         "carried": {"name": "Jamie Quill", "hops": 1},
         "continues_from": {"event": "20260310-131200-porch", "subject": "s9", "gap_ms": 42000},
         "zones": {"stays": [], "crossings": [], "tags": ["outside"]}},
        {"id": "s3", "label": "person", "static": False, "start": 41000, "end": 43000,
         "name": "Robin", "face_result": "recognised",
         "corrected": {"identity": {"said": "is", "name": "Robin", "was": {"face_result": "unknown_person"}}},
         "zones": {"stays": [], "crossings": [], "tags": []}},
        {"id": "s4", "label": "person", "static": False, "start": 44000, "end": 45000,
         "face_result": "unknown_person", "faces": ["b"], "zones": {"tags": []}},
        {"id": "s5", "label": "animal", "static": False, "start": 45000, "end": 47000,
         "species": {"name": "cat", "sure": "medium", "source": "detector"}, "zones": {"tags": []}},
        {"id": "s6", "label": "vehicle", "type": "van", "static": False, "start": 30000, "end": 39000,
         "zones": {"stays": [], "crossings": [], "tags": ["outside"]}},
    ]
    data = detail(row, subjects, still=7,
                  feedback={"right": False, "should": "none", "note": "That was the neighbour."},
                  corrections=[{"what": "identity", "subject": "s3", "said": "is", "name": "Robin"}])
    worker = Worker([row], details={row["id"]: data})
    text = await call(make_server(worker), "camera_event_details", {"event_id": "0310-131500"})

    assert "Event 0310-131500 on Porch Cam, today at 1:15 PM." in text
    assert "The recording is 1 minute 16 seconds long, 30 seconds of it from before the trigger." in text
    assert "Opened by the person sensor." in text
    assert "Verdict: notable.\nReason: Two people came to the door." in text
    assert ("Decided by the chat model, which also checked pictures of the event. "
            "In them it saw: Two people stand at a door, one holds a box.") in text
    assert "6 subjects moved:" in text
    assert ("Person, Robin, recognised by face. In view 24 seconds. Crossed onto the property over Side Gate "
            "at 1:15 PM, then on the driveway (Gravel Drive) for 9 seconds, then went into the house through "
            "Back Door at 1:15 PM (inferred, not seen).") in text
    assert ("Person, probably Jamie Quill: that name is carried over from a linked event, this person's own face "
            "was not matched here. In view 12 seconds. Stayed outside every drawn area. "
            "This person continues from event 0310-131200, 42 seconds apart.") in text
    assert "Person, Robin, set by the owner's correction." in text
    assert "Person, not identified: a face was seen and matched no one enrolled." in text
    assert "Animal, cat, medium confidence." in text
    assert "1 vehicle moved without entering a drawn area or crossing a line." in text
    assert "7 things that never moved or sat in an ignored area are left out." in text
    assert "The owner said the verdict was wrong and should have been none." in text
    assert "The owner's note: That was the neighbour." in text
    assert "The owner corrected who a person is on this event." in text


async def test_event_details_of_a_rule_verdict_and_of_an_event_still_open():
    quiet = make_row("20260310-124000", vehicle=1, by="rule:vehicles_outside", sensors=("vehicle",),
                     reason="One vehicle moved without entering a drawn area or crossing a line.")
    opened = make_row("20260310-135930", state="recording", person=0)
    worker = Worker([quiet, opened], details={quiet["id"]: detail(quiet), opened["id"]: detail(opened)})
    server = make_server(worker)

    text = await call(server, "camera_event_details", {"event_id": "0310-124000"})
    assert "Decided by a fixed rule, without the chat model and without pictures." in text
    assert "Nothing moved." in text

    text = await call(server, "camera_event_details", {"event_id": "0310-135930"})
    assert "Still recording." in text and "not yet identified" in text
    assert "Verdict" not in text


async def test_event_details_of_an_event_that_is_gone_or_on_a_share_that_is_away():
    row = make_row("20260310-131500", person=1, whos=["noface"])
    worker = Worker([row])  # the list has it, its report is gone
    server = make_server(worker)
    assert await call(server, "camera_event_details", {"event_id": "0310-131500"}) == "Event 0310-131500 is no longer stored."

    async def away(path, params=None):
        if path.startswith("/events/2026"):
            raise WorkerSaid(503, "The recordings share is unavailable")
        return await worker.get_json(path, params)
    server._get_json = away
    text = await call(server, "camera_event_details", {"event_id": "0310-131500"})
    assert text == "Event 0310-131500 is on the recordings share, which is unavailable right now."


# --- camera_activity_now ------------------------------------------------------------


async def test_activity_now_with_an_open_event():
    opened = make_row("20260310-135920", state="recording", sensors=("motion", "person"), thumbs=None)
    analysing = make_row("20260310-135700", "garden_east", state="recorded", sensors=("animal",), seconds=60)
    ended = make_row("20260310-135600", "garden_west", person=1, names=["Robin"], whos=["recognised"],
                     tags=["came_into_view"], reason="Robin walked through the garden.", seconds=20)
    old = make_row("20260310-120000", person=1, whos=["noface"], tags=["at_door"])
    passing = make_row("20260310-135800", vehicle=1, tags=["on_street"], by="rule:vehicles_outside",
                       sensors=("vehicle",), seconds=20)
    cameras = copy.deepcopy(CAMERAS)
    cameras[0].update(event=opened["id"], event_started_at=(NOW - timedelta(seconds=40)).astimezone(timezone.utc).isoformat(),
                      sensors={"motion": {"state": "on"}, "person": {"state": "on"}, "vehicle": {"state": "off"}})
    worker = Worker([opened, analysing, ended, old, passing], cameras=cameras)
    text = await call(make_server(worker), "camera_activity_now")

    assert ("Porch Cam: an event is open right now. It started 40 seconds ago at 1:59 PM, opened by the person "
            "sensor. Its person sensor is on right now. Not yet identified. Id 0310-135920.") in text
    assert "Garden East: no event is open right now." in text
    assert "Ended in the last 5 minutes:" in text
    assert "1:57 PM, Garden East: opened by the animal sensor. Being analysed, not yet identified. Id 0310-135700." in text
    assert "1:56 PM, Garden West: Robin, came into view from elsewhere on the property. No concern: Robin walked" in text
    assert "0310-120000" not in text  # long over
    assert "Also 1 minor event (passing vehicles or nothing moving)." in text
    # A name only comes later, and the answer says so.
    assert text.endswith("A name only exists after an event has closed and been analysed, which takes a minute "
                         "or two, so an open or just closed event is not yet identified.")


async def test_activity_now_for_one_camera_with_nothing_happening():
    worker = story()
    text = await call(make_server(worker), "camera_activity_now", {"camera": "porch door", "minutes": 600})

    # 600 minutes is clamped to 60: the event of 45 minutes ago is in, the one before noon is not.
    assert text.startswith("Porch Cam: no event is open right now.\nEnded in the last hour:\n1:15 PM, Porch Cam: Robin")
    assert "0310-114210" not in text and "Garden" not in text
    assert (await call(make_server(story()), "camera_activity_now", {"camera": "garden west"})).startswith(
        "Garden West: no event is open right now.\nNo event ended in the last 5 minutes.")
    assert all(params.get("cam") == "porch" for params in worker.params())


# --- the picture tools ---------------------------------------------------------------


def test_the_vision_prompt_never_identifies_people():
    assert "Never identify or name a person from a picture" in camera.NEVER_IDENTIFY
    assert camera.NEVER_IDENTIFY in camera.VISION_SYSTEM
    assert "no emojis" in camera.VISION_SYSTEM


async def test_look_at_event_sends_two_pictures_the_report_and_the_rule():
    row = make_row("20260310-131500", person=1, names=["Robin"], whos=["recognised"], tags=["at_door"],
                   reason="Robin came home.")
    robin = {"id": "s1", "label": "person", "static": False, "start": 31000, "end": 40000, "name": "Robin",
             "face_result": "recognised", "zones": {"tags": []}}
    worker = Worker([row], details={row["id"]: detail(row, [robin])})
    server = make_server(worker)
    text = await call(server, "camera_look_at_event", {"event_id": "0310-131500", "question": "What was the person carrying?"})

    system, asked, pictures = server._ask_vision.await_args.args
    assert camera.NEVER_IDENTIFY in system
    assert len(pictures) == 2 <= camera.MAX_PICTURES
    assert [params for _, params in worker.pictures] == [{"kind": "wide", "size": "2"}, {"kind": "subject", "size": "2"}]
    assert all(path == "/events/20260310-131500-porch/thumb.jpg" for path, _ in worker.pictures)
    # The model gets the event's own facts, named as the only source of names, and the question.
    assert "which is the only source of names" in asked
    assert "Person, Robin, recognised by face." in asked
    assert "Picture 1 is the whole camera view" in asked and "Picture 2 is a closer crop around one person" in asked
    assert asked.endswith("Question: What was the person carrying?")
    assert text == ("From 2 stored pictures of event 0310-131500 (Porch Cam, today at 1:15 PM): "
                    "A person in a green coat carries a cardboard box. "
                    "People are not identified from pictures; any name comes from the event's report.")


async def test_look_at_event_with_one_picture_or_none():
    wide = make_row("20260310-131500", vehicle=1, tags=["on_driveway"], thumbs="wide")
    opened = make_row("20260310-135930", state="recording")
    worker = Worker([wide, opened], details={wide["id"]: detail(wide), opened["id"]: detail(opened)})
    server = make_server(worker)

    text = await call(server, "camera_look_at_event", {"event_id": "0310-131500"})
    assert text.startswith("From 1 stored picture of event 0310-131500")
    assert len(server._ask_vision.await_args.args[2]) == 1
    assert camera.DEFAULT_EVENT_QUESTION in server._ask_vision.await_args.args[1]

    server._ask_vision.reset_mock()
    text = await call(server, "camera_look_at_event", {"event_id": "0310-135930"})
    assert text.startswith("Event 0310-135930 is still being recorded and has no stored pictures yet.")
    server._ask_vision.assert_not_awaited()


async def test_watch_event_sends_the_small_video_the_report_and_the_rule():
    row = make_row("20260310-131500", person=1, names=["Robin"], whos=["recognised"], tags=["at_door"],
                   reason="Robin came home.")
    robin = {"id": "s1", "label": "person", "static": False, "start": 31000, "end": 40000, "name": "Robin",
             "face_result": "recognised", "zones": {"tags": []}}
    worker = Worker([row], details={row["id"]: detail(row, [robin], has_video=True, video={"offset_ms": 2000})})
    server = make_server(worker)
    text = await call(server, "camera_watch_event", {"event_id": "0310-131500", "question": "Did they leave a parcel?"})

    server._get_clip.assert_awaited_once_with("20260310-131500-porch")
    system, asked, pictures = server._ask_vision.await_args.args
    sent = server._ask_vision.await_args.kwargs
    assert "Never identify or name a person from the video" in system and "never guess who" in system
    assert pictures == [] and sent["video"] == b"not a real video"
    # Copy and answer together stay under the agent's 120 s limit for a tool.
    assert 0 < sent["timeout"] <= camera.WATCH_BUDGET_SEC < config.MCP_TOOL_TIMEOUT_SECONDS
    assert "which is the only source of names" in asked and "Person, Robin, recognised by face." in asked
    # 30 s of lead-in before 1:15 PM, and the video starts 2 s into it.
    assert "1 minute 15 seconds long. It starts at 1:14 PM." in asked
    assert asked.endswith("Question: Did they leave a parcel?")
    assert text == ("From the video of event 0310-131500 (Porch Cam, today at 1:15 PM): "
                    "A person in a green coat carries a cardboard box. "
                    "People are not identified from the video; any name comes from the event's report.")


async def test_watch_event_without_a_video_that_can_be_watched():
    bare = make_row("20260310-131500", person=1)
    opened = make_row("20260310-135930", state="recording")
    fresh = make_row("20260310-135500", state="recorded")
    worker = Worker([bare, opened, fresh], details={bare["id"]: detail(bare, has_video=False)})
    server = make_server(worker)
    for name in ("0310-135930", "0310-135500"):
        text = await call(server, "camera_watch_event", {"event_id": name})
        assert text.startswith(f"Event {name} is still being recorded or analysed")
    assert await call(server, "camera_watch_event", {"event_id": "0310-131500"}) == (
        "Event 0310-131500 has no stored video, only pictures.")
    server._get_clip.assert_not_awaited()

    worker.details[bare["id"]]["has_video"] = True
    for error, said in (
        (WorkerSaid(404), "Event 0310-131500 has no video that can be watched."),
        (WorkerSaid(422), "Event 0310-131500 has no video that can be watched."),
        (WorkerSaid(503), "Event 0310-131500 is on the recordings share, which is unavailable right now."),
        (WorkerDown("TimeoutError"), "The video of event 0310-131500 could not be prepared in time. "
                                     "Its stored pictures can still be looked at."),
    ):
        server._get_clip = AsyncMock(side_effect=error)
        assert await call(server, "camera_watch_event", {"event_id": "0310-131500"}) == said
    server._ask_vision.assert_not_awaited()

    server._get_clip = AsyncMock(return_value=(b"clip", {}))
    server._ask_vision = AsyncMock(side_effect=camera.VisionDown("the vision model gave no answer"))
    assert await call(server, "camera_watch_event", {"event_id": "0310-131500"}) == (
        "The video could not be watched because the vision model gave no answer.")


async def test_look_now_takes_a_live_picture_from_the_worker():
    worker = story()
    server = make_server(worker)
    text = await call(server, "camera_look_now", {"camera": "the porch", "question": "Is there a parcel?"})

    assert worker.pictures == [("/live.jpg", {"camera": "porch", "boxes": "false"})]
    system, asked, pictures = server._ask_vision.await_args.args
    assert camera.NEVER_IDENTIFY in system
    assert len(pictures) == 1
    assert "Picture 1 is the live view of the camera called Porch Cam." in asked and "name nobody" in asked
    assert asked.endswith("Question: Is there a parcel?")
    assert text == ("Porch Cam right now: A person in a green coat carries a cardboard box. "
                    "People are not identified from a live picture.")


async def test_look_now_with_two_cameras_too_many_or_no_picture():
    worker = story()
    server = make_server(worker)

    # "garden" is two cameras: both pictures go in one question, the model's limit.
    text = await call(server, "camera_look_now", {"camera": "garden"})
    assert [params["camera"] for _, params in worker.pictures] == ["garden_east", "garden_west"]
    assert len(server._ask_vision.await_args.args[2]) == 2
    assert text.startswith("Garden East and Garden West right now: ")

    server._ask_vision.reset_mock()
    text = await call(server, "camera_look_now", {})
    assert text == ("Say which camera to look through, at most two at a time. "
                    "The cameras are Porch Cam, Garden East and Garden West.")
    assert (await call(server, "camera_look_now", {"camera": "cellar"})).startswith("No camera matches cellar.")
    server._ask_vision.assert_not_awaited()

    async def no_picture(path, params=None):
        raise WorkerSaid(503, "no picture yet")
    server._get_picture = no_picture
    assert await call(server, "camera_look_now", {"camera": "porch"}) == "Porch Cam has no live picture right now."


async def test_vision_model_that_does_not_answer_is_a_sentence():
    worker = story()
    server = make_server(worker)
    server._ask_vision = AsyncMock(side_effect=camera.VisionDown("the vision model gave no answer"))

    text = await call(server, "camera_look_now", {"camera": "porch"})
    assert text == "The picture could not be looked at because the vision model gave no answer."


async def test_ask_vision_sends_at_most_two_pictures_as_data(monkeypatch):
    sent = {}

    class Reply:
        status = 200

        async def json(self):
            return {"choices": [{"message": {"content": "A quiet street."}}]}

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

    class Session:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        def post(self, url, json=None, headers=None):
            sent.update(url=url, body=json)
            return Reply()

    monkeypatch.setattr(camera.aiohttp, "ClientSession", Session)
    monkeypatch.setattr(config, "VISION_API_BASE", "http://vision.test/v1")
    monkeypatch.setattr(config, "VISION_SERVED_NAME", "test-model")
    answer = await CameraMCPServer()._ask_vision(camera.VISION_SYSTEM, "What is there?", [b"one", b"two", b"three"])

    assert answer == "A quiet street."
    assert sent["url"] == "http://vision.test/v1/chat/completions"
    system, user = sent["body"]["messages"]
    assert system == {"role": "system", "content": camera.VISION_SYSTEM}
    assert [part["type"] for part in user["content"]] == ["text", "image_url", "image_url"]
    assert user["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    await CameraMCPServer()._ask_vision(camera.WATCH_SYSTEM, "What happens?", [], video=b"clip")
    parts = sent["body"]["messages"][1]["content"]
    assert [part["type"] for part in parts] == ["text", "video_url"]
    assert parts[1]["video_url"]["url"].startswith("data:video/mp4;base64,")

    monkeypatch.setattr(config, "VISION_API_BASE", "")
    with pytest.raises(camera.VisionDown):
        await CameraMCPServer()._ask_vision("s", "t", [b"one"])


# --- the worker is away ------------------------------------------------------------


async def test_worker_down_is_a_plain_sentence_for_every_tool():
    server = CameraMCPServer()
    server._get_json = AsyncMock(side_effect=WorkerDown("ClientConnectorError"))
    server._get_picture = AsyncMock(side_effect=WorkerDown("ClientConnectorError"))
    server._get_clip = AsyncMock(side_effect=WorkerDown("ClientConnectorError"))
    server._ask_vision = AsyncMock()

    for name, args in (
        ("camera_recent_events", {}),
        ("camera_event_details", {"event_id": "0310-131500"}),
        ("camera_activity_now", {}),
        ("camera_look_at_event", {"event_id": "0310-131500"}),
        ("camera_watch_event", {"event_id": "0310-131500"}),
        ("camera_look_now", {"camera": "porch"}),
    ):
        text = await call(server, name, args)
        assert text == ("The camera system is not reachable right now, so camera events and live pictures "
                        "cannot be read. Try again in a moment."), name
        assert "Traceback" not in text
    server._ask_vision.assert_not_awaited()


async def test_a_connection_that_fails_is_the_worker_being_down(monkeypatch):
    # Nothing listens on port 9 of this machine: the real HTTP path, refused.
    monkeypatch.setattr(camera, "CAMERA_URL", "http://127.0.0.1:9")
    server = CameraMCPServer()
    with pytest.raises(WorkerDown):
        await server._get_json("/cameras")
    assert (await call(server, "camera_activity_now")).startswith("The camera system is not reachable right now")


async def test_an_unexpected_failure_is_a_sentence_without_the_events_words():
    server = CameraMCPServer()
    server._get_json = AsyncMock(side_effect=RuntimeError("Robin was at the door"))

    text = await call(server, "camera_recent_events")
    assert text == "The camera tool ran into a problem and has no answer (RuntimeError)."
