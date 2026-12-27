# MCP Server: Camera Events (`mcp_camera_tools`)

Reference doc for the camera MCP server. It lets Selene answer questions
in chat about what the house cameras recorded: who came by, whether
anyone is at a door right now, what one event was, and what a camera
shows. It reads the [camera worker](../../camera/README.md) and changes
nothing there.

## Overview

| | |
|---|---|
| Module path | `services/agent/selene_agent/modules/mcp_camera_tools/` |
| Entry point | `python -m selene_agent.modules.mcp_camera_tools` |
| Transport | MCP Streamable HTTP — served by the `mcp-tools` service at `/mcp/camera` (bearer token from `MCP_TOKEN_CAMERA`) |
| Server name | `havencore-camera-tools` |
| Backing services | [camera worker (port 6020)](../../camera/README.md); the vision-capable chat model at `VISION_API_BASE` for the picture and video tools |
| Tool count | 6 |

- **Read-only.** The module sends the worker `GET` requests and nothing
  else. It starts no recording, stores no correction, deletes nothing
  and asks for no new verdict.
- **Chat only.** No autonomy tier lists these tools
  (`autonomy/tool_gating.py`) and nothing here sends a notification.
- **Spoken answers.** Every result is plain text in short sentences, in
  the house's local time (`CURRENT_TIMEZONE`), without tables, emojis or
  symbols. A problem is a sentence too.
- **Names come from the worker.** A person is named only where an
  event's report names them. The vision prompts forbid naming anybody
  from a picture.

## Tool inventory

| Tool | Purpose |
|------|---------|
| `camera_recent_events(camera?, hours?, when?, kind?, who?, level?, limit?, include_minor?)` | Recent events, newest first: time, camera, who or what, where, the verdict's level and sentence, and an id. |
| `camera_event_details(event_id?)` | One event: length, sensors, each subject that moved, where it went, the verdict and its reason, links to neighbouring events, the owner's feedback. |
| `camera_activity_now(camera?, minutes?)` | Per camera, whether an event is open right now, and the events that ended in the last few minutes. |
| `camera_look_at_event(event_id?, question?)` | Asks the vision model a question about an event's stored pictures. |
| `camera_watch_event(event_id?, question?)` | Asks the vision model a question about a small copy of an event's video. |
| `camera_look_now(camera?, question?)` | Takes a live picture from the worker and asks the vision model about it. |

No parameter is required. A missing or unusable value gets its default
or a sentence that says what is needed.

### `camera_recent_events`

| Parameter | Meaning |
|-----------|---------|
| `camera` | A camera in everyday words. Omitted: all cameras. |
| `hours` | How far back, default 24, fractions allowed, at most 31 days. |
| `when` | A named time that wins over `hours`: `today`, `yesterday`, `last night`, `this morning`, `friday evening`, `2026-12-25`, `december 25`, `3 days ago`. |
| `kind` | `person`, `vehicle` or `animal`. |
| `who` | An enrolled person's name, or `unknown` for people who were not identified. |
| `level` | `none`, `notable` or `concern`. |
| `limit` | Default 10, at most 25. |
| `include_minor` | `true` also lists minor events. |

**Minor events are left out by default**, and the answer says how many.
A minor event is what the dashboard's Events list calls a quiet one and
folds away: the verdict is `none`, no person or animal moved, nobody is
named, nothing touched the property (no drawn area or line), and the
owner said nothing about it. That covers passing street traffic and
events in which nothing moved. The module does not rebuild this rule. It
asks the worker for `quiet=0` and counts what `quiet=1` matches in the
same window with the same filters (`Facts.quiet` in
`haven_camera/index.py`, `isQuiet` in the dashboard's
`lib/cameras/list.js`). An event without a verdict is never minor.

`who: "unknown"` matches both people whose face was seen and matched no
one enrolled and people whose face was not seen (the worker's `unknown`
and `noface`). A row says `(a face matched no one)` for the first kind.
A name that reached a person over a link to another event is listed as
`probably NAME (name carried from a linked event)`.

Vehicles are counted in a row when nothing else moved or when `kind` is
`vehicle`. Beside a person or an animal they are mostly street traffic,
and the event's details list them.

An example with invented people and cameras:

```text
4 camera events in the last 24 hours, newest first. 2 minor events (passing vehicles or nothing moving) are left out and can be listed by including minor events.
Today:
1:15 PM, Porch Cam: Robin, at the door, went into the house. No concern: Robin came home and went inside. Id 0310-131500.
11:42 AM, Porch Cam: an unidentified person, on the driveway. Notable: A person with no usable face stood on the driveway for a minute. Id 0310-114210.
9:30 AM, Garden East: a fox, on the property. No concern: A fox crossed the garden in daylight. Id 0310-093000.
2:05 AM, Porch Cam: an unidentified person (a face matched no one), at the door. Concern: An unknown person stood at the door in darkness. Id 0310-020500.
```

A list stays short enough to say. Every event keeps its row. The
verdict's sentence is added while the whole answer stays under about
1,400 characters: events of concern first, then notable ones, then the
rest. When a sentence is left off, the last line says that an event's
details give it.

An animal's species comes from the event's report, which a list row does
not carry, so the module reads the report of each listed event that has
an animal. A report that does not arrive within 8 seconds leaves the row
saying "an animal".

### `camera_event_details`

`event_id` is the id a list printed, such as `0310-131500` (month, day,
hour, minute, second). The module resolves whatever it is given:

- the whole id (`20260310-131500-porch`), with or without "event" or
  "id" before it;
- the short id, the short id without its seconds, or the time alone
  (`131500`, `1:15 pm`);
- `latest`, optionally with a camera ("the last one in the garden"):
  the newest event that is not a minor one;
- nothing at all: the same as `latest`.

Several matches are narrowed by a camera named after the id, and a time
of day alone picks the one from the last 24 hours when there is just
one. Otherwise the answer lists up to five candidates with their time,
camera and subject. An id that matches nothing gets the closest ids, or
the newest events. Two cameras that tripped in the same second share a
short id, so a list prints their whole ids.

The answer gives the recording's length and how much of it is from
before the trigger, the sensors that opened it, the verdict (level,
reason, whether a fixed rule or the chat model decided, whether pictures
were checked and what was seen in them), and one line per subject that
moved:

- a person with where the name comes from: recognised by face, carried
  over from a linked event, set or confirmed by the owner's correction,
  or not identified and why;
- an animal with its species and how sure it is;
- where each went, in order: stays in drawn areas with their length and
  crossings of drawn lines with direction and time, an inferred crossing
  marked "(inferred, not seen)";
- links to the event it continues from or continues in.

Vehicles that touched no drawn area or line are one line together, and
things that never moved are only counted. The owner's "right" or "it
should have been" answer, note and corrections close the answer.

### `camera_activity_now`

For each chosen camera the answer says whether an event is open, when it
started, which sensors opened it and which person, vehicle or animal
sensors are on right now. Then it lists the events that ended within
`minutes` (default 5, at most 60) and counts the minor ones.

A name exists only after an event has closed and been analysed, which
takes a minute or two. An open event, and one still being analysed, is
reported as "not yet identified", and the answer ends by saying why.

### `camera_look_at_event`

Fetches the event's stored pictures from the worker
(`/events/<id>/thumb.jpg`): the whole view and, where the event has one,
the closer crop around its main subject. That is at most two pictures,
the chat model's limit for one prompt. The model gets the event's report
as written by `camera_event_details`, named as the only source of names,
and the question. Without a question it describes the people, animals
and vehicles. An event still being recorded has no stored pictures and
the answer says so.

### `camera_watch_event`

Answers what happened over time: what a person did and in what order.
The worker makes a small copy of the event's video for the request
(`/events/<id>/watch.mp4`): 48 evenly spaced frames, at most two a
second, at most 1280 pixels wide. The model gets it with the event's
report, the time the video starts and the question. Without a question it
tells what happens from start to end.

Something shorter than the gap between two frames can be missed (about
3 seconds in the longest recordings), and the prompt says so. While the
model reads the video, other chat requests wait. The copy and the answer
together stay within 110 seconds, under the agent's limit for one tool
call. An event still being recorded or analysed, or one without video,
gets a sentence. For clothes or a carried thing `camera_look_at_event` is
faster.

On 2026-12-27 two real questions in chat took 82 and 94 seconds in all.
For the 158-second event the copy took 15 seconds. At 32 frames the model
missed a bag the person carried, and at 48 it did not.

### `camera_look_now`

Fetches `/live.jpg?camera=<id>&boxes=false` from the worker and asks the
vision model the question, or for what is in view. A name that matches
two cameras ("backyard") sends both pictures in one prompt. More than
two is answered with the list of cameras. The answer also says when an
event is open on the camera and when the picture is more than 15 seconds
old.

This is the tool for the cameras the worker runs. The older
[`describe_camera_snapshot`](vision.md) asks Home Assistant for
snapshots over MQTT and stays for other Home Assistant cameras and for
autonomy, whose allow-list names it.

## The never-identify rule

The picture tools send this rule (`VISION_SYSTEM`), and `camera_watch_event`
the same one worded for a video (`WATCH_SYSTEM`):

> Never identify or name a person from a picture, and never guess who
> someone is from how they look. A name may be used only when a report
> given with the pictures states it, and then only as that report's
> finding.

It also asks for at most three short plain sentences. A live picture
comes with no report, and its prompt says "name nobody".

## Settling what the model guessed

Inputs that depend on the model's guess are settled in the module, not
by the wording of a description.

| Input | What happens |
|-------|--------------|
| Camera | Matched against camera ids and names word by word ("front door" finds the camera called front, "backyard" both backyard cameras, "back left" one of them). Then against the names of each camera's drawn areas and lines ("driveway", "porch"), then with a slip of spelling allowed. No match lists the cameras. |
| Person | Case-insensitive against the names in stored events (`/events/counts` → `people`): the whole name, one word of it, a part, then close spelling. Several matches are all asked for. No match lists the names. |
| Kind, level | Everyday words are read ("people", "a car", "dog", "concerning", "flagged"). A word that means nothing is ignored and the answer says so. |
| Time | `when` reads the words above. An unreadable one falls back to `hours` with a note. |
| Numbers | Clamped, never refused: `hours` 1 minute to 31 days, `limit` 1 to 25, `minutes` 1 to 60. Zero or less means the default. `"2 days"`, `"half an hour"` and `"90 minutes"` are read. |
| Event id | See `camera_event_details`. |

The schema advertises `kind` and `level` as enums, and every parameter
is validated leniently, so a near miss is answered and not rejected.

## Problems are sentences

| Situation | Answer |
|-----------|--------|
| The worker cannot be reached | "The camera system is not reachable right now, so camera events and live pictures cannot be read. Try again in a moment." |
| The worker answers with an error | "The camera system could not answer that right now (HTTP 500)." |
| An event's report or pictures are on the share and it is away | "Event 0310-131500 is on the recordings share, which is unavailable right now." |
| The vision model does not answer | "The picture could not be looked at because the vision model gave no answer." |
| Unknown camera, person or id | A sentence with the choices. |

The log gets the tool's name and the kind of failure. Nothing an event
says (names, sentences, pictures) is logged.

## Configuration

| Var | Default | Purpose |
|-----|---------|---------|
| `CAMERA_WORKER_URL` | `http://camera:6020` | The worker's address. The agent's dashboard relay reads the same variable. The default works from `mcp-tools` on the compose network. |
| `CAMERA_TOOLS_HTTP_TIMEOUT_SEC` | `10` | Timeout for one request to the worker. |
| `CAMERA_TOOLS_VISION_TIMEOUT_SEC` | `90` | Timeout for one question to the vision model. |
| `VISION_API_BASE`, `VISION_SERVED_NAME`, `VISION_CHAT_TEMPLATE_KWARGS`, `VISION_API_KEY` | (shared) | The vision-capable chat model, as for the [vision tools](vision.md). |
| `CURRENT_TIMEZONE` | `UTC` | The house's time zone for every time in an answer. |

The agent connects through its `MCP_SERVERS` entry in `.env`:

```json
{
  "name": "camera",
  "url": "http://mcp-tools:6010/mcp/camera",
  "token_env": "MCP_TOKEN_CAMERA",
  "enabled": true
}
```

`MCP_TOKEN_CAMERA` must also be set, or `mcp-tools` does not mount the
module. For an existing deployment add both to `.env` and recreate the
two services: `docker compose down mcp-tools agent && docker compose up -d
mcp-tools agent`.

## Worker routes used

All `GET`: `/cameras`, `/cameras/<id>/zones`, `/events/page` (with
`cam`, `has`, `who`, `level`, `quiet`, `from`, `to`, `ids`, `before`,
`limit`), `/events/counts`, `/events/<id>`, `/events/<id>/thumb.jpg`
and `/live.jpg`.

The worker filters by day, so a window in hours is asked for with a day
of margin on each side and cut to the minute here. A question reads at
most six pages of 500 rows.

## Tests

`services/agent/tests/test_camera_tool.py` runs the tools against a
small stand-in for the worker with invented cameras, people and events.
The schema baseline is
`tests/fixtures/tool_schemas/mcp_camera_tools.tools.json`.

## Not built

Action tools are a separate decision: starting a recording, storing
"that was NAME" on an event, and judging an event again. See
[todo](../../../todo.md).
