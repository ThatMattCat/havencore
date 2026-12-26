"""Whether one finished event notifies on one channel. No I/O.

`decide` is given everything it needs: the event as the worker's list row
says it, the settings, the moment on the home's clock, what this visit was
already told, how much was sent in the last hour and who would receive it.
The follower and the shadow replay both call it, so a replay says exactly
what the live notifier would have done.

One visit is one chain of linked events on one camera (`continues_from`).
A visit notifies once per channel, and again only when its level rises.
"""
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta

from selene_agent.camera_notify.settings import LEVELS, RANK, Channel, Quiet, Settings
from selene_agent.utils.camera_ids import EVENT_ID

# Why an event did not notify. The dashboard has the words for each.
NO_VERDICT = "no_verdict"        # the verdict failed or never came
CHANNEL_OFF = "channel_off"
CAMERA_OFF = "camera_off"
BELOW_LEVEL = "below_level"      # the level is not one this channel tells
OWNER_LOWERED = "owner_lowered"  # the owner corrected it to a level that does not notify
VISIT_TOLD = "visit_told"        # this visit was already told at this level or a higher one
QUIET_HOURS = "quiet_hours"
NO_DEVICE = "no_device"          # no phone has the grant and the opt-in, or no speaker is chosen
RATE_LIMIT = "rate_limit"
MISSED = "missed"                # judged while the notifier was off-line
LATE = "late"                    # the verdict came after the event was no longer news
# Why one did.
FIRST = "first"
ESCALATION = "escalation"

_FINISHED = ("analysed", "empty", "fluent_only", "analysis_failed")


@dataclass(frozen=True)
class Event:
    """What a decision needs from one of the worker's list rows."""
    id: str
    camera: str
    # The owner's level where the owner gave one, else the verdict's. None
    # when the verdict failed or is missing.
    level: str | None
    # The level the verdict gave when the owner corrected it, else None.
    model_level: str | None = None
    owner: bool = False
    judged: bool = False  # a verdict was stored, with or without a level
    finished: bool = True
    started_at: datetime | None = None
    ended_at: datetime | None = None
    previous: str | None = None  # the event on the same camera this one carries on from
    sentence: str = ""
    kinds: dict = field(default_factory=dict)
    names: tuple = ()
    thumbs_v: str | None = None


def event_of(row: dict) -> Event | None:
    """One worker row as an `Event`, or None for a row that is not one."""
    key = row.get("id") if isinstance(row, dict) else None
    if not isinstance(key, str) or not re.fullmatch(EVENT_ID, key) or row.get("camera") != key[16:]:
        return None
    verdict = row.get("verdict") if isinstance(row.get("verdict"), dict) else None
    level = verdict.get("level") if verdict else None
    model = verdict.get("model") if verdict else None
    linked = row.get("linked") if isinstance(row.get("linked"), dict) else {}
    previous = linked.get("previous")
    kinds = row.get("kinds") if isinstance(row.get("kinds"), dict) else {}
    names = [n for n in (row.get("names") or []) + (row.get("carried") or []) if isinstance(n, str)]
    thumbs = row.get("thumbs") if isinstance(row.get("thumbs"), dict) else {}
    version = thumbs.get("v")
    reason = verdict.get("reason") if verdict else None
    return Event(
        id=key, camera=key[16:],
        level=level if level in RANK else None,
        model_level=model if model in RANK else None,
        owner=bool(verdict and verdict.get("owner") is True),
        judged=verdict is not None,
        finished=row.get("state") in _FINISHED,
        started_at=_started(row),
        ended_at=_ended(row),
        previous=previous if isinstance(previous, str) and re.fullmatch(EVENT_ID, previous)
        and previous[16:] == key[16:] and previous < key else None,
        sentence=" ".join(reason.split())[:400] if isinstance(reason, str) else "",
        kinds={k: v for k, v in kinds.items() if k in ("person", "vehicle", "animal") and isinstance(v, int) and v > 0},
        names=tuple(names[:16]),
        thumbs_v=version if isinstance(version, str) and re.fullmatch(r"[0-9a-f]{8,32}", version) else None,
    )


def _started(row: dict) -> datetime | None:
    try:
        started = datetime.fromisoformat(row["started_at"])
    except (KeyError, TypeError, ValueError):
        return None
    return started if started.tzinfo is not None else None


def _ended(row: dict) -> datetime | None:
    started = _started(row)
    try:
        return started + timedelta(milliseconds=max(int(row.get("duration_ms") or 0), 0)) if started else None
    except (TypeError, ValueError):
        return None


def in_quiet(quiet: Quiet, local: datetime) -> bool:
    """Whether a moment of the home's clock falls in a quiet window.

    Only the wall clock is read, so a window means the same hours on a day
    the clocks change: an hour that is skipped is never quiet or loud, and
    one that happens twice is judged the same both times.
    """
    if not quiet.on:
        return False
    now = local.strftime("%H:%M")
    if quiet.start == quiet.end:
        return True
    if quiet.start < quiet.end:
        return quiet.start <= now < quiet.end
    return now >= quiet.start or now < quiet.end


@dataclass(frozen=True)
class Decision:
    channel: str
    send: bool
    reason: str
    level: str | None
    previous_level: str | None = None  # what the visit was told before, for an escalation
    more: int = 0                      # events the hourly limit held back since the last one sent
    devices: tuple = ()                # who receives it: phone labels or speaker names
    # In shadow nothing is sent, so nobody having the opt-in yet does not
    # hide what the settings would do. It is said beside the decision.
    note: str | None = None


def decide(
    event: Event,
    settings: Settings,
    channel: str,
    local: datetime,
    *,
    told: str | None,
    sent_last_hour: int,
    held: int,
    recipients: tuple,
    live: bool,
) -> Decision:
    """The decision for one event on one channel.

    `told` is the highest level this visit was already told on this channel.
    `sent_last_hour` and `held` are this channel's own: what went out in the
    last hour, and what the limit held back since the last one that did.
    `live` is the master switch. In shadow an event with no recipient still
    reads "would have notified", with `note` saying nobody would get it.
    """
    chosen: Channel = settings.channel(channel)

    def skip(reason):
        return Decision(channel, False, reason, event.level)

    if event.level is None:
        return skip(NO_VERDICT)
    if not chosen.enabled:
        return skip(CHANNEL_OFF)
    if not settings.camera_on(event.camera):
        return skip(CAMERA_OFF)
    if event.level not in chosen.levels:
        lowered = event.owner and event.model_level in chosen.levels
        return skip(OWNER_LOWERED if lowered else BELOW_LEVEL)
    if told is not None and RANK[told] >= RANK[event.level]:
        return skip(VISIT_TOLD)
    if in_quiet(chosen.quiet[event.level], local):
        return skip(QUIET_HOURS)
    if not recipients and live:
        return skip(NO_DEVICE)
    if sent_last_hour >= chosen.max_per_hour:
        return skip(RATE_LIMIT)
    return Decision(
        channel, True, ESCALATION if told is not None else FIRST, event.level,
        previous_level=told, more=max(held, 0), devices=tuple(recipients),
        note=None if recipients else NO_DEVICE,
    )


class Ledger:
    """What was told, per channel, in memory: for the replay and the tests.

    The follower uses the database's ledger with the same four questions.
    """

    def __init__(self):
        self.visits: dict = {}   # (visit, channel) -> highest level told
        self.sent: dict = {}     # channel -> times something went out
        self.waiting: dict = {}  # channel -> events held back since the last one sent

    async def told(self, visit: str, channel: str) -> str | None:
        return self.visits.get((visit, channel))

    async def sent_since(self, channel: str, since: datetime) -> int:
        return sum(1 for at in self.sent.get(channel, ()) if at > since)

    async def held(self, channel: str) -> int:
        return self.waiting.get(channel, 0)

    async def record(self, visit: str, decision: Decision, at: datetime) -> None:
        if decision.send:
            self.visits[(visit, decision.channel)] = decision.level
            self.sent.setdefault(decision.channel, []).append(at)
            self.waiting[decision.channel] = 0
        elif decision.reason == RATE_LIMIT:
            self.waiting[decision.channel] = self.waiting.get(decision.channel, 0) + 1


async def evaluate(event: Event, visit: str, settings: Settings, at: datetime, ledger, *,
                   recipients: dict, live: bool, tz) -> list[Decision]:
    """Both channels' decisions for one event at one moment, entered in the ledger."""
    found = []
    for channel in ("phone", "speaker"):
        decision = decide(
            event, settings, channel, at.astimezone(tz),
            told=await ledger.told(visit, channel),
            sent_last_hour=await ledger.sent_since(channel, at - timedelta(hours=1)),
            held=await ledger.held(channel),
            recipients=tuple(recipients.get(channel) or ()),
            live=live,
        )
        await ledger.record(visit, decision, at)
        found.append(decision)
    return found


__all__ = ["Event", "Decision", "Ledger", "decide", "evaluate", "event_of", "in_quiet", "LEVELS"]
