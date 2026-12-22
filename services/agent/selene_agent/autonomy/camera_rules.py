"""Pure household policy replay over one private visit observation at a time."""

from datetime import UTC, datetime
from math import ceil
from typing import Annotated, Literal, get_args
from uuid import UUID
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from selene_agent.api.visit_models import (
    SOUNDS,
    Camera,
    Direction,
    Fact,
    Label,
    SourceObservation,
    Visit,
)

Mode = Literal["home", "away", "sleeping"]
ResolvedMode = Literal[Mode, "unknown"]
PresenceState = Literal[
    "home", "away", "missing", "conflict", "stale", "future", "unavailable"
]
Outcome = Literal["ignore", "quiet", "history", "digest", "notify", "priority"]
ClockTime = Annotated[str, Field(pattern=r"^(?:[01][0-9]|2[0-3]):[0-5][0-9]$")]
Weekday = Annotated[int, Field(ge=0, le=6)]
OBJECTS = ("person", "vehicle", "animal", "package")
URGENCY = get_args(Outcome)
LABELS = {
    "object": OBJECTS,
    "ha": ("person", "vehicle", "animal", "motion", "contact", "doorbell"),
    "sound": SOUNDS,
    "gap": ("coverage",),
}


class Model(BaseModel):
    model_config = ConfigDict(
        strict=True, extra="forbid", frozen=True, hide_input_in_errors=True
    )


class Window(Model):
    start: ClockTime
    end: ClockTime
    days: tuple[Weekday, ...] = Field(tuple(range(7)), min_length=1, max_length=7)

    @model_validator(mode="after")
    def check_window(self):
        if self.start == self.end or len(set(self.days)) != len(self.days):
            raise ValueError("expected distinct times and weekdays")
        return self

    def includes(self, local: datetime) -> bool:
        # After midnight an overnight window still belongs to its starting day.
        clock = local.strftime("%H:%M")
        day = local.weekday()
        if self.start < self.end:
            return day in self.days and self.start <= clock < self.end
        if clock < self.end:
            return (day - 1) % 7 in self.days
        return day in self.days and clock >= self.start


class When(Model):
    label: Label = Field(alias="class")
    modes: tuple[ResolvedMode, ...] = Field(
        ("home", "away", "sleeping"), min_length=1, max_length=4
    )
    schedule: Window | None = None
    presence: PresenceState | None = None
    count: int | None = Field(None, ge=1, le=512)
    identity: Literal["known", "unresolved"] | None = None
    contact: Literal["on", "off", "missing", "conflict"] | None = None
    event: Literal["entry", "exit", "stop"] | None = None
    dwell_s: int | None = Field(None, ge=1, le=3600)
    line: Camera | None = None
    direction: Direction | None = None


class Action(Model):
    kind: Literal["ignore", "quiet", "history", "digest", "notify"]
    priority: Literal["normal", "high"] = "normal"

    @property
    def outcome(self) -> Outcome:
        return "priority" if self.priority == "high" else self.kind


class Rule(Model):
    id: Camera
    camera: Camera
    zone: Camera | None = None
    when: When
    action: Action
    rank: int = Field(0, ge=0, le=1000)
    cooldown_s: int = Field(0, ge=0, le=86400)

    @model_validator(mode="after")
    def check_conditions(self):
        w = self.when
        if len(set(w.modes)) != len(w.modes) or w.label == "coverage":
            raise ValueError("expected distinct modes and an activity class")
        if w.identity and w.label != "person":
            raise ValueError("only people have identity decisions")
        if (w.count or self.zone or w.line) and w.label not in OBJECTS:
            raise ValueError("count and spatial conditions require tracked objects")
        if bool(self.zone) != bool(w.event or w.dwell_s) or (w.event and w.dwell_s):
            raise ValueError("pair a zone with one transition or dwell time")
        if (w.line and self.zone) or (w.direction and not w.line):
            raise ValueError("a crossing requires its own line")
        if self.action.kind != "notify" and (
            self.action.priority == "high" or self.cooldown_s
        ):
            raise ValueError("only notifications have priority or cooldown")
        return self


class Policy(Model):
    schema_version: int = Field(ge=1, le=1)
    delivery: Literal["dry_run"]
    timezone: str = Field(min_length=1, max_length=64)
    sleep: Window | None = None
    presence_max_age_s: int = Field(300, ge=1, le=86400)
    rules: tuple[Rule, ...] = Field(max_length=128)

    @field_validator("timezone")
    @classmethod
    def valid_zone(cls, name):
        try:
            ZoneInfo(name)
        except (ValueError, ZoneInfoNotFoundError):
            raise ValueError("unknown time zone") from None
        return name

    @field_validator("rules")
    @classmethod
    def unique_ids(cls, rules):
        if len({r.id for r in rules}) != len(rules):
            raise ValueError("duplicate rule ID")
        return rules


class Presence(Model):
    """One whole-house occupancy estimate per independent input."""

    state: Literal["home", "away", "unavailable"]
    at: AwareDatetime


class Previous(Model):
    camera: Camera
    visit_id: UUID
    member_id: UUID
    rule_id: Camera
    outcome: Literal["notify", "priority"]
    at: AwareDatetime


class Context(Model):
    at: AwareDatetime
    override: Mode | None = None
    presence: tuple[Presence, ...] = Field((), max_length=32)
    previous: tuple[Previous, ...] = Field((), max_length=128)


class Household(Model):
    local: AwareDatetime
    mode: ResolvedMode
    source: Literal["override", "sleep_schedule", "presence", "fallback"]
    presence: PresenceState
    ignored: tuple[str, ...]


def _utc(at: datetime) -> datetime:
    return at.astimezone(UTC)


def presence_readings(policy: Policy, context: Context):
    """Separate usable whole-house estimates while preserving their source times."""
    now = _utc(context.at)
    fresh, ignored = [], []
    for reading in context.presence:
        age = (now - _utc(reading.at)).total_seconds()
        if age < 0:
            ignored.append("future")
        elif age > policy.presence_max_age_s:
            ignored.append("stale")
        elif reading.state == "unavailable":
            ignored.append("unavailable")
        else:
            fresh.append(reading)
    return fresh, ignored


def resolve(policy: Policy, context: Context) -> Household:
    local = _utc(context.at).astimezone(ZoneInfo(policy.timezone))
    readings, ignored = presence_readings(policy, context)
    fresh = {reading.state for reading in readings}
    if not fresh:
        state = next(
            (s for s in ("stale", "future", "unavailable") if s in ignored), "missing"
        )
    else:
        state = next(iter(fresh)) if len(fresh) == 1 else "conflict"

    if context.override:
        mode, source = context.override, "override"
    elif state == "home" and policy.sleep and policy.sleep.includes(local):
        mode, source = "sleeping", "sleep_schedule"
    elif state in ("home", "away"):
        mode, source = state, "presence"
    else:
        mode, source = "unknown", "fallback"
    return Household(
        local=local, mode=mode, source=source, presence=state, ignored=tuple(ignored)
    )


class Facts(Model):
    camera: Camera
    label: Label
    kind: str
    observed_at: AwareDatetime
    count: int | None
    identity: Literal["known", "unresolved"] | None
    contact: str
    spatial: tuple[Fact, ...]
    excluded: Literal["late", "gap", "future"] | None


def _identity(subject: SourceObservation, current: list[SourceObservation]):
    if subject.kind != "object" or subject.label != "person":
        return None
    if subject.segment is None:
        return "unresolved"
    matches = {
        row.decision.person_id
        for row in current
        if row.kind == "object"
        and row.label == "person"
        and row.member_id == subject.member_id
        and row.segment == subject.segment
        and row.decision_id
        and row.decision
        and row.decision.outcome == "identified"
        and row.decision.person_id
    }
    return "known" if len(matches) == 1 else "unresolved"


def _facts(visit: Visit, subject: SourceObservation, now: datetime) -> Facts:
    current = [
        row
        for row in visit.observations
        if row.validity == "current"
        and row.kind != "gap"
        and _utc(row.observed_at) <= now
    ]
    excluded = None
    if subject.kind == "gap" or subject.validity == "gap":
        excluded = "gap"
    elif subject.validity == "late":
        excluded = "late"
    elif _utc(subject.observed_at) > now:
        excluded = "future"

    count = None
    if subject.kind == "object" and not excluded:
        count = len(
            {
                o.member_id
                for o in current
                if o.kind == "object" and o.label == subject.label
            }
        )
    contacts = [
        (_utc(o.observed_at), o.ha_state)
        for o in current
        if o.kind == "ha" and o.label == "contact" and o.ha_state in ("on", "off")
    ]
    contact = "missing"
    if contacts:
        latest = max(t for t, _ in contacts)
        edges = {state for t, state in contacts if t == latest}
        contact = next(iter(edges)) if len(edges) == 1 else "conflict"
    return Facts(
        camera=visit.camera,
        label=subject.label,
        kind=subject.kind,
        observed_at=subject.observed_at,
        count=count,
        identity=_identity(subject, current) if not excluded else None,
        contact=contact,
        spatial=tuple(f.model_copy() for f in subject.spatial)
        if subject.kind == "object" and not excluded
        else (),
        excluded=excluded,
    )


def _miss(rule: Rule, home: Household, facts: Facts) -> str | None:
    """First unmet condition. Never join predicates across tracks or spatial facts."""
    w = rule.when
    if facts.excluded:
        return facts.excluded
    if rule.camera != facts.camera:
        return "camera"
    if w.label != facts.label:
        return "class"
    if home.mode not in w.modes:
        return "mode"
    if w.presence and w.presence != home.presence:
        return "presence"
    if w.schedule and not w.schedule.includes(home.local):
        return "schedule"
    if w.count and w.count != facts.count:
        return "count"
    if w.identity and w.identity != facts.identity:
        return "identity"
    if w.contact and w.contact != facts.contact:
        return "contact"
    if w.line and not any(
        f.kind == "crossing"
        and f.line == w.line
        and (not w.direction or f.direction == w.direction)
        for f in facts.spatial
    ):
        return "crossing"
    if rule.zone and not any(
        f.zone == rule.zone
        and (
            (w.event and f.kind == w.event)
            or (
                w.dwell_s
                and f.kind == "dwell"
                and (f.duration_ms or 0) >= w.dwell_s * 1000
            )
        )
        for f in facts.spatial
    ):
        return "dwell" if w.dwell_s else "zone"
    return None


def _cooldown(rule: Rule, context: Context, visit: Visit, member_id: UUID) -> int:
    if not rule.cooldown_s:
        return 0
    now = _utc(context.at)
    remaining = 0
    for previous in context.previous:
        if (
            previous.camera == visit.camera
            and previous.visit_id == visit.visit_id
            and previous.member_id == member_id
            and previous.rule_id == rule.id
            and URGENCY.index(previous.outcome) >= URGENCY.index(rule.action.outcome)
        ):
            age = (now - _utc(previous.at)).total_seconds()
            if 0 <= age < rule.cooldown_s:
                remaining = max(remaining, ceil(rule.cooldown_s - age))
    return remaining


class Check(Model):
    rule_id: Camera
    rank: int
    outcome: Outcome
    reason: str
    cooldown_s: int
    remaining_s: int


class Decision(Model):
    delivery: Literal["dry_run"] = "dry_run"
    household: Household
    facts: Facts
    rule_id: Camera | None
    outcome: Outcome
    reason: Literal["matched", "cooldown", "default"]
    checks: tuple[Check, ...]


def simulate(
    policy: Policy, context: Context, visit: Visit, observation_id: UUID
) -> Decision:
    """Evaluate one trigger against its as-of visit snapshot. Never record the result."""
    if len(visit.observations) > 512:
        raise ValueError("visit exceeds observation limit")
    rows = {}
    for row in visit.observations:
        if (
            row.camera != visit.camera
            or row.id in rows
            or row.label not in LABELS[row.kind]
            or (row.kind != "object" and row.spatial)
            # Up to 128 rule thresholds plus zone transitions, stops and lines.
            or len(row.spatial) > 192
        ):
            raise ValueError("inconsistent visit observations")
        rows[row.id] = row
    if observation_id not in rows:
        raise ValueError("missing trigger")
    subject = rows[observation_id]
    facts = _facts(visit, subject, _utc(context.at))
    home = resolve(policy, context)
    # Stable sort preserves declaration order for equal rank and urgency.
    ordered = sorted(
        policy.rules,
        key=lambda r: (r.rank, URGENCY.index(r.action.outcome)),
        reverse=True,
    )
    checks = []
    winner = None
    outcome, reason = "history", "default"
    for rule in ordered:
        why = _miss(rule, home, facts)
        remaining = 0
        if why is None:
            remaining = _cooldown(rule, context, visit, subject.member_id)
            if winner is None:
                winner = rule
                reason = why = "cooldown" if remaining else "matched"
                if not remaining:
                    outcome = rule.action.outcome
            elif rule.rank < winner.rank:
                why = "lower_rank"
            elif rule.action.outcome != winner.action.outcome:
                why = "lower_urgency"
            else:
                why = "later_rule"
        checks.append(
            Check(
                rule_id=rule.id,
                rank=rule.rank,
                outcome=rule.action.outcome,
                reason=why,
                cooldown_s=rule.cooldown_s,
                remaining_s=remaining,
            )
        )
    return Decision(
        household=home,
        facts=facts,
        rule_id=winner.id if winner else None,
        outcome=outcome,
        reason=reason,
        checks=tuple(checks),
    )
