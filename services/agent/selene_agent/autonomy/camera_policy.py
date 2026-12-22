"""One camera's dry-run policy. Generate identical synthetic inputs for both revisions."""

import hashlib
import json
from datetime import timedelta
from typing import Annotated
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, Field

from selene_agent.api.visit_models import (
    SOUNDS,
    Camera,
    Face,
    Fact,
    Label,
    SourceObservation,
    Visit,
)
from selene_agent.autonomy import quiet_hours
from selene_agent.autonomy.camera_rules import (
    OBJECTS,
    Context,
    Model,
    Policy,
    Presence,
    Rule,
    Window,
    simulate,
)
from selene_agent.utils import config


class Settings(Policy):
    quiet_hours: Window | None = None


class Sample(Model):
    at: AwareDatetime
    rule: Camera | None = None


Timers = Annotated[
    tuple[Annotated[int, Field(ge=1, le=3600)], ...],
    Field(min_length=1, max_length=129),
]


class PolicyFacts(Model):
    """Private worker capabilities. Never expose the inventory to a rule editor."""

    objects: tuple[Label, ...] = Field(max_length=4)
    sounds: tuple[Label, ...] = Field(max_length=7)
    ha: tuple[Label, ...] = Field(max_length=6)
    recognition: bool
    zones: dict[Camera, dict[Label, Timers]] = Field(max_length=16)
    lines: tuple[Camera, ...] = Field(max_length=16)

    def key(self):
        data = json.dumps(self.model_dump(), sort_keys=True).encode()
        return hashlib.sha256(data).hexdigest()

    def missing(self, rule):
        w = rule.when
        if w.label in OBJECTS:
            if w.label not in self.objects:
                return "object"
        elif w.label in SOUNDS:
            if w.label not in self.sounds:
                return "sound"
        elif w.label not in self.ha:
            return "sensor"
        if w.contact and w.contact != "missing" and "contact" not in self.ha:
            return "contact"
        if w.identity == "known" and not self.recognition:
            return "identity"
        if w.line and w.line not in self.lines:
            return "line"
        if rule.zone:
            timers = self.zones.get(rule.zone, {}).get(w.label)
            if not timers:
                return "zone"
            if w.dwell_s and w.dwell_s not in timers:
                return "dwell"

    def unsupported(self, policy):
        # A missing suppression rule could change the winner just as much
        # as a missing notification rule. Check the entire ordered policy.
        return {r.id: why for r in policy.rules if (why := self.missing(r))}


def is_quiet(policy, at):
    if policy.quiet_hours and policy.quiet_hours.includes(
        at.astimezone(ZoneInfo(policy.timezone))
    ):
        return True
    return quiet_hours.is_quiet(
        at,
        {
            "start": config.AUTONOMY_DEFAULT_QUIET_START,
            "end": config.AUTONOMY_DEFAULT_QUIET_END,
        },
    )


def _visit(camera, at, trigger):
    """Construct facts for the selected condition, independent of mode and schedule."""
    when = trigger.when if trigger else None
    label = when.label if when else "person"
    kind = "object" if label in OBJECTS else "sound" if label in SOUNDS else "ha"
    spatial = []
    if when and when.line:
        spatial.append(
            Fact(
                kind="crossing",
                line=when.line,
                at_ms=0,
                direction=when.direction or "negative_to_positive",
            )
        )
    elif trigger and trigger.zone:
        duration = when.dwell_s * 1000 if when.dwell_s else None
        spatial.append(
            Fact(
                kind=when.event or "dwell",
                zone=trigger.zone,
                at_ms=duration or 0,
                duration_ms=duration,
                threshold_s=when.dwell_s,
            )
        )
    known = when and when.identity == "known"
    rows = []
    for i in range((when and when.count) or 1):
        rows.append(
            SourceObservation(
                id=UUID(int=i + 1),
                member_id=UUID(int=i + 1),
                camera=camera,
                observed_at=at,
                kind=kind,
                label=label,
                validity="current",
                spatial=spatial if not i else [],
                segment=1 if label == "person" else None,
                decision_id=UUID(int=1) if known and not i else None,
                decision=Face(outcome="identified", person_id=UUID(int=1))
                if known and not i
                else None,
            )
        )
    if when and when.contact in ("on", "off", "conflict"):
        states = ("on", "off") if when.contact == "conflict" else (when.contact,)
        for state in states:
            uid = UUID(int=len(rows) + 1)
            rows.append(
                SourceObservation(
                    id=uid,
                    member_id=uid,
                    camera=camera,
                    observed_at=at,
                    kind="ha",
                    label="contact",
                    validity="current",
                    ha_state=state,
                )
            )
    return Visit(
        schema_version=1,
        camera=camera,
        visit_id=UUID(int=1),
        revision=1,
        state="active",
        end_reason=None,
        observations=rows,
        face_evidence=[],
        clips=[],
        links=[],
    )


def _result(settings, context, visit, blocked):
    decision = simulate(settings, context, visit, visit.observations[0].id)
    quiet = is_quiet(settings, context.at)
    muted = (quiet or blocked) and decision.outcome in ("notify", "priority", "digest")
    return {
        **decision.model_dump(mode="json", exclude_none=True),
        "quiet": quiet,
        "facts_blocked": blocked,
        "effective": "history" if muted else decision.outcome,
    }


def compare(
    camera: str,
    before: Settings,
    after: Settings,
    sample: Sample,
    facts: PolicyFacts | None,
):
    trigger: Rule | None = next((r for r in after.rules if r.id == sample.rule), None)
    if sample.rule and not trigger:
        raise ValueError("unknown sample")
    at = sample.at
    visit = _visit(camera, at, trigger)
    unavailable = not facts or (
        facts.missing(trigger) if trigger else "person" not in facts.objects
    )
    old_blocked = bool(unavailable or facts.unsupported(before))
    new_blocked = bool(unavailable or facts.unsupported(after))
    home = Presence(state="home", at=at)
    away = Presence(state="away", at=at)
    stale = Presence(state="home", at=at - timedelta(seconds=86401))
    cases = {
        "home": Context(at=at, presence=(home,)),
        "away": Context(at=at, presence=(away,)),
        "sleeping": Context(at=at, presence=(home,), override="sleeping"),
        "missing": Context(at=at),
        "conflict": Context(at=at, presence=(home, away)),
        "stale": Context(at=at, presence=(stale,)),
    }
    return [
        {
            "case": key,
            "before": _result(before, context, visit, old_blocked),
            "after": _result(after, context, visit, new_blocked),
        }
        for key, context in cases.items()
    ]
