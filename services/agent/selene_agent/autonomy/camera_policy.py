"""One camera's dry-run policy. Generate identical synthetic inputs for both revisions."""

from datetime import timedelta
from uuid import UUID

from pydantic import AwareDatetime

from selene_agent.api.visit_models import (
    SOUNDS,
    Camera,
    Face,
    Fact,
    SourceObservation,
    Visit,
)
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


class Settings(Policy):
    quiet_hours: Window | None = None


class Sample(Model):
    at: AwareDatetime
    rule: Camera | None = None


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


def _result(settings, context, visit):
    decision = simulate(settings, context, visit, visit.observations[0].id)
    quiet = bool(
        settings.quiet_hours and settings.quiet_hours.includes(decision.household.local)
    )
    muted = quiet and decision.outcome in ("notify", "priority", "digest")
    return {
        **decision.model_dump(mode="json", exclude_none=True),
        "quiet": quiet,
        "effective": "history" if muted else decision.outcome,
    }


def compare(camera: str, before: Settings, after: Settings, sample: Sample):
    trigger: Rule | None = next((r for r in after.rules if r.id == sample.rule), None)
    if sample.rule and not trigger:
        raise ValueError("unknown sample")
    at = sample.at
    visit = _visit(camera, at, trigger)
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
            "before": _result(before, context, visit),
            "after": _result(after, context, visit),
        }
        for key, context in cases.items()
    ]
