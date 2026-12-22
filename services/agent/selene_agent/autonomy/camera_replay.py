"""Terminal replay of the seven camera-plan examples. Only the policy is read."""

import argparse
import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

from selene_agent.api.visit_models import Face, Fact, SourceObservation, Visit
from selene_agent.autonomy.camera_rules import Context, Policy, Presence, simulate


def examples():
    inward = "negative_to_positive"
    door = Fact(kind="crossing", line="door", direction=inward, at_ms=500)
    street = Fact(kind="crossing", line="street", direction=inward, at_ms=500)
    garden = Fact(kind="entry", zone="garden", at_ms=500)
    yard = Fact(kind="entry", zone="yard", at_ms=500)
    drive = Fact(kind="entry", zone="driveway", at_ms=500)
    gate = Fact(
        kind="dwell", zone="gate", duration_ms=30000, threshold_s=30, at_ms=30500
    )
    activities = (
        ("solo", "person", door),
        ("traffic", "vehicle", street),
        ("approach", "person", door),
        ("wildlife", "animal", garden),
        ("yard", "person", yard),
        ("driveway", "vehicle", drive),
        ("gate", "person", gate),
    )
    for index, (name, label, fact) in enumerate(activities):
        for slot, (hour, state) in enumerate(((17, "home"), (17, "away"), (4, "home"))):
            now = datetime(2030, 1, 10, hour, tzinfo=UTC)
            reading = Presence(state=state, at=now - timedelta(seconds=15))
            camera = "demo_drive" if label == "vehicle" else "demo_entry"
            row = SourceObservation(
                id=UUID(int=1),
                member_id=UUID(int=2),
                camera=camera,
                observed_at=now,
                kind="object",
                label=label,
                validity="current",
                spatial=[fact],
                segment=1 if label == "person" else None,
                decision_id=UUID(int=3) if name == "solo" else None,
                decision=Face(outcome="identified", person_id=UUID(int=4))
                if name == "solo"
                else None,
            )
            visit = Visit(
                schema_version=1,
                camera=camera,
                visit_id=UUID(int=100 + index * 3 + slot),
                revision=1,
                state="active",
                end_reason=None,
                observations=[row],
                face_evidence=[],
                clips=[],
                links=[],
            )
            yield name, Context(at=now, presence=(reading,)), visit, row.id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("policy", type=Path)
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print facts and a result for every rule as JSON lines",
    )
    args = parser.parse_args()
    try:
        with args.policy.open("rb") as source:
            data = source.read(262145)
        if len(data) > 262144:
            raise ValueError
        policy = Policy.model_validate_json(data)
    except (OSError, ValueError):
        parser.error("Expected a readable dry-run policy of at most 256 KiB")
    if not args.json:
        print("Dry run only. Times are local to", policy.timezone)
        print(
            "Activity  Time   Presence  Mode      Outcome   Rule and suppressed alternatives"
        )
    for name, context, visit, trigger in examples():
        result = simulate(policy, context, visit, trigger)
        if args.json:
            print(
                json.dumps(
                    {
                        "activity": name,
                        **result.model_dump(mode="json", exclude_none=True),
                    }
                )
            )
            continue
        home = result.household
        explanation = result.rule_id or "default"
        fact = result.facts.spatial[0]
        evidence = [result.facts.label, fact.line or fact.zone, fact.kind]
        if fact.duration_ms is not None:
            evidence.append(f"{fact.duration_ms / 1000:g}s")
        if result.facts.identity:
            evidence.extend([result.facts.identity, f"count {result.facts.count}"])
        explanation += " (" + ", ".join(evidence) + ")"
        for check in result.checks:
            if check.reason in ("lower_rank", "lower_urgency", "later_rule"):
                explanation += f" over {check.rule_id} ({check.reason})"
        print(
            f"{name:9} {home.local:%H:%M}  {home.presence:9} {home.mode:9} {result.outcome:9} {explanation}"
        )


if __name__ == "__main__":
    main()
