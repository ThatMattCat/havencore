"""Compare private camera worksheets offline. Never collect data or authorize rollout."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Literal, get_args

from pydantic import Field

from haven_camera.scenario import HAClass
from haven_camera.settings import (
    HAInput,
    Id,
    Inventory,
    Model,
    Settings,
    Version,
    resolve,
)
from haven_camera.settings_cli import Parser
from haven_camera.settings_io import SettingsError, load

Revision = Annotated[int, Field(ge=1, lt=2**63)]
Topic = Literal[
    "trigger",
    "trigger_observers",
    "identified",
    "unknown",
    "no_face",
    "status",
    "snapshots",
    "cleanup_status",
    "visit",
    "other",
]
Owner = Literal["manual", "other_capture", "review", "learning", "other_alerts"]
Phone = Literal[
    "camera_read",
    "visit_read",
    "clip_read",
    "sound_read",
    "camera_configure",
    "people_read",
    "people_review",
    "people_enroll",
    "editor",
    "target",
    "opted_in",
]
Display = Literal[
    "alerts", "alert_camera", "room_target", "public_preview", "stream", "hls_opt_in"
]
Snapshot = Literal[
    "enrollment",
    "guided",
    "mqtt_tool",
    "vision_tool",
    "watch",
    "phone",
    "room",
    "other",
]
Backup = Literal[
    "configuration",
    "ha",
    "broker",
    "agent_sql",
    "face_sql",
    "gallery",
    "snapshots",
    "vectors",
    "camera_sql",
    "media",
    "images",
    "readers",
]
Recovery = Literal[
    "face_deletions",
    "cleanup_rechecks",
    "evidence_erasures",
    "revocations",
    "pauses_masks",
    "delivery_fenced",
    "isolated_restore",
]


class Routine(Model):
    origin: Literal["seed", "edited", "owner"]
    topic: Topic
    consumer: Id
    enabled: bool
    alerts: bool


class Policy(Model):
    revision: Revision
    actions: list[Literal["ignore", "quiet", "history", "digest", "notify", "priority"]]


class Source(Model):
    camera: Id
    physical: Id
    worker_ref: Id | None
    capture_expected: bool
    ha_events: list[HAClass]
    ha_inputs: list[HAInput]
    mqtt: dict[Topic, list[Id]] = Field(default_factory=dict)
    owners: dict[Owner, list[Id]] = Field(default_factory=dict)
    routines: list[Routine]
    policy: Policy | None
    snapshots: list[Snapshot]
    phones: dict[Phone, list[Id]] = Field(default_factory=dict)
    displays: dict[Display, list[Id]] = Field(default_factory=dict)
    paths_mask_checked: bool
    expected_worker_masks: int = Field(ge=0, le=32)


class Worksheet(Model):
    schema_version: Version
    synthetic: bool
    worker: Literal["absent", "shadow", "replay", "production"]
    sources: list[Source] = Field(min_length=1, max_length=64)
    companion_upload: bool
    policy_pins: dict[Id, Revision] | None = None
    backup_set: Id
    backups: dict[Backup, Id] = Field(default_factory=dict)
    recovery: dict[Recovery, bool] = Field(default_factory=dict)


def _counts(categories, entries, prefix, issues):
    """Only fixed schema keys reach the report. Unknown is distinct from none."""
    result = {}
    for key in get_args(categories):
        if key not in entries:
            issues.append(f"missing.{prefix}.{key}")
            result[key] = None
        else:
            values = entries[key]
            result[key] = len(values)
            if len(set(values)) != len(values):
                issues.append(f"duplicate.{prefix}.{key}")
    return result


def _grants(source, issues):
    phones, displays = source.phones, source.displays
    for grants, child, parent in (
        (phones, "clip_read", "visit_read"),
        (phones, "sound_read", "visit_read"),
        (phones, "people_review", "people_read"),
        (phones, "people_enroll", "people_review"),
        (phones, "people_enroll", "camera_read"),
        (phones, "editor", "camera_configure"),
        (phones, "target", "visit_read"),
        (phones, "opted_in", "target"),
        (displays, "room_target", "alerts"),
        (displays, "alert_camera", "alerts"),
        (displays, "public_preview", "room_target"),
        (displays, "public_preview", "alert_camera"),
        (displays, "hls_opt_in", "stream"),
    ):
        if set(grants.get(child, ())).difference(grants.get(parent, ())):
            issues.append(f"grant_gap.{child}.{parent}")
    if phones.get("camera_read") and "phone" not in source.snapshots:
        issues.append("missing.snapshot.phone")
    if phones.get("people_enroll") and "guided" not in source.snapshots:
        issues.append("missing.snapshot.guided")
    if displays.get("alert_camera") and "room" not in source.snapshots:
        issues.append("missing.snapshot.room")
    if not source.policy and (
        phones.get("editor") or phones.get("target") or displays.get("room_target")
    ):
        issues.append("missing.policy")


def _owners(source, pin, issues, *, pilot=False):
    # Multiple ingress paths can lead to the same processing instance.
    capture = set(source.mqtt.get("trigger", ()))
    if source.ha_events and not capture:
        issues.append("missing.trigger_consumer")
    if {"mqtt_tool", "vision_tool"}.intersection(source.snapshots):
        for topic in ("snapshots", "cleanup_status"):
            if not source.mqtt.get(topic):
                issues.append(f"missing.consumer.{topic}")
    if pilot:
        # A private label outside the worksheet ID alphabet. A second
        # processor cannot disguise itself as the supervised reader.
        capture.add("rtsp-pilot")
    capture.update(source.owners.get("manual", ()))
    capture.update(source.owners.get("other_capture", ()))
    if source.capture_expected != bool(capture):
        issues.append("unexpected.capture" if capture else "missing.capture")
    alerts = set(source.owners.get("other_alerts", ()))
    for rule in source.routines:
        if rule.enabled:
            if rule.consumer not in source.mqtt.get(rule.topic, ()):
                issues.append(f"missing.consumer.{rule.topic}")
            if rule.alerts:
                alerts.add(rule.consumer)
    if pin is not None:
        issues.append("policy.pinned")
        if not source.policy or source.policy.revision != pin:
            issues.append("policy.stale_pin")
        elif set(source.policy.actions) & {"notify", "priority", "digest"}:
            # The HTTP visit consumer is independent of every MQTT routine.
            alerts.add("visit-delivery")
    return {
        "capture": capture,
        "review": set(source.owners.get("review", ())),
        "learning": set(source.owners.get("learning", ())),
        "alerts": alerts,
    }


def _worker(source, binding, effective, issues):
    if source.worker_ref != (binding.ref if binding else None):
        issues.append("source.binding_mismatch")
    camera = effective.camera if effective else None
    expected = camera.ha_inputs if camera else []
    if sorted((i.id, i.label) for i in source.ha_inputs) != sorted(
        (i.id, i.label) for i in expected
    ):
        issues.append("source.ha_mismatch")
    host_masks = len(binding.masks) if binding else 0
    camera_masks = len(camera.masks) if camera else 0
    if not source.paths_mask_checked:
        issues.append("missing.mask_review")
    if host_masks + camera_masks != source.expected_worker_masks:
        issues.append("source.mask_mismatch")
    return {
        "adapter": binding.adapter if binding else None,
        "enabled": camera.enabled if camera else None,
        "audio": camera.audio.enabled if camera else None,
        "host_masks": host_masks,
        "camera_masks": camera_masks,
        "ha_inputs": Counter(i.label for i in expected),
    }


def _restore(sheet, issues):
    # A stopped worker may still have data. Require all three records together.
    worker_state = (
        sheet.worker != "absent"
        or bool({"camera_sql", "media"} & sheet.backups.keys())
        or "evidence_erasures" in sheet.recovery
    )
    backups = {}
    for key in get_args(Backup):
        if not worker_state and key in ("camera_sql", "media"):
            continue
        if key not in sheet.backups:
            backups[key] = "missing"
        elif sheet.backups[key] != sheet.backup_set:
            backups[key] = "different_set"
        else:
            backups[key] = "matched"
        if backups[key] != "matched":
            issues.append(f"restore_gap.backups.{key}")
    checks = {}
    for key in get_args(Recovery):
        if not worker_state and key == "evidence_erasures":
            continue
        checks[key] = sheet.recovery.get(key)
        if not checks[key]:
            issues.append(f"restore_gap.recovery.{key}")
    return {"backups": backups, "checks": checks}


def report(
    sheet: Worksheet,
    settings: Settings | None = None,
    inventory: Inventory | None = None,
):
    if (settings is None) != (inventory is None) or sheet.worker != (
        settings.mode if settings else "absent"
    ):
        raise SettingsError("worker inputs do not match")
    effective = resolve(settings, inventory) if settings else {}
    bindings = {b.camera: b for b in inventory.sources} if inventory else {}
    rules = Counter(r.camera for r in settings.rules) if settings else Counter()
    issues = []
    pins = sheet.policy_pins or {}
    cameras = Counter(s.camera for s in sheet.sources)
    unreviewed = [i for i, name in enumerate(bindings, 1) if name not in cameras]
    if unreviewed:
        issues.append("missing.source_review")
    if sheet.policy_pins is None:
        issues.append("missing.policy_pins")
    if pins.keys() - cameras.keys():
        issues.append("policy.orphan_pin")
    if any(count > 1 for count in cameras.values()):
        issues.append("duplicate.camera")
    phones, displays = set(), set()
    owners = defaultdict(lambda: defaultdict(set))
    rows = []
    for number, source in enumerate(sheet.sources, 1):
        problems = []
        phones.update(*source.phones.values())
        displays.update(*source.displays.values())
        _grants(source, problems)
        pin = pins.get(source.camera)
        pilot = False
        if sheet.worker == "production" and source.camera in effective:
            active = effective[source.camera].camera.enabled
            pilot = active and settings.owner == "pilot"
            if active != source.capture_expected:
                problems.append("source.production_mismatch")
        for effect, writers in _owners(source, pin, problems, pilot=pilot).items():
            owners[source.physical][effect].update(writers)
        rows.append(
            {
                "row": number,
                "worker": _worker(
                    source,
                    bindings.get(source.camera),
                    effective.get(source.camera),
                    problems,
                ),
                "worker_rules": rules[source.camera],
                "ha_events": Counter(source.ha_events),
                "mqtt": _counts(Topic, source.mqtt, "mqtt", problems),
                "owners": _counts(Owner, source.owners, "owners", problems),
                "routines": {
                    "enabled": sum(r.enabled for r in source.routines),
                    "disabled": sum(not r.enabled for r in source.routines),
                    "origins": Counter(r.origin for r in source.routines),
                },
                "policy_actions": Counter(source.policy.actions)
                if source.policy
                else None,
                "pinned": None if sheet.policy_pins is None else pin is not None,
                "snapshots": sorted(source.snapshots),
                "phones": _counts(Phone, source.phones, "phones", problems),
                "displays": _counts(Display, source.displays, "displays", problems),
                "issues": problems,
            }
        )
    if phones & displays:
        issues.append("grant_gap.shared_identity")
    for source, row in zip(sheet.sources, rows):
        effects = owners[source.physical]
        row["physical_owners"] = {key: len(value) for key, value in effects.items()}
        for effect, writers in effects.items():
            if len(writers) > 1:
                row["issues"].append(f"duplicate_owner.{effect}")

    restore = _restore(sheet, issues)
    return {
        "schema_version": 1,
        "scope": "offline worksheet only",
        "synthetic": sheet.synthetic,
        "worker": sheet.worker,
        "unreviewed_bindings": unreviewed,
        "companion_upload": sheet.companion_upload,
        "sources": rows,
        "restore": restore,
        "issues": issues,
        "blocked": bool(issues or any(row["issues"] for row in rows)),
    }


def main():
    parser = Parser(description=__doc__, allow_abbrev=False)
    parser.add_argument("worksheet", type=Path)
    parser.add_argument("--settings", type=Path)
    parser.add_argument("--inventory", type=Path)
    args = parser.parse_args()
    try:
        result = report(
            load(Worksheet, args.worksheet),
            load(Settings, args.settings) if args.settings else None,
            load(Inventory, args.inventory) if args.inventory else None,
        )
    except (OSError, ValueError):
        # Even validation locations can contain private mapping keys.
        print("Missing, unreadable or invalid preflight inputs", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, sort_keys=True))
    return int(result["blocked"])


if __name__ == "__main__":
    raise SystemExit(main())
