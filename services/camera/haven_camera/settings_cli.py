"""Validate camera settings offline or manage revisions in a private PostgreSQL database."""

import argparse
import json
import os
import sys
import zlib
from dataclasses import asdict
from pathlib import Path

import psycopg
import yaml

from .settings import PROFILES, Inventory, Settings, redacted_template, resolve
from .settings_io import SettingsError, load
from .settings_store import RevisionConflict, SettingsStore


class Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        self.exit(2, "invalid arguments, see --help\n")


def _arguments() -> argparse.Namespace:
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("schema", help="show schemas and v1 profile overrides")
    commands.add_parser("init", help="create settings tables if absent")
    commands.add_parser("status", help="show active and known-good revision numbers")
    preview = commands.add_parser(
        "history-preview", help="count closed visits due for expiry"
    )
    preview.add_argument("--inventory", type=Path, required=True)
    checkpoint = commands.add_parser(
        "history-checkpoint", help="save visit and erasure recovery point"
    )
    checkpoint.add_argument("file", type=Path)
    recover = commands.add_parser(
        "history-restore", help="reconcile isolated older copy offline"
    )
    recover.add_argument("file", type=Path)
    recover.add_argument("--inventory", type=Path, required=True)
    recover.add_argument("--media-root", type=Path, required=True)
    commands.add_parser(
        "export", help="write a redacted YAML template of active settings"
    )
    for command, description in [
        ("validate", "check a draft against local capabilities offline"),
        ("import", "validate and publish a named revision"),
        ("mark-good", "checkpoint the verified active revision"),
        ("restore", "revalidate and publish the checkpoint as a new revision"),
    ]:
        cmd = commands.add_parser(command, help=description)
        if command in ("validate", "import"):
            cmd.add_argument("draft", type=Path)
        if command != "mark-good":
            cmd.add_argument("--inventory", type=Path, required=True)
        if command != "validate":
            cmd.add_argument("--expected-revision", type=int, required=True)
        if command == "import":
            cmd.add_argument(
                "--name", required=True, help="short lowercase revision ID"
            )
    return parser.parse_args()


def _run(args: argparse.Namespace) -> str:
    if args.command == "schema":
        return json.dumps(
            {
                "settings": Settings.model_json_schema(),
                "inventory": Inventory.model_json_schema(),
                "profiles": {
                    k: v.model_dump(exclude_unset=True) for k, v in PROFILES.items()
                },
            },
            indent=2,
        )
    if args.command in (
        "validate",
        "import",
        "restore",
        "history-preview",
        "history-restore",
    ):
        inventory = load(Inventory, args.inventory)
    if args.command in ("validate", "import"):
        draft = load(Settings, args.draft)
        effective = resolve(draft, inventory)
        if args.command == "validate":
            return json.dumps(
                {
                    "cameras": [
                        {
                            "capture": c.capture.model_dump(),
                            "detector": c.camera.detector.model_dump(),
                            "objects": c.objects,
                            "audio": c.camera.audio.model_dump(
                                exclude={"microphone", "area", "zone"}
                            ),
                            "ha_inputs": [i.label for i in c.camera.ha_inputs],
                            "origins": c.origins,
                            "min_score": c.min_score,
                            "score_origin": c.score_origin,
                            "mask_count": len(c.masks),
                            "recognition": c.camera.recognition.enabled,
                            "clear_replay": c.camera.clear_replay,
                            "local_recording": c.camera.local_recording,
                            "recorded_replay": c.camera.recorded_replay,
                            "media": c.camera.media.model_dump(),
                            "enabled": c.camera.enabled,
                        }
                        for c in effective.values()
                    ]
                },
                sort_keys=True,
            )
    dsn = os.environ.get("HAVEN_CAMERA_SETTINGS_DSN")
    if not dsn or not dsn.strip():
        raise SettingsError("HAVEN_CAMERA_SETTINGS_DSN is required")
    with psycopg.connect(
        dsn,
        autocommit=True,
        connect_timeout=5,
    ) as connection:
        connection.execute("SET statement_timeout = 5000; SET lock_timeout = 3000")
        store = SettingsStore(connection)
        if args.command.startswith("history-"):
            from . import visit_history

            if args.command == "history-preview":
                if not inventory.visit_history:
                    return json.dumps({"enabled": False})
                return json.dumps(
                    {
                        "enabled": True,
                        "due": visit_history.preview(
                            connection, inventory.visit_history
                        ),
                    }
                )
            # Offline recovery can include a full catalog and media ledger.
            connection.execute("SET statement_timeout = 300000")
            if args.command == "history-checkpoint":
                visit_history.checkpoint(connection, args.file)
                return json.dumps({"saved": True})
            from .evidence import EvidenceStore

            files = EvidenceStore(
                connection, args.media_root, inventory, store.status().active
            )
            return json.dumps(asdict(files.restore_history(args.file)))
        if args.command == "init":
            store.initialize()
            state = store.status()
        elif args.command == "import":
            state = store.publish(
                args.expected_revision, args.name, draft, inventory, os.environ
            )
        elif args.command == "mark-good":
            state = store.mark_good(args.expected_revision)
        elif args.command == "restore":
            state = store.restore(args.expected_revision, inventory, os.environ)
        elif args.command == "export":
            settings = store.read(store.status().active)
            return yaml.safe_dump(redacted_template(settings), sort_keys=False).rstrip()
        else:
            state = store.status()
    return json.dumps(asdict(state))


def main() -> int:
    args = _arguments()
    try:
        output = _run(args)
    except RevisionConflict as exc:
        print(exc, file=sys.stderr)
        return 3
    except SettingsError as exc:
        print(exc, file=sys.stderr)
        return 2
    except (OSError, EOFError, zlib.error):
        print("settings, inventory or recovery file unavailable", file=sys.stderr)
        return 2
    except (psycopg.Error, ValueError):
        print("settings database operation failed", file=sys.stderr)
        return 4
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
