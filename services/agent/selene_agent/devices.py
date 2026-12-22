"""Local owner commands. Run python -m selene_agent.devices --help."""
import argparse
import asyncio
from dataclasses import asdict
import json
from uuid import UUID

from selene_agent.utils import camera_alerts
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import device_registry


async def run(args: argparse.Namespace) -> int:
    if args.command == "invite":
        invitation = await device_registry.invite()
        print(json.dumps({"expires_at": invitation.expires_at.isoformat(),
                          "invitation": invitation.token}))
    elif args.command == "list":
        devices = await device_registry.list_devices()
        rows = []
        for device in devices:
            row = asdict(device)
            if device.display:
                manager = await device_registry.manager(device.pairing_id)
                row["managed_by"] = manager["owner_id"] if manager else None
                row["alerts"] = [dict(rule) for rule in await device_registry.alert_rules(device)]
                row["active_camera_rules"] = [dict(target) for target in
                                              await camera_alerts.room_targets(device.pairing_id, device.assignment)]
            rows.append(row)
        print(json.dumps(rows, default=str, indent=2))
    elif args.command in ("cameras", "people", "operations", "visits", "camera-setup"):
        try:
            if args.command == "operations":
                updated = await device_registry.set_operations(args.pairing_id, args.access == "read")
            elif args.command == "cameras":
                updated = await device_registry.set_cameras(args.pairing_id, args.entities)
            elif args.command == "camera-setup":
                updated = await device_registry.set_camera_config(args.pairing_id, args.cameras)
            elif args.command == "visits":
                updated = await device_registry.set_visits(args.pairing_id, args.cameras, args.clips, args.sounds)
            else:
                updated = await device_registry.set_people(args.pairing_id, args.access)
        except ValueError as error:
            print(error)
            return 1
        if not updated:
            print("No active pairing with that ID.")
            return 1
        print("Access updated.")
    elif args.command == "automations":
        if args.access == "off" and (args.decide or args.admin):
            print("Remove --decide and --admin when disabling access.")
            return 1
        if not await device_registry.set_automations(
            args.pairing_id, args.access, decide=args.decide, admin=args.admin,
        ):
            print("No active pairing with that ID.")
            return 1
        print("Automation access updated.")
    elif args.command == "memory":
        if not await device_registry.set_memory(args.pairing_id, args.access):
            print("No active pairing with that ID.")
            return 1
        print(f"Memory access set to {args.access}.")
    elif args.command == "audio":
        try:
            updated = await device_registry.set_audio(args.pairing_id, args.receive, args.send, args.area)
        except ValueError as error:
            print(error)
            return 1
        if not updated:
            print("Check active IDs. Shared displays can only receive in their assigned area.")
            return 1
        print("Audio grants updated.")
    elif args.command == "speakers":
        try:
            updated = await device_registry.set_speakers(args.pairing_id, args.targets)
        except ValueError as error:
            print(error)
            return 1
        if not updated:
            print("No active pairing with that ID.")
            return 1
        print("Speaker access updated." if args.targets else "Speaker access disabled.")
    elif args.command == "manage-display":
        if not await device_registry.set_manager(args.pairing_id, args.phone):
            print("Choose an assigned display and an active personal pairing.")
            return 1
        print("Enable remote management on the tablet." if args.phone else "Remote access removed.")
    elif args.command == "editor":
        code = await device_registry.setup_code(args.pairing_id)
        if not code:
            print("Choose an active display.")
            return 1
        print(code)
    elif args.command == "camera-preview":
        if not await camera_alerts.approve_preview(
            args.pairing_id, args.assignment, args.camera, args.revision, args.entity,
        ):
            print("Check the display, assignment, camera rule revision, role and public camera entity.")
            return 1
        print("Public camera preview approved." if args.entity else "Public camera preview removed.")
    elif args.command == "display":
        try:
            updated = await device_registry.assign_display(
                args.pairing_id, args.area, args.read, args.control,
                getattr(args, "alert", ()), getattr(args, "view", ()),
            )
        except ValueError as error:
            print(error)
            return 1
        if not updated:
            print("No active display with that ID.")
            return 1
        print("Display assignment replaced.")
    elif args.command == "home":
        if args.disable and args.entities:
            print("Do not specify entities with --disable.")
            return 1
        try:
            updated = await device_registry.set_home(
                args.pairing_id, None if args.disable else args.entities,
            )
        except ValueError as error:
            print(error)
            return 1
        if not updated:
            print("No active pairing with that ID.")
            return 1
        print("Room access disabled." if args.disable else
              "Room inventory enabled. Controls: " + (", ".join(args.entities) or "none"))
    elif not await device_registry.revoke(args.pairing_id):
        print("No active pairing with that ID.")
        return 1
    else:
        print("Pairing revoked.")
    return 0


async def main():
    parser = argparse.ArgumentParser(description="Manage companion pairings locally")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("invite", help="Print a single-use invitation valid for ten minutes")
    commands.add_parser("list", help="Show active and revoked pairings")
    manage = commands.add_parser("manage-display", help="Replace the owner phone for an assigned display")
    manage.add_argument("pairing_id", type=UUID, help="Display pairing ID")
    manage.add_argument("phone", type=UUID, nargs="?", help="Personal pairing ID. Omit to disable access.")
    editor = commands.add_parser("editor", help="Issue a five-minute editor code for pre-HC-38 tablets only")
    editor.add_argument("pairing_id", type=UUID)
    preview = commands.add_parser("camera-preview", help="Allow a public HA still during one room's camera alerts")
    preview.add_argument("pairing_id", type=UUID)
    preview.add_argument("assignment", type=UUID)
    preview.add_argument("camera", help="Camera service ID")
    preview.add_argument("revision", type=int, help="Reviewed policy revision")
    preview.add_argument("entity", nargs="?", help="Public camera.ID. Omit to revoke.")
    display = commands.add_parser("display", help="Replace a shared display assignment and reset its layout")
    display.add_argument("pairing_id", type=UUID)
    display.add_argument("area", help="Home Assistant area ID")
    display.add_argument("--read", nargs="+", default=[], help="Exact entities to show, in initial order")
    display.add_argument("--control", nargs="+", default=[], help="Writable light or climate IDs from --read")
    display.add_argument("--alert", nargs=3, action="append", default=[], metavar=("KIND", "AUTOMATION", "MESSAGE"),
                         help="Repeat for each public reminder, doorbell or security announcement")
    display.add_argument("--view", nargs=2, action="append", default=[], metavar=("AUTOMATION", "CAMERA"),
                         help="Allow one camera during this doorbell or security alert")
    home = commands.add_parser("home", help="Grant the full room inventory and replace allowed controls")
    home.add_argument("pairing_id", type=UUID)
    home.add_argument("entities", nargs="*", help="Exact light, switch or fan IDs. Omit for read-only.")
    home.add_argument("--disable", action="store_true", help="Remove inventory and control access")
    operations = commands.add_parser("operations", help="Read the active provider and household turn metrics")
    operations.add_argument("pairing_id", type=UUID)
    operations.add_argument("access", choices=("off", "read"))
    cameras = commands.add_parser("cameras", help="Replace current snapshot access")
    cameras.add_argument("pairing_id", type=UUID)
    cameras.add_argument("entities", nargs="*", help="Exact camera.ID values. Omit to clear.")
    setup = commands.add_parser("camera-setup", help="Replace personal phone camera configuration access")
    setup.add_argument("pairing_id", type=UUID)
    setup.add_argument("cameras", nargs="*", help="Exact camera service IDs. Omit to clear.")
    visits = commands.add_parser("visits", help="Replace visit history, clip and sound access together")
    visits.add_argument("pairing_id", type=UUID)
    visits.add_argument("cameras", nargs="*", help="Camera service IDs. Omit all targets to clear.")
    visits.add_argument("--clips", nargs="+", default=[], help="History cameras allowed silent playback")
    visits.add_argument("--sounds", nargs="+", default=[], help="History cameras allowed sound labels")
    people = commands.add_parser("people", help="All household profiles, photos and detection history")
    people.add_argument("pairing_id", type=UUID)
    people.add_argument("access", choices=("off", "read", "review"), help="Review can also enroll unknown faces")
    automation = commands.add_parser("automations", help="Replace all automation grants")
    automation.add_argument("pairing_id", type=UUID)
    automation.add_argument("access", choices=("off", "read", "manage"))
    automation.add_argument("--decide", action="store_true", help="Review and decide pending plans")
    automation.add_argument("--admin", action="store_true", help="Pause or resume the household scheduler")
    memory = commands.add_parser("memory", help="Replace access to all household memories")
    memory.add_argument("pairing_id", type=UUID)
    memory.add_argument("access", choices=("off", "read", "manage"))
    audio = commands.add_parser("audio", help="Replace Android audio grants and optional phone area")
    audio.add_argument("pairing_id", type=UUID)
    audio.add_argument("--area", help="Default HA area ID for a personal device")
    audio.add_argument("--receive", action="store_true", help="Allow local opt-in to household playback")
    audio.add_argument("--send", nargs="+", default=[], type=UUID, help="Exact receiver pairing IDs")
    speakers = commands.add_parser("speakers", help="Replace the allowed playback destinations")
    speakers.add_argument("pairing_id", type=UUID)
    speakers.add_argument("targets", nargs="*", help="media_player.ID=IP for each direct speaker. Omit to clear.")
    revoke = commands.add_parser("revoke", help="Disable one pairing immediately")
    revoke.add_argument("pairing_id", type=UUID)
    args = parser.parse_args()
    await conversation_db.initialize(max_retries=1)
    try:
        await device_registry.ensure_schema()
        return await run(args)
    finally:
        await conversation_db.close()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
