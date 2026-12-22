"""Trusted dashboard administration. These routes are separate from the paired client API."""
from contextlib import asynccontextmanager
from dataclasses import dataclass
from hashlib import sha256
import json
from typing import Annotated, Literal
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.encoders import jsonable_encoder
from pydantic import BaseModel, ConfigDict, Field, model_validator

from selene_agent.api import display_streams, displays, pairing
from selene_agent.utils.dashboard import Dashboard, DashboardConflict
from selene_agent.utils.device_registry import CAMERA_ENTITY, DeviceRegistry, device_registry
from selene_agent.utils.origins import is_same_host_origin
from selene_agent.utils.permission_roles import KIOSK, PHONE, REQUIRES


def _dashboard(request: Request, response: Response):
    # No login. Do not accept cross-site forms, browser subresources or companion credentials.
    origin = request.headers.get("origin")
    if (request.headers.get("x-havencore-dashboard") != "permissions"
            or request.headers.get("sec-fetch-site", "same-origin") != "same-origin"
            or "authorization" in request.headers
            or ((origin is not None or request.method != "GET")
                and not is_same_host_origin(origin, request.headers.get("host")))):
        raise HTTPException(403, "Open Permissions from the HavenCore dashboard.")
    response.headers["Cache-Control"] = "no-store"


router = APIRouter(prefix="/permissions", dependencies=[Depends(_dashboard)])


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Policy(Record):
    display: bool = Field(strict=True)
    grants: list[str] = Field(max_length=32)

    @model_validator(mode="after")
    def check_grants(self):
        allowed = KIOSK if self.display else PHONE
        if len(set(self.grants)) != len(self.grants) or set(self.grants) - set(allowed):
            raise ValueError("Choose distinct permissions for the correct device type.")
        for key in self.grants:
            if key in REQUIRES and REQUIRES[key] not in self.grants:
                raise ValueError(f"{key} requires {REQUIRES[key]}.")
        return self


class Role(Policy):
    name: str = Field(min_length=1, max_length=60, pattern=r"^[^\x00-\x1f\x7f]+$")


class Access(Policy):
    role_id: UUID | None
    area_id: str | None = Field(pattern=r"^[a-z0-9_]{1,128}$")


class Phone(Access):
    display: Literal[False]
    home_entities: list[str]
    speakers: list[str]
    cameras: list[str]
    visit_cameras: list[str] = Field(default_factory=list, max_length=64)
    clip_cameras: list[str] = Field(default_factory=list, max_length=64)
    sound_cameras: list[str] = Field(default_factory=list, max_length=64)
    config_cameras: list[str] = Field(default_factory=list, max_length=64)
    audio_targets: list[UUID] = Field(max_length=64)

    def restricted(self, grants):
        return self.model_copy(update=dict(
            grants=grants,
            home_entities=self.home_entities if "home_control" in grants else [],
            speakers=self.speakers if "speakers" in grants else [],
            cameras=self.cameras if "camera_read" in grants else [],
            visit_cameras=self.visit_cameras if "visit_read" in grants else [],
            clip_cameras=self.clip_cameras if "clip_read" in grants else [],
            sound_cameras=self.sound_cameras if "sound_read" in grants else [],
            config_cameras=self.config_cameras if "camera_configure" in grants else [],
            audio_targets=self.audio_targets if "audio_send" in grants else [],
        ))


class Alert(Record):
    source: str = Field(pattern=r"^automation\.[a-z0-9_]+$")
    kind: Literal["doorbell", "security", "reminder"]
    message: str = Field(min_length=1, max_length=100)
    camera: str | None = Field(pattern=CAMERA_ENTITY)

    @model_validator(mode="after")
    def validate_event(self):
        if not self.message.isprintable() or (self.camera and self.kind == "reminder"):
            raise ValueError("Use a public message. Only security and doorbell alerts can show a camera.")
        return self


class Kiosk(Access):
    display: Literal[True]
    tiles: dict[str, list[str]] = Field(max_length=64)
    alerts: list[Alert] = Field(max_length=8)
    manager: UUID | None

    @model_validator(mode="after")
    def validate_room(self):
        if not self.area_id and (self.tiles or self.alerts or self.manager):
            raise ValueError("Assign a room before choosing tiles, alerts or a manager.")
        if len({r.source for r in self.alerts}) != len(self.alerts):
            raise ValueError("Choose a different automation for each alert.")
        if any(k.startswith("camera.") and a != ["stream"] for k, a in self.tiles.items()):
            raise ValueError("Select each live camera individually.")
        return self

    def restricted(self, grants):
        tiles = {}
        if "tiles" in grants:
            for key, actions in self.tiles.items():
                domain = key.split(".")[0]
                if domain == "camera" and "camera.stream" not in grants:
                    continue
                tiles[key] = [a for a in actions if domain + "." + a in grants]
        alerts = self.alerts if "alerts" in grants else []
        if "alert_camera" not in grants:
            alerts = [a.model_copy(update={"camera": None}) for a in alerts]
        return self.model_copy(update=dict(
            grants=grants, tiles=tiles, alerts=alerts,
            manager=self.manager if "remote_management" in grants else None,
        ))


class Version(Record):
    revision: str = Field(pattern="^[0-9a-f]{64}$")


class RoleChange(Version):
    role: Role


class Change(Version):
    access: Annotated[Phone | Kiosk, Field(discriminator="display")]
    # A separate confirmation for each new stream. Never infer these from a role.
    confirm_streams: list[str] = Field(default_factory=list, max_length=64)


@dataclass
class Snapshot:
    roles: dict
    devices: dict
    access: dict
    dashboards: dict
    data: dict

    def active(self, uid):
        device = self.devices.get(uid)
        if not device or device.revoked_at:
            raise HTTPException(404, "This pairing is no longer active.")
        return device


async def _snapshot(conn):
    repo = DeviceRegistry(conn)
    roles = {row["id"]: dict(row) for row in await conn.fetch(
        "SELECT id, name, display, grants FROM permission_roles ORDER BY created_at, id")}
    links = {r["pairing_id"]: r for r in await conn.fetch(
        """SELECT pairing_id, role_id,
                  COALESCE(editor_until > clock_timestamp() AND
                    (editor_hash IS NOT NULL OR setup_hash IS NOT NULL), false) AS editing
           FROM paired_devices""")}
    devices = {d.pairing_id: d for d in await repo.list_devices()}
    rows, access, dashboards = [], {}, {}
    for uid, d in devices.items():
        row = dict(id=uid, label=d.label, display=d.display, paired_at=d.paired_at, revoked_at=d.revoked_at)
        rows.append(row)
        if d.revoked_at:
            continue
        role = roles.get(links[uid]["role_id"])
        scopes = pairing._identity(d)["scopes"]
        common = dict(role_id=links[uid]["role_id"], area_id=d.area_id, display=d.display)
        if d.display:
            saved = await repo.read_dashboard(uid, d.assignment) if d.dashboard_revision else None
            dashboards[uid] = saved
            tiles = (displays._access(saved.dashboard) if saved else
                     {k: displays._legacy_actions(d, k) for k in d.display_reads})
            manager = await repo.manager(uid)
            alerts = [Alert(**{k: r[k] for k in Alert.model_fields}) for r in await repo.alert_rules(d)]
            grants = role["grants"] if role else [g for g in KIOSK if g != "audio_receive" or d.audio_receive]
            access[uid] = Kiosk(**common, grants=grants, tiles={k: sorted(v) for k, v in tiles.items()},
                                manager=manager["owner_id"] if manager else None, alerts=alerts)
            row.update(assignment=d.assignment, dashboard_revision=d.dashboard_revision,
                       editing=links[uid]["editing"])
        else:
            grants = [g for g in scopes if g != "identity"]
            # Older Android clients require a closed set of /me scopes.
            if d.people_enroll:
                grants.append("people_enroll")
            if d.visit_cameras:
                grants.append("visit_read")
            if d.clip_cameras:
                grants.append("clip_read")
            if d.sound_cameras:
                grants.append("sound_read")
            if d.config_cameras:
                grants.append("camera_configure")
            if d.audio_receive:
                grants.append("audio_receive")
            if d.audio_targets:
                grants.append("audio_send")
            grants.append("display_manager")  # Individual phones can be chosen on the display.
            access[uid] = Phone(**common, grants=role["grants"] if role else grants,
                                home_entities=d.home_entities or [], speakers=d.speakers,
                                cameras=d.cameras, audio_targets=d.audio_targets,
                                visit_cameras=d.visit_cameras, clip_cameras=d.clip_cameras,
                                sound_cameras=d.sound_cameras, config_cameras=d.config_cameras)
        row.update(scopes=scopes, access=access[uid])
    data = jsonable_encoder(dict(roles=list(roles.values()), devices=rows, requires=REQUIRES,
                                 kiosk_grants=KIOSK))
    data["revision"] = sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()
    return Snapshot(roles, devices, access, dashboards, data)


@asynccontextmanager
async def _edit(revision):
    try:
        async with device_registry.transaction() as conn:
            # Serialize household edits, including concurrent CLI grants and tablet publications.
            await conn.execute("LOCK TABLE permission_roles IN SHARE ROW EXCLUSIVE MODE")
            await conn.fetch("""SELECT pairing_id FROM paired_devices WHERE revoked_at IS NULL
                                ORDER BY display DESC, pairing_id FOR UPDATE""")
            current = await _snapshot(conn)
            if current.data["revision"] != revision:
                raise HTTPException(409, "Permissions changed. Refresh and review the latest settings.")
            yield conn, current
    except DashboardConflict:
        raise HTTPException(409, "The display changed. Refresh and review its settings.") from None
    except ValueError as error:
        raise HTTPException(422, str(error)) from None


@router.get("")
async def inventory():
    async with device_registry._pool.acquire() as conn, conn.transaction(isolation="repeatable_read", readonly=True):
        return (await _snapshot(conn)).data


@router.get("/catalog")
async def catalog():
    return await displays.catalog("", kind="all")


async def _phone(conn, d, access):
    repo = DeviceRegistry(conn)
    uid, grants = d.pairing_id, access.grants
    await repo.set_home(uid, access.home_entities if "home_read" in grants else None)
    await repo.set_cameras(uid, access.cameras)
    await repo.set_camera_config(uid, access.config_cameras)
    await repo.set_visits(uid, access.visit_cameras, access.clip_cameras, access.sound_cameras)
    await repo.set_speakers(uid, access.speakers)
    await repo.set_operations(uid, "operations_read" in grants)
    await repo.set_memory(uid, "manage" if "memory_manage" in grants else "read" if "memory_read" in grants else "off")
    await repo.set_people(uid, "review" if "people_review" in grants else "read" if "people_read" in grants else "off",
                          enroll="people_enroll" in grants)
    if (set(d.automation_scopes) != {g for g in grants if g.startswith("automation_")}
            or set(d.home_entities or []) != set(access.home_entities)):
        await repo.set_automations(
            uid, "manage" if "automation_manage" in grants else "read" if "automation_read" in grants else "off",
            decide="automation_decide" in grants, admin="automation_admin" in grants,
        )
    if "display_manager" not in grants:
        await conn.execute("DELETE FROM display_management WHERE owner_id=$1", uid)
    await conn.execute(
        """UPDATE paired_devices SET reminders=$2,
                  reminder_endpoint=CASE WHEN $2 THEN reminder_endpoint END WHERE pairing_id=$1""",
        uid, "reminders" in grants)


def _layout(saved, tiles):
    """Keep retained rectangles and presentation. Append new tiles in free grid rows."""
    document = saved.dashboard.model_dump() if saved else {"tiles": []}
    kept = {t["entity_id"]: t for t in document["tiles"] if t["entity_id"] in tiles}
    columns = document["tiles"][0]["grids"].keys() if document["tiles"] else ("1", "2", "3", "4")
    for key, actions in tiles.items():
        if key not in kept:
            grids = {}
            size = 2 if key.startswith("camera.") else 1
            for column in columns:
                width = min(int(column), size)
                occupied = set()
                for tile in kept.values():
                    cell = tile["grids"][column]
                    occupied.update((x, y) for y in range(cell["y"], cell["y"] + cell["height"])
                                    for x in range(cell["x"], cell["x"] + cell["width"]))
                for y in range(385 - size):
                    x = next((x for x in range(int(column) - width + 1) if all(
                        (i, j) not in occupied for i in range(x, x + width) for j in range(y, y + size))), None)
                    if x is not None:
                        grids[column] = dict(x=x, y=y, width=width, height=size)
                        break
                else:
                    raise ValueError("Make space on the tablet grid before adding more tiles.")
            kept[key] = dict(entity_id=key, grids=grids)
        kept[key]["actions"] = actions
    document["tiles"] = list(kept.values())
    return Dashboard.model_validate(document)


def _expansion(old, new):
    return {key for key, actions in new.tiles.items()
            if key not in old.tiles or set(actions) - set(old.tiles[key])}


async def _check_publication(uid, change):
    # Do network I/O before taking any write locks. _edit compares the same revision again.
    current = await inventory()
    if current["revision"] != change.revision:
        raise HTTPException(409, "Permissions changed. Refresh before saving.")
    row = next((r for r in current["devices"] if r["id"] == str(uid)), None)
    if not row or row["revoked_at"] or not row["display"]:
        raise HTTPException(422, "Choose an active kiosk.")
    old, new = Kiosk.model_validate(row["access"]), change.access
    expanded = _expansion(old, new)
    cameras = {k for k in expanded if k.startswith("camera.")}
    if sorted(cameras) != sorted(change.confirm_streams):
        raise HTTPException(422, "Confirm each new live camera.")
    if not expanded and (not new.area_id or old.area_id == new.area_id):
        return
    catalog_data = await catalog()
    if new.area_id not in catalog_data["areas"]:
        raise HTTPException(422, "Choose an available Home Assistant room.")
    available = {r["entity_id"]: r for r in catalog_data["entities"] if r["available"]}
    # Conversion to a published grid removes the legacy room filter.
    verify = set(new.tiles) if not row["dashboard_revision"] and expanded else expanded
    for key in verify:
        if key not in available or set(new.tiles[key]) - set(available[key]["actions"]):
            raise HTTPException(422, f"Unavailable device or unsupported action for {key}.")
    for key in cameras:
        await display_streams._camera(key, check_hls=True)


async def _kiosk(conn, snapshot, d, new):
    repo = DeviceRegistry(conn)
    uid = d.pairing_id
    old, saved = snapshot.access[uid], snapshot.dashboards[uid]
    moved = old.area_id != new.area_id
    if moved:
        assignment = uuid4() if new.area_id else None
        await conn.execute(
            """UPDATE paired_devices SET area_id=$2, assignment=$3, dashboard=NULL,
                   dashboard_revision=0, dashboard_streams=NULL, display_reads='{}', display_controls='{}'
               WHERE pairing_id=$1""", uid, new.area_id, assignment)
        await conn.execute("DELETE FROM display_management WHERE pairing_id=$1", uid)
        d = (await repo.audio_devices([uid]))[uid]
    # Invalidate any previously issued editor authority on a permissions change.
    await conn.execute(
        """UPDATE paired_devices SET setup_hash=NULL, editor_hash=NULL, editor_until=NULL,
                  editor_cameras='{}' WHERE pairing_id=$1""", uid)
    if new.area_id and (new.tiles != old.tiles or moved):
        if not saved and not _expansion(old, new):
            # Reductions must not promote a legacy room to cross-room reads.
            await conn.execute(
                """UPDATE paired_devices SET display_reads=$2, display_controls=$3 WHERE pairing_id=$1""",
                uid, list(new.tiles), [k for k, actions in new.tiles.items() if actions])
        else:
            document = _layout(saved, new.tiles)
            since = saved.stream_since if saved and not moved else {}
            streams = {key: since.get(key, d.dashboard_revision + 1)
                       for key in new.tiles if key.startswith("camera.")}
            # The dashboard owner confirmed new cameras in _check_publication.
            # No tablet editor session or tablet-staged grants are involved.
            await repo.publish_dashboard(d, new.area_id, document, None, [], streams)
    if moved or "alerts" not in new.grants:
        await conn.execute("DELETE FROM camera_policy_targets WHERE pairing_id=$1", uid)
    elif "alert_camera" not in new.grants:
        await conn.execute(
            """UPDATE camera_policy_targets SET preview_entity=NULL, preview_revision=NULL, preview_since=NULL
               WHERE pairing_id=$1 AND kind='room'""", uid)
    if moved or old.alerts != new.alerts:
        # Keep the dismissal watermark of every unchanged rule.
        keep = [] if moved else [a.source for a in new.alerts if a in old.alerts]
        await conn.execute("DELETE FROM display_alert_rules WHERE pairing_id=$1 AND NOT source=ANY($2::text[])",
                           uid, keep)
        await conn.executemany(
            """INSERT INTO display_alert_rules(pairing_id,assignment,source,kind,message,camera)
               VALUES ($1,$2,$3,$4,$5,$6)""",
            [(uid, d.assignment, a.source, a.kind, a.message, a.camera) for a in new.alerts if a.source not in keep])
    if (moved and new.manager) or (not moved and old.manager != new.manager):
        if not await repo.set_manager(uid, new.manager):
            raise ValueError("Choose an active phone with display management permission.")


async def _apply(conn, snapshot, uid, access):
    d = snapshot.active(uid)
    if access.display != d.display:
        raise ValueError("A pairing cannot change device type.")
    if access.role_id:
        role = snapshot.roles.get(access.role_id)
        if not role or role["display"] != d.display or set(role["grants"]) != set(access.grants):
            raise ValueError("Choose a matching role or use individual permissions.")
    if access.restricted(access.grants) != access:
        raise ValueError("Remove targets outside the selected permissions.")
    receive = "audio_receive" in access.grants
    targets = [] if d.display else access.audio_targets
    if (receive, targets, access.area_id) != (d.audio_receive, d.audio_targets, d.area_id):
        if not await DeviceRegistry(conn).set_audio(uid, receive, targets, None if d.display else access.area_id):
            raise ValueError("Choose active audio receivers.")
    if not d.display:
        await _phone(conn, d, access)
    await conn.execute("UPDATE paired_devices SET role_id=$2 WHERE pairing_id=$1", uid, access.role_id)
    if d.display:
        await _kiosk(conn, snapshot, d, access)


@router.put("/devices/{uid}")
async def update(uid: UUID, change: Change):
    if change.access.display:
        await _check_publication(uid, change)
    async with _edit(change.revision) as (conn, current):
        await _apply(conn, current, uid, change.access)
        return (await _snapshot(conn)).data


@router.post("/roles", status_code=201)
async def create_role(change: RoleChange):
    return await _save_role(change, None)


@router.put("/roles/{role_id}")
async def replace_role(role_id: UUID, change: RoleChange):
    return await _save_role(change, role_id)


async def _save_role(change: RoleChange, role_id: UUID | None):
    role = change.role
    async with _edit(change.revision) as (conn, current):
        if await conn.fetchval(
            "SELECT true FROM permission_roles WHERE lower(name)=lower($1) AND id IS DISTINCT FROM $2",
            role.name, role_id,
        ):
            raise HTTPException(409, "Choose a different role name.")
        if role_id is None:
            await conn.execute("INSERT INTO permission_roles(id,name,display,grants) VALUES ($1,$2,$3,$4)",
                               uuid4(), role.name, role.display, role.grants)
        else:
            previous = current.roles.get(role_id)
            if not previous or role.display != previous["display"]:
                raise ValueError("A saved role cannot change device type.")
            await conn.execute("UPDATE permission_roles SET name=$2, grants=$3 WHERE id=$1",
                               role_id, role.name, role.grants)
            if set(role.grants) != set(previous["grants"]):
                current.roles[role_id]["grants"] = role.grants
                for uid, access in current.access.items():
                    if access.role_id == role_id:
                        await _apply(conn, current, uid, access.restricted(role.grants))
        return (await _snapshot(conn)).data


@router.delete("/roles/{role_id}")
async def delete_role(role_id: UUID, change: Version):
    async with _edit(change.revision) as (conn, current):
        if role_id not in current.roles:
            raise HTTPException(404, "Role not found.")
        await conn.execute("DELETE FROM permission_roles WHERE id=$1", role_id)
        return (await _snapshot(conn)).data


@router.post("/devices/{uid}/revoke")
async def revoke(uid: UUID, change: Version):
    async with _edit(change.revision) as (conn, current):
        current.active(uid)
        await DeviceRegistry(conn).revoke(uid)
        return (await _snapshot(conn)).data


@router.post("/invite")
async def invite():
    invitation = await device_registry.invite()
    return {"code": invitation.token, "expires_at": invitation.expires_at}


@router.delete("/devices/{uid}/editor")
async def close_editor(uid: UUID, change: Version):
    async with _edit(change.revision) as (conn, current):
        if not current.active(uid).display:
            raise ValueError("Only kiosks have editor sessions.")
        await conn.execute(
            """UPDATE paired_devices SET setup_hash=NULL, editor_hash=NULL, editor_until=NULL,
                      editor_cameras='{}' WHERE pairing_id=$1""", uid)
        return (await _snapshot(conn)).data
