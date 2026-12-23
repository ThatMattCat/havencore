"""HTTPS-only companion enrollment and self-identification."""
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel, ConfigDict, Field

from selene_agent.api import (
    automation_decisions,
    automations,
    autonomy,
    camera_rules,
    camera_visits,
    companion_memory,
    display_alerts,
    display_conversation,
    display_streams,
    displays,
    face,
    face_gallery,
    face_review,
    operations,
    phone_setup,
    review_groups,
    room_audio,
    rooms,
    speakers,
    visit_analysis,
    visit_history,
    visitors,
)
from selene_agent.utils import camera_alerts, reminders
from selene_agent.utils.device_registry import SPEAKER_ENTITY, Device, device_registry

router = APIRouter(prefix="/companion/pairing")
_bearer = HTTPBearer(auto_error=False)
_no_store = {"Cache-Control": "no-store"}


def _unauthorized():
    return HTTPException(
        401, "Invalid or missing credential",
        headers={**_no_store, "WWW-Authenticate": "Bearer"},
    )


async def _secret(
    request: Request,
    response: Response,
    auth: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)],
) -> str:
    # Only the ASGI server knows which forwarding proxies are trusted.
    if request.scope["scheme"] != "https":
        raise HTTPException(403, "HTTPS required", headers=_no_store)
    if not auth or len(request.headers.getlist("authorization")) != 1:
        raise _unauthorized()
    response.headers.update(_no_store)
    return auth.credentials


Secret = Annotated[str, Depends(_secret)]


class Enrollment(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    display: bool = Field(default=False, strict=True)
    reminders: bool = Field(default=False, strict=True)
    label: str = Field(min_length=1, max_length=120, pattern=r"^[^\x00-\x1f\x7f]+$")


def _identity(device: Device):
    scopes = ["identity"]
    if device.display:
        scopes.append("display")
    if device.reminders:
        scopes.append("reminders")
    if device.memory_access in ("read", "manage"):
        scopes.append("memory_read")
    if device.memory_access == "manage":
        scopes.append("memory_manage")
    if device.operations_read:
        scopes.append("operations_read")
    if device.cameras:
        scopes.append("camera_read")
    if device.people_access in ("read", "review"):
        scopes.append("people_read")
    if device.people_access == "review":
        scopes.append("people_review")
    scopes.extend(device.automation_scopes)
    if device.speakers:
        scopes.append("speakers")
    if device.home_entities is not None:
        scopes.append("home_read")
    if device.home_entities:
        scopes.append("home_control")
    return {
        "pairing_id": device.pairing_id,
        "label": device.label,
        "paired_at": device.paired_at,
        "scopes": scopes,
    }


@router.post("/enroll", status_code=201)
async def enroll(body: Enrollment, invitation: Secret):
    if body.display and body.reminders:
        raise HTTPException(422, "Displays cannot receive personal reminders", headers=_no_store)
    pairing = await device_registry.claim(invitation, body.label, reminders=body.reminders, display=body.display)
    if pairing is None:
        raise _unauthorized()
    return {**_identity(pairing.device), "credential": pairing.credential}


async def authenticated_device(credential: Secret) -> Device:
    device = await device_registry.authenticate(credential)
    if device is None:
        raise _unauthorized()
    return device


@router.get("/me")
async def me(device: Annotated[Device, Depends(authenticated_device)]):
    return _identity(device)


async def operations_reader(device: Annotated[Device, Depends(authenticated_device)]) -> Device:
    if not device.operations_read:
        raise HTTPException(403, "Operations access required", headers=_no_store)
    return device


OperationsReader = Annotated[Device, Depends(operations_reader)]


@router.get("/operations/provider")
async def active_provider(request: Request, device: OperationsReader):
    return await operations.provider(request.app.state)


@router.get("/operations/metrics")
async def performance(credential: Secret, device: OperationsReader):
    result = await operations.performance()
    # Aggregating a busy household can take time. Check again before disclosure.
    await operations_reader(await authenticated_device(credential))
    return result


async def reminder_device(device: Annotated[Device, Depends(authenticated_device)]) -> UUID:
    if not device.reminders:
        raise HTTPException(403, "Reminder scope required", headers=_no_store)
    return device.pairing_id


Recipient = Annotated[UUID, Depends(reminder_device)]


class Pickup(BaseModel):
    model_config = ConfigDict(extra="forbid")
    endpoint: str | None = Field(max_length=2048)


@router.post("/reminders")
async def pickup(body: Pickup, recipient: Recipient, snapshot: bool = False):
    return await reminders.pickup(recipient, body.endpoint, snapshot=snapshot)


@router.post("/reminders/{task_id}")
async def outcome(task_id: UUID, body: reminders.Outcome, recipient: Recipient):
    result = await reminders.apply_outcome(task_id, body, recipient=recipient)
    if result is None:
        raise HTTPException(404, "Reminder unavailable", headers=_no_store)
    return result


@router.delete("/reminders/{delivery_id}", status_code=204)
async def acknowledge(delivery_id: UUID, recipient: Recipient):
    await reminders.acknowledge(recipient, delivery_id)


async def home_device(device: Annotated[Device, Depends(authenticated_device)]) -> Device:
    if device.home_entities is None:
        raise HTTPException(403, "Room access required", headers=_no_store)
    return device


@router.get("/home")
async def home(device: Annotated[Device, Depends(home_device)]):
    return await rooms.inventory(device)


@router.post("/home")
async def control(body: rooms.Command, device: Annotated[Device, Depends(home_device)]):
    return await rooms.change(device, body)


async def speaker_device(device: Annotated[Device, Depends(authenticated_device)]) -> Device:
    if not device.speakers:
        raise HTTPException(403, "Speaker access required", headers=_no_store)
    return device


Listener = Annotated[Device, Depends(speaker_device)]


@router.get("/speakers")
async def outputs(device: Listener):
    return await speakers.inventory(device)


@router.post("/speakers/wake")
async def wake_speaker(device: Listener, entity_id: Annotated[str, Query(pattern=SPEAKER_ENTITY)],
                       revision: UUID):
    return await speakers.wake(device, entity_id, revision)


@router.post("/speakers/{play_id}")
async def play(play_id: UUID, request: Request, device: Listener,
               entity_id: Annotated[str, Query(pattern=SPEAKER_ENTITY)], revision: UUID,
               volume: Annotated[int, Query(ge=1, le=100)]):
    return await speakers.play(device, play_id, entity_id, revision, volume, request)


@router.get("/speakers/{play_id}")
async def playback(play_id: UUID, device: Listener):
    return await speakers.status(device, play_id)


@router.post("/speakers/{play_id}/stop")
async def stop(play_id: UUID, device: Listener):
    return await speakers.status(device, play_id, stop=True)


@router.api_route("/audio/{key}", methods=["GET", "HEAD"])
async def audio(key: str, request: Request):
    return await speakers.audio(key, request)


async def memory_reader(device: Annotated[Device, Depends(authenticated_device)]) -> Device:
    if device.memory_access not in ("read", "manage"):
        raise HTTPException(403, "Memory access required", headers=_no_store)
    return device


Reader = Annotated[Device, Depends(memory_reader)]


@router.post("/memory")
async def browse_memory(request: Request, device: Reader):
    return await companion_memory.browse(request, device)


@router.post("/memory/sources")
async def memory_sources(request: Request, device: Reader):
    return await companion_memory.sources(request, device)


@router.post("/memory/change")
async def change_memory(request: Request, device: Reader):
    return await companion_memory.change(request, device)


@router.get("/memory/count")
async def memory_count(device: Reader):
    return await companion_memory.count(device)


@router.get("/reminders")
async def reminder_history(recipient: Recipient):
    return {"tasks": await reminders.history(recipient)}


async def automation_reader(device: Annotated[Device, Depends(authenticated_device)]) -> Device:
    automations.require(device, "read")
    return device


AutomationReader = Annotated[Device, Depends(automation_reader)]


@router.get("/automations")
async def automation_overview(request: Request, device: AutomationReader):
    return await automations.overview(autonomy._engine(request), device)


@router.get("/automations/runs")
async def automation_runs(device: AutomationReader, kind: str | None = None,
                          status: str | None = None, source: str | None = None):
    page = await autonomy.runs(kind=kind, status=status, trigger_source=source)
    return {"runs": [automations.trace(row) for row in page["runs"]]}


@router.post("/automations/forecast")
async def automation_forecast(body: automations.Forecast, device: AutomationReader):
    automations.require(device, "manage")
    return {"next_fire_at": automations.forecast(body.cron)}


@router.post("/automations/change")
async def automation_change(body: automations.Change, request: Request, device: AutomationReader):
    return await automations.change_schedule(autonomy._engine(request), device, body)


@router.post("/automations/runs/{run_id}/review")
async def automation_review(run_id: UUID, request: Request, device: AutomationReader):
    return await automation_decisions.review(autonomy._engine(request), device, run_id)


@router.post("/automations/runs/{run_id}/decide")
async def automation_decide(run_id: UUID, body: automation_decisions.Decision,
                            request: Request, device: AutomationReader):
    return await automation_decisions.decide(autonomy._engine(request), device, run_id, body)


Paired = Annotated[Device, Depends(authenticated_device)]


@router.get("/display/{assignment}/alerts")
async def alerts(assignment: UUID, device: Paired, credential: Secret):
    return await display_alerts.feed(device, credential, assignment)


@router.post("/display/{assignment}/alerts/{event_id}/dismiss")
async def dismiss_alert(assignment: UUID, event_id: UUID, device: Paired, credential: Secret):
    return await display_alerts.dismiss(device, credential, assignment, event_id)


@router.get("/display/{assignment}/alerts/{event_id}/frame")
async def alert_frame(assignment: UUID, event_id: UUID, device: Paired, credential: Secret):
    return await display_alerts.frame(device, credential, assignment, event_id)


@router.get("/display")
async def dashboard(device: Paired, credential: Secret):
    return await displays.dashboard(device, credential)


@router.post("/display/conversation")
async def display_chat(body: display_conversation.Conversation, request: Request, device: Paired, credential: Secret):
    if "x-havencore-dashboard" in request.headers or "x-display-editor" in request.headers:
        displays._deny()
    return await display_conversation.converse(request.app.state, device, credential, body)


@router.post("/display")
async def adjust_display(body: displays.Adjustment, device: Paired, credential: Secret):
    return await displays.adjust(device, credential, body)


async def rules_phone(request: Request, response: Response, device: Paired):
    if device.display or "x-havencore-dashboard" in request.headers:
        camera_visits.deny(403)
    response.headers.update(_no_store)
    return device.pairing_id


RulesPhone = Annotated[UUID, Depends(rules_phone)]


@router.get("/camera-rules/access")
async def rules_access(uid: RulesPhone):
    return await camera_rules.access(uid)


@router.get("/camera-rules")
async def rules_settings(target: Annotated[camera_visits.wire.Target, Query()], uid: RulesPhone):
    return await camera_rules.policy(target.camera, uid)


@router.post("/camera-rules")
async def rules_change(request: Request, uid: RulesPhone):
    item = await camera_rules.read_change(request)
    return await camera_rules.policy(item.camera, uid, item)


@router.post("/camera-alerts", status_code=204)
async def camera_hint_endpoint(body: Pickup, uid: RulesPhone):
    if not await camera_alerts.set_endpoint(uid, body.endpoint):
        camera_visits.deny(403)


async def alert_room(request: Request, assignment: UUID, device: Paired):
    if "x-havencore-dashboard" in request.headers or not device.display:
        camera_visits.deny(403)
    if device.assignment != assignment:
        camera_visits.deny(409)
    return device.pairing_id


AlertRoom = Annotated[UUID, Depends(alert_room)]


async def active_inbox(request: Request):
    engine = getattr(request.app.state, "autonomy_engine", None)
    if not engine or engine.is_paused():
        camera_visits.deny(503)
    return engine


@router.get("/camera-alerts")
async def camera_inbox(request: Request, uid: RulesPhone):
    return await camera_alerts.pickup(await active_inbox(request), uid)


@router.delete("/camera-alerts/{delivery_id}", status_code=204)
async def camera_receipt(request: Request, delivery_id: UUID, uid: RulesPhone):
    engine = getattr(request.app.state, "autonomy_engine", None)
    await camera_alerts.pickup(engine, uid, receipt=delivery_id)


@router.get("/display/{assignment}/camera-alerts")
async def public_camera_inbox(request: Request, assignment: UUID, uid: AlertRoom):
    return await camera_alerts.pickup(await active_inbox(request), uid, assignment)


@router.get("/display/{assignment}/camera-alerts/{delivery_id}/frame")
async def public_camera_frame(request: Request, assignment: UUID, delivery_id: UUID, uid: AlertRoom):
    async def authorized():
        engine = await active_inbox(request)
        entity = await camera_alerts.preview_entity(engine, uid, assignment, delivery_id)
        if not entity:
            camera_visits.deny(410)
        return entity

    entity = await authorized()
    response = await visitors._download(await visitors._camera_url(entity), camera=True)
    if await authorized() != entity:
        camera_visits.deny(410)
    return response


@router.delete("/display/{assignment}/camera-alerts/{delivery_id}", status_code=204)
async def dismiss_public_camera_alert(request: Request, assignment: UUID, delivery_id: UUID, uid: AlertRoom):
    engine = getattr(request.app.state, "autonomy_engine", None)
    await camera_alerts.pickup(engine, uid, assignment, delivery_id)


async def camera_editor(request: Request, device: Paired, credential: Secret):
    if "x-havencore-dashboard" in request.headers or device.display or not device.config_cameras:
        camera_visits.deny(403)

    async def check():
        current = await authenticated_device(credential)
        if (current.display or current.pairing_id != device.pairing_id
                or current.config_cameras != device.config_cameras):
            camera_visits.deny(403)

    return phone_setup.Editor(device.pairing_id, device.config_cameras, check)


router.include_router(phone_setup.routes(camera_editor))


async def visit_reader(device: Paired, credential: Secret):
    access = camera_visits.phone_access(device)

    async def check():
        current = await authenticated_device(credential)
        if current.pairing_id != device.pairing_id or camera_visits.phone_access(current) != access:
            camera_visits.deny(403)

    return camera_visits.Reader(access, check, device=device)


router.include_router(camera_visits.routes("/visits", visit_reader))


@router.get("/visits/{visit_id}/analysis", response_model_exclude_none=True)
async def analyze_visit(
    request: Request, response: Response, visit_id: UUID,
    target: Annotated[camera_visits.wire.Target, Query()],
    reader: Annotated[camera_visits.Reader, Depends(visit_reader)],
) -> visit_analysis.Analysis:
    if "x-havencore-dashboard" in request.headers:
        camera_visits.deny(403)
    response.headers.update(camera_visits._HEADERS)
    return await visit_analysis.read(request.app.state.visit_analysis, reader, target.camera, visit_id)


@router.post("/visits/ask", response_model_exclude_none=True)
async def ask_history(
    request: Request, reader: Annotated[camera_visits.Reader, Depends(visit_reader)], response: Response,
) -> visit_history.Answer:
    response.headers.update(camera_visits._HEADERS)
    return await visit_history.ask(request, reader)


@router.get("/cameras")
async def camera_inventory(device: Paired):
    return await visitors.inventory(device)


@router.get("/cameras/{entity}/snapshot")
async def camera_snapshot(entity: str, device: Paired):
    return await visitors.snapshot(device, entity)


async def people_reader(device: Paired) -> Device:
    if device.display or device.people_access not in ("read", "review"):
        raise HTTPException(403, "Household history access required", headers=_no_store)
    return device


PeopleReader = Annotated[Device, Depends(people_reader)]


@router.get("/people")
async def directory(device: PeopleReader):
    return await visitors.directory()


@router.get("/people/{person_id}")
async def profile(person_id: UUID, device: PeopleReader):
    return await visitors.profile(person_id)


@router.get("/people/{person_id}/gallery/v1")
async def read_gallery(person_id: UUID, device: PeopleReader):
    return await face_gallery.forward(face.FACE_REC_API_BASE, person_id, device=device)


@router.post("/people/{person_id}/gallery/v1")
async def change_gallery(person_id: UUID, body: face_gallery.Change, device: PeopleReader):
    return await face_gallery.forward(face.FACE_REC_API_BASE, person_id, body, device=device)


@router.get("/people/{person_id}/images/{image_id}")
async def gallery_photo(person_id: UUID, image_id: UUID, device: PeopleReader):
    return await visitors.photo(device, person_id, image_id)


@router.get("/detections")
async def timeline(device: PeopleReader, filters: Annotated[visitors.Filters, Query()]):
    return await visitors.timeline(device, filters)


@router.get("/detections/{event}/snapshot")
async def detection_snapshot(event: UUID, device: PeopleReader):
    return await visitors.history_image(device, event)


@router.post("/detections/{event}/review")
async def review_detection(event: UUID, device: PeopleReader, review: visitors.Review):
    return await visitors.review_unknown(device, event, review)


@router.get("/detections/{event}/related/v1")
async def related_appearances(event: UUID, device: PeopleReader, group_revision: str = Query(pattern="^[a-f0-9]{64}$")):
    return await review_groups.related(face.FACE_REC_API_BASE, event, group_revision=group_revision, device=device)


@router.post("/detections/{event}/related/v1")
async def review_appearances(event: UUID, device: PeopleReader, body: review_groups.Batch):
    return await review_groups.related(face.FACE_REC_API_BASE, event, body=body, device=device)


@router.post("/detections/cleanup/v1")
async def preview_cleanup(body: review_groups.Scope, device: PeopleReader):
    return await review_groups.cleanup(face.FACE_REC_API_BASE, body, device=device)


@router.get("/detections/{event}/review/v2")
async def preview_detection_review(event: UUID, device: PeopleReader):
    return await face_review.forward(face.FACE_REC_API_BASE, event, device=device)


@router.post("/detections/{event}/review/v2")
async def apply_detection_review(event: UUID, device: PeopleReader, body: face_review.Action):
    return await face_review.forward(face.FACE_REC_API_BASE, event, body, device=device)


@router.get("/receivers")
async def audio_outputs(device: Paired):
    return await room_audio.outputs(device)


@router.post("/receivers/receive")
async def audio_receive(device: Paired, body: room_audio.Beat):
    return await room_audio.heartbeat(device, body)


@router.post("/receivers/{play_id}/fetch")
async def audio_fetch(device: Paired, play_id: UUID, session: UUID):
    return await room_audio.fetch(device, session, play_id)


@router.post("/receivers/{play_id}")
async def audio_send(device: Paired, play_id: UUID, request: Request,
                     target: Annotated[list[UUID], Query()], revision: Annotated[list[UUID], Query()],
                     volume: Annotated[int, Query(ge=1, le=100)], household: Annotated[bool, Query()]):
    if not household:
        raise HTTPException(422, "Only reviewed household audio can be shared", headers=_no_store)
    return await room_audio.send(device, play_id, target, revision, volume, request)


@router.get("/receivers/{play_id}")
async def audio_status(device: Paired, play_id: UUID):
    return await room_audio.status(device, play_id)


@router.post("/receivers/{play_id}/stop")
async def audio_stop(device: Paired, play_id: UUID):
    return await room_audio.status(device, play_id, stop=True)


@router.post("/display/report")
async def report_display(body: displays.DisplayReport, device: Paired):
    return await displays.report(device, body)


@router.get("/displays")
async def managed_displays(device: Paired):
    return await displays.managed(device)


@router.post("/displays/{target}", status_code=202)
async def configure_display(target: UUID, body: displays.DisplayEdit, device: Paired):
    await displays.configure(device, target, body)


@router.post("/display/editor")
async def open_editor(device: Paired, request: Request):
    result = await device_registry.open_editor(device.pairing_id, request.headers.get("x-setup-code"))
    if not result:
        raise HTTPException(403, "Editor access denied", headers=_no_store)
    return result


@router.delete("/display/editor", status_code=204)
async def close_editor(device: Paired, request: Request):
    token = request.headers.get("x-display-editor")
    if not device.display or not token:
        raise HTTPException(403, "Editor access denied", headers=_no_store)
    await device_registry.close_editor(device.pairing_id, token)


class CatalogSearch(BaseModel):
    cameras_only: bool = Field(default=False, strict=True)
    search: str = Field(default="", max_length=120)


@router.post("/display/catalog")
async def display_catalog(device: Paired, request: Request, body: CatalogSearch):
    token = request.headers.get("x-display-editor", "")

    async def check():
        if not await device_registry.editor_active(device.pairing_id, token):
            raise HTTPException(403, "Editor access denied", headers=_no_store)

    await check()
    if body.cameras_only:
        result = await displays.catalog(body.search, kind="cameras")
    else:
        result = await displays.catalog(body.search)
    await check()
    return result


@router.post("/display/dashboard")
async def publish_dashboard(body: displays.Publication, device: Paired, request: Request):
    return await displays.publish(device, body, request.headers.get("x-display-editor", ""))


@router.post("/display/cameras/select")
async def select_camera(body: display_streams.Selection, device: Paired, request: Request):
    return await display_streams.select(device, request.headers.get("x-display-editor", ""), body)


@router.post("/display/streams")
async def start_stream(body: display_streams.Playback, device: Paired, credential: Secret):
    return await display_streams.start(device, credential, body)


@router.delete("/display/streams/{stream_id}", status_code=204)
async def stop_stream(stream_id: UUID, device: Paired):
    display_streams.stop(device, stream_id)


@router.get("/display/streams/{stream_id}/{resource}")
async def stream_resource(stream_id: UUID, resource: str, device: Paired, credential: Secret):
    return await display_streams.fetch(device, credential, stream_id, resource)
