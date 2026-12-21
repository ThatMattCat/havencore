"""Autonomy engine REST + WS API."""
from __future__ import annotations

import asyncio
import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel, Field

from selene_agent.autonomy import db as autonomy_db
from selene_agent.autonomy import schedule as autonomy_schedule
from selene_agent.utils import logger as custom_logger, reminders
from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.origins import is_origin_allowed, is_same_host_origin

logger = custom_logger.get_logger('loki')


async def _dashboard_writes(req: Request):
    # The legacy dashboard and internal reminder tool share the trusted LAN.
    # A companion credential is never a substitute for their access boundary.
    if (req.method != "GET" and "name" not in req.path_params
            and req.headers.get("authorization", "").lower().startswith("bearer ")):
        raise HTTPException(403, "Use the paired route")


router = APIRouter(dependencies=[Depends(_dashboard_writes)])
ws_router = APIRouter()


# --- helpers --------------------------------------------------------------

def _engine(req: Request):
    engine = getattr(req.app.state, "autonomy_engine", None)
    if engine is None:
        raise HTTPException(status_code=503, detail="autonomy engine not initialized")
    return engine


def _private(cfg):
    return "pairing_id" in cfg or cfg.get("channel") == "paired"


def _serialize_item(r: Dict[str, Any]) -> Dict[str, Any]:
    return {
        **r,
        **({"name": "Private reminder", "config": {"channel": "paired"}}
           if _private(r.get("config") or {}) else {}),
        "next_fire_at": r["next_fire_at"].isoformat() if r.get("next_fire_at") else None,
        "last_fired_at": r["last_fired_at"].isoformat() if r.get("last_fired_at") else None,
        "created_at": r["created_at"].isoformat() if r.get("created_at") else None,
    }


# --- schemas --------------------------------------------------------------

class AgendaCreate(BaseModel):
    kind: str
    name: Optional[str] = None
    schedule_cron: Optional[str] = None
    trigger_spec: Optional[Dict[str, Any]] = None
    config: Dict[str, Any] = Field(default_factory=dict)
    autonomy_level: str = "notify"
    enabled: bool = True


class AgendaPatch(BaseModel):
    name: Optional[str] = None
    schedule_cron: Optional[str] = None
    trigger_spec: Optional[Dict[str, Any]] = None
    config: Optional[Dict[str, Any]] = None
    autonomy_level: Optional[str] = None
    enabled: Optional[bool] = None


# --- existing endpoints ---------------------------------------------------

@router.get("/autonomy/status")
async def status(req: Request):
    return await _engine(req).status()


@router.post("/autonomy/pause")
async def pause(req: Request):
    _engine(req).pause()
    return {"paused": True}


@router.post("/autonomy/resume")
async def resume(req: Request):
    _engine(req).resume()
    return {"paused": False}


@router.get("/autonomy/items")
async def items():
    rows = await autonomy_db.list_all_items()
    return {"items": [_serialize_item(r) for r in rows]}


@router.get("/autonomy/reminders")
async def reminder_tasks():
    return {"tasks": await reminders.dashboard()}


@router.post("/autonomy/reminders/{task_id}")
async def reminder_outcome(task_id: UUID, body: reminders.Outcome, req: Request):
    # Same trusted LAN dashboard boundary as the confirmation controls.
    # Device bearers belong exclusively on the recipient-scoped HTTPS route.
    origin = req.headers.get("origin")
    if "authorization" in req.headers or not origin or not (
        is_origin_allowed(origin) or is_same_host_origin(origin, req.headers.get("host"))
    ):
        raise HTTPException(403, "Dashboard origin required")
    result = await reminders.apply_outcome(task_id, body, recipient=None)
    if result is None:
        raise HTTPException(404, "Reminder unavailable")
    return result


@router.get("/autonomy/runs")
async def runs(
    limit: int = 50,
    include_messages: int = 0,
    kind: Optional[str] = None,
    status: Optional[str] = None,
    trigger_source: Optional[str] = None,
    offset: int = 0,
):
    # Hide high-cadence maintenance pings from the default view so a quick
    # glance at run history shows real autonomy activity. Pass kind=warmup to
    # inspect them explicitly (the dropdown filter exposes the option).
    exclude_kinds = ["warmup"] if not kind else None
    data = await autonomy_db.list_runs(
        limit=max(1, min(500, limit)),
        include_messages=bool(include_messages),
        kind=kind,
        status=status,
        trigger_source=trigger_source,
        exclude_kinds=exclude_kinds,
        offset=max(0, offset),
    )
    return {"runs": data, "limit": limit, "offset": offset}


@router.post("/autonomy/trigger/{agenda_item_id}")
async def trigger(
    agenda_item_id: str,
    req: Request,
    bypass_quiet: bool = Query(False),
):
    result = await _engine(req).trigger(agenda_item_id, bypass_quiet=bypass_quiet)
    if result.get("status") == "not_found":
        raise HTTPException(status_code=404, detail="agenda item not found")
    return result


# --- v3 CRUD --------------------------------------------------------------

def _validate_agenda(body: Dict[str, Any]) -> None:
    kind = body.get("kind")
    if kind not in (
        "briefing", "anomaly_sweep", "memory_review", "reminder",
        "watch", "watch_llm", "routine", "act",
    ):
        raise HTTPException(status_code=400, detail=f"unknown kind: {kind}")
    cron = body.get("schedule_cron")
    trigger_spec = body.get("trigger_spec")
    if not cron and not trigger_spec:
        raise HTTPException(status_code=400, detail="item requires schedule_cron or trigger_spec")
    if cron:
        try:
            autonomy_schedule.next_fire_at(cron, after=datetime.now(timezone.utc))
        except Exception as e:
            raise HTTPException(status_code=400, detail=f"invalid cron: {e}")
    if trigger_spec:
        src = (trigger_spec or {}).get("source")
        if src not in ("mqtt", "webhook"):
            raise HTTPException(status_code=400, detail="trigger_spec.source must be 'mqtt' or 'webhook'")
        match = (trigger_spec or {}).get("match") or {}
        if src == "mqtt" and not match.get("topic"):
            raise HTTPException(status_code=400, detail="mqtt trigger_spec requires match.topic")
        if src == "webhook" and not match.get("name"):
            raise HTTPException(status_code=400, detail="webhook trigger_spec requires match.name")


@router.post("/autonomy/items")
async def create_item(body: AgendaCreate, req: Request):
    if _private(body.config):
        from selene_agent.utils.device_registry import device_registry

        if body.kind != "reminder" or not any(
            str(d.pairing_id) == body.config.get("pairing_id") and d.reminders and not d.revoked_at
            for d in await device_registry.list_devices()
        ):
            raise HTTPException(400, "Reminder pairing unavailable")
        body.name = "Private reminder"
        body.config.update(channel="paired", personalize=False)
    body_dict = body.model_dump()
    _validate_agenda(body_dict)
    next_fire = None
    if body.schedule_cron:
        next_fire = autonomy_schedule.next_fire_at(
            body.schedule_cron, after=datetime.now(timezone.utc)
        )
    created = await autonomy_db.create_item(
        kind=body.kind,
        name=body.name,
        schedule_cron=body.schedule_cron,
        trigger_spec=body.trigger_spec,
        next_fire_at=next_fire,
        cfg=body.config,
        autonomy_level=body.autonomy_level,
        enabled=body.enabled,
        created_by="user",
    )
    if created is None:
        raise HTTPException(status_code=503, detail="database not ready")
    _engine(req).notify_agenda_changed()
    return {"item": _serialize_item(created)}


@router.patch("/autonomy/items/{item_id}")
async def patch_item(item_id: str, body: AgendaPatch, req: Request):
    # schedule_cron / trigger_spec are explicitly nullable: the edit form sends
    # null to clear the trigger the user switched away from. Combined with
    # exclude_unset, a null only arrives when the client meant it. Every other
    # field keeps "None means untouched".
    patch = {
        k: v
        for k, v in body.model_dump(exclude_unset=True).items()
        if v is not None or k in ("enabled", "schedule_cron", "trigger_spec")
    }
    if not patch:
        current = await autonomy_db.get_item(item_id)
        if current is None:
            raise HTTPException(status_code=404, detail="not found")
        return {"item": _serialize_item(current)}

    # Re-validate if shape-relevant fields changed.
    current = await autonomy_db.get_item(item_id)
    if current is None:
        raise HTTPException(status_code=404, detail="not found")
    if "config" in patch and (_private(current.get("config") or {}) or _private(patch["config"])):
        raise HTTPException(400, "Recreate private reminders to change delivery")
    effective = {**current, **patch}
    if "schedule_cron" in patch or "trigger_spec" in patch:
        _validate_agenda({
            "kind": effective.get("kind"),
            "schedule_cron": effective.get("schedule_cron"),
            "trigger_spec": effective.get("trigger_spec"),
        })
        if "schedule_cron" in patch:
            # Clearing the cron must clear next_fire_at too — the engine
            # dispatches on next_fire_at, so a stale one keeps firing.
            patch["next_fire_at"] = (
                autonomy_schedule.next_fire_at(
                    patch["schedule_cron"], after=datetime.now(timezone.utc)
                )
                if patch["schedule_cron"]
                else None
            )
    updated = await autonomy_db.update_item(item_id, patch)
    if updated is None:
        raise HTTPException(status_code=404, detail="not found")
    _engine(req).notify_agenda_changed()
    return {"item": _serialize_item(updated)}


@router.delete("/autonomy/items/{item_id}")
async def delete_item(item_id: str, req: Request):
    ok = await autonomy_db.delete_item(item_id)
    if not ok:
        raise HTTPException(status_code=404, detail="not found")
    _engine(req).notify_agenda_changed()
    return {"deleted": True}


# --- v4 act confirmation --------------------------------------------------

class ConfirmBody(BaseModel):
    approved: bool
    token: Optional[str] = None


@router.get("/autonomy/runs/awaiting")
async def runs_awaiting():
    # The token is never serialized (autonomy_db._row_to_run gates it behind
    # include_token, and this query doesn't even select the column).
    runs_ = await autonomy_db.list_awaiting_confirmation_runs()
    return {"runs": runs_}


@router.get("/autonomy/runs/{run_id}")
async def get_run(run_id: str, include_messages: int = 0):
    # include_token defaults to False — approvals must use the notification
    # deep-link's token (or come from an allowlisted browser origin), so no
    # read-only surface ever hands the token out.
    run = await autonomy_db.get_run(run_id, include_messages=bool(include_messages))
    if run is None:
        raise HTTPException(status_code=404, detail="run not found")
    return {"run": run}


@router.post("/autonomy/runs/{run_id}/confirm")
async def confirm_run(run_id: str, body: ConfirmBody, req: Request):
    """Approve or deny a parked act run.

    Two accepted proofs, no third: the confirmation token (from the
    notification deep-link, which the companion/Signal path always carries), or
    a browser ``Origin`` that is allowlisted *or equal to the request's own
    Host* (the dashboard's Approve button, which has no token to present
    because nothing publishes it any more — the same-host clause keeps it
    working behind a TLS/hostname front with no AGENT_CORS_ORIGINS entry,
    mirroring ``WebSocketOriginGuard``).

    Note the absent-Origin rule is the **inverse** of ``WebSocketOriginGuard``'s:
    there a missing Origin means "non-browser client" and is allowed, because
    the worst case is a satellite opening a socket. Here the worst case is a
    `curl` firing every actuator in an approved plan, so **no Origin means the
    token is mandatory**. This is a POST, and browsers send Origin on every
    non-GET request (including same-origin ones), so the dashboard always
    qualifies without a client-side change.

    Being authorized is not the same as being allowed: an approval that clears
    both proofs is still refused with **409** if the act tier is switched off or
    the engine is paused, and the run is finalized as an error rather than left
    parked.
    """
    origin = req.headers.get("origin")
    allow_tokenless = origin is not None and (
        is_origin_allowed(origin)
        or is_same_host_origin(origin, req.headers.get("host"))
    )
    result = await _engine(req).resume_confirmed_run(
        run_id,
        approved=body.approved,
        token=body.token,
        allow_tokenless=allow_tokenless,
    )
    status_val = result.get("status")
    if status_val == "not_found":
        raise HTTPException(status_code=404, detail="run not found")
    if status_val == "invalid_state":
        raise HTTPException(
            status_code=409,
            detail=f"run not awaiting confirmation (current: {result.get('current')})",
        )
    if status_val == "invalid_token":
        raise HTTPException(status_code=403, detail="invalid token")
    if status_val == "token_required":
        logger.warning(
            "[autonomy] token-less confirm rejected for run %s (origin=%r)",
            run_id,
            origin,
        )
        raise HTTPException(
            status_code=403,
            detail="confirmation token required (use the notification link)",
        )
    if status_val == "act_disabled":
        # 409, not 403: the caller proved who they are, and this is not
        # retryable — the engine already finalized the run as an error. Same
        # class as 'invalid_state' above (server state forbids the
        # transition), and it keeps 403 meaning "authorization failed".
        logger.warning(
            "[autonomy] approved confirm blocked for run %s: %s",
            run_id,
            result.get("reason"),
        )
        raise HTTPException(
            status_code=409,
            detail=f"act tier unavailable: {result.get('reason')} (run finalized as error)",
        )
    return result


# --- v3 webhook intake ----------------------------------------------------

@router.post("/autonomy/webhook/{name}")
async def webhook(name: str, req: Request):
    """Reactive webhook intake — matches body against any enabled items that
    target ``name``. ``name`` is the shared secret (home-lab trust model).
    """
    try:
        body = await req.json()
    except Exception:
        body = {}
    items = await autonomy_db.list_webhook_items(name)
    fired: List[Dict[str, Any]] = []
    engine = _engine(req)
    event = {"source": "webhook", "name": name, "payload": body if isinstance(body, dict) else {"value": body}}
    for item in items:
        result = await engine.trigger_event(item["id"], source="webhook", event=event)
        fired.append({"item_id": item["id"], "status": result.get("status")})
    return {"matched": len(items), "fired": fired}


# --- v3 reactive sources health ------------------------------------------

@router.get("/autonomy/events/summary")
async def events_summary(req: Request):
    engine = _engine(req)
    counts = await autonomy_db.count_runs_by_trigger_source_last(24)
    listener = getattr(engine, "_mqtt_listener", None)
    return {
        "runs_last_24h_by_source": counts,
        "mqtt": {
            "connected": bool(listener and listener.is_connected()),
            "subscribed_topics": listener.subscribed_topics() if listener else [],
        },
        "webhook": {
            "items": [
                {"id": i["id"], "name": (i.get("trigger_spec") or {}).get("match", {}).get("name")}
                for i in await autonomy_db.list_all_items()
                if (i.get("trigger_spec") or {}).get("source") == "webhook"
            ],
        },
        "deferred_runs_pending": await autonomy_db.count_deferred_runs(),
    }


# --- v3 live WS feed ------------------------------------------------------

@ws_router.websocket("/autonomy/runs")
async def ws_runs(ws: WebSocket):
    """Stream every newly-inserted autonomy run over WebSocket.

    Backed by a Postgres LISTEN on channel ``autonomy_runs_ch`` (a trigger on
    ``autonomy_runs`` emits the new row's id on each INSERT).
    """
    await ws.accept()
    queue: asyncio.Queue = asyncio.Queue(maxsize=256)

    def _notify(conn, pid, channel, payload):
        try:
            queue.put_nowait(payload)
        except asyncio.QueueFull:
            pass

    pool = conversation_db.pool
    if pool is None:
        await ws.send_text(json.dumps({"type": "error", "error": "db not ready"}))
        await ws.close()
        return

    listener_conn = await pool.acquire()
    try:
        await listener_conn.add_listener("autonomy_runs_ch", _notify)
        # Prime with the most recent 25 runs so fresh clients have context.
        # Drop warmup pings here too — same reason as /autonomy/runs above.
        recent = await autonomy_db.list_runs(
            limit=25, include_messages=False, exclude_kinds=["warmup"]
        )
        for r in reversed(recent):
            await ws.send_text(json.dumps({"type": "run", "run": r}))

        async def _pump_from_ws():
            # Drain client messages (ignored) so disconnects are noticed.
            while True:
                try:
                    await ws.receive_text()
                except WebSocketDisconnect:
                    raise
                except Exception:
                    raise

        pump_task = asyncio.create_task(_pump_from_ws())
        try:
            while True:
                get_task = asyncio.create_task(queue.get())
                done, pending = await asyncio.wait(
                    {get_task, pump_task},
                    return_when=asyncio.FIRST_COMPLETED,
                )
                if pump_task in done:
                    get_task.cancel()
                    break
                run_id = get_task.result()
                run = await autonomy_db.get_run(run_id, include_messages=False)
                if run is None:
                    continue
                # Skip warmup pings on the live feed for the same reason the
                # priming list excludes them — they'd dominate every client.
                if run.get("kind") == "warmup":
                    continue
                try:
                    await ws.send_text(json.dumps({"type": "run", "run": run}))
                except Exception:
                    break
        finally:
            pump_task.cancel()
    except WebSocketDisconnect:
        pass
    except Exception as e:
        logger.warning(f"[autonomy WS] error: {e}")
    finally:
        try:
            await listener_conn.remove_listener("autonomy_runs_ch", _notify)
        except Exception:
            pass
        await pool.release(listener_conn)
        try:
            await ws.close()
        except Exception:
            pass
