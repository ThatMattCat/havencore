"""Scoped memory reads and reviewed single-entry writes for paired phones."""
import asyncio
from contextlib import closing
import hashlib
import json
from typing import Literal
from uuid import UUID, uuid4

from fastapi import HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from qdrant_client import models as qm

from selene_agent.api import agent, memory
from selene_agent.autonomy import db
from selene_agent.utils import l4_context
from selene_agent.utils.device_registry import Device, device_registry

Tier = Literal["L2", "L3", "L4"]
_NO_STORE = {"Cache-Control": "no-store"}


class Body(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Browse(Body):
    section: Literal["L2", "L3", "L4", "proposals", "search", "activity"]
    cursor: UUID | None = None
    q: str = Field(default="", max_length=512)
    tiers: list[Tier] = Field(default_factory=list, max_length=3)


class Selected(Body):
    id: UUID
    revision: str = Field(pattern="^[a-f0-9]{64}$")


class Change(Body):
    action: Literal["add", "edit", "approve", "reject", "demote", "delete"]
    id: UUID
    revision: str | None = Field(default=None, pattern="^[a-f0-9]{64}$")
    text: str | None = Field(default=None, min_length=1, max_length=4000)
    importance: int | None = Field(default=None, strict=True, ge=1, le=5)


def _error(status=409):
    return HTTPException(status, "Memory request not completed", headers=_NO_STORE)


async def _parse(request, model):
    # Validate only after authentication. FastAPI validation errors can echo private input.
    try:
        return model.model_validate_json(await request.body())
    except ValidationError:
        raise _error(422) from None


async def _run(fn, *args):
    try:
        return await asyncio.to_thread(fn, *args)
    except HTTPException:
        raise
    except Exception:
        raise _error(502) from None


async def _check(device: Device, *, write=False):
    # Check again after slow embeddings / reads, including changes to the grant.
    row = await device_registry.memory_access(device.pairing_id)
    if row not in ("read", "manage") or (write and row != "manage"):
        raise _error(403)
    return row == "manage"


def _revision(point):
    # Retrieval counts and decay do not change the content someone reviewed.
    value = {k: v for k, v in point.payload.items()
             if k not in ("access_count", "last_accessed_at", "importance_effective")}
    return hashlib.sha256(json.dumps([str(point.id), value], sort_keys=True).encode()).hexdigest()


def _entry(point):
    p = point.payload
    return dict(id=str(point.id), revision=_revision(point), text=p["text"], tier=p["tier"],
                timestamp=p.get("timestamp"), importance=int(p.get("importance") or 0),
                pending=bool(p.get("pending_l4_approval")), rationale=p.get("proposal_rationale"),
                proposed_at=p.get("proposed_at"), score=getattr(point, "score", None),
                has_sources=bool(p.get("source_ids") or p.get("source_texts")))


def _match(key, value):
    return qm.FieldCondition(key=key, match=qm.MatchValue(value=value))


def _read(body: Browse):
    with closing(memory._qdrant_client()) as c:
        if body.section == "search":
            if not body.q or not body.tiers:
                raise _error(422)
            condition = qm.FieldCondition(key="tier", match=qm.MatchAny(any=body.tiers))
            rows = c.query_points(memory._collection(), query=memory._embed(body.q),
                                  query_filter=qm.Filter(must=[condition]), limit=25,
                                  with_payload=True).points
            return {"entries": [_entry(row) for row in rows]}
        tier = "L3" if body.section == "proposals" else body.section
        conditions = [_match("tier", tier)]
        if body.section in ("L4", "proposals"):
            conditions.append(_match("pending_l4_approval", body.section == "proposals"))
        rows, cursor = c.scroll(memory._collection(), scroll_filter=qm.Filter(must=conditions),
                                offset=str(body.cursor) if body.cursor else None,
                                limit=25, with_payload=True, with_vectors=False)
        return {"entries": [_entry(row) for row in rows], "next": cursor}


async def browse(request: Request, device: Device):
    body = await _parse(request, Browse)
    if body.section == "activity":
        try:
            runs = await db.list_runs(kind="memory_review", limit=20)
            page = {"entries": [], "phase": await agent.get_phase(),
                    "runs": [{k: row.get(k) for k in ("triggered_at", "status", "summary")}
                             for row in runs]}
        except Exception:
            raise _error(502) from None
    else:
        page = await _run(_read, body)
    try:
        page["stats"] = await memory.stats()
    except Exception:
        page["stats"] = None
    return {**page, "manage": await _check(device)}


def _get(c, entry_id):
    rows = c.retrieve(memory._collection(), ids=[str(entry_id)], with_payload=True)
    return rows[0] if rows else None


def _current(c, body):
    point = _get(c, body.id)
    if not point or _revision(point) != body.revision:
        raise _error()
    return point


def _sources(body):
    with closing(memory._qdrant_client()) as c:
        p = _current(c, body).payload
        if p["tier"] not in ("L3", "L4"):
            raise _error()
        archived = {str(v["id"]): v for v in p.get("source_texts") or []
                    if isinstance(v, dict) and v.get("id") and v.get("text")}
        ids = list(dict.fromkeys([*(p.get("source_ids") or []), *archived]))
        lookup = [key for key in ids if key not in archived]
        live = c.retrieve(memory._collection(), ids=lookup, with_payload=True) if lookup else []
        rows = {**archived, **{str(r.id): r.payload for r in live if r.payload.get("tier") == "L2"}}
        return {"id": str(body.id), "revision": body.revision, "missing": len(ids) - len(rows),
                "sources": [dict(text=rows[k]["text"], timestamp=rows[k].get("timestamp"),
                                 archived=k in archived) for k in ids if k in rows]}


async def sources(request: Request, device: Device):
    result = await _run(_sources, await _parse(request, Selected))
    await _check(device)
    return result


def _guard(point):
    # Match the reviewed content at write time too. Include a per-write marker
    # so competing phones cannot both win, even if an edit restores old text.
    p = point.payload
    conditions = [qm.HasIdCondition(has_id=[str(point.id)])]
    for key in ("tier", "text", "pending_l4_approval", "proposal_rationale", "proposed_at", "companion_revision"):
        if p.get(key) is None:
            conditions.append(qm.IsEmptyCondition(is_empty=qm.PayloadField(key=key)))
        else:
            conditions.append(_match(key, p[key]))
    if p.get("importance") is not None:
        value = p["importance"]
        conditions.append(qm.FieldCondition(key="importance", range=qm.Range(gte=value, lte=value)))
    return qm.Filter(must=conditions)


def _write(c, body, vector):
    collection = memory._collection()
    uid, action = str(body.id), body.action
    changes = {"companion_revision": str(uuid4())}
    if vector is not None:
        # Require the conditional upsert contract tested with this client.
        # Older servers can silently ignore unknown write options.
        version = tuple(int(i) for i in c.info().version.split(".")[:3])
        if version < (1, 17, 1):
            raise _error(503)
    if action == "add":
        if _get(c, uid):
            raise _error()
        payload = dict(tier="L4", source="user_direct", tags=[], timestamp=memory._now_iso(),
                       source_ids=[], pending_l4_approval=False, access_count=0)
        guard = None
    else:
        point = _current(c, body)
        payload = point.payload
        guard = _guard(point)
        tier = payload["tier"]
        pending = bool(payload.get("pending_l4_approval"))
        allowed = {
            ("L2", False): ("delete",),
            ("L3", False): ("delete",),
            ("L3", True): ("approve", "reject"),
            ("L4", False): ("edit", "demote"),
        }
        if action not in allowed.get((tier, pending), ()):
            raise _error()

    if action == "delete":
        c.delete(collection, points_selector=guard, wait=True)
        if _get(c, uid) is not None:
            raise _error()
        return {"action": action, "id": uid, "deleted": True}
    if vector is not None:
        changes.update(text=body.text, importance=body.importance,
                       importance_effective=float(body.importance))
        c.upsert(collection, points=[qm.PointStruct(id=uid, vector=vector, payload={**payload, **changes})],
                 update_filter=guard, wait=True,
                 update_mode=qm.UpdateMode.INSERT_ONLY if action == "add" else qm.UpdateMode.UPDATE_ONLY)
    else:
        changes.update(tier="L4" if action == "approve" else "L3", pending_l4_approval=False)
        c.set_payload(collection, payload=changes, points=guard, wait=True)
    after = _get(c, uid)
    if not after or any(after.payload.get(k) != v for k, v in changes.items()):
        raise _error()
    return {"action": action, "id": uid, "entry": _entry(after)}


def _apply(body, vector):
    with closing(memory._qdrant_client()) as c:
        try:
            return _write(c, body, vector)
        finally:
            # A timeout or a failed readback can still follow a committed write.
            if body.action != "delete":
                l4_context.invalidate_cache()


async def change(request: Request, device: Device):
    if device.memory_access != "manage":
        raise _error(403)
    body = await _parse(request, Change)
    edit = body.action in ("add", "edit")
    if ((body.action == "add") != (body.revision is None)
            or edit != (body.text is not None) or edit != (body.importance is not None)):
        raise _error(422)
    vector = await _run(memory._embed, body.text) if edit else None
    if edit and not vector:
        raise _error(502)
    await _check(device, write=True)
    result = await _run(_apply, body, vector)
    await _check(device, write=True)
    return result


def _count():
    with closing(memory._qdrant_client()) as c:
        flt = qm.Filter(must=[_match("tier", "L3"), _match("pending_l4_approval", True)])
        return c.count(memory._collection(), count_filter=flt, exact=True).count


async def count(device: Device):
    # Home needs a badge only. Fetch the actual entries when Memory is open.
    pending = await _run(_count)
    await _check(device)
    return {"pending": pending}
