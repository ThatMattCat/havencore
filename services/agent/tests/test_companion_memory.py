"""No household data: isolated pairing schema and in-memory Qdrant."""
import asyncio
from argparse import Namespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from qdrant_client import QdrantClient, models as qm

from selene_agent.api import companion_memory as api, memory
from selene_agent.devices import run
from selene_agent.utils import l4_context
from selene_agent.utils.device_registry import device_registry
from tests.test_device_registry import pool  # noqa: F401
from tests.test_pairing import client, ME  # noqa: F401
from tests.test_rooms import pair

PATH = "/api/companion/pairing/memory"
COLLECTION = "synthetic"
A, B, C, D, E = [str(uuid4()) for _ in range(5)]


async def grant(uid, access):
    return await run(Namespace(command="memory", pairing_id=uid, access=access))


def embed(text):
    return [0., 1.] if "blue" in text else [1., 0.]


@pytest.fixture
def store(monkeypatch):
    local = QdrantClient(":memory:")
    local.create_collection(COLLECTION, vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
    monkeypatch.setattr(memory, "_qdrant_client", lambda: local)
    monkeypatch.setattr(memory, "_collection", lambda: COLLECTION)
    monkeypatch.setattr(memory, "_embed", embed)
    monkeypatch.setattr(l4_context, "_render", AsyncMock(return_value="synthetic tokens"))
    l4_context.invalidate_cache()
    close = local.close
    try:
        monkeypatch.setattr(local, "close", lambda: None)
        def row(uid, tier, text, **other):
            payload = dict(text=text, tier=tier, importance=3, pending_l4_approval=False, tags=["tag"])
            return qm.PointStruct(id=uid, vector=embed(text), payload={**payload, **other})
        local.upsert(COLLECTION, [
            row(A, "L2", "live episode"), row(B, "L3", "summary", source_ids=[A, C, D],
                source_texts=[dict(id=C, text="archived episode")], pending_l4_approval=True,
                proposal_rationale="reason", internal="hidden"),
            row(E, "L4", "red"),
        ])
        yield local
    finally:
        close()
        l4_context.invalidate_cache()


@pytest.fixture
async def phone(client, store):
    uid, auth = await pair(client)
    assert await grant(uid, "manage") == 0
    return uid, auth


async def browse(client, auth, section, **extra):
    response = await client.post(PATH, headers=auth, json=dict(section=section, **extra))
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    return response.json()


def selected(row):
    return dict(id=row["id"], revision=row["revision"])


async def update(client, auth, row, action, status=200, **extra):
    response = await client.post(PATH + "/change", headers=auth, json=dict(action=action, **row, **extra))
    assert response.status_code == status, response.text
    return response.json()


async def test_owner_grants_and_redaction(client, store, monkeypatch):
    uid, auth = await pair(client)
    _, tablet = await pair(client)
    assert (await client.get(PATH + "/count", headers=tablet)).status_code == 403
    for path in (PATH, PATH + "/change", PATH + "/sources"):
        assert (await client.post(path)).status_code == 401
        assert (await client.post("http://agent" + path, headers=auth)).status_code == 403
        assert (await client.post(path, headers=tablet)).status_code == 403
    assert await grant(uid, "read") == 0
    assert not (await browse(client, auth, "L2"))["manage"]
    assert (await client.get(ME, headers=auth)).json()["scopes"][-1:] == ["memory_read"]
    await update(client, auth, {"id": E}, "delete", 403)
    await grant(uid, "manage")
    assert (await client.get(ME, headers=auth)).json()["scopes"][-2:] == ["memory_read", "memory_manage"]
    error = await update(client, auth, {"id": E}, "edit", 422, text="private", importance=6)
    assert "private" not in str(error)
    for args in (dict(q=" ", tiers=["L2"]), dict(q="private", tiers=["L1"]), dict(q="private")):
        r = await client.post(PATH, headers=auth, json=dict(section="search", **args))
        assert r.status_code == 422 and "private" not in r.text
    monkeypatch.setattr(memory, "_embed", lambda _: 1 / 0)
    r = await client.post(PATH, headers=auth, json=dict(section="search", q="private", tiers=["L2"]))
    assert r.status_code == 502 and "private" not in r.text and "division" not in r.text
    await grant(uid, "off")
    assert (await client.post(PATH, headers=auth)).status_code == 403
    assert await device_registry.revoke(uid)
    assert (await client.post(PATH, headers=auth)).status_code == 401
    assert await grant(uid, "read") == 1


async def test_proposal_sources_and_decision(client, phone, store):
    _, auth = phone
    page = await browse(client, auth, "proposals")
    assert (await client.get(PATH + "/count", headers=auth)).json() == {"pending": 1}
    assert page["stats"] == dict(l2_count=1, l3_count=1, l4_count=1, pending_proposals=1, l4_est_tokens=4)
    proposal, = page["entries"]
    assert proposal["rationale"] == "reason" and "hidden" not in str(proposal)
    ref = selected(proposal)
    sources = (await client.post(PATH + "/sources", headers=auth, json=ref)).json()
    assert sources["missing"] == 1
    assert [(s["text"], s["archived"]) for s in sources["sources"]] == [
        ("live episode", False), ("archived episode", True)]
    await update(client, auth, ref, "delete", 409)
    promoted = (await update(client, auth, ref, "approve"))["entry"]
    assert promoted["tier"] == "L4" and not promoted["pending"] and promoted["has_sources"]
    assert not (await browse(client, auth, "proposals"))["entries"]
    await update(client, auth, ref, "reject", 409)
    assert (await client.post(PATH + "/sources", headers=auth, json=ref)).status_code == 409
    await update(client, auth, selected(promoted), "delete", 409)
    demoted = (await update(client, auth, selected(promoted), "demote"))["entry"]
    assert demoted["tier"] == "L3" and not demoted["pending"]
    await update(client, auth, selected(demoted), "delete")
    assert not (await browse(client, auth, "L3"))["entries"]
    episode, = (await browse(client, auth, "L2"))["entries"]
    await update(client, auth, selected(episode), "delete")
    assert (await browse(client, auth, "L2"))["stats"]["l2_count"] == 0


async def test_reject_retains_summary(client, phone):
    _, auth = phone
    proposal, = (await browse(client, auth, "proposals"))["entries"]
    ref = selected(proposal)
    await update(client, auth, ref, "reject")
    await update(client, auth, ref, "approve", 409)
    assert not (await browse(client, auth, "L3"))["entries"][0]["pending"]
    assert (await browse(client, auth, "L4"))["stats"]["l4_count"] == 1


async def test_add_edit_reembeds_preserves_tags_and_no_duplicate(client, phone, store):
    _, auth = phone
    entry, = (await browse(client, auth, "L4"))["entries"]
    await update(client, auth, {"id": C}, "add", 422, text=" ", importance=2)
    new = dict(id=C, text="orange", importance=2)
    await update(client, auth, new, "add")
    assert l4_context._cache_value is None
    await update(client, auth, new, "add", 409)
    await update(client, auth, selected(entry), "edit", text=" blue ", importance=4)
    results = await browse(client, auth, "search", tiers=["L4"], q="blue")
    assert len(results["entries"]) == 2
    top = results["entries"][0]
    assert top["score"] == 1 and top["id"] == E and top["text"] == "blue"
    p = store.retrieve(COLLECTION, [E])[0].payload
    assert p["tags"] == ["tag"] and p["importance_effective"] == 4
    await update(client, auth, selected(entry), "edit", 409, text="late", importance=3)


async def test_external_change_and_revision_guard(client, phone, store, monkeypatch):
    _, auth = phone
    proposal, = (await browse(client, auth, "proposals"))["entries"]
    store.set_payload(COLLECTION, {"proposal_rationale": "new reason"}, [B])
    await update(client, auth, selected(proposal), "approve", 409)
    entry, = (await browse(client, auth, "L4"))["entries"]
    write = store.upsert
    def race(*args, **kwargs):
        store.set_payload(COLLECTION, {"text": "another edit"}, [E])
        return write(*args, **kwargs)
    monkeypatch.setattr(store, "upsert", race)
    await update(client, auth, selected(entry), "edit", 409, text="blue", importance=3)
    assert store.retrieve(COLLECTION, [E])[0].payload["text"] == "another edit"


async def test_revoke_during_embedding(client, phone, store, monkeypatch):
    uid, auth = phone
    entry, = (await browse(client, auth, "L4"))["entries"]
    loop = asyncio.get_running_loop()
    def revoke(text):
        asyncio.run_coroutine_threadsafe(grant(uid, "read"), loop).result(timeout=3)
        return embed(text)
    monkeypatch.setattr(memory, "_embed", revoke)
    await update(client, auth, selected(entry), "edit", 403, text="blue", importance=4)
    assert store.retrieve(COLLECTION, [E])[0].payload["text"] == "red"


async def test_page_activity_and_unknown_stats(client, phone, store, monkeypatch):
    _, auth = phone
    store.upsert(COLLECTION, [qm.PointStruct(id=str(uuid4()), vector=embed("test"),
        payload=dict(tier="L2", text="test")) for _ in range(25)])
    monkeypatch.setattr(memory, "stats", AsyncMock(side_effect=RuntimeError()))
    first = await browse(client, auth, "L2")
    assert first["stats"] is None and len(first["entries"]) == 25
    last = await browse(client, auth, "L2", cursor=first["next"])
    assert last["next"] is None and len(last["entries"]) == 1
    monkeypatch.setattr(api.agent, "get_phase", AsyncMock(return_value={"phase": "learning"}))
    monkeypatch.setattr(api.db, "list_runs", AsyncMock(return_value=[dict(status="success", extra="hidden")]))
    result = await browse(client, auth, "activity")
    assert "hidden" not in str(result) and result["phase"]["phase"] == "learning"


async def test_no_unconditional_upsert_or_recreation(client, phone, store, monkeypatch):
    _, auth = phone
    entry, = (await browse(client, auth, "L4"))["entries"]
    with monkeypatch.context() as patch:
        patch.setattr(store, "info", lambda: Namespace(version="1.7.0"))
        await update(client, auth, selected(entry), "edit", 503, text="blue", importance=4)
        assert store.retrieve(COLLECTION, [E])[0].payload["text"] == "red"
    write = store.upsert
    def remove(*args, **kwargs):
        # Simulate a missing point without leaving an in-memory tombstone.
        # LocalCollection 1.19 revives deleted IDs even for UPDATE_ONLY.
        # The real server's delete race is checked separately.
        store.delete_collection(COLLECTION)
        store.create_collection(COLLECTION, vectors_config=qm.VectorParams(size=2, distance=qm.Distance.COSINE))
        return write(*args, **kwargs)
    monkeypatch.setattr(store, "upsert", remove)
    await update(client, auth, selected(entry), "edit", 409, text="blue", importance=4)
    assert not store.retrieve(COLLECTION, [E])


async def test_failed_readback_does_not_confirm(client, phone, store, monkeypatch):
    _, auth = phone
    entry, = (await browse(client, auth, "L4"))["entries"]
    monkeypatch.setattr(store, "set_payload", lambda *a, **kw: None)
    await update(client, auth, selected(entry), "demote", 409)
    monkeypatch.setattr(store, "delete", lambda *a, **kw: None)
    episode, = (await browse(client, auth, "L2"))["entries"]
    await update(client, auth, selected(episode), "delete", 409)
