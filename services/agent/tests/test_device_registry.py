"""Run real concurrent claims in an isolated PostgreSQL schema."""
import asyncio
from datetime import timedelta
from hashlib import sha256
from uuid import uuid4

import asyncpg
import pytest

from selene_agent.utils.conversation_db import conversation_db
from selene_agent.utils.device_registry import device_registry as registry


@pytest.fixture
async def pool(monkeypatch):
    schema = f"test_pairing_{uuid4().hex}"
    async with asyncpg.create_pool(
        **conversation_db.db_config, min_size=4, max_size=4,
        server_settings={"search_path": schema},
    ) as db:
        await db.execute(f"CREATE SCHEMA {schema}")
        try:
            monkeypatch.setattr(conversation_db, "pool", db)
            await registry.ensure_schema()
            yield db
        finally:
            await db.execute(f"DROP SCHEMA {schema} CASCADE")


async def test_expired_and_unknown_invitation(pool):
    with pytest.raises(ValueError):
        await registry.invite(timedelta(0))
    invite = await registry.invite()
    assert invite.token not in repr(invite)
    assert await pool.fetchval("SELECT token_hash FROM pairing_invitations") == (
        sha256(invite.token.encode()).digest()
    )
    assert await registry.claim("unknown", "Phone") is None
    await pool.execute("UPDATE pairing_invitations SET expires_at = now()")
    assert await registry.claim(invite.token, "Phone") is None
    assert await registry.list_devices() == []


async def test_concurrent_claim_and_replay(pool):
    invite = await registry.invite()
    results = await asyncio.gather(*(
        registry.claim(invite.token, f"Tablet {i}") for i in range(8)
    ))
    winner, = [result for result in results if result is not None]
    assert await registry.claim(invite.token, "Replay") is None
    assert await registry.list_devices() == [winner.device]
    assert await registry.authenticate(winner.credential) == winner.device
    assert winner.credential not in repr(winner)
    assert await pool.fetchval("SELECT credential_hash FROM paired_devices") == (
        sha256(winner.credential.encode()).digest()
    )


async def test_duplicate_labels_and_isolated_revocation(pool):
    invite = await registry.invite()
    with pytest.raises(ValueError):
        await registry.claim(invite.token, "  ")
    first = await registry.claim(invite.token, "Phone")
    second = await registry.claim((await registry.invite()).token, "Phone")
    assert first.device.pairing_id != second.device.pairing_id
    for invalid in ("Phone", str(uuid4()), str(first.device.pairing_id), invite.token):
        assert await registry.authenticate(invalid) is None
    assert await registry.authenticate(first.credential) == first.device
    assert await registry.revoke(first.device.pairing_id)
    assert not await registry.revoke(first.device.pairing_id)
    await registry.ensure_schema()
    assert await registry.authenticate(first.credential) is None
    assert await registry.authenticate(second.credential) == second.device
    devices = {d.pairing_id: d for d in await registry.list_devices()}
    assert devices[first.device.pairing_id].revoked_at is not None
    assert devices[second.device.pairing_id] == second.device


async def test_failed_insert_preserves_invitation(pool, monkeypatch):
    from selene_agent.utils import device_registry

    first = await registry.claim((await registry.invite()).token, "Phone")
    invite = await registry.invite()
    with monkeypatch.context() as patch:
        patch.setattr(device_registry, "uuid4", lambda: first.device.pairing_id)
        with pytest.raises(asyncpg.UniqueViolationError):
            await registry.claim(invite.token, "Tablet")
    assert await registry.claim(invite.token, "Tablet") is not None
