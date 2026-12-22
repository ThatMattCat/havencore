"""Disposable database for the face service integration tests."""

import os
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from db import db


@pytest_asyncio.fixture
async def pool(monkeypatch):
    dsn = os.getenv("FACE_TEST_DSN")
    if not dsn:
        pytest.skip("Use face-recognition/test.sh to start disposable PostgreSQL")
    schema = f"test_face_{uuid4().hex}"
    async with asyncpg.create_pool(
        dsn, min_size=1, max_size=2, server_settings={"search_path": schema},
    ) as pool:
        await pool.execute(f"CREATE SCHEMA {schema}")
        try:
            monkeypatch.setattr(db, "pool", pool)
            yield pool
        finally:
            await pool.execute(f"DROP SCHEMA {schema} CASCADE")
