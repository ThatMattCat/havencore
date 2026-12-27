"""Bulk routes for explicit selections, on disposable SQL and local JPEGs."""

import json
from types import SimpleNamespace
from unittest.mock import Mock
from uuid import UUID, uuid4

from fastapi import FastAPI
import httpx
import pytest
import pytest_asyncio

import bulk
import config
import gallery
from api import people
from db import db

pytestmark = pytest.mark.asyncio


@pytest_asyncio.fixture
async def scene(pool, monkeypatch, tmp_path):
    await db.migrate()
    monkeypatch.setattr(config, "SNAPSHOT_DIR", str(tmp_path))
    monkeypatch.setattr(people, "ENROLLMENT_DIR", tmp_path / "gallery")
    delete = Mock()
    monkeypatch.setattr(gallery.vector_store, "delete_point", delete)
    person = (await db.create_person("Example", "guest", None))["id"]
    app = FastAPI()
    app.include_router(people.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        yield SimpleNamespace(person=str(person), http=http, delete=delete,
                              headers={"X-Haven-Review-Phone": str(uuid4())})


def statuses(reply):
    assert reply.status_code == 200, reply.text
    assert "no-store" in reply.headers["cache-control"]
    return [item["status"] for item in reply.json()["results"]]


async def reference(tmp_path, person, *, primary=False, source="upload"):
    key = uuid4()
    relative = f"gallery/{person}/{key}.jpg"
    (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / relative).write_bytes(b"\xff\xd8\xff\xd9")
    await db.insert_face_image(key, UUID(str(person)), relative, uuid4(), source, .8, primary,
                               json.dumps(dict(sha256=uuid4().hex)))
    return str(key)


async def test_selected_gallery_delete_keeps_the_single_delete_rules(scene, pool, tmp_path):
    other = str((await db.create_person("Other", "guest", None))["id"])
    primary = await reference(tmp_path, scene.person, primary=True)
    first = await reference(tmp_path, scene.person)
    # A photo that once came from a detection is an ordinary photo.
    learned = await reference(tmp_path, scene.person, source="detection_auto")
    second = await reference(tmp_path, scene.person)
    foreign = await reference(tmp_path, other)
    ghost = str(uuid4())
    path = f"/api/people/{scene.person}/images/bulk/v1/delete"
    order = [first, primary, foreign, ghost, second]

    assert (await scene.http.post(path, json=dict(ids=order), headers=scene.headers)).status_code == 403
    for bad in (dict(ids=[]), dict(ids=[first, first]), dict(ids=order, force=True),
                dict(ids=[str(uuid4()) for _ in range(bulk.MAX_IMAGES + 1)])):
        assert (await scene.http.post(path, json=bad)).status_code == 422
    missing = await scene.http.post(f"/api/people/{uuid4()}/images/bulk/v1/delete", json=dict(ids=order))
    assert missing.status_code == 404
    assert await pool.fetchval("SELECT count(*) FROM face_images") == 5

    reply = await scene.http.post(path, json=dict(ids=order))
    assert statuses(reply) == ["deleted", "protected", "missing", "missing", "deleted"]
    assert reply.json() == dict(results=reply.json()["results"], deleted=2)
    assert [item["id"] for item in reply.json()["results"]] == order
    left = {str(row["id"]) for row in await pool.fetch("SELECT id FROM face_images WHERE person_id=$1",
                                                         UUID(scene.person))}
    assert left == {primary, learned}
    assert len(list((tmp_path / "gallery" / scene.person).glob("*.jpg"))) == 2
    assert scene.delete.call_count == 2 and not await pool.fetchval("SELECT count(*) FROM face_cleanup")

    assert await pool.fetchval("SELECT count(*) FROM face_images WHERE person_id=$1", UUID(other)) == 1
    single = await scene.http.delete(f"/api/people/{scene.person}/images/{primary}")
    assert single.status_code == 409
    single = await scene.http.delete(f"/api/people/{scene.person}/images/{learned}")
    assert single.status_code == 200 and single.json() == dict(id=learned, deleted=True)
    assert (await scene.http.delete(f"/api/people/{scene.person}/images/{learned}")).status_code == 404


async def test_selected_profiles_take_one_access_level(scene, pool):
    other = str((await db.create_person("Other", "resident", "keep this note"))["id"])
    ghost = str(uuid4())
    path = "/api/people/bulk/v1/access"
    body = dict(ids=[scene.person, ghost, other], access_level="blocked")
    assert (await scene.http.post(path, json=body, headers=scene.headers)).status_code == 403
    for bad in (dict(body, access_level="owner"), dict(body, ids=[]), dict(body, ids=[other, other]),
                dict(body, notes="x"), dict(ids=[other]),
                dict(body, ids=[str(uuid4()) for _ in range(bulk.MAX_PEOPLE + 1)])):
        assert (await scene.http.post(path, json=bad)).status_code == 422
    reply = await scene.http.post(path, json=body)
    assert statuses(reply) == ["updated", "missing", "updated"] and reply.json()["updated"] == 2
    rows = await pool.fetch("SELECT name, access_level, notes FROM people ORDER BY name")
    assert [tuple(row) for row in rows] == [("Example", "blocked", None), ("Other", "blocked", "keep this note")]
