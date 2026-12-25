"""Bulk routes for explicit selections, on disposable SQL and local JPEGs."""

import base64
import json
from types import SimpleNamespace
from uuid import UUID, uuid4

import cv2
from fastapi import FastAPI
import httpx
import numpy as np
import pytest
import pytest_asyncio

import bulk
import review
from api import people
from db import db
from tests.test_detection_review import add, client, BASE  # noqa: F401
from tests.test_review_v2 import scene  # noqa: F401

pytestmark = pytest.mark.asyncio
DELETE, PREVIEW, REVIEW = (f"{BASE}/bulk/v1/{name}" for name in ("delete", "preview", "review"))


async def revisions(pool, *keys):
    rows = await pool.fetch("SELECT id, revision FROM face_detections WHERE id=ANY($1::uuid[])", list(keys))
    found = {str(row["id"]): row["revision"] for row in rows}
    return [dict(id=key, revision=found.get(key, 0)) for key in keys]


def statuses(reply):
    assert reply.status_code == 200, reply.text
    assert "no-store" in reply.headers["cache-control"]
    return [item["status"] for item in reply.json()["results"]]


async def test_selected_delete_reports_each_row_and_keeps_named_or_changed_rows(client, scene, pool, tmp_path):
    (tmp_path / "own.jpg").write_bytes((tmp_path / "valid.jpg").read_bytes())
    alone = await add(pool, path="own.jpg")
    ignored = await add(pool, state="rejected")
    named = await add(pool, "identified", person=UUID(scene.person))
    edited = await add(pool, "no_face")
    ghost = str(uuid4())
    items = await revisions(pool, alone, named, edited, ghost, ignored)
    await pool.execute("UPDATE face_detections SET review_state='rejected' WHERE id=$1", edited)

    assert (await client.post(DELETE, json=dict(items=items), headers=scene.headers)).status_code == 403
    for bad in (dict(items=[]), dict(items=items + items[:1]), dict(items=items, scope="all_unknowns"),
                dict(items=[dict(id=alone)]), dict(items=[dict(id=alone, revision="0")]),
                dict(items=[dict(id=str(uuid4()), revision=0) for _ in range(bulk.MAX_EVENTS + 1)])):
        assert (await client.post(DELETE, json=bad)).status_code == 422
    assert await pool.fetchval("SELECT count(*) FROM face_detections") == 5

    reply = await client.post(DELETE, json=dict(items=items))
    assert statuses(reply) == ["deleted", "linked", "changed", "missing", "deleted"]
    assert [item["id"] for item in reply.json()["results"]] == [item["id"] for item in items]
    assert reply.json()["deleted"] == 2 and reply.json()["files_unlinked"] == 1
    # A snapshot another row still uses stays. The row's own file goes.
    assert (tmp_path / "valid.jpg").exists() and not (tmp_path / "own.jpg").exists()
    left = {str(row["id"]) for row in await pool.fetch("SELECT id FROM face_detections")}
    assert left == {scene.event, named, edited}
    assert not await pool.fetchval("SELECT count(*) FROM face_cleanup")

    again = await client.post(DELETE, json=dict(items=items))
    assert statuses(again) == ["missing", "linked", "changed", "missing", "missing"]
    assert again.json()["deleted"] == 0 and again.json()["files_unlinked"] == 0
    current = await client.post(DELETE, json=dict(items=await revisions(pool, edited)))
    assert statuses(current) == ["deleted"]
    scene.delete.assert_not_called()


async def test_selected_previews_and_reviews_are_independent_single_reviews(client, scene, pool):
    second = await add(pool, age=5)
    empty = await add(pool, "no_face")
    lost = await add(pool, path="missing.jpg")
    ghost = str(uuid4())
    order = [scene.event, empty, second, lost, ghost]

    assert (await client.post(PREVIEW, json=dict(ids=order), headers=scene.headers)).status_code == 403
    for bad in (dict(ids=[]), dict(ids=[second, second]), dict(ids=order, size=512),
                dict(ids=[str(uuid4()) for _ in range(bulk.MAX_REVIEWS + 1)])):
        assert (await client.post(PREVIEW, json=bad)).status_code == 422
    reply = await client.post(PREVIEW, json=dict(ids=order))
    assert statuses(reply) == [200, 409, 200, 410, 404]
    results = reply.json()["results"]
    assert [item["id"] for item in results] == order
    single = (await client.get(scene.path)).json()
    assert results[0]["preview"] == single and set(single["actions"]) == {"dismiss", "label"}
    assert all("preview" not in item for item in results if item["status"] != 200)

    def command(item, action="label", **target):
        preview = item["preview"]
        return dict(id=item["id"], command=dict(
            action=action, request_id=str(uuid4()), expected_revision=preview["revision"],
            evidence_id=preview["evidence_id"], **target))

    first, other = command(results[0], name="Robin"), command(results[2], name="Robin")
    assert (await client.post(REVIEW, json=dict(items=[first]), headers=scene.headers)).status_code == 403
    for bad in (dict(items=[]), dict(items=[first, other]), dict(items=[first, first]),
                dict(items=[first, dict(other, command=dict(other["command"], name=None, person_id=scene.person,
                                                            request_id=first["command"]["request_id"]))]),
                dict(items=[command(results[0], "correct", person_id=scene.person)]),
                dict(items=[command(results[0], "add_reference", person_id=scene.person)]),
                dict(items=[first], extra=1),
                dict(items=[command(results[0], "dismiss") | dict(id=str(uuid4())) for _ in range(bulk.MAX_REVIEWS + 1)])):
        assert (await client.post(REVIEW, json=bad)).status_code == 422
    assert not await pool.fetchval("SELECT count(*) FROM face_reviews")

    taken = command(results[2], name="example")
    assert statuses(await client.post(REVIEW, json=dict(items=[taken]))) == [409]
    assert await pool.fetchval("SELECT count(*) FROM people") == 1

    created = await client.post(REVIEW, json=dict(items=[first]))
    assert statuses(created) == [200]
    receipt = created.json()["results"][0]["receipt"]
    assert receipt["person_name"] == "Robin" and receipt["review_state"] == "confirmed"
    assert receipt["request_id"] == first["command"]["request_id"] and receipt["id"] == scene.event
    assert receipt["revision"] == first["command"]["expected_revision"] + 1
    assert not receipt["embedding_contributed"] and not receipt["reference_id"]

    stale = dict(id=scene.event, command=dict(first["command"], request_id=str(uuid4()),
                                              name=None, person_id=scene.person))
    rest = [stale, command(results[2], person_id=receipt["person_id"]),
            dict(id=ghost, command=dict(command(results[2], "dismiss")["command"]))]
    mixed = await client.post(REVIEW, json=dict(items=rest))
    assert statuses(mixed) == [409, 200, 409]
    assert mixed.json()["results"][1]["receipt"]["person_id"] == receipt["person_id"]
    # A refused item never undoes a committed one, and a repeat returns the same receipts.
    assert [row["person_name"] for row in (await client.get(BASE, params=dict(linked=True))).json()] == ["Robin"] * 2
    assert (await client.post(REVIEW, json=dict(items=rest))).json() == mixed.json()
    assert (await client.post(REVIEW, json=dict(items=[first]))).json() == created.json()
    assert await pool.fetchval("SELECT count(*) FROM face_reviews") == 2

    now = (await client.post(PREVIEW, json=dict(ids=[scene.event, second]))).json()["results"]
    assert all("undo" in item["preview"]["actions"] for item in now)
    undo = [dict(id=item["id"], command=dict(
        action="undo", request_id=str(uuid4()), expected_revision=item["preview"]["revision"],
        undo_request_id=item["preview"]["undo"]["request_id"])) for item in now]
    assert statuses(await client.post(REVIEW, json=dict(items=undo))) == [200, 200]
    assert not (await client.get(BASE, params=dict(linked=True))).json()
    assert await pool.fetchval("SELECT count(*) FROM face_detections WHERE review_eligible") == 3
    # A label never trains. Only the single add_reference review writes a vector.
    scene.upsert.assert_not_called()
    assert not await pool.fetchval("SELECT count(*) FROM face_images")


async def test_selected_reviews_leave_named_sightings_to_the_single_review(client, scene, pool):
    preview = (await client.get(scene.path)).json()
    label = dict(action="label", request_id=str(uuid4()), expected_revision=preview["revision"],
                 evidence_id=preview["evidence_id"], person_id=scene.person)
    assert statuses(await client.post(REVIEW, json=dict(items=[dict(id=scene.event, command=label)]))) == [200]
    named = (await client.post(PREVIEW, json=dict(ids=[scene.event]))).json()["results"][0]["preview"]
    assert {"dismiss", "correct", "undo"} <= set(named["actions"]) and "label" not in named["actions"]
    remove = dict(action="dismiss", request_id=str(uuid4()), expected_revision=named["revision"],
                  evidence_id=named["evidence_id"])
    assert statuses(await client.post(REVIEW, json=dict(items=[dict(id=scene.event, command=remove)]))) == [409]
    assert (await db.get_detection(scene.event))["person_id"]
    assert not await pool.fetchval("SELECT 1 FROM face_reviews WHERE request_id=$1", UUID(remove["request_id"]))
    assert (await client.post(scene.path, json=remove)).status_code == 200
    assert not (await db.get_detection(scene.event))["person_id"]


async def test_selected_dismiss_survives_an_unexpected_failure(client, scene, pool, monkeypatch):
    second, third = await add(pool, age=5), await add(pool, age=6)
    previews = (await client.post(PREVIEW, json=dict(ids=[scene.event, second, third]))).json()["results"]
    items = [dict(id=item["id"], command=dict(
        action="dismiss", request_id=str(uuid4()), expected_revision=item["preview"]["revision"],
        evidence_id=item["preview"]["evidence_id"])) for item in previews]
    single = review.apply

    async def flaky(event, command, phone, **kwargs):
        if str(event) == second:
            raise RuntimeError("storage offline")
        return await single(event, command, phone, **kwargs)

    monkeypatch.setattr(review, "apply", flaky)
    reply = await client.post(REVIEW, json=dict(items=items))
    assert statuses(reply) == [200, 500, 200]
    assert "storage offline" not in reply.text
    states = await pool.fetch("SELECT id, review_state FROM face_detections")
    assert {str(row["id"]): row["review_state"] for row in states} == {
        scene.event: "rejected", second: "auto", third: "rejected"}


async def test_selected_previews_carry_a_smaller_crop(client, scene, pool, tmp_path):
    assert cv2.imwrite(str(tmp_path / "large.jpg"), np.zeros((640, 640, 3), dtype=np.uint8))
    large = await add(pool, path="large.jpg")
    scene.detector.return_value = [SimpleNamespace(bbox=[20, 20, 620, 620], normed_embedding=np.array([1., 0.]))]

    def side(preview):
        return max(cv2.imdecode(np.frombuffer(base64.b64decode(preview["crop_jpeg"]), np.uint8), 1).shape[:2])

    small = (await client.post(PREVIEW, json=dict(ids=[large]))).json()["results"][0]["preview"]
    full = (await client.get(f"{BASE}/{large}/review/v2")).json()
    assert (side(small), side(full)) == (256, 512)
    assert small["evidence_id"] == full["evidence_id"] and small["revision"] == full["revision"]


@pytest_asyncio.fixture
async def gallery_http(scene):
    app = FastAPI()
    app.include_router(people.router)
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://face.test") as http:
        yield http


async def reference(tmp_path, person, *, primary=False, source="upload", basis=()):
    key = uuid4()
    relative = f"gallery/{person}/{key}.jpg"
    (tmp_path / relative).parent.mkdir(parents=True, exist_ok=True)
    (tmp_path / relative).write_bytes(b"\xff\xd8\xff\xd9")
    await db.insert_face_image(key, UUID(str(person)), relative, uuid4(), source, .8, primary,
                               json.dumps(dict(sha256=uuid4().hex)), basis_images=list(basis))
    return str(key)


async def test_selected_gallery_delete_keeps_the_single_delete_rules(gallery_http, scene, pool, tmp_path):
    other = str((await db.create_person("Other", "guest", None))["id"])
    primary = await reference(tmp_path, scene.person, primary=True)
    first = await reference(tmp_path, scene.person)
    learned = await reference(tmp_path, scene.person, source="detection_auto", basis=[UUID(first)])
    second = await reference(tmp_path, scene.person)
    foreign = await reference(tmp_path, other)
    # Removing this one would take an automatic primary with it.
    root = await reference(tmp_path, other)
    await reference(tmp_path, other, primary=True, source="detection_auto", basis=[UUID(root)])
    ghost = str(uuid4())
    path = f"/api/people/{scene.person}/images/bulk/v1/delete"
    order = [first, learned, primary, foreign, ghost, second]

    assert (await gallery_http.post(path, json=dict(ids=order), headers=scene.headers)).status_code == 403
    for bad in (dict(ids=[]), dict(ids=[first, first]), dict(ids=order, force=True),
                dict(ids=[str(uuid4()) for _ in range(bulk.MAX_IMAGES + 1)])):
        assert (await gallery_http.post(path, json=bad)).status_code == 422
    missing = await gallery_http.post(f"/api/people/{uuid4()}/images/bulk/v1/delete", json=dict(ids=order))
    assert missing.status_code == 404
    assert await pool.fetchval("SELECT count(*) FROM face_images") == 7

    reply = await gallery_http.post(path, json=dict(ids=order))
    assert statuses(reply) == ["deleted", "missing", "protected", "missing", "missing", "deleted"]
    assert reply.json()["deleted"] == 2 and reply.json()["removed"] == 3
    assert [item["id"] for item in reply.json()["results"]] == order
    left = {str(row["id"]) for row in await pool.fetch("SELECT id FROM face_images WHERE person_id=$1",
                                                         UUID(scene.person))}
    assert left == {primary}
    assert len(list((tmp_path / "gallery" / scene.person).glob("*.jpg"))) == 1
    assert scene.delete.call_count == 3 and not await pool.fetchval("SELECT count(*) FROM face_cleanup")

    guarded = await gallery_http.post(f"/api/people/{other}/images/bulk/v1/delete", json=dict(ids=[root, foreign]))
    assert statuses(guarded) == ["protected", "deleted"]
    assert await pool.fetchval("SELECT count(*) FROM face_images WHERE person_id=$1", UUID(other)) == 2
    single = await gallery_http.delete(f"/api/people/{scene.person}/images/{primary}")
    assert single.status_code == 409


async def test_selected_profiles_take_one_access_level(gallery_http, scene, pool):
    other = str((await db.create_person("Other", "resident", "keep this note"))["id"])
    ghost = str(uuid4())
    path = "/api/people/bulk/v1/access"
    body = dict(ids=[scene.person, ghost, other], access_level="blocked")
    assert (await gallery_http.post(path, json=body, headers=scene.headers)).status_code == 403
    for bad in (dict(body, access_level="owner"), dict(body, ids=[]), dict(body, ids=[other, other]),
                dict(body, notes="x"), dict(ids=[other]),
                dict(body, ids=[str(uuid4()) for _ in range(bulk.MAX_PEOPLE + 1)])):
        assert (await gallery_http.post(path, json=bad)).status_code == 422
    reply = await gallery_http.post(path, json=body)
    assert statuses(reply) == ["updated", "missing", "updated"] and reply.json()["updated"] == 2
    rows = await pool.fetch("SELECT name, access_level, notes FROM people ORDER BY name")
    assert [tuple(row) for row in rows] == [("Example", "blocked", None), ("Other", "blocked", "keep this note")]
