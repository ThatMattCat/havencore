"""History filters, paging, totals and selection keys on disposable SQL."""

import base64
from datetime import datetime, timedelta, timezone

import pytest

from db import db
from tests.test_detection_review import add, client, BASE  # noqa: F401

pytestmark = pytest.mark.asyncio


async def test_history_filters_page_in_order_with_a_total(client, pool):
    person = (await db.create_person("Ari", "guest", None))["id"]
    named = await add(pool, "identified", person=person, age=50)
    ignored = await add(pool, state="rejected", age=40)
    empty = await add(pool, "no_face", age=30)
    blurry = await add(pool, "uncertain", age=20)
    side = await add(pool, age=10)
    await pool.execute("UPDATE face_detections SET camera='camera.side', quality_score=.4 WHERE id=$1", side)
    # Rows of one burst share a capture time. A page boundary must not skip or repeat one.
    burst = [await add(pool) for _ in range(3)]
    await pool.execute("UPDATE face_detections SET captured_at=now() WHERE id=ANY($1::uuid[])", burst)
    newest_first = [*sorted(burst, reverse=True), side, blurry, empty, ignored, named]

    seen, cursor, cursors = [], None, []
    while True:
        page = await client.get(BASE, params=dict(limit=3) | (dict(cursor=cursor) if cursor else {}))
        assert page.status_code == 200 and page.headers["x-total-count"] == "8"
        rows = page.json()
        assert all(isinstance(row["revision"], int) for row in rows)
        seen += [row["id"] for row in rows]
        cursor = page.headers.get("x-next-cursor")
        if not cursor:
            break
        assert len(rows) == 3
        cursors.append(cursor)
    assert seen == newest_first and len(cursors) == 2
    # A filter narrows the pages that follow a cursor too.
    rest = await client.get(BASE, params=dict(cursor=cursors[0], outcome="unknown"))
    assert [row["id"] for row in rest.json()] == [side, ignored] and rest.headers["x-total-count"] == "5"

    async def ids(**params):
        reply = await client.get(BASE, params=params)
        assert reply.status_code == 200, reply.text
        found = [row["id"] for row in reply.json()]
        assert reply.headers["x-total-count"] == str(len(found))
        assert "x-next-cursor" not in reply.headers
        return found

    assert await ids(linked=True) == [named] == await ids(person_id=str(person))
    assert named not in await ids(linked=False) and len(await ids(linked=False)) == 7
    assert await ids(outcome="no_face") == [empty]
    assert await ids(outcome="unknown", review_state="rejected") == [ignored]
    assert await ids(camera="camera.side") == [side] == await ids(below_quality=.8, min_quality=.4)
    assert await ids(min_quality=.4, outcome="uncertain") == [blurry]
    # The stored 0.4 is at least 0.4 and not below it.
    assert await ids(below_quality=.4) == [empty] and side in await ids(min_quality=.4)
    moment = lambda age: (datetime.now(timezone.utc) - timedelta(seconds=age)).isoformat()
    assert await ids(captured_after=moment(35), captured_before=moment(15)) == [blurry, empty]
    assert await ids(captured_before=moment(45)) == [named]

    for bad in (dict(outcome="stranger"), dict(captured_after="2026-01-01T00:00:00"),
                dict(captured_after=moment(1), captured_before=moment(2)),
                dict(min_quality=.9, below_quality=.1), dict(min_quality=.4, below_quality=.4), dict(cursor="not a cursor"),
                dict(cursor=base64.urlsafe_b64encode(b"2026-01-01T00:00:00|x").decode()),
                dict(cursor=cursors[0], unknowns_only=True), dict(cursor=cursors[0], visitors_only=True)):
        assert (await client.get(BASE, params=bad)).status_code == 400, bad
    assert (await client.get(BASE, params=dict(min_quality=2))).status_code == 422
    queue = await client.get(BASE, params=dict(unknowns_only=True, outcome="unknown", camera="camera.side"))
    assert [row["id"] for row in queue.json()] == [side]
    assert "x-total-count" not in queue.headers


async def test_matching_keys_and_facets_follow_the_same_filters(client, pool):
    person = (await db.create_person("Ari", "guest", None))["id"]
    named = await add(pool, "identified", person=person, age=30)
    ignored = await add(pool, state="rejected", age=20)
    fresh = await add(pool, age=10)
    reply = await client.get(BASE + "/matching/v1")
    assert reply.status_code == 200 and "no-store" in reply.headers["cache-control"]
    assert reply.json() == dict(total=3, truncated=False, items=[
        dict(id=fresh, revision=0, linked=False, open=True, outcome="unknown", review_state="auto"),
        dict(id=ignored, revision=0, linked=False, open=False, outcome="unknown", review_state="rejected"),
        dict(id=named, revision=0, linked=True, open=False, outcome="identified", review_state="auto"),
    ])
    await pool.execute("UPDATE face_detections SET review_state='pending' WHERE id=$1", fresh)
    capped = (await client.get(BASE + "/matching/v1", params=dict(limit=1, linked=False))).json()
    assert capped["total"] == 2 and capped["truncated"]
    assert capped["items"] == [dict(id=fresh, revision=1, linked=False, open=True,
                                    outcome="unknown", review_state="pending")]
    assert (await client.get(BASE + "/matching/v1", params=dict(limit=5001))).status_code == 422
    assert (await client.get(BASE + "/matching/v1", params=dict(outcome="x"))).status_code == 400

    facets = await client.get(BASE + "/facets/v1")
    assert "no-store" in facets.headers["cache-control"]
    assert facets.json() == dict(
        total=3, open=1, linked=1, unlinked=2, cameras={"camera.demo": 3},
        outcomes=dict(identified=1, unknown=2), review_states=dict(auto=1, pending=1, rejected=1),
        people={str(person): 1},
    )
    narrowed = (await client.get(BASE + "/facets/v1", params=dict(linked=False, review_state="rejected"))).json()
    assert narrowed["total"] == 1 and narrowed["outcomes"] == dict(unknown=1) and narrowed["people"] == {}
    await pool.execute("DELETE FROM face_detections")
    assert (await client.get(BASE + "/facets/v1")).json()["total"] == 0


async def test_single_dismiss_reports_the_new_row_version(client, pool):
    key = await add(pool)
    before, = (await client.get(BASE)).json()
    rejected = (await client.post(f"{BASE}/{key}/reject")).json()
    after, = (await client.get(BASE)).json()
    assert rejected["revision"] == after["revision"] == before["revision"] + 1
