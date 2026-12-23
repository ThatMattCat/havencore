"""Disposable pilot fixture. Only the test driver controls stdin, never the matcher."""

import asyncio
import json
import sys
from functools import partial
from threading import Event
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

import aiohttp
import asyncpg
import camera_guard
import config
import matching
import numpy as np
import pipeline
import track_socket
from db import db

from tests.compare_quality import sample
from tests.test_quality_gates import profiles
from tests.test_track_matcher import hit

# Green channel codes shared with the generated camera markers.
TINY, TURNED, KNOWN, GUEST, TIE, WEAK = range(6)


def detect(frame):
    # Only the generated main feed has this blue tag on a checkerboard.
    # Its green channel encodes a synthetic detection, never a matcher reply.
    blue, green, red = frame.transpose(2, 0, 1)
    rows, cols = np.where((blue > 215) & (red < 45))
    if len(rows) < 64:
        return []
    code = round(float(np.median(green[rows, cols])) / 40)
    x, y = (round(float(np.median(a)) - 5.5) for a in (cols, rows))
    if code not in (TINY, TURNED, KNOWN, GUEST, TIE, WEAK):
        return []
    size = {TINY: 20, WEAK: 52}.get(code, 64)
    _, face = sample(size, size)
    dx, dy = x + (64 - size) // 2 - 30, y + (64 - size) // 2 - 20
    face.bbox += [dx, dy, dx, dy]
    face.kps += [dx, dy]
    if code == TURNED:
        face.pose[1] = 55
    if code in (GUEST, WEAK):
        face.normed_embedding = np.array([0.0, 1.0])
    if code == TIE:
        face.normed_embedding = np.array([-1.0, 0.0])
    return [face]


async def legacy():
    try:
        async with camera_guard.trigger("camera.demo") as recheck:
            await recheck()
            return True
    except camera_guard.Inactive:
        return False


async def delete_profile(person):
    # Keep the deletion client, credentials and exact response check.
    # Route HTTP only to the temporary pilot socket.
    connector = aiohttp.UnixConnector(path="/run/haven-face/erase.sock")
    session = partial(aiohttp.ClientSession, connector=connector)
    with patch.object(aiohttp, "ClientSession", session):
        deleted = await db.delete_person(person)
    assert len(deleted) == 1
    assert await db.get_person_name(person) is None


async def exercise(pool):
    db.pool = pool
    await db.migrate()
    person = (await db.create_person("Synthetic", "guest", None))["id"]
    image = uuid4()
    await db.insert_face_image(
        image, person, "fixture.jpg", person, "upload", 0.9, False, None
    )
    expected_images = [image]
    revision = await track_socket.gallery_revision()
    config.QUALITY_PROFILES = profiles(day=52, ir=52, review_floor=0.725)
    pipeline.embedder._app = SimpleNamespace(
        models={
            key: SimpleNamespace(model_file=__file__)
            for key in ("detection", "recognition")
        }
    )
    model = track_socket._model_revision(
        pipeline.embedder.weights_revision(), "camera.demo"
    )
    pipeline.embedder.detect_and_embed = detect
    entered, release = Event(), Event()
    release.set()
    queries = 0
    other = uuid4()

    def query(vector, limit):
        nonlocal queries
        queries += 1
        entered.set()
        if not release.wait(5):
            raise TimeoutError
        if vector[1]:
            return []
        winner = hit(person, face_image_id=str(image))
        return [winner] if vector[0] > 0 else [winner, hit(other, 0.80)]

    matching.vector_store.query = query
    with camera_guard.serve():
        async with track_socket.serve():
            try:
                while line := await asyncio.to_thread(sys.stdin.readline):
                    cmd = line.strip()
                    if cmd == "hold":
                        entered.clear()
                        release.clear()
                    elif cmd == "pending":
                        assert await asyncio.to_thread(entered.wait, 3)
                    elif cmd == "release":
                        release.set()
                    elif cmd == "edit":
                        await pool.execute("UPDATE face_images SET quality_score=.75")
                        revision = await track_socket.gallery_revision()
                    elif cmd == "delete":
                        await delete_profile(person)
                        expected_images.clear()
                        revision = await track_socket.gallery_revision()
                    elif cmd == "missing":
                        break
                    else:
                        assert cmd in ("status", "legacy")
                    status = {
                        "person": str(person),
                        "queries": queries,
                        "legacy": await legacy() if cmd == "legacy" else None,
                        "gallery": await track_socket.gallery_revision(),
                        "model": model,
                    }
                    print(json.dumps(status), flush=True)
            finally:
                release.set()
        if line:
            # Keep the owner guard up while the optional listener is down.
            print(json.dumps({"offline": True}), flush=True)
            assert not await asyncio.to_thread(sys.stdin.readline)
    assert not await pool.fetchval("SELECT count(*) FROM face_detections")
    assert [r["id"] for r in await db.list_all_face_images()] == expected_images
    assert await track_socket.gallery_revision() == revision


async def main():
    async with asyncpg.create_pool(
        host="/var/run/postgresql",
        database="cam_test",
        user="postgres",
        min_size=1,
        max_size=3,
        server_settings={"search_path": sys.argv[1]},
    ) as pool:
        await exercise(pool)


if __name__ == "__main__":
    asyncio.run(main())
