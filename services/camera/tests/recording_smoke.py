"""Fixed one- and three-pilot recording trials. Generated loopback video only."""

import asyncio
import io
import json
import os
import resource
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from threading import Event
from time import monotonic, process_time

import av
import test_settings_store
from overlap import compete
from psycopg.conninfo import make_conninfo
from test_pilot import CAMERA
from test_rtsp_visit import FPS, HEIGHT, MODEL, WIDTH, sequence
from test_shadow import until
from test_stream_source import publisher
from test_visit_recording import Originals

from haven_camera.settings import Recognition


def cpu():
    children = resource.getrusage(resource.RUSAGE_CHILDREN)
    return process_time() + children.ru_utime + children.ru_stime


class Trial(Originals):
    async def walk(self, gate):
        # Keep the quiet readers connected during replay and playback.
        walk = list(range(154, 290, 6))
        positions = [None] * (3 * FPS) + walk + [None] * (48 * FPS)
        low, high = sequence(positions), sequence(positions, scale=2)
        (self.root / "ssd_mobilenet_v1_12.onnx").symlink_to(Path(MODEL).resolve())
        self.camera.recorded_replay = True
        self.camera.recognition = Recognition(
            sub=[WIDTH, HEIGHT], main=[WIDTH * 2, HEIGHT * 2]
        )
        self.publish(0)

        async def together():
            await asyncio.to_thread(gate.wait, 30)

        async with (
            publisher(self.root / "low_feed", low, fps=FPS, start=together) as sub,
            publisher(self.root / "high_feed", high, fps=FPS, start=together) as main,
            self.start() as server,
            self.api(server) as api,
        ):
            worker = server.cameras[CAMERA]
            await until(lambda: worker.events and worker.events.counts["started"], 30)
            (row,) = self.feed.visits(CAMERA)["items"]
            path = f"visits/{row['visit_id']}"
            first = (await api.get(path)).raise_for_status().json()
            self.assertEqual(first["report_stage"], "preliminary")
            self.assertNotIn("recording", first)
            self.assertFalse(worker.deferred.counts["pending"])
            await until(lambda: worker.events.counts["published"], 20)
            live = worker.stream_metrics()
            replay = worker.deferred.counts
            closed = (await api.get(path)).raise_for_status().json()
            self.assertEqual(closed["report_stage"], "first_pass_only")
            ref = closed["recording"]
            url = path + "/recordings/" + ref["recording_id"]
            args = {"camera": CAMERA, "revision": closed["revision"]}
            waiting = (await api.get(url, params=args)).raise_for_status().json()
            part = max(
                range(len(waiting["parts"])), key=lambda i: span(waiting["parts"][i])
            )
            video = f"{url}/parts/{part}"
            with self.read(server, row["visit_id"]) as original:
                files = [s.path for s in original.segments]
                digests = [sha256(p.read_bytes()).digest() for p in files]

            async def read_part():
                response = await api.get(video, params=args)
                return response, round(1000 * (monotonic() - start))

            async def drain():
                await until(lambda: replay["drain_ms"], 35)
                return monotonic(), cpu() - used

            await until(lambda: replay["pending"])
            start, used = monotonic(), cpu()
            (response, elapsed), (drained, used_cpu) = await asyncio.gather(
                read_part(), drain()
            )
            # A new revision during transfer must invalidate the old read.
            self.assertIn(response.status_code, (200, 404))
            self.assertEqual(replay["partial"] + replay["complete"], 1)
            self.assertFalse(server.failure or replay["pending"] or replay["failed"])
            self.assertEqual((len(sub), len(main)), (1, 1))
            self.assertFalse(
                any(b.counts["stall"] for b in worker.source.buffers.values())
            )
            self.fluent_only(worker)
            current = (await api.get(path)).raise_for_status().json()
            self.assertEqual(current["recording"], ref)
            if current["revision"] != closed["revision"]:
                self.assertEqual((await api.get(video, params=args)).status_code, 404)
            else:
                self.assertEqual(response.status_code, 200)
            args["revision"] = current["revision"]
            result = await api.get(url, params=dict(args, annotations=True))
            index = result.raise_for_status().json()
            self.assertEqual(index["parts"], waiting["parts"])
            self.assertEqual(index["gaps"], waiting["gaps"])
            missing = sum(map(span, index["gaps"]))
            self.assertEqual(missing, replay["missing_ms"])
            self.assertEqual(bool(index["strokes"]), bool(replay["published"]))
            data = (await api.get(video, params=args)).raise_for_status().content
            if response.status_code == 200:
                self.assertEqual(response.content, data)
            with av.open(io.BytesIO(data)) as movie:
                (stream,) = movie.streams
                self.assertEqual(stream.name, "h264")
                self.assertTrue(next(movie.decode(stream)).key_frame)
            self.assertEqual([sha256(p.read_bytes()).digest() for p in files], digests)
            return {
                "start": start,
                "drained": drained,
                "visible": len(walk),
                "confirmed": worker.counts["person_frames"],
                "live": live,
                "writer": worker.events.health(),
                "stored": self.db.execute(
                    "SELECT size_bytes FROM camera_evidence"
                ).fetchone()[0],
                "duration_ms": ref["duration_ms"],
                "part_ms": span(index["parts"][part]),
                "read_ms": elapsed,
                "status": response.status_code,
                "cpu_s": round(used_cpu, 3),
                "replay": replay,
                "load": worker.load.read()["cameras"][CAMERA],
            }


def span(interval):
    return interval[1] - interval[0]


def setup(gate):
    global barrier
    barrier = gate


def trial(database):
    # The supervisor advisory lock is per database, independent of schema.
    test_settings_store.TEST_DSN = make_conninfo(
        test_settings_store.TEST_DSN, dbname=database
    )
    case = Trial()
    try:
        case.setUp()
        return asyncio.run(case.walk(barrier))
    finally:
        case.doCleanups()


def run(databases):
    ctx = get_context("spawn")
    gate = ctx.Barrier(2 * len(databases))
    with (
        ProcessPoolExecutor(
            len(databases), mp_context=ctx, initializer=setup, initargs=(gate,)
        ) as pool,
        ThreadPoolExecutor(2) as load,
    ):
        stop = Event()
        jobs = [load.submit(compete, stop) for _ in range(2)]
        try:
            rows = list(pool.map(trial, databases))
        finally:
            stop.set()
        overlap = min(r.pop("drained") for r in rows) - max(
            r.pop("start") for r in rows
        )
        if overlap <= 0:
            raise AssertionError("background queues did not overlap")
        return {
            "trials": rows,
            "common_pending_ms": round(1000 * overlap),
            "competing_cpu_s": sum(j.result() for j in jobs),
        }


if __name__ == "__main__":
    import sys

    databases = sys.argv[1:]
    if not (
        MODEL
        and test_settings_store.TEST_DSN
        and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1"
    ):
        sys.exit("Set the test model, disposable test DSN and loopback opt-in.")
    if len(databases) != 3 or len(set(databases)) != 3:
        sys.exit("Supply three distinct disposable database names.")
    for group in (databases[:1], databases):
        print(json.dumps(run(group)), flush=True)
