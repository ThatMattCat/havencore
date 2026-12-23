"""Playback on generated H.264 and HEVC, across gaps and deferred publication."""

import asyncio
import io
import itertools
import json
import os
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import test_recorded_replay as replay
from test_pilot import CAMERA

from haven_camera import playback
from haven_camera.media_volume import MissingMedia


class Playback(replay.ReplayCase):
    def test_seeking_before_and_after_analysis(self):
        asyncio.run(self.play())

    async def play(self):
        import av
        import httpx

        from haven_camera.api import create_app

        async with self.session("hevc"):
            with patch.object(self.worker.deferred, "_pending", return_value=[]):
                visit = await self.close_visit()
                app = create_app(
                    authorized_feed=lambda: self.feed, media_root=self.media
                )
                url = f"/v1/visits/{visit}"
                async with httpx.AsyncClient(
                    transport=httpx.ASGITransport(app=app), base_url="http://test"
                ) as client:
                    before = (await client.get(url)).json()
                    ref = before["recording"]
                    base = f"{url}/recordings/{ref['recording_id']}"
                    params = {"camera": CAMERA, "revision": before["revision"]}
                    self.assertFalse(before["clips"])
                    clean = (await client.get(base, params=params)).json()
                    self.assertNotIn("strokes", clean)
                    self.assertEqual(clean["parts"], [[0, 5000], [5000, 6000]])
                    self.assertEqual(clean["gaps"], [])
                    params["annotations"] = "true"
                    waiting = (await client.get(base, params=params)).json()
                    self.assertEqual(waiting, dict(clean, strokes=[]))
                    del params["annotations"]
                    with self.read(self.server, visit) as video:
                        original = video.segments[0].path
                        digest = sha256(original.read_bytes()).digest()
                        self.assertGreater(video.lead_in_ms, 0)
                        self.assertNotIn(str(original), str(before))
                        self.assertNotIn(original.name, str(clean))
                        with av.open(str(original)) as source:
                            levels = [
                                bytes(f.planes[0])[0] for f in source.decode(video=0)
                            ]
                    for part in (1, 0):
                        response = await client.get(
                            f"{base}/parts/{part}", params=params
                        )
                        self.assertEqual(response.status_code, 200)
                        self.assertEqual(response.headers["cache-control"], "no-store")
                        self.assertEqual(response.headers["content-type"], "video/mp4")
                        start, end = clean["parts"][part]
                        with av.open(io.BytesIO(response.content)) as movie:
                            (stream,) = movie.streams
                            self.assertEqual(
                                (stream.name, stream.pix_fmt), ("h264", "yuv420p")
                            )
                            self.assertEqual(
                                stream.duration * stream.time_base * 1000, end - start
                            )
                            for frame, ms in zip(
                                movie.decode(stream),
                                range(start, end, 100),
                                strict=True,
                            ):
                                self.assertEqual(
                                    frame.pts * frame.time_base * 1000, ms - start
                                )
                                self.assertAlmostEqual(
                                    bytes(frame.planes[0])[0],
                                    levels[(ms + video.lead_in_ms) // 100],
                                    delta=2,
                                )
                            movie.seek(0, stream=stream)
                            self.assertTrue(next(movie.decode(stream)).key_frame)
                    media = response.content
                    for path, changes in (
                        (base, {"camera": "other"}),
                        (base, {"revision": 1}),
                        (base + "/parts/2", {}),
                        (base + "/parts/-1", {}),
                        (f"{url}/recordings/{uuid4()}", {}),
                    ):
                        self.assertEqual(
                            (
                                await client.get(path, params=params | changes)
                            ).status_code,
                            404,
                        )
            await self.done()
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                self.assertEqual(
                    (await client.get(base, params=params)).status_code, 404
                )
                current = (await client.get(url)).json()
                self.assertEqual(current["recording"], ref)
                params["revision"] = current["revision"]
                annotated = (
                    await client.get(base, params=dict(params, annotations="true"))
                ).json()
                (stroke,) = annotated["strokes"]
                self.assertEqual(stroke["anchor_id"], current["observations"][0]["id"])
                self.assertEqual(stroke["anchor_ms"], 100)
                self.assertEqual(
                    [s["ms"] for s in stroke["samples"]], list(range(100, 6000, 100))
                )
                self.assertTrue(
                    all(s["end_ms"] == s["ms"] + 100 for s in stroke["samples"])
                )
                self.assertEqual(
                    (await client.get(base + "/parts/0", params=params)).content, media
                )
                self.assertEqual(sha256(original.read_bytes()).digest(), digest)
                if destination := os.environ.get("HAVEN_CAMERA_TEST_PLAYBACK"):
                    folder = Path(destination)
                    (folder / "playback.json").write_text(
                        json.dumps([before, waiting, current, annotated])
                    )
                    (folder / "part.mp4").write_bytes(media)
                self.db.execute(
                    "DELETE FROM camera_member_paths WHERE member_id=%s",
                    (stroke["member_id"],),
                )
                withdrawn = (
                    await client.get(base, params=dict(params, annotations="true"))
                ).json()
                self.assertFalse(withdrawn["strokes"])
                self.assertEqual(withdrawn["parts"], clean["parts"])
                self.server.evidence.erase_owner(visit)
                self.assertEqual(
                    (await client.get(base, params=params)).status_code, 404
                )
                self.assertNotIn("recording", (await client.get(url)).json())

    def test_gaps_and_withdrawal_during_encoding(self):
        asyncio.run(self.gaps())

    async def gaps(self):
        import av

        async with self.session("hevc"):
            push = self.main.push

            def drop(sample, now):
                if sample is not self.high[15]:
                    return push(sample, now)

            with patch.object(self.main, "push", drop):
                visit = await self.close_visit()
            await self.done()
            detail = self.feed.detail(visit)
            args = (
                self.feed,
                self.media,
                CAMERA,
                visit,
                detail["revision"],
                detail["recording"]["recording_id"],
            )
            index = playback.read(*args, annotations=True)
            self.assertEqual(index["gaps"], [[800, 900], [1100, 1500]])
            self.assertEqual(index["parts"], [[0, 800], [900, 1100], [1500, 6000]])
            for i, (start, end) in enumerate(index["parts"]):
                with av.open(io.BytesIO(playback.read(*args, part=i))) as movie:
                    self.assertEqual(
                        [
                            f.pts * f.time_base * 1000 + start
                            for f in movie.decode(video=0)
                        ],
                        list(range(start, end, 100)),
                    )

            def erase(*unused):
                self.server.evidence.erase_owner(visit)
                return b"do not release"

            with (
                patch.object(playback, "_encode", erase),
                self.assertRaises(MissingMedia),
            ):
                playback.read(*args, part=0)

    def test_failure_and_expiry(self):
        asyncio.run(self.failed())

    async def failed(self):
        import av

        self.detect.side_effect = asyncio.TimeoutError
        with patch("haven_camera.recorded_replay.backoff", return_value=0.01):
            async with self.session():
                visit = await self.close_visit()
                await replay.until(lambda: self.worker.deferred.counts["failed"])
                detail = self.feed.detail(visit)
                ref = detail["recording"]
                args = (
                    self.feed,
                    self.media,
                    CAMERA,
                    visit,
                    detail["revision"],
                    ref["recording_id"],
                )
                self.assertEqual(playback.read(*args, annotations=True)["strokes"], [])
                with av.open(io.BytesIO(playback.read(*args, part=1))) as movie:
                    self.assertEqual(len(list(movie.decode(video=0))), 10)
                with patch.object(self.feed, "clock", return_value=ref["expires_at"]):
                    self.assertNotIn("recording", self.feed.detail(visit))
                    with self.assertRaises(MissingMedia):
                        playback.read(*args, part=0)

    def test_resize_and_variable_clock(self):
        """Reordered panorama, nonuniform review clock and a clipped last frame."""
        from fractions import Fraction
        from types import SimpleNamespace

        import av
        from test_clear_replay import generate

        from haven_camera.recording import PacketTime, Segment

        path = self.root / "wide.mp4"
        generate(path, (7680, 2160), hevc=True, ticks=6)
        times = [0, 90, 191, 290, 391, 490, 591]
        packets = tuple(
            PacketTime(i, i, 1, ms, end - ms, None)
            for i, (ms, end) in enumerate(itertools.pairwise(times))
        )
        segment = Segment(
            path, path.stat().st_size, 1, "hevc", 7680, 2160, Fraction(1, 10), packets
        )
        video = SimpleNamespace(segments=[segment], start_ms=100, end_ms=501)
        (part,) = playback._parts(video)
        with path.open("rb") as file:
            data = playback._encode(video, SimpleNamespace(fds=[file.fileno()]), part)
        with av.open(io.BytesIO(data)) as movie:
            (stream,) = movie.streams
            self.assertEqual((stream.width, stream.height), (1280, 360))
            self.assertEqual(stream.duration * stream.time_base * 1000, 401)
            self.assertEqual(
                [f.pts * f.time_base * 1000 for f in movie.decode(stream)],
                [0, 91, 190, 291, 390],
            )
