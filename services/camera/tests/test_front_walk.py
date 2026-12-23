"""Front walk checks. No real camera, credentials or service dependencies."""

import asyncio
import json
import socket
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_ingest import sample, stream
from test_motion import CONFIG
from test_walk import EXTRAS, private_inputs

from haven_camera.ingest import Buffer, Limits, Supervisor
from haven_camera.video import RingLimits

if EXTRAS:
    from haven_camera import front_walk as front


def main_buffer(*, wait=True):
    main = stream(role="main").model_copy(
        update={"ring": RingLimits(seconds=2, bytes=1024)}
    )
    return Buffer(main, Limits(wait_for_keyframe=wait), 0)


def packet(at, *, key=False, params=b"canary", **fields):
    item = sample(at, params=params)
    return replace(
        item, header=item.header.model_copy(update={"keyframe": key, **fields})
    )


class Join(unittest.TestCase):
    def test_only_the_walk_waits_for_the_first_keyframe(self):
        normal, walk = main_buffer(wait=False), main_buffer()
        for b in (normal, walk):
            for i in range(20):
                b.push(packet(50 * i), 50 * i)
            if b is walk:
                self.assertIsNone(b.last_ms)
                self.assertIsNone(b.dimensions)
                self.assertFalse(b.ring)
            b.push(packet(1000, key=True, params=b"new"), 1000)
        self.assertEqual(normal.epoch, 2)
        self.assertEqual(normal.format_changes, ("parameters",))
        self.assertEqual(walk.epoch, 1)
        self.assertEqual(walk.counts["before_keyframe"], 20)
        self.assertEqual(walk.counts["startup_parameters"], 1)
        self.assertEqual(walk.counts["received"], 1)
        self.assertEqual(len(walk.ring), 1)
        self.assertEqual(walk.ring.oldest_ms, 1000)

    def test_parameters_after_keyframe_still_reset_and_flush(self):
        b = main_buffer()
        b.push(packet(0, key=True), 0)
        old = b.ring._packet(1)
        b.push(packet(50, params=b"secret"), 50)
        self.assertEqual(b.epoch, 2)
        self.assertEqual(b.format_changes, ("parameters",))
        self.assertFalse(b.ring)
        self.assertFalse(b.current(old, 50))

    def test_geometry_and_clock_changes_are_never_ignored(self):
        for first_key in (True, False):
            b = main_buffer()
            b.push(packet(0, key=first_key), 0)
            b.push(packet(50, key=True, width=4, denominator=2000, params=b"other"), 50)
            self.assertEqual(b.epoch, 2)
            self.assertEqual(b.format_changes, ("width", "denominator", "parameters"))
            self.assertNotIn("other", str(b.format_changes))


@unittest.skipUnless(EXTRAS, "requires detection and video extras")
class FrontWalk(unittest.IsolatedAsyncioTestCase):
    def test_hidden_pair_uses_one_pinned_address_and_drops_files(self):
        for bad in (
            "localhost",
            "127.0.0.1",
            "192.0.2.1",
            "10.1.1.1/path",
            "user@10.1.1.1",
        ):
            with self.assertRaises(ValueError):
                front.private_address(bad)
        host = front.private_address("192.168.1.5")
        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp)
            _, streams = front.bind(
                CONFIG, host, "test@user", "canary#?/", memory=memory
            )
            self.assertFalse(list(memory.iterdir()))
            for s in streams:
                self.assertNotIn("canary", repr(s))
                self.assertEqual(
                    s.source.get_secret_value(),
                    f"rtsp://test%40user:canary%23%3F%2F@{host}:554/Preview_01_{s.role}",
                )
            with self.assertRaises(OSError):
                front.bind(memory / "missing", host, "test", "canary", memory=memory)
            self.assertFalse(list(memory.iterdir()))

    async def asyncSetUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        directory = Path(tmp.name)
        private_inputs(directory, calibrated=False)
        self.config, self.streams = front.trial.inputs(directory, directory)
        self.plane = front.trial.Calibration(
            camera=self.config.camera.id, sub=(1536, 432), main=(7680, 2160)
        )

    async def test_failed_start_never_cues_and_preserves_reason(self):
        for failure in ("reset", "geometry", "config_changed", "opening_timeout"):
            cue, rows = Mock(), []

            async def simulate(source, b, origin, failure=failure):
                if b.ring is not None:
                    if failure == "reset":
                        for i, params in enumerate((b"canary", b"private")):
                            b.push(
                                packet(
                                    origin + i,
                                    key=True,
                                    width=7680,
                                    height=2160,
                                    params=params,
                                ),
                                origin + i,
                            )
                    if failure == "geometry":
                        b.push(packet(origin, key=True), origin)
                await asyncio.Future()

            with (
                patch.object(Supervisor, "_run", simulate),
                patch.object(front, "report", rows.append),
                patch.object(front, "millis", side_effect=[0, 0, 9000]),
            ):
                ok = await front.measure(
                    self.config,
                    self.streams,
                    None,
                    self.plane,
                    lambda failure=failure: failure != "config_changed",
                    cue,
                )
            self.assertFalse(ok)
            cue.assert_not_called()
            self.assertEqual(rows[-1]["failure"], failure)
            if failure == "reset":
                self.assertEqual(
                    rows[-1]["readers"]["main"]["changed"], ("parameters",)
                )
            for secret in ("rtsp:", "canary", "private", "127.0.0.1"):
                self.assertNotIn(secret, json.dumps(rows))

    async def test_terminal_disconnect_cancels_and_reaps(self):
        began, stopped = asyncio.Event(), asyncio.Event()

        async def wait(*args):
            began.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        with patch.object(front, "measure", wait):
            peer, operator = socket.socketpair()
            with peer, operator:
                task = asyncio.create_task(
                    front.operate(operator, self.config, self.streams, None, None)
                )
                await asyncio.wait_for(began.wait(), 1)
                peer.close()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 1)
                self.assertTrue(stopped.is_set())

    async def test_unavailable_stream_does_not_reopen(self):
        @asynccontextmanager
        async def disconnected(*args):
            raise OSError("synthetic")
            yield

        with patch("haven_camera.ingest._decoder", disconnected):
            async with Supervisor(self.streams, Limits(reconnect=False)) as source:
                await asyncio.wait_for(asyncio.gather(*source._tasks.values()), 1)
                for b in source.buffers.values():
                    self.assertEqual(b.counts["opens"], 1)
                    self.assertEqual(b.counts["decoder_error"], 1)
