"""Front walk checks. No real camera, credentials or service dependencies."""

import asyncio
import json
import os
import socket
import subprocess
import tempfile
import unittest
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

from test_ingest import sample, stream
from test_motion import CONFIG, MODEL
from test_rtsp import rtp_units
from test_walk import EXTRAS, private_inputs

from haven_camera.ingest import Buffer, Limits, Supervisor
from haven_camera.video import RingLimits

if EXTRAS:
    from haven_camera import front_walk as front
    from haven_camera import video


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
    def test_launcher_requires_explicit_mode_and_keeps_one_login(self):
        with tempfile.TemporaryDirectory() as directory:
            docker = Path(directory) / "docker"
            docker.write_text('#!/bin/sh\nprintf "%s\\n" "$@"\n')
            docker.chmod(0o700)

            def run(*args):
                return subprocess.run(
                    [CONFIG.parents[1] / "walk", *args],
                    env={"PATH": directory + ":/usr/bin:/bin"},
                    text=True,
                    capture_output=True,
                    check=False,
                )

            model = CONFIG / "settings.yaml"
            for args in [("prepare", model), ("prepare", "other", model)]:
                result = run(*args)
                self.assertEqual(result.returncode, 2)
                self.assertFalse(result.stdout)
            for mode in ("fluent", "paired"):
                result = run("prepare", mode, model)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-2:], ["prepare", mode])
            self.assertEqual(run().stdout.splitlines()[-1], "login")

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
                CONFIG, host, "test@user", "canary#?/", mode="paired", memory=memory
            )
            self.assertFalse(list(memory.iterdir()))
            for s in streams:
                self.assertNotIn("canary", repr(s))
                self.assertEqual(
                    s.source.get_secret_value(),
                    f"rtsp://test%40user:canary%23%3F%2F@{host}:554/Preview_01_{s.role}",
                )
            with self.assertRaises(OSError):
                front.bind(
                    memory / "missing",
                    host,
                    "test",
                    "canary",
                    mode="fluent",
                    memory=memory,
                )
            self.assertFalse(list(memory.iterdir()))

    def test_fluent_login_only_creates_and_reads_the_preview_secret(self):
        host = front.private_address("192.168.1.5")
        with tempfile.TemporaryDirectory() as tmp:
            memory = Path(tmp)
            endpoint = video.endpoint

            def inspect(root, role):
                self.assertEqual(list(root.iterdir()), [root / "sub"])
                return endpoint(root, role)

            with patch.object(video, "endpoint", side_effect=inspect) as lookup:
                config, (sub,) = front.bind(
                    CONFIG, host, "test", "canary", mode="fluent", memory=memory
                )
            lookup.assert_called_once()
            self.assertEqual(config.capture.pre_roll_s, 0)
            self.assertEqual(sub.role, "sub")
            self.assertIsNone(sub.ring)
            self.assertTrue(sub.source.get_secret_value().endswith("/Preview_01_sub"))
            self.assertFalse(list(memory.iterdir()))

            private_inputs(memory, calibrated=False)
            inventory = memory / "inventory.yaml"
            inventory.write_text(
                "schema_version: 1\nsources:\n  - camera: demo_stream\n"
                "    adapter: rtsp\n    ref: stream_pair\n    rtsp: {sub: {endpoint_ref: sub}}\n"
            )
            (memory / "main").unlink()
            _, streams = front.trial.inputs(memory, memory, fluent_only=True)
            self.assertEqual([s.role for s in streams], ["sub"])
            with self.assertRaises(ValueError):
                front.trial.inputs(memory, memory)

            private_inputs(memory, calibrated=False)
            settings = memory / "settings.yaml"
            settings.write_text(settings.read_text() + "    reverse_streams: true\n")
            with (
                patch.object(video, "endpoint", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                front.bind(memory, host, "test", "canary", mode="fluent", memory=memory)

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
                    front.operate(
                        operator, self.config, self.streams, None, None, mode="paired"
                    )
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


@unittest.skipUnless(
    EXTRAS and MODEL and os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1",
    "requires local SSD and generated loopback video",
)
class FluentLoopback(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        from stream_choice import generate

        packets, _ = generate(6)
        # Split on the return keyframe. Give the walker ten seconds out of view.
        units = [rtp_units(p) for p in packets]
        still = units[:1] * 8
        cls.frames = still * 2 + units[:20] + still * 10 + units[20:] + still * 4
        cls.backend = front.trial.CpuDetector(Path(MODEL))

    async def asyncSetUp(self):
        from test_stream_source import publisher

        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "inventory.yaml").write_bytes(
            (CONFIG / "inventory.yaml").read_bytes()
        )
        (self.root / "settings.yaml").write_text(
            (CONFIG / "settings.yaml").read_text()
            + "    masks: [{polygon: [[0.67, 0.2], [0.7, 0.2], [0.7, 0.42], [0.67, 0.42]]}]\n"
        )
        server = publisher(self.root / "sub", self.frames, fps=8)
        self.peers = await server.__aenter__()
        self.addAsyncCleanup(server.__aexit__, None, None, None)
        self.config, self.streams = front.trial.inputs(
            self.root, self.root, fluent_only=True
        )
        self.rows = []
        self.sources = []

        def supervise(*args):
            source = Supervisor(*args)
            self.sources.append(source)
            return source

        for guard in (
            patch.object(front, "report", self.rows.append),
            patch.object(front, "Supervisor", supervise),
            patch.object(front, "CONFIG", self.root),
            patch("haven_camera.walk.TimingProbe", side_effect=AssertionError),
            patch("haven_camera.walk.CropProbe", side_effect=AssertionError),
            patch.object(Supervisor, "recover", side_effect=AssertionError),
            patch.object(Supervisor, "recover_batch", side_effect=AssertionError),
        ):
            guard.start()
            self.addCleanup(guard.stop)

    async def asyncTearDown(self):
        from test_shadow import until

        self.assertEqual(len(self.peers), 1)
        await until(self.peers[0].is_closing, timeout=2)
        (source,) = self.sources
        (sub,) = source.buffers.values()
        self.assertEqual(sub.stream.role, "sub")
        self.assertEqual(sub.counts["opens"], 1)
        self.assertIsNone(sub.ring)
        self.assertFalse(sub.pending or sub.pending_bytes or source._jobs)
        self.assertTrue(all(task.done() for task in source._tasks.values()))
        for value in (
            "rtsp:",
            "127.0.0.1",
            "never_echo",
            "demo_stream",
            "track_id",
            "person_id",
            "rgb",
            "box",
        ):
            self.assertNotIn(value, json.dumps(self.rows))

    async def test_masked_passes_on_one_checked_connection(self):
        original = {p: p.read_bytes() for p in self.root.iterdir()}
        analyze = front.trial.analyze
        cues = []
        checked = 0

        async def masked(frame, *args):
            nonlocal checked
            offset = 3 * (1536 * 162 + 1044)
            self.assertEqual(frame.sample.data[offset : offset + 3], bytes(3))
            update = await analyze(frame, *args)
            checked += 1
            return update

        with patch.object(front.trial, "analyze", masked):
            ok = await front.measure(
                self.config,
                self.streams,
                self.backend,
                None,
                lambda: True,
                lambda: cues.append((len(self.peers), checked)),
                seconds=19,
            )
        self.assertTrue(ok, self.rows)
        self.assertEqual(cues, [(1, 1)])
        self.assertEqual({p: p.read_bytes() for p in self.root.iterdir()}, original)
        ready, *status, total, summary, final = self.rows
        self.assertEqual(ready["sub_size"], front.FLUENT_SIZE)
        self.assertNotIn("main_size", ready)
        self.assertIsNone(final["failure"])
        self.assertEqual(list(final["readers"]), ["sub"])
        walk = summary["walk"]
        self.assertEqual(walk["mode"], "fluent")
        self.assertNotIn("timing", walk)
        self.assertNotIn("crops", walk)
        self.assertTrue(all("main" not in r and "rewind" not in r for r in status))
        windows = [r["activity"] for r in status if "activity" in r]
        print(json.dumps({"walk": walk, "activity": windows, **total}), flush=True)
        self.assertEqual([r["window"] for r in windows], [1, 2])
        self.assertTrue(all(r["longest_person_run"] >= 2 for r in windows))
        self.assertEqual(walk["motion_windows"], 2)
        self.assertEqual(walk["person_windows"], 2)
        self.assertEqual(
            walk["person_frames"], sum(r["person_frames"] for r in windows)
        )
        self.assertEqual(walk["person_frames"], total["total"]["person_frames"])
        self.assertGreaterEqual(walk["eligible_tracks"], 2)
        self.assertGreater(walk["competing_matches"], 0)
        self.assertEqual(walk["scan_gaps"], 0)
        self.assertGreaterEqual(ready["startup_overwrites"], 1)
        self.assertEqual(
            ready["startup_overwrites"] + walk["preview_overwrites"],
            final["readers"]["sub"]["counts"]["overwritten"],
        )

    async def test_busy_preview_and_failed_scan_are_separate(self):
        detect = self.backend.detect
        attempts = 0
        cues = []

        async def stall_once(image, deadline):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.Future()  # Exceed the scanner's 400 ms deadline.
            return await detect(image, deadline)

        with patch.object(self.backend, "detect", stall_once):
            ok = await front.measure(
                self.config,
                self.streams,
                self.backend,
                None,
                lambda: True,
                lambda: cues.append(attempts),
                seconds=1.5,
            )
        self.assertTrue(ok, self.rows)
        self.assertEqual(cues, [2])
        self.assertEqual(self.rows[-3]["total"]["timeouts"], 1)
        walk = self.rows[-2]["walk"]
        self.assertGreater(walk["preview_overwrites"], 0)
        self.assertEqual(walk["scan_gaps"], 1)
        self.assertEqual(walk["person_windows"], 0)

    async def test_lost_login_after_cue_stops_the_reader(self):
        peer, operator = socket.socketpair()
        with peer, operator:
            peer.setblocking(False)
            task = asyncio.create_task(
                front.operate(
                    operator,
                    self.config,
                    self.streams,
                    self.backend,
                    front.trial.revision(self.root),
                    mode="fluent",
                )
            )
            try:
                message = await asyncio.wait_for(
                    asyncio.get_running_loop().sock_recv(peer, 1024), 8
                )
                self.assertTrue(message.startswith(b"WALK now."))
            finally:
                peer.close()
                with self.assertRaises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 3)
        self.assertEqual(self.rows[-1]["failure"], "cancelled")

    async def test_reader_disconnect_after_cue_never_reopens(self):
        ok = await front.measure(
            self.config,
            self.streams,
            self.backend,
            None,
            lambda: True,
            lambda: self.peers[0].close(),
            seconds=8,
        )
        self.assertFalse(ok)
        self.assertEqual(self.rows[-1]["failure"], "reset")

    async def test_configuration_change_stops_before_cue(self):
        cue = Mock()
        ok = await front.measure(
            self.config,
            self.streams,
            self.backend,
            None,
            lambda: not self.rows,
            cue,
            seconds=2,
        )
        self.assertFalse(ok)
        self.assertEqual(self.rows[-1]["failure"], "config_changed")
        cue.assert_not_called()

    async def test_wrong_preview_geometry_never_cues(self):
        cue = Mock()
        with patch.object(front, "FLUENT_SIZE", (768, 216)):
            ok = await front.measure(
                self.config,
                self.streams,
                self.backend,
                None,
                lambda: True,
                cue,
                seconds=1,
            )
        self.assertFalse(ok)
        self.assertEqual(self.rows[-1]["failure"], "geometry")
        cue.assert_not_called()

    async def test_deadline_without_a_scan_never_cues(self):
        cue = Mock()
        with patch.object(self.backend, "detect", side_effect=asyncio.TimeoutError):
            ok = await front.measure(
                self.config,
                self.streams,
                self.backend,
                None,
                lambda: True,
                cue,
                seconds=1,
            )
        self.assertFalse(ok)
        self.assertEqual(self.rows[-1]["failure"], "no_scan")
        self.assertGreater(self.rows[-2]["walk"]["scan_gaps"], 0)
        cue.assert_not_called()
