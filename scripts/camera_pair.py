"""Private, single-run paired video transport. No service or database access."""

import asyncio
import json
import os
import select
import signal
import sys
from collections import Counter
from contextlib import aclosing
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import av
from haven_camera import front_walk
from haven_camera.cpu import CpuDetector
from haven_camera.decoder import _rgb
from haven_camera.detection import Scanner
from haven_camera.ingest import Limits, Supervisor, _decoder, _read
from haven_camera.legacy import millis
from haven_camera.settings import Inventory, Settings, resolve
from haven_camera.settings_io import load
from haven_camera.shadow import analyze
from haven_camera.tracking import Tracker
from haven_camera.unpack import _codec
from haven_camera.video import Header, RingLimits, Sample, Stream
from pydantic import Field, model_validator

ROOT = Path("/pair")
CONFIG = Path("/config")
SIZES = {"sub": front_walk.FLUENT_SIZE, "main": (7680, 2160)}
LIMIT = 256 << 20
HARD_SECONDS = 90
STOP_MS = HARD_SECONDS * 1000 - 750  # Reserve shutdown time for both readers.
WARM_MS = 20_000
MAX_PACKETS = 9000


def save(file, sample, origin):
    # The decoder pipe already contains only compressed video and numeric
    # timing. Keep *one* monotonic origin, even when the first GOPs differ.
    h = sample.header
    line = h.model_copy(update={"arrival_ms": h.arrival_ms - origin}).model_dump_json()
    if file.tell() + len(line) + 1 + h.parameters_size + h.size > LIMIT:
        raise ValueError
    file.write(line.encode() + b"\n")
    file.write(sample.parameters)
    file.write(sample.data)


def packets(file):
    while line := file.readline(4096):
        h = Header.model_validate_json(line)
        if h.codec not in {"h264", "hevc"} or h.presentation_ms is not None:
            raise ValueError
        params = file.read(h.parameters_size)
        data = file.read(h.size)
        if len(params) != h.parameters_size or len(data) != h.size:
            raise EOFError
        yield Sample(h, params, data)


def digest(path):
    result = sha256()
    with path.open("rb") as file:
        while block := file.read(1 << 20):
            result.update(block)
    return result.hexdigest()


class PacketFile(Stream):
    """Only the isolated replayer admits these files as a transport."""

    source: Path = Field(exclude=True, repr=False)

    @model_validator(mode="after")
    def local_source(self):
        if self.masks or self.source.name != self.role + ".video":
            raise ValueError
        if self.source.is_symlink() or not self.source.is_file():
            raise ValueError
        return self


class Pair(Supervisor):
    """Feed the usual latest-only Fluent slot and Clear recording ring."""

    def __init__(self, streams, *, sizes=SIZES):
        if [s.role for s in streams] != ["sub", "main"] or any(
            s.masks for s in streams
        ):
            raise ValueError
        super().__init__(streams, Limits(wait_for_keyframe=True, reconnect=False))
        self.sizes = sizes
        self.first = {}
        self.last = {}
        self.totals = Counter()
        self.previews = 0

    async def _run(self, buffer, origin):
        role = buffer.stream.role
        decoder = None
        fmt = None
        self.origin = origin
        buffer.counts["opens"] += 1
        try:
            async with aclosing(self.receive(buffer.stream, origin)) as incoming:
                async for sample in incoming:
                    h = sample.header
                    if (h.width, h.height) != self.sizes[role] or h.codec not in {
                        "h264",
                        "hevc",
                    }:
                        raise ValueError
                    if fmt is None:
                        if not h.keyframe or not sample.parameters:
                            raise ValueError
                        fmt = sample.format
                        self.first[role] = h.arrival_ms - origin
                        if role == "sub":
                            decoder = _codec(h, sample.parameters)
                    if fmt != sample.format or self.totals[role] >= MAX_PACKETS:
                        raise ValueError
                    self.last[role] = h.arrival_ms - origin
                    self.totals[role] += 1
                    if role == "main":
                        # Retain the original Clear packet. Never decode Clear live.
                        buffer.push(sample, millis())
                        if buffer.ring and buffer.stream.camera not in self._timers:
                            self._expire(buffer.stream.camera, buffer.ring)
                    else:
                        packet = av.Packet(sample.data)
                        packet.pts, packet.dts = h.pts, h.dts
                        packet.time_base = Fraction(h.numerator, h.denominator)
                        for frame in decoder.decode(packet):
                            self.preview(buffer, frame, h)
                    if buffer.epoch != 1:
                        raise ValueError
                if decoder is not None:
                    for frame in decoder.decode(None):
                        self.preview(buffer, frame, h)
                buffer.counts["ended"] += 1
        finally:
            self._ready.set()

    def preview(self, buffer, frame, h):
        if (
            frame.is_corrupt
            or frame.pts is None
            or (frame.width, frame.height) != self.sizes["sub"]
        ):
            raise ValueError
        data = _rgb(frame)
        header = h.model_copy(
            update={
                "pts": frame.pts,
                "dts": None,
                "keyframe": bool(frame.key_frame),
                "size": len(data),
                "parameters_size": 0,
            }
        )
        if buffer.push(Sample(header, b"", data), millis()):
            self._ready.set()
        self.previews += 1


class Capture(Pair):
    def __init__(self, streams, root, **kwargs):
        if any(isinstance(s.source, Path) for s in streams):
            raise ValueError
        super().__init__(streams, **kwargs)
        self.root = root

    async def receive(self, stream, origin):
        # Request compressed access units for BOTH feeds. No second connection
        # for live Fluent detection. The child uses TCP, video only, no stderr.
        compressed = stream.model_copy(update={"role": "main", "ring": None})
        path = self.root / (stream.role + ".video")
        async with _decoder(compressed, origin) as pipe:
            with path.open("xb") as file:
                deadline = origin + self._limits.open_ms
                while True:
                    sample = await asyncio.wait_for(
                        _read(pipe, compressed), (deadline - millis()) / 1000
                    )
                    if sample is None:
                        raise EOFError
                    h = sample.header
                    if not file.tell() and (not h.keyframe or not sample.parameters):
                        continue
                    deadline = h.arrival_ms + self._limits.stall_ms
                    save(file, sample, origin)
                    yield sample


class Replay(Pair):
    """No login or endpoint. Verify the pair before starting the common clock."""

    def __init__(self, root, config, **kwargs):
        if config.masks:
            raise ValueError
        manifest = json.loads((root / "pair.json").read_bytes())
        streams = []
        for role in SIZES:
            stream = PacketFile(
                camera=config.camera.id,
                role=role,
                source=root / (role + ".video"),
                detect_fps=config.capture.detect_fps,
                ring=RingLimits(
                    seconds=config.capture.pre_roll_s + config.capture.post_roll_s,
                    bytes=config.capture.ring_mib << 20,
                    packet_jitter_ms=config.binding.rtsp.main.packet_jitter_ms,
                )
                if role == "main"
                else None,
            )
            if (
                stream.source.stat().st_size > LIMIT
                or digest(stream.source) != manifest[role]
            ):
                raise ValueError
            streams.append(stream)
        super().__init__(streams, **kwargs)

    async def receive(self, stream, origin):
        with stream.source.open("rb") as file:
            previous = 0
            for sample in packets(file):
                h = sample.header
                if not previous <= h.arrival_ms <= HARD_SECONDS * 1000:
                    raise ValueError
                previous = h.arrival_ms
                # Keep live clock reconstruction, including drift and gaps.
                # The independent fixture first-PTS shortcut stays disabled.
                due = origin + h.arrival_ms
                await asyncio.sleep(max(0, due - millis()) / 1000)
                yield replace(sample, header=h.model_copy(update={"arrival_ms": due}))


def profile(directory):
    settings = load(Settings, directory / "settings.yaml")
    inventory = load(Inventory, directory / "inventory.yaml")
    (config,) = resolve(settings, inventory).values()
    return config


async def observe(source, config, backend, *, stop_ms=STOP_MS, warm_ms=WARM_MS):
    camera = config.camera.id
    scanner, tracker = Scanner(config, backend), Tracker(camera)
    counts = Counter()
    live = isinstance(source, Capture)
    cue = leave = False
    try:
        async with source:
            sub = source.buffers[camera, "sub"]
            main = source.buffers[camera, "main"]
            start = millis()
            while not live or millis() - start < stop_ms:
                try:
                    frame = await asyncio.wait_for(source.next(), 0.15)
                except asyncio.TimeoutError:
                    frame = None
                now = millis()
                if live and any(task.done() for task in source._tasks.values()):
                    raise ValueError
                if (
                    not live
                    and all(task.done() for task in source._tasks.values())
                    and frame is None
                ):
                    break
                if frame is not None:
                    lag = now - min(frame.observed_ms, frame.sample.header.arrival_ms)
                    await analyze(
                        frame, source.current, scanner, tracker, counts, now, lag
                    )
                if (
                    live
                    and not cue
                    and source.healthy()
                    and counts["scans"]
                    and min(source.last.values()) - max(source.first.values())
                    >= warm_ms
                    and main.ring.span_ms >= config.capture.pre_roll_s * 1000
                ):
                    print("WALK", flush=True)
                    cue = True
                if live and not cue and now - start >= warm_ms + 12_000:
                    raise ValueError
                if live and cue and not leave and now - start >= stop_ms - 20_000:
                    print("LEAVE", flush=True)
                    leave = True
            if live and (not cue or not source.healthy()):
                raise ValueError
            return {
                "fluent_packets": source.totals["sub"],
                "clear_packets": source.totals["main"],
                "clear_minus_fluent_ms": source.first["main"] - source.first["sub"],
                "overlap_ms": min(source.last.values()) - max(source.first.values()),
                "motion_windows": counts["motion_windows"],
                "fluent_decoded": source.previews,
                "clear_gaps": main.ring.counts["gap"],
                "missing_key": main.ring.counts["missing_key"],
                "scans": counts["scans"],
                "overwrites": sub.counts["overwritten"],
                "gaps": counts["gap"],
                "person_frames": counts["person_frames"],
                "clear_stale": main.counts["stale"],
                "mean_person_ms": round(
                    counts["person_latency_ms"] / max(1, counts["person_frames"])
                ),
            }
    finally:
        tracker.stop()
        scanner.stop()


def seal(root, *, live=None):
    manifest = {role: digest(root / (role + ".video")) for role in SIZES}
    manifest["live"] = live
    (root / "pair.json").write_text(json.dumps(manifest))


async def connected(source, config, backend):
    # The owner keeps the writer open for the whole session. Refuse even
    # startup if the terminal disconnected while loading the CPU model.
    if select.select([sys.stdin], [], [], 0)[0]:
        raise EOFError
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()

    def lost():
        loop.remove_reader(sys.stdin)
        task.cancel()

    loop.add_reader(sys.stdin, lost)
    signal.alarm(HARD_SECONDS)
    print("WARM", flush=True)
    try:
        return await observe(source, config, backend)
    finally:
        loop.remove_reader(sys.stdin)
        signal.alarm(0)


def run():
    os.umask(0o077)
    backend = CpuDetector(Path("/model.onnx"))
    if sys.argv[1:] == ["capture"]:
        host, user, password = json.loads(sys.stdin.buffer.readline(16384))
        config, streams = front_walk.bind(
            CONFIG, front_walk.private_address(host), user, password, mode="paired"
        )
        del host, user, password
        source = Capture(streams, ROOT)
        result = asyncio.run(connected(source, config, backend))
        seal(ROOT, live=result)
    elif sys.argv[1:] == ["replay"]:
        config = profile(CONFIG)
        result = asyncio.run(observe(Replay(ROOT, config), config, backend))
    else:
        raise ValueError
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    try:
        run()
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):  # noqa: BLE001 - private inputs
        raise SystemExit(1) from None
