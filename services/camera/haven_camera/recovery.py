"""Stream masked pictures to one synchronous sink without building an RGB ring."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable

from .ring import PacketRing
from .video import MAX_PIXELS, Picture, Stream
from .worker import worker

Sink = Callable[[Picture], Awaitable[None] | None]


async def decode(
    stream: Stream,
    ring: PacketRing,
    plan: list[tuple[int, bool]],
    emit: Sink,
    coverage: list[tuple[int, int]],
):
    """The plan holds IDs only. Eviction or reset during a read invalidates it."""
    async with worker("haven_camera.unpack") as child:
        data, output = child.stdin, child.stdout
        data.write(json.dumps([m.model_dump() for m in stream.masks]).encode() + b"\n")
        expected = set()
        for seq, wanted in [*plan, (None, False)]:
            if seq is None:
                data.write(b"end\n")
            else:
                item = ring._packet(seq)
                if item is None:
                    return
                if wanted:
                    expected.add(seq)
                sample = item.sample
                data.write(
                    json.dumps([seq, wanted, sample.header.model_dump()]).encode()
                    + b"\n"
                )
                data.write(sample.parameters)
                data.write(sample.data)
                del item, sample
            await data.drain()
            while (line := await output.readline()) != b"ok\n":
                if not line:
                    raise EOFError
                number = int(line)
                item = ring._packet(number)
                if number not in expected or item is None:
                    return
                expected.remove(number)
                h = item.sample.header
                size = h.width * h.height * 3
                if size > MAX_PIXELS * 3:
                    raise ValueError("oversized picture")
                rgb = await output.readexactly(size)
                ring.expire(time.monotonic_ns() // 1_000_000)
                if ring._packet(number) is not item:
                    return
                picture = Picture(
                    item.stream,
                    item.epoch,
                    number,
                    item.observed_ms,
                    item.observed_at,
                    item.received_at,
                    item.uncertainty_ms,
                    item.session,
                    h.width,
                    h.height,
                    rgb,
                    h.duration_ms,
                )
                try:
                    pending = emit(picture)
                    if pending is not None:
                        await pending
                except (OSError, EOFError, asyncio.TimeoutError) as exc:
                    # Do not downgrade a downstream write failure to a media gap.
                    raise RuntimeError("picture consumer failed") from exc
                coverage.append(
                    (item.observed_ms, item.observed_ms + max(1, h.duration_ms))
                )
                del rgb, picture, item
