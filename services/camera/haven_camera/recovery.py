"""Stream masked pictures to one synchronous sink without building an RGB ring."""

import asyncio
import json
import time
from collections.abc import Awaitable, Callable
from contextlib import nullcontext
from dataclasses import dataclass

from .encoding import Crop
from .face_views import MAX_PEOPLE, MAX_VIEWS, CroppedPicture, head_bytes
from .ring import PacketRing
from .video import MAX_PIXELS, Picture, Stream, preview_bytes
from .worker import worker

Sink = Callable[[Picture], Awaitable[None] | None]
RegionSink = Callable[[CroppedPicture], Awaitable[None] | None]


@dataclass(frozen=True)
class Preview:
    """Decide regions from a masked sample while the child holds its native RGB."""

    size: tuple[int, int]
    sample: Callable[[int], bool]
    choose: Callable[[Picture], Awaitable[tuple[Crop, ...]]]


def _response(line):
    response = json.loads(line)
    if (
        not isinstance(response, list)
        or len(response) != 2
        or type(response[0]) is not int
    ):
        raise ValueError("invalid picture response")
    return response


def _check_regions(returned, boxes):
    if returned != [list(box) for box in boxes] or any(
        type(n) is not int for box in returned for n in box
    ):
        raise ValueError("unexpected crop response")


def _fields(item):
    return (
        item.stream,
        item.epoch,
        item.sequence,
        item.observed_ms,
        item.observed_at,
        item.received_at,
        item.uncertainty_ms,
        item.session,
    )


async def _choose(child, item, preview):
    h = item.sample.header
    size = preview_bytes(preview.size, h.width, h.height)
    boxes = await preview.choose(
        Picture(
            *_fields(item),
            *preview.size,
            await child.stdout.readexactly(size),
            h.duration_ms,
        )
    )
    await request_regions(child, item.sequence, boxes, h.width, h.height)
    return boxes


async def request_regions(child, sequence, boxes, width, height):
    """Bind one native crop request to the exact preview held by the worker."""
    if len(boxes) > MAX_PEOPLE or len(set(boxes)) != len(boxes):
        raise ValueError("invalid preview regions")
    for box in boxes:
        head_bytes(box, width, height)
    child.stdin.write(json.dumps([sequence, boxes]).encode() + b"\n")
    await child.stdin.drain()
    number, returned = _response(await child.stdout.readline())
    if number != sequence:
        raise ValueError("unexpected crop source")
    _check_regions(returned, boxes)


async def _picture(output, item, regions):
    h = item.sample.header
    fields = (*_fields(item), h.width, h.height)
    if regions is not None:
        pixels = {
            box: await output.readexactly(head_bytes(box, h.width, h.height))
            for box in regions
        }
        return CroppedPicture(*fields, pixels)
    size = h.width * h.height * 3
    if size > MAX_PIXELS * 3:
        raise ValueError("oversized picture")
    return Picture(*fields, await output.readexactly(size), h.duration_ms)


async def decode(
    stream: Stream,
    ring: PacketRing,
    plan: list[tuple[int, bool]],
    emit: Sink | RegionSink,
    coverage: list[tuple[int, int]],
    *,
    regions: dict[int, tuple[Crop, ...]] | None = None,
    prepared: asyncio.subprocess.Process | None = None,
    preview: Preview | None = None,
):
    """The plan holds IDs only. Eviction or reset during a read invalidates it."""
    # Never fall back to returning a whole picture on a partial crop plan.
    if regions is not None and (
        preview is not None
        or set(regions) != {seq for seq, wanted in plan if wanted}
        or len(regions) > MAX_VIEWS
        or sum(map(len, regions.values())) > MAX_PEOPLE * MAX_VIEWS
        or any(not boxes or len(set(boxes)) != len(boxes) for boxes in regions.values())
    ):
        raise ValueError("invalid crop plan")
    if preview is not None:
        # Select in presentation order, not the packet order required by the codec.
        times = []
        for seq, wanted in plan:
            if wanted:
                item = ring._packet(seq)
                if item is None:
                    return
                times.append((item.observed_ms, seq))
        sampled = {seq for at, seq in sorted(times) if preview.sample(at)}
    # A prepared process belongs to the caller for exactly one batch.
    async with (
        worker("haven_camera.unpack")
        if prepared is None
        else nullcontext(prepared) as child
    ):
        data, output = child.stdin, child.stdout
        data.write(json.dumps([m.model_dump() for m in stream.masks]).encode() + b"\n")
        expected = {}
        for seq, wanted in [*plan, (None, False)]:
            if seq is None:
                data.write(b"end\n")
            else:
                item = ring._packet(seq)
                if item is None:
                    return
                sample = item.sample
                request = wanted
                if wanted:
                    boxes = regions[seq] if regions is not None else None
                    if boxes is not None:
                        for box in boxes:
                            head_bytes(box, sample.header.width, sample.header.height)
                        request = boxes
                    elif preview is not None:
                        size = preview.size if seq in sampled else None
                        if size is not None:
                            preview_bytes(
                                size, sample.header.width, sample.header.height
                            )
                        request = {"preview": size}
                    expected[seq] = boxes
                data.write(
                    json.dumps([seq, request, sample.header.model_dump()]).encode()
                    + b"\n"
                )
                data.write(sample.parameters)
                data.write(sample.data)
                del item, sample
            await data.drain()
            while (line := await output.readline()) != b"ok\n":
                if not line:
                    raise EOFError
                if regions is None and preview is None:
                    number = int(line)
                else:
                    number, returned = _response(line)
                    if number not in expected:
                        raise ValueError("unexpected picture source")
                    if regions is not None:
                        _check_regions(returned, expected[number])
                item = ring._packet(number)
                if number not in expected or item is None:
                    return
                h = item.sample.header
                boxes = expected.pop(number)
                if preview is not None:
                    if number in sampled:
                        if returned != list(preview.size) or any(
                            type(n) is not int for n in returned
                        ):
                            raise ValueError("unexpected preview size")
                        boxes = await _choose(child, item, preview)
                    elif returned is None:
                        boxes = ()  # decoded coverage only, no RGB transfer
                    else:
                        raise ValueError("unexpected preview")
                picture = await _picture(output, item, boxes)
                ring.expire(time.monotonic_ns() // 1_000_000)
                if ring._packet(number) is not item:
                    return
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
                del picture, item
