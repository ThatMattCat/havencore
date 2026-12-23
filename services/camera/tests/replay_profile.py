"""Wall-clock accounting for the one-camera combined replay test only."""

from collections import Counter
from dataclasses import replace
from time import monotonic_ns
from unittest.mock import patch

from haven_camera import clear_tracks, recovery
from haven_camera.detection import Scanner


def _us():
    return monotonic_ns() // 1000


def _intersection(start, end, spans):
    """The spans within each lane are disjoint."""
    return sum(max(0, min(end, right) - max(start, left)) for left, right in spans)


def account(child, choices, receipts, scans, searches):
    """Merge the decoder and parent clocks. Never add preparation to chunk time."""
    ready = child["ready"]
    wall = Counter(
        startup=ready - child["launch"], cleanup=child["reaped"] - child["done"]
    )
    work = Counter()
    # At flush the decoder can start another preview while the parent is
    # still consuming a crop. Charge that intersection to the parent once.
    consuming = []
    for waiting, choice, receipt in zip(child["wait"], choices, receipts, strict=True):
        seq, start, writing = waiting
        number, choosing, decided = choice
        returned, receiving, finished = receipt
        start += ready
        writing += ready
        previous = consuming[-1][1] if consuming else ready
        if (
            seq != number
            or seq != returned
            or not ready <= start <= writing <= choosing
            or not choosing <= decided <= receiving <= finished
            or choosing < previous
        ):
            raise ValueError("inconsistent Clear profile exchange")
        wall["wait"] += max(0, writing - max(start, previous))
        if not consuming:
            work["first_wait"] = writing - start
        wall["preview_pipe"] += choosing - max(writing, previous)
        wall["choose"] += decided - choosing
        wall["crop_pipe"] += receiving - decided
        wall["receive"] += finished - receiving
        consuming.append((decided, finished))

    for start, end in child["decode"]:
        work["decode"] += end - start
        wall["decode"] += (
            end - start - _intersection(ready + start, ready + end, consuming)
        )
    for start, masked, end in child["prepare"]:
        work["native"] += masked - start
        work["resize"] += end - masked
        work["during_scan"] += _intersection(ready + start, ready + end, scans)
    wall["scan"] = sum(end - start for start, end in scans)
    wall["search"] = sum(end - start for start, end in searches)
    wall["choose"] -= wall["scan"]
    wall["receive"] -= wall["search"]
    if (
        len(scans) != len(choices)
        or len(child["prepare"]) != len(choices)
        or any(delay < 0 for delay in wall.values())
    ):
        raise ValueError("incomplete Clear profile")
    return wall, work


class OverlapProfile:
    """Attach clocks to existing callbacks without retaining pictures or regions."""

    def __init__(self):
        self.child = {}
        self.chunks = []

    async def decode(self, stream, ring, plan, emit, coverage, *, preview, **kwargs):
        self.child.clear()
        choices, receipts, scans, searches = [], [], [], []
        scan, refine = Scanner.scan, clear_tracks.refine

        async def timed_scan(scanner, frame, **options):
            if frame.stream != stream.key:
                return await scan(scanner, frame, **options)
            start = _us()
            result = await scan(scanner, frame, **options)
            scans.append((start, _us()))
            return result

        async def timed_search(*args, **options):
            start = _us()
            result = await refine(*args, **options)
            searches.append((start, _us()))
            return result

        async def choose(picture):
            start = _us()
            boxes = await preview.choose(picture)
            choices.append((picture.sequence, start, _us()))
            return boxes

        async def receive(picture):
            start = _us()
            await emit(picture)
            if len(receipts) < len(choices):
                receipts.append((picture.sequence, start, _us()))

        with (
            patch.object(Scanner, "scan", timed_scan),
            patch.object(clear_tracks, "refine", timed_search),
        ):
            await recovery.decode(
                stream,
                ring,
                plan,
                receive,
                coverage,
                preview=replace(preview, choose=choose),
                **kwargs,
            )
        self.chunks.append(account(self.child, choices, receipts, scans, searches))

    def report(self, replay):
        rows = []
        if not replay or not replay["complete"]:
            return rows
        for service, (wall, work) in zip(
            replay["service_ms"], self.chunks, strict=True
        ):
            # Includes packet supply and acknowledgements, codec setup,
            # scheduler gaps and final validation outside the timed calls.
            other = round(service * 1000) - sum(wall.values())
            if other < 0:
                raise ValueError("overlapping Clear delays")
            rows.append(
                {
                    "wall_ms": {
                        k: v / 1000 for k, v in dict(wall, other=other).items()
                    },
                    "work_ms": {k: v / 1000 for k, v in work.items()},
                }
            )
        return rows
