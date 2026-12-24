"""A single stream epoch in RAM. Indexes and decode plans contain no pixel copies."""

from collections import Counter, OrderedDict
from typing import TYPE_CHECKING

from .video import Gap, Header, RingLimits, Timestamp, Video

if TYPE_CHECKING:
    from .recording import PacketQueue, Recording

MAX_PACKETS = 4096
TIMESTAMP_HOLE_MS = 1000


class PacketRing:
    """Keep complete decode prefixes. Never start in the middle of a GOP."""

    def __init__(self, limits: RingLimits):
        self.limits = limits
        self._packets: OrderedDict[int, Video] = OrderedDict()
        self._restarts: set[int] = set()
        self.recording: Recording | None = None
        self.waiting: PacketQueue | None = None
        self.size = 0
        self.counts: Counter[str] = Counter()
        self._need_key = True
        self._next_dts: int | None = None

    def __len__(self):
        return len(self._packets)

    @property
    def oldest_ms(self) -> int | None:
        """First retained keyframe in the stream's own presentation clock."""
        if self._packets:
            return next(iter(self._packets.values())).observed_ms
        return None

    @property
    def span_ms(self) -> int:
        """Clock span only. A drop within this range is still a coverage gap."""
        first = self.oldest_ms
        if first is None:
            return 0
        return max(0, next(reversed(self._packets.values())).observed_ms - first)

    def rewind_target(self, age_ms: int) -> tuple[int, int] | None:
        """Require a dependent frame to verify more than keyframe retention."""
        if self._packets:
            latest = next(reversed(self._packets.values())).observed_ms
            for item in reversed(self._packets.values()):
                age = latest - item.observed_ms
                if age >= age_ms and not item.sample.header.keyframe:
                    return item.observed_ms, age
        return None

    def clear(self):
        self._packets.clear()
        self._restarts.clear()
        self.size = 0
        self.discontinuity()

    def discontinuity(self):
        """Packets after a drop may depend on the missing reference."""
        self._need_key = True
        self._next_dts = None

    def _evict_group(self, reason: str):
        while self._packets:
            _, old = self._packets.popitem(last=False)
            self._restarts.discard(old.sequence)
            self.size -= old.size
            self.counts[reason] += 1
            if (
                self._packets
                and next(iter(self._packets.values())).sample.header.keyframe
            ):
                return
        # A running writer still owns the prefix. Keep checking DTS even
        # when a long group outlives the entire pre-roll ring.
        if self.recording is None and self.waiting is None:
            self.discontinuity()

    @property
    def expires_ms(self) -> int | None:
        if self._packets:
            first = next(iter(self._packets.values()))
            return first.sample.header.arrival_ms + self.limits.seconds * 1000
        return None

    def expire(self, now: int):
        while self._packets and self.expires_ms <= now:
            self._evict_group("expired")

    def append(self, item: Video, now: int):
        self.expire(now)
        h = item.sample.header
        if (
            item.size > self.limits.bytes
            or now - h.arrival_ms >= self.limits.seconds * 1000
        ):
            self.counts["rejected"] += 1
            self.discontinuity()
            return
        order = h.millis(h.pts if h.dts is None else h.dts)
        if self._next_dts is not None:
            # TCP cameras can report a nominal duration even on variable-rate
            # video. Tolerate bounded decode jitter only by explicit binding.
            # Never stretch presentation coverage or alignment tolerances.
            error = abs(order - self._next_dts)
            # Over TCP an uneven timestamp is the camera's pacing, not lost
            # video. Only a jump of a second or more means packets are missing.
            if error > max(self.limits.packet_jitter_ms, TIMESTAMP_HOLE_MS):
                self.counts["gap"] += 1
                self.discontinuity()
            elif error > self.limits.packet_jitter_ms:
                self.counts["uneven"] += 1
            elif error > 2:
                self.counts["jitter"] += 1
        while self.size + item.size > self.limits.bytes or len(self) >= MAX_PACKETS:
            self._evict_group("pressure")
        if self._need_key:
            if not h.keyframe:
                self.counts["missing_key"] += 1
                return
            # A drop immediately before a key need not leave a sequence hole.
            self._restarts.add(item.sequence)
        if self.recording is not None:
            self.recording.queue.offer(item, self._need_key)
        if self.waiting is not None:
            self.waiting.offer(item, self._need_key)
        self._need_key = False
        self._next_dts = order + h.duration_ms if h.duration_ms else None
        if not self._packets and not h.keyframe:
            self.counts["missing_key"] += 1
            return
        self._packets[item.sequence] = item
        self.size += item.size

    def __contains__(self, sequence: int) -> bool:
        return sequence in self._packets

    def retains(self, item: Timestamp) -> bool:
        packet = self._packets.get(item.sequence)
        return packet is not None and item.timestamp() == packet.timestamp()

    def _packet(self, sequence: int) -> Video | None:
        """Private input to masked recovery and unmasked-source recording."""
        return self._packets.get(sequence)

    def _pre_roll(self, start_ms: int):
        """All arrivals from the preceding key, including future reference frames."""
        first = next(
            (
                p.sequence
                for p in reversed(self._packets.values())
                if p.sample.header.keyframe and p.observed_ms <= start_ms
            ),
            None,
        )
        for seq, item in self._packets.items():
            if first is None or seq >= first:
                yield item, seq in self._restarts

    def by_arrival(self, at: int, *, key=False) -> tuple[Timestamp, Header] | None:
        """Uncorrected reader time for diagnostics only. Never use for alignment."""
        item = min(
            (p for p in self._packets.values() if not key or p.sample.header.keyframe),
            key=lambda p: abs(p.sample.header.arrival_ms - at),
            default=None,
        )
        if item is not None:
            return item.timestamp(), item.sample.header
        return None

    def replay_ends(self) -> dict[int, int]:
        """Project continuous presentation spans through the reader's clock slew."""
        ends = {}
        previous_seq, previous = None, None
        for seq, item in sorted(
            self._packets.items(), key=lambda pair: pair[1].observed_ms
        ):
            at = item.observed_ms
            h = item.sample.header
            ends[seq] = at + max(1, h.duration_ms)
            if previous and at == ends[previous_seq] + 1:
                before = previous.sample.header
                # The live reader can advance its offset 1 ms per second.
                # Only a measured PTS boundary in this epoch can prove that
                # millisecond belongs to the old picture. Never use jitter
                # tolerance, estimated cadence or fixture wall time as proof.
                if (
                    item.stream == previous.stream
                    and item.session is previous.session
                    and item.epoch == previous.epoch
                    and before.presentation_ms is None
                    and h.presentation_ms is None
                    and before.duration_ms > 0
                    and before.millis(before.pts) + before.duration_ms
                    == h.millis(h.pts)
                ):
                    ends[previous_seq] = at
            previous_seq, previous = seq, item
        return ends

    def covering_start(self, at: int) -> int:
        """Include the picture already on screen at a replay boundary, if known."""
        previous = max(
            (p for p in self._packets.values() if p.observed_ms <= at),
            key=lambda p: p.observed_ms,
            default=None,
        )
        if previous and at < self.replay_ends()[previous.sequence]:
            return previous.observed_ms
        return at

    def nearest(self, at: int, tolerance: int) -> int | None:
        """Return the closest presentation time, charging uncertainty to the budget."""
        item = min(
            self._packets.values(),
            key=lambda p: (abs(p.observed_ms - at), p.observed_ms),
            default=None,
        )
        if item is None or item.uncertainty_ms is None:
            return None
        if abs(item.observed_ms - at) + item.uncertainty_ms > tolerance:
            return None
        # A near frame on either side of an outage cannot fill the hole.
        previous = max(
            (p for p in self._packets.values() if p.observed_ms <= at),
            key=lambda p: p.observed_ms,
            default=None,
        )
        if previous is None:
            return None
        duration = previous.sample.header.duration_ms
        if duration and at >= previous.observed_ms + duration:
            return None
        if sum(p.observed_ms == item.observed_ms for p in self._packets.values()) != 1:
            return None
        return item.observed_ms

    def plan(self, start: int, end: int) -> list[tuple[int, bool]]:
        """Select by PTS, then walk backwards in DTS order to each needed key."""
        plan = []
        decoding = False
        for seq, item in reversed(self._packets.items()):
            wanted = start <= item.observed_ms < end
            if wanted or decoding:
                plan.append((seq, wanted))
                decoding = not item.sample.header.keyframe
        plan.reverse()
        return plan


def missing(start: int, end: int, intervals: list[tuple[int, int]]) -> list[Gap]:
    """Complement of actually decoded presentation intervals, including both ends."""
    gaps = []
    cursor = start
    for left, right in sorted(intervals):
        if left > cursor:
            gaps.append(Gap("missing", cursor, left))
        cursor = max(cursor, right)
    if cursor < end:
        gaps.append(Gap("missing", cursor, end))
    return gaps
