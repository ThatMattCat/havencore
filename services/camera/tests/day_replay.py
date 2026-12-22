"""24 virtual hours of reader load. No sockets, decoders, inference or wall-clock sleeps."""

from resource import RUSAGE_SELF, getrusage

from test_ingest import sample, stream
from test_ring import packet

from haven_camera.ingest import Buffer, Limits
from haven_camera.video import RingLimits

HOUR = 3_600_000
OUTAGE = 10_000
RING = RingLimits(seconds=20, bytes=20_000_000)


def run():
    readers = []
    for name in ("entry", "gate", "drive"):
        main = stream(name, "main").model_copy(update={"ring": RING})
        readers.append((Buffer(main, Limits(), 0), Buffer(stream(name), Limits(), 0)))

    for now in range(0, 24 * HOUR, 100):
        hour, offset = divmod(now, HOUR)
        sub = sample(now)
        for i, (video, preview) in enumerate(readers):
            # Rotate a 10 s outage. Exercise the same reset as a stalled decoder.
            if hour % 3 == i and 60_000 <= offset < 60_000 + OUTAGE:
                if offset == 63_000:
                    old = preview.pending[0]
                    video.reset("stall", now)
                    preview.reset("stall", now)
                    assert not video.ring.size and not preview.pending_bytes
                    assert not preview.current(old, now)
                continue
            if hour % 3 == i and offset == 60_000 + OUTAGE:
                assert not preview.push(sample(now - OUTAGE), now)
            video.push(packet(now, key=now % 1000 == 0, data=b"x" * 99_996), now)
            preview.push(sub, now)
            assert video.ring.size <= RING.bytes and len(preview.pending) <= 1
            if now % 500 == 0:
                # Consumer runs slower than sampling. It must get only fresh work.
                frame = preview.take(now)
                assert frame and 0 <= now - frame.observed_ms <= 100
            if offset == HOUR - 100:
                assert video.ring.size == RING.bytes
        if offset == HOUR - 100:
            print(
                "Hour",
                hour + 1,
                "peak RSS (Linux KiB)",
                getrusage(RUSAGE_SELF).ru_maxrss,
            )

    stalls = 24 // len(readers)
    covered = 24 * HOUR - stalls * OUTAGE
    for video, preview in readers:
        assert video.counts["received"] == preview.counts["received"] == covered // 100
        assert preview.counts["stale"] == stalls
        assert preview.counts["sampled_out"] == covered // 200
        for reader in (video, preview):
            assert len(reader.gaps) == stalls and reader.epoch == stalls + 1
            assert all(
                g.reason == "stall" and g.end_ms - g.start_ms == OUTAGE + 100
                for g in reader.gaps
            )
            reader.reset("stop", 24 * HOUR)
        # Each accepted preview was consumed, replaced, or flushed on reset.
        assert preview.counts["flushed"] == stalls + 1
        assert covered // 200 == (
            covered // 500 + preview.counts["overwritten"] + preview.counts["flushed"]
        )
        assert not video.ring.size and not preview.pending_bytes
        print(video.stream.camera, dict(video.counts), dict(preview.counts))


if __name__ == "__main__":
    run()
