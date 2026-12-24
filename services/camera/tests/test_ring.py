"""Synthetic packet indexes, clock calibration, bounded memory and mask geometry."""

import unittest
from dataclasses import replace

from test_ingest import sample, stream

from haven_camera.ingest import Buffer, Limits, Supervisor
from haven_camera.masking import Mask
from haven_camera.ring import MAX_PACKETS, missing
from haven_camera.settings import Region
from haven_camera.video import Gap, RingLimits, Stream, Timing

CALIBRATED = Timing(delay_ms=0, uncertainty_ms=0)


def buffered(seconds=20, size=1024, timing=CALIBRATED):
    source = stream(role="main").model_copy(
        update={"ring": RingLimits(seconds=seconds, bytes=size), "timing": timing}
    )
    return Buffer(source, Limits(), 0)


def packet(at, key=True, pts=None, order=None, data=b"abcdef", duration=100):
    value = sample(
        at, pts, dts=at if order is None else order, data=data, params=b"info"
    )
    h = value.header.model_copy(update={"keyframe": key, "duration_ms": duration})
    return replace(value, header=h)


class RingTests(unittest.TestCase):
    def test_replay_accounts_only_for_proven_clock_slew(self):
        for pts, expected in ((1000, 1001), (1001, 1000)):
            with self.subTest(pts=pts):
                b = buffered()
                for t in range(0, 1000, 100):
                    b.push(packet(t), t)
                b.push(packet(1001, pts=pts, order=pts), 1001)
                self.assertEqual(b.ring._packet(11).observed_ms, 1001)
                self.assertEqual(b.ring.replay_ends()[10], expected)
                self.assertEqual(
                    b.ring.covering_start(1000), 900 if pts == 1000 else 1000
                )
                self.assertIsNone(b.ring.nearest(1000, 80))

    def test_bounded_variable_cadence_preserves_dependencies_not_coverage(self):
        b = buffered()
        b.ring.limits = RingLimits(seconds=20, bytes=1024, packet_jitter_ms=75)
        for t in [0, 40, 120, 159, 200, 317, 320]:
            b.push(packet(t, key=t == 0, duration=50), t)
        self.assertEqual(len(b.ring), 7)
        self.assertEqual(b.ring.rewind_target(160), (159, 161))
        self.assertIsNone(b.ring.rewind_target(320))
        self.assertIsNone(b.ring.nearest(110, 20))
        # Uneven pacing past the allowance is still continuous video.
        b.push(packet(446, False, duration=50), 446)
        self.assertEqual(b.ring.counts["uneven"], 1)
        self.assertEqual((b.ring.counts["gap"], len(b.ring)), (0, 8))
        # Only a timestamp hole of a second or more is missing video.
        b.push(packet(1700, False, duration=50), 1700)
        self.assertEqual(b.ring.counts["gap"], 1)
        self.assertEqual(b.ring.counts["missing_key"], 1)
        b.push(packet(1740, True, duration=50), 1740)
        self.assertEqual(len(b.ring), 9)
        self.assertEqual(b.ring.plan(1735, 1745), [(10, True)])

    def test_key_lookup_is_in_decode_order_without_unrelated_packets(self):
        b = buffered()
        for i, pts in enumerate((0, 300, 100, 200, 400, 700, 500, 600)):
            b.push(packet(i * 100, i % 4 == 0, pts), i * 100)
        self.assertEqual(b.pending_bytes, 0)
        self.assertEqual(b.ring.size, 80)
        self.assertEqual(b.ring.plan(500, 600), [(5, False), (6, False), (7, True)])
        self.assertEqual(b.ring.plan(300, 500), [(1, False), (2, True), (5, True)])
        self.assertEqual(b.ring.nearest(504, 5), 500)
        self.assertIsNone(b.ring.nearest(504, 4))

    def test_bytes_count_parameters_and_eviction_drops_orphaned_dependencies(self):
        b = buffered(size=35)
        for i in range(4):
            b.push(packet(i * 100, i % 2 == 0), i * 100)
            self.assertLessEqual(b.ring.size, 35)
        self.assertEqual(b.ring.size, 20)
        self.assertEqual(b.ring.counts["pressure"], 2)
        b.push(packet(400, data=bytes(32)), 400)
        b.push(packet(500, False), 500)
        self.assertEqual(b.ring.counts["rejected"], 1)
        self.assertEqual(b.ring.counts["missing_key"], 1)
        self.assertFalse(b.ring.plan(400, 600))
        b.push(packet(600), 600)
        self.assertEqual(b.ring.plan(600, 700), [(7, True)])
        b.reset("stall", 700)
        self.assertEqual((len(b.ring), b.ring.size), (0, 0))

    def test_packet_count_and_age_independently_bound_the_index(self):
        b = buffered(size=1024 * 1024)
        for i in range(MAX_PACKETS + 50):
            b.push(packet(i, duration=1), i)
        self.assertEqual(len(b.ring), MAX_PACKETS)
        self.assertEqual(b.ring.counts["pressure"], 50)
        b.ring.expire(20050)
        self.assertEqual(len(b.ring), MAX_PACKETS - 1)
        b.ring.expire(30000)
        self.assertEqual((b.ring.size, b.ring.expires_ms), (0, None))

    def test_loss_between_keys_and_clock_or_codec_change(self):
        b = buffered()
        b.push(packet(0), 0)
        b.push(packet(1200, False), 1200)
        self.assertEqual(b.ring.counts["gap"], 1)
        b.push(packet(1300), 1300)
        self.assertFalse(b.ring.plan(100, 1300))
        self.assertIsNone(b.ring.nearest(1290, 80))
        self.assertEqual(b.ring.plan(1300, 1400), [(3, True)])
        b.push(packet(1400, pts=9000, order=9000), 1400)
        self.assertEqual((b.epoch, len(b.ring)), (2, 1))
        # New codec headers alone keep the ring (see test_ingest). A new
        # picture size is a new stream.
        b.push(sample(1500, pts=9100, params=b"info", width=3), 1500)
        self.assertEqual((b.epoch, len(b.ring)), (3, 1))
        b.push(packet(1600, pts=15000, order=9200), 1600)
        self.assertEqual((b.epoch, len(b.ring), b.counts["stale"]), (3, 1, 1))
        self.assertEqual(
            missing(-100, 500, [(300, 400), (0, 100)]),
            [
                Gap("missing", -100, 0),
                Gap("missing", 100, 300),
                Gap("missing", 400, 500),
            ],
        )

    def test_align_unequal_delay_drift_jitter_and_unknown_age(self):
        b = buffered(timing=Timing(delay_ms=180, uncertainty_ms=4))
        sub = Buffer(
            stream().model_copy(
                update={"timing": Timing(delay_ms=20, uncertainty_ms=2)}
            ),
            Limits(),
            0,
        )
        for i in range(11):
            t = i * 1000
            arrival = t + 180 + i  # 1 ms/s of drift
            b.push(packet(arrival, pts=t, order=t, duration=1000), arrival)
            sub.push(sample(t + 20, t), t + 20)
        low = sub.take(10020)
        self.assertEqual((low.observed_ms, low.uncertainty_ms), (10000, 3))
        self.assertEqual(
            b.ring.nearest(low.observed_ms, 20 - low.uncertainty_ms), 10010
        )
        self.assertIsNone(b.ring.nearest(low.observed_ms, 18 - low.uncertainty_ms))
        b.push(packet(11300, pts=11000, order=11000), 11300)
        self.assertIsNone(b.ring.nearest(11010, 80))
        unknown = buffered(timing=None)
        unknown.push(packet(0), 0)
        self.assertIsNone(unknown.ring.nearest(0, 250))


class MaskTests(unittest.TestCase):
    def test_refuse_inconsistent_masks_or_raw_delivery_with_exclusions(self):
        masks = (Region(polygon=[[0, 0], [1, 0], [0, 1]]),)
        low = Stream(camera="test", role="sub", source=stream().source, masks=masks)
        with self.assertRaises(ValueError):
            Stream(camera="test", role="main", source=stream().source, masks=masks)
        with self.assertRaises(ValueError):
            Supervisor([low, buffered().stream])

    def test_concave_region_edge_thin_tip_and_resize(self):
        mask = Mask(
            (
                Region(
                    polygon=[
                        [0, 0],
                        [1, 0],
                        [1, 0.3],
                        [0.7, 0.3],
                        [0.7, 0.8],
                        [0.3, 0.8],
                        [0.3, 0.3],
                        [0, 0.3],
                    ]
                ),
                Region(polygon=[[0, 0.91], [1, 0.92], [0, 0.93]]),
            )
        )
        for n in (10, 20, 10):
            data = mask.apply(b"x" * (n * n * 3), n, n)
            row = n // 2
            self.assertEqual(data[row * n * 3 : row * n * 3 + 3], b"xxx")
            for x, y in ((0, 0), (n - 1, 0), (n // 2, row), (n // 2, int(n * 0.92))):
                start = (y * n + x) * 3
                self.assertEqual(data[start : start + 3], bytes(3))
        with self.assertRaises(ValueError):
            mask.apply(b"xxx", 2, 1)
