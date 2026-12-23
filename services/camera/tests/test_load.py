"""Synthetic monotonic time. Never open readers or create a detector."""

import unittest

from haven_camera.load import Load


class LoadTests(unittest.TestCase):
    def setUp(self):
        self.ms = 0
        self.load = Load(("a", "b", "c", "d"), lambda: self.ms / 1000)

    def test_expire_without_polling_and_keep_distinct_overlap_bursts(self):
        self.load.observe("a", 0, 1000)
        self.ms = 100
        self.load.observe("b", 100, 500)
        self.ms = 200
        self.load.observe("c", 200, 400)
        self.ms = 250
        self.load.observe("d", 250, 350)
        during = self.load.read()
        self.assertEqual(during["motion"]["current"], 4)
        self.assertEqual(during["motion"]["overlap_ms"], 150)
        self.ms = 600
        self.load.observe("b", 600, 700)
        self.ms = 1500
        result = self.load.read()
        self.assertEqual(result["outstanding"]["peak"], 0)
        self.assertEqual(result["motion"]["current"], 0)
        self.assertEqual(result["motion"]["overlaps"], 2)
        self.assertEqual(result["motion"]["overlap_ms"], 500)
        self.assertEqual(
            result["motion"]["bands"],
            {
                "one": {"entries": 3, "ms": 500},
                "two": {"entries": 3, "ms": 300},
                "three_plus": {"entries": 1, "ms": 200},
            },
        )
        self.assertEqual(result["cameras"]["b"]["motion_windows"], 2)
        self.assertEqual(result, self.load.read())
        self.assertEqual(during["motion"]["current"], 4)

    def test_renewal_stop_and_first_report_only_once_per_window(self):
        self.ms = 100
        self.load.observe("a", 70, 200)
        self.ms = 150
        self.load.observe("a", 70, 350)
        self.ms = 250
        self.load.reported("a")
        self.ms = 300
        self.load.reported("a")
        self.load.observe("a", None, 0)
        self.load.observe("b", 300, 400)
        self.ms = 500
        self.load.reported("b")  # Already silent.
        self.load.observe("a", 500, 800)
        self.load.reported("a")
        result = self.load.read()
        self.assertEqual(result["motion"]["bands"]["one"]["ms"], 300)
        self.assertEqual(result["motion"]["overlaps"], 0)
        self.assertEqual(result["cameras"]["a"]["motion_windows"], 2)
        self.assertEqual(
            result["cameras"]["a"]["first_report_ms"],
            {"samples": 2, "mean": 90, "max": 180},
        )
        self.assertEqual(
            result["cameras"]["b"]["first_report_ms"],
            {"samples": 0, "mean": None, "max": None},
        )

    def test_long_activity_uses_fixed_counters_and_weighted_clear_rate(self):
        camera = self.load.cameras["c"]
        for i in range(10000):
            self.ms = i
            self.load.observe("c", 0, i + 1000)
            camera.waits.add(i % 5)
        camera.chunk(20, 1, 2100)
        camera.chunk(10, 2, 1100)
        before = self.load.read()["cameras"]["c"]
        self.assertEqual(before["wait_ms"], {"samples": 10000, "mean": 2, "max": 4})
        self.assertEqual(before["motion_windows"], 1)
        self.assertEqual(before["clear_samples_s"], 10)
        self.assertEqual(before["clear_peak_backlog_ms"], 2100)
        self.assertIsNone(before["clear_finish_ms"]["max"])
        camera.finish.add(523)
        self.assertEqual(camera.read()["clear_finish_ms"]["mean"], 523)
        with self.assertRaises(KeyError):
            self.load.observe("unknown", 0, 1)
        self.assertEqual(len(self.load.cameras), 4)
        self.assertEqual(set(self.load.read({"c", "sensor"})["cameras"]), {"c"})
