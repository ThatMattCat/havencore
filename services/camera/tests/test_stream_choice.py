"""Score synthetic scan outcomes without requiring weights or opening a stream."""

import unittest
from importlib.util import find_spec

EXTRAS = all(find_spec(name) for name in ("PIL", "numpy", "onnxruntime", "lap", "av"))
if EXTRAS:
    from stream_choice import summarize, trace_sample, walker

    from haven_camera.detection import Scan
    from haven_camera.motion import MotionWindow
    from haven_camera.settings import Activity
    from haven_camera.tracking import Tracker
    from haven_camera.tracking_replay import PRODUCER, START, box
    from haven_camera.video import Timestamp


@unittest.skipUnless(EXTRAS, "requires video and detection extras")
class PassTrace(unittest.TestCase):
    def replay(self, *frames):
        session = object()
        activity = MotionWindow(Activity(focus=True))
        tracker = Tracker("demo")
        rows, segments = [], set()
        for i, detections in enumerate(frames, 21):
            stamp = Timestamp(
                ("demo", "sub"), 1, i + 1, i * 100, START, START, 1, session
            )
            activity.observe(stamp, "local")
            reason = "quiet" if detections is None else "motion"
            views = [] if detections is None else [{"score": None}]
            scan = Scan(stamp, PRODUCER, reason, len(views), detections or ())
            row, segments = trace_sample(
                0.5, views, activity, scan, tracker.update(scan), segments
            )
            rows.append(row)
        return summarize(rows, 0.5)

    def test_missed_pass_keeps_skips_misses_and_below_start_separate(self):
        counts = self.replay(None, (), (box(0.5, score=0.55),), (box(0.2),), ())
        self.assertTrue(counts["missed_pass"])
        self.assertEqual(counts["visible"], 5)
        self.assertEqual(counts["unscanned"], 1)
        self.assertEqual(counts["missed"], 3)
        self.assertEqual(counts["below_start"], 1)
        self.assertEqual(counts["starts"], 0)
        self.assertEqual(counts["breaks"], 0)

    def test_quiet_preserves_a_segment_and_weak_breaks_it(self):
        strong = (box(0.5),)
        counts = self.replay(strong, None, strong, (box(0.5, score=0.55),), strong)
        self.assertFalse(counts["missed_pass"])
        self.assertEqual(counts["starts"], 1)
        self.assertEqual(counts["weak"], 1)
        self.assertEqual(counts["breaks"], 1)
        self.assertEqual(counts["confirmed"], 2)
        self.assertEqual(counts["eligible"], 1)

    def test_no_pause_keeps_the_same_moving_samples(self):
        moving = [walker(i, pause=False) for i in range(42, 78, 2)]
        self.assertEqual(moving[:12], [walker(i) for i in range(42, 66, 2)])
        self.assertEqual(len(set(moving[:12])), 12)
        self.assertEqual(moving[12:], [None] * 6)
