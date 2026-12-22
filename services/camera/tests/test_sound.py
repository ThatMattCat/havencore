"""Generated PCM and injected AudioSet scores, with no recording or device."""

import os
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import Mock

from haven_camera.scenario import SOUNDS
from haven_camera.settings import Audio

EXTRAS = all(find_spec(name) for name in ("numpy", "onnxruntime"))
YAMNET = os.environ.get("HAVEN_CAMERA_TEST_YAMNET")
if EXTRAS:
    import numpy as np

    from haven_camera.sound import HOP, RATE, SIZE, Analyzer, Yamnet


@unittest.skipUnless(EXTRAS, "requires detection extra")
class SoundTests(unittest.TestCase):
    def analyzer(self, classes=SOUNDS, **options):
        self.vector = np.zeros(521)
        self.classifier = Mock()
        self.classifier.scores.return_value = self.vector
        config = Audio(enabled=True, classes=list(classes), **options)
        analyzer = Analyzer(config, self.classifier)
        self.addCleanup(analyzer.stop)
        self.assertEqual(analyzer.feed(np.zeros(SIZE)), [(975, "silence", {})])
        self.classifier.scores.assert_not_called()
        return analyzer

    def test_only_selected_classes_and_no_ambiguous_glass(self):
        for label, indices in [
            ("knock", [353]),
            ("bark", [70]),
            ("impact", [454]),
            ("alarm", [382]),
            ("horn", [302]),
            ("glass_break", [435, 437]),
        ]:
            with self.subTest(label=label):
                a = self.analyzer()
                self.vector[indices] = 0.8
                self.assertEqual(
                    a.feed(np.full(HOP, 0.2)), [(1455, "clear", {label: 0.8})]
                )
        for index in (0, 70, 344, 435, 437, 520):
            a = self.analyzer(["knock", "glass_break"])
            self.vector[index] = 0.95
            self.assertEqual(a.feed(np.full(HOP, 0.2))[0][2], {})

    def test_weather_echo_and_clipping_suppress_class_and_level(self):
        for index, flag in [
            (277, "wind"),
            (279, "wind"),
            (283, "rain"),
            (285, "rain"),
            (506, "echo"),
        ]:
            with self.subTest(flag=flag):
                a = self.analyzer()
                self.vector[[index, 353]] = 0.9
                self.assertEqual(
                    a.feed(np.full(2 * HOP, 0.2)), [(1455, flag, {}), (1935, flag, {})]
                )
        a = self.analyzer()
        self.assertEqual(a.feed(np.ones(HOP)), [(1455, "clipping", {})])
        self.classifier.scores.assert_not_called()

    def test_ambient_level_duration_and_unclassified_change(self):
        a = self.analyzer(["loud_change"], duration_ms=30)
        short = np.zeros(HOP)
        short[:320] = 0.5
        self.assertFalse(a.feed(short)[0][2])
        self.vector[0] = 1.0  # no speech class in the output
        hits = a.feed(np.full(HOP, 0.25))[0][2]
        self.assertEqual(list(hits), ["loud_change"])
        self.assertTrue(0 < hits["loud_change"] <= 1)
        # Steady ambient noise, then a rise below the configured threshold.
        a = Analyzer(
            Audio(enabled=True, classes=["loud_change"], loud_db=24), self.classifier
        )
        self.addCleanup(a.stop)
        self.assertEqual(a.feed(np.full(SIZE, 0.05)), [(975, "warming", {})])
        self.assertFalse(a.feed(np.full(HOP, 0.2))[0][2])

    def test_persistence_hysteresis_cooldown_and_independent_classes(self):
        a = self.analyzer(["bark", "impact"], persistence=2, cooldown_s=3)

        def step(bark, impact=0):
            self.vector[70], self.vector[455] = bark, impact
            return a.feed(np.full(HOP, 0.3))[0][2]

        self.assertFalse(step(0.8))
        self.assertFalse(step(0.45))
        self.assertFalse(step(0.8))
        self.assertEqual(step(0.7, 0.8), {"bark": 0.7})
        self.assertEqual(step(0, 0.8), {"impact": 0.8})
        # Second bark too soon. Holding through expiry must not retrigger.
        for _ in range(9):
            self.assertFalse(step(0.9))
        for score in (0.4, 0.9, 0.9, 0.1, 0.9):
            self.assertFalse(step(score))
        self.assertEqual(step(0.9), {"bark": 0.9})

    def test_partial_blocks_overwrite_and_stop_erases_overlap_and_rejects_work(self):
        with self.assertRaises(ValueError):
            Analyzer(Audio(enabled=False, classes=["knock"]), Mock())
        a = self.analyzer()
        first = np.full(HOP - 1, 0.2)
        self.assertFalse(a.feed(first))
        self.assertFalse(first.any())
        self.assertEqual(a.feed(np.ones(1))[0][0], 1455)
        retained = self.classifier.scores.call_args.args[0]
        self.assertTrue(retained[: SIZE - HOP].any())
        self.assertFalse(retained[SIZE - HOP :].any())
        a.stop()
        self.assertFalse(retained.any())
        self.assertEqual(a.used, 0)
        self.assertFalse(a.triggers)
        late = np.ones(SIZE)
        self.assertFalse(a.feed(late))
        self.assertFalse(late.any())
        self.classifier.scores.assert_called_once()

    def test_inference_error_clears_every_buffer(self):
        a = self.analyzer()
        self.classifier.scores.side_effect = RuntimeError
        block = np.full(SIZE, 0.3)
        with self.assertRaises(RuntimeError):
            a.feed(block)
        self.assertFalse(block.any() or a.samples.any())
        self.assertTrue(a.stopped)

    def test_wrong_checksum(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "yamnet.onnx"
            path.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "checksum"):
                Yamnet(path)

    @unittest.skipUnless(
        YAMNET, "set HAVEN_CAMERA_TEST_YAMNET for the pinned CPU model"
    )
    def test_pinned_cpu_model_on_generated_decay_and_alarm(self):
        model = Yamnet(Path(YAMNET))
        self.assertTrue(model.healthy())
        self.assertEqual(set(model.manifest.classes) | {"loud_change"}, set(SOUNDS))
        t = np.arange(SIZE) / RATE
        phase = (t + 0.09) % 0.7
        angle = 2 * np.pi * 270 * phase
        decay = (
            0.4
            * np.exp(-130 * phase)
            * (
                np.sin(angle)
                + 0.5 * np.sin(1.7 * angle)
                + np.random.default_rng(1).normal(0, 0.15, SIZE)
            )
        )
        tone = (phase < 0.35) * 0.4 * np.sin(2 * np.pi * 550 * t)
        for samples, label in ((decay, "knock"), (tone, "alarm")):
            a = Analyzer(Audio(enabled=True, classes=["knock", "alarm"]), model)
            self.addCleanup(a.stop)
            results = a.feed(np.concatenate([np.zeros(3 * HOP), samples]))
            (hit,) = [scores for _, _, scores in results if scores]
            self.assertGreater(hit[label], 0.5)
