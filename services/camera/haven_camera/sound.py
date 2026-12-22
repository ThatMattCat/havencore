"""Local CPU analysis. Only the disposable microphone worker handles PCM."""

from dataclasses import dataclass
from hashlib import sha256
from math import log10
from pathlib import Path

import numpy as np
import onnxruntime as ort

from .domain import Manifest
from .settings import Audio

RATE = 16_000
SIZE = 15_600
HOP = 7_680
MODEL_SHA256 = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"

# Indices from Google's yamnet_class_map.csv. Never return the full vector,
# arbitrary top classes, embeddings or spectrograms.
INDICES = {
    "knock": (353,),
    "bark": (70, 73),
    "impact": (454, 455, 460, 463),
    "alarm": (304, 382, 390, 393, 394),
    "horn": (302, 312),
}
INTERFERENCE = {"wind": (277, 279), "rain": (283, 284, 285), "echo": (506,)}


class Yamnet:
    manifest = Manifest(
        "yamnet",
        1,
        (*INDICES, "glass_break"),
        "float32 mono 15600 samples at 16 kHz",
        "audio/v1",
        model_checksum=MODEL_SHA256,
        required_devices=("cpu",),
    )

    def __init__(self, path: Path):
        with path.open("rb") as stream:
            graph = stream.read(16_093_603 + 1)
        if sha256(graph).hexdigest() != MODEL_SHA256:
            raise ValueError("incorrect YAMNet checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            graph, options, providers=["CPUExecutionProvider"]
        )

    def healthy(self):
        return self.session.get_providers() == ["CPUExecutionProvider"]

    def scores(self, samples):
        (scores,) = self.session.run(["output_0"], {"waveform": samples})
        if scores.shape != (1, 521) or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("invalid YAMNet scores")
        return scores[0]


@dataclass
class Trigger:
    streak: int = 0
    latched: bool = False
    ready_ms: int = 0

    def step(self, audio, end_ms, *, high, released):
        if released:
            self.latched = False
        self.streak = self.streak + 1 if high else 0
        if self.latched or self.streak < audio.persistence:
            return False
        # An onset inside the cooldown cannot fire later just by persisting.
        self.latched = True
        if end_ms < self.ready_ms:
            return False
        self.ready_ms = end_ms + 1000 * audio.cooldown_s
        return True


class Analyzer:
    """Consumes mutable resampled blocks. Retain only the next window's overlap."""

    def __init__(self, audio: Audio, classifier):
        if not audio.enabled or not audio.classes:
            raise ValueError("microphone disabled")
        self.audio, self.classifier = audio, classifier
        self.triggers = {label: Trigger() for label in audio.classes}
        self.samples = np.zeros(SIZE, dtype=np.float32)
        self.used = self.total = 0
        self.floor = None
        self.stopped = False

    def stop(self):
        self.stopped = True
        self.samples.fill(0)
        self.used = 0
        self.floor = None
        self.triggers.clear()

    def feed(self, block):
        results = []
        try:
            if self.stopped:
                return results
            while block.size:
                n = min(SIZE - self.used, block.size)
                self.samples[self.used : self.used + n] = block[:n]
                block[:n].fill(0)
                block = block[n:]
                self.used += n
                self.total += n
                if self.used == SIZE:
                    end_ms = self.total * 1000 // RATE
                    flag, scores = self._classify(end_ms)
                    self.samples[:-HOP] = self.samples[HOP:]
                    self.samples[-HOP:].fill(0)
                    self.used -= HOP
                    results.append((end_ms, flag, scores))
            return results
        except Exception:
            self.stop()
            raise
        finally:
            block.fill(0)

    def _classify(self, end_ms):
        samples = self.samples
        if not np.isfinite(samples).all():
            raise ValueError("invalid PCM")
        # Measure RMS relative to digital full scale in 5 ms bins. A short
        # impulse need not dominate the average across an entire second.
        bins = samples.reshape(-1, RATE // 200)
        power = np.einsum("ij,ij->i", bins, bins) / bins.shape[1]
        level = max(-70.0, 10 * log10(max(float(power.mean()), 1e-10)))
        flag = None
        scores = {}
        if np.count_nonzero(np.abs(samples) >= 0.999) >= SIZE // 100:
            flag = "clipping"
        elif power.max() < 1e-7:
            flag = "silence"
        else:
            vector = self.classifier.scores(samples)
            for name, indices in INTERFERENCE.items():
                if max(vector[i] for i in indices) >= 0.2:
                    flag = name
                    break
            scores = {
                name: float(max(vector[i] for i in indices))
                for name, indices in INDICES.items()
            }
            # Require both glass and shattering, not a glass clink alone.
            scores["glass_break"] = float(min(vector[435], vector[437]))

        floor = self.floor
        if flag not in ("clipping", "echo"):
            # Follow a falling floor quickly but limit upward drift during an event.
            self.floor = (
                level if floor is None else floor + min(0.5, (level - floor) * 0.25)
            )
        if flag or floor is None:
            for trigger in self.triggers.values():
                trigger.streak = 0
                if flag == "silence":
                    trigger.latched = False
            return flag or "warming", {}

        # The quietest of the required number of active bins sets the rise.
        count = self.audio.duration_ms // 5
        active = np.partition(power, -count)[-count]
        rise = 10 * log10(max(float(active), 1e-10)) - floor
        hits = {}
        for label, trigger in self.triggers.items():
            if label == "loud_change":
                # An independent level fact, never a guessed semantic label.
                score = min(1.0, max(0.0, rise / 60))
                high = rise >= self.audio.loud_db
                released = rise < self.audio.loud_db - 3
            else:
                score = scores[label]
                high = rise >= self.audio.rise_db and score >= self.audio.min_score
                released = (
                    rise < self.audio.rise_db - 3 or score < self.audio.min_score * 0.7
                )
            if trigger.step(self.audio, end_ms, high=high, released=released):
                hits[label] = score
        if len(hits) > 1:
            hits.pop("loud_change", None)
        return "clear", hits
