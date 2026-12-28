"""The sound test, with generated sound and video and a stand-in model. No camera."""

import asyncio
import functools
import hashlib
import inspect
import io
import json
import os
import re
import struct
import tempfile
import threading
import time
import unittest
from contextlib import asynccontextmanager
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import av
import numpy as np
from asgi import call
from pydantic import SecretStr

from haven_camera import decoder, ingest, live, sound
from haven_camera import sound_media as media
from haven_camera.ingest import Supervisor
from haven_camera.sound import HOP, RATE, SIZE, Analyzer, Rules
from haven_camera.video import Stream
from haven_camera.yamnet_classes import NAMES

YAMNET = os.environ.get("HAVEN_CAMERA_TEST_YAMNET")
# Where the generated stream's own clock starts, and the wall clock then.
ORIGIN = 5000.0
WALL = 1_800_000_000.0
# The real YAMNet class map, by index, for every class the test listens for.
REAL = {
    6: "Shout", 7: "Bellow", 8: "Whoop", 9: "Yell", 10: "Children shouting", 11: "Screaming",
    19: "Crying, sobbing", 20: "Baby cry, infant cry", 22: "Wail, moan",
    69: "Dog", 70: "Bark", 72: "Howl", 73: "Bow-wow", 74: "Growling", 277: "Wind", 279: "Wind noise (microphone)", 283: "Rain",
    284: "Raindrop", 285: "Rain on surface", 302: "Vehicle horn, car horn, honking", 304: "Car alarm",
    312: "Air horn, truck horn", 353: "Knock", 382: "Alarm", 390: "Siren",
    393: "Smoke detector, smoke alarm", 394: "Fire alarm", 435: "Glass", 437: "Shatter",
    280: "Thunderstorm", 281: "Thunder", 306: "Skidding", 307: "Tire squeal", 329: "Aircraft",
    330: "Aircraft engine", 331: "Jet engine", 333: "Helicopter", 334: "Fixed-wing aircraft, airplane",
    340: "Lawn mower", 341: "Chainsaw", 352: "Slam", 418: "Power tool", 420: "Explosion",
    421: "Gunshot, gunfire", 426: "Fireworks", 427: "Firecracker", 428: "Burst, pop", 434: "Crack",
    464: "Breaking",
    454: "Thump, thud", 455: "Thunk", 460: "Bang", 463: "Smash, crash", 506: "Echo",
}


class Fake:
    """A stand-in for YAMNet: the test sets the scores of the next windows."""

    def __init__(self):
        self.vector = np.zeros(521, dtype=np.float32)
        self.calls = 0

    def scores(self, samples):
        self.calls += 1
        return self.vector


class ByLoudness:
    """A stand-in that hears a bark in a peak near 0.3 and a scream in one near 0.5."""

    def scores(self, samples):
        vector = np.zeros(521, dtype=np.float32)
        peak = float(np.abs(samples).max())
        if 0.25 < peak < 0.35:
            vector[70] = 0.9
        elif peak > 0.45:
            vector[11] = 0.8
        vector[0] = 0.3
        return vector


class ClassMap(unittest.TestCase):
    def test_the_names_are_the_real_class_map(self):
        self.assertEqual((len(NAMES), NAMES[0], NAMES[520]), (521, "Speech", "Field recording"))
        # The display_name column of yamnet_class_map.csv, joined by newlines.
        self.assertEqual(
            hashlib.sha256("\n".join(NAMES).encode()).hexdigest(),
            "16407690f6cf6da15545f245863b6a7059ef931f803a0834b8a7205bb01ccfa2",
        )

    def test_every_index_is_the_class_it_is_used_as(self):
        used = [i for found in sound.INDICES.values() for i in found]
        used += [*sound.GLASS, *sound.KNOWN_NOISE, *(i for found in sound.INTERFERENCE.values() for i in found)]
        self.assertEqual(sorted(used), sorted(REAL))
        for index, name in REAL.items():
            self.assertEqual(NAMES[index], name)
        named = {label: [NAMES[i] for i in found] for label, found in sound.INDICES.items()}
        self.assertEqual(named, {
            "knock": ["Knock"],
            "bark": ["Dog", "Bark", "Howl", "Bow-wow", "Growling"],
            "impact": ["Slam", "Crack", "Thump, thud", "Thunk", "Bang", "Smash, crash", "Breaking"],
            "bang": ["Explosion", "Gunshot, gunfire", "Fireworks", "Firecracker", "Burst, pop"],
            "alarm": ["Car alarm", "Alarm", "Siren", "Smoke detector, smoke alarm", "Fire alarm"],
            "horn": ["Vehicle horn, car horn, honking", "Air horn, truck horn"],
            "skid": ["Skidding", "Tire squeal"],
            "shout": ["Shout", "Bellow", "Whoop", "Yell", "Children shouting"],
            "scream": ["Screaming"],
            "cry": ["Crying, sobbing", "Baby cry, infant cry", "Wail, moan"],
        })
        self.assertEqual([NAMES[i] for i in sound.GLASS], ["Glass", "Shatter"])
        self.assertEqual(sound.CLASSES, (
            "knock", "bark", "impact", "bang", "alarm", "horn", "skid", "shout", "scream", "cry",
            "glass_break", "loud_change",
        ))

    def test_the_defaults_are_the_old_ones(self):
        rules = Rules()
        self.assertEqual((rules.min_score, rules.rise_db, rules.loud_db, rules.cooldown_s), (0.5, 6, 24, 5))
        self.assertEqual((sound.GAP_S, sound.KEEP, sound.BEFORE_S, sound.AFTER_S), (30, 300, 10, 10))
        self.assertFalse(sound.ENABLED)


class Analysis(unittest.TestCase):
    def analyzer(self, **rules):
        """An analyzer that has heard one silent window, so it has a floor."""
        self.model = Fake()
        analyzer = Analyzer(self.model, Rules(**rules))
        (row,) = analyzer.feed(np.zeros(SIZE, dtype=np.float32), 100.0)
        self.assertEqual((row["state"], row["hits"], self.model.calls), ("silence", {}, 0))
        self.assertAlmostEqual(row["t"], 100.0 + SIZE / RATE / 2)
        return analyzer

    def heard(self, analyzer, level=0.2, hops=1):
        rows = analyzer.feed(np.full(hops * HOP, level, dtype=np.float32), analyzer.next)
        self.assertEqual(len(rows), hops)
        return rows[-1]

    def test_each_class_is_heard_by_its_own_indices(self):
        for label, indices in [
            ("knock", [353]), ("bark", [70]), ("bark", [73]), ("impact", [454]), ("impact", [463]),
            ("alarm", [382]), ("alarm", [393]), ("horn", [302]), ("horn", [312]),
            ("shout", [6]), ("shout", [7]), ("shout", [8]), ("shout", [9]), ("shout", [10]),
            ("scream", [11]), ("glass_break", [435, 437]),
            ("bark", [69]), ("bark", [74]), ("impact", [352]), ("impact", [464]),
            ("bang", [421]), ("bang", [426]), ("skid", [306]), ("skid", [307]), ("cry", [19]), ("cry", [22]),
        ]:
            with self.subTest(label=label, indices=indices):
                a = self.analyzer()
                self.model.vector[indices] = 0.8
                row = self.heard(a)
                self.assertEqual(list(row["hits"]), [label])
                self.assertAlmostEqual(row["hits"][label], 0.8, places=5)
                self.assertEqual(sorted(row["scores"]), sorted(sound.CLASSES))
                self.assertEqual(row["scores"][label], 0.8)

    def test_other_sounds_are_only_a_loud_change(self):
        # Speech, an engine knocking, glass without shattering and shattering alone.
        for index in (0, 344, 435, 437, 520):
            with self.subTest(index=index):
                a = self.analyzer()
                self.model.vector[index] = 0.95
                row = self.heard(a)
                self.assertEqual(list(row["hits"]), ["loud_change"])
                self.assertTrue(0 < row["hits"]["loud_change"] <= 1)

    def test_the_top_five_classes_are_named(self):
        a = self.analyzer()
        self.model.vector[[70, 0, 69, 73, 300, 5]] = [0.9, 0.5, 0.4, 0.3, 0.2, 0.1]
        row = self.heard(a)
        self.assertEqual([t["name"] for t in row["top"]], ["Bark", "Speech", "Dog", "Bow-wow", "Motor vehicle (road)"])
        self.assertEqual([t["score"] for t in row["top"]], [0.9, 0.5, 0.4, 0.3, 0.2])

    def test_wind_rain_and_echo_are_noted_and_suppress_nothing(self):
        for index, flag in [(277, "wind"), (279, "wind"), (283, "rain"), (285, "rain"), (506, "echo")]:
            with self.subTest(flag=flag):
                a = self.analyzer()
                self.model.vector[[index, 353]] = 0.9
                row = self.heard(a)
                self.assertEqual((list(row["hits"]), row["interference"]), (["knock"], flag))
        a = self.analyzer()
        self.model.vector[353] = 0.9
        self.assertIsNone(self.heard(a)["interference"])

    def test_clipping_is_noted_and_still_judged(self):
        a = self.analyzer()
        self.model.vector[460] = 0.7
        row = self.heard(a, level=1.0)
        self.assertEqual((list(row["hits"]), row["interference"]), (["impact"], "clipping"))
        self.assertEqual(self.model.calls, 1)

    def test_the_floor_follows_the_ambient_level_and_a_class_needs_a_rise(self):
        self.model = Fake()
        a = Analyzer(self.model, Rules())
        (first,) = a.feed(np.full(SIZE, 0.05, dtype=np.float32), 0.0)
        self.assertEqual((first["state"], first["floor"], first["hits"]), ("warming", None, {}))
        self.assertAlmostEqual(first["level"], -26.0, delta=0.1)
        self.model.vector[70] = 0.9
        # A bark that is no louder than the yard is not heard.
        for _ in range(4):
            row = self.heard(a, level=0.05)
            self.assertEqual((row["state"], row["hits"]), ("clear", {}))
            self.assertAlmostEqual(row["floor"], -26.0, delta=0.1)
            self.assertAlmostEqual(row["rise"], 0.0, delta=0.2)
        # 3.5 dB over the floor is under the 6 dB a class needs.
        self.assertEqual(self.heard(a, level=0.075)["hits"], {})
        # 12 dB over it is heard, as a bark and not also as a loud change.
        row = self.heard(a, level=0.2)
        self.assertEqual(list(row["hits"]), ["bark"])
        self.assertAlmostEqual(row["rise"], 12.0, delta=1.0)
        self.assertAlmostEqual(row["level"], -17.0, delta=3.5)
        # The floor rises by at most half a decibel a window and falls fast.
        before = a.floor
        self.heard(a, level=0.2)
        self.assertAlmostEqual(a.floor - before, 0.5, delta=0.01)
        self.heard(a, level=0.001, hops=12)
        self.assertLess(a.floor, -50)

    def test_a_loud_change_needs_its_own_rise_and_no_class(self):
        self.model = Fake()
        a = Analyzer(self.model, Rules(loud_db=24))
        a.feed(np.full(SIZE, 0.05, dtype=np.float32), 0.0)
        self.assertEqual(self.heard(a, level=0.2)["hits"], {})  # 12 dB
        a = Analyzer(self.model, Rules())
        a.feed(np.full(SIZE, 0.01, dtype=np.float32), 0.0)
        row = self.heard(a, level=0.2)  # 26 dB over the floor, 24 needed
        self.assertEqual(list(row["hits"]), ["loud_change"])
        self.assertAlmostEqual(row["hits"]["loud_change"], row["rise"] / 60, delta=0.01)
        # A rise too short to fill the 20 ms that are measured is not one.
        a = Analyzer(self.model, Rules())
        a.feed(np.full(SIZE, 0.01, dtype=np.float32), 0.0)
        short = np.full(HOP, 0.01, dtype=np.float32)
        short[:160] = 0.5  # 10 ms
        self.assertEqual(a.feed(short, a.next)[0]["hits"], {})

    def test_a_known_noise_is_not_a_loud_change_but_a_class_still_counts(self):
        for index in sound.KNOWN_NOISE:
            with self.subTest(noise=NAMES[index]):
                self.model = Fake()
                a = Analyzer(self.model, Rules())
                a.feed(np.full(SIZE, 0.01, dtype=np.float32), 0.0)
                self.model.vector[index] = 0.25
                self.assertEqual(self.heard(a, level=0.2)["hits"], {})
        # Under 0.2 the noise explains nothing, and a class is heard over it.
        self.model = Fake()
        a = Analyzer(self.model, Rules())
        a.feed(np.full(SIZE, 0.01, dtype=np.float32), 0.0)
        self.model.vector[331] = 0.15
        self.assertEqual(list(self.heard(a, level=0.2)["hits"]), ["loud_change"])
        self.model = Fake()
        a = Analyzer(self.model, Rules())
        a.feed(np.full(SIZE, 0.01, dtype=np.float32), 0.0)
        self.model.vector[331], self.model.vector[421] = 0.9, 0.8
        self.assertEqual(list(self.heard(a, level=0.2)["hits"]), ["bang"])

    def test_a_class_fires_once_then_waits_out_its_cooldown(self):
        # After silence every sound is a loud change too: leave that class out here.
        a = self.analyzer(cooldown_s=3, persistence=2, loud_db=200)

        def step(bark, impact=0.0):
            self.model.vector[70], self.model.vector[455] = bark, impact
            return self.heard(a, level=0.3)["hits"]

        self.assertFalse(step(0.8))  # the first of the two windows it needs
        self.assertFalse(step(0.45))
        self.assertFalse(step(0.8))
        self.assertEqual(list(step(0.7, 0.8)), ["bark"])
        self.assertEqual(list(step(0, 0.8)), ["impact"])  # each class on its own
        # A second bark too soon. Holding on through the cooldown must not fire.
        for _ in range(9):
            self.assertFalse(step(0.9))
        for score in (0.4, 0.9, 0.9, 0.1, 0.9):
            self.assertFalse(step(score))
        self.assertEqual(list(step(0.9)), ["bark"])

    def test_missing_sound_is_never_joined_into_one_window(self):
        a = self.analyzer()
        self.model.vector[353] = 0.9
        self.assertEqual(a.feed(np.full(HOP - 1, 0.2, dtype=np.float32), a.next), [])
        # Five seconds are missing: the window starts again.
        self.assertEqual(a.feed(np.full(HOP, 0.2, dtype=np.float32), a.next + 5), [])
        self.assertEqual((a.holes, a.used), (1, HOP))
        (row,) = a.feed(np.full(SIZE - HOP, 0.2, dtype=np.float32), a.next)
        self.assertEqual(list(row["hits"]), ["knock"])

    def test_bad_pcm_is_an_error_for_the_caller(self):
        a = self.analyzer()
        with self.assertRaises(ValueError):
            a.feed(np.full(HOP, np.nan, dtype=np.float32), a.next)

    def test_a_wrong_model_file_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "yamnet.onnx"
            path.write_bytes(b"not a model")
            with self.assertRaisesRegex(ValueError, "checksum"):
                sound.Yamnet(path)
            found = sound.Sound(Path(tmp) / "s", enabled=True, model=path)
            self.assertIsNone(found.classifier)
            self.assertIn("checksum", found.model_error)
            self.assertEqual(found.state()["model"]["loaded"], False)

    @unittest.skipUnless(YAMNET, "set HAVEN_CAMERA_TEST_YAMNET to the pinned model")
    def test_the_pinned_model_hears_a_generated_knock_and_alarm(self):
        model = sound.Yamnet(Path(YAMNET))
        t = np.arange(SIZE) / RATE
        phase = (t + 0.09) % 0.7
        angle = 2 * np.pi * 270 * phase
        noise = np.random.default_rng(1).normal(0, 0.15, SIZE)
        decay = 0.4 * np.exp(-130 * phase) * (np.sin(angle) + 0.5 * np.sin(1.7 * angle) + noise)
        tone = (phase < 0.35) * 0.4 * np.sin(2 * np.pi * 550 * t)
        for samples, label in ((decay, "knock"), (tone, "alarm")):
            a = Analyzer(model, Rules())
            pcm = np.concatenate([np.zeros(3 * HOP), samples]).astype(np.float32)
            hits = [row["hits"] for row in a.feed(pcm, 0.0) if row["hits"]]
            self.assertGreater(hits[0][label], 0.5)


# Generated media: H.264 with a key frame every four seconds, as the Duo 2 sends, and AAC.


def frame(tick, width=96, height=64):
    picture = av.VideoFrame(width, height, "yuv420p")
    for i, plane in enumerate(picture.planes):
        plane.update(bytes([128 if i else (tick * 3) % 200 + 32]) * plane.buffer_size)
    picture.pts = tick
    return picture


@functools.lru_cache
def video(seconds, fps=10, gop=40, width=96, height=64):
    """(what a start message says, [(seconds, head, data)]) of generated H.264."""
    codec = av.CodecContext.create("libx264", "w")
    codec.width, codec.height, codec.pix_fmt = width, height, "yuv420p"
    codec.time_base = Fraction(1, fps)
    codec.options = {"preset": "ultrafast", "tune": "zerolatency", "g": str(gop), "bf": "0"}
    codec.thread_count = 1
    step, first = 90000 // fps, round(ORIGIN * 90000)
    rows = []
    for tick in [*range(int(seconds * fps)), None]:
        for packet in codec.encode(None if tick is None else frame(tick, width, height)):
            head = {"k": "v", "pts": first + packet.pts * step, "dts": first + packet.dts * step, "dur": step,
                    "key": bool(packet.is_keyframe)}
            rows.append((packet.dts / fps, head, bytes(packet)))
    info = {"codec": "h264", "num": 1, "den": 90000, "width": width, "height": height, "extra": ""}
    return info, rows


def tone(seconds, rate=RATE, pitch=440.0):
    return 0.2 * np.sin(2 * np.pi * pitch * np.arange(int(seconds * rate)) / rate)


@functools.lru_cache
def audio(seconds, rate=RATE, codec_name="aac", quiet_until=0.0):
    """(what a start message says, [(seconds, head, data)]) of generated audio.

    A tone, 20 dB quieter until `quiet_until`.
    """
    codec = av.CodecContext.create(codec_name, "w")
    codec.sample_rate, codec.layout = rate, "mono"
    codec.format = "fltp" if codec_name == "aac" else "s16"
    codec.time_base = Fraction(1, rate)
    codec.open()
    size = codec.frame_size or 320
    pcm, first = tone(seconds, rate), round(ORIGIN * rate)
    pcm[: int(quiet_until * rate)] *= 0.1
    rows = []
    for at in [*range(0, len(pcm) - size + 1, size), None]:
        sent = None
        if at is not None:
            piece = pcm[None, at : at + size]
            if codec_name == "aac":
                sent = av.AudioFrame.from_ndarray(piece.astype(np.float32), format="fltp", layout="mono")
            else:
                sent = av.AudioFrame.from_ndarray((piece * 32767).astype(np.int16), format="s16", layout="mono")
            sent.sample_rate, sent.pts, sent.time_base = rate, at, Fraction(1, rate)
        for packet in codec.encode(sent):
            if packet.pts >= 0:  # the encoder's own lead-in is not sound
                head = {"k": "a", "pts": first + packet.pts, "dts": first + packet.dts, "dur": packet.duration}
                rows.append((packet.pts / rate, head, bytes(packet)))
    info = {"codec": codec_name, "num": 1, "den": rate, "rate": rate, "channels": 1,
            "extra": (codec.extradata or b"").hex()}
    return info, rows


def blob(seen, heard=None, start=0.0, end=1e9, lead=0.0):
    """What the clip writer reads: a start message, then packets in time order.

    `lead` is how long before the first picture the sound begins.
    """
    rows = [r for r in seen[1] if start <= r[0] < end]
    rows += [r for r in heard[1] if start - lead <= r[0] < end] if heard else []
    rows.sort(key=lambda r: r[0])
    parts = [media.pack({"k": "start", "video": seen[0], "audio": heard[0] if heard else None})]
    return b"".join(parts + [media.pack(head, data) for _, head, data in rows])


def look(path):
    """What a player would find in a clip."""
    raw = Path(path).read_bytes()
    found = {"faststart": 0 < raw.find(b"moov") < raw.find(b"mdat")}
    with av.open(str(path)) as clip:
        for stream in clip.streams:
            found[stream.type] = {
                "codec": stream.codec_context.name,
                "seconds": float(stream.duration * stream.time_base),
                "start": float((stream.start_time or 0) * stream.time_base),
            }
        frames = list(clip.decode(video=0))
        found["frames"] = len(frames)
        found["first"] = (frames[0].pts, bool(frames[0].key_frame))
        found["size"] = (frames[0].width, frames[0].height)
    if "audio" in found:
        with av.open(str(path)) as clip:
            found["samples"] = sum(f.samples for f in clip.decode(audio=0))
            found["rate"] = clip.streams.audio[0].codec_context.sample_rate
    return found


class Clip(unittest.TestCase):
    """The clip writer: packets in, one MP4 a browser plays out."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = str(Path(tmp.name) / "clip.mp4")

    def test_video_and_aac_are_copied_into_a_clip_that_plays_from_its_start(self):
        seen, heard = video(24), audio(24)
        # From the key frame at 4 s for 20 s, with audio that began earlier.
        made = media.write(io.BytesIO(blob(seen, heard, 4.0, 24.0, lead=0.3)), self.path)
        self.assertEqual((made["video_packets"], made["audio"]), (200, "copied"))
        self.assertEqual(made["bytes"], os.path.getsize(self.path))
        found = look(self.path)
        self.assertTrue(found["faststart"])
        self.assertEqual((found["video"]["codec"], found["audio"]["codec"]), ("h264", "aac"))
        self.assertEqual((found["frames"], found["first"], found["size"]), (200, (0, True), (96, 64)))
        self.assertAlmostEqual(found["video"]["seconds"], 20.0, delta=0.11)
        self.assertAlmostEqual(found["audio"]["seconds"], 20.0, delta=0.15)
        # Sound from before the first picture is left out, so both start together.
        self.assertEqual(found["video"]["start"], 0.0)
        self.assertTrue(0 <= found["audio"]["start"] < 0.07)
        self.assertAlmostEqual(found["samples"] / found["rate"], 20.0, delta=0.15)
        # The compressed video is the camera's own: the same units, only framed for MP4.
        sent = [re.split(b"\0\0\0?\1", data)[1:] for at, _, data in seen[1] if 4.0 <= at < 24.0]
        kept = []
        with av.open(self.path) as clip:
            for packet in clip.demux(video=0):
                data, units = bytes(packet), []
                while data:
                    size = int.from_bytes(data[:4], "big")
                    units.append(data[4 : 4 + size])
                    data = data[4 + size :]
                kept += [units] if units else []
        self.assertEqual(kept, sent)

    def test_audio_a_browser_does_not_play_is_encoded_to_aac(self):
        made = media.write(io.BytesIO(blob(video(8), audio(8, 8000, "pcm_mulaw"))), self.path)
        self.assertEqual(made["audio"], "encoded")
        found = look(self.path)
        self.assertEqual((found["video"]["codec"], found["audio"]["codec"], found["rate"]), ("h264", "aac", 8000))
        self.assertEqual(found["frames"], 80)
        self.assertAlmostEqual(found["samples"] / 8000, 8.0, delta=0.3)

    def test_a_stream_without_sound_still_makes_a_clip(self):
        made = media.write(io.BytesIO(blob(video(8))), self.path)
        self.assertEqual((made["audio"], made["audio_packets"]), (None, 0))
        self.assertNotIn("audio", look(self.path))

    def test_two_packets_with_one_time_do_not_break_the_clip(self):
        info, rows = video(8)
        again = [(at, {**head, "pts": rows[9][1]["pts"], "dts": rows[9][1]["dts"]} if n == 10 else head, data)
                 for n, (at, head, data) in enumerate(rows)]
        media.write(io.BytesIO(blob((info, again))), self.path)
        self.assertEqual(look(self.path)["frames"], 80)

    def test_the_setup_may_come_with_the_stream_or_in_its_key_frames(self):
        info, rows = video(8)
        units = re.split(b"\0\0\0?\1", rows[0][2])[1:]
        setup = b"".join(b"\0\0\0\1" + unit for unit in units if unit[0] & 31 in (7, 8))
        self.assertTrue(setup)

        def bare(data):
            kept = [unit for unit in re.split(b"\0\0\0?\1", data)[1:] if unit[0] & 31 not in (7, 8)]
            return b"".join(b"\0\0\0\1" + unit for unit in kept)

        told = {**info, "extra": setup.hex()}  # as a camera that describes its stream when asked
        stripped = [(at, head, bare(data)) for at, head, data in rows]
        unsized = {"width": 0, "height": 0}  # a reader that did not learn the picture's size
        for name, seen in (("both", (told, rows)), ("described", (told, stripped)),
                           ("in the key frames", ({**info, **unsized}, rows)),
                           ("described, no size", ({**told, **unsized}, stripped))):
            with self.subTest(name):
                Path(self.path).unlink(missing_ok=True)
                media.write(io.BytesIO(blob(seen, audio(8))), self.path)
                found = look(self.path)
                self.assertEqual((found["frames"], found["size"], found["first"]), (80, (96, 64), (0, True)))

    def test_a_clip_must_begin_with_a_key_frame(self):
        with self.assertRaisesRegex(ValueError, "key frame"):
            media.write(io.BytesIO(blob(video(8), start=0.1)), self.path)
        with self.assertRaisesRegex(ValueError, "no video"):
            media.write(io.BytesIO(blob(video(8), start=50.0)), self.path)

    def test_the_writer_runs_as_its_own_process(self):
        made = sound.remux(blob(video(8), audio(8)), Path(self.path))
        self.assertEqual((made["video_packets"], made["audio"]), (80, "copied"))
        self.assertEqual(look(self.path)["frames"], 80)
        with self.assertRaises(RuntimeError):
            sound.remux(b"not packets", Path(self.path).with_name("bad.mp4"))


# One generated minute of a camera: what the listener is sent.


def pcm(seconds, bursts=()):
    """Quiet noise with a loud burst of 0.3 s at each (second, level)."""
    samples = np.random.default_rng(7).normal(0, 0.005, int(seconds * RATE)).astype(np.float32)
    for at, level in bursts:
        samples[int(at * RATE) : int((at + 0.3) * RATE)] = level
    return samples


def messages(seconds, bursts=(), sound_track=True, first=0.0):
    """A start message, then packets and PCM in the order a reader sends them."""
    seen = video(75)
    heard = audio(75) if sound_track else None
    rows = [(at, 0, head, data) for at, head, data in seen[1] if first <= at < seconds]
    if heard:
        rows += [(at, 1, head, data) for at, head, data in heard[1] if first <= at < seconds]
        samples = pcm(75, bursts)
        for at in range(int(first * RATE) // 1024 * 1024, int(seconds * RATE) - 1023, 1024):
            rows.append((at / RATE, 2, {"k": "p", "t": ORIGIN + at / RATE}, samples[at : at + 1024].tobytes()))
    rows.sort(key=lambda r: r[:2])
    out = [({"k": "start", "video": seen[0], "audio": heard[0] if heard else None, "wall": WALL + first}, b"")]
    return out + [({**head, "wall": WALL + at}, data) for at, _, head, data in rows]


def camera(name="yard", state=None):
    """A stand-in camera with a live picture, or the worker's own when it has a state."""
    row = {"id": name, "name": "Back yard", "address": "192.168.1.9"}
    cam = SimpleNamespace(id=name, row=row) if state is None else live.Cam(state, row)
    cam.latest = (96, 64, bytes(range(256)) * (96 * 64 * 3 // 256), [], time.time())
    return cam


class Listening(unittest.TestCase):
    """One camera's listener, fed what a reader would send."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sound_test"
        self.logged = []
        self.cam = camera()
        self.sound = sound.Sound(self.root, lambda: [self.cam], lambda *parts: self.logged.append(parts),
                                 enabled=True, classifier=ByLoudness())
        self.assertIsNotNone(self.sound.tap(self.cam))
        self.listener = self.sound.listeners["yard"]

    def feed(self, sent):
        for head, body in sent:
            with self.listener.lock:
                self.listener._take(head, body)

    def saved(self, count):
        for _ in range(600):
            state = self.listener.state()
            if state["saving"] == 0 and state["captures"] + state["errors"] >= count:
                return self.sound.store.rows()
            time.sleep(0.05)
        self.fail("the capture was not saved")

    def test_a_detection_saves_twenty_seconds_and_the_gap_holds_the_rest(self):
        # A bark, a scream five seconds on, a bark 16 s after the first and one 35 s after it.
        self.feed(messages(70, [(20.3, 0.3), (25.0, 0.5), (36.0, 0.3), (55.0, 0.3)]))
        newer, older = self.saved(2)
        state = self.listener.state()
        self.assertEqual((state["state"], state["audio"], state["codec"], state["rate"], state["video"]),
                         ("waiting", True, "aac", 16000, "h264"))  # nothing is sending in this test
        self.assertEqual((state["detections"], state["merged"], state["skipped"], state["captures"], state["errors"]),
                         (4, 1, 1, 2, 0))
        self.assertGreater(state["windows"], 130)
        self.assertEqual(state["last_detection"]["class"], "bark")
        self.assertAlmostEqual(state["level_dbfs"], -46, delta=1.5)
        self.assertAlmostEqual(state["floor_dbfs"], -46, delta=1.5)
        self.assertTrue(40 <= state["buffer_s"] <= 46)

        # The first capture: the bark, with the scream added to it.
        at = WALL + 20.3
        name = f"{datetime.fromtimestamp(at).strftime('%Y%m%d-%H%M%S')}-yard"
        self.assertEqual((older["id"], older["camera"], older["camera_name"]), (name, "yard", "Back yard"))
        self.assertEqual((older["classes"], older["mark"], older["note"], older["thumb"]),
                         (["bark", "scream"], None, None, True))
        self.assertAlmostEqual(datetime.fromisoformat(older["at"]).timestamp(), at, delta=0.5)
        clip = older["clip"]
        # Ten seconds before the bark is 10.3 s: the key frame before that is at 8 s.
        self.assertAlmostEqual(datetime.fromisoformat(clip["from"]).timestamp(), WALL + 8.0, delta=0.01)
        self.assertAlmostEqual(datetime.fromisoformat(clip["to"]).timestamp(), at + 10, delta=0.6)
        self.assertAlmostEqual(clip["duration_ms"], 22300, delta=600)
        self.assertEqual((clip["video"], clip["size"]), ("h264", [96, 64]))
        self.assertEqual((clip["audio"], clip["audio_rate"]), ("aac", 16000))
        self.assertEqual((clip["audio_track"], clip["cut"]), ("copied", None))
        bark, scream = older["detections"]
        self.assertEqual((bark["class"], bark["score"], scream["class"], scream["score"]), ("bark", 0.9, "scream", 0.8))
        self.assertAlmostEqual(bark["offset_ms"], 12300, delta=500)  # in the clip, which began at 8 s
        self.assertAlmostEqual(scream["offset_ms"], 17000, delta=500)
        self.assertAlmostEqual(bark["level_dbfs"], -15.5, delta=2)
        self.assertAlmostEqual(bark["floor_dbfs"], -46, delta=1.5)
        self.assertAlmostEqual(bark["rise_db"], 35.5, delta=2)
        self.assertIsNone(bark["interference"])
        self.assertEqual(sorted(bark["scores"]), sorted(sound.CLASSES))
        self.assertEqual((bark["scores"]["bark"], bark["scores"]["scream"]), (0.9, 0.0))
        self.assertEqual(bark["top"][:2], [{"name": "Bark", "score": 0.9}, {"name": "Speech", "score": 0.3}])
        self.assertEqual(len(bark["top"]), 5)
        self.assertEqual(older["window_ms"], 975)

        folder = self.root / name
        self.assertEqual(sorted(p.name for p in folder.iterdir()), ["capture.json", "clip.mp4", "thumb.jpg"])
        found = look(folder / "clip.mp4")
        self.assertTrue(found["faststart"])
        self.assertEqual((found["video"]["codec"], found["audio"]["codec"], found["first"]), ("h264", "aac", (0, True)))
        self.assertAlmostEqual(found["video"]["seconds"], clip["duration_ms"] / 1000, delta=0.15)
        self.assertAlmostEqual(found["audio"]["seconds"], clip["duration_ms"] / 1000, delta=0.15)
        self.assertEqual(clip["bytes"], (folder / "clip.mp4").stat().st_size)
        from PIL import Image

        with Image.open(folder / "thumb.jpg") as picture:
            self.assertEqual(picture.size, (96, 64))

        # The bark at 36 s fell inside the 30 s after the first and made nothing.
        # The one at 55 s made the second capture, alone.
        self.assertEqual(newer["classes"], ["bark"])
        self.assertEqual(len(newer["detections"]), 1)
        self.assertAlmostEqual(datetime.fromisoformat(newer["at"]).timestamp(), WALL + 55.0, delta=0.5)
        self.assertAlmostEqual(datetime.fromisoformat(newer["clip"]["from"]).timestamp(), WALL + 44.0, delta=0.01)
        self.assertEqual([parts[0] for parts in self.logged], ["sound capture", "sound capture"])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), sorted([older["id"], newer["id"]]))

    def test_a_reader_that_stops_ends_the_capture_short(self):
        # Through a real pipe and the listener's own thread, as a reader sends it.
        back, front = os.pipe()
        self.sound.tap(self.cam)(("yard", "sub"), back)
        with os.fdopen(front, "wb") as pipe:
            for head, body in messages(24, [(20.3, 0.3)]):
                pipe.write(media.pack(head, body))
        (row,) = self.saved(1)
        self.assertEqual((row["classes"], row["clip"]["cut"]), (["bark"], "the stream ended"))
        self.assertAlmostEqual(row["clip"]["duration_ms"], 16000, delta=200)  # 8 s to 24 s
        self.assertAlmostEqual(look(self.root / row["id"] / "clip.mp4")["video"]["seconds"], 16.0, delta=0.15)
        state = self.listener.state()
        self.assertEqual((state["state"], state["sessions"], state["buffer_s"]), ("waiting", 1, 0.0))

    def test_a_restarted_stream_starts_empty_and_keeps_listening(self):
        self.feed(messages(22, [(20.3, 0.3)]))
        self.assertIsNotNone(self.listener.capture)
        # The reader reopened: a new stream clock, 40 s later on the wall.
        again = [({**head, "wall": head["wall"] + 62.0}, body) for head, body in messages(30, [(25.0, 0.5)])]
        self.feed(again[:1])
        self.assertEqual((len(self.listener.packets), self.listener.capture), (0, None))
        (row,) = self.saved(1)
        self.assertEqual(row["clip"]["cut"], "the stream restarted")
        self.feed(again[1:])
        state = self.listener.state()
        self.assertEqual((state["sessions"], state["detections"], state["skipped"]), (2, 2, 0))
        # The scream is 66.7 s after the bark by the wall clock: a capture of its own.
        self.assertIsNotNone(self.listener.capture)
        self.assertAlmostEqual(self.listener.capture.at, WALL + 62.0 + 25.0, delta=0.5)

    def test_a_clock_that_jumps_and_dropped_sound_empty_the_buffer(self):
        sent = messages(12)
        self.feed(sent)
        self.assertGreater(len(self.listener.packets), 200)
        head, body = next(m for m in sent if m[0]["k"] == "v")
        self.feed([({**head, "wall": WALL + 12.1}, body)])  # the first packet again: its time is 12 s back
        self.assertEqual((len(self.listener.packets), self.listener.counts["jumps"]), (1, 1))
        self.feed([({"k": "gap", "dropped": 7}, b"")])
        self.assertEqual((len(self.listener.packets), self.listener.counts["dropped"]), (0, 7))
        self.feed([({"k": "error", "what": "decode: InvalidDataError"}, b"")])
        state = self.listener.state()
        self.assertEqual((state["errors"], state["last_error"]["error"]), (1, "decode: InvalidDataError"))

    def test_a_capture_with_no_key_frame_is_counted_not_saved(self):
        self.feed(messages(19.9, [(19.0, 0.3)], first=16.5))  # joined between the key frames at 16 s and 20 s
        self.assertIsNotNone(self.listener.capture)
        with self.listener.lock:
            self.listener._cut("the stream ended")
        state = self.listener.state()
        self.assertEqual((state["captures"], state["errors"], state["saving"]), (0, 1, 0))
        self.assertIn("no key frame", state["last_error"]["error"])
        self.assertFalse(self.root.exists())

    def test_a_failing_model_or_writer_is_counted_and_listening_goes_on(self):
        self.sound.classifier = mock.Mock()
        self.sound.classifier.scores.side_effect = RuntimeError("no")
        self.feed(messages(4))
        state = self.listener.state()
        self.assertGreater(state["errors"], 0)
        self.assertIn("analysis: RuntimeError", state["last_error"]["error"])
        self.assertGreater(state["buffer_s"], 3)  # the packets are still kept
        self.sound.classifier, self.listener.analyzer = ByLoudness(), None
        errors = state["errors"]
        with mock.patch.object(sound, "remux", side_effect=RuntimeError("no")):
            self.feed(messages(34, [(20.3, 0.3)], first=4.0)[1:])
            self.saved(errors + 1)
        state = self.listener.state()
        self.assertEqual((state["captures"], state["errors"], state["detections"]), (0, errors + 1, 1))
        self.assertIn("capture: RuntimeError", state["last_error"]["error"])
        self.assertEqual([p.name for p in self.root.iterdir()], [])  # nothing half written is left

    def test_a_camera_without_sound_is_reported_and_keeps_its_packets(self):
        self.feed(messages(6, sound_track=False))
        with self.listener.lock:
            self.listener.live = True
        state = self.listener.state()
        self.assertEqual((state["state"], state["audio"], state["codec"]), ("no_audio", False, None))
        self.assertEqual(state["windows"], 0)
        self.assertEqual({p.kind for p in self.listener.packets}, {"v"})

    def test_sound_steps_aside_when_the_fluent_reader_keeps_failing(self):
        for _ in range(sound.STRIKES - 1):
            self.sound.fluent_failed("yard")
        self.assertIsNotNone(self.sound.tap(self.cam))
        for _ in range(sound.STRIKES):
            self.sound.fluent_failed("yard")
        self.assertIsNone(self.sound.tap(self.cam))  # the next readers open without sound
        state = self.listener.state()
        self.assertEqual((state["state"], state["pauses"]), ("paused", 1))
        self.assertIn("sound paused", state["last_error"]["error"])
        self.sound.fluent_failed("yard")  # failures without sound are not held against it
        self.assertEqual(len(self.listener.strikes), 0)
        self.listener.paused_until = 0.0
        self.assertIsNotNone(self.sound.tap(self.cam))
        self.sound.fluent_failed("other")  # a camera it never heard of


class Kept(unittest.TestCase):
    """The captures on the disk."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "sound_test"
        patch = mock.patch.object(sound, "remux", self.written)
        patch.start()
        self.addCleanup(patch.stop)

    @staticmethod
    def written(blob, path, timeout=60.0):
        path.write_bytes(b"clip" * 25)
        return {"bytes": 100, "audio": "copied", "video_packets": 1, "audio_packets": 1}

    @staticmethod
    def data(name, classes=("bark",), mark=None):
        return {"id": name, "camera": name[16:], "classes": list(classes), "clip": {}, "mark": mark, "note": None}

    def test_only_the_newest_are_kept(self):
        store = sound.Store(self.root, keep=3)
        names = [f"20261227-1315{n:02d}-yard" for n in range(6)]
        for name in names[:3]:
            store.add(name, self.data(name), b"")
        self.assertEqual(store.names(), names[2::-1])
        for name in (names[5], names[3], names[4]):  # whatever order they are saved in
            store.add(name, self.data(name), b"")
        self.assertEqual(store.names(), names[:2:-1])
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), names[3:])
        self.assertEqual(store.usage()["count"], 3)
        self.assertEqual(store.usage()["bytes"], sum(f.stat().st_size for f in self.root.rglob("*") if f.is_file()))

    def test_captures_with_only_a_loud_change_have_a_limit_of_their_own(self):
        store = sound.Store(self.root, keep=5, keep_loud=2)
        heard = [("loud_change",), ("bark",), ("loud_change",), ("loud_change", "bark"), ("loud_change",),
                 ("loud_change",)]
        names = [f"20261227-1315{n:02d}-yard" for n in range(len(heard))]
        for name, classes in zip(names, heard):
            store.add(name, self.data(name, classes), b"")
        # The two oldest with only a loud change went. The one that also heard a bark stayed.
        self.assertEqual(store.names(), [names[5], names[4], names[3], names[1]])
        self.assertEqual(store.usage()["keep_loud"], 2)
        # The limit on all captures still holds, and counts what the first one left.
        store = sound.Store(self.root, keep=2, keep_loud=2)
        store.prune()
        self.assertEqual(store.names(), [names[5], names[4]])
        self.assertEqual(sound.KEEP_LOUD, 50)

    def test_a_capture_appears_whole_or_not_at_all(self):
        store = sound.Store(self.root)
        name = "20261227-131500-yard"
        with mock.patch.object(sound, "write_json", side_effect=OSError("full")), self.assertRaises(OSError):
            store.add(name, self.data(name), b"")
        self.assertEqual((store.names(), list(self.root.iterdir())), ([], []))
        # What a stopped worker left half written is cleared once it is old.
        stale = self.root / ".tmp-20261227-120000-yard"
        stale.mkdir()
        os.utime(stale, (time.time() - 3600, time.time() - 3600))
        fresh = self.root / ".tmp-20261227-120001-yard"
        fresh.mkdir()
        store.add(name, self.data(name), b"", (2, 2, bytes(12)))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), [fresh.name, name])
        files = sorted(p.name for p in (self.root / name).iterdir())
        self.assertEqual(files, ["capture.json", "clip.mp4", "thumb.jpg"])
        self.assertTrue(store.read(name)["thumb"])

    def test_only_a_plain_capture_id_names_a_folder(self):
        store = sound.Store(self.root)
        name = "20261227-131500-yard"
        store.add(name, self.data(name), b"")
        self.assertEqual(store.path(name), self.root / name)
        (self.root / "20261227-131501-yard").mkdir()  # no report in it: not a capture
        for bad in ("", ".", "..", "../" + name, name + "/..", name + "/", "/etc", ".tmp-" + name, name.upper(),
                    "20261227-131501-yard", "20261227-131500-" + "a" * 49, name + "\n", None, 7):
            self.assertIsNone(store.path(bad), bad)
        with self.assertRaises(ValueError):
            store.add("../escape", self.data("x"), b"")
        self.assertFalse(store.delete("../" + name))
        self.assertIsNone(store.mark("..", {"mark": "right"}))
        self.assertEqual(store.names(), [name])


async def fetch(app, path, headers=()):
    """One GET of a file. Says it is a server that sends files whole, as uvicorn is."""
    sent = []
    scope = {
        "type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"}, "http_version": "1.1", "method": "GET",
        "scheme": "http", "path": path, "raw_path": path.encode(), "query_string": b"", "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers],
        "server": ("test", 80), "client": ("test", 1),
    }

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    found = {k.decode(): v.decode() for k, v in sent[0]["headers"]}
    return sent[0]["status"], found, b"".join(m.get("body", b"") for m in sent[1:])


class Routes(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        for name, value in (("EVENTS", root / "events"), ("MEDIA", root)):
            patch = mock.patch.object(live, name, value)
            patch.start()
            self.addCleanup(patch.stop)
        self.root = root / "sound_test"
        self.state = live.State()
        self.store = self.state.sound.store
        self.app = live.build_app(self.state)
        self.names = []
        with mock.patch.object(sound, "remux", Kept.written):
            for n, (cam, classes, mark) in enumerate([
                ("yard", ["bark"], "right"), ("yard", ["bark", "scream"], "wrong"), ("front", ["bark"], None),
                ("front", ["knock"], None), ("yard", ["loud_change"], "wrong"),
            ]):
                name = f"20261227-1315{n:02d}-{cam}"
                self.names.append(name)
                self.store.add(name, Kept.data(name, classes, mark), b"", (2, 2, bytes(12)))

    async def test_the_test_is_off_unless_it_is_switched_on(self):
        self.assertEqual(self.store.root, self.root)  # under the worker's media folder
        self.assertFalse(self.state.sound.enabled)
        self.assertIsNone(self.state.sound.tap(camera()))
        self.assertEqual(self.state.sound.listeners, {})
        self.state.cams["yard"] = camera(state=self.state)
        status, _, found = await call(self.app, "GET", "/sound")
        self.assertEqual((status, found["enabled"], found["model"]["loaded"]), (200, False, False))
        self.assertEqual(found["cameras"], [{"id": "yard", "name": "Back yard", "state": "off", "audio": None}])
        self.assertEqual((found["captures"]["count"], found["captures"]["keep"]), (5, 300))
        self.assertGreater(found["captures"]["bytes"], 500)
        self.assertEqual(found["classes"], list(sound.CLASSES))
        self.assertEqual(found["settings"], {"min_score": 0.5, "rise_db": 6, "loud_db": 24, "cooldown_s": 5,
                                             "gap_s": 30, "before_s": 10, "after_s": 10, "keep": 300})
        _, _, health = await call(self.app, "GET", "/health")
        self.assertEqual(health["sound"], {"enabled": False, "model": False, "listening": 0, "detections": 0,
                                           "captures": 0, "errors": 0})

    async def test_the_state_of_a_listening_camera(self):
        cam = self.state.cams["yard"] = camera(state=self.state)
        self.state.sound = heard = sound.Sound(self.root, lambda: self.state.cams.values(), enabled=True,
                                               classifier=ByLoudness())
        app = live.build_app(self.state)
        heard.tap(cam)
        listener = heard.listeners["yard"]
        for head, body in messages(4):
            with listener.lock:
                listener._take(head, body)
                listener.live = True
        _, _, found = await call(app, "GET", "/sound")
        (row,) = found["cameras"]
        self.assertEqual((found["enabled"], found["model"]["loaded"]), (True, True))
        self.assertEqual((row["state"], row["audio"], row["codec"], row["rate"], row["channels"]),
                         ("listening", True, "aac", 16000, 1))
        self.assertEqual((row["windows"], row["detections"], row["captures"], row["errors"]), (7, 0, 0, 0))
        self.assertAlmostEqual(row["level_dbfs"], -46, delta=1.5)
        self.assertAlmostEqual(row["floor_dbfs"], -46, delta=1.5)
        _, _, health = await call(app, "GET", "/health")
        self.assertEqual((health["sound"]["enabled"], health["sound"]["listening"]), (True, 1))

    async def test_the_list_filters_pages_and_counts(self):
        status, _, found = await call(self.app, "GET", "/sound/captures")
        self.assertEqual((status, [row["id"] for row in found["captures"]]), (200, self.names[::-1]))
        self.assertEqual((found["total"], found["matching"], found["next"]), (5, 5, None))
        counts = found["counts"]
        self.assertEqual(counts["marks"], {"right": 1, "wrong": 2, "unmarked": 2, "total": 5})
        self.assertEqual(counts["classes"]["bark"], {"right": 1, "wrong": 1, "unmarked": 1, "total": 3})
        self.assertEqual(counts["classes"]["scream"], {"right": 0, "wrong": 1, "unmarked": 0, "total": 1})
        self.assertEqual(counts["classes"]["horn"], {"right": 0, "wrong": 0, "unmarked": 0, "total": 0})
        self.assertEqual(sorted(counts["classes"]), sorted(sound.CLASSES))
        self.assertEqual(counts["cameras"], {"yard": 3, "front": 2})

        async def ids(query):
            status, _, found = await call(self.app, "GET", "/sound/captures", query)
            self.assertEqual(status, 200)
            self.assertEqual(found["counts"], counts)  # the counts are over every capture
            return [row["id"][13:] for row in found["captures"]], found["matching"], found["next"]

        self.assertEqual(await ids("camera=front"), (["03-front", "02-front"], 2, None))
        self.assertEqual(await ids("class=bark"), (["02-front", "01-yard", "00-yard"], 3, None))
        self.assertEqual(await ids("class=bark&mark=wrong"), (["01-yard"], 1, None))
        self.assertEqual(await ids("mark=unmarked"), (["03-front", "02-front"], 2, None))
        self.assertEqual(await ids("mark=right&camera=front"), ([], 0, None))
        self.assertEqual(await ids("limit=2"), (["04-yard", "03-front"], 5, self.names[3]))
        self.assertEqual(await ids(f"limit=2&before={self.names[3]}"), (["02-front", "01-yard"], 5, self.names[1]))
        self.assertEqual(await ids(f"limit=2&before={self.names[1]}"), (["00-yard"], 5, None))
        for bad in ("class=meow", "mark=maybe", "before=../x", "limit=x"):
            self.assertEqual((await call(self.app, "GET", "/sound/captures", bad))[0], 422, bad)

    async def test_one_capture_its_clip_and_its_picture(self):
        name = self.names[1]
        status, _, found = await call(self.app, "GET", f"/sound/captures/{name}")
        self.assertEqual((status, found["id"], found["classes"], found["thumb"]), (200, name, ["bark", "scream"], True))
        status, headers, body = await fetch(self.app, f"/sound/captures/{name}/clip.mp4")
        self.assertEqual((status, headers["content-type"], body), (200, "video/mp4", b"clip" * 25))
        self.assertEqual(headers["accept-ranges"], "bytes")
        # A player asks for parts of a video.
        status, headers, body = await fetch(self.app, f"/sound/captures/{name}/clip.mp4", [("Range", "bytes=10-19")])
        self.assertEqual((status, headers["content-range"], body), (206, "bytes 10-19/100", b"ipclipclip"))
        status, headers, body = await fetch(self.app, f"/sound/captures/{name}/thumb.jpg")
        self.assertEqual((status, headers["content-type"], body[:3]), (200, "image/jpeg", b"\xff\xd8\xff"))
        (self.root / name / "thumb.jpg").unlink()
        self.assertEqual((await fetch(self.app, f"/sound/captures/{name}/thumb.jpg"))[0], 404)

    async def test_marking_right_or_wrong_with_a_note(self):
        name = self.names[2]
        path = f"/sound/captures/{name}/mark"
        status, _, found = await call(self.app, "POST", path, body={"mark": "right", "note": " the neighbour's dog "})
        self.assertEqual((status, found["mark"], found["note"]), (200, "right", "the neighbour's dog"))
        self.assertEqual(json.loads((self.root / name / "capture.json").read_text()), found)
        self.assertEqual(found["classes"], ["bark"])  # nothing else in it changed
        _, _, found = await call(self.app, "POST", path, body={"mark": "wrong"})
        self.assertEqual((found["mark"], found["note"]), ("wrong", "the neighbour's dog"))  # the note stays
        _, _, found = await call(self.app, "POST", path, body={"mark": None, "note": ""})
        self.assertEqual((found["mark"], found["note"]), (None, None))
        _, _, listed = await call(self.app, "GET", "/sound/captures")
        self.assertEqual(listed["counts"]["classes"]["bark"], {"right": 1, "wrong": 1, "unmarked": 1, "total": 3})
        for bad in ({"mark": "maybe"}, {"mark": True}, {"note": 7}, {"note": "x" * 501}, {}, {"other": 1}):
            self.assertEqual((await call(self.app, "POST", path, body=bad))[0], 422, bad)
        self.assertEqual(self.store.read(name)["mark"], None)
        self.assertEqual([p.name for p in (self.root / name).iterdir() if p.suffix == ".tmp"], [])

    async def test_deleting_one_and_all(self):
        name = self.names[0]
        status, _, found = await call(self.app, "DELETE", f"/sound/captures/{name}")
        self.assertEqual((status, found), (200, {"deleted": name}))
        self.assertFalse((self.root / name).exists())
        self.assertEqual((await call(self.app, "DELETE", f"/sound/captures/{name}"))[0], 404)
        self.assertEqual((await call(self.app, "GET", "/sound/captures"))[2]["total"], 4)
        status, _, found = await call(self.app, "DELETE", "/sound/captures")
        self.assertEqual((status, found), (200, {"deleted": 4}))
        self.assertEqual(list(self.root.iterdir()), [])
        self.assertEqual((await call(self.app, "DELETE", "/sound/captures"))[2], {"deleted": 0})

    async def test_what_is_not_a_capture_id_is_not_found(self):
        outside = self.root.parent / "20261227-131500-yard"
        outside.mkdir()
        (outside / "capture.json").write_text("{}")
        (outside / "clip.mp4").write_bytes(b"secret")
        for bad in ("nope", "20261227-131509-yard", "..", "%2e%2e", ".tmp-20261227-131500-yard", "20261227-131500-YARD",
                    "..%2f20261227-131500-yard", "20261227-131500-yard%00"):
            for method, tail in (("GET", ""), ("GET", "/clip.mp4"), ("GET", "/thumb.jpg"), ("DELETE", "")):
                status = (await call(self.app, method, f"/sound/captures/{bad}{tail}"))[0]
                self.assertEqual(status, 404, (method, bad, tail))
            marked = await call(self.app, "POST", f"/sound/captures/{bad}/mark", body={"mark": "right"})
            self.assertEqual(marked[0], 404)
        self.assertEqual((await call(self.app, "GET", "/sound/captures/../20261227-131500-yard/clip.mp4"))[0], 404)
        self.assertEqual(len(self.store.names()), 5)
        self.assertTrue((outside / "clip.mp4").exists())

    async def test_captures_are_no_events(self):
        self.assertEqual((await call(self.app, "GET", "/events"))[2], [])
        self.assertEqual((await call(self.app, "GET", f"/events/{self.names[0]}"))[0], 404)
        self.assertFalse(live.EVENTS.exists() and any(live.EVENTS.iterdir()))


class SwitchedOff(unittest.IsolatedAsyncioTestCase):
    """Without the sound test a reader is started and opened as it always was."""

    def test_the_stream_is_opened_with_video_only(self):
        was = {
            "rtsp_transport": "tcp",
            "allowed_media_types": "video",
            "protocol_whitelist": "tcp",
            "fflags": "nobuffer",
            "analyzeduration": "250000",
            "probesize": "524288",
        }
        self.assertEqual(decoder._rtsp(), was)
        self.assertEqual(list(decoder._rtsp()), list(was))
        self.assertEqual(decoder._rtsp(True), {**was, "allowed_media_types": "video+audio"})
        self.assertIsNone(decoder._tap(None))
        self.assertIsNone(inspect.signature(decoder._run).parameters["sound_fd"].default)

    async def asked(self, tap, role="sub"):
        """What `_decoder` starts and asks of its child."""
        seen = {"written": b""}

        @asynccontextmanager
        async def worker(module, *, pass_fds=()):
            seen.update(module=module, pass_fds=pass_fds)
            stdin = SimpleNamespace(write=lambda data: seen.update(written=seen["written"] + data), close=lambda: None)
            yield SimpleNamespace(stdin=stdin, stdout="pipe")

        stream = Stream(camera="yard", role=role, source=SecretStr("rtsp://user:pw@192.168.1.9:554/Preview_01_sub"),
                        keyframes=True, ring=None if role == "sub" else {"seconds": 60, "bytes": 1 << 20})
        with mock.patch.object(ingest, "worker", worker):
            async with ingest._decoder(stream, 0, tap) as pipe:
                self.assertEqual(pipe, "pipe")
        return seen, json.loads(seen["written"])

    async def test_without_a_tap_the_child_is_asked_exactly_as_before(self):
        before = set(os.listdir("/proc/self/fd"))
        seen, request = await self.asked(None)
        self.assertEqual((seen["module"], seen["pass_fds"]), ("haven_camera.decoder", ()))
        self.assertEqual(request, {"source": "rtsp://user:pw@192.168.1.9:554/Preview_01_sub", "role": "sub",
                                   "keyframes": True, "masks": [], "origin_ms": None})
        self.assertEqual(list(request), ["source", "role", "keyframes", "masks", "origin_ms"])
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)
        self.assertIsNone(Supervisor([Stream(camera="a", role="sub", source=SecretStr("rtsp://10.0.0.9/x"))])._tap)

    async def test_with_a_tap_the_child_gets_a_pipe_and_the_tap_its_other_end(self):
        got = []
        before = set(os.listdir("/proc/self/fd"))
        seen, request = await self.asked(lambda key, fd: got.append((key, fd)))
        ((key, fd),) = got
        self.assertEqual((key, seen["pass_fds"]), (("yard", "sub"), (request["sound_fd"],)))
        # The child's end is closed here, so the reading end sees the child go.
        self.assertEqual(os.read(fd, 1), b"")
        os.close(fd)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)
        # Clear is never tapped, and a tap that fails costs nothing but the sound.
        seen, request = await self.asked(lambda key, fd: got.append((key, fd)), role="main")
        self.assertEqual((seen["pass_fds"], "sound_fd" in request, len(got)), ((), False, 1))

        def broken(key, fd):
            raise RuntimeError("no")

        seen, request = await self.asked(broken)
        self.assertIn("sound_fd", request)
        self.assertEqual(set(os.listdir("/proc/self/fd")), before)


class TapTests(unittest.TestCase):
    """The reader's side: it may lose sound, never time."""

    def packet(self, size=65536, pts=0):
        packet = av.Packet(bytes(size))
        packet.pts = packet.dts = pts
        packet.time_base = Fraction(1, 90000)
        return packet

    def test_a_listener_that_does_not_read_costs_the_reader_nothing(self):
        back, front = os.pipe()
        self.addCleanup(os.close, back)
        tap = media.Tap(front)
        started = time.monotonic()
        for n in range(2000):  # 125 MiB into a pipe nobody reads
            tap.video(self.packet(pts=n))
        self.assertLess(time.monotonic() - started, 5)
        self.assertGreater(tap.dropped, 0)
        self.assertFalse(tap.off)
        # Once it reads again it is told that packets are missing.
        heads = []

        def read():
            with os.fdopen(os.dup(back), "rb") as pipe:
                while (message := media.unpack(pipe)) is not None:
                    heads.append(message[0])

        reader = threading.Thread(target=read, daemon=True)
        reader.start()
        for _ in range(200):
            if tap.queue.empty():
                break
            time.sleep(0.02)
        tap.video(self.packet(pts=5000))
        tap.close()
        reader.join(5)
        self.assertEqual([h["k"] for h in heads[-2:]], ["gap", "v"])
        self.assertEqual((heads[-1]["pts"], heads[-1]["n"], heads[0]["pts"]), (5000, 65536, 0))
        # Every packet either arrived or was counted as dropped.
        arrived = sum(h["k"] == "v" for h in heads)
        dropped = sum(h["dropped"] for h in heads if h["k"] == "gap")
        self.assertEqual((arrived + dropped, tap.dropped), (2001, 0))
        self.assertGreater(dropped, 1500)
        self.assertLessEqual(arrived, media.QUEUED + 20)

    def test_a_listener_that_went_away_turns_the_tap_off(self):
        back, front = os.pipe()
        os.close(back)
        tap = media.Tap(front)
        for n in range(50):
            tap.video(self.packet(pts=n))
            tap.audio(self.packet(64, pts=n))
            time.sleep(0.002)
        self.assertTrue(tap.off)

    def test_no_call_raises(self):
        back, front = os.pipe()
        self.addCleanup(os.close, back)
        tap = media.Tap(front)
        self.assertIsNone(tap.open(object(), object()))  # nothing like a container
        self.assertTrue(tap.off)
        tap.video(None)
        tap.audio(None)
        tap.close()
        with os.fdopen(os.dup(back), "rb") as pipe:
            head, _ = media.unpack(pipe)
            self.assertEqual((head["k"], head["what"]), ("error", "open: AttributeError"))
            self.assertIsNone(media.unpack(pipe))

    def test_messages_are_bounded(self):
        for bad in (b"[1]\n", b'{"k":"v"}\n', b'{"n":-1}\n', b'{"n":99999999}\n', b'{"n":"4"}\n', b"x" * 70000):
            with self.assertRaises(ValueError):
                media.unpack(io.BytesIO(bad))
        with self.assertRaises(EOFError):
            media.unpack(io.BytesIO(b'{"n":4}\nab'))
        self.assertIsNone(media.unpack(io.BytesIO(b"")))
        self.assertEqual(media.unpack(io.BytesIO(media.pack({"k": "v", "pts": 3}, b"abcd"))),
                         ({"k": "v", "pts": 3, "n": 4}, b"abcd"))


def fixture(path, seconds=3, sound_track=True, fps=10):
    """A Matroska file as a camera would send it: H.264 and, with sound, AAC."""
    with av.open(str(path), "w") as output:
        seen = output.add_stream("libx264", rate=fps)
        seen.width, seen.height, seen.pix_fmt = 96, 64, "yuv420p"
        seen.options = {"preset": "ultrafast", "tune": "zerolatency", "g": "10", "bf": "0"}
        heard = output.add_stream("aac", rate=RATE) if sound_track else None
        if heard:
            heard.codec_context.layout = "mono"
        samples = (tone(seconds) * (np.arange(seconds * RATE) > RATE)).astype(np.float32)  # a second of silence first
        done = 0
        for tick in range(seconds * fps):
            output.mux(seen.encode(frame(tick)))
            while heard and done + 1024 <= min(len(samples), (tick + 1) * RATE // fps):
                piece = av.AudioFrame.from_ndarray(samples[None, done : done + 1024], format="fltp", layout="mono")
                piece.sample_rate, piece.pts, piece.time_base = RATE, done, Fraction(1, RATE)
                output.mux(heard.encode(piece))
                done += 1024
        output.mux(seen.encode())
        if heard:
            output.mux(heard.encode())


class Reader(unittest.IsolatedAsyncioTestCase):
    """The real Fluent reader, on a generated file, with and without the sound test."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cam = camera()
        self.sound = sound.Sound(self.root / "sound_test", lambda: [self.cam], enabled=True, classifier=ByLoudness())

    async def read(self, path, tap, keyframes=True):
        stream = Stream(camera="yard", role="sub", source=path, detect_fps=10, keyframes=keyframes)
        frames, states = [], set()
        async with Supervisor([stream], tap=tap) as source:
            while (item := await asyncio.wait_for(source.next(), 10)) is not None:
                header = item.sample.header
                frames.append((header.pts, header.keyframe, header.width, header.height, len(item.sample.data)))
                if "yard" in self.sound.listeners:
                    states.add(self.sound.listeners["yard"].state()["state"])
            counts = dict(source.buffers["yard", "sub"].counts)
        return frames, counts, states

    async def settled(self):
        listener = self.sound.listeners["yard"]
        for _ in range(200):
            if not listener.live and listener.counts["sessions"]:
                return listener
            await asyncio.sleep(0.02)
        self.fail("the listener did not see the reader end")

    async def test_the_picture_is_the_same_with_the_sound_test_on(self):
        path = self.root / "yard.mkv"
        fixture(path)
        plain, counts, _ = await self.read(path, None)
        self.assertEqual((len(plain), [f[1:] for f in plain]), (3, [(True, 96, 64, 96 * 64 * 3)] * 3))
        kept = {}

        def tap(key, fd):
            # Keep what the listener is sent, before the end of the stream empties it.
            listener = self.sound.listeners["yard"]
            took = listener._take

            def take(head, body):
                kept.setdefault(head["k"], []).append(head)
                took(head, body)

            listener._take = take
            listener.attach(key, fd)

        self.assertIsNotNone(self.sound.tap(self.cam))
        heard, counts_heard, states = await self.read(path, tap)
        self.assertEqual(heard, plain)  # the same pictures, at the same times
        self.assertEqual({k: v for k, v in counts_heard.items() if k != "opens"},
                         {k: v for k, v in counts.items() if k != "opens"})
        listener = await self.settled()
        state = listener.state()
        self.assertEqual((state["sessions"], state["errors"], state["dropped"], state["state"]), (1, 0, 0, "waiting"))
        self.assertIn("listening", states)
        (start,) = kept["start"]
        self.assertEqual((start["video"]["codec"], start["video"]["width"], start["video"]["height"]), ("h264", 96, 64))
        told = start["audio"]
        self.assertEqual((told["codec"], told["rate"], told["channels"], bool(told["extra"])), ("aac", 16000, 1, True))
        # Every compressed picture reaches the listener, though only key frames are decoded.
        self.assertEqual((len(kept["v"]), sum(h["key"] for h in kept["v"])), (30, 3))
        self.assertGreaterEqual(len(kept["a"]), 44)
        # The sound itself arrives as 16 kHz PCM on the stream's clock and is analysed.
        samples = sum(h["n"] for h in kept["p"]) // 4
        self.assertAlmostEqual(samples / RATE, 3.0, delta=0.2)
        self.assertAlmostEqual(kept["p"][-1]["t"] - kept["p"][0]["t"], 3.0, delta=0.2)
        self.assertGreaterEqual(state["windows"], 4)
        self.assertEqual(state["detections"], 1)  # the tone that begins after a second of silence
        self.assertEqual(state["last_detection"]["class"], "loud_change")

    async def test_every_frame_is_still_decoded_when_fluent_is_the_detector(self):
        path = self.root / "yard.mkv"
        fixture(path, seconds=2)
        plain, _, _ = await self.read(path, None, keyframes=False)
        heard, _, _ = await self.read(path, self.sound.tap(self.cam), keyframes=False)
        self.assertEqual((len(plain), heard), (20, plain))
        self.assertEqual((await self.settled()).state()["errors"], 0)

    async def test_a_stream_without_sound_keeps_its_picture(self):
        path = self.root / "yard.mkv"
        fixture(path, seconds=2, sound_track=False)
        plain, _, _ = await self.read(path, None)
        heard, _, states = await self.read(path, self.sound.tap(self.cam))
        self.assertEqual((len(plain), heard), (2, plain))
        listener = await self.settled()
        self.assertIn("no_audio", states)
        self.assertEqual((listener.state()["windows"], listener.state()["errors"]), (0, 0))

    async def test_a_tap_that_fails_or_never_reads_does_not_touch_the_picture(self):
        path = self.root / "yard.mkv"
        fixture(path, seconds=2)
        plain, _, _ = await self.read(path, None)

        def broken(key, fd):
            raise RuntimeError("no")

        held = []
        for tap in (broken, lambda key, fd: os.close(fd), lambda key, fd: held.append(fd)):
            heard, _, _ = await self.read(path, tap)
            self.assertEqual(heard, plain)
        os.close(held[0])


# A local RTSP peer with a video and an audio track, as close to a camera as a test gets.

SDP = (
    "v=0\r\no=- 0 0 IN IP4 127.0.0.1\r\ns=synthetic\r\nc=IN IP4 127.0.0.1\r\nt=0 0\r\n"
    "m=video 0 RTP/AVP 96\r\na=rtpmap:96 H264/90000\r\na=fmtp:96 packetization-mode=1\r\na=control:trackID=0\r\n"
    "m=audio 0 RTP/AVP 97\r\na=rtpmap:97 MPEG4-GENERIC/16000/1\r\n"
    "a=fmtp:97 streamtype=5;profile-level-id=1;mode=AAC-hbr;sizelength=13;indexlength=3;indexdeltalength=3;"
    "config={config}\r\na=control:trackID=1\r\n"
)


async def serve(reader, writer, seconds):
    """Answer one RTSP client, then send both tracks in step with the clock."""
    from test_rtsp import rtp_units

    # A key frame a second, and a tone that gets 20 dB louder after six seconds.
    seen, heard = video(seconds, fps=10, gop=10), audio(seconds, quiet_until=6.0)
    sdp = SDP.format(config=heard[0]["extra"])
    try:
        while True:
            request = (await reader.readuntil(b"\r\n\r\n")).decode()
            method = request.split()[0]
            seq = request.split("CSeq: ")[1].split()[0]
            extra, body = "", ""
            if method == "OPTIONS":
                extra = "Public: OPTIONS, DESCRIBE, SETUP, PLAY, TEARDOWN\r\n"
            elif method == "DESCRIBE":
                extra, body = f"Content-Type: application/sdp\r\nContent-Length: {len(sdp)}\r\n", sdp
            elif method == "SETUP":
                channels = request.split("interleaved=")[1].split()[0].split(";")[0]
                extra = f"Transport: RTP/AVP/TCP;unicast;interleaved={channels}\r\nSession: 1234\r\n"
            elif method == "PLAY":
                extra = "Session: 1234\r\nRange: npt=0.000-\r\n"
            writer.write(f"RTSP/1.0 200 OK\r\nCSeq: {seq}\r\n{extra}\r\n{body}".encode())
            await writer.drain()
            if method == "PLAY":
                break
        rows = sorted([(at, 0, head, data) for at, head, data in seen[1]]
                      + [(at, 1, head, data) for at, head, data in heard[1]], key=lambda r: r[:2])
        clock = asyncio.get_running_loop().time
        began = clock()
        sequence = [0, 0]
        for at, kind, head, data in rows:
            await asyncio.sleep(began + at - clock())
            if kind == 0:
                units = rtp_units(data)
                stamp = 9000 + round(at * 90000)
            else:
                # RFC 3640: one access unit, its 13-bit size and a 3-bit index.
                units = [struct.pack("!HH", 16, len(data) << 3) + data]
                stamp = 4000 + round(at * RATE)
            for index, unit in enumerate(units):
                marker = 128 if index + 1 == len(units) else 0
                sequence[kind] += 1
                rtp = struct.pack("!BBHII", 128, (96 + kind) | marker, sequence[kind], stamp, 233 + kind)
                writer.write(struct.pack("!BBH", 36, 2 * kind, len(rtp) + len(unit)) + rtp + unit)
            await writer.drain()
        await reader.read()
    except (ConnectionError, asyncio.IncompleteReadError):
        pass
    finally:
        writer.close()


@unittest.skipUnless(os.getenv("HAVEN_CAMERA_TEST_LOOPBACK") == "1", "opt-in synthetic RTSP")
class Loopback(unittest.IsolatedAsyncioTestCase):
    async def test_a_camera_like_stream_with_sound_is_heard_and_saved(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cam = camera("demo")
        heard = sound.Sound(Path(tmp.name) / "sound_test", lambda: [cam], enabled=True, classifier=Fake())
        heard.classifier.vector[353] = 0.9  # the stand-in model calls every sound a knock
        server = await asyncio.start_server(lambda r, w: serve(r, w, 12), "127.0.0.1", 0)
        async with server:
            port = server.sockets[0].getsockname()[1]
            stream = Stream(camera="demo", role="sub", source=SecretStr(f"rtsp://127.0.0.1:{port}/synthetic"),
                            keyframes=True, stall_ms=15000)
            pictures = []
            async with Supervisor([stream], tap=heard.tap(cam)) as source:
                listener = heard.listeners["demo"]
                while len(pictures) < 9:
                    item = await asyncio.wait_for(source.next(), 10)
                    pictures.append(item.sample.header)
                    cam.latest = (96, 64, item.sample.data, [], time.time())
                state = listener.state()
                self.assertTrue(source.healthy())
        self.assertTrue(all(h.keyframe and (h.width, h.height) == (96, 64) for h in pictures))
        self.assertEqual((state["state"], state["audio"], state["codec"], state["rate"], state["video"]),
                         ("listening", True, "aac", 16000, "h264"))
        self.assertEqual((state["errors"], state["dropped"], state["jumps"], state["sessions"]), (0, 0, 0, 1))
        self.assertGreater(state["windows"], 10)
        self.assertEqual(state["detections"], 1)  # the knock is heard where the sound rises
        # The reader is gone: the capture is closed with what was held.
        for _ in range(200):
            rows = heard.store.rows()
            if rows:
                break
            await asyncio.sleep(0.05)
        (row,) = rows
        self.assertEqual((row["classes"], row["clip"]["cut"], row["thumb"]), (["knock"], "the stream ended", True))
        found = look(Path(tmp.name) / "sound_test" / row["id"] / "clip.mp4")
        self.assertEqual((found["video"]["codec"], found["audio"]["codec"], found["first"]), ("h264", "aac", (0, True)))
        self.assertEqual((found["size"], row["clip"]["size"]), ((96, 64), [96, 64]))
        self.assertGreater(found["video"]["seconds"], 6)
        self.assertAlmostEqual(found["audio"]["seconds"], found["video"]["seconds"], delta=0.3)
        self.assertAlmostEqual(row["detections"][0]["rise_db"], 20, delta=3)
        # The detection points at the moment in the clip where its sound gets louder.
        with av.open(str(Path(tmp.name) / "sound_test" / row["id"] / "clip.mp4")) as clip:
            track = clip.streams.audio[0]
            loud = (f for f in clip.decode(track) if np.abs(f.to_ndarray()).max() > 0.1)
            louder = float(next(loud).pts * track.time_base)
        self.assertAlmostEqual(row["detections"][0]["offset_ms"], louder * 1000 - 250, delta=450)


if __name__ == "__main__":
    unittest.main()
