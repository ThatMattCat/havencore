"""Sound test: can the cameras' sound be told apart at all?

Off unless CAMERA_SOUND_TEST=1. With it on, each Fluent reader also takes
the stream's audio track and copies it here over a pipe of its own (see
``sound_media.Tap``). One thread per camera keeps the last seconds of
compressed Fluent video and audio, runs YAMNet on the sound on one CPU
thread, and saves a short clip around each detection:

    /media/sound_test/<id>/clip.mp4      Fluent video and its audio, copied
    /media/sound_test/<id>/thumb.jpg     the live picture at the detection
    /media/sound_test/<id>/capture.json  what was heard, and the owner's mark

A capture is not an event: it gets no verdict, no notification, no place on
the share and no row in the event index. Nothing here may stop or restart
capture. Every failure is caught, counted and shown by ``GET /sound``.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from collections import Counter, deque
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from math import log10
from pathlib import Path
from typing import NamedTuple

import numpy as np
import onnxruntime as ort

from . import sound_media as media
from .yamnet_classes import NAMES


def _number(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        return default


ENABLED = os.environ.get("CAMERA_SOUND_TEST", "0").strip().lower() in ("1", "true", "yes")
MODEL = Path(os.environ.get("CAMERA_SOUND_MODEL", "").strip() or "/models/yamnet.onnx")
MODEL_SHA256 = "1510041dce24a2e9e84ec546807ac408ae496da6d1ed41bc3ccba649623f8e19"
MODEL_BYTES = 16_093_603
# A class is heard when its score reaches MIN_SCORE while the sound rises
# RISE_DB over the ambient floor. loud_change needs no class, only LOUD_DB.
MIN_SCORE = _number("CAMERA_SOUND_MIN_SCORE", 0.5)
RISE_DB = _number("CAMERA_SOUND_RISE_DB", 6)
LOUD_DB = _number("CAMERA_SOUND_LOUD_DB", 24)
# The same class is not heard again on a camera for this long.
COOLDOWN_S = _number("CAMERA_SOUND_COOLDOWN_S", 5)
# A clip runs from BEFORE_S before the first detection to AFTER_S after it.
BEFORE_S = AFTER_S = 10.0
# At most one capture a camera in this time.
GAP_S = max(AFTER_S, _number("CAMERA_SOUND_GAP_S", 30))
KEEP = max(1, int(_number("CAMERA_SOUND_KEEP", 300)))
# Of the captures in which a loud change is the only thing heard, this many
# are kept, so that they cannot crowd out the others.
KEEP_LOUD = max(1, int(_number("CAMERA_SOUND_KEEP_LOUD", 50)))
# The rise is measured on the loudest bins that add up to this long.
DURATION_MS = 20
# Windows in a row a class must be heard in.
PERSISTENCE = 1

RATE = media.RATE
SIZE = 15_600  # one YAMNet window, 0.975 s
HOP = 7_680  # 0.48 s: two windows a second
WINDOW_MS = SIZE * 1000 // RATE

# Indices into YAMNet's 521 scores, checked against ``yamnet_classes.NAMES``
# by the tests. A class scores as its best index.
INDICES = {
    "knock": (353,),
    "bark": (69, 70, 72, 73, 74),
    "impact": (352, 434, 454, 455, 460, 463, 464),
    "bang": (420, 421, 426, 427, 428),
    "alarm": (304, 382, 390, 393, 394),
    "horn": (302, 312),
    "skid": (306, 307),
    "shout": (6, 7, 8, 9, 10),
    "scream": (11,),
    "cry": (19, 20, 22),
}
# Breaking glass needs both Glass and Shatter, not a glass clink alone.
GLASS = (435, 437)
CLASSES = (*INDICES, "glass_break", "loud_change")
# Heard at 0.2 or more, these are noted on a detection. They suppress nothing.
# Heard at 0.2 or more, these explain a loud window: aircraft, thunder and
# garden machines. A loud_change is not raised then. Classes are not affected.
KNOWN_NOISE = (280, 281, 329, 330, 331, 333, 334, 340, 341, 418)
INTERFERENCE = {"wind": (277, 279), "rain": (283, 284, 285), "echo": (506,)}

ID = re.compile(r"[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}")
MARKS = ("right", "wrong")
NOTE_MAX = 500
# Compressed packets kept per camera: the pre-roll, a key-frame interval,
# the post-roll and room to spare.
RING_S = 45.0
RING_BYTES = 96 << 20
# A Fluent reader that fails this often within STRIKE_S while sound is on
# reads without sound for PAUSE_S, in case sound is the reason.
STRIKES, STRIKE_S, PAUSE_S = 3, 600.0, 1800.0
# A live picture older than this is not the picture of a detection.
PICTURE_S = 20.0


def iso(at: float) -> str:
    return datetime.fromtimestamp(at).astimezone().isoformat(timespec="milliseconds")


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)


@dataclass(frozen=True)
class Rules:
    min_score: float = field(default_factory=lambda: MIN_SCORE)
    rise_db: float = field(default_factory=lambda: RISE_DB)
    loud_db: float = field(default_factory=lambda: LOUD_DB)
    cooldown_s: float = field(default_factory=lambda: COOLDOWN_S)
    duration_ms: int = DURATION_MS
    persistence: int = PERSISTENCE


class Yamnet:
    """The pinned model on the CPU, one thread."""

    def __init__(self, path: Path):
        with path.open("rb") as stream:
            graph = stream.read(MODEL_BYTES + 1)
        if sha256(graph).hexdigest() != MODEL_SHA256:
            raise ValueError("incorrect YAMNet checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(graph, options, providers=["CPUExecutionProvider"])

    def scores(self, samples):
        (scores,) = self.session.run(["output_0"], {"waveform": samples})
        if scores.shape != (1, 521) or not ((scores >= 0) & (scores <= 1)).all():
            raise ValueError("invalid YAMNet scores")
        return scores[0]


@dataclass
class Trigger:
    """One class on one camera: fires at an onset, then waits out its cooldown."""

    streak: int = 0
    latched: bool = False
    ready: float = 0.0

    def step(self, rules: Rules, at: float, *, high: bool, released: bool) -> bool:
        if released:
            self.latched = False
        self.streak = self.streak + 1 if high else 0
        if self.latched or self.streak < rules.persistence:
            return False
        # An onset inside the cooldown cannot fire later just by persisting.
        self.latched = True
        if at < self.ready:
            return False
        self.ready = at + rules.cooldown_s
        return True


class Analyzer:
    """PCM in, one row per window out. Keeps only the next window's overlap."""

    def __init__(self, classifier, rules: Rules | None = None):
        self.classifier, self.rules = classifier, rules or Rules()
        self.triggers = {label: Trigger() for label in CLASSES}
        self.samples = np.zeros(SIZE, dtype=np.float32)
        self.used = 0
        self.next = None  # when the next sample is expected
        self.floor = None
        self.level = None
        self.holes = 0

    def feed(self, block, at: float) -> list[dict]:
        """Take 16 kHz mono float PCM whose first sample is at `at` seconds."""
        if self.next is not None and abs(at - self.next) > 0.1:
            # Sound is missing here. Never join two pieces into one window.
            self.used = 0
            self.holes += 1
        rows = []
        while block.size:
            n = min(SIZE - self.used, block.size)
            self.samples[self.used : self.used + n] = block[:n]
            block = block[n:]
            self.used += n
            at += n / RATE
            if self.used == SIZE:
                rows.append(self._classify(at))
                self.samples[:-HOP] = self.samples[HOP:]
                self.used -= HOP
        self.next = at
        return rows

    def _classify(self, end: float) -> dict:
        samples, rules = self.samples, self.rules
        if not np.isfinite(samples).all():
            raise ValueError("invalid PCM")
        # RMS against digital full scale in 5 ms bins. A short impulse need
        # not dominate the average across a whole second.
        bins = samples.reshape(-1, RATE // 200)
        power = np.einsum("ij,ij->i", bins, bins) / bins.shape[1]
        level = max(-70.0, 10 * log10(max(float(power.mean()), 1e-10)))
        clipping = np.count_nonzero(np.abs(samples) >= 0.999) >= SIZE // 100
        silent = bool(power.max() < 1e-7)
        floor = self.floor
        if not clipping:
            # Follow a falling floor quickly but limit upward drift during a sound.
            self.floor = level if floor is None else floor + min(0.5, (level - floor) * 0.25)
        self.level = level
        row = {
            "t": end - SIZE / RATE / 2,  # the middle of the window
            "state": "silence" if silent else "warming" if floor is None else "clear",
            "level": round(level, 1),
            "floor": None if floor is None else round(floor, 1),
            "rise": None,
            "interference": None,
            "scores": {},
            "top": [],
            "hits": {},
        }
        if silent or floor is None:
            for trigger in self.triggers.values():
                trigger.streak = 0
                if silent:
                    trigger.latched = False
            return row
        vector = self.classifier.scores(samples)
        scores = {name: float(max(vector[i] for i in found)) for name, found in INDICES.items()}
        scores["glass_break"] = float(min(vector[i] for i in GLASS))
        # The quietest of the loudest bins sets the rise.
        count = max(1, rules.duration_ms // 5)
        active = np.partition(power, -count)[-count]
        rise = 10 * log10(max(float(active), 1e-10)) - floor
        # An independent level fact, never a guessed class.
        scores["loud_change"] = min(1.0, max(0.0, rise / 60))
        known = max(vector[i] for i in KNOWN_NOISE) >= 0.2
        hits = {}
        for label, trigger in self.triggers.items():
            score = scores[label]
            if label == "loud_change":
                high = rise >= rules.loud_db and not known
                released = rise < rules.loud_db - 3
            else:
                high = rise >= rules.rise_db and score >= rules.min_score
                released = rise < rules.rise_db - 3 or score < rules.min_score * 0.7
            if trigger.step(rules, end, high=high, released=released):
                hits[label] = score
        if len(hits) > 1:
            hits.pop("loud_change", None)
        # Wind, rain and clipping are noted. The window is judged all the same.
        row["interference"] = "clipping" if clipping else next(
            (name for name, found in INTERFERENCE.items() if max(vector[i] for i in found) >= 0.2), None
        )
        row["rise"] = round(rise, 1)
        row["scores"] = {name: round(score, 3) for name, score in scores.items()}
        row["top"] = [
            {"name": NAMES[i], "score": round(float(vector[i]), 3)} for i in np.argsort(vector)[:-6:-1]
        ]
        row["hits"] = hits
        return row


def remux(blob: bytes, path: Path, timeout: float = 60.0) -> dict:
    """Write one clip in a child process, so no camera data is parsed in the worker."""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "haven_camera.sound_media", str(path)],
        input=blob,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
        timeout=timeout,
        check=False,
    )
    if done.returncode:
        raise RuntimeError("the clip could not be written")
    return json.loads(done.stdout)


class Store:
    """The captures on the disk: one folder each, the newest `keep` of them."""

    def __init__(self, root: Path, keep: int | None = None, keep_loud: int | None = None):
        self.root = root
        self.keep = KEEP if keep is None else keep
        self.keep_loud = KEEP_LOUD if keep_loud is None else keep_loud
        self.lock = threading.Lock()

    def path(self, name: str) -> Path | None:
        """A capture's folder. Anything but a plain capture id is not one."""
        if not isinstance(name, str) or not ID.fullmatch(name):
            return None
        path = self.root / name
        return path if (path / "capture.json").is_file() else None

    def names(self) -> list[str]:
        """Every capture, newest first."""
        try:
            found = [p.name for p in self.root.iterdir() if ID.fullmatch(p.name)]
        except OSError:
            return []
        return sorted((n for n in found if (self.root / n / "capture.json").is_file()), reverse=True)

    def read(self, name: str) -> dict | None:
        try:
            return json.loads((self.root / name / "capture.json").read_text())
        except (OSError, ValueError):
            return None

    def rows(self) -> list[dict]:
        return [row for row in map(self.read, self.names()) if isinstance(row, dict)]

    def usage(self) -> dict:
        count = size = 0
        for name in self.names():
            count += 1
            for file in ("clip.mp4", "thumb.jpg", "capture.json"):
                try:
                    size += (self.root / name / file).stat().st_size
                except OSError:
                    pass
        return {"count": count, "bytes": size, "keep": self.keep, "keep_loud": self.keep_loud}

    def add(self, name: str, data: dict, blob: bytes, picture=None) -> dict:
        """Write one capture: built beside the others, then renamed into place."""
        if not ID.fullmatch(name):
            raise ValueError("invalid capture id")
        tmp = self.root / f".tmp-{name}"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        try:
            made = remux(blob, tmp / "clip.mp4")
            data["clip"].update(bytes=made["bytes"], audio_track=made["audio"])
            data["thumb"] = False
            if picture is not None:
                try:
                    from PIL import Image

                    width, height, rgb = picture
                    Image.frombytes("RGB", (width, height), rgb).save(tmp / "thumb.jpg", quality=85)
                    data["thumb"] = True
                except Exception:  # noqa: BLE001 - a capture without a picture is still one
                    pass
            write_json(tmp / "capture.json", data)
            with self.lock:
                final = self.root / name
                shutil.rmtree(final, ignore_errors=True)
                tmp.rename(final)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        self.prune()
        return data

    def prune(self):
        """Keep the newest `keep`, and of the captures with only a loud change the
        newest `keep_loud`. Also clears what a stopped worker left half written."""
        with self.lock:
            names = self.names()
            # Only a capture whose every detection is a loud change counts here.
            # One that also heard a bark is kept as any other capture is.
            loud = [n for n in names if ((self.read(n) or {}).get("classes") or []) == ["loud_change"]]
            gone = set(loud[self.keep_loud :])
            gone.update([n for n in names if n not in gone][self.keep :])
            for name in gone:
                shutil.rmtree(self.root / name, ignore_errors=True)
            try:
                for path in self.root.glob(".tmp-*"):
                    if time.time() - path.stat().st_mtime > 600:
                        shutil.rmtree(path, ignore_errors=True)
            except OSError:
                pass

    def mark(self, name: str, changes: dict) -> dict | None:
        """Store the owner's `mark` and `note`. Only the keys given change."""
        with self.lock:
            path = self.path(name)
            data = self.read(name) if path else None
            if data is None:
                return None
            data.update(changes)
            write_json(path / "capture.json", data)
            return data

    def delete(self, name: str) -> bool:
        with self.lock:
            path = self.path(name)
            if path is None:
                return False
            shutil.rmtree(path, ignore_errors=True)
            return True

    def clear(self) -> int:
        with self.lock:
            names = self.names()
            for name in names:
                shutil.rmtree(self.root / name, ignore_errors=True)
            return len(names)

    def page(self, camera="", heard="", mark="", limit=50, before="") -> dict:
        """Captures newest first, with the counts over all of them."""
        rows = self.rows()
        said = lambda row: row.get("mark") if row.get("mark") in MARKS else "unmarked"  # noqa: E731
        marks = Counter()
        classes = {name: Counter() for name in CLASSES}
        cameras = Counter()
        for row in rows:
            marks[said(row)] += 1
            cameras[row.get("camera")] += 1
            for name in row.get("classes") or ():
                classes.setdefault(name, Counter())[said(row)] += 1
        tally = lambda c: {**{mark: c[mark] for mark in (*MARKS, "unmarked")}, "total": sum(c.values())}  # noqa: E731
        wanted = [
            row
            for row in rows
            if (not camera or row.get("camera") == camera)
            and (not heard or heard in (row.get("classes") or ()))
            and (not mark or said(row) == mark)
        ]
        after = [row for row in wanted if not before or row.get("id", "") < before]
        limit = max(1, min(int(limit), 300))
        shown = after[:limit]
        return {
            "captures": shown,
            "next": shown[-1]["id"] if len(after) > limit else None,
            "matching": len(wanted),
            "total": len(rows),
            "counts": {
                "marks": tally(marks),
                "classes": {name: tally(count) for name, count in classes.items()},
                "cameras": dict(cameras),
            },
        }


class Packet(NamedTuple):
    kind: str  # "v" or "a"
    t: float  # decode time on the wall clock
    end: float
    pts: int
    dts: int
    dur: int
    key: bool
    data: bytes


@dataclass
class Capture:
    at: float  # the first detection
    start: float
    end: float
    detections: list
    picture: tuple | None  # (width, height, rgb) of the live picture then


class Listener:
    """One camera's sound: its packets, its analysis and its open capture."""

    def __init__(self, sound: "Sound", cam):
        self.sound = sound
        self.cam = cam
        self.id = cam.id
        self.lock = threading.Lock()
        self.session = 0
        self.live = False  # a reader is sending
        self.tapped = False  # the reader was last opened with sound
        self.streams = None  # the newest start message: what the stream holds
        self.offset = None  # wall clock minus stream clock
        self.packets: deque[Packet] = deque()
        self.bytes = 0
        self.newest = {}  # kind -> time of its newest packet
        self.analyzer = None
        self.capture: Capture | None = None
        self.last = None  # the first detection of the newest capture
        self.heard = None  # the newest detection, for the status
        self.counts = Counter()
        self.error = None
        self.strikes = deque()
        self.paused_until = 0.0

    # The reader's side: called on the event loop.

    def attach(self, key, fd: int):
        """Read one Fluent reader's sound pipe in a thread of its own."""
        with self.lock:
            self.session += 1
            session = self.session
        threading.Thread(
            target=self._run, args=(fd, session), name=f"sound-{self.id}", daemon=True
        ).start()

    def strike(self, now: float):
        """The Fluent reader failed. Sound steps aside if that keeps happening."""
        with self.lock:
            if not self.tapped:
                return
            self.strikes.append(now)
            while now - self.strikes[0] > STRIKE_S:
                self.strikes.popleft()
            if len(self.strikes) >= STRIKES:
                self.strikes.clear()
                self.paused_until = now + PAUSE_S
                self.tapped = False
                self.counts["pauses"] += 1
                self._note(f"the low-quality stream failed {STRIKES} times with sound on: sound paused")

    # The listening thread.

    def _run(self, fd: int, session: int):
        try:
            with os.fdopen(fd, "rb") as pipe:
                while (message := media.unpack(pipe)) is not None:
                    with self.lock:
                        if session != self.session:
                            return
                        self.live = True
                        self._take(*message)
        except Exception as error:  # noqa: BLE001 - sound never stops anything else
            with self.lock:
                self._failed("listening", error)
        finally:
            with self.lock:
                if session == self.session:
                    self._cut("the stream ended")
                    self.live = False

    def _note(self, text: str):
        self.counts["errors"] += 1
        self.error = {"at": iso(time.time()), "error": text}
        self.sound.log("sound", self.id, text)

    def _failed(self, what: str, error: Exception):
        self._note(f"{what}: {type(error).__name__}")

    def _take(self, head: dict, body: bytes):
        kind = head["k"]
        if kind == "start":
            self._cut("the stream restarted")
            self.streams = head
            self.counts["sessions"] += 1
        elif kind in ("v", "a"):
            self._packet(kind, head, body)
        elif kind == "p":
            self._pcm(head, body)
        elif kind == "gap":
            self.counts["dropped"] += int(head.get("dropped", 0))
            self._cut("sound was dropped")
        elif kind == "error":
            self._note(str(head.get("what"))[:120])

    def _packet(self, kind: str, head: dict, body: bytes):
        info = (self.streams or {}).get("video" if kind == "v" else "audio")
        if not info:
            return
        tick = info["num"] / info["den"]
        at = head["dts"] * tick
        if self.offset is None:
            self.offset = head["wall"] - at
        t = self.offset + at
        last = self.newest.get(kind)
        if last is not None and not 0 <= t - last < 5:
            # The stream's clock jumped. What is held cannot be joined to it.
            self.counts["jumps"] += 1
            self._cut("the stream's clock jumped")
            self.offset = head["wall"] - at
            t = head["wall"]
        self.newest[kind] = t
        self.packets.append(
            Packet(kind, t, t + head["dur"] * tick, head["pts"], head["dts"], head["dur"], bool(head.get("key")), body)
        )
        self.bytes += len(body)
        while self.packets and (t - self.packets[0].t > RING_S or self.bytes > RING_BYTES):
            self.bytes -= len(self.packets.popleft().data)
        capture = self.capture
        if capture is not None:
            video, audio = self.newest.get("v"), self.newest.get("a", t)
            if video is not None and (min(video, audio) >= capture.end or video >= capture.end + 1):
                self._close(None)

    def _pcm(self, head: dict, body: bytes):
        if self.offset is None:
            return
        try:
            analyzer = self.analyzer
            if analyzer is None:
                classifier = self.sound.classifier
                if classifier is None:
                    return
                analyzer = self.analyzer = Analyzer(classifier, self.sound.rules)
            block = np.frombuffer(body, dtype=np.float32)
            for row in analyzer.feed(block, self.offset + head["t"]):
                self.counts["windows"] += 1
                for label, score in row["hits"].items():
                    self._detected(row, label, score)
        except Exception as error:  # noqa: BLE001
            self.analyzer = None  # start again with the next sound
            self._failed("analysis", error)

    def _detected(self, row: dict, label: str, score: float):
        at = row["t"]
        detection = {
            "t": at,
            "class": label,
            "score": round(score, 3),
            "level_dbfs": row["level"],
            "floor_dbfs": row["floor"],
            "rise_db": row["rise"],
            "interference": row["interference"],
            "scores": row["scores"],
            "top": row["top"],
        }
        self.counts["detections"] += 1
        self.heard = {"at": iso(at), "class": label, "score": detection["score"]}
        capture = self.capture
        if capture is not None and at <= capture.end:
            capture.detections.append(detection)
            self.counts["merged"] += 1
        elif self.last is not None and 0 <= at - self.last < self.sound.gap_s:
            self.counts["skipped"] += 1
        else:
            latest = getattr(self.cam, "latest", None)
            fresh = latest is not None and time.time() - latest[4] < PICTURE_S
            self.capture = Capture(at, at - BEFORE_S, at + AFTER_S, [detection], latest[:3] if fresh else None)
            self.last = at

    def _cut(self, why: str):
        """What is held ends here: save the open capture short, then start empty."""
        self._close(why)
        self.packets.clear()
        self.bytes = 0
        self.newest = {}
        self.offset = None

    def _close(self, cut: str | None):
        capture, self.capture = self.capture, None
        if capture is None:
            return
        # From the key frame at or before the start, else the first one held.
        keys = [p.t for p in self.packets if p.kind == "v" and p.key]
        first = max((t for t in keys if t <= capture.start), default=min(keys, default=None))
        chosen = [p for p in self.packets if first is not None and first <= p.t < capture.end]
        if not chosen or self.streams is None:
            self._note("capture: no key frame was held")
            return
        self.counts["saving"] += 1
        threading.Thread(
            target=self._save, args=(capture, self.streams, chosen, cut), name=f"sound-save-{self.id}", daemon=True
        ).start()

    # A thread per capture.

    def _save(self, capture: Capture, streams: dict, packets: list, cut: str | None):
        try:
            video, audio = streams["video"], streams.get("audio")
            start, end = packets[0].t, max(p.end for p in packets)
            name = f"{datetime.fromtimestamp(capture.at).strftime('%Y%m%d-%H%M%S')}-{self.id}"
            classes = list(dict.fromkeys(d["class"] for d in capture.detections))
            data = {
                "id": name,
                "camera": self.id,
                "camera_name": self.name,
                "at": iso(capture.at),
                "classes": classes,
                "clip": {
                    "from": iso(start),
                    "to": iso(end),
                    "duration_ms": round((end - start) * 1000),
                    "video": video["codec"],
                    "size": [video["width"], video["height"]],
                    "audio": audio["codec"] if audio else None,
                    "audio_rate": audio["rate"] if audio else None,
                    "cut": cut,
                },
                "window_ms": WINDOW_MS,
                "detections": [
                    {
                        "offset_ms": round((d["t"] - start) * 1000),  # the middle of its window
                        "at": iso(d["t"]),
                        **{k: v for k, v in d.items() if k != "t"},
                    }
                    for d in capture.detections
                ],
                "thumb": False,
                "mark": None,
                "note": None,
            }
            parts = [media.pack({"k": "start", "video": video, "audio": audio})]
            parts += [
                media.pack({"k": p.kind, "pts": p.pts, "dts": p.dts, "dur": p.dur, "key": p.key}, p.data)
                for p in packets
            ]
            self.sound.store.add(name, data, b"".join(parts), capture.picture)
            with self.lock:
                self.counts["captures"] += 1
            self.sound.log("sound capture", name, ", ".join(classes))
        except Exception as error:  # noqa: BLE001
            with self.lock:
                self._failed("capture", error)
        finally:
            with self.lock:
                self.counts["saving"] -= 1

    @property
    def name(self) -> str:
        return (getattr(self.cam, "row", None) or {}).get("name") or self.id

    def state(self) -> dict:
        with self.lock:
            audio = (self.streams or {}).get("audio")
            analyzer = self.analyzer
            now = time.time()
            if now < self.paused_until:
                state = "paused"
            elif not self.live or self.streams is None:
                state = "waiting"  # for a Fluent reader that sends sound
            elif audio is None:
                state = "no_audio"
            else:
                state = "listening"
            counts = self.counts
            return {
                "id": self.id,
                "name": self.name,
                "state": state,
                "audio": None if self.streams is None else audio is not None,
                "codec": audio["codec"] if audio else None,
                "rate": audio["rate"] if audio else None,
                "channels": audio["channels"] if audio else None,
                "video": self.streams["video"]["codec"] if self.streams else None,
                "windows": counts["windows"],
                "detections": counts["detections"],
                "captures": counts["captures"],
                "merged": counts["merged"],
                "skipped": counts["skipped"],
                "saving": counts["saving"],
                "errors": counts["errors"],
                "last_error": self.error,
                "level_dbfs": None if analyzer is None or analyzer.level is None else round(analyzer.level, 1),
                "floor_dbfs": None if analyzer is None or analyzer.floor is None else round(analyzer.floor, 1),
                "last_detection": self.heard,
                "open_capture": None if self.capture is None else iso(self.capture.at),
                "sessions": counts["sessions"],
                "dropped": counts["dropped"],
                "jumps": counts["jumps"],
                "holes": 0 if analyzer is None else analyzer.holes,
                "pauses": counts["pauses"],
                "paused_until": iso(self.paused_until) if now < self.paused_until else None,
                "buffer_s": round(self.packets[-1].t - self.packets[0].t, 1) if self.packets else 0.0,
                "buffer_mib": round(self.bytes / 2**20, 1),
            }


class Sound:
    """The whole test: the model, one listener per camera and the captures."""

    def __init__(self, root: Path, cameras=None, log=None, *, enabled=None, model=None, classifier=None,
                 rules: Rules | None = None, gap_s: float | None = None, keep: int | None = None):
        self.enabled = ENABLED if enabled is None else enabled
        self.cameras = cameras or (lambda: ())  # the cameras watched now
        self.log = log or (lambda *parts: None)
        self.store = Store(root, keep)
        self.rules = rules or Rules()
        self.gap_s = GAP_S if gap_s is None else gap_s
        self.listeners: dict[str, Listener] = {}
        self.model_path = MODEL if model is None else model
        self.classifier = classifier  # tests bring their own
        self.model_error = None
        if self.enabled and classifier is None:
            try:
                self.classifier = Yamnet(self.model_path)
            except Exception as error:  # noqa: BLE001 - reported, never fatal
                self.model_error = f"{type(error).__name__}: {str(error)[:120]}"
                self.log("sound: the model could not be loaded:", self.model_error)

    def tap(self, cam):
        """What `cam`'s next Fluent reader gives its sound pipe to, or None for no sound.

        None opens the stream exactly as without the sound test.
        """
        if not self.enabled:
            return None
        try:
            listener = self.listeners.get(cam.id)
            if listener is None:
                listener = self.listeners[cam.id] = Listener(self, cam)
            with listener.lock:
                listener.cam = cam
                listener.tapped = time.time() >= listener.paused_until
                return listener.attach if listener.tapped else None
        except Exception:  # noqa: BLE001
            return None

    def fluent_failed(self, camera: str):
        """Tell the sound test that a camera's Fluent reader had to be restarted."""
        listener = self.listeners.get(camera)
        if listener is not None:
            listener.strike(time.time())

    def state(self) -> dict:
        rows = []
        for cam in list(self.cameras()):
            listener = self.listeners.get(cam.id)
            if listener is not None:
                rows.append(listener.state())
            else:
                rows.append({"id": cam.id, "name": cam.row.get("name") or cam.id,
                             "state": "waiting" if self.enabled else "off", "audio": None})
        rules = self.rules
        return {
            "enabled": self.enabled,
            "model": {"loaded": self.classifier is not None, "path": str(self.model_path), "error": self.model_error},
            "classes": list(CLASSES),
            "settings": {
                "min_score": rules.min_score,
                "rise_db": rules.rise_db,
                "loud_db": rules.loud_db,
                "cooldown_s": rules.cooldown_s,
                "gap_s": self.gap_s,
                "before_s": BEFORE_S,
                "after_s": AFTER_S,
                "keep": self.store.keep,
            },
            "cameras": rows,
            "captures": self.store.usage(),
        }

    def summary(self) -> dict:
        """The short form for /health. It reads no disk."""
        rows = [listener.state() for listener in list(self.listeners.values())]
        return {
            "enabled": self.enabled,
            "model": self.classifier is not None,
            "listening": sum(row["state"] == "listening" for row in rows),
            "detections": sum(row["detections"] for row in rows),
            "captures": sum(row["captures"] for row in rows),
            "errors": sum(row["errors"] for row in rows),
        }


def routes(app, sound: Sound):
    """The sound test's routes on the worker's API."""
    from fastapi import Body, HTTPException, Request
    from fastapi.responses import FileResponse

    store = sound.store

    def folder(capture: str) -> Path:
        path = store.path(capture)
        if path is None:
            raise HTTPException(404)
        return path

    def send(path: Path, media_type: str):
        if not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, media_type=media_type, headers={"Cache-Control": "private, no-cache"})

    @app.get("/sound")
    def sound_state():
        """Is the test on, what each camera hears and how much is stored."""
        return sound.state()

    @app.get("/sound/captures")
    def sound_captures(request: Request, camera: str = "", mark: str = "", limit: int = 50, before: str = ""):
        """Captures newest first. `class` and `mark` (right, wrong, unmarked) filter.

        `before` is the `next` of the page before. `counts` covers every
        capture, whatever the filter.
        """
        heard = request.query_params.get("class", "")
        if heard and heard not in CLASSES:
            raise HTTPException(422, "class is one of " + ", ".join(CLASSES))
        if mark not in ("", *MARKS, "unmarked"):
            raise HTTPException(422, "mark is right, wrong or unmarked")
        if before and not ID.fullmatch(before):
            raise HTTPException(422, "before is a capture id")
        return store.page(camera, heard, mark, limit, before)

    @app.delete("/sound/captures")
    def sound_clear():
        return {"deleted": store.clear()}

    @app.get("/sound/captures/{capture}")
    def sound_capture(capture: str):
        data = store.read(folder(capture).name)
        if data is None:
            raise HTTPException(404)
        return data

    @app.get("/sound/captures/{capture}/clip.mp4")
    def sound_clip(capture: str):
        return send(folder(capture) / "clip.mp4", "video/mp4")

    @app.get("/sound/captures/{capture}/thumb.jpg")
    def sound_thumb(capture: str):
        return send(folder(capture) / "thumb.jpg", "image/jpeg")

    @app.post("/sound/captures/{capture}/mark")
    def sound_mark(capture: str, body: dict = Body(...)):
        """Was this capture right? `mark` is right, wrong or null. `note` is optional."""
        changes = {}
        if "mark" in body:
            if body["mark"] is not None and body["mark"] not in MARKS:
                raise HTTPException(422, "mark is right, wrong or null")
            changes["mark"] = body["mark"]
        if "note" in body:
            note = body["note"]
            if note is not None and (not isinstance(note, str) or len(note) > NOTE_MAX):
                raise HTTPException(422, f"note is text of at most {NOTE_MAX} characters")
            changes["note"] = (note or "").strip() or None
        if not changes:
            raise HTTPException(422, "Send mark, note or both")
        data = store.mark(folder(capture).name, changes)
        if data is None:
            raise HTTPException(404)
        return data

    @app.delete("/sound/captures/{capture}")
    def sound_delete(capture: str):
        if not store.delete(folder(capture).name):
            raise HTTPException(404)
        return {"deleted": capture}
