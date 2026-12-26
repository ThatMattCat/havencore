"""Post-event Clear analysis for one event directory.

Decode the saved Clear segments once. Every frame goes into a browser-friendly
H.264 copy. A few frames per second are tiled through the detector, tracked on
the recording's own clock, and the best head crops go to the face service.
"""

import io
import json
import os
import shutil
import sys
import time
import urllib.request
import uuid
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from . import corrections, species, thumbs, zones
from . import subjects as grouping

# YOLOX-L, Apache-2.0, from the Megvii-BaseDetection/YOLOX 0.1.1rc0 release.
MODEL = Path(os.environ.get("CAMERA_CLEAR_MODEL", "/models/yolox_l.onnx"))
MODEL_SHA256 = "7860ae79de6c89a3c1eb72ae9a2756c0ccfbe04b7791bb5880afabd97855a411"
USE_GPU = os.environ.get("CAMERA_CLEAR_DEVICE", "gpu") != "cpu"
GPU_LIMIT_MIB = int(os.environ.get("CAMERA_GPU_LIMIT_MIB", "2048"))
GPU_RETRY_S = (10, 30)
# COCO class index to the event label and the more specific type.
CLASSES = {
    0: ("person", None),
    **{i: ("vehicle", kind) for i, kind in ((1, "bicycle"), (2, "car"), (3, "motorcycle"), (5, "bus"), (7, "truck"))},
    **{
        i: ("animal", kind)
        for i, kind in enumerate(
            ("bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe"), 14
        )
    },
}
CLASS_IDS = sorted(CLASSES)
FACE_URL = os.environ.get("FACE_URL", "")
SAMPLE_MS = int(os.environ.get("CAMERA_CLEAR_SAMPLE_MS", "200"))
PLAY_WIDTH = int(os.environ.get("CAMERA_PLAY_WIDTH", "3840"))
THREADS = int(os.environ.get("CAMERA_POST_THREADS", "8"))
MIN_SCORE = float(os.environ.get("CAMERA_CLEAR_MIN_SCORE", "0.4"))
MOTION_DELTA = int(os.environ.get("CAMERA_MOTION_DELTA", "14"))
MOTION_PIXELS = int(os.environ.get("CAMERA_MOTION_PIXELS", "5"))
HOT_MS = 2000
LOST_MS = 1500
# A face narrower than about 48 px cannot be matched. That is a person
# roughly 260 px tall in the Clear picture.
FACE_MIN_PERSON_PX = 260
# Video of an event with nothing moving is deleted after its first analysis.
MEDIA = Path(os.environ.get("CAMERA_MEDIA", "/media"))
KEEP_EMPTY = os.environ.get("CAMERA_KEEP_EMPTY", "0").lower() in ("1", "true", "yes")
FACE_VIEWS = 3
FACE_SPACING_MS = 400
FACE_BATCH = 24


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)


def iou(a, b):
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    if w <= 0 or h <= 0:
        return 0.0
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def inside(a, b):
    """Fraction of box a covered by box b."""
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    area = (a[2] - a[0]) * (a[3] - a[1])
    return w * h / area if w > 0 and h > 0 and area > 0 else 0.0


def nvidia_wheels():
    """Find CUDA and cuDNN in the wheels they were installed from."""
    import ctypes
    import glob
    import site

    wanted = (
        "cuda_runtime/lib/libcudart.so.*",
        "cublas/lib/libcublasLt.so.*",
        "cublas/lib/libcublas.so.*",
        "cufft/lib/libcufft.so.*",
        "curand/lib/libcurand.so.*",
        "cudnn/lib/libcudnn.so.*",
    )
    for root in site.getsitepackages():
        for pattern in wanted:
            for path in sorted(glob.glob(f"{root}/nvidia/{pattern}")):
                ctypes.CDLL(path, mode=ctypes.RTLD_GLOBAL)


class Detector:
    """YOLOX-L on the GPU, or on the CPU when the GPU has no room.

    Another service can fill the GPU at any moment. A failed load or call is
    retried after a pause, then the rest of the clip runs on the CPU.
    """

    size = 640

    def __init__(self):
        self.graph = MODEL.read_bytes()
        if sha256(self.graph).hexdigest() != MODEL_SHA256:
            raise ValueError("incorrect YOLOX model checksum")
        self.calls = 0
        self.seconds = 0.0
        self.retries = 0
        self.note = None
        self.device = None
        self.session = None
        grids, strides = [], []
        for stride in (8, 16, 32):
            n = self.size // stride
            ys, xs = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
            grids.append(np.stack((xs, ys), 2).reshape(-1, 2))
            strides.append(np.full((n * n, 1), stride))
        self.grid = np.concatenate(grids).astype(np.float32)
        self.stride = np.concatenate(strides).astype(np.float32)
        self.open(USE_GPU)
        for pause in GPU_RETRY_S if USE_GPU else ():
            # A full GPU at the start gets the same patience as one mid-clip.
            if self.device == "gpu" or not (self.note or "").startswith("GPU load failed"):
                break
            self.retries += 1
            time.sleep(pause)
            self.open(True)

    def open(self, gpu):
        self.session = None
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        if gpu and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                if hasattr(ort, "preload_dlls"):
                    ort.preload_dlls()
                else:
                    nvidia_wheels()
                session = ort.InferenceSession(
                    self.graph,
                    options,
                    providers=[
                        (
                            "CUDAExecutionProvider",
                            {
                                "device_id": 0,
                                "gpu_mem_limit": GPU_LIMIT_MIB << 20,
                                "arena_extend_strategy": "kSameAsRequested",
                                "cudnn_conv_algo_search": "HEURISTIC",
                            },
                        )
                    ],
                )
                if "CUDAExecutionProvider" in session.get_providers():
                    self.session, self.device = session, "gpu"
                    return
                self.note = "GPU provider did not load"
            except Exception as error:  # noqa: BLE001 - usually no free memory
                self.note = f"GPU load failed: {type(error).__name__}"
        elif gpu:
            self.note = "no GPU runtime in this image"
        self.session = ort.InferenceSession(
            self.graph, options, providers=["CPUExecutionProvider"]
        )
        self.device = "cpu"

    def run(self, blob):
        started = time.time()
        try:
            for pause in (*GPU_RETRY_S, None):
                try:
                    return self.session.run(None, {"images": blob})[0][0]
                except Exception as error:  # noqa: BLE001
                    if self.device != "gpu":
                        raise
                    # Free our share first. The other job may only need a moment.
                    self.retries += 1
                    self.note = f"GPU call failed: {type(error).__name__}"
                    self.session = None
                    if pause is None:
                        self.open(False)
                    else:
                        time.sleep(pause)
                        self.open(True)
            return self.session.run(None, {"images": blob})[0][0]
        finally:
            self.calls += 1
            self.seconds += time.time() - started

    def report(self):
        row = {
            "model": "yolox_l",
            "device": self.device,
            "calls": self.calls,
            "seconds": round(self.seconds, 1),
        }
        if self.retries:
            row["retries"] = self.retries
        if self.note:
            row["note"] = self.note
        return row

    def windows(self, width, height):
        """Fine tiles for distant subjects, taller ones for close subjects and
        wide ones for anything larger than the picture is tall."""
        rows = []
        for w, h, step in (
            (self.size, self.size, 480),
            (height, height, int(height * 0.75)),
            (int(height * 16 / 9), height, int(height * 16 / 27)),
        ):
            w, h = min(w, width), min(h, height)
            xs = list(range(0, max(1, width - w + 1), step))
            ys = list(range(0, max(1, height - h + 1), step))
            if xs[-1] != width - w:
                xs.append(width - w)
            if ys[-1] != height - h:
                ys.append(height - h)
            rows += [(x, y, w, h) for y in ys for x in xs]
        return list(dict.fromkeys(rows))

    def scale(self, w, h):
        return self.size / max(w, h)

    def tile(self, levels, x, y, w, h):
        """Candidates in one tile, in tile pixels.

        Each tile size has its own copy of the picture at the scale where the
        tile is 640 pixels on its longer side, so a tile is a plain crop.
        """
        scale = self.scale(w, h)
        level = levels[scale]
        left, top = round(x * scale), round(y * scale)
        crop = level[top : top + self.size, left : left + self.size]
        if crop.shape[:2] != (self.size, self.size):
            tile = np.full((self.size, self.size, 3), 114, np.uint8)
            tile[: crop.shape[0], : crop.shape[1]] = crop
            crop = tile
        # The released YOLOX weights take BGR in 0-255 without normalising.
        blob = np.ascontiguousarray(crop[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32)
        out = self.run(blob)
        scores = out[:, 4:5] * out[:, 5:]
        keep = scores[:, CLASS_IDS].max(1) >= MIN_SCORE
        out, scores = out[keep], scores[keep][:, CLASS_IDS]
        centre = (out[:, :2] + self.grid[keep]) * self.stride[keep]
        half = np.exp(out[:, 2:4]) * self.stride[keep] / 2
        boxes = np.concatenate((centre - half, centre + half), 1) / scale
        boxes = np.clip(boxes, 0, (w, h, w, h))
        rows = []
        for box, row in zip(boxes, scores):
            best = int(row.argmax())
            label, kind = CLASSES[CLASS_IDS[best]]
            rows.append((float(row[best]), label, kind, tuple(map(float, box))))
        return rows

    def detect(self, frame, width, height, windows):
        """Scan the given tiles of one decoded frame at working size."""
        levels = {}
        for scale in {self.scale(w, h) for _, _, w, h in windows}:
            levels[scale] = frame.to_ndarray(
                width=round(width * scale),
                height=round(height * scale),
                format="rgb24",
                interpolation="AREA",
            )
        found = []
        for x, y, w, h in windows:
            for score, label, kind, (left, top, right, bottom) in self.tile(levels, x, y, w, h):
                # A box cut by an inner tile edge is a partial view of something
                # a neighbouring or larger tile sees whole.
                cut = (
                    (left < 0.02 * w and x > 0)
                    or (top < 0.02 * h and y > 0)
                    or (right > 0.98 * w and x + w < width)
                    or (bottom > 0.98 * h and y + h < height)
                )
                found.append(
                    {
                        "label": label,
                        "type": kind,
                        "score": score - (0.25 if cut else 0),
                        "raw": score,
                        "cut": cut,
                        "box": (
                            (x + left) / width,
                            (y + top) / height,
                            (x + right) / width,
                            (y + bottom) / height,
                        ),
                    }
                )
        found.sort(key=lambda d: -d["score"])
        kept = []
        for d in found:
            # Half an object can look like something else, such as a person
            # without a head read as a dog. The whole object wins.
            cut = d.pop("cut")
            if any(
                (k["label"] == d["label"] or cut)
                and (iou(k["box"], d["box"]) > 0.45 or inside(d["box"], k["box"]) > 0.7)
                for k in kept
            ):
                continue
            kept.append(d)
        for d in kept:
            d["score"] = d.pop("raw")
        return kept


class Tracks:
    def __init__(self):
        self.live = []
        self.done = []

    def update(self, t, detections):
        for track in [x for x in self.live if t - x["points"][-1]["t"] > LOST_MS]:
            self.live.remove(track)
            self.done.append(track)
        pairs = []
        for ti, track in enumerate(self.live):
            last = track["points"][-1]["box"]
            for di, d in enumerate(detections):
                if d["label"] != track["label"]:
                    continue
                overlap = iou(last, d["box"])
                cx = abs((last[0] + last[2]) - (d["box"][0] + d["box"][2])) / 2
                cy = abs((last[1] + last[3]) - (d["box"][1] + d["box"][3])) / 2
                # Without overlap the centres must be close for the object's own
                # size, with more room after a gap, and the sizes must be alike.
                room = 0.75 * min(3.0, max(1.0, (t - track["points"][-1]["t"]) / 400))
                wide = max(last[2] - last[0], d["box"][2] - d["box"][0])
                tall = max(last[3] - last[1], d["box"][3] - d["box"][1])
                ratio = ((d["box"][2] - d["box"][0]) * (d["box"][3] - d["box"][1])) / max(
                    1e-9, (last[2] - last[0]) * (last[3] - last[1])
                )
                near = cx < wide * room and cy < tall * room and 1 / 4 < ratio < 4
                if overlap > 0.15 or near:
                    pairs.append((overlap - (cx + cy), ti, di))
        used_t, used_d = set(), set()
        for _, ti, di in sorted(pairs, reverse=True):
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            self.add(self.live[ti], t, detections[di])
        for di, d in enumerate(detections):
            if di not in used_d:
                track = {
                    "id": uuid.uuid4().hex[:8],
                    "label": d["label"],
                    "types": {},
                    "points": [],
                }
                self.live.append(track)
                self.add(track, t, d)

    @staticmethod
    def add(track, t, d):
        track["points"].append(
            {"t": int(t), "box": [round(v, 4) for v in d["box"]], "score": round(d["score"], 3)}
        )
        if d.get("type"):
            # How often and how surely the detector named each type.
            votes = track["types"].setdefault(d["type"], [0, 0.0])
            votes[0] += 1
            votes[1] += d["score"]

    def finish(self):
        rows = []
        for track in self.done + self.live:
            points = track["points"]
            if len(points) < 3:
                continue
            # Ignore the odd partial box. A parked car must not look like a moving one.
            xs = sorted((p["box"][0] + p["box"][2]) / 2 for p in points)
            ys = sorted(p["box"][3] for p in points)
            trim = len(points) // 10
            track["static"] = (
                xs[-1 - trim] - xs[trim] < 0.015 and ys[-1 - trim] - ys[trim] < 0.03
            )
            types = track.pop("types")
            track["type"] = max(types, key=lambda k: types[k][1]) if types else None
            if types:
                # Kept as the detector gave them: [detections, summed score] per type.
                track["types"] = {k: [n, round(score, 2)] for k, (n, score) in types.items()}
            rows.append(track)
        # One object can earn two labels, such as a person seen from behind
        # also read as a cat. The label it held for longer wins.
        rows.sort(key=lambda r: -len(r["points"]))
        kept = []
        for track in rows:
            same = 0
            for other in kept:
                if other["label"] == track["label"]:
                    continue
                times = {p["t"]: p["box"] for p in other["points"]}
                same = max(
                    same,
                    sum(1 for p in track["points"] if iou(times.get(p["t"], (0, 0, 0, 0)), p["box"]) > 0.6),
                )
            if same < 0.6 * len(track["points"]):
                kept.append(track)
        return sorted(kept, key=lambda r: r["points"][0]["t"])


def parked(track):
    """Has this vehicle sat still for its last three seconds?"""
    recent = [p for p in track["points"] if p["t"] >= track["points"][-1]["t"] - 3000]
    if recent[-1]["t"] - track["points"][0]["t"] < 3000:
        return False
    xs = sorted((p["box"][0] + p["box"][2]) / 2 for p in recent)
    ys = sorted(p["box"][3] for p in recent)
    return xs[-2] - xs[1] < 0.015 and ys[-2] - ys[1] < 0.03


def head_region(box, width, height):
    """Clear-pixel bounds of a person's head and shoulders, or None if too small."""
    left, top, right, bottom = box
    w, h = (right - left) * width, (bottom - top) * height
    if h < FACE_MIN_PERSON_PX:
        return None
    # A person cut off by the frame edge is wider than tall. Keep a square.
    tall = min(h, max(0.38 * h, 0.9 * w))
    x0 = int(max(0, left * width - 0.12 * w)) // 2 * 2
    x1 = int(min(width, right * width + 0.12 * w)) // 2 * 2
    y0 = int(max(0, top * height - 0.06 * h)) // 2 * 2
    y1 = int(min(height, top * height + tall))
    y1 = y0 + (y1 - y0) // 4 * 4  # whole chroma rows for crop_rgb
    if x1 - x0 < 64 or y1 - y0 < 64:
        return None
    return x0, y0, x1, y1


def crop_rgb(frame, x0, y0, x1, y1):
    """One region of a decoded frame as RGB, without converting the whole picture."""
    import av

    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return frame.to_ndarray(format="rgb24")[y0:y1, x0:x1]
    luma, blue, red = (
        np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size) for plane in frame.planes[:3]
    )
    w, h = x1 - x0, y1 - y0
    packed = np.empty((h * 3 // 2, w), np.uint8)
    packed[:h] = luma[y0:y1, x0:x1]
    packed[h : h + h // 4] = blue[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2].reshape(h // 4, w)
    packed[h + h // 4 :] = red[y0 // 2 : y1 // 2, x0 // 2 : x1 // 2].reshape(h // 4, w)
    small = av.VideoFrame.from_ndarray(packed, format=frame.format.name)
    small.colorspace, small.color_range = frame.colorspace, frame.color_range
    return small.to_ndarray(format="rgb24")


def colourless(frame):
    """Is this picture grey, as infrared night video is?"""
    if frame.format.name not in ("yuv420p", "yuvj420p"):
        return False
    for plane in frame.planes[1:3]:
        chroma = np.frombuffer(plane, np.uint8).reshape(-1, plane.line_size)[::16, ::16]
        if float(np.abs(chroma.astype(np.int16) - 128).mean()) > 2.0:
            return False
    return True


def join_subjects(rows, size, parts, finder):
    """Group the tracks into subjects and give each person subject one face vote."""
    by_id = {t["id"]: t for t in rows}
    forbid = set()
    while True:
        found, apart = grouping.group(rows, size, parts, finder.people, forbid)
        split = False
        for subject in found:
            if subject["label"] == "person" and not finder.pool(subject, by_id):
                # Two names in one subject: the join was wrong. Keep every
                # pair of its tracks apart and group again.
                ids = subject["tracks"]
                forbid.update(frozenset((a, b)) for a in ids for b in ids if a != b)
                split = True
        if not split:
            return found, apart


def post(path, files, fields=()):
    boundary = uuid.uuid4().hex
    body = b""
    for name, value in fields:
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="{name}"\r\n\r\n{value}\r\n'
        ).encode()
    for jpeg in files:
        body += (
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="f.jpg"\r\n'
            "Content-Type: image/jpeg\r\n\r\n"
        ).encode() + jpeg + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        FACE_URL + path,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=60) as reply:
        return json.load(reply)


class FaceFinder:
    """Score the head region of every frame and keep each track's best faces.

    The face service finds and measures the face in each region. A region
    with no usable face (the back of a head, a blur, a profile) leaves
    nothing behind. Only the kept views are matched and saved.
    """

    def __init__(self):
        self.queue = []
        self.tracks = {}
        self.views = {}  # track id -> its saved views, best first
        self.people = {}  # track id -> the enrolled person its own views matched
        self.summary = {"regions": 0, "requests": 0, "errors": 0, "seconds": 0.0}

    def add(self, track, t, rgb):
        out = io.BytesIO()
        Image.fromarray(rgb).save(out, "JPEG", quality=95, subsampling=0)
        self.queue.append((track, int(t), out.getvalue()))
        if len(self.queue) >= FACE_BATCH:
            self.flush()

    def call(self, path, files, fields=()):
        started = time.time()
        try:
            for attempt in range(2):
                self.summary["requests"] += 1
                try:
                    return post(path, files, fields)
                except Exception as error:  # noqa: BLE001 - the GPU may be busy
                    self.summary["errors"] += 1
                    self.summary["last_error"] = type(error).__name__
                    if attempt == 0:
                        time.sleep(3)
            return None
        finally:
            self.summary["seconds"] = round(self.summary["seconds"] + time.time() - started, 2)

    def flush(self):
        queue, self.queue = self.queue, []
        if not queue:
            return
        self.summary["regions"] += len(queue)
        reply = self.call("/api/track-faces/measure", [jpeg for _, _, jpeg in queue])
        for (track, t, jpeg), row in zip(queue, (reply or {}).get("results", [])):
            state = self.tracks.setdefault(
                track, {"frames": 0, "detected": 0, "usable": 0, "rejected": {}, "best": {}, "sure": []}
            )
            state["frames"] += 1
            if not row.get("faces"):
                continue
            state["detected"] += 1
            # Detections the face service was sure of, and when: a still
            # track needs several, spread in time, to count as a person.
            if row.get("usable") or row.get("reason") != "low_detector_confidence":
                state["sure"].append(t)
            if not row.get("usable"):
                reason = row.get("reason") or "unknown"
                state["rejected"][reason] = state["rejected"].get(reason, 0) + 1
                continue
            state["usable"] += 1
            rank = (row.get("reason") is None, row["score"])
            # Neighbouring frames look alike. Keep one view per short interval.
            bucket = t // FACE_SPACING_MS
            best = state["best"]
            if bucket not in best or rank > best[bucket]["rank"]:
                best[bucket] = {"rank": rank, "t": t, "jpeg": jpeg, "row": row}
            if len(best) > 24:
                for key in sorted(best, key=lambda k: best[k]["rank"])[:12]:
                    del best[key]

    def finish(self, directory, tracks):
        self.flush()
        shutil.rmtree(directory / "faces", ignore_errors=True)
        for track in tracks:
            state = self.tracks.get(track["id"])
            if track["label"] != "person" or not state:
                continue
            track["face_frames"] = state["frames"]
            track["face_detected"] = state["detected"]
            track["face_usable"] = state["usable"]
            track["face_sure"] = len(state["sure"])
            track["face_span_ms"] = max(state["sure"]) - min(state["sure"]) if state["sure"] else 0
            if state["rejected"]:
                track["face_rejected"] = state["rejected"]
            views = sorted(state["best"].values(), key=lambda c: c["rank"], reverse=True)
            if views and views[0]["rank"][0]:
                views = [c for c in views if c["rank"][0]]
            views = views[:FACE_VIEWS]
            if not views:
                continue
            reply = self.call(
                "/api/track-faces/identify",
                [c["jpeg"] for c in views],
                [("boxes", json.dumps([c["row"]["box"] for c in views]))],
            )
            (directory / "faces").mkdir(exist_ok=True)
            track["face"] = True
            track["faces"] = []
            for suffix, view in zip(("", "b", "c", "d", "e"), views):
                row = view["row"]
                image = Image.open(io.BytesIO(view["jpeg"]))
                x0, y0, x1, y1 = row["box"]
                half = max(x1 - x0, y1 - y0) * 0.8
                cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
                image.crop(
                    (
                        int(max(0, cx - half)),
                        int(max(0, cy - half)),
                        int(min(image.width, cx + half)),
                        int(min(image.height, cy + half)),
                    )
                ).save(directory / "faces" / f"{track['id']}{suffix}.jpg", "JPEG", quality=92)
                # The measured head region and face box, for naming it later.
                (directory / "faces" / f"{track['id']}{suffix}.region.jpg").write_bytes(
                    view["jpeg"]
                )
                entry = {"file": track["id"] + suffix, "t": view["t"], "box": row["box"]}
                for key in ("score", "width", "sharpness", "frontal", "yaw", "pitch", "reason"):
                    if row.get(key) is not None:
                        entry[key] = row[key]
                track["faces"].append(entry)
                view["file"] = entry["file"]
            self.views[track["id"]] = views
            if reply and reply.get("found"):
                self.people[track["id"]] = reply.get("person_id") or reply["name"]
            self.verdict(track, reply)
            for entry, score in zip(track["faces"], (reply or {}).get("view_scores", [])):
                if score is not None:
                    entry["match"] = score
        return self.summary

    @staticmethod
    def verdict(row, reply):
        """Write one face vote onto a track or a subject."""
        if reply is None:
            row["face_result"] = "service_unavailable"
        elif reply.get("found"):
            row["name"] = reply["name"]
            row["confidence"] = round(reply["confidence"], 3)
            row["face_result"] = "recognised"
        else:
            row["face_result"] = reply.get("reason") or "unknown_person"
            if reply.get("confidence") is not None:
                row["nearest_confidence"] = round(reply["confidence"], 3)
        if reply and reply.get("agreement") is not None:
            row["face_agreement"] = reply["agreement"]

    def pool(self, subject, tracks):
        """One face vote for a subject over the best views of all its tracks.

        Returns False when the pooled views matched different people, which
        means the join was wrong.
        """
        members = [tracks[i] for i in subject["tracks"]]
        for key in ("face_frames", "face_detected", "face_usable"):
            if any(key in t for t in members):
                subject[key] = sum(t.get(key, 0) for t in members)
        with_faces = [t for t in members if t.get("faces")]
        if not with_faces:
            return True
        if len(with_faces) == 1:
            # One track's views were already voted on. Do not ask twice.
            track = with_faces[0]
            subject["faces"] = [f["file"] for f in track["faces"]]
            for key in ("name", "confidence", "face_result", "nearest_confidence", "face_agreement"):
                if key in track:
                    subject[key] = track[key]
            return True
        views = sorted(
            (v for t in with_faces for v in self.views[t["id"]]),
            key=lambda c: c["rank"],
            reverse=True,
        )
        if views[0]["rank"][0]:
            views = [c for c in views if c["rank"][0]]
        chosen = []
        for view in views:
            if len(chosen) < FACE_VIEWS and all(abs(view["t"] - c["t"]) >= FACE_SPACING_MS for c in chosen):
                chosen.append(view)
        reply = self.call(
            "/api/track-faces/identify",
            [c["jpeg"] for c in chosen],
            [("boxes", json.dumps([c["row"]["box"] for c in chosen]))],
        )
        if reply and reply.get("reason") == "conflicting_views":
            return False
        subject["faces"] = [c["file"] for c in chosen]
        self.verdict(subject, reply)
        scores = (reply or {}).get("view_scores", [])
        if any(score is not None for score in scores):
            subject["face_matches"] = scores
        return True


def process(directory: Path):
    import av

    started = time.time()
    path = directory / "event.json"
    data = json.loads(path.read_text())
    # Only a new recording may lose its video. Re-analysis never deletes.
    fresh = data.get("state") == "recorded"
    segments = data["clear"]["segments"]
    detector, tracks, finder = Detector(), Tracks(), FaceFinder()
    looks = grouping.Looks()
    pending = []
    width, height = segments[0]["size"]
    play_w = min(PLAY_WIDTH, width) // 2 * 2
    play_h = int(height * play_w / width) // 2 * 2
    work_w = min(3840, width)
    work_h = int(height * work_w / width)
    out_path = directory / "play.tmp.mp4"
    output = av.open(str(out_path), "w", format="mp4", options={"movflags": "faststart"})
    dest = output.add_stream("libx264", rate=20)
    dest.width, dest.height, dest.pix_fmt = play_w, play_h, "yuv420p"
    dest.time_base = dest.codec_context.time_base = Fraction(1, 1000)
    dest.codec_context.thread_count = THREADS
    dest.options = {"preset": "veryfast", "crf": "24", "g": "40"}
    windows = detector.windows(work_w, work_h)
    hot = dict.fromkeys(windows, -1)
    wide = sum(1 for w in windows if w[2] > w[3])
    previous = None
    skipped = 0
    offset = None
    next_sample = -1
    last_out = -1
    frames = samples = 0
    for segment in segments:
        with av.open(str(directory / segment["file"])) as source:
            stream = source.streams.video[0]
            stream.thread_type = "AUTO"
            stream.codec_context.thread_count = THREADS
            first = None
            for frame in source.decode(stream):
                if frame.pts is None:
                    continue
                if first is None:
                    first = frame.pts
                t = segment["start"] + float((frame.pts - first) * stream.time_base) * 1000
                if offset is None:
                    offset = t
                frames += 1
                pts = max(int(t - offset), last_out + 1)
                last_out = pts
                small = frame.reformat(width=play_w, height=play_h, format="yuv420p")
                small.pict_type = 0
                small.pts, small.time_base = pts, Fraction(1, 1000)
                for packet in dest.encode(small):
                    output.mux(packet)
                if t >= next_sample:
                    next_sample = t + SAMPLE_MS
                    samples += 1
                    # Only look where the picture changed recently. A still scene
                    # costs nothing and parked cars stop producing detections.
                    gray = frame.to_ndarray(width=480, height=135, format="gray").astype(np.int16)
                    if previous is not None and previous[0] == segment["file"]:
                        changed = np.abs(gray - previous[1]) > MOTION_DELTA
                        sx, sy = 480 / work_w, 135 / work_h
                        for x, y, w, h in windows:
                            region = changed[
                                int(y * sy) : int((y + h) * sy) + 1,
                                int(x * sx) : int((x + w) * sx) + 1,
                            ]
                            if int(region.sum()) >= MOTION_PIXELS:
                                hot[x, y, w, h] = t + HOT_MS
                    previous = (segment["file"], gray)
                    active = [w for w in windows if hot[w] > t]
                    skipped += len(windows) - len(active)
                    found = detector.detect(frame, work_w, work_h, active) if active else []
                    tracks.update(t, found)
                    # Keep looking where a tracked object was, in the smallest tiles
                    # that hold it, so a pause does not end its track.
                    for track in tracks.live:
                        point = track["points"][-1]
                        if point["t"] != int(t) or (track["label"] == "vehicle" and parked(track)):
                            continue
                        left, top, right, bottom = point["box"]
                        box = (left * work_w, top * work_h, right * work_w, bottom * work_h)
                        holds = [
                            w for w in windows
                            if inside(box, (w[0], w[1], w[0] + w[2], w[1] + w[3])) > 0.95
                        ]
                        area = min((w[2] * w[3] for w in holds), default=0)
                        for w in holds or windows[-wide:]:
                            if w[2] * w[3] == area or not holds:
                                hot[w] = max(hot[w], t + HOT_MS)
                    # Clothing colours of each person and animal, for joining
                    # the pieces of a broken track afterwards.
                    grey = None
                    for track in tracks.live:
                        point = track["points"][-1]
                        if track["label"] not in grouping.JOIN_LABELS or point["t"] != int(t):
                            continue
                        region = grouping.body_region(point["box"], width, height)
                        if region:
                            if grey is None:
                                grey = colourless(frame)
                            looks.add(track["id"], crop_rgb(frame, *region), grey)
                    pending.append((t, frame))
                    for track in tracks.live if FACE_URL else ():
                        points = track["points"]
                        if track["label"] != "person" or points[-1]["t"] != int(t):
                            continue
                        # Follow the person through the frames between samples.
                        near = len(points) > 1 and t - points[-2]["t"] <= 2 * SAMPLE_MS + 100
                        for when, picture in pending if near else pending[-1:]:
                            k = 1.0
                            if near and when < t:
                                if when <= points[-2]["t"]:
                                    continue
                                k = (when - points[-2]["t"]) / (t - points[-2]["t"])
                            start = points[-2 if near else -1]["box"]
                            box = [a + (b - a) * k for a, b in zip(start, points[-1]["box"])]
                            region = head_region(box, width, height)
                            if region:
                                finder.add(track["id"], when, crop_rgb(picture, *region))
                    pending.clear()
                else:
                    pending.append((t, frame))
                    del pending[:-8]
    for packet in dest.encode(None):
        output.mux(packet)
    output.close()
    out_path.replace(directory / "play.mp4")
    rows = tracks.finish()
    face_summary = finder.finish(directory, rows)
    # Faces seen again and again prove a person who stood still is not part
    # of the scenery. One stray detection on a still object does not.
    grouping.keep_standing(rows)
    looks.finish(rows)
    found, apart = join_subjects(
        rows, (width, height), [(s["start"], s["end"]) for s in segments], finder
    )
    data = json.loads(path.read_text())
    data["analysis"] = {
        "source": "clear",
        "size": [width, height],
        "sample_ms": SAMPLE_MS,
        "frames": frames,
        "samples": samples,
        "detector_calls": detector.calls,
        "detector": detector.report(),
        "tiles_skipped": skipped,
        "tracks": rows,
        "subjects": found,
        "apart": apart,
        "faces": face_summary,
        "seconds": round(time.time() - started, 1),
    }
    # Where each subject was, from the shapes drawn on this camera's picture.
    # This marks and counts. It never decides whether the video is kept.
    zones.apply(data["analysis"], zones.load(MEDIA, data["camera"]), int(offset or 0))
    data["video"] = {
        "file": "play.mp4",
        "offset_ms": int(offset or 0),
        "size": [play_w, play_h],
        "bytes": (directory / "play.mp4").stat().st_size,
    }
    # One species per animal subject from the detector's votes. The worker
    # asks the chat model about the ones the votes cannot settle.
    species.apply(data["analysis"])
    # One person in three pieces counts once.
    data["clear_labels"] = grouping.counts(data["analysis"])
    # What the owner corrected on this event is found again on the new
    # subjects and written onto them, or kept on the event as unattached.
    corrections.apply(data)
    data["state"] = "analysed"
    report = data["analysis"]["detector"]
    if (
        fresh
        and not KEEP_EMPTY
        and not any(not track["static"] for track in rows)
        # A fallback or a face service error could have missed something.
        and report.get("device") == "gpu"
        and not report.get("note")
        and not face_summary.get("errors")
    ):
        freed = 0
        for file in [directory / "play.mp4", *(directory / "clear").glob("*")]:
            freed += file.stat().st_size
            file.unlink()
        (directory / "clear").rmdir()
        shutil.rmtree(directory / "faces", ignore_errors=True)
        data.pop("video", None)
        data["state"] = "empty"
        data["freed_bytes"] = freed
    # Small pictures for lists: a crop around the subject that matters, cut
    # from the video just stored, or the whole view when nothing moved. The
    # worker makes them again if the verdict rests on another subject. A
    # failure here never fails the analysis.
    try:
        data["thumbs"] = thumbs.make(directory, data)[0]
    except Exception as error:  # noqa: BLE001
        data.pop("thumbs", None)
        print("no small pictures:", type(error).__name__, error, flush=True)
    write_json(path, data)


def main():
    os.nice(10)
    directory = Path(sys.argv[1])
    try:
        process(directory)
    except Exception as error:  # noqa: BLE001
        import traceback

        traceback.print_exc()
        path = directory / "event.json"
        data = json.loads(path.read_text())
        data["state"] = "analysis_failed"
        data["analysis_error"] = f"{type(error).__name__}: {error}"
        write_json(path, data)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
