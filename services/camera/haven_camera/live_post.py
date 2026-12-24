"""Post-event Clear analysis for one event directory.

Decode the saved Clear segments once. Every frame goes into a browser-friendly
H.264 copy. A few frames per second are tiled through the detector, tracked on
the recording's own clock, and the best head crops go to the face service.
"""

import io
import json
import os
import sys
import time
import urllib.request
import uuid
from fractions import Fraction
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .cpu import ANIMALS, LABELS, OUTPUTS, VEHICLES

MODEL = Path(os.environ.get("CAMERA_MODEL", "/models/ssd_mobilenet_v1_12.onnx"))
FACE_URL = os.environ.get("FACE_URL", "")
SAMPLE_MS = int(os.environ.get("CAMERA_CLEAR_SAMPLE_MS", "200"))
PLAY_WIDTH = int(os.environ.get("CAMERA_PLAY_WIDTH", "3840"))
THREADS = int(os.environ.get("CAMERA_POST_THREADS", "8"))
MIN_SCORE = float(os.environ.get("CAMERA_CLEAR_MIN_SCORE", "0.5"))
MOTION_DELTA = int(os.environ.get("CAMERA_MOTION_DELTA", "14"))
MOTION_PIXELS = int(os.environ.get("CAMERA_MOTION_PIXELS", "5"))
HOT_MS = 2000
LOST_MS = 1500
MIN_FACE_PX = 110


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


class Detector:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = THREADS
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODEL), options, providers=["CPUExecutionProvider"]
        )
        self.calls = 0

    def windows(self, width, height):
        """Fine tiles for distant subjects, plus full-height tiles for close ones."""
        rows = []
        for size, step in ((540, 440), (height, int(height * 0.75))):
            size = min(size, width, height)
            xs = list(range(0, max(1, width - size + 1), step))
            ys = list(range(0, max(1, height - size + 1), step))
            if xs[-1] != width - size:
                xs.append(width - size)
            if ys[-1] != height - size:
                ys.append(height - size)
            rows += [(x, y, size) for y in ys for x in xs]
        return list(dict.fromkeys(rows))

    def detect(self, rgb, windows):
        height, width, _ = rgb.shape
        found = []
        for x, y, size in windows:
            tile = Image.fromarray(rgb[y : y + size, x : x + size]).resize(
                (300, 300), Image.Resampling.BILINEAR
            )
            boxes, classes, scores, count = self.session.run(
                OUTPUTS, {"inputs": np.asarray(tile)[None]}
            )
            self.calls += 1
            for i in range(int(count[0])):
                score = float(scores[0, i])
                category = float(classes[0, i])
                label = LABELS.get(category)
                if not label or score < MIN_SCORE:
                    continue
                top, left, bottom, right = map(float, boxes[0, i])
                # A box cut by an inner tile edge is a partial view of something
                # a neighbouring or larger tile sees whole.
                cut = (
                    (left < 0.02 and x > 0)
                    or (top < 0.02 and y > 0)
                    or (right > 0.98 and x + size < width)
                    or (bottom > 0.98 and y + size < height)
                )
                box = (
                    (x + left * size) / width,
                    (y + top * size) / height,
                    (x + right * size) / width,
                    (y + bottom * size) / height,
                )
                found.append(
                    {
                        "label": label,
                        "type": ANIMALS.get(category) or VEHICLES.get(category),
                        "score": score - (0.25 if cut else 0),
                        "raw": score,
                        "box": box,
                    }
                )
        found.sort(key=lambda d: -d["score"])
        kept = []
        for d in found:
            if any(
                k["label"] == d["label"]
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
                reach = max(last[2] - last[0], last[3] - last[1])
                if overlap > 0.15 or (cx < reach and cy < reach):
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
                    "crops": [],
                }
                self.live.append(track)
                self.add(track, t, d)

    @staticmethod
    def add(track, t, d):
        track["points"].append(
            {"t": int(t), "box": [round(v, 4) for v in d["box"]], "score": round(d["score"], 3)}
        )
        if d.get("type"):
            track["types"][d["type"]] = track["types"].get(d["type"], 0) + 1
        if d.get("crop"):
            track["crops"].append(d["crop"])
            track["crops"].sort(key=lambda c: -c[0])
            del track["crops"][4:]

    def finish(self):
        rows = []
        for track in self.done + self.live:
            points = track["points"]
            if len(points) < 3:
                continue
            xs = [(p["box"][0] + p["box"][2]) / 2 for p in points]
            ys = [p["box"][3] for p in points]
            track["static"] = max(xs) - min(xs) < 0.015 and max(ys) - min(ys) < 0.03
            types = track.pop("types")
            track["type"] = max(types, key=types.get) if types else None
            rows.append(track)
        return rows


def head_crop(full, box):
    """Head and shoulders from the original-resolution picture."""
    height, width, _ = full.shape
    left, top, right, bottom = box
    if (bottom - top) * height < MIN_FACE_PX:
        return None
    pad = (right - left) * 0.15
    x0 = int(max(0, left - pad) * width)
    x1 = int(min(1, right + pad) * width)
    y0 = int(max(0, top - (bottom - top) * 0.05) * height)
    y1 = int((top + (bottom - top) * 0.5) * height)
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    out = io.BytesIO()
    Image.fromarray(full[y0:y1, x0:x1]).save(out, "JPEG", quality=92)
    return ((x1 - x0) * (y1 - y0), out.getvalue())


def identify(jpeg):
    boundary = uuid.uuid4().hex
    body = (
        f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="face.jpg"\r\n'
        "Content-Type: image/jpeg\r\n\r\n"
    ).encode() + jpeg + f"\r\n--{boundary}--\r\n".encode()
    request = urllib.request.Request(
        FACE_URL + "/api/identify",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(request, timeout=30) as reply:
        return json.load(reply)


def faces(directory, tracks):
    summary = {"requests": 0, "errors": 0}
    for track in tracks:
        crops = track.pop("crops")
        if track["label"] != "person" or not crops:
            continue
        best = None
        for _, jpeg in crops[:3]:
            if not FACE_URL:
                break
            summary["requests"] += 1
            try:
                result = identify(jpeg)
            except Exception as error:  # noqa: BLE001
                summary["errors"] += 1
                summary["last_error"] = type(error).__name__
                continue
            track["faces_seen"] = max(track.get("faces_seen", 0), result.get("face_count", 0))
            score = result.get("confidence") or 0
            if result.get("found") and (best is None or score > best[0]):
                best = (score, result["name"], jpeg)
        (directory / "faces").mkdir(exist_ok=True)
        (directory / "faces" / f"{track['id']}.jpg").write_bytes(best[2] if best else crops[0][1])
        track["face"] = True
        if best:
            track["name"], track["confidence"] = best[1], round(best[0], 3)
    return summary


def process(directory: Path):
    import av

    started = time.time()
    path = directory / "event.json"
    data = json.loads(path.read_text())
    segments = data["clear"]["segments"]
    detector, tracks = Detector(), Tracks()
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
                    rgb = frame.to_ndarray(width=work_w, height=work_h, format="rgb24")
                    # Only look where the picture changed recently. A still scene
                    # costs nothing and parked cars stop producing detections.
                    gray = np.asarray(
                        Image.fromarray(rgb).convert("L").resize((480, 135), Image.Resampling.BOX),
                        dtype=np.int16,
                    )
                    if previous is not None and previous[0] == segment["file"]:
                        changed = np.abs(gray - previous[1]) > MOTION_DELTA
                        sx, sy = 480 / work_w, 135 / work_h
                        for x, y, size in windows:
                            region = changed[
                                int(y * sy) : int((y + size) * sy) + 1,
                                int(x * sx) : int((x + size) * sx) + 1,
                            ]
                            if int(region.sum()) >= MOTION_PIXELS:
                                hot[x, y, size] = t + HOT_MS
                    previous = (segment["file"], gray)
                    active = [w for w in windows if hot[w] > t]
                    skipped += len(windows) - len(active)
                    found = detector.detect(rgb, active) if active else []
                    people = [
                        d
                        for d in found
                        if d["label"] == "person"
                        and (d["box"][3] - d["box"][1]) * height >= MIN_FACE_PX
                    ]
                    if people:
                        full = frame.to_ndarray(format="rgb24")
                        for d in people:
                            d["crop"] = head_crop(full, d["box"])
                        del full
                    tracks.update(t, found)
    for packet in dest.encode(None):
        output.mux(packet)
    output.close()
    out_path.replace(directory / "play.mp4")
    rows = tracks.finish()
    face_summary = faces(directory, rows)
    data = json.loads(path.read_text())
    data["analysis"] = {
        "source": "clear",
        "size": [width, height],
        "sample_ms": SAMPLE_MS,
        "frames": frames,
        "samples": samples,
        "detector_calls": detector.calls,
        "tiles_skipped": skipped,
        "tracks": rows,
        "faces": face_summary,
        "seconds": round(time.time() - started, 1),
    }
    data["video"] = {
        "file": "play.mp4",
        "offset_ms": int(offset or 0),
        "size": [play_w, play_h],
        "bytes": (directory / "play.mp4").stat().st_size,
    }
    data["clear_labels"] = {}
    for track in rows:
        if not track["static"]:
            data["clear_labels"][track["label"]] = data["clear_labels"].get(track["label"], 0) + 1
    data["state"] = "analysed"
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
