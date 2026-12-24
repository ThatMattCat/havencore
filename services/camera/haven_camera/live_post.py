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
# A face narrower than about 48 px cannot be matched. That is a person
# roughly 260 px tall in the Clear picture.
FACE_MIN_PERSON_PX = 260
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
                track, {"frames": 0, "detected": 0, "usable": 0, "rejected": {}, "best": {}}
            )
            state["frames"] += 1
            if not row.get("faces"):
                continue
            state["detected"] += 1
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
                entry = {"file": track["id"] + suffix, "t": view["t"]}
                for key in ("score", "width", "sharpness", "frontal", "yaw", "pitch", "reason"):
                    if row.get(key) is not None:
                        entry[key] = row[key]
                track["faces"].append(entry)
            if reply is None:
                track["face_result"] = "service_unavailable"
            elif reply.get("found"):
                track["name"] = reply["name"]
                track["confidence"] = round(reply["confidence"], 3)
                track["face_result"] = "recognised"
            else:
                track["face_result"] = reply.get("reason") or "unknown_person"
                if reply.get("confidence") is not None:
                    track["nearest_confidence"] = round(reply["confidence"], 3)
        return self.summary


def process(directory: Path):
    import av

    started = time.time()
    path = directory / "event.json"
    data = json.loads(path.read_text())
    segments = data["clear"]["segments"]
    detector, tracks, finder = Detector(), Tracks(), FaceFinder()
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
                    tracks.update(t, found)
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
