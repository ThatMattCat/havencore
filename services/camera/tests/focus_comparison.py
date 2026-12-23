"""Paired, unpaced Fluent trials on the same decoded drawings and CPU SSD."""

import asyncio
import json
import os
from collections import defaultdict
from functools import cache
from pathlib import Path
from time import process_time

import av
from PIL import Image, ImageDraw, ImageEnhance
from stream_choice import PLANE, encoder, generate, make_scanner, preview_frames, walker

from haven_camera.cpu import CpuDetector
from haven_camera.detection import iou
from haven_camera.domain import Detection
from haven_camera.panorama import bike, cat, person
from haven_camera.shadow import SCAN_MS
from haven_camera.tracking import Tracker
from haven_camera.walk import percentiles


def car(draw, x, y, h):
    """Side view of a silver saloon."""

    def box(*points):
        return [
            round(v * h / 100) + (x if i % 2 == 0 else y) for i, v in enumerate(points)
        ]

    def poly(color, *p):
        draw.polygon(box(*p), fill=color)

    def line(color, *p):
        draw.line(box(*p), fill=color, width=max(1, h // 110))

    draw.ellipse(box(0, 89, 273, 100), fill="#333331")
    roof = (36, 35, 79, 7, 100, 3, 157, 4, 170, 7, 216, 36)
    poly("#38383a", 2, 81, 6, 39, *roof, 260, 45, 269, 63, 269, 83, 254, 87, 32, 87)
    trim = (36, 34, 79, 6, 100, 2, 157, 3, 170, 6, 216, 35)
    poly("#d7d9da", 5, 68, 6, 38, *trim, 260, 44, 264, 52, 240, 49, 29, 56)
    poly("#21242c", 44, 35, 83, 8, 164, 9, 208, 36)
    poly("#57636e", 59, 32, 84, 10, 115, 9, 110, 29)
    poly("#839099", 126, 10, 165, 11, 194, 30, 127, 26)
    poly("#9ea3a4", 2, 78, 5, 48, 105, 43, 258, 46, 269, 60, 267, 82, 243, 83, 40, 84)
    poly("#686b71", 3, 78, 6, 62, 49, 77, 232, 75, 267, 63, 267, 80, 247, 84, 19, 84)
    poly("#8b1614", 5, 43, 34, 44, 23, 53, 4, 54)
    poly("#ebeadb", 234, 47, 260, 49, 266, 57, 243, 55)
    for i in (68, 132):
        line("#575959", i, 39, i - 3, 78)
        line("#53555a", i + 5, 46, i + 18, 46)
    draw.ellipse(box(173, 30, 191, 40), fill="#343639")
    for i in (51, 218):
        for r, color in [
            (24, "#242526"),
            (20, "#111212"),
            (15, "#a9aaaa"),
            (13, "#515355"),
        ]:
            draw.ellipse(box(i - r, 76 - r, i + r, 76 + r), fill=color)
        for dx, dy in [(13, 0), (0, 13), (9, 9), (9, -9)]:
            draw.line(
                box(i - dx, 76 - dy, i + dx, 76 + dy),
                fill="#c5c6ca",
                width=max(2, h // 40),
            )


@cache
def silhouette(paint, height):
    layer = Image.new("RGBA", (3 * height, height + 2))
    paint(ImageDraw.Draw(layer), 0, 0, height)
    return layer, layer.getbbox()


def target(paint, x, y, height, image=None):
    layer, (l, t, r, b) = silhouette(paint, height)
    width, rows = PLANE.main if image is None else PLANE.sub
    if image is not None:
        image.paste(layer, (x, y), layer)
    label = {person: "person", car: "vehicle", bike: "vehicle", cat: "animal"}[paint]
    return Detection(
        label, 1, ((x + l) / width, (y + t) / rows, (x + r) / width, (y + b) / rows)
    )


def reference(i, pause, parked):
    """Use the CAM-23a drawing extents, including the frozen bicycle control."""
    x = 300 if parked else 300 + max(0, 2 * i - 40) * 44
    truth = {"bicycle": target(bike, x, 1050, 760)}
    if (x := walker(2 * i, pause=pause)) is not None:
        truth["outbound" if i < 20 else "return"] = target(person, x, 800, 1030)
    return truth


# Two seconds each at 10 fps. (drawing, initial left, pixels/preview, height).
SCENES = {
    "two": {"east": (person, 138, 13, 194), "west": (person, 1340, -21, 166)},
    "dim": {"far": (person, 1150, 10, 150), "bike": (bike, 435, -17, 156)},
    "parked": {"car": (car, 50, 0, 200), "near": (person, 1420, -24, 228)},
    "animal": {"cat": (cat, 250, 9, 215), "bike": (bike, 1140, -15, 175)},
    # Held out from the choice between repeating all hits and close-only hits.
    "reverse": {"west": (person, 395, -14, 174), "bike": (bike, 940, 18, 147)},
    "dusk": {"cat": (cat, 1200, -11, 202), "east": (person, 112, 17, 186)},
}


def held_out(name):
    enc = encoder(False, 23)
    packets, labels = [], []
    for i in range(20):
        image = Image.new("RGB", PLANE.sub, "#b9bec1")
        image.paste("#648150", (0, 140, 1536, 280))
        image.paste("#87877f", (0, 280, 1536, 432))
        labels.append(
            {
                key: target(paint, x + (i - 2) * dx, 380 - h, h, image)
                for key, (paint, x, dx, h) in SCENES[name].items()
                if dx == 0 or 2 <= i < 18
            }
        )
        if name in ("dim", "dusk"):
            image = ImageEnhance.Brightness(image).enhance(
                0.62 if name == "dim" else 0.78
            )
        frame = av.VideoFrame.from_image(image).reformat(format="yuv420p")
        frame.pts, frame.time_base = i, enc.time_base
        packets.extend(enc.encode(frame))
    packets.extend(enc.encode(None))
    return packets, labels


def assign(truth, associations):
    """Scanner benchmark rule, preserving which drawing owns each observation."""
    remaining = truth.copy()
    hits, extra = {}, []
    for a in sorted(associations, key=lambda a: -a.detection.score):
        d = a.detection
        overlaps = {
            name: iou(t.box, d.box)
            for name, t in remaining.items()
            if t.label == d.label
        }
        if overlaps and max(overlaps.values()) >= 0.5:
            name = max(overlaps, key=overlaps.get)
            hits[name] = a
            del remaining[name]
        else:
            extra.append(a)
    return hits, extra


def summary(rows, *, step_ms=100):
    """Consecutive reliable matches exclude starts, skips and segment changes."""
    first = last = segment = previous = None
    run = longest = switches = breaks = 0
    for i, scanned, hit in rows:
        track = hit.track if hit else None
        key = (track.track_id, track.segment) if track and track.segment else None
        if track:
            switches += last is not None and last != track.track_id
            last = track.track_id
        if hit and hit.reason == "match":
            if first is None:
                first = (i - rows[0][0]) * step_ms
            run = run + 1 if previous == i - 1 and key == segment else 1
            longest = max(longest, run)
        else:
            run = 0
        previous = i
        if scanned:
            breaks += segment is not None and segment != key
            segment = key
    return {
        "visible": len(rows),
        "skipped": sum(not scanned for _, scanned, _ in rows),
        "misses": sum(scanned and not a for _, scanned, a in rows),
        "starts": sum(a.reason == "start" for _, _, a in rows if a),
        "confirmed": sum(a.reason == "match" for _, _, a in rows if a),
        "eligible": sum(a.identity_key is not None for _, _, a in rows if a),
        "first_ms": first,
        "longest": longest,
        "breaks": breaks,
        "switches": switches,
    }


async def trial(model, frames, original):
    scanner = make_scanner(model, original)
    tracker = Tracker(PLANE.camera)
    samples, owners, extras = defaultdict(list), {}, []
    schedule, elapsed = [], []
    cpu = transfers = 0
    for i, (frame, truth) in enumerate(frames):
        start = asyncio.get_running_loop().time()
        before = process_time()
        scan = await scanner.scan(
            frame, current=lambda _: True, deadline=start + SCAN_MS / 1000
        )
        update = tracker.update(scan)
        cpu += process_time() - before
        elapsed.append(1000 * (asyncio.get_running_loop().time() - start))
        schedule.append((scan.reason, scan.calls))
        hits, extra = assign(truth, update.associations)
        extras.extend(extra)
        for name in truth:
            hit = hits.get(name)
            samples[name].append((i, bool(scan.calls), hit))
            if hit and hit.track:
                key = hit.track.track_id
                transfers += owners.get(key, name) != name
                owners[key] = name
    scanner.stop()
    tracker.stop()
    if "return" in samples:
        samples["moving_return"] = [row for row in samples["return"] if row[0] < 33]
        samples["bicycle_return"] = [row for row in samples["bicycle"] if row[0] >= 21]
    return schedule, {
        "subjects": {name: summary(rows) for name, rows in samples.items()},
        "false_positives": len(extras),
        "false_starts": sum(a.reason == "start" for a in extras),
        "transfers": transfers,
        "calls": sum(n for _, n in schedule),
        "scan_ms": percentiles(elapsed),
        "cpu_s": round(cpu, 3),
    }


async def compare(model, name, packets, labels, parked=False):
    frames = [
        (frame, labels[i]) for i, frame in preview_frames("h264", packets, parked)
    ]
    assert len(frames) == len(labels)
    schedule, baseline = await trial(model, frames, True)
    actual, revised = await trial(model, frames, False)
    assert schedule == actual and max(n for _, n in actual) <= 2
    print(
        json.dumps({"case": name, "original": baseline, "second_look": revised}),
        flush=True,
    )
    assert (
        revised["false_positives"]
        == revised["false_starts"]
        == revised["transfers"]
        == 0
    )
    before, after = baseline["subjects"], revised["subjects"]
    for subject, old in before.items():
        new = after[subject]
        if name in SCENES:
            assert new["confirmed"], (name, subject)
        assert new["misses"] <= old["misses"], (name, subject)
        assert new["switches"] <= old["switches"], (name, subject)
        if old["confirmed"]:
            assert new["confirmed"] and new["longest"] >= old["longest"], (
                name,
                subject,
            )
    if "return" in before:
        assert before["outbound"] == after["outbound"]
        if parked:
            assert before["return"] == after["return"]
        else:
            original, moving = before["moving_return"], after["moving_return"]
            assert original["eligible"] == 0 and original["longest"] == 1
            assert moving["longest"] >= 2 and moving["eligible"] > 0
            assert moving["breaks"] < original["breaks"]
            assert moving["first_ms"] <= original["first_ms"]
            assert (
                after["bicycle_return"]["confirmed"]
                >= before["bicycle_return"]["confirmed"]
            )


async def run():
    model = CpuDetector(Path(os.environ["HAVEN_CAMERA_TEST_MODEL"]))
    for texture in (6, 8):
        for pause in (True, False):
            low, _ = generate(texture, pause=pause)
            for parked in (False, True):
                labels = [reference(i, pause, parked) for i in range(40)]
                await compare(
                    model, f"{texture}-{pause=}-{parked=}", low, labels, parked
                )
    for name in SCENES:
        await compare(model, name, *held_out(name))


if __name__ == "__main__":
    asyncio.run(run())
