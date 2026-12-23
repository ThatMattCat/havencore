"""CAM-24d. Compare identical generated intervals on the pinned CPU detector."""

import asyncio
import json
import os
import resource
from collections import Counter
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import av
from clear_comparison import window
from focus_comparison import car, silhouette, target
from PIL import Image
from stream_choice import MASKS, PLANE, encoder, preview_frames

from haven_camera.benchmark import camera
from haven_camera.clear_detail import DetailMotion, refine, tentative_type
from haven_camera.cpu import CpuDetector
from haven_camera.decoder import _rgb
from haven_camera.detection import SCAN_MS, Scan, Scanner, _merge, _windows, iou
from haven_camera.face_views import CroppedPicture
from haven_camera.masking import Mask
from haven_camera.panorama import bike, cat
from haven_camera.unpack import _masked
from haven_camera.video import MAX_PIXELS

# Height and horizontal travel per 100 ms in native pixels.
CASES = {
    "cat": (cat, 192, 24),
    "medium_cat": (cat, 160, 24),
    "small_cat": (cat, 96, 16),
    "bicycle": (bike, 128, 24),
    "small_bicycle": (bike, 64, 16),
    "car": (car, 112, 24),
    "still": (bike, 64, 0),
    "masked": (cat, 128, 6),
    "clutter": (None, 128, 24),
    "weak_clutter": (None, 72, 16),
}
SAMPLES = 14


def generate(case, *, codec="hevc"):
    paint, h, dx = CASES[case]
    low, high = encoder(False, 23), encoder(True, 29, codec=codec)
    sub_packets, main_packets, labels = [], [], []
    bg = Image.new("RGB", PLANE.main, "#b9bec1")
    bg.paste("#648150", (0, 700, 7680, 1400))
    bg.paste("#87877f", (0, 1400, 7680, 2160))
    for tick in range(SAMPLES * 2):
        image = bg.copy()
        truth = None
        if 4 <= tick < 24:
            x, y = (5160, 600) if case == "masked" else (3690, 1490)
            x += dx * (tick - 4) // 2
            if paint:
                layer, _ = silhouette(paint, h)
                image.paste(layer, (x, y), layer)
                if case != "masked":
                    truth = target(paint, x, y, h)
            else:
                image.paste("#414141", (x, y, x + h, y + h))
        frame = av.VideoFrame.from_image(image).reformat(format="yuv420p")
        frame.pts = tick
        main_packets.extend(high.encode(frame))
        if tick % 2 == 0:
            small = frame.reformat(*PLANE.sub)
            small.pts, small.time_base = tick // 2, low.time_base
            sub_packets.extend(low.encode(small))
            labels.append(truth)
    sub_packets.extend(low.encode(None))
    main_packets.extend(high.encode(None))
    assert len(main_packets) == SAMPLES * 2
    return sub_packets, main_packets, labels


def score(counts, truth, rows, calls):
    counts["calls"] += calls
    hit = False
    for row in rows:
        if (
            truth
            and not hit
            and row.label == truth.label
            and iou(row.box, truth.box) >= 0.5
        ):
            hit = True
            counts["hits"] += 1
            counts["raw_" + (row.animal_type or row.vehicle_type or "broad")] += 1
            if row.score >= 0.80:
                counts["strong"] += 1
        else:
            counts["extra_" + row.label] += 1
    if truth and not hit:
        counts["miss" if calls else "skip"] += 1


async def fluent(packets, labels, profile, model):
    scanner = Scanner(profile, model)
    motion = DetailMotion(profile.camera.detector.delta)
    stats = Counter()
    trigger = fallback = None
    for i, frame in preview_frames("h264", packets):
        if i == 2:
            fallback = frame
        start = perf_counter()
        scan = await scanner.scan(
            frame,
            current=lambda _: True,
            deadline=asyncio.get_running_loop().time() + SCAN_MS / 1000,
        )
        stats["scan_ms"] += 1000 * (perf_counter() - start)
        score(stats, labels[i], scan.detections, scan.calls)
        start = perf_counter()
        persistent = motion.select(frame.sample.data, PLANE.sub, frame.observed_ms)
        stats["gate_ms"] += 1000 * (perf_counter() - start)
        if persistent:
            stats.setdefault("persistent_ms", frame.observed_ms)
        if scan.detections or scanner.activity.started_ms is not None:
            stats.setdefault("ordinary_ms", frame.observed_ms)
        if trigger is None and ("ordinary_ms" in stats or persistent):
            trigger = frame
    scanner.stop()
    stats["forced"] = trigger is None
    return stats, trigger or fallback


def child_cpu():
    usage = resource.getrusage(resource.RUSAGE_CHILDREN)
    return usage.ru_utime + usage.ru_stime


async def replay(packets, trigger, labels, model, detail):
    tracks, origin = window(
        packets,
        trigger.sample,
        model,
        10,
        trigger_ms=trigger.observed_ms,
        detail=detail,
    )
    stats, regions, suggestions = Counter(), {}, {}

    def receive(frame):
        i = (frame.scan.source.observed_ms - origin) // 100
        if frame.detail_region:
            regions[i] = frame.scan.source, frame.detail_region
        score(stats, labels[i], frame.scan.detections, frame.scan.calls)
        assert not frame.views
        assert all(a.identity_key is None for a in frame.update.associations)
        for a in frame.update.associations:
            if a.reason == "match":
                stats["matches"] += 1
                suggestions[a.track.track_id, a.track.segment] = tentative_type(a.track)

    wall, parent, child = perf_counter(), process_time(), child_cpu()
    while chunk := await tracks.read(receive):
        assert not chunk.gaps, chunk
    assert tracks.complete and tracks.counts["samples"] == SAMPLES
    stats.update(
        wall_ms=(perf_counter() - wall) * 1000,
        parent_ms=(process_time() - parent) * 1000,
        child_ms=(child_cpu() - child) * 1000,
    )
    stats["detail_calls"] = tracks.counts["detail_calls"]
    stats["detail_bytes"] = tracks.counts["detail_bytes"]
    for name in suggestions.values():
        stats["likely_" + (name or "broad")] += 1
    return stats, regions


async def controls(packets, labels, regions, profile, model):
    """In-process controls only. Share the same masked native pictures."""
    decoder = av.CodecContext.create("hevc", "r")
    decoder.thread_count = 1
    mask, small_mask = Mask(MASKS), Mask(MASKS)
    totals = {key: Counter() for key in ("whole", "tiles", "preview_crop")}
    samples = 0
    for packet in [*packets, None]:
        for frame in decoder.decode(packet):
            if frame.pts % 2:
                continue
            i = frame.pts // 2
            assert i == samples
            samples += 1
            rgb = _masked(frame, mask)
            image = Image.frombytes("RGB", PLANE.main, _rgb(rgb, MAX_PIXELS * 3))
            for mode in ("whole", "tiles"):
                stats = totals[mode]
                start = perf_counter()
                windows = _windows(image, model.size, mode == "tiles")
                rows = []
                for w in windows:
                    for d in await model.detect(
                        w.image, asyncio.get_running_loop().time() + 1
                    ):
                        if (
                            d.label in profile.objects
                            and profile.min_score <= d.score <= 1
                            and (projected := w.project(d))
                        ):
                            rows.append(projected)
                stats["scan_ms"] += 1000 * (perf_counter() - start)
                score(stats, labels[i], _merge(rows), len(windows))
            if i in regions:
                # Same Clear picture and selection. Change only the source resolution.
                source, region = regions[i]
                small = rgb.reformat(*PLANE.sub, format="rgb24", interpolation="AREA")
                start = perf_counter()
                preview = Image.frombytes(
                    "RGB", PLANE.sub, small_mask.apply(_rgb(small), *PLANE.sub)
                )
                box = tuple(round(n / 5) for n in region)
                picture = CroppedPicture(
                    **vars(source),
                    width=1536,
                    height=432,
                    regions={box: preview.crop(box).tobytes()},
                )
                scan = Scan(source, model.manifest, "quiet", 0, ())
                result = await refine(
                    scan,
                    picture,
                    box,
                    profile,
                    model,
                    lambda: True,
                    asyncio.get_running_loop().time() + 1,
                )
                totals["preview_crop"]["scan_ms"] += 1000 * (perf_counter() - start)
                score(totals["preview_crop"], labels[i], result.detections, 1)
            else:
                score(totals["preview_crop"], labels[i], (), 0)
    assert samples == SAMPLES
    return totals


async def run():
    model = CpuDetector(Path(os.environ["HAVEN_CAMERA_TEST_MODEL"]))
    profile = replace(camera(preferred="cpu", activity={"focus": True}), masks=MASKS)
    for case in CASES:
        low, high, labels = generate(case)
        live, trigger = await fluent(low, labels, profile, model)
        base, _ = await replay(high, trigger, labels, model, False)
        detail, regions = await replay(high, trigger, labels, model, True)
        controls_result = await controls(high, labels, regions, profile, model)
        output = dict(fluent=live, preview=base, detail=detail, **controls_result)
        for stats in output.values():
            for key in stats:
                if isinstance(stats[key], float):
                    stats[key] = round(stats[key], 1)
        print(json.dumps(dict(case=case, **output)), flush=True)


if __name__ == "__main__":
    asyncio.run(run())
