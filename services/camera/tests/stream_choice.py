"""Offline front camera comparison. Only generated video and the pinned CPU SSD."""

import asyncio
import json
import os
from dataclasses import replace
from fractions import Fraction
from io import BytesIO
from pathlib import Path
from time import perf_counter, process_time

import av
import numpy as np
from PIL import Image, ImageDraw
from test_ingest import stream

from haven_camera.alignment_fixture import MASKS, PLANE
from haven_camera.benchmark import camera
from haven_camera.cpu import CpuDetector
from haven_camera.decoder import _rgb
from haven_camera.detection import Scanner
from haven_camera.domain import Detection
from haven_camera.face_views import Head, intersects
from haven_camera.faces import aligned
from haven_camera.ingest import Buffer, Limits, Supervisor, _now
from haven_camera.masking import Mask
from haven_camera.panorama import bike, person, scene
from haven_camera.shadow import FACE_BATCH_MS, SCAN_MS
from haven_camera.tracking import Tracker
from haven_camera.unpack import _write_regions
from haven_camera.video import Header, RingLimits, Sample
from haven_camera.walk import percentiles
from haven_camera.walk_timing import TimingProbe, estimate, strips
from haven_camera.worker import worker


def assumptions():
    # Same velocity, independent positions. A framing shift can cancel a delay.
    def features(t, shift=0):
        return {"a": t / 5 + shift, "b": t / 5 + shift + 120}

    preview = [(t, features(t)) for t in range(0, 1001, 100)]
    offsets = []
    for shift in (0, 8):
        main = [(t + 40, features(t, shift)) for t in (325, 425, 525)]
        offsets.append(estimate(preview, main))

    # Geometry only. Test the actual owner check with empty pixel data.
    def owner(x):
        box = ((x - 16) / 1536, 0.25, (x + 16) / 1536, 0.6)
        region, bounds = PLANE.region(Detection("person", 0.99, box))
        l, t, r, b = region
        head = Head(r - l, b - t, bounds, b"")
        return region, lambda at: head.owns(
            (at * 5 - 35 - l, 610 - t, at * 5 + 35 - l, 680 - t)
        )

    sub = replace(scene(0, object())[0].timestamp(), uncertainty_ms=5)
    main = replace(sub, stream=(PLANE.camera, "main"), observed_ms=70)
    a, first = owner(600)
    b, second = owner(648)
    assert aligned(sub, main) and not intersects(a, b)
    return {
        "offsets": offsets,
        "owners": [[first(x), second(x)] for x in (600, 621, 648)],
    }


def encoder(main, crf):
    enc = av.CodecContext.create("libx265" if main else "libx264", "w")
    enc.width, enc.height = PLANE.main if main else PLANE.sub
    enc.pix_fmt = "yuv420p"
    enc.thread_count = 2
    enc.time_base = Fraction(1, 20 if main else 10)
    enc.framerate = 1 / enc.time_base
    options = {"preset": "ultrafast", "bf": "0", "tune": "zerolatency", "crf": str(crf)}
    if main:
        options.update(g="40")
        options["x265-params"] = (
            "pools=none:frame-threads=1:wpp=0:log-level=error:"
            "open-gop=0:scenecut=0:bframes=0"
        )
    else:
        options.update(g="10", sc_threshold="0")
    enc.options = options
    return enc


def walker(i):
    if 4 <= i < 34:
        return 3020 + (i - 4) * 47
    if 42 <= i < 78:
        return 4430 - min(i - 42, 23) * 47
    return None


def generate(texture, crf):
    high, low = encoder(True, crf), encoder(False, 23)
    bg = Image.new("RGB", PLANE.main, "#b9bec1")
    draw = ImageDraw.Draw(bg)
    draw.rectangle((0, 700, 7680, 1399), fill="#648150")
    draw.rectangle((0, 1400, 7680, 2160), fill="#87877f")
    noise = (
        np.random.default_rng(17)
        .integers(-texture, texture + 1, (540, 1920), dtype=np.int16)
        .repeat(4, 0)
        .repeat(4, 1)
    )
    hevc, h264 = [], []
    for i in range(80):
        img = bg.copy()
        draw = ImageDraw.Draw(img)
        bike(draw, 300 + max(0, i - 40) * 44, 1050, 760)
        if (x := walker(i)) is not None:
            person(draw, x, 800, 1030)
        frame = av.VideoFrame.from_image(img).reformat(format="yuv420p")
        y = np.frombuffer(frame.planes[0], np.uint8).reshape(2160, -1)[:, :7680]
        y[:] = y + noise
        frame.pts = i
        hevc.extend(high.encode(frame))
        if i % 2 == 0:
            small = frame.reformat(*PLANE.sub)
            small.pts, small.time_base = i // 2, low.time_base
            h264.extend(low.encode(small))
    hevc.extend(high.encode(None))
    h264.extend(low.encode(None))
    assert [p.pts for p in hevc if p.is_keyframe] == [0, 40]
    return h264, hevc


def previews(codec, packets, threads=1):
    decoder = av.CodecContext.create(codec, "r")
    decoder.thread_count = threads
    if threads > 1:
        decoder.thread_type = "FRAME"
    mask = Mask(MASKS)
    step = 2 if codec == "hevc" else 1
    for packet in [*packets, None]:
        for frame in decoder.decode(packet):
            if frame.pts % step == 0:
                small = frame.reformat(*PLANE.sub, format="rgb24")
                yield frame.pts // step, mask.apply(_rgb(small), *PLANE.sub)


def cost(codec, packets, threads):
    cpu, start = process_time(), perf_counter()
    samples = [i for i, _ in previews(codec, packets, threads)]
    assert samples == list(range(40))
    return {
        "threads": threads,
        "wall_s": round(perf_counter() - start, 3),
        "cpu_s": round(process_time() - cpu, 3),
    }


async def coverage(codec, packets, model, *, parked=False):
    profile = camera(preferred="cpu", layout="whole", activity={"focus": True})
    scanner = Scanner(replace(profile, masks=MASKS), model)
    tracker = Tracker(PLANE.camera)
    base, _ = scene(0, object())
    hits, durations = [], []
    for i, data in previews(codec, packets):
        # Hold only the bicycle side still. The returning walker stays beyond x=670.
        if parked and i >= 20:
            image = Image.frombytes("RGB", PLANE.sub, data)
            if i == 20:
                left = image.crop((0, 0, 670, 432))
            image.paste(left, (0, 0))
            data = image.tobytes()
        at = i * 100
        header = base.sample.header.model_copy(
            update={
                "arrival_ms": at,
                "pts": at,
                "width": 1536,
                "height": 432,
                "size": len(data),
            }
        )
        frame = replace(
            base,
            sequence=i + 1,
            observed_ms=at,
            uncertainty_ms=None,
            sample=Sample(header, b"", data),
        )
        start = asyncio.get_running_loop().time()
        scan = await scanner.scan(
            frame, current=lambda _: True, deadline=start + SCAN_MS / 1000
        )
        update = tracker.update(scan)
        durations.append(1000 * (asyncio.get_running_loop().time() - start))
        for association in update.associations:
            if association.identity_key:
                # Check the painted torso independently of detector class.
                x = walker(2 * i)
                left_x, top, right_x, bottom = association.detection.box
                assert x is not None and left_x < (x + 193) / 7680 < right_x
                assert top < 1200 / 2160 < bottom
                hits.append(i)
                break
    scanner.stop()
    tracker.stop()
    return {"eligible": hits, "scan_ms": percentiles(durations)}


async def startup():
    start = perf_counter()
    async with worker("haven_camera.unpack") as child:
        child.stdin.write(b"[]\nend\n")
        await child.stdin.drain()
        if await child.stdout.readline() != b"ok\n":
            raise EOFError
        return round(1000 * (perf_counter() - start))


def local_cost(packets, start):
    """Separate single-thread prefix replay from three RGB conversions and strips."""
    decoder = av.CodecContext.create("hevc", "r")
    decoder.thread_count = 1
    mask = Mask(MASKS)
    decode = rows = 0
    for i in range(start + 5):
        t = perf_counter()
        (frame,) = decoder.decode(packets[i])
        decode += perf_counter() - t
        if i in (start, start + 2, start + 4):
            t = perf_counter()
            _write_regions(BytesIO(), i, frame, mask, list(strips(PLANE.main)))
            rows += perf_counter() - t
    return {
        "packets": start + 5,
        "decode_ms": round(decode * 1000),
        "rows_ms": round(rows * 1000),
    }


async def bursts(packets):
    # Manually fill a buffer. Never enter the supervisor or open a transport.
    limits = RingLimits(seconds=90, bytes=64 << 20, packet_jitter_ms=75)
    inlet = stream(PLANE.camera, "main").model_copy(
        update={"masks": MASKS, "ring": limits}
    )
    source = Supervisor([inlet])
    start = _now() - 4100
    buffer = source.buffers[inlet.key] = Buffer(inlet, Limits(), start)
    for i, p in enumerate(packets):
        when = 50 * i + (0, 6, -8, 3, -5)[i % 5]
        h = Header(
            codec="hevc",
            pixel_format="yuv420p",
            width=7680,
            height=2160,
            numerator=1,
            denominator=1000,
            pts=when,
            dts=when,
            keyframe=p.is_keyframe,
            arrival_ms=start + when,
            duration_ms=50,
            size=p.size,
            parameters_size=0,
        )
        buffer.push(Sample(h, b"", bytes(p)), h.arrival_ms)
    assert len(buffer.ring) == 80 and not buffer.ring.counts["gap"]
    probe = TimingProbe(PLANE, source)
    elapsed, timeouts = [], []
    for i in range(0, 40, 5):
        # Empty preview features deliberately isolate recovery from offset estimation.
        job = (start + i * 50 + 100, ())
        probe.pending.append(job)
        t = perf_counter()
        try:
            await asyncio.wait_for(probe.sample(), FACE_BATCH_MS / 1000)
        except asyncio.TimeoutError:
            timeouts.append(i)
            # Measure the cancelled workload afresh under the supervisor watchdog.
            probe.pending.append(job)
            t = perf_counter()
            await probe.sample()
        elapsed.append(round(1000 * (perf_counter() - t)))
    assert probe.counts["inconclusive"] == 8 and not source._jobs
    return {"timed_out_at": timeouts, "completed_ms": elapsed}


async def run():
    print(json.dumps(assumptions()), flush=True)
    model = CpuDetector(Path(os.environ["HAVEN_CAMERA_TEST_MODEL"]))
    print(json.dumps({"startup_ms": [await startup() for _ in range(3)]}), flush=True)
    for texture, crf in ((6, 32), (8, 29)):
        low, high = generate(texture, crf)
        for codec, packets in (("h264", low), ("hevc", high)):
            report = {
                "codec": codec,
                "mbps": round(sum(p.size for p in packets) * 8 / 4e6, 2),
                "packet_bytes": percentiles([p.size for p in packets]),
                "prep": [
                    cost(codec, packets, n)
                    for n in ((1, 2) if codec == "hevc" else (1,))
                ],
                "moving": await coverage(codec, packets, model),
                "parked": await coverage(codec, packets, model, parked=True),
            }
            print(json.dumps(report), flush=True)
        print(
            json.dumps(
                {
                    "local": [local_cost(high, i) for i in (0, 20, 35)],
                    "bursts": await bursts(high),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    asyncio.run(run())
