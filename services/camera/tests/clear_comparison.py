"""Unpaced Clear replay of the generated, uninterrupted CAM-23 walks on CPU."""

import asyncio
import json
import os
import resource
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

from focus_comparison import assign, reference, summary
from stream_choice import MASKS, PLANE, generate, preview_frames
from test_ingest import stream

from haven_camera.benchmark import camera
from haven_camera.clear_tracks import ClearTracks
from haven_camera.cpu import CpuDetector
from haven_camera.ingest import Buffer, Limits, Supervisor, _now
from haven_camera.video import Header, RingLimits, Sample
from haven_camera.worker import worker


def window(packets, trigger, model, fps, *, trigger_ms=200, detail=False):
    """Feed the normal buffers directly. No endpoint or wall-clock playback."""
    limits = Limits()
    start = _now() - 4100
    low, high = [
        stream(PLANE.camera, role).model_copy(update={"masks": MASKS})
        for role in ("sub", "main")
    ]
    high = high.model_copy(update={"ring": RingLimits(seconds=30, bytes=32 << 20)})
    capture = Supervisor([low, high])
    main = capture.buffers[high.key] = Buffer(high, limits, start)
    sub = capture.buffers[low.key] = Buffer(low, limits, start)
    profile = camera(preferred="cpu", layout="whole", activity={"focus": True})
    for i, packet in enumerate(packets):
        at = start + 50 * i
        h = Header(
            codec="hevc",
            pixel_format="yuv420p",
            width=7680,
            height=2160,
            numerator=1,
            denominator=20,
            pts=packet.pts,
            dts=packet.dts,
            keyframe=packet.is_keyframe,
            arrival_ms=at,
            duration_ms=50,
            size=packet.size,
            parameters_size=0,
        )
        main.push(Sample(h, b"", bytes(packet)), at)
        if i * 50 == trigger_ms:
            header = trigger.header.model_copy(update={"arrival_ms": at})
            sub.push(replace(trigger, header=header), at)
            with patch("haven_camera.ingest._now", return_value=at):
                tracks = ClearTracks(
                    capture,
                    PLANE,
                    sub.take(at),
                    replace(profile, masks=MASKS),
                    model,
                    fps=fps,
                    detail=detail,
                    pre_ms=trigger_ms - 100,
                    tail_ms=100,
                    skew_ms=100,
                )
    assert len(main.ring) == len(packets)
    tracks.advance(start + len(packets) * 50 - 200, final=True)
    return tracks, start


async def trial(packets, trigger, model, fps):
    tracks, origin = window(packets, trigger, model, fps)
    rows = {"outbound": [], "return": []}
    calls = extra_people = largest = 0
    crops = []
    stride = 10 // fps
    peaks = []
    status = None

    @asynccontextmanager
    async def measured(module):
        # RUSAGE_CHILDREN can include the generator's RSS inherited before exec.
        # Read each running unpacker's own high-water mark instead.
        nonlocal status
        async with worker(module) as child:
            status = Path(f"/proc/{child.pid}/status")
            peaks.append(0)
            yield child

    def inspect(frame):
        nonlocal calls, extra_people, largest
        for line in status.read_text().splitlines():
            if line.startswith("VmHWM:"):
                peaks[-1] = int(line.split()[1])
        at = frame.update.source.observed_ms - origin
        assert at == (tracks.counts["samples"] - 1) * 100 * stride
        calls += frame.scan.calls
        truth = reference(at // 100, pause=False, parked=False)
        hits, extras = assign(truth, frame.update.associations)
        extra_people += sum(a.detection.label == "person" for a in extras)
        for name in rows.keys() & truth.keys():
            hit = hits.get(name)
            rows[name].append((at // (100 * stride), bool(frame.scan.calls), hit))
        for view in frame.views:
            assert any(a.identity_key == view.key for a in hits.values())
            largest = max(largest, len(view.head.rgb))
            crops.append(at)

    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    start, cpu = perf_counter(), process_time()
    with patch("haven_camera.recovery.worker", measured):
        while chunk := await tracks.read(inspect):
            assert not chunk.gaps, chunk
    assert len(peaks) == 2 and all(peaks)
    elapsed = perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    decode = after.ru_utime + after.ru_stime - before.ru_utime - before.ru_stime
    assert tracks.complete and tracks.counts["decoded"] == 80
    assert tracks.counts["samples"] == 4 * fps
    return {
        "fps": fps,
        "calls": calls,
        "extra_people": extra_people,
        "crop_ms": crops,
        "largest_crop_bytes": largest,
        "wall_s": round(elapsed, 3),
        "parent_cpu_s": round(process_time() - cpu, 3),
        "worker_cpu_s": round(decode, 3),
        "decoder_hwm_kib": peaks,
        "passes": {
            name: summary(samples, step_ms=stride * 100)
            for name, samples in rows.items()
        },
    }


async def run():
    model = CpuDetector(Path(os.environ["HAVEN_CAMERA_TEST_MODEL"]))
    for noise, crf in ((6, 32), (8, 29)):
        low, high = generate(noise, crf, pause=False)
        trigger = next(
            frame.sample for i, frame in preview_frames("h264", low) if i == 2
        )
        for fps in (10, 5):
            report = await trial(high, trigger, model, fps)
            print(json.dumps({"texture": noise, "crf": crf, **report}), flush=True)


if __name__ == "__main__":
    asyncio.run(run())
