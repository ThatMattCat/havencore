"""Reproduce the panorama policy comparison and three-ring sizing trial."""

import asyncio
from datetime import timedelta
from pathlib import Path

from .benchmark import compare
from .panorama import HEIGHT, START, WIDTH
from .ring import PacketRing
from .sample_adapter import PaintedParcel
from .video import Header, RingLimits, Sample, Video


def rings() -> dict:
    """120 virtual seconds at 8 Mbit/s per camera, one keyframe per second."""
    limits = RingLimits(seconds=20, bytes=20_000_000)
    buffers = [PacketRing(limits) for _ in range(3)]
    session = object()
    checkpoints = {}
    for i in range(1200):
        at = i * 100
        timestamp = START + timedelta(milliseconds=at)
        header = Header(
            codec="synthetic",
            pixel_format="",
            width=7680,
            height=2160,
            numerator=1,
            denominator=1000,
            pts=at,
            dts=at,
            arrival_ms=at,
            duration_ms=100,
            keyframe=i % 10 == 0,
            size=99_996,
            parameters_size=4,
        )
        for index, buffer in enumerate(buffers):
            # Materialize each payload separately so RSS includes actual pages.
            packet = Sample(header, b"info", b"x" * header.size)
            frame = Video(
                (f"cam_{index}", "main"),
                1,
                i + 1,
                at,
                timestamp,
                timestamp,
                0,
                session,
                packet,
            )
            buffer.append(frame, at)
        if i + 1 in (200, 600, 1200):
            checkpoints[str((i + 1) // 10)] = [ring.size for ring in buffers]
    counts = [dict(ring.counts) for ring in buffers]
    for ring in buffers:
        ring.clear()
    return {
        "fixture": "rings/v1",
        "limits_per_camera": limits.model_dump(),
        "packets_per_camera": 1200,
        "packet_bytes": frame.size,
        "bytes_at_second": checkpoints,
        "evictions_per_camera": counts,
        "bytes_after_clear": [ring.size for ring in buffers],
    }


def run(model: Path | None) -> tuple[dict, dict]:
    if model is None:
        backend = PaintedParcel()
    else:
        from .cpu import CpuDetector

        if not model.is_file():
            raise ValueError("expected local model file")

        backend = CpuDetector(model)
    report = asyncio.run(compare(backend))
    timings = []
    for trial in report["runs"]:
        timings.append(
            {
                key: trial.pop(key)
                for key in (
                    "wall_seconds",
                    "cpu_seconds",
                    "frames_per_s",
                    "calls_per_s",
                    "mean_ms_per_call",
                    "p50_scanned_frame_ms",
                    "p95_scanned_frame_ms",
                )
            }
        )
    report.update(width=WIDTH, height=HEIGHT, sample_interval_ms=200, warmup_frames=1)
    return {"scanner": report, "rings": rings()}, {"scanner_runs": timings}
