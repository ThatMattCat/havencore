"""Run with python -m tests.compare_quality. Synthetic inputs only."""

import json
from dataclasses import asdict
from types import SimpleNamespace

import cv2
import numpy as np

from quality import measure_face


BASELINE_FLOOR = 0.40
WIDTH_PROBES_PX = (70, 85, 100)


def sample(width=120, height=120):
    """A mid-tone checkerboard inside a dark frame, with injected geometry."""
    frame = np.zeros((160, 192, 3), dtype=np.uint8)
    y, x = np.indices((height, width))
    gray = 87 + 80 * ((x // 2 + y // 2) % 2)
    frame[20:20 + height, 30:30 + width] = gray[:, :, None]
    points = np.array([
        [.3, .3], [.7, .3], [.5, .5], [.35, .75], [.65, .75],
    ], dtype=np.float32)
    face = SimpleNamespace(
        bbox=np.array([30, 20, 30 + width, 20 + height], dtype=np.float32),
        kps=(points * [width, height] + [30, 20]).astype(np.float32),
        pose=np.zeros(3, dtype=np.float32),
        det_score=.95, normed_embedding=np.array([1., 0.]),
    )
    return frame, face


def scenarios():
    """Fixed case labels and expected observations, independent of service config."""
    frame, _ = sample()
    yield "miss", frame, None, ("not_detected",), False

    frame, face = sample(20, 20)
    yield "tiny", frame, face, ("small_crop", "small_eye_distance"), True

    for width in WIDTH_PROBES_PX:
        frame, face = sample(width)
        yield f"width_{width}", frame, face, (), True

    frame, face = sample()
    face.pose[1] = 55
    face.kps[2] = (110, 66)
    yield "turned", frame, face, ("asymmetric_pose", "large_pose_angle"), True

    frame, face = sample()
    frame[20:140, 30:150] = cv2.GaussianBlur(frame[20:140, 30:150], (15, 15), 4)
    yield "blurred", frame, face, ("low_sharpness",), True

    frame, face = sample()
    frame[40:80] = 64
    face.kps = face.pose = None
    yield "covered_eyes", frame, face, ("missing_landmarks", "pose_unavailable"), True

    frame, face = sample()
    face.det_score = .52
    yield "weak_detector", frame, face, ("low_detector_confidence",), True

    frame, face = sample()
    frame[:] = 0
    yield "dark", frame, face, ("low_sharpness", "underexposed", "clipped_shadows"), False
    frame, face = sample()
    frame[:] = 255
    yield "bright", frame, face, ("low_sharpness", "overexposed", "clipped_highlights"), False

    frame, face = sample()
    frame[:, :90] = 0
    frame[:, 90:] = 255
    yield "split_exposure", frame, face, ("clipped_shadows", "clipped_highlights"), True

    frame, face = sample()
    frame //= 2
    yield "ir_like", frame, face, (), True
    frame, face = sample()
    yield "clear", frame, face, (), True


def comparison():
    rows = []
    for case, frame, face, expected_reasons, expected_pass in scenarios():
        quality = measure_face(frame, face)
        passed = quality.score >= BASELINE_FLOOR
        rows.append({
            "case": case,
            "measurements": asdict(quality),
            "score": round(quality.score, 6),
            "baseline_pass": passed,
            "baseline_plus_width_pass": {
                str(width): passed and quality.crop_width_px >= width
                for width in WIDTH_PROBES_PX
            },
            "expected_reasons": expected_reasons,
            "expected_baseline_pass": expected_pass,
            "as_expected": quality.reasons == expected_reasons and passed == expected_pass,
        })
    return {
        "synthetic": True,
        "baseline_floor": BASELINE_FLOOR,
        "total": len(rows),
        "as_expected": sum(row["as_expected"] for row in rows),
        "baseline_passes": sum(row["baseline_pass"] for row in rows),
        "baseline_plus_width_passes": {
            str(width): sum(row["baseline_plus_width_pass"][str(width)] for row in rows)
            for width in WIDTH_PROBES_PX
        },
        "numpy": np.__version__,
        "opencv": cv2.__version__,
        "cases": rows,
    }


if __name__ == "__main__":
    report = comparison()
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report["as_expected"] == report["total"] else 1)
