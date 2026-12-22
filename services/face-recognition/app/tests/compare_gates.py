"""Offline replay of the same generated views against each candidate width."""

import json

from quality import measure_face
from quality_gates import QualityLimits, lighting_condition, rejection_reason
from tests.compare_quality import BASELINE_FLOOR, WIDTH_PROBES_PX, sample, scenarios


SCENES = {"near": (70, 85, 100, 120), "wide": (69, 84, 99, 110)}
REJECTIONS = {
    "tiny": "small_crop", "turned": "large_pose_angle", "blurred": "low_sharpness",
    "covered_eyes": "missing_landmarks", "weak_detector": "low_detector_confidence",
    "split_exposure": "clipped_shadows", "flat_eyes": "low_feature_contrast",
}


def views(widths, condition):
    for width in widths:
        frame, face = sample(width)
        if condition == "ir":
            frame //= 2
        yield f"clear_{width}", frame, face
    for case, frame, face, _, _ in scenarios():
        if case in REJECTIONS:
            yield case, frame, face
    frame, face = sample()
    frame[40:80] = 64  # detector still supplied five plausible points
    yield "flat_eyes", frame, face


def _counts(rows):
    return {
        str(w): {key: sum(r["probes"][str(w)][key] for r in rows)
                 for key in ("match", "review", "learn")}
        for w in WIDTH_PROBES_PX
    }


def compare():
    limits = {
        str(w): QualityLimits(min_width_px=w, review_floor=.70, learning_floor=.78)
        for w in WIDTH_PROBES_PX
    }
    rows = []
    groups = []
    for scene, widths in SCENES.items():
        for condition in ("day", "ir"):
            group = []
            for case, frame, face in views(widths, condition):
                if condition == "day":
                    frame[:20] = (50, 100, 150)
                q = measure_face(frame, face)
                probes = {}
                expected = lighting_condition(frame) == condition
                for key, settings in limits.items():
                    reason = rejection_reason(frame, face, q, settings, BASELINE_FLOOR)
                    probes[key] = {
                        "reason": reason,
                        "match": reason is None,
                        "review": reason is None and settings.allows_review(q.score),
                        "learn": reason is None and settings.allows_learning(q.score),
                    }
                    expected_reason = REJECTIONS.get(case)
                    if q.crop_width_px < settings.min_width_px:
                        expected_reason = "small_crop"
                    expected &= reason == expected_reason
                group.append({
                    "scene": scene, "condition": condition, "case": case,
                    "baseline": q.score >= BASELINE_FLOOR, "score": round(q.score, 6),
                    "probes": probes, "as_expected": expected,
                })
            rows.extend(group)
            groups.append({"scene": scene, "condition": condition, "passes": _counts(group)})
    return {
        "synthetic": True, "total": len(rows), "as_expected": sum(r["as_expected"] for r in rows),
        "baseline": sum(r["baseline"] for r in rows), "passes": _counts(rows),
        "groups": groups, "settings": {k: v.model_dump() for k, v in limits.items()},
        "cases": rows,
    }


if __name__ == "__main__":
    report = compare()
    print(json.dumps(report, allow_nan=False, indent=2))
    raise SystemExit(0 if report["as_expected"] == report["total"] else 1)
