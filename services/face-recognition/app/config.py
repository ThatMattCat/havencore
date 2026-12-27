"""Environment-driven configuration for the face-recognition service.

All knobs are read once at import time. `.env` changes require a container
restart (compose down/up), per HavenCore's cross-service convention.
"""

import os

from quality_gates import parse_profiles


def _bool(value: str, default: bool) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _int(value: str, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _float(value: str, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


# --- Service ---
PORT = _int(os.getenv("FACE_REC_PORT"), 6006)
ENABLED = _bool(os.getenv("FACE_REC_ENABLED"), True)

# --- Model / GPU ---
# InsightFace's get_model() takes ctx_id which maps to the local CUDA index
# *after* CUDA_VISIBLE_DEVICES is applied. We pin the host GPU via compose
# (CUDA_VISIBLE_DEVICES=3) so ctx_id=0 is correct here.
MODEL_PACK = os.getenv("FACE_REC_MODEL_PACK", "buffalo_l")
CTX_ID = _int(os.getenv("FACE_REC_CTX_ID"), 0)
# 1280 (vs buffalo_l's 640 default) gives ~3x the per-face pixels post-resize,
# calibrated for high-res Reolink "_clear" feeds and panoramic dual-lens
# cameras that get tiled per-half before detection. Bumping further trades
# VRAM for accuracy; 640 still works for legacy low-res feeds.
DET_SIZE = _int(os.getenv("FACE_REC_DET_SIZE"), 1280)
GPU_DEVICE_LABEL = os.getenv("FACE_REC_GPU_DEVICE", "3")  # informational only; for /health

# --- Matching and quality ---
MATCH_THRESHOLD = _float(os.getenv("FACE_REC_MATCH_THRESHOLD"), 0.50)
MATCH_MARGIN = float(os.getenv("FACE_REC_MATCH_MARGIN", "0.05"))
if not 0 < MATCH_MARGIN <= 2:
    raise ValueError("FACE_REC_MATCH_MARGIN must be in (0, 2]")
QUALITY_FLOOR = _float(os.getenv("FACE_REC_QUALITY_FLOOR"), 0.40)
QUALITY_PROFILES = parse_profiles(os.getenv("FACE_REC_QUALITY_PROFILES", ""))

# --- Camera enrollment burst ---
BURST_FRAMES = _int(os.getenv("FACE_REC_BURST_FRAMES"), 6)
BURST_INTERVAL_MS = _int(os.getenv("FACE_REC_BURST_INTERVAL_MS"), 500)

# --- Gallery storage ---
SNAPSHOT_DIR = os.getenv("FACE_REC_SNAPSHOT_DIR", "/data/snapshots")
