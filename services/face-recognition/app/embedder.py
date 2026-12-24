"""InsightFace buffalo_l wrapper.

Loads RetinaFace (detection) + ArcFace R100 (512-d embedding) on the configured
GPU at startup. Subsequent calls reuse the cached FaceAnalysis app.
"""

import hashlib
import logging
import time
from dataclasses import dataclass

import config
import numpy as np
from insightface.app import FaceAnalysis
from insightface.app.common import Face

logger = logging.getLogger("face-recognition.embedder")


@dataclass
class EmbedderInfo:
    model_pack: str
    ctx_id: int
    det_size: int
    providers: list[str]
    load_seconds: float


class Embedder:
    """Lazy-init wrapper around insightface.app.FaceAnalysis.

    `prepare()` is the expensive part (downloads + onnxruntime session init).
    Call once during FastAPI lifespan startup.
    """

    def __init__(self) -> None:
        self._app: FaceAnalysis | None = None
        self._info: EmbedderInfo | None = None

    def prepare(self) -> EmbedderInfo:
        if self._info is not None:
            return self._info

        t0 = time.monotonic()
        # CUDAExecutionProvider first; ORT will fall back to CPU only if CUDA
        # init fails, which we want to know about (logged).
        providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        app = FaceAnalysis(name=config.MODEL_PACK, providers=providers)
        app.prepare(ctx_id=config.CTX_ID, det_size=(config.DET_SIZE, config.DET_SIZE))

        active_providers = []
        # Each sub-model carries its own ORT session; sample the detector's.
        det = app.models.get("detection")
        if det is not None and hasattr(det, "session"):
            active_providers = list(det.session.get_providers())

        self._app = app
        self._info = EmbedderInfo(
            model_pack=config.MODEL_PACK,
            ctx_id=config.CTX_ID,
            det_size=config.DET_SIZE,
            providers=active_providers,
            load_seconds=round(time.monotonic() - t0, 2),
        )

        if "CUDAExecutionProvider" not in active_providers:
            logger.warning(
                "InsightFace loaded without CUDA — running on CPU. "
                "Active providers: %s",
                active_providers,
            )
        else:
            logger.info(
                "InsightFace %s loaded on CUDA in %.2fs (det_size=%d)",
                config.MODEL_PACK,
                self._info.load_seconds,
                config.DET_SIZE,
            )

        return self._info

    @property
    def info(self) -> EmbedderInfo | None:
        return self._info

    @property
    def ready(self) -> bool:
        return self._app is not None

    def weights_revision(self) -> str:
        """Fingerprint the mounted ONNX models once at private matcher startup."""
        if not self.ready or not {"detection", "recognition"} <= self._app.models.keys():
            raise RuntimeError("missing face models")
        digest = hashlib.sha256()
        for task, model in sorted(self._app.models.items()):
            weight = hashlib.sha256()
            with open(model.model_file, "rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    weight.update(chunk)
            digest.update(task.encode() + b"\0" + weight.digest())
        return digest.hexdigest()

    def detect_and_embed(self, bgr_image: np.ndarray):
        """Run detection + embedding on a single BGR image.

        Returns the list of insightface Face objects, each carrying:
        - `.bbox` (x1,y1,x2,y2)
        - `.kps` (5-point landmarks)
        - `.det_score`
        - `.normed_embedding` (512-d, L2-normalized)
        """
        if self._app is None:
            raise RuntimeError("Embedder.prepare() has not been called")
        return self._app.get(bgr_image)

    def analyse(self, bgr_image: np.ndarray, det_size: int = 640, embed: bool = False) -> list:
        """Detect faces with landmarks and head pose. Embed only when asked.

        Scoring every frame of a track needs the detector and pose model
        only, at a detector size suited to a head crop. Each detected face
        carries `.bbox`, `.kps`, `.det_score` and `.pose`, plus
        `.normed_embedding` when `embed` is set.
        """
        if self._app is None:
            raise RuntimeError("Embedder.prepare() has not been called")
        models = self._app.models
        boxes, points = models["detection"].detect(
            bgr_image, input_size=(det_size, det_size), max_num=0, metric="default",
        )
        faces = []
        for i in range(boxes.shape[0]):
            face = Face(
                bbox=boxes[i, :4], det_score=boxes[i, 4],
                kps=points[i] if points is not None else None,
            )
            if "landmark_3d_68" in models:
                models["landmark_3d_68"].get(bgr_image, face)
            if embed:
                models["recognition"].get(bgr_image, face)
            faces.append(face)
        return faces


embedder = Embedder()
