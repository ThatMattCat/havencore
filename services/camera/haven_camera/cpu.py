"""CPU-only ONNX Model Zoo SSD MobileNet V1, opset 12. No model downloads."""

import asyncio
import math
from hashlib import sha256
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

from .domain import Detection, Manifest
from .settings import SSD_CLASSES

MODEL_SHA256 = "b8fba5e404077d4048d27fcd1667e85e27e192eb9bf51e696c46a3acd7d21058"
MODEL_BYTES = 29_461_455
OUTPUTS = ["detection_boxes", "detection_classes", "detection_scores", "num_detections"]
# TensorFlow's sparse COCO category IDs. No parcel class in this model.
ANIMALS = dict(
    enumerate(
        (
            "bird",
            "cat",
            "dog",
            "horse",
            "sheep",
            "cow",
            "elephant",
            "bear",
            "zebra",
            "giraffe",
        ),
        16,
    )
)
VEHICLES = {2: "bicycle", 3: "car", 4: "motorcycle", 6: "bus", 8: "truck"}
LABELS = {
    1: "person",
    **dict.fromkeys(VEHICLES, "vehicle"),
    **dict.fromkeys(ANIMALS, "animal"),
}


def _decode(boxes, classes, scores, count) -> tuple[Detection, ...]:
    if (
        boxes.shape != (1, 100, 4)
        or classes.shape != (1, 100)
        or scores.shape != (1, 100)
        or count.shape != (1,)
        or not 0 <= count[0] <= 100
        or not float(count[0]).is_integer()
    ):
        raise ValueError("invalid SSD output")
    results = []
    for index in range(int(count[0])):
        category = float(classes[0, index])
        label = LABELS.get(category)
        if label:
            y, x, v, u = map(float, boxes[0, index])
            results.append(
                Detection(
                    label,
                    float(scores[0, index]),
                    (x, y, u, v),
                    ANIMALS.get(category),
                    VEHICLES.get(category),
                )
            )
    return tuple(results)


class CpuDetector:
    """Serial lane shared by scanners. A cancelled native call keeps its slot."""

    manifest = Manifest(
        "cpu",
        1,
        SSD_CLASSES,
        "uint8 RGB NHWC 1x300x300x3",
        "detector/v1",
        model_checksum=MODEL_SHA256,
        required_devices=("cpu",),
    )
    size = 300

    def __init__(self, model: Path):
        # Hash and load the same bounded bytes. Never pass a path to the runtime.
        with model.open("rb") as stream:
            graph = stream.read(MODEL_BYTES + 1)
        if sha256(graph).hexdigest() != MODEL_SHA256:
            raise ValueError("incorrect SSD model checksum")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 4
        options.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            graph, options, providers=["CPUExecutionProvider"]
        )
        self._busy = False
        self._healthy = True

    def healthy(self) -> bool:
        return self._healthy

    def _finished(self, job: asyncio.Future) -> None:
        self._busy = False
        if not job.cancelled():
            job.exception()  # Also drain native errors after caller cancellation.

    async def detect(
        self, image: Image.Image, deadline: float
    ) -> tuple[Detection, ...]:
        loop = asyncio.get_running_loop()
        if not math.isfinite(deadline) or loop.time() >= deadline:
            raise asyncio.TimeoutError
        if self._busy or not self._healthy:
            raise RuntimeError("CPU detector unavailable")
        if image.mode != "RGB" or image.size != (self.size, self.size):
            raise ValueError("invalid SSD input")
        options = ort.RunOptions()
        job = loop.run_in_executor(
            None,
            self._session.run,
            OUTPUTS,
            {"inputs": np.asarray(image)[None]},
            options,
        )
        self._busy = True
        job.add_done_callback(self._finished)
        try:
            output = await asyncio.wait_for(asyncio.shield(job), deadline - loop.time())
            if loop.time() >= deadline:
                raise asyncio.TimeoutError
            return _decode(*output)
        except (asyncio.CancelledError, asyncio.TimeoutError):
            options.terminate = True
            raise
        except Exception:  # noqa: BLE001 - native diagnostics stay private
            self._healthy = False
            raise RuntimeError("CPU detection failed") from None
