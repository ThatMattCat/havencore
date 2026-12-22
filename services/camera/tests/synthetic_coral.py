"""Test-only child for the packaged interpreter. Simulate a USB address change."""

import importlib.util
import os
from pathlib import Path

# -I excludes the camera package. Run the same standalone worker as the service.
spec = importlib.util.spec_from_file_location("worker", "/app/haven_camera/edgetpu.py")
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)
worker.USB_ROOT = Path("/tmp/synthetic-usb")


def simulated_interpreter(graph, runtime):
    assert runtime["device"] == "usb:0"
    (node,) = worker.USB_ROOT.glob("???/???")

    def infer(pixels):
        # Losing this address must kill the old process, even if a replacement
        # has already appeared. The class tells the test which address replied.
        label = int(node.read_text())
        return [worker.ROW.pack(label, 0.95, 0.2, 0.2, 0.8, 0.8)]

    return infer


os.environ["OPENBLAS_NUM_THREADS"] = "1"
worker._interpreter = simulated_interpreter
raise SystemExit(worker.serve())
