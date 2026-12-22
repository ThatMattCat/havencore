"""Private TFLite worker v1. Also imported for its wire constants by the parent.

Run this file in isolation under CPython 3.9. Keep camera dependencies and
all native imports out of the common module scope.
"""

import json
import os
import sys
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from struct import Struct

SIZE = 300
USB_ROOT = Path("/dev/bus/usb")
PIXELS = SIZE * SIZE * 3
MAX_ROWS = 20
REQUEST = Struct("!Q")
REPLY = Struct("!QB")
ROW = Struct("!6f")  # zero-based COCO index, score, top, left, bottom, right
EDGE_SHA = "90ea0ccfbe524ce877f794d59b61476a8ca9eac675becca55f47618029be4a87"
CONTROL_SHA = "020d9f0a3e8b84e13cb1dbe70a756ef4dd5884bfc50e77f43c7bac84e791dd9d"
DELEGATE_SHA = "686c861ec1601a1dcb81bba698ec919f1ebe07720c189baf26a8f952aa261ced"


def runtime(usb):
    """The CPU TFLite model is a benchmark control. Production fallback is ONNX."""
    return {
        "protocol": "haven-ssd/1",
        "python": "3.9.23",
        "tflite-runtime": "2.11.0",
        "numpy": "1.26.4",
        "device": "usb:0" if usb else "cpu",
        "threads": 1 if usb else 4,
        "delegate": "/usr/lib/x86_64-linux-gnu/libedgetpu.so.1" if usb else None,
        "delegate_sha256": DELEGATE_SHA if usb else None,
        "runtime_version": 14 if usb else None,
        "model": "ssd_mobilenet_v1_coco_quant_postprocess",
        "model_sha256": EDGE_SHA if usb else CONTROL_SHA,
        "labels_sha256": "dc183f003fc753c4c43fae6fdf7f387559449573f13fa32e517fb7453fd380f1",
        "input": "uint8 RGB NHWC 1x300x300x3",
        "quantization": [1 / 128, 128],
    }


def _model(path, spec):
    with open(path, "rb") as stream:
        graph = stream.read(7_382_717 + 1)
    if sha256(graph).hexdigest() != spec["model_sha256"]:
        raise ValueError("model")
    return graph


def check_runtime(spec):
    """Check the installed ABI and standard-clock binary without opening USB."""
    if (
        sys.implementation.name != "cpython"
        or ".".join(map(str, sys.version_info[:3])) != spec["python"]
        or any(version(name) != spec[name] for name in ("numpy", "tflite-runtime"))
    ):
        raise ValueError("runtime")
    from tflite_runtime import interpreter  # noqa: F401 - exercise the native import

    if spec["delegate"]:
        import ctypes

        digest = sha256(Path(spec["delegate"]).read_bytes()).hexdigest()
        if digest != spec["delegate_sha256"]:
            raise ValueError("delegate")
        lib = ctypes.CDLL(spec["delegate"])
        lib.edgetpu_version.restype = ctypes.c_char_p
        expected = f"RuntimeVersion({spec['runtime_version']})"
        if not lib.edgetpu_version().endswith(expected.encode()):
            raise ValueError("runtime")


def _interpreter(graph, spec):
    import numpy as np
    from tflite_runtime.interpreter import Interpreter, OpResolverType, load_delegate

    delegates = []
    if spec["delegate"]:
        delegates.append(load_delegate(spec["delegate"], {"device": spec["device"]}))
    model = Interpreter(
        model_content=graph,
        num_threads=spec["threads"],
        experimental_delegates=delegates,
        experimental_op_resolver_type=OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
    )
    model.allocate_tensors()
    if delegates:
        # Only the explicit USB delegate is enabled. Demand the compiled
        # node and verify that its two outputs really are delegated.
        ops = model._get_ops_details()
        if [op["op_name"] for op in ops] != [
            "edgetpu-custom-op",
            "DEQUANTIZE",
            "DEQUANTIZE",
            "TFLite_Detection_PostProcess",
            "DELEGATE",
        ] or not np.array_equal(ops[0]["outputs"], ops[-1]["outputs"]):
            raise ValueError("delegate")
    (input_tensor,) = model.get_input_details()
    outputs = model.get_output_details()
    if (
        input_tensor["dtype"] != np.uint8
        or list(input_tensor["shape"]) != [1, SIZE, SIZE, 3]
        or list(input_tensor["quantization"]) != spec["quantization"]
        or any(x["dtype"] != np.float32 for x in outputs)
        or [tuple(x["shape"]) for x in outputs]
        != [(1, MAX_ROWS, 4), (1, MAX_ROWS), (1, MAX_ROWS), (1,)]
    ):
        raise ValueError("tensors")

    def infer(pixels):
        data = np.frombuffer(pixels, dtype=np.uint8).reshape(1, SIZE, SIZE, 3)
        model.set_tensor(input_tensor["index"], data)
        model.invoke()
        boxes, classes, scores, count = (model.get_tensor(x["index"]) for x in outputs)
        n = int(count[0])
        if not 0 <= n <= MAX_ROWS or n != count[0]:
            raise ValueError("count")
        # Unused output slots may contain uninitialized memory.
        return [ROW.pack(classes[0, i], scores[0, i], *boxes[0, i]) for i in range(n)]

    return infer


def serve():
    import resource

    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    limit = 1536 * 1024 * 1024
    soft, hard = resource.getrlimit(resource.RLIMIT_AS)
    if soft != resource.RLIM_INFINITY:
        limit = min(limit, soft)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    source, sink = sys.stdin.buffer, sys.stdout.buffer
    device, path = json.loads(source.readline(4096))
    spec = runtime({"usb:0": True, "cpu": False}[device])
    try:
        graph = _model(path, spec)
    except (OSError, ValueError):
        sink.write(b"model_error\n")
        return 2
    try:
        check_runtime(spec)
    except (ImportError, OSError, ValueError, AttributeError):
        sink.write(b"runtime_mismatch\n")
        return 2
    # Do not start device discovery with an absent or empty USB mount.
    # The next worker must look again, since firmware may change the address.
    if spec["delegate"] and not any(USB_ROOT.glob("???/???")):
        return 2
    infer = _interpreter(graph, spec)
    infer(bytes(PIXELS))
    sink.write(json.dumps(spec).encode() + b"\n")
    sink.flush()
    while header := source.read(REQUEST.size):
        (sequence,) = REQUEST.unpack(header)
        rows = infer(source.read(PIXELS))
        sink.write(REPLY.pack(sequence, len(rows)) + b"".join(rows))
        sink.flush()
    return 0


if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    if sys.argv[1:] == ["--check-runtime"]:
        check_runtime(runtime(True))
    else:
        sys.exit(serve())
