"""Offline release inventory. All registries here are descriptive, never loaders."""

import platform
from dataclasses import asdict
from importlib.metadata import PackageNotFoundError, version
from importlib.resources import files

from . import __version__


def constraints() -> dict[str, str]:
    text = files("haven_camera").joinpath("constraints.txt").read_text(encoding="ascii")
    return dict(
        line.split("==")
        for line in text.splitlines()
        if line and not line.startswith("#")
    )


def environment() -> dict:
    installed = {}
    for name in constraints():
        try:
            installed[name] = version(name)
        except PackageNotFoundError:
            installed[name] = None
    return {
        "camera": __version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "architecture": platform.machine(),
        "packages": installed,
    }


def models() -> dict:
    from .cpu import MODEL_BYTES, CpuDetector
    from .edgetpu import runtime
    from .sound import Yamnet
    from .tflite import manifest

    def onnx(adapter, url, size, threads):
        return {
            "adapter": asdict(adapter.manifest),
            "source": url,
            "license": "Apache-2.0",
            "format": "ONNX",
            "bytes": size,
            "runtime": {
                "onnxruntime": constraints()["onnxruntime"],
                "threads": threads,
            },
        }

    result = {
        "ssd_mobilenet_v1_12.onnx": onnx(
            CpuDetector,
            "https://huggingface.co/onnxmodelzoo/ssd_mobilenet_v1_12/"
            "tree/019281f3fcb151a90e491f3b2f0273f9f31bd6be",
            MODEL_BYTES,
            4,
        ),
        "yamnet.onnx": onnx(
            Yamnet,
            "https://huggingface.co/zeropointnine/yamnet-onnx/"
            "tree/ac2ca3bd45d12ec1f19f1144205ea529b4e9dedf",
            16_093_603,
            1,
        ),
    }
    for usb in (False, True):
        spec = runtime(usb)
        name = spec["model"] + ("_edgetpu" if usb else "") + ".tflite"
        result[name] = {
            "adapter": asdict(manifest(usb)),
            "source": "https://github.com/google-coral/test_data/blob/master/" + name,
            "license": "Apache-2.0",
            "format": "Edge TPU TFLite" if usb else "TFLite CPU control",
            "bytes": 7_382_717 if usb else 6_938_269,
            "runtime": spec,
        }
    return result


def inventory() -> dict:
    from .association import ByteTrack, Overlap
    from .ingest import Supervisor
    from .replay import FixtureAdapter
    from .sample_adapter import PaintedParcel

    return {
        "schema_version": 1,
        "camera": __version__,
        "settings_version": 1,
        "notice_version": 1,
        "dependencies": {
            "linux_x86_64_python310": constraints(),
            "image_base": "python:3.11.14-slim-bookworm@sha256:"
            "65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d",
            "image_libraries": ["libgomp1", "libstdc++6"],
            "coral_image_libraries": ["libusb-1.0-0"],
            "usb_library": "libedgetpu1-std 16.0",
        },
        "adapters": {
            cls.__name__: asdict(cls.manifest)
            for cls in (FixtureAdapter, PaintedParcel, Supervisor, ByteTrack, Overlap)
        },
        "models": models(),
    }
