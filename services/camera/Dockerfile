FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS base

# Only the optional coral target needs this Linux x86-64 interpreter.
FROM base AS coral-build
ADD --checksum=sha256:efef0f804d57e47691320e99f103f202db59f1d947d9164ca2059d6e0d20d8f7 \
    https://github.com/astral-sh/python-build-standalone/releases/download/20250818/cpython-3.9.23%2B20250818-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz /tmp/python.tar.gz
ADD --checksum=sha256:7f17d85e6f21ec861af3f9168043a7ec351b80e08c9f168013ab68e99410aee2 \
    https://github.com/google-coral/libedgetpu/releases/download/release-grouper/edgetpu_runtime_20221024.zip /tmp/runtime.zip
COPY coral-requirements.txt /tmp/
RUN mkdir /opt/coral && tar -xzf /tmp/python.tar.gz --strip-components=1 -C /opt/coral \
    && /opt/coral/bin/python -I -m pip install --disable-pip-version-check --no-cache-dir \
        --require-hashes --only-binary=:all: --no-deps -r /tmp/coral-requirements.txt
# Extract only the standard-clock library and its notice. No host installer.
RUN python - <<'PY'
from pathlib import Path
from zipfile import ZipFile
with ZipFile("/tmp/runtime.zip") as archive:
    root = "edgetpu_runtime/libedgetpu/"
    Path("/opt/coral/libedgetpu.LICENSE").write_bytes(archive.read(root + "LICENSE"))
    Path("/libedgetpu.so.1").write_bytes(archive.read(root + "throttled/k8/libedgetpu.so.1.0"))
PY

FROM base AS camera
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY haven_camera/ haven_camera/
RUN pip install --no-cache-dir '.[api,detection,video,mqtt]' \
    && install -d -m 700 -o 1883 -g 1883 /media
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
USER 1883:1883
ENTRYPOINT ["haven-camera-shadow"]

FROM camera AS coral
USER root
RUN apt-get update && apt-get install -y --no-install-recommends libusb-1.0-0 \
    && rm -rf /var/lib/apt/lists/*
COPY --from=coral-build /opt/coral /opt/coral
COPY --from=coral-build /libedgetpu.so.1 /usr/lib/x86_64-linux-gnu/libedgetpu.so.1
USER 1883:1883
RUN --network=none /opt/coral/bin/python -I -B haven_camera/edgetpu.py --check-runtime

# BuildKit skips both Coral stages by default.
FROM camera AS cpu

# The live worker's Clear detector runs on a GPU and falls back to the CPU.
# CUDA 12 and cuDNN 9 come from wheels. The base image stays slim.
FROM camera AS gpu
USER root
RUN pip uninstall -y onnxruntime \
    && pip install --no-cache-dir 'onnxruntime-gpu[cuda,cudnn]==1.23.2'
USER 1883:1883
