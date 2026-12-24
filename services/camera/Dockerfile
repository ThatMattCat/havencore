FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d AS camera
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml ./
COPY haven_camera/ haven_camera/
RUN pip install --no-cache-dir '.[api,detection,video]' \
    && install -d -m 700 -o 1883 -g 1883 /media
ENV PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
USER 1883:1883
ENTRYPOINT ["python", "-m", "haven_camera.live"]

# The live worker's Clear detector runs on a GPU and falls back to the CPU.
# CUDA 12 and cuDNN 9 come from wheels. The base image stays slim.
FROM camera AS gpu
USER root
RUN pip uninstall -y onnxruntime \
    && pip install --no-cache-dir 'onnxruntime-gpu[cuda,cudnn]==1.23.2'
USER 1883:1883
