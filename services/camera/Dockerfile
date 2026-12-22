FROM python:3.11.14-slim-bookworm@sha256:65a93d69fa75478d554f4ad27c85c1e69fa184956261b4301ebaf6dbb0a3543d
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
