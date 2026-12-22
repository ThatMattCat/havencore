#!/usr/bin/env bash
# Use cached images and a private loopback shared only by these two containers.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
pg=$(docker run --pull never --rm -d --network none --tmpfs /var/lib/postgresql/data \
    -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=face_test postgres:15-alpine)
trap 'docker stop "$pg" >/dev/null' EXIT
for attempt in {1..30}; do
    docker exec "$pg" pg_isready -q -h 127.0.0.1 -U postgres -d face_test && break
    if (( attempt == 30 )); then
        echo "Test PostgreSQL failed to start" >&2
        exit 1
    fi
    sleep 1
done

docker run --pull never --rm --network "container:$pg" \
    -v "$here/app:/services/face-recognition/app:ro" \
    -v "$here/../camera/haven_camera:/services/camera/haven_camera:ro" \
    -e PYTHONPATH=/services/camera \
    -v "$here/../postgres/init.sql:/services/postgres/init.sql:ro" \
    -w /services/face-recognition/app \
    -e FACE_TEST_DSN=postgresql://postgres@127.0.0.1/face_test \
    -e NO_ALBUMENTATIONS_UPDATE=1 \
    face-recognition:latest -B -m pytest -p no:cacheprovider -q tests "$@"
