#!/usr/bin/env bash
# Run only the generated pilot and a disposable gallery. No Compose or host ports.
set -euo pipefail
: "${HAVEN_CAMERA_TEST_MODEL:?Set the path to the pinned CPU SSD model}"
HAVEN_CAMERA_TEST_MODEL=$(realpath -e "$HAVEN_CAMERA_TEST_MODEL")
cd "$(dirname "$0")"
work=$(mktemp -d)
socket="$work/postgres"
mkdir "$socket"
pg=$(docker run --pull never --rm -d --network none --tmpfs /var/lib/postgresql/data \
    -v "$socket:/var/run/postgresql" -e POSTGRES_HOST_AUTH_METHOD=trust \
    -e POSTGRES_DB=cam_test postgres:15-alpine)
trap 'docker stop "$pg" >/dev/null; rmdir "$socket" "$work"' EXIT
for attempt in {1..30}; do
    docker exec "$pg" pg_isready -q -h 127.0.0.1 -U postgres -d cam_test && break
    if (( attempt == 30 )); then
        echo "Disposable PostgreSQL failed to start" >&2
        exit 1
    fi
    sleep 1
done
export HAVEN_CAMERA_TEST_DSN="host=$socket dbname=cam_test user=postgres"
export HAVEN_CAMERA_TEST_LOOPBACK=1
PYTHONPATH="$PWD" python -B tests/face_pilot_smoke.py -v "$@"
