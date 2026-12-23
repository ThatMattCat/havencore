#!/usr/bin/env bash
# Run only the generated pilot and a disposable gallery. No Compose or host ports.
set -euo pipefail
if [[ ${1:-} != --panorama ]]; then
    : "${HAVEN_CAMERA_TEST_MODEL:?Set the path to the pinned CPU SSD model}"
    export HAVEN_CAMERA_TEST_MODEL
    HAVEN_CAMERA_TEST_MODEL=$(realpath -e "$HAVEN_CAMERA_TEST_MODEL")
fi
if [[ ${1:-} == --connected || ${1:-} == --connected-replay ]]; then
    : "${HAVEN_CAMERA_TEST_AGENT_IMAGE:?Set a cached agent image with PyAV}"
fi
if [[ ${1:-} == --connected ]]; then
    : "${HAVEN_CAMERA_TEST_YAMNET:?Set the path to the pinned YAMNet model}"
    HAVEN_CAMERA_TEST_YAMNET=$(realpath -e "$HAVEN_CAMERA_TEST_YAMNET")
    export HAVEN_CAMERA_TEST_YAMNET
fi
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
if [[ ${1:-} == --connected-replay ]]; then
    shift
    PYTHONPATH="$PWD" python -B tests/connected_replay_smoke.py -v "$@"
    exit
fi
if [[ ${1:-} == --two-pass ]]; then
    shift
    HAVEN_CAMERA_TEST_PG="$pg" PYTHONPATH="$PWD" python -B tests/two_pass_smoke.py -v "$@"
    exit
fi
if [[ ${1:-} == --visit-replay ]]; then
    shift
    PYTHONPATH="$PWD" python -B tests/visit_faces_smoke.py -v "$@"
    exit
fi
if [[ ${1:-} == --panorama ]]; then
    shift
    PYTHONPATH="$PWD" python -B tests/panorama_pilot_smoke.py -v "$@"
    exit
fi
export HAVEN_CAMERA_TEST_LOOPBACK=1
if [[ ${1:-} == --connected ]]; then
    PYTHONPATH="$PWD:$PWD/tests" python -B -m unittest -v \
        face_pilot_smoke.ConnectedPilot.test_history_only_walk_and_switchback \
        test_rtsp_visit.VisitTests.test_walk \
        test_pilot_sound.PilotSoundTests.test_offscreen_knock \
        connected_smoke.Rehearsal
    exit
fi
PYTHONPATH="$PWD" python -B tests/face_pilot_smoke.py -v "$@"
