#!/usr/bin/env bash
# Exercise the built image without joining Compose or using any household input.
set -euo pipefail
cd "$(dirname "$0")"
image=${1:-havencore-camera:0.35.14}
previous=${HAVEN_CAMERA_TEST_PREVIOUS_IMAGE:-}
if [[ -n $previous ]]; then
    : "${HAVEN_CAMERA_TEST_AGENT_IMAGE:?rollback needs the agent setup and visit checks}"
    previous=$(docker image inspect --format '{{.Id}}' "$previous")
    image=$(docker image inspect --format '{{.Id}}' "$image")
    if [[ $previous == "$image" ]]; then echo "Expected two different images" >&2; exit 1; fi
fi
model=${HAVEN_CAMERA_TEST_MODEL:?set the absolute path to the pinned ONNX model}
test -f "$model"
work=$(mktemp -d)
camera= broker= pg= mqtt_socket= db_socket= media= publisher= bridge=
cleanup_shadow_test() {
    set +e
    if [[ -n $camera ]]; then docker stop "$camera" >/dev/null; fi
    if [[ -n $publisher ]]; then docker stop "$publisher" >/dev/null; fi
    if [[ -n $bridge ]]; then docker network rm "$bridge" >/dev/null; fi
    if [[ -d $work/streams ]]; then
        rm -f "$work/streams/"{low_feed,high_feed}
        rmdir "$work/streams"
    fi
    if [[ -n $broker ]]; then docker stop "$broker" >/dev/null; fi
    if [[ -n $pg ]]; then docker stop "$pg" >/dev/null; fi
    if [[ -n ${mqtt_socket:-} ]]; then docker volume rm "$mqtt_socket" >/dev/null; fi
    if [[ -n ${db_socket:-} ]]; then docker volume rm "$db_socket" >/dev/null; fi
    if [[ -n $media ]]; then docker volume rm "$media" >/dev/null; fi
    rm -f "$work/config/"{settings.yaml,inventory.yaml,read,retired,mirror,ha,edit,setup}
    rm -f "$work/entry_mic.audio.mkv"
    rmdir "$work/config" "$work"
}
trap cleanup_shadow_test EXIT
mkdir "$work/config"
draft=shadow
inventory=shadow-inventory
tokens=(read mirror)
if [[ -n ${HAVEN_CAMERA_TEST_AGENT_IMAGE:-} ]]; then
    draft=shadow-ha
    tokens+=(ha edit setup)
fi
if [[ ${HAVEN_CAMERA_TEST_RTSP:-} == 1 ]]; then
    : "${HAVEN_CAMERA_TEST_AGENT_IMAGE:?RTSP needs the agent setup and health checks}"
    if [[ -n $previous || -n ${HAVEN_CAMERA_TEST_YAMNET:-} ]]; then
        echo "Run RTSP separately from rollback and sound" >&2
        exit 1
    fi
    draft=shadow-rtsp
    inventory=rtsp-inventory
fi
cp "fixtures/$draft.yaml" "$work/config/settings.yaml"
cp "fixtures/$inventory.yaml" "$work/config/inventory.yaml"
coral=()
if [[ -n ${HAVEN_CAMERA_TEST_CORAL:-} ]]; then
    if [[ $draft != shadow || -n ${HAVEN_CAMERA_TEST_YAMNET:-} ]]; then
        echo "Run Coral separately from agent, RTSP, rollback and sound checks" >&2
        exit 1
    fi
    pair=ssd_mobilenet_v1_coco_quant_postprocess
    test -f "$HAVEN_CAMERA_TEST_CORAL/$pair.tflite"
    test -f "$HAVEN_CAMERA_TEST_CORAL/${pair}_edgetpu.tflite"
    coral=(-v "$HAVEN_CAMERA_TEST_CORAL/${pair}_edgetpu.tflite:/models/${pair}_edgetpu.tflite:ro")
    docker run --pull never --rm -i --network none --read-only --cap-drop ALL \
        --security-opt no-new-privileges --tmpfs /tmp:mode=1777,size=64m \
        -v "$model:/models/ssd_mobilenet_v1_12.onnx:ro" "${coral[@]}" \
        -v "$HAVEN_CAMERA_TEST_CORAL/$pair.tflite:/models/$pair.tflite:ro" \
        -v "$PWD/tests/synthetic_coral.py:/synthetic_coral.py:ro" \
        --entrypoint python "$image" - < tests/coral_smoke.py
    sed -i 's/preferred: cpu/preferred: coral_usb, motion: false/' "$work/config/settings.yaml"
fi
cat >> "$work/config/settings.yaml" <<'YAML'
    zones:
      - id: path
        polygon: [[0.40, 0.60], [0.65, 0.60], [0.65, 1], [0.40, 1]]
    spatial: {dwell_s: 1, stop_s: 1, max_gap_ms: 1600}
YAML
audio=()
if [[ -n ${HAVEN_CAMERA_TEST_YAMNET:-} ]]; then
    test -f "$HAVEN_CAMERA_TEST_YAMNET"
    printf '    audio: {enabled: true, microphone: entry_mic, classes: [alarm]}\n' >> "$work/config/settings.yaml"
    printf '    microphone: entry_mic\n    sounds: [alarm]\n' >> "$work/config/inventory.yaml"
    docker run --pull never --rm -i --network none --read-only --entrypoint python "$image" - \
        < tests/synthetic_sound.py > "$work/entry_mic.audio.mkv"
    chmod 444 "$work/entry_mic.audio.mkv"
    audio=(-v "$HAVEN_CAMERA_TEST_YAMNET:/models/yamnet.onnx:ro"
           -v "$work/entry_mic.audio.mkv:/fixtures/entry_mic.audio.mkv:ro")
fi
for name in "${tokens[@]}"; do
    python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$work/config/$name"
done
chmod 755 "$work/config"
chmod 444 "$work/config/"*
isolated=(--pull never --rm -d --network none)
db_socket=$(docker volume create)
mqtt_socket=$(docker volume create)
pg=$(docker run "${isolated[@]}" --tmpfs /var/lib/postgresql/data \
    -e POSTGRES_HOST_AUTH_METHOD=trust -e POSTGRES_DB=camera_shadow \
    -v "$db_socket:/var/run/postgresql" \
    -v "$PWD/shadow-db.sql:/docker-entrypoint-initdb.d/shadow.sql:ro" \
    -v "$PWD/shadow-hba.conf:/shadow-hba.conf:ro" \
    postgres@sha256:fceb6f86328c36f2438fae3b851b0cc57c4a7e69a58c866d9ce24281f2cf0c9c \
    postgres -c listen_addresses= -c hba_file=/shadow-hba.conf)
broker=$(docker run "${isolated[@]}" -v "$mqtt_socket:/mosquitto/data" \
    -v "$PWD/shadow-broker.conf:/mosquitto/config/mosquitto.conf:ro" \
    eclipse-mosquitto@sha256:9cfdd46ad59f3e3e5f592f6baf57ab23e1ad00605509d0f5c1e9b179c5314d87)
for attempt in {1..30}; do
    if docker exec "$pg" psql -U camera_shadow -d camera_shadow -c 'SELECT 1' >/dev/null 2>&1; then
        break
    fi
    if (( attempt == 30 )); then exit 1; fi
    sleep 1
done
previous_python() {
    docker run --pull never --rm -i --network none --read-only --entrypoint python \
        -e 'HAVEN_CAMERA_SETTINGS_DSN=host=/run/shadow-db dbname=camera_shadow user=camera_shadow' \
        -v "$work/config:/config:ro" -v "$db_socket:/run/shadow-db:ro" \
        "$previous" "$@"
}
previous_settings() {
    previous_python -m haven_camera.settings_cli "$@" </dev/null
}
if [[ -n $previous ]]; then
    replay_fixture() {
        docker run --pull never --rm --network none --read-only --entrypoint python \
            -v "$PWD/fixtures/smoke.json:/smoke.json:ro" "$1" -m haven_camera.replay /smoke.json
    }
    baseline=$(replay_fixture "$previous")
    candidate=$(replay_fixture "$image")
    if [[ $baseline != "$candidate" ]]; then echo "Replay changed" >&2; exit 1; fi
    previous_settings init
    previous_settings import /config/settings.yaml --inventory /config/inventory.yaml \
        --name baseline --expected-revision 0
    checkpoint=$(previous_settings mark-good --expected-revision 1)
    # Migrate offline, then repeat the migration before any worker can write.
    # Both passes must preserve the active revision and known-good checkpoint.
    for attempt in 1 2; do
        migrated=$(docker run --pull never --rm --network none --read-only \
            -e 'HAVEN_CAMERA_SETTINGS_DSN=host=/run/shadow-db dbname=camera_shadow user=camera_shadow' \
            -v "$db_socket:/run/shadow-db:ro" --entrypoint haven-camera-settings "$image" init)
        if [[ $migrated != "$checkpoint" ]]; then
            echo "Migration $attempt changed the checkpoint" >&2
            exit 1
        fi
    done
fi

media=$(docker volume create)
start_shadow() {
    camera=$(docker run "${isolated[@]}" --read-only --cap-drop ALL --security-opt no-new-privileges \
        --tmpfs /tmp:mode=1777,size=64m -v "$media:/media" \
        -v "$work/config:/config:ro" -v "$model:/models/ssd_mobilenet_v1_12.onnx:ro" \
        "${audio[@]}" "${coral[@]}" \
        -v "$mqtt_socket:/run/shadow-mqtt:ro" -v "$db_socket:/run/shadow-db:ro" "$1")
    for attempt in {1..10}; do
        if docker exec "$camera" haven-camera-shadow health 2>/dev/null; then return; fi
        sleep 1
    done
    echo "shadow not ready" >&2
    exit 1
}
check_agent_visits() {
    docker run --pull never --rm -i --network "container:$camera" \
        -v "$PWD/../agent/selene_agent:/app/selene_agent:ro" \
        -v "$work/config/read:/run/camera-visits/read:ro" \
        -v "$work/config/setup:/run/camera-setup/setup:ro" \
        -v "$work/config/edit:/run/camera-visits/edit:ro" \
        -w /app "$HAVEN_CAMERA_TEST_AGENT_IMAGE" python -B - "$@" < tests/visits_smoke.py
}

if [[ $draft == shadow-rtsp ]]; then
    bridge=$(docker network create --internal "camera-test-${work##*/}")
    [[ $(docker network inspect -f '{{.Internal}}' "$bridge") == true ]]
    publisher=$(docker run --pull never --rm -d --network "$bridge" --read-only --cap-drop ALL \
        -v "$PWD/tests/test_rtsp.py:/synthetic/test_rtsp.py:ro" -w /synthetic \
        --entrypoint python "$image" -c 'from test_rtsp import serve_pair; serve_pair()')
    ip=$(docker inspect -f '{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}' "$publisher")
    test -n "$ip"
    mkdir "$work/streams"
    printf 'rtsp://test:never_echo@%s:8554/generated\n' "$ip" > "$work/streams/low_feed"
    printf 'rtsp://test:never_echo@%s:8555/generated\n' "$ip" > "$work/streams/high_feed"
    chmod 755 "$work/streams"
    chmod 444 "$work/streams/"*
    isolated=(--pull never --rm -d --network "$bridge" -v "$work/streams:/run/camera-streams:ro")
    start_shadow "$image"
    check_agent_visits rtsp
    if docker logs "$camera" 2>&1 | grep -E 'never_echo|rtsp://|low_feed|high_feed' >/dev/null; then
        echo "Unexpected stream details in logs" >&2
        exit 1
    fi
    exit 0
fi

start_shadow "$image"
if [[ $draft == shadow-ha ]]; then
    # Share only the disposable camera's loopback. No other service tokens.
    docker run --pull never --rm -i --network "container:$camera" \
        -v "$PWD/../agent/selene_agent:/app/selene_agent:ro" \
        -v "$work/config/ha:/run/camera-ha/ha:ro" \
        -v "$PWD/fixtures/ha-bindings.json:/run/camera-ha/bindings.json:ro" \
        -w /app "$HAVEN_CAMERA_TEST_AGENT_IMAGE" python -B - < tests/ha_smoke.py
fi
docker exec -i "$camera" python - < tests/shadow_smoke.py
if [[ -n ${HAVEN_CAMERA_TEST_AGENT_IMAGE:-} ]]; then
    check_agent_visits
fi
if [[ -n $previous ]]; then
    before=$(docker exec -i "$camera" python - < tests/rollback_smoke.py)
    # A paused worker still owns the supervisor lease. The previous release
    # must fail at the lease, before starting readers or changing the schema.
    previous_python - <<'PY'
from haven_camera.service import CONFIG, DSN
from haven_camera.settings import Inventory, Settings
from haven_camera.settings_io import load
from haven_camera.shadow import claim, connect

with connect(DSN, readonly=True) as db:
    try:
        claim(db, load(Settings, CONFIG / "settings.yaml"),
              load(Inventory, CONFIG / "inventory.yaml"), managed=True)
    except RuntimeError as error:
        if str(error) != "shadow supervisor already running":
            raise
    else:
        raise SystemExit("Previous worker claimed a concurrent lease")
PY
    docker stop "$camera" >/dev/null
    camera=
    # Restore the newest committed state into an empty database. Retain the
    # original until teardown. Never roll settings back by restoring old data.
    docker exec -u postgres "$pg" createdb -T template0 recovered
    docker exec -u postgres "$pg" pg_dump -Fc camera_shadow |
        docker exec -iu postgres "$pg" pg_restore --exit-on-error -d recovered
    docker exec -iu postgres "$pg" psql -v ON_ERROR_STOP=1 -d postgres <<'SQL'
ALTER DATABASE camera_shadow RENAME TO original;
ALTER DATABASE recovered RENAME TO camera_shadow;
SQL
    mv "$work/config/read" "$work/config/retired"
    python3 -c 'import secrets; print(secrets.token_urlsafe(32))' > "$work/config/read"
    chmod 444 "$work/config/read"
    # The old checkpoint would undo a pause and remove a mask.
    status=0
    reason=$(previous_settings restore --inventory /config/inventory.yaml --expected-revision 6 2>&1) || status=$?
    if [[ $status != 2 || $reason != *"restore requires explicit review"* ]]; then
        echo "Expected unsafe restore to be refused" >&2
        exit 1
    fi
    start_shadow "$previous"
    after=$(docker exec -i "$camera" python - < tests/rollback_smoke.py)
    if [[ $before != "$after" ]]; then echo "Rollback changed history or settings" >&2; exit 1; fi
    check_agent_visits recovered
    echo "Previous worker read restored history and kept the pause, masks and credential rotation."
fi
