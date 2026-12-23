"""Run only inside the throwaway camera test container. No external inputs."""

import json
import time
import urllib.request
from pathlib import Path
from queue import Queue
from threading import Event

import paho.mqtt.client as mqtt

from haven_camera.legacy import millis
from haven_camera.panorama import scene
from haven_camera.service import SOCKET
from haven_camera.visit_feed import TOPIC, Notice


def request(path, data=None, **headers):
    token = (
        Path("/config/read" if data is None else "/config/mirror").read_text().strip()
    )
    req = urllib.request.Request(
        "http://127.0.0.1:6070/v1/" + path,
        data=data,
        headers={"Authorization": "Bearer " + token, **headers},
    )
    with urllib.request.urlopen(req, timeout=3) as response:
        assert response.headers["Cache-Control"] == "no-store"
        if response.status != 204:
            return json.load(response)


ready, received = Event(), Queue()
client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, transport="unix")
client.on_connect = lambda *_: client.subscribe("#", qos=1)
client.on_subscribe = lambda *_: ready.set()
client.on_message = lambda _, __, message: received.put(message)
client.connect(SOCKET)
client.loop_start()
assert ready.wait(3)
base = "legacy/entry_burst/"
ticket = request(base + "begin", b"")["ticket"]
for i in range(1, 14):
    frame, _ = scene(i, object())
    request(
        base + "frame",
        frame.sample.data,
        **{
            "X-Burst": ticket,
            "X-Sample-Ms": str(millis()),
            "X-Width": "960",
            "X-Height": "320",
        },
    )
    time.sleep(0.22)
request(
    base + "finish",
    b"",
    **{"X-Burst": ticket, "X-Outcome": "no_face", "X-Rejection": "lighting"},
)
message = received.get(timeout=3)
assert message.topic == TOPIC and not message.retain and message.qos == 1
assert not any(m.topic != TOPIC for m in received.queue)
for notice in [message, *received.queue]:
    Notice.model_validate_json(notice.payload)
(visit,) = request("visits?camera=demo_entry")["items"]
assert json.loads(message.payload)["visit_id"] == visit["visit_id"]
detail = request("visits/" + visit["visit_id"])
assert detail["observations"] and not detail["face_evidence"] and not detail["clips"]
assert not {"run_id", "delivery_authorized"}.intersection(detail)
assert all(o["decision"] is None for o in detail["observations"])
facts = [
    (row["label"], fact["zone"], fact["kind"])
    for row in detail["observations"]
    for fact in row["spatial"]
]
fallback = any(Path("/models").glob("*_edgetpu.tflite"))
if not fallback:
    assert facts == [("person", "path", "dwell"), ("person", "path", "stop")]
    assert "paths" not in detail
    page = request(
        f"visits/{detail['visit_id']}/paths?camera=demo_entry&revision={detail['revision']}"
    )
    people = {
        o["member_id"]
        for o in detail["observations"]
        if o["label"] == "person" and o["kind"] == "object"
    }
    assert any(p["member_id"] in people and len(p["points"]) > 1 for p in page["items"])
    print("Measured person path, one dwell and one stop.")
if Path("/config/ha").is_file():
    signals = [o for o in detail["observations"] if o["kind"] == "ha"]
    assert sorted(o["label"] for o in signals) == [
        "animal",
        "contact",
        "doorbell",
        "motion",
        "person",
        "vehicle",
    ]
    assert all(o["source_event_id"] == "001700000000.004500" for o in signals)
    assert any(o["kind"] == "object" for o in detail["observations"])
    print("One visit contains all six HA classes and tracked video.")
health = request("health")
camera = health["cameras"]["demo_entry"]
assert health["mode"] == "shadow" and camera["producer"] == "legacy"
assert not {"run_id", "delivery_authorized"}.intersection(camera)
assert camera["policy_facts"]["recognition"] is False
audio = camera["audio"]
sounds = [o for o in detail["observations"] if o["kind"] == "sound"]
if Path("/models/yamnet.onnx").is_file():
    (alarm,) = sounds
    assert alarm["label"] == "alarm" and alarm["score"] > 0.5
    assert alarm["source"] == "sound/entry_mic" and alarm["box"] is None
    assert alarm["sound_group_id"] and not alarm["timing"]["shared_playback"]
    assert alarm["timing"]["upstream_delay_ms"] is None
    assert detail["sound_context"] == [
        {
            "sound_id": alarm["id"],
            "status": "uncertain",
            "sighting_id": None,
            "offset_ms": None,
        }
    ]
    assert audio["windows"] == 4 and audio["status"] == "ended"
    print("One alarm from four windows. Unknown legacy timing withheld the link.")
else:
    assert not sounds and not detail["sound_context"] and audio["status"] == "off"
assert health["backend"] == "cpu"
if fallback:
    assert (
        health["status"] == "degraded" and health["reason"] == "initialization_failed"
    )
    stream = health["cameras"]["demo_entry"]["stream"]
    assert stream["preferred"] == "coral_usb" and stream["scans"] > 0
    assert stream["rate_limited"] > 0 and stream["gaps"] >= stream["rate_limited"]
    assert health["pool_counts"]["initialization_failed"] >= 2
    print(
        "The shadow supervisor retried USB while reporting reduced-rate CPU coverage."
    )
else:
    assert health["status"] == "ok"
assert health["cameras"]["demo_entry"]["comparison"].get("no_face/person") == 1
print(health["cameras"]["demo_entry"], len(detail["observations"]), "observations")
client.disconnect()
client.loop_stop()
