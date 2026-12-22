"""Compare the private HTTP projections on either side of a shadow restore."""

import hashlib
import json
import urllib.error
import urllib.request
from pathlib import Path


def request(path, token="read", *, body=None, expected=200):
    secret = (Path("/config") / token).read_text().strip()
    req = urllib.request.Request(
        "http://127.0.0.1:6070/v1/" + path,
        data=body,
        headers={
            "Authorization": "Bearer " + secret,
            "Content-Type": "application/json",
        },
    )
    try:
        response = urllib.request.urlopen(req, timeout=3)
    except urllib.error.HTTPError as error:
        response = error
    with response:
        assert response.status == expected, (path, response.status)
        assert response.headers["Cache-Control"] == "no-store"
        return json.load(response)


if Path("/config/retired").exists():
    request("changes", "retired", expected=401)
request("setup", expected=401)
request("legacy/entry_burst/begin", "mirror", body=b"", expected=404)
health = request("health")
assert health["paused"] == ["demo_entry"] and not health["cameras"]
setup = request("setup", "setup")
(camera,) = setup["cameras"]
assert setup["revision"] == health["revision"] == 6
assert [row["revision"] for row in setup["history"]] == [6, 5, 4, 3, 2, 1]
assert not camera["effective"]["enabled"] and not camera["draft"]["listen"]
assert camera["masks"] == 2 and len(camera["host_masks"]) == 1
assert camera["draft"]["geometry"]["masks"][0]["id"] == "window"
preview = request(
    "setup",
    "setup",
    body=json.dumps(
        {
            "schema_version": 1,
            "camera": "demo_entry",
            "expected": 6,
            "action": "preview",
            "name": "unsafe",
            "restore": 1,
        }
    ).encode(),
)
assert preview["blocked"] and preview["review"] is None

(visit,) = request("visits?camera=demo_entry")["items"]
detail = request("visits/" + visit["visit_id"])
assert detail["state"] == "closed" and len(detail["moves"]) == 2
assert detail["notice"] is None and not detail["clips"] and not detail["face_evidence"]
changes = request("changes")
assert changes["items"] and changes["next"] is None
last = changes["items"][-1]["event_id"]
assert not request("changes?after=" + last)["items"]
# Keep event identifiers and the full history inside the disposable service.
state = [setup["history"], camera, detail, changes]
print(hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest())
