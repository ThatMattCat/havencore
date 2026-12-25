"""One request against the worker's API in the test's own process: no server, no client library."""

import json


async def call(app, method, path, query="", body=None, headers=()):
    """Returns (status, headers, parsed JSON or bytes)."""
    sent = []
    data = b"" if body is None else json.dumps(body).encode()
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": method, "scheme": "http",
        "path": path, "raw_path": path.encode(), "query_string": query.encode(), "root_path": "",
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers]
        + ([(b"content-type", b"application/json"), (b"content-length", str(len(data)).encode())] if data else []),
        "server": ("test", 80), "client": ("test", 1),
    }

    async def receive():
        return {"type": "http.request", "body": data, "more_body": False}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    found = {k.decode(): v.decode() for m in sent if m["type"] == "http.response.start" for k, v in m["headers"]}
    raw = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body")
    if found.get("content-type", "").startswith("application/json"):
        return status, found, json.loads(raw)
    return status, found, raw
