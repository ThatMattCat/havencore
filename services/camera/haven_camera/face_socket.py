"""Private matcher v1. One bounded request per local connection, no retries."""

import asyncio
import json
import os
import stat
from pathlib import Path
from uuid import UUID, uuid4

from .face_views import Head, MatchReply
from .settings import Version


class _Response(MatchReply):
    schema_version: Version
    request_id: UUID


class SocketMatcher:
    interface_version = 1

    def __init__(self, directory: Path, *, pilot=None):
        self.pilot = pilot
        self.path = directory / "matcher.sock"

    def healthy(self) -> bool:
        try:
            parent = self.path.parent.lstat()
            endpoint = self.path.lstat()
        except OSError:
            return False
        return (
            parent.st_uid == endpoint.st_uid == os.geteuid()
            and stat.S_ISDIR(parent.st_mode)
            and stat.S_IMODE(parent.st_mode) == 0o700
            and stat.S_ISSOCK(endpoint.st_mode)
            and stat.S_IMODE(endpoint.st_mode) == 0o600
        )

    async def match(self, camera: str, views: tuple[Head, ...]) -> MatchReply:
        if not self.healthy():
            raise ConnectionError("private matcher unavailable")
        request_id = uuid4()
        header = {
            "schema_version": 1,
            "request_id": str(request_id),
            "camera": camera,
            "views": [
                {"width": v.width, "height": v.height, "owner": v.owner} for v in views
            ],
        }
        if self.pilot:
            if self.pilot.pin.camera != camera:
                raise ValueError("wrong pilot camera")
            await asyncio.to_thread(self.pilot.current)
            header["run_id"] = str(self.pilot.run_id)
        reader, writer = await asyncio.open_unix_connection(self.path, limit=2048)
        try:
            writer.write(json.dumps(header).encode() + b"\n")
            for view in views:
                writer.write(view.rgb)
                await writer.drain()
            writer.write_eof()
            data = await reader.readline()
            if data == b"busy\n":
                raise BlockingIOError
            reply = _Response.model_validate_json(data)
            if reply.request_id != request_id or not data.endswith(b"\n"):
                raise ValueError("unbound matcher response")
            reply.result.validate_for(views)
            return reply
        finally:
            # Do not flush queued pixels after cancellation.
            writer.transport.abort()
