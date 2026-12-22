"""One opt-in RTSP pilot on the same Linux host as the legacy face service."""

import asyncio
import fcntl
import hashlib
import os
import stat
import time
from pathlib import Path
from uuid import uuid4

import psycopg
from pydantic import Field

from .settings import Id, Model
from .settings_store import RevisionConflict


class Approval(Model):
    camera: Id
    entity: str = Field(pattern=r"^camera\.[a-z0-9_]{1,248}$")
    catalog: str = Field(pattern=r"^[0-9a-f]{32}$")
    revision: int = Field(ge=1, le=2**63 - 1)


class Pilot:
    """The face process holds guard.lock. Only one producer can hold capture.lock.

    Keep these local files in place across restarts. Never wait on another
    producer or treat a missing owner as permission to switch back.
    """

    def __init__(self, approval: Approval, directory: Path, erase_token: str):
        self.pin = approval
        self.directory = directory
        self.erase_token = erase_token
        self.run_id = None
        self.capture = None
        self.guard = None
        self.stopping = None

    def _guard(self):
        with (self.directory / "guard.lock").open("rb") as guard:
            try:
                fcntl.flock(guard, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return guard.read(512)
        raise RevisionConflict("face guard unavailable")

    def check_guard(self):
        if self.stopping.is_set() or self._guard() != self.guard:
            raise RevisionConflict("inactive face guard")

    def check(self, camera, revision, run):
        self.check_guard()
        if (
            not self.capture
            or self.capture.closed
            or camera != self.pin.camera
            or revision != self.pin.revision
            or run != self.run_id
            or not os.path.samestat(
                os.fstat(self.capture.fileno()),
                (self.directory / "capture.lock").stat(),
            )
        ):
            raise RevisionConflict("inactive pilot")

    def current(self):
        self.check(self.pin.camera, self.pin.revision, self.run_id)
        if self.leader.execute(
            """SELECT s.active, w.run_id FROM camera_settings_state s
                           JOIN camera_visit_streams w ON w.camera=%s""",
            (self.pin.camera,),
        ).fetchone() != (self.pin.revision, self.run_id):
            raise RevisionConflict("pilot replaced")

    def claim(self, stack, db, settings, stopping):
        if self.run_id is not None:
            raise RevisionConflict("pilot already used")
        self.run_id = uuid4()
        pin = self.pin
        row = db.execute(
            "SELECT active, media_volume FROM camera_settings_state"
        ).fetchone()
        if (
            settings.mode != "production"
            or settings.cameras[0].id != pin.camera
            or row[0] != pin.revision
            or row[1].hex != pin.catalog
        ):
            raise RevisionConflict("pilot approval changed")
        info = self.directory.lstat()
        if (
            not stat.S_ISDIR(info.st_mode)
            or info.st_uid != os.geteuid()
            or stat.S_IMODE(info.st_mode) != 0o700
        ):
            raise ValueError("private guard directory required")
        self.leader = db
        self.stopping = stopping
        self.guard = self._guard()
        digest = hashlib.sha256(self.erase_token.encode()).hexdigest()
        expected = f"{pin.camera} {pin.entity} {pin.catalog} {digest} ".encode()
        if not self.guard.startswith(expected) or len(self.guard) != len(expected) + 32:
            raise RevisionConflict("face guard mismatch")

        # Even a competing catalog copy must not install a permission socket.
        session = stack.enter_context((self.directory / "session.lock").open("a+b"))
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock = stack.enter_context((self.directory / "capture.lock").open("r+b"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.truncate(0)
        if settings.owner == "pilot" and settings.cameras[0].enabled:
            self.capture = lock
            lock.write(self.run_id.hex.encode())
            lock.flush()
            return True

        if settings.owner == "legacy" and settings.cameras[0].enabled:
            lock.close()
        return False

    async def switchback(self, stack):
        """Allow a burst only while this specific legacy revision is current."""

        async def permit(reader, writer):
            try:
                active = await asyncio.to_thread(
                    lambda: self.leader.execute(
                        "SELECT active FROM camera_settings_state"
                    ).fetchone()
                )
                if (
                    not self.stopping.is_set()
                    and active == (self.pin.revision,)
                    and self._guard() == self.guard
                ):
                    writer.write(ticket)
                    await writer.drain()
            except (OSError, RevisionConflict, psycopg.Error):
                # No details from the DB or the private directory on the wire.
                return
            finally:
                writer.close()

        path = self.directory / "legacy.sock"
        path.unlink(missing_ok=True)
        ticket = (
            self.guard.split()[-1]
            + f" {self.run_id.hex} {time.monotonic_ns()}\n".encode()
        )
        server = await asyncio.start_unix_server(permit, path, backlog=4)
        stack.callback(path.unlink, missing_ok=True)
        await stack.enter_async_context(server)
