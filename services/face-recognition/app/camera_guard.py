"""Private single-host interlock for one opted-in visit camera."""

import asyncio
import fcntl
import hashlib
import os
import re
import stat
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from time import monotonic_ns
from uuid import uuid4

import visit_erasure

_active = None


class Inactive(Exception):
    """There is no current legacy grant for this trigger."""


class Guard:
    def __init__(self, directory, camera, entity):
        self.directory = directory
        self.camera = camera
        self.entity = entity
        self.instance = uuid4().hex.encode()

    async def ticket(self, arrived):
        async def read():
            reader, writer = await asyncio.open_unix_connection(
                self.directory / "legacy.sock", limit=128
            )
            try:
                return await reader.readline()
            finally:
                writer.close()

        try:
            instance, run, started = (await asyncio.wait_for(read(), 1)).split()
            if instance == self.instance and int(started) <= arrived:
                return run
        except (ValueError, OSError):
            pass
        raise Inactive

    def matching(self, camera, run):
        if camera != self.camera or not run:
            return False
        with (self.directory / "capture.lock").open("rb") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                return lock.read(64) == run.hex.encode()
        return False


@contextmanager
def serve(directory=Path("/run/haven-face"), *, enabled=True):
    """Arm before MQTT or the HTTP application can receive triggers."""
    global _active
    raw = os.getenv("FACE_REC_PILOT")
    path = directory / "guard.lock"
    if raw is None:
        if path.exists():
            raise RuntimeError("missing camera interlock configuration")
        yield
        return
    info = directory.lstat()
    match = re.fullmatch(
        r"([a-z][a-z0-9_]{0,47}) (camera\.[a-z0-9_]{1,248}) ([0-9a-f]{32})", raw
    )
    if (
        not enabled
        or not match
        or not stat.S_ISDIR(info.st_mode)
        or info.st_uid != os.geteuid()
        or stat.S_IMODE(info.st_mode) != 0o700
    ):
        raise ValueError("invalid camera interlock")
    camera, entity, catalog = match.groups()
    gate = Guard(directory, camera, entity)
    digest = hashlib.sha256(visit_erasure.token().encode()).hexdigest()
    with path.open("a+b") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        prior = lock.read(512)
        if prior and not prior.startswith(f"{camera} {entity} {catalog} ".encode()):
            raise ValueError("cannot reassign an armed camera directory")
        (directory / "capture.lock").touch(mode=0o600, exist_ok=True)
        lock.truncate(0)
        lock.write(f"{camera} {entity} {catalog} {digest} ".encode() + gate.instance)
        lock.flush()
        _active = gate
        try:
            yield
        finally:
            _active = None


def check_profiles(profiles):
    if _active and profiles != {_active.camera: _active.entity}:
        raise ValueError("matcher must use the guarded camera")


def check_match(camera, run):
    if _active:
        if not _active.matching(camera, run):
            raise Inactive
    elif run is not None:
        raise Inactive


@asynccontextmanager
async def trigger(camera, arrived=None, retained=False):
    gate = _active
    if not gate:
        yield None
        return
    # Do not pass alternate paths, query strings or escaped aliases to HA.
    if not re.fullmatch(r"camera\.[a-z0-9_]{1,248}", camera):
        raise Inactive
    if camera != gate.entity:
        yield None
        return
    if retained:
        raise Inactive
    if arrived is None:
        arrived = monotonic_ns()
    try:
        lock = (gate.directory / "capture.lock").open("r+b")
    except OSError:
        raise Inactive from None
    with lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            lock.truncate(0)
        except OSError:
            raise Inactive from None
        run = await gate.ticket(arrived)

        async def recheck():
            if run != await gate.ticket(arrived):
                raise Inactive

        yield recheck
