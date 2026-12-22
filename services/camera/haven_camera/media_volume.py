"""Private Linux media volume. Only catalog-generated UUIDs become filenames."""

import errno
import fcntl
import os
import re
import stat
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from uuid import UUID

from .encoding import MAX_FILE


class StoragePressure(Exception):
    """A warning for the worker. Skip optional storage and continue capture."""


class MissingMedia(Exception):
    """The expected bytes are missing or untrusted."""


@contextmanager
def locked_volume(root: Path, *, shared: bool = False):
    # The directory lock spans catalog commits, including marking unavailable
    # before unlink. Every process serving this volume uses the same lock.
    fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        info = os.fstat(fd)
        if info.st_uid != os.geteuid() or info.st_mode & 0o077:
            raise PermissionError("expected a private media directory")
        fcntl.flock(fd, fcntl.LOCK_SH if shared else fcntl.LOCK_EX)
        yield Volume(fd)
    finally:
        os.close(fd)


class Volume:
    def __init__(self, fd: int):
        self.fd = fd

    def check_space(self, sizes: list[int], reserve: int):
        fs = os.fstatvfs(self.fd)
        block = fs.f_frsize
        # Charge whole blocks plus directory growth. Recheck after fsync.
        needed = sum(((n + block - 1) // block + 1) * block for n in sizes)
        if fs.f_bavail * block - needed <= reserve:
            raise StoragePressure("free space reserve")

    def write(self, key: UUID, data: bytes):
        temp = key.hex + ".part"
        fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=self.fd)
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(fd)
        os.replace(temp, key.hex + ".blob", src_dir_fd=self.fd, dst_dir_fd=self.fd)
        os.fsync(self.fd)

    def read(self, key: UUID, size: int, digest: bytes) -> bytes:
        try:
            fd = os.open(
                key.hex + ".blob",
                os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW,
                dir_fd=self.fd,
            )
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOENT):
                raise MissingMedia from None
            raise
        with os.fdopen(fd, "rb") as f:
            info = os.fstat(fd)
            if (
                not stat.S_ISREG(info.st_mode)
                or info.st_nlink != 1
                or info.st_uid != os.geteuid()
                or info.st_mode & 0o077
                or info.st_size != size
                or not 0 < size <= MAX_FILE
            ):
                raise MissingMedia
            data = f.read(size + 1)
        if len(data) != size or sha256(data).digest() != digest:
            raise MissingMedia
        return data

    def remove(self, key: UUID):
        for suffix in (".part", ".blob"):
            try:
                os.unlink(key.hex + suffix, dir_fd=self.fd)
            except FileNotFoundError:
                pass
        os.fsync(self.fd)

    def clean_orphans(self, live: set[UUID]) -> int:
        count = 0
        for name in os.listdir(self.fd):
            if re.fullmatch("[0-9a-f]{32}[.](part|blob)", name) and (
                name.endswith(".part") or UUID(hex=name[:32]) not in live
            ):
                os.unlink(name, dir_fd=self.fd)
                count += 1
        if count:
            os.fsync(self.fd)
        return count
