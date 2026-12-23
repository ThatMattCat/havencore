"""Private Linux media volume. Only catalog-generated UUIDs become filenames."""

import errno
import fcntl
import os
import re
import shutil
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
        yield Volume(fd, root)
    finally:
        os.close(fd)


class Volume:
    def __init__(self, fd: int, root: Path):
        self.fd = fd
        self.root = root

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

    @contextmanager
    def private_file(self, name: str, limit: int):
        try:
            fd = os.open(
                name,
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
                or not 0 < info.st_size <= limit
            ):
                raise MissingMedia
            yield f, info.st_size

    def read(self, key: UUID, size: int, digest: bytes) -> bytes:
        with self.private_file(key.hex + ".blob", MAX_FILE) as (f, actual):
            if size != actual:
                raise MissingMedia
            data = f.read(size + 1)
        if len(data) != size or sha256(data).digest() != digest:
            raise MissingMedia
        return data

    def writing(self, key: UUID) -> bool:
        """A recorder leases only its staging directory, never the whole disk."""
        try:
            fd = os.open(
                key.hex + ".pending",
                os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                dir_fd=self.fd,
            )
        except (FileNotFoundError, NotADirectoryError):
            return False
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return False
        except BlockingIOError:
            return True
        finally:
            os.close(fd)

    def _remove_directory(self, name):
        try:
            if stat.S_ISDIR(
                os.stat(name, dir_fd=self.fd, follow_symlinks=False).st_mode
            ):
                shutil.rmtree(self.root / name)
            else:
                os.unlink(name, dir_fd=self.fd)
        except FileNotFoundError:
            pass

    def remove(self, key: UUID):
        for suffix in (".pending", ".event"):
            self._remove_directory(key.hex + suffix)
        for suffix in (".part", ".blob"):
            try:
                os.unlink(key.hex + suffix, dir_fd=self.fd)
            except FileNotFoundError:
                pass
        os.fsync(self.fd)

    def clean_orphans(self, live: set[UUID]) -> int:
        count = 0
        for name in os.listdir(self.fd):
            if re.fullmatch("[0-9a-f]{32}[.](pending|event)", name):
                key = UUID(hex=name[:32])
                if key not in live or (
                    name.endswith(".pending") and not self.writing(key)
                ):
                    self._remove_directory(name)
                    count += 1
            if re.fullmatch("[0-9a-f]{32}[.](part|blob)", name) and (
                name.endswith(".part") or UUID(hex=name[:32]) not in live
            ):
                os.unlink(name, dir_fd=self.fd)
                count += 1
        if count:
            os.fsync(self.fd)
        return count
