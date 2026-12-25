"""Recently deleted: a deleted event is moved aside and removed for good later.

    <media>/trash/events/<id>/    a deleted local event, exactly as it was
    <share>/trash/<id>/           a deleted archived event, exactly as it was
    <media>/trash/<id>.json       its note: when it was deleted, where it lies,
                                  its size and its list row

Deleting is one rename within the same disk (the local one, or the share),
so an event is either where it was or in the trash, never half of each. The
note is written after the rename. A folder found in the trash without a note
(the worker stopped in between) gets one dated now, so it is kept for the
full time and never removed early.

Nothing else in the worker looks into these folders: a trashed event is in no
list, no count, no other event's context and no route but those of the
trash. Its bytes still count toward the storage budgets, and when a budget
is passed the trash is emptied first, oldest delete first.

Share I/O (`*_share`, and `restore`, `purge`, `release` for an event on the
share) must be called through ``Archive.call`` or ``archive.detached``.
"""

import errno
import json
import os
import shutil
import threading
import time
from datetime import datetime
from pathlib import Path

from .archive import EVENT_ID, Unavailable, summary, tree, write_json

LOCAL, SHARE = "local", "share"


class Refused(Exception):
    """The event cannot be moved now. The message says why, in plain words."""


def _iso(at: float) -> str:
    return datetime.fromtimestamp(at).astimezone().isoformat(timespec="seconds")


class Trash:
    def __init__(self, media, events, share=None, hours=24.0, log=print, clock=time.time):
        self.root = Path(media) / "trash"
        self.local = self.root / "events"
        self.events = Path(events)
        self.share = share
        self.hours = max(0.0, float(hours))
        self.log = log
        self.clock = clock
        self.lock = threading.RLock()
        self.notes: dict[str, dict] = {}
        self.local.mkdir(parents=True, exist_ok=True)
        self._load()

    # The notes.

    def _note_path(self, name: str) -> Path:
        return self.root / f"{name}.json"

    def _load(self):
        for path in self.root.glob("*.json"):
            try:
                note = json.loads(path.read_text())
                if EVENT_ID.match(path.stem) and note.get("where") in (LOCAL, SHARE):
                    self.notes[path.stem] = note
            except (OSError, ValueError):
                continue
        # A local folder without a note: deleted, and the worker stopped
        # before the note was written. Kept for the full time from now.
        for entry in os.scandir(self.local):
            if entry.is_dir() and EVENT_ID.match(entry.name) and entry.name not in self.notes:
                self._write(entry.name, LOCAL, self._row_of(Path(entry.path), LOCAL))
                self.log("trash: found without a note, kept from now", entry.name)
        # A note whose local folder is gone: it was removed, or put back.
        for name, note in list(self.notes.items()):
            if note["where"] == LOCAL and not (self.local / name).is_dir():
                self._forget(name)

    def _row_of(self, folder: Path, where: str) -> dict:
        try:
            row = summary(json.loads((folder / "event.json").read_text()), (folder / "play.mp4").is_file())
            row.pop("context", None)
        except (OSError, ValueError, KeyError):
            row = {"id": folder.name, "camera": folder.name[16:]}
        row["stored"] = where
        try:
            row["bytes"] = sum(tree(folder).values())
        except OSError:
            row.setdefault("bytes", 0)
        return row

    def _write(self, name: str, where: str, row: dict, at: float | None = None):
        row = {k: v for k, v in (row or {}).items() if k not in ("context", "available")}
        row.setdefault("id", name)
        row.setdefault("camera", name[16:])
        note = {"id": name, "where": where, "deleted_at": self.clock() if at is None else at,
                "bytes": int(row.get("bytes") or 0), "row": row}
        write_json(self._note_path(name), note)
        with self.lock:
            self.notes[name] = note
        return note

    def _forget(self, name: str):
        self._note_path(name).unlink(missing_ok=True)
        with self.lock:
            self.notes.pop(name, None)

    # Reading.

    def has(self, name: str) -> bool:
        with self.lock:
            return name in self.notes

    def where(self, name: str):
        with self.lock:
            note = self.notes.get(name)
            return note["where"] if note else None

    def names(self, where: str | None = None) -> list:
        """Trashed events, the longest deleted first."""
        with self.lock:
            found = [n for n in self.notes.values() if where is None or n["where"] == where]
            return [n["id"] for n in sorted(found, key=lambda n: (n["deleted_at"], n["id"]))]

    def used(self, where: str | None = None) -> int:
        with self.lock:
            return sum(n["bytes"] for n in self.notes.values() if where is None or n["where"] == where)

    def purge_at(self, note: dict) -> float:
        return note["deleted_at"] + self.hours * 3600

    def shown(self, name: str):
        """One trashed event as a list row with when it was deleted and when it goes."""
        with self.lock:
            note = self.notes.get(name)
            if note is None:
                return None
            return {**note["row"], "stored": note["where"], "bytes": note["bytes"],
                    "deleted_at": _iso(note["deleted_at"]), "purge_at": _iso(self.purge_at(note))}

    def rows(self) -> list:
        """Every trashed event, the last deleted first."""
        return [self.shown(name) for name in reversed(self.names())]

    def due(self, now: float | None = None) -> list:
        """Events whose time in the trash is over, the longest deleted first."""
        now = self.clock() if now is None else now
        with self.lock:
            return [name for name in self.names() if now >= self.purge_at(self.notes[name])]

    def state(self) -> dict:
        gib = lambda n: round(n / 2**30, 3)  # noqa: E731
        with self.lock:
            oldest = min((self.purge_at(n) for n in self.notes.values()), default=None)
            return {
                "hours": self.hours,
                "events": len(self.notes),
                "local_events": sum(1 for n in self.notes.values() if n["where"] == LOCAL),
                "share_events": sum(1 for n in self.notes.values() if n["where"] == SHARE),
                "local_gb": gib(self.used(LOCAL)),
                "share_gb": gib(self.used(SHARE)),
                "next_purge_at": _iso(oldest) if oldest is not None else None,
            }

    # A local event.

    def put_local(self, name: str, row: dict | None = None) -> dict:
        """Move one local event to the trash. One rename: it is here or there."""
        source, target = self.events / name, self.local / name
        if not (source / "event.json").is_file():
            raise FileNotFoundError(name)
        if target.exists():
            raise Refused("An event of this name is already in Recently deleted")
        if row is None or "bytes" not in row:
            row = {**self._row_of(source, LOCAL), **(row or {})}
        try:
            os.rename(source, target)
        except OSError as error:
            if error.errno == errno.EXDEV:
                raise Refused("Recently deleted is on another disk than the events") from None
            raise
        return self._write(name, LOCAL, {**row, "stored": LOCAL})

    def _restore_local(self, name: str):
        source, target = self.local / name, self.events / name
        if source.is_dir():
            if target.exists():
                raise Refused("An event of this name exists again")
            os.rename(source, target)
        self._forget(name)  # also when it was put back already
        if not target.is_dir():
            raise FileNotFoundError(name)

    def _purge_local(self, name: str) -> int:
        note = self.notes.get(name) or {}
        path = self.local / name
        if path.exists():
            shutil.rmtree(path)
        self._forget(name)
        return int(note.get("bytes") or 0)

    # An archived event. Share I/O: call through Archive.call or detached.

    def _share_trash(self) -> Path:
        share = self.share
        if share is None or not share.mounted():
            raise Unavailable("not mounted")
        return share.root / "trash"

    def _checked(self, folder: Path) -> Path:
        """The share's trash folder, made if need be, and really on the share."""
        try:
            os.mkdir(folder)  # never with parents: see Archive.store
        except FileExistsError:
            pass
        if not self.share.on_share(folder):
            try:
                os.rmdir(folder)
            except OSError:
                pass
            raise Unavailable("not mounted")
        return folder

    def put_share(self, name: str) -> dict:
        """Move one archived event to the share's trash, then take its row off the list."""
        share = self.share
        folder = self._checked(self._share_trash())
        source, target = share.events / name, folder / name
        if not source.is_dir() or not share.on_share(source):
            raise FileNotFoundError(name)
        if target.exists():
            raise Refused("An event of this name is already in Recently deleted")
        try:
            row = share.row(name)
        except (OSError, ValueError):
            row = {"id": name, "camera": name[16:], "bytes": share.sizes.get(name, 0)}
        os.rename(source, target)
        note = self._write(name, SHARE, {**row, "stored": SHARE})
        share.forget(name)
        return note

    def _restore_share(self, name: str):
        share = self.share
        folder = self._share_trash()
        source, target = folder / name, share.events / name
        if source.is_dir():
            if target.exists():
                raise Refused("An event of this name exists again")
            if not share.on_share(source):
                raise Unavailable("not mounted")
            os.rename(source, target)
        elif not target.is_dir():  # neither here nor there
            self._forget(name)
            raise FileNotFoundError(name)
        try:
            share.refresh(name)
        except (OSError, ValueError, KeyError):
            share.keep(name, {**self.notes[name]["row"], "stored": SHARE})
        self._forget(name)

    def _purge_share(self, name: str) -> int:
        note = self.notes.get(name) or {}
        folder = self._share_trash()
        path = folder / name
        if path.exists():
            if not self.share.on_share(path):
                raise Unavailable("not mounted")
            shutil.rmtree(path)
        self._forget(name)
        return int(note.get("bytes") or 0)

    def reconcile_share(self):
        """Match the notes of archived events to the share's trash folder."""
        folder = self._share_trash()
        found = set()
        if folder.is_dir() and self.share.on_share(folder):
            for entry in os.scandir(folder):
                if entry.is_dir() and EVENT_ID.match(entry.name):
                    found.add(entry.name)
        for name in found - set(self.names(SHARE)):
            # Moved, and the worker stopped or the share hung before the note.
            self._write(name, SHARE, self._row_of(folder / name, SHARE))
            self.share.forget(name)
            self.log("trash: found on the share without a note, kept from now", name)
        if not self.share.mounted():
            raise Unavailable("not mounted")
        for name in set(self.names(SHARE)) - found:
            self._forget(name)

    # Either kind.

    def restore(self, name: str):
        """Put one event back where it was."""
        where = self.where(name)
        if where is None:
            raise FileNotFoundError(name)
        if where == LOCAL:
            self._restore_local(name)
        else:
            self._restore_share(name)

    def purge(self, name: str) -> int:
        """Remove one trashed event for good. Returns the bytes freed."""
        where = self.where(name)
        if where is None:
            return 0
        freed = self._purge_local(name) if where == LOCAL else self._purge_share(name)
        self.log("removed for good", name, f"{freed / 2**20:.1f} MiB")
        return freed

    def release(self, where: str, wanted: int) -> int:
        """Empty the trash of one disk until `wanted` bytes are free, oldest delete first."""
        freed = 0
        for name in self.names(where):
            if freed >= wanted:
                break
            freed += self.purge(name)
        return freed
