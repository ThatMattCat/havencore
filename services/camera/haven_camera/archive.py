"""Finished events on a network share.

Recording and analysis stay on the local disk. An event that has reached a
final state is copied to the share under a temporary name, checked, renamed
into place and only then deleted locally:

    <share>/events/<id>/            the same files as a local event
    <share>/events/.tmp-<id>/       a copy in progress
    <media>/archived/<id>.json      local list row for an archived event

The local rows let the event list answer without touching the share. Every
call that does touch it runs in its own thread, checks first that the path
is a mount point and gives up after a timeout, so a hung or missing share
only pauses archiving and makes archived events unavailable.
"""

import asyncio
import json
import os
import re
import shutil
import threading
import time
from pathlib import Path

from . import context, corrections, subjects, thumbs, verdict, zones

FINAL = ("analysed", "fluent_only", "analysis_failed", "empty")
# What a row says, as a number: rows written with an older one are rebuilt
# from the event on the share the next time the share is looked through.
ROW = 2
EVENT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[a-z0-9_]{1,48}$")
TEMP = ".tmp-"
MAX_CALLS = 32


class Unavailable(Exception):
    """The share is not mounted, not answering or busy."""


def summary(data: dict, has_video: bool) -> dict:
    """The /events row for one event.json."""
    full = data
    data = dict(data)
    # What other events need to know about this one: see ``context``. It
    # lets a neighbour be linked and judged without opening this report.
    data["context"] = context.brief(data)
    data.pop("fluent", None)
    data.pop("clear", None)
    analysis = data.pop("analysis", None) or {}
    tracks = analysis.get("tracks", [])
    data["row"] = ROW
    # Was it dark? The verdict noted it (from the analysis, else from the
    # first picture); without one the analysis may still say. Left out when
    # neither knows: a list then goes by the clock.
    dark = ((data.get("verdict") or {}).get("facts") or {}).get("dark")
    if not isinstance(dark, bool):
        dark = verdict.darkness(analysis)
    if isinstance(dark, bool):
        data["night"] = dark
    # Count subjects (one person in several pieces is one). Events analysed
    # before tracks were grouped have none and count their tracks.
    data["names"] = subjects.names(analysis)
    data["tracks"] = sum(subjects.counts(analysis).values())
    data["faces"] = sum(len(t.get("faces") or ()) for t in tracks)
    data["has_video"] = has_video
    tags = zones.row(analysis)
    if tags:
        data["zones"] = tags
    # The level and the sentence. The facts stay in the event's report.
    # The owner's level stands where there is one, with the verdict's beside it.
    level = verdict.brief(data.get("verdict"), data.get("feedback"))
    if "verdict" in data or level is not None:
        data["verdict"] = level
    # What the owner corrected, and what later verdicts hear of it. The
    # corrections themselves stay in the report.
    data.pop("corrections", None)
    said = corrections.brief(full)
    if said:
        data["corrected"] = said
    if isinstance(data.get("feedback"), dict) and "about" in data["feedback"]:
        data["feedback"] = {k: v for k, v in data["feedback"].items() if k != "about"}
    # Which small pictures there are, their version and what they show.
    small = thumbs.brief(data.pop("thumbs", None))
    if small:
        data["thumbs"] = small
    return data


def tree(directory: Path) -> dict:
    """Every file under a folder and its size."""
    return {
        str(path.relative_to(directory)): path.stat().st_size
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def write_json(path: Path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, separators=(",", ":")))
    tmp.replace(path)


def copy(source: Path, target: Path):
    """Copy one file and wait until the share has it."""
    with open(source, "rb") as reader, open(target, "xb") as writer:
        shutil.copyfileobj(reader, writer, 4 << 20)
        writer.flush()
        os.fsync(writer.fileno())
    try:
        stat = source.stat()
        os.utime(target, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    except OSError:
        pass


async def detached(function):
    """Await a blocking call in a thread that cannot hold up the loop or exit."""
    loop = asyncio.get_running_loop()
    future = loop.create_future()

    def settle(value, error):
        if future.done():
            return
        if error is None:
            future.set_result(value)
        else:
            future.set_exception(error)

    def work():
        try:
            result = (function(), None)
        except Exception as error:  # noqa: BLE001
            result = (None, error)
        try:
            loop.call_soon_threadsafe(settle, *result)
        except RuntimeError:  # the loop has closed
            pass

    threading.Thread(target=work, daemon=True, name="camera-archive").start()
    return await future


class Archive:
    def __init__(self, root, index, max_bytes, log=print):
        self.root = Path(root)
        self.events = self.root / "events"
        self.index = Path(index)
        self.max_bytes = max_bytes
        self.log = log
        self.lock = threading.Lock()
        self.calls = 0
        self.probing = False
        self.down = True  # until the first probe passes
        self.mounted_now = False
        self.free = self.total = None
        self.sizes = {}
        # A number per row that moves when the row is written: what the
        # event index compares to see which rows to read again.
        self.clock = 0
        self.marks = {}
        self.index.mkdir(parents=True, exist_ok=True)
        for path in self.index.glob("*.json"):
            try:
                self.sizes[path.stem] = int(json.loads(path.read_text()).get("bytes", 0))
                self.marks[path.stem] = 0
            except (OSError, ValueError):
                continue

    # The mount.

    def mounted(self) -> bool:
        """Is the share really mounted here, not the plain folder underneath?"""
        return os.path.ismount(self.root)

    def on_share(self, path: Path) -> bool:
        """Is this path on the mounted share's own filesystem?"""
        device = os.stat(path).st_dev
        return (
            self.mounted()
            and device == os.stat(self.root).st_dev
            and device != os.stat(self.root.parent).st_dev
        )

    def _run(self, function, timeout):
        box = []
        done = threading.Event()

        def work():
            try:
                box.append((function(), None))
            except BaseException as error:  # noqa: BLE001
                box.append((None, error))
            finally:
                with self.lock:
                    self.calls -= 1
                done.set()

        with self.lock:
            if self.calls >= MAX_CALLS:
                raise Unavailable("busy")
            self.calls += 1
        threading.Thread(target=work, daemon=True, name="camera-share").start()
        if not done.wait(timeout):
            self.down = True
            raise Unavailable("timed out")
        value, error = box[0]
        if error is not None:
            raise error
        return value

    def call(self, function, timeout=5.0):
        """Run share I/O with a timeout. Fails at once while the share is down."""
        if self.down:
            raise Unavailable("not answering" if self.mounted_now else "not mounted")

        def checked():
            if not self.mounted():
                raise Unavailable("not mounted")
            return function()

        return self._run(checked, timeout)

    def probe(self, timeout=10.0) -> bool:
        """Check the mount and its free space. Only the archive loop calls this."""
        if self.probing:  # the last probe is still stuck in the share
            self.down = True
            return False

        def look():
            try:
                if not self.mounted():
                    return None
                usage = os.statvfs(self.root)
                return usage.f_bavail * usage.f_frsize, usage.f_blocks * usage.f_frsize
            finally:
                self.probing = False

        self.probing = True
        try:
            found = self._run(look, timeout)
        except (Unavailable, OSError) as error:
            if str(error) == "busy":
                self.probing = False
            self.down = True
            return False
        if found is None:
            self.mounted_now = False
            self.down = True
            return False
        self.free, self.total = found
        self.mounted_now = True
        self.down = False
        return True

    # The local rows.

    def has(self, name: str) -> bool:
        return name in self.sizes

    def names(self):
        with self.lock:
            return sorted(self.sizes)

    def used(self) -> int:
        with self.lock:
            return sum(self.sizes.values())

    def row(self, name: str) -> dict:
        return json.loads((self.index / f"{name}.json").read_text())

    def marked(self) -> dict:
        """Every archived event and the mark of its row."""
        with self.lock:
            return dict(self.marks)

    def keep(self, name: str, row: dict):
        """Write one row as it is and list the event."""
        write_json(self.index / f"{name}.json", row)
        with self.lock:
            self.sizes[name] = int(row.get("bytes", 0))
            self.clock += 1
            self.marks[name] = self.clock

    def remember(self, name: str, data: dict, sizes: dict):
        row = summary(data, "play.mp4" in sizes)
        row["bytes"] = sum(sizes.values())
        self.keep(name, row)

    def forget(self, name: str):
        (self.index / f"{name}.json").unlink(missing_ok=True)
        with self.lock:
            self.sizes.pop(name, None)
            self.marks.pop(name, None)

    # Share I/O. Call these through call() or detached().

    def store(self, source: Path) -> int:
        """Move one local event folder to the share. Returns its size."""
        name = source.name
        if not self.mounted():
            raise Unavailable("not mounted")
        # Never mkdir with parents: if the share goes away, creating a folder
        # must fail instead of landing in the plain directory underneath.
        try:
            os.mkdir(self.events)
        except FileExistsError:
            pass
        if not self.on_share(self.events):
            try:
                os.rmdir(self.events)
            except OSError:
                pass
            raise Unavailable("not mounted")
        final = self.events / name
        temp = self.events / (TEMP + name)
        data = json.loads((source / "event.json").read_text())
        want = tree(source)
        if not (final.is_dir() and tree(final) == want):
            if temp.exists():
                shutil.rmtree(temp)
            os.mkdir(temp)
            made = set()
            for relative in want:
                parent = Path(relative).parent
                for folder in [*reversed(parent.parents), parent]:
                    if str(folder) != "." and folder not in made:
                        os.mkdir(temp / folder)
                        made.add(folder)
                copy(source / relative, temp / relative)
            if tree(temp) != want or tree(source) != want or not self.on_share(temp):
                shutil.rmtree(temp, ignore_errors=True)
                raise OSError("the copy on the share does not match the local event")
            if final.exists():
                shutil.rmtree(final)
            os.rename(temp, final)
        self.remember(name, data, want)
        shutil.rmtree(source)
        return sum(want.values())

    def refresh(self, name: str):
        """Rebuild the local row from the event on the share."""
        path = self.events / name
        self.remember(name, json.loads((path / "event.json").read_text()), tree(path))

    def remove(self, name: str):
        path = self.events / name
        if path.exists():
            shutil.rmtree(path)
        self.forget(name)

    def prune(self, keep=(), held=0):
        """Delete the oldest archived events once they pass the share's budget.

        `held` is what else counts toward it: the deleted events that are
        still on the share (see ``trash``), which the caller empties first.
        A function is asked again before every removal, so an event that is
        restored meanwhile is not counted twice.
        """
        for name in self.names():
            if self.used() + (held() if callable(held) else held) <= self.max_bytes:
                break
            if name in keep:
                continue
            self.remove(name)
            self.log("pruned from share", name)

    def reconcile(self):
        """Match the local rows to what is on the share and clear stale copies."""
        if not self.mounted():
            raise Unavailable("not mounted")
        found = set()
        if self.events.is_dir():
            for entry in os.scandir(self.events):
                if entry.name.startswith(TEMP):
                    shutil.rmtree(entry.path, ignore_errors=True)
                elif EVENT_ID.match(entry.name):
                    found.add(entry.name)
        known = set(self.names())
        for name in found - known:
            try:
                self.refresh(name)
            except (OSError, ValueError, KeyError):
                continue
        # Rows written before they carried the summary other events read.
        for name in sorted(known & found):
            try:
                row = self.row(name)
                if (
                    row.get("row") == ROW and "context" in row
                    and (row["context"] or {}).get("v", context.VERSION) == context.VERSION
                ):
                    continue
                self.refresh(name)
            except (OSError, ValueError, KeyError):
                continue
        if not self.mounted():
            raise Unavailable("not mounted")
        for name in known - found:
            self.forget(name)
