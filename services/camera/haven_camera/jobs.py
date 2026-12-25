"""Jobs over many events: delete, restore, judge again, mark right, remove for good.

A job has an id, runs in the worker and goes on when the page that asked
for it is closed. One runs at a time; a few more wait their turn. Each
event gets a result word from the job's handler. The job counts them, lists
the failures with their reason and can be stopped between two events.
Jobs live in memory: a worker restart ends them, and what was done stays
done (every step on an event is complete in itself).
"""

import asyncio
import time
import uuid
from collections import deque
from datetime import datetime

MAX_WAITING = 4
KEPT = 20  # finished jobs remembered
MAX_FAILED = 200  # failures listed by id; more are only counted
BUSY_TRIES = 3
BUSY_WAIT_S = 2.0


class Full(Exception):
    """Too many jobs are waiting."""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


class Job:
    def __init__(self, action: str, names: list, options: dict | None = None, about: dict | None = None):
        self.id = uuid.uuid4().hex[:12]
        self.action = action
        self.names = list(names)
        self.options = options or {}
        self.about = about or {}  # how the events were chosen, for the answer
        self.state = "waiting"
        self.done = 0
        self.ok = 0
        self.results: dict[str, int] = {}
        self.skipped: dict[str, int] = {}
        self.failed: list[dict] = []
        self.failures = 0
        self.touched: list[str] = []  # the events it did its work on
        self.stopping = False
        self.stopped = None  # why it ended early, in words
        self.created_at = _now()
        self.started_at = None
        self.finished_at = None
        self.started = None
        self.seconds = 0.0

    def count(self, name: str, kind: str, word: str, reason: str | None = None):
        """Note one event's result: kind is ok, skipped or failed."""
        self.done += 1
        self.results[word] = self.results.get(word, 0) + 1
        if kind == "ok":
            self.ok += 1
            self.touched.append(name)
        elif kind == "skipped":
            self.skipped[word] = self.skipped.get(word, 0) + 1
        else:
            self.failures += 1
            if len(self.failed) < MAX_FAILED:
                self.failed.append({"id": name, "result": word, "reason": reason or word})
        if self.started is not None:
            self.seconds = round(time.time() - self.started, 1)

    def shown(self, full=True) -> dict:
        found = {
            "id": self.id,
            "action": self.action,
            "state": self.state,
            "running": self.state in ("waiting", "running"),
            "total": len(self.names),
            "done": self.done,
            "ok": self.ok,
            "results": dict(self.results),
            "skipped": dict(self.skipped),
            "failures": self.failures,
            "left": len(self.names) - self.done,
            "stopped": self.stopped,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "seconds": self.seconds,
            **self.about,
        }
        if full:
            found["failed"] = list(self.failed)
        return found


class Jobs:
    """`handlers[action]` is `async (name, job) -> (kind, word, reason)`.

    kind is "ok", "skipped", "failed", or "busy" for an event that is in use
    right now: it is tried again a few times before it counts as skipped.
    A handler may set `job.stopped` to end the job with a reason.
    """

    def __init__(self, handlers: dict, log=print, busy_wait_s: float = BUSY_WAIT_S):
        self.handlers = handlers
        self.log = log
        self.busy_wait_s = busy_wait_s
        self.waiting: deque = deque()
        self.known: dict[str, Job] = {}
        self.order: deque = deque()
        self.current: Job | None = None
        self.wake = asyncio.Event()

    def submit(self, action: str, names: list, options=None, about=None) -> Job:
        if action not in self.handlers:
            raise KeyError(action)
        if len(self.waiting) >= MAX_WAITING:
            raise Full("Too many jobs are waiting. Try again when one has finished.")
        job = Job(action, names, options, about)
        self.known[job.id] = job
        self.order.append(job.id)
        while len(self.order) > KEPT + MAX_WAITING + 1:
            old = self.order[0]
            if self.known[old].state in ("waiting", "running"):
                break
            self.order.popleft()
            del self.known[old]
        self.waiting.append(job)
        self.wake.set()
        return job

    def get(self, job_id: str) -> Job | None:
        return self.known.get(job_id)

    def listed(self) -> list:
        """Every remembered job, the newest first."""
        return [self.known[job_id].shown(False) for job_id in reversed(self.order)]

    def stop(self, job_id: str) -> Job | None:
        job = self.known.get(job_id)
        if job is None:
            return None
        if job.state == "waiting":
            self.waiting.remove(job)
            job.state = "stopped"
            job.stopped = "Stopped before it began."
            job.finished_at = _now()
        elif job.state == "running":
            job.stopping = True
        return job

    def state(self) -> dict:
        current = self.current
        last = next((self.known[i] for i in reversed(self.order) if self.known[i].state in ("done", "stopped")), None)
        return {
            "running": current.shown(False) if current else None,
            "waiting": len(self.waiting),
            "last": last.shown(False) if last else None,
        }

    async def run(self, job: Job):
        handler = self.handlers[job.action]
        job.state = "running"
        job.started_at = _now()
        job.started = time.time()
        try:
            for name in job.names:
                if job.stopping:
                    job.stopped = job.stopped or "Stopped. The remaining events were left as they are."
                    break
                kind = word = reason = None
                for attempt in range(BUSY_TRIES):
                    try:
                        kind, word, reason = await handler(name, job)
                    except asyncio.CancelledError:
                        raise
                    except Exception as error:  # noqa: BLE001 - one event never ends the job
                        kind, word, reason = "failed", "failed", f"{type(error).__name__}"
                    if kind != "busy" or attempt == BUSY_TRIES - 1 or job.stopping:
                        break
                    await asyncio.sleep(self.busy_wait_s)
                job.count(name, "skipped" if kind == "busy" else kind, word, reason)
                if job.stopped:
                    break
                await asyncio.sleep(0)  # capture and the API come first
        finally:
            job.state = "stopped" if job.stopped else "done"
            job.finished_at = _now()
            job.seconds = round(time.time() - job.started, 1)
            self.log("job", job.action, job.id, job.state, f"{job.done}/{len(job.names)}", job.results, f"{job.seconds}s")

    async def forever(self):
        while True:
            while not self.waiting:
                self.wake.clear()
                await self.wake.wait()
            job = self.current = self.waiting.popleft()
            try:
                await self.run(job)
            finally:
                self.current = None
