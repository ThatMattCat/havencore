"""One private, cancellable media worker. Never inherit server credentials."""

import asyncio
import os
import random
import sys
from contextlib import asynccontextmanager, suppress


def limit_memory():
    """Bound native decoder allocations too. Inherit any tighter host limits."""
    if sys.platform == "linux":
        import resource

        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        soft, hard = resource.getrlimit(resource.RLIMIT_AS)
        limit = 1536 * 1024 * 1024
        if soft != resource.RLIM_INFINITY:
            limit = min(limit, soft)
        resource.setrlimit(resource.RLIMIT_AS, (limit, hard))


def backoff(failures: int) -> float:
    ceiling = min(30.0, 0.5 * 2 ** min(failures, 6))
    return random.uniform(ceiling / 2, ceiling)


def worker(module: str, *, pass_fds=()):
    return subprocess_worker(
        sys.executable,
        "-m",
        module,
        pass_fds=pass_fds,
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )


async def _finish(operation):
    """Defer even repeated cancellation until we own the child or have reaped it."""
    task = asyncio.create_task(operation)
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    return task.result(), cancelled


@asynccontextmanager
async def subprocess_worker(*command, env: dict[str, str], pass_fds=()):
    # Never place an endpoint on the command line or log native diagnostics.
    process, cancelled = await _finish(
        asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
            pass_fds=pass_fds,
            # The child needs its package, never other cameras' secrets or DB access.
            env=env,
            limit=4096,
        )
    )
    completed = False
    try:
        if cancelled:
            raise cancelled
        yield process
        completed = True
    finally:
        # close() alone would keep flushing a cancelled packet into a dead pipe.
        writer = process.stdin
        if writer.transport.get_write_buffer_size():
            writer.transport.abort()
        else:
            writer.close()
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        _, cancelled = await _finish(_reap(process, completed=completed))
        if cancelled:
            raise cancelled


async def _reap(process, *, completed):
    try:
        # Drain a partial frame as well. A full pipe can otherwise block wait().
        while await process.stdout.read(65536):
            pass
    finally:
        # Keep a timer armed while reaping. In an isolated runtime the
        # child watcher's wakeup socket may be disabled even for local IPC.
        while process.returncode is None:
            await asyncio.sleep(0.01)
        await process.wait()
        # A peer can close before abort(). Observe the writer's separate
        # close future without replacing a failed exchange or cancellation.
        try:
            await process.stdin.wait_closed()
        except (BrokenPipeError, ConnectionResetError):
            if completed:
                raise
