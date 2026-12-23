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


def worker(module: str):
    return subprocess_worker(
        sys.executable,
        "-m",
        module,
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    )


@asynccontextmanager
async def subprocess_worker(*command, env: dict[str, str]):
    # Never place an endpoint on the command line or log native diagnostics.
    process = await asyncio.create_subprocess_exec(
        *command,
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
        # The child needs its package, never other cameras' secrets or DB access.
        env=env,
        limit=4096,
    )
    try:
        yield process
    finally:
        if process.returncode is None:
            with suppress(ProcessLookupError):
                process.kill()
        # Cancellation can arrive while a successful decode is already
        # closing its pipes. Do not return the slot until the child is gone.
        reaping = asyncio.create_task(_reap(process))
        try:
            await asyncio.shield(reaping)
        except asyncio.CancelledError:
            await reaping
            raise


async def _reap(process):
    # Drain a partial frame as well. A full pipe can otherwise block wait().
    while await process.stdout.read(65536):
        pass
    # Keep a timer armed while reaping. In an isolated runtime the
    # child watcher's wakeup socket may be disabled even for local IPC.
    while process.returncode is None:
        await asyncio.sleep(0.01)
    await process.wait()
