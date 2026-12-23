"""Test-only Clear worker. The normal launcher always uses one decode thread."""

import asyncio
import json
import os
import sys
from contextlib import asynccontextmanager

from haven_camera import unpack
from haven_camera.worker import limit_memory, subprocess_worker


def frame_codec(header, parameters):
    # Queue compressed frames inside the codec. The worker still masks, scans
    # and crops one picture at a time, including delayed output during flush.
    codec = unpack._codec(header, parameters)
    codec.thread_type = "FRAME"
    codec.thread_count = 4
    return codec


def stages(profile):
    """Wall time per caller, separating native conversion from preview resize."""
    import pstats

    calls = {}
    for (_, _, name), (*_, callers) in pstats.Stats(profile).stats.items():
        # pstats labels native methods as "<method 'name' of 'type' objects>".
        if name.startswith("<method '"):
            name = name.split("'")[1]
        for (_, _, caller), (*_, cumulative) in callers.items():
            calls[caller, name] = cumulative

    return {
        "decode": calls["decode", "decode"],
        "native_rgb": calls["_masked", "reformat"],
        "native_mask": calls["_masked", "apply_to"],
        "resize": calls["_preview", "reformat"],
        "preview_mask": calls["_preview", "apply"],
        "write": calls["_preview", "write"] + calls["_regions", "write"],
        "reply": calls["_preview", "readline"],
    }


@asynccontextmanager
async def experiment(threaded, timings=None):
    """Read the timing footer only on a successful profiled test exchange."""
    async with subprocess_worker(
        sys.executable,
        __file__,
        "frame" if threaded else "serial",
        "profile" if timings is not None else "plain",
        env={"PYTHONPATH": os.environ.get("PYTHONPATH", "")},
    ) as child:
        yield child
        if timings is not None:
            line = await asyncio.wait_for(child.stdout.readline(), 1)
            timings.update(json.loads(line))


if __name__ == "__main__":
    limit_memory()
    create = frame_codec if sys.argv[1] == "frame" else unpack._codec
    if sys.argv[2] == "profile":
        import cProfile

        profile = cProfile.Profile()
        profile.runcall(unpack._run, create)
        print(json.dumps(stages(profile)), flush=True)
    else:
        unpack._run(create)
