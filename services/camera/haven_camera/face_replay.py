"""Run one opted-in pair of generated MKVs on a private replay database."""

import asyncio
import json
import os
import sys
from contextlib import ExitStack
from pathlib import Path

from .cpu import CpuDetector
from .evidence import EvidenceStore
from .face_socket import SocketMatcher
from .ingest import Supervisor
from .settings import Inventory
from .settings_cli import Parser
from .settings_io import load
from .settings_store import SettingsStore
from .shadow import CameraWorker, connect
from .sound_context import SoundGroups
from .video import bind_stream
from .visits import VisitStore


async def replay(
    db,
    camera,
    inventory,
    fixtures,
    model,
    directory=None,
    *,
    media_root=None,
    media_db=None,
):
    # Use the supervisor lease even here. Never recover a shadow writer.
    if not db.execute("SELECT pg_try_advisory_lock(714265, 1)").fetchone()[0]:
        raise RuntimeError("supervisor active")
    revision = SettingsStore(db).status().active
    store = VisitStore(db, camera, revision, inventory=inventory)
    config = store.face_config or store.media_config
    matching = store.face_config is not None
    recording = media_root is not None
    if (
        store.mode != "replay"
        or not config
        or matching != (directory is not None)
        or not (matching or (recording and config.camera.media.save_clips))
        or (
            recording and (not store.media_config or media_db is None or media_db is db)
        )
        or config.camera.detector.preferred != "cpu"
    ):
        raise ValueError("expected an opted-in CPU replay")
    ref = config.binding.ref
    paths = {(ref, role): fixtures / f"{ref}.{role}.mkv" for role in ("sub", "main")}
    streams = [
        bind_stream(
            config.binding,
            role,
            reverse=config.camera.reverse_streams,
            capture=config.capture,
            masks=config.masks,
            paths=paths,
        )
        for role in ("sub", "main")
    ]
    detector = CpuDetector(model)
    store.recover()
    evidence = None
    if recording:
        evidence = EvidenceStore(
            media_db,
            media_root,
            inventory,
            revision,
            visit_run=store.run_id,
        )
        await asyncio.to_thread(evidence.reconcile)
    stopping = asyncio.Event()
    async with Supervisor(streams) as source:
        worker = CameraWorker(
            config,
            source,
            detector,
            store,
            SoundGroups(),
            [],
            matcher=SocketMatcher(directory) if matching else None,
            evidence=evidence,
        )
        timer = asyncio.get_running_loop().call_later(300, stopping.set)
        try:
            await worker.run(stopping)
            if stopping.is_set():
                raise TimeoutError("incomplete replay")
            result = {
                "capture": dict(worker.counts),
                "faces": dict(worker.faces.counts) if matching else {},
            }
            if evidence:
                await asyncio.to_thread(store.finish_replay)
                await asyncio.to_thread(evidence.sweep)
                result["evidence"] = dict(worker.recording.counts)
            return result
        finally:
            timer.cancel()


def main():
    parser = Parser(description=__doc__)
    parser.add_argument("camera")
    for name in ("inventory", "fixtures", "model"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument(
        "--socket-dir", type=Path, help="Required for enabled recognition"
    )
    parser.add_argument(
        "--media-root", type=Path, help="Opt in to private replay evidence"
    )
    args = parser.parse_args()
    try:
        dsn = os.environ["HAVEN_CAMERA_SETTINGS_DSN"]
        with ExitStack() as stack:
            db = stack.enter_context(connect(dsn))
            media_db = stack.enter_context(connect(dsn)) if args.media_root else None
            counts = asyncio.run(
                replay(
                    db,
                    args.camera,
                    load(Inventory, args.inventory),
                    args.fixtures,
                    args.model,
                    args.socket_dir,
                    media_root=args.media_root,
                    media_db=media_db,
                )
            )
        print(json.dumps(counts, sort_keys=True))
    except Exception:  # noqa: BLE001 - omit private input and database diagnostics
        print(
            "face replay unavailable, check private inputs and settings",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
