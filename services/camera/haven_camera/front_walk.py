"""One approved Reolink front walk. One private login, no media or identity sinks."""

import asyncio
import getpass
import json
import os
import resource
import signal
import socket
import sys
import tempfile
import warnings
from ipaddress import IPv4Address
from pathlib import Path
from urllib.parse import quote

from . import motion_trial as trial
from .ingest import Limits, Supervisor
from .legacy import millis
from .video import LOCAL_NETWORKS
from .walk import TrackingWalk

# Abstract Unix socket in the disposable container's network namespace.
CONTROL = b"\0haven-front-walk"
CONFIG = Path("/config")
MODEL = Path("/model.onnx")
SECONDS = 140
FLUENT_SIZE = (1536, 432)
ROLES = {"fluent": ("sub",), "paired": ("sub", "main")}


def private_address(value):
    host = IPv4Address(value)
    if host.is_loopback or not any(host in network for network in LOCAL_NETWORKS):
        raise ValueError
    return host


def bind(directory, host, username, password, *, mode, memory=Path("/dev/shm")):
    if not username or not password:
        raise ValueError
    auth = f"{quote(username, safe='')}:{quote(password, safe='')}"
    with tempfile.TemporaryDirectory(dir=memory) as tmp:
        root = Path(tmp)
        for role in ROLES[mode]:
            url = f"rtsp://{auth}@{host}:554/Preview_01_{role}"
            (root / role).write_text(url, encoding="ascii")
        config, streams = trial.inputs(directory, root, fluent_only=mode == "fluent")
        if config.camera.reverse_streams or any(
            getattr(config.binding.rtsp, role).endpoint_ref != role
            for role in ROLES[mode]
        ):
            raise ValueError
        return config, streams


def login():
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as client:
        client.connect(CONTROL)
        print("Front camera. Both entries are hidden. Submit when ready. Ctrl+C stops.")
        user = getpass.getpass("Camera username: ")
        password = getpass.getpass("Camera password: ")
        client.sendall(json.dumps([user, password]).encode())
        del user, password
        while message := client.recv(1024):
            print(message.decode(), flush=True)
            if message.startswith(b"STOP"):
                return
        raise SystemExit("Session closed.")


def report(data):
    print(json.dumps(data), flush=True)


async def measure(config, streams, backend, plane, unchanged, cue, *, seconds=SECONDS):
    """Validate the requested feeds on the same connections used for the walk."""
    mode = "paired" if plane is not None else "fluent"
    if tuple(s.role for s in streams) != ROLES[mode]:
        raise ValueError("unexpected walk streams")
    limits = Limits(wait_for_keyframe=plane is not None, reconnect=False)
    start = millis()
    async with Supervisor(streams, limits) as source:
        if plane is None:
            walk = TrackingWalk(
                source.buffers[config.camera.id, "sub"],
                FLUENT_SIZE,
                unchanged=unchanged,
            )
        else:
            walk = trial.Walk(plane, source, False, unchanged=unchanged)
        try:
            while walk.check():
                if millis() - start >= limits.open_ms:
                    walk.failure = "opening_timeout"
                    break
                if (
                    source.healthy()
                    and (plane is None or len(walk.main.ring) >= 2)
                    and walk.sub.counts["received"] >= 2
                ):
                    report(
                        {
                            "mode": mode,
                            "ready_ms": millis() - start,
                            "startup_overwrites": walk.sub.counts["overwritten"],
                            **{
                                role + "_size": b.dimensions
                                for role, b in walk.readers.items()
                            },
                        }
                    )
                    return await trial.observe(
                        config,
                        source,
                        backend,
                        seconds,
                        report,
                        walk=walk,
                        on_ready=cue,
                    )
                await asyncio.sleep(0.025)
            return False
        except asyncio.CancelledError:
            walk.failure = "cancelled"
            raise
        finally:
            report(
                {
                    "failure": walk.failure,
                    "readers": {
                        role: {
                            "size": b.dimensions,
                            "changed": b.format_changes,
                            "counts": dict(b.counts),
                        }
                        for role, b in walk.readers.items()
                    },
                }
            )


async def operate(client, config, streams, backend, initial, *, mode):
    loop = asyncio.get_running_loop()
    cancel = asyncio.current_task().cancel

    def stop():
        loop.remove_reader(client)
        cancel()

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        loop.add_signal_handler(sig, stop)
    # EOF from the login terminal is a stop signal too.
    loop.add_reader(client, stop)

    def cue():
        line = "WALK now. Cross normally. Stay out 10 seconds. Walk back with a short pause, then leave the view."
        client.sendall(line.encode())
        print(line, flush=True)

    try:
        plane = None
        if mode == "paired":
            plane = trial.Calibration(
                camera=config.camera.id, sub=FLUENT_SIZE, main=(7680, 2160)
            )
        return await asyncio.wait_for(
            measure(
                config,
                streams,
                backend,
                plane,
                lambda: initial == trial.revision(CONFIG),
                cue,
            ),
            timeout=155,
        )
    finally:
        loop.remove_reader(client)


def prepare(mode):
    host = private_address(getpass.getpass("Approved front camera IPv4 (hidden): "))
    backend = trial.CpuDetector(MODEL)
    initial = trial.revision(CONFIG)
    with socket.socket(socket.AF_UNIX, socket.SOCK_SEQPACKET) as listener:
        listener.bind(CONTROL)
        listener.listen(1)
        listener.settimeout(480)
        print(f"Ready for {mode} login. Readers off.", flush=True)
        client, _ = listener.accept()
    with client:
        client.settimeout(180)
        finished = False
        try:
            login_data = json.loads(client.recv(8192))
            config, streams = bind(CONFIG, host, *login_data, mode=mode)
            del login_data
            if initial != trial.revision(CONFIG):
                raise ValueError
            client.settimeout(1)
            feeds = "Fluent only" if mode == "fluent" else "Fluent and Clear"
            client.sendall(f"Checking {feeds}. Wait for WALK. Ctrl+C stops.".encode())
            # Independent last resort if native work blocks the event loop.
            signal.alarm(165)
            ok = asyncio.run(
                operate(client, config, streams, backend, initial, mode=mode)
            )
            report({"resources": trial.resources()})
            finished = ok
            return ok
        finally:
            try:
                if finished:
                    result = (
                        "Tracking check complete"
                        if mode == "fluent"
                        else "Timing measured"
                    )
                    client.sendall(f"STOP. {result}. You can close this tab.".encode())
                else:
                    client.sendall(b"STOP. Test incomplete. No further walking needed.")
            except OSError:
                pass


def main():
    try:
        os.umask(0o077)
        warnings.simplefilter("error", getpass.GetPassWarning)
        if (
            not sys.stdin.isatty()
            or not sys.stdout.isatty()
            or resource.getrlimit(resource.RLIMIT_CORE) != (0, 0)
            or Path("/sys/fs/cgroup/memory.swap.max").read_text().strip() != "0"
            or not os.statvfs("/").f_flag & os.ST_RDONLY
            or not os.path.ismount("/dev/shm")
            or os.getuid() == 0
        ):
            raise ValueError
        if sys.argv[1:] == ["login"]:
            login()
        elif len(sys.argv) == 3 and sys.argv[1] == "prepare" and sys.argv[2] in ROLES:
            if not prepare(sys.argv[2]):
                raise SystemExit("Walk incomplete. See aggregate diagnostics.")
        else:
            raise ValueError
    except (KeyboardInterrupt, asyncio.CancelledError):
        raise SystemExit("Walk stopped.") from None
    except Exception:  # noqa: BLE001 - inputs and native errors can include credentials
        raise SystemExit(
            "Walk unavailable. Check setup, login or operator terminal."
        ) from None


if __name__ == "__main__":
    main()
