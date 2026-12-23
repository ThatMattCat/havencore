"""Build offline camera references or compare fixed, synthetic workloads."""

import asyncio
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from . import __version__, manifests
from .settings_cli import Parser


def reference() -> dict:
    from .ha import Report
    from .service import application, pilot_application, review_application
    from .setup import Request
    from .visit_feed import Notice

    # Register all optional routes without constructing a supervisor. Never
    # serve the app, run a handler, or consult operator configuration.
    app = application(
        SimpleNamespace(dsn=None, root=None, pilot=None),
        "r" * 43,
        "m" * 43,
        "h" * 43,
        edit_token="e" * 43,
        setup_token="s" * 43,
    )
    reviews = review_application(
        None,
        "r" * 43,
        review_token="v" * 43,
        erase_token="d" * 43,
        media_root=None,
        inventory=None,
    )
    pilot = pilot_application(
        SimpleNamespace(
            dsn=None,
            root=None,
            inventory=None,
            pilot=SimpleNamespace(erase_token="d" * 43),
        ),
        "r" * 43,
        "v" * 43,
    )
    pilot.version = reviews.version = app.version = __version__
    return {
        "schema_version": 1,
        "private_api": app.openapi(),
        "review_api": reviews.openapi(),
        "pilot_api": pilot.openapi(),
        # These bounded bodies are parsed directly from the request stream.
        "setup_request": Request.model_json_schema(),
        "ha_report": Report.model_json_schema(),
        "notice": Notice.model_json_schema(),
    }


def benchmark(command: str, model: Path | None = None, *, hevc=False) -> dict:
    import resource

    environment = manifests.environment()
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = perf_counter()
    if command == "resources":
        from . import resource_benchmark

        results, measurements = resource_benchmark.run(model)
    elif command == "alignment":
        from . import alignment_benchmark

        results, measurements = alignment_benchmark.run(hevc=hevc)
    elif command == "video":
        from selene_agent.services import scene_media

        from . import video_benchmark

        environment["scene_media_sha256"] = sha256(
            Path(scene_media.__file__).read_bytes()
        ).hexdigest()
        results, measurements = video_benchmark.run(scene_media.select)
    else:
        raise ValueError("unknown comparison")
    elapsed = perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    measurements["process"] = {
        "wall_seconds": round(elapsed, 6),
        "user_seconds": round(after.ru_utime - before.ru_utime, 6),
        "system_seconds": round(after.ru_stime - before.ru_stime, 6),
        "peak_rss_bytes": after.ru_maxrss * (1 if sys.platform == "darwin" else 1024),
        "block_inputs": after.ru_inblock - before.ru_inblock,
        "block_outputs": after.ru_oublock - before.ru_oublock,
    }
    return {
        "schema_version": 1,
        "benchmark": command,
        "synthetic": True,
        "environment": environment,
        "results": results,
        "measurements": measurements,
    }


def main() -> int:
    parser = Parser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser(
        "manifest", help="show pinned dependencies, adapters and models"
    )
    commands.add_parser(
        "reference", help="generate the private API and event reference"
    )
    commands.add_parser(
        "video", help="compare sampling using the agent checkout on PYTHONPATH"
    )
    alignment = commands.add_parser(
        "alignment", help="measure timing and crop deadlines on generated video only"
    )
    alignment.add_argument(
        "--hevc", action="store_true", help="generate the main panorama in HEVC"
    )
    scan = commands.add_parser(
        "resources", help="compare scanner policies and packet ring usage"
    )
    scan.add_argument(
        "--model", type=Path, help="local pinned ONNX SSD instead of the sample adapter"
    )
    args = parser.parse_args()
    try:
        if args.command == "manifest":
            report = manifests.inventory()
        elif args.command == "reference":
            report = reference()
        else:
            report = benchmark(
                args.command,
                getattr(args, "model", None),
                hevc=getattr(args, "hevc", False),
            )
        output = json.dumps(report, indent=2, sort_keys=True, allow_nan=False)
    except ImportError:
        print(
            "Install kit extras. For video add services/agent to PYTHONPATH.",
            file=sys.stderr,
        )
        return 2
    except (ValueError, OSError, RuntimeError, asyncio.TimeoutError):
        print(
            "Camera kit failed. Check fixture, runtime and model pins.", file=sys.stderr
        )
        return 2
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
