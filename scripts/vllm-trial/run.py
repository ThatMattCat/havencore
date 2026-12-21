"""Offline Glimmer trial and Qwen recovery. Does not manage Compose services."""

import argparse
import json
import re
import shlex
import signal
import subprocess as sp
import sys
import time
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HUB = Path.home() / ".cache/huggingface/hub"
CACHE = "/root/.cache/huggingface/hub"
AGENT = "agent:enhance-e07d360079e9"
QWEN_COMMIT = "1473d6355b17d3a760d567b45df46c2f6b52861f"
GPUS = "0,1,2,3"
DRAFT = "models--meta-models--Muse-Glimmer-1.5-30B-assistant"
DRAFT_REV = "f8417c127ef82fd30337acd210ea2a89c9f9f65c"


@dataclass(frozen=True)
class Server:
    model: str
    revision: str
    image: str
    command: list[str]

    @property
    def repo(self):
        return "models--" + self.model.replace("/", "--")

    @property
    def repos(self):
        return [self.repo, DRAFT] if "--speculative-config" in self.command else [self.repo]

    @property
    def model_root(self):
        if self.model.startswith("Qwen/"):
            return self.model
        return f"{CACHE}/{self.repo}/snapshots/{self.revision}"

    def check(self):
        sp.run(["docker", "image", "inspect", "--format", "{{.Id}}", self.image], check=True)
        path = HUB / self.repo / "snapshots" / self.revision
        index = json.loads((path / "model.safetensors.index.json").read_text())
        shards = set(index["weight_map"].values())
        is_qwen = self.model.startswith("Qwen/")
        if len(shards) != (18 if is_qwen else 12):
            raise RuntimeError("Unexpected weight index")
        processors = (
            ["preprocessor_config.json", "video_preprocessor_config.json"]
            if is_qwen
            else ["processor_config.json"]
        )
        for filename in [
            *shards,
            *processors,
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "generation_config.json",
            "chat_template.jinja",
        ]:
            if not (path / filename).stat().st_size:
                raise RuntimeError(f"Empty {filename}")
        if is_qwen and (HUB / self.repo / "refs/main").read_text().strip() != self.revision:
            raise RuntimeError("Offline Qwen revision changed")
        if DRAFT in self.repos:
            draft = HUB / DRAFT / "snapshots" / DRAFT_REV
            for filename in ("config.json", "model.safetensors"):
                if not (draft / filename).stat().st_size:
                    raise RuntimeError(f"Empty draft {filename}")
        print(f"{self.model} {self.revision} {len(shards)} shards", flush=True)


def qwen():
    # Read only the historical image and argv, even if production later changes.
    source = sp.check_output(["git", "show", QWEN_COMMIT + ":compose.yaml"], cwd=ROOT)
    config = sp.check_output(
        [
            "docker",
            "compose",
            "--env-file",
            "/dev/null",
            "-f",
            "-",
            "config",
            "--no-env-resolution",
            "--no-interpolate",
            "--format",
            "json",
        ],
        input=source,
        cwd=ROOT,
    )
    service = json.loads(config)["services"]["vllm"]
    model = "Qwen/Qwen3.8-27B"
    command = shlex.split(service["command"])
    command[command.index("--served-model-name") + 1] = model
    return Server(
        model,
        "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0",
        service["image"],
        command,
    )


def glimmer(context=None, effort="medium", dflash=False):
    model = "meta-models/Muse-Glimmer-1.5-30B"
    revision = "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa"
    image = "vllm/vllm-openai@sha256:fe4b7680937b391c393e30c72324cb7cf16e1c2e8955d1989d52c5aee1aaa92f"
    options = []
    if dflash:
        # Default to the window that fits after the draft's KV allocation.
        context = context or "auto"
        options = [
            "--speculative-config",
            json.dumps(
                {
                    "method": "dflash",
                    "model": f"{CACHE}/{DRAFT}/snapshots/{DRAFT_REV}",
                    "draft_tensor_parallel_size": 4,
                    "num_speculative_tokens": 15,
                }
            ),
        ]
    elif context == 524288:
        # Share the prefill budget when a short request arrives during the long trial.
        options = ["--long-prefill-token-threshold", "128"]
    return Server(
        model,
        revision,
        image,
        [
            f"{CACHE}/models--{model.replace('/', '--')}/snapshots/{revision}",
            "--served-model-name",
            model,
            "--dtype",
            "bfloat16",
            "--tensor-parallel-size",
            "4",
            "--max-model-len",
            str(context or 262144),
            "--max-num-seqs",
            "4",
            "--gpu-memory-utilization",
            "0.90",
            # Bound both startup profiling and actual video decoding. The full
            # 600-frame profile leaves no KV cache on these four 24 GiB cards.
            "--limit-mm-per-prompt",
            '{"image":2,"video":{"count":1,"num_frames":32}}',
            "--media-io-kwargs",
            '{"video":{"num_frames":32}}',
            "--generation-config",
            "auto",
            "--default-chat-template-kwargs",
            json.dumps({"reasoning_effort": effort}),
            *options,
            "--enable-auto-tool-choice",
            "--tool-call-parser",
            "muse_glimmer",
            "--reasoning-parser",
            "muse_glimmer",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
    )


def check_gpus():
    used = sp.check_output(
        ["nvidia-smi", "-i", GPUS, "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    if len(used) != 4 or any(int(mib) > 128 for mib in used):
        raise RuntimeError(f"GPUs {GPUS} must be idle")


def clip(image):
    return sp.check_output(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "--network",
            "none",
            "--entrypoint",
            "ffmpeg",
            image,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=yellow:s=384x256:d=2:r=8",
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=384x256:d=2:r=8",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0",
            "-c:v",
            "libx264",
            "-movflags",
            "frag_keyframe+empty_moov",
            "-f",
            "mp4",
            "pipe:1",
        ]
    )


def probe(cid, model, context, video, capacity):
    # The comparison has no media input. Its client uses probe.py's prompt and fixtures.
    compare = video is None
    sp.run(
        [
            "docker",
            "run",
            "--pull=never",
            "--rm",
            "-i",
            "--network",
            f"container:{cid}",
            "-e",
            "LLM_API_BASE=http://127.0.0.1:8000/v1",
            "-e",
            "VISION_API_BASE=http://127.0.0.1:8000/v1",
            "-e",
            f"VISION_SERVED_NAME={model}",
            "-e",
            "AGENT_NAME=Selene",
            "-e",
            "CURRENT_TIMEZONE=UTC",
            "-v",
            f"{HERE}/probe.py:/probe.py:ro",
            *(["-v", f"{HERE}/reasoning.py:/reasoning.py:ro"] if compare else []),
            "-v",
            f"{ROOT}/services/agent/tests/fixtures/tool_schemas:/schemas:ro",
            "--entrypoint",
            "python",
            AGENT,
            "-u",
            *(["/reasoning.py"] if compare else ["/probe.py", context]),
            *(["--capacity"] if capacity else []),
        ],
        input=video or b"",
        check=True,
    )


def check_identity(cid, server):
    response = sp.check_output(
        [
            "docker",
            "exec",
            cid,
            "curl",
            "-fs",
            "--max-time",
            "10",
            "http://127.0.0.1:8000/v1/models",
        ]
    )
    identity = [(m.get("id"), m.get("root")) for m in json.loads(response)["data"]]
    if identity != [(server.model, server.model_root)]:
        raise RuntimeError("Unexpected model ID or snapshot")
    print(f"Verified model {server.model}", flush=True)


def report_memory(cid):
    # Capture only the numeric startup estimates before the server is removed.
    logs = sp.run(["docker", "logs", cid], stdout=sp.PIPE, stderr=sp.STDOUT, text=True, check=False).stdout
    for pattern in (
        r"Model loading took [\d.]+ GiB",
        r"Available KV cache memory: -?[\d.]+ GiB",
        r"GPU KV cache size: [\d,]+ tokens",
    ):
        match = re.search(pattern, logs)
        if match:
            print(match.group(), flush=True)


def draft_metrics(cid):
    output = sp.run(
        ["docker", "exec", cid, "curl", "-fs", "--max-time", "5", "http://127.0.0.1:8000/metrics"],
        capture_output=True,
        text=True,
        check=False,
    )
    for line in output.stdout.splitlines():
        if line.startswith(
            ("vllm:spec_decode_num_accepted_tokens_total{", "vllm:spec_decode_num_draft_tokens_total{")
        ):
            print(line.split("{", 1)[0], line.split()[-1], flush=True)


def run(server, video, capacity=False):
    check_gpus()
    start = time.monotonic()
    mounts = []
    for repo in server.repos:
        mounts.extend(["--mount", f"type=bind,src={HUB / repo},dst={CACHE}/{repo},readonly"])
    cid = sp.check_output(
        [
            "docker",
            "create",
            "--pull=never",
            "--network",
            "none",
            "--init",
            "--shm-size",
            "16g",
            "--gpus",
            f'"device={GPUS}"',
            "-e",
            f"CUDA_VISIBLE_DEVICES={GPUS}",
            "-e",
            "HF_HUB_OFFLINE=1",
            "-e",
            "VLLM_NO_USAGE_STATS=1",
            *mounts,
            server.image,
            *server.command,
        ],
        text=True,
    ).strip()
    print(f"Starting {server.model} in {cid[:12]}", flush=True)
    try:
        sp.run(["docker", "start", cid], check=True)
        next_report = start + 60
        while time.monotonic() - start < 1200:
            status = sp.check_output(["docker", "inspect", "-f", "{{.State.Status}}", cid], text=True)
            if status.strip() != "running":
                sp.run(["docker", "logs", "--tail", "40", cid], check=False)
                raise RuntimeError("vLLM stopped")
            if not sp.run(
                ["docker", "exec", cid, "curl", "-fs", "--max-time", "5", "http://127.0.0.1:8000/health"],
                check=False,
                stdout=sp.DEVNULL,
            ).returncode:
                break
            if time.monotonic() >= next_report:
                print(
                    f"{server.model} running, waiting for health ({time.monotonic() - start:.0f}s)",
                    flush=True,
                )
                next_report += 60
            time.sleep(5)
        else:
            sp.run(["docker", "logs", "--tail", "10", cid], check=False)
            raise TimeoutError("vLLM startup timed out")
        print(f"Healthy after {time.monotonic() - start:.1f}s", flush=True)
        check_identity(cid, server)
        report_memory(cid)
        try:
            probe(
                cid,
                server.model,
                server.command[server.command.index("--max-model-len") + 1],
                video,
                capacity,
            )
        finally:
            if DRAFT in server.repos:
                draft_metrics(cid)
    finally:
        sp.run(["docker", "stop", "-t", "30", cid], check=True)
        sp.run(["docker", "rm", cid], check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode",
        choices=["check", "trial", "qwen", "compare"],
        help="compare runs the fixed DFlash and Qwen reasoning cases, printing synthetic answers",
    )
    parser.add_argument(
        "--glimmer-context",
        type=int,
        choices=(262144, 524288),
        help="Defaults to 262144 or auto with --dflash",
    )
    parser.add_argument("--dflash", action="store_true", help="Load the BF16 draft on GPUs 0-3")
    parser.add_argument("--glimmer-effort", choices=("low", "medium"))
    parser.add_argument(
        "--capacity",
        action="store_true",
        help="Also fill the first server's context. This can take tens of minutes.",
    )
    args = parser.parse_args(argv)
    if args.mode == "compare":
        if args.capacity or args.dflash or args.glimmer_context or args.glimmer_effort:
            parser.error("compare uses a fixed 262144-token DFlash configuration")
        args.glimmer_context = 262144
        args.glimmer_effort = "low"
        args.dflash = True
    if args.mode == "qwen" and (args.dflash or args.glimmer_context or args.glimmer_effort):
        parser.error("Glimmer options are unavailable for the Qwen-only check")
    if args.dflash and args.glimmer_context == 524288:
        parser.error("524288 exceeds the measured BF16 draft budget on this host")
    if args.mode == "check" and args.capacity:
        parser.error("--capacity needs a running server. Use trial or qwen")
    recovery = qwen()
    recovery.check()
    sp.run(["docker", "image", "inspect", "-f", "{{.Id}}", AGENT], check=True)
    if args.mode != "qwen":
        candidate = glimmer(args.glimmer_context, args.glimmer_effort or "medium", args.dflash)
        candidate.check()
    check_gpus()
    if args.mode == "check":
        return
    video = None if args.mode == "compare" else clip(recovery.image)
    if args.mode in ("trial", "compare"):
        try:
            run(candidate, video, args.capacity)
        except Exception as exc:
            # Preserve trial failure after recovery. A user interrupt instead
            # stops the disposable server and leaves the GPUs idle.
            print(f"Glimmer failed ({type(exc).__name__}). Checking Qwen recovery.", flush=True)
            run(recovery, video)
            print("Qwen recovery passed. Glimmer failed.", flush=True)
            raise
    run(recovery, video, args.mode == "qwen" and args.capacity)
    if args.mode == "compare":
        print("Comparison complete. Review synthetic answers and calls against the grading keys.", flush=True)
    else:
        print("Qwen recovery passed.", flush=True)


def terminate(signum, frame):
    raise SystemExit(128 + signum)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, terminate)
    try:
        main()
    except sp.CalledProcessError as exc:
        print(f"{exc.cmd[0]} {exc.cmd[1]} exited with code {exc.returncode}.", file=sys.stderr)
        sys.exit(1)
