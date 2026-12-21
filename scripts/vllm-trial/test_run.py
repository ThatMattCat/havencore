"""Safety checks for the host runner. No Docker or GPU needed."""

import json
import subprocess
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from unittest.mock import call, patch

import run


class TrialTests(unittest.TestCase):
    def test_draft_is_opt_in_and_sharded_with_the_target(self):
        draft = run.glimmer(dflash=True)
        self.assertEqual(draft.repos, [draft.repo, run.DRAFT])
        cmd = draft.command
        spec = json.loads(cmd[cmd.index("--speculative-config") + 1])
        self.assertEqual(spec["method"], "dflash")
        self.assertEqual(spec["num_speculative_tokens"], 15)
        self.assertEqual(spec["draft_tensor_parallel_size"], 4)
        self.assertIn(run.DRAFT_REV, spec["model"])
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "auto")
        self.assertNotIn(run.DRAFT, run.glimmer().repos)
        fixed = run.glimmer(context=262144, dflash=True).command
        self.assertEqual(fixed[fixed.index("--max-model-len") + 1], "262144")

    @patch("run.sp.run")
    def test_startup_report_keeps_only_memory_measurements(self, command):
        command.return_value.stdout = (
            "noise Model loading took 16.5 GiB memory and 10 seconds\n"
            "noise Model loading took 16.5 GiB memory and 11 seconds\n"
            "noise Available KV cache memory: 2.83 GiB\n"
            "noise GPU KV cache size: 316,788 tokens, more noise\n"
        )
        with redirect_stdout(StringIO()) as captured:
            run.report_memory("trial-id")
        self.assertEqual(
            captured.getvalue().splitlines(),
            [
                "Model loading took 16.5 GiB",
                "Available KV cache memory: 2.83 GiB",
                "GPU KV cache size: 316,788 tokens",
            ],
        )

    @patch("run.sp.run")
    def test_probe_uses_only_trial_loopback_and_synthetic_inputs(self, command):
        run.probe("trial-id", run.glimmer().model, "262144", b"clip", True)
        cmd = command.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--network") + 1], "container:trial-id")
        self.assertIn("--capacity", cmd)
        self.assertIn(f"VISION_SERVED_NAME={run.glimmer().model}", cmd)
        self.assertNotIn("--env-file", cmd)
        self.assertNotIn("--gpus", cmd)
        self.assertEqual(command.call_args.kwargs["input"], b"clip")
        mounts = [cmd[i + 1] for i, arg in enumerate(cmd) if arg == "-v"]
        self.assertEqual([mount.split(":", 1)[1] for mount in mounts], ["/probe.py:ro", "/schemas:ro"])

    @patch("run.sp.check_output")
    def test_probe_requires_real_id_and_expected_checkpoint(self, output):
        server = run.glimmer()
        output.return_value = json.dumps({"data": [{"id": server.model, "root": "Qwen/Qwen3.8-27B"}]})
        with self.assertRaisesRegex(RuntimeError, "Unexpected model"):
            run.check_identity("trial-id", server)
        output.return_value = json.dumps({"data": [{"id": "other", "root": server.command[0]}]})
        with self.assertRaisesRegex(RuntimeError, "Unexpected model"):
            run.check_identity("trial-id", server)
        output.return_value = json.dumps({"data": [{"id": server.model, "root": server.command[0]}]})
        run.check_identity("trial-id", server)

    @patch("run.sp.check_output")
    def test_conflicting_options_rejected_before_start(self, output):
        for args in (
            ["compare", "--capacity"],
            ["compare", "--glimmer-effort", "medium"],
            ["qwen", "--dflash"],
            ["trial", "--dflash", "--glimmer-context", "524288"],
            ["check", "--capacity"],
        ):
            with self.subTest(args=args), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                run.main(args)
        output.assert_not_called()

    @patch("run.sp.run")
    @patch("run.Server.check")
    @patch("run.check_gpus")
    @patch("run.clip")
    @patch("run.qwen")
    @patch("run.run")
    def test_reasoning_comparison_is_fixed_and_synthetic(self, launch, qwen, clip, *_):
        run.main(["compare"])
        clip.assert_not_called()
        self.assertEqual(
            launch.call_args_list,
            [call(run.glimmer(262144, "low", True), None, False), call(qwen.return_value, None, False)],
        )

    @patch("run.sp.run")
    def test_reasoning_client_cannot_reach_production(self, command):
        run.probe("trial-id", run.glimmer().model, "262144", None, False)
        cmd = command.call_args.args[0]
        self.assertEqual(cmd[cmd.index("--network") + 1], "container:trial-id")
        self.assertIn(f"{run.HERE}/reasoning.py:/reasoning.py:ro", cmd)
        self.assertNotIn("--env-file", cmd)
        self.assertEqual(cmd[-1], "/reasoning.py")

    def test_glimmer_limits_both_profiling_and_input(self):
        cmd = run.glimmer().command
        profile = json.loads(cmd[cmd.index("--limit-mm-per-prompt") + 1])
        loader = json.loads(cmd[cmd.index("--media-io-kwargs") + 1])
        self.assertEqual(profile, {"image": 2, "video": {"count": 1, "num_frames": 32}})
        self.assertEqual(loader["video"]["num_frames"], profile["video"]["num_frames"])

    @patch("run.sp.run")
    @patch("run.Server.check")
    @patch("run.check_gpus")
    @patch("run.clip", return_value=b"clip")
    @patch("run.qwen")
    @patch("run.run")
    def test_long_context_settings_apply_only_to_muse(self, launch, qwen, *_):
        run.main(["trial", "--glimmer-context", "524288", "--glimmer-effort", "low", "--capacity"])
        candidate, rollback = launch.call_args_list
        cmd = candidate.args[0].command
        self.assertEqual(cmd[cmd.index("--max-model-len") + 1], "524288")
        self.assertEqual(cmd[cmd.index("--long-prefill-token-threshold") + 1], "128")
        self.assertEqual(
            json.loads(cmd[cmd.index("--default-chat-template-kwargs") + 1]), {"reasoning_effort": "low"}
        )
        self.assertTrue(candidate.args[2])
        self.assertEqual(rollback, call(qwen.return_value, b"clip", False))

    @patch("run.sp.check_output", return_value="1\n1\n20480\n1\n")
    def test_refuses_busy_gpu(self, output):
        with self.assertRaisesRegex(RuntimeError, "idle"):
            run.check_gpus()
        self.assertIn("0,1,2,3", output.call_args.args[0])

    @patch("run.check_gpus")
    @patch("run.sp.run")
    @patch(
        "run.sp.check_output",
        side_effect=[
            "trial-id\n",
            "running\n",
            json.dumps({"data": [{"id": run.glimmer().model, "root": run.glimmer().command[0]}]}),
        ],
    )
    @patch("run.probe", side_effect=RuntimeError("probe failed"))
    def test_probe_failure_removes_only_trial_container(self, probe, output, command, gpus):
        command.return_value.returncode = 0
        command.return_value.stdout = ""
        with self.assertRaisesRegex(RuntimeError, "probe failed"):
            run.run(run.glimmer(), b"")
        create = output.call_args_list[0].args[0]
        self.assertEqual(create[create.index("--network") + 1], "none")
        self.assertIn('"device=0,1,2,3"', create)
        self.assertIn("HF_HUB_OFFLINE=1", create)
        self.assertTrue(create[create.index("--mount") + 1].endswith(",readonly"))
        self.assertNotIn("--env-file", create)
        self.assertNotIn("-p", create)
        self.assertEqual(
            command.call_args_list[-2:],
            [
                call(["docker", "stop", "-t", "30", "trial-id"], check=True),
                call(["docker", "rm", "trial-id"], check=True),
            ],
        )

    @patch("run.sp.run")
    @patch("run.Server.check")
    @patch("run.check_gpus")
    @patch("run.clip", return_value=b"clip")
    @patch("run.qwen")
    @patch("run.run", side_effect=[subprocess.CalledProcessError(1, "glimmer"), None])
    def test_candidate_failure_still_runs_recovery_and_fails_trial(self, launch, qwen, *_):
        with self.assertRaises(subprocess.CalledProcessError):
            run.main(["trial"])
        self.assertEqual(
            launch.call_args_list,
            [
                call(run.glimmer(), b"clip", False),
                call(qwen.return_value, b"clip"),
            ],
        )

    @patch("run.run")
    @patch("run.qwen")
    def test_missing_rollback_blocks_trial(self, qwen, launch):
        qwen.return_value.check.side_effect = FileNotFoundError
        with self.assertRaises(FileNotFoundError):
            run.main(["trial"])
        launch.assert_not_called()

    @patch("run.sp.run")
    @patch("run.Server.check")
    @patch("run.check_gpus")
    @patch("run.clip", return_value=b"clip")
    @patch("run.qwen")
    @patch("run.run", side_effect=KeyboardInterrupt)
    def test_interrupt_does_not_start_another_model(self, launch, *_):
        with self.assertRaises(KeyboardInterrupt):
            run.main(["trial"])
        launch.assert_called_once_with(run.glimmer(), b"clip", False)


if __name__ == "__main__":
    unittest.main()
