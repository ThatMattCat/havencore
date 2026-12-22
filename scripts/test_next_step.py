"""Exercise the handoff CLI without a shared board or an actual Codex chat."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class NextStepTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.script = self.root / "scripts/next-step.py"
        self.script.parent.mkdir()
        shutil.copyfile(Path(__file__).with_name("next-step.py"), self.script)
        self.queue = self.root / "docs/next-steps.md"
        self.queue.parent.mkdir()

    def run_queue(self, text):
        self.queue.write_text(text, encoding="utf-8")
        return subprocess.run(
            [sys.executable, self.script],
            cwd=self.root.parent,
            capture_output=True,
            text=True,
        )

    def test_one_open_item_and_its_section_only(self):
        queue = """# Queue
- [ ] Outside
## Next steps
### First
Earlier guidance
- [x] Done
### Current
See [guide](guide.md).
- [x] Previous
  Old evidence
- [ ] First open
  Required checks

  Outstanding blocker
- [ ] Later
  More context
## Owner decisions
- [ ] Live trial
"""
        result = self.run_queue(queue)
        self.assertEqual(result.returncode, 0, result.stderr)
        for expected in (
            "First open", "Required checks", "Outstanding blocker", "### Current",
            "[guide](guide.md)", "docs/next-steps.md", "Update affected docs", "fresh next",
            "local `main`", "reuse `work/havencore`", "No push",
        ):
            self.assertIn(expected, result.stdout)
        for excluded in ("Outside", "Earlier", "Old evidence", "Later", "Live trial"):
            self.assertNotIn(excluded, result.stdout)
        advanced = self.run_queue(queue.replace("[ ] First open", "[x] First open"))
        self.assertIn("Later", advanced.stdout)
        self.assertNotIn("Outstanding blocker", advanced.stdout)

    def test_completion_is_silent_even_with_pending_rollout(self):
        result = self.run_queue("## Next steps\n- [x] Done\n## Rollout\n- [ ] Live trial\n")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")

    def test_wrong_or_duplicate_heading_is_an_error(self):
        for text in ("## Old steps", "## Next steps\n## Next steps\n"):
            with self.subTest(text=text):
                result = self.run_queue(text)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("## Next steps", result.stderr)
                self.assertEqual(result.stdout, "")
