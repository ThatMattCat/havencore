"""Exercise the login helper with a fake home directory and fake credentials."""

import json
import os
import pty
import select
import signal
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CAM = ROOT / "cam"
FAKE = ["192.168.12.9", "test-user", "fake-@#/?&%"]
RUN = """
import runpy, sys
from pathlib import Path
mod = runpy.run_path(sys.argv[1])
home = Path(sys.argv[2])
mod["main"].__globals__.update(HOME=home, PRIVATE=home / ".havencore-camera")
sys.argv = sys.argv[1:2] + sys.argv[3:]
try:
    mod["main"]()
except (KeyboardInterrupt, Exception):
    sys.exit(1)
"""


class Login(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.home = Path(directory.name)
        self.root = self.home / ".havencore-camera"
        self.login = self.root / "login"

    def terminal(self, *args, answers=()):
        child, fd = pty.fork()
        if not child:
            os.execv(
                "/usr/bin/python3",
                ["python3", "-IB", "-c", RUN, str(CAM), str(self.home), *args],
            )
        log = bytearray()
        try:
            for answer in (*answers, None):
                while True:
                    if not select.select([fd], [], [], 4)[0]:
                        self.fail("terminal did not finish")
                    try:
                        chunk = os.read(fd, 4096)
                    except OSError:
                        chunk = b""
                    if not chunk:
                        self.assertIsNone(answer)
                        break
                    log.extend(chunk)
                    if answer and log.endswith(b": "):
                        cmdline = Path(f"/proc/{child}/cmdline").read_bytes()
                        for field in FAKE:
                            self.assertNotIn(field.encode(), cmdline)
                        os.write(fd, answer.encode() + b"\n")
                        break
            status = os.waitpid(child, 0)[1]
            child = None
        finally:
            os.close(fd)
            if child:
                os.kill(child, signal.SIGKILL)
                os.waitpid(child, 0)
        for field in (*FAKE, "rtsp://", "Traceback"):
            self.assertNotIn(field.encode(), log)
        return status, log

    def test_hidden_replace_cancel_forget(self):
        status, log = self.terminal(answers=FAKE)
        self.assertEqual(status, 0, log)
        self.assertEqual(stat.S_IMODE(self.root.stat().st_mode), 0o700)
        self.assertEqual(stat.S_IMODE(self.login.stat().st_mode), 0o600)
        self.assertEqual(json.loads(self.login.read_text()), FAKE)
        for answers in (["127.0.0.1"], ["192.0.2.1"], [FAKE[0], "\x03"]):
            self.assertNotEqual(self.terminal(answers=answers)[0], 0)
            self.assertEqual(json.loads(self.login.read_text()), FAKE)
        self.assertEqual(self.terminal(answers=FAKE)[0], 0)
        self.assertEqual(self.terminal("forget")[0], 0)
        self.assertFalse(list(self.root.iterdir()))

    def test_refuse_pipe_links_permissions_and_arguments(self):
        self.assertNotEqual(
            subprocess.run(
                [CAM], input=b"", check=False, capture_output=True
            ).returncode,
            0,
        )
        self.assertNotEqual(self.terminal("unknown")[0], 0)
        self.root.symlink_to(self.home)
        self.assertNotEqual(self.terminal()[0], 0)
        self.root.unlink()
        self.root.mkdir(mode=0o755)
        self.assertNotEqual(self.terminal()[0], 0)
