"""Remote command boundaries preserve native arguments and process status."""

import ast
import base64
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

from magnitude_rig.connection import HOST_PACKAGE, CommandFailed, HostRun, Remote, windows_command


class RemoteCommandTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "posix", "POSIX shell working directory")
    def test_posix_working_directory_is_literal(self):
        remote = Remote("local", True, False, "Linux", "x86_64", sys.executable,
                        "/tmp", "/tmp", "/tmp/agent/package.zip", {}, ("cpu",), True)
        command = remote.command([sys.executable, "-c", "import os; print(os.getcwd())"],
                                 cwd=os.getcwd())
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(result.stdout.strip(), os.getcwd())

    def test_windows_command_has_no_shell_metacharacters_outside_encoding(self):
        command = windows_command(["python", "-c", 'print("$HOME; & literal")'])
        prefix = "powershell.exe -NoProfile -NonInteractive -EncodedCommand "
        self.assertTrue(command.startswith(prefix))
        script = base64.b64decode(command[len(prefix):]).decode("utf-16-le")
        self.assertIn("ProcessStartInfo", script)
        self.assertIn("exit $child.ExitCode", script)

    @unittest.skipUnless(os.name == "nt", "native Windows argument boundary")
    def test_windows_native_arguments_and_working_directory(self):
        values = ["{}", '{"key":"value"}', "", "two words", "a'b", 'a"b',
                  "trailing\\", "dollar$; & literal", "line\nbreak", "模型"]
        program = "import os,json,sys; print(json.dumps([os.getcwd(),sys.argv[1:]]))"
        command = windows_command([sys.executable, "-c", program, *values], cwd=os.getcwd())
        result = subprocess.run(command, capture_output=True, text=True, check=True)
        self.assertEqual(json.loads(result.stdout), [os.getcwd(), values])

    @unittest.skipUnless(os.name == "nt", "native Windows exit status")
    def test_windows_native_exit_status(self):
        command = windows_command([sys.executable, "-c", "raise SystemExit(23)"])
        result = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(result.returncode, 23)

    @unittest.skipUnless(os.name == "posix", "POSIX shell")
    def test_following_skips_shell_output_that_parses_as_json_and_names_a_failed_agent(self):
        """A login shell's bare number or list is no event; an agent that ends without the run's
        end failed as a command, not as a connection."""
        printed = "print(5); print('[1]'); print(json.dumps({'event': 'output', 'seq': 1})); "

        def follow(end: str) -> list:
            script = f"import json, sys; {printed}{end}"
            remote = Remote("local", True, False, "Linux", "x86_64", sys.executable, "/tmp", "/tmp",
                            "/tmp/agent/package.zip", {}, ("cpu",), True)
            run = HostRun(remote, "run", ["/tmp/agent/package.zip", "magnitude_rig.host.agent"])
            run._argv = lambda *arguments: [sys.executable, "-c", script]
            return list(run.follow(0))

        events = follow("print(json.dumps({'event': 'ended', 'seq': 2}))")
        self.assertEqual([event["event"] for event in events], ["output", "ended"])
        with self.assertRaises(CommandFailed):
            follow("sys.exit(3)")

    def test_instrument_remote_imports_stay_inside_host_package(self):
        """Every `magnitude_rig.*` module named by an instrument's remote command string must be
        packaged in `HOST_PACKAGE`, and `magnitude_rig.host.served.prompts` must import from that
        zip alone (isolated from the controller source tree)."""
        with zipfile.ZipFile(io.BytesIO(HOST_PACKAGE)) as archive:
            packaged = set()
            for name in archive.namelist():
                if name.endswith("/__init__.py"):
                    packaged.add(name[:-len("/__init__.py")].replace("/", "."))
                elif name.endswith(".py") and name != "__main__.py":
                    packaged.add(name[:-len(".py")].replace("/", "."))
        instruments_dir = Path(__file__).resolve().parent.parent / "src" / "magnitude_rig" / "instruments"
        missing = []
        for path in sorted(instruments_dir.glob("*.py")):
            tree = ast.parse(path.read_text(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    for module in re.findall(r"magnitude_rig(?:\.[A-Za-z_][A-Za-z0-9_]*)+", node.value):
                        if module not in packaged:
                            missing.append((path.name, module))
        self.assertEqual(missing, [], f"instrument remote command references unpackaged module(s): {missing}")

        with tempfile.TemporaryDirectory() as directory:
            zip_path = Path(directory) / "agent.zip"
            zip_path.write_bytes(HOST_PACKAGE)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["PYTHONPATH"] = str(zip_path)
            result = subprocess.run(
                [sys.executable, "-S", "-c",
                 "import sys; sys.path = [p for p in sys.path if 'magnitude' not in p or p.endswith('agent.zip')]; "
                 "from magnitude_rig.host.served import prompts; print(prompts.__name__)"],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), "prompts")

    def test_host_package_does_not_shadow_installed_siblings(self):
        """With `HOST_PACKAGE` first on `PYTHONPATH`, `magnitude_rig.host` resolves from the zip
        while sibling modules installed on `sys.path` (such as `magnitude_rig.store`, imported by
        `magnitude-references` under `mrig kl`) remain importable."""
        src_dir = Path(__file__).resolve().parent.parent / "src"
        with tempfile.TemporaryDirectory() as directory:
            zip_path = Path(directory) / "agent.zip"
            zip_path.write_bytes(HOST_PACKAGE)
            env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
            env["PYTHONPATH"] = os.pathsep.join([str(zip_path), str(src_dir)])
            result = subprocess.run(
                [sys.executable, "-S", "-c",
                 "import magnitude_rig.host, magnitude_rig.store; "
                 "print(magnitude_rig.host.__file__); print(magnitude_rig.store.__file__)"],
                cwd=directory,
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            host_file, store_file = result.stdout.strip().splitlines()
            self.assertIn("agent.zip", host_file)
            self.assertIn(str(src_dir), store_file)


@unittest.skipUnless(os.name == "posix", "POSIX controller")
class CompilerCacheTests(unittest.TestCase):
    def setUp(self):
        from magnitude_rig.host.cache import LOOPBACK_ENDPOINT

        self.key = "SCCACHE_WEBDAV_ENDPOINT"
        self.remote = Remote("builder", False, False, "Linux", "x86_64", sys.executable,
                             "/rig", "/models", "/agent.zip", {self.key: LOOPBACK_ENDPOINT, "OTHER": "ok"},
                             ("cpu",), True)

    def test_direct_local_and_non_linux_never_open_a_channel(self):
        from dataclasses import replace
        from unittest.mock import patch

        from magnitude_rig.connection import cache_connection
        from magnitude_rig.host.cache import ENDPOINT

        with patch("subprocess.Popen") as ssh:
            for fields in ({"local": True}, {"system": "Darwin"}, {"windows": True},
                           {"env": {}}, {"env": {self.key: ENDPOINT}}):
                remote = replace(self.remote, **fields)
                with cache_connection(remote, self.fail) as configured:
                    self.assertIs(configured, remote)
            ssh.assert_not_called()

    def test_cache_channels_overlap_and_close_on_error(self):
        from unittest.mock import patch

        from magnitude_rig.connection import cache_connection
        from magnitude_rig.host.cache import BIND, PORT
        from magnitude_rig.host.cache_link import READY

        popen = subprocess.Popen
        channels = []

        def ssh(argv, **kwargs):
            forward = argv[argv.index("-R") + 1]
            self.assertTrue(forward.startswith("/tmp/mrig-cache-"))
            self.assertTrue(forward.endswith(f".sock:{BIND}:{PORT}"))
            self.assertEqual(argv[argv.index("-S") + 1], "none")
            process = popen([sys.executable, "-c",
                             f"import sys; print({READY!r}, flush=True); sys.stdin.read()"], **kwargs)
            channels.append((forward, process))
            return process

        with patch("subprocess.Popen", side_effect=ssh), self.assertRaisesRegex(RuntimeError, "stopped"):
            with cache_connection(self.remote, lambda _: None) as first:
                with cache_connection(self.remote, lambda _: None) as second:
                    self.assertIs(first, self.remote)
                    self.assertIs(second, self.remote)
                    self.assertNotEqual(channels[0][0], channels[1][0])
                self.assertEqual(channels[1][1].poll(), 0)
                self.assertIsNone(channels[0][1].poll())
                raise RuntimeError("stopped")
        self.assertEqual(channels[0][1].poll(), 0)

    def test_unreachable_cache_falls_back_without_changing_the_host(self):
        from unittest.mock import patch

        from magnitude_rig.connection import cache_connection

        popen = subprocess.Popen

        def unavailable(argv, **kwargs):
            return popen([sys.executable, "-c", "raise SystemExit(255)"], **kwargs)

        for failure in (unavailable, FileNotFoundError("ssh")):
            with patch("subprocess.Popen", side_effect=failure):
                with cache_connection(self.remote, lambda _: None) as local:
                    self.assertEqual(local.env, {"OTHER": "ok"})
                    self.assertIn(self.key, self.remote.env)


if __name__ == "__main__":
    unittest.main()
