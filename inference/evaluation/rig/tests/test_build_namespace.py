"""Controller-side tests of the Linux view. Never start privileged commands."""

import json
import os
from types import SimpleNamespace

import pytest

from magnitude_rig.host import build_namespace as ns


@pytest.fixture
def home(tmp_path, monkeypatch):
    root = tmp_path.resolve() / "cargo"
    root.mkdir(mode=0o700)
    monkeypatch.setattr(ns, "CARGO_HOME", root)
    monkeypatch.setattr(ns, "CHECKOUT", str(root / "checkout"))
    monkeypatch.setattr(ns, "_RUNTIME", str(root / "build-runtime"))
    monkeypatch.setattr(ns.sys, "platform", "linux")
    return root


def test_probe_requires_private_empty_directories_and_actual_isolation(home, monkeypatch):
    calls = []

    def run(argv, **options):
        calls.append(argv)
        return SimpleNamespace(returncode=0 if len(calls) == 1 else 1)

    monkeypatch.setattr(ns.subprocess, "run", run)
    # A root runner is ineligible. Simulate an ordinary account for this test.
    if not os.getuid():
        monkeypatch.setattr(ns.os, "getuid", lambda: 1000)
        monkeypatch.setattr(ns, "_private_directory", lambda path: not path.is_symlink())
    assert ns.available()
    assert calls[0][:3] == ["/usr/bin/sudo", "-n", "/usr/bin/unshare"]
    assert "--kill-child" in calls[0] and "socket.recv_fds" in calls[0][-1]
    assert not ns.available()  # privilege denied, keep the original checkout
    (home / "checkout").rmdir()
    (home / "checkout").symlink_to(home)
    assert not ns.available()
    (home / "checkout").unlink()
    (home / "checkout").mkdir(mode=0o700)
    (home / "checkout/file").touch()
    assert not ns.available()
    (home / "checkout/file").unlink()
    (home / ".cargo").mkdir()
    assert not ns.available()
    monkeypatch.setattr(ns.sys, "platform", "darwin")
    assert not ns.available()
    assert len(calls) == 2


def test_launch_uses_static_system_helper_and_transfers_build_data_on_stdin():
    args = ["cargo", "build", "--release", "--features=a,b"]
    env = {"CARGO_BUILD_RUSTFLAGS": "-Ctarget-cpu=example"}
    cmd, privileged, data = ns.launch("/rig/agent.zip", "/rig/tree with spaces", args, env)
    assert cmd[cmd.index("--propagation") + 1] == "private"
    assert "--mount" in cmd and "--pid" in cmd and "--mount-proc" in cmd
    assert "--kill-child" in cmd and "/rig/tree with spaces" in cmd
    assert cmd[-5:] == ["/usr/bin/python3", "-I", "-S", "/rig/agent.zip", ns.MODULE]
    assert "setpriv" in ns._MOUNT and "--no-new-privs" in ns._MOUNT
    assert env.keys().isdisjoint(privileged)
    assert args[-1] not in cmd and json.loads(data) == [args, env]


@pytest.mark.parametrize("case", ["online", "disconnected", "startup_failed", "build_error"])
def test_daemon_lifetime_is_scoped_to_one_private_view(home, monkeypatch, case):
    (home / "checkout/src").mkdir(parents=True)
    monkeypatch.chdir(home)
    monkeypatch.setattr(ns.os, "getuid", lambda: 1000)
    monkeypatch.setattr(ns.os, "getpid", lambda: 1)
    env = {"MAGNITUDE_LOCAL_CHECKOUT": ns.CHECKOUT, "SCCACHE_SERVER_UDS": "shared",
           "SCCACHE_DIR": "shared", "SCCACHE_MULTILEVEL_CHAIN": "disk,webdav"}
    if case != "disconnected":
        env["SCCACHE_WEBDAV_ENDPOINT"] = "http://127.0.0.1:7789"
    operations = []

    def cache(binary, op, child):
        assert child["SCCACHE_SERVER_UDS"] == ns._RUNTIME + "/server.sock"
        assert "SCCACHE_MULTILEVEL_CHAIN" not in child and "SCCACHE_DIR" not in child
        operations.append(op)
        return case != "startup_failed"

    def cargo(args, env, **options):
        assert os.getcwd() == env["PWD"] == ns.CHECKOUT + "/src"
        assert (env.get("MAGNITUDE_SCCACHE") == "0") == (case in ("disconnected", "startup_failed"))
        if case == "build_error":
            raise OSError("failed to start Cargo")
        return SimpleNamespace(returncode=101)

    monkeypatch.setattr(ns, "_cache", cache)
    monkeypatch.setattr(ns.subprocess, "run", cargo)
    if case == "build_error":
        with pytest.raises(OSError, match="failed to start"):
            ns.supervise(["cargo"], env)
    else:
        assert ns.supervise(["cargo"], env) == 101
    assert operations == {"disconnected": [], "startup_failed": ["--start-server"]}.get(
        case, ["--start-server", "--stop-server"]
    )


def test_lost_view_cannot_silently_fall_back_to_another_checkout(home, monkeypatch):
    (home / "checkout").mkdir()
    monkeypatch.setattr(ns.os, "getpid", lambda: 1)
    monkeypatch.setattr(ns.os, "getuid", lambda: 1000)
    with pytest.raises(RuntimeError, match="not installed"):
        ns.supervise(["cargo"], {"MAGNITUDE_LOCAL_CHECKOUT": str(home)})


def test_namespace_does_not_start_without_the_queued_leases(monkeypatch):
    import socket

    monkeypatch.setattr(ns, "supervise", lambda *_: pytest.fail("started without the lease"))
    with pytest.raises(RuntimeError, match="no checkout lease"), ns.channel([]):
        pytest.fail("empty lease channel")
    reader, writer = socket.socketpair()
    with reader, writer, reader.makefile("rb") as stream:
        writer.sendall(b"\x01[[], {}]")
        writer.shutdown(socket.SHUT_WR)
        with pytest.raises(RuntimeError, match="lost its checkout lease"):
            ns.receive(stream)
