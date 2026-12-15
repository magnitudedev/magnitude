"""Local setup never touches a developer's actual Cargo or cache state."""

import subprocess
import tomllib

import pytest

from magnitude_rig.host import controller

BINARY = "/opt/homebrew/bin/sccache"


@pytest.fixture
def home(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(controller, "_magnitop", lambda: True)
    monkeypatch.setattr(controller.shutil, "which", lambda name, path: BINARY)
    monkeypatch.setattr(controller.agent, "supports_webdav", lambda env: True)
    monkeypatch.setattr(controller.agent, "_cache_reachable", lambda: True)
    return tmp_path / ".cargo/config.toml", tmp_path / "Library/Application Support/Mozilla.sccache/config"


def test_setup_keeps_unrelated_settings_and_restarts_default_once(home, monkeypatch):
    cargo, config = home
    cargo.parent.mkdir()
    cargo.write_text("[build] # user settings\njobs = 7\n[target.x]\nrustflags = []\n")
    config.parent.mkdir(parents=True)
    config.write_text("[cache.disk]\n# keep me\nsize = 10_737_418_240\n")
    config.chmod(0o640)
    calls = []
    monkeypatch.setenv("SCCACHE_SERVER_UDS", "/tmp/rig.sock")
    monkeypatch.setenv("SCCACHE_SERVER_PORT", "4444")

    def run(cmd, **options):
        calls.append(cmd)
        if cmd[0] == "lsof":
            return subprocess.CompletedProcess(cmd, 0, "csccache\nTST=LISTEN\n")
        assert not any(k.startswith("SCCACHE_") for k in options["env"])
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(controller.subprocess, "run", run)
    monkeypatch.setattr(controller.subprocess, "check_output", lambda *a, **kw: "/bin/bash\n")
    assert controller.cache.ENDPOINT in controller.controller()
    assert tomllib.loads(cargo.read_text()) == {
        "build": {"rustc-wrapper": BINARY, "jobs": 7},
        "target": {"x": {"rustflags": []}},
    }
    assert "# user settings" in cargo.read_text()
    assert "# keep me" in config.read_text()
    assert config.stat().st_mode & 0o777 == 0o640
    assert tomllib.loads(config.read_text())["cache"] == {
        "disk": {"size": 10 << 30, "dir": str(cargo.parents[1] / "Library/Caches/Mozilla.sccache")},
        "multilevel": {"chain": ["disk", "webdav"]},
        "webdav": {"endpoint": controller.cache.ENDPOINT, "disable_create_dir": True},
    }
    before = [p.stat().st_ino for p in home]
    controller.controller()
    assert [p.stat().st_ino for p in home] == before
    assert len(calls) == 3
    assert calls[1:] == [[BINARY, "--stop-server"], [BINARY, "--start-server"]]


@pytest.mark.parametrize("index, contents", [
    (0, '[build]\nrustc-wrapper = "custom"'),
    (1, '[cache.webdav]\nendpoint = "http://somewhere"'),
    (1, '[cache.disk]\nsize = 42'),
    (1, '[cache.multilevel]\nchain = ["webdav"]'),
])
def test_conflicting_setting_blocks_both_updates(home, monkeypatch, index, contents):
    home[index].parent.mkdir(parents=True)
    home[index].write_text(contents)
    monkeypatch.setattr(controller, "_idle_server", lambda: pytest.fail("daemon inspected"))
    with pytest.raises(RuntimeError, match="conflicting"):
        controller.controller()
    assert home[index].read_text() == contents
    assert not home[1 - index].exists()


@pytest.mark.parametrize("sockets, processes", [
    ("csccache\nTST=LISTEN\nTST=ESTABLISHED", ""),
    ("csccache\nTST=LISTEN", "/bin/cargo"),
    ("cother\nTST=LISTEN", ""),
])
def test_busy_or_foreign_listener_is_untouched(home, monkeypatch, sockets, processes):
    def run(cmd, **options):
        assert cmd[0] == "lsof"
        return subprocess.CompletedProcess(cmd, 0, sockets)

    monkeypatch.setattr(controller.subprocess, "run", run)
    monkeypatch.setattr(controller.subprocess, "check_output", lambda *a, **kw: processes)
    with pytest.raises(RuntimeError, match="idle"):
        controller.controller()
    assert not any(path.exists() for path in home)


def test_fresh_install_uses_checked_release_and_leaves_start_to_cargo(home, monkeypatch):
    cargo, config = home
    monkeypatch.setattr(controller.shutil, "which", lambda name, path: None)
    monkeypatch.setattr(controller.platform, "machine", lambda: "arm64")

    def install(directory, release, archive, digest, member):
        triple, expected = controller.setup.SCCACHE["Darwin", "arm64"]
        assert digest == expected and archive.endswith(triple)
        (directory / member).touch()

    def run(cmd, **options):
        assert cmd[0] == "lsof"
        return subprocess.CompletedProcess(cmd, 1, "", "")

    monkeypatch.setattr(controller.setup, "install", install)
    monkeypatch.setattr(controller.subprocess, "run", run)
    controller.controller()
    binary = cargo.parents[1] / ".local/bin/sccache"
    assert binary.exists()
    assert tomllib.loads(cargo.read_text())["build"]["rustc-wrapper"] == str(binary)
    assert config.stat().st_mode & 0o777 == 0o600


def test_other_macs_are_untouched(monkeypatch):
    monkeypatch.setattr(controller.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(controller.subprocess, "run",
                        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, "m4-pro-01\n"))
    monkeypatch.setattr(controller, "_executable", lambda home: pytest.fail("not Magnitop"))
    assert controller.controller() == ""


def test_unreachable_cache_leaves_both_files_untouched(home, monkeypatch):
    monkeypatch.setattr(controller.agent, "_cache_reachable", lambda: False)
    with pytest.raises(RuntimeError, match="cannot reach"):
        controller.controller()
    assert not any(path.exists() for path in home)


def test_edit_during_shutdown_preserves_both_files_and_restarts(home, monkeypatch):
    cargo, config = home
    calls = []

    def run(cmd, **options):
        calls.append(cmd[-1])
        if cmd[-1] == "--stop-server":
            cargo.write_text("[build]\njobs = 4\n")

    monkeypatch.setattr(controller, "_idle_server", lambda: True)
    monkeypatch.setattr(controller.subprocess, "run", run)
    with pytest.raises(RuntimeError, match="changed configuration"):
        controller.controller()
    assert cargo.read_text() == "[build]\njobs = 4\n"
    assert not config.exists()
    assert calls == ["--stop-server", "--start-server"]
