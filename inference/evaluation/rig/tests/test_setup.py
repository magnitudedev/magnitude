"""Setup publishes only checked binaries and serves the cache to explicit clients."""

import hashlib
import io
import tarfile
from unittest.mock import MagicMock

import pytest

from magnitude_rig.host import setup


def test_release_install_checks_before_publication_and_never_overwrites(monkeypatch, tmp_path):
    data = io.BytesIO()
    binary = b"#!/bin/sh\necho mock\n"
    with tarfile.open(fileobj=data, mode="w:gz") as package:
        member = tarfile.TarInfo("release/bin/mold")
        member.size = len(binary)
        package.addfile(member, io.BytesIO(binary))
    payload = data.getvalue()
    digest = hashlib.sha256(payload).hexdigest()
    check_output = setup.subprocess.check_output
    monkeypatch.setattr(setup.subprocess, "check_output",
                        lambda argv: payload if argv[0] == "curl" else check_output(argv))
    with pytest.raises(ValueError, match="digest mismatch"):
        setup.install(tmp_path, "url", "release", "invalid", "bin/mold")
    assert not list(tmp_path.iterdir())
    setup.install(tmp_path, "url", "release", digest, "bin/mold")
    target = tmp_path / "mold"
    assert target.read_bytes() == binary
    target.write_bytes(b"existing")
    with pytest.raises(FileExistsError):
        setup.install(tmp_path, "url", "release", digest, "bin/mold")
    assert target.read_bytes() == b"existing"


def test_cache_service_rerun_preserves_live_process(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(setup.cache, "BIND", "127.0.0.1")
    commands = []

    def run(argv, check):
        commands.append(argv)
        if fail and "is-active" in argv:
            raise setup.subprocess.CalledProcessError(3, argv)

    fail = False
    monkeypatch.setattr(setup.subprocess, "run", run)
    monkeypatch.setattr(setup.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"{}"))
    setup.serve(["100.88.137.6"])
    unit = tmp_path / ".config/systemd/user/mrig-cache.service"
    assert "--allow 100.88.137.6" in unit.read_text()
    assert f"--allow {setup.cache.BIND}" in unit.read_text()
    assert commands[-2][-2:] == ["restart", unit.name]
    setup.serve(["100.88.137.6"])
    assert commands[-2][-2:] == ["start", unit.name]

    # Interrupted after writing the new unit but before confirming the process.
    fail = True
    with pytest.raises(setup.subprocess.CalledProcessError):
        setup.serve(["100.88.137.7"])
    fail = False
    setup.serve(["100.88.137.7"])
    assert commands[-2][-2:] == ["restart", unit.name]
    assert "--allow 100.88.137.6" in unit.read_text()
    assert "--allow 100.88.137.7" in unit.read_text()
    setup.serve(["100.88.137.7"], replace=True)
    assert "--allow 100.88.137.6" not in unit.read_text()


def test_wrong_cache_host_fails_before_installation(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    socket = MagicMock()
    socket.return_value.__enter__.return_value.bind.side_effect = OSError("not local")
    monkeypatch.setattr(setup.socket, "socket", socket)
    with pytest.raises(OSError):
        setup.serve(["100.88.137.6"])
    assert not list(tmp_path.iterdir())


def test_build_tools_require_effective_runtime_support(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", "/bin")
    monkeypatch.setattr(setup.platform, "system", lambda: "Linux")
    monkeypatch.setattr(setup.shutil, "which", lambda name: "/bin/" + name)
    monkeypatch.setattr(setup.subprocess, "run", lambda argv, check: None)
    monkeypatch.setattr(setup.agent, "supports_webdav", lambda env: False)
    with pytest.raises(RuntimeError, match="WebDAV"):
        setup.build_tools()
    monkeypatch.setattr(setup.agent, "supports_webdav", lambda env: True)
    monkeypatch.setattr(setup.agent, "mold_version", lambda env: "")
    with pytest.raises(RuntimeError, match="did not select mold"):
        setup.build_tools()


def test_setup_seeds_private_registry_and_keeps_cargo_databases_independent(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / "aligned"
    monkeypatch.setattr(setup, "CARGO_HOME", home)
    original = tmp_path / ".cargo"
    sparse = original / "registry/index" / setup.SPARSE
    archives = original / "registry/cache" / setup.SPARSE
    for path in (sparse, archives):
        path.mkdir(parents=True)
    (sparse / "config.json").write_text("{}")
    (archives / "probe.crate").write_bytes(b"crate")
    (original / ".global-cache").write_bytes(b"sqlite")
    assert setup.aligned_cargo_home({}) is None
    assert setup.aligned_cargo_home({}, prepare=True) == str(home)
    assert setup.aligned_cargo_home({}) == str(home)
    assert (home / "registry/index" / setup.SPARSE / "config.json").read_text() == "{}"
    archive = home / "registry/cache" / setup.SPARSE / "probe.crate"
    assert archive.read_bytes() == b"crate" and not archive.samefile(archives / "probe.crate")
    assert not (home / ".global-cache").exists()
    assert (home / "registry/src").resolve() == home / "registry/src"
    (home / ".global-cache").write_bytes(b"own")
    assert setup.aligned_cargo_home({}, prepare=True) == str(home)
    assert (home / ".global-cache").read_bytes() == b"own"
    (original / "config.toml").write_text("[net]\noffline = true")
    assert setup.aligned_cargo_home({}) is None


@pytest.mark.parametrize("custom", ["config", "config.toml", "credentials", "credentials.toml", "git",
                                    "registry/index/alternate"])
def test_registry_setup_leaves_custom_homes_untouched(tmp_path, monkeypatch, custom):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / "aligned"
    monkeypatch.setattr(setup, "CARGO_HOME", home)
    assert setup.aligned_cargo_home({"CARGO_HOME": "/custom"}, prepare=True) is None
    assert setup.aligned_cargo_home({"CARGO_REGISTRIES_CUSTOM_INDEX": "x"}, prepare=True) is None
    path = tmp_path / ".cargo" / custom
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    assert setup.aligned_cargo_home({}, prepare=True) is None
    assert not home.exists()


@pytest.mark.parametrize("kind", ["public", "symlink", "foreign", "occupied"])
def test_registry_setup_never_takes_over_unsafe_paths(tmp_path, monkeypatch, kind):
    monkeypatch.setenv("HOME", str(tmp_path))
    home = tmp_path / "aligned"
    monkeypatch.setattr(setup, "CARGO_HOME", home)
    other = tmp_path / "other"
    other.mkdir(mode=0o700)
    if kind == "symlink":
        home.symlink_to(other)
    else:
        home.mkdir(mode=0o700)
        if kind == "public":
            home.chmod(0o755)
        if kind == "foreign":
            monkeypatch.setattr(setup.os, "getuid", lambda: home.stat().st_uid + 1)
        if kind == "occupied":
            (home / "owned").touch()
    assert setup.aligned_cargo_home({}, prepare=True) is None
    assert not (home / "registry").exists()


def test_setup_publishes_readiness_only_after_success(monkeypatch, tmp_path):
    ready = tmp_path / "rig/ready.json"
    ready.parent.mkdir()
    ready.write_text("old")
    monkeypatch.setattr(setup.agent, "user_tool_path", lambda: None)
    monkeypatch.setattr(setup.subprocess, "check_output", lambda argv, text: "ok")

    def fail():
        assert not ready.exists()
        raise RuntimeError("install failed")

    monkeypatch.setattr(setup, "build_tools", fail)
    with pytest.raises(RuntimeError, match="install failed"):
        setup.provision(tmp_path)
    assert not ready.exists()
    monkeypatch.setattr(setup, "build_tools", lambda: None)
    setup.provision(tmp_path)
    assert ready.read_text().endswith("Z\n")


@pytest.mark.parametrize("address", ["100.88.137.6", "127.0.0.1", "172.17.0.2", None])
def test_route_uses_only_the_local_tailscale_source_without_sending_packets(monkeypatch, address):
    socket = MagicMock()
    route = socket.return_value.__enter__.return_value
    if address:
        route.getsockname.return_value = address, 1234
    else:
        route.connect.side_effect = OSError("no route")
    monkeypatch.setattr(setup.socket, "socket", socket)
    assert setup.route_ip() == (address if address == "100.88.137.6" else None)
    socket.assert_called_once_with(setup.socket.AF_INET, setup.socket.SOCK_DGRAM)
    route.connect.assert_called_once_with((setup.cache.BIND, setup.cache.PORT))
    route.send.assert_not_called()
    route.sendto.assert_not_called()


@pytest.fixture
def fleet(monkeypatch):
    from magnitude_rig import cli
    from magnitude_rig.host import controller
    from magnitude_rig.hosts import HostConfig, Hosts

    configs = {name: HostConfig(name, "/root", "/models") for name in ("mac", "linux", "sparky", "down")}
    hosts = Hosts(configs["linux"], {"builders": ("mac", "linux")}, configs)
    calls = []

    def provision(config):
        if config.alias == "down":
            raise cli.HostError("offline")
        return "ready", "100.80.1.2" if config.alias == "mac" else None

    def deploy(host, clients, *, replace):
        calls.append((host.alias, clients, replace))
        return "healthy"

    monkeypatch.setattr(Hosts, "load", lambda: hosts)
    monkeypatch.setattr(cli, "setup", provision)
    monkeypatch.setattr(cli, "setup_cache", deploy)
    monkeypatch.setattr(setup, "route_ip", lambda: "100.88.137.6")
    monkeypatch.setattr(controller, "controller", lambda: calls.append("controller"))
    return cli, hosts, calls


def test_setup_enrolls_successful_clients_and_controller_after_server_is_ready(fleet):
    cli, hosts, calls = fleet
    args = cli.parser().parse_args(["setup", "builders", "down"])
    assert args.handler(args) == 1
    assert calls == [("sparky", {"100.80.1.2", "100.88.137.6"}, False), "controller"]
    hosts.hosts.pop("sparky")
    calls.clear()
    args = cli.parser().parse_args(["setup", "mac"])
    assert args.handler(args) == 0
    assert not calls


def test_admin_allowlist_is_explicit_and_never_enrolls_implicitly(fleet):
    cli, _, calls = fleet
    args = cli.parser().parse_args(["setup", "sparky", "--cache-client", "100.90.0.1"])
    assert args.handler(args) == 0
    assert calls == [("sparky", {"100.90.0.1"}, True)]


def test_failed_cache_deployment_leaves_controller_untouched(fleet, monkeypatch):
    cli, _, calls = fleet
    monkeypatch.setattr(cli, "setup_cache", MagicMock(side_effect=cli.HostError("unreachable")))
    args = cli.parser().parse_args(["setup", "linux"])
    assert args.handler(args) == 1
    assert not calls


def test_only_magnitops_managed_wrapper_is_safe_to_supersede(tmp_path, monkeypatch):
    from magnitude_rig.host import controller

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(setup, "CARGO_HOME", tmp_path / "aligned")
    monkeypatch.setattr(controller, "_magnitop", lambda: True)
    monkeypatch.setattr(setup.shutil, "which", lambda name, **kwargs: "/opt/homebrew/bin/sccache")
    cargo = tmp_path / ".cargo"
    cargo.mkdir()
    config = cargo / "config.toml"
    wrapper = '[build]\nrustc-wrapper = "/opt/homebrew/bin/sccache"\n'
    config.write_text(wrapper)
    assert setup.aligned_cargo_home({}, prepare=True) == str(tmp_path / "aligned")
    for other in [wrapper + "jobs = 2\n", wrapper.replace("sccache", "custom"), "invalid"]:
        config.write_text(other)
        assert setup.aligned_cargo_home({}) is None
    config.write_text(wrapper)
    monkeypatch.setattr(controller, "_magnitop", lambda: False)
    assert setup.aligned_cargo_home({}) is None


def test_no_controller_route_still_enrolls_remote_builder(fleet, monkeypatch):
    cli, _, calls = fleet
    monkeypatch.setattr(setup, "route_ip", lambda: None)
    args = cli.parser().parse_args(["setup", "builders"])
    assert args.handler(args) == 0
    assert calls == [("sparky", {"100.80.1.2"}, False)]
