"""Configure the ordinary Cargo cache on Magnitop, outside rig job environments."""

import json
import os
import platform
import re
import shutil
import stat
import subprocess
import tempfile
from contextlib import ExitStack
from pathlib import Path

from . import agent, cache, setup


def _magnitop():
    if platform.system() != "Darwin":
        return False
    name = subprocess.run(["scutil", "--get", "LocalHostName"], capture_output=True, text=True)
    return name.returncode == 0 and name.stdout.strip().casefold() == "magnitop"


def _executable(home):
    directory = home / ".local/bin"
    search = os.pathsep.join((os.environ["PATH"], str(directory), "/opt/homebrew/bin"))
    binary = shutil.which("sccache", path=search)
    if not binary:
        triple, digest = setup.SCCACHE["Darwin", platform.machine()]
        directory.mkdir(parents=True, exist_ok=True)
        setup.install(directory, "mozilla/sccache/releases/download/v0.19.0",
                      f"sccache-v0.19.0-{triple}", digest, "sccache")
        binary = str(directory / "sccache")
    if not agent.supports_webdav(dict(os.environ, MAGNITUDE_SCCACHE=binary)):
        raise RuntimeError(f"expected sccache >= 0.19 with WebDAV support at {binary}")
    return os.path.abspath(binary)


def _merge(path, tables):
    # The controller runs under the evaluation workspace's Python, never the rig's 3.9.
    import tomllib

    original = path.read_bytes() if path.exists() else b""
    text = original.decode()
    expected = tomllib.loads(text)
    for table, settings in tables.items():
        current = expected
        for key in table.split("."):
            current = current.setdefault(key, {})
            if not isinstance(current, dict):
                raise RuntimeError(f"{path}: incompatible [{table}]")
        additions = []
        for key, value in settings.items():
            if key not in current:
                current[key] = value
                additions.append(f"{key} = {json.dumps(value, ensure_ascii=False)}\n")
            elif type(current[key]) is not type(value) or current[key] != value:
                raise RuntimeError(f"{path}: conflicting {table}.{key}")
        if additions:
            lines = "".join(additions)
            header = re.search(r"(?m)^[ \t]*\[\s*" + re.escape(table) +
                               r"\s*\][ \t]*(?:#[^\n]*)?(?:\n|$)", text)
            if header:
                pos = header.end()
                text = text[:pos] + ("" if text[:pos].endswith("\n") else "\n") + lines + text[pos:]
            else:
                text += ("\n\n" if text else "") + f"[{table}]\n" + lines
    # Refuse unsupported layouts (e.g. inline tables) or accidental edits inside strings.
    try:
        if tomllib.loads(text) == expected:
            return original, text.encode()
    except tomllib.TOMLDecodeError:
        pass
    raise RuntimeError(f"{path}: cannot safely extend existing TOML")


def _idle_server():
    # Inspect only the default TCP listener. Per-job Unix sockets are independent.
    result = subprocess.run(["lsof", "-nP", "-iTCP:4226", "-FcT"], capture_output=True, text=True)
    if result.returncode == 1 and not result.stdout and not result.stderr:
        return False
    result.check_returncode()
    lines = result.stdout.splitlines()
    if ([line for line in lines if line.startswith("c")] != ["csccache"]
            or [line for line in lines if line.startswith("TST=")] != ["TST=LISTEN"]):
        raise RuntimeError("default sccache port in use, retry setup when idle")
    processes = subprocess.check_output(["ps", "-ax", "-o", "comm="], text=True)
    if any(Path(line.strip()).name in ("cargo", "rustc") for line in processes.splitlines()):
        raise RuntimeError("Cargo build in progress, retry setup when idle")
    return True


def controller():
    """Install the default wrapper and cache tiers only on the trusted controller."""
    if not _magnitop():
        return ""
    if not agent._cache_reachable():
        raise RuntimeError("Magnitop cannot reach the shared cache")
    home = Path.home()
    binary = _executable(home)
    cargo = home / ".cargo/config.toml"
    legacy = cargo.with_suffix("")
    if legacy.exists():
        if cargo.exists():
            raise RuntimeError("ambiguous Cargo settings: both config and config.toml exist")
        cargo = legacy
    config = home / "Library/Application Support/Mozilla.sccache/config"
    disk = home / "Library/Caches/Mozilla.sccache"
    plans = {
        config: _merge(config, {
            "cache.webdav": {"endpoint": cache.ENDPOINT, "disable_create_dir": True},
            "cache.multilevel": {"chain": ["disk", "webdav"]},
            "cache.disk": {"dir": str(disk), "size": 10 << 30},
        }),
        cargo: _merge(cargo, {"build": {"rustc-wrapper": binary}}),
    }
    changed = [path for path, (old, new) in plans.items() if old != new]
    if not changed:
        return "Magnitop Cargo cache already configured"
    def unchanged(path):
        if path.is_symlink() or (path.read_bytes() if path.exists() else b"") != plans[path][0]:
            raise RuntimeError(f"{path}: refusing to replace linked or changed configuration")

    with ExitStack() as staging:
        targets = {}
        for path in changed:
            unchanged(path)
            path.parent.mkdir(parents=True, exist_ok=True)
            stage = staging.enter_context(tempfile.TemporaryDirectory(dir=path.parent))
            target = Path(stage) / path.name
            target.write_bytes(plans[path][1])
            target.chmod(stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o600)
            targets[path] = target

        # Check immediately before stopping, and never redirect the command to a job socket.
        env = {k: v for k, v in os.environ.items() if not k.startswith("SCCACHE_")}
        restart = config in changed and _idle_server()
        if restart:
            subprocess.run([binary, "--stop-server"], env=env, check=True, timeout=15,
                           capture_output=True)
        try:
            for path in plans:
                unchanged(path)
            for path, target in targets.items():
                target.replace(path)
        finally:
            if restart:
                subprocess.run([binary, "--start-server"], env=env, check=True, timeout=15,
                               capture_output=True)
    return f"Magnitop Cargo cache configured with {cache.ENDPOINT}"
