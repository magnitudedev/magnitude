"""Provision per-user build tools and private shared cache for mrig setup."""

import argparse
import hashlib
import io
import ipaddress
import json
import os
import platform
import shutil
import socket
import stat
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from importlib.resources import files
from pathlib import Path

from . import agent, cache

MODULE = "magnitude_rig.host.setup"

# SHA-256 digests of the upstream release archives, including the target architecture.
SCCACHE = {
    ("Darwin", "arm64"): ("aarch64-apple-darwin", "a35a0b7d622618774bc1bb8102d72562dfb21e619f88b153b370d7f89bc286af"),
    ("Linux", "x86_64"): ("x86_64-unknown-linux-musl", "aa73c7270c997894038c0d8f0d297865f57569e1687883322bc431713d4bb9dd"),
    ("Linux", "aarch64"): ("aarch64-unknown-linux-musl", "3e47fc4a71b1ddd1b4294a0de9d34498922fdf41e3cd0bda5df3954e3d6deb9d"),
}
MOLD = {
    "aarch64": "52c759d3689babaea4c42af2f31062a74ab83e17ffb5a8090232534c67b70577",
    "x86_64": "6c90d4a474c7c0409dfb575be03a5345878ac14fdba18de8b40fa58c60121189",
}


def install(directory, release, archive, digest, member):
    """Publish only the selected executable, never replacing an existing installation."""
    url = f"https://github.com/{release}/{archive}.tar.gz"
    data = subprocess.check_output(["curl", "-fsSL", "--max-time", "60", url])
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"release digest mismatch: {url}")
    target = directory / Path(member).name
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as package:
        with tempfile.TemporaryDirectory(dir=directory) as staging:
            executable = Path(staging) / target.name
            with package.extractfile(f"{archive}/{member}") as source:
                executable.write_bytes(source.read())
            executable.chmod(0o755)
            subprocess.check_output([executable, "--version"])
            os.link(executable, target)


# sccache hashes rustc's physical working directory, including the registry
# path, even after --remap-path-prefix. Keep all Cargo state private per rig.
CARGO_HOME = Path("/Users/Shared/mrig-cargo" if platform.system() == "Darwin" else "/var/cache/mrig-cargo")
SPARSE = "index.crates.io-1949cf8c6b5b557f"


def _private_directory(path):
    info = path.lstat()
    return stat.S_ISDIR(info.st_mode) and info.st_uid == os.getuid() and stat.S_IMODE(info.st_mode) == 0o700


def _create_home(path):
    try:
        path.mkdir(mode=0o700)
    except PermissionError:
        if platform.system() != "Linux":
            return False
        # Exclusive mkdir under /var/cache. Never chmod/chown a pre-existing path.
        if not shutil.which("sudo") or subprocess.run(
            ["sudo", "-n", "mkdir", "-m", "700", str(path)]
        ).returncode:
            return False
        subprocess.run(["sudo", "-n", "chown", f"{os.getuid()}:{os.getgid()}", str(path)], check=True)
    return True


def custom_config(home):
    """Only Magnitop's managed wrapper is redundant under mrig's own Rust wrappers."""
    configs = [home / name for name in ("config", "config.toml") if os.path.lexists(home / name)]
    if not configs:
        return False
    if home != Path.home() / ".cargo" or len(configs) != 1 or configs[0].is_symlink():
        return True
    from . import controller

    if not controller._magnitop():
        return True
    try:
        import tomllib

        config = tomllib.loads(configs[0].read_text())
    except (ImportError, OSError, ValueError):
        return True
    return config != {"build": {"rustc-wrapper": shutil.which("sccache")}}


def aligned_cargo_home(env, *, prepare=False):
    """Opt into a common physical registry path only for plain crates.io homes.
    Setup seeds independent compressed archives and sparse metadata. Cargo
    unpacks its own sources and manages its own locks, database and GC."""
    original = Path.home() / ".cargo"
    if "CARGO_HOME" in env or any(name.startswith(("CARGO_REGISTRIES_", "CARGO_REGISTRY_")) for name in env):
        return None
    exists = os.path.lexists(CARGO_HOME)
    if not exists and not prepare:
        return None
    if exists and not _private_directory(CARGO_HOME):
        return None
    for home in (original, CARGO_HOME):
        if custom_config(home) or any(os.path.lexists(home / name) for name in ("credentials", "credentials.toml")):
            return None
    if (original / "git").exists():
        return None
    for kind in ("cache", "index"):
        directory = original / "registry" / kind
        if directory.is_dir() and any(p.name != SPARSE or p.is_symlink() for p in directory.iterdir()):
            return None

    if not exists and (not _create_home(CARGO_HOME) or not _private_directory(CARGO_HOME)):
        return None
    registry = CARGO_HOME / "registry"
    if not os.path.lexists(registry):
        if not prepare or any(CARGO_HOME.iterdir()):
            return None
        # Publish only a complete seed. Nothing under the user's Cargo home
        # is modified, and no config, credentials or SQLite files are copied.
        with tempfile.TemporaryDirectory(dir=CARGO_HOME) as stage:
            for kind in ("cache", "index"):
                source = original / "registry" / kind / SPARSE
                if source.is_dir():
                    dest = Path(stage) / kind
                    dest.mkdir()
                    subprocess.run(["rsync", "-rt", str(source), str(dest)], check=True)
            (Path(stage) / "src").mkdir()
            os.rename(stage, registry)
    if not _private_directory(registry) or not (registry / "src").is_dir():
        return None
    if any((registry / kind).is_symlink() for kind in ("src", "index", "cache")):
        return None
    return str(CARGO_HOME)


def build_tools():
    directory = Path.home() / ".local/bin"
    directory.mkdir(parents=True, exist_ok=True)
    system, machine = platform.system(), platform.machine()
    if not shutil.which("sccache"):
        triple, digest = SCCACHE[system, machine]
        install(directory, "mozilla/sccache/releases/download/v0.19.0",
                f"sccache-v0.19.0-{triple}", digest, "sccache")
    subprocess.run(["sccache", "--version"], check=True)
    if not agent.supports_webdav(dict(os.environ)):
        raise RuntimeError("expected sccache >= 0.19 with WebDAV support")
    if system == "Linux":
        if not shutil.which("mold"):
            install(directory, "rui314/mold/releases/download/v3.0.0",
                    f"mold-3.0.0-{machine}-linux", MOLD[machine], "bin/mold")
        if not shutil.which("ld.mold"):
            (directory / "ld.mold").symlink_to(shutil.which("mold"))
        version = agent.mold_version(dict(os.environ))
        if not version:
            raise RuntimeError("cc -fuse-ld=mold did not select mold")
        print(version)
    if (system, machine) in {("Linux", "x86_64"), ("Darwin", "arm64")}:
        home = aligned_cargo_home(os.environ, prepare=True)
        print(f"Cargo registry: {home or 'user default'}")
        if home and (system == "Darwin" or os.getuid() == 0):
            from .checkout_projection import prepare
            prepare()


def route_ip():
    """Ask the kernel for the source address to Sparky. UDP connect sends no packet."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
            route.connect((cache.BIND, cache.PORT))
            address = ipaddress.IPv4Address(route.getsockname()[0])
    except OSError:
        return None
    return str(address) if address in ipaddress.ip_network("100.64.0.0/10") else None


def provision(root):
    """Only a successful setup may publish the host's placement marker."""
    import fcntl

    rig = root / "rig"
    rig.mkdir(exist_ok=True)
    ready = rig / "ready.json"
    with (rig / "setup.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ready.unlink(missing_ok=True)
        agent.user_tool_path()
        for tool in ("cargo", "rustc", "uv", "rsync"):
            version = subprocess.check_output([tool, "--version"], text=True).splitlines()[0]
            print(f"{tool}: {version}", flush=True)
        build_tools()
        ready.write_text(datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ\n"))
        print("ready")


def serve(clients, *, replace=False):
    """Keep the cache independent of SSH logins and versioned mrig deployment zips."""
    import fcntl

    with socket.socket() as probe:
        probe.bind((cache.BIND, 0))
    app = Path.home() / ".local/share/mrig/cache.py"
    app.parent.mkdir(parents=True, exist_ok=True)
    # Serialize deployments. A file copy alone cannot tell us what systemd is running.
    with app.with_suffix(".generation").open("a+b") as marker:
        fcntl.flock(marker, fcntl.LOCK_EX)
        _deploy(app, clients, marker, replace)


def _deploy(app, clients, marker, replace):
    unit = Path.home() / ".config/systemd/user/mrig-cache.service"
    allowed = set(clients) | {cache.BIND}
    # The unit is the sole allowlist. Merge under the generation lock so concurrent
    # setups of disjoint pools cannot silently evict one another or offline clients.
    if unit.exists() and not replace:
        command = next(line for line in unit.read_text().splitlines() if line.startswith("ExecStart="))
        allowed.update(cache.private_ip(value) for value in command.split(" --allow ")[1:])
    allow = " ".join(f"--allow {ip}" for ip in sorted(allowed))
    service = f"""[Unit]
Description=mrig shared compiler cache
StartLimitIntervalSec=0
[Service]
ExecStart=/usr/bin/python3 %h/.local/share/mrig/cache.py --directory %h/.cache/mrig-webdav {allow}
Restart=on-failure
RestartSec=5
UMask=0077
NoNewPrivileges=yes
[Install]
WantedBy=default.target
"""
    targets = ((app, files(__package__).joinpath("cache.py").read_bytes()), (unit, service.encode()))
    generation = hashlib.sha256(b"\0".join(contents for _, contents in targets)).digest()
    marker.seek(0)
    changed = marker.read() != generation or any(
        not path.exists() or path.read_bytes() != data for path, data in targets
    )
    if changed:
        marker.truncate(0)
        for target, contents in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=target.parent) as stage:
                path = Path(stage) / target.name
                path.write_bytes(contents)
                path.replace(target)
    subprocess.run(["loginctl", "--no-ask-password", "enable-linger"], check=True)
    ctl = ["systemctl", "--user"]
    subprocess.run([*ctl, "daemon-reload"], check=True)
    subprocess.run([*ctl, "enable", unit.name], check=True)
    subprocess.run([*ctl, "restart" if changed else "start", unit.name], check=True)
    for attempt in range(20):
        try:
            with urllib.request.urlopen(cache.ENDPOINT + "/health", timeout=2) as response:
                status = response.read().decode()
                subprocess.run([*ctl, "is-active", "--quiet", unit.name], check=True)
                if changed:
                    marker.write(generation)
                print(status)
                return
        except urllib.error.URLError:
            if attempt == 19:
                raise
            time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("provision").add_argument("root", type=Path)
    service = actions.add_parser("serve")
    service.add_argument("--replace", action="store_true")
    service.add_argument("clients", nargs="*", type=cache.private_ip)
    args = parser.parse_args()
    if args.action == "provision":
        provision(args.root)
        print(json.dumps({"client": route_ip()}))
    else:
        serve(args.clients, replace=args.replace)


if __name__ == "__main__":
    main()
