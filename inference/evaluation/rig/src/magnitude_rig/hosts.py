"""The local hosts file: only our choices per host: pools, cache root, model store and host
environment (`env`, applied to every step on that host, e.g. a toolkit location). A host
entry may omit `root` or `models` to use the defaults. `"temperatures": false` declares a host
that exposes no temperature sensors (a cloud VM), whose thermal gate then judges idleness alone.

A host is an ssh alias, or, with `"local": true`, this machine, reached by a subprocess
instead of ssh and otherwise a host like any other. `local` names this machine whether or
not the file lists it; listing it (or putting it in a pool) makes it a placement target.

A host with `"android": {"serial": S}` is an Android device attached to this machine over adb
(`host/android.py`). It is one of this machine's devices: its rig is this machine's (`local`'s
root, model store and holds, so its builds and this machine's measurements never overlap), its
builds cross-compile here with the NDK its `env` names (`ANDROID_NDK_HOME`), and its jobs run
on the device in `root` (default `/data/local/tmp/magnitude-evaluation`). `api` is the NDK API
level its builds target (default 31); `lock`, a file other tools on this machine lock (flock)
while they use the device, which its device holds take too. A run goes to it only when `--host`
names it (or a pool it is in): its numbers are its device's (`Hosts.placeable`).

`~/.magnitude/evaluation/hosts.json` is machine-specific and lives outside every checkout, so
all of a machine's checkouts share it; `hosts.example.json` shows its shape.
Without it, every host gets the built-in defaults and no pools exist. Connection details
come from the user's ssh configuration. OS and architecture are probed on connect, never
stored.
"""

import json
from dataclasses import dataclass
from pathlib import Path

HOSTS_FILE = Path.home() / ".magnitude" / "evaluation" / "hosts.json"
DEFAULT_ROOT = "~/.cache/magnitude-evaluation"
DEFAULT_MODELS = "~/.magnitude/models"
LOCAL = "local"
ANDROID_ROOT = "/data/local/tmp/magnitude-evaluation"
ANDROID_API = 31


@dataclass(frozen=True)
class Android:
    """An Android device attached to this machine over adb, as its hosts file entry declares it."""

    serial: str  # adb's serial for the device
    root: str = ANDROID_ROOT  # the directory on the device its runs use
    api: int = ANDROID_API  # the NDK API level its builds target
    lock: str | None = None  # a file other tools on this machine lock while they use the device


@dataclass(frozen=True)
class HostConfig:
    alias: str
    root: str
    models: str
    env: tuple[tuple[str, str], ...] = ()  # applied to every step on the host; `~` allowed
    local: bool = False  # this machine, reached without ssh
    temperatures: bool = True  # the host exposes temperature sensors the gate must read
    builds: bool = True  # the host may run local cargo builds (`"builds": false` disables)
    android: Android | None = None  # an Android device attached to this machine (`local`'s rig)


@dataclass(frozen=True)
class Hosts:
    defaults: HostConfig
    pools: dict[str, tuple[str, ...]]
    hosts: dict[str, HostConfig]

    @classmethod
    def load(cls, path: Path = HOSTS_FILE) -> "Hosts":
        if not path.is_file():
            return cls(HostConfig("", DEFAULT_ROOT, DEFAULT_MODELS), {}, {})
        data = json.loads(path.read_text())
        defaults = data.get("defaults", {"root": DEFAULT_ROOT, "models": DEFAULT_MODELS})
        entries = data.get("hosts", {})
        machine = entries.get(LOCAL, {})  # this machine's rig, which its Android devices share
        hosts = {}
        for alias, entry in entries.items():
            android = entry.get("android")
            if android is not None:
                if alias == LOCAL or not {"root", "models", "local"}.isdisjoint(entry):
                    raise ValueError(f"{alias}: an Android host's rig is this machine's ({LOCAL}'s root and "
                                     "models); its own `root` is in `android`")
                hosts[alias] = HostConfig(
                    alias, machine.get("root", defaults["root"]), machine.get("models", defaults["models"]),
                    tuple(entry.get("env", {}).items()), True, entry.get("temperatures", True),
                    entry.get("builds", True), Android(**android),
                )
                continue
            hosts[alias] = HostConfig(
                alias,
                entry.get("root", defaults["root"]),
                entry.get("models", defaults["models"]),
                tuple(entry.get("env", {}).items()),
                entry.get("local", alias == LOCAL),
                entry.get("temperatures", True),
                entry.get("builds", True),
            )
        pools = {name: tuple(members) for name, members in data.get("pools", {}).items()}
        overlap = pools.keys() & hosts.keys()
        if overlap:
            raise ValueError(f"names are both a pool and a host: {sorted(overlap)}")
        return cls(HostConfig("", defaults["root"], defaults["models"]), pools, hosts)

    def host(self, alias: str) -> HostConfig:
        if alias in self.hosts:
            return self.hosts[alias]
        return HostConfig(alias, self.defaults.root, self.defaults.models, local=alias == LOCAL)

    def resolve(self, name: str) -> tuple[HostConfig, ...]:
        """A pool's members, or the single named host."""
        if name in self.pools:
            return tuple(self.host(alias) for alias in self.pools[name])
        return (self.host(name),)

    def known(self) -> tuple[str, ...]:
        """Every listed host alias, pool members included, in file order."""
        aliases = dict.fromkeys(self.hosts)
        for members in self.pools.values():
            aliases.update(dict.fromkeys(members))
        return tuple(aliases)

    def placeable(self) -> tuple[HostConfig, ...]:
        """The hosts a run is placed among when no `--host` names any: every listed host but the
        Android ones, which measure their device only when named."""
        return tuple(config for config in map(self.host, self.known()) if config.android is None)
