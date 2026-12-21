"""An Android device attached over adb to the machine its rig runs on (a host with `android` in
the hosts file, `hosts.py`): everything the rig's host commands do with it.

The device is one of that machine's devices. The rig there (its root, holds, checkouts, model
store) is the machine's own; the device keeps only what its jobs run with, under its `root`,
which mirrors the rig's paths: the rig root's `R/x` is the device's `root/x`, the model store's
`M/x` its `root/models/x` (`Device.place`). adb reaches it by its serial, over USB or the
network alike.

A job whose executable is a device build runs through `run`, its command line and its own
environment in device paths. Before it starts, nothing else of ours runs on the device (a
process of the device's root left by a job killed outright is ended, and what the device
mirrors of runs, outputs and checkouts the rig here no longer has is removed: device jobs run
only under a device hold, so no other is live), every file it names that exists here is pushed
to its place there (a JSON file with the paths it names in device paths, and every file those
name), and each directory it names is made there. It runs in a shell of its own on the device
(`HOME` and `TMPDIR` the device's own), its output passed through; once it exits, its run
directory comes back here, merged into the job's, with each file it names that was not here
before it ran (one it was told to write, as a tuning record), and its exit code is the
command's. Stopped
(SIGTERM), it ends the device process first. A large file pushed is kept on the device with its
identity here (size and modification time) beside it, so later jobs push only what changed; it
is pushed aside and moved into place, so an interrupted push is never taken for the file. A
device that goes away fails the job saying so (`GONE`), never as the job's own exit.

Every host command finds the device in its environment (`ENV`, set for every step of an Android
host by the engine), so `facts`, `probe`, `gate` and `record` describe and sample the device,
not the machine it hangs from: its facts from its properties and `/proc`, its temperatures from
its thermal HAL (`dumpsys thermalservice`: the `shell` domain may not read the thermal zones),
its load and memory from `/proc`.

Standard library only (Python 3.9+), as the rest of the host package.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

from .agent import ANDROID as ENV  # the device every host command of an Android host works with
from .agent import adb_unreached
from .probes import Gone, Reading

TRIPLE = "aarch64-linux-android"  # the target its builds compile for
SIDECAR = ".mrig"  # beside a large pushed file: its identity here when pushed (`identity`)
WHOLE = 1 << 20  # files up to this size are pushed every time, whole
TERMINATE_GRACE_SECONDS = 5.0
GONE = 69  # a job's exit when its device went away (EX_UNAVAILABLE), never the job's own
# The thermal HAL's temperature types (`android.os.Temperature`) that are temperatures of the
# device's own parts, by the gate's groups; the rest are virtual sensors, forecasts and limits.
TEMPERATURE_GROUPS = {0: "cpu", 1: "gpu", 2: "other", 3: "other", 9: "other", 10: "other", 13: "other"}
TYPE_NAMES = {0: "cpu", 1: "gpu", 2: "battery", 3: "skin", 9: "npu", 10: "tpu", 13: "soc"}
# `PowerManager`'s thermal status levels: the device's own throttling state.
STATUS = ("nominal", "light", "moderate", "severe", "critical", "emergency", "shutdown")
MARK = "@@mrig@@"


class DeviceGone(Gone):
    """adb no longer reaches the device."""


@dataclass(frozen=True)
class Device:
    serial: str
    root: str  # the device's directory for the rig's runs
    rig: str  # the rig root on the machine the device is attached to
    models: str  # the model store there
    strip: Optional[str] = None  # the NDK's llvm-strip there, for the executables pushed (`Pushed`)

    @classmethod
    def from_env(cls, env=None) -> Optional["Device"]:
        """The device this process works with; None on any other host."""
        text = (os.environ if env is None else env).get(ENV)
        return None if not text else cls(**json.loads(text))

    def to_env(self) -> str:
        return json.dumps(asdict(self), sort_keys=True)

    def mirrors(self) -> List[Tuple[str, str]]:
        """Each path here the device mirrors and where, the longer first."""
        pairs = [(self.rig, self.root), (self.models, self.root + "/models")]
        return sorted(pairs, key=lambda pair: -len(pair[0]))

    def place(self, path: str) -> str:
        """`path` on the device: a path in the rig root or model store at its mirror there; any
        other text unchanged."""
        for here, there in self.mirrors():
            if path == here or path.startswith(here + "/"):
                return there + path[len(here):]
        return path

    def argument(self, text: str) -> str:
        """An argument in device paths: a path, or the value of `--option=path`."""
        if "=" in text and not os.path.isabs(text):
            name, value = text.split("=", 1)
            return name + "=" + self.place(value)
        return self.place(text)

    def adb(self, *arguments: str) -> List[str]:
        return ["adb", "-s", self.serial, *arguments]

    def shell(self, script: str, timeout: float = 120) -> Tuple[int, str, str]:
        """Run `script` in the device's shell: its exit code, output and errors. A device adb no
        longer reaches raises `DeviceGone`."""
        try:
            result = subprocess.run(self.adb("shell", script), check=False, capture_output=True, text=True,
                                    errors="replace", timeout=timeout)
        except subprocess.TimeoutExpired as error:
            raise DeviceGone("adb shell did not answer in %.0f s" % timeout) from error
        if result.returncode != 0 and not attached(self.serial):
            raise DeviceGone("adb no longer reaches device %s: %s" % (self.serial, result.stderr.strip()))
        return result.returncode, result.stdout, result.stderr

    def check(self, script: str, timeout: float = 120) -> str:
        code, stdout, stderr = self.shell(script, timeout)
        if code != 0:
            raise OSError("adb shell `%s` exited %d: %s" % (script[:120], code, stderr.strip()))
        return stdout


def tools(ndk: str, system: str) -> str:
    """The NDK's directory of prebuilt tools on a machine whose OS is `system`
    (`platform.system()`), by which the NDK names them (x86-64 on every Mac)."""
    return "%s/toolchains/llvm/prebuilt/%s-x86_64/bin" % (ndk, system.lower())


def toolchain(ndk: str, api: int, system: str) -> Dict[str, str]:
    """The environment a cargo build for the device runs with, on a machine whose OS is `system`:
    the NDK's compilers for the C and C++ its crates build (`cc`: the static C++ runtime, whose
    ABI library it does not link, so the link adds it), its archiver, and its clang as the
    linker."""
    clang = "%s/%s%d-clang" % (tools(ndk, system), TRIPLE, api)
    target = TRIPLE.replace("-", "_")
    return {
        "CC_" + target: clang,
        "CXX_" + target: clang + "++",
        "AR_" + target: tools(ndk, system) + "/llvm-ar",
        "CXXSTDLIB_" + target: "c++_static",
        "CARGO_TARGET_%s_LINKER" % target.upper(): clang,
        "CARGO_TARGET_%s_RUSTFLAGS" % target.upper(): "-C link-arg=-lc++abi",
    }


def attached(serial: str) -> bool:
    """Whether adb reaches the device now (`agent.adb_unreached`)."""
    return adb_unreached(serial) is None


def identity(path: str) -> str:
    """A file's identity here, what its copy on the device was pushed from: size and time."""
    status = os.stat(path)
    return "%d %d" % (status.st_size, status.st_mtime_ns)


def json_paths(value, device: Device):
    """`value` (parsed JSON) with every string in device paths, and the files here it names."""
    found: List[str] = []

    def walk(item):
        if isinstance(item, str):
            if os.path.isabs(item) and device.place(item) != item and os.path.isfile(item):
                found.append(item)
            return device.place(item)
        if isinstance(item, list):
            return [walk(element) for element in item]
        if isinstance(item, dict):
            return {key: walk(element) for key, element in item.items()}
        return item

    return walk(value), found


def named(device: Device, texts: List[str]) -> List[str]:
    """The paths here the device mirrors among `texts` (a job's arguments, `--option=path` among
    them, and environment values)."""
    paths = [text.split("=", 1)[1] if "=" in text and not os.path.isabs(text) else text for text in texts]
    return [path for path in paths if os.path.isabs(path) and device.place(path) != path]


def inputs(device: Device, texts: List[str]) -> Tuple[Dict[str, bytes], List[str], List[str]]:
    """What the device needs before a job naming `texts` (its arguments and environment values)
    runs: the JSON files it names, rewritten in device paths (by device path); the other files it
    names (a JSON file naming no such path among them, its bytes as they are), and those the JSON
    files name; the directories it names."""
    rewritten: Dict[str, bytes] = {}
    files: List[str] = []
    directories: List[str] = []
    for path in named(device, texts):
        if os.path.isdir(path):
            directories.append(path)
        elif os.path.isfile(path) and path.endswith(".json"):
            with open(path, "rb") as stream:
                data = stream.read()
            try:
                original = json.loads(data)
            except ValueError:  # not JSON (yet: a file a job writes as it goes): it names no path
                files.append(path)
                continue
            value, listed = json_paths(original, device)
            if value == original:  # its bytes are what the job reads (a template is known by its digest)
                files.append(path)
            else:
                rewritten[device.place(path)] = json.dumps(value, indent=2).encode()
                files += listed
        elif os.path.isfile(path):
            files.append(path)
    return rewritten, list(dict.fromkeys(files)), list(dict.fromkeys(directories))


class Pushed:
    """Files on the device as their identity here says: pushes only what differs. An executable
    goes without its debug information (`llvm-strip --strip-debug`: its code, symbols and unwind
    tables as built; the build here keeps it whole), a quarter of its size."""

    def __init__(self, device: Device):
        self.device = device

    def push(self, path: str, executable: bool = False) -> None:
        there = self.device.place(path)
        source = os.path.realpath(path)  # a model store's snapshot names a blob
        if os.path.getsize(source) <= WHOLE:
            self._adb("push", source, there)
            return
        mark = identity(source)
        code, held, _ = self.device.shell("cat %s 2>/dev/null" % shlex.quote(there + SIDECAR))
        if code == 0 and held.strip() == mark:
            return
        if executable and self.device.strip:
            with tempfile.TemporaryDirectory(prefix=".android-", dir=os.path.dirname(source)) as scratch:
                stripped = os.path.join(scratch, os.path.basename(source))
                subprocess.run([self.device.strip, "--strip-debug", "-o", stripped, source], check=True)
                self._send(stripped, there, mark)
        else:
            self._send(source, there, mark)

    def _send(self, source: str, there: str, mark: str) -> None:
        sys.stdout.write("android: pushing %s (%.0f MB)\n" % (there, os.path.getsize(source) / 1e6))
        sys.stdout.flush()
        self._adb("push", source, there + ".part")
        self.device.check("mv %s %s && echo %s > %s" % (
            shlex.quote(there + ".part"), shlex.quote(there), shlex.quote(mark), shlex.quote(there + SIDECAR)))

    def write(self, there: str, data: bytes) -> None:
        result = subprocess.run(self.device.adb("shell", "cat > %s" % shlex.quote(there)), check=False, input=data,
                                capture_output=True)
        if result.returncode != 0:
            self._failed("writing %s" % there, result.returncode, result.stderr.decode(errors="replace"))

    def _adb(self, *arguments: str) -> None:
        result = subprocess.run(self.device.adb(*arguments), check=False, capture_output=True, text=True, errors="replace")
        if result.returncode != 0:
            self._failed("adb " + " ".join(arguments), result.returncode, result.stderr or result.stdout)

    def _failed(self, what: str, code: int, detail: str) -> None:
        failure = OSError if attached(self.device.serial) else DeviceGone
        raise failure("%s exited %d: %s" % (what, code, detail.strip()))


def reap(device: Device, run: str) -> None:
    """End every process of the device's root and remove what the device mirrors that the rig
    here no longer has: runs other than `run`, and gone outputs and checkouts."""
    device.shell("pkill -9 -f %s" % shlex.quote("^" + device.root + "/"))
    listing = device.shell("cd %s 2>/dev/null && ls -d runs/* outputs/* checkouts/* 2>/dev/null" %
                           shlex.quote(device.root))[1]
    gone = [entry for entry in listing.split()
            if (entry.startswith("runs/") and entry != "runs/" + run)
            or (not entry.startswith("runs/") and not os.path.exists(os.path.join(device.rig, entry)))]
    if gone:
        device.check("cd %s && rm -rf %s" % (shlex.quote(device.root), " ".join(shlex.quote(g) for g in gone)))


def command_line(device: Device, argv: List[str], env: Dict[str, str], cwd: str, pid: str) -> str:
    """The device shell's command line running `argv` from `cwd` with `env` (device paths), its
    pid written to `pid` first: the shell execs the job, so the pid is the job's."""
    variables = {"HOME": device.root + "/home", "TMPDIR": device.root + "/tmp", **env}
    assignments = " ".join("%s=%s" % (name, shlex.quote(value)) for name, value in variables.items())
    return "cd %s && echo $$ > %s && exec env %s %s" % (
        shlex.quote(cwd), shlex.quote(pid), assignments, " ".join(shlex.quote(a) for a in argv))


def run(run_dir: str, argv: List[str], env: Dict[str, str]) -> int:
    """Run a job's device executable on the device (see the module documentation): `argv` and
    `env` (the job's own variables) in paths here, its results to `run_dir` here."""
    device = Device.from_env()
    if device is None:
        raise SystemExit("android: no device in this host's environment (%s)" % ENV)
    try:
        return _run(device, run_dir, argv, env)
    except DeviceGone as error:
        sys.stderr.write("android: device %s went away: %s\n" % (device.serial, error))
        return GONE


def _run(device: Device, run_dir: str, argv: List[str], env: Dict[str, str]) -> int:
    if not attached(device.serial):
        raise DeviceGone("adb does not reach it")
    there = device.place(run_dir)
    run_id = os.path.relpath(run_dir, os.path.join(device.rig, "runs")).split(os.sep)[0]
    reap(device, run_id)
    texts = [*argv, *env.values()]
    # What it names that is not here yet, outside its run directory, is its to write: it comes back.
    outputs = [path for path in named(device, texts)
               if not os.path.lexists(path) and not path.startswith(run_dir.rstrip("/") + "/")]
    rewritten, files, directories = inputs(device, texts)
    made = [device.place(d) for d in directories] + [there, device.root + "/home", device.root + "/tmp"]
    made += sorted({os.path.dirname(p) for p in [*rewritten, *(device.place(f) for f in files)]})
    device.check("mkdir -p %s" % " ".join(shlex.quote(p) for p in dict.fromkeys(made)))
    pushed = Pushed(device)
    for path in files:
        pushed.push(path, executable=path == argv[0])
    for path, data in rewritten.items():
        pushed.write(path, data)
    device.check("chmod 755 %s" % shlex.quote(device.place(argv[0])))
    pid = device.root + "/tmp/job.pid"
    line = command_line(device, [device.argument(a) for a in argv],
                        {name: device.argument(value) for name, value in env.items()}, there, pid)
    child = subprocess.Popen(device.adb("shell", line))

    def stop(signum, frame):
        for name in ("TERM", "KILL"):
            try:
                device.shell("kill -%s $(cat %s) 2>/dev/null" % (name, shlex.quote(pid)), timeout=30)
            except DeviceGone:
                break
            try:
                child.wait(TERMINATE_GRACE_SECONDS)
                break
            except subprocess.TimeoutExpired:
                continue
        if child.poll() is None:
            child.kill()
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    code = child.wait()
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    if code != 0 and not attached(device.serial):
        raise DeviceGone("during the job (adb exited %d)" % code)
    os.makedirs(run_dir, exist_ok=True)
    failed = _pull(device, there + "/.", run_dir)
    written = device.shell("for f in %s; do [ -f \"$f\" ] && echo \"$f\"; done" % " ".join(
        shlex.quote(device.place(path)) for path in outputs))[1].splitlines() if outputs else []
    for path in outputs:
        if device.place(path) in written:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            failed = _pull(device, device.place(path), path) or failed
    return code or failed


def _pull(device: Device, there: str, here: str) -> int:
    """Copy `there` on the device to `here`: 0, or adb's exit code (said on stderr)."""
    pulled = subprocess.run(device.adb("pull", there, here), check=False, capture_output=True, text=True,
                            errors="replace")
    if pulled.returncode == 0:
        return 0
    if not attached(device.serial):
        raise DeviceGone("while its results came back")
    sys.stderr.write("android: pulling %s exited %d: %s\n" % (there, pulled.returncode, pulled.stderr.strip()))
    return pulled.returncode


# Readings ------------------------------------------------------------------------------------

READING = "dumpsys thermalservice; echo %s; head -1 /proc/stat; echo %s; cat /proc/meminfo" % (MARK, MARK)


def parse_thermal(text: str) -> Tuple[Dict[str, float], Dict[str, str], Optional[str], Dict[str, str]]:
    """The temperatures of the device's own parts from `dumpsys thermalservice` (the HAL's
    current ones), each keyed `thermal:<type>:<name>` with its gate group; its thermal status;
    and what could not be read."""
    sensors: Dict[str, float] = {}
    groups: Dict[str, str] = {}
    errors: Dict[str, str] = {}
    status = None
    current = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("Thermal Status:"):
            level = int(stripped.split(":", 1)[1])
            status = STATUS[level] if 0 <= level < len(STATUS) else "level-%d" % level
        elif stripped.startswith("Current temperatures from HAL"):
            current = True
        elif current and stripped.startswith("Temperature{") and stripped.endswith("}"):
            fields = dict(part.split("=", 1) for part in stripped[len("Temperature{"):-1].split(", "))
            kind = int(fields["mType"])
            if kind in TEMPERATURE_GROUPS:
                key = "thermal:%s:%s" % (TYPE_NAMES[kind], fields["mName"])
                sensors[key], groups[key] = float(fields["mValue"]), TEMPERATURE_GROUPS[kind]
        elif current:
            current = False  # the block ends at the first line that is not a temperature
    if not sensors:
        errors["thermal"] = "the thermal HAL reported no temperature of the device's parts"
    if status is None:
        errors["thermal_status"] = "dumpsys thermalservice reported no thermal status"
    return sensors, groups, status, errors


def ticks(line: str) -> Tuple[int, int]:
    """(busy, total) from `/proc/stat`'s aggregate line."""
    fields = line.split()
    if not fields or fields[0] != "cpu":
        raise ValueError("/proc/stat does not start with the aggregate cpu line")
    values = [int(v) for v in fields[1:9]]
    idle = values[3] + values[4]
    return sum(values) - idle, sum(values)


def meminfo(text: str) -> Dict[str, int]:
    """Used (total less what is available without swapping) and total bytes."""
    kibibytes = {}
    for line in text.splitlines():
        if ":" in line:
            name, value = line.split(":", 1)
            kibibytes[name.strip()] = int(value.split()[0])
    total = kibibytes["MemTotal"]
    return {"used": (total - kibibytes["MemAvailable"]) * 1024, "total": total * 1024}


class AndroidProbe:
    source = "Android over adb: the thermal HAL (dumpsys thermalservice), /proc/stat, /proc/meminfo"
    grouping = ("The thermal HAL's temperature types: CPU is cpu; GPU is gpu; battery, skin, NPU, TPU "
                "and SoC are other; virtual sensors, forecasts and limits (unknown type) are not read.")

    def __init__(self, device: Device):
        self.device = device
        self._previous: Optional[Tuple[int, int]] = None

    def read(self) -> Reading:
        code, stdout, stderr = self.device.shell(READING, timeout=30)
        if code != 0:
            raise OSError("adb shell exited %d: %s" % (code, stderr.strip()))
        thermal, stat, memory = (stdout.split(MARK) + ["", ""])[:3]
        sensors, groups, status, errors = parse_thermal(thermal)
        utilization, memories = {}, {}
        try:
            now = ticks(stat.strip())
            if self._previous is not None:
                busy, total = now[0] - self._previous[0], now[1] - self._previous[1]
                if total <= 0:
                    errors["utilization:cpu"] = "CPU tick counters did not advance"
                else:
                    utilization["cpu"] = 100.0 * busy / total
            self._previous = now
        except (ValueError, IndexError) as error:
            errors["utilization:cpu"] = "%s: %s" % (type(error).__name__, error)
        try:
            memories["system"] = meminfo(memory)
        except (ValueError, KeyError) as error:
            errors["memory:system"] = "%s: %s" % (type(error).__name__, error)
        return Reading(sensors, groups, utilization, memories, status, errors)

    def close(self) -> None:
        pass


def open_probe(device: Device) -> AndroidProbe:
    probe = AndroidProbe(device)
    probe.read()  # utilization is since the previous reading: the first sets its origin
    return probe


FACTS = ("getprop ro.product.model; getprop ro.soc.manufacturer; getprop ro.soc.model; "
         "getprop ro.build.version.release; getprop ro.build.version.sdk; getprop ro.hardware.vulkan; uname -m; "
         "echo %s; cat /sys/devices/system/cpu/cpu*/topology/thread_siblings_list; echo %s; nproc; "
         "grep MemTotal /proc/meminfo" % (MARK, MARK))


def facts(alias: Optional[str], device: Device) -> dict:
    """The device's hardware record, in the shape of every host's (`facts.HostFacts`)."""
    errors: List[str] = []
    record = {"hostname": device.serial, "alias": alias, "os": "Android", "os_version": None,
              "architecture": None, "model": None, "chip": None, "cpu_cores_physical": None,
              "cpu_cores_logical": None, "cpus_allowed": None, "memory_bytes": None, "gpus": None,
              "errors": errors}
    try:
        stdout = device.check(FACTS, timeout=30)
    except OSError as error:
        errors.append("device: %s: %s" % (type(error).__name__, error))
        return record
    head, siblings, tail = (stdout.split(MARK) + ["", ""])[:3]
    model, maker, soc, release, sdk, vulkan, machine = (head.strip().splitlines() + [""] * 7)[:7]
    count, memory = (tail.strip().splitlines() + ["", ""])[:2]
    record.update(model=model or None, chip=" ".join(filter(None, (maker, soc))) or None,
                  os_version="%s (API %s)" % (release, sdk), architecture=machine or None,
                  gpus=[{"name": vulkan, "cores": None, "memory_bytes": None}] if vulkan else [])
    try:
        logical = int(count)
        # The device's CPUs are all its runs' own: a device hold holds the whole device.
        record.update(cpu_cores_logical=logical, cpus_allowed=float(logical),
                      cpu_cores_physical=len(set(siblings.split())) or None,
                      memory_bytes=int(memory.split()[1]) * 1024)
    except (ValueError, IndexError) as error:
        errors.append("cpus or memory: %s: %s" % (type(error).__name__, error))
    return record


def main(argv=None) -> int:
    """`android --run-dir DIR [--env NAME=VALUE]... -- ARGV...`: `run`."""
    parser = argparse.ArgumentParser(prog="magnitude_rig.host android")
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--env", action="append", default=[], metavar="NAME=VALUE")
    parser.add_argument("argv", nargs=argparse.REMAINDER)
    arguments = parser.parse_args(argv)
    command = arguments.argv[1:] if arguments.argv[:1] == ["--"] else arguments.argv
    if not command:
        parser.error("android needs a job command after --")
    return run(arguments.run_dir, command, dict(entry.split("=", 1) for entry in arguments.env))
