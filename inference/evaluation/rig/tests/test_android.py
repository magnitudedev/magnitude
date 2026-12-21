"""Android hosts: a device attached to this machine over adb (`hosts.Android`, `host/android.py`).

The device is stood in for by an `adb` on PATH that runs the device's shell commands here, in a
directory of the test's own as the device's root, with the device's own tools (`dumpsys`,
`getprop`) stood in for beside it; while the file `gone` exists, adb no longer reaches it."""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import pytest

from magnitude_rig import engine
from magnitude_rig.connection import HostUnavailable, connect, environment, host_status
from magnitude_rig.host import agent, android, gate, trace
from magnitude_rig.host.__main__ import GATE_GONE_EXIT
from magnitude_rig.host.__main__ import main as host_main
from magnitude_rig.host.probes import Gone
from magnitude_rig.hosts import Android, HostConfig, Hosts
from magnitude_rig.instruments import REGISTRY

PY = sys.executable
SERIAL = "0A1B2C3D4E5F6789"  # a phone's adb serial (over the network, its address)
# The phone's own `dumpsys thermalservice` (Pixel 11 Pro Fold, 2026-12-21), shortened.
THERMAL = """IsStatusOverride: false
Thermal Status: {status}
Cached temperatures:
\tTemperature{{mValue=82.00001, mType=0, mName=BIG, mStatus=0}}
HAL Ready: true
Current temperatures from HAL:
\tTemperature{{mValue=0.0, mType=-1, mName=BG-TASKS-THROTTLING-HINT, mStatus=0}}
\tTemperature{{mValue=30.000002, mType=0, mName=MIDLL, mStatus=0}}
\tTemperature{{mValue={skin}, mType=3, mName=VIRTUAL-SKIN, mStatus=0}}
\tTemperature{{mValue=29.000002, mType=1, mName=GPU, mStatus=0}}
\tTemperature{{mValue={big}, mType=0, mName=BIG, mStatus=0}}
\tTemperature{{mValue=-1392.0, mType=-1, mName=USB-MINUS-CHARGING, mStatus=0}}
\tTemperature{{mValue=28.300001, mType=2, mName=battery, mStatus=0}}
\tTemperature{{mValue=0.0, mType=4, mName=VIRTUAL-USB-UI, mStatus=0}}
\tTemperature{{mValue=31.000002, mType=0, mName=MID, mStatus=0}}
Current cooling devices from HAL:
\tCoolingDevice{{mValue=0, mType=8, mName=modem_rfpa}}
"""
ADB = """#!/bin/sh
# adb, its device this machine: shell commands run here; gone while $FAKE_DEVICE_GONE exists.
[ "$1" = "-s" ] && { serial=$2; shift 2; }
if [ -e "$FAKE_DEVICE_GONE" ] && [ "$1" != version ]; then
  echo "adb: device '$serial' not found" >&2; exit 1
fi
case "$1" in
  get-state) echo device ;;
  version) echo "Android Debug Bridge version 1.0.41" ;;
  shell) shift; exec /bin/sh -c "$*" ;;
  push) mkdir -p "$(dirname "$3")" && cp "$2" "$3" ;;
  pull) cp -R "$2" "$3" ;;
  *) echo "adb: unknown command $1" >&2; exit 1 ;;
esac
"""
DUMPSYS = """#!/bin/sh
[ "$1" = thermalservice ] && cat "$FAKE_THERMAL"
"""
# The NDK's llvm-strip (`--strip-debug -o OUT IN`): this test's executables' debug information is
# their lines `#debug`.
STRIP = """#!/bin/sh
grep -v '^#debug' "$4" > "$3"; chmod 755 "$3"
"""
GETPROP = """#!/bin/sh
case "$1" in
  ro.product.model) echo "Pixel 11 Pro Fold" ;; ro.soc.manufacturer) echo Google ;; ro.soc.model) echo "Tensor G6" ;;
  ro.build.version.release) echo 17 ;; ro.build.version.sdk) echo 37 ;; ro.hardware.vulkan) echo powervr ;;
esac
"""


def thermal(tmp_path: Path, status=0, big=29.000002, skin=29.63221) -> None:
    (tmp_path / "thermal.txt").write_text(THERMAL.format(status=status, big=big, skin=skin))


@pytest.fixture
def phone(tmp_path, monkeypatch):
    """A device whose root is `tmp_path / "device"`, mirroring the rig at `tmp_path / "rig"`."""
    tools = tmp_path / "phone-bin"
    tools.mkdir()
    for name, text in (("adb", ADB), ("dumpsys", DUMPSYS), ("getprop", GETPROP)):
        (tools / name).write_text(text)
        (tools / name).chmod(0o755)
    monkeypatch.setenv("PATH", f"{tools}:{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DEVICE_GONE", str(tmp_path / "gone"))
    monkeypatch.setenv("FAKE_THERMAL", str(tmp_path / "thermal.txt"))
    thermal(tmp_path)
    (tmp_path / "llvm-strip").write_text(STRIP)
    (tmp_path / "llvm-strip").chmod(0o755)
    device = android.Device(SERIAL, str(tmp_path / "device"), str(tmp_path / "rig"), str(tmp_path / "models"),
                            str(tmp_path / "llvm-strip"))
    monkeypatch.setenv(android.ENV, device.to_env())
    return device


def test_an_android_host_is_one_of_this_machines_devices(tmp_path):
    """Its rig is this machine's (`local`'s root and model store, so its builds and this machine's
    measurements share one set of holds), reached without ssh, and its own directory is on the
    device; a root or model store of its own is refused. A run goes to it only when named."""
    path = tmp_path / "hosts.json"
    path.write_text(json.dumps({
        "defaults": {"root": "r", "models": "m"},
        "hosts": {"local": {"root": "/scratch/rig", "models": "/scratch/models"},
                  "pixel": {"android": {"serial": SERIAL, "lock": "/tmp/phone.lock"},
                            "env": {"ANDROID_NDK_HOME": "~/ndk"}}},
    }))
    pixel = Hosts.load(path).host("pixel")
    assert [config.alias for config in Hosts.load(path).placeable()] == ["local"]  # pixel: only when named
    assert pixel == HostConfig("pixel", "/scratch/rig", "/scratch/models", (("ANDROID_NDK_HOME", "~/ndk"),), True,
                               android=Android(SERIAL, "/data/local/tmp/magnitude-evaluation", 31, "/tmp/phone.lock"))
    env = environment(pixel)
    device = android.Device.from_env(env)
    ndk = os.path.expanduser("~/ndk")  # this machine's
    assert device == android.Device(SERIAL, "/data/local/tmp/magnitude-evaluation", "/scratch/rig", "/scratch/models",
                                    f"{ndk}/toolchains/llvm/prebuilt/{os.uname().sysname.lower()}-x86_64/bin/llvm-strip")
    assert env["ANDROID_NDK_HOME"] == ndk
    alone = json.loads(path.read_text())
    alone["hosts"] = {"pixel": {"android": {"serial": SERIAL}}}  # no `local` entry: this machine's defaults
    path.write_text(json.dumps(alone))
    assert (Hosts.load(path).host("pixel").root, Hosts.load(path).host("pixel").models) == ("r", "m")
    alone["hosts"]["pixel"]["root"] = "/elsewhere"
    path.write_text(json.dumps(alone))
    with pytest.raises(ValueError, match="rig is this machine's"):
        Hosts.load(path)
    # Over the network adb names the device by its address: one file name for setup's verdict.
    assert agent.android_ready("192.168.1.20:5555") == "ready-android-192.168.1.20_5555.json"
    example = Hosts.load(Path(__file__).resolve().parents[1] / "hosts.example.json")
    assert example.host("phone").android.serial and example.host("phone").local


def remote(tmp_path, ndk="/ndk", lock=None) -> "engine.Remote":
    config = HostConfig("pixel", str(tmp_path / "rig"), str(tmp_path / "models"), (("ANDROID_NDK_HOME", ndk),),
                        True, android=Android(SERIAL, "/data/local/tmp/rig", 31, lock))
    return engine.Remote("pixel", True, False, "Android", "aarch64", "python3", str(tmp_path / "rig"),
                         str(tmp_path / "models"), "/p.zip", environment(config), ("cpu",), True,
                         android=config.android)


def test_an_android_host_cross_builds_its_device_builds_and_the_rigs_tools_for_this_machine(tmp_path):
    """Each side's cargo build compiles for the device with the NDK's toolchain; the catalog tool,
    which runs here, still compiles for this machine."""
    pixel = remote(tmp_path)
    build = engine.Step("harness", ("cargo", "build", "--release", "-p", "magnitude-harness"))
    work = engine.Work(sides=(engine.Side("source", None, (build,)),), acquires=engine.Weights("m"), android=True)
    planned = engine.android_work(work, pixel, "step")
    (device,) = planned.sides[0].builds
    assert device.argv == ("cargo", "build", "--target", "aarch64-linux-android", "--release", "-p", "magnitude-harness")
    env = dict(device.env)
    tools = f"/ndk/toolchains/llvm/prebuilt/{os.uname().sysname.lower()}-x86_64/bin"
    assert env["CC_aarch64_linux_android"] == env["CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER"] == \
        f"{tools}/aarch64-linux-android31-clang"
    assert env["CXX_aarch64_linux_android"] == f"{tools}/aarch64-linux-android31-clang++"
    assert env["CXXSTDLIB_aarch64_linux_android"] == "c++_static"  # whose ABI library the link adds
    assert env["CARGO_TARGET_AARCH64_LINUX_ANDROID_RUSTFLAGS"] == "-C link-arg=-lc++abi"
    assert engine.build_steps(planned, planned.sides[0])[-1] == engine.CATALOG_BUILD
    assert engine.build_key(planned, planned.sides[0]) != engine.build_key(work, work.sides[0])


def test_an_android_host_refuses_what_does_not_run_on_it_saying_why(tmp_path):
    """Placement skips it, naming why, for an instrument that does not run there, a job reading
    its model from storage, a device job outside a device hold, and a host without an NDK."""
    pixel = remote(tmp_path)
    side = engine.Side("source", None, ())
    with pytest.raises(engine.Refused, match="bench does not run on one"):
        engine.android_work(engine.Work(sides=(side,)), pixel, "bench")
    streamed = engine.Job("source", "streamed-7", engine.Step("time", ("{release}/magnitude-harness",), fresh=True))
    with pytest.raises(engine.Refused, match="cannot read their model from storage"):
        engine.android_work(engine.Work(sides=(side,), jobs=(streamed,), device="timed", android=True), pixel, "step")
    loose = engine.Job("source", "job", engine.Step("job", ("{release}/magnitude-harness",)))
    with pytest.raises(engine.Refused, match="need a device hold"):
        engine.android_work(engine.Work(sides=(side,), jobs=(loose,), android=True), pixel, "step")
    bare = remote(tmp_path, ndk="")
    bare.env.pop("ANDROID_NDK_HOME")
    with pytest.raises(engine.Refused, match="without an NDK"):
        engine.android_work(engine.Work(sides=(side,), android=True), bare, "step")
    # Which instruments run there is each one's own declaration (`Plan.android`).
    assert REGISTRY["step"].plan(_parsed("step"), None, "pixel").android
    assert REGISTRY["device"].plan(_parsed("device"), None, "pixel").android
    assert not REGISTRY["bench"].plan(_parsed("bench"), None, "pixel").android


def _parsed(name: str):
    from magnitude_rig import cli

    common = ["--backend", "cpu", "--purpose", "p", "--estimate", "5m"]
    model = ["--model", "lfm3-1.7b:gguf:q4-qat", "--template", "repeat:4k"]
    subject = {"step": model, "bench": model}
    return cli.parser().parse_args([name, *common, *subject.get(name, [])])


def test_an_android_host_runs_its_device_jobs_on_the_device_under_its_lock(tmp_path):
    """A job whose executable is a device build runs on the device (`android`), with its own
    environment; one that runs here (`device`'s facts) stays here, and every host command,
    the gate's among them, describes the device; the device hold also takes its lock."""
    pixel = remote(tmp_path, lock="/tmp/phone.lock")
    arguments = _parsed("step")
    plan = REGISTRY["step"].plan(arguments, None, "pixel")
    work = engine.Work(sides=(engine.Side("source", SourceStub(), plan.builds),),
                       jobs=tuple(engine.Job("source", n, s) for n, s in plan.jobs), device=plan.device,
                       acquires=plan.acquires, files=plan.files, android=plan.android)
    work = engine.android_work(work, pixel, "step")
    candidate = engine.Candidate(pixel, {}, work, {engine.build_key(work, side): 0 for side in work.sides}, 0.0, (1.0,))
    ops = engine.plan_for(engine.Request("step", "p", 60.0, "cpu", lambda alias: work), candidate, "run").ops
    (hold,) = [op for op in ops if op["op"] == "hold" and op["kind"] == "timed"]
    assert hold["locks"] == ["/tmp/phone.lock"]
    (gate_step,) = [op for op in ops if op["op"] == "run" and "gate" in op["argv"]]
    assert android.Device.from_env(gate_step["env"]).serial == SERIAL
    (job,) = [op for op in ops if op.get("job") == "step"]
    argv = job["argv"]
    device = argv.index("android")
    assert argv[device + 1:device + 3] == ["--run-dir", f"{tmp_path}/rig/runs/run/step"]
    executable = argv[argv.index("--", device) + 1]
    assert executable == "{output:source}/target/aarch64-linux-android/release/magnitude-harness"
    assert android.Device.from_env(job["env"]).serial == SERIAL  # `record` samples the device
    facts = REGISTRY["device"].plan(_parsed("device"), None, "pixel")
    assert facts.android and dict(facts.jobs)["host"].argv[0] == "{python}"  # here, describing the device


class SourceStub:
    key = "k"
    tree = Path("/t")

    class identity:
        commit, dirty_digest = "c" * 40, None

        @staticmethod
        def to_json():
            return {"commit": "c" * 40}


def test_an_android_host_mirrors_the_rig_on_the_device_and_pushes_what_a_job_names(phone, tmp_path, capsys):
    """Everything a job names that exists here reaches the device at its mirror: an executable
    (without its debug information), a JSON file in device paths with the model it names (large
    files pushed once, then kept while unchanged), a JSON file naming none of ours as its bytes
    are; the job runs there from its run directory with the device's own home, its results come
    back with what it was told to write elsewhere, and its exit code is the command's."""
    rig, models = Path(phone.rig), Path(phone.models)
    assert phone.place(f"{rig}/runs/r/job") == f"{phone.root}/runs/r/job"
    assert phone.place(f"{models}/hub/m.gguf") == f"{phone.root}/models/hub/m.gguf"
    assert phone.argument(f"--template={rig}/x.json") == f"--template={phone.root}/x.json"
    assert phone.place("/elsewhere/x") == "/elsewhere/x"
    blob = models / "hub" / "blobs" / "abc"
    blob.parent.mkdir(parents=True)
    blob.write_bytes(os.urandom(android.WHOLE + 1))
    snapshot = models / "hub" / "snapshots" / "model.gguf"
    snapshot.parent.mkdir(parents=True)
    snapshot.symlink_to(blob)
    run_dir = rig / "runs" / "r1" / "job"
    run_dir.mkdir(parents=True)
    artifacts = rig / "runs" / "r1" / "artifacts.json"
    artifacts.write_text(json.dumps({"model": "m", "target": str(snapshot), "target_files": [str(snapshot)]}))
    template = rig / "runs" / "r1" / "inputs" / "t.json"
    template.parent.mkdir()
    template.write_text('{"lanes":  ["a prompt"]}')
    tool = rig / "outputs" / "o" / "target" / android.TRIPLE / "release" / "tool"
    tool.parent.mkdir(parents=True)
    tool.write_text("#!/bin/sh\n"
                    'printf \'{"cwd": "%s", "home": "%s", "cache": "%s", "artifacts": %s}\' '
                    '"$PWD" "$HOME" "$XDG_CACHE_HOME" "$(cat "$1")" > result.json\ncp "$3" template.json\n'
                    'echo \'{"pinned": true}\' > "$PINS"\nexit 3\n'
                    + f"#debug {'x' * 100}\n" * (android.WHOLE // 100))
    (Path(phone.root) / "runs" / "gone-run").mkdir(parents=True)  # a run the rig here no longer has
    argv = [str(tool), str(artifacts), "--template", str(template), "--output", str(run_dir)]
    pins = rig / "runs" / "r1" / "tuning-pins.json"  # outside its run directory: it comes back too
    environment = {"XDG_CACHE_HOME": str(rig / "runs" / "r1" / "caches"), "PINS": str(pins)}
    code = android.run(str(run_dir), argv, environment)
    assert code == 3 and json.loads(pins.read_text()) == {"pinned": True}
    result = json.loads((run_dir / "result.json").read_text())
    there = Path(phone.root)
    assert result["cwd"] == str(there / "runs" / "r1" / "job") and result["home"] == str(there / "home")
    assert result["cache"] == str(there / "runs" / "r1" / "caches")
    assert result["artifacts"]["target"] == str(there / "models" / "hub" / "snapshots" / "model.gguf")
    assert (there / "models" / "hub" / "snapshots" / "model.gguf").read_bytes() == blob.read_bytes()
    assert (run_dir / "template.json").read_bytes() == template.read_bytes()  # its digest names its bytes
    assert not (there / "runs" / "gone-run").exists()
    assert capsys.readouterr().out.count("android: pushing") == 2  # the model; the executable, stripped
    assert "#debug" not in (there / tool.relative_to(rig)).read_text() and "#debug" in tool.read_text()
    assert android.run(str(run_dir), argv, environment) == 3
    assert "android: pushing" not in capsys.readouterr().out  # unchanged: kept on the device
    os.utime(blob, ns=(time.time_ns(), time.time_ns()))
    android.run(str(run_dir), argv, environment)
    assert "android: pushing" in capsys.readouterr().out


def test_an_android_hosts_stopped_job_ends_on_the_device(phone, tmp_path):
    """A job stopped (SIGTERM, as its runner stops it) is ended on the device before the command
    exits, so nothing of it runs there once its hold is released."""
    tool = Path(phone.rig) / "outputs" / "o" / "target" / android.TRIPLE / "release" / "tool"
    tool.parent.mkdir(parents=True)
    tool.write_text("#!/bin/sh\nexec sleep 300\n")
    run_dir = Path(phone.rig) / "runs" / "r1" / "job"
    child = subprocess.Popen([PY, "-m", "magnitude_rig.host", "android", "--run-dir", str(run_dir), "--", str(tool)],
                             env=os.environ.copy())
    pid = Path(phone.root) / "tmp" / "job.pid"
    deadline = time.monotonic() + 30
    while not (pid.exists() and pid.read_text().strip()):
        assert time.monotonic() < deadline and child.poll() is None
        time.sleep(0.1)
    time.sleep(0.5)
    job = int(pid.read_text())
    child.send_signal(signal.SIGTERM)
    assert child.wait(30) == 128 + signal.SIGTERM
    with pytest.raises(ProcessLookupError):
        os.kill(job, 0)


def test_an_android_host_whose_device_went_away_fails_saying_so(phone, tmp_path, monkeypatch, capsys):
    """A device adb no longer reaches: the host is unreachable (never placed, as an ssh host that
    does not answer); a job on it exits `GONE` saying why, never as its own failure; the gate
    stops at once rather than waiting out its timeout; a trace records it and goes on."""
    gone = tmp_path / "gone"
    tool = Path(phone.rig) / "outputs" / "o" / "target" / android.TRIPLE / "release" / "tool"
    tool.parent.mkdir(parents=True)
    tool.write_text(f"#!/bin/sh\ntouch {gone}\nexit 1\n")  # the device leaves mid-job
    run_dir = Path(phone.rig) / "runs" / "r1" / "job"
    assert android.run(str(run_dir), [str(tool)], {}) == android.GONE
    assert f"android: device {SERIAL} went away: during the job" in capsys.readouterr().err
    assert android.run(str(run_dir), [str(tool)], {}) == android.GONE  # gone before it starts
    assert agent.capabilities(str(tmp_path), {android.ENV: phone.to_env()})["unreachable"].startswith(
        f"adb does not reach device {SERIAL}")
    started = time.monotonic()
    assert host_main(["gate", "--log", str(tmp_path / "gate.jsonl"), "--timeout-seconds", "600"]) == GATE_GONE_EXIT
    assert time.monotonic() - started < 30 and "the device went away" in capsys.readouterr().out
    gone.unlink()
    probe = android.open_probe(phone)
    with trace.ThermalRecorder(tmp_path, probe_factory=lambda: probe) as recorder:
        gone.touch()
        time.sleep(1.5)
    assert recorder.summary["status"] == "partial"
    assert any(key.startswith("probe: DeviceGone") for key in recorder.summary["errors"])
    with pytest.raises(Gone):
        trace.timed_read(probe, None)


def test_an_android_hosts_gate_reads_its_thermal_hal(phone, tmp_path):
    """The gate judges the device's own parts' temperatures (the HAL's CPU, GPU, battery and skin;
    never its virtual sensors), its load, and its thermal status, which must stay nominal."""
    sensors, groups, status, errors = android.parse_thermal(THERMAL.format(status=0, big=29.0, skin=29.6))
    assert groups == {"thermal:cpu:MIDLL": "cpu", "thermal:skin:VIRTUAL-SKIN": "other", "thermal:gpu:GPU": "gpu",
                      "thermal:cpu:BIG": "cpu", "thermal:battery:battery": "other", "thermal:cpu:MID": "cpu"}
    assert sensors["thermal:cpu:BIG"] == 29.0 and status == "nominal" and errors == {}
    assert android.parse_thermal(THERMAL.format(status=2, big=29.0, skin=29.6))[2] == "moderate"
    assert android.parse_thermal("Thermal Status: 0\n")[3] == {
        "thermal": "the thermal HAL reported no temperature of the device's parts"}
    probe = android.open_probe(phone)
    reading = probe.read()
    assert reading.group_values("cpu") and reading.memory_bytes["system"]["total"] > 0
    assert "cpu" in reading.utilization_pct and reading.thermal_pressure == "nominal"
    settings = gate.GateSettings(window_seconds=4, interval_seconds=1, timeout_seconds=30, max_cpu_pct=100.0)
    assert gate.wait(probe, settings, tmp_path / "gate.jsonl", cpu_own=True).passed
    thermal(tmp_path, status=3)
    samples = [gate.Sample(float(t), replace(probe.read(), utilization_pct={"cpu": 1.0})) for t in range(6)]
    assert "thermal pressure ['severe']" in gate.judge(samples, settings, cpu_own=True).reasons


def test_an_android_hosts_facts_are_the_devices(phone):
    from magnitude_rig.host import facts

    record = facts.capture("pixel").to_json()
    assert record["os"] == "Android" and record["os_version"] == "17 (API 37)" and record["hostname"] == SERIAL
    assert record["model"] == "Pixel 11 Pro Fold" and record["chip"] == "Google Tensor G6"
    assert record["cpus_allowed"] == record["cpu_cores_logical"] > 0 and record["gpus"][0]["name"] == "powervr"
    assert facts.cpus_own()


@pytest.fixture
def pixel(rig, phone, tmp_path, monkeypatch):
    """The rig's hosts with `pixel`, an Android device of this machine (`local`)."""
    hosts, source, _ = rig
    local = hosts.host("local")
    (Path(local.root) / "rig" / agent.android_ready(SERIAL)).write_text("{}")
    monkeypatch.delenv(android.ENV)  # set by the host's environment, as the engine sets it
    config = HostConfig("pixel", local.root, local.models, (("ANDROID_NDK_HOME", str(tmp_path / "ndk")),), True,
                        android=Android(SERIAL, str(tmp_path / "device"), lock=str(tmp_path / "phone.lock")))
    return Hosts(hosts.defaults, hosts.pools, {**hosts.hosts, "pixel": config}), source


def test_an_android_host_runs_a_whole_run_on_this_machines_rig_and_its_device(pixel, tmp_path):
    """End to end: the run is this machine's (its checkouts), its device job runs on the device
    holding the device's lock, recorded with the device's facts and temperatures, and its
    results come back; a device that leaves mid-job is the job's failure, saying so."""
    hosts, source = pixel
    # The device build: it fails unless the device's lock is held, and leaves the device when asked.
    tool = ('#!/bin/sh\nflock -n "$2" true && exit 9\n'
            'printf \'{"cwd": "%s"}\' "$PWD" > result.json\n[ -n "$3" ] && touch "$3"\nexit 0\n')
    make = ("import os, sys; os.makedirs(sys.argv[1], exist_ok=True); p = sys.argv[1] + '/tool'; "
            "open(p, 'w').write(sys.argv[2]); os.chmod(p, 0o755)")
    build = engine.Step("build", (PY, "-c", make, "{release}", tool))
    job = engine.Step("job", ("{release}/tool", "{run_dir}", str(tmp_path / "phone.lock")), checkout=True)

    def run(*extra):
        step = replace(job, argv=(*job.argv, *extra))
        work = engine.Work(sides=(engine.Side("source", source, (build,)),),
                           jobs=(engine.Job("source", "job", step),), device="device", android=True)
        request = engine.Request("test", "settles a test", 120.0, "cpu", lambda alias: work, host="pixel")
        return engine.execute(request, engine.new_run_id("test"), hosts=hosts, announce=lambda line: None)

    outcome = run()
    assert outcome.host == "pixel" and outcome.codes == {"job": 0}
    assert (tmp_path / "local" / "checkouts" / "slot-0").is_dir()  # this machine's rig
    device_run = tmp_path / "device" / "runs" / outcome.run_id / "job"
    assert json.loads((outcome.results / "job" / "result.json").read_text())["cwd"] == str(device_run)
    host = json.loads((outcome.results / "job" / "host.json").read_text())
    assert host["os"] == "Android" and host["model"] == "Pixel 11 Pro Fold" and host["alias"] == "pixel"
    samples = [json.loads(line) for line in (outcome.results / "job" / "thermal.jsonl").read_text().splitlines()]
    assert all("thermal:cpu:BIG" in sample["sensors_c"] for sample in samples)
    outcome = run(str(tmp_path / "gone"))
    assert outcome.codes == {"job": android.GONE}
    assert "went away" in (outcome.results / "logs" / "job-job.log").read_text()
    with pytest.raises(HostUnavailable, match=f"pixel: unreachable \\(adb does not reach device {SERIAL}"):
        connect(hosts.host("pixel"))
    (tmp_path / "gone").unlink()
    remote_ = connect(hosts.host("pixel"))
    assert (remote_.system, remote_.machine, remote_.backends) == ("Android", "aarch64", ("cpu",))
    (tmp_path / "gone").touch()
    with pytest.raises(HostUnavailable):
        host_status(remote_)
    shutil.rmtree(tmp_path / "device", ignore_errors=True)
