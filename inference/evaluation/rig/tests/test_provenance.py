"""Build provenance: the recording rustc wrapper, the verifier, and the engine's refusal."""

import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from magnitude_rig import engine
from magnitude_rig.host import provenance
from magnitude_rig.sources import Source

needs_cargo = pytest.mark.skipif(shutil.which("cargo") is None, reason="needs cargo")
OLD = 1_600_000_000
WORKSPACE = {
    "Cargo.toml": '[workspace]\nmembers = ["app", "lib"]\nresolver = "2"\n',
    "app/Cargo.toml": (
        '[package]\nname = "my-app"\nversion = "0.1.0"\nedition = "2021"\n'
        '[dependencies]\nmy-lib = { path = "../lib" }\n'
    ),
    "app/src/main.rs": 'fn main() { println!("{} {}", my_lib::who(), my_lib::GENERATED); }\n',
    "lib/Cargo.toml": '[package]\nname = "my-lib"\nversion = "0.1.0"\nedition = "2021"\n',
    "lib/src/lib.rs": (
        'mod part;\npub use part::who;\n'
        'pub const GENERATED: &str = include_str!(concat!(env!("OUT_DIR"), "/generated.txt"));\n'
    ),
    "lib/src/part.rs": 'pub fn who() -> &\'static str { "first" }\n',
    "lib/build.rs": (
        'fn main() {\n    let out = std::env::var("OUT_DIR").unwrap();\n'
        '    std::fs::write(format!("{out}/generated.txt"), "generated").unwrap();\n'
        '    println!("cargo:rerun-if-changed=build.rs");\n}\n'
    ),
}
SECOND = 'pub fn who() -> &\'static str { "second" }\n'


def workspace(directory: Path) -> Path:
    for path, text in WORKSPACE.items():
        (directory / path).parent.mkdir(parents=True, exist_ok=True)
        (directory / path).write_text(text)
    return directory


def cargo_build(source: Path, target: Path, wrapper: str | None, *extra: str) -> str:
    """Build as the agent does, which reports the build scripts the build ran to `target`
    (`provenance.build_scripts`); cargo's own output."""
    env = {k: v for k, v in os.environ.items() if k not in (engine.COMPILER, engine.OUTER_COMPILER)}
    if wrapper is not None:
        env[engine.COMPILER] = wrapper
        env[engine.OUTER_COMPILER] = wrapper
    else:
        env[engine.OUTER_COMPILER] = ""
    built = subprocess.run(
        ["cargo", "build", "--release", "--offline", "--message-format=json", "--target-dir", str(target), *extra],
        cwd=source, env=env, capture_output=True, text=True, check=True,
    )
    provenance.build_scripts(str(target), reported_scripts(built.stdout))
    return built.stderr


def reported_scripts(messages: str) -> dict:
    """The build scripts cargo's JSON `messages` report runs of, by output directory, as the
    agent keeps them."""
    scripts, runs = {}, {}
    for message in map(json.loads, messages.splitlines()):
        if message.get("reason") == "compiler-artifact" and "custom-build" in message["target"]["kind"]:
            scripts[message["package_id"]] = message["filenames"][0]
        elif message.get("reason") == "build-script-executed":
            runs[message["out_dir"]] = scripts.get(message["package_id"])
    return runs


def replace_keeping_cargo_fresh(path: Path, text: str) -> None:
    """Change a source the way the time-preserving mirror did: new bytes, a time older than
    the build outputs, so cargo rebuilds nothing."""
    path.write_text(text)
    os.utime(path, (OLD, OLD))


def test_dep_info_lists_outputs_and_sources_with_escaped_spaces(tmp_path):
    path = tmp_path / "unit.d"
    path.write_text(
        "/t/deps/unit.d: src/lib.rs src/a\\ b.rs\n\n"
        "/t/deps/libunit.rlib: src/lib.rs src/a\\ b.rs /t/build/out/gen.rs\n\n"
        "src/lib.rs:\nsrc/a\\ b.rs:\n/t/build/out/gen.rs:\n\n# env-dep:OUT_DIR=/t/build/out\n"
        "# env-dep:WINDOWS=C:\\\\t\\\\out\n# env-dep:LINES=a\\nb\n# env-dep:UNSET\n"
    )
    assert provenance.dep_info(str(path)) == (
        ["/t/deps/unit.d", "/t/deps/libunit.rlib"],
        ["src/lib.rs", "src/a b.rs", "/t/build/out/gen.rs"],
        {"OUT_DIR": "/t/build/out", "WINDOWS": "C:\\t\\out", "LINES": "a\nb", "UNSET": None},
    )


def test_only_compilations_are_units():
    assert provenance.Unit.parse(["-vV"]) is None
    assert provenance.Unit.parse(["-", "--crate-name", "___", "--print=file-names"]) is None
    unit = provenance.Unit.parse([
        "--crate-name", "my_lib", "src/lib.rs", "--emit=dep-info,metadata,link",
        "-C", "extra-filename=-abc", "--out-dir", "/t/release/deps",
        "--extern", "dep=/t/release/deps/libdep-1.rmeta", "--extern", "proc_macro",
    ])
    assert unit.record == "/t/release/deps/my_lib-abc.provenance.json"
    assert unit.dep_info == "/t/release/deps/my_lib-abc.d"
    assert unit.externs == ["/t/release/deps/libdep-1.rmeta"]


def test_built_executables_are_named_files_of_a_cargo_profile_directory(tmp_path):
    profile = tmp_path / "target" / "release"
    (profile / "deps").mkdir(parents=True)
    binary, script = profile / "tool", tmp_path / "script.sh"
    for path in (binary, script):
        path.write_text("x")
        path.chmod(0o755)
    (profile / "notes.txt").write_text("x")
    texts = [str(binary), f"--harness={binary}", str(script), str(profile / "notes.txt"),
             str(profile / "absent"), "relative/tool", "--flag"]  # fmt: skip
    assert provenance.built_executables(texts) == [os.path.realpath(binary)]
    assert provenance.built_executables([f"ls -l {binary} && '{binary}' run"]) == [os.path.realpath(binary)]
    assert provenance.built_executables(["it's not a command line"]) == []
    assert provenance.verify([str(script)], [], str(tmp_path / "target"))["status"] == "no-built-executable"


@needs_cargo
def test_executable_built_through_the_wrapper_is_verified(tmp_path):
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    wrapper = provenance.install(str(tmp_path / "root"))
    cargo_build(source, target, wrapper)
    binary = str(target / "release" / "my-app")
    record = provenance.verify([binary], [str(source)], str(target))
    assert record["status"] == "verified"
    (executable,) = record["executables"]
    assert executable["units"] == 3 and executable["reasons"] == [] and executable["environment"] == {}
    # main.rs, lib.rs and part.rs, by their path in the root (the generated include is outside it),
    # each under the unit it compiled into; the build script's source, and what it reruns for
    # (its manifest and, naming nothing, its package); the workspace's manifest and lock.
    assert executable["sources"] == 7 and len(executable["linked"]) == 4
    assert sorted(path for unit in executable["linked"] for path in record["unit_sources"][unit]) == \
        ["Cargo.lock", "Cargo.toml", "app/src/main.rs", "lib/Cargo.toml", "lib/build.rs", "lib/build.rs",
         "lib/src/lib.rs", "lib/src/part.rs"]
    # A build script no build of the agent's ran leaves the unit it built unverified.
    (target / provenance.BUILD_SCRIPTS).unlink()
    unobserved = provenance.verify_executable(binary, [str(source)], build_scripts={})
    assert unobserved["status"] == "unverified" and unobserved["reasons"][0].startswith(
        "my_lib: no build of the agent ran its build script")
    provenance.build_scripts(str(target), {out: None for out in map(str, target.glob("release/build/*/out"))})
    links = provenance.verify([binary], [str(source)], str(target))["executables"][0]  # `links` overrides it
    assert links["status"] == "verified" and links["units"] == 2
    cargo_build(source, target, wrapper)
    # A real change is rebuilt and verified again; its record follows the new bytes.
    (source / "lib/src/part.rs").write_text(SECOND)
    assert "Compiling my-lib" in cargo_build(source, target, wrapper)
    again = provenance.verify([binary], [str(source)], str(target))
    assert again["status"] == "verified"
    assert again["executables"][0]["sources_digest"] != executable["sources_digest"]


def test_a_unit_names_its_source_tree_when_it_reads_a_path_in_the_synchronized_roots(tmp_path, monkeypatch):
    """Any variable counts whose value is a path in the synchronized roots: the manifest
    directory or one a build script sets. A registry crate's own manifest directory, the
    build's output directory beside the source, and values that are no path do not."""
    tmp_path = Path(os.path.realpath(tmp_path))
    monkeypatch.chdir(tmp_path)  # where a relative value would resolve
    source, target = tmp_path / "src", tmp_path / "target"
    env = {"CARGO_MANIFEST_DIR": str(source / "lib"), "ASSETS": str(source / "assets"),
           "REGISTRY": str(tmp_path / "registry" / "dep"), "OUT_DIR": str(target / "release" / "build"),
           "VERSION": "src", "UNSET": None}  # fmt: skip
    assert provenance.source_tree_reads(env, [str(source)]) == ["CARGO_MANIFEST_DIR", "ASSETS"]
    assert provenance.source_tree_reads(env, [str(tmp_path / "elsewhere")]) == []


@needs_cargo
def test_a_dependency_recorded_under_another_schema_is_unverified_until_the_new_wrapper_rebuilds_it(
        tmp_path, monkeypatch):
    """A checkout built by a rig of another schema: its wrapper had another path, so the
    wrapper of this schema compiles every workspace unit again."""
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    binary = str(target / "release" / "my-app")
    with monkeypatch.context() as earlier:
        earlier.setattr(provenance, "WRAPPER", "provenance/build-provenance-unit/1/rustc")
        cargo_build(source, target, provenance.install(str(tmp_path / "root")))
    (record,) = (target / "release" / "deps").glob(f"my_lib-*{provenance.RECORD_SUFFIX}")
    record.write_text(json.dumps({**json.loads(record.read_text()), "schema": "build-provenance-unit/1"}))
    (executable,) = provenance.verify([binary], [str(source)], str(target))["executables"]
    assert executable["status"] == "unverified"
    assert executable["reasons"] == [f"my_lib: its record is of build-provenance-unit/1, not {provenance.UNIT_SCHEMA}"]
    assert "Compiling my-lib" in cargo_build(source, target, provenance.install(str(tmp_path / "root")))
    assert provenance.verify([binary], [str(source)], str(target))["status"] == "verified"


@needs_cargo
def test_an_executable_that_names_its_source_tree_is_refused_and_one_that_embeds_it_verified(tmp_path):
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    wrapper = provenance.install(str(tmp_path / "root"))
    (source / "lib/data.txt").write_text("data")
    (source / "lib/src/part.rs").write_text(
        'pub fn who() -> String { std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/data.txt")).unwrap() }\n')
    cargo_build(source, target, wrapper)
    binary = str(target / "release" / "my-app")
    record = provenance.verify([binary], [str(source)], str(target))
    assert record["status"] == "refused"
    (executable,) = record["executables"]
    assert executable["status"] == "reads-source-tree"
    assert executable["reasons"] == ["my_lib: names its source tree through CARGO_MANIFEST_DIR: embed what it "
                                     "reads (include_bytes!, include_str!) or take its path at run time"]
    (source / "lib/src/part.rs").write_text('pub fn who() -> String { include_str!("../data.txt").to_owned() }\n')
    cargo_build(source, target, wrapper)
    assert provenance.verify([binary], [str(source)], str(target))["status"] == "verified"


@needs_cargo
def test_a_test_executable_the_build_produced_is_verified_and_refused_when_it_names_its_source_tree(tmp_path):
    """A job runs the test executables of `deps/` the build produced, which no text names."""
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    wrapper = provenance.install(str(tmp_path / "root"))
    (source / "lib/tests").mkdir()

    def tests() -> dict:
        env = dict(
            {k: v for k, v in os.environ.items() if k not in (engine.COMPILER, engine.OUTER_COMPILER)},
            **{engine.COMPILER: wrapper, engine.OUTER_COMPILER: wrapper},
        )
        messages = subprocess.run(
            ["cargo", "test", "--no-run", "--release", "--offline", "--message-format=json", "-p", "my-lib",
             "--test", "here", "--target-dir", str(target)],
            cwd=source, env=env, capture_output=True, text=True, check=True).stdout.splitlines()
        return {"tests": [[m["executable"], m["manifest_path"]] for m in map(json.loads, messages)
                          if m.get("reason") == "compiler-artifact" and m.get("executable") and m["profile"]["test"]],
                "build_scripts": reported_scripts("\n".join(messages))}

    (source / "lib/tests/here.rs").write_text('#[test]\nfn here() { assert!(!env!("CARGO_MANIFEST_DIR").is_empty()); }\n')
    built = tests()
    refused = provenance.verify([], [str(source)], str(target), built)
    assert refused["status"] == "refused" and refused["executables"][0]["status"] == "reads-source-tree"
    (source / "lib/tests/here.rs").write_text(
        '#[test]\nfn here() { assert!(!std::env::var("CARGO_MANIFEST_DIR").unwrap().is_empty()); }\n')
    assert provenance.verify([], [str(source)], str(target), tests())["status"] == "verified"


@needs_cargo
def test_reused_unit_of_other_content_is_contradicted(tmp_path):
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    wrapper = provenance.install(str(tmp_path / "root"))
    cargo_build(source, target, wrapper)
    replace_keeping_cargo_fresh(source / "lib/src/part.rs", SECOND)
    assert "Compiling" not in cargo_build(source, target, wrapper)  # cargo's freshness is fooled
    record = provenance.verify([str(target / "release" / "my-app")], [str(source)], str(target))
    assert record["status"] == "refused"
    (executable,) = record["executables"]
    assert executable["status"] == "contradicted"
    assert executable["reasons"] == [
        f"my_lib: compiled from other content of {source / 'lib/src/part.rs'}"
    ]


@needs_cargo
def test_a_stale_example_is_withdrawn_under_both_its_names(tmp_path):
    """Cargo writes an example as `x` and `x-<hash>`, outputs of one unit: once its sources
    change, both are withdrawn, and the unit's record goes with the first."""
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    (source / "app/examples").mkdir()
    (source / "app/examples/probe.rs").write_text('fn main() { println!("{}", my_lib::who()); }\n')
    wrapper = provenance.install(str(tmp_path / "root"))
    cargo_build(source, target, wrapper, "--examples")
    examples = target / "release" / "examples"

    def probes() -> list:
        return sorted(path.name for path in examples.iterdir()
                      if path.name.startswith("probe") and path.is_file() and os.access(path, os.X_OK))

    built = probes()
    assert len(built) == 2
    replace_keeping_cargo_fresh(source / "lib/src/part.rs", SECOND)
    record = provenance.verify([], [str(source)], str(target))
    assert sorted(Path(executable["path"]).name for executable in record["withdrawn"]) == built
    assert probes() == []


@needs_cargo
def test_executable_not_built_through_the_wrapper_is_unverified(tmp_path):
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    cargo_build(source, target, None)
    record = provenance.verify([str(target / "release" / "my-app")], [str(source)], str(target))
    assert record["status"] == "refused"
    assert record["executables"][0]["status"] == "unverified"


@needs_cargo
def test_relinking_against_an_unrecorded_workspace_unit_is_unverified(tmp_path):
    source, target = workspace(tmp_path / "ws"), tmp_path / "target"
    wrapper = provenance.install(str(tmp_path / "root"))
    cargo_build(source, target, wrapper)
    for record in (target / "release" / "deps").glob("my_lib-*.provenance.json"):
        record.unlink()
    record = provenance.verify([str(target / "release" / "my-app")], [str(source)], str(target))
    assert record["executables"][0]["status"] == "unverified"
    assert "compiles synchronized sources but has no compilation record" in "".join(
        record["executables"][0]["reasons"]
    )


def _with_workspace(source: Source) -> Source:
    workspace(source.directory)
    paths = tuple(sorted(p.relative_to(source.directory).as_posix()
                         for p in source.directory.rglob("*") if p.is_file()))
    return replace(source, paths=paths)


@needs_cargo
def test_a_run_refuses_a_binary_it_cannot_tie_to_the_sources(rig):
    hosts, source, tmp_path = rig
    source = _with_workspace(source)
    build = engine.Step("cargo", ("cargo", "build", "--release", "--offline"))
    job = engine.Step("app", ("{target}/release/my-app",))
    work = engine.Work(sides=(engine.Side("source", source, (build,)),), jobs=(engine.Job("source", "app", job),),
                       device="device")
    request = engine.Request(instrument="t", purpose="p", estimate=600, backend="cpu", host="alpha",
                             work=lambda alias: work)
    outcome = engine.execute(request, engine.new_run_id("test"), hosts=hosts, announce=lambda line: None)
    assert outcome.codes == {"app": 0}
    assert "first generated" in (outcome.results / "logs" / "job-app.log").read_text()
    proof = json.loads((outcome.results / "provenance-source.json").read_text())
    assert proof["status"] == "verified" and proof["executables"][0]["units"] == 3

    # The same new bytes here and on the host, with a time older than the build outputs: the
    # mirror transfers nothing and cargo rebuilds nothing, so the old unit would be reused.
    host_copy = tmp_path / "alpha" / "checkouts" / "slot-0" / "src" / "lib/src/part.rs"
    for path in (source.directory / "lib/src/part.rs", host_copy):
        replace_keeping_cargo_fresh(path, SECOND)
    with pytest.raises(engine.RunFailed) as failed:
        engine.execute(request, engine.new_run_id("test"), hosts=hosts, announce=lambda line: None)
    assert failed.value.phase == "build-source" and "provenance" in str(failed.value)
    assert not (failed.value.outcome.results / "logs" / "job-app.log").exists()


@needs_cargo
def test_a_job_finds_only_executables_built_from_its_source(rig):
    """A job that reaches an executable only at run time (a script, through `$MRIG_TARGET`),
    after its source changed: with a build it runs the rebuilt executable; without one the old
    executable is withdrawn before the job, which finds none. It never runs the old one."""
    hosts, source, tmp_path = rig
    source = _with_workspace(source)
    build = engine.Step("cargo", ("cargo", "build", "--release", "--offline"))
    job = engine.Step("app", ("sh", "-c", '"$APP_TARGET/release/my-app"'), (("APP_TARGET", "{target}"),))

    def run(builds: tuple) -> engine.Outcome:
        work = engine.Work(sides=(engine.Side("source", source, builds),), jobs=(engine.Job("source", "app", job),),
                           device="device")
        request = engine.Request(instrument="t", purpose="p", estimate=600, backend="cpu", host="alpha",
                                 work=lambda alias: work)
        return engine.execute(request, engine.new_run_id("test"), hosts=hosts, announce=lambda line: None)

    def output(outcome: engine.Outcome) -> str:
        return (outcome.results / "logs" / "job-app.log").read_text()

    first = run((build,))
    assert first.codes == {"app": 0} and "first generated" in output(first)
    kept = json.loads((first.results / "provenance-source.json").read_text())["kept"]
    assert "my-app" in [Path(path).name for path in kept]  # what its output holds, run from there
    (source.directory / "lib/src/part.rs").write_text(SECOND)
    stale = run(())
    assert stale.codes["app"] != 0 and "first" not in output(stale)
    proof = json.loads((stale.results / "provenance-source.json").read_text())
    assert [Path(e["path"]).name for e in proof["withdrawn"]] == ["my-app"]
    assert "my-app" not in [Path(path).name for path in proof["kept"]]
    rebuilt = run((build,))
    assert rebuilt.codes == {"app": 0} and "second generated" in output(rebuilt)


def test_every_build_step_compiles_through_the_checkouts_recording_wrapper(rig):
    hosts, source, tmp_path = rig
    show = engine.Step("show", (sys.executable, "-c", f"import os; print(os.environ['{engine.COMPILER}'])"))
    work = engine.Work(sides=(engine.Side("source", source, (show,)),))
    request = engine.Request(instrument="t", purpose="p", estimate=600, backend="cpu", host="alpha",
                             work=lambda alias: work)
    outcome = engine.execute(request, engine.new_run_id("test"), hosts=hosts, announce=lambda line: None)
    wrapper = tmp_path / "alpha" / "checkouts" / "slot-0" / provenance.WRAPPER
    assert f"{wrapper}\n" in (outcome.results / "logs" / "build-source.log").read_text()
    assert os.access(wrapper, os.X_OK)


def test_a_build_scripts_inputs_are_what_cargo_reruns_it_for(tmp_path):
    """The manifest and each path the script names with rerun-if-changed, a directory by every
    file under it; the whole package where it names none."""
    package, out = tmp_path / "pkg", tmp_path / "target" / "build" / "pkg-1" / "out"
    (package / "kernels").mkdir(parents=True)
    out.mkdir(parents=True)
    (package / "Cargo.toml").write_text("[package]\n")
    (package / "kernels" / "a.seismic").write_text("a")
    (out.parent / "output").write_text("cargo:rerun-if-changed=kernels\ncargo::rerun-if-changed=build.rs\ncargo:rustc-cfg=x\n"
                                       "cargo:rerun-if-env-changed=KERNELS\ncargo:rustc-env=BUILT=/t/out/x\n")
    assert provenance.build_inputs(str(out), str(package)) == (
        [str(package / "Cargo.toml"), str(package / "kernels"), str(package / "build.rs")], ["KERNELS"], ["BUILT"])
    before = provenance.path_digest(str(package / "kernels"))
    (package / "kernels" / "b.seismic").write_text("b")  # a file added to a watched directory
    assert provenance.path_digest(str(package / "kernels")) != before
    assert provenance.path_digest(str(package / "build.rs")) is None
    (out.parent / "output").write_text("cargo:rustc-cfg=x\n")
    assert provenance.build_inputs(str(out), str(package)) == ([str(package / "Cargo.toml"), str(package)], [], [])


def test_a_units_build_environment_is_what_it_read_that_neither_cargo_nor_its_script_set(tmp_path, monkeypatch):
    """RUSTFLAGS, a variable the build script reruns for and one the unit read at compile time,
    each where set; never cargo's own, the script's `rustc-env`, or an unset one."""
    package, out = tmp_path / "pkg", tmp_path / "target" / "build" / "pkg-1" / "out"
    package.mkdir()
    out.mkdir(parents=True)
    (out.parent / "output").write_text("cargo:rerun-if-env-changed=KERNELS\ncargo:rerun-if-env-changed=UNSET\n"
                                       "cargo:rustc-env=BUILT=/t/out/x\n")
    deps = tmp_path / "deps"
    deps.mkdir()
    (deps / "k-1.d").write_text(f"{deps}/k-1.rlib: {package}/lib.rs\n\n# env-dep:BUILT=/t/out/x\n"
                                "# env-dep:CARGO_PKG_NAME=k\n# env-dep:OUT_DIR=/t/out\n# env-dep:MODE=fast\n")
    for name, value in {"OUT_DIR": str(out), "CARGO_MANIFEST_DIR": str(package), "RUSTFLAGS": "-Copt-level=1",
                        "KERNELS": "all"}.items():
        monkeypatch.setenv(name, value)
    monkeypatch.delenv("UNSET", raising=False)
    unit = provenance.Unit("k", str(deps), "-1", [])
    unit.write_record()
    record = json.loads(Path(unit.record).read_text())
    assert record["build_env"] == {"KERNELS": "all", "MODE": "fast", "RUSTFLAGS": "-Copt-level=1"}


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX jobserver pipe FDs")
@pytest.mark.parametrize("flag", ["--jobserver-auth", "--jobserver-fds"])
def test_jobserver_fds_preserved_across_wrapper(flag, monkeypatch):
    r_fd, w_fd = os.pipe()
    try:
        os.write(w_fd, b"t")
        monkeypatch.setenv("CARGO_MAKEFLAGS", f"-j {flag}={r_fd},{w_fd}")
        monkeypatch.setenv("MAGNITUDE_SCCACHE", "0")
        probe = (
            f"import os, sys; "
            f"os.fstat({r_fd}); os.fstat({w_fd}); "
            f"tok = os.read({r_fd}, 1); assert tok == b't'; os.write({w_fd}, tok)"
        )
        code = provenance.wrap([sys.executable, "-c", probe])
        assert code == 0
        assert os.read(r_fd, 1) == b"t"
    finally:
        os.close(r_fd)
        os.close(w_fd)


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX executable shim")
def test_provenance_composes_with_sccache_and_falls_back_cleanly(tmp_path, monkeypatch):
    deps = tmp_path / "deps"
    deps.mkdir()
    src = tmp_path / "lib.rs"
    src.write_text("pub fn f() {}\n")
    out_rlib = deps / "libws-abc.rlib"
    dep_file = deps / "ws-abc.d"
    log = tmp_path / "sccache.log"

    # Fake rustc named literally `rustc` (matching the rig shim's POSIX basename!).
    real_dir = tmp_path / "real"
    shim_dir = tmp_path / "shim"
    real_dir.mkdir()
    shim_dir.mkdir()
    fake_rustc = real_dir / "rustc"
    fake_rustc.write_text(
        f"#!{sys.executable}\n"
        f"import pathlib\n"
        f"pathlib.Path({str(out_rlib)!r}).write_bytes(b'rlib-bytes')\n"
        f"pathlib.Path({str(dep_file)!r}).write_text('{out_rlib}: {src}\\n')\n"
    )
    fake_rustc.chmod(0o755)
    shim_rustc = shim_dir / "rustc"
    shim_rustc.write_text("#!/bin/sh\nexit 0\n")
    shim_rustc.chmod(0o755)

    # Fake sccache: logs argv and delegates to argv[1:] (real/fake rustc).
    fake_sccache = tmp_path / "fake_sccache"
    fake_sccache.write_text(
        f"#!{sys.executable}\n"
        f"import json, pathlib, subprocess, sys\n"
        f"pathlib.Path({str(log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        f"sys.exit(subprocess.call(sys.argv[1:]))\n"
    )
    fake_sccache.chmod(0o755)

    monkeypatch.setenv("MAGNITUDE_SCCACHE", str(fake_sccache))
    monkeypatch.setenv("RUSTC_WRAPPER", str(shim_rustc))
    monkeypatch.setenv("RUSTC_WORKSPACE_WRAPPER", str(shim_rustc))
    monkeypatch.delenv("OUT_DIR", raising=False)
    monkeypatch.delenv("CARGO_MANIFEST_DIR", raising=False)

    # 1. Workspace unit (Cargo passes [shim/rustc, real/rustc, ...]): runs through sccache AND writes record.
    args = [str(fake_rustc), "--crate-name", "ws", str(src), "--emit=dep-info,link",
            "-C", "extra-filename=-abc", "--out-dir", str(deps)]
    assert provenance.wrap([str(shim_rustc), *args]) == 0
    assert json.loads(log.read_text()) == args
    record_path = deps / f"ws-abc{provenance.RECORD_SUFFIX}"
    assert record_path.exists()
    record = json.loads(record_path.read_text())
    assert record["schema"] == provenance.UNIT_SCHEMA == "build-provenance-unit/6"
    assert record["crate"] == "ws"

    # 2. Registry/dependency unit (`real/rustc` shares basename `rustc` with `shim/rustc`!):
    #    must still route through sccache and write NO workspace provenance record.
    record_path.unlink()
    log.unlink()
    assert provenance.wrap(args) == 0
    assert json.loads(log.read_text()) == args
    assert not record_path.exists()

    # 3. Transparent fallback when sccache returns transport error (exit 2), even if a prior `.d` exists.
    dep_file.write_text("stale-dep-info\n")
    broken_sccache = tmp_path / "broken_sccache"
    broken_sccache.write_text(f"#!{sys.executable}\nimport sys; sys.exit(2)\n")
    broken_sccache.chmod(0o755)
    monkeypatch.setenv("MAGNITUDE_SCCACHE", str(broken_sccache))
    assert provenance.wrap([str(shim_rustc), *args]) == 0
    assert record_path.exists()

    # 4. Foreign workspace wrapper (`clippy-driver` under `cargo clippy`): preserved intact, skips sccache.
    record_path.unlink()
    clippy_log = tmp_path / "clippy.log"
    fake_clippy = tmp_path / "clippy-driver"
    fake_clippy.write_text(
        f"#!{sys.executable}\n"
        f"import json, pathlib, subprocess, sys\n"
        f"pathlib.Path({str(clippy_log)!r}).write_text(json.dumps(sys.argv[1:]))\n"
        f"sys.exit(subprocess.call(sys.argv[1:]))\n"
    )
    fake_clippy.chmod(0o755)
    monkeypatch.setenv("RUSTC_WORKSPACE_WRAPPER", str(fake_clippy))
    monkeypatch.setenv("MAGNITUDE_SCCACHE", str(fake_sccache))
    if log.exists():
        log.unlink()
    assert provenance.wrap([str(fake_clippy), *args]) == 0
    assert json.loads(clippy_log.read_text()) == args
    assert not log.exists()  # sccache was NOT invoked with clippy-driver
    assert record_path.exists()


@pytest.mark.parametrize("flags", [["-C", "incremental=tmp"], ["-Cincremental=tmp"]])
def test_incremental_compiles_directly_and_remaps_only_workspace_paths(tmp_path, monkeypatch, flags):
    calls = []
    monkeypatch.setenv("RUSTC_WRAPPER", "/shim")
    monkeypatch.setenv("RUSTC_WORKSPACE_WRAPPER", "/shim")
    monkeypatch.setenv("MAGNITUDE_SOURCE_ROOT", str(tmp_path))
    monkeypatch.setenv("CARGO_TARGET_DIR", str(tmp_path / "target"))
    monkeypatch.setenv("MAGNITUDE_SCCACHE", "/cache")
    source = tmp_path / "lib.rs"
    source.write_text("pub fn probe() {}")
    dep = tmp_path / "probe.d"
    args = ["/rustc", "--crate-name", "probe", "--emit=dep-info", "--out-dir", str(tmp_path)]

    def compile_unit(argv, *, env, pass_fds):
        calls.append((argv, env))
        dep.write_text(f"{dep}: {source}\n")
        return 0

    monkeypatch.setattr(provenance.subprocess, "call", compile_unit)
    assert provenance.wrap(["/shim", *args, *flags]) == 0
    assert calls == [([*args, *flags, f"--remap-path-prefix={tmp_path.resolve()}=/src"], None)]
    record = json.loads((tmp_path / f"probe{provenance.RECORD_SUFFIX}").read_text())
    assert record["sources"] == {str(source): provenance.digest(str(source))}
    assert provenance.wrap(args) == 0
    registry, env = calls[-1]
    assert registry == ["/cache", *args]
    assert "CARGO_TARGET_DIR" not in env


def test_projected_unit_keeps_physical_files_and_rejects_embedded_view_after_teardown(tmp_path, monkeypatch):
    slot, view = tmp_path / "slot", tmp_path / "view"
    src, deps = view / "src", view / "target/release/deps"
    src.mkdir(parents=True)
    deps.mkdir(parents=True)
    app = deps / "app-abc"
    app.write_bytes(b"exe")
    (src / "main.rs").write_text("fn main() {}")
    monkeypatch.chdir(src)
    monkeypatch.setenv("MAGNITUDE_SOURCE_ROOT", str(src))
    monkeypatch.setenv("MAGNITUDE_LOCAL_CHECKOUT", str(slot))
    monkeypatch.delenv("OUT_DIR", raising=False)
    unit = provenance.Unit("app", str(deps), "-abc", [])
    Path(unit.dep_info).write_text(f"{app}: main.rs\n# env-dep:CARGO_MANIFEST_DIR={src}\n")
    unit.write_record()
    monkeypatch.chdir(tmp_path)
    view.rename(slot)
    physical_app = slot / "target/release/deps/app-abc"
    proof = provenance.verify_executable(str(physical_app), [str(slot / "src")])
    assert proof["status"] == "reads-source-tree"
    assert "CARGO_MANIFEST_DIR" in proof["reasons"][0]
    if os.name == "posix":
        view.symlink_to(tmp_path / "unrelated")
        assert provenance.verify_executable(str(physical_app), [str(slot / "src")])["status"] == "reads-source-tree"
    (slot / "src/main.rs").write_text("fn main() { panic!() }")
    assert provenance.verify_executable(str(physical_app), [str(slot / "src")])["status"] == "contradicted"
