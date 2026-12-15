"""Local offline verification (`mrig verify-offline`) and kernel failure replay (`mrig replay`).

Single owner for delegating offline verification and local case replay directly to
`magnitude-inspect` (reusing the built release binary when present, else `cargo run --release
-p magnitude-executor --bin magnitude-inspect` — zero second daemon, zero duplicate compiler),
and for remote hardware bundle replay (`mrig replay CASE.json --host HOST`), which recompiles
only the tiny shader/launch bundle locally (`--emit-bundle`), stages only that bundle to the
host via `mrig`'s existing staging/holds/results, and runs the cached remote `seismic-exec
replay-bundle` with zero engine rebuild for shader-only changes.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

from . import engine, selectors, sources, store, sync
from .connection import HostError, HostRun, Remote, connect, read
from .hosts import Hosts

BUNDLE_MANIFEST = "bundle.json"
REMOTE_RUNNER_SUBDIR = ("cache", "seismic-exec")
BACKEND_FEATURES = {
    "cuda": "live-cuda",
    "metal": "live-metal",
    "vulkan": "live-vulkan",
}


def inspect_command(inference: Path, args: list[str], *, rebuild: bool = False) -> list[str]:
    """Command to invoke `magnitude-inspect` locally: reuse the prebuilt release binary when
    available (or `MAGNITUDE_INSPECT` env override), else `cargo run --release`."""
    override = os.environ.get("MAGNITUDE_INSPECT")
    if override and not rebuild:
        override_path = Path(override)
        if override_path.is_file() and os.access(override_path, os.X_OK):
            return [str(override_path), *args]
    target_dir = Path(os.environ["CARGO_TARGET_DIR"]) if "CARGO_TARGET_DIR" in os.environ else inference / "target"
    binary_name = "magnitude-inspect.exe" if os.name == "nt" else "magnitude-inspect"
    binary = target_dir / "release" / binary_name
    if not rebuild and binary.is_file() and os.access(binary, os.X_OK):
        return [str(binary), *args]
    return ["cargo", "run", "--release", "-p", "magnitude-executor", "--bin", "magnitude-inspect", "--", *args]


def backend_feature(backend: str) -> str:
    feature = BACKEND_FEATURES.get(backend)
    if feature is None:
        raise SystemExit(f"replay: unsupported remote backend `{backend}` (expected one of {', '.join(BACKEND_FEATURES)})")
    return feature


def cached_runner_path(remote: Remote, backend: str) -> str:
    name = "seismic-exec.exe" if remote.windows else "seismic-exec"
    return remote.path(*REMOTE_RUNNER_SUBDIR, backend, name)


def _normalize_backend(raw: str | None) -> str | None:
    if not raw:
        return None
    lowered = raw.strip().lower()
    if lowered.startswith("cuda"):
        return "cuda"
    if lowered in BACKEND_FEATURES:
        return lowered
    return None


def infer_backend(case_path: Path, bundle_dir: Path | None = None, remote: Remote | None = None) -> str | None:
    """Infer target backend (`cuda`, `metal`, `vulkan`) from `bundle.json`, `CASE.json`, or host."""
    candidates: list[Path] = []
    if bundle_dir is not None:
        candidates.append(bundle_dir / BUNDLE_MANIFEST)
    candidates.append(case_path)
    for path in candidates:
        if not path.is_file():
            continue
        try:
            data = json.loads(path.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            for key in ("backend", "target_backend"):
                found = _normalize_backend(data.get(key) if isinstance(data.get(key), str) else None)
                if found:
                    return found
            target = data.get("target")
            if isinstance(target, dict):
                found = _normalize_backend(target.get("backend") if isinstance(target.get("backend"), str) else None)
                if found:
                    return found
    if remote is not None:
        for backend in remote.backends:
            found = _normalize_backend(backend)
            if found:
                return found
    return None


def emit_bundle(inference: Path, case_path: Path, bundle_dir: Path, *, rebuild: bool = False) -> list[str]:
    """Run `magnitude-inspect replay <CASE.json> --emit-bundle <bundle_dir>` locally and return
    the relative file paths inside `bundle_dir`."""
    bundle_dir.mkdir(parents=True, exist_ok=True)
    argv = inspect_command(
        inference, ["replay", str(case_path), "--emit-bundle", str(bundle_dir)], rebuild=rebuild
    )
    completed = subprocess.run(argv, cwd=inference, capture_output=True, text=True)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise SystemExit(f"replay: local bundle emit failed (exit {completed.returncode}):\n{detail}")
    manifest = bundle_dir / BUNDLE_MANIFEST
    if not manifest.is_file():
        raise SystemExit(f"replay: local bundle emit did not produce {manifest}")
    files = sorted(
        str(path.relative_to(bundle_dir))
        for path in bundle_dir.rglob("*")
        if path.is_file()
    )
    return files


def _remote_runner_exists(remote: Remote, runner_path: str) -> bool:
    probe = "import os, sys; sys.exit(0 if os.path.isfile(sys.argv[1]) and os.access(sys.argv[1], os.X_OK) else 1)"
    code, _, _ = read(remote, remote.command([remote.python, "-c", probe, runner_path], cwd=remote.root)[-1])
    return code == 0


def _ensure_remote_runner(remote: Remote, backend: str, *, rebuild: bool = False,
                          purpose: str = "build cached seismic-exec runner for bundle replay") -> str:
    """Return the cached `seismic-exec` path on `remote`, building ONLY `seismic-exec` if absent."""
    runner_path = cached_runner_path(remote, backend)
    if not rebuild and _remote_runner_exists(remote, runner_path):
        return runner_path
    feature = backend_feature(backend)
    install_script = (
        "import os, shutil, sys; src, dst = sys.argv[1], sys.argv[2]; "
        "os.makedirs(os.path.dirname(dst), exist_ok=True); "
        "tmp = dst + f'.{os.getpid()}'; shutil.copy2(src, tmp); os.replace(tmp, dst)"
    )
    binary_rel = "release/seismic-exec.exe" if remote.windows else "release/seismic-exec"
    build_step = engine.Step(
        "seismic-exec",
        ("cargo", "build", "--release", "-p", "seismic-exec", "--bin", "seismic-exec", "--features", feature),
    )
    install_step = engine.Step(
        "install-runner",
        ("{python}", "-c", install_script, f"{{target}}/{binary_rel}", runner_path),
    )
    with sources.opened(sources.WORKTREE) as source:
        request = engine.Request(
            instrument="replay-runner",
            purpose=purpose,
            estimate=300.0,
            backend=backend,
            work=lambda _host: engine.Work(
                sides=(engine.Side("source", source, (build_step,)),),
                jobs=(engine.Job("source", "install-runner", install_step),),
                device=None,
            ),
            host=remote.alias,
        )
        run_id = engine.new_run_id("replay-runner")
        engine.execute(request, run_id, command=("replay", "--rebuild-runner", "--host", remote.alias))
        engine.complete(run_id)
    return runner_path


def build_remote_replay_plan(
    remote: Remote,
    run_id: str,
    backend: str,
    runner_path: str,
    bundle_rel_dir: str,
    *,
    purpose: str,
    estimate: float,
    who_str: str,
    warm_rebind: bool = False,
) -> dict[str, Any]:
    """Build a minimal `host/agent.py` plan that takes a `device` hold and executes the cached
    `seismic-exec replay-bundle` on the staged bundle directory (zero checkout, zero build)."""
    run_root = remote.path("runs", run_id)
    bundle_remote = f"{run_root}/{bundle_rel_dir}"
    result_remote = f"{run_root}/replay-result.json"
    argv = [runner_path, "replay-bundle", bundle_remote, "--backend", backend]
    if warm_rebind:
        argv.append("--warm-rebind")
    argv.append("--json")
    ops = [
        {"op": "phase", "phase": "queue-device"},
        {"op": "hold", "kind": "device"},
        {"op": "phase", "phase": "job-replay"},
        {
            "op": "run",
            "argv": argv,
            "cwd": remote.root,
            "env": dict(remote.env),
            "stdout_to": result_remote,
            "job": "replay",
        },
        {"op": "release", "kind": "device"},
    ]
    return {
        "info": {"who": who_str, "purpose": purpose, "estimate": estimate},
        "ops": ops,
    }


def _nested_bool(report: dict[str, Any], *keys: str) -> bool | None:
    for key in keys:
        val = report.get(key)
        if isinstance(val, bool):
            return val
        if isinstance(val, dict) and isinstance(val.get("ok"), bool):
            return val["ok"]
    return None


def _timing_us(report: dict[str, Any]) -> float | None:
    if isinstance(report.get("total_isolated_replay_ms"), (int, float)):
        return float(report["total_isolated_replay_ms"]) * 1000.0
    timing = report.get("timing")
    if isinstance(timing, dict):
        for key in ("median_us", "mean_us", "min_us", "us"):
            if isinstance(timing.get(key), (int, float)):
                return float(timing[key])
    for key in ("median_us", "timing_us", "mean_us"):
        if isinstance(report.get(key), (int, float)):
            return float(report[key])
    return None


def _max_abs_err(report: dict[str, Any]) -> float | None:
    for section_key in ("reference", "correctness"):
        sec = report.get(section_key)
        if isinstance(sec, dict) and isinstance(sec.get("max_abs_err"), (int, float)):
            return float(sec["max_abs_err"])
    if isinstance(report.get("max_abs_err"), (int, float)):
        return float(report["max_abs_err"])
    return None


def format_replay_report(
    report: dict[str, Any],
    *,
    host: str | None = None,
    case_path: Path | None = None,
    run_dir: Path | None = None,
) -> list[str]:
    """Format driver compilation, execution, reference correctness, and isolated timing cleanly."""
    if "overall_ok" in report and isinstance(report.get("launches"), list):
        status = "PASS" if report["overall_ok"] else "FAIL"
        case_id = report.get("case_id") or (case_path.name if case_path else "case")
        backend = report.get("backend") or "?"
        device = report.get("device_name") or host or "local"
        lines = [
            f"replay · {case_id} · {backend} · {device} · {status} "
            f"(isolated kernel replay — separate from model A/B)",
            f"  launches       : {report.get('passed_launches', 0)} passed, "
            f"{report.get('failed_launches', 0)} failed, {report.get('blocked_launches', 0)} blocked",
            f"  driver compile : {float(report.get('total_compile_ms', 0.0)):.2f} ms total",
            f"  isolated timing: {float(report.get('total_isolated_replay_ms', 0.0)):.3f} ms total",
        ]
        for launch in report["launches"]:
            if not isinstance(launch, dict):
                continue
            lname = launch.get("name") or launch.get("entry") or f"launch-{launch.get('index', '?')}"
            lstatus = launch.get("status", "?")
            detail = launch.get("error") or launch.get("compile_error") or launch.get("exec_error") or ""
            suffix = f" ({detail})" if detail else ""
            lines.append(f"  - {lname}: {lstatus}{suffix}")
        if run_dir is not None:
            lines.append(f"  results        : {run_dir}")
        return lines

    kernel = report.get("kernel") or report.get("entry") or (case_path.name if case_path else "case")
    backend = report.get("backend") or "?"
    where = host or "local"
    lines = [f"replay · {kernel} · {backend} · {where} (isolated kernel replay — separate from model A/B)"]

    comp = report.get("compile") if isinstance(report.get("compile"), dict) else {}
    comp_ok = _nested_bool(report, "compile", "compile_ok")
    if comp_ok is not None or comp:
        status = "ok" if comp_ok else "FAILED"
        extra = []
        if isinstance(comp.get("ms"), (int, float)):
            extra.append(f"{comp['ms']:.2f} ms")
        if comp.get("error"):
            extra.append(str(comp["error"]))
        lines.append(f"  driver compile : {status}" + (f" ({', '.join(extra)})" if extra else ""))

    exec_sec = report.get("execution") if isinstance(report.get("execution"), dict) else {}
    exec_ok = _nested_bool(report, "execution", "execute", "exec_ok")
    if exec_ok is not None or exec_sec:
        status = "ok" if exec_ok else "FAILED"
        err = exec_sec.get("error") or report.get("error")
        lines.append(f"  execution      : {status}" + (f" ({err})" if err else ""))

    ref_sec = report.get("reference") if isinstance(report.get("reference"), dict) else (
        report.get("correctness") if isinstance(report.get("correctness"), dict) else {}
    )
    ref_ok = _nested_bool(report, "reference", "correctness", "reference_ok")
    max_abs = _max_abs_err(report)
    if ref_ok is not None or ref_sec or max_abs is not None:
        status = "ok" if ref_ok is not False else "FAILED"
        details = []
        if max_abs is not None:
            details.append(f"max_abs_err={max_abs:.3e}")
        if isinstance(ref_sec.get("max_rel_err"), (int, float)):
            details.append(f"max_rel_err={ref_sec['max_rel_err']:.3e}")
        if ref_sec.get("mismatches") is not None:
            details.append(f"mismatches={ref_sec['mismatches']}")
        if ref_sec.get("error"):
            details.append(str(ref_sec["error"]))
        lines.append(f"  reference      : {status}" + (f" ({', '.join(details)})" if details else ""))

    timing = report.get("timing") if isinstance(report.get("timing"), dict) else {}
    t_us = _timing_us(report)
    if t_us is not None:
        parts = [f"{t_us:.2f} µs"]
        if isinstance(timing.get("min_us"), (int, float)) and isinstance(timing.get("max_us"), (int, float)):
            parts.append(f"min {timing['min_us']:.2f} / max {timing['max_us']:.2f} µs")
        if timing.get("iterations") is not None:
            parts.append(f"{timing['iterations']} iters")
        lines.append(f"  isolated timing: {', '.join(parts)}")

    if run_dir is not None:
        lines.append(f"  results        : {run_dir}")
    return lines


def format_replay_diff(before: dict[str, Any], after: dict[str, Any]) -> list[str]:
    """Compare a saved replay JSON report (`before`) against the current replay report (`after`)."""
    lines = ["diff (before → after):"]
    for label, keys in (
        ("driver compile", ("compile", "compile_ok")),
        ("execution", ("execution", "execute", "exec_ok")),
        ("reference", ("reference", "correctness", "reference_ok")),
    ):
        b_val = _nested_bool(before, *keys)
        a_val = _nested_bool(after, *keys)
        if b_val is not None or a_val is not None:
            b_str = "ok" if b_val else ("FAILED" if b_val is False else "n/a")
            a_str = "ok" if a_val else ("FAILED" if a_val is False else "n/a")
            marker = "  (changed)" if b_val != a_val else ""
            lines.append(f"  {label:<15}: {b_str} → {a_str}{marker}")
    b_err, a_err = _max_abs_err(before), _max_abs_err(after)
    if b_err is not None and a_err is not None:
        lines.append(f"  {'max_abs_err':<15}: {b_err:.3e} → {a_err:.3e}")
    b_us, a_us = _timing_us(before), _timing_us(after)
    if b_us is not None and a_us is not None:
        delta = a_us - b_us
        rel = (100.0 * delta / b_us) if b_us else 0.0
        lines.append(f"  {'isolated timing':<15}: {b_us:.2f} µs → {a_us:.2f} µs ({rel:+.1f}%)")
    if len(lines) == 1:
        lines.append("  no comparable numeric or status fields")
    return lines


def _report_ok(report: dict[str, Any], exit_code: int) -> bool:
    if exit_code != 0:
        return False
    if isinstance(report.get("overall_ok"), bool):
        return report["overall_ok"]
    if isinstance(report.get("ok"), bool):
        return report["ok"]
    for keys in (("compile", "compile_ok"), ("execution", "execute", "exec_ok"), ("reference", "correctness", "reference_ok")):
        if _nested_bool(report, *keys) is False:
            return False
    return True


def _load_json_file(path: Path, label: str) -> dict[str, Any]:
    if not path.is_file():
        raise SystemExit(f"replay: {label} file not found: {path}")
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise SystemExit(f"replay: invalid JSON in {path}: {error}") from None
    if not isinstance(data, dict):
        raise SystemExit(f"replay: expected JSON object in {path}")
    return data


def run_verify_offline(arguments: argparse.Namespace) -> int:
    inference = sources.checkout()
    args = ["verify"]
    if arguments.backend:
        args += ["--backend", arguments.backend]
    if arguments.profile is not None:
        args += ["--profile", str(arguments.profile)]
    if arguments.models:
        args += ["--models", arguments.models]
    if getattr(arguments, "require_toolchain", False):
        args.append("--require-toolchain")
    if getattr(arguments, "diff", None) is not None:
        args += ["--diff", str(arguments.diff)]
    if getattr(arguments, "out", None) is not None:
        args += ["--out", str(arguments.out)]
    if getattr(arguments, "emit_cases", None) is not None:
        args += ["--emit-cases", str(arguments.emit_cases)]
    if getattr(arguments, "measured_ms", None) is not None:
        args += ["--measured-ms", str(arguments.measured_ms)]
    if getattr(arguments, "measured_delta_ms", None) is not None:
        args += ["--measured-delta-ms", str(arguments.measured_delta_ms)]
    if arguments.json:
        args.append("--json")
    argv = inspect_command(inference, args, rebuild=arguments.rebuild)
    completed = subprocess.run(argv, cwd=inference)
    return completed.returncode


def run_replay(arguments: argparse.Namespace) -> int:
    case_path = Path(arguments.case)
    if not case_path.is_file():
        raise SystemExit(f"replay: case file not found: {case_path}")
    before = _load_json_file(Path(arguments.diff), "--diff") if arguments.diff else None
    inference = sources.checkout()

    if not arguments.host:
        return _run_local_replay(arguments, inference, case_path, before)
    return _run_remote_replay(arguments, inference, case_path, before)


def _run_local_replay(
    arguments: argparse.Namespace,
    inference: Path,
    case_path: Path,
    before: dict[str, Any] | None,
) -> int:
    args = ["replay", str(case_path)]
    if arguments.emit_bundle is not None:
        args += ["--emit-bundle", str(arguments.emit_bundle)]
    if arguments.json:
        args.append("--json")
    argv = inspect_command(inference, args, rebuild=arguments.rebuild)
    capture = before is not None or arguments.out is not None
    completed = subprocess.run(argv, cwd=inference, capture_output=capture, text=True)
    if capture:
        if completed.stdout:
            print(completed.stdout, end="")
        if completed.stderr:
            print(completed.stderr, end="", file=sys.stderr)
        parsed = None
        try:
            parsed = json.loads(completed.stdout)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            if arguments.out is not None:
                Path(arguments.out).write_text(json.dumps(parsed, indent=2) + "\n")
            if before is not None:
                for line in format_replay_diff(before, parsed):
                    print(line)
    return completed.returncode


def _run_remote_replay(
    arguments: argparse.Namespace,
    inference: Path,
    case_path: Path,
    before: dict[str, Any] | None,
) -> int:
    run_id = engine.new_run_id("replay")
    results_dir = store.results() / run_id
    bundle_dir = results_dir / sync.RUN_INPUTS / "bundle"
    bundle_files = emit_bundle(inference, case_path, bundle_dir, rebuild=arguments.rebuild)

    hosts = Hosts.load()
    try:
        config = hosts.host(arguments.host)
        remote = connect(config)
    except HostError as error:
        raise SystemExit(f"replay: {error}") from None

    backend = arguments.backend or infer_backend(case_path, bundle_dir, remote)
    if not backend:
        raise SystemExit("replay: could not infer --backend from bundle/case/host; pass --backend <metal|vulkan|cuda>")

    runner_path = _ensure_remote_runner(remote, backend, rebuild=arguments.rebuild_runner)
    purpose = arguments.purpose or f"isolated kernel replay of {case_path.name} on {remote.alias} ({backend})"
    plan = build_remote_replay_plan(
        remote,
        run_id,
        backend,
        runner_path,
        f"{sync.RUN_INPUTS}/bundle",
        purpose=purpose,
        estimate=arguments.estimate,
        who_str=engine.who(inference),
        warm_rebind=getattr(arguments, "warm_rebind", False),
    )

    remote_run_dir = remote.path("runs", run_id)
    ended: dict[str, Any] | None = None
    with HostRun.staging(remote, run_id) as start:
        sync.push(remote, bundle_files, bundle_dir, f"{remote_run_dir}/{sync.RUN_INPUTS}/bundle")
        host_run = start(plan)
    try:
        for event in host_run.follow(0):
            if event.get("event") == "ended":
                ended = event
                break
        sync.fetch_answer(remote, remote_run_dir, results_dir)
    finally:
        host_run.fetched()

    codes = (ended or {}).get("codes") or {}
    phases = (ended or {}).get("phases") or []
    failed = (ended or {}).get("failed")
    rig_record = {
        "run": run_id,
        "seconds": round(sum(p.get("seconds", 0.0) for p in phases), 3),
        "phases": phases,
        "host": remote.alias,
        "codes": codes,
        "failed": failed,
        "instrument": "replay",
        "purpose": purpose,
        "backend": backend,
        "case": str(case_path),
    }
    (results_dir / "rig.json").write_text(json.dumps(rig_record, indent=2))

    exit_code = int(codes.get("replay", 1))
    result_path = results_dir / "replay-result.json"
    parsed: dict[str, Any] | None = None
    if result_path.is_file():
        raw_text = result_path.read_text(errors="replace").strip()
        if raw_text:
            try:
                candidate = json.loads(raw_text)
                if isinstance(candidate, dict):
                    parsed = candidate
            except json.JSONDecodeError:
                parsed = None

    if parsed is not None:
        if arguments.out is not None:
            Path(arguments.out).write_text(json.dumps(parsed, indent=2) + "\n")
        if arguments.json:
            print(json.dumps(parsed, indent=2))
        else:
            for line in format_replay_report(parsed, host=remote.alias, case_path=case_path, run_dir=results_dir):
                print(line)
            if before is not None:
                for line in format_replay_diff(before, parsed):
                    print(line)
        return 0 if _report_ok(parsed, exit_code) else 1

    log_path = results_dir / "logs" / "job-replay.log"
    print(f"replay FAILED on {remote.alias} (exit {exit_code}); results in {results_dir}")
    if log_path.is_file():
        for line in log_path.read_text(errors="replace").splitlines()[-20:]:
            print(f"  {line}")
    return 1


def configure_verify_offline(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="all",
                        help="target selector (all, metal, metal-apple10, vulkan, cuda, cuda-sm120, cpu; default all)")
    parser.add_argument("--profile", type=Path, help="explicit target profile JSON path")
    parser.add_argument("--models", default="all", help="comma-separated model filters or 'all'")
    parser.add_argument("--require-toolchain", action="store_true",
                        help="fail if the local backend compiler/validator for any target is unavailable")
    parser.add_argument("--diff", type=Path, metavar="BEFORE.json",
                        help="compare verification report against an earlier OfflineVerifyReport JSON")
    parser.add_argument("--out", type=Path, metavar="AFTER.json",
                        help="write OfflineVerifyReport JSON to this path alongside table output")
    parser.add_argument("--emit-cases", type=Path, metavar="DIR",
                        help="directory for emitted failure CASE.json files (feeds `mrig replay`)")
    parser.add_argument("--measured-ms", type=float, metavar="MS",
                        help="observed whole-step duration in ms for single-model floor comparison")
    parser.add_argument("--measured-delta-ms", type=float, metavar="MS",
                        help="measurement uncertainty in ms paired with --measured-ms")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON report")
    parser.add_argument("--warm-rebind", action="store_true",
                        help="remote mode: run warm execution and shifted-offset rebind verification")
    parser.add_argument("--rebuild", action="store_true",
                        help="force `cargo run --release` instead of reusing prebuilt magnitude-inspect")
    parser.set_defaults(handler=run_verify_offline, offline_local=True)


def configure_replay(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("case", type=Path, help="saved failure/replay case JSON")
    parser.add_argument("--host", help="remote host alias for isolated hardware bundle replay")
    parser.add_argument("--backend", choices=tuple(BACKEND_FEATURES),
                        help="target backend for remote replay (default inferred from bundle/case/host)")
    parser.add_argument("--diff", type=Path, metavar="BEFORE.json",
                        help="compare replay result JSON against an earlier saved report")
    parser.add_argument("--out", type=Path, metavar="AFTER.json",
                        help="write replay result JSON to this path for future --diff comparisons")
    parser.add_argument("--emit-bundle", type=Path, metavar="DIR",
                        help="local mode: emit standalone replay bundle into DIR")
    parser.add_argument("--json", action="store_true", help="emit machine-readable JSON output")
    parser.add_argument("--purpose", help="purpose recorded in rig.json for remote replay")
    parser.add_argument("--estimate", type=selectors.seconds, default=60.0,
                        help="estimate for remote replay hold (default 60s)")
    parser.add_argument("--warm-rebind", action="store_true",
                        help="remote mode: run warm execution and shifted-offset rebind verification")
    parser.add_argument("--rebuild", action="store_true",
                        help="force `cargo run --release` for local magnitude-inspect")
    parser.add_argument("--rebuild-runner", action="store_true",
                        help="rebuild cached remote seismic-exec binary on the host")
    parser.set_defaults(handler=run_replay)
