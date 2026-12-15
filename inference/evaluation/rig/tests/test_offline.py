"""Tests for `mrig verify-offline` and `mrig replay` (local + remote shader-bundle replay)."""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

from magnitude_rig import cli, offline
from magnitude_rig.connection import Remote


def _make_executable(path: Path, body: str = "#!/bin/sh\nexit 0\n") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body)
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_inspect_command_reuses_prebuilt_binary_and_falls_back_to_cargo(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAGNITUDE_INSPECT", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)

    # Absent binary -> cargo run --release
    cmd = offline.inspect_command(tmp_path, ["verify", "--backend", "metal"])
    assert cmd == [
        "cargo", "run", "--release", "-p", "magnitude-executor", "--bin", "magnitude-inspect",
        "--", "verify", "--backend", "metal",
    ]

    # Prebuilt binary present -> direct execution (zero cargo overhead)
    binary = _make_executable(tmp_path / "target" / "release" / "magnitude-inspect")
    cmd_prebuilt = offline.inspect_command(tmp_path, ["verify", "--backend", "metal"])
    assert cmd_prebuilt == [str(binary), "verify", "--backend", "metal"]

    # Explicit --rebuild -> forces cargo run --release
    cmd_rebuild = offline.inspect_command(tmp_path, ["verify", "--backend", "metal"], rebuild=True)
    assert cmd_rebuild[0] == "cargo"


def test_cli_verify_offline_delegates_to_magnitude_inspect(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("MAGNITUDE_INSPECT", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    binary = _make_executable(tmp_path / "target" / "release" / "magnitude-inspect")
    monkeypatch.setattr(offline.sources, "checkout", lambda: tmp_path)

    captured = {}

    def fake_run(argv, cwd=None, **kwargs):
        captured["argv"] = argv
        captured["cwd"] = cwd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(offline.subprocess, "run", fake_run)
    code = cli.main(["verify-offline", "--backend", "cuda-sm120", "--models", "lfm3,qwen", "--json"])
    assert code == 0
    assert captured["cwd"] == tmp_path
    assert captured["argv"] == [str(binary), "verify", "--backend", "cuda-sm120", "--models", "lfm3,qwen", "--json"]

    before = tmp_path / "before.json"
    after = tmp_path / "after.json"
    cases = tmp_path / "cases"
    code = cli.main([
        "verify-offline",
        "--backend", "metal-apple10",
        "--models", "qwen",
        "--require-toolchain",
        "--diff", str(before),
        "--out", str(after),
        "--emit-cases", str(cases),
    ])
    assert code == 0
    assert captured["argv"] == [
        str(binary), "verify",
        "--backend", "metal-apple10",
        "--models", "qwen",
        "--require-toolchain",
        "--diff", str(before),
        "--out", str(after),
        "--emit-cases", str(cases),
    ]


def test_cli_local_replay_delegates_to_magnitude_inspect_and_diffs(tmp_path: Path, monkeypatch, capsys):
    monkeypatch.delenv("MAGNITUDE_INSPECT", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    binary = _make_executable(tmp_path / "target" / "release" / "magnitude-inspect")
    monkeypatch.setattr(offline.sources, "checkout", lambda: tmp_path)

    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps({"kernel": "dense_expand", "backend": "metal"}))
    before_file = tmp_path / "before.json"
    before_file.write_text(json.dumps({
        "kernel": "dense_expand",
        "backend": "metal",
        "compile": {"ok": True},
        "execution": {"ok": True},
        "reference": {"ok": True, "max_abs_err": 1e-4},
        "timing": {"median_us": 100.0},
    }))
    after_out = tmp_path / "after.json"

    after_payload = {
        "kernel": "dense_expand",
        "backend": "metal",
        "compile": {"ok": True},
        "execution": {"ok": True},
        "reference": {"ok": True, "max_abs_err": 5e-5},
        "timing": {"median_us": 80.0},
    }

    captured = {}

    def fake_run(argv, cwd=None, capture_output=False, text=False):
        captured["argv"] = argv
        return SimpleNamespace(returncode=0, stdout=json.dumps(after_payload) + "\n", stderr="")

    monkeypatch.setattr(offline.subprocess, "run", fake_run)
    code = cli.main(["replay", str(case_file), "--json", "--diff", str(before_file), "--out", str(after_out)])
    assert code == 0
    assert captured["argv"] == [str(binary), "replay", str(case_file), "--json"]
    assert json.loads(after_out.read_text()) == after_payload
    out = capsys.readouterr().out
    assert "diff (before → after):" in out
    assert "100.00 µs → 80.00 µs (-20.0%)" in out


def test_remote_replay_emits_bundle_stages_only_bundle_and_runs_cached_runner(tmp_path: Path, monkeypatch, capsys):
    """Remote hardware mode emits bundle locally, stages ONLY the tiny bundle directory,
    skips any engine/cargo build when cached seismic-exec exists, and formats the full report + diff."""
    monkeypatch.delenv("MAGNITUDE_INSPECT", raising=False)
    monkeypatch.delenv("CARGO_TARGET_DIR", raising=False)
    _make_executable(tmp_path / "target" / "release" / "magnitude-inspect")
    monkeypatch.setattr(offline.sources, "checkout", lambda: tmp_path)
    results_root = tmp_path / "results"
    results_root.mkdir()
    monkeypatch.setattr(offline.store, "results", lambda: results_root)

    case_file = tmp_path / "case.json"
    case_file.write_text(json.dumps({"kernel": "dense_expand", "backend": "metal"}))
    before_file = tmp_path / "before.json"
    before_file.write_text(json.dumps({
        "kernel": "dense_expand",
        "backend": "metal",
        "compile": {"ok": False},
        "execution": {"ok": False},
        "timing": {"median_us": 120.0},
    }))

    # 1. Fake local `magnitude-inspect replay --emit-bundle <dir>`
    def fake_subprocess_run(argv, cwd=None, capture_output=False, text=False):
        idx = argv.index("--emit-bundle")
        bdir = Path(argv[idx + 1])
        bdir.mkdir(parents=True, exist_ok=True)
        (bdir / "bundle.json").write_text(json.dumps({"kernel": "dense_expand", "backend": "metal"}))
        (bdir / "kernel.metal").write_text("kernel void dense_expand() {}\n")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(offline.subprocess, "run", fake_subprocess_run)

    # 2. Fake host connection + cached runner present (zero cargo build!)
    fake_remote = Remote(
        alias="m2-pro-01",
        local=False,
        windows=False,
        system="Darwin",
        machine="arm64",
        python="python3",
        root="/remote/rig",
        models="/remote/models",
        package="/remote/agent.zip",
        env={},
        backends=("metal",),
        ready=True,
    )
    monkeypatch.setattr(offline.Hosts, "load", classmethod(lambda cls: SimpleNamespace(host=lambda name: fake_remote)))
    monkeypatch.setattr(offline, "connect", lambda cfg: fake_remote)
    monkeypatch.setattr(offline, "_remote_runner_exists", lambda remote, path: True)

    staged = {}
    started_plan = {}
    replay_json = {
        "ok": True,
        "kernel": "dense_expand",
        "backend": "metal",
        "compile": {"ok": True, "ms": 14.2},
        "execution": {"ok": True},
        "reference": {"ok": True, "max_abs_err": 1.2e-5, "max_rel_err": 3.4e-5, "mismatches": 0},
        "timing": {"median_us": 42.5, "min_us": 41.0, "max_us": 45.0, "iterations": 50},
    }

    def fake_push(remote, paths, tree, destination, alike=None):
        staged["paths"] = paths
        staged["destination"] = destination

    class _FakeHostRun:
        def follow(self, after):
            yield {"event": "ended", "codes": {"replay": 0}, "phases": [{"phase": "job-replay", "seconds": 0.4}], "failed": None}

        def fetched(self):
            staged["fetched_marked"] = True

    class _FakeStaging:
        def __enter__(self):
            def start(plan):
                started_plan["plan"] = plan
                return _FakeHostRun()
            return start

        def __exit__(self, *args):
            return False

    def fake_fetch_answer(remote, remote_run_dir, local_results_dir):
        local_results_dir.mkdir(parents=True, exist_ok=True)
        (local_results_dir / "replay-result.json").write_text(json.dumps(replay_json))

    monkeypatch.setattr(offline.sync, "push", fake_push)
    monkeypatch.setattr(offline.HostRun, "staging", classmethod(lambda cls, remote, run_id: _FakeStaging()))
    monkeypatch.setattr(offline.sync, "fetch_answer", fake_fetch_answer)
    monkeypatch.setattr(offline.engine, "who", lambda tree: "tester")

    code = cli.main(["replay", str(case_file), "--host", "m2-pro-01", "--diff", str(before_file)])
    assert code == 0

    # Only the tiny bundle files were staged (zero engine source files!)
    assert staged["paths"] == ["bundle.json", "kernel.metal"]
    assert staged["fetched_marked"] is True

    # Plan has ZERO checkout/build ops — only device hold + cached seismic-exec replay-bundle
    ops = started_plan["plan"]["ops"]
    assert not any(op["op"] in ("checkout", "built", "evict") for op in ops)
    run_op = next(op for op in ops if op["op"] == "run")
    assert run_op["argv"][0] == "/remote/rig/cache/seismic-exec/metal/seismic-exec"
    assert run_op["argv"][1] == "replay-bundle"
    assert "--backend" in run_op["argv"] and "metal" in run_op["argv"]
    assert "--json" in run_op["argv"]

    out = capsys.readouterr().out
    assert "replay · dense_expand · metal · m2-pro-01 (isolated kernel replay — separate from model A/B)" in out
    assert "driver compile : ok (14.20 ms)" in out
    assert "execution      : ok" in out
    assert "reference      : ok (max_abs_err=1.200e-05, max_rel_err=3.400e-05, mismatches=0)" in out
    assert "isolated timing: 42.50 µs" in out
    assert "driver compile : FAILED → ok  (changed)" in out
    assert "120.00 µs → 42.50 µs (-64.6%)" in out


def test_format_replay_bundle_report_v1_and_diff():
    """Matches `seismic-exec replay-bundle --json` (`ReplayBundleReport`) schema."""
    before = {
        "schema_version": 1,
        "case_id": "lfm3-dense-expand",
        "model": "lfm3-1.7b",
        "backend": "metal",
        "device_name": "Apple M2 Pro",
        "timing_scope": "isolated_replay",
        "warm_rebind_enabled": True,
        "overall_ok": False,
        "passed_launches": 0,
        "failed_launches": 1,
        "blocked_launches": 1,
        "total_compile_ms": 12.0,
        "total_isolated_replay_ms": 0.500,
        "launches": [{"index": 0, "name": "dense_expand", "status": "failed", "error": "AlignedStride violated"}],
    }
    after = {
        **before,
        "overall_ok": True,
        "passed_launches": 2,
        "failed_launches": 0,
        "blocked_launches": 0,
        "total_isolated_replay_ms": 0.250,
        "launches": [{"index": 0, "name": "dense_expand", "status": "passed"}],
    }
    report_lines = "\n".join(offline.format_replay_report(after, host="m2-pro-01"))
    assert "PASS (isolated kernel replay — separate from model A/B)" in report_lines
    assert "2 passed, 0 failed, 0 blocked" in report_lines
    assert "0.250 ms total" in report_lines
    diff_lines = "\n".join(offline.format_replay_diff(before, after))
    assert "500.00 µs → 250.00 µs (-50.0%)" in diff_lines

