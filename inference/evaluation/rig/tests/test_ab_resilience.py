"""Tests for A/B sample preservation, failed-prerequisite/side short-circuiting, and partial `mrig inspect`.

Covers archived-shape failure scenarios modeled after:
- `20261213T043306Z-ab-step-54cd3b` (Metal: 3/3 base OK, 3/3 candidate failed on AlignedStride)
- `20261213T043306Z-ab-step-32f883` / `913f32` (CUDA/Vulkan: base-r0 OK, candidate-r0 failed, run stopped)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from magnitude_rig import ab, engine, waterfall
from magnitude_rig.host import agent
from magnitude_rig.instruments import REGISTRY, Answer, JobResult, Measure

ALIGNED_STRIDE_ERROR = (
    'magnitude-harness: internal load failure: load warm-up forward: submit_target: '
    'device execution failed: v2 step prepare failed: DispatchFailed("symbolic expression '
    'evaluation failed: manifest proof obligation AlignedStride violated for `dense_expand` '
    'at `e0_s10` on TensorId(1) axis 0: byte stride 2 is not aligned to 8 bytes")'
)


class _FakeStepInstrument:
    name = "step"
    comparable = True
    pairing = None
    alternate = None

    @staticmethod
    def answer(arguments, results: dict[str, JobResult]) -> Answer:
        result = results["step"]
        if result.code != 0:
            return Answer((f"harness time exited {result.code}", *result.output()[-15:]), False)
        data = json.loads((result.directory / "m.json").read_text())
        measures = {k: Measure(v, "ms", r, True) for k, (v, r) in data.items()}
        return Answer(("ok",), True, measures)


def _write_step_result(job_dir: Path, wall_ms: float, model: str = "lfm3-1.7b:gguf:q8", alias: str = "m2-pro-01") -> None:
    job_dir.mkdir(parents=True, exist_ok=True)
    (job_dir / "result.json").write_text(json.dumps({
        "model": model,
        "command": ["magnitude-harness", "time", "--device", "metal"],
        "host": {"alias": alias, "memory_bytes": 34_000_000_000, "gpus": [{"name": "Apple M2 Pro", "memory_bytes": None}]},
        "measurements": {
            "speed": [{
                "phase": "decode",
                "concurrency": 1,
                "detail": {
                    "median_ms": wall_ms,
                    "window": {"wall_ms_per_step": wall_ms, "device_busy_ms_per_step": wall_ms},
                },
            }],
        },
    }))


def test_ab_compare_preserves_base_samples_and_deduplicates_archived_metal_failures(tmp_path: Path):
    """54cd3b shape: base rounds 0..2 succeed; candidate rounds 0..2 all fail with AlignedStride."""
    arguments = argparse.Namespace(rounds=3, base="f0706fcc09", candidate="2dc9f7f890")
    results: dict[str, JobResult] = {}
    for idx, val in enumerate((11.43, 11.47, 11.45)):
        bdir = tmp_path / f"base-r{idx}-step"
        bdir.mkdir()
        (bdir / "m.json").write_text(json.dumps({"decode": [val, 0.05], "prefill": [420.0 + idx, 1.0]}))
        blog = tmp_path / f"job-base-r{idx}-step.log"
        blog.write_text("")
        results[f"base-r{idx}-step"] = JobResult(bdir, blog, 0)

        cdir = tmp_path / f"candidate-r{idx}-step"
        cdir.mkdir()
        clog = tmp_path / f"job-candidate-r{idx}-step.log"
        clog.write_text(f"[stderr] {ALIGNED_STRIDE_ERROR}\n")
        results[f"candidate-r{idx}-step"] = JobResult(cdir, clog, 1)

    answer = ab.compare(_FakeStepInstrument, arguments, results)
    text = "\n".join(answer.lines)
    assert not answer.ok
    assert "partial (3/3 base, 0/3 candidate rounds succeeded)" in answer.lines[0]
    assert "base preserved (3/3 rounds: r0, r1, r2):" in text
    assert "11.450" in text
    assert "candidate rounds 0, 1, 2:" in text
    assert "AlignedStride violated" in text
    # Identical failure lines across rounds 0, 1, 2 are reported once, not spammed 3 times.
    assert text.count("AlignedStride violated") == 1


def test_ab_compare_handles_skipped_and_stopped_rounds_without_crashing(tmp_path: Path):
    """32f883 / 913f32 shape: base-r0 succeeds, candidate-r0 fails, later rounds skipped/missing."""
    arguments = argparse.Namespace(rounds=3, base="main", candidate="worktree")
    bdir = tmp_path / "base-r0-step"
    bdir.mkdir()
    (bdir / "m.json").write_text(json.dumps({"decode": [12.5, 0.1]}))
    blog = tmp_path / "job-base-r0-step.log"
    blog.write_text("")

    cdir = tmp_path / "candidate-r0-step"
    cdir.mkdir()
    clog = tmp_path / "job-candidate-r0-step.log"
    clog.write_text(f"[stderr] {ALIGNED_STRIDE_ERROR}\n")

    results = {
        "base-r0-step": JobResult(bdir, blog, 0),
        "candidate-r0-step": JobResult(cdir, clog, 1),
    }
    answer = ab.compare(_FakeStepInstrument, arguments, results)
    text = "\n".join(answer.lines)
    assert not answer.ok
    assert "partial (1/3 base, 0/3 candidate rounds succeeded)" in answer.lines[0]
    assert "base preserved (1/3 rounds: r0):" in text
    assert "12.500" in text
    assert "candidate round 0:" in text
    assert "AlignedStride violated" in text
    assert "base rounds 1, 2: skipped / not run" in text
    assert "candidate rounds 1, 2: skipped / not run" in text


def test_inspect_render_run_exposes_partial_status_per_side_and_exact_reason(tmp_path: Path):
    """`mrig inspect` preserves valid base waterfalls AND exposes partial status + exact failure reason."""
    run = tmp_path / "20261213T043306Z-ab-step-54cd3b"
    logs = run / "logs"
    logs.mkdir(parents=True)
    for idx, wall in enumerate((11.43, 11.47, 11.45)):
        _write_step_result(run / f"base-r{idx}-step", wall)
    (logs / "job-candidate-r0-step.log").write_text(
        'rig: $ magnitude-harness time ...\n'
        '[stderr] magnitude-harness: event {"at":1.0,"message":"the load is priced"}\n'
        f"[stderr] {ALIGNED_STRIDE_ERROR}\n"
    )
    (run / "rig.json").write_text(json.dumps({
        "run": run.name,
        "host": "m2-pro-01",
        "instrument": "ab-step",
        "codes": {
            "base-r0-step": 0,
            "candidate-r0-step": 1,
            "base-r1-step": 0,
            "base-r2-step": 0,
        },
        "skipped": {
            "candidate-r1-step": "side candidate already failed in candidate-r0-step (exit 1)",
            "candidate-r2-step": "side candidate already failed in candidate-r0-step (exit 1)",
        },
        "failed": None,
    }))

    out = waterfall.render_run(run)
    assert "=== RUN STATUS [20261213T043306Z-ab-step-54cd3b] · partial (3 succeeded, 1 failed, 2 skipped) · m2-pro-01 ===" in out
    assert "base     : 3 succeeded (r0, r1, r2)" in out
    assert "candidate: 0 succeeded, 1 failed (r0), 2 skipped (r1, r2)" in out
    assert "FAILED candidate-r0-step (exit 1):" in out
    assert "AlignedStride violated" in out
    assert "SKIPPED candidate-r1-step:" in out
    assert "=== FLOOR WATERFALL [base-r0-step]" in out
    assert "=== FLOOR WATERFALL [base-r1-step]" in out
    assert "=== FLOOR WATERFALL [base-r2-step]" in out


def test_inspect_render_run_exposes_stopped_run_failure_and_preserved_base(tmp_path: Path):
    """32f883 shape: base-r0 OK, candidate-r0 failed, run stopped in job-base-r1-step."""
    run = tmp_path / "20261213T043306Z-ab-step-32f883"
    logs = run / "logs"
    logs.mkdir(parents=True)
    _write_step_result(run / "base-r0-step", 8.20, alias="rtx3090-64g-gen4")
    (logs / "job-candidate-r0-step.log").write_text(f"[stderr] {ALIGNED_STRIDE_ERROR}\n")
    (run / "rig.json").write_text(json.dumps({
        "run": run.name,
        "host": "rtx3090-64g-gen4",
        "instrument": "ab-step",
        "codes": {"base-r0-step": 0, "candidate-r0-step": 1},
        "failed": {"phase": "job-base-r1-step", "detail": "stopped by mrig stop"},
    }))

    out = waterfall.render_run(run)
    assert "partial (1 succeeded, 1 failed)" in out
    assert "run failed in job-base-r1-step: stopped by mrig stop" in out
    assert "AlignedStride violated" in out
    assert "=== FLOOR WATERFALL [base-r0-step]" in out


def test_runner_stops_repeating_failed_side_while_running_surviving_side(tmp_path: Path):
    """Host Runner skips candidate-r1 and candidate-r2 after candidate-r0 fails, while still
    completing base-r0, base-r1, base-r2."""
    rig = agent.Rig(str(tmp_path), max_builds_limit=1, cpu_cores_physical=4)
    run_id = "ab-stop-side-test"
    run_dir = Path(rig.run(run_id))
    run_dir.mkdir(parents=True)
    ran_log = tmp_path / "ran.txt"

    def job_op(name: str, side: str, fail: bool) -> dict:
        code = (
            f"import pathlib, sys; pathlib.Path({str(ran_log)!r}).open('a').write({name!r} + '\\n'); "
            + (f"sys.stderr.write({ALIGNED_STRIDE_ERROR!r} + '\\n'); sys.exit(1)" if fail else "sys.exit(0)")
        )
        return {
            "op": "run",
            "argv": [sys.executable, "-c", code],
            "cwd": str(tmp_path),
            "env": {},
            "job": name,
            "stop_side": side,
        }

    ops = []
    for name, side, fail in (
        ("base-r0-step", "base", False),
        ("candidate-r0-step", "candidate", True),
        ("candidate-r1-step", "candidate", True),
        ("base-r1-step", "base", False),
        ("base-r2-step", "base", False),
        ("candidate-r2-step", "candidate", True),
    ):
        ops.append({"op": "phase", "phase": f"job-{name}"})
        ops.append(job_op(name, side, fail))

    (run_dir / agent.PLAN).write_text(json.dumps({
        "info": {"who": "test", "purpose": "test", "estimate": 60.0},
        "ops": ops,
    }))
    ended = agent.Runner(rig, run_id).carry_out()

    executed = ran_log.read_text().splitlines()
    assert executed == ["base-r0-step", "candidate-r0-step", "base-r1-step", "base-r2-step"]
    assert ended["codes"] == {
        "base-r0-step": 0,
        "candidate-r0-step": 1,
        "base-r1-step": 0,
        "base-r2-step": 0,
    }
    assert set(ended["skipped"]) == {"candidate-r1-step", "candidate-r2-step"}
    assert "AlignedStride violated" in ended["skipped"]["candidate-r1-step"]


def test_runner_skips_jobs_whose_prerequisite_failed_and_keeps_independent_jobs(tmp_path: Path):
    """When a prerequisite job (e.g. tuning-record base-r0-step) fails, dependent jobs are skipped,
    while independent jobs without `requires` or `stop_side` still execute."""
    rig = agent.Rig(str(tmp_path), max_builds_limit=1, cpu_cores_physical=4)
    run_id = "prereq-and-independent-test"
    run_dir = Path(rig.run(run_id))
    run_dir.mkdir(parents=True)
    ran_log = tmp_path / "ran.txt"

    def make_op(name: str, exit_code: int, **extra) -> dict:
        code = f"import pathlib, sys; pathlib.Path({str(ran_log)!r}).open('a').write({name!r} + '\\n'); sys.exit({exit_code})"
        return {"op": "run", "argv": [sys.executable, "-c", code], "cwd": str(tmp_path), "env": {}, "job": name, **extra}

    ops = [
        {"op": "phase", "phase": "job-base-r0-step"},
        make_op("base-r0-step", 1, stop_side="base"),
        {"op": "phase", "phase": "job-candidate-r0-step"},
        make_op("candidate-r0-step", 0, stop_side="candidate", requires=["base-r0-step"]),
        {"op": "phase", "phase": "job-independent"},
        make_op("independent", 0),
    ]
    (run_dir / agent.PLAN).write_text(json.dumps({
        "info": {"who": "test", "purpose": "test", "estimate": 60.0},
        "ops": ops,
    }))
    ended = agent.Runner(rig, run_id).carry_out()

    assert ran_log.read_text().splitlines() == ["base-r0-step", "independent"]
    assert ended["codes"] == {"base-r0-step": 1, "independent": 0}
    assert "candidate-r0-step" in ended["skipped"]
    assert "prerequisite base-r0-step exited 1" in ended["skipped"]["candidate-r0-step"]


def test_ab_jobs_wires_stop_side_and_tuning_prerequisites():
    """`ab step` wires `stop_side_on_failure=True` on all alternating jobs and `requires=('base-r0-step',)`
    only when later jobs replay base-r0's tuning pins."""
    from magnitude_rig import cli

    replay_args = cli.parser().parse_args([
        "ab", "step", "--base", "HEAD", "--backend", "metal", "--model", "lfm3-1.7b:gguf:q8",
        "--template", "repeat:1k", "--rounds", "2", "--purpose", "p", "--estimate", "5m",
    ])
    defaults_args = cli.parser().parse_args([
        "ab", "step", "--base", "HEAD", "--backend", "metal", "--model", "lfm3-1.7b:gguf:q8",
        "--template", "repeat:1k", "--rounds", "2", "--tuning-defaults", "--purpose", "p", "--estimate", "5m",
    ])
    plans = {side: REGISTRY["step"].plan(replay_args, None, "alpha") for side in ab.SIDES}

    replay_jobs = ab._jobs(REGISTRY["step"], replay_args, plans)
    assert all(job.stop_side_on_failure for job in replay_jobs)
    assert replay_jobs[0].name == "base-r0-step" and replay_jobs[0].requires == ()
    assert all(job.requires == ("base-r0-step",) for job in replay_jobs[1:])

    default_jobs = ab._jobs(REGISTRY["step"], defaults_args, plans)
    assert all(job.stop_side_on_failure for job in default_jobs)
    assert all(job.requires == () for job in default_jobs)
