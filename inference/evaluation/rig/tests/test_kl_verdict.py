"""Structured `numerical_verdict` and `--yardstick-perturbed` matched-lineage gate for `mrig kl`."""

import hashlib
import json

from magnitude_rig import cli
from magnitude_rig.instruments import JobResult, kl

COMMON = ("--backend", "cuda", "--purpose", "p", "--estimate", "2m")
MODEL = "qwen3.5-4b:gguf:q4"


def parse(*argv: str):
    return cli.parser().parse_args(list(argv))


def _base_summary(*, max_kl: float = 0.02, mean_kl: float = 0.001, within: bool | None = None,
                  ratio_max: float = 0.85, artifact_digest: str | None = None) -> dict:
    summary = {
        "reference": {"cached": True},
        "build": {
            "mean_kl": mean_kl,
            "p99_kl": 0.01,
            "max_kl": max_kl,
            "top1_agreement": 0.99,
            "positions": 64,
        },
    }
    if artifact_digest is not None:
        summary["artifact_digest"] = artifact_digest
    if within is not None:
        over = [] if within else [
            {"template": "t", "lane": 0, "position": 3, "ratio": ratio_max, "top1_flipped": True}
        ]
        summary["resolution"] = {
            "fidelity_margin": {
                "observable": "next_token_kl",
                "kl_bar_scale": 1.0,
                "local_margin_bits": 1.85,
            },
            "vocabulary": 154880,
            "rows": {"judgeable": 63, "unjudgeable": 1},
            "ratio": {"median": 0.1, "p90": 0.3, "p99": 0.6, "max": ratio_max},
            "over": over,
            "unjudgeable_top1_agreement": 1.0,
            "worst": None,
            "within": within,
        }
    return summary


def test_yardstick_perturbed_pass_authorizes_performance_and_binds_artifact_digest(tmp_path):
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k",
                 "--yardstick-perturbed", "1", "2")
    kl_dir = tmp_path / "kl"
    logits_dir = tmp_path / "logits"
    kl_dir.mkdir()
    logits_dir.mkdir()
    digest = "a" * 64
    ledger = "d" * 64
    (logits_dir / "logits.json").write_text(json.dumps({
        "lineage": {
            "artifact_digest": digest,
            "ledger_digest": ledger,
            "routing_mode": "natural",
        },
        "artifact_digest": digest,
        "ledger_digest": ledger,
        "routing_mode": "natural",
    }))
    (kl_dir / "kl.json").write_text(json.dumps(_base_summary(within=True, max_kl=0.015, ratio_max=0.72)))

    results = {
        "logits": JobResult(logits_dir, logits_dir / "log", 0),
        "kl": JobResult(kl_dir, kl_dir / "log", 0),
    }
    answer = kl.answer(args, results)
    assert answer.ok is True

    report = json.loads((kl_dir / "kl.json").read_text())
    verdict = report["numerical_verdict"]
    assert verdict["passed"] is True
    assert verdict["performance_authorized"] is True
    assert verdict["yardstick_perturbed"] is True
    assert verdict["perturbed_seeds"] == [1, 2]
    assert verdict["uncalibrated_smoke"] is False
    assert verdict["natural_routing"] is True
    assert verdict["routing_mode"] == "natural"
    assert verdict["artifact_digest"] == digest
    assert verdict["ledger_digest"] == ledger
    assert verdict["max_kl"] == 0.015
    assert verdict["yardstick_ratio"] == 0.72
    assert verdict["warning"] is None


def test_yardstick_perturbed_fails_closed_without_lineage_or_natural_routing(tmp_path):
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k",
                 "--yardstick-perturbed", "1", "2")
    # 1. Missing lineage receipt -> performance_authorized must be False.
    kl_dir = tmp_path / "missing_lineage"
    kl_dir.mkdir()
    (kl_dir / "kl.json").write_text(json.dumps(_base_summary(within=True)))
    kl.answer(args, {"kl": JobResult(kl_dir, kl_dir / "log", 0)})
    verdict = json.loads((kl_dir / "kl.json").read_text())["numerical_verdict"]
    assert verdict["performance_authorized"] is False
    assert verdict["natural_routing"] is False
    assert verdict["artifact_digest"] is None

    # 2. Non-natural routing_mode -> performance_authorized must be False.
    forced_dir = tmp_path / "forced_routing"
    forced_dir.mkdir()
    (forced_dir / "logits.json").write_text(json.dumps({
        "lineage": {"artifact_digest": "a" * 64, "ledger_digest": "d" * 64, "routing_mode": "forced"}
    }))
    (forced_dir / "kl.json").write_text(json.dumps(_base_summary(within=True)))
    kl.answer(args, {
        "logits": JobResult(forced_dir, forced_dir / "log", 0),
        "kl": JobResult(forced_dir, forced_dir / "log", 0),
    })
    verdict = json.loads((forced_dir / "kl.json").read_text())["numerical_verdict"]
    assert verdict["performance_authorized"] is False
    assert verdict["natural_routing"] is False

    # 3. pair_answer with --yardstick-perturbed and missing resolution must fail closed.
    pair_dir = tmp_path / "pair_missing_res"
    pair_dir.mkdir()
    pair_summary = {
        "base": _base_summary()["build"],
        "build": _base_summary()["build"],
        "builds_identical": True,
        "between_builds": {"mean_kl": 0.0},
        "changes": [],
    }
    (pair_dir / "kl.json").write_text(json.dumps(pair_summary))
    pair_ans = kl.pair_answer(args, {"kl": JobResult(pair_dir, pair_dir / "log", 0)})
    assert pair_ans.ok is False
    verdict = json.loads((pair_dir / "kl.json").read_text())["numerical_verdict"]
    assert verdict["performance_authorized"] is False


def test_yardstick_perturbed_failure_denies_performance_authorization(tmp_path):
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k",
                 "--yardstick-perturbed", "7")
    kl_dir = tmp_path / "kl"
    kl_dir.mkdir()
    (kl_dir / "kl.json").write_text(json.dumps(
        _base_summary(within=False, max_kl=0.42, ratio_max=2.5, artifact_digest="b" * 64)
    ))

    answer = kl.answer(args, {"kl": JobResult(kl_dir, kl_dir / "log", 0)})
    assert answer.ok is False

    verdict = json.loads((kl_dir / "kl.json").read_text())["numerical_verdict"]
    assert verdict["passed"] is False
    assert verdict["performance_authorized"] is False
    assert verdict["yardstick_perturbed"] is True
    assert verdict["perturbed_seeds"] == [7]
    assert verdict["artifact_digest"] == "b" * 64
    assert verdict["max_kl"] == 0.42
    assert verdict["yardstick_ratio"] == 2.5
    assert verdict["warning"] is not None


def test_plain_smoke_kl_and_report_only_never_authorize_performance(tmp_path):
    for extra in ((), ("--report-only",)):
        args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k", *extra)
        kl_dir = tmp_path / ("report_only" if extra else "smoke")
        kl_dir.mkdir()
        (kl_dir / "kl.json").write_text(json.dumps(_base_summary(max_kl=0.005)))

        answer = kl.answer(args, {"kl": JobResult(kl_dir, kl_dir / "log", 0)})
        assert answer.ok is True
        assert any("does not authorize performance claims" in line for line in answer.lines)

        verdict = json.loads((kl_dir / "kl.json").read_text())["numerical_verdict"]
        assert verdict["passed"] is True
        assert verdict["performance_authorized"] is False
        assert verdict["yardstick_perturbed"] is False
        assert verdict["perturbed_seeds"] == []
        assert verdict["uncalibrated_smoke"] is True
        assert verdict["yardstick_ratio"] is None
        assert "does not authorize performance claims" in verdict["warning"]

    # Catastrophic divergence in smoke mode fails both passed and performance_authorized.
    bad_dir = tmp_path / "catastrophic"
    bad_dir.mkdir()
    (bad_dir / "kl.json").write_text(json.dumps(_base_summary(mean_kl=kl.CATASTROPHIC_MEAN_KL, max_kl=5.0)))
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k")
    answer = kl.answer(args, {"kl": JobResult(bad_dir, bad_dir / "log", 0)})
    assert answer.ok is False
    verdict = json.loads((bad_dir / "kl.json").read_text())["numerical_verdict"]
    assert verdict["passed"] is False
    assert verdict["performance_authorized"] is False


def test_numerical_qualification_never_authorizes_performance_even_with_yardstick(tmp_path):
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k",
                 "--numerical-qualification", "--yardstick-perturbed", "1", "2")
    header = tmp_path / "logits.json"
    header.write_text(json.dumps({
        "objective": "numerical_qualification",
        "qualification": {"device": "test", "artifact_digest": "c" * 64},
    }))
    summary = _base_summary(within=True, max_kl=0.01, ratio_max=0.5)
    summary["objective"] = "numerical_qualification"
    summary["receipt_sha256"] = hashlib.sha256(header.read_bytes()).hexdigest()
    (tmp_path / "kl.json").write_text(json.dumps(summary))

    results = {name: JobResult(tmp_path, tmp_path / "log", 0) for name in ("logits", "kl")}
    answer = kl.answer(args, results)
    assert answer.ok is True
    verdict = json.loads((tmp_path / "kl.json").read_text())["numerical_verdict"]
    assert verdict["passed"] is True
    assert verdict["performance_authorized"] is False
    assert verdict["artifact_digest"] == "c" * 64


def test_end_to_end_kl_keeps_natural_routing_unforced():
    args = parse("kl", *COMMON, "--model", MODEL, "--template", "repeat:1k",
                 "--yardstick-perturbed", "1", "2")
    jobs = dict(kl.plan(args, None, "alpha").jobs)
    for step in jobs.values():
        joined = " ".join(step.argv)
        assert "--replay-routing" not in joined
        assert "--force-routing" not in joined
        assert "--forced-route" not in joined
