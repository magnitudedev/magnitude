"""`magnitude-references kl`: a build against the cached reference, a pair of builds, a build
against a yardstick or the storage-resolution bar, and a slice judged without the sanity gate."""

import json

import logits_fake
import numpy as np
import pytest
from magnitude_rig.host.identity import sha256
from test_cache import obtain, references_cli, rendered  # noqa: F401 (fixtures)

from magnitude_references import kl, quality
from magnitude_references.cache import ReferenceRefused


def _logits(directory, rendered_file, values):
    directory.mkdir()
    (directory / "rendered.jsonl").write_text(rendered_file.read_text())
    lines = [json.loads(line) for line in rendered_file.read_text().splitlines()]
    rows = logits_fake.rows_of(lines)
    logits_fake.write_logits(directory, "harness", sha256(rendered_file), rows, values(rows))


def _acquired(tmp_path, sliced=False):
    """`tmp_path`'s acquisition object, of a target that is a `catalog-tool slice` output when `sliced`."""
    target = logits_fake.write_target(tmp_path / "model.gguf")
    provenance = target.with_suffix(".json")
    if sliced:
        provenance.write_text(json.dumps({"main_layers": [0], "sha256": sha256(target)}))
    elif provenance.exists():
        provenance.unlink()
    (tmp_path / "artifacts.json").write_text(json.dumps({
        "model": logits_fake.MODEL, "target": str(target), "target_sha256": sha256(target),
        "drafter": None, "projector": None}))


@pytest.fixture(autouse=True)
def acquired(tmp_path):
    _acquired(tmp_path)


def test_a_pair_is_judged_against_the_reference_and_each_other(tmp_path, rendered, references_cli):  # noqa: F811
    built = obtain(rendered, tmp_path)
    lines = [json.loads(line) for line in rendered.read_text().splitlines()]
    rows = logits_fake.rows_of(lines)
    logits_fake.write_logits(built.directory, "reference", sha256(rendered), rows, logits_fake.truth(rows))
    noisy = np.random.default_rng(1).normal(0, 0.3, logits_fake.truth(rows).shape)
    _logits(tmp_path / "base", rendered, lambda r: logits_fake.truth(r) + noisy)
    _logits(tmp_path / "candidate", rendered, lambda r: logits_fake.truth(r) + noisy)
    summary = kl.run(tmp_path / "candidate", tmp_path / "artifacts.json", tmp_path / "build.json",
                     tmp_path / "cache", tmp_path / "out" / "kl.json", tmp_path / "base", None, None)
    assert summary["reference"]["cached"] is True
    assert summary["gate"] == {"mode": "model"}
    assert summary["builds_identical"] is True
    assert {change["verdict"] for change in summary["changes"]} == {"within noise"}
    assert summary["build"]["mean_kl"] > 0
    assert not list(tmp_path.glob("*/logits.f32"))  # judged logits are deleted
    assert json.loads((tmp_path / "out" / "kl.json").read_text())["build"] == summary["build"]


def _judge(tmp_path, mode, yardstick=None, candidate="candidate"):
    _acquired(tmp_path, sliced=mode == "slice")
    return kl.run(tmp_path / candidate, tmp_path / "artifacts.json", tmp_path / "build.json",
                  tmp_path / "cache", tmp_path / "out" / "kl.json", None, None, yardstick)


def _noise(scale):
    return np.random.default_rng(4).normal(0, scale, (2 * logits_fake.SCORED, logits_fake.VOCABULARY))


@pytest.fixture
def failed_slice(tmp_path, rendered, references_cli):  # noqa: F811
    """A slice: its reference fails the sanity gate, and its logits are the fake's truth, the
    same in every build."""
    _, behaviour = references_cli
    behaviour["passed"] = False
    _logits(tmp_path / "candidate", rendered, lambda r: logits_fake.truth(r) + _noise(0.3))
    return references_cli


def test_a_slice_is_judged_without_the_sanity_gate_and_refused_under_it(tmp_path, failed_slice):
    calls, _ = failed_slice
    with pytest.raises(ReferenceRefused, match="sanity gate"):
        _judge(tmp_path, "model")
    summary = _judge(tmp_path, "slice")
    assert summary["gate"] == {"mode": "slice"}
    assert summary["reference"]["sanity"]["passed"] is False  # recorded, not applied
    assert summary["reference"]["admission"]["agreement"] == "CPU-deterministic"
    assert summary["build"]["mean_kl"] > 0
    assert len(calls) == 1  # built once: the cached reference is judged as built


def test_a_slice_is_its_target_s_provenance_record(tmp_path):
    assert kl.mode_of(tmp_path / "artifacts.json") == "model"
    _acquired(tmp_path, sliced=True)
    assert kl.mode_of(tmp_path / "artifacts.json") == "slice"
    (tmp_path / "model.json").write_text(json.dumps({"sha256": "0" * 64}))  # a record of another file
    assert kl.mode_of(tmp_path / "artifacts.json") == "model"


def test_a_held_lone_slice_is_judged_as_a_slice_and_a_held_whole_set_as_a_model(tmp_path):
    """`kl --checkpoint`'s acquisition (`host/checkpoint.py`) names its target by the target file's own SHA-256, as
    a catalog acquisition does: a lone slice beside its provenance record is a slice, a split set a model."""
    from magnitude_rig.host import checkpoint
    held = tmp_path / "slice"
    held.mkdir()
    target = logits_fake.write_target(held / "GLM-layers.gguf")
    (held / "GLM-layers.json").write_text(json.dumps({"main_layers": [0], "sha256": sha256(target)}))
    checkpoint.acquire(str(held), str(tmp_path / "slice.json"))
    assert kl.mode_of(tmp_path / "slice.json") == "slice"
    whole = tmp_path / "whole"
    whole.mkdir()
    for index in (1, 2):
        (whole / f"GLM-{index:05d}-of-00002.gguf").write_bytes(b"GGUF shard %d" % index)
    artifacts = checkpoint.acquire(str(whole), str(tmp_path / "whole.json"))
    assert kl.mode_of(tmp_path / "whole.json") == "model"
    assert artifacts["target_sha256"] == sha256(artifacts["target"])  # what `precision.run` checks the target by


def test_a_build_is_judged_against_a_yardstick_on_the_same_tokens(tmp_path, rendered, failed_slice):  # noqa: F811
    _logits(tmp_path / "level", rendered, lambda r: logits_fake.truth(r) + _noise(0.3))
    level = _judge(tmp_path, "slice", tmp_path / "level")
    assert level["yardstick"]["mean_kl"] == level["build"]["mean_kl"]
    assert level["within_yardstick"] is True
    assert (tmp_path / "level" / "logits.f32").is_file()  # the yardstick is the caller's
    _logits(tmp_path / "finer", rendered, lambda r: logits_fake.truth(r) + _noise(0.1))
    _logits(tmp_path / "drifted", rendered, lambda r: logits_fake.truth(r) + _noise(0.3))
    drifted = _judge(tmp_path, "slice", tmp_path / "finer", candidate="drifted")
    assert drifted["within_yardstick"] is False
    assert {change["metric"]: change["verdict"] for change in drifted["yardstick_changes"]}["mean_kl"] == "regressed"


def test_a_build_is_judged_against_the_storage_resolution_bar(tmp_path, rendered, references_cli):  # noqa: F811
    """The perturbed references, each draw built and cached beside the reference, are the bar under
    FidelityMargin (kl_bar_scale = 1.0): a build at half a draw's logit noise (about 0.25× its KL)
    is within the draws' largest KL at every row; one at 2× its noise (about 4× its KL) is not."""
    calls, behaviour = references_cli
    noise = {seed: np.random.default_rng(seed).normal(0, 0.01, (2 * logits_fake.SCORED, logits_fake.VOCABULARY))
             for seed in (3, 4)}
    for seed, values in noise.items():
        behaviour["variants"][f"perturbed:{seed}"] = lambda rows, v=values: logits_fake.truth(rows) + v.astype(np.float32)

    def judged(scale, name):
        _logits(tmp_path / name, rendered, lambda r: logits_fake.truth(r) + (scale * noise[3]).astype(np.float32))
        return kl.run(tmp_path / name, tmp_path / "artifacts.json", tmp_path / "build.json", tmp_path / "cache",
                      tmp_path / "out" / f"{name}.json", None, None, None, None, (3, 4))

    near = judged(0.5, "near")
    bar = near["resolution"]
    assert {draw["reference"]["implementation_digest"] for draw in bar["draws"]}.isdisjoint(
        {near["reference"]["implementation_digest"]}) and len(bar["draws"]) == 2
    assert all(draw["positions"] == near["build"]["positions"] and draw["median_kl"] > 0 for draw in bar["draws"])
    assert bar["rows"] == {"judgeable": near["build"]["positions"], "unjudgeable": 0}
    assert bar["within"] is True and bar["over"] == [] and bar["ratio"]["max"] < 0.25 * 1.5
    assert set(bar["worst"]) == {"template", "lane", "position"}
    far = judged(2, "far")
    assert far["resolution"]["within"] is False and far["resolution"]["over"]
    assert len(calls) == 3  # the reference and the two draws, each built once on the CPU
    with pytest.raises(ValueError, match="perturbs the model's numerics"):
        kl.run(tmp_path / "far", tmp_path / "artifacts.json", tmp_path / "build.json", tmp_path / "cache",
               tmp_path / "out" / "x.json", None, None, None, "activations", (3, 4))


VOCABULARY = 50


def _draws(exact, count, seed, scale):
    """`count` independent perturbations of `exact`'s logits, each value moved by Gaussian noise of `scale`."""
    rng = np.random.default_rng(seed)
    return [exact + rng.normal(0, scale, exact.shape).astype(np.float32) for _ in range(count)]


def _exact(rows, seed=3):
    """Reference logits over `VOCABULARY` from confident to flat rows: H from near 0 to near ln V."""
    rng = np.random.default_rng(seed)
    peak = np.linspace(14.0, 0.0, rows, dtype=np.float32)[:, None] * np.eye(VOCABULARY, dtype=np.float32)[0]
    return rng.normal(0, 1.0, (rows, VOCABULARY)).astype(np.float32) + peak


def _within(exact, draws, build):
    entropy = quality.entropy(exact)
    perturbed = np.stack([quality.compare_rows(exact, draw)[0] for draw in draws])
    kl_build, agree = quality.compare_rows(exact, build)
    rows = [{"template": "t", "lane": 0, "position": position} for position in range(len(exact))]
    return kl.within_resolution(rows, entropy, VOCABULARY, perturbed, kl_build, agree)


def test_a_build_within_draw_spread_is_within_the_bar():
    """Under FidelityMargin (kl_bar_scale = 1.0), a build within the perturbed draws' spread
    passes while a build well past it fails."""
    exact = _exact(200)
    draws = _draws(exact, 4, 5, 0.05)
    judged = _within(exact, draws, exact + 0.5 * (draws[0] - exact))
    assert judged["within"] is True and judged["over"] == [], judged["ratio"]
    assert judged["rows"]["judgeable"] > 150
    assert judged["fidelity_margin"]["observable"] == "next_token_kl"
    assert judged["fidelity_margin"]["kl_bar_scale"] == 1.0


def test_one_row_over_its_bar_fails_the_build_and_is_listed():
    """The bar is each row's kl_bar_scale (1.0) times the draws' largest KL. A build within it at every row passes;
    one row past it fails the build, and each row over is listed by identity with its ratio and whether its top-1 flipped."""
    rows = [{"template": "t", "lane": 0, "position": position} for position in range(10)]
    perturbed, entropy = np.full((3, 10), 1e-4) * np.linspace(0.5, 1.0, 10), np.ones(10)
    perturbed[0, :2] = 1e-3
    bar = perturbed.max(axis=0)
    assert np.array_equal(kl.bars(entropy, VOCABULARY, perturbed), bar)
    agree = np.ones(10, dtype=bool)
    agree[9] = False

    def build(over):
        built = bar.copy()
        built[10 - over:] *= 2
        return kl.within_resolution(rows, entropy, VOCABULARY, perturbed, built, agree)

    at = build(0)
    assert at["within"] is True and at["over"] == [] and at["ratio"]["max"] == 1.0
    past = build(2)
    assert past["within"] is False
    assert past["over"] == [{"template": "t", "lane": 0, "position": 8, "ratio": 2.0, "top1_flipped": False},
                            {"template": "t", "lane": 0, "position": 9, "ratio": 2.0, "top1_flipped": True}]


def test_a_uniform_guess_is_over_every_judgeable_bar():
    """A build guessing the uniform distribution, at KL ln V - H from the reference, is over every judgeable row's bar:
    a row is judgeable only while its bar is below ln V - H. Rows the draws move past it are unjudgeable, reported apart
    with the build's top-1 there."""
    exact = _exact(200)
    draws = _draws(exact, 3, 5, 0.05) + [exact + _rows_of(exact, 24.0)]
    uniform = np.zeros_like(exact)
    room = np.log(VOCABULARY) - quality.entropy(exact)
    assert np.allclose(quality.compare_rows(exact, uniform)[0], room)
    guessed = _within(exact, draws, uniform)
    assert guessed["within"] is False and len(guessed["over"]) == guessed["rows"]["judgeable"] > 0
    assert guessed["rows"]["unjudgeable"] > 0 and guessed["unjudgeable_top1_agreement"] is not None


def _rows_of(exact, size):
    """A shift of `size` onto each row's second token: on confident rows a KL past the room ln V - H."""
    shift = np.zeros_like(exact)
    shift[:, 1] = size * np.linspace(1.0, 0.0, len(exact))
    return shift


def test_a_zero_bar_admits_only_a_zero_kl_and_no_judgeable_row_is_no_pass():
    rows = [{"template": "t", "lane": 0, "position": position} for position in range(2)]
    entropy, zero, agree = np.array([1.0, 1.0]), np.zeros(2), np.ones(2, dtype=bool)
    draws = np.zeros((3, 2))
    assert kl.within_resolution(rows, entropy, VOCABULARY, draws, zero, agree)["within"] is True
    over = kl.within_resolution(rows, entropy, VOCABULARY, draws, np.array([0.0, 1e-12]), agree)
    assert over["within"] is False and over["ratio"] == {"median": np.inf, "p90": np.inf, "p99": np.inf, "max": np.inf}
    assert over["worst"] == rows[1]
    past = np.full((3, 2), np.log(VOCABULARY))
    none = kl.within_resolution(rows, entropy, VOCABULARY, past, zero, agree)
    assert none["within"] is False and none["ratio"] is None and none["rows"] == {"judgeable": 0, "unjudgeable": 2}


def test_qualification_requires_bound_logits_and_uses_the_same_bar(tmp_path, rendered, references_cli):  # noqa: F811
    objective = "numerical_qualification"
    program = {"opening": 7, "device": "GPU", "artifact": "program", "dispatch": [7] * 32,
               "entry": "entry", "precision": "f32", "submissions": 1, "obligations": ["performance_uncertified", "memory"]}
    witness = {"objective": objective, "plan": {"batch": 1}, "device": "GPU", "preparation_dispatches": 0,
               "execution": {"objective": objective, "programs": [program]}}
    _, behaviour = references_cli
    behaviour["variants"]["perturbed:3"] = lambda r: logits_fake.truth(r) + _noise(0.01)
    for scale, passes in ((0.005, True), (0.2, False)):
        path = tmp_path / str(scale)
        _logits(path, rendered, lambda r: logits_fake.truth(r) + _noise(scale))
        args = (path, tmp_path / "artifacts.json", tmp_path / "build.json", tmp_path / "cache", tmp_path / "kl.json")
        metadata = path / "logits.json"
        header = json.loads(metadata.read_text())
        with pytest.raises(ValueError, match="mixed"):
            kl.run(*args, None, None, None, numerical_qualification=True)
        header.update(objective=objective, qualification={**witness, "rows": len(header["rows"])}, logits_sha256="stale")
        metadata.write_text(json.dumps(header))
        with pytest.raises(ValueError, match="differs"):
            kl.run(*args, None, None, None, numerical_qualification=True)
        header["qualification"]["preparation_dispatches"] = 1
        metadata.write_text(json.dumps(header))
        with pytest.raises(ValueError, match="beyond preparation"):
            kl.run(*args, None, None, None, numerical_qualification=True)
        header["qualification"]["preparation_dispatches"] = 0
        header["logits_sha256"] = sha256(path / "logits.f32")
        metadata.write_text(json.dumps(header))
        with pytest.raises(ValueError, match="standalone"):
            kl.run(*args, None, None, None)
        with pytest.raises(ValueError, match="only"):
            kl.run(*args, path, None, None, numerical_qualification=True)
        summary = kl.run(*args, None, None, None, perturbed=(3,), numerical_qualification=True)
        assert summary["objective"] == objective and summary["receipt_sha256"] == sha256(metadata)
        assert summary["resolution"]["within"] is passes


def test_residual_diagnostic_matches_one_prefix(tmp_path, monkeypatch):
    from magnitude_references import residuals
    import torch
    import hashlib

    rendered, = logits_fake.rendered_lines(1, 128, False)
    source = tmp_path / "rendered.jsonl"
    source.write_text(json.dumps(rendered) + "\n")
    artifacts = tmp_path / "artifacts.json"
    artifacts.write_text(json.dumps({"model": rendered["model"], "target": "fixture",
                                     "target_sha256": rendered["target_sha256"], "drafter": None, "projector": None}))
    file = tmp_path / "logits.f32"
    np.asarray([1, 3], dtype="<f4").tofile(file)
    tokens = rendered["tokens"][:3]
    objective = "numerical_qualification"
    program = {"opening": 1, "device": "GPU", "artifact": "program", "dispatch": [7] * 32,
               "entry": "entry", "precision": "f32", "submissions": 1, "obligations": ["performance_uncertified"]}
    taps = {"objective": "residual_diagnostic", "tokens": tokens, "tokens_sha256": hashlib.sha256(np.asarray(tokens, dtype="<u4").tobytes()).hexdigest(),
            "model": rendered["model"], "positions": [0, 1], "rendered_digest": sha256(source),
            "logits_position": 2, "logits_sha256": sha256(file),
            "stages": [{"name": "embedding", "rows": [[1, 0], [1, 2]]}],
            "qualification": {"objective": objective, "plan": {"batch": 1}, "device": "GPU", "rows": 1,
                              "preparation_dispatches": 0, "execution": {"objective": objective, "programs": [program]}}}
    class Fake:
        vocab_size = 2

        def capture(self, consumed, positions):
            assert consumed == tokens and positions == [0, 1]
            return {"embedding": torch.tensor([[1., -0.], [1., 3.]])}, np.array([[3., 1.]])
    monkeypatch.setattr(residuals.Package, "local", lambda *a, **kw: None)
    monkeypatch.setattr(residuals, "reference_of", lambda _: residuals.Qwen35Reference)
    monkeypatch.setattr(residuals.ObservedQwen, "open", lambda *a, **kw: Fake())
    monkeypatch.setattr(residuals.digest, "platform", lambda _: {"rows_exact": False, "blas": "mkl"})
    path = tmp_path / "residuals.json"
    out = tmp_path / "comparison.json"
    path.write_text(json.dumps(taps))
    residuals.run(tmp_path, artifacts, 2, out)
    result = json.loads(out.read_text())
    assert result["first_difference"]["different_words"] == 1 and result["first_difference"]["rms"] == 0
    assert result["stages"][1]["max_abs"] == 1. and result["kl"] > 0
    taps["tokens"][1] += 1
    path.write_text(json.dumps(taps))
    with pytest.raises(ValueError, match="tokens"):
        residuals.run(tmp_path, artifacts, 2, out)


def test_attention_taps_bind_slabs_and_isolate_local_error(tmp_path):
    from magnitude_references.residuals import compare_attention
    import torch

    class Probe:
        block_count = head_count = 2
        head_dim = rope_dim = 2
        kv_heads = 1
        eps = 1e-6
        rope_base = 10000.

        def is_attention(self, layer):
            return layer == 1

        def weights(self, name):
            return {
                "blk.1.attn_norm.weight": torch.ones(2),
                "blk.1.attn_q.weight": torch.zeros((8, 2)),
                "blk.1.attn_k.weight": torch.zeros((2, 2)),
                "blk.1.attn_v.weight": torch.eye(2),
                "blk.1.attn_q_norm.weight": torch.ones(2),
                "blk.1.attn_k_norm.weight": torch.ones(2),
                "blk.1.attn_output.weight": torch.zeros((2, 4)),
            }[name]

    # Zero query and gate imply uniform causal attention and a factor 1/2.
    # GQA repeats a single value head. At row 1 the mean cancels.
    values = [[1., -1.], [-1., 1.]]
    path = tmp_path / "attention.bf16"
    taps = {"positions": [0, 1], "attention": {"block": 1, "rows": 2, "widths": [8, 2, 2, 4]},
            "stages": [{"name": name, "rows": values} for name in ("block_0_ffn", "block_1_mixer")]}
    observed = [[.5, -.5, .5, -.5], [0., 0., 0., 0.]]

    def write():
        with path.open("wb") as stream:
            for slab in (np.zeros((2, 8)), np.zeros((2, 2)), values, observed):
                stream.write((np.asarray(slab, dtype="<f4").view("<u4") >> 16).astype("<u2").tobytes())
    write()
    taps["attention"]["sha256"] = sha256(path)
    good = compare_attention(tmp_path, taps, Probe(), 2)["local"]
    for name, rows in good.items():
        assert all(r["rms"] == 0 for r in (rows if isinstance(rows, list) else [rows])), name
    observed[1][2] = 3.
    write()
    with pytest.raises(ValueError, match="sidecar"):
        compare_attention(tmp_path, taps, Probe(), 2)
    taps["attention"]["sha256"] = sha256(path)
    altered = compare_attention(tmp_path, taps, Probe(), 2)["local"]
    assert altered["attended_bf16_qk"][1]["index"] == 2
    assert altered["attended_bf16_qk"][1]["max_abs"] == 3.
    assert altered["value"][1]["rms"] == altered["output_delta"][1]["rms"] == 0.
