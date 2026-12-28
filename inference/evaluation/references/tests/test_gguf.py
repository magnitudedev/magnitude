import json
from pathlib import Path

import numpy as np
import pytest
from gguf.constants import GGMLQuantizationType, GGUFValueType
from gguf.quants import dequantize as ggml_dequantize

from magnitude_references.contract import ContractError, read_artifacts
from magnitude_references.gguf import Package, TensorInfo, Value, Writer, dequantize, quantize


def test_writer_parser_round_trip(tmp_path: Path) -> None:
    """Every value type and several tensor encodings survive a write and a read."""
    rng = np.random.default_rng(0)
    metadata = {
        "general.architecture": Value(GGUFValueType.STRING, "synthetic"),
        "synthetic.count": Value(GGUFValueType.UINT32, 7), "synthetic.offset": Value(GGUFValueType.INT64, -3),
        "synthetic.scale": Value(GGUFValueType.FLOAT32, 0.5), "synthetic.flag": Value(GGUFValueType.BOOL, True),
        "synthetic.ids": Value(GGUFValueType.ARRAY, [1, 2, 3], GGUFValueType.INT32),
        "synthetic.words": Value(GGUFValueType.ARRAY, ["a", "", "ç"], GGUFValueType.STRING),
        "synthetic.none": Value(GGUFValueType.ARRAY, [], GGUFValueType.STRING),
    }
    kinds = [GGMLQuantizationType.F32, GGMLQuantizationType.F16, GGMLQuantizationType.BF16,
             GGMLQuantizationType.Q8_0, GGMLQuantizationType.Q4_0]
    tensors = {f"t.{kind.name}": rng.standard_normal((3, 64)).astype(np.float32) for kind in kinds}
    path = tmp_path / "t.gguf"
    writer = Writer(path, metadata)
    encoded = {name: quantize(values, kind) for (name, values), kind in zip(tensors.items(), kinds)}
    for (name, values), kind in zip(tensors.items(), kinds):
        writer.declare(name, tuple(reversed(values.shape)), kind)
    writer.begin()
    for name, data in encoded.items():
        writer.write(name, data)
    writer.close()
    package = Package.local(path)
    assert package.metadata == metadata
    for (name, values), kind in zip(tensors.items(), kinds):
        decoded = package.tensor(name)
        expected = dequantize(TensorInfo(name, (64, 3), kind, 0), encoded[name].reshape(-1))
        assert np.array_equal(decoded, expected), name
        tolerance = {"F32": 0, "F16": 1e-3, "BF16": 1e-2, "Q8_0": 2e-2, "Q4_0": 0.3}[kind.name]
        assert np.abs(decoded - values).max() <= tolerance * np.abs(values).max(), name


def test_mxfp4_tables_equal_the_gguf_decoder_bit_for_bit() -> None:
    """The table decode of MXFP4 gives gguf-py's values bit for bit, over every scale byte and every
    nibble pair, as a stacked expert matrix decodes."""
    rng = np.random.default_rng(0)
    blocks = rng.integers(0, 256, size=(4096, 17), dtype=np.uint8)
    blocks[:256, 0] = np.arange(256, dtype=np.uint8)
    blocks[:256, 1:] = np.arange(256, dtype=np.uint8)[:, None]
    blocks[256:512, 1:] = np.arange(256, dtype=np.uint8).reshape(16, 16).repeat(16, axis=0)
    info = TensorInfo("t.MXFP4", (64, 4096 * 32 // 64), GGMLQuantizationType.MXFP4, 0)
    ours = dequantize(info, blocks.reshape(-1))
    theirs = ggml_dequantize(blocks.reshape(info.array_shape[0], -1), GGMLQuantizationType.MXFP4)
    assert np.array_equal(ours.view(np.uint32), np.asarray(theirs, dtype=np.float32).reshape(ours.shape).view(np.uint32))


def _write_f32_shard(path: Path, metadata: dict[str, Value], tensors: dict[str, np.ndarray]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = Writer(path, metadata)
    for name, values in tensors.items():
        writer.declare(name, tuple(reversed(values.shape)), GGMLQuantizationType.F32)
    writer.begin()
    for name, values in tensors.items():
        writer.write(name, np.ascontiguousarray(values, dtype=np.float32))
    writer.close()


def test_package_local_honors_explicit_target_files_for_non_contiguous_ngram_shard(tmp_path: Path) -> None:
    """Split GGUF + separate ngram shard (no 00002-of-00002 file) opens via explicit target_files
    and via a sequence of paths, reading metadata from shard 1 and tensors from both shards."""
    primary = tmp_path / "Qwen4-35B-A3B-IQ2_XXS-00001-of-00002.gguf"
    ngram = tmp_path / "ngram" / "Qwen4-35B-A3B-ngram-Q8_0.gguf"
    metadata = {"general.architecture": Value(GGUFValueType.STRING, "qwen4exp")}
    embd = np.arange(12, dtype=np.float32).reshape(3, 4)
    ngram_table = np.arange(8, dtype=np.float32).reshape(2, 4) + 100.0
    _write_f32_shard(primary, metadata, {"token_embd.weight": embd})
    _write_f32_shard(ngram, {}, {"ngram.weight": ngram_table})

    # Legacy single-path call tries to expand 00002-of-00002 beside primary and fails.
    with pytest.raises(FileNotFoundError):
        Package.local(primary)

    # Explicit target_files opens both shards without synthesizing 00002-of-00002.
    for package in (
        Package.local(primary, target_files=[primary, ngram]),
        Package.local([primary, ngram]),
    ):
        assert package.architecture == "qwen4exp"
        assert np.array_equal(package.tensor("token_embd.weight"), embd)
        assert np.array_equal(package.tensor("ngram.weight"), ngram_table)

    # Catalog acquisition JSON with target_files feeds Package.local cleanly.
    artifacts_path = tmp_path / "artifacts.json"
    artifacts_path.write_text(json.dumps({
        "model": "qwen4-35b-a3b:gguf:iq2",
        "target": str(primary),
        "target_files": [str(primary), str(ngram)],
        "target_sha256": "0" * 64,
        "drafter": None,
        "projector": None,
    }))
    artifacts = read_artifacts(artifacts_path)
    assert artifacts.target_files == (primary, ngram)
    package = Package.local(artifacts.target, target_files=artifacts.target_files)
    assert np.array_equal(package.tensor("token_embd.weight"), embd)
    assert np.array_equal(package.tensor("ngram.weight"), ngram_table)


def test_package_local_falls_back_to_shard_paths_for_legacy_single_path(tmp_path: Path) -> None:
    """Without target_files, Package.local still expands contiguous -00001-of-00002 shards."""
    shard1 = tmp_path / "model-00001-of-00002.gguf"
    shard2 = tmp_path / "model-00002-of-00002.gguf"
    metadata = {"general.architecture": Value(GGUFValueType.STRING, "llama")}
    t1 = np.ones((2, 4), dtype=np.float32)
    t2 = np.full((2, 4), 2.0, dtype=np.float32)
    _write_f32_shard(shard1, metadata, {"blk.0.weight": t1})
    _write_f32_shard(shard2, {}, {"blk.1.weight": t2})

    artifacts_path = tmp_path / "legacy-artifacts.json"
    artifacts_path.write_text(json.dumps({
        "model": "legacy:gguf:q4",
        "target": str(shard1),
        "target_sha256": "0" * 64,
        "drafter": None,
        "projector": None,
    }))
    artifacts = read_artifacts(artifacts_path)
    assert artifacts.target_files is None
    package = Package.local(artifacts.target, target_files=artifacts.target_files)
    assert package.architecture == "llama"
    assert np.array_equal(package.tensor("blk.0.weight"), t1)
    assert np.array_equal(package.tensor("blk.1.weight"), t2)

    with pytest.raises(ValueError, match="at least one GGUF path"):
        Package.local([])

    bad_artifacts = tmp_path / "bad-artifacts.json"
    bad_artifacts.write_text(json.dumps({
        "model": "bad:gguf:q4",
        "target": str(shard1),
        "target_files": str(shard1),
        "target_sha256": "0" * 64,
        "drafter": None,
        "projector": None,
    }))
    with pytest.raises(ContractError, match="target_files"):
        read_artifacts(bad_artifacts)


def test_elastic_dequantize_matches_golden_vectors_bit_for_bit() -> None:
    """Every Elastic1..8 and legacy compat decoder matches the engine's canonical golden vectors bit-for-bit."""
    import struct
    from magnitude_references.gguf import (
        ELASTIC_SPECS,
        ElasticType,
        parse_tensor_type,
        tensor_type_from_name,
        wire_type_id,
    )

    assert [(e.name, int(e), wire_type_id(e)) for e in ElasticType] == [
        ("EQ1", 10101, 10101),
        ("EQ2", 10102, 10102),
        ("EQ3", 10103, 10103),
        ("EQ4", 10104, 10104),
        ("EQ5", 10105, 10105),
        ("EQ6", 10106, 10106),
        ("EQ7", 10107, 10107),
        ("EQ8", 10108, 10108),
        ("EQ6_LEGACY", -10106, 10106),
        ("EQ8_LEGACY", -10108, 10108),
    ]
    assert parse_tensor_type(10105) is ElasticType.EQ5
    assert parse_tensor_type(10106) is ElasticType.EQ6
    assert parse_tensor_type(10107) is ElasticType.EQ7
    assert parse_tensor_type(10108) is ElasticType.EQ8
    assert tensor_type_from_name("EQ5") is ElasticType.EQ5
    assert tensor_type_from_name("ELASTIC_5") is ElasticType.EQ5
    assert tensor_type_from_name("EQ6") is ElasticType.EQ6
    assert tensor_type_from_name("ELASTIC_6") is ElasticType.EQ6
    assert tensor_type_from_name("EQ7") is ElasticType.EQ7
    assert tensor_type_from_name("ELASTIC_7") is ElasticType.EQ7
    assert tensor_type_from_name("EQ6_LEGACY") is ElasticType.EQ6_LEGACY
    assert tensor_type_from_name("EQ8_LEGACY") is ElasticType.EQ8_LEGACY

    vec_dir = Path(__file__).resolve().parents[3] / "engine" / "kernels" / "tests" / "support" / "gguf_vectors"
    for etype, (_, _, block_elems, block_bytes) in ELASTIC_SPECS.items():
        raw = (vec_dir / f"{etype.name}.bin").read_bytes()
        (n_blocks,) = struct.unpack_from("<I", raw, 0)
        blocks_end = 4 + n_blocks * block_bytes
        blocks = np.frombuffer(raw[4:blocks_end], dtype=np.uint8)
        expected = np.frombuffer(raw[blocks_end:], dtype="<f4").reshape(n_blocks, block_elems)
        info = TensorInfo(f"t.{etype.name}", (block_elems, n_blocks), etype, 0)
        decoded = dequantize(info, blocks)
        assert np.array_equal(decoded.view(np.uint32), expected.view(np.uint32)), etype.name


def test_elastic_dual_bank_and_legacy_wire_compat_round_trip(tmp_path: Path) -> None:
    """GGUF files with Dual-Bank EQ5..EQ8 (169/202/235/268 B) and legacy V3 EQ6/EQ8 (197/263 B,
    sharing wire IDs 10106/10108) are unambiguously detected and decoded bit-for-bit."""
    import struct
    from magnitude_references.gguf import ELASTIC_SPECS, ElasticType

    vec_dir = Path(__file__).resolve().parents[3] / "engine" / "kernels" / "tests" / "support" / "gguf_vectors"

    def load_vec(etype: ElasticType, rows: int) -> tuple[np.ndarray, np.ndarray]:
        raw = (vec_dir / f"{etype.name}.bin").read_bytes()
        (n_blocks,) = struct.unpack_from("<I", raw, 0)
        _, _, block_elems, block_bytes = ELASTIC_SPECS[etype]
        blocks = np.frombuffer(raw[4 : 4 + n_blocks * block_bytes], dtype=np.uint8).reshape(n_blocks, block_bytes)
        expected = np.frombuffer(raw[4 + n_blocks * block_bytes :], dtype="<f4").reshape(n_blocks, block_elems)
        return blocks[:rows].reshape(-1), expected[:rows]

    meta = {"general.architecture": Value(GGUFValueType.STRING, "qwen4exp")}

    # 1. Dual-Bank EQ5..EQ8 GGUF (tags 10105..10108).
    dual_path = tmp_path / "dual_bank.gguf"
    dual_types = [ElasticType.EQ5, ElasticType.EQ6, ElasticType.EQ7, ElasticType.EQ8]
    dual_data = {et: load_vec(et, 8) for et in dual_types}
    writer = Writer(dual_path, meta)
    for et in dual_types:
        writer.declare(f"w.{et.name}", (256, 8), et)
    writer.begin()
    for et in dual_types:
        writer.write(f"w.{et.name}", dual_data[et][0])
    writer.close()

    pkg_dual = Package.local(dual_path)
    for et in dual_types:
        info = pkg_dual.info(f"w.{et.name}")
        assert info.type is et
        assert np.array_equal(pkg_dual.tensor(f"w.{et.name}").view(np.uint32), dual_data[et][1].view(np.uint32))

    # 2. Legacy 197 B EQ6 + 263 B EQ8 GGUF (written on wire IDs 10106/10108, including last tensor before EOF).
    legacy_path = tmp_path / "legacy_v3.gguf"
    legacy_types = [ElasticType.EQ6_LEGACY, ElasticType.EQ8_LEGACY]
    legacy_data = {et: load_vec(et, 8) for et in legacy_types}
    writer = Writer(legacy_path, meta)
    for et in legacy_types:
        writer.declare(f"w.{et.name}", (256, 8), et)
    writer.begin()
    for et in legacy_types:
        writer.write(f"w.{et.name}", legacy_data[et][0])
    writer.close()

    pkg_legacy = Package.local(legacy_path)
    for et in legacy_types:
        info = pkg_legacy.info(f"w.{et.name}")
        assert info.type is et
        assert np.array_equal(pkg_legacy.tensor(f"w.{et.name}").view(np.uint32), legacy_data[et][1].view(np.uint32))

    # 3. Conflicting legacy + dual-bank spans in one GGUF must fail closed.
    from magnitude_references.gguf import parse_header

    mixed_path = tmp_path / "mixed_bad.gguf"
    writer = Writer(mixed_path, meta)
    writer.declare("w.leg", (256, 8), ElasticType.EQ6_LEGACY)
    writer.declare("w.dual", (256, 8), ElasticType.EQ6)
    writer.declare("tail", (1,), GGMLQuantizationType.F32)
    writer.begin()
    writer.write("w.leg", legacy_data[ElasticType.EQ6_LEGACY][0])
    writer.write("w.dual", dual_data[ElasticType.EQ6][0])
    writer.write("tail", np.zeros(1, dtype="<f4"))
    writer.close()
    with pytest.raises(ValueError, match="conflicting legacy and dual-bank"):
        parse_header(mixed_path.read_bytes(), file_size=mixed_path.stat().st_size)


def test_elastic_weights_apply_scales_row_scales_and_rht256_inverse(tmp_path: Path) -> None:
    """Elastic weights in a GGUF package apply .scale, .row_scale, and inverse RHT256 rotation."""
    import struct
    import torch
    from magnitude_references.gguf import ELASTIC_SPECS, ElasticType
    from magnitude_references.model import RHT256_FIXED_SEED, Weights, _hadamard_256, _rht256_signs

    vec_dir = Path(__file__).resolve().parents[3] / "engine" / "kernels" / "tests" / "support" / "gguf_vectors"
    raw = (vec_dir / "EQ6.bin").read_bytes()
    (n_blocks,) = struct.unpack_from("<I", raw, 0)
    _, _, block_elems, block_bytes = ELASTIC_SPECS[ElasticType.EQ6]
    blocks = np.frombuffer(raw[4 : 4 + n_blocks * block_bytes], dtype=np.uint8).reshape(n_blocks, block_bytes)
    expected_raw = np.frombuffer(raw[4 + n_blocks * block_bytes :], dtype="<f4").reshape(n_blocks, block_elems)

    rows = 4
    w_blocks = blocks[:rows].reshape(-1)
    scale = np.array([0.25], dtype=np.float32)
    row_scale = np.array([1.0, 0.5, 1.5, 2.0], dtype=np.float16)

    for suffix, extra_meta in [
        ("seedless", {}),
        ("fixed_seed", {"magnitude.input_basis.seed": Value(GGUFValueType.UINT32, RHT256_FIXED_SEED)}),
    ]:
        path = tmp_path / f"elastic_{suffix}.gguf"
        meta = {
            "general.architecture": Value(GGUFValueType.STRING, "qwen4exp"),
            "magnitude.input_basis.version": Value(GGUFValueType.UINT32, 1),
            "magnitude.input_basis.kind": Value(GGUFValueType.STRING, "rht256"),
            **extra_meta,
        }
        writer = Writer(path, meta)
        writer.declare("blk.0.attn_q.weight", (256, rows), ElasticType.EQ6)
        writer.declare("blk.0.attn_q.scale", (1,), GGMLQuantizationType.F32)
        writer.declare("blk.0.attn_q.row_scale", (rows,), GGMLQuantizationType.F16)
        # Stacked expert tensor with broadcast [1] global scale and [E, N] row_scale.
        exp_blocks = np.concatenate([w_blocks, w_blocks])
        exp_row_scale = np.stack([row_scale, row_scale * np.float16(0.5)], axis=0)
        writer.declare("blk.0.ffn_up_exps.weight", (256, rows, 2), ElasticType.EQ6)
        writer.declare("blk.0.ffn_up_exps.scale", (1,), GGMLQuantizationType.F32)
        writer.declare("blk.0.ffn_up_exps.row_scale", (rows, 2), GGMLQuantizationType.F16)
        writer.begin()
        writer.write("blk.0.attn_q.weight", w_blocks)
        writer.write("blk.0.attn_q.scale", scale)
        writer.write("blk.0.attn_q.row_scale", row_scale)
        writer.write("blk.0.ffn_up_exps.weight", exp_blocks)
        writer.write("blk.0.ffn_up_exps.scale", scale)
        writer.write("blk.0.ffn_up_exps.row_scale", exp_row_scale)
        writer.close()

        weights = Weights(Package.local(path), torch.device("cpu"), cache=True)
        got = weights("blk.0.attn_q.weight")
        ref = torch.from_numpy(expected_raw[:rows].copy()) * 0.25 * torch.from_numpy(row_scale.astype(np.float32))[:, None]
        ref = torch.matmul(ref, _hadamard_256("cpu")) * _rht256_signs("cpu")
        assert torch.equal(got, ref)
        got_e1 = weights.expert("blk.0.ffn_up_exps.weight", 1)
        ref_e1 = (
            torch.from_numpy(expected_raw[:rows].copy())
            * 0.25
            * torch.from_numpy(exp_row_scale[1].astype(np.float32))[:, None]
        )
        ref_e1 = torch.matmul(ref_e1, _hadamard_256("cpu")) * _rht256_signs("cpu")
        assert torch.equal(got_e1, ref_e1)
        assert weights.unread() == []


def test_token_embd_elastic_and_suffixed_non_elastic_unrotated(tmp_path: Path) -> None:
    """Elastic token_embd.weight and suffixed non-Elastic .rht256/.wht256.weight tensors are inverse-rotated."""
    import struct
    import torch
    from magnitude_references.gguf import ELASTIC_SPECS, ElasticType
    from magnitude_references.model import Weights, _hadamard_256, _rht256_signs

    vec_dir = Path(__file__).resolve().parents[3] / "engine" / "kernels" / "tests" / "support" / "gguf_vectors"
    raw = (vec_dir / "EQ6.bin").read_bytes()
    (n_blocks,) = struct.unpack_from("<I", raw, 0)
    _, _, block_elems, block_bytes = ELASTIC_SPECS[ElasticType.EQ6]
    blocks = np.frombuffer(raw[4 : 4 + n_blocks * block_bytes], dtype=np.uint8).reshape(n_blocks, block_bytes)
    expected_raw = np.frombuffer(raw[4 + n_blocks * block_bytes :], dtype="<f4").reshape(n_blocks, block_elems)

    rows = 4
    w_blocks = blocks[:rows].reshape(-1)
    dense_rht = np.linspace(-1.0, 1.0, rows * 256, dtype=np.float32).reshape(rows, 256)
    dense_wht = np.linspace(1.0, -1.0, rows * 256, dtype=np.float32).reshape(rows, 256)

    path = tmp_path / "mixed_basis.gguf"
    meta = {
        "general.architecture": Value(GGUFValueType.STRING, "qwen4exp"),
        "magnitude.input_basis.version": Value(GGUFValueType.UINT32, 1),
        "magnitude.input_basis.kind": Value(GGUFValueType.STRING, "rht256"),
    }
    writer = Writer(path, meta)
    writer.declare("token_embd.weight", (256, rows), ElasticType.EQ6)
    writer.declare("blk.0.ffn_up_exps.rht256.weight", (256, rows), GGMLQuantizationType.F32)
    writer.declare("blk.0.ffn_down_exps.wht256.weight", (256, rows), GGMLQuantizationType.F32)
    writer.begin()
    writer.write("token_embd.weight", w_blocks)
    writer.write("blk.0.ffn_up_exps.rht256.weight", dense_rht)
    writer.write("blk.0.ffn_down_exps.wht256.weight", dense_wht)
    writer.close()

    weights = Weights(Package.local(path), torch.device("cpu"), cache=True)
    # Elastic token_embd.weight MUST be inverse-rotated under magnitude.input_basis (matches Rust embedding_rows).
    ref_embd = torch.matmul(torch.from_numpy(expected_raw[:rows].copy()), _hadamard_256("cpu")) * _rht256_signs("cpu")
    assert torch.equal(weights("token_embd.weight"), ref_embd)
    # Non-Elastic .rht256.weight and .wht256.weight MUST be inverse-rotated.
    ref_rht = torch.matmul(torch.from_numpy(dense_rht.copy()), _hadamard_256("cpu")) * _rht256_signs("cpu")
    ref_wht = torch.matmul(torch.from_numpy(dense_wht.copy()), _hadamard_256("cpu"))
    assert torch.equal(weights("blk.0.ffn_up_exps.rht256.weight"), ref_rht)
    assert torch.equal(weights("blk.0.ffn_down_exps.wht256.weight"), ref_wht)
    assert weights.unread() == []
