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
