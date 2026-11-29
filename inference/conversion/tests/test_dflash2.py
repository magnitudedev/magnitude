"""Tests for standalone HF `DFlash2DraftModel` -> `dflash` GGUF conversion."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from conversion.base import gguf
from safetensors.torch import save_file

from magnitude_conversion import check, dflash2

URL = "https://huggingface.co/incoai/Inkling-2-Mini-DFlash2/tree/0123456789abcdef"
T = gguf.GGMLQuantizationType

HIDDEN = 64
INTER = 128
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
LAYERS = 2
VOCAB = 256
BLOCK_SIZE = 8
CONV_KERNEL = 2
CONV_GROUP = 16
SELECTOR_RANK = 32
SELECTOR_TOP_K = 16
TARGET_LAYERS = [5, 23, 41, 48]


def _read_fields(path: Path) -> dict[str, object]:
    reader = gguf.GGUFReader(path)
    return {name: field.contents() for name, field in reader.fields.items()}


def _read_tensors(path: Path) -> dict[str, gguf.ReaderTensor]:
    reader = gguf.GGUFReader(path)
    return {t.name: t for t in reader.tensors}


def _form(tensor: gguf.ReaderTensor) -> tuple[T, tuple[int, ...]]:
    return tensor.tensor_type, tuple(int(d) for d in reversed(tensor.shape))


def _build_dflash2_checkpoint(
    ckpt_dir: Path,
    *,
    softcap_mode: str = "after_correction",
) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["DFlash2DraftModel"],
        "model_type": "qwen3",
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "rms_norm_eps": 1e-6,
        "is_causal": False,
        "max_position_embeddings": 1048576,
        "use_sliding_window": True,
        "sliding_window": 2048,
        "layer_types": ["sliding_attention"] * LAYERS,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "vocab_size": VOCAB,
        "num_target_layers": 48,
        "dflash_config": {
            "block_size": BLOCK_SIZE,
            "conv_group_size": CONV_GROUP,
            "conv_kernel_size": CONV_KERNEL,
            "final_logit_softcapping": 30.0,
            "mask_token_id": 200,
            "selector_rank": SELECTOR_RANK,
            "selector_softcap_mode": softcap_mode,
            "selector_top_k": SELECTOR_TOP_K,
            "target_layer_ids": TARGET_LAYERS,
        },
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    gen = torch.Generator().manual_seed(42)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    conv_proj_rows = 2 * CONV_KERNEL * (HIDDEN // CONV_GROUP)
    tensors: dict[str, torch.Tensor] = {
        "fc.weight": bf16(HIDDEN, len(TARGET_LAYERS) * HIDDEN),
        "hidden_norm.weight": bf16(HIDDEN),
        "norm.weight": bf16(HIDDEN),
        "candidate_selector.hidden_projection.weight": bf16(SELECTOR_RANK, HIDDEN),
        "candidate_selector.predecessor_codebook": bf16(VOCAB, SELECTOR_RANK),
        "candidate_selector.successor_codebook": bf16(VOCAB, SELECTOR_RANK),
    }
    for i in range(LAYERS):
        tensors.update({
            f"layers.{i}.input_layernorm.weight": bf16(HIDDEN),
            f"layers.{i}.post_attention_layernorm.weight": bf16(HIDDEN),
            f"layers.{i}.self_attn.q_proj.weight": bf16(HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.k_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.v_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.o_proj.weight": bf16(HIDDEN, HEADS * HEAD_DIM),
            f"layers.{i}.self_attn.q_norm.weight": bf16(HEAD_DIM),
            f"layers.{i}.self_attn.k_norm.weight": bf16(HEAD_DIM),
            f"layers.{i}.mlp.gate_proj.weight": bf16(INTER, HIDDEN),
            f"layers.{i}.mlp.up_proj.weight": bf16(INTER, HIDDEN),
            f"layers.{i}.mlp.down_proj.weight": bf16(HIDDEN, INTER),
            f"layers.{i}.attention_conv.base_kernel": bf16(2, CONV_KERNEL, HIDDEN),
            f"layers.{i}.attention_conv.kernel_projection.weight": bf16(conv_proj_rows, HIDDEN),
            f"layers.{i}.mlp_conv.base_kernel": bf16(2, CONV_KERNEL, HIDDEN),
            f"layers.{i}.mlp_conv.kernel_projection.weight": bf16(conv_proj_rows, HIDDEN),
        })
    save_file(tensors, ckpt_dir / "model.safetensors")
    return ckpt_dir


def test_dflash2_inkling2_mini_conversion_and_check(tmp_path: Path) -> None:
    ckpt_dir = _build_dflash2_checkpoint(tmp_path / "Inkling-2-Mini-DFlash2")
    out = tmp_path / "inkling2-mini-dflash2.gguf"
    with torch.inference_mode():
        dflash2.build("dflash2", ckpt_dir, out, source_repo_url=URL).write()
        checked = check.check(dflash2.build("dflash2", ckpt_dir, out, source_repo_url=URL), out)

    assert set(checked) == {"BF16"}
    fields = _read_fields(out)
    assert fields["general.architecture"] == "dflash"
    assert fields["general.file_type"] == gguf.LlamaFileType.MOSTLY_BF16
    assert fields["dflash.block_count"] == LAYERS
    assert fields["dflash.context_length"] == 1048576
    assert fields["dflash.embedding_length"] == HIDDEN
    assert fields["dflash.feed_forward_length"] == INTER
    assert fields["dflash.attention.head_count"] == HEADS
    assert fields["dflash.attention.head_count_kv"] == KV_HEADS
    assert fields["dflash.attention.key_length"] == HEAD_DIM
    assert fields["dflash.attention.value_length"] == HEAD_DIM
    assert fields["dflash.attention.causal"] is False
    assert fields["dflash.attention.sliding_window"] == 2048
    assert fields["dflash.attention.sliding_window_pattern"] == [True, True]
    assert fields["dflash.rope.dimension_count"] == HEAD_DIM
    assert fields["dflash.rope.freq_base"] == pytest.approx(10000.0)
    assert fields["dflash.block_size"] == BLOCK_SIZE
    assert fields["dflash.target_layers"] == TARGET_LAYERS
    assert fields["dflash.vocab_size"] == VOCAB
    assert fields["dflash.conv_kernel_size"] == CONV_KERNEL
    assert fields["dflash.conv_group_size"] == CONV_GROUP
    assert fields["dflash.selector_rank"] == SELECTOR_RANK
    assert fields["dflash.selector_top_k"] == SELECTOR_TOP_K
    assert fields["dflash.selector_softcap_mode"] == "after_correction"
    assert fields["dflash.final_logit_softcapping"] == pytest.approx(30.0)
    assert fields["tokenizer.ggml.mask_token_id"] == 200

    ts = _read_tensors(out)
    conv_proj_rows = 2 * CONV_KERNEL * (HIDDEN // CONV_GROUP)
    assert _form(ts["fc.weight"]) == (T.BF16, (HIDDEN, len(TARGET_LAYERS) * HIDDEN))
    assert _form(ts["enc.output_norm.weight"]) == (T.BF16, (HIDDEN,))
    assert _form(ts["output_norm.weight"]) == (T.BF16, (HIDDEN,))
    assert _form(ts["selector_hidden.weight"]) == (T.BF16, (SELECTOR_RANK, HIDDEN))
    assert _form(ts["selector_predecessor.weight"]) == (T.BF16, (VOCAB, SELECTOR_RANK))
    assert _form(ts["selector_successor.weight"]) == (T.BF16, (VOCAB, SELECTOR_RANK))
    assert _form(ts["blk.0.attn_conv_base"]) == (T.BF16, (2, CONV_KERNEL, HIDDEN))
    assert _form(ts["blk.0.attn_conv_proj.weight"]) == (T.BF16, (conv_proj_rows, HIDDEN))
    assert _form(ts["blk.0.ffn_conv_base"]) == (T.BF16, (2, CONV_KERNEL, HIDDEN))
    assert _form(ts["blk.0.ffn_conv_proj.weight"]) == (T.BF16, (conv_proj_rows, HIDDEN))


def test_dflash2_rejects_unknown_softcap_mode(tmp_path: Path) -> None:
    ckpt_dir = _build_dflash2_checkpoint(tmp_path / "bad_mode", softcap_mode="bogus")
    out = tmp_path / "bad.gguf"
    with pytest.raises(ValueError, match="selector_softcap_mode"):
        dflash2.build("text", ckpt_dir, out, source_repo_url=URL).write()
