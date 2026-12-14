"""Tests for Amazon Ergo (`Amazon-FMR/Ergo`) and Ergo DSpark (`Amazon-FMR/Ergo-dspark`) GGUF conversion."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from conversion.base import gguf
from safetensors.torch import save_file

from magnitude_conversion import check, ergo
from magnitude_conversion.native import OPERAND_RECIPE_VERSION, RECIPE_MXFP8_UE8M0, scale_name

URL = "https://huggingface.co/Amazon-FMR/Ergo/tree/0123456789abcdef"
DSPARK_URL = "https://huggingface.co/Amazon-FMR/Ergo-dspark/tree/0123456789abcdef"
T = gguf.GGMLQuantizationType

HIDDEN = 64
DENSE_INTER = 128
MOE_INTER = 64
SHARED_INTER = 96  # intentionally != HIDDEN to verify transpose orientation
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 16
LAYERS = 4  # layer 0 dense+local, layers 1-2 MoE+local, layer 3 MoE+global
EXPERTS = 4
TOP_K = 2
VOCAB = 128

# OCP MXFP4 E2M1 lookup table (4-bit index -> float32 value)
_E2M1_LUT = np.array(
    [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
    dtype=np.float32,
)


def _read_fields(path: Path) -> dict[str, object]:
    reader = gguf.GGUFReader(path)
    return {name: field.contents() for name, field in reader.fields.items()}


def _read_tensors(path: Path) -> dict[str, gguf.ReaderTensor]:
    reader = gguf.GGUFReader(path)
    return {t.name: t for t in reader.tensors}


def _form(tensor: gguf.ReaderTensor) -> tuple[T, tuple[int, ...]]:
    return tensor.tensor_type, tuple(int(d) for d in reversed(tensor.shape))


def _dequant_checkpoint_mxfp4(packed: np.ndarray, scale: np.ndarray) -> np.ndarray:
    """Dequantizes checkpoint MXFP4 `[E, rows, cols // 2]` + UE8M0 `[E, rows, cols // 32]` to F32."""
    e, rows, half = packed.shape
    nibbles = np.empty((e, rows, half * 2), dtype=np.uint8)
    nibbles[:, :, 0::2] = packed & 0x0F
    nibbles[:, :, 1::2] = packed >> 4
    vals = _E2M1_LUT[nibbles].reshape(e, rows, -1, 32)
    factors = np.ldexp(np.float32(1.0), scale.astype(np.int32) - 127)[..., None]
    return (vals * factors).reshape(e, rows, half * 2)


def _dequant_ggml_mxfp4(raw: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Dequantizes ggml `block_mxfp4` bytes `[E, rows, cols // 32 * 17]` to F32 `[E, rows, cols]`."""
    e, rows, cols = shape
    nb = cols // 32
    blocks = raw.reshape(e, rows, nb, 17)
    scales = blocks[:, :, :, 0]
    qs = blocks[:, :, :, 1:]  # [E, rows, nb, 16]
    lo = _E2M1_LUT[qs & 0x0F]
    hi = _E2M1_LUT[qs >> 4]
    vals = np.concatenate([lo, hi], axis=-1)  # [E, rows, nb, 32]
    factors = np.ldexp(np.float32(1.0), scales.astype(np.int32) - 127)[..., None]
    return (vals * factors).reshape(e, rows, cols)


def _write_minimal_tokenizer(ckpt_dir: Path) -> None:
    vocab = {"<pad>": 0, "<eos>": 1, "<bos>": 2, "<unk>": 3, "<ctrl100>": 4}
    for i in range(5, VOCAB):
        vocab[f"tok{i}"] = i
    tok_json = {
        "version": "1.0",
        "added_tokens": [
            {"id": 0, "content": "<pad>", "special": True},
            {"id": 1, "content": "<eos>", "special": True},
            {"id": 2, "content": "<bos>", "special": True},
            {"id": 3, "content": "<unk>", "special": True},
            {"id": 4, "content": "<ctrl100>", "special": True},
        ],
        "normalizer": {"type": "Replace", "pattern": {"String": " "}, "content": "▁"},
        "pre_tokenizer": None,
        "post_processor": None,
        "decoder": {"type": "Sequence", "decoders": [{"type": "Replace", "pattern": {"String": "▁"}, "content": " "}]},
        "model": {"type": "BPE", "vocab": vocab, "merges": []},
    }
    (ckpt_dir / "tokenizer.json").write_text(json.dumps(tok_json), encoding="utf-8")
    (ckpt_dir / "tokenizer_config.json").write_text(
        json.dumps({
            "tokenizer_class": "ErgoTokenizer",
            "bos_token": "<bos>",
            "eos_token": "<ctrl100>",
            "unk_token": "<unk>",
            "pad_token": "<pad>",
            "add_bos_token": False,
            "add_eos_token": False,
        }),
        encoding="utf-8",
    )
    (ckpt_dir / "chat_template.jinja").write_text("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}", encoding="utf-8")


def _build_ergo_checkpoint(
    ckpt_dir: Path,
    *,
    global_attention_scale: float | None = None,
) -> tuple[Path, dict[str, torch.Tensor]]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "architectures": ["ErgoForCausalLM"],
        "model_type": "ergo",
        "bos_token_id": 2,
        "eos_token_id": 1,
        "pad_token_id": 0,
        "hidden_size": HIDDEN,
        "first_dense_intermediate_size": DENSE_INTER,
        "intermediate_size": MOE_INTER,
        "moe_intermediate_size": MOE_INTER,
        "shared_intermediate_size": SHARED_INTER,
        "num_attention_heads": HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "num_hidden_layers": LAYERS,
        "num_dense_blocks": 1,
        "num_experts": EXPERTS,
        "num_experts_per_tok": TOP_K,
        "moe_routed_scaling_factor": 2.8284271247461903,
        "moe_load_balance_strategy": "deepseek",
        "moe_routing_method": "sigmoid_topk",
        "moe_expert_output_rms_norm": True,
        "global_attention_every_n_layers": 4,
        "global_attention_scale": global_attention_scale,
        "local_attention_window": 512,
        "max_position_embeddings": 1048576,
        "rms_norm_eps": 1e-12,
        "rope_theta": 1000000.0,
        "tie_word_embeddings": False,
        "torch_dtype": "bfloat16",
        "vocab_size": VOCAB,
        "quantization_config": {"quant_method": "mxfp4"},
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    _write_minimal_tokenizer(ckpt_dir)

    gen = torch.Generator().manual_seed(7)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    def f32(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.float32)

    def u8(*shape: int, low: int = 0, high: int = 256) -> torch.Tensor:
        return torch.randint(low, high, shape, generator=gen, dtype=torch.uint8)

    qkv_rows = (HEADS + 2 * KV_HEADS) * HEAD_DIM
    tensors: dict[str, torch.Tensor] = {
        "tok_embeddings.weight": f32(VOCAB, HIDDEN),
        "norm.weight": f32(HIDDEN),
        "output.weight": bf16(VOCAB, HIDDEN),
    }
    for i in range(LAYERS):
        tensors.update({
            f"layers.{i}.attention.wqkv.weight": bf16(qkv_rows, HIDDEN),
            f"layers.{i}.attention.wo.weight": bf16(HIDDEN, HEADS * HEAD_DIM),
            f"layers.{i}.attention.q_norm.weight": f32(HEAD_DIM),
            f"layers.{i}.attention.k_norm.weight": f32(HEAD_DIM),
            f"layers.{i}.attention_norm.weight": f32(HIDDEN),
            f"layers.{i}.post_attention_norm.weight": f32(HIDDEN),
            f"layers.{i}.post_attention_residual.scale": f32(HIDDEN),
            f"layers.{i}.ffn_norm.weight": f32(HIDDEN),
            f"layers.{i}.post_ffn_norm.weight": f32(HIDDEN),
            f"layers.{i}.post_ffn_residual.scale": f32(HIDDEN),
        })
        if i == 0:
            tensors.update({
                f"layers.{i}.feed_forward.up.weight": bf16(DENSE_INTER, HIDDEN),
                f"layers.{i}.feed_forward.down.weight": bf16(HIDDEN, DENSE_INTER),
            })
        else:
            tensors.update({
                f"layers.{i}.feed_forward.gate_kernel": bf16(HIDDEN, EXPERTS),
                f"layers.{i}.feed_forward.router_bias": f32(EXPERTS),
                f"layers.{i}.feed_forward.up_proj": u8(EXPERTS, MOE_INTER, HIDDEN // 2),
                f"layers.{i}.feed_forward.up_proj_scale": u8(EXPERTS, MOE_INTER, HIDDEN // 32, low=120, high=134),
                f"layers.{i}.feed_forward.down_proj": u8(EXPERTS, HIDDEN, MOE_INTER // 2),
                f"layers.{i}.feed_forward.down_proj_scale": u8(EXPERTS, HIDDEN, MOE_INTER // 32, low=120, high=134),
                f"layers.{i}.feed_forward.expert_output_norm.scale": f32(EXPERTS, HIDDEN),
                f"layers.{i}.feed_forward.shared_up_proj": bf16(HIDDEN, SHARED_INTER),
                f"layers.{i}.feed_forward.shared_down_proj": bf16(SHARED_INTER, HIDDEN),
                f"layers.{i}.feed_forward.shared_expert_output_norm.scale": f32(HIDDEN),
            })
    save_file(tensors, ckpt_dir / "model.safetensors")
    return ckpt_dir, tensors


def test_ergo_text_bit_exact_and_check(tmp_path: Path) -> None:
    ckpt_dir, src = _build_ergo_checkpoint(tmp_path / "Ergo", global_attention_scale=1.25)
    out = tmp_path / "ergo.gguf"
    with torch.inference_mode():
        ergo.build("text", ckpt_dir, out, source_repo_url=URL).write()
        checked = check.check(ergo.build("text", ckpt_dir, out, source_repo_url=URL), out)

    assert set(checked) == {"F32", "BF16", "MXFP4"}
    fields = _read_fields(out)
    assert fields["general.architecture"] == "ergo"
    assert fields["general.file_type"] == gguf.LlamaFileType.MOSTLY_MXFP4_MOE
    assert fields["ergo.block_count"] == LAYERS
    assert fields["ergo.context_length"] == 1048576
    assert fields["ergo.embedding_length"] == HIDDEN
    assert fields["ergo.feed_forward_length"] == DENSE_INTER
    assert fields["ergo.leading_dense_block_count"] == 1
    assert fields["ergo.attention.head_count"] == HEADS
    assert fields["ergo.attention.head_count_kv"] == KV_HEADS
    assert fields["ergo.attention.key_length"] == HEAD_DIM
    assert fields["ergo.attention.value_length"] == HEAD_DIM
    assert fields["ergo.attention.layer_norm_rms_epsilon"] == pytest.approx(1e-12)
    assert fields["ergo.attention.sliding_window"] == 512
    assert fields["ergo.attention.sliding_window_pattern"] == [True, True, True, False]
    assert fields["ergo.attention.global_scale"] == pytest.approx(1.25)
    assert fields["ergo.rope.freq_base"] == pytest.approx(1000000.0)
    assert fields["ergo.rope.dimension_count"] == HEAD_DIM
    assert fields["ergo.expert_count"] == EXPERTS
    assert fields["ergo.expert_used_count"] == TOP_K
    assert fields["ergo.expert_feed_forward_length"] == MOE_INTER
    assert fields["ergo.expert_shared_feed_forward_length"] == SHARED_INTER
    assert fields["ergo.expert_weights_scale"] == pytest.approx(2.8284271247461903)
    assert fields["ergo.expert_weights_norm"] is True
    assert fields["ergo.expert_gating_func"] == 2
    assert fields["ergo.layer_is_moe"] == [False, True, True, True]
    assert fields["tokenizer.ggml.model"] == "ergo"
    assert "tokenizer.ggml.pre" not in fields
    assert "tokenizer.ggml.tokens" in fields
    assert fields["tokenizer.ggml.merges"] == []
    assert "tokenizer.chat_template" in fields

    tensors = _read_tensors(out)
    assert _form(tensors["blk.0.ffn_up.weight"]) == (T.BF16, (DENSE_INTER, HIDDEN))
    assert _form(tensors["blk.1.ffn_gate_inp.weight"]) == (T.BF16, (EXPERTS, HIDDEN))
    assert _form(tensors["blk.1.ffn_up_shexp.weight"]) == (T.BF16, (SHARED_INTER, HIDDEN))
    assert _form(tensors["blk.1.ffn_down_shexp.weight"]) == (T.BF16, (HIDDEN, SHARED_INTER))
    assert _form(tensors["blk.1.ffn_up_exps.weight"]) == (T.MXFP4, (EXPERTS, MOE_INTER, HIDDEN))
    assert _form(tensors["blk.1.ffn_down_exps.weight"]) == (T.MXFP4, (EXPERTS, HIDDEN, MOE_INTER))

    # Verify MXFP4 repack against reference dequantization
    reader = gguf.GGUFReader(out)
    t_up = {t.name: t for t in reader.tensors}["blk.1.ffn_up_exps.weight"]
    raw = np.asarray(reader.data[t_up.data_offset:t_up.data_offset + t_up.n_bytes])
    got_f32 = _dequant_ggml_mxfp4(raw, (EXPERTS, MOE_INTER, HIDDEN))
    exp_f32 = _dequant_checkpoint_mxfp4(
        src["layers.1.feed_forward.up_proj"].numpy(),
        src["layers.1.feed_forward.up_proj_scale"].numpy(),
    )
    np.testing.assert_array_equal(got_f32, exp_f32)


def test_ergo_text_layer_slicing(tmp_path: Path) -> None:
    ckpt_dir, _ = _build_ergo_checkpoint(tmp_path / "Ergo")
    out = tmp_path / "ergo-slice.gguf"
    keep = [0, 1, 3]
    with torch.inference_mode():
        ergo.build("text", ckpt_dir, out, source_repo_url=URL, layers=keep).write()
        check.check(ergo.build("text", ckpt_dir, out, source_repo_url=URL, layers=keep), out)

    fields = _read_fields(out)
    assert fields["ergo.block_count"] == 3
    assert fields["ergo.leading_dense_block_count"] == 1
    assert fields["ergo.layer_is_moe"] == [False, True, True]
    assert fields["ergo.attention.sliding_window_pattern"] == [True, True, False]
    assert "ergo.attention.global_scale" not in fields

    tensors = _read_tensors(out)
    assert "blk.0.ffn_up.weight" in tensors
    assert "blk.1.ffn_up_exps.weight" in tensors
    assert "blk.2.ffn_up_exps.weight" in tensors
    assert not any(name.startswith("blk.3.") for name in tensors)


def test_ergo_text_non_routed_quant_mxfp8(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    ckpt_dir, _ = _build_ergo_checkpoint(tmp_path / "Ergo")
    out = tmp_path / "ergo-mxfp8.gguf"
    quant_calls = 0
    orig_quantize = ergo.quantize_mxfp8

    def _counting_quantize(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
        nonlocal quant_calls
        quant_calls += 1
        return orig_quantize(tensor)

    monkeypatch.setattr(ergo, "quantize_mxfp8", _counting_quantize)
    with torch.inference_mode():
        ergo.build("text", ckpt_dir, out, source_repo_url=URL, non_routed_quant="mxfp8").write()
        write_calls = quant_calls
        checked = check.check(
            ergo.build("text", ckpt_dir, out, source_repo_url=URL, non_routed_quant="mxfp8"), out
        )

    assert {"F8_E4M3", "I8", "MXFP4", "F32", "BF16"} == set(checked)
    fields = _read_fields(out)
    assert fields["ergo.operand_recipe.version"] == OPERAND_RECIPE_VERSION
    recipe_tensors = set(fields["ergo.operand_recipe.tensors"])
    # Each quantized tensor (recipe projections + token_embd.weight) is quantized once during write(),
    # not twice for codes and scales.
    assert write_calls == len(recipe_tensors) + 1
    assert "output.weight" in recipe_tensors
    assert "blk.0.attn_q.weight" in recipe_tensors
    assert "blk.0.ffn_up.weight" in recipe_tensors
    assert "blk.1.ffn_up_shexp.weight" in recipe_tensors
    assert "token_embd.weight" not in recipe_tensors
    assert "blk.1.ffn_up_exps.weight" not in recipe_tensors
    assert "blk.1.ffn_gate_inp.weight" not in recipe_tensors
    assert all(r == RECIPE_MXFP8_UE8M0 for r in fields["ergo.operand_recipe.recipes"])

    tensors = _read_tensors(out)
    assert _form(tensors["token_embd.weight"]) == (T.F8_E4M3, (VOCAB, HIDDEN))
    assert _form(tensors[scale_name("token_embd.weight")]) == (T.I8, (VOCAB, HIDDEN // 32))
    assert _form(tensors["output.weight"]) == (T.F8_E4M3, (VOCAB, HIDDEN))
    assert _form(tensors["blk.0.attn_q.weight"]) == (T.F8_E4M3, (HEADS * HEAD_DIM, HIDDEN))
    assert _form(tensors["blk.1.ffn_up_exps.weight"]) == (T.MXFP4, (EXPERTS, MOE_INTER, HIDDEN))
    assert _form(tensors["blk.1.ffn_gate_inp.weight"]) == (T.BF16, (EXPERTS, HIDDEN))
    assert _form(tensors["blk.1.attn_norm.weight"]) == (T.F32, (HIDDEN,))


def _build_dspark_checkpoint(ckpt_dir: Path) -> Path:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    dspark_layers = 2
    dspark_inter = 128
    markov_rank = 16
    target_layers = [1, 16, 31, 46, 61]
    cfg = {
        "architectures": ["DSparkDraftModel"],
        "model_type": "qwen3",
        "block_size": 8,
        "dflash_config": {
            "attention_mode": "gqa",
            "confidence_head_alpha": 1.0,
            "confidence_head_with_markov": True,
            "enable_confidence_head": True,
            "markov_head_type": "vanilla",
            "markov_rank": markov_rank,
            "mask_token_id": 4,
            "projector_type": "dspark",
            "target_layer_ids": target_layers,
        },
        "enable_confidence_head": True,
        "head_dim": HEAD_DIM,
        "hidden_size": HIDDEN,
        "intermediate_size": dspark_inter,
        "layer_types": ["sliding_attention"] * dspark_layers,
        "markov_rank": markov_rank,
        "max_position_embeddings": 1048576,
        "num_attention_heads": HEADS,
        "num_hidden_layers": dspark_layers,
        "num_key_value_heads": KV_HEADS,
        "rms_norm_eps": 1e-12,
        "rope_parameters": {"rope_theta": 1000000, "rope_type": "default"},
        "sliding_window": 32768,
        "use_sliding_window": True,
        "vocab_size": VOCAB,
    }
    (ckpt_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")

    gen = torch.Generator().manual_seed(99)

    def bf16(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen, dtype=torch.bfloat16)

    tensors: dict[str, torch.Tensor] = {
        "fc.weight": bf16(HIDDEN, len(target_layers) * HIDDEN),
        "hidden_norm.weight": bf16(HIDDEN),
        "norm.weight": bf16(HIDDEN),
        "markov_head.markov_w1.weight": bf16(VOCAB, markov_rank),
        "markov_head.markov_w2.weight": bf16(VOCAB, markov_rank),
        "confidence_head.proj.weight": bf16(1, HIDDEN + markov_rank),
        "confidence_head.proj.bias": bf16(1),
    }
    for i in range(dspark_layers):
        tensors.update({
            f"layers.{i}.input_layernorm.weight": bf16(HIDDEN),
            f"layers.{i}.post_attention_layernorm.weight": bf16(HIDDEN),
            f"layers.{i}.self_attn.q_proj.weight": bf16(HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.k_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.v_proj.weight": bf16(KV_HEADS * HEAD_DIM, HIDDEN),
            f"layers.{i}.self_attn.o_proj.weight": bf16(HIDDEN, HEADS * HEAD_DIM),
            f"layers.{i}.self_attn.q_norm.weight": bf16(HEAD_DIM),
            f"layers.{i}.self_attn.k_norm.weight": bf16(HEAD_DIM),
            f"layers.{i}.mlp.gate_proj.weight": bf16(dspark_inter, HIDDEN),
            f"layers.{i}.mlp.up_proj.weight": bf16(dspark_inter, HIDDEN),
            f"layers.{i}.mlp.down_proj.weight": bf16(HIDDEN, dspark_inter),
        })
    save_file(tensors, ckpt_dir / "model.safetensors")
    return ckpt_dir


def test_ergo_dspark_conversion_and_check(tmp_path: Path) -> None:
    ckpt_dir = _build_dspark_checkpoint(tmp_path / "Ergo-dspark")
    out = tmp_path / "ergo-dspark.gguf"
    with torch.inference_mode():
        ergo.build("dspark", ckpt_dir, out, source_repo_url=DSPARK_URL).write()
        checked = check.check(ergo.build("dspark", ckpt_dir, out, source_repo_url=DSPARK_URL), out)

    assert set(checked) == {"BF16"}
    fields = _read_fields(out)
    assert fields["general.architecture"] == "dflash"
    assert fields["general.file_type"] == gguf.LlamaFileType.MOSTLY_BF16
    assert fields["dflash.block_count"] == 2
    assert fields["dflash.context_length"] == 1048576
    assert fields["dflash.embedding_length"] == HIDDEN
    assert fields["dflash.feed_forward_length"] == 128
    assert fields["dflash.attention.head_count"] == HEADS
    assert fields["dflash.attention.head_count_kv"] == KV_HEADS
    assert fields["dflash.attention.key_length"] == HEAD_DIM
    assert fields["dflash.attention.value_length"] == HEAD_DIM
    assert fields["dflash.attention.causal"] is False
    assert fields["dflash.attention.sliding_window"] == 32768
    assert fields["dflash.attention.sliding_window_pattern"] == [True, True]
    assert fields["dflash.rope.dimension_count"] == HEAD_DIM
    assert fields["dflash.rope.freq_base"] == pytest.approx(1000000.0)
    assert fields["dflash.block_size"] == 8
    assert fields["dflash.target_layers"] == [1, 16, 31, 46, 61]
    assert fields["dflash.vocab_size"] == VOCAB
    assert fields["dflash.markov_rank"] == 16
    assert fields["dflash.has_confidence_head"] is True
    assert fields["tokenizer.ggml.mask_token_id"] == 4
    assert "dflash.dspark" not in fields

    tensors = _read_tensors(out)
    assert _form(tensors["fc.weight"]) == (T.BF16, (HIDDEN, 5 * HIDDEN))
    assert _form(tensors["enc.output_norm.weight"]) == (T.BF16, (HIDDEN,))
    assert _form(tensors["output_norm.weight"]) == (T.BF16, (HIDDEN,))
    assert _form(tensors["markov_w1.weight"]) == (T.BF16, (VOCAB, 16))
    assert _form(tensors["markov_w2.weight"]) == (T.BF16, (VOCAB, 16))
    assert _form(tensors["conf_proj.weight"]) == (T.BF16, (1, HIDDEN + 16))
    assert _form(tensors["conf_proj.bias"]) == (T.BF16, (1,))
    assert _form(tensors["blk.0.attn_q.weight"]) == (T.BF16, (HEADS * HEAD_DIM, HIDDEN))
    assert _form(tensors["blk.1.ffn_down.weight"]) == (T.BF16, (HIDDEN, 128))


def _encode_varint(n: int) -> bytes:
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _encode_spm_model(pieces: list[tuple[str, float, int]]) -> bytes:
    out = bytearray()
    for piece, score, ptype in pieces:
        pb = bytearray()
        raw = piece.encode("utf-8")
        pb += b"\x0a" + _encode_varint(len(raw)) + raw
        pb += b"\x15" + struct.pack("<f", score)
        if ptype != 1:
            pb += b"\x18" + _encode_varint(ptype)
        out += b"\x0a" + _encode_varint(len(pb)) + pb
    return bytes(out)


def test_ergo_tokenizer_spm_fallback_reconstructs_merges(tmp_path: Path) -> None:
    ckpt_dir, _ = _build_ergo_checkpoint(tmp_path / "Ergo-spm")
    (ckpt_dir / "tokenizer.json").unlink()

    # Include all 6 SPM piece types:
    # 1=NORMAL, 2=UNKNOWN, 3=CONTROL, 4=USER_DEFINED, 5=UNUSED, 6=BYTE.
    # Control ("<bos>"), unknown ("<unk>"), and byte ("<0x0A>") must not participate in merges;
    # normal, user-defined, and unused pieces do (matching ErgoTokenizer.convert_from_spm_model).
    pieces: list[tuple[str, float, int]] = [
        ("<pad>", 0.0, 3),        # 0: CONTROL
        ("<eos>", 0.0, 3),        # 1: CONTROL
        ("<bos>", 0.0, 3),        # 2: CONTROL
        ("<unk>", 0.0, 2),        # 3: UNKNOWN
        ("<ctrl100>", 0.0, 3),    # 4: CONTROL
        ("<0x0A>", 0.0, 6),       # 5: BYTE
        ("▁", -1.0, 1),           # 6: NORMAL
        ("a", -1.0, 1),           # 7: NORMAL
        ("b", -1.0, 1),           # 8: NORMAL
        ("ab", -0.5, 1),          # 9: NORMAL -> ("a", "b") score -0.5
        ("▁a", -0.5, 1),          # 10: NORMAL -> ("▁", "a") score -0.5 (tie broken by index 10 > 9)
        ("▁ab", -0.25, 1),        # 11: NORMAL -> ("▁", "ab") and ("▁a", "b"), tie broken by vocab[left]: 6 < 10
        ("  ", -0.8, 4),          # 12: USER_DEFINED
        (" ", -1.0, 4),           # 13: USER_DEFINED -> "  " splits into (" ", " ")
        ("ba", -0.9, 5),          # 14: UNUSED -> ("b", "a")
    ]
    (ckpt_dir / "tokenizer.model").write_bytes(_encode_spm_model(pieces))

    out = tmp_path / "ergo-spm.gguf"
    with torch.inference_mode():
        ergo.build("text", ckpt_dir, out, source_repo_url=URL).write()

    fields = _read_fields(out)
    assert fields["tokenizer.ggml.model"] == "ergo"
    assert "tokenizer.ggml.pre" not in fields
    assert "tokenizer.ggml.scores" not in fields
    assert fields["tokenizer.ggml.merges"] == [
        "▁ ab",
        "▁a b",
        "a b",
        "▁ a",
        "   ",  # " " + " " + " " -> left=" ", sep=" ", right=" "
        "b a",
    ]
    tok_types = fields["tokenizer.ggml.token_type"]
    assert tok_types[:15] == [
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.UNKNOWN),
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.BYTE),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.NORMAL),
        int(gguf.TokenType.USER_DEFINED),
        int(gguf.TokenType.USER_DEFINED),
        int(gguf.TokenType.UNUSED),
    ]
    assert all(t == int(gguf.TokenType.UNUSED) for t in tok_types[15:])


def test_ergo_text_bf16_experts_streamed(tmp_path: Path) -> None:
    ckpt_dir, src = _build_ergo_checkpoint(tmp_path / "Ergo-bf16")
    # Replace MXFP4 experts with BF16 experts [E, in, out] (checkpoint canonical layout)
    gen = torch.Generator().manual_seed(17)
    for i in range(1, LAYERS):
        del src[f"layers.{i}.feed_forward.up_proj_scale"]
        del src[f"layers.{i}.feed_forward.down_proj_scale"]
        src[f"layers.{i}.feed_forward.up_proj"] = torch.randn(
            (EXPERTS, HIDDEN, MOE_INTER), generator=gen, dtype=torch.bfloat16
        )
        src[f"layers.{i}.feed_forward.down_proj"] = torch.randn(
            (EXPERTS, MOE_INTER, HIDDEN), generator=gen, dtype=torch.bfloat16
        )
    save_file(src, ckpt_dir / "model.safetensors")

    out = tmp_path / "ergo-bf16.gguf"
    with torch.inference_mode():
        ergo.build("text", ckpt_dir, out, source_repo_url=URL).write()
        checked = check.check(ergo.build("text", ckpt_dir, out, source_repo_url=URL), out)

    assert set(checked) == {"F32", "BF16"}
    tensors = _read_tensors(out)
    assert _form(tensors["blk.1.ffn_up_exps.weight"]) == (T.BF16, (EXPERTS, MOE_INTER, HIDDEN))
    assert _form(tensors["blk.1.ffn_down_exps.weight"]) == (T.BF16, (EXPERTS, HIDDEN, MOE_INTER))

    reader = gguf.GGUFReader(out)
    t_up = {t.name: t for t in reader.tensors}["blk.1.ffn_up_exps.weight"]
    got = np.asarray(reader.data[t_up.data_offset:t_up.data_offset + t_up.n_bytes])
    exp = src["layers.1.feed_forward.up_proj"].transpose(1, 2).contiguous().view(torch.uint8).numpy().reshape(-1)
    np.testing.assert_array_equal(got, exp)


def test_ergo_dspark_nested_only_block_size(tmp_path: Path) -> None:
    ckpt_dir = _build_dspark_checkpoint(tmp_path / "Ergo-dspark-nested")
    cfg_path = ckpt_dir / "config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["dflash_config"]["block_size"] = cfg.pop("block_size")
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

    out = tmp_path / "ergo-dspark-nested.gguf"
    with torch.inference_mode():
        ergo.build("dspark", ckpt_dir, out, source_repo_url=DSPARK_URL).write()
        check.check(ergo.build("dspark", ckpt_dir, out, source_repo_url=DSPARK_URL), out)

    fields = _read_fields(out)
    assert fields["dflash.block_size"] == 8


def test_ergo_text_missing_tokenizer_raises(tmp_path: Path) -> None:
    ckpt_dir, _ = _build_ergo_checkpoint(tmp_path / "Ergo-no-tok")
    (ckpt_dir / "tokenizer.json").unlink()
    out = tmp_path / "ergo-no-tok.gguf"
    with pytest.raises(FileNotFoundError, match="tokenizer"):
        ergo.build("text", ckpt_dir, out, source_repo_url=URL).write()
