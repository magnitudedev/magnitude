"""Unit tests for the native Mistral 5 ("NemoChonk") converter (`nemochonk.py`)."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from conversion.base import gguf
from safetensors.torch import save_file

from magnitude_conversion import check, nemochonk
from magnitude_conversion.native import RECIPE_MXFP8_UE8M0, scale_name

REPO_URL = "https://huggingface.co/mistralai/NemoChonk-Test/tree/0000000"


def _make_tekken_json(vocab_size: int = 320, num_special: int = 20) -> dict[str, Any]:
    specials = [
        {"rank": 0, "token_str": "<unk>", "is_control": True},
        {"rank": 1, "token_str": "<s>", "is_control": True},
        {"rank": 2, "token_str": "</s>", "is_control": True},
        {"rank": 3, "token_str": "[INST]", "is_control": True},
        {"rank": 4, "token_str": "[/INST]", "is_control": True},
        {"rank": 5, "token_str": "[AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 6, "token_str": "[/AVAILABLE_TOOLS]", "is_control": True},
        {"rank": 7, "token_str": "[TOOL_RESULTS]", "is_control": True},
        {"rank": 8, "token_str": "[/TOOL_RESULTS]", "is_control": True},
        {"rank": 9, "token_str": "[TOOL_CALLS]", "is_control": True},
        {"rank": 10, "token_str": "[IMG]", "is_control": True},
        {"rank": 11, "token_str": "<pad>", "is_control": True},
        {"rank": 12, "token_str": "[IMG_BREAK]", "is_control": True},
        {"rank": 13, "token_str": "[IMG_END]", "is_control": True},
    ]
    for r in range(len(specials), num_special):
        specials.append({"rank": r, "token_str": f"<SPECIAL_{r}>", "is_control": True})

    n_regular = vocab_size - num_special
    assert n_regular >= 256
    vocab: list[dict[str, Any]] = []
    for b in range(256):
        raw = bytes([b])
        vocab.append({"rank": b, "token_bytes": base64.b64encode(raw).decode("ascii"), "token_str": None})
    # Add deterministic merged tokens for ranks 256..n_regular-1
    extra_words = [
        b"he", b"ll", b"lo", b"hel", b"hell", b"hello", b" w", b"wo", b"wor", b"ld", b"world",
        b"th", b"the", b"in", b"ing", b"an", b"and", b"  ", b"\r\n", b"12", b"123",
    ]
    for idx in range(n_regular - 256):
        if idx < len(extra_words):
            raw = extra_words[idx]
        else:
            # 2-byte combinations of ASCII lowercase letters
            a = ord("a") + ((idx - len(extra_words)) // 26) % 26
            b = ord("a") + (idx - len(extra_words)) % 26
            raw = bytes([a, b])
        vocab.append({"rank": 256 + idx, "token_bytes": base64.b64encode(raw).decode("ascii"), "token_str": None})

    return {
        "config": {
            "pattern": r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\s+",
            "num_vocab_tokens": vocab_size,
            "default_vocab_size": vocab_size,
            "default_num_special_tokens": num_special,
            "version": "v15",
        },
        "special_tokens": specials,
        "vocab": vocab,
    }


def _make_pow2_qscale(rows: int, cols: int, g: torch.Generator, block: int = 32) -> torch.Tensor:
    exps = torch.randint(115, 125, (rows, cols // block), generator=g, dtype=torch.int32)
    return (exps << 23).view(torch.float32)


def _build_synthetic_checkpoint(
    root: Path,
    *,
    with_qscales: bool = True,
    router_bias_space: str = "score",
    decay_lower_bound: float | None = None,
    mtp_shortcut: bool = True,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Builds a minimal valid Mistral 5 ("NemoChonk") checkpoint covering all 4 block types: M-, M-, M, *E, ME."""
    root.mkdir(parents=True, exist_ok=True)
    g = torch.Generator().manual_seed(42)

    dim = 64
    hidden_dim = 128
    head_dim = 32
    n_heads = 4
    n_kv_heads = 1
    vocab_size = 320
    num_experts = 4
    expert_hidden = 64
    latent_dim = 32
    idx_heads = 2
    idx_dim = 32
    n_qk_heads = 2
    n_v_heads = 2
    qk_head_dim = 32
    v_head_dim = 16
    conv_k = 4
    n_hh = 3
    n_streams = 3
    v_dim = 32
    v_inter = 64
    v_layers = 2
    patch_size = 14

    pattern = "M-M-M*EME"
    n_layers = len(pattern)  # 9 sublayers -> 5 blocks: 0:M-, 1:M-, 2:M, 3:*E, 4:ME
    sharing = ",".join("full" if ch == "*" else "off" for ch in pattern)

    params: dict[str, Any] = {
        "dim": dim,
        "n_layers": n_layers,
        "head_dim": head_dim,
        "hidden_dim": hidden_dim,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "rope_theta": 10000.0,
        "norm_eps": 1e-5,
        "vocab_size": vocab_size,
        "tied_embeddings": False,
        "max_position_embeddings": 1048576,
        "nope": "nope",
        "dsa": {
            "topk": 64,
            "n_heads": idx_heads,
            "head_dim": idx_dim,
            "rope_head_dim": 0,
            "match_nope": True,
            "norm_eps": 1e-6,
            "sharing": sharing,
            "fp8_indexer": True,
            "fp8_kv_cache": True,
        },
        "moe": {
            "num_experts": num_experts,
            "num_experts_per_tok": 2,
            "routed_scale": 3.16,
            "expert_hidden_dim": expert_hidden,
            "num_shared_experts": 1,
            "expert_latent_dim": latent_dim,
            "expert_latent_rms_norm": True,
            "shortcut_moe_pos1": True,
            "experts_fake_quant": "mxfp4",
            "renorm_strategy": "NORMALIZED_SIGMOID",
            "use_load_balancing_bias": True,
            "router_bias_space": router_bias_space,
        },
        "vision_encoder": {
            "image_token_id": 10,
            "image_break_token_id": 12,
            "image_end_token_id": 13,
            "intermediate_size": v_inter,
            "num_hidden_layers": v_layers,
            "num_attention_heads": 4,
            "mm_projector_id": "patch_merge",
            "spatial_merge_size": 2,
            "hidden_size": v_dim,
            "num_channels": 3,
            "image_size": 1540,
            "max_image_size": 1540,
            "patch_size": patch_size,
            "rope_theta": 10000.0,
            "add_pre_mm_projector_layer_norm": True,
            "adapter_bias": False,
            "projector_gelu_tanh_approximate": True,
        },
        "mtp": {
            "n_layers": 1,
            "depth": 3,
            "norm_strategy": "megatron",
            "is_moe": True,
            "nope": "nope",
            "shortcut_moe": mtp_shortcut,
            "dsa": {
                "topk": 64,
                "n_heads": idx_heads,
                "head_dim": idx_dim,
                "rope_head_dim": 0,
                "match_nope": True,
                "norm_eps": 1e-6,
                "sharing": None,
                "fp8_indexer": True,
                "fp8_kv_cache": False,
            },
        },
        "hybrid_layer_pattern": pattern,
        "layer_naming_convention": "megatron",
        "ffn_type": "squared_relu",
        "squared_relu_tanh_clamp_scale": 16.0,
        "unemb_logits_in_fp32": True,
        "gdp": {
            "n_qk_heads": n_qk_heads,
            "n_v_heads": n_v_heads,
            "qk_head_dim": qk_head_dim,
            "v_head_dim": v_head_dim,
            "conv_kernel_size": conv_k,
            "output_gate": "mamba2",
            "decay": {"activation": "softplus", "lower_bound": decay_lower_bound},
            "num_householder": n_hh,
        },
        "residual": {
            "wide_residual": {
                "num_residuals": n_streams,
                "wide_embedding": False,
                "write_init_scale": 0.01,
                "retention": {"init": 0.999, "max_forget": 0.1},
            }
        },
        "converted": {"PackMxfp4RoutedExperts": True},
    }
    if with_qscales:
        params["quantization"] = {
            "qscheme_act": "BLOCK",
            "qformat_weight": "fp8_e4m3",
            "qdynamic_act": True,
            "qscheme_weight": "BLOCK",
            "use_ue8m0_for_qscales": True,
            "block_size_out": 1,
            "block_size_in": 32,
            "quantize_kv_a": False,
            "qformat_act": "fp8_e4m3",
            "quantize_attn_projections": True,
            "quantize_indexer_q_projection": True,
        }

    (root / "params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (root / "tekken.json").write_text(json.dumps(_make_tekken_json(vocab_size=vocab_size)), encoding="utf-8")

    tensors: dict[str, torch.Tensor] = {}

    def bf16(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)

    def add_linear(prefix: str, rows: int, cols: int, quantized: bool = False) -> None:
        tensors[f"{prefix}.weight"] = bf16((rows, cols))
        if quantized and with_qscales:
            tensors[f"{prefix}.qscale_weight"] = _make_pow2_qscale(rows, cols, g)

    def add_hc(prefix: str) -> None:
        tensors[f"{prefix}.reader.read_logit"] = bf16((n_streams,))
        tensors[f"{prefix}.writer.write_logit"] = bf16((n_streams,))
        tensors[f"{prefix}.writer.discount.retention_logit"] = bf16((n_streams,))

    def add_gdp(p: str) -> None:
        q_dim = n_qk_heads * qk_head_dim
        k_dim = n_qk_heads * n_hh * qk_head_dim
        v_dim_tot = n_v_heads * v_head_dim
        v_hh_dim = n_v_heads * n_hh * v_head_dim
        tensors[f"{p}.attention_norm.weight"] = bf16((dim,))
        add_hc(f"{p}.attention_connection")
        add_linear(f"{p}.attention.wq", q_dim, dim)
        add_linear(f"{p}.attention.wk", k_dim, dim)
        add_linear(f"{p}.attention.wv", v_hh_dim, dim)
        add_linear(f"{p}.attention.wo", dim, v_dim_tot)
        add_linear(f"{p}.attention.wo_gate", v_dim_tot, dim)
        add_linear(f"{p}.attention.w_decay", n_v_heads, dim)
        add_linear(f"{p}.attention.w_beta", n_v_heads * n_hh, dim)
        tensors[f"{p}.attention.decay.A_log"] = (torch.randn((n_v_heads,), generator=g) * 0.5).to(torch.bfloat16)
        tensors[f"{p}.attention.decay.dt_bias"] = bf16((n_v_heads,))
        tensors[f"{p}.attention.q_conv1d.weight"] = bf16((q_dim, conv_k))
        tensors[f"{p}.attention.k_conv1d.weight"] = bf16((k_dim, conv_k))
        tensors[f"{p}.attention.v_conv1d.weight"] = bf16((v_hh_dim, conv_k))
        tensors[f"{p}.attention.o_norm.weight"] = bf16((v_dim_tot,))

    def add_dsa(p: str, *, with_hc: bool = True) -> None:
        tensors[f"{p}.attention_norm.weight"] = bf16((dim,))
        if with_hc:
            add_hc(f"{p}.attention_connection")
        add_linear(f"{p}.attention.wq", n_heads * head_dim, dim, quantized=True)
        add_linear(f"{p}.attention.wk", n_kv_heads * head_dim, dim, quantized=True)
        add_linear(f"{p}.attention.wv", n_kv_heads * head_dim, dim, quantized=True)
        add_linear(f"{p}.attention.wo", dim, n_heads * head_dim, quantized=True)
        tensors[f"{p}.attention.indexer.q_input_norm.weight"] = bf16((dim,))
        tensors[f"{p}.attention.indexer.q_input_norm.bias"] = bf16((dim,))
        tensors[f"{p}.attention.indexer.k_norm.weight"] = bf16((idx_dim,))
        tensors[f"{p}.attention.indexer.k_norm.bias"] = bf16((idx_dim,))
        add_linear(f"{p}.attention.indexer.wq_b", idx_heads * idx_dim, dim, quantized=True)
        add_linear(f"{p}.attention.indexer.wk", idx_dim, dim)
        add_linear(f"{p}.attention.indexer.weights_proj", idx_heads, dim)

    def add_dense_ffn(p: str) -> None:
        tensors[f"{p}.ffn_norm.weight"] = bf16((dim,))
        add_hc(f"{p}.ffn_connection")
        add_linear(f"{p}.ffn.ffn.w1", hidden_dim, dim, quantized=True)
        add_linear(f"{p}.ffn.ffn.w2", dim, hidden_dim, quantized=True)

    def add_moe(p: str, *, with_hc: bool = True, with_shortcut_norm: bool = True) -> None:
        tensors[f"{p}.ffn_norm.weight"] = bf16((dim,))
        if with_hc:
            add_hc(f"{p}.ffn_connection")
            tensors[f"{p}.shortcut_moe_reader.read_logit"] = bf16((n_streams,))
        if with_shortcut_norm:
            tensors[f"{p}.shortcut_moe_pre_norm.weight"] = bf16((dim,))
        add_linear(f"{p}.gate", num_experts, dim)
        tensors[f"{p}.router_biases"] = torch.randn((num_experts,), generator=g, dtype=torch.float32) * 0.01
        add_linear(f"{p}.routed_expert_down_proj", latent_dim, dim)
        add_linear(f"{p}.routed_expert_up_proj", dim, latent_dim)
        tensors[f"{p}.routed_expert_norm.weight"] = bf16((latent_dim,))
        add_linear(f"{p}.shared_experts.w1", expert_hidden, dim, quantized=True)
        add_linear(f"{p}.shared_experts.w2", dim, expert_hidden, quantized=True)
        for eid in range(num_experts):
            tensors[f"{p}.experts.{eid}.w1.weight"] = torch.randint(0, 256, (expert_hidden, latent_dim // 2), generator=g, dtype=torch.uint8)
            tensors[f"{p}.experts.{eid}.w1.weight_scale"] = torch.randint(115, 130, (expert_hidden, latent_dim // 32), generator=g, dtype=torch.uint8)
            tensors[f"{p}.experts.{eid}.w2.weight"] = torch.randint(0, 256, (latent_dim, expert_hidden // 2), generator=g, dtype=torch.uint8)
            tensors[f"{p}.experts.{eid}.w2.weight_scale"] = torch.randint(115, 130, (latent_dim, expert_hidden // 32), generator=g, dtype=torch.uint8)

    # Global tensors
    tensors["tok_embeddings.weight"] = bf16((vocab_size, dim))
    tensors["norm.weight"] = bf16((dim,))
    tensors["output.weight"] = bf16((vocab_size, dim))
    tensors["wide_residual_readout.read_logit"] = bf16((n_streams,))

    # Sublayers matching Nano's exact layout:
    # 0(M), 1(-), 2(M), 3(-), 4(M), 5(*E), [6 unused], 7(ME), [8 unused]
    add_gdp("layers.0")
    add_dense_ffn("layers.1")
    add_gdp("layers.2")
    add_dense_ffn("layers.3")
    add_gdp("layers.4")
    add_dsa("layers.5")
    add_moe("layers.5")
    add_gdp("layers.7")
    add_moe("layers.7")

    # MTP tensors
    add_linear("mtp_linear", dim, 2 * dim, quantized=True)
    tensors["mtp_norm_e.weight"] = bf16((dim,))
    tensors["mtp_norm_h.weight"] = bf16((dim,))
    tensors["mtp_norm.weight"] = bf16((dim,))
    add_dsa("mtp_layers.0", with_hc=False)
    add_moe("mtp_layers.0", with_hc=False, with_shortcut_norm=mtp_shortcut)

    # Pixtral vision tensors
    tensors["vision_encoder.ln_pre.weight"] = bf16((v_dim,))
    tensors["vision_encoder.patch_conv.weight"] = bf16((v_dim, 3, patch_size, patch_size))
    for i in range(v_layers):
        vp = f"vision_encoder.transformer.layers.{i}"
        tensors[f"{vp}.attention_norm.weight"] = bf16((v_dim,))
        tensors[f"{vp}.attention.wq.weight"] = bf16((v_dim, v_dim))
        tensors[f"{vp}.attention.wk.weight"] = bf16((v_dim, v_dim))
        tensors[f"{vp}.attention.wv.weight"] = bf16((v_dim, v_dim))
        tensors[f"{vp}.attention.wo.weight"] = bf16((v_dim, v_dim))
        tensors[f"{vp}.ffn_norm.weight"] = bf16((v_dim,))
        tensors[f"{vp}.feed_forward.w1.weight"] = bf16((v_inter, v_dim))
        tensors[f"{vp}.feed_forward.w2.weight"] = bf16((v_dim, v_inter))
        tensors[f"{vp}.feed_forward.w3.weight"] = bf16((v_inter, v_dim))
    tensors["patch_merger.merging_layer.weight"] = bf16((v_dim, v_dim * 4))
    tensors["pre_mm_projector_norm.weight"] = bf16((v_dim,))
    tensors["vision_language_adapter.w_in.weight"] = bf16((dim, v_dim))
    tensors["vision_language_adapter.w_out.weight"] = bf16((dim, dim))

    save_file(tensors, root / "consolidated.safetensors")
    return params, tensors


def _read_kv(reader: gguf.GGUFReader, key: str) -> Any:
    f = reader.get_field(key)
    return None if f is None else f.contents()


def _read_tensor(reader: gguf.GGUFReader, name: str) -> tuple[gguf.ReaderTensor, np.ndarray]:
    for t in reader.tensors:
        if t.name == name:
            return t, np.asarray(reader.data[t.data_offset:t.data_offset + t.n_bytes])
    raise KeyError(name)


def test_nano_embedded_mtp_native_mxfp8_and_check(tmp_path: Path) -> None:
    ckpt = tmp_path / "nano"
    params, raw = _build_synthetic_checkpoint(ckpt, with_qscales=True, router_bias_space="score")
    assert nemochonk.is_nemochonk_checkpoint(ckpt)

    out = tmp_path / "nano.gguf"
    model = nemochonk.build("text", ckpt, out, source_repo_url=REPO_URL, mtp="embedded")
    model.write()

    checked = check.check(model, out)
    assert "MXFP4" in checked and "F8_E4M3" in checked and "I8" in checked and "BF16" in checked and "F32" in checked

    reader = gguf.GGUFReader(out)
    assert _read_kv(reader, "general.architecture") == "nemochonk"
    assert _read_kv(reader, "nemochonk.block_count") == 6  # 5 trunk + 1 MTP
    assert _read_kv(reader, "nemochonk.nextn_predict_layers") == 1
    assert _read_kv(reader, "nemochonk.nextn_shared_target_tensors") is None
    assert _read_kv(reader, "nemochonk.attention.head_count_kv") == [0, 0, 0, 1, 0, 1]
    assert _read_kv(reader, "nemochonk.feed_forward_length") == [128, 128, 0, 0, 0, 0]
    assert _read_kv(reader, "nemochonk.expert_feed_forward_length") == [0, 0, 0, 64, 64, 64]
    assert _read_kv(reader, "nemochonk.router_bias_space") == "score"
    assert _read_kv(reader, "nemochonk.ssm.decay_min") is None
    assert _read_kv(reader, "nemochonk.moe_latent_size") == 32
    assert _read_kv(reader, "nemochonk.hyper_connection.count") == 3
    assert _read_kv(reader, "nemochonk.attention.indexer.head_count") == 2
    assert _read_kv(reader, "nemochonk.attention.indexer.key_length") == 32
    assert _read_kv(reader, "nemochonk.attention.indexer.top_k") == 64
    assert _read_kv(reader, "nemochonk.ssm.conv_kernel") == 4
    assert _read_kv(reader, "nemochonk.ssm.group_count") == 2
    assert _read_kv(reader, "nemochonk.ssm.state_size") == 32
    assert _read_kv(reader, "nemochonk.ssm.time_step_rank") == 2
    assert _read_kv(reader, "nemochonk.ssm.inner_size") == 32
    assert _read_kv(reader, "tokenizer.ggml.model") == "gpt2"
    assert _read_kv(reader, "tokenizer.ggml.pre") == "tekken-num3"
    assert len(_read_kv(reader, "tokenizer.ggml.tokens")) == 320
    assert len(_read_kv(reader, "tokenizer.ggml.merges")) >= 44
    assert "[MODEL_SETTINGS]" in _read_kv(reader, "tokenizer.chat_template")

    # Verify operand_recipe emitted for all MXFP8 tensors
    recipe_tensors = _read_kv(reader, "nemochonk.operand_recipe.tensors")
    recipe_ids = _read_kv(reader, "nemochonk.operand_recipe.recipes")
    assert "blk.0.ffn_up.weight" in recipe_tensors
    assert "blk.3.attn_q.weight" in recipe_tensors
    assert "blk.3.indexer.attn_q_b.weight" in recipe_tensors
    assert "blk.5.nextn.eh_proj.weight" in recipe_tensors
    assert set(recipe_ids) == {RECIPE_MXFP8_UE8M0}

    # Verify MXFP8 tensor + scale pair matches official FP8 grid
    wt, wbytes = _read_tensor(reader, "blk.0.ffn_up.weight")
    st, sbytes = _read_tensor(reader, scale_name("blk.0.ffn_up.weight"))
    assert wt.tensor_type == gguf.GGMLQuantizationType.F8_E4M3
    assert st.tensor_type == gguf.GGMLQuantizationType.I8
    exp_codes, exp_scales = nemochonk.quantize_with_qscale(
        "layers.1.ffn.ffn.w1.weight", raw["layers.1.ffn.ffn.w1.weight"], raw["layers.1.ffn.ffn.w1.qscale_weight"]
    )
    assert np.array_equal(wbytes, exp_codes.reshape(-1))
    assert np.array_equal(sbytes, exp_scales.view(np.uint8).reshape(-1))

    # Verify wide residual transforms
    _, hread = _read_tensor(reader, "hc_head_read.weight")
    np.testing.assert_allclose(
        hread.view(np.float32), torch.sigmoid(raw["wide_residual_readout.read_logit"].float()).numpy(), rtol=0, atol=1e-6
    )
    _, awrite = _read_tensor(reader, "blk.0.hc_attn_write.weight")
    np.testing.assert_allclose(
        awrite.view(np.float32),
        (2.0 * torch.sigmoid(raw["layers.0.attention_connection.writer.write_logit"].float())).numpy(),
        rtol=0, atol=1e-6,
    )
    _, amix = _read_tensor(reader, "blk.0.hc_attn_mix.weight")
    expected_mix = torch.diag(
        1.0 - 0.1 * torch.sigmoid(-raw["layers.0.attention_connection.writer.discount.retention_logit"].float())
    ).numpy()
    np.testing.assert_allclose(amix.view(np.float32).reshape(3, 3), expected_mix, rtol=0, atol=1e-6)

    # Verify GDP A_log -> -exp(A_log) and conv1d concat + reorder
    _, ssm_a = _read_tensor(reader, "blk.0.ssm_a.weight")
    np.testing.assert_allclose(ssm_a.view(np.float32), (-torch.exp(raw["layers.0.attention.decay.A_log"].float())).numpy(), rtol=1e-6)

    _, conv = _read_tensor(reader, "blk.0.ssm_conv1d.weight")
    q_c = raw["layers.0.attention.q_conv1d.weight"].float()
    k_c = nemochonk.reorder_gdp_updates(raw["layers.0.attention.k_conv1d.weight"].float(), 2, 3)
    v_c = nemochonk.reorder_gdp_updates(raw["layers.0.attention.v_conv1d.weight"].float(), 2, 3)
    np.testing.assert_array_equal(conv.view(np.float32).reshape(-1, 4), torch.cat((q_c, k_c, v_c), dim=0).numpy())


def test_bf16_trunk_and_4blk_slice_and_mtp_modes(tmp_path: Path) -> None:
    ckpt = tmp_path / "nano"
    _build_synthetic_checkpoint(ckpt, with_qscales=True)

    # 1. --bf16-trunk
    out_bf16 = tmp_path / "nano_bf16.gguf"
    m_bf16 = nemochonk.build("text", ckpt, out_bf16, source_repo_url=REPO_URL, bf16_trunk=True)
    m_bf16.write()
    check.check(m_bf16, out_bf16)
    r_bf16 = gguf.GGUFReader(out_bf16)
    assert _read_kv(r_bf16, "nemochonk.operand_recipe.version") is None
    t_up, _ = _read_tensor(r_bf16, "blk.0.ffn_up.weight")
    assert t_up.tensor_type == gguf.GGMLQuantizationType.BF16

    # 2. 4-block slice (0:M-, 2:M, 3:*E, 4:ME) + embedded MTP -> 5 blocks
    out_slice = tmp_path / "nano_4blk.gguf"
    m_slice = nemochonk.build("text", ckpt, out_slice, source_repo_url=REPO_URL, layers=[0, 2, 3, 4], mtp="embedded")
    m_slice.write()
    check.check(m_slice, out_slice)
    r_slice = gguf.GGUFReader(out_slice)
    assert _read_kv(r_slice, "nemochonk.block_count") == 5
    assert _read_kv(r_slice, "nemochonk.nextn_predict_layers") == 1
    assert _read_kv(r_slice, "nemochonk.attention.head_count_kv") == [0, 0, 1, 0, 1]
    assert _read_kv(r_slice, "nemochonk.feed_forward_length") == [128, 0, 0, 0, 0]
    assert _read_kv(r_slice, "nemochonk.expert_feed_forward_length") == [0, 0, 64, 64, 64]

    # 3. Separate MTP draft GGUF (sharing target token_embd / output)
    out_mtp = tmp_path / "nano_mtp.gguf"
    m_mtp = nemochonk.build("text", ckpt, out_mtp, source_repo_url=REPO_URL, mtp="separate")
    m_mtp.write()
    check.check(m_mtp, out_mtp)
    r_mtp = gguf.GGUFReader(out_mtp)
    assert _read_kv(r_mtp, "nemochonk.block_count") == 6
    assert _read_kv(r_mtp, "nemochonk.nextn_predict_layers") == 1
    assert _read_kv(r_mtp, "nemochonk.nextn_shared_target_tensors") is True
    mtp_names = {t.name for t in r_mtp.tensors}
    assert "token_embd.weight" not in mtp_names and "output.weight" not in mtp_names
    assert all(n.startswith("blk.5.") for n in mtp_names)
    assert "blk.5.nextn.eh_proj.weight" in mtp_names and "blk.5.nextn.eh_proj.scale" in mtp_names

    # 4. --mtp none
    out_nomtp = tmp_path / "nano_nomtp.gguf"
    m_nomtp = nemochonk.build("text", ckpt, out_nomtp, source_repo_url=REPO_URL, mtp="none")
    m_nomtp.write()
    check.check(m_nomtp, out_nomtp)
    r_nomtp = gguf.GGUFReader(out_nomtp)
    assert _read_kv(r_nomtp, "nemochonk.block_count") == 5
    assert _read_kv(r_nomtp, "nemochonk.nextn_predict_layers") is None


def test_flash_pure_bf16_and_pixtral_vision(tmp_path: Path) -> None:
    ckpt = tmp_path / "flash"
    _, raw = _build_synthetic_checkpoint(
        ckpt,
        with_qscales=False,
        router_bias_space="logit",
        decay_lower_bound=-20.0,
        mtp_shortcut=False,
    )

    out_text = tmp_path / "flash.gguf"
    m_text = nemochonk.build("text", ckpt, out_text, source_repo_url=REPO_URL, mtp="embedded")
    m_text.write()
    check.check(m_text, out_text)
    r_text = gguf.GGUFReader(out_text)
    assert _read_kv(r_text, "nemochonk.router_bias_space") == "logit"
    assert _read_kv(r_text, "nemochonk.ssm.decay_min") == pytest.approx(-20.0)
    assert _read_kv(r_text, "nemochonk.operand_recipe.version") is None
    assert "blk.5.ffn_pre_exp_norm.weight" not in {t.name for t in r_text.tensors}

    # Vision mmproj
    out_mm = tmp_path / "mmproj.gguf"
    m_vis = nemochonk.build("vision", ckpt, out_mm, source_repo_url=REPO_URL)
    m_vis.write()
    check.check(m_vis, out_mm)
    r_vis = gguf.GGUFReader(out_mm)
    assert _read_kv(r_vis, "general.architecture") == "clip"
    assert _read_kv(r_vis, "general.type") == "mmproj"
    assert _read_kv(r_vis, "clip.projector_type") == "pixtral"
    assert _read_kv(r_vis, "clip.vision.image_resize_algo") == "bicubic_f32"
    assert _read_kv(r_vis, "clip.vision.preproc_image_size") == 1540
    assert _read_kv(r_vis, "clip.vision.spatial_merge_size") == 2
    assert _read_kv(r_vis, "clip.vision.block_count") == 2
    assert _read_kv(r_vis, "clip.use_silu") is True
    assert _read_kv(r_vis, "clip.rope.freq_base") == pytest.approx(10000.0)
    _, img_break = _read_tensor(r_vis, "v.token_embd.img_break")
    _, img_end = _read_tensor(r_vis, "v.token_embd.img_end")
    assert np.array_equal(img_break, raw["tok_embeddings.weight"][12].contiguous().view(torch.uint8).numpy())
    assert np.array_equal(img_end, raw["tok_embeddings.weight"][13].contiguous().view(torch.uint8).numpy())


def test_cli_and_sharded_output(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    from magnitude_conversion.__main__ import main

    ckpt = tmp_path / "nano"
    _build_synthetic_checkpoint(ckpt, with_qscales=True)

    # Sharded text conversion + check
    shard_out = tmp_path / "sharded" / "nano.gguf"
    shard_out.parent.mkdir()
    m_sharded = nemochonk.build("text", ckpt, shard_out, source_repo_url=REPO_URL, split_max_size=500_000)
    m_sharded.write()
    first_shard = shard_out.parent / "nano-00001-of-00002.gguf"
    assert first_shard.is_file() or shard_out.is_file()
    target_check = first_shard if first_shard.is_file() else shard_out
    check.check(m_sharded, target_check)

    # CLI convert + check for --slice-blocks, --mtp separate, and --mmproj
    slice_out = tmp_path / "cli_4blk.gguf"
    for cmd in ("convert", "check"):
        monkeypatch.setattr(sys, "argv", [
            "magnitude-conversion", cmd, str(ckpt), str(slice_out),
            "--slice-blocks", "0,2,3,4",
            "--source-repo", "mistralai/NemoChonk-Test",
            "--source-revision", "0000000",
        ])
        main()

    mm_out = tmp_path / "cli_mmproj.gguf"
    for cmd in ("convert", "check"):
        monkeypatch.setattr(sys, "argv", [
            "magnitude-conversion", cmd, str(ckpt), str(mm_out),
            "--mmproj",
            "--source-repo", "mistralai/NemoChonk-Test",
            "--source-revision", "0000000",
        ])
        main()


def test_ue8m0_zero_exponent_is_2_neg_127_and_rejects_bad_qblock_or_missing_img_break(
    tmp_path: Path,
) -> None:
    # OCP UE8M0 code 0 encodes 2^-127 (0x00400000), not +0.0 (which would divide by zero).
    qscale_u8 = torch.tensor([[0, 127]], dtype=torch.uint8)
    scales_i8, scale_f32 = nemochonk.qscale_to_ue8m0("zero_exp", qscale_u8)
    assert scales_i8.view(np.uint8).tolist() == [[0, 127]]
    assert float(scale_f32[0, 0].item()) == pytest.approx(2.0**-127, rel=0.0, abs=0.0)
    assert float(scale_f32[0, 1].item()) == 1.0

    # Quantize a known vector under scale 2^-127 (block 0) and 1.0 (block 1) without NaN/Inf.
    weight = torch.zeros((1, 64), dtype=torch.bfloat16)
    weight[0, 0] = torch.tensor(1.5 * (2.0**-127), dtype=torch.float32)  # subnormal -> 0 in bf16
    weight[0, 32] = 3.0
    codes_u8, out_scales = nemochonk.quantize_with_qscale("zero_exp", weight, qscale_u8, block_size_in=32)
    assert np.all(np.isfinite(torch.from_numpy(codes_u8).view(torch.float8_e4m3fn).float().numpy()))
    assert out_scales.view(np.uint8).tolist() == [[0, 127]]

    # Non-32 block_size_in must fail fast rather than emitting a bogus b32 operand recipe.
    ckpt_bad_q = tmp_path / "bad_qblock"
    _build_synthetic_checkpoint(ckpt_bad_q, with_qscales=True)
    params_path = ckpt_bad_q / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    params["quantization"]["block_size_in"] = 64
    params_path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ValueError, match="unsupported quantization config"):
        nemochonk.build("text", ckpt_bad_q, tmp_path / "bad_q.gguf", source_repo_url=REPO_URL)

    # Missing image_break_token_id must fail fast rather than silently omitting v.token_embd.img_break.
    ckpt_no_break = tmp_path / "no_img_break"
    _build_synthetic_checkpoint(ckpt_no_break, with_qscales=False)
    params_path = ckpt_no_break / "params.json"
    params = json.loads(params_path.read_text(encoding="utf-8"))
    del params["vision_encoder"]["image_break_token_id"]
    params_path.write_text(json.dumps(params), encoding="utf-8")
    with pytest.raises(ValueError, match="image_break_token_id"):
        nemochonk.build("vision", ckpt_no_break, tmp_path / "no_break.gguf", source_repo_url=REPO_URL)
