"""Mistral 5 ("NemoChonk" — Nano 95B & Flash) native checkpoints -> Magnitude GGUFs.

Converts Mistral native checkpoints (`params.json` + `tekken.json` + `consolidated*.safetensors`)
directly to GGUF (`general.architecture = "nemochonk"` for text/MTP, `"clip"` with
`clip.projector_type = "pixtral"` for vision `mmproj`), 100% compatible with upstream llama.cpp's
`nemochonk` tensor/metadata schema while keeping weights at their native quantized precision:

- Nano BF16 weights paired with power-of-two `qscale_weight` (`fp8_e4m3`, `[1, 32]` UE8M0) are
  stored natively as `F8_E4M3` (`round_to_e4m3(clamp(bf16 / scale, -448, 448))`) plus companion
  `<stem>.scale` (`I8` UE8M0 exponent bytes), matching Magnitude's `mxfp8g32` format with zero
  fidelity loss vs the official FP8 grid (or `--bf16-trunk` to emit the FP8-rounded BF16 values).
- Flash pure-BF16 trunk weights (no `qscale_weight`) are kept verbatim in BF16.
- Routed MoE experts (`experts.{eid}.w1.{weight,weight_scale}`, `w2.{weight,weight_scale}`) are
  repacked bit-exact into stacked `[E, out, in]` ggml `MXFP4` (`block_mxfp4`) with zero
  dequantization.
- Wide residual logits (`read_logit`, `write_logit`, `retention_logit`), GDP `A_log` / `dt_bias` /
  `{q,k,v}_conv1d`, and GDP update-reordered projections (`wk`, `wv`, `w_beta`, `k_conv1d`,
  `v_conv1d`) are transformed exactly per upstream `nemochonk.py`.
- Supports `--mtp embedded` (default: appends MTP block as `blk.{n_trunk}.*` with
  `nemochonk.nextn_predict_layers = 1`), `--mtp separate` / `--part mtp` (standalone draft GGUF
  sharing `token_embd`/`output`), and `--mtp none`.
- Supports `--part vision` / `--mmproj` (Pixtral `mmproj.gguf` with `bicubic_f32`,
  `preproc_image_size`, `spatial_merge_size`, and `[IMG_BREAK]` / `[IMG_END]` framing embeddings).
- Supports `--layers` / `--slice-blocks` (e.g. `0,2,3,4`) to extract a real-weight multi-block
  golden slice covering all block types (`M-`, `M`, `*E`, `ME`).
"""

from __future__ import annotations

import base64
import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from conversion.base import gguf
from safetensors import safe_open

from .ergo import repack_mxfp4_rows
from .exact import negative_exp_f32
from .inkling2 import _RAW_DTYPE, _SAFETENSORS_DTYPE, TensorRef, _WriterBase, _raw_bytes
from .native import (
    MAX_UE8M0,
    RECIPE_MXFP8_UE8M0,
    OperandRecipes,
    add_file_metadata,
    check_ue8m0,
    scale_name,
    streamed,
)

logger = logging.getLogger(__name__)

PARTS = ("text", "mtp", "vision")
MTP_MODES = ("embedded", "separate", "none")
T = gguf.GGMLQuantizationType

_FP8_E4M3_MAX = 448.0
_MISTRAL_COMMON_DATASET_MEAN = (0.48145466, 0.4578275, 0.40821073)
_MISTRAL_COMMON_DATASET_STD = (0.26862954, 0.26130258, 0.27577711)
CHAT_TEMPLATE = (Path(__file__).parent / "nemochonk.jinja").read_text(encoding="utf-8")

# Sublayer suffix -> GGUF block suffix (excluding conv1d trio and MXFP4 experts handled directly)
_BLOCK_TENSOR_MAP: dict[str, str] = {
    "attention_norm.weight": "attn_norm.weight",
    "attention_connection.reader.read_logit": "hc_attn_read.weight",
    "attention_connection.writer.write_logit": "hc_attn_write.weight",
    "attention_connection.writer.discount.retention_logit": "hc_attn_mix.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "ffn_connection.reader.read_logit": "hc_ffn_read.weight",
    "ffn_connection.writer.write_logit": "hc_ffn_write.weight",
    "ffn_connection.writer.discount.retention_logit": "hc_ffn_mix.weight",
    "shortcut_moe_reader.read_logit": "hc_moe_read.weight",
    "shortcut_moe_pre_norm.weight": "ffn_pre_exp_norm.weight",
    # Attention / GDP projections
    "attention.wq.weight": "attn_q.weight",
    "attention.wk.weight": "attn_k.weight",
    "attention.wv.weight": "attn_v.weight",
    "attention.wo.weight": "attn_output.weight",
    "attention.wo_gate.weight": "attn_gate.weight",
    "attention.w_decay.weight": "ssm_alpha.weight",
    "attention.w_beta.weight": "ssm_beta.weight",
    "attention.decay.A_log": "ssm_a.weight",
    "attention.decay.dt_bias": "ssm_dt.bias",
    "attention.o_norm.weight": "ssm_norm.weight",
    # DSA lightning indexer
    "attention.indexer.wq_b.weight": "indexer.attn_q_b.weight",
    "attention.indexer.wk.weight": "indexer.attn_k.weight",
    "attention.indexer.weights_proj.weight": "indexer.proj.weight",
    "attention.indexer.k_norm.weight": "indexer.k_norm.weight",
    "attention.indexer.k_norm.bias": "indexer.k_norm.bias",
    "attention.indexer.q_input_norm.weight": "indexer.q_norm.weight",
    "attention.indexer.q_input_norm.bias": "indexer.q_norm.bias",
    # Dense FFN
    "ffn.ffn.w1.weight": "ffn_up.weight",
    "ffn.ffn.w2.weight": "ffn_down.weight",
    # MoE non-expert tensors
    "gate.weight": "ffn_gate_inp.weight",
    "router_biases": "exp_probs_b.bias",
    "shared_experts.w1.weight": "ffn_up_shexp.weight",
    "shared_experts.w2.weight": "ffn_down_shexp.weight",
    "routed_expert_down_proj.weight": "ffn_latent_down.weight",
    "routed_expert_up_proj.weight": "ffn_latent_up.weight",
    "routed_expert_norm.weight": "ffn_routed_norm.weight",
}

_GLOBAL_TENSOR_MAP: dict[str, str] = {
    "tok_embeddings.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "output.weight": "output.weight",
    "wide_residual_readout.read_logit": "hc_head_read.weight",
}

_MTP_HEAD_MAP: dict[str, str] = {
    "mtp_linear.weight": "nextn.eh_proj.weight",
    "mtp_norm_e.weight": "nextn.enorm.weight",
    "mtp_norm_h.weight": "nextn.hnorm.weight",
    "mtp_norm.weight": "nextn.shared_head_norm.weight",
}

_VISION_GLOBAL_MAP: dict[str, str] = {
    "vision_encoder.ln_pre.weight": "v.pre_ln.weight",
    "vision_encoder.patch_conv.weight": "v.patch_embd.weight",
    "patch_merger.merging_layer.weight": "mm.patch_merger.weight",
    "pre_mm_projector_norm.weight": "mm.input_norm.weight",
    "vision_language_adapter.w_in.weight": "mm.1.weight",
    "vision_language_adapter.w_in.bias": "mm.1.bias",
    "vision_language_adapter.w_out.weight": "mm.2.weight",
    "vision_language_adapter.w_out.bias": "mm.2.bias",
}

_VISION_LAYER_MAP: dict[str, str] = {
    "attention.wq.weight": "attn_q.weight",
    "attention.wk.weight": "attn_k.weight",
    "attention.wv.weight": "attn_v.weight",
    "attention.wo.weight": "attn_out.weight",
    "attention_norm.weight": "ln1.weight",
    "feed_forward.w1.weight": "ffn_gate.weight",
    "feed_forward.w2.weight": "ffn_down.weight",
    "feed_forward.w3.weight": "ffn_up.weight",
    "ffn_norm.weight": "ln2.weight",
}

_GDP_REORDER_SUFFIXES = (
    "attention.wk.weight",
    "attention.wv.weight",
    "attention.w_beta.weight",
)


def is_nemochonk_checkpoint(dir_model: Path) -> bool:
    """Returns True if `dir_model` is a Mistral 5 ("NemoChonk") checkpoint."""
    params_path = dir_model / "params.json"
    if params_path.is_file():
        params = json.loads(params_path.read_text(encoding="utf-8"))
        return params.get("gdp") is not None and bool(params.get("hybrid_layer_pattern"))
    return False


def load_params(dir_model: Path) -> dict[str, Any]:
    params_path = dir_model / "params.json"
    if not params_path.is_file():
        raise FileNotFoundError(f"NemoChonk checkpoint requires {params_path}")
    return json.loads(params_path.read_text(encoding="utf-8"))


def parse_blocks(pattern: str, n_layers: int) -> tuple[list[str], list[int]]:
    """Splits `hybrid_layer_pattern` into blocks (`[M*][-E]?`) and maps each sublayer id to its block id."""
    if len(pattern) != n_layers:
        raise ValueError(f"NemoChonk: hybrid_layer_pattern length {len(pattern)} != n_layers {n_layers}")
    blocks = re.findall(r"[M*][-E]?", pattern)
    if "".join(blocks) != pattern:
        raise ValueError(f"NemoChonk: invalid hybrid_layer_pattern {pattern!r}")
    sublayer_to_block = [bid for bid, block in enumerate(blocks) for _ in block]
    return blocks, sublayer_to_block


def index_safetensors(dir_model: Path) -> dict[str, TensorRef]:
    """Indexes Mistral consolidated safetensors in `dir_model` without reading tensor payloads."""
    files: list[Path] = []
    for index_name in ("consolidated.safetensors.index.json", "model.safetensors.index.json"):
        index_path = dir_model / index_name
        if index_path.is_file():
            weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
            files = [dir_model / fn for fn in dict.fromkeys(weight_map.values())]
            break
    if not files:
        for single_name in ("consolidated.safetensors", "model.safetensors"):
            single = dir_model / single_name
            if single.is_file():
                files = [single]
                break
    if not files:
        files = sorted(dir_model.glob("*.safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors files found in {dir_model}")

    refs: dict[str, TensorRef] = {}
    for path in files:
        with safe_open(path, framework="pt") as f:
            for name in f.keys():
                sl = f.get_slice(name)
                dtype_str = sl.get_dtype()
                if dtype_str not in _SAFETENSORS_DTYPE:
                    raise ValueError(f"{path.name}: {name}: unsupported safetensors dtype {dtype_str!r}")
                refs[name] = TensorRef(path, name, tuple(sl.get_shape()), _SAFETENSORS_DTYPE[dtype_str])
    return refs


def reorder_gdp_updates(tensor: torch.Tensor, n_qk_heads: int, num_householder: int) -> torch.Tensor:
    """Reorders GDP projection/conv rows from checkpoint head-outer `[H, P, D, ...]` to GGUF update-outer `[P, H, D, ...]`."""
    return (
        tensor.reshape(n_qk_heads, num_householder, -1, tensor.shape[1])
        .transpose(0, 1)
        .reshape_as(tensor)
        .contiguous()
    )


def qscale_to_ue8m0(name: str, qscale: torch.Tensor) -> tuple[np.ndarray, torch.Tensor]:
    """Converts a power-of-two FP32 (or uint8 UE8M0) `qscale_weight` tensor to `(scales_i8, scale_f32)`.

    Validates that every FP32 scale is a positive normal power of two with biased exponent `<= MAX_UE8M0`
    so every E4M3 product stays exact in F32.
    """
    if qscale.dtype == torch.uint8:
        exp_u8 = np.ascontiguousarray(qscale.contiguous().numpy())
        check_ue8m0(name, exp_u8)
        exp_i32 = qscale.to(torch.int32)
        # OCP UE8M0 code 0 encodes 2^-127 (IEEE 754 subnormal 0x00400000), not +0.0.
        bits = torch.where(exp_i32 == 0, torch.full_like(exp_i32, 0x00400000), exp_i32 << 23)
        scale_f32 = bits.view(torch.float32)
        return exp_u8.view(np.int8), scale_f32

    scale_f32 = qscale.float().contiguous()
    bits = scale_f32.view(torch.int32)
    if not bool(torch.all((bits & 0x807FFFFF) == 0).item()):
        raise ValueError(f"{name}: qscale_weight contains non-power-of-two or non-positive values")
    exp = (bits >> 23) & 0xFF
    if not bool(torch.all((exp >= 1) & (exp <= MAX_UE8M0)).item()):
        raise ValueError(
            f"{name}: qscale_weight exponent range [{int(exp.min())}, {int(exp.max())}] outside [1, {MAX_UE8M0}]"
        )
    exp_u8 = np.ascontiguousarray(exp.to(torch.uint8).numpy())
    return exp_u8.view(np.int8), scale_f32


def quantize_with_qscale(
    name: str, weight: torch.Tensor, qscale: torch.Tensor, block_size_in: int = 32
) -> tuple[np.ndarray, np.ndarray]:
    """Quantizes a BF16 weight using its official power-of-two `qscale_weight` (`[rows, cols // block_size_in]`).

    Returns `(codes_u8, scales_i8)` where `codes_u8` holds `float8_e4m3fn` bytes `[rows, cols]` and
    `scales_i8` holds UE8M0 `int8` exponent bytes `[rows, cols // block_size_in]`.
    """
    if weight.ndim != 2 or qscale.ndim != 2:
        raise ValueError(f"{name}: expected 2D weight & qscale, got {tuple(weight.shape)} & {tuple(qscale.shape)}")
    rows, cols = weight.shape
    if cols % block_size_in != 0 or tuple(qscale.shape) != (rows, cols // block_size_in):
        raise ValueError(
            f"{name}: qscale shape {tuple(qscale.shape)} does not match weight {tuple(weight.shape)} "
            f"with block_size_in={block_size_in}"
        )
    scales_i8, scale_f32 = qscale_to_ue8m0(name, qscale)
    scaled = (weight.float().reshape(rows, cols // block_size_in, block_size_in) / scale_f32.unsqueeze(-1))
    codes = scaled.clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX).to(torch.float8_e4m3fn).reshape(rows, cols).contiguous()
    return np.ascontiguousarray(codes.view(torch.uint8).numpy()), scales_i8


def fp8_round_bf16(name: str, weight: torch.Tensor, qscale: torch.Tensor, block_size_in: int = 32) -> torch.Tensor:
    """Rounds a BF16 weight onto its official FP8 E4M3 `qscale_weight` grid and returns BF16 values."""
    codes_u8, _ = quantize_with_qscale(name, weight, qscale, block_size_in=block_size_in)
    _, scale_f32 = qscale_to_ue8m0(name, qscale)
    rows, cols = weight.shape
    codes = torch.from_numpy(codes_u8).view(torch.float8_e4m3fn)
    deq = codes.float().reshape(rows, cols // block_size_in, block_size_in) * scale_f32.unsqueeze(-1)
    return deq.reshape(rows, cols).to(torch.bfloat16).contiguous()


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 / Tekken byte-to-unicode table (identical to HuggingFace & llama.cpp `bytes_to_unicode`)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def write_tekken_vocab(writer: gguf.GGUFWriter, dir_model: Path, hp: dict[str, Any]) -> None:
    """Writes Tekken v15 (`tekken.json`) tokenizer metadata and `mistralai-NemoChonk.jinja` chat template."""
    tekken_path = dir_model / "tekken.json"
    if not tekken_path.is_file():
        raise FileNotFoundError(f"NemoChonk text conversion requires {tekken_path}")
    data = json.loads(tekken_path.read_text(encoding="utf-8"))
    cfg = data["config"]
    special_tokens = sorted(data["special_tokens"], key=lambda e: int(e["rank"]))
    vocab_entries = sorted(data["vocab"], key=lambda e: int(e["rank"]))

    num_special = int(cfg.get("default_num_special_tokens", len(special_tokens)))
    vocab_size = int(hp.get("vocab_size", cfg.get("default_vocab_size", num_special + len(vocab_entries))))
    n_regular = vocab_size - num_special
    if len(special_tokens) < num_special:
        raise ValueError(f"tekken.json: only {len(special_tokens)} special tokens, expected {num_special}")
    if len(vocab_entries) < n_regular:
        raise ValueError(f"tekken.json: only {len(vocab_entries)} vocab entries, need {n_regular}")

    byte_encoder = _bytes_to_unicode()
    tokens: list[bytes] = []
    scores: list[float] = [0.0] * vocab_size
    toktypes: list[int] = []

    special_id_by_str: dict[str, int] = {}
    for expected_rank, entry in enumerate(special_tokens[:num_special]):
        rank = int(entry["rank"])
        if rank != expected_rank:
            raise ValueError(f"tekken.json: non-contiguous special token rank {rank} at index {expected_rank}")
        tok_str = str(entry["token_str"])
        special_id_by_str[tok_str] = rank
        tokens.append(tok_str.encode("utf-8"))
        toktypes.append(int(gguf.TokenType.CONTROL))

    token_bytes_list: list[bytes] = []
    mergeable_ranks: dict[bytes, int] = {}
    bpe_str_by_rank: list[str] = []
    for expected_rank, entry in enumerate(vocab_entries[:n_regular]):
        rank = int(entry["rank"])
        if rank != expected_rank:
            raise ValueError(f"tekken.json: non-contiguous vocab rank {rank} at index {expected_rank}")
        raw = base64.b64decode(entry["token_bytes"])
        bpe_str = "".join(byte_encoder[b] for b in raw)
        token_bytes_list.append(raw)
        mergeable_ranks[raw] = rank
        bpe_str_by_rank.append(bpe_str)
        tokens.append(bpe_str.encode("utf-8"))
        toktypes.append(int(gguf.TokenType.NORMAL))

    # Reconstruct BPE merges in exact MistralVocab / HuggingFace Tekken order
    merges: list[str] = []
    for rank in range(256, n_regular):
        merged = token_bytes_list[rank]
        local: list[tuple[int, int]] = []
        for split in range(1, len(merged)):
            left_rank = mergeable_ranks.get(merged[:split])
            if left_rank is None:
                continue
            right_rank = mergeable_ranks.get(merged[split:])
            if right_rank is None:
                continue
            local.append((left_rank, right_rank))
        if not local:
            raise ValueError(f"tekken.json: no valid BPE split for vocab rank {rank} ({merged!r})")
        local.sort()
        for left_rank, right_rank in local:
            merges.append(f"{bpe_str_by_rank[left_rank]} {bpe_str_by_rank[right_rank]}")

    pattern = str(cfg.get("pattern", ""))
    pre = "tekken-num3" if r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))" in pattern else "tekken"

    unk_id = special_id_by_str.get("<unk>", 0)
    bos_id = special_id_by_str.get("<s>", 1)
    eos_id = special_id_by_str.get("</s>", 2)
    pad_id = special_id_by_str.get("<pad>", eos_id)

    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre(pre)
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(toktypes)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(bos_id)
    writer.add_eos_token_id(eos_id)
    writer.add_unk_token_id(unk_id)
    writer.add_pad_token_id(pad_id)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)

    local_template = dir_model / "chat_template.jinja"
    template = local_template.read_text(encoding="utf-8") if local_template.is_file() else CHAT_TEMPLATE
    writer.add_chat_template(template)


@dataclass(frozen=True)
class _Mxfp4ExpertSpec:
    gguf_name: str
    shape: tuple[int, int, int]  # (num_experts, out_features, in_features)
    experts: tuple[tuple[TensorRef, TensorRef], ...]  # (weight, weight_scale) per expert


@dataclass(frozen=True)
class _Conv1dSpec:
    gguf_name: str
    shape: tuple[int, int]  # (channels, kernel_size)
    q: TensorRef
    k: TensorRef
    v: TensorRef


@dataclass(frozen=True)
class _WeightSpec:
    source_name: str
    gguf_name: str
    ref: TensorRef
    qscale: TensorRef | None
    kind: str  # "raw" | "read_logit" | "write_logit" | "retention_logit" | "a_log" | "f32"
    reorder_gdp: bool = False


class NemoChonkText(_WriterBase):
    """Mistral 5 ("NemoChonk") text / MTP GGUF converter (Nano MXFP8+MXFP4, Flash BF16+MXFP4, or sliced)."""

    def __init__(
        self,
        dir_model: Path,
        fname_out: Path,
        *,
        source_repo_url: str,
        layers: list[int] | None = None,
        mtp: str = "embedded",
        bf16_trunk: bool = False,
        split_max_size: int = 0,
        shards: frozenset[int] | None = None,
    ):
        if mtp not in MTP_MODES:
            raise ValueError(f"NemoChonk: mtp must be one of {MTP_MODES}, got {mtp!r}")
        super().__init__(
            dir_model,
            fname_out,
            "nemochonk",
            source_repo_url=source_repo_url,
            split_max_size=split_max_size,
            shards=shards,
        )
        self.hparams = load_params(dir_model)
        hp = self.hparams
        self.mtp_mode = mtp
        self.bf16_trunk = bf16_trunk

        if hp["gdp"]["num_householder"] != 3 or float(hp["squared_relu_tanh_clamp_scale"]) != 16.0:
            raise ValueError("NemoChonk: unsupported num_householder or squared_relu_tanh_clamp_scale")
        strategy = hp["moe"]["renorm_strategy"]
        if strategy not in ("SIGMOID", "NORMALIZED_SIGMOID"):
            raise ValueError(f"NemoChonk: unsupported renorm_strategy {strategy!r}")

        all_blocks, self.sublayer_to_block = parse_blocks(hp["hybrid_layer_pattern"], int(hp["n_layers"]))
        self.total_trunk_blocks = len(all_blocks)

        if layers is None:
            self.kept_blocks = list(range(self.total_trunk_blocks))
        else:
            if (
                not layers
                or sorted(set(layers)) != layers
                or layers[0] < 0
                or layers[-1] >= self.total_trunk_blocks
            ):
                raise ValueError(
                    f"NemoChonk: slice blocks must be distinct, ascending, and below {self.total_trunk_blocks}: {layers}"
                )
            self.kept_blocks = list(layers)
        self.block_remap: dict[int, int] = {orig: new for new, orig in enumerate(self.kept_blocks)}

        self.blocks: list[str] = [all_blocks[b] for b in self.kept_blocks]
        self.n_trunk = len(self.blocks)
        self.has_mtp = mtp in ("embedded", "separate")
        if self.has_mtp:
            mtp_cfg = hp.get("mtp")
            if not isinstance(mtp_cfg, dict) or mtp_cfg.get("n_layers") != 1 or not mtp_cfg.get("is_moe"):
                raise ValueError("NemoChonk: MTP requested but params.json lacks single-layer MoE mtp config")
            self.blocks.append("*E")
        self.block_count = len(self.blocks)

        self.num_experts = int(hp["moe"]["num_experts"])
        self.n_qk_heads = int(hp["gdp"]["n_qk_heads"])
        self.num_householder = int(hp["gdp"]["num_householder"])
        self.max_forget = float(hp["residual"]["wide_residual"]["retention"]["max_forget"])
        qcfg = hp.get("quantization") or {}
        self.qblock_in = int(qcfg.get("block_size_in", 32))
        if qcfg:
            if (
                qcfg.get("qformat_weight") != "fp8_e4m3"
                or int(qcfg.get("block_size_out", 1)) != 1
                or self.qblock_in != 32
            ):
                raise ValueError(f"NemoChonk: unsupported quantization config {qcfg!r}")
        self.dynamic_mxfp8_act = bool(
            qcfg
            and qcfg.get("qdynamic_act")
            and qcfg.get("qformat_act") == "fp8_e4m3"
            and qcfg.get("qscheme_act") == "BLOCK"
        )

        self.weight_specs: list[_WeightSpec] = []
        self.conv_specs: list[_Conv1dSpec] = []
        self.mxfp4_specs: list[_Mxfp4ExpertSpec] = []
        self._operand_recipes = OperandRecipes()

        self._index_and_classify()

    @property
    def operand_recipes(self) -> list[tuple[str, str]]:
        return self._operand_recipes.entries

    def record_operand_recipe(self, gguf_name: str, recipe: str) -> None:
        self._operand_recipes.record(gguf_name, recipe)

    def write_operand_recipes(self, writer: gguf.GGUFWriter, arch: str) -> None:
        self._operand_recipes.write(writer, arch)

    @property
    def file_type(self) -> gguf.LlamaFileType:
        if self.mxfp4_specs:
            return gguf.LlamaFileType.MOSTLY_MXFP4_MOE
        return gguf.LlamaFileType.MOSTLY_BF16

    def _classify_kind(self, rest: str) -> str:
        if rest.endswith(".read_logit") or rest == "wide_residual_readout.read_logit":
            return "read_logit"
        if rest.endswith(".write_logit"):
            return "write_logit"
        if rest.endswith(".retention_logit"):
            return "retention_logit"
        if rest == "attention.decay.A_log":
            return "a_log"
        if rest in ("attention.decay.dt_bias", "router_biases"):
            return "f32"
        return "raw"

    def _index_and_classify(self) -> None:
        raw_refs = index_safetensors(self.dir_model)

        # Group tensors by (target_bid, rest), where target_bid is None for global tensors.
        grouped: dict[int | None, dict[str, tuple[str, TensorRef]]] = {}
        qscales: dict[tuple[int | None, str], TensorRef] = {}

        for raw_name, ref in raw_refs.items():
            # Skip vision tensors and trainer fake quantizers
            if raw_name.startswith((
                "vision_encoder.",
                "patch_merger.",
                "pre_mm_projector_norm.",
                "vision_language_adapter.",
            )) or ".image_tokens_fake_quantizer" in raw_name:
                continue

            if raw_name.startswith("mtp_"):
                if not self.has_mtp:
                    continue
                if raw_name.startswith("mtp_layers.0."):
                    bid: int | None = self.n_trunk
                    rest = raw_name.removeprefix("mtp_layers.0.")
                else:
                    bid = self.n_trunk
                    rest = raw_name
            elif raw_name.startswith("layers."):
                if self.mtp_mode == "separate":
                    continue
                _, sub_s, rest = raw_name.split(".", 2)
                orig_block = self.sublayer_to_block[int(sub_s)]
                if orig_block not in self.block_remap:
                    continue
                bid = self.block_remap[orig_block]
            else:
                if self.mtp_mode == "separate":
                    continue
                bid = None
                rest = raw_name

            if rest.endswith(".qscale_weight"):
                weight_rest = rest.removesuffix("qscale_weight") + "weight"
                qscales[(bid, weight_rest)] = ref
                continue

            bucket = grouped.setdefault(bid, {})
            if rest in bucket:
                raise ValueError(f"NemoChonk: duplicate tensor {rest!r} in block {bid} ({raw_name} vs {bucket[rest][0]})")
            bucket[rest] = (raw_name, ref)

        # Validate every qscale matched a weight
        for (bid, weight_rest), qref in qscales.items():
            if bid not in grouped or weight_rest not in grouped[bid]:
                raise ValueError(f"NemoChonk: orphan qscale_weight for block={bid} {weight_rest!r} ({qref.source_name})")

        # Global tensors first (when not separate MTP)
        if None in grouped:
            for rest, (raw_name, ref) in sorted(grouped[None].items()):
                if rest not in _GLOBAL_TENSOR_MAP:
                    raise ValueError(f"NemoChonk: unrecognized global tensor {raw_name!r}")
                gguf_name = _GLOBAL_TENSOR_MAP[rest]
                qref = qscales.get((None, rest))
                kind = self._classify_kind(rest)
                self._add_weight_spec(raw_name, gguf_name, ref, qref, kind, reorder_gdp=False)

        # Per-block tensors in block order
        start_bid = self.n_trunk if self.mtp_mode == "separate" else 0
        for bid in range(start_bid, self.block_count):
            block_type = self.blocks[bid]
            bucket = grouped.get(bid, {})
            is_mtp_block = self.has_mtp and bid == self.n_trunk

            # 1. GDP conv1d concatenation
            if "M" in block_type:
                q_src, q_ref = bucket.pop("attention.q_conv1d.weight")
                k_src, k_ref = bucket.pop("attention.k_conv1d.weight")
                v_src, v_ref = bucket.pop("attention.v_conv1d.weight")
                if len(q_ref.shape) != 2 or len(k_ref.shape) != 2 or len(v_ref.shape) != 2:
                    raise ValueError(f"NemoChonk: block {bid} conv1d tensors must be 2D")
                if not (q_ref.shape[1] == k_ref.shape[1] == v_ref.shape[1]):
                    raise ValueError(f"NemoChonk: block {bid} conv1d kernel size mismatch ({q_src}, {k_src}, {v_src})")
                channels = q_ref.shape[0] + k_ref.shape[0] + v_ref.shape[0]
                self.conv_specs.append(
                    _Conv1dSpec(f"blk.{bid}.ssm_conv1d.weight", (channels, q_ref.shape[1]), q_ref, k_ref, v_ref)
                )

            # 2. Routed MXFP4 experts
            if "E" in block_type:
                for proj, gguf_suffix in (("w1", "ffn_up_exps.weight"), ("w2", "ffn_down_exps.weight")):
                    pairs: list[tuple[TensorRef, TensorRef]] = []
                    for eid in range(self.num_experts):
                        w_key = f"experts.{eid}.{proj}.weight"
                        s_key = f"experts.{eid}.{proj}.weight_scale"
                        if w_key not in bucket or s_key not in bucket:
                            raise ValueError(f"NemoChonk: block {bid} missing expert {eid} {proj} weight or scale")
                        _, w_ref = bucket.pop(w_key)
                        _, s_ref = bucket.pop(s_key)
                        if w_ref.dtype != torch.uint8 or s_ref.dtype != torch.uint8:
                            raise ValueError(
                                f"NemoChonk: block {bid} expert {eid} {proj}: expected U8 MXFP4, got {w_ref.dtype}/{s_ref.dtype}"
                            )
                        pairs.append((w_ref, s_ref))
                    rows, half_cols = pairs[0][0].shape
                    cols = half_cols * 2
                    if cols % 32 != 0:
                        raise ValueError(f"NemoChonk: block {bid} {proj}: cols {cols} not multiple of 32")
                    for eid, (w_ref, s_ref) in enumerate(pairs):
                        if w_ref.shape != (rows, half_cols) or s_ref.shape != (rows, cols // 32):
                            raise ValueError(
                                f"NemoChonk: block {bid} expert {eid} {proj}: shape mismatch {w_ref.shape}/{s_ref.shape}"
                            )
                    self.mxfp4_specs.append(
                        _Mxfp4ExpertSpec(
                            f"blk.{bid}.{gguf_suffix}",
                            (self.num_experts, rows, cols),
                            tuple(pairs),
                        )
                    )

            # 3. Remaining block tensors (including MTP head tensors when is_mtp_block)
            for rest, (raw_name, ref) in sorted(bucket.items()):
                if is_mtp_block and rest in _MTP_HEAD_MAP:
                    gguf_name = f"blk.{bid}.{_MTP_HEAD_MAP[rest]}"
                elif rest in _BLOCK_TENSOR_MAP:
                    gguf_name = f"blk.{bid}.{_BLOCK_TENSOR_MAP[rest]}"
                else:
                    raise ValueError(f"NemoChonk: unrecognized tensor {raw_name!r} (block {bid}, rest={rest!r})")
                qref = qscales.get((bid, rest))
                kind = self._classify_kind(rest)
                reorder_gdp = ("M" in block_type) and (rest in _GDP_REORDER_SUFFIXES)
                self._add_weight_spec(raw_name, gguf_name, ref, qref, kind, reorder_gdp=reorder_gdp)

    def _add_weight_spec(
        self,
        raw_name: str,
        gguf_name: str,
        ref: TensorRef,
        qref: TensorRef | None,
        kind: str,
        *,
        reorder_gdp: bool,
    ) -> None:
        if ref.dtype not in _RAW_DTYPE:
            raise ValueError(f"NemoChonk: {raw_name}: unsupported dtype {ref.dtype}")
        if qref is not None and not self.bf16_trunk:
            if len(ref.shape) != 2 or ref.shape[1] % self.qblock_in != 0:
                raise ValueError(f"NemoChonk: {raw_name}: shape {ref.shape} incompatible with MXFP8 block {self.qblock_in}")
            if self.dynamic_mxfp8_act:
                self.record_operand_recipe(gguf_name, RECIPE_MXFP8_UE8M0)
        self.weight_specs.append(_WeightSpec(raw_name, gguf_name, ref, qref, kind, reorder_gdp=reorder_gdp))

    def _prepare_metadata(self) -> None:
        hp = self.hparams
        w = self.gguf_writer
        arch = self.arch
        moe, gdp = hp["moe"], hp["gdp"]
        dsa = hp["mtp"]["dsa"] if self.mtp_mode == "separate" else hp["dsa"]
        residual = hp["residual"]["wide_residual"]

        w.add_file_type(self.file_type)
        suffix = "-mtp" if self.mtp_mode == "separate" else ""
        w.add_name(f"{self.dir_model.name}{suffix}")
        w.add_type(gguf.GGUFType.MODEL)
        w.add_block_count(self.block_count)
        w.add_context_length(int(hp["max_position_embeddings"]))
        w.add_embedding_length(int(hp["dim"]))
        w.add_feed_forward_length([int(hp["hidden_dim"]) if "-" in b else 0 for b in self.blocks])
        w.add_head_count(int(hp["n_heads"]))
        w.add_head_count_kv([0 if "M" in b else int(hp["n_kv_heads"]) for b in self.blocks])
        w.add_key_length(int(hp["head_dim"]))
        w.add_value_length(int(hp["head_dim"]))
        w.add_layer_norm_rms_eps(float(hp["norm_eps"]))
        w.add_layer_norm_eps(float(dsa["norm_eps"]))
        if (rope_theta := hp.get("rope_theta")) is not None:
            w.add_rope_freq_base(float(rope_theta))
        w.add_vocab_size(int(hp["vocab_size"]))

        w.add_expert_count(int(moe["num_experts"]))
        w.add_expert_used_count(int(moe["num_experts_per_tok"]))
        w.add_expert_shared_count(int(moe["num_shared_experts"]))
        w.add_expert_feed_forward_length([int(moe["expert_hidden_dim"]) if "E" in b else 0 for b in self.blocks])
        w.add_expert_weights_scale(float(moe["routed_scale"]))
        w.add_expert_weights_norm(moe["renorm_strategy"] == "NORMALIZED_SIGMOID")
        w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_string(f"{arch}.router_bias_space", str(moe["router_bias_space"]))
        w.add_moe_latent_size(int(moe["expert_latent_dim"]))

        w.add_indexer_head_count(int(dsa["n_heads"]))
        w.add_indexer_key_length(int(dsa["head_dim"]))
        w.add_indexer_top_k(int(dsa["topk"]))

        w.add_ssm_conv_kernel(int(gdp["conv_kernel_size"]))
        w.add_ssm_group_count(int(gdp["n_qk_heads"]))
        w.add_ssm_state_size(int(gdp["qk_head_dim"]))
        w.add_ssm_time_step_rank(int(gdp["n_v_heads"]))
        w.add_ssm_inner_size(int(gdp["n_v_heads"]) * int(gdp["v_head_dim"]))
        if (decay_min := gdp["decay"].get("lower_bound")) is not None:
            w.add_float32(f"{arch}.ssm.decay_min", float(decay_min))

        w.add_hyper_connection_count(int(residual["num_residuals"]))
        if self.has_mtp:
            w.add_nextn_predict_layers(1)
        if self.mtp_mode == "separate":
            w.add_bool(f"{arch}.nextn_shared_target_tensors", True)

        self.write_operand_recipes(w, arch)
        if self.mtp_mode != "separate":
            write_tekken_vocab(w, self.dir_model, hp)
        add_file_metadata(w, self._source_repo_url, self._shards)

    def _transform_weight(self, spec: _WeightSpec) -> torch.Tensor:
        t = spec.ref.load()
        if spec.kind == "read_logit":
            return torch.sigmoid(t.float()).contiguous()
        if spec.kind == "write_logit":
            return (2.0 * torch.sigmoid(t.float())).contiguous()
        if spec.kind == "retention_logit":
            return torch.diag(1.0 - self.max_forget * torch.sigmoid(-t.float())).contiguous()
        if spec.kind == "a_log":
            return torch.from_numpy(negative_exp_f32(t.float().numpy())).contiguous()
        if spec.kind == "f32":
            return t.float().contiguous()
        if spec.qscale is not None and self.bf16_trunk:
            t = fp8_round_bf16(spec.source_name, t, spec.qscale.load(), block_size_in=self.qblock_in)
        if spec.reorder_gdp:
            t = reorder_gdp_updates(t, self.n_qk_heads, self.num_householder)
        return t.contiguous()

    def _prepare_tensors(self) -> None:
        w = self.gguf_writer
        h_qk, n_hh = self.n_qk_heads, self.num_householder

        # Emit tensors in deterministic block-major order: globals, then each block's weights, conv1d, and experts.
        def _bid_key(gguf_name: str) -> tuple[int, str]:
            m = re.match(r"blk\.(\d+)\.", gguf_name)
            return (-1, gguf_name) if m is None else (int(m.group(1)), gguf_name)

        items: list[tuple[tuple[int, str], str, Any]] = []
        for spec in self.weight_specs:
            items.append((_bid_key(spec.gguf_name), "weight", spec))
        for cspec in self.conv_specs:
            items.append((_bid_key(cspec.gguf_name), "conv", cspec))
        for mspec in self.mxfp4_specs:
            items.append((_bid_key(mspec.gguf_name), "mxfp4", mspec))
        items.sort(key=lambda x: x[0])

        for _, kind, obj in items:
            if kind == "weight":
                spec: _WeightSpec = obj
                if spec.qscale is not None and not self.bf16_trunk:
                    self._add_mxfp8_qscale(spec)
                else:
                    if spec.kind == "retention_logit":
                        s = spec.ref.shape[0]
                        out_shape: tuple[int, ...] = (s, s)
                        qtype = T.F32
                    elif spec.kind in ("read_logit", "write_logit", "a_log", "f32"):
                        out_shape = spec.ref.shape
                        qtype = T.F32
                    else:
                        out_shape = spec.ref.shape
                        qtype = _RAW_DTYPE[spec.ref.dtype]

                    def _read(s: _WeightSpec = spec) -> Iterable[np.ndarray]:
                        yield _raw_bytes(self._transform_weight(s))

                    w.add_tensor(spec.gguf_name, streamed(out_shape, qtype, _read), raw_dtype=qtype)

            elif kind == "conv":
                cspec: _Conv1dSpec = obj

                def _read_conv(cs: _Conv1dSpec = cspec) -> Iterable[np.ndarray]:
                    q = cs.q.load().float()
                    k = reorder_gdp_updates(cs.k.load().float(), h_qk, n_hh)
                    v = reorder_gdp_updates(cs.v.load().float(), h_qk, n_hh)
                    yield _raw_bytes(torch.cat((q, k, v), dim=0).contiguous())

                w.add_tensor(cspec.gguf_name, streamed(cspec.shape, T.F32, _read_conv), raw_dtype=T.F32)

            else:
                mspec: _Mxfp4ExpertSpec = obj

                def _read_mxfp4(ms: _Mxfp4ExpertSpec = mspec) -> Iterable[np.ndarray]:
                    handles: dict[Path, Any] = {}
                    try:
                        for eid, (w_ref, s_ref) in enumerate(ms.experts):
                            wf = handles.get(w_ref.file)
                            if wf is None:
                                wf = safe_open(w_ref.file, framework="pt")
                                handles[w_ref.file] = wf
                            sf = handles.get(s_ref.file)
                            if sf is None:
                                sf = safe_open(s_ref.file, framework="pt")
                                handles[s_ref.file] = sf
                            packed = wf.get_tensor(w_ref.source_name).view(torch.uint8).numpy()
                            scales = sf.get_tensor(s_ref.source_name).view(torch.uint8).numpy()
                            yield repack_mxfp4_rows(packed, scales, ms.gguf_name, eid)
                    finally:
                        for h in handles.values():
                            h.__exit__(None, None, None)

                w.add_tensor(mspec.gguf_name, streamed(mspec.shape, T.MXFP4, _read_mxfp4), raw_dtype=T.MXFP4)

    def _add_mxfp8_qscale(self, spec: _WeightSpec) -> None:
        assert spec.qscale is not None
        rows, cols = spec.ref.shape
        qblock = self.qblock_in
        h_qk, n_hh = self.n_qk_heads, self.num_householder
        pending: dict[int, np.ndarray] = {}

        def _compute(s: _WeightSpec = spec) -> tuple[np.ndarray, np.ndarray]:
            assert s.qscale is not None
            wt = s.ref.load()
            qs = s.qscale.load()
            if s.reorder_gdp:
                wt = reorder_gdp_updates(wt, h_qk, n_hh)
                qs = reorder_gdp_updates(qs, h_qk, n_hh)
            return quantize_with_qscale(s.source_name, wt, qs, block_size_in=qblock)

        def _codes(cache: dict[int, np.ndarray] = pending) -> Iterable[np.ndarray]:
            if 0 in cache:
                yield cache.pop(0)
                return
            codes, scales = _compute()
            cache[1] = scales
            yield codes

        def _scales(cache: dict[int, np.ndarray] = pending) -> Iterable[np.ndarray]:
            if 1 in cache:
                yield cache.pop(1)
                return
            codes, scales = _compute()
            cache[0] = codes
            yield scales

        self.gguf_writer.add_tensor(spec.gguf_name, streamed((rows, cols), T.F8_E4M3, _codes), raw_dtype=T.F8_E4M3)
        self.gguf_writer.add_tensor(
            scale_name(spec.gguf_name), streamed((rows, cols // qblock), T.I8, _scales), raw_dtype=T.I8
        )


def map_vision_tensor_name(name: str) -> str:
    """Maps a Mistral 5 Pixtral vision checkpoint tensor name to its `mmproj` GGUF name."""
    if name in _VISION_GLOBAL_MAP:
        return _VISION_GLOBAL_MAP[name]
    m = re.match(r"vision_encoder\.transformer\.layers\.(\d+)\.(.+)$", name)
    if m is not None:
        bid, rest = int(m.group(1)), m.group(2)
        if rest in _VISION_LAYER_MAP:
            return f"v.blk.{bid}.{_VISION_LAYER_MAP[rest]}"
    raise ValueError(f"NemoChonk Vision: unrecognized vision tensor {name!r}")


class NemoChonkVision(_WriterBase):
    """Pixtral vision tower + patch merger + projector -> `mmproj` GGUF (`clip` arch, `pixtral` projector)."""

    def __init__(
        self,
        dir_model: Path,
        fname_out: Path,
        *,
        source_repo_url: str,
        split_max_size: int = 0,
        shards: frozenset[int] | None = None,
    ):
        super().__init__(
            dir_model,
            fname_out,
            "clip",
            source_repo_url=source_repo_url,
            split_max_size=split_max_size,
            shards=shards,
        )
        self.global_params = load_params(dir_model)
        vc = self.global_params.get("vision_encoder")
        if not isinstance(vc, dict):
            raise ValueError("NemoChonk Vision: params.json is missing vision_encoder")
        self.vision_config = vc
        self.hparams = vc
        self.n_embd_text = int(self.global_params["dim"])
        self.img_break_tok_id = int(vc.get("image_break_token_id", -1))
        self.img_end_tok_id = int(vc.get("image_end_token_id", -1))
        if self.img_break_tok_id < 0 or self.img_end_tok_id < 0:
            raise ValueError(
                "NemoChonk Vision: params.json vision_encoder must declare non-negative "
                f"image_break_token_id ({self.img_break_tok_id}) and image_end_token_id ({self.img_end_tok_id})"
            )

        raw_refs = index_safetensors(dir_model)
        vision_prefixes = (
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
        )
        self.vision_tensors: dict[str, TensorRef] = {}
        for name, ref in raw_refs.items():
            if name.startswith(vision_prefixes):
                if ref.dtype not in _RAW_DTYPE:
                    raise ValueError(f"NemoChonk Vision: {name}: unexpected dtype {ref.dtype}")
                map_vision_tensor_name(name)
                self.vision_tensors[name] = ref

        if not self.vision_tensors:
            raise ValueError(f"NemoChonk Vision: no vision tensors found in {dir_model}")

        self.tok_embd_ref: TensorRef | None = raw_refs.get("tok_embeddings.weight")
        if (self.img_break_tok_id >= 0 or self.img_end_tok_id >= 0) and self.tok_embd_ref is None:
            raise ValueError("NemoChonk Vision: missing tok_embeddings.weight for [IMG_BREAK]/[IMG_END] extraction")

    def _prepare_metadata(self) -> None:
        vc = self.vision_config
        w = self.gguf_writer

        w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
        w.add_name(f"{self.dir_model.name}-mmproj")
        w.add_type(gguf.GGUFType.MMPROJ)
        w.add_clip_has_vision_encoder(True)
        w.add_clip_projector_type(gguf.VisionProjectorType.PIXTRAL)
        w.add_vision_projection_dim(self.n_embd_text)
        w.add_vision_image_size(int(vc["image_size"]))
        w.add_vision_preproc_image_size(int(vc.get("max_image_size", vc["image_size"])))
        w.add_vision_image_resize_algo("bicubic_f32")
        w.add_vision_patch_size(int(vc["patch_size"]))
        w.add_vision_embedding_length(int(vc["hidden_size"]))
        w.add_vision_feed_forward_length(int(vc["intermediate_size"]))
        w.add_vision_block_count(int(vc["num_hidden_layers"]))
        w.add_vision_head_count(int(vc["num_attention_heads"]))
        w.add_vision_attention_layernorm_eps(float(self.global_params["norm_eps"]))
        w.add_rope_freq_base(float(vc["rope_theta"]))
        w.add_vision_use_silu(True)
        if vc.get("mm_projector_id") == "patch_merge":
            w.add_vision_spatial_merge_size(int(vc["spatial_merge_size"]))
        w.add_vision_image_mean(list(_MISTRAL_COMMON_DATASET_MEAN))
        w.add_vision_image_std(list(_MISTRAL_COMMON_DATASET_STD))
        add_file_metadata(w, self._source_repo_url, self._shards)

    def _prepare_tensors(self) -> None:
        w = self.gguf_writer

        def _sort_key(item: tuple[str, TensorRef]) -> tuple[int, str]:
            name = item[0]
            m = re.match(r"vision_encoder\.transformer\.layers\.(\d+)\.", name)
            return (int(m.group(1)), name) if m is not None else (-1, name)

        for name, ref in sorted(self.vision_tensors.items(), key=_sort_key):
            gguf_name = map_vision_tensor_name(name)
            qtype = _RAW_DTYPE[ref.dtype]

            def _read(r: TensorRef = ref) -> Iterable[np.ndarray]:
                yield _raw_bytes(r.load())

            w.add_tensor(gguf_name, streamed(ref.shape, qtype, _read), raw_dtype=qtype)

        if self.tok_embd_ref is None:
            raise ValueError(
                "NemoChonk Vision: checkpoint is missing tok_embeddings.weight needed for "
                "Pixtral image_break/image_end framing embeddings"
            )
        tok_ref = self.tok_embd_ref
        qtype = _RAW_DTYPE[tok_ref.dtype]
        for tok_id, gguf_name in (
            (self.img_break_tok_id, gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.V_TOK_EMBD_IMG_BREAK]),
            (self.img_end_tok_id, gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.V_TOK_EMBD_IMG_END]),
        ):

            def _read_row(r: TensorRef = tok_ref, idx: int = tok_id) -> Iterable[np.ndarray]:
                with safe_open(r.file, framework="pt") as f:
                    yield _raw_bytes(f.get_slice(r.source_name)[idx].contiguous())

            w.add_tensor(gguf_name, streamed((self.n_embd_text,), qtype, _read_row), raw_dtype=qtype)


def build(
    part: str,
    checkpoint: Path,
    out: Path,
    *,
    source_repo_url: str,
    layers: list[int] | None = None,
    mtp: str = "embedded",
    bf16_trunk: bool = False,
    split_max_size: int = 0,
    shards: frozenset[int] | None = None,
) -> NemoChonkText | NemoChonkVision:
    """Constructs the converter for one NemoChonk GGUF (`text`, `mtp`, or `vision`)."""
    if part not in PARTS:
        raise ValueError(f"NemoChonk: part must be one of {PARTS}: {part!r}")
    common: dict[str, Any] = {
        "source_repo_url": source_repo_url,
        "split_max_size": split_max_size,
        "shards": shards,
    }
    if part == "vision":
        if layers is not None:
            raise ValueError("NemoChonk Vision does not support --layers / --slice-blocks")
        if bf16_trunk:
            raise ValueError("NemoChonk Vision does not support --bf16-trunk")
        return NemoChonkVision(checkpoint, out, **common)
    if part == "mtp":
        return NemoChonkText(checkpoint, out, layers=layers, mtp="separate", bf16_trunk=bf16_trunk, **common)
    return NemoChonkText(checkpoint, out, layers=layers, mtp=mtp, bf16_trunk=bf16_trunk, **common)
