"""Amazon Ergo (`Amazon-FMR/Ergo`) and Ergo DSpark (`Amazon-FMR/Ergo-dspark`) -> Magnitude GGUFs.

Supports:
- `--part text` for `model_type == "ergo"` (`Amazon-FMR/Ergo` MXFP4 and `Amazon-FMR/Ergo-bf16` BF16),
  with `--layers` slicing, `--split-max-size` / `--shards` sharded output, and optional
  `--non-routed-quant mxfp8` (default `none` preserves bit-exact checkpoint dtypes);
- `--part dspark` for `architectures: ["DSparkDraftModel"]` (`Amazon-FMR/Ergo-dspark` -> `dflash` GGUF).

Routed MXFP4 experts (`up_proj` + `up_proj_scale`, `down_proj` + `down_proj_scale`) are repacked bit-exact
into ggml `block_mxfp4` (17 bytes per 32 elements: 1 byte UE8M0 scale + 16 bytes E2M1 nibbles holding j in
low nibble and j + 16 in high nibble).
"""

from __future__ import annotations

import json
import logging
import re
import struct
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from conversion.base import gguf

from .inkling2 import (
    _RAW_DTYPE,
    TensorRef,
    _WriterBase,
    _index_safetensors,
    _layer_sort_key,
    _raw_bytes,
)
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

PARTS = ("text", "dspark")
MODEL_TYPES = ("ergo",)
DSPARK_ARCHITECTURES = ("DSparkDraftModel",)
NON_ROUTED_QUANTS = ("none", "mxfp8")
T = gguf.GGMLQuantizationType

_FP8_E4M3_MAX = 448.0
_EMBD_CHUNK_ROWS = 4096


def repack_mxfp4_rows(packed: np.ndarray, scales: np.ndarray, name: str, expert: int) -> np.ndarray:
    """Repacks checkpoint MXFP4 rows (2 E2M1 nibbles/byte, low nibble first; 1 UE8M0 scale per 32)
    into ggml `block_mxfp4` bytes (per 32 elements: 1 UE8M0 scale byte, then 16 bytes holding j in
    the low nibble and j + 16 in the high nibble)."""
    rows, half = packed.shape
    nb = scales.shape[1]
    if half * 2 != nb * 32:
        raise ValueError(
            f"Ergo: {name} expert {expert}: {half * 2} columns do not match {nb} MXFP4 blocks of 32"
        )
    check_ue8m0(f"{name}_scale[{expert}]", scales)
    nibbles = np.empty((rows, half * 2), dtype=np.uint8)
    nibbles[:, 0::2] = packed & 0x0F
    nibbles[:, 1::2] = packed >> 4
    nibbles = nibbles.reshape(rows, nb, 32)
    qs = (nibbles[:, :, :16] | (nibbles[:, :, 16:] << 4)).astype(np.uint8)
    blocks = np.concatenate([scales.reshape(rows, nb, 1), qs], axis=2)
    return np.ascontiguousarray(blocks.reshape(rows, nb * 17))


def quantize_mxfp8(tensor: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Quantizes a 2D floating-point tensor `[rows, cols]` (`cols % 32 == 0`) to MXFP8 (`1x32` UE8M0 blocks).

    Returns `(codes_u8, scales_i8)` where `codes_u8` is `uint8[rows, cols]` holding `float8_e4m3fn` bytes
    and `scales_i8` is `int8[rows, cols // 32]` holding UE8M0 exponent bytes (`<= MAX_UE8M0`).
    """
    if tensor.ndim != 2 or tensor.shape[1] % 32 != 0:
        raise ValueError(f"MXFP8 quantization requires a 2D tensor with cols % 32 == 0, got {tuple(tensor.shape)}")
    rows, cols = tensor.shape
    blocks = tensor.float().reshape(rows, cols // 32, 32)
    amax = blocks.abs().amax(dim=-1)  # [rows, cols // 32]
    nonzero = amax > 0
    # Smallest power-of-two 2^(b - 127) >= amax / 448.0, clamped to [0, MAX_UE8M0].
    ideal = torch.where(nonzero, amax / _FP8_E4M3_MAX, torch.ones_like(amax))
    exp = torch.ceil(torch.log2(ideal)).to(torch.int32)
    ue8m0 = torch.where(nonzero, (exp + 127).clamp(0, MAX_UE8M0), torch.full_like(exp, 127))
    scale = torch.ldexp(torch.ones_like(amax), ue8m0 - 127)
    scaled = (blocks / scale.unsqueeze(-1)).clamp(-_FP8_E4M3_MAX, _FP8_E4M3_MAX)
    codes = scaled.to(torch.float8_e4m3fn).reshape(rows, cols).contiguous()
    codes_u8 = np.ascontiguousarray(codes.view(torch.uint8).numpy())
    scales_u8 = np.ascontiguousarray(ue8m0.to(torch.uint8).numpy())
    check_ue8m0("quantize_mxfp8", scales_u8)
    return codes_u8, scales_u8.view(np.int8)


_SPM_NORMAL = 1
_SPM_UNKNOWN = 2
_SPM_CONTROL = 3
_SPM_USER_DEFINED = 4
_SPM_UNUSED = 5
_SPM_BYTE = 6

_SPM_MERGEABLE_TYPES = frozenset({_SPM_NORMAL, _SPM_USER_DEFINED, _SPM_UNUSED})
_SPM_TO_GGUF_TYPE: dict[int, int] = {
    _SPM_NORMAL: int(gguf.TokenType.NORMAL),
    _SPM_UNKNOWN: int(gguf.TokenType.UNKNOWN),
    _SPM_CONTROL: int(gguf.TokenType.CONTROL),
    _SPM_USER_DEFINED: int(gguf.TokenType.USER_DEFINED),
    _SPM_UNUSED: int(gguf.TokenType.UNUSED),
    _SPM_BYTE: int(gguf.TokenType.BYTE),
}


def _read_varint(buf: memoryview, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        byte = buf[pos]
        pos += 1
        val |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return val, pos
        shift += 7


def _skip_wire_field(buf: memoryview, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _read_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        length, pos = _read_varint(buf, pos)
        return pos + length
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Ergo: unsupported protobuf wire type {wire_type} in SentencePiece model")


def _parse_spm_piece(buf: memoryview) -> tuple[str, float, int]:
    piece = ""
    score = 0.0
    ptype = _SPM_NORMAL
    pos = 0
    end = len(buf)
    while pos < end:
        tag, pos = _read_varint(buf, pos)
        field_num, wire_type = tag >> 3, tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(buf, pos)
            piece = bytes(buf[pos:pos + length]).decode("utf-8")
            pos += length
        elif field_num == 2 and wire_type == 5:
            (score,) = struct.unpack_from("<f", buf, pos)
            pos += 4
        elif field_num == 3 and wire_type == 0:
            ptype, pos = _read_varint(buf, pos)
        else:
            pos = _skip_wire_field(buf, pos, wire_type)
    return piece, score, ptype


def _read_spm_pieces(path: Path) -> list[tuple[str, float, int]]:
    """Reads `ModelProto.pieces` `(piece, score, type)` directly from a SentencePiece protobuf file."""
    data = memoryview(path.read_bytes())
    pieces: list[tuple[str, float, int]] = []
    pos = 0
    end = len(data)
    while pos < end:
        tag, pos = _read_varint(data, pos)
        field_num, wire_type = tag >> 3, tag & 0x7
        if field_num == 1 and wire_type == 2:
            length, pos = _read_varint(data, pos)
            pieces.append(_parse_spm_piece(data[pos:pos + length]))
            pos += length
        else:
            pos = _skip_wire_field(data, pos, wire_type)
    return pieces


def _reconstruct_spm_merges(pieces: list[tuple[str, float, int]]) -> list[str]:
    """Reconstructs BPE merge strings from SentencePiece pieces matching `ErgoTokenizer.convert_from_spm_model`."""
    vocab = {piece: idx for idx, (piece, _score, _ptype) in enumerate(pieces)}
    mergeable = {piece for piece, _score, ptype in pieces if ptype in _SPM_MERGEABLE_TYPES}
    ranked: list[tuple[float, int, int, int, str, str]] = []
    for index, (piece, score, _ptype) in enumerate(pieces):
        if piece not in mergeable:
            continue
        for split in range(1, len(piece)):
            left, right = piece[:split], piece[split:]
            if left in mergeable and right in mergeable:
                ranked.append((-score, index, vocab[left], vocab[right], left, right))
    ranked.sort()
    return [f"{left} {right}" for *_, left, right in ranked]


def _write_ergo_vocab(writer: gguf.GGUFWriter, dir_model: Path, hp: dict[str, Any]) -> None:
    """Writes Ergo tokenizer metadata (`tokenizer.ggml.*` and `tokenizer.chat_template`).

    Prefers `tokenizer.json` (BPE with merges, byte fallback, and `▁` metaspace normalization, matching
    `ErgoTokenizer` and Magnitude's `("ergo", None)` tokenizer profile), falling back to `tokenizer.model`
    with `ErgoTokenizer.convert_from_spm_model` merge reconstruction when `tokenizer.json` is absent.
    """
    tok_json_path = dir_model / "tokenizer.json"
    spm_path = dir_model / "tokenizer.model"

    if tok_json_path.is_file():
        data = json.loads(tok_json_path.read_text(encoding="utf-8"))
        model = data.get("model", {})
        vocab: dict[str, int] = model.get("vocab", {})
        added_tokens: list[dict[str, Any]] = data.get("added_tokens", [])
        vocab_size = int(hp.get("vocab_size") or max([len(vocab), *(t["id"] + 1 for t in added_tokens)], default=0))
        tokens_list: list[bytes] = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        types_list: list[int] = [int(gguf.TokenType.UNUSED)] * vocab_size
        for piece, tid in vocab.items():
            if 0 <= tid < vocab_size:
                tokens_list[tid] = piece.encode("utf-8")
                if len(piece) == 6 and piece.startswith("<0x") and piece.endswith(">"):
                    types_list[tid] = int(gguf.TokenType.BYTE)
                else:
                    types_list[tid] = int(gguf.TokenType.NORMAL)
        for entry in added_tokens:
            tid = int(entry["id"])
            if 0 <= tid < vocab_size:
                tokens_list[tid] = str(entry["content"]).encode("utf-8")
                if entry.get("special"):
                    types_list[tid] = int(gguf.TokenType.CONTROL)
                else:
                    types_list[tid] = int(gguf.TokenType.USER_DEFINED)
        raw_merges = model.get("merges") or []
        merges: list[str] = [
            f"{m[0]} {m[1]}" if isinstance(m, (list, tuple)) else str(m)
            for m in raw_merges
        ]
    elif spm_path.is_file():
        pieces = _read_spm_pieces(spm_path)
        vocab_size = int(hp.get("vocab_size") or len(pieces))
        tokens_list = [f"[PAD{i}]".encode("utf-8") for i in range(vocab_size)]
        types_list = [int(gguf.TokenType.UNUSED)] * vocab_size
        for tid, (piece, _score, ptype) in enumerate(pieces[:vocab_size]):
            tokens_list[tid] = piece.encode("utf-8")
            types_list[tid] = _SPM_TO_GGUF_TYPE.get(ptype, int(gguf.TokenType.NORMAL))
        merges = _reconstruct_spm_merges(pieces)
    else:
        raise FileNotFoundError(
            f"Ergo text conversion requires tokenizer.json or tokenizer.model in {dir_model}"
        )

    writer.add_tokenizer_model("ergo")
    writer.add_token_list(tokens_list)
    writer.add_token_types(types_list)
    writer.add_key_value(
        gguf.Keys.Tokenizer.MERGES,
        merges,
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.STRING,
    )
    special = gguf.SpecialVocab(dir_model, n_vocab=len(tokens_list), load_merges=False)
    _finalize_ergo_special_vocab(special, dir_model, hp)
    special.add_to_gguf(writer)


def _finalize_ergo_special_vocab(special: gguf.SpecialVocab, dir_model: Path, hp: dict[str, Any]) -> None:
    """Ensures `chat_template.jinja` and config special token IDs are populated on `SpecialVocab`."""
    if special.chat_template is None:
        jinja_path = dir_model / "chat_template.jinja"
        if jinja_path.is_file():
            special.chat_template = jinja_path.read_text(encoding="utf-8")
    for key, name in (("bos_token_id", "bos"), ("eos_token_id", "eos"), ("pad_token_id", "pad")):
        if name not in special.special_token_ids and (tid := hp.get(key)) is not None:
            if isinstance(tid, list):
                tid = tid[0]
            special.special_token_ids[name] = int(tid)
    special.add_special_token.setdefault("bos", False)
    special.add_special_token.setdefault("eos", False)


@dataclass(frozen=True)
class _Mxfp4ExpertSpec:
    name: str
    gguf_name: str
    shape: tuple[int, int, int]  # (experts, out_features, in_features)
    weight: TensorRef
    scale: TensorRef


# Non-routed global tensors
_ERGO_GLOBAL_MAP: dict[str, str] = {
    "tok_embeddings.weight": "token_embd.weight",
    "norm.weight": "output_norm.weight",
    "output.weight": "output.weight",
}

# Per-layer tensors that map 1:1 (excluding wqkv which splits, and MXFP4 expert pairs)
_ERGO_LAYER_MAP: dict[str, str] = {
    "attention.wo.weight": "attn_output.weight",
    "attention.q_norm.weight": "attn_q_norm.weight",
    "attention.k_norm.weight": "attn_k_norm.weight",
    "attention_norm.weight": "attn_norm.weight",
    "post_attention_norm.weight": "post_attention_norm.weight",
    "post_attention_residual.scale": "post_attention_res_scale.weight",
    "ffn_norm.weight": "ffn_norm.weight",
    "feed_forward.up.weight": "ffn_up.weight",
    "feed_forward.down.weight": "ffn_down.weight",
    "post_ffn_norm.weight": "post_ffw_norm.weight",
    "post_ffn_residual.scale": "post_ffw_res_scale.weight",
    "feed_forward.gate_kernel": "ffn_gate_inp.weight",
    "feed_forward.router_bias": "exp_probs_b.bias",
    "feed_forward.expert_output_norm.scale": "ffn_exp_out_norm.weight",
    "feed_forward.shared_up_proj": "ffn_up_shexp.weight",
    "feed_forward.shared_down_proj": "ffn_down_shexp.weight",
    "feed_forward.shared_expert_output_norm.scale": "ffn_shexp_out_norm.weight",
    "feed_forward.up_proj": "ffn_up_exps.weight",
    "feed_forward.down_proj": "ffn_down_exps.weight",
}

# Canonical [in, out] 2D checkpoint tensors that must be transposed to GGUF [out, in]
_TRANSPOSE_2D_SUFFIXES = (
    ".feed_forward.gate_kernel",
    ".feed_forward.shared_up_proj",
    ".feed_forward.shared_down_proj",
)

# 2D non-routed GGUF tensor suffixes quantized to MXFP8 under `--non-routed-quant mxfp8`
_MXFP8_PROJECTION_SUFFIXES = (
    "output.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
)


def _is_mxfp8_projection(gguf_name: str) -> bool:
    return gguf_name == "output.weight" or gguf_name.endswith(_MXFP8_PROJECTION_SUFFIXES[1:])


def _is_mxfp8_non_routed(gguf_name: str) -> bool:
    return gguf_name == "token_embd.weight" or _is_mxfp8_projection(gguf_name)


def map_ergo_tensor_name(name: str, new_bid: int | None = None) -> tuple[str, int | None]:
    """Maps a raw Ergo checkpoint tensor name to its GGUF name and (optional remapped) block id."""
    if name in _ERGO_GLOBAL_MAP:
        return _ERGO_GLOBAL_MAP[name], None
    m = re.match(r"layers\.(\d+)\.(.+)$", name)
    if m is not None:
        orig_bid, rest = int(m.group(1)), m.group(2)
        bid = orig_bid if new_bid is None else new_bid
        if rest in _ERGO_LAYER_MAP:
            return f"blk.{bid}.{_ERGO_LAYER_MAP[rest]}", bid
    raise ValueError(f"Ergo: unrecognized tensor name {name!r}")


class ErgoText(_WriterBase):
    """Amazon Ergo (`model_type == "ergo"`) -> `ergo` GGUF converter."""

    def __init__(
        self,
        dir_model: Path,
        fname_out: Path,
        *,
        source_repo_url: str,
        layers: list[int] | None = None,
        non_routed_quant: str = "none",
        split_max_size: int = 0,
        shards: frozenset[int] | None = None,
    ):
        if non_routed_quant not in NON_ROUTED_QUANTS:
            raise ValueError(f"Ergo: non_routed_quant must be one of {NON_ROUTED_QUANTS}, got {non_routed_quant!r}")
        super().__init__(
            dir_model,
            fname_out,
            "ergo",
            source_repo_url=source_repo_url,
            split_max_size=split_max_size,
            shards=shards,
        )
        cfg_path = dir_model / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing {cfg_path}")
        self.hparams: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        hp = self.hparams
        self.non_routed_quant = non_routed_quant

        self.total_layers: int = int(hp["num_hidden_layers"])
        if layers is None:
            self.kept_layers: list[int] = list(range(self.total_layers))
        else:
            if not layers or sorted(set(layers)) != layers or layers[0] < 0 or layers[-1] >= self.total_layers:
                raise ValueError(f"Ergo: layers must be distinct, ascending, and below {self.total_layers}: {layers}")
            self.kept_layers = list(layers)
        self.layer_remap: dict[int, int] = {orig: new for new, orig in enumerate(self.kept_layers)}
        self.block_count: int = len(self.kept_layers)

        self.num_heads: int = int(hp["num_attention_heads"])
        self.num_kv_heads: int = int(hp.get("num_key_value_heads", self.num_heads))
        self.head_dim: int = int(hp.get("head_dim", int(hp["hidden_size"]) // self.num_heads))
        self.hidden_size: int = int(hp["hidden_size"])
        self.global_every: int = int(hp.get("global_attention_every_n_layers", 4))
        self.num_experts: int = int(hp.get("num_experts", 0))
        self.num_dense_blocks: int = int(hp.get("num_dense_blocks", self.total_layers if self.num_experts == 0 else 1))

        self.is_swa: list[bool] = [(orig + 1) % self.global_every != 0 for orig in self.kept_layers]
        self.layer_is_moe: list[bool] = [
            self.num_experts > 0 and orig >= self.num_dense_blocks for orig in self.kept_layers
        ]

        self.tensors: dict[str, TensorRef] = {}
        self.wqkv_tensors: dict[str, tuple[int, TensorRef]] = {}  # orig_name -> (new_bid, ref)
        self.mxfp4_experts: dict[str, _Mxfp4ExpertSpec] = {}
        self.dense_tensors: dict[str, tuple[int | None, TensorRef]] = {}  # orig_name -> (new_bid, ref)
        self._operand_recipes = OperandRecipes()

        self._index_and_classify()

    @property
    def operand_recipes(self) -> list[tuple[str, str]]:
        return self._operand_recipes.entries

    def record_operand_recipe(self, gguf_name: str, recipe: str) -> None:
        self._operand_recipes.record(gguf_name, recipe)

    def write_operand_recipes(self, writer: gguf.GGUFWriter, arch: str) -> None:
        self._operand_recipes.write(writer, arch)

    def _index_and_classify(self) -> None:
        raw_refs = _index_safetensors(self.dir_model)
        kept: dict[str, TensorRef] = {}
        for name, ref in raw_refs.items():
            m = re.match(r"layers\.(\d+)\.(.+)$", name)
            if m is not None:
                orig_bid = int(m.group(1))
                if orig_bid not in self.layer_remap:
                    continue
            kept[name] = ref
        self.tensors = dict(sorted(kept.items(), key=lambda item: _layer_sort_key(item[0])))

        consumed: set[str] = set()
        hp = self.hparams
        moe_inter = int(hp.get("moe_intermediate_size", hp.get("intermediate_size", 0)))

        for name, ref in self.tensors.items():
            if not name.endswith((".feed_forward.up_proj", ".feed_forward.down_proj")):
                continue
            scale_key = name + "_scale"
            m = re.match(r"layers\.(\d+)\.(.+)$", name)
            assert m is not None
            new_bid = self.layer_remap[int(m.group(1))]
            gguf_name, _ = map_ergo_tensor_name(name, new_bid)

            if ref.dtype == torch.uint8:
                if scale_key not in self.tensors:
                    raise ValueError(f"Ergo: {name}: missing MXFP4 scale tensor {scale_key!r}")
                scale_ref = self.tensors[scale_key]
                if scale_ref.dtype != torch.uint8:
                    raise ValueError(f"Ergo: {scale_key}: expected uint8 UE8M0 scales, got {scale_ref.dtype}")
                is_up = name.endswith(".up_proj")
                rows, cols = (moe_inter, self.hidden_size) if is_up else (self.hidden_size, moe_inter)
                if cols % 32 != 0 or ref.shape != (self.num_experts, rows, cols // 2):
                    raise ValueError(
                        f"Ergo: {name}: invalid MXFP4 packed shape {ref.shape} for {(self.num_experts, rows, cols)}"
                    )
                if scale_ref.shape != (self.num_experts, rows, cols // 32):
                    raise ValueError(
                        f"Ergo: {scale_key}: shape {scale_ref.shape} != {(self.num_experts, rows, cols // 32)}"
                    )
                self.mxfp4_experts[name] = _Mxfp4ExpertSpec(
                    name, gguf_name, (self.num_experts, rows, cols), ref, scale_ref
                )
                consumed.add(name)
                consumed.add(scale_key)
            elif ref.dtype in _RAW_DTYPE:
                if scale_key in self.tensors:
                    raise ValueError(f"Ergo: floating-point {name} unexpectedly has companion {scale_key}")
            else:
                raise ValueError(f"Ergo: {name}: unsupported dtype {ref.dtype}")

        for name, ref in self.tensors.items():
            if name in consumed:
                continue
            if name.endswith(("_proj_scale",)):
                raise ValueError(f"Ergo: orphan scale tensor {name!r}")
            if ref.dtype not in _RAW_DTYPE:
                raise ValueError(f"Ergo: {name}: unexpected dtype {ref.dtype}")
            m = re.match(r"layers\.(\d+)\.(.+)$", name)
            new_bid = self.layer_remap[int(m.group(1))] if m is not None else None
            if m is not None and m.group(2) == "attention.wqkv.weight":
                expected_rows = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
                if ref.shape != (expected_rows, self.hidden_size):
                    raise ValueError(
                        f"Ergo: {name}: shape {ref.shape} != {(expected_rows, self.hidden_size)}"
                    )
                self.wqkv_tensors[name] = (new_bid, ref)
                if self.non_routed_quant == "mxfp8":
                    for suffix in ("attn_q.weight", "attn_k.weight", "attn_v.weight"):
                        self.record_operand_recipe(f"blk.{new_bid}.{suffix}", RECIPE_MXFP8_UE8M0)
                continue
            gguf_name, _ = map_ergo_tensor_name(name, new_bid)
            self.dense_tensors[name] = (new_bid, ref)
            if self.non_routed_quant == "mxfp8" and _is_mxfp8_projection(gguf_name):
                self.record_operand_recipe(gguf_name, RECIPE_MXFP8_UE8M0)

    @property
    def file_type(self) -> gguf.LlamaFileType:
        if self.mxfp4_experts:
            return gguf.LlamaFileType.MOSTLY_MXFP4_MOE
        if self.non_routed_quant == "mxfp8":
            return gguf.LlamaFileType.MOSTLY_F8_E4M3
        return gguf.LlamaFileType.MOSTLY_BF16

    def _prepare_metadata(self) -> None:
        hp = self.hparams
        w = self.gguf_writer
        arch = self.arch

        leading_dense = 0
        for is_moe in self.layer_is_moe:
            if is_moe:
                break
            leading_dense += 1

        w.add_file_type(self.file_type)
        w.add_name(self.dir_model.name)
        w.add_type(gguf.GGUFType.MODEL)
        w.add_block_count(self.block_count)
        w.add_context_length(int(hp["max_position_embeddings"]))
        w.add_embedding_length(self.hidden_size)
        w.add_feed_forward_length(int(hp.get("first_dense_intermediate_size", hp["intermediate_size"])))
        w.add_leading_dense_block_count(leading_dense)
        w.add_head_count(self.num_heads)
        w.add_head_count_kv(self.num_kv_heads)
        w.add_key_length(self.head_dim)
        w.add_value_length(self.head_dim)
        w.add_layer_norm_rms_eps(float(hp["rms_norm_eps"]))
        w.add_sliding_window(int(hp.get("local_attention_window", 512)))
        w.add_sliding_window_pattern(self.is_swa)
        if (global_scale := hp.get("global_attention_scale")) is not None:
            w.add_float32(f"{arch}.attention.global_scale", float(global_scale))
        w.add_rope_freq_base(float(hp.get("rope_theta", 1_000_000.0)))
        w.add_rope_dimension_count(self.head_dim)
        w.add_vocab_size(int(hp["vocab_size"]))

        if self.num_experts > 0:
            w.add_expert_count(self.num_experts)
            w.add_expert_used_count(int(hp["num_experts_per_tok"]))
            w.add_expert_feed_forward_length(int(hp["moe_intermediate_size"]))
            w.add_expert_shared_feed_forward_length(int(hp["shared_intermediate_size"]))
            w.add_expert_weights_scale(float(hp["moe_routed_scaling_factor"]))
            w.add_expert_weights_norm(True)
            w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        w.add_array(f"{arch}.layer_is_moe", self.layer_is_moe)

        self.write_operand_recipes(w, arch)
        _write_ergo_vocab(w, self.dir_model, hp)
        add_file_metadata(w, self._source_repo_url, self._shards)

    def _prepare_tensors(self) -> None:
        w = self.gguf_writer
        q_rows = self.num_heads * self.head_dim
        kv_rows = self.num_kv_heads * self.head_dim

        for name in self.tensors:
            if name in self.mxfp4_experts:
                self._add_mxfp4_expert(self.mxfp4_experts[name])
            elif name in self.wqkv_tensors:
                new_bid, ref = self.wqkv_tensors[name]
                splits = (
                    (f"blk.{new_bid}.attn_q.weight", 0, q_rows),
                    (f"blk.{new_bid}.attn_k.weight", q_rows, q_rows + kv_rows),
                    (f"blk.{new_bid}.attn_v.weight", q_rows + kv_rows, q_rows + 2 * kv_rows),
                )
                for gguf_name, start, end in splits:
                    shape = (end - start, self.hidden_size)
                    if self.non_routed_quant == "mxfp8":
                        self._add_mxfp8_slice(gguf_name, shape, ref, start, end)
                    else:
                        qtype = _RAW_DTYPE[ref.dtype]

                        def _read_slice(r: TensorRef = ref, s: int = start, e: int = end) -> Iterable[np.ndarray]:
                            yield _raw_bytes(r.load()[s:e])

                        w.add_tensor(gguf_name, streamed(shape, qtype, _read_slice), raw_dtype=qtype)
            elif name in self.dense_tensors:
                new_bid, ref = self.dense_tensors[name]
                gguf_name, _ = map_ergo_tensor_name(name, new_bid)
                out_shape = _ergo_dense_shape(name, ref.shape)

                if self.non_routed_quant == "mxfp8" and _is_mxfp8_non_routed(gguf_name):
                    self._add_mxfp8_dense(gguf_name, out_shape, name, ref)
                elif name.endswith((".feed_forward.up_proj", ".feed_forward.down_proj")) and len(ref.shape) == 3:
                    qtype = _RAW_DTYPE[ref.dtype]

                    def _read_dense_experts(r: TensorRef = ref, n_experts: int = ref.shape[0]) -> Iterable[np.ndarray]:
                        from safetensors import safe_open
                        with safe_open(r.file, framework="pt") as f:
                            sl = f.get_slice(r.source_name)
                            for e in range(n_experts):
                                yield _raw_bytes(sl[e].T.contiguous())

                    w.add_tensor(gguf_name, streamed(out_shape, qtype, _read_dense_experts), raw_dtype=qtype)
                else:
                    qtype = _RAW_DTYPE[ref.dtype]

                    def _read_dense(r: TensorRef = ref, n: str = name) -> Iterable[np.ndarray]:
                        yield _raw_bytes(_ergo_transform_dense(n, r.load()))

                    w.add_tensor(gguf_name, streamed(out_shape, qtype, _read_dense), raw_dtype=qtype)

    def _add_mxfp4_expert(self, spec: _Mxfp4ExpertSpec) -> None:
        experts = spec.shape[0]

        def _weight_chunks(s: _Mxfp4ExpertSpec = spec) -> Iterable[np.ndarray]:
            for e in range(experts):
                packed = s.weight.load_expert(e).view(torch.uint8).numpy()
                scales = s.scale.load_expert(e).view(torch.uint8).numpy()
                yield repack_mxfp4_rows(packed, scales, s.name, e)

        self.gguf_writer.add_tensor(spec.gguf_name, streamed(spec.shape, T.MXFP4, _weight_chunks), raw_dtype=T.MXFP4)

    def _add_mxfp8_pair(
        self, gguf_name: str, shape: tuple[int, int], load_fn: Callable[[], torch.Tensor]
    ) -> None:
        rows, cols = shape
        pending: dict[int, np.ndarray] = {}

        def _codes(fn: Callable[[], torch.Tensor] = load_fn, cache: dict[int, np.ndarray] = pending) -> Iterable[np.ndarray]:
            if 0 in cache:
                yield cache.pop(0)
                return
            codes, scales = quantize_mxfp8(fn())
            cache[1] = scales
            yield codes

        def _scales(fn: Callable[[], torch.Tensor] = load_fn, cache: dict[int, np.ndarray] = pending) -> Iterable[np.ndarray]:
            if 1 in cache:
                yield cache.pop(1)
                return
            codes, scales = quantize_mxfp8(fn())
            cache[0] = codes
            yield scales

        self.gguf_writer.add_tensor(gguf_name, streamed((rows, cols), T.F8_E4M3, _codes), raw_dtype=T.F8_E4M3)
        self.gguf_writer.add_tensor(
            scale_name(gguf_name), streamed((rows, cols // 32), T.I8, _scales), raw_dtype=T.I8
        )

    def _add_mxfp8_slice(
        self, gguf_name: str, shape: tuple[int, int], ref: TensorRef, start: int, end: int
    ) -> None:
        self._add_mxfp8_pair(gguf_name, shape, lambda r=ref, s=start, e=end: r.load()[s:e])

    def _add_mxfp8_dense(
        self, gguf_name: str, shape: tuple[int, ...], name: str, ref: TensorRef
    ) -> None:
        assert len(shape) == 2
        rows, cols = shape
        if gguf_name in ("token_embd.weight", "output.weight") and not name.endswith(_TRANSPOSE_2D_SUFFIXES):
            cached_scales: list[np.ndarray] = []

            def _codes_chunked(
                r: TensorRef = ref, n_rows: int = rows, sc: list[np.ndarray] = cached_scales
            ) -> Iterable[np.ndarray]:
                from safetensors import safe_open
                sc.clear()
                with safe_open(r.file, framework="pt") as f:
                    sl = f.get_slice(r.source_name)
                    for r0 in range(0, n_rows, _EMBD_CHUNK_ROWS):
                        codes, scales = quantize_mxfp8(sl[r0:min(r0 + _EMBD_CHUNK_ROWS, n_rows)])
                        sc.append(scales)
                        yield codes

            def _scales_chunked(
                r: TensorRef = ref, n_rows: int = rows, sc: list[np.ndarray] = cached_scales
            ) -> Iterable[np.ndarray]:
                if sc:
                    chunks = list(sc)
                    sc.clear()
                    yield from chunks
                    return
                from safetensors import safe_open
                with safe_open(r.file, framework="pt") as f:
                    sl = f.get_slice(r.source_name)
                    for r0 in range(0, n_rows, _EMBD_CHUNK_ROWS):
                        yield quantize_mxfp8(sl[r0:min(r0 + _EMBD_CHUNK_ROWS, n_rows)])[1]

            self.gguf_writer.add_tensor(gguf_name, streamed((rows, cols), T.F8_E4M3, _codes_chunked), raw_dtype=T.F8_E4M3)
            self.gguf_writer.add_tensor(
                scale_name(gguf_name), streamed((rows, cols // 32), T.I8, _scales_chunked), raw_dtype=T.I8
            )
            return

        self._add_mxfp8_pair(gguf_name, (rows, cols), lambda r=ref, n=name: _ergo_transform_dense(n, r.load()))


def _ergo_dense_shape(name: str, shape: tuple[int, ...]) -> tuple[int, ...]:
    if name.endswith(_TRANSPOSE_2D_SUFFIXES):
        return (shape[1], shape[0])
    if name.endswith((".feed_forward.up_proj", ".feed_forward.down_proj")) and len(shape) == 3:
        return (shape[0], shape[2], shape[1])
    return shape


def _ergo_transform_dense(name: str, data: torch.Tensor) -> torch.Tensor:
    if name.endswith(_TRANSPOSE_2D_SUFFIXES):
        return data.T.contiguous()
    if name.endswith((".feed_forward.up_proj", ".feed_forward.down_proj")) and data.ndim == 3:
        return data.transpose(1, 2).contiguous()
    return data.contiguous()


# ---------------------------------------------------------------------------
# Standalone DSpark drafter (`Amazon-FMR/Ergo-dspark` -> `dflash` GGUF)
# ---------------------------------------------------------------------------

_DSPARK_GLOBAL_MAP: dict[str, str] = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "markov_head.markov_w1.weight": "markov_w1.weight",
    "markov_head.markov_w2.weight": "markov_w2.weight",
    "confidence_head.proj.weight": "conf_proj.weight",
    "confidence_head.proj.bias": "conf_proj.bias",
}

_DSPARK_LAYER_MAP: dict[str, str] = {
    "input_layernorm.weight": "attn_norm.weight",
    "post_attention_layernorm.weight": "ffn_norm.weight",
    "self_attn.q_proj.weight": "attn_q.weight",
    "self_attn.k_proj.weight": "attn_k.weight",
    "self_attn.v_proj.weight": "attn_v.weight",
    "self_attn.o_proj.weight": "attn_output.weight",
    "self_attn.q_norm.weight": "attn_q_norm.weight",
    "self_attn.k_norm.weight": "attn_k_norm.weight",
    "mlp.gate_proj.weight": "ffn_gate.weight",
    "mlp.up_proj.weight": "ffn_up.weight",
    "mlp.down_proj.weight": "ffn_down.weight",
}


def map_ergo_dspark_tensor_name(name: str) -> str:
    """Maps a tensor name in a standalone `DSparkDraftModel` checkpoint to its `dflash` GGUF name."""
    norm = name[len("model."):] if name.startswith("model.") else name
    if norm in _DSPARK_GLOBAL_MAP:
        return _DSPARK_GLOBAL_MAP[norm]
    m = re.match(r"layers\.(\d+)\.(.+)$", norm)
    if m is not None:
        bid, rest = int(m.group(1)), m.group(2)
        if rest in _DSPARK_LAYER_MAP:
            return f"blk.{bid}.{_DSPARK_LAYER_MAP[rest]}"
    raise ValueError(f"ErgoDSpark: unrecognized tensor {name!r}")


def _rope_theta(cfg: dict[str, Any]) -> float:
    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return float(cfg.get("rope_theta", 1_000_000.0))


class ErgoDSpark(_WriterBase):
    """Standalone HF `DSparkDraftModel` checkpoint (`Amazon-FMR/Ergo-dspark`) -> `dflash` GGUF."""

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
            "dflash",
            source_repo_url=source_repo_url,
            split_max_size=split_max_size,
            shards=shards,
        )
        cfg_path = dir_model / "config.json"
        if not cfg_path.is_file():
            raise FileNotFoundError(f"missing {cfg_path}")
        cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        dc = cfg.get("dflash_config")
        if not isinstance(dc, dict):
            raise ValueError("ErgoDSpark: config.json is missing dflash_config")
        self.config = cfg
        self.dflash_config = dc
        self.hparams = cfg

        refs = _index_safetensors(dir_model)
        self.tensors: dict[str, TensorRef] = dict(sorted(refs.items(), key=lambda item: _layer_sort_key(item[0])))
        for name, ref in self.tensors.items():
            if ref.dtype not in _RAW_DTYPE:
                raise ValueError(f"ErgoDSpark: {name}: unexpected dtype {ref.dtype}")
            map_ergo_dspark_tensor_name(name)

    def _prepare_metadata(self) -> None:
        cfg = self.config
        dc = self.dflash_config
        w = self.gguf_writer
        arch = self.arch

        n_layers = int(cfg["num_hidden_layers"])
        head_dim = int(cfg["head_dim"])

        w.add_file_type(gguf.LlamaFileType.MOSTLY_BF16)
        w.add_name(self.dir_model.name)
        w.add_type(gguf.GGUFType.MODEL)
        w.add_block_count(n_layers)
        w.add_context_length(int(cfg["max_position_embeddings"]))
        w.add_embedding_length(int(cfg["hidden_size"]))
        w.add_feed_forward_length(int(cfg["intermediate_size"]))
        w.add_head_count(int(cfg["num_attention_heads"]))
        w.add_head_count_kv(int(cfg["num_key_value_heads"]))
        w.add_key_length(head_dim)
        w.add_value_length(head_dim)
        w.add_layer_norm_rms_eps(float(cfg["rms_norm_eps"]))
        w.add_bool(f"{arch}.attention.causal", bool(cfg.get("is_causal", False)))
        w.add_rope_dimension_count(head_dim)
        w.add_rope_freq_base(_rope_theta(cfg))
        block_size = dc["block_size"] if "block_size" in dc else cfg["block_size"]
        w.add_block_size(int(block_size))
        w.add_target_layers([int(i) for i in dc["target_layer_ids"]])
        w.add_vocab_size(int(cfg["vocab_size"]))

        if (markov_rank := dc.get("markov_rank", cfg.get("markov_rank"))) is not None:
            w.add_uint32(f"{arch}.markov_rank", int(markov_rank))
        has_conf = bool(dc.get("enable_confidence_head", cfg.get("enable_confidence_head", False)))
        w.add_bool(f"{arch}.has_confidence_head", has_conf)

        if cfg.get("use_sliding_window", False) and (swa := cfg.get("sliding_window")) is not None:
            w.add_sliding_window(int(swa))
        if (layer_types := cfg.get("layer_types")) is not None:
            w.add_sliding_window_pattern([lt == "sliding_attention" for lt in layer_types])

        if (mask_id := dc.get("mask_token_id")) is not None:
            w.add_uint32("tokenizer.ggml.mask_token_id", int(mask_id))

        add_file_metadata(w, self._source_repo_url, self._shards)

    def _prepare_tensors(self) -> None:
        w = self.gguf_writer
        for name, ref in self.tensors.items():
            gguf_name = map_ergo_dspark_tensor_name(name)
            qtype = _RAW_DTYPE[ref.dtype]

            def _read(r: TensorRef = ref) -> Iterable[np.ndarray]:
                yield _raw_bytes(r.load())

            w.add_tensor(gguf_name, streamed(ref.shape, qtype, _read), raw_dtype=qtype)


def build(
    part: str,
    checkpoint: Path,
    out: Path,
    *,
    source_repo_url: str,
    layers: list[int] | None = None,
    non_routed_quant: str = "none",
    split_max_size: int = 0,
    shards: frozenset[int] | None = None,
) -> ErgoText | ErgoDSpark:
    """Constructs the converter for an Ergo (`text`) or Ergo DSpark (`dspark`) GGUF."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}: {part!r}")
    common: dict[str, Any] = {
        "source_repo_url": source_repo_url,
        "split_max_size": split_max_size,
        "shards": shards,
    }
    if part == "text":
        return ErgoText(checkpoint, out, layers=layers, non_routed_quant=non_routed_quant, **common)
    if layers is not None:
        raise ValueError("ErgoDSpark does not support --layers slicing")
    if non_routed_quant != "none":
        raise ValueError("ErgoDSpark does not support --non-routed-quant")
    return ErgoDSpark(checkpoint, out, **common)
