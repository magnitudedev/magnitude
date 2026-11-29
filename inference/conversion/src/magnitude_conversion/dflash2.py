"""Hugging Face `DFlash2DraftModel` checkpoints -> Magnitude `dflash` GGUFs (BF16).

Converts standalone convolved DFlash2 drafters with a bilinear candidate selector, such as
`incoai/Inkling-2-Mini-DFlash2` (`architectures: ["DFlash2DraftModel"]`), preserving each tensor
at its exact checkpoint dtype without dequantizing or re-quantizing.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable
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
from .native import add_file_metadata, streamed

PARTS = ("text", "dflash2")
ARCHITECTURES = ("DFlash2DraftModel",)
T = gguf.GGMLQuantizationType

_DFLASH2_GLOBAL_MAP: dict[str, str] = {
    "fc.weight": "fc.weight",
    "hidden_norm.weight": "enc.output_norm.weight",
    "norm.weight": "output_norm.weight",
    "mask_embed": "mask_embd.weight",
    "candidate_selector.hidden_projection.weight": "selector_hidden.weight",
    "candidate_selector.predecessor_codebook": "selector_predecessor.weight",
    "candidate_selector.successor_codebook": "selector_successor.weight",
}

_DFLASH2_LAYER_MAP: dict[str, str] = {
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
    "attention_conv.base_kernel": "attn_conv_base",
    "attention_conv.kernel_projection.weight": "attn_conv_proj.weight",
    "mlp_conv.base_kernel": "ffn_conv_base",
    "mlp_conv.kernel_projection.weight": "ffn_conv_proj.weight",
}


def map_dflash2_tensor_name(name: str) -> str:
    """Maps a tensor name in a `DFlash2DraftModel` checkpoint to its `dflash` GGUF name."""
    norm = name[len("model."):] if name.startswith("model.") else name
    if norm in _DFLASH2_GLOBAL_MAP:
        return _DFLASH2_GLOBAL_MAP[norm]
    m = re.match(r"layers\.(\d+)\.(.+)$", norm)
    if m is not None:
        bid, rest = int(m.group(1)), m.group(2)
        if rest in _DFLASH2_LAYER_MAP:
            return f"blk.{bid}.{_DFLASH2_LAYER_MAP[rest]}"
    raise ValueError(f"DFlash2Draft: unrecognized tensor {name!r}")


def _rope_theta(cfg: dict[str, Any]) -> float:
    rope_params = cfg.get("rope_parameters")
    if isinstance(rope_params, dict) and "rope_theta" in rope_params:
        return float(rope_params["rope_theta"])
    return float(cfg.get("rope_theta", 10000.0))


class DFlash2Draft(_WriterBase):
    """Standalone HF `DFlash2DraftModel` checkpoint -> `dflash` GGUF."""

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
        cfg = json.loads((dir_model / "config.json").read_text(encoding="utf-8"))
        dc = cfg.get("dflash_config")
        if not isinstance(dc, dict):
            raise ValueError("DFlash2Draft: config.json is missing dflash_config")
        self.config: dict[str, Any] = cfg
        self.dflash_config: dict[str, Any] = dc
        self.hparams = cfg

        refs = _index_safetensors(dir_model)
        self.tensors: dict[str, TensorRef] = dict(sorted(refs.items(), key=lambda item: _layer_sort_key(item[0])))
        for name, ref in self.tensors.items():
            if ref.dtype not in _RAW_DTYPE:
                raise ValueError(f"DFlash2Draft: {name}: unexpected dtype {ref.dtype}")
            map_dflash2_tensor_name(name)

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
        w.add_block_size(int(dc["block_size"]))
        w.add_target_layers([int(i) for i in dc["target_layer_ids"]])
        w.add_vocab_size(int(cfg["vocab_size"]))

        w.add_uint32(f"{arch}.conv_kernel_size", int(dc["conv_kernel_size"]))
        w.add_uint32(f"{arch}.conv_group_size", int(dc["conv_group_size"]))
        w.add_uint32(f"{arch}.selector_rank", int(dc["selector_rank"]))
        w.add_uint32(f"{arch}.selector_top_k", int(dc["selector_top_k"]))

        if (mode := dc.get("selector_softcap_mode")) is not None:
            if mode not in ("before_correction", "after_correction"):
                raise ValueError(f"DFlash2Draft: unsupported selector_softcap_mode {mode!r}")
            w.add_string(f"{arch}.selector_softcap_mode", str(mode))

        if (softcap := dc.get("final_logit_softcapping")) is not None:
            w.add_final_logit_softcapping(float(softcap))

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
            gguf_name = map_dflash2_tensor_name(name)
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
    split_max_size: int = 0,
    shards: frozenset[int] | None = None,
) -> DFlash2Draft:
    """Constructs the converter for a standalone `DFlash2DraftModel` GGUF."""
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}: {part!r}")
    if layers is not None:
        raise ValueError("DFlash2Draft does not support --layers slicing")
    return DFlash2Draft(
        checkpoint,
        out,
        source_repo_url=source_repo_url,
        split_max_size=split_max_size,
        shards=shards,
    )
