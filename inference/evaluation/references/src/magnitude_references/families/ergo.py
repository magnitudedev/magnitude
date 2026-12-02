"""Independent float32 reference for `ergo` GGUFs (`Amazon-FMR/Ergo`).

Model definition: Amazon Ergo (hybrid local-window RoPE / global NoPE, QK-RMSNorm, pre- and post-sublayer
RMSNorm with learned `ErgoResidualGate`, leading dense ReLU² block(s), and MoE layers with sigmoid top-k
routing + router bias, ReLU² routed experts with per-expert output RMSNorm, and a ReLU² shared expert with
its own output RMSNorm).
"""
from __future__ import annotations

import torch

from magnitude_references.gguf import Package
from magnitude_references.model import (
    F32,
    Reference,
    Rotary,
    Weights,
    attention,
    heads,
    layer_count,
    linear,
    mixture,
    per_layer,
    relu_squared,
    rms_norm,
    route_top_k,
    sigmoid,
    visibility,
)

ROUTE_EPS = 1e-20


def residual_gate(branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """ErgoResidualGate in float32: `sigmoid(w) * branch + sqrt(1 + sigmoid(w)) * exp(-0.5 * softplus(w)) * residual`."""
    w = weight.to(F32)
    branch_gate = torch.sigmoid(w)
    residual_gate_coeff = torch.sqrt(1.0 + branch_gate) * torch.exp(-0.5 * torch.nn.functional.softplus(w))
    return branch_gate * branch + residual_gate_coeff * residual


def ergo_rotary(positions: torch.Tensor, dim: int, base: float) -> Rotary:
    """Float64-phase RoPE table `[T, dim]` for adjacent-pair rotation (`Rotary.apply_pairs`)."""
    inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64, device=positions.device).to(F32) / dim))
    freqs = positions[:, None].double() * inv_freq.double()[None, :]
    cos = freqs.cos().to(F32)
    sin = freqs.sin().to(F32)
    return Rotary(torch.cat((cos, cos), dim=-1), torch.cat((sin, sin), dim=-1))


class ErgoReference(Reference):
    architecture = "ergo"

    def __init__(self, package: Package, weights: Weights, layers: int | None = None):
        super().__init__(package, weights, layers)
        total = package.key("block_count")
        self.block_count = layer_count(package, layers)
        self.hidden_size = package.key("embedding_length")
        self.eps = package.key("attention.layer_norm_rms_epsilon")
        self.num_heads = package.key("attention.head_count")
        self.num_kv_heads = package.key("attention.head_count_kv")
        self.head_dim = package.key("attention.key_length")
        self.sliding_window = package.key("attention.sliding_window")
        self.is_swa = [bool(x) for x in per_layer(package.key("attention.sliding_window_pattern"), total)]
        self.global_scale = (
            float(package.key("attention.global_scale"))
            if f"{package.architecture}.attention.global_scale" in package.metadata
            else None
        )
        self.rope_base = float(package.key("rope.freq_base"))
        self.rope_dim = int(package.key("rope.dimension_count"))
        self.expert_count = int(package.key("expert_count", 0))
        self.expert_used = int(package.key("expert_used_count", 0))
        self.expert_weights_scale = float(package.key("expert_weights_scale", 1.0))
        self.tied = not weights.has("output.weight")
        self.vocab_size = int(package.key("vocab_size", weights.shape("token_embd.weight")[0]))

        if f"{package.architecture}.layer_is_moe" in package.metadata:
            self.layer_is_moe = [bool(x) for x in per_layer(package.key("layer_is_moe"), total)]
        else:
            leading_dense = int(package.key("leading_dense_block_count", 0))
            self.layer_is_moe = [self.expert_count > 0 and i >= leading_dense for i in range(total)]

    def _feed_forward(self, layer: int, x: torch.Tensor) -> torch.Tensor:
        w, p = self.weights, f"blk.{layer}."
        if not self.layer_is_moe[layer]:
            hidden = relu_squared(linear(x, w(p + "ffn_up.weight")))
            return linear(hidden, w(p + "ffn_down.weight"))

        rows = x.reshape(-1, self.hidden_size)
        scores = sigmoid(linear(rows, w(p + "ffn_gate_inp.weight")))
        bias_name = p + "exp_probs_b.bias"
        choice = scores + w(bias_name) if w.has(bias_name) else scores
        selected = route_top_k(choice, self.expert_used)
        rw = torch.gather(scores, 1, selected)
        rw = rw / (rw.sum(dim=-1, keepdim=True) + ROUTE_EPS) * self.expert_weights_scale

        exp_norm = w(p + "ffn_exp_out_norm.weight")

        def expert(index: int, rx: torch.Tensor) -> torch.Tensor:
            up = relu_squared(linear(rx, w.expert(p + "ffn_up_exps.weight", index)))
            down = linear(up, w.expert(p + "ffn_down_exps.weight", index))
            return rms_norm(down, exp_norm[index], self.eps)

        routed = mixture(rows, selected, rw, expert)

        sh_up = relu_squared(linear(rows, w(p + "ffn_up_shexp.weight")))
        sh_down = linear(sh_up, w(p + "ffn_down_shexp.weight"))
        shared = rms_norm(sh_down, w(p + "ffn_shexp_out_norm.weight"), self.eps)
        return (routed + shared).reshape(x.shape)

    def hidden(self, tokens: torch.Tensor, taps: tuple[int, ...] = ()) -> tuple[torch.Tensor, list[torch.Tensor]]:
        w = self.weights
        seqlen = tokens.shape[1]
        positions = torch.arange(seqlen, device=tokens.device)
        rotary = ergo_rotary(positions, self.rope_dim, self.rope_base)
        vis_local = visibility(positions, positions, window=self.sliding_window)
        vis_global = visibility(positions, positions)

        h = w.rows("token_embd.weight", tokens)
        tap_set = set(taps)
        captured: dict[int, torch.Tensor] = {}

        for i in range(self.block_count):
            if i in tap_set:
                captured[i] = h
            p = f"blk.{i}."

            # Attention sublayer
            x = rms_norm(h, w(p + "attn_norm.weight"), self.eps)
            q = heads(linear(x, w(p + "attn_q.weight")), self.num_heads)
            k = heads(linear(x, w(p + "attn_k.weight")), self.num_kv_heads)
            v = heads(linear(x, w(p + "attn_v.weight")), self.num_kv_heads)
            q = rms_norm(q, w(p + "attn_q_norm.weight"), self.eps)
            k = rms_norm(k, w(p + "attn_k_norm.weight"), self.eps)

            scale = self.head_dim**-0.5
            if self.is_swa[i]:
                q = rotary.apply_pairs(q)
                k = rotary.apply_pairs(k)
                vis = vis_local
            else:
                if self.global_scale is not None:
                    scale *= float(self.global_scale)
                vis = vis_global

            attn_out = linear(attention(q, k, v, vis, scale), w(p + "attn_output.weight"))
            attn_out = rms_norm(attn_out, w(p + "post_attention_norm.weight"), self.eps)
            h = residual_gate(attn_out, h, w(p + "post_attention_res_scale.weight"))

            # FFN sublayer
            x = rms_norm(h, w(p + "ffn_norm.weight"), self.eps)
            ffn_out = self._feed_forward(i, x)
            ffn_out = rms_norm(ffn_out, w(p + "post_ffw_norm.weight"), self.eps)
            h = residual_gate(ffn_out, h, w(p + "post_ffw_res_scale.weight"))

        h = rms_norm(h, w("output_norm.weight"), self.eps)
        return h, [captured[layer] for layer in taps]
