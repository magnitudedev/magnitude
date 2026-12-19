from types import SimpleNamespace

import pytest
import torch

from magnitude_references.families import qwen35
from magnitude_references.gguf import Package


def recurrence(q, k, v, g, beta):
    """The gated delta rule token by token (its definition)."""
    batch, steps, heads, width = k.shape
    state = torch.zeros(batch, heads, width, v.shape[-1], dtype=torch.float64)
    out = []
    for t in range(steps):
        state = state * g[:, t].exp()[..., None, None]
        delta = (v[:, t] - torch.einsum("bhkv,bhk->bhv", state, k[:, t])) * beta[:, t, :, None]
        state = state + k[:, t, :, :, None] * delta[:, :, None, :]
        out.append(torch.einsum("bhkv,bhk->bhv", state, q[:, t]))
    return torch.stack(out, dim=1)


@pytest.mark.parametrize("steps", [1, 63, 64, 150])
def test_chunked_gated_delta_is_the_recurrence(steps: int) -> None:
    generator = torch.Generator().manual_seed(steps)
    shape = (2, steps, 3)
    q = torch.nn.functional.normalize(torch.randn(*shape, 16, generator=generator), dim=-1) / 4
    k = torch.nn.functional.normalize(torch.randn(*shape, 16, generator=generator), dim=-1)
    v = torch.randn(*shape, 8, generator=generator)
    g = -torch.rand(*shape, generator=generator) * 2
    beta = torch.rand(*shape, generator=generator)
    expected = recurrence(*(x.double() for x in (q, k, v, g, beta)))
    torch.testing.assert_close(qwen35.gated_delta(q, k, v, g, beta).double(), expected, rtol=1e-4, atol=1e-5)


def test_grouped_inverts_the_converter_reorder() -> None:
    """The converter's `_reorder_v_heads` (grouped -> tiled), then `grouped`, is the identity."""
    k_heads, per_k, width = 2, 3, 4
    original = torch.arange(k_heads * per_k * width * 5).reshape(k_heads * per_k * width, 5)
    tiled = original.reshape(k_heads, per_k, width, 5).permute(1, 0, 2, 3).reshape(original.shape)
    assert torch.equal(qwen35.grouped(tiled, 0, k_heads, per_k, width), original)


class _Header:
    architecture = "qwen35moe"
    key = Package.key

    def __init__(self, keys: dict):
        self.metadata = {f"{self.architecture}.{k}": SimpleNamespace(value=v) for k, v in keys.items()}


class _Weights:
    def __init__(self, tensors: dict[str, torch.Tensor]):
        self._tensors = tensors

    def __call__(self, name: str) -> torch.Tensor:
        return self._tensors[name]

    def has(self, name: str) -> bool:
        return name in self._tensors

    def shape(self, name: str) -> tuple[int, ...]:
        return tuple(self._tensors[name].shape)

    def expert(self, name: str, index: int) -> torch.Tensor:
        return self._tensors[name][index]


def _routed_reference(shared_gate_weight: torch.Tensor) -> qwen35.Qwen35Reference:
    g = torch.Generator().manual_seed(42)
    h, e, f, sf, heads, kv, d = 8, 2, 6, 6, 2, 1, 4
    keys = {
        "block_count": 1, "embedding_length": h, "attention.head_count": heads, "attention.head_count_kv": kv,
        "attention.key_length": d, "attention.value_length": d, "rope.dimension_count": 2, "rope.freq_base": 10000.0,
        "attention.layer_norm_rms_epsilon": 1e-6, "full_attention_interval": 1, "ssm.conv_kernel": 4,
        "ssm.state_size": 4, "ssm.group_count": 1, "ssm.time_step_rank": 2, "ssm.inner_size": 8,
        "expert_count": e, "expert_used_count": 1, "expert_feed_forward_length": f,
        "expert_shared_feed_forward_length": sf, "context_length": 32,
    }
    p = "blk.0."
    tensors = {
        "token_embd.weight": torch.randn(16, h, generator=g),
        "output_norm.weight": torch.ones(h),
        p + "attn_norm.weight": torch.ones(h),
        p + "post_attention_norm.weight": torch.ones(h),
        p + "attn_q.weight": torch.randn(2 * heads * d, h, generator=g),
        p + "attn_k.weight": torch.randn(kv * d, h, generator=g),
        p + "attn_v.weight": torch.randn(kv * d, h, generator=g),
        p + "attn_output.weight": torch.randn(h, heads * d, generator=g),
        p + "attn_q_norm.weight": torch.ones(d),
        p + "attn_k_norm.weight": torch.ones(d),
        p + "ffn_gate_inp.weight": torch.randn(e, h, generator=g),
        p + "ffn_gate_exps.weight": torch.randn(e, f, h, generator=g),
        p + "ffn_up_exps.weight": torch.randn(e, f, h, generator=g),
        p + "ffn_down_exps.weight": torch.randn(e, h, f, generator=g),
        p + "ffn_gate_shexp.weight": torch.randn(sf, h, generator=g),
        p + "ffn_up_shexp.weight": torch.randn(sf, h, generator=g),
        p + "ffn_down_shexp.weight": torch.randn(h, sf, generator=g),
        p + "ffn_gate_inp_shexp.weight": shared_gate_weight,
    }
    return qwen35.Qwen35Reference(_Header(keys), _Weights(tensors))


def test_shared_expert_gate_accepts_1d_and_2d_weights() -> None:
    """`ffn_gate_inp_shexp.weight` may be stored as [H] or [1, H]; both must give identical forward and HF weights."""
    g = torch.Generator().manual_seed(7)
    gate_1d = torch.randn(8, generator=g)
    gate_2d = gate_1d.reshape(1, 8)
    x = torch.randn(2, 3, 8, generator=g)

    ref_1d = _routed_reference(gate_1d)
    ref_2d = _routed_reference(gate_2d)

    out_1d = ref_1d.feed_forward(0, x)
    out_2d = ref_2d.feed_forward(0, x)
    assert torch.equal(out_1d, out_2d)

    hf_1d = ref_1d.hf_parameters()["model.layers.0.mlp.shared_expert_gate.weight"]
    hf_2d = ref_2d.hf_parameters()["model.layers.0.mlp.shared_expert_gate.weight"]
    assert hf_1d.shape == (1, 8)
    assert hf_2d.shape == (1, 8)
    assert torch.equal(hf_1d, hf_2d)
