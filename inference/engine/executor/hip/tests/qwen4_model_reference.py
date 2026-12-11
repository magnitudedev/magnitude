"""Build HIP decoder fixtures from the independent FP32 CPU graph and GGUF rows."""
import argparse
from pathlib import Path

import torch
from magnitude_references.families.qwen4exp import Qwen4ExpReference
from magnitude_references.gguf import Package
from magnitude_references.model import Rotary, Weights, default_inv_freq, linear, visibility

def save(path, tensor):
    tensor.detach().contiguous().numpy().astype("<f4").tofile(path)

@torch.inference_mode()
def generate(package, out, prompt, following):
    out.mkdir(parents=True, exist_ok=True)
    (out / "prompt.txt").write_text(" ".join(map(str, prompt)))
    model = Qwen4ExpReference(package, Weights(package, torch.device("cpu"), cache=False))
    w = model.weights
    ids = torch.tensor([prompt + following])
    positions = torch.arange(ids.shape[1])
    rotary = Rotary.build(positions, default_inv_freq(model.rope_base, model.rope_dim))
    visible = visibility(positions, positions)
    streams = w.rows("token_embd.weight", ids)[..., None, :].expand(-1, -1, model.streams, -1)
    for layer in range(model.block_count):
        prefix = f"blk.{layer}."
        if layer in model.ngram_layers:
            streams = streams + model.ngram(layer, streams, ids)
        x, coeff = model.mix(streams, prefix + "hc_attn", True)
        if layer == 0:
            save(out / "embedding.f32", streams)
            save(out / "mix.f32", x)
            save(out / "qkv.f32", linear(x, model.qkv_weight(layer, "attn_qkv.weight"))[..., :model.k_heads*model.k_width*2])
        branch = (model.selected_attention(layer, x, rotary, positions, visible)
                  if model.is_attention(layer) else model.delta_net(layer, x))
        if layer == 0:
            save(out / "delta.f32", branch)
        streams = model.scatter(streams, branch, coeff)
        x, coeff = model.mix(streams, prefix + "hc_ffn", True)
        if layer == 0:
            logits = linear(x, w(prefix + "ffn_gate_inp.weight"))
            top, choices = logits.sort(descending=True, stable=True)
            top = top[..., :model.experts_used]
            choices[..., :model.experts_used].numpy().astype("<u4").tofile(out / "ids.u32")
            save(out / "weights.f32", top.softmax(dim=-1))
        branch = model.feed_forward(layer, x)
        streams = model.scatter(streams, branch, coeff)
        if layer == 0:
            save(out / "ffn.f32", branch)
            save(out / "block.f32", streams)
        print(f"reference block {layer}", flush=True)
    final, _ = model.mix(streams, "output_hc", False)
    logits = linear(final[:, len(prompt)-1:], w("token_embd.weight" if model.tied else "output.weight"))[0]
    for i, row in enumerate(logits):
        save(out / f"ref-{i}.f32", row)
    (out / "following.txt").write_text(" ".join(map(str, following)))
    print("FP32 greedy", logits.argmax(-1).tolist(), flush=True)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--mini", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.backends.mkldnn.enabled = False
    package = Package.local(args.shards)
    if args.mini:
        from magnitude_references import synthetic
        from unittest.mock import patch
        case = next(c for c in synthetic.CASES if c.name == "qwen4exp-streams")
        args.out.mkdir(parents=True, exist_ok=True)
        with patch.object(synthetic, "template", return_value=package.metadata):
            fixture = case.build(case)
        path = args.out / "tiny.gguf"
        fixture.write(path)
        generate(Package.local([path]), args.out, [42, 17, 9, 7, 5, 0, 8, 3, 42, 4, 2, 13], [11, 22, 33])
    else:
        generate(package, args.out, [42, 17, 900, 5], [710, 17, 900])
