"""Write real-GGUF PLE and residual-stream fixtures using Magnitude's independent PyTorch reference.

Run with the inference/evaluation/references package and a CPU PyTorch install.
Arguments are an output directory and the ordered target GGUF shard paths.
"""
import sys
from pathlib import Path

import torch
from magnitude_references.families.qwen4exp import Qwen4ExpReference
from magnitude_references.gguf import Package
from magnitude_references.model import Weights

out = Path(sys.argv[1])
package = Package.local([Path(p) for p in sys.argv[2:]])
torch.backends.mkldnn.enabled = False
weights = Weights(package, torch.device("cpu"), cache=True)
model = Qwen4ExpReference(package, weights)
block = model.ngram_layers[0]
# Covers a full convolution window, ring wrap, repeated hashes and the EOS boundary.
tokens = [42, 17, 900, model.reset, 42, 17, 900, model.reset, model.reset, 5, 7, 11, 19, 23, 29, 31]
ids = torch.tensor([tokens])
streams = torch.randn(1, len(tokens), model.streams, model.hidden_size,
                      generator=torch.Generator().manual_seed(1703))
streams[:, 0, 0] = 0
with torch.inference_mode():
    expected = streams + model.ngram(block, streams, ids)
out.mkdir(parents=True, exist_ok=True)
(out / "tokens.txt").write_text(" ".join(map(str, tokens)))
(out / "block.txt").write_text(str(block))
streams.numpy().astype("<f4").tofile(out / "inputs.f32")
expected.numpy().astype("<f4").tofile(out / "expected.f32")

# Exercise the input mix, the injection of a known sublayer output and the
# final readout mix in one chain, starting from the independently computed PLE.
with torch.inference_mode():
    mixed, coeff = model.mix(expected, f"blk.{block}.hc_attn", inject=True)
    branch = torch.cos(streams[..., 0, :])
    scattered = model.scatter(expected, branch, coeff)
    readout, _ = model.mix(scattered, "output_hc", inject=False)
for name, tensor in [("mixed", mixed), ("branch", branch), ("scattered", scattered), ("readout", readout)]:
    tensor.numpy().astype("<f4").tofile(out / f"{name}.f32")
