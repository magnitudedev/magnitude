"""Reference QSA visibility, GDN carry and quantized row fixtures from the actual split package."""
import sys
from pathlib import Path
import numpy as np
import torch
from magnitude_references.gguf import Package, TensorInfo, dequantize
from magnitude_references.families.qwen35 import causal_conv
from magnitude_references.families.qwen4exp import Qwen4ExpReference
from magnitude_references.model import Weights, Rotary, default_inv_freq, linear, visibility, silu, l2_normalize
from qwen4_model_reference import save

out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
package = Package.local([Path(arg) for arg in sys.argv[2:]])
torch.set_num_threads(8)
torch.backends.mkldnn.enabled = False
model = Qwen4ExpReference(package, Weights(package, torch.device("cpu"), cache=True))
w = model.weights
seen = set()
with (out / "rows.txt").open("w") as shapes:
    for name in package.location:
        t = package.info(name)
        if t.type in seen or len(t.shape)<2:
            continue
        seen.add(t.type)
        width = t.shape[0]
        count = int(np.prod(t.shape[1:]))
        picks = [0, count//2, count-1]
        data = w.stored(name, np.asarray(picks)).copy()
        data.tofile(out / f"row-{t.type.value}.bin")
        dequantize(TensorInfo(name, (width,len(picks)), t.type, 0), data.reshape(-1)).astype("<f4").tofile(out / f"row-{t.type.value}.f32")
        print(t.type.value, width, name, file=shapes)

ids = torch.tensor([[42,17,900,5,710,17,900]])
streams = w.rows("token_embd.weight",ids)[...,None,:].expand(-1,-1,model.streams,-1)
x,c = model.mix(streams,"blk.0.hc_attn",True)
qkv = linear(x,model.qkv_weight(0,"attn_qkv.weight"))
mixed = silu(causal_conv(qkv, model.qkv_weight(0,"ssm_conv1d.weight")))
ks = model.k_heads*model.k_width
kh, per, width = model.k_heads,model.per_k,model.k_width
def stored_heads(x):
    return x.unflatten(0,(kh,per)).transpose(0,1).flatten(0,1)
history = []
states = []
state = torch.zeros(model.v_heads,model.v_width,width)
a = model.head_rows(0,"ssm_a")
beta = linear(x, model.head_rows(0,"ssm_beta.weight")).sigmoid()[0]
g = a * torch.nn.functional.softplus(linear(x,model.head_rows(0,"ssm_alpha.weight")) + model.head_rows(0,"ssm_dt.bias"))
for pos, row in enumerate(mixed[0]):
    k = l2_normalize(row[ks:2*ks].reshape(kh,width)).repeat_interleave(per, dim=0)
    v = row[2*ks:].view(model.v_heads,model.v_width)
    state = state * g[0,pos,:,None,None].exp()
    change = (v - (state @ k.unsqueeze(-1)).squeeze(-1)) * beta[pos,:,None]
    state = state + change[:,:,None] * k[:,None,:]
    states.append(stored_heads(state))
    projected = qkv[0,pos]
    history.append(torch.cat((projected[:2*ks],stored_heads(projected[2*ks:].reshape(model.v_heads,-1)).flatten())))
save(out/"history.f32",torch.stack(history))
save(out/"state.f32",torch.stack(states))
x,_=model.mix(model.scatter(streams,model.delta_net(0,x),c),"blk.0.hc_ffn",True)
p="blk.0."
shared=linear(silu(linear(x,w(p+"ffn_gate_shexp.weight"))) * linear(x,w(p+"ffn_up_shexp.weight")),w(p+"ffn_down_shexp.weight"))
shared*=linear(x,w(p+"ffn_gate_inp_shexp.weight").reshape(1,-1)).sigmoid()
save(out/"shared.f32",shared)
print("GDN reference ready",flush=True)

# The last row has a zero query. All index scores then tie, including at a nonempty tail.
lengths=[1,2047,2048,2049,2051,2052,2053]
N=lengths[-1]
x=torch.randn(1,N,model.hidden_size,generator=torch.Generator().manual_seed(817))
x[:,-1]=0
pos=torch.arange(N)
rot=Rotary.build(pos,default_inv_freq(model.rope_base,model.rope_dim))
mask=model.selection(3,x,rot,pos,visibility(pos,pos))
y=model.self_attention(3,x,rot,mask)
save(out/"qsa-input.f32",x)
for n in lengths:
    save(out/f"qsa-{n}.f32",y[0,n-1])
    mask[0,n-1,:n].numpy().astype("u1").tofile(out/f"mask-{n}.bin")
print("QSA reference dropped rows", {n: int((~mask[0,n-1,:n]).sum()) for n in lengths},flush=True)
