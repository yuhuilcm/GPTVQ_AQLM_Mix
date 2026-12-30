# Structural test for the Qwen3.8-27B GPTVQ adaptation.
# Checks: model loads, text backbone paths, Catcher kwargs replay through
# linear-attention and full-attention layers, and a single-layer GPTQ pass.
import os, sys, time
import torch

sys.path.insert(0, "/data/heyingcai/gptvq-quant/gptvq")
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

from qwen import get_qwen, get_text_model
from modelutils import find_layers, DEV
from gptq import GPTQ
from quant import Quantizer
from vq_quant import VQQuantizer

MODEL = "/data/heyingcai/gptvq-quant/models/Qwen3.8-27B"

t0 = time.time()
model = get_qwen(MODEL)
model.eval()
print(f"[{time.time()-t0:.0f}s] loaded {model.__class__.__name__}, dtype={next(iter(model.parameters())).dtype}")

text = get_text_model(model)
print("text backbone:", text.__class__.__name__, "| layers:", len(text.layers))

# one layer of each flavour
for idx in [0, 1, 3]:
    layer = text.layers[idx]
    kinds = [n for n, _ in layer.named_children()]
    print(f"layer {idx}: submodules={kinds}")

dev = DEV
use_cache = model.config.use_cache
model.config.use_cache = False
if hasattr(model.config, "text_config"):
    model.config.text_config.use_cache = False

layers = text.layers
text.embed_tokens = text.embed_tokens.to(dev)
layers[0] = layers[0].to(dev)

inps = torch.zeros((1, model.seqlen, model.config.hidden_size),
                   dtype=next(iter(model.parameters())).dtype, device=dev)
cache = {"i": 0}

import torch.nn as nn

class Catcher(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, inp, **kwargs):
        inps[cache["i"]] = inp
        cache["i"] += 1
        cache["kwargs"] = kwargs
        raise ValueError

layers[0] = Catcher(layers[0])
ids = torch.randint(0, 1000, (1, model.seqlen), device=dev)
try:
    model(ids)
except ValueError:
    pass
layers[0] = layers[0].module
print("captured kwargs:", sorted(cache["kwargs"].keys()))
layer_kwargs = cache["kwargs"]

# replay through layer types 0 (linear attn), 3 (full attn), 63 (full attn)
for idx in [0, 3, 63]:
    layer = layers[idx].to(dev)
    with torch.no_grad():
        out = layer(inps[0].unsqueeze(0), **layer_kwargs)[0]
    assert torch.isfinite(out).all(), f"non-finite output at layer {idx}"
    lt = getattr(model.config, "layer_types", None) or model.config.text_config.layer_types
    print(f"layer {idx} ({lt[idx]}): out {tuple(out.shape)} finite OK")
    layers[idx] = layer.cpu()
    del layer
    torch.cuda.empty_cache()

# single GPTQ pass on layer 0 mlp.down_proj with real Hessian
layer = layers[0].to(dev)
full = find_layers(layer)
print("layer 0 nn.Linear:", sorted(full.keys()))
name = "mlp.down_proj"
gptq = GPTQ(full[name])
gptq.quantizer = VQQuantizer(vq_dim=2, kmeans_iters=3, assignment_chunk_size=1024)
gptq.quantizer.configure(4, perchannel=True, sym=False, mse=False)

def add_batch(g):
    def tmp(_, inp, out):
        g.add_batch(inp[0].data, out.data)
    return tmp

h = full[name].register_forward_hook(add_batch(gptq))
with torch.no_grad():
    layer(inps[0].unsqueeze(0), **layer_kwargs)
h.remove()
w_before = full[name].weight.data.clone()
gptq.fasterquant(percdamp=0.01, groupsize=65536, use_vq=True)
w_after = full[name].weight.data
assert torch.isfinite(w_after).all()
err = (w_after.float() - w_before.float()).abs().mean().item()
print(f"GPTQ VQ pass on layer0.mlp.down_proj OK, mean|delta w|={err:.5f}")
layers[0] = layer.cpu()
model.config.use_cache = use_cache
print(f"ALL STRUCTURAL TESTS PASSED [{time.time()-t0:.0f}s]")
