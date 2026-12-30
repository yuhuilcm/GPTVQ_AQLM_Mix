import json, sys
from pathlib import Path
import torch
from torch import nn
from mix_quant.engine import Recipe, quantize_linear_from_hessian
from mix_quant.refine import quad_rel_mse

dev = torch.device("cuda:0")
cd = Path("cache/module_hessians")
out = Path("results/percdamp_modules")
out.mkdir(parents=True, exist_ok=True)
mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
for damp in [0.001, 0.005, 0.03, 0.1]:
    for mk in mkeys:
        rp = out / f"{mk}__s16_d{damp}.json"
        if rp.exists():
            continue
        W = torch.load(cd / f"{mk}__W.pt", weights_only=True)
        Htr = torch.load(cd / f"{mk}__H_train_wiki.pt", weights_only=True)
        Hsel = torch.load(cd / f"{mk}__H_sel.pt", weights_only=True)
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False)
        lin.weight.data = W.to(torch.bfloat16)
        r = Recipe(name=f"s16_d{damp}", scale_n_bits=16, include_m_step=True, percdamp=damp, refine_steps=0)
        packed, _, _ = quantize_linear_from_hessian(lin, Htr, Hsel, r, dev, log=lambda s: None)
        Q = packed.dequantize(dev, torch.float32)
        Wd = W.to(dev)
        m = {k: quad_rel_mse(Q, Wd, torch.load(cd / f"{mk}__{fn}.pt", weights_only=True).to(dev))
             for k, fn in [("rw", "H_report_wiki"), ("ra", "H_report_agent"), ("sel", "H_sel")]}
        rp.write_text(json.dumps({"damp": damp, "module": mk, "metrics": m}))
        print("DONE", damp, mk, m, flush=True)
