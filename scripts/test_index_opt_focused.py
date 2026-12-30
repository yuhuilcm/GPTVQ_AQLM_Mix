import json, time
from pathlib import Path
import torch
from mix_quant.index_opt import optimize_indices_hessian, make_damped_hessian
from mix_quant.refine import quad_rel_mse

import sys
dev = torch.device(sys.argv[1])
shard = int(sys.argv[2])
nshard = int(sys.argv[3])
cd = Path("cache/module_hessians")
bc = Path("cache/gptq_bases_idxopt")
out = Path("results/index_opt_focused")
out.mkdir(parents=True, exist_ok=True)

mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
cfgs = [
    ("wiki_d0_s4", "H_train_wiki", 0.0, 4),
    ("wiki_d01_s4", "H_train_wiki", 0.01, 4),
    ("wiki_d05_s8", "H_train_wiki", 0.05, 8),
    ("wiki_d2_s4", "H_train_wiki", 0.2, 4),
    ("w75m25_d05_s4", "mix75", 0.05, 4),
]
bases = ["s4_wiki", "s16_wiki"]
jobs = [(mk, b, c) for mk in mkeys for b in bases for c in cfgs]
mine = [j for i, j in enumerate(jobs) if i % nshard == shard]
print(f"focused shard {shard}: {len(mine)} jobs", flush=True)
Hcache = {}
for mk, b, (cn, hname, damp, sw) in mine:
    rp = out / f"{mk}__{b}__{cn}.json"
    if rp.exists():
        continue
    W = torch.load(cd / f"{mk}__W.pt", weights_only=True)
    Htr = torch.load(cd / f"{mk}__{hname if hname.startswith('H_') else 'H_train_wiki'}.pt", weights_only=True) if hname != "mix75" else None
    if hname == "mix75":
        Hw = torch.load(cd / f"{mk}__H_train_wiki.pt", weights_only=True)
        Ha = torch.load(cd / f"{mk}__H_train_agent.pt", weights_only=True)
        Htr = 0.75 * Hw + 0.25 * Ha
    packed = torch.load(bc / f"{mk}__{b}.pt", weights_only=False)
    ev = {}
    for k, fn in [("sel", "H_sel"), ("rw", "H_report_wiki"), ("ra", "H_report_agent")]:
        if (mk, fn) not in Hcache:
            Hcache[(mk, fn)] = torch.load(cd / f"{mk}__{fn}.pt", weights_only=True).to(dev)
        ev[k] = Hcache[(mk, fn)]
    H_obj = make_damped_hessian(Htr, damp)
    cand, st = optimize_indices_hessian(packed, W, H_obj, dev, sweeps=sw, select_key=None, eval_hessians=ev, log=lambda s: None)
    Q = cand.dequantize(dev, torch.float32)
    m = {k: quad_rel_mse(Q, W.to(dev), v) for k, v in ev.items()}
    rp.write_text(json.dumps({"module": mk, "base": b, "variant": cn, "metrics": m, "history": [h["metrics"] for h in st["history"]]}, indent=2))
    print("DONE", mk, b, cn, m, flush=True)
