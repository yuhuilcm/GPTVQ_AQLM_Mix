import argparse, json
from pathlib import Path
import torch
from mix_quant.index_opt import make_damped_hessian, optimize_indices_hessian
from mix_quant.index_opt_gs import optimize_indices_gs
from mix_quant.refine import quad_rel_mse

ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=3)
args = ap.parse_args()
dev = torch.device("cuda:0")
cd, bc = Path("cache/module_hessians"), Path("cache/gptq_bases_idxopt")
out = Path("results/screen_gs_pareto")
out.mkdir(parents=True, exist_ok=True)
mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
configs = [
    ("jacobi_d10_s16", "s16_wiki", "jacobi", 0.1, 16),
    ("gs_d08_s16", "s16_wiki", "gs", 0.08, 16),
    ("gs_d10_s16", "s16_wiki", "gs", 0.1, 16),
    ("gs_d15_s16", "s16_wiki", "gs", 0.15, 16),
    ("gs_d20_s16", "s16_wiki", "gs", 0.2, 16),
    ("gs_d10_s24", "s16_wiki", "gs", 0.1, 24),
    ("gs_d15_s24", "s16_wiki", "gs", 0.15, 24),
    ("gs_s4base_d10_s16", "s4_wiki", "gs", 0.1, 16),
    ("gs_s4base_d05_s16", "s4_wiki", "gs", 0.05, 16),
]
jobs = [(mk, c) for mk in mkeys for c in configs]
mine = [j for i, j in enumerate(jobs) if i % args.nshard == args.shard]
for mk, (label, bname, kind, damp, sw) in mine:
    rp = out / f"{mk}__{label}.json"
    if rp.exists():
        continue
    W = torch.load(cd / f"{mk}__W.pt", weights_only=True)
    ev = {k: torch.load(cd / f"{mk}__{fn}.pt", weights_only=True).to(dev) for k, fn in
          [("tr", "H_train_wiki"), ("sel", "H_sel"), ("rw", "H_report_wiki"), ("ra", "H_report_agent")]}
    packed0 = torch.load(bc / f"{mk}__{bname}.pt", weights_only=False)
    base_Q = packed0.dequantize(dev, torch.float32)
    base_m = {k: quad_rel_mse(base_Q, W.to(dev), H) for k, H in ev.items()}
    del base_Q
    H_obj = make_damped_hessian(ev["tr"].cpu(), damp)
    if kind == "gs":
        packed, st = optimize_indices_gs(packed0, W, H_obj, dev, sweeps=sw, shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None)
    else:
        packed, st = optimize_indices_hessian(packed0, W, H_obj, dev, sweeps=sw, chunk_pairs=32, shuffle=True, seed=0, select_key=None, eval_hessians=ev, log=lambda s: None)
    Q = packed.dequantize(dev, torch.float32)
    m = {k: quad_rel_mse(Q, W.to(dev), H) for k, H in ev.items()}
    rp.write_text(json.dumps({"module": mk, "label": label, "base_metrics": base_m, "metrics": m,
                              "history_metrics": [h["metrics"] for h in st["history"]]}, indent=2))
    print(f"DONE {mk} {label}: rw_ratio={m['rw']/base_m['rw']:.4f} ra_ratio={m['ra']/base_m['ra']:.4f}", flush=True)
    del H_obj, packed, W
    torch.cuda.empty_cache()
