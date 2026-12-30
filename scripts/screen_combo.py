import argparse, contextlib, io, json
from pathlib import Path
import torch
from mix_quant.engine import Recipe
from mix_quant.gptq_vq_fix import run_vq_gptq_custom
from mix_quant.index_opt import make_damped_hessian
from mix_quant.index_opt_gs import optimize_indices_gs
from mix_quant.refine import quad_rel_mse

ap = argparse.ArgumentParser()
ap.add_argument("--shard", type=int, default=0)
ap.add_argument("--nshard", type=int, default=3)
args = ap.parse_args()
dev = torch.device("cuda:0")
cd = Path("cache/module_hessians")
bc_dir = Path("cache/combo_gptq_bases")
bc_dir.mkdir(parents=True, exist_ok=True)
out = Path("results/screen_combo")
out.mkdir(parents=True, exist_ok=True)

mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
gptq_cfgs = {
    "comp_invd2_pd03": (True, "inv_d2", 0.03),
    "stale_invd2_pd03": (False, "inv_d2", 0.03),
    "base_pd03": (False, "orig", 0.03),
}
gs_cfgs = [
    ("gs_d08_s16", 0.08, 16),
    ("gs_d10_s16", 0.10, 16),
    ("gs_d15_s16", 0.15, 16),
]
jobs = [(mk, gk, gc) for mk in mkeys for gk in gptq_cfgs for gc in gs_cfgs]
mine = [j for i, j in enumerate(jobs) if i % args.nshard == args.shard]
print(f"combo shard {args.shard}: {len(mine)} jobs", flush=True)

for mk, gk, (glabel, gdamp, gsw) in mine:
    rp = out / f"{mk}__{gk}__{glabel}.json"
    if rp.exists():
        continue
    comp, metric, pdamp = gptq_cfgs[gk]
    cache_f = bc_dir / f"{mk}__{gk}.pt"
    if not cache_f.exists():
        W = torch.load(cd / f"{mk}__W.pt", weights_only=True)
        Htr = torch.load(cd / f"{mk}__H_train_wiki.pt", weights_only=True)
        recipe = Recipe(name=gk, scale_n_bits=16, percdamp=pdamp, include_m_step=True, kmeans_iters=100)
        with contextlib.redirect_stdout(io.StringIO()):
            pg, _ = run_vq_gptq_custom(W, Htr, recipe, dev, comp_lookup=comp, metric_mode=metric, include_m_step=True)
        torch.save(pg, cache_f)
        del pg
        torch.cuda.empty_cache()

    W = torch.load(cd / f"{mk}__W.pt", weights_only=True)
    ev = {k: torch.load(cd / f"{mk}__{fn}.pt", weights_only=True).to(dev) for k, fn in
          [("tr", "H_train_wiki"), ("sel", "H_sel"), ("rw", "H_report_wiki"), ("ra", "H_report_agent")]}
    packed0 = torch.load(cache_f, weights_only=False)
    H_obj = make_damped_hessian(ev["tr"].cpu(), gdamp)
    packed, st = optimize_indices_gs(packed0, W, H_obj, dev, sweeps=gsw, shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None)
    Q = packed.dequantize(dev, torch.float32)
    m = {k: quad_rel_mse(Q, W.to(dev), H) for k, H in ev.items()}
    rp.write_text(json.dumps({"module": mk, "gptq_variant": gk, "gs_variant": glabel, "metrics": m,
                              "history_metrics": [h["metrics"] for h in st["history"]]}, indent=2))
    print(f"DONE {mk} {gk} {glabel}: rw={m['rw']:.5e} ra={m['ra']:.5e} sel={m['sel']:.5e}", flush=True)
    del packed, W, ev, H_obj
    torch.cuda.empty_cache()
