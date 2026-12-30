import argparse
import contextlib
import io
import json
from pathlib import Path

import torch

from mix_quant.engine import Recipe
from mix_quant.gptq_vq_fix import run_vq_gptq_custom
from mix_quant.index_opt import make_damped_hessian
from mix_quant.index_opt_gs import optimize_indices_gs
from mix_quant.refine import quad_rel_mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cd = Path("cache/module_hessians")
    out = Path("results/screen_gptq_lookup")
    out.mkdir(parents=True, exist_ok=True)

    mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
    # (label, comp_lookup, metric_mode, percdamp)
    configs = [
        ("s16_pd01_base", False, "orig", 0.01),
        ("s16_pd03_base", False, "orig", 0.03),
        ("comp_orig_pd03", True, "orig", 0.03),
        ("comp_invdd_pd03", True, "inv_d", 0.03),
        ("comp_invd2_pd03", True, "inv_d2", 0.03),
        ("comp_none_pd03", True, "none", 0.03),
        ("stale_invd2_pd03", False, "inv_d2", 0.03),
        ("comp_orig_pd01", True, "orig", 0.01),
        ("comp_invd2_pd01", True, "inv_d2", 0.01),
    ]

    jobs = [(mk, cfg) for mk in mkeys for cfg in configs]
    mine = [j for i, j in enumerate(jobs) if i % args.nshard == args.shard]
    print(f"lookup shard {args.shard}/{args.nshard}: {len(mine)} jobs", flush=True)

    Wcache, Hcache = {}, {}
    for mk, (label, comp, metric, pdamp) in mine:
        rp = out / f"{mk}__{label}.json"
        if rp.exists():
            continue
        if mk not in Wcache:
            Wcache[mk] = torch.load(cd / f"{mk}__W.pt", weights_only=True)
            for hk, fn in [("tr", "H_train_wiki"), ("sel", "H_sel"), ("rw", "H_report_wiki"), ("ra", "H_report_agent")]:
                Hcache[(mk, hk)] = torch.load(cd / f"{mk}__{fn}.pt", weights_only=True)
        W = Wcache[mk]
        Htr = Hcache[(mk, "tr")]
        ev = {k: Hcache[(mk, k)].to(dev) for k in ("tr", "sel", "rw", "ra")}
        recipe = Recipe(name=label, scale_n_bits=16, percdamp=pdamp, include_m_step=True, kmeans_iters=100)
        with contextlib.redirect_stdout(io.StringIO()):
            p_gptq, info = run_vq_gptq_custom(
                W, Htr, recipe, dev, comp_lookup=comp, metric_mode=metric, include_m_step=True
            )
        Qg = p_gptq.dequantize(dev, torch.float32)
        m_gptq = {k: quad_rel_mse(Qg, W.to(dev), H) for k, H in ev.items()}
        del Qg

        H_obj = make_damped_hessian(Htr, 0.05)
        p_gs, st = optimize_indices_gs(
            p_gptq, W, H_obj, dev, sweeps=8, shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None
        )
        Qg2 = p_gs.dequantize(dev, torch.float32)
        m_final = {k: quad_rel_mse(Qg2, W.to(dev), H) for k, H in ev.items()}
        hist_m = [h["metrics"] for h in st["history"]]

        rp.write_text(json.dumps({
            "module": mk, "label": label, "comp": comp, "metric": metric, "percdamp": pdamp,
            "gptq_metrics": m_gptq, "gs_metrics": m_final, "gs_history_metrics": hist_m,
            "gptq_seconds": info["gptq_seconds"],
        }, indent=2))
        print(f"DONE {mk} {label}: gptq rw={m_gptq['rw']:.5e} ra={m_gptq['ra']:.5e} -> "
              f"+GS8 rw={m_final['rw']:.5e} ra={m_final['ra']:.5e} sel={m_final['sel']:.5e}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
