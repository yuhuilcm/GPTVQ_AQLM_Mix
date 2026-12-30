import argparse
import json
from pathlib import Path

import torch

from mix_quant.index_opt import make_damped_hessian, optimize_indices_hessian
from mix_quant.index_opt_gs import optimize_indices_gs, reindex_gptq_frozen_cs
from mix_quant.refine import quad_rel_mse


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshard", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    dev = torch.device(args.device)
    cd = Path("cache/module_hessians")
    bc = Path("cache/gptq_bases_idxopt")
    out = Path("results/screen_gs_modules")
    out.mkdir(parents=True, exist_ok=True)

    mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]

    # (label, base_name, kind, kwargs)
    configs = [
        ("base", "s16_wiki", "base", {}),
        ("jacobi_d05_s8", "s16_wiki", "jacobi", dict(damp=0.05, sweeps=8)),
        ("gs_d05_s8", "s16_wiki", "gs", dict(damp=0.05, sweeps=8)),
        ("gs_d02_s8", "s16_wiki", "gs", dict(damp=0.02, sweeps=8)),
        ("gs_d10_s8", "s16_wiki", "gs", dict(damp=0.1, sweeps=8)),
        ("gs_anneal_s8", "s16_wiki", "gs_anneal", dict(sched=[0.2, 0.1, 0.05, 0.05, 0.02, 0.02, 0.01, 0.01])),
        ("gs_d05_s16", "s16_wiki", "gs", dict(damp=0.05, sweeps=16)),
        ("reidx_invd2_d01", "s16_wiki", "reindex", dict(percdamp=0.01, metric_mode="inv_d2")),
        ("reidx_invd_d01", "s16_wiki", "reindex", dict(percdamp=0.01, metric_mode="inv_d")),
        ("reidx_none_d01", "s16_wiki", "reindex", dict(percdamp=0.01, metric_mode="none")),
        ("reidx_invd2_d01_gs4", "s16_wiki", "reindex_gs", dict(percdamp=0.01, metric_mode="inv_d2", damp=0.05, sweeps=4)),
        ("reidx_invd2_d003_gs8", "s16_wiki", "reindex_gs", dict(percdamp=0.003, metric_mode="inv_d2", damp=0.05, sweeps=8)),
        ("gs_s4base_d05_s8", "s4_wiki", "gs", dict(damp=0.05, sweeps=8)),
    ]

    jobs = [(mk, cfg) for mk in mkeys for cfg in configs]
    mine = [j for i, j in enumerate(jobs) if i % args.nshard == args.shard]
    print(f"shard {args.shard}/{args.nshard}: {len(mine)} jobs", flush=True)

    Hcache = {}
    Wcache = {}
    for mk, (label, bname, kind, kw) in mine:
        rp = out / f"{mk}__{label}.json"
        if rp.exists():
            continue
        if mk not in Wcache:
            Wcache[mk] = torch.load(cd / f"{mk}__W.pt", weights_only=True).to(dev)
            for hk, fn in [("tr", "H_train_wiki"), ("sel", "H_sel"), ("rw", "H_report_wiki"), ("ra", "H_report_agent")]:
                Hcache[(mk, hk)] = torch.load(cd / f"{mk}__{fn}.pt", weights_only=True).to(dev)
        W = Wcache[mk]
        ev = {k: Hcache[(mk, k)] for k in ("tr", "sel", "rw", "ra")}
        packed0 = torch.load(bc / f"{mk}__{bname}.pt", weights_only=False)
        base_Q = packed0.dequantize(dev, torch.float32)
        base_m = {k: quad_rel_mse(base_Q, W, H) for k, H in ev.items()}
        del base_Q

        packed = packed0
        history = None
        if kind == "jacobi":
            H_obj = make_damped_hessian(ev["tr"].cpu(), kw["damp"]).to(dev)
            packed, st = optimize_indices_hessian(
                packed0, W.cpu(), H_obj.cpu(), dev, sweeps=kw["sweeps"],
                chunk_pairs=32, shuffle=True, seed=0, select_key=None,
                eval_hessians=ev, log=lambda s: None,
            )
            history = st["history"]
            del H_obj
        elif kind in ("gs", "gs_anneal"):
            H_cpu = ev["tr"].cpu()
            if kind == "gs":
                H_obj = make_damped_hessian(H_cpu, kw["damp"])
                packed, st = optimize_indices_gs(
                    packed0, W.cpu(), H_obj, dev, sweeps=kw["sweeps"],
                    shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None,
                )
            else:
                packed, st = optimize_indices_gs(
                    packed0, W.cpu(), H_cpu, dev, sweeps=len(kw["sched"]),
                    damp_schedule=kw["sched"], shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None,
                )
            history = st["history"]
            del H_cpu
        elif kind == "reindex":
            packed, _ = reindex_gptq_frozen_cs(
                packed0, W, ev["tr"], dev, percdamp=kw["percdamp"], metric_mode=kw["metric_mode"],
            )
        elif kind == "reindex_gs":
            packed, _ = reindex_gptq_frozen_cs(
                packed0, W, ev["tr"], dev, percdamp=kw["percdamp"], metric_mode=kw["metric_mode"],
            )
            H_obj = make_damped_hessian(ev["tr"].cpu(), kw["damp"])
            packed, st = optimize_indices_gs(
                packed, W.cpu(), H_obj, dev, sweeps=kw["sweeps"],
                shuffle=True, seed=0, eval_hessians=ev, log=lambda s: None,
            )
            history = st["history"]
            del H_obj

        Q = packed.dequantize(dev, torch.float32)
        m = {k: quad_rel_mse(Q, W, H) for k, H in ev.items()}
        hist_m = [h["metrics"] for h in history] if history else None
        rp.write_text(json.dumps({
            "module": mk, "label": label, "base": bname, "config": {"kind": kind, "kw": kw},
            "base_metrics": base_m, "metrics": m, "history_metrics": hist_m,
        }, indent=2))
        print(f"DONE {mk} {label}: base rw={base_m['rw']:.6e} ra={base_m['ra']:.6e} -> "
              f"rw={m['rw']:.6e} ra={m['ra']:.6e} tr={m['tr']:.6e} sel={m['sel']:.6e}", flush=True)
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
