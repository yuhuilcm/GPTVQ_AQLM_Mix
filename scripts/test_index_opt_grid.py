import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from mix_quant.engine import Recipe, quantize_linear_from_hessian
from mix_quant.index_opt import optimize_indices_hessian, make_damped_hessian
from mix_quant.refine import quad_rel_mse

BASES = [
    ("s4_wiki", "wiki", 4, True),
    ("s16_wiki", "wiki", 16, True),
    ("s16_wiki_nomstep", "wiki", 16, False),
    ("s16_mix", "mix", 16, True),
]

IDX_CFGS = [
    ("none", None, 0.0, 0),
    ("idx_wiki_d05_s4", "wiki", 0.05, 4),
    ("idx_mix_d05_s4", "mix", 0.05, 4),
    ("idx_mix_d2_s4", "mix", 0.2, 4),
    ("idx_mix_d5_s4", "mix", 0.5, 4),
    ("idx_mix_d2_s8", "mix", 0.2, 8),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--out-dir", default="/data/yuhui/soft/GPTVQ_AQLM_Mix/results/index_opt_grid")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/cache/module_hessians")
    base_cache = Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/cache/gptq_bases_idxopt")
    base_cache.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    mkeys = ["L0__linear_attn_in_proj_qkv", "L0__mlp_down_proj", "L3__self_attn_o_proj"]
    jobs = [(mk, b) for mk in mkeys for b in BASES]
    my_jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"Shard {args.shard}: {len(my_jobs)} base jobs on {args.device}", flush=True)

    for mk, (bname, cal, snb, mstep) in my_jobs:
        t0 = time.time()
        W = torch.load(cache_dir / f"{mk}__W.pt", weights_only=True)
        Htr_cal = torch.load(cache_dir / f"{mk}__H_train_{cal}.pt", weights_only=True)
        Hsel = torch.load(cache_dir / f"{mk}__H_sel.pt", weights_only=True)
        Hrw = torch.load(cache_dir / f"{mk}__H_report_wiki.pt", weights_only=True)
        Hra = torch.load(cache_dir / f"{mk}__H_report_agent.pt", weights_only=True)
        ev = {"sel": Hsel, "rep_wiki": Hrw, "rep_agent": Hra}

        bpath = base_cache / f"{mk}__{bname}.pt"
        lin = nn.Linear(W.shape[1], W.shape[0], bias=False)
        lin.weight.data = W.to(torch.bfloat16).clone()
        r = Recipe(
            name=bname,
            scale_n_bits=snb,
            include_m_step=mstep,
            refine_steps=0,
        )
        packed, orig_w, info = quantize_linear_from_hessian(lin, Htr_cal, Hsel, r, dev, log=lambda s: None)
        torch.save(packed, bpath)

        H_opt_wiki = torch.load(cache_dir / f"{mk}__H_train_wiki.pt", weights_only=True)
        H_opt_mix = torch.load(cache_dir / f"{mk}__H_train_mix.pt", weights_only=True)
        h_map = {"wiki": H_opt_wiki, "mix": H_opt_mix}

        for cname, hsrc, damp, sweeps in IDX_CFGS:
            tag = f"{mk}__{bname}__{cname}"
            res_path = out_dir / f"{tag}.json"
            if res_path.exists():
                continue
            if hsrc is None:
                m = {k: quad_rel_mse(packed.dequantize(dev, torch.float32), W.to(dev), v.to(dev)) for k, v in ev.items()}
                rec = {"module": mk, "base": bname, "variant": cname, "metrics": m, "best_sweep": -1, "sec": time.time() - t0}
            else:
                H_obj = make_damped_hessian(h_map[hsrc], damp)
                cand, st = optimize_indices_hessian(
                    packed, W, H_obj, dev, sweeps=sweeps, chunk_pairs=32,
                    select_key="sel", eval_hessians=ev, log=lambda s: None,
                )
                Q = cand.dequantize(dev, torch.float32)
                m = {k: quad_rel_mse(Q, W.to(dev), v.to(dev)) for k, v in ev.items()}
                rec = {
                    "module": mk, "base": bname, "variant": cname, "metrics": m,
                    "best_sweep": st["best_sweep"], "history": [x["metrics"] for x in st["history"]],
                    "sec": round(time.time() - t0, 2),
                }
            res_path.write_text(json.dumps(rec, indent=2))
            print(f"DONE {tag}: {m} best_sw={rec['best_sweep']}", flush=True)
            if hsrc is not None:
                del H_obj, cand, Q, st
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
