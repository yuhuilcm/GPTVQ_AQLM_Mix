import argparse
import json
import time
from pathlib import Path

import torch
from torch import nn

from mix_quant import ROOT
from mix_quant.engine import Recipe, quantize_linear_from_hessian
from mix_quant.refine import quad_rel_mse


def default_variants():
    return [
        Recipe(name="base_s4", scale_n_bits=4),
        Recipe(name="base_s16", scale_n_bits=16),
        Recipe(name="s4_refine", scale_n_bits=4, refine_steps=32),
        Recipe(name="s16_refine", scale_n_bits=16, refine_steps=32),
        Recipe(name="s16_refine_s_only", scale_n_bits=16, refine_steps=32, refine_lr_c=0.0),
        Recipe(name="s16_refine_c_only", scale_n_bits=16, refine_steps=32, refine_lr_s=0.0),
        Recipe(name="s16_refine_reassign", scale_n_bits=16, refine_steps=32, reassign_rounds=1),
        Recipe(name="sb32_s16", scale_blocksize=32, scale_n_bits=16),
        Recipe(name="sb32_s16_refine", scale_blocksize=32, scale_n_bits=16, refine_steps=32),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default=str(ROOT / "cache" / "module_hessians"))
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "module_ablation"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--modules", default="")
    ap.add_argument("--calibs", default="wiki,agent,mix")
    ap.add_argument("--variants", default="")
    ap.add_argument("--include-w2", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    cache_dir = Path(args.cache_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((cache_dir / "manifest.json").read_text())
    module_keys = list(manifest["targets"].keys())
    if args.modules:
        want = set(args.modules.split(","))
        module_keys = [k for k in module_keys if k in want]

    calibs = args.calibs.split(",")
    variants = default_variants()
    if args.include_w2:
        variants += [
            Recipe(name="w2_base_s4", wbits=2.0, scale_n_bits=4),
            Recipe(name="w2_base_s16", wbits=2.0, scale_n_bits=16),
            Recipe(name="w2_s4_refine", wbits=2.0, scale_n_bits=4, refine_steps=32),
            Recipe(name="w2_s16_refine", wbits=2.0, scale_n_bits=16, refine_steps=32),
        ]
    if args.variants:
        want_v = set(args.variants.split(","))
        variants = [v for v in variants if v.name in want_v]

    jobs = []
    for mk in module_keys:
        for cal in calibs:
            for v in variants:
                jobs.append((mk, cal, v))

    my_jobs = [j for i, j in enumerate(jobs) if i % args.num_shards == args.shard]
    print(f"Shard {args.shard}/{args.num_shards}: {len(my_jobs)} jobs on {args.device}", flush=True)
    dev = torch.device(args.device)

    W_cache = {}
    H_cache = {}

    def get_W(mk):
        if mk not in W_cache:
            W_cache[mk] = torch.load(cache_dir / f"{mk}__W.pt", weights_only=True)
        return W_cache[mk]

    def get_H(mk, kind):
        ck = (mk, kind)
        if ck not in H_cache:
            H_cache[ck] = torch.load(cache_dir / f"{mk}__H_{kind}.pt", weights_only=True)
        return H_cache[ck]

    for idx, (mk, cal, recipe) in enumerate(my_jobs):
        tag = f"{mk}__{cal}__{recipe.name}"
        out_path = out_dir / f"{tag}.json"
        if out_path.exists() and not args.force:
            print(f"[{idx+1}/{len(my_jobs)}] skip existing {tag}", flush=True)
            continue
        free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
        print(f"[{idx+1}/{len(my_jobs)}] RUN {tag} (GPU free {free_gib:.2f} GiB)", flush=True)
        if free_gib < 7.0:
            print(f"WARNING: low free memory {free_gib:.2f} GiB; waiting 20s", flush=True)
            time.sleep(20)
            free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30

        W_orig = get_W(mk)
        R, C = W_orig.shape
        lin = nn.Linear(C, R, bias=False, dtype=torch.bfloat16)
        lin.weight.data.copy_(W_orig.to(torch.bfloat16))
        H_train = get_H(mk, f"train_{cal}")
        H_sel = get_H(mk, "sel")

        t0 = time.time()
        packed, w_ref_cpu, qinfo = quantize_linear_from_hessian(
            lin, H_train, H_sel, recipe, dev, log=lambda s: print(s, flush=True)
        )
        W_q = packed.dequantize(device=dev, dtype=torch.float32)

        metrics = {}
        for kind, H in [
            ("train_rel_mse", H_train),
            ("sel_rel_mse", H_sel),
            ("report_rel_mse_wiki", get_H(mk, "report_wiki")),
            ("report_rel_mse_agent", get_H(mk, "report_agent")),
        ]:
            metrics[kind] = quad_rel_mse(W_q, W_orig.to(dev), H.to(dev))

        E = W_q - W_orig.to(dev)
        metrics["weight_rel_l2_sq"] = ((E * E).sum() / (W_orig.to(dev) ** 2).sum()).item()
        metrics["report_mean_rel_mse_wiki_agent"] = 0.5 * (metrics["report_rel_mse_wiki"] + metrics["report_rel_mse_agent"])
        # Effective linear-layer storage accounting (bits/weight).
        J, G, K, D = packed.codebooks.shape
        n_weights = R * C
        idx_storage_bits = (R * (C // D)) * packed.index_bits
        cb_bytes_int8 = J * G * K * D
        cb_scale_bytes = J * G * 4
        scale_bytes_fp16 = R * (C // recipe.scale_blocksize) * 2
        eff_disk_bits = (idx_storage_bits + (cb_bytes_int8 + cb_scale_bytes + scale_bytes_fp16) * 8) / n_weights

        res = {
            "module": mk,
            "shape": [R, C],
            "calibration": cal,
            "recipe": recipe.to_dict(),
            "metrics": metrics,
            "quant_info": qinfo,
            "effective_linear_disk_bits_per_weight": eff_disk_bits,
            "format_preserving": recipe.scale_blocksize == 64 and recipe.vq_dim == 2 and float(recipe.wbits) in (2.0, 3.0),
            "wall_seconds": time.time() - t0,
        }
        tmp_path = out_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        tmp_path.rename(out_path)
        print(
            f"DONE {tag}: wiki={metrics['report_rel_mse_wiki']:.6e} agent={metrics['report_rel_mse_agent']:.6e} "
            f"sel={metrics['sel_rel_mse']:.6e} t={res['wall_seconds']:.1f}s",
            flush=True,
        )
        del lin, W_q, E
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
