import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mix_quant import ROOT
from mix_quant.calib import calibration_splits, get_wikitext_test_ids
from mix_quant.stream_eval import stream_text_nll


def get_text(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--job-dirs", required=True, help="Comma-separated layer job directories containing quant_weights.pt")
    ap.add_argument("--labels", required=True, help="Comma-separated labels matching job-dirs")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--windows", type=int, default=24, help="Number of wikitext test windows of 2048 tokens")
    ap.add_argument("--agent-report-seqs", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "partial_ppl"))
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    free_gib = torch.cuda.mem_get_info(dev)[0] / 2**30
    print(f"Streaming NLL on {args.device}, free {free_gib:.2f} GiB", flush=True)
    if free_gib < 6.0:
        raise RuntimeError(f"Need >=6 GiB free, got {free_gib:.2f}")

    wiki_test = get_wikitext_test_ids(cache_path=str(ROOT / "cache" / "wiki_test_ids.pt"))[:args.windows]
    _, report, _, _ = calibration_splits()
    agent_eval = report["report_agent_ids"][:args.agent_report_seqs]

    print("Loading BF16 model on CPU ...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    layer_indices = list(range(args.start_layer, args.start_layer + args.num_layers))

    # Original Linear weights snapshot to reset between variants.
    orig_lw = {}
    from modelutils import find_layers
    for li in layer_indices:
        orig_lw[li] = {n: m.weight.data.detach().clone() for n, m in find_layers(text.layers[li]).items()}

    def run_eval(tag):
        t0 = time.time()
        rw = stream_text_nll(model, wiki_test, args.device, batch_size=args.batch_size)
        print(f"  {tag} wiki mean_nll={rw['mean_nll']:.6f} ppl={rw['ppl']:.4f} t={time.time()-t0:.1f}s", flush=True)
        ra = stream_text_nll(model, agent_eval, args.device, batch_size=args.batch_size)
        print(f"  {tag} agent mean_nll={ra['mean_nll']:.6f} ppl={ra['ppl']:.4f} t={time.time()-t0:.1f}s", flush=True)
        return {
            "wiki": rw,
            "agent": ra,
            "seconds": time.time() - t0,
        }

    bf16_cache = out_dir / f"bf16_baseline_w{args.windows}_a{args.agent_report_seqs}.json"
    if bf16_cache.exists() and not args.force:
        base = json.loads(bf16_cache.read_text())
        print("Loaded cached BF16 baseline:", base["wiki"]["mean_nll"], base["agent"]["mean_nll"], flush=True)
    else:
        base = run_eval("BF16_baseline")
        bf16_cache.write_text(json.dumps(base, indent=2))

    summary = {"config": vars(args), "baseline": base, "variants": {}}
    labels = args.labels.split(",")
    dirs = args.job_dirs.split(",")
    assert len(labels) == len(dirs)

    for label, dpath in zip(labels, dirs):
        vd = Path(dpath)
        qfile = vd / "quant_weights.pt"
        if not qfile.exists():
            print(f"Missing {qfile}, skipping {label}", flush=True)
            continue
        out_json = out_dir / f"{label}_w{args.windows}_a{args.agent_report_seqs}.json"
        if out_json.exists() and not args.force:
            print(f"Skip existing {out_json}", flush=True)
            summary["variants"][label] = json.loads(out_json.read_text())
            continue

        print(f"=== Variant {label} ({qfile}) ===", flush=True)
        quant_lw = torch.load(qfile, weights_only=True)
        for li in layer_indices:
            full = find_layers(text.layers[li])
            for n, m in full.items():
                m.weight.data.copy_(orig_lw[li][n])
            if li in quant_lw:
                for n, q_w in quant_lw[li].items():
                    full[n].weight.data.copy_(q_w)

        ev = run_eval(label)
        # Paired deltas per sequence/window.
        d_wiki = [q - b for q, b in zip(ev["wiki"]["per_seq_mean_nll"], base["wiki"]["per_seq_mean_nll"])]
        d_agent = [q - b for q, b in zip(ev["agent"]["per_seq_mean_nll"], base["agent"]["per_seq_mean_nll"])]

        def stats(ds):
            import statistics
            m = sum(ds) / len(ds)
            sd = statistics.stdev(ds) if len(ds) > 1 else 0.0
            se = sd / math.sqrt(len(ds))
            return {"mean_delta_nll": m, "std": sd, "ci95_halfwidth": 1.96 * se, "frac_worse": sum(x > 0 for x in ds) / len(ds)}

        res = {
            "label": label,
            "source_dir": str(vd),
            "eval": ev,
            "paired_vs_bf16": {
                "wiki": stats(d_wiki),
                "agent": stats(d_agent),
            },
        }
        tmp_out = out_json.with_name(out_json.name + f".{os.getpid()}.tmp")
        tmp_out.write_text(json.dumps(res, indent=2, ensure_ascii=False))
        tmp_out.replace(out_json)
        summary["variants"][label] = res
        print(f"VARIANT {label}: paired wiki delta_nll={res['paired_vs_bf16']['wiki']['mean_delta_nll']:.5f} "
              f"(±{res['paired_vs_bf16']['wiki']['ci95_halfwidth']:.5f}), "
              f"agent delta_nll={res['paired_vs_bf16']['agent']['mean_delta_nll']:.5f} "
              f"(±{res['paired_vs_bf16']['agent']['ci95_halfwidth']:.5f})", flush=True)

        # Reset to original weights after each variant.
        for li in layer_indices:
            full = find_layers(text.layers[li])
            for n, m in full.items():
                m.weight.data.copy_(orig_lw[li][n])

    (out_dir / f"summary_w{args.windows}_a{args.agent_report_seqs}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
