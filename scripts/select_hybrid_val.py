import argparse
import contextlib
import io
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.stream_eval import stream_text_nll
from scripts.eval_v2_hybrid_ppl import load_packed_cpu
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="tag=dir,... (first tag is initial base)")
    ap.add_argument("--orig-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-val", type=int, default=32)
    ap.add_argument("--out-prefix", required=True)
    args = ap.parse_args()
    torch.set_num_threads(16)

    out_prefix = Path(args.out_prefix).resolve()
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    model_map = {}
    for kv in args.models.split(","):
        t, d = kv.split("=", 1)
        model_map[t] = d
    tags = list(model_map.keys())

    sys.path.insert(0, PPL_CODE)
    import datautils

    print("Loading packed CPU tensors ...", flush=True)
    packed_by_src = {t: load_packed_cpu(d) for t, d in model_map.items()}
    keys_order = sorted(packed_by_src[tags[0]].keys())
    print("Packed loaded.", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.orig_path, dtype=torch.bfloat16).eval()
    model.seqlen = 2048
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    trainloader, _ = datautils.get_loaders("wikitext2", nsamples=128, seed=0, model=args.orig_path, seqlen=2048)
    sel_loader_all, _ = datautils.get_loaders("wikitext2", nsamples=128 + 64, seed=1000, model=args.orig_path, seqlen=2048)
    train_ids = torch.cat([b[0] for b in trainloader], dim=0).contiguous()
    train_set = {t.numpy().tobytes() for t in train_ids}
    sel_list = []
    for b in sel_loader_all:
        t = b[0]
        if t.numpy().tobytes() not in train_set:
            sel_list.append(t)
        if len(sel_list) >= args.n_val:
            break
    val_ids = torch.cat(sel_list, dim=0).contiguous()
    print(f"val_ids shape={val_ids.shape}, disjoint from 128 train seqs verified", flush=True)

    layer_full = {li: find_layers(text.layers[li]) for li in range(64)}
    current_assign = {}
    base_tag = tags[0]
    assign = {key: base_tag for key in keys_order}
    for key in keys_order:
        li, short = key
        layer_full[li][short].weight.data = packed_by_src[assign[key]][key].dequantize(device="cpu", dtype=torch.bfloat16)
        current_assign[key] = assign[key]
    torch.cuda.empty_cache()

    def eval_val(assign_map):
        # sync CPU weights where needed
        for key in keys_order:
            src = assign_map[key]
            if current_assign[key] != src:
                li, short = key
                layer_full[li][short].weight.data = packed_by_src[src][key].dequantize(device="cpu", dtype=torch.bfloat16)
                current_assign[key] = src
        torch.cuda.empty_cache()
        r = stream_text_nll(model, val_ids, args.device, batch_size=8)
        return r["mean_nll"], r["ppl"]

    trace_path = out_prefix.with_suffix(".trace.json")
    state_path = out_prefix.with_suffix(".state.json")

    t0 = time.time()
    best_nll, best_ppl = eval_val(assign)
    trace = [{"stage": "init", "val_nll": best_nll, "val_ppl": best_ppl, "sec": time.time() - t0}]
    print(f"INIT base={base_tag}: val_nll={best_nll:.6f}, val_ppl={best_ppl:.4f} ({time.time()-t0:.1f}s)", flush=True)
    state_path.write_text(json.dumps({"assign": {f"{k[0]}|{k[1]}": v for k, v in assign.items()}, "val_nll": best_nll, "val_ppl": best_ppl}, indent=2))
    trace_path.write_text(json.dumps(trace, indent=2))

    stages = [
        ("pass1_4layer", [list(range(a, a + 4)) for a in range(0, 64, 4)]),
        ("pass2_2layer", [list(range(a, a + 2)) for a in range(0, 64, 2)]),
    ]
    for sname, groups in stages:
        for gi, glayers in enumerate(groups):
            g_keys = [key for key in keys_order if key[0] in glayers]
            cur_choice = assign[g_keys[0]]
            stage_best_nll, stage_best_src = best_nll, cur_choice
            scores = {}
            for cand in tags:
                if cand == cur_choice:
                    scores[cand] = best_nll
                    continue
                cand_assign = dict(assign)
                for k in g_keys:
                    cand_assign[k] = cand
                nll, _ = eval_val(cand_assign)
                scores[cand] = nll
                if nll < stage_best_nll - 1e-6:
                    stage_best_nll = nll
                    stage_best_src = cand
            for k in g_keys:
                assign[k] = stage_best_src
            best_nll = stage_best_nll
            rec = {"stage": sname, "group": gi, "layers": [glayers[0], glayers[-1]], "picked": stage_best_src,
                   "val_nll": best_nll, "scores": scores, "sec": round(time.time() - t0, 1)}
            trace.append(rec)
            print(f"{sname} L{glayers[0]}-{glayers[-1]}: pick={stage_best_src} val_nll={best_nll:.6f} "
                  f"(scores { {k: round(v, 6) for k, v in scores.items()} })", flush=True)
            state_path.write_text(json.dumps({"assign": {f"{k[0]}|{k[1]}": v for k, v in assign.items()}, "val_nll": best_nll}, indent=2))
            trace_path.write_text(json.dumps(trace, indent=2))

    # Final exact WikiText test PPL on selected hybrid (evaluated once)
    sys.path.insert(0, PPL_CODE)
    os.chdir(PPL_CODE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    import qwen as qmod
    qmod.DEV = torch.device(args.device)
    _, testloader = datautils.get_loaders("wikitext2", nsamples=8, seed=0, model=args.orig_path, seqlen=2048)
    ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        qmod.qwen_eval(model, testloader, args.device, no_quant=True, args=ev_args)
    lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
    test_ppl = float(lines[-1])

    layer_to_src = {}
    for li in range(64):
        srcs = {assign[(li, short)] for (l2, short) in keys_order if l2 == li}
        layer_to_src[str(li)] = sorted(srcs)
    final_spec = {
        "val_nll": best_nll,
        "test_ppl": test_ppl,
        "layer_sources": layer_to_src,
        "sources_map": model_map,
        "assign_by_layer": {},
    }
    # Write assign spec compatible with build_hybrid_v2.py via per-layer groups
    overrides = []
    default_src = max(set(assign.values()), key=lambda s: sum(1 for v in assign.values() if v == s))
    final_spec["default_src"] = default_src
    for src in tags:
        for sub_filter, name in [(None, "all"), (["mlp."], "mlp"), ([], "nonmlp")]:
            pass
    # Build exact per-layer mapping format for build_hybrid_v2.py
    per_layer_exact = {str(li): {short: assign[(li, short)] for (l2, short) in keys_order if l2 == li} for li in range(64)}
    final_spec["per_layer_exact"] = per_layer_exact
    out_prefix.with_suffix(".result.json").write_text(json.dumps(final_spec, indent=2, ensure_ascii=False))
    print(f"FINAL val_nll={best_nll:.6f} TEST_PPL={test_ppl:.6f} saved to {out_prefix.with_suffix('.result.json')}", flush=True)


if __name__ == "__main__":
    main()
