import argparse
import contextlib
import io
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

import mix_quant
from scripts.eval_v2_hybrid_ppl import load_packed_cpu
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="tag=dir,... (first tag is initial base)")
    ap.add_argument("--orig-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-val", type=int, default=20)
    ap.add_argument("--passes", type=int, default=2)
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
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    import datautils
    import qwen as qmod

    print("Loading packed CPU tensors ...", flush=True)
    packed_by_src = {t: load_packed_cpu(d) for t, d in model_map.items()}
    keys_order = sorted(packed_by_src[tags[0]].keys())
    layer_keys = {li: [k for k in keys_order if k[0] == li] for li in range(64)}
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
    layer_full = {li: find_layers(text.layers[li]) for li in range(64)}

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
    print(f"val_ids shape={val_ids.shape} (disjoint from 128 calibration seqs and test split)", flush=True)

    os.chdir(PPL_CODE)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    qmod.DEV = dev
    ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())

    current_assign = {}
    assign = {key: tags[0] for key in keys_order}
    for key in keys_order:
        li, short = key
        layer_full[li][short].weight.data = packed_by_src[tags[0]][key].dequantize(device="cpu", dtype=torch.bfloat16)
        current_assign[key] = tags[0]
    torch.cuda.empty_cache()

    def eval_assign_ppl(assign_map):
        for key in keys_order:
            src = assign_map[key]
            if current_assign[key] != src:
                li, short = key
                layer_full[li][short].weight.data = packed_by_src[src][key].dequantize(device="cpu", dtype=torch.bfloat16)
                current_assign[key] = src
        torch.cuda.empty_cache()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmod.qwen_eval(model, SimpleNamespace(input_ids=val_ids.reshape(1, -1)), dev, no_quant=True, args=ev_args)
        lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
        return float(lines[-1])

    t0 = time.time()
    best_ppl = eval_assign_ppl(assign)
    trace = [{"stage": "init", "val_ppl": best_ppl}]
    state_path = out_prefix.with_suffix(".state.json")
    state_path.write_text(json.dumps({"assign": {f"{k[0]}|{k[1]}": v for k, v in assign.items()}, "val_ppl": best_ppl}, indent=2))
    print(f"INIT base={tags[0]}: val_ppl={best_ppl:.6f} ({time.time()-t0:.1f}s)", flush=True)

    for sw in range(args.passes):
        for li in range(64):
            g_keys = layer_keys[li]
            cur_choice = assign[g_keys[0]]
            best_src, best_score = cur_choice, best_ppl
            scores = {cur_choice: round(best_ppl, 6)}
            for cand in tags:
                if cand == cur_choice:
                    continue
                cand_assign = dict(assign)
                for k in g_keys:
                    cand_assign[k] = cand
                p = eval_assign_ppl(cand_assign)
                scores[cand] = round(p, 5)
                if p < best_score - 1e-5:
                    best_score = p
                    best_src = cand
            for k in g_keys:
                assign[k] = best_src
            best_ppl = best_score
            trace.append({"sweep": sw, "layer": li, "picked": best_src, "val_ppl": best_ppl, "scores": scores, "sec": round(time.time() - t0, 1)})
            print(f"sweep{sw} L{li:02d}: pick={best_src} val_ppl={best_ppl:.6f} scores={scores} ({time.time()-t0:.0f}s)", flush=True)
            state_path.write_text(json.dumps({"assign": {f"{k[0]}|{k[1]}": v for k, v in assign.items()}, "val_ppl": best_ppl}, indent=2))

    # Final exact WikiText test PPL evaluated once on the selected assignment
    _, testloader = datautils.get_loaders("wikitext2", nsamples=8, seed=0, model=args.orig_path, seqlen=2048)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
    lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
    test_ppl = float(lines[-1])

    build_spec = {"default": model_map[tags[0]], "overrides": []}
    layer_picks = {}
    for li in range(64):
        srcs = {assign[k] for k in layer_keys[li]}
        assert len(srcs) == 1
        src = next(iter(srcs))
        layer_picks[str(li)] = src
        build_spec["overrides"].append({"layers": [li], "source": model_map[src]})

    result = {"val_ppl": best_ppl, "test_ppl": test_ppl, "layer_picks": layer_picks, "trace_len": len(trace)}
    out_prefix.with_suffix(".assign.json").write_text(json.dumps(build_spec, indent=2, ensure_ascii=False))
    out_prefix.with_suffix(".result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (out_prefix.parent / (out_prefix.name + ".trace.json")).write_text(json.dumps(trace, indent=2))
    print(f"FINAL val_ppl={best_ppl:.6f} TEST_PPL={test_ppl:.6f} picks={layer_picks}", flush=True)


if __name__ == "__main__":
    main()
