import argparse
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.block_refine import load_packed_for_layer
from scripts.run_full_quantization import get_text
from modelutils import find_layers


def load_layers_into_model(text, shard_dir, only_layers=None):
    sd = Path(shard_dir)
    if not sd.exists():
        return []
    touched = []
    for li in range(len(text.layers)):
        if only_layers is not None and li not in only_layers:
            continue
        f_meta = sd / f"layers_{li:04d}.json"
        if not f_meta.exists():
            continue
        packed_map = load_packed_for_layer(sd, li)
        full = find_layers(text.layers[li])
        for short, packed in packed_map.items():
            full[short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
        touched.append(li)
    torch.cuda.empty_cache()
    return touched


@torch.no_grad()
def compute_window_nlls(model, testenc, n_windows, dev):
    text = get_text(model)
    use_cache = model.config.use_cache
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    layers = text.layers
    text.embed_tokens.to(dev)
    inps = torch.zeros((n_windows, model.seqlen if hasattr(model, "seqlen") else 2048, model.config.hidden_size), dtype=torch.bfloat16, device=dev)
    seqlen = inps.shape[1]
    cache = {"i": 0}

    class Catcher(nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m
        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp.reshape(inp.shape[-2], inp.shape[-1])
            cache["i"] += 1
            cache["kwargs"] = kwargs
            raise ValueError

    orig0 = layers[0]
    layers[0] = Catcher(orig0).to(dev)
    for i in range(n_windows):
        try:
            model(testenc[:, i * seqlen:(i + 1) * seqlen].to(dev))
        except ValueError:
            pass
    layers[0] = orig0
    text.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    lkw = cache["kwargs"]
    outs = torch.empty_like(inps)
    for li in range(len(layers)):
        layer = layers[li].to(dev)
        for j in range(n_windows):
            o = layer(inps[j].unsqueeze(0), **lkw)
            o = o[0] if isinstance(o, (tuple, list)) else o
            outs[j] = o.reshape(seqlen, -1)
        layer.to("cpu")
        torch.cuda.empty_cache()
        inps, outs = outs, inps

    if text.norm is not None:
        text.norm.to(dev)
    model.lm_head.to(dev)
    nlls = []
    for i in range(n_windows):
        hs = inps[i].unsqueeze(0)
        if text.norm is not None:
            hs = text.norm(hs)
        logits = model.lm_head(hs)
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = testenc[:, i * seqlen:(i + 1) * seqlen][:, 1:].to(dev)
        loss = nn.CrossEntropyLoss()(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        nlls.append((loss.float() * seqlen).item())
    model.lm_head.to("cpu")
    if text.norm is not None:
        text.norm.to("cpu")
    model.config.use_cache = use_cache
    torch.cuda.empty_cache()
    return nlls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-shards", required=True)
    ap.add_argument("--cand-shards", required=True)
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--windows", type=int, default=48)
    ap.add_argument("--cand-only-layers", default="", help="Optional comma list of layers to overwrite from cand")
    args = ap.parse_args()

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import sys
    sys.path.insert(0, "/data/yuhui/soft/ppl_eval_package/code")
    import datautils as ppl_datautils

    dev = torch.device(args.device)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).eval()
    model.seqlen = 2048
    _, testloader = ppl_datautils.get_loaders("wikitext2", nsamples=8, seed=0, model=args.model_path, seqlen=2048)
    testenc = testloader.input_ids

    only = set(int(x) for x in args.cand_only_layers.split(",") if x.strip()) if args.cand_only_layers else None
    t0 = time.time()
    b_layers = load_layers_into_model(text := get_text(model), args.base_shards)
    print(f"Base layers loaded ({len(b_layers)}) from {args.base_shards} in {time.time()-t0:.1f}s", flush=True)
    nll_b = compute_window_nlls(model, testenc, args.windows, dev)

    # Overwrite only layers that differ (present in cand)
    c_layers = load_layers_into_model(text, args.cand_shards, only_layers=only)
    print(f"Cand layers loaded ({len(c_layers)}) from {args.cand_shards}", flush=True)
    nll_c = compute_window_nlls(model, testenc, args.windows, dev)

    n = args.windows
    denom = n * 2048
    ppl_b = math.exp(sum(nll_b) / denom)
    ppl_c = math.exp(sum(nll_c) / denom)
    # per-token mean NLL diff: sum(nll)/2048 per window
    diffs = [(c - b) / 2048.0 for b, c in zip(nll_b, nll_c)]
    mean_d = sum(diffs) / n
    var_d = sum((d - mean_d) ** 2 for d in diffs) / max(1, n - 1)
    se = math.sqrt(var_d / n)
    t_stat = mean_d / se if se > 0 else 0.0
    print(f"PROBE_RESULT windows={n} PPL_base={ppl_b:.6f} PPL_cand={ppl_c:.6f} mean_dNLL={mean_d:+.6f} 95CI=[{mean_d-1.96*se:+.6f},{mean_d+1.96*se:+.6f}] t={t_stat:.2f}", flush=True)


if __name__ == "__main__":
    main()
