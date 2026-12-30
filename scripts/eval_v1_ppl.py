import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.block_refine import load_packed_for_layer
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"
sys.path.insert(0, PPL_CODE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dirs", required=True, help="Comma-separated list of v1_shards directories to evaluate")
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--eval-samples", type=int, default=0, help=">0 limits test windows for quick probe")
    args = ap.parse_args()

    os.chdir(PPL_CODE)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import qwen as qmod
    import datautils

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    qmod.DEV = dev

    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).eval()
    model.seqlen = 2048
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False

    _, testloader = datautils.get_loaders(
        "wikitext2", nsamples=8, seed=0, model=args.model_path, seqlen=2048
    )
    ev_args = SimpleNamespace(
        nearest=False, eval_samples=args.eval_samples, wbits=16, sym=False, groupsize=-1, skip_prefixes=()
    )

    results = {}
    shard_lists = args.shard_dirs.split(",")
    for sd in shard_lists:
        sd = sd.strip()
        t0 = time.time()
        sd_path = Path(sd)
        for li in range(64):
            f_meta = sd_path / f"layers_{li:04d}.json"
            if not f_meta.exists():
                raise FileNotFoundError(f"missing {f_meta}")
            packed_map = load_packed_for_layer(sd_path, li)
            full = find_layers(text.layers[li])
            for short, packed in packed_map.items():
                full[short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
            del packed_map
        torch.cuda.empty_cache()
        print(f"Loaded shard weights from {sd} in {time.time()-t0:.1f}s, running PPL ...", flush=True)

        import io, contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
        out_txt = buf.getvalue()
        # official qwen_eval prints ppl float on its own line at the end
        lines = [l.strip() for l in out_txt.strip().splitlines() if l.strip()]
        ppl_val = float(lines[-1])
        print(f"RESULT {sd}: ppl={ppl_val:.6f} (eval wall {time.time()-t0:.1f}s)", flush=True)
        results[sd] = ppl_val
        if args.out_json:
            Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
