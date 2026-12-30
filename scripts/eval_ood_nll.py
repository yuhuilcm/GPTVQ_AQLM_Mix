import argparse
import contextlib
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import mix_quant
from mix_quant.block_refine import load_packed_for_layer
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"
sys.path.insert(0, PPL_CODE)


def build_ood_tokens(model_path, n_windows=24, seqlen=2048):
    tok = AutoTokenizer.from_pretrained(model_path, use_fast=False)
    code_dirs = [Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/gptvq_quant/gptvq"), Path("/data/yuhui/soft/GPTVQ_AQLM_Mix/mix_quant")]
    code_txt = "\n\n".join(p.read_text(errors="ignore") for d in code_dirs for p in sorted(d.glob("*.py")))
    md_files = [
        Path("/data/yuhui/GPTVQ_Kernel_优化_Part1.md"),
        Path("/data/yuhui/AQLM优化任务问答实录.md"),
        Path("/data/yuhui/AQLM优化任务问答实录_12.3.md"),
    ]
    zh_txt = "\n\n".join(p.read_text(errors="ignore") for p in md_files if p.exists())
    half = n_windows // 2
    out = []
    for txt, cnt in [(code_txt, half), (zh_txt, n_windows - half)]:
        ids = tok(txt, return_tensors="pt").input_ids[0]
        assert ids.numel() >= cnt * seqlen, f"not enough tokens: {ids.numel()}"
        out.append(ids[: cnt * seqlen].view(cnt, seqlen))
    return torch.cat(out, dim=0).view(1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dirs", required=True)
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--n-windows", type=int, default=24)
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sys.path.insert(0, PPL_CODE)
    import os
    os.chdir(PPL_CODE)
    import qwen as qmod
    import datautils

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    qmod.DEV = dev
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16).eval()
    model.seqlen = 2048
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False

    ood_ids = build_ood_tokens(args.model_path, args.n_windows, 2048)
    testloader = SimpleNamespace(input_ids=ood_ids)
    ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())

    results = {}
    for sd in args.shard_dirs.split(","):
        sd = sd.strip()
        for li in range(64):
            pm = load_packed_for_layer(sd, li)
            full = find_layers(text.layers[li])
            for short, packed in pm.items():
                full[short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
            del pm
        torch.cuda.empty_cache()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
        lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
        ppl_val = float(lines[-1])
        results[sd] = ppl_val
        print(f"OOD_RESULT {sd}: ppl={ppl_val:.6f}", flush=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
