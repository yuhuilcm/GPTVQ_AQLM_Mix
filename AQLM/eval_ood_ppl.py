"""OOD PPL evaluation on local C4 english shard using heyingcai's aligned scoring convention.

145 non-overlapping windows x 2048 tokens (or fewer if C4 text is shorter),
shifted CE mean x 2048 per window, ppl = exp(sum(nlls) / (nsamples * 2048)).
"""
import argparse
import gzip
import json
import math
import sys
from pathlib import Path

import torch
from transformers import AutoTokenizer

sys.path.insert(0, "/data/yuhui/soft/ppl_eval_package/code")
from datautils import get_wikitext2  # noqa: F401  (ensures package import path works)


def load_c4_text(path: Path, max_chars: int = 3_000_000) -> str:
    rows = []
    total = 0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            obj = json.loads(line)
            text = obj.get("text", "").strip()
            if not text:
                continue
            rows.append(text)
            total += len(text)
            if total >= max_chars:
                break
    return "\n\n".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("--c4", type=Path,
                        default=Path("/data/yuhui/dataset/raw/english_c4/c4-train.00000-of-01024.json.gz"))
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    import contextlib
    import io
    from types import SimpleNamespace

    import qwen

    text = load_c4_text(args.c4)
    tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False)
    testenc = tokenizer(text, return_tensors="pt")
    nsamples = min(145, testenc.input_ids.numel() // 2048)
    testenc = testenc.input_ids[:, : nsamples * 2048]

    from transformers import AutoModelForImageTextToText

    eval_args = SimpleNamespace(eval_samples=0, nearest=False)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16)
    model.seqlen = 2048
    model.config.use_cache = True
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if not hasattr(model.config, "hidden_size"):
        model.config.hidden_size = model.config.text_config.hidden_size
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        if args.parallel > 1:
            devs = [torch.device(f"cuda:{i}") for i in range(args.parallel)]
            qwen.qwen_eval_multi(model, SimpleNamespace(input_ids=testenc), devs, no_quant=True, args=eval_args)
        else:
            qwen.qwen_eval(model, SimpleNamespace(input_ids=testenc), torch.device("cuda:0"), no_quant=True, args=eval_args)
    printed = [float(line) for line in buf.getvalue().splitlines()
               if line.strip() and line.strip().replace(".", "", 1).isdigit()]
    ppl = printed[-1]
    print(buf.getvalue(), end="")

    result = {"model": args.model, "dataset": str(args.c4), "windows": nsamples, "seqlen": 2048,
              "predicted_tokens": nsamples * 2047, "ppl": float(ppl)}
    print("OOD_PPL_RESULT:", json.dumps(result), flush=True)
    if args.output:
        args.output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
