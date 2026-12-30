import argparse
import contextlib
import io
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM

import mix_quant
from mix_quant.packed import PackedVQWeight
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"


def unpack_indices(raw, rows, P, bits, pack_factor):
    if bits <= 4:
        i0 = (raw & 0xF).long()
        i1 = (raw >> 4).long()
        return torch.stack([i0, i1], dim=2).reshape(rows, P)
    if pack_factor == 4:
        b0, b1, b2 = raw[:, 0::3].long(), raw[:, 1::3].long(), raw[:, 2::3].long()
        i0 = b0 & 0x3F
        i1 = ((b0 >> 6) | ((b1 & 0xF) << 2))
        i2 = (b1 >> 4) | ((b2 & 0x3) << 4)
        i3 = b2 >> 2
        return torch.stack([i0, i1, i2, i3], dim=2).reshape(rows, P)
    return raw.long()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dirs", required=True, help="Comma-separated v2 compressed model dirs")
    ap.add_argument("--orig-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()

    sys.path.insert(0, PPL_CODE)
    os.chdir(PPL_CODE)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import qwen as qmod
    import datautils

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    qmod.DEV = dev

    model = AutoModelForCausalLM.from_pretrained(args.orig_path, dtype=torch.bfloat16).eval()
    model.seqlen = 2048
    model.config.use_cache = False
    if getattr(model.config, "text_config", None) is not None:
        model.config.text_config.use_cache = False
    if getattr(model.config, "hidden_size", None) is None:
        model.config.hidden_size = model.config.text_config.hidden_size
    text = get_text(model)
    text.config.use_cache = False
    _, testloader = datautils.get_loaders("wikitext2", nsamples=8, seed=0, model=args.orig_path, seqlen=2048)
    ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())

    results = {}
    for md in args.model_dirs.split(","):
        md = md.strip()
        cfg = json.loads(Path(md, "vq_config.json").read_text())
        mods = cfg["quantized_modules"]
        by_layer = {}
        for full_name in mods:
            # model.language_model.layers.{li}.{short}
            parts = full_name.split(".")
            li = int(parts[3])
            short = ".".join(parts[4:])
            by_layer.setdefault(li, []).append(short)

        with safe_open(str(Path(md, "model.safetensors")), framework="pt") as sf:
            for li in range(64):
                layer = text.layers[li]
                full = find_layers(layer)
                for short in by_layer.get(li, []):
                    name = f"model.language_model.layers.{li}.{short}"
                    meta = mods[name]
                    cbq = sf.get_tensor(name + ".vq_codebook_q").float()
                    cbs = sf.get_tensor(name + ".vq_cb_scales").float()
                    codebooks = (cbq * cbs.unsqueeze(-1).unsqueeze(-1)).contiguous()
                    raw_idx = sf.get_tensor(name + ".vq_indices")
                    rows, cols = meta["out_features"], meta["in_features"]
                    D = meta["vq_dim"]
                    indices = unpack_indices(raw_idx, rows, cols // D, meta["index_bits"], meta.get("index_pack_factor", 4)).to(torch.uint8)
                    scales = sf.get_tensor(name + ".vq_scales").float()
                    packed = PackedVQWeight(codebooks, indices, scales, meta["rows_per_group"], meta["columns_per_group"], meta["scale_blocksize"], D)
                    full[short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
        # non-quantized tensors: model loaded from orig_path is already identical (embed/lm_head BF16, norms)
        torch.cuda.empty_cache()
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
        lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
        ppl_val = float(lines[-1])
        results[md] = ppl_val
        print(f"V2_RESULT {md}: ppl={ppl_val:.6f}", flush=True)
        Path(args.out_json).write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
