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
from scripts.eval_v2_ppl import unpack_indices
from scripts.eval_ood_nll import build_ood_tokens
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--orig-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    args.out_json = str(Path(args.out_json).resolve())
    torch.set_num_threads(16)

    md = Path(args.model_dir)
    sys.path.insert(0, PPL_CODE)
    os.chdir(PPL_CODE)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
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

    cfg = json.loads((md / "vq_config.json").read_text())
    mods = cfg["quantized_modules"]
    by_layer = {}
    for full_name in mods:
        parts = full_name.split(".")
        li = int(parts[3])
        short = ".".join(parts[4:])
        by_layer.setdefault(li, []).append(short)

    with safe_open(str(md / "model.safetensors"), framework="pt") as sf:
        for li in range(64):
            full = find_layers(text.layers[li])
            for short in by_layer[li]:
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
    torch.cuda.empty_cache()

    ev_args = SimpleNamespace(nearest=False, eval_samples=0, wbits=16, sym=False, groupsize=-1, skip_prefixes=())

    _, testloader = datautils.get_loaders("wikitext2", nsamples=8, seed=0, model=args.orig_path, seqlen=2048)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
    wiki_ppl = float(buf.getvalue().strip().splitlines()[-1].strip())
    print(f"FINAL_DIR_WIKI_PPL = {wiki_ppl:.10f}", flush=True)

    ood_ids = build_ood_tokens(args.orig_path, 24, 2048)
    ood_loader = SimpleNamespace(input_ids=ood_ids)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        qmod.qwen_eval(model, ood_loader, dev, no_quant=True, args=ev_args)
    ood_ppl = float(buf.getvalue().strip().splitlines()[-1].strip())
    print(f"FINAL_DIR_OOD_PPL = {ood_ppl:.10f}", flush=True)

    Path(args.out_json).write_text(json.dumps({"model_dir": str(md), "wiki_ppl": wiki_ppl, "ood_ppl": ood_ppl}, indent=2))


if __name__ == "__main__":
    main()
