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
from scripts.run_full_quantization import get_text
from modelutils import find_layers

PPL_CODE = "/data/yuhui/soft/ppl_eval_package/code"


def load_packed_cpu(md):
    md = Path(md)
    cfg = json.loads((md / "vq_config.json").read_text())
    mods = cfg["quantized_modules"]
    out = {}
    with safe_open(str(md / "model.safetensors"), framework="pt") as sf:
        for full_name, meta in mods.items():
            parts = full_name.split(".")
            li = int(parts[3])
            short = ".".join(parts[4:])
            cbq = sf.get_tensor(full_name + ".vq_codebook_q").float()
            cbs = sf.get_tensor(full_name + ".vq_cb_scales").float()
            codebooks = (cbq * cbs.unsqueeze(-1).unsqueeze(-1)).contiguous()
            raw_idx = sf.get_tensor(full_name + ".vq_indices")
            rows, cols = meta["out_features"], meta["in_features"]
            D = meta["vq_dim"]
            indices = unpack_indices(raw_idx, rows, cols // D, meta["index_bits"], meta.get("index_pack_factor", 4)).to(torch.uint8)
            scales = sf.get_tensor(full_name + ".vq_scales").float()
            p = PackedVQWeight(codebooks, indices, scales, meta["rows_per_group"], meta["columns_per_group"], meta["scale_blocksize"], D)
            out[(li, short)] = p
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="tag=dir,tag=dir")
    ap.add_argument("--jobs-json", required=True)
    ap.add_argument("--orig-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out-json", required=True)
    args = ap.parse_args()
    args.jobs_json = str(Path(args.jobs_json).resolve())
    args.out_json = str(Path(args.out_json).resolve())
    torch.set_num_threads(16)

    sys.path.insert(0, PPL_CODE)
    os.chdir(PPL_CODE)
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    import qwen as qmod
    import datautils

    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.device(args.device)
    qmod.DEV = dev

    model_map = {}
    for kv in args.models.split(","):
        tag, d = kv.split("=", 1)
        model_map[tag] = d

    print("Loading packed tensors on CPU ...", flush=True)
    packed_by_src = {}
    keys_order = None
    for tag, d in model_map.items():
        pd = load_packed_cpu(d)
        packed_by_src[tag] = pd
        if keys_order is None:
            keys_order = sorted(pd.keys())
    print(f"Loaded {len(packed_by_src)} sources, {len(keys_order)} quantized modules", flush=True)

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

    jobs = json.loads(Path(args.jobs_json).read_text())
    results = json.loads(Path(args.out_json).read_text()) if Path(args.out_json).exists() else {}
    current_assign = {}
    layer_full = {}

    for job in jobs:
        tag = job["tag"]
        if tag in results:
            print(f"Skip existing {tag} = {results[tag]:.6f}", flush=True)
            continue
        assign = {}
        for (li, short) in keys_order:
            assign[(li, short)] = job["base"]
        for ov in job.get("overrides", []):
            src = ov["source"]
            layers = ov.get("layers", list(range(64)))
            subs = ov.get("sub")
            for li in layers:
                for (l2, short) in keys_order:
                    if l2 != li:
                        continue
                    if subs and not any(s in short for s in subs):
                        continue
                    assign[(l2, short)] = src

        t0 = __import__("time").time()
        n_changed = 0
        by_layer = {}
        for key in keys_order:
            src = assign[key]
            if current_assign.get(key) != src:
                li, short = key
                if li not in layer_full:
                    layer_full[li] = find_layers(text.layers[li])
                packed = packed_by_src[src][key]
                layer_full[li][short].weight.data = packed.dequantize(device="cpu", dtype=torch.bfloat16)
                current_assign[key] = src
                by_layer.setdefault(li, 0)
                by_layer[li] += 1
                n_changed += 1
        torch.cuda.empty_cache()
        deq_s = __import__("time").time() - t0

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            qmod.qwen_eval(model, testloader, dev, no_quant=True, args=ev_args)
        lines = [l.strip() for l in buf.getvalue().strip().splitlines() if l.strip()]
        ppl_val = float(lines[-1])
        results[tag] = ppl_val
        Path(args.out_json).write_text(json.dumps(results, indent=2, ensure_ascii=False))
        print(f"HYBRID {tag}: ppl={ppl_val:.6f} (changed {n_changed} mods, deq {deq_s:.1f}s)", flush=True)
        import gc
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
