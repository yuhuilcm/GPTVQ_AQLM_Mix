import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from mix_quant import ROOT, AQLM_ROOT
from mix_quant.layer_ops import build_kwargs_by_type, forward_layer_batches, relative_l2_sq
from modelutils import find_layers


def get_text(model):
    return model.model.language_model if hasattr(model.model, "language_model") else model.model


def dequant_aqlm_layer_weights(ckpt_path, device):
    # Unpickled QuantizedLinear classes live in package `src` rooted at AQLM_ROOT.
    sys.path.insert(0, str(AQLM_ROOT))
    try:
        layer = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    finally:
        sys.path.remove(str(AQLM_ROOT))
    out = {}
    with torch.no_grad():
        for name, m in layer.named_modules():
            if type(m).__name__ == "QuantizedLinear":
                qw = m.quantized_weight.to(device)
                w = qw().detach().to(torch.bfloat16).cpu().clone()
                out[name] = w
                m.quantized_weight.to("cpu")
                del qw
                torch.cuda.empty_cache()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path", default="/data/models/Qwen3.8-27B")
    ap.add_argument("--teacher-ref", default=str(ROOT / "results" / "layer_blocks" / "layers0_3" / "teacher_ref_bs4.pt"))
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(ROOT / "results" / "aqlm_layer0_reference.json"))
    args = ap.parse_args()

    ckpts = {
        "aqlm3_scale4_beam1_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_scale4/quant_output/0.pth",
        "aqlm3_scale4_beam4_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_scale4/param_ab/beam4/quant_output/0.pth",
        "aqlm3_scale4_beam4_wikicalib": "/data/yuhui/soft/AQLM/experiments/qwen3_8_3bit_wikicalib/quant_output/0.pth",
        "aqlm2_scale4_beam4_agentcal": "/data/yuhui/soft/AQLM/experiments/qwen3_8_2bit_scale4/quant_output/0.pth",
        "aqlm2_scale4_beam4_wikicalib": "/data/yuhui/soft/AQLM_LYH/experiments/qwen3_8_2bit_scale4_wikicalib/quant_output/0.pth",
    }

    teacher_ref = torch.load(args.teacher_ref, weights_only=True)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, dtype=torch.bfloat16)
    model.eval()
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    text = get_text(model)
    text.config.use_cache = False
    dev = torch.device(args.device)
    layer0 = text.layers[0].to(dev)
    full = find_layers(layer0)
    orig_w = {n: m.weight.data.detach().cpu().clone() for n, m in full.items()}
    lkw = build_kwargs_by_type(text, 4, 2048, dev)["linear_attention"]

    results = {}
    for tag, ck in ckpts.items():
        if not Path(ck).exists():
            print("Missing checkpoint:", ck)
            continue
        t0 = time.time()
        dq_w = dequant_aqlm_layer_weights(ck, dev)
        for n, m in full.items():
            if n in dq_w:
                m.weight.data.copy_(dq_w[n].to(dev))
            else:
                m.weight.data.copy_(orig_w[n].to(dev))
        r = {}
        for label in ("wiki", "agent"):
            q_out = forward_layer_batches(layer0, teacher_ref["start_inputs"][label], lkw, 4, dev, store_out=True)
            ref_out = teacher_ref["after_layer"][(label, 0)]
            r[f"local_rel_mse_{label}"] = relative_l2_sq(q_out - ref_out, ref_out)
        r["seconds"] = time.time() - t0
        r["checkpoint"] = ck
        results[tag] = r
        print(tag, r, flush=True)

        for n, m in full.items():
            m.weight.data.copy_(orig_w[n].to(dev))
        torch.cuda.empty_cache()

    Path(args.out).write_text(json.dumps(results, indent=2, ensure_ascii=False))
    print("Saved", args.out)


if __name__ == "__main__":
    main()
